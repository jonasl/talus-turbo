// tests/prefill/gufo_routed_parity.cpp — numerical + structural parity for the
// vendored gufo-gemma4 routed prefill GEMMs behind tk_gufo_* (third_party/
// gufo-gemma4, MIT).  Synthesizes GGUF-format expert weights with ggml's own
// reference quantizers, runs narrow -> route-compact -> build-tiles -> routed
// GeGLU gate/up (Q4_K) -> routed down (Q5_1), and compares against a host
// dequantize-matvec reference through the same binary16 roundings.
//
// Geometry is small but exercises the real constraints: k=2816 (the model's
// hidden, 11 Q4_K super-blocks), a [gates|ups] split slab with the fused
// GeGLU epilogue, 128 experts over 256 tokens x 8 slots, and 16-padded
// buckets with -1 fill.  Exits non-zero on any structural violation or when
// the kernel output drifts from the reference beyond binary16 noise.

#include <talus_kernels.h>

#include <hip/hip_runtime.h>

#include <hip/hip_fp16.h>

#include "ggml-quants.h"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

namespace {

#define HIP_CHECK(call)                                                              \
    do {                                                                             \
        const hipError_t err__ = (call);                                             \
        if (err__ != hipSuccess) {                                                   \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err__), \
                         __FILE__, __LINE__);                                        \
            std::exit(2);                                                            \
        }                                                                            \
    } while (0)

void* dalloc(size_t nbytes) {
    void* p = nullptr;
    HIP_CHECK(hipMalloc(&p, nbytes));
    return p;
}

// The kernel's GeGLU: gelu_tanh(binary16(gate)) * binary16(up), saturated to
// binary16 (moe_prefill.hip.cpp GeGluValue).
float geglu_value(float gate, float up) {
    constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876F;
    constexpr float kCoefA = 0.044715F;
    const float g = 0.5F * gate * (1.0F + tanhf(kSqrt2OverPi * gate * (1.0F + kCoefA * gate * gate)));
    return g * up;
}

float half_round(float v) {
    __half h = __float2half(v);
    return __half2float(h);
}

// slot s of token t goes to expert (s*37+11) % NE: within a token's 8 slots
// the ids are distinct (37 odd, 8 steps mod 128 never collide).
int32_t slot_expert(int32_t s, int32_t ne) { return (s * 37 + 11) % ne; }

}  // namespace

int main() {
    constexpr int T = 256;      // tokens
    constexpr int KTOP = 8;     // slots per token
    constexpr int NE = 128;     // experts
    constexpr int N = T * KTOP; // slots
    constexpr int H = 2816;     // gate/up K (the model's hidden)
    constexpr int M = 128;      // gate/up rows: [gates 0..64 | ups 64..128]
    constexpr int HALF_M = M / 2;
    constexpr int M2 = 128;     // down rows
    constexpr int K2 = 64;      // down K (multiple of the Q5_1 stage's 64)
    constexpr int TILE_ROWS = 112;

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> wdist(-0.02F, 0.02F), xdist(-1.0F, 1.0F);

    // ---- weights, quantized with ggml's reference quantizers ----
    std::vector<float> wgu_f((size_t)NE * M * H);
    for (float& v : wgu_f) v = wdist(rng);
    std::vector<uint8_t> wgu((size_t)NE * M * (H / 256) * sizeof(block_q4_K));
    {
        const size_t row_bytes = (H / 256) * sizeof(block_q4_K);
        std::vector<block_q4_K> blocks(H / 256);
        for (size_t e = 0; e < NE; ++e) {
            for (int r = 0; r < M; ++r) {
                const float* src = &wgu_f[((size_t)e * M + r) * H];
                quantize_row_q4_K_ref(src, blocks.data(), H);
                std::memcpy(&wgu[((size_t)e * M + r) * row_bytes], blocks.data(), row_bytes);
            }
        }
    }
    std::vector<float> w2_f((size_t)NE * M2 * K2);
    for (float& v : w2_f) v = wdist(rng);
    std::vector<uint8_t> w2((size_t)NE * M2 * (K2 / 32) * sizeof(block_q5_1));
    {
        const size_t row_bytes = (K2 / 32) * sizeof(block_q5_1);
        std::vector<block_q5_1> blocks(K2 / 32);
        for (size_t e = 0; e < NE; ++e) {
            for (int r = 0; r < M2; ++r) {
                const float* src = &w2_f[((size_t)e * M2 + r) * K2];
                quantize_row_q5_1_ref(src, blocks.data(), K2);
                std::memcpy(&w2[((size_t)e * M2 + r) * row_bytes], blocks.data(), row_bytes);
            }
        }
    }

    // ---- activations and routing ----
    std::vector<float> x((size_t)T * H);
    for (float& v : x) v = xdist(rng);
    std::vector<int32_t> ids(N);
    std::vector<uint32_t> counts(NE, 0);
    for (int s = 0; s < N; ++s) {
        const int32_t e = slot_expert(s, NE);
        ids[s] = e;
        counts[e] += 1;
    }

    void* x_dev = dalloc(x.size() * sizeof(float));
    void* ids_dev = dalloc(N * sizeof(int32_t));
    void* counts_dev = dalloc(NE * sizeof(uint32_t));
    void* wgu_dev = dalloc(wgu.size());
    void* w2_dev = dalloc(w2.size());
    HIP_CHECK(hipMemcpy(x_dev, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ids_dev, ids.data(), N * sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(counts_dev, counts.data(), NE * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(wgu_dev, wgu.data(), wgu.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(w2_dev, w2.data(), w2.size(), hipMemcpyHostToDevice));

    // ---- narrow + compact + tiles ----
    void* xh_dev = dalloc((size_t)T * H * 2);
    tk_status st = tk_gufo_narrow(static_cast<const float*>(x_dev), xh_dev, (int64_t)x.size(), nullptr);
    if (st != TK_OK) { std::fprintf(stderr, "narrow: %d\n", st); return 1; }

    const size_t row_cap = (size_t)N + 15 * NE;  // sum of 16-padded buckets
    void* pad_bounds = dalloc((NE + 1) * sizeof(int32_t));
    void* cursors = dalloc(NE * sizeof(int32_t));
    void* rows_token = dalloc(row_cap * sizeof(int32_t));
    void* rows_slot = dalloc(row_cap * sizeof(int32_t));
    st = tk_gufo_route_compact(reinterpret_cast<const int32_t*>(ids_dev),
                               reinterpret_cast<const uint32_t*>(counts_dev),
                               reinterpret_cast<int32_t*>(pad_bounds),
                               reinterpret_cast<int32_t*>(cursors),
                               reinterpret_cast<int32_t*>(rows_token),
                               reinterpret_cast<int32_t*>(rows_slot), T, KTOP, NE, nullptr);
    if (st != TK_OK) { std::fprintf(stderr, "route_compact: %d\n", st); return 1; }

    std::vector<int32_t> pad_bounds_h(NE + 1), rows_token_h(row_cap, -12345), rows_slot_h(row_cap, -12345);
    HIP_CHECK(hipMemcpy(pad_bounds_h.data(), pad_bounds, (NE + 1) * sizeof(int32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(rows_token_h.data(), rows_token, row_cap * sizeof(int32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(rows_slot_h.data(), rows_slot, row_cap * sizeof(int32_t), hipMemcpyDeviceToHost));

    // Structural checks: padded buckets hold each slot exactly once.
    if (pad_bounds_h[0] != 0) { std::fprintf(stderr, "pad_bounds[0] != 0\n"); return 1; }
    std::vector<int> seen(N, 0);
    for (int e = 0; e < NE; ++e) {
        const int lo = pad_bounds_h[e], hi = pad_bounds_h[e + 1];
        const int span = hi - lo;
        if (span % 16 != 0 || span < (int)counts[e] || span > (int)counts[e] + 15) {
            std::fprintf(stderr, "expert %d bucket span %d vs count %u\n", e, span, counts[e]);
            return 1;
        }
    }
    for (size_t p = 0; p < pad_bounds_h[NE]; ++p) {
        const int32_t s = rows_slot_h[p];
        if (s < 0) continue;
        if (s >= N || ++seen[s] != 1) { std::fprintf(stderr, "slot %d duplicated or out of range\n", s); return 1; }
        if (rows_token_h[p] != s / KTOP) { std::fprintf(stderr, "rows_token mismatch at %zu\n", p); return 1; }
    }
    for (int s = 0; s < N; ++s) {
        if (seen[s] != 1) { std::fprintf(stderr, "slot %d missing from buckets\n", s); return 1; }
    }

    const int32_t cap_tiles = (N + 15 * NE) / TILE_ROWS + NE;
    void* tiles_a = dalloc((size_t)cap_tiles * sizeof(int32_t));
    void* tiles_b = dalloc((size_t)cap_tiles * sizeof(int32_t));
    st = tk_gufo_build_tiles(reinterpret_cast<const uint32_t*>(counts_dev), NE, TILE_ROWS, cap_tiles,
                             reinterpret_cast<int32_t*>(tiles_a), reinterpret_cast<int32_t*>(tiles_b), nullptr);
    if (st != TK_OK) { std::fprintf(stderr, "build_tiles: %d\n", st); return 1; }

    // ---- gate/up with the fused GeGLU epilogue (Q4_K, [gates|ups] slab) ----
    void* gu_dev = dalloc((size_t)N * HALF_M * 2);
    st = tk_gufo_routed_gemm(12 /* Q4_K */, wgu_dev, xh_dev, reinterpret_cast<const int32_t*>(tiles_a),
                             cap_tiles, reinterpret_cast<const int32_t*>(pad_bounds),
                             reinterpret_cast<const int32_t*>(rows_token),
                             reinterpret_cast<const int32_t*>(rows_slot), nullptr, gu_dev, M, H, 1, nullptr);
    if (st != TK_OK) { std::fprintf(stderr, "routed_gemm gate/up: %d\n", st); return 1; }

    // Reference through the same roundings: binary16 activations, binary16
    // gate/up products, GeGLU of the rounded pair.
    std::vector<__half> xh_ref((size_t)T * H);
    for (size_t i = 0; i < x.size(); ++i) xh_ref[i] = __float2half(x[i]);
    std::vector<__half> gu_h((size_t)N * HALF_M);
    HIP_CHECK(hipMemcpy(gu_h.data(), gu_dev, gu_h.size() * sizeof(__half), hipMemcpyDeviceToHost));
    std::vector<float> acc(M);
    std::vector<block_q4_K> deq(H / 256);
    double dot_gg = 0, dot_kk = 0, dot_xk = 0, max_abs = 0;
    for (size_t p = 0; p < (size_t)pad_bounds_h[NE]; ++p) {
        const int32_t s = rows_slot_h[p];
        if (s < 0) continue;
        // Expert of this bucket position.
        int e = 0;
        while (pad_bounds_h[e + 1] <= (int)p) ++e;
        const int t = s / KTOP;
        for (int i = 0; i < M; ++i) acc[i] = 0.0F;
        const size_t row_bytes = (H / 256) * sizeof(block_q4_K);
        const uint8_t* wb = &wgu[((size_t)e * M) * row_bytes];
        for (int i = 0; i < M; ++i) {
            std::memcpy(deq.data(), wb + (size_t)i * row_bytes, row_bytes);
            float row[H];
            dequantize_row_q4_K(deq.data(), row, H);
            float sum = 0.0F;
            for (int kk = 0; kk < H; ++kk) sum += row[kk] * __half2float(xh_ref[(size_t)t * H + kk]);
            acc[i] = sum;
        }
        for (int j = 0; j < HALF_M; ++j) {
            const float g = half_round(acc[j]);
            const float u = half_round(acc[j + HALF_M]);
            const float expect = half_round(geglu_value(g, u));
            const float got = __half2float(gu_h[(size_t)s * HALF_M + j]);
            dot_gg += (double)got * expect;
            dot_kk += (double)got * got;
            dot_xk += (double)expect * expect;
            max_abs = std::max(max_abs, (double)std::fabs(got - expect));
        }
    }
    const double cos_gu = dot_gg / std::sqrt(dot_kk * dot_xk);
    std::printf("gate/up GeGLU: cosine %.6f  max_abs %.5f\n", cos_gu, max_abs);
    if (cos_gu < 0.9999 || max_abs > 0.05) {
        std::fprintf(stderr, "gate/up parity FAILED\n");
        return 1;
    }

    // ---- down product (Q5_1), gathered and scattered by natural slot ----
    void* out2_dev = dalloc((size_t)N * M2 * sizeof(float));
    st = tk_gufo_routed_gemm(7 /* Q5_1 */, w2_dev, gu_dev, reinterpret_cast<const int32_t*>(tiles_a),
                             cap_tiles, reinterpret_cast<const int32_t*>(pad_bounds),
                             reinterpret_cast<const int32_t*>(rows_slot),
                             reinterpret_cast<const int32_t*>(rows_slot),
                             reinterpret_cast<float*>(out2_dev), nullptr, M2, K2, 0, nullptr);
    if (st != TK_OK) { std::fprintf(stderr, "routed_gemm down: %d\n", st); return 1; }

    std::vector<float> out2_h((size_t)N * M2);
    HIP_CHECK(hipMemcpy(out2_h.data(), out2_dev, out2_h.size() * sizeof(float), hipMemcpyDeviceToHost));
    dot_gg = dot_kk = dot_xk = 0;
    max_abs = 0;
    {
        std::vector<block_q5_1> deq2(K2 / 32);
        const size_t row_bytes = (K2 / 32) * sizeof(block_q5_1);
        for (int s = 0; s < N; ++s) {
            int e = slot_expert(s, NE);
            std::vector<float> acc2(M2, 0.0F);
            const uint8_t* wb = &w2[((size_t)e * M2) * row_bytes];
            for (int i = 0; i < M2; ++i) {
                std::memcpy(deq2.data(), wb + (size_t)i * row_bytes, row_bytes);
                float row[K2];
                dequantize_row_q5_1(deq2.data(), row, K2);
                float sum = 0.0F;
                for (int kk = 0; kk < K2; ++kk) {
                    sum += row[kk] * __half2float(gu_h[(size_t)s * HALF_M + kk]);
                }
                acc2[i] = sum;
            }
            for (int i = 0; i < M2; ++i) {
                const float got = out2_h[(size_t)s * M2 + i];
                dot_gg += (double)got * acc2[i];
                dot_kk += (double)got * got;
                dot_xk += (double)acc2[i] * acc2[i];
                max_abs = std::max(max_abs, (double)std::fabs(got - acc2[i]));
            }
        }
    }
    const double cos_dn = dot_gg / std::sqrt(dot_kk * dot_xk);
    std::printf("down Q5_1:     cosine %.6f  max_abs %.5f\n", cos_dn, max_abs);
    if (cos_dn < 0.9999 || max_abs > 0.05) {
        std::fprintf(stderr, "down parity FAILED\n");
        return 1;
    }

    std::printf("gufo_routed_parity: PASS\n");
    return 0;
}