// tests/prefill/gufo_routed_parity.cpp — numerical + structural parity for the
// vendored gufo-gemma4 routed prefill GEMMs behind tk_gufo_* (third_party/
// gufo-gemma4, MIT).  Synthesizes GGUF-format expert weights with ggml's own
// reference quantizers at the MODEL's real geometry — gate/up m=2f=1408 over
// k=h=2816 (Q4_K, fused GeGLU over a [gates|ups] slab; 11 row blocks), down
// m=h=2816 over k=f=704 (Q5_1 blockwise; multi-stage) — runs narrow ->
// route-compact -> build-tiles -> routed GEMMs, and compares against a host
// dequantize-matvec reference through the same binary16 roundings.  A second
// batch poisons every routing buffer and reruns: outputs must come back
// bitwise identical (no stale-state dependence across layers/chunks).
//
// Routing: 256 tokens x 8 slots over 128 experts, 16-padded buckets with -1
// fill.  Exits non-zero on any structural violation, numerical drift beyond
// binary16 noise, or batch-2 nondeterminism.

#include <talus_kernels.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

#define HIP_CHECK(call)                                                             \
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

// The kernel's GeGLU: gelu_tanh of the binary16 gate times the binary16 up
// (moe_prefill.hip.cpp GeGluValue), result saturated to binary16.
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
    constexpr int T = 256;       // tokens
    constexpr int KTOP = 8;      // slots per token
    constexpr int NE = 128;      // experts
    constexpr int N = T * KTOP;  // slots
    constexpr int H = 2816;      // model hidden: gate/up k
    constexpr int F = 704;       // model expert ffn: gate/up half-m, down k
    constexpr int M = 2 * F;     // gate/up rows: [gates 0..F | ups F..M)
    constexpr int M2 = H;        // down rows
    constexpr int K2 = F;        // down k (11 Q5_1 64-stages, 22 32-blocks)
    constexpr int TILE_ROWS = 112;

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> wdist(-0.02F, 0.02F), xdist(-1.0F, 1.0F);

    // ---- weights at model geometry, quantized with ggml's reference quantizers
    const size_t gu_row_bytes = (H / 256) * sizeof(block_q4_K);
    const size_t dn_row_bytes = (K2 / 32) * sizeof(block_q5_1);
    std::vector<uint8_t> wgu((size_t)NE * M * gu_row_bytes, 0);
    std::vector<uint8_t> w2((size_t)NE * M2 * dn_row_bytes, 0);
    {
        std::vector<float> src(std::max(H, K2));
        std::vector<block_q4_K> gblocks(H / 256);
        std::vector<block_q5_1> dblocks(K2 / 32);
        for (size_t e = 0; e < NE; ++e) {
            for (int r = 0; r < M; ++r) {
                for (float& v : src) v = wdist(rng);
                quantize_row_q4_K_ref(src.data(), gblocks.data(), H);
                std::memcpy(&wgu[((size_t)e * M + r) * gu_row_bytes], gblocks.data(), gu_row_bytes);
            }
            for (int r = 0; r < M2; ++r) {
                for (float& v : src) v = wdist(rng);
                quantize_row_q5_1_ref(src.data(), dblocks.data(), K2);
                std::memcpy(&w2[((size_t)e * M2 + r) * dn_row_bytes], dblocks.data(), dn_row_bytes);
            }
        }
    }

    // Dequantized reference cache (built once; ~3 GiB host).
    std::vector<float> deq_gu((size_t)NE * M * H), deq_dn((size_t)NE * M2 * K2);
    {
        std::vector<block_q4_K> gblocks(H / 256);
        std::vector<block_q5_1> dblocks(K2 / 32);
        for (size_t e = 0; e < NE; ++e) {
            for (int r = 0; r < M; ++r) {
                std::memcpy(gblocks.data(), &wgu[((size_t)e * M + r) * gu_row_bytes], gu_row_bytes);
                dequantize_row_q4_K(gblocks.data(), &deq_gu[((size_t)e * M + r) * H], H);
            }
            for (int r = 0; r < M2; ++r) {
                std::memcpy(dblocks.data(), &w2[((size_t)e * M2 + r) * dn_row_bytes], dn_row_bytes);
                dequantize_row_q5_1(dblocks.data(), &deq_dn[((size_t)e * M2 + r) * K2], K2);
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

    // Routing packet, sized exactly as the engine's Scratch (pf_route):
    // [pad_bounds ne+1 | cursors ne | rows_token cap | rows_slot cap].
    const size_t row_cap = (size_t)N + 15 * NE;
    const int32_t cap_tiles = (int32_t)(row_cap / TILE_ROWS + NE);
    void* pf_route = dalloc((2 * NE + 1 + 2 * row_cap) * sizeof(int32_t));
    void* tiles_dev = dalloc(2 * (size_t)cap_tiles * sizeof(int32_t));
    int32_t* base = static_cast<int32_t*>(pf_route);
    int32_t* pb = base;
    int32_t* cur = base + (NE + 1);
    int32_t* rtok = cur + NE;
    int32_t* rslot = base + (2 * NE + 1) + row_cap;
    int32_t* tiles_a = static_cast<int32_t*>(tiles_dev);
    int32_t* tiles_b = tiles_a + cap_tiles;

    void* xh_dev = dalloc((size_t)T * H * 2);
    void* gu_dev = dalloc((size_t)N * F * 2);
    void* out2_dev = dalloc((size_t)N * M2 * sizeof(float));

    const auto run_pipeline = [&]() -> tk_status {
        tk_status st = tk_gufo_narrow(nullptr, static_cast<const float*>(x_dev), xh_dev, (int64_t)x.size(), nullptr);
        if (st != TK_OK) return st;
        st = tk_gufo_route_compact(nullptr, reinterpret_cast<const int32_t*>(ids_dev),
                                   reinterpret_cast<const uint32_t*>(counts_dev), pb, cur, rtok, rslot, T, KTOP,
                                   NE, nullptr);
        if (st != TK_OK) return st;
        st = tk_gufo_build_tiles(nullptr, reinterpret_cast<const uint32_t*>(counts_dev), NE, TILE_ROWS, cap_tiles,
                                 tiles_a, tiles_b, nullptr);
        if (st != TK_OK) return st;
        // gate/up: fused GeGLU over the [gates|ups] slab, gathered by token.
        st = tk_gufo_routed_gemm(nullptr, 12 /* Q4_K */, wgu_dev, xh_dev, tiles_a, cap_tiles, pb, rtok, rslot,
                                 nullptr, gu_dev, M, H, 1, nullptr);
        if (st != TK_OK) return st;
        // down: gathered and scattered by natural slot.
        return tk_gufo_routed_gemm(nullptr, 7 /* Q5_1 */, w2_dev, gu_dev, tiles_a, cap_tiles, pb, rslot, rslot,
                                   static_cast<float*>(out2_dev), nullptr, M2, K2, 0, nullptr);
    };

    tk_status st = run_pipeline();
    if (st != TK_OK) { std::fprintf(stderr, "pipeline: %d\n", st); return 1; }

    // ---- structural checks on the routing packet ----
    std::vector<int32_t> pb_h(NE + 1), rtok_h(row_cap, -12345), rslot_h(row_cap, -12345);
    HIP_CHECK(hipMemcpy(pb_h.data(), pb, (NE + 1) * sizeof(int32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(rtok_h.data(), rtok, row_cap * sizeof(int32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(rslot_h.data(), rslot, row_cap * sizeof(int32_t), hipMemcpyDeviceToHost));
    if (pb_h[0] != 0) { std::fprintf(stderr, "pad_bounds[0] != 0\n"); return 1; }
    for (int e = 0; e < NE; ++e) {
        const int span = pb_h[e + 1] - pb_h[e];
        if (span % 16 != 0 || span < (int)counts[e] || span > (int)counts[e] + 15) {
            std::fprintf(stderr, "expert %d bucket span %d vs count %u\n", e, span, counts[e]);
            return 1;
        }
    }
    std::vector<int> seen(N, 0);
    for (size_t p = 0; p < (size_t)pb_h[NE]; ++p) {
        const int32_t s = rslot_h[p];
        if (s < 0) continue;
        if (s >= N || ++seen[s] != 1) { std::fprintf(stderr, "slot %d duplicated or out of range\n", s); return 1; }
        if (rtok_h[p] != s / KTOP) { std::fprintf(stderr, "rows_token mismatch at %zu\n", p); return 1; }
    }
    for (int s = 0; s < N; ++s) {
        if (seen[s] != 1) { std::fprintf(stderr, "slot %d missing from buckets\n", s); return 1; }
    }
    // row -> expert map for the reference loops.
    std::vector<int> row_expert(pb_h[NE], -1);
    for (int e = 0; e < NE; ++e) {
        for (int p = pb_h[e]; p < pb_h[e + 1]; ++p) row_expert[p] = e;
    }

    // ---- numerical parity: gate/up GeGLU ----
    std::vector<__half> gu_h((size_t)N * F);
    HIP_CHECK(hipMemcpy(gu_h.data(), gu_dev, gu_h.size() * sizeof(__half), hipMemcpyDeviceToHost));
    std::vector<float> xh_ref((size_t)T * H);
    for (size_t i = 0; i < x.size(); ++i) xh_ref[i] = __half2float(__float2half(x[i]));
    double dot_gg = 0, dot_kk = 0, dot_xk = 0, max_abs = 0;
    {
        std::vector<float> acc(M);
        for (size_t p = 0; p < (size_t)pb_h[NE]; ++p) {
            const int32_t s = rslot_h[p];
            if (s < 0) continue;
            const int e = row_expert[p];
            const int t = s / KTOP;
            const float* xh_row = &xh_ref[(size_t)t * H];
            const float* wrow = &deq_gu[((size_t)e * M) * H];
            for (int i = 0; i < M; ++i) {
                const float* wr = wrow + (size_t)i * H;
                float sum = 0.0F;
                for (int kk = 0; kk < H; ++kk) sum += wr[kk] * xh_row[kk];
                acc[i] = sum;
            }
            for (int j = 0; j < F; ++j) {
                const float expect = half_round(geglu_value(half_round(acc[j]), half_round(acc[j + F])));
                const float got = __half2float(gu_h[(size_t)s * F + j]);
                dot_gg += (double)got * expect;
                dot_kk += (double)got * got;
                dot_xk += (double)expect * expect;
                max_abs = std::max(max_abs, (double)std::fabs(got - expect));
            }
        }
    }
    const double cos_gu = dot_gg / std::sqrt(dot_kk * dot_xk);
    std::printf("gate/up GeGLU (m=%d k=%d): cosine %.8f  max_abs %.5f\n", M, H, cos_gu, max_abs);
    if (cos_gu < 0.9999 || max_abs > 0.05) {
        std::fprintf(stderr, "gate/up parity FAILED\n");
        return 1;
    }

    // ---- numerical parity: down product (Q5_1, multi-stage k) ----
    std::vector<float> out2_h((size_t)N * M2);
    HIP_CHECK(hipMemcpy(out2_h.data(), out2_dev, out2_h.size() * sizeof(float), hipMemcpyDeviceToHost));
    dot_gg = dot_kk = dot_xk = 0;
    max_abs = 0;
    {
        std::vector<float> acc(M2);
        for (int s = 0; s < N; ++s) {
            const int e = slot_expert(s, NE);
            // gu rows are binary16: read them back exactly as the kernel does.
            std::vector<float> xh2(F);
            for (int kk = 0; kk < F; ++kk) xh2[kk] = __half2float(gu_h[(size_t)s * F + kk]);
            const float* wrow = &deq_dn[((size_t)e * M2) * K2];
            for (int i = 0; i < M2; ++i) {
                const float* wr = wrow + (size_t)i * K2;
                float sum = 0.0F;
                for (int kk = 0; kk < K2; ++kk) sum += wr[kk] * xh2[kk];
                acc[i] = sum;
            }
            for (int i = 0; i < M2; ++i) {
                const float got = out2_h[(size_t)s * M2 + i];
                dot_gg += (double)got * acc[i];
                dot_kk += (double)got * got;
                dot_xk += (double)acc[i] * acc[i];
                max_abs = std::max(max_abs, (double)std::fabs(got - acc[i]));
            }
        }
    }
    const double cos_dn = dot_gg / std::sqrt(dot_kk * dot_xk);
    std::printf("down Q5_1 (m=%d k=%d):     cosine %.8f  max_abs %.5f\n", M2, K2, cos_dn, max_abs);
    if (cos_dn < 0.9999 || max_abs > 0.05) {
        std::fprintf(stderr, "down parity FAILED\n");
        return 1;
    }

    // ---- batch 2: poison every routing buffer, rerun, require bitwise identity
    HIP_CHECK(hipMemset(pf_route, 0xAB, (2 * NE + 1 + 2 * row_cap) * sizeof(int32_t)));
    HIP_CHECK(hipMemset(tiles_dev, 0xAB, 2 * (size_t)cap_tiles * sizeof(int32_t)));
    HIP_CHECK(hipMemset(xh_dev, 0xCD, (size_t)T * H * 2));
    st = run_pipeline();
    if (st != TK_OK) { std::fprintf(stderr, "pipeline 2: %d\n", st); return 1; }
    std::vector<__half> gu_h2(gu_h.size());
    std::vector<float> out2_h2(out2_h.size());
    HIP_CHECK(hipMemcpy(gu_h2.data(), gu_dev, gu_h2.size() * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(out2_h2.data(), out2_dev, out2_h2.size() * sizeof(float), hipMemcpyDeviceToHost));
    const bool gu_same = std::memcmp(gu_h.data(), gu_h2.data(), gu_h.size() * sizeof(__half)) == 0;
    const bool dn_same = std::memcmp(out2_h.data(), out2_h2.data(), out2_h.size() * sizeof(float)) == 0;
    std::printf("poisoned rerun bitwise identical: gate/up %s  down %s\n", gu_same ? "YES" : "NO",
                dn_same ? "YES" : "NO");
    if (!gu_same || !dn_same) {
        std::fprintf(stderr, "stale-state dependence FAILED\n");
        return 1;
    }

    // ---- dense Q8_0 WMMA parity (the P7 prefill dense path) ----
    // The engine's attention and shared-FFN projections are Q8_0 at these
    // shapes: q/k/v (k=h=2816, m=n_q up to 8192), o (k=n_q, m=h), shared
    // gate/up (m=f_shared=2112) and down (k=2112, m=h).  Reference: exact
    // dequantized weights against the binary16-rounded activations — the
    // kernel's only roundings are the activation narrowing and F32
    // accumulation order.
    struct DenseCase {
        const char* name;
        int batch, m, k;
    };
    const DenseCase dense_cases[] = {
        {"q-proj narrow-batch", 64, 4096, H},      // below the 96-token wide-tile cutoff
        {"o-proj wide-batch", 256, H, 4096},       // SWA o shape: k=n_q=4096
        {"shared-down k=2112", 128, H, 2112},      // k not a multiple of 256
    };
    for (const DenseCase& c : dense_cases) {
        const size_t row_bytes = (size_t)(c.k / 32) * sizeof(block_q8_0);
        std::vector<uint8_t> wq((size_t)c.m * row_bytes, 0);
        std::vector<float> deqw((size_t)c.m * c.k), x((size_t)c.batch * c.k);
        {
            std::vector<float> src(c.k);
            std::vector<block_q8_0> blocks(c.k / 32);
            for (int r = 0; r < c.m; ++r) {
                for (float& v : src) v = wdist(rng);
                quantize_row_q8_0_ref(src.data(), blocks.data(), c.k);
                std::memcpy(&wq[(size_t)r * row_bytes], blocks.data(), row_bytes);
            }
        }
        {
            std::vector<block_q8_0> blocks(c.k / 32);
            for (int r = 0; r < c.m; ++r) {
                std::memcpy(blocks.data(), &wq[(size_t)r * row_bytes], row_bytes);
                dequantize_row_q8_0(blocks.data(), &deqw[(size_t)r * c.k], c.k);
            }
        }
        for (float& v : x) v = xdist(rng);

        void* w_dev = dalloc(wq.size());
        void* x_dev2 = dalloc(x.size() * sizeof(float));
        void* xh_dev2 = dalloc(x.size() * 2);
        void* out_dev = dalloc((size_t)c.batch * c.m * sizeof(float));
        HIP_CHECK(hipMemcpy(w_dev, wq.data(), wq.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(x_dev2, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));

        tk_status st2 = tk_gufo_narrow(nullptr, static_cast<const float*>(x_dev2), xh_dev2,
                                       (int64_t)x.size(), nullptr);
        if (st2 != TK_OK) { std::fprintf(stderr, "dense narrow: %d\n", st2); return 1; }
        st2 = tk_gufo_dense_gemm(nullptr, w_dev, xh_dev2, static_cast<float*>(out_dev), c.batch, c.m, c.k,
                                 nullptr);
        if (st2 != TK_OK) { std::fprintf(stderr, "dense gemm (%s): %d\n", c.name, st2); return 1; }

        std::vector<float> got((size_t)c.batch * c.m);
        HIP_CHECK(hipMemcpy(got.data(), out_dev, got.size() * sizeof(float), hipMemcpyDeviceToHost));
        double gg = 0, kk2 = 0, xx = 0, dmax = 0;
        for (int b = 0; b < c.batch; ++b) {
            for (int r = 0; r < c.m; ++r) {
                const float* wr = &deqw[(size_t)r * c.k];
                const float* xr = &x[(size_t)b * c.k];
                float sum = 0.0F;
                for (int i = 0; i < c.k; ++i) sum += wr[i] * half_round(xr[i]);
                const float g = got[(size_t)b * c.m + r];
                gg += (double)g * sum;
                kk2 += (double)g * g;
                xx += (double)sum * sum;
                dmax = std::max(dmax, (double)std::fabs(g - sum));
            }
        }
        const double cos_d = gg / std::sqrt(kk2 * xx);
        std::printf("dense %s (batch=%d m=%d k=%d): cosine %.8f  max_abs %.5f\n", c.name, c.batch, c.m, c.k,
                    cos_d, dmax);
        if (cos_d < 0.9999 || dmax > 0.05) {
            std::fprintf(stderr, "dense parity FAILED (%s)\n", c.name);
            return 1;
        }
        hipFree(w_dev);
        hipFree(x_dev2);
        hipFree(xh_dev2);
        hipFree(out_dev);
    }

    std::printf("gufo_routed_parity: PASS\n");
    return 0;
}