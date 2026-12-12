// tests/prefill/gufo_attn_parity.cpp — numerical + structural parity for the
// vendored gufo-gemma4 WMMA prefill attention behind tk_gufo_wmma_attn
// (third_party/gufo-gemma4, MIT).  The engine's two geometries at their real
// dimensions: SWA layers (hd256, 16 q heads / 8 kv heads, sliding window
// 1024 over a ring pool — probed deep past the ring so slot wrap and window
// masking both bite) and global layers (hd512, 16/2, full causal, linear
// rows).  Binary16 KV caches and q fragments are compared against a host
// softmax-attention reference through the same roundings (q/k/v to binary16,
// F32 scores, binary16 probabilities, F32 PV); exits non-zero on drift
// beyond that noise.
//
// The cache contents are arbitrary — addressing correctness rides on the
// reference reading the exact physical rows (key % ring) the kernel must.

#include <talus_kernels.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

#define HIP_CHECK(call)                                                                 \
    do {                                                                                 \
        const hipError_t err__ = (call);                                                 \
        if (err__ != hipSuccess) {                                                       \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err__),    \
                         __FILE__, __LINE__);                                            \
            std::exit(2);                                                                \
        }                                                                                \
    } while (0)

void* dalloc(size_t nbytes) {
    void* p = nullptr;
    HIP_CHECK(hipMalloc(&p, nbytes));
    return p;
}

float half_round(float v) {
    __half h = __float2half(v);
    return __half2float(h);
}

struct Case {
    const char* name;
    uint32_t rows, heads, kv_heads, head_dim, first_position, window, ring;
};

int run_case(const Case& c) {
    const uint32_t D = c.head_dim;
    const uint32_t gqa = c.heads / c.kv_heads;
    // Cache extent: every logical key in [first+rows-window.. first+rows) must
    // have a slot; with the ring, rows wrap into `ring` physical rows.
    const uint32_t cache_rows = c.ring != 0 ? c.ring : c.first_position + c.rows;

    std::mt19937 rng(987654321u + c.rows);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);

    std::vector<__half> kcache((size_t)cache_rows * c.kv_heads * D), vcache(kcache.size());
    for (__half& v : kcache) v = __float2half(dist(rng));
    for (__half& v : vcache) v = __float2half(dist(rng));
    std::vector<float> q((size_t)c.rows * c.heads * D);
    for (float& v : q) v = dist(rng);

    void* k_dev = dalloc(kcache.size() * sizeof(__half));
    void* v_dev = dalloc(vcache.size() * sizeof(__half));
    void* q_dev = dalloc(q.size() * sizeof(float));
    void* out_dev = dalloc(q.size() * sizeof(float));
    HIP_CHECK(hipMemcpy(k_dev, kcache.data(), kcache.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(v_dev, vcache.data(), vcache.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(q_dev, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice));

    const tk_status st = tk_gufo_wmma_attn(nullptr, static_cast<const float*>(q_dev), k_dev, v_dev,
                                           static_cast<float*>(out_dev), (int32_t)c.rows,
                                           (int32_t)c.heads, (int32_t)c.kv_heads, (int32_t)D,
                                           (int32_t)c.first_position, (int32_t)c.window,
                                           (int32_t)c.ring, nullptr);
    if (st != TK_OK) {
        std::fprintf(stderr, "%s: tk_gufo_wmma_attn status %d\n", c.name, (int)st);
        return 1;
    }

    std::vector<float> got(q.size());
    HIP_CHECK(hipMemcpy(got.data(), out_dev, got.size() * sizeof(float), hipMemcpyDeviceToHost));

    // Host reference: causal + windowed softmax attention over the same
    // binary16 cache slots, F32 scores, binary16 probabilities.
    std::vector<float> q16(q.size());
    for (size_t i = 0; i < q.size(); ++i) q16[i] = half_round(q[i]);

    double dot_gg = 0, dot_kk = 0, dot_xx = 0, max_abs = 0;
    std::vector<float> scores;
    for (uint32_t r = 0; r < c.rows; ++r) {
        const uint32_t pos = c.first_position + r;
        const uint32_t hi = pos + 1;
        const uint32_t lo = (c.window != 0 && pos + 1 > c.window) ? pos + 1 - c.window : 0;
        scores.assign(hi - lo, 0.0F);
        for (uint32_t h = 0; h < c.heads; ++h) {
            const uint32_t kv = h / gqa;
            const float* qr = &q16[((size_t)r * c.heads + h) * D];
            for (uint32_t key = lo; key < hi; ++key) {
                const size_t slot = c.ring != 0 ? key % c.ring : key;
                const __half* kr = &kcache[(slot * c.kv_heads + kv) * D];
                float s = 0.0F;
                for (uint32_t d = 0; d < D; ++d) s += __half2float(kr[d]) * qr[d];
                scores[key - lo] = s;
            }
            // Online-softmax equivalence: exact max-shifted softmax, probs to
            // binary16, F32 PV over the unrounded-sum denominator.
            float m = -INFINITY;
            for (float s : scores) m = std::max(m, s);
            double sum = 0.0;
            std::vector<float> p(scores.size());
            for (size_t i = 0; i < scores.size(); ++i) {
                p[i] = half_round(std::exp(scores[i] - m));
                sum += std::exp(scores[i] - m);
            }
            float* orow = &got[((size_t)r * c.heads + h) * D];
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (size_t i = 0; i < scores.size(); ++i) {
                    const uint32_t key = lo + (uint32_t)i;
                    const size_t slot = c.ring != 0 ? key % c.ring : key;
                    acc += (double)p[i] * __half2float(vcache[(slot * c.kv_heads + kv) * D + d]);
                }
                const float expect = (float)(acc / sum);
                const float g = orow[d];
                dot_gg += (double)g * expect;
                dot_kk += (double)g * g;
                dot_xx += (double)expect * expect;
                max_abs = std::max(max_abs, (double)std::fabs(g - expect));
            }
        }
    }
    const double cos = dot_gg / std::sqrt(dot_kk * dot_xx);
    std::printf("%s (rows=%u hd=%u win=%u ring=%u first=%u): cosine %.8f  max_abs %.5f\n", c.name,
                c.rows, D, c.window, c.ring, c.first_position, cos, max_abs);
    const bool ok = cos >= 0.9999 && max_abs <= 0.05;
    hipFree(k_dev);
    hipFree(v_dev);
    hipFree(q_dev);
    hipFree(out_dev);
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    // SWA geometry probed deep past the ring: window masking and slot wrap
    // both active (keys from first_position+rows-1024 up, slots wrapping).
    if (run_case({"swa deep+ring", 256, 16, 8, 256, 3000, 1024, 1024}) != 0) return 1;
    // Global geometry: full causal attention over linear rows from 0.
    if (run_case({"global causal", 128, 16, 2, 512, 0, 0, 0}) != 0) return 1;
    std::printf("gufo_attn_parity: PASS\n");
    return 0;
}
