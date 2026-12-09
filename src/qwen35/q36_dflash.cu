// src/qwen35/q36_dflash.cu - Talus (talus-next, lever 6): the DFlash2 drafter's kernels (see q36_dflash.hpp).
#include "q36_dflash.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/qwen35/q36_kernels.hpp"
#include "../prefill/wmma_gemm.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>

namespace talus::q36::dflash {
namespace {

constexpr int kRows = 8;      // the block (anchor + 7 masks)
constexpr int kRowsMax = 16;  // the longest block of the rows-aware attention (k_dfa_part_r): 2 row groups
constexpr int kChunk = 128;   // keys per attention block
constexpr int kTile = 32;     // keys per LDS tile

__device__ __forceinline__ void dfa_q8_put(float xi, void* q8, size_t i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    TqQ81* b = (TqQ81*) q8 + i / 32;
    b->qs[i % 32] = strata::kernels::q8_1_quant(xi, d, amax);
    if ((i & 31) == 0) b->ds = strata::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    const int w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int k = 0; k < nw; ++k) t += sh[k];
    return t;
}

__global__ void k_rms_rows(const float* x, const float* w, float* out, int n, float eps, void* q8 = nullptr) {
    __shared__ float sh[32];
    const size_t o0 = (size_t) blockIdx.x * n;
    const float* xr = x + o0;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / n + eps);
    float* o = out + o0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float xi = xr[i] * r * w[i];
        o[i] = xi;
        if (q8) dfa_q8_put(xi, q8, o0 + i);
    }
}

struct Ptr5 { const float* p[5]; };
__global__ void k_sum5_rms(Ptr5 ys, const float* w, float* out, int n, float eps, void* q8 = nullptr) {
    __shared__ float sh[32];
    const size_t o0 = (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = ys.p[0][o0 + i] + ys.p[1][o0 + i] + ys.p[2][o0 + i] + ys.p[3][o0 + i] + ys.p[4][o0 + i];
        out[o0 + i] = v;
        s += v * v;
    }
    s = block_sum(s, sh);
    const float r = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float xi = out[o0 + i] * r * w[i];
        out[o0 + i] = xi;
        if (q8) dfa_q8_put(xi, q8, o0 + i);
    }
}

__global__ void k_dyn_conv(const float* in, const float* dyn, const float* base, float* out, int n, int group, int side,
                           void* q8 = nullptr) {
    const int i = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const int ng = n / group, g = c / group;
    const float* d = dyn + (size_t) i * (4 * ng) + side * 2 * ng;
    const float* b = base + (size_t) side * 2 * n;
    float v = (b[c] + d[g]) * in[(size_t) i * n + c];
    if ((i & 7) != 0) v += (b[n + c] + d[ng + g]) * in[(size_t) (i - 1) * n + c];
    const size_t idx = (size_t) i * n + c;
    out[idx] = v;
    if (q8) dfa_q8_put(v, q8, idx);
}

/// one block per (head, row), hd threads
__global__ void k_qk_norm_rope(float* x, const float* w, int heads, int hd, const int32_t* pos, float theta, float eps) {
    __shared__ float sh[32];
    __shared__ float v[256];
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    float* xr = x + ((size_t) r * heads + h) * hd;
    const float a = xr[d];
    const float s = block_sum(a * a, sh);
    v[d] = a * rsqrtf(s / hd + eps) * w[d];
    __syncthreads();
    const int half = hd / 2, j = d < half ? d : d - half;
    const float p = (float) (*pos + r);
    const float th = p * powf(theta, -2.0f * (float) j / (float) hd);
    const float cs = cosf(th), sn = sinf(th);
    const float x0 = v[j], x1 = v[j + half];
    xr[d] = d < half ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
}

__global__ void k_kv_store(const float* k, const float* v, float* kring, float* vring, int width, const int32_t* pos, int ring) {
    const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const size_t cell = (size_t) ((*pos + r) % ring);
    kring[cell * width + i] = k[(size_t) r * width + i];
    vring[cell * width + i] = v[(size_t) r * width + i];
}

__global__ void k_kv_store_f16(const float* k, const float* v, __half* kring, __half* vring,
                               int k_width, int v_width, const int32_t* pos, int ring) {
    const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t cell = (size_t) ((*pos + r) % ring);
    if (i < k_width) kring[cell * k_width + i] = __float2half(k[(size_t) r * k_width + i]);
    if (i < v_width) vring[cell * v_width + i] = __float2half(v[(size_t) r * v_width + i]);
}

/// grid (heads_kv, chunks), 256 threads; 32 query vectors per KV head (8 rows x 4 heads: gq must be 4, hd 128)
__global__ void __launch_bounds__(256) k_dfa_part(const float* q, const float* kring, const float* vring, const int32_t* pos,
                                                  int heads, int heads_kv, int ring, int window, float scale, float* part) {
    constexpr int HD = 128, QV = 32;
    __shared__ float sq[QV][HD];
    __shared__ float sk[kTile][HD + 1];
    __shared__ float ss[QV][kChunk];
    const int g = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, gq = heads / heads_kv, nch = gridDim.y;
    const int P = *pos, lo = max(0, P - window + 1), hi = P + kRows - 1, k0 = lo + c * kChunk;
    float* acc = part + ((size_t) c * heads_kv + g) * QV * HD;
    float* pm = part + (size_t) nch * heads_kv * QV * HD + ((size_t) c * heads_kv + g) * QV;
    float* pl = pm + (size_t) nch * heads_kv * QV;
    if (k0 > hi) {
        if (tid < QV) { pm[tid] = -INFINITY; pl[tid] = 0.f; }
        return;
    }
    for (int idx = tid; idx < QV * HD; idx += 256) {
        const int qi = idx / HD, d = idx % HD, i = qi / gq, j = qi % gq;
        sq[qi][d] = q[((size_t) i * heads + g * gq + j) * HD + d] * scale;
    }
    for (int t = 0; t < kChunk / kTile; ++t) {
        __syncthreads();
        for (int idx = tid; idx < kTile * HD; idx += 256) {
            const int kk = idx / HD, d = idx % HD, kp = k0 + t * kTile + kk;
            sk[kk][d] = kp <= hi ? kring[((size_t) (kp % ring) * heads_kv + g) * HD + d] : 0.f;
        }
        __syncthreads();
        const int qi = tid >> 3, i = qi / gq;
        for (int m = 0; m < kTile / 8; ++m) {
            const int kk = (tid & 7) + 8 * m, kp = k0 + t * kTile + kk;
            float dot = 0.f;
#pragma unroll 8
            for (int d = 0; d < HD; ++d) dot += sq[qi][d] * sk[kk][d];
            const bool ok = kp <= hi && kp >= P + i - window + 1;
            ss[qi][t * kTile + kk] = ok ? dot : -INFINITY;
        }
    }
    __syncthreads();
    {   // per query vector: max and sum over the chunk (8 lanes per vector)
        const int qi = tid >> 3, l8 = tid & 7;
        float mx = -INFINITY;
        for (int k = l8; k < kChunk; k += 8) mx = fmaxf(mx, ss[qi][k]);
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
        float sum = 0.f;
        for (int k = l8; k < kChunk; k += 8) {
            const float p = mx == -INFINITY ? 0.f : expf(ss[qi][k] - mx);
            ss[qi][k] = p;
            sum += p;
        }
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
        if (l8 == 0) { pm[qi] = mx; pl[qi] = sum; }
    }
    const int d = tid % HD, qh = tid / HD;
    float a[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) a[r] = 0.f;
    for (int t = 0; t < kChunk / kTile; ++t) {
        __syncthreads();
        for (int idx = tid; idx < kTile * HD; idx += 256) {
            const int kk = idx / HD, dd = idx % HD, kp = k0 + t * kTile + kk;
            sk[kk][dd] = kp <= hi ? vring[((size_t) (kp % ring) * heads_kv + g) * HD + dd] : 0.f;
        }
        __syncthreads();
        for (int kk = 0; kk < kTile; ++kk) {
            const float v = sk[kk][d];
#pragma unroll
            for (int r = 0; r < 16; ++r) a[r] += ss[qh * 16 + r][t * kTile + kk] * v;
        }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[(size_t) (qh * 16 + r) * HD + d] = a[r];
}

/// grid (heads, 8 rows), hd threads: the chunks' partials merged
__global__ void k_dfa_merge(const float* part, int heads, int heads_kv, int nch, float* out) {
    constexpr int HD = 128, QV = 32;
    const int h = blockIdx.x, i = blockIdx.y, d = threadIdx.x, gq = heads / heads_kv, g = h / gq, qi = i * gq + h % gq;
    const float* pm = part + (size_t) nch * heads_kv * QV * HD;
    const float* pl = pm + (size_t) nch * heads_kv * QV;
    float M = -INFINITY;
    for (int c = 0; c < nch; ++c) M = fmaxf(M, pm[((size_t) c * heads_kv + g) * QV + qi]);
    float L = 0.f, o = 0.f;
    for (int c = 0; c < nch; ++c) {
        const size_t mi = ((size_t) c * heads_kv + g) * QV + qi;
        if (pm[mi] == -INFINITY) continue;
        const float e = expf(pm[mi] - M);
        L += pl[mi] * e;
        o += part[(((size_t) c * heads_kv + g) * QV + qi) * HD + d] * e;
    }
    out[((size_t) i * heads + h) * HD + d] = L > 0.f ? o / L : 0.f;
}

/// k_dfa_part for a block of `rows` rows (9 .. 16; 8 gives the same partials as k_dfa_part).  grid (heads_kv,
/// chunks, row groups), 256 threads.  A row group is 8 rows x 4 heads = the 32 query vectors of k_dfa_part, so the
/// LDS use is the same; block rows past `rows` in the last group read no query and see no key.  The partials of
/// (row group, chunk, KV head) sit at slot (rg * chunks + c) * heads_kv + g.
__global__ void __launch_bounds__(256) k_dfa_part_r(const float* q, const float* kring, const float* vring,
                                                    const int32_t* pos, int heads, int heads_kv, int ring, int window,
                                                    float scale, int rows, int causal, float* part) {
    constexpr int HD = 128, QV = 32;
    __shared__ float sq[QV][HD];
    __shared__ float sk[kTile][HD + 1];
    __shared__ float ss[QV][kChunk];
    const int g = blockIdx.x, c = blockIdx.y, rg = blockIdx.z, tid = threadIdx.x, gq = heads / heads_kv;
    const int rgrp = QV / gq;
    const int nch = gridDim.y, r0 = rg * rgrp;
    const int P = *pos, lo = max(0, P - window + 1), hi = P + rows - 1, k0 = lo + c * kChunk;
    const size_t slot = ((size_t) rg * nch + c) * heads_kv + g, nslot = (size_t) gridDim.z * nch * heads_kv;
    float* acc = part + slot * QV * HD;
    float* pm = part + nslot * QV * HD + slot * QV;
    float* pl = pm + nslot * QV;
    if (k0 > hi) {
        if (tid < QV) { pm[tid] = -INFINITY; pl[tid] = 0.f; }
        return;
    }
    for (int idx = tid; idx < QV * HD; idx += 256) {
        const int qi = idx / HD, d = idx % HD, i = r0 + qi / gq, j = qi % gq;
        sq[qi][d] = i < rows ? q[((size_t) i * heads + g * gq + j) * HD + d] * scale : 0.f;
    }
    for (int t = 0; t < kChunk / kTile; ++t) {
        __syncthreads();
        for (int idx = tid; idx < kTile * HD; idx += 256) {
            const int kk = idx / HD, d = idx % HD, kp = k0 + t * kTile + kk;
            sk[kk][d] = kp <= hi ? kring[((size_t) (kp % ring) * heads_kv + g) * HD + d] : 0.f;
        }
        __syncthreads();
        const int qi = tid >> 3, i = r0 + qi / gq;
        const int k_hi = causal ? (P + i) : hi;
        for (int m = 0; m < kTile / 8; ++m) {
            const int kk = (tid & 7) + 8 * m, kp = k0 + t * kTile + kk;
            float dot = 0.f;
#pragma unroll 8
            for (int d = 0; d < HD; ++d) dot += sq[qi][d] * sk[kk][d];
            const bool ok = i < rows && kp <= k_hi && kp >= P + i - window + 1;
            ss[qi][t * kTile + kk] = ok ? dot : -INFINITY;
        }
    }
    __syncthreads();
    {   // per query vector: max and sum over the chunk (8 lanes per vector)
        const int qi = tid >> 3, l8 = tid & 7;
        float mx = -INFINITY;
        for (int k = l8; k < kChunk; k += 8) mx = fmaxf(mx, ss[qi][k]);
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
        float sum = 0.f;
        for (int k = l8; k < kChunk; k += 8) {
            const float p = mx == -INFINITY ? 0.f : expf(ss[qi][k] - mx);
            ss[qi][k] = p;
            sum += p;
        }
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
        if (l8 == 0) { pm[qi] = mx; pl[qi] = sum; }
    }
    const int d = tid % HD, qh = tid / HD;
    float a[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) a[r] = 0.f;
    for (int t = 0; t < kChunk / kTile; ++t) {
        __syncthreads();
        for (int idx = tid; idx < kTile * HD; idx += 256) {
            const int kk = idx / HD, dd = idx % HD, kp = k0 + t * kTile + kk;
            sk[kk][dd] = kp <= hi ? vring[((size_t) (kp % ring) * heads_kv + g) * HD + dd] : 0.f;
        }
        __syncthreads();
        for (int kk = 0; kk < kTile; ++kk) {
            const float v = sk[kk][d];
#pragma unroll
            for (int r = 0; r < 16; ++r) a[r] += ss[qh * 16 + r][t * kTile + kk] * v;
        }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[(size_t) (qh * 16 + r) * HD + d] = a[r];
}

/// grid (heads, rows), hd threads: k_dfa_merge over the partials of k_dfa_part_r (`ngr` row groups)
__global__ void k_dfa_merge_r(const float* part, int heads, int heads_kv, int nch, int ngr, float* out) {
    constexpr int HD = 128, QV = 32;
    const int h = blockIdx.x, i = blockIdx.y, d = threadIdx.x, gq = heads / heads_kv, g = h / gq;
    const int rgrp = QV / gq;
    const int rg = i / rgrp, qi = (i % rgrp) * gq + h % gq;
    const size_t nslot = (size_t) ngr * nch * heads_kv;
    const float* pm = part + nslot * QV * HD;
    const float* pl = pm + nslot * QV;
    float M = -INFINITY;
    for (int c = 0; c < nch; ++c) M = fmaxf(M, pm[(((size_t) rg * nch + c) * heads_kv + g) * QV + qi]);
    float L = 0.f, o = 0.f;
    for (int c = 0; c < nch; ++c) {
        const size_t mi = (((size_t) rg * nch + c) * heads_kv + g) * QV + qi;
        if (pm[mi] == -INFINITY) continue;
        const float e = expf(pm[mi] - M);
        L += pl[mi] * e;
        o += part[mi * HD + d] * e;
    }
    out[((size_t) i * heads + h) * HD + d] = L > 0.f ? o / L : 0.f;
}

__global__ void k_swiglu(const float* g, const float* u, float* out, int64_t n, void* q8 = nullptr) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = g[i];
        const float xi = x / (1.f + expf(-x)) * u[i];
        out[i] = xi;
        if (q8) dfa_q8_put(xi, q8, (size_t) i);
    }
}
__global__ void k_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
__global__ void k_block_tokens(const int32_t* anchor, int32_t* out, int n, int32_t mask) {
    const int i = threadIdx.x;
    if (i < n) out[i] = i == 0 ? *anchor : mask;
}
__global__ void k_set(int32_t* p, int32_t v) { *p = v; }

/// grid rows - 1 (row = blockIdx.x + 1), 1024 threads: 16 rounds of a block argmax under the order (value desc,
/// index asc), each strictly after the last pick
__global__ void __launch_bounds__(1024) k_top16(const float* logits, int nv, int compact, const int32_t* map,
                                                int32_t* cand, float* unary) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ float pv;
    __shared__ int pi;
    const int r_dst = blockIdx.x + 1;
    const int r_src = compact ? blockIdx.x : r_dst;
    const float* l = logits + (size_t) r_src * nv;
    if (threadIdx.x == 0) { pv = INFINITY; pi = -1; }
    for (int k = 0; k < 16; ++k) {
        __syncthreads();
        const float lv = pv;
        const int li = pi;
        float v = -INFINITY;
        int id = 0x7fffffff;
        for (int i = threadIdx.x; i < nv; i += blockDim.x) {
            const float x = l[i];
            if (!(x < lv || (x == lv && i > li))) continue;
            if (x > v || (x == v && i < id)) { v = x; id = i; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(v, o, 32);
            const int oi = __shfl_xor(id, o, 32);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = v; bi[threadIdx.x >> 5] = id; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bvv = bv[0];
            int bii = bi[0];
            for (int w = 1; w < (int) (blockDim.x >> 5); ++w)
                if (bv[w] > bvv || (bv[w] == bvv && bi[w] < bii)) { bvv = bv[w]; bii = bi[w]; }
            pv = bvv;
            pi = bii;
            cand[r_dst * 16 + k] = bii < nv ? (map ? map[bii] : bii) : 0;
            unary[r_dst * 16 + k] = bvv;
        }
    }
}

/// value r (0 .. 255) of a 256-wide Q4_K row (one block: d, dmin, scales[12], qs[128])
__device__ __forceinline__ float q4k_at(const uint8_t* b, int r) {
    __half hd, hm;
    memcpy(&hd, b, 2);
    memcpy(&hm, b + 2, 2);
    const float d = __half2float(hd), dmin = __half2float(hm);
    const uint8_t* sc = b + 4;
    const uint8_t* qs = b + 16;
    const int g64 = r >> 6, w = r & 63, hi = w >= 32, l = w & 31, j = 2 * g64 + hi;
    int s, m;
    if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
    else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
    const int q = hi ? qs[g64 * 32 + l] >> 4 : qs[g64 * 32 + l] & 0xF;
    return d * (float) s * (float) q - dmin * (float) m;
}

__device__ __forceinline__ float u01_hash(uint64_t k) {
    k += 0x9E3779B97F4A7C15ull;
    k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ull;
    k = (k ^ (k >> 27)) * 0x94D049BB133111EBull;
    k ^= k >> 31;
    return ((float) (uint32_t) (k >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

/// one block of 256 (8 waves of 32)
__global__ void __launch_bounds__(256) k_select_chain(const int32_t* cand, const float* unary, const float* gate,
                                                      const uint8_t* pred, const uint8_t* succ, const int32_t* anchor,
                                                      int32_t* out, float* score, int n, float* qout = nullptr,
                                                      const float* tau_p = nullptr, const uint32_t* seed_p = nullptr,
                                                      const uint32_t* ctr_p = nullptr) {
    constexpr size_t kRowB = 144;
    __shared__ float cond[256];
    __shared__ float sc[16];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) prev = *anchor;
    for (int i = 1; i <= n; ++i) {
        __syncthreads();
        cond[tid] = q4k_at(pred + (size_t) prev * kRowB, tid) * gate[(size_t) i * 256 + tid];
        __syncthreads();
        for (int cc = 2 * w; cc < 2 * w + 2; ++cc) {
            const uint8_t* srow = succ + (size_t) cand[i * 16 + cc] * kRowB;
            float s = 0.f;
            for (int r = lane * 8; r < lane * 8 + 8; ++r) s += q4k_at(srow, r) * cond[r];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
            if (lane == 0) sc[cc] = s + unary[i * 16 + cc];
        }
        __syncthreads();
        if (tid == 0) {
            const float tau = tau_p ? *tau_p : 0.f;
            const float te = tau > 0.f ? tau : 1.f;
            int b = 0;
            for (int j = 1; j < 16; ++j)
                if (sc[j] > sc[b]) b = j;
            float z = 0.f;
            for (int j = 0; j < 16; ++j) z += expf((sc[j] - sc[b]) / te);
            if (score) score[i - 1] = 1.f / z;   // max_j q_i(j)
            if (qout)
                for (int j = 0; j < 16; ++j) qout[(i - 1) * 16 + j] = expf((sc[j] - sc[b]) / te) / z;
            if (tau > 0.f) {   // a draw from q_i: Gumbel-max over score / tau
                const uint64_t base = ((uint64_t) *seed_p << 32) ^ ((uint64_t) *ctr_p * 64 + 32 + (uint64_t) i) * 0xD6E8FEB86659FD93ull;
                float bv = -INFINITY;
                for (int j = 0; j < 16; ++j) {
                    const float v = sc[j] / tau - logf(-logf(u01_hash(base + (uint64_t) j * 0x9E3779B97F4A7C15ull)));
                    if (v > bv) { bv = v; b = j; }
                }
            }
            out[i - 1] = cand[i * 16 + b];
            prev = cand[i * 16 + b];
        }
    }
}

__global__ void __launch_bounds__(256) k_dequant_q4k_f16(const uint8_t* __restrict__ q4k, uint16_t* __restrict__ out,
                                                         int n_in, int n_out) {
    constexpr size_t kBlkB = 144;
    const int row = blockIdx.y;
    const int blk = blockIdx.x;
    const int r = threadIdx.x;
    if (row >= n_out) return;
    const int nblk = n_in >> 8;
    const uint8_t* b = q4k + ((size_t) row * nblk + blk) * kBlkB;
    const float v = q4k_at(b, r);
    const __half h = __float2half(v);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    out[(size_t) row * n_in + (size_t) blk * 256 + r] = bits;
}

__global__ void __launch_bounds__(256) k_f32_to_f16(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                                    int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const __half h = __float2half(src[i]);
        uint16_t bits;
        memcpy(&bits, &h, 2);
        dst[i] = bits;
    }
}

// ---------- Fast Q2 tiled WMMA head + exact Q6_K/Q8_0 rescore + 1-pass Q4_K/Q6_K WMMA + 2-stage top16 ----------

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define DFLASH_RDNA_WMMA_I8 1
#else
#define DFLASH_RDNA_WMMA_I8 0
#endif

using df_v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using df_v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;
using df_v8u16 = __attribute__((__vector_size__(8 * sizeof(unsigned short)))) unsigned short;

// 16-row tiled Q2 layout per (blk16, superblock) = 1344 bytes (16 * 84 B):
//   [0..1023]   qs[2 halves][16 rows][32 B]: for half n (0..1), row r (0..15), byte p (0..15) holds
//               4 x 2-bit codes for j=0..3 at elem n*128 + j*32 + p; byte 16+p holds j=0..3 at +16+p.
//   [1024..1279] scales[2 halves][16 rows][8 B]: low 4b = sc (0..15), high 4b = mn (0..15) per 16-elem sub-block.
//   [1280..1343] dm[16 rows][4 B]: __half2 (d, dmin).
// All 16 lanes of a half-warp load 512 contiguous bytes per half.

__device__ __forceinline__ float q6k_at(const uint8_t* blk, int r) {
    const int ip = r >> 7, rem = r & 127, qgrp = rem >> 5, il = rem & 31, sb = r >> 4;
    const uint8_t ql = blk[64 * ip + ((qgrp & 1) ? 32 : 0) + il];
    const uint8_t qh = blk[128 + 32 * ip + il];
    const int8_t sc = reinterpret_cast<const int8_t*>(blk + 192)[sb];
    __half hd;
    memcpy(&hd, blk + 208, 2);
    const int q = (int)(((ql >> (qgrp >= 2 ? 4 : 0)) & 0xF) | (((qh >> (2 * qgrp)) & 3) << 4)) - 32;
    return __half2float(hd) * (float) sc * (float) q;
}

__device__ __forceinline__ float q80_at256(const uint8_t* blk256, int r) {
    const uint8_t* b = blk256 + (r >> 5) * 34;
    __half hd;
    memcpy(&hd, b, 2);
    const int8_t q = reinterpret_cast<const int8_t*>(b + 2)[r & 31];
    return __half2float(hd) * (float) q;
}

__device__ __forceinline__ float q40_at256(const uint8_t* blk256, int r) {
    const uint8_t* b = blk256 + (r >> 5) * 18;
    __half hd;
    memcpy(&hd, b, 2);
    const int k = r & 31;
    const uint8_t byte = b[2 + (k & 15)];
    const int q = (int)(k < 16 ? (byte & 0xF) : (byte >> 4)) - 8;
    return __half2float(hd) * (float) q;
}

__global__ void __launch_bounds__(256) k_quant_head_q2(const uint8_t* __restrict__ src, int src_type,
                                                       uint8_t* __restrict__ dst, int n_in, int n_out) {
    const int row = blockIdx.y;
    const int blk = blockIdx.x;
    const int r = threadIdx.x;
    if (row >= n_out) return;
    const int nblk = n_in >> 8;
    const size_t sb_idx = (size_t) row * nblk + blk;

    float val = 0.f;
    if (src_type == 14) {
        val = q6k_at(src + sb_idx * 210, r);
    } else if (src_type == 8) {
        val = q80_at256(src + sb_idx * (8 * 34), r);
    } else if (src_type == 12) {
        val = q4k_at(src + sb_idx * 144, r);
    } else if (src_type == 2) {
        val = q40_at256(src + sb_idx * (8 * 18), r);
    }

    const int sb = r >> 4;
    const int k = r & 15;
    float mn = val, mx = val;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor(mn, o, 32));
        mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    }
    mn = fminf(mn, 0.f);
    const float sc_f = (mx - mn) * (1.f / 3.f);
    const float mn_f = -mn;

    __shared__ float sh_sc[16];
    __shared__ float sh_mn[16];
    __shared__ uint8_t sh_q[256];
    if (k == 0) {
        sh_sc[sb] = sc_f;
        sh_mn[sb] = mn_f;
    }
    __syncthreads();

    float max_sc = sh_sc[0], max_mn = sh_mn[0];
#pragma unroll
    for (int j = 1; j < 16; ++j) {
        max_sc = fmaxf(max_sc, sh_sc[j]);
        max_mn = fmaxf(max_mn, sh_mn[j]);
    }
    const float d = max_sc * (1.f / 15.f);
    const float dmin = max_mn * (1.f / 15.f);
    const int sc_q = d > 0.f ? min(15, max(0, (int) rintf(sc_f / d))) : 0;
    const int mn_q = dmin > 0.f ? min(15, max(0, (int) rintf(mn_f / dmin))) : 0;
    const float eff_d = d * (float) sc_q;
    const float eff_m = dmin * (float) mn_q;
    sh_q[r] = (uint8_t) (eff_d > 0.f ? min(3, max(0, (int) rintf((val + eff_m) / eff_d))) : 0);
    __syncthreads();

    const int blk16 = row >> 4;
    const int r16 = row & 15;
    uint8_t* tile = dst + ((size_t) blk16 * nblk + blk) * (16 * 84);
    // Pack 64 bytes (2 halves x 32 bytes): byte [n*32 + p] holds j=0..3 at n*128 + j*32 + p.
    if (r < 64) {
        const int n = r >> 5;
        const int p = r & 31;
        const int base = n * 128 + p;
        const uint8_t packed = (uint8_t) ((sh_q[base] & 3) | ((sh_q[base + 32] & 3) << 2) |
                                          ((sh_q[base + 64] & 3) << 4) | ((sh_q[base + 96] & 3) << 6));
        tile[n * 512 + r16 * 32 + p] = packed;
    }
    if (k == 0) {
        const int n = sb >> 3;
        const int s = sb & 7;
        tile[1024 + n * 128 + r16 * 8 + s] = (uint8_t) ((sc_q & 0xF) | ((mn_q & 0xF) << 4));
    }
    if (r == 0) {
        const __half2 dm = __halves2half2(__float2half(d), __float2half(dmin));
        memcpy(tile + 1280 + r16 * 4, &dm, 4);
    }
}

#if DFLASH_RDNA_WMMA_I8
__device__ __forceinline__ df_v4i q2_scaled(df_v4i x, int sc) {
    const df_v8u16 m = {
        (unsigned short) sc, (unsigned short) sc, (unsigned short) sc, (unsigned short) sc,
        (unsigned short) sc, (unsigned short) sc, (unsigned short) sc, (unsigned short) sc,
    };
    return __builtin_bit_cast(df_v4i, __builtin_bit_cast(df_v8u16, x) * m);
}
#endif

// 1 block = 4 waves (128 threads), 64 output rows (16 per wave) x (NTILES * 16) columns (up to 32).
// Stages 1 half-superblock (4 x 32-elem blocks) of x_q8 + precomputed 16-elem sums into LDS once for all 4 waves.
template <int NTILES, int MAX_I>
__global__ void __launch_bounds__(128) k_gemv_q2_head_wmma(const uint8_t* __restrict__ w,
                                                           const TqQ81* __restrict__ x_q8, float* __restrict__ y,
                                                           int n_in, int n_out, int ncols) {
#if DFLASH_RDNA_WMMA_I8
    constexpr int MAX_C = NTILES * 16;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int blk16 = (int) blockIdx.x * 4 + wave;
    const int row = blk16 * 16 + r16;
    const int nblk = n_in >> 8;
    const int x_stride = n_in >> 5;

    __shared__ int s_x[4][MAX_C][8];
    __shared__ float s_xd[4][MAX_C];
    __shared__ float s_xs0[4][MAX_C];
    __shared__ float s_xs1[4][MAX_C];

    float acc[NTILES][MAX_I];
#pragma unroll
    for (int t = 0; t < NTILES; ++t)
#pragma unroll
        for (int i = 0; i < MAX_I; ++i) acc[t][i] = 0.f;

    const df_v8i zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const int mask = 0x03030303;
    const bool row_ok = row < n_out;

    for (int u = 0; u < nblk * 2; ++u) {
        const int sbk = u >> 1;
        const int n = u & 1;
        const int b0 = sbk * 8 + n * 4;
        // Stage 4 x MAX_C TqQ81 blocks into LDS (128 threads -> 1 thread per (j, col) for NTILES=2, 2x for NTILES=1).
        for (int idx = tid; idx < 4 * MAX_C; idx += 128) {
            const int j = idx / MAX_C;
            const int c = idx % MAX_C;
            if (c < ncols) {
                const TqQ81& xb = x_q8[(size_t) c * x_stride + b0 + j];
                const int* x32 = reinterpret_cast<const int*>(xb.qs);
                int sum0 = 0, sum1 = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int v0 = x32[k];
                    const int v1 = x32[4 + k];
                    s_x[j][c][k] = v0;
                    s_x[j][c][4 + k] = v1;
                    sum0 = STRATA_DP4A(0x01010101, v0, sum0);
                    sum1 = STRATA_DP4A(0x01010101, v1, sum1);
                }
                const float xd = __low2float(xb.ds);
                s_xd[j][c] = xd;
                s_xs0[j][c] = xd * (float) sum0;
                s_xs1[j][c] = xd * (float) sum1;
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) s_x[j][c][k] = 0;
                s_xd[j][c] = 0.f;
                s_xs0[j][c] = 0.f;
                s_xs1[j][c] = 0.f;
            }
        }
        __syncthreads();

        if (row_ok) {
            const uint8_t* tile = w + ((size_t) blk16 * nblk + sbk) * (16 * 84);
            const df_v4i q0 = *reinterpret_cast<const df_v4i*>(tile + n * 512 + r16 * 32);
            const df_v4i q1 = *reinterpret_cast<const df_v4i*>(tile + n * 512 + r16 * 32 + 16);
            const int2 sc2 = *reinterpret_cast<const int2*>(tile + 1024 + n * 128 + r16 * 8);
            __half2 dm;
            memcpy(&dm, tile + 1280 + r16 * 4, 4);
            const float d = __low2float(dm);
            const float dmin = __high2float(dm);

            // Keep rolled for NTILES > 1 so clang does not blow VGPRs and drop occupancy.
            #pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const int sw = (j < 2) ? sc2.x : sc2.y;
                const int sc0 = (sw >> (16 * (j & 1))) & 0xFF;
                const int sc1 = (sw >> (16 * (j & 1) + 8)) & 0xFF;
                const float m0 = dmin * (float) (sc0 >> 4);
                const float m1 = dmin * (float) (sc1 >> 4);
                const df_v4i q0s = {(q0[0] >> (2 * j)) & mask, (q0[1] >> (2 * j)) & mask,
                                    (q0[2] >> (2 * j)) & mask, (q0[3] >> (2 * j)) & mask};
                const df_v4i q1s = {(q1[0] >> (2 * j)) & mask, (q1[1] >> (2 * j)) & mask,
                                    (q1[2] >> (2 * j)) & mask, (q1[3] >> (2 * j)) & mask};
                const df_v4i w0 = q2_scaled(q0s, sc0 & 15);
                const df_v4i w1 = q2_scaled(q1s, sc1 & 15);
#pragma unroll
                for (int t = 0; t < NTILES; ++t) {
                    const int col = t * 16 + r16;
                    const df_v4i a0 = {s_x[j][col][0], s_x[j][col][1], s_x[j][col][2], s_x[j][col][3]};
                    const df_v4i a1 = {s_x[j][col][4], s_x[j][col][5], s_x[j][col][6], s_x[j][col][7]};
                    df_v8i c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0, zero8, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1, c, false);
#pragma unroll
                    for (int i = 0; i < MAX_I; ++i) {
                        const int oc = t * 16 + 2 * i + half;
                        acc[t][i] += d * s_xd[j][oc] * (float) c[i] - (m0 * s_xs0[j][oc] + m1 * s_xs1[j][oc]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
#pragma unroll
            for (int i = 0; i < MAX_I; ++i) {
                const int oc = t * 16 + 2 * i + half;
                if (oc < ncols) y[(size_t) oc * n_out + row] = acc[t][i];
            }
        }
    }
#else
    (void) w; (void) x_q8; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

// 1 block = 4 waves (128 threads) splitting K superblocks over 16 output rows (high CU saturation on 2048/6144).
template <int NTILES, int MAX_I>
__global__ void __launch_bounds__(128) k_gemv_q4k_wmma(const uint8_t* __restrict__ w,
                                                       const TqQ81* __restrict__ x_q8, float* __restrict__ y,
                                                       int n_in, int n_out, int ncols) {
#if DFLASH_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int row = row0 + r16;
    const int nblk = n_in >> 8;
    const int x_stride = n_in >> 5;
    const bool row_ok = row < n_out;

    float acc[NTILES][MAX_I];
#pragma unroll
    for (int t = 0; t < NTILES; ++t)
#pragma unroll
        for (int i = 0; i < MAX_I; ++i) acc[t][i] = 0.f;

    const df_v8i zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint8_t* wrow = row_ok ? (w + (size_t) row * nblk * 144) : w;

    for (int b = wave; b < nblk; b += 4) {
        const uint8_t* blk = wrow + (size_t) b * 144;
        __half2 dm;
        memcpy(&dm, blk, 4);
        const float d = __low2float(dm);
        const float dmin = __high2float(dm);
        const uint8_t* sc_ptr = blk + 4;

        #pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const df_v4i p0 = *reinterpret_cast<const df_v4i*>(blk + 16 + g * 32);
            const df_v4i p1 = *reinterpret_cast<const df_v4i*>(blk + 16 + g * 32 + 16);
            const df_v4i wl0 = {p0[0] & 0x0F0F0F0F, p0[1] & 0x0F0F0F0F, p0[2] & 0x0F0F0F0F, p0[3] & 0x0F0F0F0F};
            const df_v4i wl1 = {p1[0] & 0x0F0F0F0F, p1[1] & 0x0F0F0F0F, p1[2] & 0x0F0F0F0F, p1[3] & 0x0F0F0F0F};
            const df_v4i wh0 = {(p0[0] >> 4) & 0x0F0F0F0F, (p0[1] >> 4) & 0x0F0F0F0F,
                                (p0[2] >> 4) & 0x0F0F0F0F, (p0[3] >> 4) & 0x0F0F0F0F};
            const df_v4i wh1 = {(p1[0] >> 4) & 0x0F0F0F0F, (p1[1] >> 4) & 0x0F0F0F0F,
                                (p1[2] >> 4) & 0x0F0F0F0F, (p1[3] >> 4) & 0x0F0F0F0F};
            const int sb0 = 2 * g;
            const int sb1 = sb0 + 1;
            int sc0, mn0, sc1, mn1;
            if (sb0 < 4) {
                sc0 = sc_ptr[sb0] & 63; mn0 = sc_ptr[sb0 + 4] & 63;
                sc1 = sc_ptr[sb1] & 63; mn1 = sc_ptr[sb1 + 4] & 63;
            } else {
                sc0 = (sc_ptr[sb0 + 4] & 0xF) | ((sc_ptr[sb0 - 4] >> 6) << 4);
                mn0 = (sc_ptr[sb0 + 4] >> 4) | ((sc_ptr[sb0] >> 6) << 4);
                sc1 = (sc_ptr[sb1 + 4] & 0xF) | ((sc_ptr[sb1 - 4] >> 6) << 4);
                mn1 = (sc_ptr[sb1 + 4] >> 4) | ((sc_ptr[sb1] >> 6) << 4);
            }
            const float d0 = d * (float) sc0, m0 = dmin * (float) mn0;
            const float d1 = d * (float) sc1, m1 = dmin * (float) mn1;
#pragma unroll
            for (int t = 0; t < NTILES; ++t) {
                const int col = t * 16 + r16;
                // Sub-block 2*g (low nibbles)
                df_v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
                float xd = 0.f, xs = 0.f;
                if (col < ncols) {
                    const TqQ81& xb = x_q8[(size_t) col * x_stride + b * 8 + sb0];
                    const int* x32 = reinterpret_cast<const int*>(xb.qs);
                    a0 = {x32[0], x32[1], x32[2], x32[3]};
                    a1 = {x32[4], x32[5], x32[6], x32[7]};
                    xd = __low2float(xb.ds);
                    xs = __high2float(xb.ds);
                }
                df_v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, wl0, zero8, false);
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, wl1, c0, false);
#pragma unroll
                for (int i = 0; i < MAX_I; ++i) {
                    const int src_l = 2 * i + half;
                    const float xdi = __shfl(xd, src_l, 32);
                    const float xsi = __shfl(xs, src_l, 32);
                    acc[t][i] += d0 * xdi * (float) c0[i] - m0 * xsi;
                }
                // Sub-block 2*g + 1 (high nibbles)
                a0 = {0, 0, 0, 0}; a1 = {0, 0, 0, 0}; xd = 0.f; xs = 0.f;
                if (col < ncols) {
                    const TqQ81& xb = x_q8[(size_t) col * x_stride + b * 8 + sb1];
                    const int* x32 = reinterpret_cast<const int*>(xb.qs);
                    a0 = {x32[0], x32[1], x32[2], x32[3]};
                    a1 = {x32[4], x32[5], x32[6], x32[7]};
                    xd = __low2float(xb.ds);
                    xs = __high2float(xb.ds);
                }
                df_v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, wh0, zero8, false);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, wh1, c1, false);
#pragma unroll
                for (int i = 0; i < MAX_I; ++i) {
                    const int src_l = 2 * i + half;
                    const float xdi = __shfl(xd, src_l, 32);
                    const float xsi = __shfl(xs, src_l, 32);
                    acc[t][i] += d1 * xdi * (float) c1[i] - m1 * xsi;
                }
            }
        }
    }

    constexpr int RPT = MAX_I * 2;
    __shared__ float red[4][NTILES][RPT][16];
#pragma unroll
    for (int t = 0; t < NTILES; ++t)
#pragma unroll
        for (int i = 0; i < MAX_I; ++i) red[wave][t][2 * i + half][r16] = acc[t][i];
    __syncthreads();
    for (int e = tid; e < NTILES * RPT * 16; e += 128) {
        const int t = e / (RPT * 16);
        const int tr = (e / 16) % RPT;
        const int c = e & 15;
        const int oc = t * 16 + tr;
        if (oc < ncols && row0 + c < n_out) {
            y[(size_t) oc * n_out + row0 + c] =
                red[0][t][tr][c] + red[1][t][tr][c] + red[2][t][tr][c] + red[3][t][tr][c];
        }
    }
#else
    (void) w; (void) x_q8; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

template <int NTILES, int MAX_I>
__global__ void __launch_bounds__(128) k_gemv_q6k_wmma(const uint8_t* __restrict__ w,
                                                       const TqQ81* __restrict__ x_q8, float* __restrict__ y,
                                                       int n_in, int n_out, int ncols) {
#if DFLASH_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int row = row0 + r16;
    const int nblk = n_in >> 8;
    const int x_stride = n_in >> 5;
    const bool row_ok = row < n_out;

    float acc[NTILES][MAX_I];
#pragma unroll
    for (int t = 0; t < NTILES; ++t)
#pragma unroll
        for (int i = 0; i < MAX_I; ++i) acc[t][i] = 0.f;

    const df_v8i zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint8_t* wrow = row_ok ? (w + (size_t) row * nblk * 210) : w;

    for (int b = wave; b < nblk; b += 4) {
        const uint8_t* blk = wrow + (size_t) b * 210;
        __half hd;
        memcpy(&hd, blk + 208, 2);
        const float d = __half2float(hd);
        const int8_t* sc_ptr = reinterpret_cast<const int8_t*>(blk + 192);

        for (int j = 0; j < 8; ++j) {
            const int ip = j >> 2;
            const int qgrp = j & 3;
            const int ql_off = 64 * ip + ((qgrp & 1) ? 32 : 0);
            const int qh_off = 128 + 32 * ip;
            const int ql_sh = (qgrp >= 2) ? 4 : 0;
            const int qh_sh = 2 * qgrp;
            df_v4i w0, w1;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t u0 = 0u, u1 = 0u;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int il0 = k * 4 + m;
                    const int8_t v0 = (int8_t) ((((blk[ql_off + il0] >> ql_sh) & 0xF) |
                                                 (((blk[qh_off + il0] >> qh_sh) & 3) << 4)) - 32);
                    u0 |= ((uint32_t) (uint8_t) v0) << (8 * m);
                    const int il1 = 16 + il0;
                    const int8_t v1 = (int8_t) ((((blk[ql_off + il1] >> ql_sh) & 0xF) |
                                                 (((blk[qh_off + il1] >> qh_sh) & 3) << 4)) - 32);
                    u1 |= ((uint32_t) (uint8_t) v1) << (8 * m);
                }
                w0[k] = (int) u0;
                w1[k] = (int) u1;
            }
            const float d0 = d * (float) sc_ptr[2 * j];
            const float d1 = d * (float) sc_ptr[2 * j + 1];
#pragma unroll
            for (int t = 0; t < NTILES; ++t) {
                const int col = t * 16 + r16;
                df_v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
                float xd = 0.f;
                if (col < ncols) {
                    const TqQ81& xb = x_q8[(size_t) col * x_stride + b * 8 + j];
                    const int* x32 = reinterpret_cast<const int*>(xb.qs);
                    a0 = {x32[0], x32[1], x32[2], x32[3]};
                    a1 = {x32[4], x32[5], x32[6], x32[7]};
                    xd = __low2float(xb.ds);
                }
                const df_v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0, zero8, false);
                const df_v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1, zero8, false);
#pragma unroll
                for (int i = 0; i < MAX_I; ++i) {
                    const float xdi = __shfl(xd, 2 * i + half, 32);
                    acc[t][i] += xdi * (d0 * (float) c0[i] + d1 * (float) c1[i]);
                }
            }
        }
    }

    constexpr int RPT = MAX_I * 2;
    __shared__ float red[4][NTILES][RPT][16];
#pragma unroll
    for (int t = 0; t < NTILES; ++t)
#pragma unroll
        for (int i = 0; i < MAX_I; ++i) red[wave][t][2 * i + half][r16] = acc[t][i];
    __syncthreads();
    for (int e = tid; e < NTILES * RPT * 16; e += 128) {
        const int t = e / (RPT * 16);
        const int tr = (e / 16) % RPT;
        const int c = e & 15;
        const int oc = t * 16 + tr;
        if (oc < ncols && row0 + c < n_out) {
            y[(size_t) oc * n_out + row0 + c] =
                red[0][t][tr][c] + red[1][t][tr][c] + red[2][t][tr][c] + red[3][t][tr][c];
        }
    }
#else
    (void) w; (void) x_q8; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

#if !defined(STRATA_USE_HIP)
// Non-RDNA3 fallback for Q2 tiled head
__global__ void __launch_bounds__(128) k_gemv_q2_head_fallback(const uint8_t* __restrict__ w,
                                                               const TqQ81* __restrict__ x_q8, float* __restrict__ y,
                                                               int n_in, int n_out, int ncols) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = (int) blockIdx.x * 4 + warp;
    if (row >= n_out) return;
    const int nblk = n_in >> 8, x_stride = n_in >> 5;
    const int blk16 = row >> 4, r16 = row & 15;
    for (int c = 0; c < ncols; ++c) {
        float acc = 0.f;
        for (int b = 0; b < nblk; ++b) {
            const uint8_t* tile = w + ((size_t) blk16 * nblk + b) * (16 * 84);
            __half2 dm; memcpy(&dm, tile + 1280 + r16 * 4, 4);
            const float d = __low2float(dm), dmin = __high2float(dm);
            for (int n = 0; n < 2; ++n) {
                for (int j = 0; j < 4; ++j) {
                    const uint8_t sb0 = tile[1024 + n * 128 + r16 * 8 + 2 * j];
                    const uint8_t sb1 = tile[1024 + n * 128 + r16 * 8 + 2 * j + 1];
                    const TqQ81& xb = x_q8[(size_t) c * x_stride + b * 8 + n * 4 + j];
                    const uint8_t q = (tile[n * 512 + r16 * 32 + lane] >> (2 * j)) & 3;
                    const uint8_t sbyte = lane < 16 ? sb0 : sb1;
                    const float wv = d * (float) (sbyte & 0xF) * (float) q - dmin * (float) (sbyte >> 4);
                    acc += wv * __low2float(xb.ds) * (float) xb.qs[lane];
                }
            }
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 32);
        if (lane == 0) y[(size_t) c * n_out + row] = acc;
    }
}
#endif

constexpr int kShortK = 32;

/// Stage 1 of parallel top-K: grid (S, total_rows), 256 threads.
/// Computes exact top-32 (val desc, idx asc) of each slice in 1 global read + L1-resident filter.
__global__ void __launch_bounds__(256) k_top32_part(const float* __restrict__ logits, int nv, int S,
                                                    float* __restrict__ out_v, int32_t* __restrict__ out_i) {
    const int s = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int chunk = (nv + S - 1) / S;
    const int start = s * chunk;
    const int end = min(nv, start + chunk);
    const float* l = logits + (size_t) row * nv;

    __shared__ float tmax[256];
    __shared__ float cv[256];
    __shared__ int32_t ci[256];
    __shared__ int cnt;
    __shared__ float bv[8];
    __shared__ int bi[8];
    __shared__ float thresh;
    __shared__ float pv;
    __shared__ int pi;

    float my_max = -INFINITY;
    for (int i = start + tid; i < end; i += 256) {
        const float x = l[i];
        if (x > my_max) my_max = x;
    }
    tmax[tid] = my_max;
    if (tid == 0) {
        cnt = 0;
        pv = INFINITY;
        pi = -1;
    }
    __syncthreads();

    // Find the 32nd-largest of the 256 thread-local maxima (guaranteed lower bound on slice's 32nd largest).
    for (int k = 0; k < kShortK; ++k) {
        const float lv = pv;
        const int li = pi;
        float v = tmax[tid];
        int id = tid;
        if (!(v < lv || (v == lv && id > li))) {
            v = -INFINITY;
            id = 0x7fffffff;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(v, o, 32);
            const int oi = __shfl_xor(id, o, 32);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if ((tid & 31) == 0) {
            bv[tid >> 5] = v;
            bi[tid >> 5] = id;
        }
        __syncthreads();
        if (tid == 0) {
            float bvv = bv[0];
            int bii = bi[0];
            for (int w = 1; w < 8; ++w) {
                if (bv[w] > bvv || (bv[w] == bvv && bi[w] < bii)) {
                    bvv = bv[w];
                    bii = bi[w];
                }
            }
            pv = bvv;
            pi = bii;
            if (k == kShortK - 1) thresh = bvv;
        }
        __syncthreads();
    }

    const float th = thresh;
    for (int i = start + tid; i < end; i += 256) {
        const float x = l[i];
        if (x >= th) {
            const int pos = atomicAdd(&cnt, 1);
            if (pos < 256) {
                cv[pos] = x;
                ci[pos] = i;
            }
        }
    }
    if (tid == 0) {
        pv = INFINITY;
        pi = -1;
    }
    __syncthreads();

    const int n_cand = cnt;
    const size_t base = ((size_t) row * S + s) * kShortK;
    if (n_cand <= 256) {
        for (int k = 0; k < kShortK; ++k) {
            const float lv = pv;
            const int li = pi;
            float v = -INFINITY;
            int id = 0x7fffffff;
            if (tid < n_cand) {
                const float x = cv[tid];
                const int idx = ci[tid];
                if (x < lv || (x == lv && idx > li)) {
                    v = x;
                    id = idx;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(v, o, 32);
                const int oi = __shfl_xor(id, o, 32);
                if (ov > v || (ov == v && oi < id)) {
                    v = ov;
                    id = oi;
                }
            }
            if ((tid & 31) == 0) {
                bv[tid >> 5] = v;
                bi[tid >> 5] = id;
            }
            __syncthreads();
            if (tid == 0) {
                float bvv = bv[0];
                int bii = bi[0];
                for (int w = 1; w < 8; ++w) {
                    if (bv[w] > bvv || (bv[w] == bvv && bi[w] < bii)) {
                        bvv = bv[w];
                        bii = bi[w];
                    }
                }
                pv = bvv;
                pi = bii;
                out_v[base + k] = bvv;
                out_i[base + k] = bii < nv ? bii : -1;
            }
            __syncthreads();
        }
    } else {
        // Exact fallback when ties overflow LDS candidate buffer.
        for (int k = 0; k < kShortK; ++k) {
            const float lv = pv;
            const int li = pi;
            float v = -INFINITY;
            int id = 0x7fffffff;
            for (int i = start + tid; i < end; i += 256) {
                const float x = l[i];
                if (!(x < lv || (x == lv && i > li))) continue;
                if (x > v || (x == v && i < id)) {
                    v = x;
                    id = i;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(v, o, 32);
                const int oi = __shfl_xor(id, o, 32);
                if (ov > v || (ov == v && oi < id)) {
                    v = ov;
                    id = oi;
                }
            }
            if ((tid & 31) == 0) {
                bv[tid >> 5] = v;
                bi[tid >> 5] = id;
            }
            __syncthreads();
            if (tid == 0) {
                float bvv = bv[0];
                int bii = bi[0];
                for (int w = 1; w < 8; ++w) {
                    if (bv[w] > bvv || (bv[w] == bvv && bi[w] < bii)) {
                        bvv = bv[w];
                        bii = bi[w];
                    }
                }
                pv = bvv;
                pi = bii;
                out_v[base + k] = bvv;
                out_i[base + k] = bii < nv ? bii : -1;
            }
            __syncthreads();
        }
    }
}

/// Stage 2: merge S * 32 shortlist candidates per row -> optional exact Q6_K/Q8_0 rescore of top-32 -> exact top-16.
__global__ void __launch_bounds__(256) k_top32_merge_rescore(const float* __restrict__ part_v,
                                                             const int32_t* __restrict__ part_i, int nv, int S, int b1,
                                                             const int32_t* __restrict__ map,
                                                             const uint8_t* __restrict__ exact_head,
                                                             int exact_head_type, const TqQ81* __restrict__ x_q8,
                                                             int n_in, int32_t* __restrict__ cand,
                                                             float* __restrict__ unary) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_cand = S * kShortK;
    const float* rv = part_v + (size_t) row * n_cand;
    const int32_t* ri = part_i + (size_t) row * n_cand;

    __shared__ float bv[8];
    __shared__ int bi[8];
    __shared__ float top_v[kShortK];
    __shared__ int32_t top_i[kShortK];
    __shared__ float pv;
    __shared__ int pi;
    if (tid == 0) {
        pv = INFINITY;
        pi = -1;
    }
    __syncthreads();

    const int n_pick = (exact_head != nullptr && (exact_head_type == 14 || exact_head_type == 8)) ? kShortK : 16;
    for (int k = 0; k < n_pick; ++k) {
        const float lv = pv;
        const int li = pi;
        float v = -INFINITY;
        int id = 0x7fffffff;
        for (int j = tid; j < n_cand; j += 256) {
            const int idx = ri[j];
            if (idx < 0) continue;
            const float x = rv[j];
            if (!(x < lv || (x == lv && idx > li))) continue;
            if (x > v || (x == v && idx < id)) {
                v = x;
                id = idx;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(v, o, 32);
            const int oi = __shfl_xor(id, o, 32);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if ((tid & 31) == 0) {
            bv[tid >> 5] = v;
            bi[tid >> 5] = id;
        }
        __syncthreads();
        if (tid == 0) {
            float bvv = bv[0];
            int bii = bi[0];
            for (int w = 1; w < 8; ++w) {
                if (bv[w] > bvv || (bv[w] == bvv && bi[w] < bii)) {
                    bvv = bv[w];
                    bii = bi[w];
                }
            }
            pv = bvv;
            pi = bii;
            top_v[k] = bvv;
            top_i[k] = bii < nv ? bii : 0;
        }
        __syncthreads();
    }

    // Optional exact rescore of the top-32 shortlist candidates against the full target Q6_K or Q8_0 output head.
    if (exact_head != nullptr && (exact_head_type == 14 || exact_head_type == 8)) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int x_stride = n_in >> 5;
        const TqQ81* xrow = x_q8 + (size_t) row * x_stride;
        if (exact_head_type == 14) {
            const int nblk = n_in >> 8;
            const int sb = lane >> 1;
            const int half = lane & 1;
            const int ip = sb >> 3;
            const int qgrp = (sb >> 1) & 3;
            const int il0 = (sb & 1) * 16 + half * 8;
            const int ql_off = 64 * ip + ((qgrp & 1) ? 32 : 0) + il0;
            const int qh_off = 128 + 32 * ip + il0;
            const int ql_sh = (qgrp >= 2) ? 4 : 0;
            const int qh_sh = 2 * qgrp;
            const int q8_sub = lane >> 2;
            const int q8_w_off = (lane & 3) * 2;
            for (int c = warp; c < kShortK; c += 8) {
                const int tok = top_i[c];
                const uint8_t* wrow = exact_head + (size_t) tok * nblk * 210;
                float sum = 0.f;
                for (int b = 0; b < nblk; ++b) {
                    const uint8_t* blk = wrow + (size_t) b * 210;
                    __half hd;
                    memcpy(&hd, blk + 208, 2);
                    const int8_t sc = reinterpret_cast<const int8_t*>(blk + 192)[sb];
                    uint32_t w0u = 0u, w1u = 0u;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t ql0 = blk[ql_off + j];
                        const uint8_t qh0 = blk[qh_off + j];
                        const int8_t v0 = (int8_t) ((((ql0 >> ql_sh) & 0xF) | (((qh0 >> qh_sh) & 3) << 4)) - 32);
                        w0u |= ((uint32_t) (uint8_t) v0) << (8 * j);
                        const uint8_t ql1 = blk[ql_off + 4 + j];
                        const uint8_t qh1 = blk[qh_off + 4 + j];
                        const int8_t v1 = (int8_t) ((((ql1 >> ql_sh) & 0xF) | (((qh1 >> qh_sh) & 3) << 4)) - 32);
                        w1u |= ((uint32_t) (uint8_t) v1) << (8 * j);
                    }
                    const TqQ81& xb = xrow[b * 8 + q8_sub];
                    const int32_t* x32 = reinterpret_cast<const int32_t*>(xb.qs);
                    const int dot = STRATA_DP4A((int32_t) w0u, x32[q8_w_off], STRATA_DP4A((int32_t) w1u, x32[q8_w_off + 1], 0));
                    sum += __half2float(hd) * (float) sc * __low2float(xb.ds) * (float) dot;
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
                if (lane == 0) top_v[c] = sum;
            }
        } else {
            // exact_head_type == 8 (Q8_0): 34 B per 32 elems
            const int nblk32 = n_in >> 5;
            for (int c = warp; c < kShortK; c += 8) {
                const int tok = top_i[c];
                const uint8_t* wrow = exact_head + (size_t) tok * nblk32 * 34;
                float sum = 0.f;
                for (int b = lane; b < nblk32; b += 32) {
                    const uint8_t* blk = wrow + (size_t) b * 34;
                    __half hd;
                    memcpy(&hd, blk, 2);
                    const TqQ81& xb = xrow[b];
                    const int32_t* x32 = reinterpret_cast<const int32_t*>(xb.qs);
                    int dot = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int32_t wj;
                        memcpy(&wj, blk + 2 + j * 4, 4);
                        dot = STRATA_DP4A(wj, x32[j], dot);
                    }
                    sum += __half2float(hd) * __low2float(xb.ds) * (float) dot;
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
                if (lane == 0) top_v[c] = sum;
            }
        }
        __syncthreads();
    }

    // Write exact top-16 into cand/unary at (g * (b1 + 1) + r + 1) * 16.
    if (tid == 0) {
        const int g = row / b1;
        const int r = row % b1;
        const size_t dst_off = ((size_t) g * (b1 + 1) + (r + 1)) * 16;
        if (exact_head != nullptr && (exact_head_type == 14 || exact_head_type == 8)) {
            bool used[kShortK];
            for (int j = 0; j < kShortK; ++j) used[j] = false;
            for (int k = 0; k < 16; ++k) {
                int best = -1;
                float best_v = -INFINITY;
                int best_id = 0x7fffffff;
                for (int j = 0; j < kShortK; ++j) {
                    if (used[j]) continue;
                    const float v = top_v[j];
                    const int id = top_i[j];
                    if (best < 0 || v > best_v || (v == best_v && id < best_id)) {
                        best = j;
                        best_v = v;
                        best_id = id;
                    }
                }
                used[best] = true;
                cand[dst_off + k] = map ? map[best_id] : best_id;
                unary[dst_off + k] = best_v;
            }
        } else {
            for (int k = 0; k < 16; ++k) {
                const int id = top_i[k];
                cand[dst_off + k] = map ? map[id] : id;
                unary[dst_off + k] = top_v[k];
            }
        }
    }
}

}  // namespace

void rms_rows(const float* x, const float* w, float* out, int n, int rows, float eps, void* stream, void* q8) {
    k_rms_rows<<<rows, 256, 0, (cudaStream_t) stream>>>(x, w, out, n, eps, q8);
}
void sum5_rms(const float* const* ys, const float* w, float* out, int n, int rows, float eps, void* stream, void* q8) {
    Ptr5 p;
    for (int k = 0; k < 5; ++k) p.p[k] = ys[k];
    k_sum5_rms<<<rows, 256, 0, (cudaStream_t) stream>>>(p, w, out, n, eps, q8);
}
void dyn_conv(const float* in, const float* dyn, const float* base, float* out, int n, int rows, int group, int side,
              void* stream, void* q8) {
    k_dyn_conv<<<dim3((n + 255) / 256, rows), 256, 0, (cudaStream_t) stream>>>(in, dyn, base, out, n, group, side, q8);
}
void qk_norm_rope(float* x, const float* w, int heads, int hd, int rows, const int32_t* pos, float theta, float eps,
                  void* stream) {
    k_qk_norm_rope<<<dim3(heads, rows), hd, 0, (cudaStream_t) stream>>>(x, w, heads, hd, pos, theta, eps);
}
void kv_store(const float* k, const float* v, float* kring, float* vring, int width, int rows, const int32_t* pos,
              int ring, void* stream) {
    k_kv_store<<<dim3((width + 255) / 256, rows), 256, 0, (cudaStream_t) stream>>>(k, v, kring, vring, width, pos, ring);
}
void kv_store_f16(const float* k, const float* v, void* kring_f16, void* vring_f16, int k_width, int v_width,
                  int rows, const int32_t* pos, int ring, void* stream) {
    const int max_w = k_width > v_width ? k_width : v_width;
    k_kv_store_f16<<<dim3((max_w + 255) / 256, rows), 256, 0, (cudaStream_t) stream>>>(
        k, v, static_cast<__half*>(kring_f16), static_cast<__half*>(vring_f16), k_width, v_width, pos, ring);
}
int attn_chunks(int window) { return (window + kRows - 1 + kChunk - 1) / kChunk; }
size_t attn_scratch_floats(int heads, int hd, int window) {
    return (size_t) attn_chunks(window) * heads * kRows / 4 * 4 * (hd + 2) + 64;
}
void block_attn(const float* q, const float* kring, const float* vring, const int32_t* pos, int heads, int heads_kv,
                int hd, int ring, int window, float scale, float* part, float* out, void* stream) {
    const int nch = attn_chunks(window);
    k_dfa_part<<<dim3(heads_kv, nch), 256, 0, (cudaStream_t) stream>>>(q, kring, vring, pos, heads, heads_kv, ring, window,
                                                                      scale, part);
    k_dfa_merge<<<dim3(heads, kRows), hd, 0, (cudaStream_t) stream>>>(part, heads, heads_kv, nch, out);
}
int attn_rows_ok(int heads, int heads_kv, int hd, int rows) {
    const int r = rows < 0 ? -rows : rows;
    return heads_kv > 0 && (heads == 4 * heads_kv || heads == 8 * heads_kv) && hd == 128 && r >= 1 && r <= kRowsMax;
}
size_t attn_scratch_floats_rows(int heads, int hd, int window, int rows) {
    const int r = rows < 0 ? -rows : rows;
    const int ngr = (r + 3) / 4, nch = (window + r - 1 + kChunk - 1) / kChunk;
    return (size_t) ngr * nch * heads * kRows / 4 * 4 * (hd + 2) + 64;
}
void block_attn_rows(const float* q, const float* kring, const float* vring, const int32_t* pos, int heads,
                     int heads_kv, int hd, int ring, int window, float scale, int rows, float* part, float* out,
                     void* stream) {
    const int causal = rows < 0 ? 1 : 0;
    const int r = causal ? -rows : rows;
    const int gq = heads / heads_kv;
    const int rgrp = 32 / gq;
    const int ngr = (r + rgrp - 1) / rgrp, nch = (window + r - 1 + kChunk - 1) / kChunk;
    k_dfa_part_r<<<dim3(heads_kv, nch, ngr), 256, 0, (cudaStream_t) stream>>>(q, kring, vring, pos, heads, heads_kv,
                                                                             ring, window, scale, r, causal, part);
    k_dfa_merge_r<<<dim3(heads, r), hd, 0, (cudaStream_t) stream>>>(part, heads, heads_kv, nch, ngr, out);
}
void swiglu(const float* g, const float* u, float* out, int64_t n, void* stream, void* q8) {
    k_swiglu<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(g, u, out, n, q8);
}
void add_inplace(float* x, const float* y, int64_t n, void* stream) {
    k_add<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, y, n);
}
void block_tokens(const int32_t* anchor, int32_t* out, int n, int32_t mask, void* stream) {
    k_block_tokens<<<1, 32, 0, (cudaStream_t) stream>>>(anchor, out, n, mask);
}
void set_i32(int32_t* p, int32_t v, void* stream) { k_set<<<1, 1, 0, (cudaStream_t) stream>>>(p, v); }
void top16(const float* logits, int nv, int rows, const int32_t* map, int32_t* cand, float* unary, void* stream) {
    const int compact = rows < 0 ? 1 : 0;
    const int n_out = compact ? -rows : (rows - 1);
    k_top16<<<n_out, 1024, 0, (cudaStream_t) stream>>>(logits, nv, compact, map, cand, unary);
}
void select_chain(const int32_t* cand, const float* unary, const float* gate, const void* pred, const void* succ,
                  const int32_t* anchor, int32_t* out, float* score, int n, void* stream) {
    k_select_chain<<<1, 256, 0, (cudaStream_t) stream>>>(cand, unary, gate, (const uint8_t*) pred, (const uint8_t*) succ,
                                                        anchor, out, score, n);
}
void select_chain_q(const int32_t* cand, const float* unary, const float* gate, const void* pred, const void* succ,
                    const int32_t* anchor, int32_t* out, float* score, float* q, const float* tau, const uint32_t* seed,
                    const uint32_t* ctr, int n, void* stream) {
    k_select_chain<<<1, 256, 0, (cudaStream_t) stream>>>(cand, unary, gate, (const uint8_t*) pred, (const uint8_t*) succ,
                                                        anchor, out, score, n, q, tau, seed, ctr);
}
void dequant_q4k_f16(const void* q4k, uint16_t* out_f16, int n_in, int n_out, void* stream) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return;
    k_dequant_q4k_f16<<<dim3((unsigned) (n_in >> 8), (unsigned) n_out), 256, 0, (cudaStream_t) stream>>>(
        (const uint8_t*) q4k, out_f16, n_in, n_out);
}
void gemm_f16(const float* x_f32, uint16_t* x_f16, const uint16_t* w_f16, float* y_f32, int T, int N, int K,
              float beta, void* stream) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    if (x_f32 != nullptr) {
        const int64_t n = (int64_t) T * K;
        k_f32_to_f16<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x_f32, x_f16, n);
    }
    if (T >= 64 && N >= 512 && strata_pf_gemm_f16(x_f16, w_f16, y_f32, T, N, K, N, beta, stream)) return;
    strata_wmma_gemm_f16(x_f16, w_f16, y_f32, T, N, K, N, beta, stream);
}

void quant_head_q2(const void* src, int src_type, void* dst_q2, int n_in, int n_out, void* stream) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return;
    k_quant_head_q2<<<dim3((unsigned) (n_in >> 8), (unsigned) n_out), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(src), src_type, static_cast<uint8_t*>(dst_q2), n_in, n_out);
}

void gemv_q2_head(const void* w_q2, const void* x_q8, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_out <= 0 || ncols <= 0 || (n_in & 255) != 0) return;
    const auto* w = static_cast<const uint8_t*>(w_q2);
    const auto* x = static_cast<const TqQ81*>(x_q8);
    auto cs = (cudaStream_t) stream;
#if defined(STRATA_USE_HIP)
    // On gfx11xx (RDNA3/3.5), launch the 16-row tiled INT8 WMMA Q2 head kernel (64 rows/block).
    const unsigned grid = (unsigned) ((n_out + 63) / 64);
    if (ncols <= 8) {
        k_gemv_q2_head_wmma<1, 4><<<grid, 128, 0, cs>>>(w, x, y, n_in, n_out, ncols);
    } else if (ncols <= 16) {
        k_gemv_q2_head_wmma<1, 8><<<grid, 128, 0, cs>>>(w, x, y, n_in, n_out, ncols);
    } else if (ncols <= 32) {
        k_gemv_q2_head_wmma<2, 8><<<grid, 128, 0, cs>>>(w, x, y, n_in, n_out, ncols);
    } else {
        int done = 0;
        while (done < ncols) {
            const int nc = (ncols - done) > 32 ? 32 : (ncols - done);
            gemv_q2_head(w_q2, x + (size_t) done * (n_in >> 5), y + (size_t) done * n_out, n_in, n_out, nc, stream);
            done += nc;
        }
    }
#else
    const unsigned grid = (unsigned) ((n_out + 3) / 4);
    k_gemv_q2_head_fallback<<<grid, 128, 0, cs>>>(w, x, y, n_in, n_out, ncols);
#endif
}

int gemv_kq_multi(int ggml_type, const void* w, const void* x_q8, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
#if defined(STRATA_USE_HIP)
    if (n_in <= 0 || n_out <= 0 || ncols < 4 || ncols > 32 || (n_in & 255) != 0) return 0;
    const unsigned grid = (unsigned) ((n_out + 15) / 16);
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* x = static_cast<const TqQ81*>(x_q8);
    auto cs = (cudaStream_t) stream;
    if (ggml_type == 12) {
        if (ncols <= 8) k_gemv_q4k_wmma<1, 4><<<grid, 128, 0, cs>>>(wb, x, y, n_in, n_out, ncols);
        else if (ncols <= 16) k_gemv_q4k_wmma<1, 8><<<grid, 128, 0, cs>>>(wb, x, y, n_in, n_out, ncols);
        else k_gemv_q4k_wmma<2, 8><<<grid, 128, 0, cs>>>(wb, x, y, n_in, n_out, ncols);
        return 1;
    }
    if (ggml_type == 14) {
        if (ncols <= 8) k_gemv_q6k_wmma<1, 4><<<grid, 128, 0, cs>>>(wb, x, y, n_in, n_out, ncols);
        else if (ncols <= 16) k_gemv_q6k_wmma<1, 8><<<grid, 128, 0, cs>>>(wb, x, y, n_in, n_out, ncols);
        else k_gemv_q6k_wmma<2, 8><<<grid, 128, 0, cs>>>(wb, x, y, n_in, n_out, ncols);
        return 1;
    }
#else
    (void) ggml_type; (void) w; (void) x_q8; (void) y; (void) n_in; (void) n_out; (void) ncols; (void) stream;
#endif
    return 0;
}

void top16_batched(const float* logits, int nv, int ng, int b1, const int32_t* map, const void* exact_head,
                   int exact_head_type, const void* x_q8, int n_in, int32_t* cand, float* unary, float* scratch_v,
                   int32_t* scratch_i, void* stream) {
    const int total_rows = ng * b1;
    if (total_rows <= 0 || nv <= 0) return;
    const int S = nv >= 32768 ? 64 : (nv >= 4096 ? 8 : 1);
    auto cs = (cudaStream_t) stream;
    k_top32_part<<<dim3((unsigned) S, (unsigned) total_rows), 256, 0, cs>>>(logits, nv, S, scratch_v, scratch_i);
    k_top32_merge_rescore<<<(unsigned) total_rows, 256, 0, cs>>>(
        scratch_v, scratch_i, nv, S, b1, map, static_cast<const uint8_t*>(exact_head), exact_head_type,
        static_cast<const TqQ81*>(x_q8), n_in, cand, unary);
}

}  // namespace talus::q36::dflash
