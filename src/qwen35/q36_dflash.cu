// src/qwen35/q36_dflash.cu - Talus (talus-next, lever 6): the DFlash2 drafter's kernels (see q36_dflash.hpp).
#include "q36_dflash.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/tk_internal.hpp"
#include "strata/qwen35/q36_kernels.hpp"
#include "talus_kernels.h"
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
                           int block_mask, int ksize, void* q8 = nullptr) {
    const int i = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const int ng = n / group, g = c / group;
    const float* d = dyn + (size_t) i * (2 * ksize * ng) + (size_t) side * ksize * ng;
    const float* b = base + (size_t) side * ksize * n;
    const int pos_in_blk = i & block_mask;
    float v = (b[c] + d[g]) * in[(size_t) i * n + c];
    for (int t = 1; t < ksize; ++t) {
        if (pos_in_blk >= t) {
            v += (b[(size_t) t * n + c] + d[(size_t) t * ng + g]) * in[(size_t) (i - t) * n + c];
        }
    }
    const size_t idx = (size_t) i * n + c;
    out[idx] = v;
    if (q8) dfa_q8_put(v, q8, idx);
}

/// one block per (head, row), hd threads (theta <= 0 skips RoPE for NoPE drafter layers)
__global__ void k_qk_norm_rope(float* x, const float* w, int heads, int hd, const int32_t* pos, float theta, float eps) {
    __shared__ float sh[32];
    __shared__ float v[256];
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    float* xr = x + ((size_t) r * heads + h) * hd;
    const float a = xr[d];
    const float s = block_sum(a * a, sh);
    const float normed = a * rsqrtf(s / hd + eps) * w[d];
    if (theta <= 0.0f) {
        xr[d] = normed;
        return;
    }
    v[d] = normed;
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
        const int qi = idx / HD, d = idx % HD, loc_r = qi / gq, i = r0 + loc_r, j = qi % gq;
        sq[qi][d] = (loc_r < rgrp && i < rows) ? q[((size_t) i * heads + g * gq + j) * HD + d] * scale : 0.f;
    }
    for (int t = 0; t < kChunk / kTile; ++t) {
        __syncthreads();
        for (int idx = tid; idx < kTile * HD; idx += 256) {
            const int kk = idx / HD, d = idx % HD, kp = k0 + t * kTile + kk;
            sk[kk][d] = kp <= hi ? kring[((size_t) (kp % ring) * heads_kv + g) * HD + d] : 0.f;
        }
        __syncthreads();
        const int qi = tid >> 3, loc_r = qi / gq, i = r0 + loc_r;
        const int k_hi = causal ? (P + i) : hi;
        for (int m = 0; m < kTile / 8; ++m) {
            const int kk = (tid & 7) + 8 * m, kp = k0 + t * kTile + kk;
            float dot = 0.f;
#pragma unroll 8
            for (int d = 0; d < HD; ++d) dot += sq[qi][d] * sk[kk][d];
            const bool ok = loc_r < rgrp && i < rows && kp <= k_hi && kp >= P + i - window + 1;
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

/// one block of 256 (8 waves of 32), templated on TOPK (16 or 32 candidates per slot)
template <int TOPK>
__global__ void __launch_bounds__(256) k_select_chain(const int32_t* cand, const float* unary, const float* gate,
                                                      const uint8_t* pred, const uint8_t* succ, const int32_t* anchor,
                                                      int32_t* out, float* score, int n, float* qout = nullptr,
                                                      const float* tau_p = nullptr, const uint32_t* seed_p = nullptr,
                                                      const uint32_t* ctr_p = nullptr) {
    constexpr size_t kRowB = 144;
    constexpr int kPerWave = TOPK / 8;
    __shared__ float cond[256];
    __shared__ float sc[TOPK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) prev = *anchor;
    for (int i = 1; i <= n; ++i) {
        __syncthreads();
        cond[tid] = q4k_at(pred + (size_t) prev * kRowB, tid) * gate[(size_t) i * 256 + tid];
        __syncthreads();
        for (int cc = kPerWave * w; cc < kPerWave * (w + 1); ++cc) {
            const uint8_t* srow = succ + (size_t) cand[i * TOPK + cc] * kRowB;
            float s = 0.f;
            for (int r = lane * 8; r < lane * 8 + 8; ++r) s += q4k_at(srow, r) * cond[r];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
            if (lane == 0) sc[cc] = s + unary[i * TOPK + cc];
        }
        __syncthreads();
        if (tid == 0) {
            const float tau = tau_p ? *tau_p : 0.f;
            const float te = tau > 0.f ? tau : 1.f;
            int b = 0;
            for (int j = 1; j < TOPK; ++j)
                if (sc[j] > sc[b]) b = j;
            float z = 0.f;
            for (int j = 0; j < TOPK; ++j) z += expf((sc[j] - sc[b]) / te);
            if (score) score[i - 1] = 1.f / z;   // max_j q_i(j)
            if (qout)
                for (int j = 0; j < TOPK; ++j) qout[(i - 1) * TOPK + j] = expf((sc[j] - sc[b]) / te) / z;
            if (tau > 0.f) {   // a draw from q_i: Gumbel-max over score / tau
                const uint64_t base = ((uint64_t) *seed_p << 32) ^ ((uint64_t) *ctr_p * 64 + 32 + (uint64_t) i) * 0xD6E8FEB86659FD93ull;
                float bv = -INFINITY;
                for (int j = 0; j < TOPK; ++j) {
                    const float v = sc[j] / tau - logf(-logf(u01_hash(base + (uint64_t) j * 0x9E3779B97F4A7C15ull)));
                    if (v > bv) { bv = v; b = j; }
                }
            }
            out[i - 1] = cand[i * TOPK + b];
            prev = cand[i * TOPK + b];
        }
    }
}

/// Adaptive priority-expanded tree builder (1 block of 256 = 8 waves of 32), templated on TOPK (16 or 32).
/// Evaluates the exact low-rank bilinear + unary transition scores on demand for each expanded tree node
/// and promotes the highest cumulative-probability frontier node until `max_nodes` (<= 32) is reached.
template <int TOPK>
__global__ void __launch_bounds__(256) k_select_tree(
    const int32_t* cand, const float* unary, const float* gate, const uint8_t* pred, const uint8_t* succ,
    const int32_t* anchor, int32_t* out_tok, int32_t* out_parent, float* out_prob, int32_t* out_count,
    int max_nodes, int max_depth, int max_branch, float min_branch_p) {
    constexpr size_t kRowB = 144;
    constexpr int kPerWave = TOPK / 8;
    constexpr int kMaxNodes = 32;
    constexpr int kMaxFront = 128;

    __shared__ float cond[256];
    __shared__ float sc[TOPK];
    __shared__ float probs[TOPK];
    __shared__ int32_t t_tok[kMaxNodes];
    __shared__ int32_t t_par[kMaxNodes];
    __shared__ int32_t t_dep[kMaxNodes];
    __shared__ float t_prob[kMaxNodes];
    __shared__ int32_t f_tok[kMaxFront];
    __shared__ int32_t f_par[kMaxFront];
    __shared__ int32_t f_dep[kMaxFront];
    __shared__ float f_prob[kMaxFront];
    __shared__ int n_nodes;
    __shared__ int n_front;
    __shared__ int cur_expand;
    __shared__ int done;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;

    const int cap_n = max_nodes < 2 ? 2 : (max_nodes > kMaxNodes ? kMaxNodes : max_nodes);
    const int cap_d = max_depth < 1 ? 1 : max_depth;
    const int cap_b = max_branch < 1 ? 1 : (max_branch > TOPK ? TOPK : max_branch);

    if (tid == 0) {
        t_tok[0] = *anchor;
        t_par[0] = -1;
        t_dep[0] = 0;
        t_prob[0] = 1.0f;
        n_nodes = 1;
        n_front = 0;
        cur_expand = 0;
        done = 0;
    }
    __syncthreads();

    while (n_nodes < cap_n && !done) {
        const int u = cur_expand;
        const int d = (u >= 0) ? (t_dep[u] + 1) : (cap_d + 1);
        if (u >= 0 && d <= cap_d) {
            const int32_t prev_tok = t_tok[u];
            cond[tid] = q4k_at(pred + (size_t) prev_tok * kRowB, tid) * gate[(size_t) d * 256 + tid];
            __syncthreads();
            for (int cc = kPerWave * w; cc < kPerWave * (w + 1); ++cc) {
                const uint8_t* srow = succ + (size_t) cand[d * TOPK + cc] * kRowB;
                float s = 0.f;
                for (int r = lane * 8; r < lane * 8 + 8; ++r) s += q4k_at(srow, r) * cond[r];
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
                if (lane == 0) sc[cc] = s + unary[d * TOPK + cc];
            }
            __syncthreads();
            if (tid == 0) {
                float mx = sc[0];
                for (int j = 1; j < TOPK; ++j)
                    if (sc[j] > mx) mx = sc[j];
                float z = 0.f;
                for (int j = 0; j < TOPK; ++j) {
                    probs[j] = expf(sc[j] - mx);
                    z += probs[j];
                }
                const float inv_z = z > 0.f ? (1.f / z) : 0.f;
                for (int j = 0; j < TOPK; ++j) probs[j] *= inv_z;

                // Select up to cap_b distinct-token highest-prob children of u.
                uint32_t used = 0u;
                int32_t picked_toks[TOPK];
                int n_picked = 0;
                const float base_p = t_prob[u];
                for (int k = 0; k < cap_b; ++k) {
                    int best_j = -1;
                    float best_p = -1.f;
                    for (int j = 0; j < TOPK; ++j) {
                        if ((used & (1u << j)) != 0u) continue;
                        if (probs[j] > best_p) {
                            best_p = probs[j];
                            best_j = j;
                        }
                    }
                    if (best_j < 0) break;
                    used |= (1u << best_j);
                    const int32_t tok_id = cand[d * TOPK + best_j];
                    bool dup = false;
                    for (int p = 0; p < n_picked; ++p) {
                        if (picked_toks[p] == tok_id) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    const float cp = base_p * best_p;
                    // Always allow at least the top-1 child of root (u == 0) so tree has >= 2 nodes.
                    if (cp < min_branch_p && !(u == 0 && n_picked == 0)) break;
                    picked_toks[n_picked++] = tok_id;
                    if (n_front < kMaxFront) {
                        const int fi = n_front++;
                        f_tok[fi] = tok_id;
                        f_par[fi] = u;
                        f_dep[fi] = d;
                        f_prob[fi] = cp;
                    } else {
                        int min_fi = 0;
                        for (int fi = 1; fi < kMaxFront; ++fi)
                            if (f_prob[fi] < f_prob[min_fi]) min_fi = fi;
                        if (cp > f_prob[min_fi]) {
                            f_tok[min_fi] = tok_id;
                            f_par[min_fi] = u;
                            f_dep[min_fi] = d;
                            f_prob[min_fi] = cp;
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            if (n_front == 0) {
                done = 1;
                cur_expand = -1;
            } else {
                int best_f = 0;
                for (int fi = 1; fi < n_front; ++fi) {
                    if (f_prob[fi] > f_prob[best_f]) best_f = fi;
                }
                const int nid = n_nodes++;
                t_tok[nid] = f_tok[best_f];
                t_par[nid] = f_par[best_f];
                t_dep[nid] = f_dep[best_f];
                t_prob[nid] = f_prob[best_f];
                --n_front;
                if (best_f < n_front) {
                    f_tok[best_f] = f_tok[n_front];
                    f_par[best_f] = f_par[n_front];
                    f_dep[best_f] = f_dep[n_front];
                    f_prob[best_f] = f_prob[n_front];
                }
                cur_expand = nid;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int i = 0; i < n_nodes; ++i) {
            out_tok[i] = t_tok[i];
            out_parent[i] = t_par[i];
            out_prob[i] = t_prob[i];
        }
        *out_count = n_nodes;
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

__global__ void __launch_bounds__(256) k_dequant_q6k_f16(const uint8_t* __restrict__ q6k, uint16_t* __restrict__ out,
                                                         int n_in, int n_out) {
    constexpr size_t kBlkB = 210;
    const int row = blockIdx.y;
    const int blk = blockIdx.x;
    const int r = threadIdx.x;
    if (row >= n_out) return;
    const int nblk = n_in >> 8;
    const uint8_t* b = q6k + ((size_t) row * nblk + blk) * kBlkB;
    const int ip = r >> 7, rem = r & 127, qgrp = rem >> 5, il = rem & 31, sb = r >> 4;
    const uint8_t ql = b[64 * ip + ((qgrp & 1) ? 32 : 0) + il];
    const uint8_t qh = b[128 + 32 * ip + il];
    const int8_t sc = reinterpret_cast<const int8_t*>(b + 192)[sb];
    __half hd;
    memcpy(&hd, b + 208, 2);
    const int q = (int)(((ql >> (qgrp >= 2 ? 4 : 0)) & 0xF) | (((qh >> (2 * qgrp)) & 3) << 4)) - 32;
    const __half h = __float2half(__half2float(hd) * (float) sc * (float) q);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    out[(size_t) row * n_in + (size_t) blk * 256 + r] = bits;
}

/// Fused side-1 dyn_conv + residual add (x += conv(in)) + RMSNorm (h_out = rms(x) * w) + optional Q8_1 quantization.
/// Grid: rows blocks of 512 threads; contiguous 512-channel sweeps keep 32-lane warps aligned to Q8_1 32-elem blocks.
__global__ void __launch_bounds__(512) k_conv_add_norm(const float* __restrict__ in, const float* __restrict__ dyn,
                                                       const float* __restrict__ base, float* __restrict__ x,
                                                       const float* __restrict__ w, float* __restrict__ h_out,
                                                       int n, int group, int block_mask, int ksize, float eps, void* q8) {
    __shared__ float sh[16];
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    const int ng = n / group;
    const float* d = dyn + (size_t) i * (2 * ksize * ng) + (size_t) ksize * ng;
    const float* b = base + (size_t) ksize * n;
    const size_t o0 = (size_t) i * n;
    const int pos_in_blk = i & block_mask;

    float v_reg[8];
    int niter = 0;
    float s = 0.f;
    for (int base_c = 0; base_c < n; base_c += 512) {
        const int c = base_c + tid;
        if (c < n) {
            const int g = c / group;
            float yc = (b[c] + d[g]) * in[o0 + c];
            for (int t = 1; t < ksize; ++t) {
                if (pos_in_blk >= t) {
                    yc += (b[(size_t) t * n + c] + d[(size_t) t * ng + g]) * in[o0 - (size_t) t * n + c];
                }
            }
            const float xv = x[o0 + c] + yc;
            x[o0 + c] = xv;
            v_reg[niter] = xv;
            s += xv * xv;
        }
        ++niter;
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
    if ((tid & 31) == 0) sh[tid >> 5] = s;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) tot += sh[k];
    const float r = rsqrtf(tot / (float) n + eps);

    int it = 0;
    for (int base_c = 0; base_c < n; base_c += 512) {
        const int c = base_c + tid;
        if (c < n) {
            const float hv = v_reg[it] * r * w[c];
            if (h_out) h_out[o0 + c] = hv;
            if (q8) dfa_q8_put(hv, q8, o0 + c);
        }
        ++it;
    }
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define DFLASH_RDNA_WMMA_F16 1
#else
#define DFLASH_RDNA_WMMA_F16 0
#endif

#if DFLASH_RDNA_WMMA_F16
using df_h16 = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using df_f8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;
__device__ __forceinline__ df_h16 df_cat16(uint4 lo, uint4 hi) {
    const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(df_h16, w);
}
#endif

/// RDNA 3.5 F16 WMMA block-causal attention over FP16 KV rings (hd = 128, NH * NQ = 32 queries/block).
/// Supports (NQ=8, NH=4) for B=8 and (NQ=16, NH=2) for B=16 burst drafting.
/// Grid: (heads / NH, nch), 256 threads (8 waves). Each wave owns RPW = 4 of the 32 queries.
template <int NQ, int NH>
__global__ void __launch_bounds__(256) k_dfa_wmma_f16_part(const float* __restrict__ q,
                                                           const __half* __restrict__ kring,
                                                           const __half* __restrict__ vring,
                                                           const int32_t* __restrict__ pos,
                                                           int heads, int heads_kv, int ring, int window,
                                                           float scale, int causal, float* __restrict__ part) {
#if DFLASH_RDNA_WMMA_F16
    constexpr int HD = 128, RPW = 4, KP = HD + 8, SR = NH * NQ + 1;
    static_assert(NH * NQ == 32, "k_dfa_wmma_f16_part expects 32 queries per block");
    const int kvh = blockIdx.x;
    const int split = blockIdx.y;
    const int nsplits = gridDim.y;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int l = tid & 31;
    const int kv_share = (heads / NH) / heads_kv;
    const int kv_head = kvh / kv_share;

    const int P = *pos;
    const int lo = max(0, P - window + 1);
    const int hi = P + NQ - 1;
    const int k0 = lo + split * kChunk;
    const int k1 = min(hi + 1, k0 + kChunk);

    if (k0 >= k1) {
        if (l == 0) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int R = RPW * w + r;
                const int h = kvh * NH + R / NQ;
                const int row = R % NQ;
                float* e = part + (((size_t) h * nsplits + split) * NQ + row) * (HD + 2);
                e[0] = -INFINITY;
                e[1] = 0.f;
            }
        }
        return;
    }

    __shared__ __attribute__((aligned(16))) _Float16 sk[32][KP];
    __shared__ __attribute__((aligned(16))) _Float16 sv[32][HD];
    __shared__ float ss[32][SR];
    __shared__ float4 sp[8][32];

    const int kb = w & 1, qg = (w >> 1) & 1, j16 = l & 15;
    const int Rq = qg * 16 + j16;
    df_h16 bq[8];
    if (w < 4) {
        const float* qp = q + ((size_t) (Rq % NQ) * heads + (kvh * NH + Rq / NQ)) * HD;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4* q4 = reinterpret_cast<const float4*>(qp + 16 * c);
            df_h16 v;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 x = q4[i];
                v[4 * i] = (_Float16) (x.x * scale);
                v[4 * i + 1] = (_Float16) (x.y * scale);
                v[4 * i + 2] = (_Float16) (x.z * scale);
                v[4 * i + 3] = (_Float16) (x.w * scale);
            }
            bq[c] = v;
        }
    }

    const int lk = tid >> 3, lp = tid & 7;
    const int kv_stride = heads_kv * HD;
    uint4 rk[2], rv[2];
    auto fetch = [&](int t0) {
        const int kp = t0 + lk;
        if (kp < k1) {
            const size_t cell = (size_t) (kp % ring);
            const size_t off = cell * kv_stride + kv_head * HD + 16 * lp;
            rk[0] = *reinterpret_cast<const uint4*>(kring + off);
            rk[1] = *reinterpret_cast<const uint4*>(kring + off + 8);
            rv[0] = *reinterpret_cast<const uint4*>(vring + off);
            rv[1] = *reinterpret_cast<const uint4*>(vring + off + 8);
        } else {
            rk[0] = rk[1] = rv[0] = rv[1] = make_uint4(0, 0, 0, 0);
        }
    };

    float m[RPW], s[RPW];
    float4 o[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        m[r] = -INFINITY;
        s[r] = 0.f;
        o[r] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    fetch(k0);
    for (int t0 = k0; t0 < k1; t0 += 32) {
        __syncthreads();
        *reinterpret_cast<uint4*>(&sk[lk][16 * lp]) = rk[0];
        *reinterpret_cast<uint4*>(&sk[lk][16 * lp + 8]) = rk[1];
        *reinterpret_cast<uint4*>(&sv[lk][16 * lp]) = rv[0];
        *reinterpret_cast<uint4*>(&sv[lk][16 * lp + 8]) = rv[1];
        __syncthreads();
        if (t0 + 32 < k1) fetch(t0 + 32);

        if (w < 4) {
            const _Float16* kr = sk[kb * 16 + j16];
            df_f8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int qi = 0; qi < 8; ++qi) {
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    df_cat16(*reinterpret_cast<const uint4*>(kr + 16 * qi),
                             *reinterpret_cast<const uint4*>(kr + 16 * qi + 8)),
                    bq[qi], c);
            }
            const int half = l >> 4;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ss[kb * 16 + 2 * i + half][Rq] = c[i];
            }
        }
        __syncthreads();

        const int kp = t0 + l;
        const bool valid = kp < k1;
        float pr[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int row = (RPW * w + r) % NQ;
            const int k_hi = causal ? (P + row) : hi;
            const bool seen = valid && kp <= k_hi && kp >= P + row - window + 1;
            const float x = seen ? ss[l][RPW * w + r] : -INFINITY;
            float mt = x;
#pragma unroll
            for (int y = 16; y > 0; y >>= 1) mt = fmaxf(mt, __shfl_xor(mt, y, 32));
            const float mn = fmaxf(m[r], mt);
            const float al = mn == -INFINITY ? 1.f : __expf(m[r] - mn);
            pr[r] = mn == -INFINITY ? 0.f : __expf(x - mn);
            s[r] = s[r] * al + pr[r];
            o[r].x *= al; o[r].y *= al; o[r].z *= al; o[r].w *= al;
            m[r] = mn;
        }
        sp[w][l] = make_float4(pr[0], pr[1], pr[2], pr[3]);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        const int nk = min(32, k1 - t0);
#pragma unroll 8
        for (int k = 0; k < nk; ++k) {
            const uint2 raw = *reinterpret_cast<const uint2*>(&sv[k][4 * l]);
            const __half2* hp = reinterpret_cast<const __half2*>(&raw);
            const float2 v01 = __half22float2(hp[0]);
            const float2 v23 = __half22float2(hp[1]);
            const float4 p = sp[w][k];
            const float pp[RPW] = {p.x, p.y, p.z, p.w};
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                o[r].x += pp[r] * v01.x;
                o[r].y += pp[r] * v01.y;
                o[r].z += pp[r] * v23.x;
                o[r].w += pp[r] * v23.y;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float st = s[r];
#pragma unroll
        for (int y = 16; y > 0; y >>= 1) st += __shfl_xor(st, y, 32);
        const int R = RPW * w + r;
        const int h = kvh * NH + R / NQ;
        const int row = R % NQ;
        float* e = part + (((size_t) h * nsplits + split) * NQ + row) * (HD + 2);
        e[2 + 4 * l] = o[r].x;
        e[3 + 4 * l] = o[r].y;
        e[4 + 4 * l] = o[r].z;
        e[5 + 4 * l] = o[r].w;
        if (l == 0) {
            e[0] = m[r];
            e[1] = st;
        }
    }
#else
    (void) q; (void) kring; (void) vring; (void) pos; (void) heads; (void) heads_kv;
    (void) ring; (void) window; (void) scale; (void) causal; (void) part;
#endif
}

/// RDNA 3.5 F16 WMMA attention for 16-row blocks and ANY GQA ratio (heads % heads_kv == 0, e.g. 24:8 gq=3).
/// Grid: (heads, nch), 128 threads (4 waves). Each wave owns 4 of the 16 queries for 1 head.
__global__ void __launch_bounds__(128) k_dfa_wmma_f16_part_q16(const float* __restrict__ q,
                                                               const __half* __restrict__ kring,
                                                               const __half* __restrict__ vring,
                                                               const int32_t* __restrict__ pos,
                                                               int heads, int heads_kv, int ring, int window,
                                                               float scale, int causal, float* __restrict__ part) {
#if DFLASH_RDNA_WMMA_F16
    constexpr int HD = 128, NQ = 16, RPW = 4, KP = HD + 8, SR = NQ + 1;
    const int h = blockIdx.x;
    const int split = blockIdx.y;
    const int nsplits = gridDim.y;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int l = tid & 31;
    const int gq = heads / heads_kv;
    const int kv_head = h / gq;

    const int P = *pos;
    const int lo = max(0, P - window + 1);
    const int hi = P + NQ - 1;
    const int k0 = lo + split * kChunk;
    const int k1 = min(hi + 1, k0 + kChunk);

    if (k0 >= k1) {
        if (l == 0) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int row = RPW * w + r;
                float* e = part + (((size_t) h * nsplits + split) * NQ + row) * (HD + 2);
                e[0] = -INFINITY;
                e[1] = 0.f;
            }
        }
        return;
    }

    __shared__ __attribute__((aligned(16))) _Float16 sk[32][KP];
    __shared__ __attribute__((aligned(16))) _Float16 sv[32][HD];
    __shared__ float ss[32][SR];
    __shared__ float4 sp[4][32];

    const int kb = w & 1, j16 = l & 15;
    df_h16 bq[8];
    if (w < 2) {
        const float* qp = q + ((size_t) j16 * heads + h) * HD;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4* q4 = reinterpret_cast<const float4*>(qp + 16 * c);
            df_h16 v;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 x = q4[i];
                v[4 * i] = (_Float16) (x.x * scale);
                v[4 * i + 1] = (_Float16) (x.y * scale);
                v[4 * i + 2] = (_Float16) (x.z * scale);
                v[4 * i + 3] = (_Float16) (x.w * scale);
            }
            bq[c] = v;
        }
    }

    const int lk0 = tid >> 3, lp = tid & 7;  // 16 rows per half-load (lk0=0..15, lk1=16..31)
    const int kv_stride = heads_kv * HD;
    uint4 rk0[2], rk1[2], rv0[2], rv1[2];
    auto fetch = [&](int t0) {
        const int kp0 = t0 + lk0;
        if (kp0 < k1) {
            const size_t cell = (size_t) (kp0 % ring);
            const size_t off = cell * kv_stride + kv_head * HD + 16 * lp;
            rk0[0] = *reinterpret_cast<const uint4*>(kring + off);
            rk0[1] = *reinterpret_cast<const uint4*>(kring + off + 8);
            rv0[0] = *reinterpret_cast<const uint4*>(vring + off);
            rv0[1] = *reinterpret_cast<const uint4*>(vring + off + 8);
        } else {
            rk0[0] = rk0[1] = rv0[0] = rv0[1] = make_uint4(0, 0, 0, 0);
        }
        const int kp1 = t0 + lk0 + 16;
        if (kp1 < k1) {
            const size_t cell = (size_t) (kp1 % ring);
            const size_t off = cell * kv_stride + kv_head * HD + 16 * lp;
            rk1[0] = *reinterpret_cast<const uint4*>(kring + off);
            rk1[1] = *reinterpret_cast<const uint4*>(kring + off + 8);
            rv1[0] = *reinterpret_cast<const uint4*>(vring + off);
            rv1[1] = *reinterpret_cast<const uint4*>(vring + off + 8);
        } else {
            rk1[0] = rk1[1] = rv1[0] = rv1[1] = make_uint4(0, 0, 0, 0);
        }
    };

    float m[RPW], s[RPW];
    float4 o[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        m[r] = -INFINITY;
        s[r] = 0.f;
        o[r] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    fetch(k0);
    for (int t0 = k0; t0 < k1; t0 += 32) {
        __syncthreads();
        *reinterpret_cast<uint4*>(&sk[lk0][16 * lp]) = rk0[0];
        *reinterpret_cast<uint4*>(&sk[lk0][16 * lp + 8]) = rk0[1];
        *reinterpret_cast<uint4*>(&sv[lk0][16 * lp]) = rv0[0];
        *reinterpret_cast<uint4*>(&sv[lk0][16 * lp + 8]) = rv0[1];
        *reinterpret_cast<uint4*>(&sk[lk0 + 16][16 * lp]) = rk1[0];
        *reinterpret_cast<uint4*>(&sk[lk0 + 16][16 * lp + 8]) = rk1[1];
        *reinterpret_cast<uint4*>(&sv[lk0 + 16][16 * lp]) = rv1[0];
        *reinterpret_cast<uint4*>(&sv[lk0 + 16][16 * lp + 8]) = rv1[1];
        __syncthreads();
        if (t0 + 32 < k1) fetch(t0 + 32);

        if (w < 2) {
            const _Float16* kr = sk[kb * 16 + j16];
            df_f8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int qi = 0; qi < 8; ++qi) {
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    df_cat16(*reinterpret_cast<const uint4*>(kr + 16 * qi),
                             *reinterpret_cast<const uint4*>(kr + 16 * qi + 8)),
                    bq[qi], c);
            }
            const int half = l >> 4;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ss[kb * 16 + 2 * i + half][j16] = c[i];
            }
        }
        __syncthreads();

        const int kp = t0 + l;
        const bool valid = kp < k1;
        float pr[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int row = RPW * w + r;
            const int k_hi = causal ? (P + row) : hi;
            const bool seen = valid && kp <= k_hi && kp >= P + row - window + 1;
            const float x = seen ? ss[l][row] : -INFINITY;
            float mt = x;
#pragma unroll
            for (int y = 16; y > 0; y >>= 1) mt = fmaxf(mt, __shfl_xor(mt, y, 32));
            const float mn = fmaxf(m[r], mt);
            const float al = mn == -INFINITY ? 1.f : __expf(m[r] - mn);
            pr[r] = mn == -INFINITY ? 0.f : __expf(x - mn);
            s[r] = s[r] * al + pr[r];
            o[r].x *= al; o[r].y *= al; o[r].z *= al; o[r].w *= al;
            m[r] = mn;
        }
        sp[w][l] = make_float4(pr[0], pr[1], pr[2], pr[3]);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        const int nk = min(32, k1 - t0);
#pragma unroll 8
        for (int k = 0; k < nk; ++k) {
            const uint2 raw = *reinterpret_cast<const uint2*>(&sv[k][4 * l]);
            const __half2* hp = reinterpret_cast<const __half2*>(&raw);
            const float2 v01 = __half22float2(hp[0]);
            const float2 v23 = __half22float2(hp[1]);
            const float4 p = sp[w][k];
            const float pp[RPW] = {p.x, p.y, p.z, p.w};
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                o[r].x += pp[r] * v01.x;
                o[r].y += pp[r] * v01.y;
                o[r].z += pp[r] * v23.x;
                o[r].w += pp[r] * v23.y;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float st = s[r];
#pragma unroll
        for (int y = 16; y > 0; y >>= 1) st += __shfl_xor(st, y, 32);
        const int row = RPW * w + r;
        float* e = part + (((size_t) h * nsplits + split) * NQ + row) * (HD + 2);
        e[2 + 4 * l] = o[r].x;
        e[3 + 4 * l] = o[r].y;
        e[4 + 4 * l] = o[r].z;
        e[5 + 4 * l] = o[r].w;
        if (l == 0) {
            e[0] = m[r];
            e[1] = st;
        }
    }
#else
    (void) q; (void) kring; (void) vring; (void) pos; (void) heads; (void) heads_kv;
    (void) ring; (void) window; (void) scale; (void) causal; (void) part;
#endif
}

/// Merge partials of k_dfa_wmma_f16_part and optionally write Q8_1 activations directly.
/// Grid: (heads, NQ), 128 threads (4 warps of 32 = exact Q8_1 blocks).
template <int NQ>
__global__ void __launch_bounds__(128) k_dfa_wmma_merge_q8(const float* __restrict__ part, int heads, int nsplits,
                                                           float* __restrict__ out, void* __restrict__ q8) {
    constexpr int HD = 128;
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const float* base = part + (size_t) h * nsplits * NQ * (HD + 2);
    float M = -INFINITY;
    for (int c = 0; c < nsplits; ++c) {
        const float mc = base[((size_t) c * NQ + r) * (HD + 2)];
        M = fmaxf(M, mc);
    }
    float L = 0.f, acc = 0.f;
    for (int c = 0; c < nsplits; ++c) {
        const float* e = base + ((size_t) c * NQ + r) * (HD + 2);
        if (e[0] == -INFINITY) continue;
        const float ex = expf(e[0] - M);
        L += e[1] * ex;
        acc += e[2 + d] * ex;
    }
    const float v = L > 0.f ? acc / L : 0.f;
    const size_t idx = ((size_t) r * heads + h) * HD + d;
    out[idx] = v;
    if (q8) dfa_q8_put(v, q8, idx);
}

/// Scalar FP16 KV-ring fallback for non-gfx11 or rows != 8.
__global__ void __launch_bounds__(256) k_dfa_part_r_f16(const float* q, const __half* kring, const __half* vring,
                                                        const int32_t* pos, int heads, int heads_kv, int ring,
                                                        int window, float scale, int rows, int causal, float* part) {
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
        const int qi = idx / HD, d = idx % HD, loc_r = qi / gq, i = r0 + loc_r, j = qi % gq;
        sq[qi][d] = (loc_r < rgrp && i < rows) ? q[((size_t) i * heads + g * gq + j) * HD + d] * scale : 0.f;
    }
    for (int t = 0; t < kChunk / kTile; ++t) {
        __syncthreads();
        for (int idx = tid; idx < kTile * HD; idx += 256) {
            const int kk = idx / HD, d = idx % HD, kp = k0 + t * kTile + kk;
            sk[kk][d] = kp <= hi ? __half2float(kring[((size_t) (kp % ring) * heads_kv + g) * HD + d]) : 0.f;
        }
        __syncthreads();
        const int qi = tid >> 3, loc_r = qi / gq, i = r0 + loc_r;
        const int k_hi = causal ? (P + i) : hi;
        for (int m = 0; m < kTile / 8; ++m) {
            const int kk = (tid & 7) + 8 * m, kp = k0 + t * kTile + kk;
            float dot = 0.f;
#pragma unroll 8
            for (int d = 0; d < HD; ++d) dot += sq[qi][d] * sk[kk][d];
            const bool ok = loc_r < rgrp && i < rows && kp <= k_hi && kp >= P + i - window + 1;
            ss[qi][t * kTile + kk] = ok ? dot : -INFINITY;
        }
    }
    __syncthreads();
    {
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
            sk[kk][dd] = kp <= hi ? __half2float(vring[((size_t) (kp % ring) * heads_kv + g) * HD + dd]) : 0.f;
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

__global__ void k_dfa_merge_r_q8(const float* part, int heads, int heads_kv, int nch, int ngr, float* out, void* q8) {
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
    const float v = L > 0.f ? o / L : 0.f;
    const size_t idx = ((size_t) i * heads + h) * HD + d;
    out[idx] = v;
    if (q8) dfa_q8_put(v, q8, idx);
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
                                                       const int32_t* __restrict__ map, uint8_t* __restrict__ dst,
                                                       int n_in, int n_out) {
    const int row = blockIdx.y;
    const int blk = blockIdx.x;
    const int r = threadIdx.x;
    if (row >= n_out) return;
    const int nblk = n_in >> 8;
    const int src_row = map ? map[row] : row;
    const size_t sb_idx = (size_t) src_row * nblk + blk;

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
                                                           int n_in, int n_out, int ncols, int prefix_blk16,
                                                           int tail_blk_delta) {
#if DFLASH_RDNA_WMMA_I8
    constexpr int MAX_C = NTILES * 16;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int blk16 = (int) blockIdx.x * 4 + wave;
    const int w_blk16 = (prefix_blk16 > 0 && blk16 >= prefix_blk16) ? (blk16 + tail_blk_delta) : blk16;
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
            const uint8_t* tile = w + ((size_t) w_blk16 * nblk + sbk) * (16 * 84);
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
    (void) prefix_blk16; (void) tail_blk_delta;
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

// ---------- 16-row coalesced tiled Q4_K / Q6_K packing + multi-output WMMA GEMV + inject helpers ----------

struct DfTiledSet {
    int n;
    const uint8_t* w[8];
    float* y[8];
    int32_t m[8];
    int32_t blk16[8];
};

struct DfPtr8F {
    float* p[8];
};

struct DfPtr8CF {
    const float* p[8];
};

struct DfPtr8V {
    void* p[8];
};

// Pack row-major Q4_K [n_out, n_in] -> [(n_out+15)/16][nblk] tiles of 2304 B:
//   [0..255]:    hd[16 rows][16 B]  ({d, dmin, scales[12]})
//   [256..2303]: qs[4 groups][16 rows][32 B]
__global__ void __launch_bounds__(256)
    k_pack_q4k_tile16(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n_in, int n_out) {
    const int sbk = blockIdx.x;
    const int blk16 = blockIdx.y;
    const int nblk = n_in >> 8;
    const int r16 = threadIdx.x >> 4;   // 0..15
    const int b16 = threadIdx.x & 15;   // 0..15
    const int row = blk16 * 16 + r16;
    uint8_t* tile = dst + ((size_t) blk16 * nblk + sbk) * 2304;
    if (row < n_out) {
        const uint8_t* blk = src + ((size_t) row * nblk + sbk) * 144;
        tile[r16 * 16 + b16] = blk[b16];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            tile[256 + g * 512 + r16 * 32 + b16] = blk[16 + g * 32 + b16];
            tile[256 + g * 512 + r16 * 32 + 16 + b16] = blk[16 + g * 32 + 16 + b16];
        }
    } else {
        tile[r16 * 16 + b16] = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            tile[256 + g * 512 + r16 * 32 + b16] = 0;
            tile[256 + g * 512 + r16 * 32 + 16 + b16] = 0;
        }
    }
}

// Pack row-major Q6_K [n_out, n_in] -> [(n_out+15)/16][nblk] tiles of 3584 B:
//   [0..2047]:    ql[2 halves][4 chunks][16 rows][16 B]
//   [2048..3071]: qh[2 halves][2 chunks][16 rows][16 B]
//   [3072..3327]: sc[2 halves][16 rows][8 B]
//   [3328..3391]: d[16 rows][4 B] (float)
__global__ void __launch_bounds__(256)
    k_pack_q6k_tile16(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n_in, int n_out) {
    const int sbk = blockIdx.x;
    const int blk16 = blockIdx.y;
    const int nblk = n_in >> 8;
    const int r16 = threadIdx.x >> 4;
    const int b16 = threadIdx.x & 15;
    const int row = blk16 * 16 + r16;
    uint8_t* tile = dst + ((size_t) blk16 * nblk + sbk) * 3584;
    if (row < n_out) {
        const uint8_t* blk = src + ((size_t) row * nblk + sbk) * 210;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                tile[(n * 4 + c) * 256 + r16 * 16 + b16] = blk[n * 64 + c * 16 + b16];
            }
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                tile[2048 + (n * 2 + c) * 256 + r16 * 16 + b16] = blk[128 + n * 32 + c * 16 + b16];
            }
            if (b16 < 8) {
                tile[3072 + n * 128 + r16 * 8 + b16] = blk[192 + n * 8 + b16];
            }
        }
        if (b16 == 0) {
            __half hd;
            memcpy(&hd, blk + 208, 2);
            const float df = __half2float(hd);
            memcpy(tile + 3328 + r16 * 4, &df, 4);
        }
    } else {
#pragma unroll
        for (int k = 0; k < 12; ++k) tile[k * 256 + r16 * 16 + b16] = 0;
        tile[3072 + r16 * 16 + b16] = 0;
        if (b16 == 0) {
            const float z = 0.f;
            memcpy(tile + 3328 + r16 * 4, &z, 4);
        }
    }
}

#if DFLASH_RDNA_WMMA_I8
__device__ __forceinline__ int q6_signed_byte4(int lo, int hb, int r) {
    const int q = ((lo >> (4 * (r >> 1))) & 0x0F0F0F0F) | (((hb >> (2 * r)) & 0x03030303) << 4);
    const int b5 = (q >> 5) & 0x01010101;
    return (q & 0x1F1F1F1F) | ((b5 ^ 0x01010101) * 0xE0);
}

__device__ __forceinline__ df_v4i q6_unpack4(df_v4i lo, df_v4i hb, int r) {
    return {q6_signed_byte4(lo[0], hb[0], r), q6_signed_byte4(lo[1], hb[1], r),
            q6_signed_byte4(lo[2], hb[2], r), q6_signed_byte4(lo[3], hb[3], r)};
}
#endif

// 16-row tiled Q4_K WMMA GEMV: 8 waves split 64-elem groups (sbk*4 + g) per 16-row tile (high CU saturation).
template <int NTILES, int MAX_I>
__global__ void __launch_bounds__(256)
    k_gemv_q4k_tiled_splitk(DfTiledSet set, const TqQ81* __restrict__ x_q8, int n_in, int ncols) {
#if DFLASH_RDNA_WMMA_I8
    constexpr int NW = 8;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    int by = (int) blockIdx.x, mi = 0;
    while (mi + 1 < set.n && by >= set.blk16[mi]) by -= set.blk16[mi++];
    const int row0 = by * 16;
    const int n_out = set.m[mi];
    const int nblk = n_in >> 8;
    const int x_stride = n_in >> 5;
    const uint8_t* w = set.w[mi];

    float acc[NTILES][MAX_I];
#pragma unroll
    for (int t = 0; t < NTILES; ++t)
#pragma unroll
        for (int i = 0; i < MAX_I; ++i) acc[t][i] = 0.f;

    const df_v8i zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    const int nunits = nblk * 4;
    for (int u = wave; u < nunits; u += NW) {
        const int sbk = u >> 2;
        const int g = u & 3;
        const uint8_t* tile = w + ((size_t) by * nblk + sbk) * 2304;
        const df_v4i hd = *reinterpret_cast<const df_v4i*>(tile + r16 * 16);
        const df_v4i p0 = *reinterpret_cast<const df_v4i*>(tile + 256 + g * 512 + r16 * 32);
        const df_v4i p1 = *reinterpret_cast<const df_v4i*>(tile + 256 + g * 512 + r16 * 32 + 16);
        const float d = __half2float(__ushort_as_half((unsigned short) (hd[0] & 0xFFFF)));
        const float dmin = __half2float(__ushort_as_half((unsigned short) ((unsigned) hd[0] >> 16)));
        const int sw0 = hd[1], sw1 = hd[2], sw2 = hd[3];
#define DF_SB(idx) (((idx) < 4 ? (sw0 >> (8 * (idx))) : ((idx) < 8 ? (sw1 >> (8 * ((idx) - 4))) : (sw2 >> (8 * ((idx) - 8))))) & 0xFF)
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
            sc0 = DF_SB(sb0) & 63; mn0 = DF_SB(sb0 + 4) & 63;
            sc1 = DF_SB(sb1) & 63; mn1 = DF_SB(sb1 + 4) & 63;
        } else {
            sc0 = (DF_SB(sb0 + 4) & 0xF) | ((DF_SB(sb0 - 4) >> 6) << 4);
            mn0 = (DF_SB(sb0 + 4) >> 4) | ((DF_SB(sb0) >> 6) << 4);
            sc1 = (DF_SB(sb1 + 4) & 0xF) | ((DF_SB(sb1 - 4) >> 6) << 4);
            mn1 = (DF_SB(sb1 + 4) >> 4) | ((DF_SB(sb1) >> 6) << 4);
        }
        const float d0 = d * (float) sc0, m0 = dmin * (float) mn0;
        const float d1 = d * (float) sc1, m1 = dmin * (float) mn1;
#pragma unroll
        for (int t = 0; t < NTILES; ++t) {
            const int col = t * 16 + r16;
            df_v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
            float xd = 0.f, xs = 0.f;
            if (col < ncols) {
                const TqQ81& xb = x_q8[(size_t) col * x_stride + sbk * 8 + sb0];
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
                acc[t][i] += d0 * __shfl(xd, src_l, 32) * (float) c0[i] - m0 * __shfl(xs, src_l, 32);
            }
            a0 = {0, 0, 0, 0}; a1 = {0, 0, 0, 0}; xd = 0.f; xs = 0.f;
            if (col < ncols) {
                const TqQ81& xb = x_q8[(size_t) col * x_stride + sbk * 8 + sb1];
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
                acc[t][i] += d1 * __shfl(xd, src_l, 32) * (float) c1[i] - m1 * __shfl(xs, src_l, 32);
            }
        }
#undef DF_SB
    }

    constexpr int RPT = MAX_I * 2;
    __shared__ float red[NW][NTILES][RPT][16];
#pragma unroll
    for (int t = 0; t < NTILES; ++t)
#pragma unroll
        for (int i = 0; i < MAX_I; ++i) red[wave][t][2 * i + half][r16] = acc[t][i];
    __syncthreads();
    float* y = set.y[mi];
    for (int e = tid; e < NTILES * RPT * 16; e += NW * 32) {
        const int t = e / (RPT * 16);
        const int tr = (e / 16) % RPT;
        const int c = e & 15;
        const int oc = t * 16 + tr;
        if (oc < ncols && row0 + c < n_out) {
            float sum = 0.f;
#pragma unroll
            for (int wv = 0; wv < NW; ++wv) sum += red[wv][t][tr][c];
            y[(size_t) oc * n_out + row0 + c] = sum;
        }
    }
#else
    (void) set; (void) x_q8; (void) n_in; (void) ncols;
#endif
}

// 16-row tiled Q4_K WMMA GEMV: 4 waves = 64 rows/block, sharing all 8 Q8_1 blocks of a superblock in LDS (hd loaded once).
template <int NTILES, int MAX_I>
__global__ void __launch_bounds__(128)
    k_gemv_q4k_tiled_lds(DfTiledSet set, const TqQ81* __restrict__ x_q8, int n_in, int ncols, int total_blk16) {
#if DFLASH_RDNA_WMMA_I8
    constexpr int MAX_C = (NTILES == 1 && MAX_I == 4) ? 8 : (NTILES * 16);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int gblk = (int) blockIdx.x * 4 + wave;
    int by = gblk, mi = 0;
    const bool valid_wave = gblk < total_blk16;
    if (valid_wave) {
        while (mi + 1 < set.n && by >= set.blk16[mi]) by -= set.blk16[mi++];
    }
    const int row = by * 16 + r16;
    const int n_out = valid_wave ? set.m[mi] : 0;
    const bool row_ok = valid_wave && row < n_out;
    const int nblk = n_in >> 8;
    const int x_stride = n_in >> 5;
    const uint8_t* w = valid_wave ? set.w[mi] : nullptr;

    __shared__ int s_x[8][MAX_C][8];
    __shared__ float s_xd[8][MAX_C];
    __shared__ float s_xs[8][MAX_C];

    float acc[NTILES][MAX_I];
#pragma unroll
    for (int t = 0; t < NTILES; ++t)
#pragma unroll
        for (int i = 0; i < MAX_I; ++i) acc[t][i] = 0.f;

    const df_v8i zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int sbk = 0; sbk < nblk; ++sbk) {
        const int b0 = sbk * 8;
        if constexpr (MAX_C == 8) {
            // 128 threads load 8 * 8 = 64 Q8_1 blocks (2 threads/block, 4 ints each = 2x faster staging).
            const int blk_idx = tid >> 1;
            const int sub = tid & 1;
            const int j = blk_idx >> 3;
            const int c = blk_idx & 7;
            if (c < ncols) {
                const TqQ81& xb = x_q8[(size_t) c * x_stride + b0 + j];
                const int* x32 = reinterpret_cast<const int*>(xb.qs) + sub * 4;
#pragma unroll
                for (int k = 0; k < 4; ++k) s_x[j][c][sub * 4 + k] = x32[k];
                if (sub == 0) {
                    s_xd[j][c] = __low2float(xb.ds);
                    s_xs[j][c] = __high2float(xb.ds);
                }
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) s_x[j][c][sub * 4 + k] = 0;
                if (sub == 0) {
                    s_xd[j][c] = 0.f;
                    s_xs[j][c] = 0.f;
                }
            }
        } else {
            for (int idx = tid; idx < 8 * MAX_C; idx += 128) {
                const int j = idx / MAX_C;
                const int c = idx % MAX_C;
                if (c < ncols) {
                    const TqQ81& xb = x_q8[(size_t) c * x_stride + b0 + j];
                    const int* x32 = reinterpret_cast<const int*>(xb.qs);
#pragma unroll
                    for (int k = 0; k < 8; ++k) s_x[j][c][k] = x32[k];
                    s_xd[j][c] = __low2float(xb.ds);
                    s_xs[j][c] = __high2float(xb.ds);
                } else {
#pragma unroll
                    for (int k = 0; k < 8; ++k) s_x[j][c][k] = 0;
                    s_xd[j][c] = 0.f;
                    s_xs[j][c] = 0.f;
                }
            }
        }
        __syncthreads();

        if (row_ok) {
            const uint8_t* tile = w + ((size_t) by * nblk + sbk) * 2304;
            const df_v4i hd = *reinterpret_cast<const df_v4i*>(tile + r16 * 16);
            const float d = __half2float(__ushort_as_half((unsigned short) (hd[0] & 0xFFFF)));
            const float dmin = __half2float(__ushort_as_half((unsigned short) ((unsigned) hd[0] >> 16)));
            const int sw0 = hd[1], sw1 = hd[2], sw2 = hd[3];
#define DF_SB(idx) (((idx) < 4 ? (sw0 >> (8 * (idx))) : ((idx) < 8 ? (sw1 >> (8 * ((idx) - 4))) : (sw2 >> (8 * ((idx) - 8))))) & 0xFF)
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                const df_v4i p0 = *reinterpret_cast<const df_v4i*>(tile + 256 + g * 512 + r16 * 32);
                const df_v4i p1 = *reinterpret_cast<const df_v4i*>(tile + 256 + g * 512 + r16 * 32 + 16);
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
                    sc0 = DF_SB(sb0) & 63; mn0 = DF_SB(sb0 + 4) & 63;
                    sc1 = DF_SB(sb1) & 63; mn1 = DF_SB(sb1 + 4) & 63;
                } else {
                    sc0 = (DF_SB(sb0 + 4) & 0xF) | ((DF_SB(sb0 - 4) >> 6) << 4);
                    mn0 = (DF_SB(sb0 + 4) >> 4) | ((DF_SB(sb0) >> 6) << 4);
                    sc1 = (DF_SB(sb1 + 4) & 0xF) | ((DF_SB(sb1 - 4) >> 6) << 4);
                    mn1 = (DF_SB(sb1 + 4) >> 4) | ((DF_SB(sb1) >> 6) << 4);
                }
                const float d0 = d * (float) sc0, m0 = dmin * (float) mn0;
                const float d1 = d * (float) sc1, m1 = dmin * (float) mn1;
#pragma unroll
                for (int t = 0; t < NTILES; ++t) {
                    const int col = t * 16 + r16;
                    df_v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
                    if (col < MAX_C) {
                        a0 = {s_x[sb0][col][0], s_x[sb0][col][1], s_x[sb0][col][2], s_x[sb0][col][3]};
                        a1 = {s_x[sb0][col][4], s_x[sb0][col][5], s_x[sb0][col][6], s_x[sb0][col][7]};
                    }
                    df_v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, wl0, zero8, false);
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, wl1, c0, false);
#pragma unroll
                    for (int i = 0; i < MAX_I; ++i) {
                        const int oc = t * 16 + 2 * i + half;
                        acc[t][i] += d0 * s_xd[sb0][oc] * (float) c0[i] - m0 * s_xs[sb0][oc];
                    }
                    df_v4i b0v = {0, 0, 0, 0}, b1v = {0, 0, 0, 0};
                    if (col < MAX_C) {
                        b0v = {s_x[sb1][col][0], s_x[sb1][col][1], s_x[sb1][col][2], s_x[sb1][col][3]};
                        b1v = {s_x[sb1][col][4], s_x[sb1][col][5], s_x[sb1][col][6], s_x[sb1][col][7]};
                    }
                    df_v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b0v, true, wh0, zero8, false);
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b1v, true, wh1, c1, false);
#pragma unroll
                    for (int i = 0; i < MAX_I; ++i) {
                        const int oc = t * 16 + 2 * i + half;
                        acc[t][i] += d1 * s_xd[sb1][oc] * (float) c1[i] - m1 * s_xs[sb1][oc];
                    }
                }
            }
#undef DF_SB
        }
        __syncthreads();
    }

    if (row_ok) {
        float* y = set.y[mi];
#pragma unroll
        for (int t = 0; t < NTILES; ++t)
#pragma unroll
            for (int i = 0; i < MAX_I; ++i) {
                const int oc = t * 16 + 2 * i + half;
                if (oc < ncols) y[(size_t) oc * n_out + row] = acc[t][i];
            }
    }
#else
    (void) set; (void) x_q8; (void) n_in; (void) ncols; (void) total_blk16;
#endif
}

// 16-row tiled Q6_K WMMA GEMV: 4 waves split 128-elem halves (sbk*2 + n) per 16-row tile, branchless q6_unpack4.
template <int NTILES, int MAX_I>
__global__ void __launch_bounds__(128)
    k_gemv_q6k_tiled_splitk(DfTiledSet set, const TqQ81* __restrict__ x_q8, int n_in, int ncols) {
#if DFLASH_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    int by = (int) blockIdx.x, mi = 0;
    while (mi + 1 < set.n && by >= set.blk16[mi]) by -= set.blk16[mi++];
    const int row0 = by * 16;
    const int n_out = set.m[mi];
    const int nblk = n_in >> 8;
    const int x_stride = n_in >> 5;
    const uint8_t* w = set.w[mi];

    float acc[NTILES][MAX_I];
#pragma unroll
    for (int t = 0; t < NTILES; ++t)
#pragma unroll
        for (int i = 0; i < MAX_I; ++i) acc[t][i] = 0.f;

    const df_v8i zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int u = wave; u < nblk * 2; u += 4) {
        const int sbk = u >> 1;
        const int n = u & 1;
        const uint8_t* tile = w + ((size_t) by * nblk + sbk) * 3584;
        const df_v4i L0 = *reinterpret_cast<const df_v4i*>(tile + (n * 4 + 0) * 256 + r16 * 16);
        const df_v4i L1 = *reinterpret_cast<const df_v4i*>(tile + (n * 4 + 1) * 256 + r16 * 16);
        const df_v4i L2 = *reinterpret_cast<const df_v4i*>(tile + (n * 4 + 2) * 256 + r16 * 16);
        const df_v4i L3 = *reinterpret_cast<const df_v4i*>(tile + (n * 4 + 3) * 256 + r16 * 16);
        const df_v4i H0 = *reinterpret_cast<const df_v4i*>(tile + 2048 + (n * 2 + 0) * 256 + r16 * 16);
        const df_v4i H1 = *reinterpret_cast<const df_v4i*>(tile + 2048 + (n * 2 + 1) * 256 + r16 * 16);
        const uint64_t sw = *reinterpret_cast<const uint64_t*>(tile + 3072 + n * 128 + r16 * 8);
        const float d = *reinterpret_cast<const float*>(tile + 3328 + r16 * 4);

#pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const int sc0 = (int) (int8_t) ((sw >> (16 * r)) & 0xFF);
            const int sc1 = (int) (int8_t) ((sw >> (16 * r + 8)) & 0xFF);
            const float d0 = d * (float) sc0;
            const float d1 = d * (float) sc1;
            const bool odd = (r & 1) != 0;
            const df_v4i w0 = q6_unpack4(odd ? L2 : L0, H0, r);
            const df_v4i w1 = q6_unpack4(odd ? L3 : L1, H1, r);
            const int j = 4 * n + r;
#pragma unroll
            for (int t = 0; t < NTILES; ++t) {
                const int col = t * 16 + r16;
                df_v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
                float xd = 0.f;
                if (col < ncols) {
                    const TqQ81& xb = x_q8[(size_t) col * x_stride + sbk * 8 + j];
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
    float* y = set.y[mi];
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
    (void) set; (void) x_q8; (void) n_in; (void) ncols;
#endif
}

// Quantize 5 [rows, d_model] FP32 tap buffers into contiguous [rows, 5 * d_model] Q8_1 in one launch.
__global__ void __launch_bounds__(32)
    k_quant_taps5_q8(Ptr5 taps, TqQ81* __restrict__ out_q8, int d_model) {
    const int nb_tap = d_model >> 5;
    const int blk = (int) blockIdx.x;
    const int row = (int) blockIdx.y;
    const int tap = blk / nb_tap;
    const int b = blk % nb_tap;
    const int lane = threadIdx.x;
    const float v = taps.p[tap][(size_t) row * d_model + b * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const float inv = d > 0.0f ? (127.0f / amax) : 0.0f;
    const int q = min(127, max(-127, __float2int_rn(v * inv)));
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    TqQ81& dst = out_q8[(size_t) row * (5 * nb_tap) + blk];
    dst.qs[lane] = (int8_t) q;
    if (lane == 0) dst.ds = __floats2half2_rn(d, d * (float) sum);
}

// Fused K QK-norm + RoPE + F16 K/V ring store across all n_layers in one launch.
__global__ void __launch_bounds__(256)
    k_inject_kv_scatter_f16(DfPtr8F k_ptrs, DfPtr8CF v_ptrs, DfPtr8CF k_norms, DfPtr8V k_rings, DfPtr8V v_rings,
                            int n_kv, int hd, const int32_t* __restrict__ pos_d, int ring_len, float rope_theta,
                            float rms_eps, uint32_t no_rope_mask) {
    const int h = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    const int l = (int) blockIdx.z;
    const int tid = threadIdx.x;
    if (tid >= hd) return;
    const int kv_w = n_kv * hd;
    const int pos = pos_d[0] + r;
    const int cell = pos & (ring_len - 1);
    const float* kp = k_ptrs.p[l] + (size_t) r * kv_w + h * hd;
    const float* vp = v_ptrs.p[l] + (size_t) r * kv_w + h * hd;

    const float kv_val = kp[tid];
    const float vv_val = vp[tid];

    __shared__ float sk[256];
    __shared__ float red[8];
    float ss = kv_val * kv_val;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 32);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        const int nw = (hd + 31) >> 5;
        for (int w = 0; w < nw; ++w) tot += red[w];
        red[0] = rsqrtf(tot / (float) hd + rms_eps);
    }
    __syncthreads();
    sk[tid] = kv_val * red[0] * k_norms.p[l][tid];
    __syncthreads();

    float k_rot = sk[tid];
    if (rope_theta > 0.0f && ((no_rope_mask & (1u << l)) == 0u)) {
        const int half = hd >> 1;
        const int i = tid < half ? tid : (tid - half);
        const float ang = (float) pos * powf(rope_theta, -2.0f * (float) i / (float) hd);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        const float x0 = sk[i], x1 = sk[i + half];
        k_rot = tid < half ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }

    __half* kr = static_cast<__half*>(k_rings.p[l]);
    __half* vr = static_cast<__half*>(v_rings.p[l]);
    const size_t dst = (size_t) cell * kv_w + h * hd + tid;
    kr[dst] = __float2half(k_rot);
    vr[dst] = __float2half(vv_val);
}

// ---------- Fast 2-stage radix-select top-K + 32-warp parallel Q6_K/Q8_0 rescore ----------

__device__ __forceinline__ uint32_t df_fkey(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float df_kfloat(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

__global__ void __launch_bounds__(256)
    k_tk_gmax(const float* __restrict__ x, int nv, int ng, uint32_t* __restrict__ gk) {
    const int row = (int) blockIdx.y;
    const int g = (int) blockIdx.x * 256 + threadIdx.x;
    if (g >= ng) return;
    const float* base = x + (size_t) row * nv;
    float m = -INFINITY;
    if (32 * g + 32 <= nv && (nv & 3) == 0) {
        const float4* p = reinterpret_cast<const float4*>(base + 32 * g);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 v = p[i];
            m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        const int end = min(nv, 32 * g + 32);
        for (int c = 32 * g; c < end; ++c) m = fmaxf(m, base[c]);
    }
    gk[(size_t) row * ng + g] = df_fkey(m);
}

template <class KeyFn>
__device__ uint32_t df_radix_kth(KeyFn key, int count, int kk, unsigned* hist, int* above) {
    __shared__ uint32_t s_prefix;
    __shared__ int s_kk;
    uint32_t prefix = 0, mask = 0;
    int left = kk;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (threadIdx.x < 256) hist[threadIdx.x] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            const uint32_t x = key(i);
            if ((x & mask) == prefix) atomicAdd(&hist[(x >> shift) & 255], 1u);
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            const int l = threadIdx.x;
            unsigned v[8], sum = 0;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                v[b] = hist[255 - (8 * l + b)];
                sum += v[b];
            }
            unsigned inc = sum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned t = __shfl_up(inc, o, 32);
                if (l >= o) inc += t;
            }
            const unsigned before = inc - sum;
            if (before < (unsigned) left && inc >= (unsigned) left) {
                unsigned run = before;
                for (int b = 0; b < 8; ++b) {
                    if (run + v[b] >= (unsigned) left) {
                        s_prefix = prefix | ((uint32_t) (255 - (8 * l + b)) << shift);
                        s_kk = left - (int) run;
                        break;
                    }
                    run += v[b];
                }
            }
        }
        __syncthreads();
        prefix = s_prefix;
        left = s_kk;
        mask |= 255u << shift;
        __syncthreads();
    }
    *above = kk - left;
    return prefix;
}

constexpr int kTkMaxGroups = 256;
constexpr int kTkThreads = 1024;
constexpr int kTkEqList = 1024;

template <int TOPK>
__global__ void __launch_bounds__(kTkThreads)
    k_tk_select_rescore(const float* __restrict__ x, int nv, int ng, int b1, const uint32_t* __restrict__ gk,
                        const int32_t* __restrict__ map, const uint8_t* __restrict__ exact_head, int exact_head_type,
                        const TqQ81* __restrict__ x_q8, int n_in, int32_t* __restrict__ cand,
                        float* __restrict__ unary, int prefix_rows, int tail_delta) {
    __shared__ unsigned hist[256];
    __shared__ uint32_t ck[kTkMaxGroups * 32];
    __shared__ int glist[kTkMaxGroups];
    __shared__ int wsum[2][kTkThreads / 32];
    __shared__ int s_ngl, s_neq;
    __shared__ int eq_list[kTkEqList];
    __shared__ float top_v[kShortK];
    __shared__ int32_t top_i[kShortK];

    const int row = (int) blockIdx.x;
    const int t = threadIdx.x;
    const int l = t & 31;
    const int w = t >> 5;
    const uint32_t* g = gk + (size_t) row * ng;
    const int kout = min(kShortK, nv);

    int gt_groups;
    const uint32_t T = df_radix_kth([&](int i) { return g[i]; }, ng, min(kout, ng), hist, &gt_groups);

    const int per = (ng + kTkThreads - 1) / kTkThreads;
    const int g0 = t * per, g1 = min(ng, g0 + per);
    int ngt = 0, neq = 0;
    for (int i = g0; i < g1; ++i) {
        const uint32_t k = g[i];
        ngt += k > T;
        neq += k == T;
    }
    int pgt = ngt, peq = neq;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int a = __shfl_up(pgt, o, 32), b = __shfl_up(peq, o, 32);
        if (l >= o) {
            pgt += a;
            peq += b;
        }
    }
    if (l == 31) {
        wsum[0][w] = pgt;
        wsum[1][w] = peq;
    }
    __syncthreads();
    int bgt = 0, beq = 0, tgt = 0;
    for (int i = 0; i < kTkThreads / 32; ++i) {
        if (i < w) {
            bgt += wsum[0][i];
            beq += wsum[1][i];
        }
        tgt += wsum[0][i];
    }
    {
        int ogt = bgt + pgt - ngt, oeq = tgt + beq + peq - neq;
        for (int i = g0; i < g1; ++i) {
            const uint32_t k = g[i];
            if (k > T) glist[ogt++] = i;
            else if (k == T && oeq < kTkMaxGroups) glist[oeq++] = i;
        }
    }
    if (t == 0) {
        int teq = 0;
        for (int i = 0; i < kTkThreads / 32; ++i) teq += wsum[1][i];
        s_ngl = min(kTkMaxGroups, tgt + teq);
    }
    __syncthreads();
    const int ngl = s_ngl, nc = ngl * 32;
    const float* xrow_f = x + (size_t) row * nv;
    for (int i = t; i < nc; i += kTkThreads) {
        const int c = glist[i >> 5] * 32 + (i & 31);
        ck[i] = c < nv ? df_fkey(xrow_f[c]) : 0u;
    }
    __syncthreads();

    int nabove;
    const uint32_t V = df_radix_kth([&](int i) { return ck[i]; }, nc, kout, hist, &nabove);

    if (t == 0) {
        s_ngl = 0;
        s_neq = 0;
    }
    __syncthreads();
    for (int i = t; i < nc; i += kTkThreads) {
        const uint32_t k = ck[i];
        const int c = glist[i >> 5] * 32 + (i & 31);
        if (k > V) {
            const int p = atomicAdd(&s_ngl, 1);
            if (p < kShortK) {
                top_v[p] = df_kfloat(k);
                top_i[p] = c;
            }
        }
    }
    __syncthreads();
    const int need = kout - nabove;
    for (int i = t; i < nc; i += kTkThreads) {
        if (ck[i] == V) {
            const int p = atomicAdd(&s_neq, 1);
            if (p < kTkEqList) eq_list[p] = glist[i >> 5] * 32 + (i & 31);
        }
    }
    __syncthreads();
    const int neqv = s_neq;
    if (neqv <= kTkEqList) {
        for (int e = t; e < neqv; e += kTkThreads) {
            const int id = eq_list[e];
            int r = 0;
            for (int j = 0; j < neqv; ++j) r += eq_list[j] < id;
            if (r < need) {
                top_v[nabove + r] = df_kfloat(V);
                top_i[nabove + r] = id;
            }
        }
    } else {
        for (int i = t; i < nc; i += kTkThreads) {
            if (ck[i] == V) {
                const int id = glist[i >> 5] * 32 + (i & 31);
                int r = 0;
                for (int j = 0; j < nc; ++j) {
                    if (ck[j] == V) {
                        const int jd = glist[j >> 5] * 32 + (j & 31);
                        r += jd < id;
                    }
                }
                if (r < need) {
                    top_v[nabove + r] = df_kfloat(V);
                    top_i[nabove + r] = id;
                }
            }
        }
    }
    __syncthreads();

    // Map subset indices [prefix_rows..nv) -> real vocab ids (+tail_delta) before exact rescore / output.
    if (prefix_rows > 0 && tail_delta > 0 && w == 0 && l < kout) {
        if (top_i[l] >= prefix_rows) top_i[l] += tail_delta;
    }
    __syncthreads();

    // 32 warps rescore all 32 candidates in parallel against exact Q6_K / Q8_0 head!
    if (exact_head != nullptr && (exact_head_type == 14 || exact_head_type == 8)) {
        const int x_stride = n_in >> 5;
        const TqQ81* xrow = x_q8 + (size_t) row * x_stride;
        if (w < kout) {
            const int tok = map ? map[top_i[w]] : top_i[w];
            float sum = 0.f;
            if (exact_head_type == 14) {
                const int nblk = n_in >> 8;
                const int sb = l >> 1;
                const int half = l & 1;
                const int ip = sb >> 3;
                const int qgrp = (sb >> 1) & 3;
                const int il0 = (sb & 1) * 16 + half * 8;
                const int ql_off = 64 * ip + ((qgrp & 1) ? 32 : 0) + il0;
                const int qh_off = 128 + 32 * ip + il0;
                const int ql_sh = (qgrp >= 2) ? 4 : 0;
                const int qh_sh = 2 * qgrp;
                const int q8_sub = l >> 2;
                const int q8_w_off = (l & 3) * 2;
                const uint8_t* wrow = exact_head + (size_t) tok * nblk * 210;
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
            } else {
                const int nblk32 = n_in >> 5;
                const uint8_t* wrow = exact_head + (size_t) tok * nblk32 * 34;
                for (int b = l; b < nblk32; b += 32) {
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
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
            if (l == 0) top_v[w] = sum;
        }
        __syncthreads();
    }

    // Parallel rank of the 32 candidates by wave 0 -> write exact top-TOPK into cand/unary.
    if (w == 0 && l < kout) {
        const float v = top_v[l];
        const int id = top_i[l];
        int rank = 0;
        for (int j = 0; j < kout; ++j) {
            const float vj = top_v[j];
            const int idj = top_i[j];
            if (vj > v || (vj == v && idj < id)) ++rank;
        }
        if (rank < TOPK) {
            const int g_idx = row / b1;
            const int r_idx = row % b1;
            const size_t dst_off = ((size_t) g_idx * (b1 + 1) + (r_idx + 1)) * TOPK;
            cand[dst_off + rank] = map ? map[id] : id;
            unary[dst_off + rank] = v;
        }
    }
}

/// Stage 1 of parallel top-K (legacy fallback kept only if needed): grid (S, total_rows), 256 threads.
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
    dyn_conv_k(in, dyn, base, out, n, rows, group, side, 2, stream, q8);
}
void dyn_conv_k(const float* in, const float* dyn, const float* base, float* out, int n, int rows, int group, int side,
                int ksize, void* stream, void* q8) {
    const int bmask = rows < 0 ? 15 : 7;
    const int r = rows < 0 ? -rows : rows;
    if (n <= 0 || r <= 0 || ksize <= 0) return;
    k_dyn_conv<<<dim3((n + 255) / 256, r), 256, 0, (cudaStream_t) stream>>>(
        in, dyn, base, out, n, group, side, bmask, ksize, q8);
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
    return heads_kv > 0 && (heads % heads_kv) == 0 && (heads / heads_kv) >= 1 && (heads / heads_kv) <= 32
        && hd == 128 && r >= 1 && r <= kRowsMax;
}
size_t attn_scratch_floats_rows(int heads, int hd, int window, int rows) {
    const int r = rows < 0 ? -rows : rows;
    const int ngr = (r + 3) / 4, nch = (window + r - 1 + kChunk - 1) / kChunk;
    const size_t a = (size_t) ngr * nch * heads * kRows / 4 * 4 * (hd + 2) + 64;
    const size_t b = (size_t) nch * heads * r * (hd + 2) + 64;
    return a > b ? a : b;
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
    k_select_chain<16><<<1, 256, 0, (cudaStream_t) stream>>>(cand, unary, gate, (const uint8_t*) pred, (const uint8_t*) succ,
                                                             anchor, out, score, n);
}
void select_chain_q(const int32_t* cand, const float* unary, const float* gate, const void* pred, const void* succ,
                    const int32_t* anchor, int32_t* out, float* score, float* q, const float* tau, const uint32_t* seed,
                    const uint32_t* ctr, int n, void* stream) {
    k_select_chain<16><<<1, 256, 0, (cudaStream_t) stream>>>(cand, unary, gate, (const uint8_t*) pred, (const uint8_t*) succ,
                                                             anchor, out, score, n, q, tau, seed, ctr);
}
void select_chain32_q(const int32_t* cand, const float* unary, const float* gate, const void* pred, const void* succ,
                      const int32_t* anchor, int32_t* out, float* score, float* q, const float* tau,
                      const uint32_t* seed, const uint32_t* ctr, int n, void* stream) {
    k_select_chain<32><<<1, 256, 0, (cudaStream_t) stream>>>(cand, unary, gate, (const uint8_t*) pred, (const uint8_t*) succ,
                                                             anchor, out, score, n, q, tau, seed, ctr);
}
void select_tree16(const int32_t* cand, const float* unary, const float* gate, const void* pred, const void* succ,
                   const int32_t* anchor, int32_t* out_tok, int32_t* out_parent, float* out_prob, int32_t* out_count,
                   int max_nodes, int max_depth, int max_branch, float min_branch_p, void* stream) {
    k_select_tree<16><<<1, 256, 0, (cudaStream_t) stream>>>(
        cand, unary, gate, (const uint8_t*) pred, (const uint8_t*) succ, anchor, out_tok, out_parent, out_prob,
        out_count, max_nodes, max_depth, max_branch, min_branch_p);
}
void select_tree32(const int32_t* cand, const float* unary, const float* gate, const void* pred, const void* succ,
                   const int32_t* anchor, int32_t* out_tok, int32_t* out_parent, float* out_prob, int32_t* out_count,
                   int max_nodes, int max_depth, int max_branch, float min_branch_p, void* stream) {
    k_select_tree<32><<<1, 256, 0, (cudaStream_t) stream>>>(
        cand, unary, gate, (const uint8_t*) pred, (const uint8_t*) succ, anchor, out_tok, out_parent, out_prob,
        out_count, max_nodes, max_depth, max_branch, min_branch_p);
}
void dequant_q4k_f16(const void* q4k, uint16_t* out_f16, int n_in, int n_out, void* stream) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return;
    k_dequant_q4k_f16<<<dim3((unsigned) (n_in >> 8), (unsigned) n_out), 256, 0, (cudaStream_t) stream>>>(
        (const uint8_t*) q4k, out_f16, n_in, n_out);
}
void dequant_q6k_f16(const void* q6k, uint16_t* out_f16, int n_in, int n_out, void* stream) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return;
    k_dequant_q6k_f16<<<dim3((unsigned) (n_in >> 8), (unsigned) n_out), 256, 0, (cudaStream_t) stream>>>(
        (const uint8_t*) q6k, out_f16, n_in, n_out);
}
void conv_add_norm(const float* in, const float* dyn, const float* base, float* x, const float* w, float* h_out,
                   int n, int rows, int group, float eps, void* stream, void* q8) {
    conv_add_norm_k(in, dyn, base, x, w, h_out, n, rows, group, 2, eps, stream, q8);
}
void conv_add_norm_k(const float* in, const float* dyn, const float* base, float* x, const float* w, float* h_out,
                     int n, int rows, int group, int ksize, float eps, void* stream, void* q8) {
    const int bmask = rows < 0 ? 15 : 7;
    const int r = rows < 0 ? -rows : rows;
    if (n <= 0 || r <= 0 || ksize <= 0) return;
    k_conv_add_norm<<<r, 512, 0, (cudaStream_t) stream>>>(in, dyn, base, x, w, h_out, n, group, bmask, ksize, eps, q8);
}
void block_attn_f16_q8(const float* q, const void* kring_f16, const void* vring_f16, const int32_t* pos, int heads,
                       int heads_kv, int hd, int ring, int window, float scale, int rows, float* part, float* out,
                       void* q8, void* stream) {
    const int causal = rows < 0 ? 1 : 0;
    const int r = causal ? -rows : rows;
    const int nch = (window + r - 1 + kChunk - 1) / kChunk;
#if defined(STRATA_USE_HIP)
    if (r == 8 && hd == 128 && heads_kv > 0 && (heads % (4 * heads_kv)) == 0) {
        k_dfa_wmma_f16_part<8, 4><<<dim3(heads / 4, nch), 256, 0, (cudaStream_t) stream>>>(
            q, static_cast<const __half*>(kring_f16), static_cast<const __half*>(vring_f16), pos, heads, heads_kv,
            ring, window, scale, causal, part);
        k_dfa_wmma_merge_q8<8><<<dim3(heads, 8), 128, 0, (cudaStream_t) stream>>>(part, heads, nch, out, q8);
        return;
    }
    if (r == 16 && hd == 128 && heads_kv > 0 && (heads % (2 * heads_kv)) == 0) {
        k_dfa_wmma_f16_part<16, 2><<<dim3(heads / 2, nch), 256, 0, (cudaStream_t) stream>>>(
            q, static_cast<const __half*>(kring_f16), static_cast<const __half*>(vring_f16), pos, heads, heads_kv,
            ring, window, scale, causal, part);
        k_dfa_wmma_merge_q8<16><<<dim3(heads, 16), 128, 0, (cudaStream_t) stream>>>(part, heads, nch, out, q8);
        return;
    }
    static const bool force_scalar = []() {
        const char* v = getenv("TALUS_DFLASH_SCALAR_ATTN");
        return v != nullptr && v[0] == '1';
    }();
    if (!force_scalar && r == 16 && hd == 128 && heads_kv > 0 && (heads % heads_kv) == 0) {
        k_dfa_wmma_f16_part_q16<<<dim3(heads, nch), 128, 0, (cudaStream_t) stream>>>(
            q, static_cast<const __half*>(kring_f16), static_cast<const __half*>(vring_f16), pos, heads, heads_kv,
            ring, window, scale, causal, part);
        k_dfa_wmma_merge_q8<16><<<dim3(heads, 16), 128, 0, (cudaStream_t) stream>>>(part, heads, nch, out, q8);
        return;
    }
#endif
    const int gq = heads / heads_kv;
    const int rgrp = 32 / gq;
    const int ngr = (r + rgrp - 1) / rgrp;
    k_dfa_part_r_f16<<<dim3(heads_kv, nch, ngr), 256, 0, (cudaStream_t) stream>>>(
        q, static_cast<const __half*>(kring_f16), static_cast<const __half*>(vring_f16), pos, heads, heads_kv, ring,
        window, scale, r, causal, part);
    k_dfa_merge_r_q8<<<dim3(heads, r), hd, 0, (cudaStream_t) stream>>>(part, heads, heads_kv, nch, ngr, out, q8);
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
        static_cast<const uint8_t*>(src), src_type, nullptr, static_cast<uint8_t*>(dst_q2), n_in, n_out);
}

void quant_head_q2_map(const void* src, int src_type, const int32_t* map, void* dst_q2, int n_in, int n_out,
                       void* stream) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return;
    k_quant_head_q2<<<dim3((unsigned) (n_in >> 8), (unsigned) n_out), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(src), src_type, map, static_cast<uint8_t*>(dst_q2), n_in, n_out);
}

void gemv_q2_head(const void* w_q2, const void* x_q8, float* y, int n_in, int n_out, int ncols, void* stream,
                  int prefix_rows, int tail_delta) {
    if (n_in <= 0 || n_out <= 0 || ncols <= 0 || (n_in & 255) != 0) return;
    const auto* w = static_cast<const uint8_t*>(w_q2);
    const auto* x = static_cast<const TqQ81*>(x_q8);
    auto cs = (cudaStream_t) stream;
    const int pblk = (prefix_rows > 0 && (prefix_rows & 15) == 0 && (tail_delta & 15) == 0) ? (prefix_rows >> 4) : 0;
    const int tdelta = pblk > 0 ? (tail_delta >> 4) : 0;
#if defined(STRATA_USE_HIP)
    // On gfx11xx (RDNA3/3.5), launch the 16-row tiled INT8 WMMA Q2 head kernel (64 rows/block).
    const unsigned grid = (unsigned) ((n_out + 63) / 64);
    if (ncols <= 8) {
        k_gemv_q2_head_wmma<1, 4><<<grid, 128, 0, cs>>>(w, x, y, n_in, n_out, ncols, pblk, tdelta);
    } else if (ncols <= 16) {
        k_gemv_q2_head_wmma<1, 8><<<grid, 128, 0, cs>>>(w, x, y, n_in, n_out, ncols, pblk, tdelta);
    } else if (ncols <= 32) {
        k_gemv_q2_head_wmma<2, 8><<<grid, 128, 0, cs>>>(w, x, y, n_in, n_out, ncols, pblk, tdelta);
    } else {
        int done = 0;
        while (done < ncols) {
            const int nc = (ncols - done) > 32 ? 32 : (ncols - done);
            gemv_q2_head(w_q2, x + (size_t) done * (n_in >> 5), y + (size_t) done * n_out, n_in, n_out, nc, stream,
                         prefix_rows, tail_delta);
            done += nc;
        }
    }
#else
    (void) pblk; (void) tdelta;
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
                   int32_t* scratch_i, void* stream, int prefix_rows, int tail_delta) {
    const int total_rows = ng * b1;
    if (total_rows <= 0 || nv <= 0) return;
    auto cs = (cudaStream_t) stream;
    if (nv >= kShortK) {
        const int ng_grp = (nv + 31) / 32;
        auto* gk = reinterpret_cast<uint32_t*>(scratch_i);
        k_tk_gmax<<<dim3((unsigned) ((ng_grp + 255) / 256), (unsigned) total_rows), 256, 0, cs>>>(
            logits, nv, ng_grp, gk);
        k_tk_select_rescore<16><<<(unsigned) total_rows, kTkThreads, 0, cs>>>(
            logits, nv, ng_grp, b1, gk, map, static_cast<const uint8_t*>(exact_head), exact_head_type,
            static_cast<const TqQ81*>(x_q8), n_in, cand, unary, prefix_rows, tail_delta);
        return;
    }
    const int S = 1;
    k_top32_part<<<dim3((unsigned) S, (unsigned) total_rows), 256, 0, cs>>>(logits, nv, S, scratch_v, scratch_i);
    k_top32_merge_rescore<<<(unsigned) total_rows, 256, 0, cs>>>(
        scratch_v, scratch_i, nv, S, b1, map, static_cast<const uint8_t*>(exact_head), exact_head_type,
        static_cast<const TqQ81*>(x_q8), n_in, cand, unary);
}

void top32_batched(const float* logits, int nv, int ng, int b1, const int32_t* map, const void* exact_head,
                   int exact_head_type, const void* x_q8, int n_in, int32_t* cand, float* unary, float* scratch_v,
                   int32_t* scratch_i, void* stream, int prefix_rows, int tail_delta) {
    (void) scratch_v;
    const int total_rows = ng * b1;
    if (total_rows <= 0 || nv < kShortK) return;
    auto cs = (cudaStream_t) stream;
    const int ng_grp = (nv + 31) / 32;
    auto* gk = reinterpret_cast<uint32_t*>(scratch_i);
    k_tk_gmax<<<dim3((unsigned) ((ng_grp + 255) / 256), (unsigned) total_rows), 256, 0, cs>>>(
        logits, nv, ng_grp, gk);
    k_tk_select_rescore<32><<<(unsigned) total_rows, kTkThreads, 0, cs>>>(
        logits, nv, ng_grp, b1, gk, map, static_cast<const uint8_t*>(exact_head), exact_head_type,
        static_cast<const TqQ81*>(x_q8), n_in, cand, unary, prefix_rows, tail_delta);
}

void pack_q4k_tile16(const void* src_q4k, void* dst_tiled, int n_in, int n_out, void* stream) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return;
    const unsigned nblk = (unsigned) (n_in >> 8);
    const unsigned nb16 = (unsigned) ((n_out + 15) >> 4);
    k_pack_q4k_tile16<<<dim3(nblk, nb16), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(src_q4k), static_cast<uint8_t*>(dst_tiled), n_in, n_out);
}

void pack_q6k_tile16(const void* src_q6k, void* dst_tiled, int n_in, int n_out, void* stream) {
    if (n_in <= 0 || n_out <= 0 || (n_in & 255) != 0) return;
    const unsigned nblk = (unsigned) (n_in >> 8);
    const unsigned nb16 = (unsigned) ((n_out + 15) >> 4);
    k_pack_q6k_tile16<<<dim3(nblk, nb16), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(src_q6k), static_cast<uint8_t*>(dst_tiled), n_in, n_out);
}

int gemv_tiled_multi(int ggml_type, int n_mats, const void* const* w_ptrs, float* const* y_ptrs, const int32_t* m_outs,
                     const void* x_q8, int n_in, int ncols, void* stream) {
#if defined(STRATA_USE_HIP)
    if (n_in <= 0 || n_mats <= 0 || n_mats > 8 || ncols <= 0 || ncols > 32 || (n_in & 255) != 0) return 0;
    if (ggml_type != 12 && ggml_type != 14) return 0;
    DfTiledSet set{};
    set.n = n_mats;
    int total_blk16 = 0;
    for (int i = 0; i < n_mats; ++i) {
        set.w[i] = static_cast<const uint8_t*>(w_ptrs[i]);
        set.y[i] = y_ptrs[i];
        set.m[i] = m_outs[i];
        set.blk16[i] = (m_outs[i] + 15) >> 4;
        total_blk16 += set.blk16[i];
    }
    if (total_blk16 <= 0) return 0;
    const auto* x = static_cast<const TqQ81*>(x_q8);
    auto cs = (cudaStream_t) stream;
    if (ggml_type == 12) {
        if (total_blk16 >= 384) {
            const unsigned grid = (unsigned) ((total_blk16 + 3) >> 2);
            if (ncols <= 8) k_gemv_q4k_tiled_lds<1, 4><<<grid, 128, 0, cs>>>(set, x, n_in, ncols, total_blk16);
            else if (ncols <= 16) k_gemv_q4k_tiled_lds<1, 8><<<grid, 128, 0, cs>>>(set, x, n_in, ncols, total_blk16);
            else k_gemv_q4k_tiled_lds<2, 8><<<grid, 128, 0, cs>>>(set, x, n_in, ncols, total_blk16);
        } else {
            const unsigned grid = (unsigned) total_blk16;
            if (ncols <= 8) k_gemv_q4k_tiled_splitk<1, 4><<<grid, 256, 0, cs>>>(set, x, n_in, ncols);
            else if (ncols <= 16) k_gemv_q4k_tiled_splitk<1, 8><<<grid, 256, 0, cs>>>(set, x, n_in, ncols);
            else k_gemv_q4k_tiled_splitk<2, 8><<<grid, 256, 0, cs>>>(set, x, n_in, ncols);
        }
        return 1;
    }
    const unsigned grid = (unsigned) total_blk16;
    if (ncols <= 8) k_gemv_q6k_tiled_splitk<1, 4><<<grid, 128, 0, cs>>>(set, x, n_in, ncols);
    else if (ncols <= 16) k_gemv_q6k_tiled_splitk<1, 8><<<grid, 128, 0, cs>>>(set, x, n_in, ncols);
    else k_gemv_q6k_tiled_splitk<2, 8><<<grid, 128, 0, cs>>>(set, x, n_in, ncols);
    return 1;
#else
    (void) ggml_type; (void) n_mats; (void) w_ptrs; (void) y_ptrs; (void) m_outs;
    (void) x_q8; (void) n_in; (void) ncols; (void) stream;
    return 0;
#endif
}

void quant_taps5_q8(const float* const* taps, void* out_q8, int d_model, int rows, void* stream) {
    if (d_model <= 0 || rows <= 0 || (d_model & 31) != 0) return;
    Ptr5 p{};
    for (int i = 0; i < 5; ++i) p.p[i] = taps[i];
    const unsigned grid_x = (unsigned) (5 * (d_model >> 5));
    k_quant_taps5_q8<<<dim3(grid_x, (unsigned) rows), 32, 0, (cudaStream_t) stream>>>(
        p, static_cast<TqQ81*>(out_q8), d_model);
}

void inject_kv_scatter_f16(int n_layers, float* const* k_ptrs, const float* const* v_ptrs, const float* const* k_norms,
                           void* const* k_rings, void* const* v_rings, int n_kv, int hd, int rows, const int32_t* pos_d,
                           int ring_len, float rope_theta, float rms_eps, void* stream, uint32_t no_rope_mask) {
    if (n_layers <= 0 || n_layers > 8 || n_kv <= 0 || hd <= 0 || hd > 256 || rows <= 0) return;
    DfPtr8F kp{};
    DfPtr8CF vp{}, kn{};
    DfPtr8V kr{}, vr{};
    for (int l = 0; l < n_layers; ++l) {
        kp.p[l] = k_ptrs[l];
        vp.p[l] = v_ptrs[l];
        kn.p[l] = k_norms[l];
        kr.p[l] = k_rings[l];
        vr.p[l] = v_rings[l];
    }
    const unsigned bdim = (unsigned) ((hd + 31) & ~31);
    k_inject_kv_scatter_f16<<<dim3((unsigned) n_kv, (unsigned) rows, (unsigned) n_layers), bdim, 0,
                              (cudaStream_t) stream>>>(
        kp, vp, kn, kr, vr, n_kv, hd, pos_d, ring_len, rope_theta, rms_eps, no_rope_mask);
}

}  // namespace talus::q36::dflash

namespace {
inline tk_status check_last_cuda_error(tk_ctx* ctx, const char* op) noexcept {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::string msg = std::string(op) + ": " + cudaGetErrorString(err);
        tk_set_error(ctx, msg.c_str());
        return TK_ERR_HIP;
    }
    return TK_OK;
}
}  // namespace

extern "C" {

int32_t tk_q36_dflash_attn_chunks(int32_t window) TK_NOEXCEPT {
    return talus::q36::dflash::attn_chunks(window);
}

size_t tk_q36_dflash_attn_scratch_floats(int32_t heads, int32_t hd, int32_t window) TK_NOEXCEPT {
    return talus::q36::dflash::attn_scratch_floats(heads, hd, window);
}

tk_status tk_q36_dflash_rms_rows(tk_ctx* ctx, const float* x, const float* w, float* out, int32_t n, int32_t rows,
                                 float eps, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::rms_rows(x, w, out, n, rows, eps, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_rms_rows");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_rms_rows_q8(tk_ctx* ctx, const float* x, const float* w, float* out, void* q8, int32_t n,
                                    int32_t rows, float eps, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::rms_rows(x, w, out, n, rows, eps, stream, q8);
    return check_last_cuda_error(ctx, "tk_q36_dflash_rms_rows_q8");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_sum5_rms(tk_ctx* ctx, const float* const* ys, const float* w, float* out, int32_t n,
                                 int32_t rows, float eps, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::sum5_rms(ys, w, out, n, rows, eps, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_sum5_rms");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_sum5_rms_q8(tk_ctx* ctx, const float* const* ys, const float* w, float* out, void* q8,
                                    int32_t n, int32_t rows, float eps, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::sum5_rms(ys, w, out, n, rows, eps, stream, q8);
    return check_last_cuda_error(ctx, "tk_q36_dflash_sum5_rms_q8");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_dyn_conv(tk_ctx* ctx, const float* x_in, const float* dyn, const float* base, float* out,
                                 int32_t n, int32_t rows, int32_t group, int32_t side,
                                 tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::dyn_conv(x_in, dyn, base, out, n, rows, group, side, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_dyn_conv");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_dyn_conv_q8(tk_ctx* ctx, const float* x_in, const float* dyn, const float* base, float* out,
                                    void* q8, int32_t n, int32_t rows, int32_t group, int32_t side,
                                    tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::dyn_conv(x_in, dyn, base, out, n, rows, group, side, stream, q8);
    return check_last_cuda_error(ctx, "tk_q36_dflash_dyn_conv_q8");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_qk_norm_rope(tk_ctx* ctx, float* x, const float* w, int32_t heads, int32_t hd, int32_t rows,
                                     const int32_t* pos, float theta, float eps, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::qk_norm_rope(x, w, heads, hd, rows, pos, theta, eps, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_qk_norm_rope");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_kv_store(tk_ctx* ctx, const float* k, const float* v, float* kring, float* vring, int32_t width,
                                 int32_t rows, const int32_t* pos, int32_t ring, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::kv_store(k, v, kring, vring, width, rows, pos, ring, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_kv_store");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_kv_store_f16(tk_ctx* ctx, const float* k, const float* v, void* kring_f16, void* vring_f16,
                                     int32_t k_width, int32_t v_width, int32_t rows, const int32_t* pos, int32_t ring,
                                     tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::kv_store_f16(k, v, kring_f16, vring_f16, k_width, v_width, rows, pos, ring, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_kv_store_f16");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_block_attn(tk_ctx* ctx, const float* q, const float* kring, const float* vring,
                                   const int32_t* pos, int32_t heads, int32_t heads_kv, int32_t hd, int32_t ring,
                                   int32_t window, float scale, float* part, float* out,
                                   tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::block_attn(q, kring, vring, pos, heads, heads_kv, hd, ring, window, scale, part, out,
                                   stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_block_attn");
    TK_TRY_END(ctx);
}

int32_t tk_q36_dflash_attn_rows_ok(int32_t heads, int32_t heads_kv, int32_t hd, int32_t rows) TK_NOEXCEPT {
    return talus::q36::dflash::attn_rows_ok(heads, heads_kv, hd, rows);
}

size_t tk_q36_dflash_attn_scratch_floats_rows(int32_t heads, int32_t hd, int32_t window,
                                              int32_t rows) TK_NOEXCEPT {
    return talus::q36::dflash::attn_scratch_floats_rows(heads, hd, window, rows);
}

tk_status tk_q36_dflash_block_attn_rows(tk_ctx* ctx, const float* q, const float* kring, const float* vring,
                                        const int32_t* pos, int32_t heads, int32_t heads_kv, int32_t hd,
                                        int32_t ring, int32_t window, float scale, int32_t rows, float* part,
                                        float* out, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    if (!talus::q36::dflash::attn_rows_ok(heads, heads_kv, hd, rows)) {
        tk_set_error(ctx, "tk_q36_dflash_block_attn_rows: unsupported shape");
        return TK_ERR_UNSUPPORTED;
    }
    talus::q36::dflash::block_attn_rows(q, kring, vring, pos, heads, heads_kv, hd, ring, window, scale, rows, part,
                                        out, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_block_attn_rows");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_swiglu(tk_ctx* ctx, const float* g, const float* u, float* out, int64_t n,
                               tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::swiglu(g, u, out, n, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_swiglu");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_swiglu_q8(tk_ctx* ctx, const float* g, const float* u, float* out, void* q8, int64_t n,
                                  tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::swiglu(g, u, out, n, stream, q8);
    return check_last_cuda_error(ctx, "tk_q36_dflash_swiglu_q8");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_add_inplace(tk_ctx* ctx, float* x, const float* y, int64_t n, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::add_inplace(x, y, n, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_add_inplace");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_block_tokens(tk_ctx* ctx, const int32_t* anchor, int32_t* out, int32_t n, int32_t mask,
                                     tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::block_tokens(anchor, out, n, mask, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_block_tokens");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_set_i32(tk_ctx* ctx, int32_t* p, int32_t v, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::set_i32(p, v, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_set_i32");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_top16(tk_ctx* ctx, const float* logits, int32_t nv, int32_t rows, const int32_t* map,
                              int32_t* cand, float* unary, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::top16(logits, nv, rows, map, cand, unary, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_top16");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_select_chain(tk_ctx* ctx, const int32_t* cand, const float* unary, const float* gate,
                                     const void* pred, const void* succ, const int32_t* anchor, int32_t* out,
                                     float* score, int32_t n, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::select_chain(cand, unary, gate, pred, succ, anchor, out, score, n, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_select_chain");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_select_chain_q(tk_ctx* ctx, const int32_t* cand, const float* unary, const float* gate,
                                       const void* pred, const void* succ, const int32_t* anchor, int32_t* out,
                                       float* score, float* q, const float* tau, const uint32_t* seed,
                                       const uint32_t* ctr, int32_t n, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::select_chain_q(cand, unary, gate, pred, succ, anchor, out, score, q, tau, seed, ctr, n,
                                       stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_select_chain_q");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_dequant_q4k_f16(tk_ctx* ctx, const void* q4k, uint16_t* out_f16, int32_t n_in, int32_t n_out,
                                        tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::dequant_q4k_f16(q4k, out_f16, n_in, n_out, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_dequant_q4k_f16");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_dequant_q6k_f16(tk_ctx* ctx, const void* q6k, uint16_t* out_f16, int32_t n_in, int32_t n_out,
                                        tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::dequant_q6k_f16(q6k, out_f16, n_in, n_out, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_dequant_q6k_f16");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_conv_add_norm_q8(tk_ctx* ctx, const float* in, const float* dyn, const float* base, float* x,
                                         const float* w, float* h_out, void* q8, int32_t n, int32_t rows, int32_t group,
                                         float eps, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::conv_add_norm(in, dyn, base, x, w, h_out, n, rows, group, eps, stream, q8);
    return check_last_cuda_error(ctx, "tk_q36_dflash_conv_add_norm_q8");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_block_attn_f16_q8(tk_ctx* ctx, const float* q, const void* kring_f16, const void* vring_f16,
                                          const int32_t* pos, int32_t heads, int32_t heads_kv, int32_t hd,
                                          int32_t ring, int32_t window, float scale, int32_t rows, float* part,
                                          float* out, void* q8, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    if (!talus::q36::dflash::attn_rows_ok(heads, heads_kv, hd, rows)) {
        tk_set_error(ctx, "tk_q36_dflash_block_attn_f16_q8: unsupported shape");
        return TK_ERR_UNSUPPORTED;
    }
    talus::q36::dflash::block_attn_f16_q8(q, kring_f16, vring_f16, pos, heads, heads_kv, hd, ring, window, scale, rows,
                                          part, out, q8, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_block_attn_f16_q8");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_gemm_f16(tk_ctx* ctx, const float* x_f32, uint16_t* x_f16, const uint16_t* w_f16, float* y_f32,
                                 int32_t T, int32_t N, int32_t K, float beta, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::gemm_f16(x_f32, x_f16, w_f16, y_f32, T, N, K, beta, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_gemm_f16");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_quant_head_q2(tk_ctx* ctx, const void* src, int32_t src_type, void* dst_q2, int32_t n_in,
                                      int32_t n_out, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::quant_head_q2(src, src_type, dst_q2, n_in, n_out, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_quant_head_q2");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_quant_head_q2_map(tk_ctx* ctx, const void* src, int32_t src_type, const int32_t* map,
                                          void* dst_q2, int32_t n_in, int32_t n_out, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::quant_head_q2_map(src, src_type, map, dst_q2, n_in, n_out, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_quant_head_q2_map");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_gemv_q2_head(tk_ctx* ctx, const void* w_q2, const void* x_q8, float* y, int32_t n_in,
                                     int32_t n_out, int32_t ncols, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::gemv_q2_head(w_q2, x_q8, y, n_in, n_out, ncols, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_gemv_q2_head");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_gemv_q2_head_sub(tk_ctx* ctx, const void* w_q2, const void* x_q8, float* y, int32_t n_in,
                                         int32_t n_out, int32_t ncols, int32_t prefix_rows, int32_t tail_delta,
                                         tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::gemv_q2_head(w_q2, x_q8, y, n_in, n_out, ncols, stream, prefix_rows, tail_delta);
    return check_last_cuda_error(ctx, "tk_q36_dflash_gemv_q2_head_sub");
    TK_TRY_END(ctx);
}

int32_t tk_q36_dflash_gemv_kq_multi(tk_ctx* ctx, int32_t ggml_type, const void* w, const void* x_q8, float* y,
                                    int32_t n_in, int32_t n_out, int32_t ncols, tk_stream stream) TK_NOEXCEPT {
    (void) ctx;
    return talus::q36::dflash::gemv_kq_multi(ggml_type, w, x_q8, y, n_in, n_out, ncols, stream);
}

tk_status tk_q36_dflash_top16_batched(tk_ctx* ctx, const float* logits, int32_t nv, int32_t ng, int32_t b1,
                                      const int32_t* map, const void* exact_head, int32_t exact_head_type,
                                      const void* x_q8, int32_t n_in, int32_t* cand, float* unary, float* scratch_v,
                                      int32_t* scratch_i, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::top16_batched(logits, nv, ng, b1, map, exact_head, exact_head_type, x_q8, n_in, cand, unary,
                                      scratch_v, scratch_i, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_top16_batched");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_top16_batched_sub(tk_ctx* ctx, const float* logits, int32_t nv, int32_t ng, int32_t b1,
                                          const int32_t* map, const void* exact_head, int32_t exact_head_type,
                                          const void* x_q8, int32_t n_in, int32_t* cand, float* unary, float* scratch_v,
                                          int32_t* scratch_i, int32_t prefix_rows, int32_t tail_delta,
                                          tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::top16_batched(logits, nv, ng, b1, map, exact_head, exact_head_type, x_q8, n_in, cand, unary,
                                      scratch_v, scratch_i, stream, prefix_rows, tail_delta);
    return check_last_cuda_error(ctx, "tk_q36_dflash_top16_batched_sub");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_pack_q4k_tile16(tk_ctx* ctx, const void* src_q4k, void* dst_tiled, int32_t n_in, int32_t n_out,
                                        tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::pack_q4k_tile16(src_q4k, dst_tiled, n_in, n_out, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_pack_q4k_tile16");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_pack_q6k_tile16(tk_ctx* ctx, const void* src_q6k, void* dst_tiled, int32_t n_in, int32_t n_out,
                                        tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::pack_q6k_tile16(src_q6k, dst_tiled, n_in, n_out, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_pack_q6k_tile16");
    TK_TRY_END(ctx);
}

int32_t tk_q36_dflash_gemv_tiled_multi(tk_ctx* ctx, int32_t ggml_type, int32_t n_mats, const void* const* w_ptrs,
                                       float* const* y_ptrs, const int32_t* m_outs, const void* x_q8, int32_t n_in,
                                       int32_t ncols, tk_stream stream) TK_NOEXCEPT {
    (void) ctx;
    return talus::q36::dflash::gemv_tiled_multi(ggml_type, n_mats, w_ptrs, y_ptrs, m_outs, x_q8, n_in, ncols, stream);
}

tk_status tk_q36_dflash_quant_taps5_q8(tk_ctx* ctx, const float* const* taps, void* out_q8, int32_t d_model,
                                       int32_t rows, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::quant_taps5_q8(taps, out_q8, d_model, rows, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_quant_taps5_q8");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_inject_kv_scatter_f16(tk_ctx* ctx, int32_t n_layers, float* const* k_ptrs,
                                              const float* const* v_ptrs, const float* const* k_norms,
                                              void* const* k_rings, void* const* v_rings, int32_t n_kv, int32_t hd,
                                              int32_t rows, const int32_t* pos_d, int32_t ring_len, float rope_theta,
                                              float rms_eps, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::inject_kv_scatter_f16(n_layers, k_ptrs, v_ptrs, k_norms, k_rings, v_rings, n_kv, hd, rows,
                                              pos_d, ring_len, rope_theta, rms_eps, stream, 0u);
    return check_last_cuda_error(ctx, "tk_q36_dflash_inject_kv_scatter_f16");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_inject_kv_scatter_f16_ex(tk_ctx* ctx, int32_t n_layers, float* const* k_ptrs,
                                                 const float* const* v_ptrs, const float* const* k_norms,
                                                 void* const* k_rings, void* const* v_rings, int32_t n_kv, int32_t hd,
                                                 int32_t rows, const int32_t* pos_d, int32_t ring_len, float rope_theta,
                                                 float rms_eps, uint32_t no_rope_mask, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::inject_kv_scatter_f16(n_layers, k_ptrs, v_ptrs, k_norms, k_rings, v_rings, n_kv, hd, rows,
                                              pos_d, ring_len, rope_theta, rms_eps, stream, no_rope_mask);
    return check_last_cuda_error(ctx, "tk_q36_dflash_inject_kv_scatter_f16_ex");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_dyn_conv_k_q8(tk_ctx* ctx, const float* x_in, const float* dyn, const float* base, float* out,
                                      void* q8, int32_t n, int32_t rows, int32_t group, int32_t side, int32_t ksize,
                                      tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::dyn_conv_k(x_in, dyn, base, out, n, rows, group, side, ksize, stream, q8);
    return check_last_cuda_error(ctx, "tk_q36_dflash_dyn_conv_k_q8");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_conv_add_norm_k_q8(tk_ctx* ctx, const float* in, const float* dyn, const float* base, float* x,
                                           const float* w, float* h_out, void* q8, int32_t n, int32_t rows,
                                           int32_t group, int32_t ksize, float eps, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::conv_add_norm_k(in, dyn, base, x, w, h_out, n, rows, group, ksize, eps, stream, q8);
    return check_last_cuda_error(ctx, "tk_q36_dflash_conv_add_norm_k_q8");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_top32_batched_sub(tk_ctx* ctx, const float* logits, int32_t nv, int32_t ng, int32_t b1,
                                          const int32_t* map, const void* exact_head, int32_t exact_head_type,
                                          const void* x_q8, int32_t n_in, int32_t* cand, float* unary, float* scratch_v,
                                          int32_t* scratch_i, int32_t prefix_rows, int32_t tail_delta,
                                          tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::top32_batched(logits, nv, ng, b1, map, exact_head, exact_head_type, x_q8, n_in, cand, unary,
                                      scratch_v, scratch_i, stream, prefix_rows, tail_delta);
    return check_last_cuda_error(ctx, "tk_q36_dflash_top32_batched_sub");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_select_chain32_q(tk_ctx* ctx, const int32_t* cand, const float* unary, const float* gate,
                                         const void* pred, const void* succ, const int32_t* anchor, int32_t* out,
                                         float* score, float* q, const float* tau, const uint32_t* seed,
                                         const uint32_t* ctr, int32_t n, tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::select_chain32_q(cand, unary, gate, pred, succ, anchor, out, score, q, tau, seed, ctr, n,
                                         stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_select_chain32_q");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_select_tree16(tk_ctx* ctx, const int32_t* cand, const float* unary, const float* gate,
                                      const void* pred, const void* succ, const int32_t* anchor, int32_t* out_tok,
                                      int32_t* out_parent, float* out_prob, int32_t* out_count, int32_t max_nodes,
                                      int32_t max_depth, int32_t max_branch, float min_branch_p,
                                      tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::select_tree16(cand, unary, gate, pred, succ, anchor, out_tok, out_parent, out_prob, out_count,
                                      max_nodes, max_depth, max_branch, min_branch_p, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_select_tree16");
    TK_TRY_END(ctx);
}

tk_status tk_q36_dflash_select_tree32(tk_ctx* ctx, const int32_t* cand, const float* unary, const float* gate,
                                      const void* pred, const void* succ, const int32_t* anchor, int32_t* out_tok,
                                      int32_t* out_parent, float* out_prob, int32_t* out_count, int32_t max_nodes,
                                      int32_t max_depth, int32_t max_branch, float min_branch_p,
                                      tk_stream stream) TK_NOEXCEPT {
    TK_TRY_BEGIN
    talus::q36::dflash::select_tree32(cand, unary, gate, pred, succ, anchor, out_tok, out_parent, out_prob, out_count,
                                      max_nodes, max_depth, max_branch, min_branch_p, stream);
    return check_last_cuda_error(ctx, "tk_q36_dflash_select_tree32");
    TK_TRY_END(ctx);
}

}  // extern "C"
