// NoPE MQA (16Q : 1KV, head_dim = 256) and DSA Lightning Indexer (4H x 128, top_k = 2048) HIP kernels.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "talus_nemochonk_kernels.h"

namespace {

constexpr int WS = 32;

inline int last() { return static_cast<int>(hipGetLastError()); }
inline hipStream_t S(void* s) { return reinterpret_cast<hipStream_t>(s); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, WS);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) r = warp_sum(r);
    if (threadIdx.x == 0) sh[0] = r;
    __syncthreads();
    r = sh[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ uint32_t float_to_sortable(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// Append K and V (F32) into F16 caches at rows [pos0 .. pos0 + T - 1]
__global__ void k_kv_store_f16(const float* __restrict__ k, const float* __restrict__ v,
                               __half* __restrict__ k_cache, __half* __restrict__ v_cache,
                               int pos0, int T, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * stride;
    if (idx >= total) return;
    const int t = idx / stride;
    const int i = idx - t * stride;
    const size_t dst_off = static_cast<size_t>(pos0 + t) * stride + i;
    k_cache[dst_off] = __float2half(k[idx]);
    v_cache[dst_off] = __float2half(v[idx]);
}

// LayerNorm(ik, ln_w, ln_b, eps) -> store as F16 into k_idx_cache[pos0 + t]
__global__ void k_idx_store_f16(const float* __restrict__ ik,
                                const float* __restrict__ ln_w,
                                const float* __restrict__ ln_b,
                                float ln_eps,
                                __half* __restrict__ k_idx_cache,
                                int pos0, int idx_dim) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const float* x = ik + static_cast<size_t>(t) * idx_dim;
    __half* dst = k_idx_cache + static_cast<size_t>(pos0 + t) * idx_dim;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < idx_dim; i += blockDim.x) sum += x[i];
    const float mean = block_sum(sum, sh) / static_cast<float>(idx_dim);

    float var = 0.0f;
    for (int i = threadIdx.x; i < idx_dim; i += blockDim.x) {
        const float d = x[i] - mean;
        var += d * d;
    }
    const float inv = rsqrtf(block_sum(var, sh) / static_cast<float>(idx_dim) + ln_eps);
    for (int i = threadIdx.x; i < idx_dim; i += blockDim.x) {
        float v = (x[i] - mean) * inv;
        if (ln_w) v *= ln_w[i];
        if (ln_b) v += ln_b[i];
        dst[i] = __float2half(v);
    }
}

// DSA Lightning Indexer scores:
//   scores[t][ik] = sum_{h=0..idx_heads-1} max(dot(q_idx[t, h], k_idx[ik]), 0) * (w_idx[t, h] * w_scale)
//   for ik <= pos0 + t, else -INFINITY.
// Grid: (ceil(n_kv / 4), T). Block: 128 threads = 4 warps (1 warp per key position ik).
__global__ void k_idx_scores(const float* __restrict__ q_idx,
                             const __half* __restrict__ k_idx_cache,
                             const float* __restrict__ w_idx,
                             float* __restrict__ scores,
                             int pos0, int n_kv, int idx_heads, int idx_dim, float w_scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ik = blockIdx.x * 4 + warp;
    const int t = blockIdx.y;
    if (ik >= n_kv) return;

    const int max_pos = pos0 + t;
    if (ik > max_pos) {
        if (lane == 0) scores[static_cast<size_t>(t) * n_kv + ik] = -INFINITY;
        return;
    }

    const __half* k_row = k_idx_cache + static_cast<size_t>(ik) * idx_dim;
    const float* q_tok = q_idx + static_cast<size_t>(t) * idx_heads * idx_dim;
    const float* w_tok = w_idx + static_cast<size_t>(t) * idx_heads;

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float* qh = q_tok + static_cast<size_t>(h) * idx_dim;
        float dot = 0.0f;
        for (int i = lane; i < idx_dim; i += 32) {
            dot = fmaf(qh[i], __half2float(k_row[i]), dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) {
            total += fmaxf(dot, 0.0f) * (w_tok[h] * w_scale);
        }
    }
    if (lane == 0) {
        scores[static_cast<size_t>(t) * n_kv + ik] = total;
    }
}

// Exact radix-select top-K on float scores[t][0..n_valid-1] -> topk_idx[t][0..top_k-1].
// Grid: T blocks. Block: 256 threads. Uses 1 KiB LDS histogram; handles arbitrary n_kv.
__global__ void k_idx_topk(const float* __restrict__ scores,
                           int32_t* __restrict__ topk_idx,
                           int pos0, int n_kv, int top_k) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem;
    __shared__ int s_gt_cnt;
    __shared__ int s_eq_cnt;

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_valid = min(pos0 + t + 1, n_kv);
    const float* sc = scores + static_cast<size_t>(t) * n_kv;
    int32_t* out = topk_idx + static_cast<size_t>(t) * top_k;

    if (n_valid <= top_k) {
        for (int i = tid; i < top_k; i += blockDim.x) {
            out[i] = (i < n_valid) ? i : -1;
        }
        return;
    }

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = top_k;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t mask = s_mask;
        for (int ik = tid; ik < n_valid; ik += blockDim.x) {
            const uint32_t key = float_to_sortable(sc[ik]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int cnt = static_cast<int>(hist[b]);
                if (cnt >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= cnt;
            }
            s_prefix |= (chosen << shift);
            s_mask |= (0xFFu << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const int need_eq = s_rem;

    if (tid == 0) {
        s_gt_cnt = 0;
        s_eq_cnt = 0;
    }
    __syncthreads();

    // First collect all strictly greater keys
    for (int ik = tid; ik < n_valid; ik += blockDim.x) {
        const uint32_t key = float_to_sortable(sc[ik]);
        if (key > thresh) {
            const int pos = atomicAdd(&s_gt_cnt, 1);
            if (pos < top_k) out[pos] = ik;
        }
    }
    __syncthreads();

    // Fill remaining slots with tie keys (key == thresh)
    const int base_eq = s_gt_cnt;
    for (int ik = tid; ik < n_valid; ik += blockDim.x) {
        const uint32_t key = float_to_sortable(sc[ik]);
        if (key == thresh) {
            const int eq_pos = atomicAdd(&s_eq_cnt, 1);
            if (eq_pos < need_eq && (base_eq + eq_pos) < top_k) {
                out[base_eq + eq_pos] = ik;
            }
        }
    }
}

// NoPE MQA attention (online softmax, FP32 accumulation).
// Grid: (n_heads, T). Block: 256 threads = 1 thread per head_dim element (supports head_dim <= 256).
// When topk_idx == nullptr: dense causal over ik in [0 .. pos0 + t].
// When topk_idx != nullptr: sparse over ik = topk_idx[t * top_k + j] for j in [0 .. top_k - 1] (skips < 0).
__global__ void k_mqa_attn(const float* __restrict__ q,
                           const __half* __restrict__ k_cache,
                           const __half* __restrict__ v_cache,
                           const int32_t* __restrict__ topk_idx,
                           int top_k,
                           float* __restrict__ out,
                           int pos0, int n_heads, int n_kv_heads, int head_dim, float scale) {
    __shared__ float sh[32];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const int kv_h = h / (n_heads / n_kv_heads);

    const float q_val = (d < head_dim) ? q[(static_cast<size_t>(t) * n_heads + h) * head_dim + d] : 0.0f;
    const int n_steps = (topk_idx != nullptr) ? top_k : (pos0 + t + 1);
    const int32_t* idx_row = topk_idx ? (topk_idx + static_cast<size_t>(t) * top_k) : nullptr;
    const size_t kv_row_stride = static_cast<size_t>(n_kv_heads) * head_dim;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (int step = 0; step < n_steps; ++step) {
        const int ik = idx_row ? idx_row[step] : step;
        if (ik < 0 || ik > pos0 + t) continue;

        const size_t kv_off = static_cast<size_t>(ik) * kv_row_stride + static_cast<size_t>(kv_h) * head_dim;
        const float k_val = (d < head_dim) ? __half2float(k_cache[kv_off + d]) : 0.0f;
        const float dot = block_sum(q_val * k_val, sh) * scale;

        const float m_new = fmaxf(m_max, dot);
        const float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float exp_cur = expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        const float v_val = (d < head_dim) ? __half2float(v_cache[kv_off + d]) : 0.0f;
        o_acc = o_acc * exp_old + exp_cur * v_val;
        m_max = m_new;
    }

    if (d < head_dim) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        out[(static_cast<size_t>(t) * n_heads + h) * head_dim + d] = o_acc * inv_l;
    }
}

}  // namespace

extern "C" {

int tkn_kv_store_f16(const float* k, const float* v, void* k_cache_f16, void* v_cache_f16,
                     int pos0, int T, int n_kv_heads, int head_dim, void* stream) {
    if (T <= 0 || n_kv_heads <= 0 || head_dim <= 0) return 0;
    const int stride = n_kv_heads * head_dim;
    const int total = T * stride;
    k_kv_store_f16<<<(total + 255) / 256, 256, 0, S(stream)>>>(
        k, v, static_cast<__half*>(k_cache_f16), static_cast<__half*>(v_cache_f16), pos0, T, stride);
    return last();
}

int tkn_idx_store_f16(const float* ik, const float* ln_w, const float* ln_b, float ln_eps,
                      void* k_idx_cache_f16, int pos0, int T, int idx_dim, void* stream) {
    if (T <= 0 || idx_dim <= 0) return 0;
    k_idx_store_f16<<<T, 128, 0, S(stream)>>>(
        ik, ln_w, ln_b, ln_eps, static_cast<__half*>(k_idx_cache_f16), pos0, idx_dim);
    return last();
}

int tkn_idx_scores(const float* q_idx, const void* k_idx_cache_f16, const float* w_idx,
                   float* scores, int pos0, int T, int idx_heads, int idx_dim,
                   float w_scale, void* stream) {
    if (T <= 0 || idx_heads <= 0 || idx_dim <= 0) return 0;
    const int n_kv = pos0 + T;
    if (n_kv <= 0) return 0;
    const dim3 grid((n_kv + 3) / 4, T, 1);
    k_idx_scores<<<grid, 128, 0, S(stream)>>>(
        q_idx, static_cast<const __half*>(k_idx_cache_f16), w_idx, scores,
        pos0, n_kv, idx_heads, idx_dim, w_scale);
    return last();
}

int tkn_idx_topk(const float* scores, int32_t* topk_idx,
                 int pos0, int T, int n_kv, int top_k, void* stream) {
    if (T <= 0 || n_kv <= 0 || top_k <= 0) return 0;
    k_idx_topk<<<T, 256, 0, S(stream)>>>(scores, topk_idx, pos0, n_kv, top_k);
    return last();
}

int tkn_mqa_attn(const float* q, const void* k_cache_f16, const void* v_cache_f16,
                 const int32_t* topk_idx, int top_k,
                 float* out, int pos0, int T, int n_heads, int n_kv_heads, int head_dim,
                 float scale, void* stream) {
    if (T <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || head_dim > 256) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const dim3 grid(n_heads, T, 1);
    k_mqa_attn<<<grid, 256, 0, S(stream)>>>(
        q, static_cast<const __half*>(k_cache_f16), static_cast<const __half*>(v_cache_f16),
        topk_idx, top_k, out, pos0, n_heads, n_kv_heads, head_dim, scale);
    return last();
}

}  // extern "C"
