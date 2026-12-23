// NoPE MQA (16Q : 1KV, head_dim = 256) and DSA Lightning Indexer (4H x 128, top_k = 2048) HIP kernels.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "talus_nemochonk_kernels.h"

namespace {

constexpr int WS = 32;

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define TKN_ATTN_GFX11 1
#else
#define TKN_ATTN_GFX11 0
#endif

inline int last() { return static_cast<int>(hipGetLastError()); }
inline hipStream_t S(void* s) { return reinterpret_cast<hipStream_t>(s); }

__device__ __forceinline__ float warp_sum(float v) {
#if TKN_ATTN_GFX11
#define TKN_DPP(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += TKN_DPP(v, 0x161);
    v += TKN_DPP(v, 0x162);
    v += TKN_DPP(v, 0x164);
    v += TKN_DPP(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef TKN_DPP
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, WS);
    return v;
#endif
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, WS));
    return v;
}

typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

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
__device__ __forceinline__ float hf_sat(float v) {
    return isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f);
}

__device__ __forceinline__ _Float16 hf_sat_f16(float v) {
    return static_cast<_Float16>(hf_sat(v));
}

__global__ void k_kv_store_f16(const float* __restrict__ k, const float* __restrict__ v,
                               __half* __restrict__ k_cache, __half* __restrict__ v_cache,
                               int pos0, int T, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * stride;
    if (idx >= total) return;
    const int t = idx / stride;
    const int i = idx - t * stride;
    const size_t dst_off = static_cast<size_t>(pos0 + t) * stride + i;
    k_cache[dst_off] = __float2half(hf_sat(k[idx]));
    v_cache[dst_off] = __float2half(hf_sat(v[idx]));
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
        dst[i] = __float2half(hf_sat(v));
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

// FlashDecoding Split-K scratch for MQA head_dim = 256 (lazy-allocated once, graph-safe!).
// Supports up to T <= 16, n_heads <= 32, SPLITS = 16 -> ~8.5 MiB max.
constexpr int MQA_SPLIT_K = 16;

struct MqaSplitScratch {
    float* part_o = nullptr;   // [T][n_heads][SPLITS][256]
    float* part_m = nullptr;   // [T][n_heads][SPLITS]
    float* part_l = nullptr;   // [T][n_heads][SPLITS]
    size_t cap_rows = 0;       // T * n_heads

    bool ensure(size_t rows) {
        if (rows <= cap_rows && part_o != nullptr) return true;
        const size_t alloc_rows = (rows > 512) ? rows : 512;
        if (part_o) (void)hipFree(part_o);
        if (part_m) (void)hipFree(part_m);
        if (part_l) (void)hipFree(part_l);
        part_o = part_m = part_l = nullptr;
        cap_rows = 0;
        if (hipMalloc(&part_o, alloc_rows * MQA_SPLIT_K * 256 * sizeof(float)) != hipSuccess ||
            hipMalloc(&part_m, alloc_rows * MQA_SPLIT_K * sizeof(float)) != hipSuccess ||
            hipMalloc(&part_l, alloc_rows * MQA_SPLIT_K * sizeof(float)) != hipSuccess) {
            return false;
        }
        cap_rows = alloc_rows;
        return true;
    }
};

static MqaSplitScratch g_mqa_split;          // graph-safe decode/verify scratch (never freed after capture)
static MqaSplitScratch g_mqa_split_prefill;  // prefill scratch for T > 16 (may grow without invalidating graphs)

// Phase 1: Split-K FlashDecoding for head_dim = 256.
// Grid: (ceil(n_heads / 4), T, MQA_SPLIT_K). Block: 128 threads = 4 warps (4 Q heads/CTA).
// Saturates all 40 CUs even for T = 1 (64 CTAs) with ZERO __syncthreads() per KV step!
__global__ void __launch_bounds__(128) k_mqa_attn_d256_split_p1(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int32_t* __restrict__ topk_idx,
    int top_k,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int pos0, int n_heads, int n_kv_heads, float scale) {
    constexpr int HD = 256;
    const int wv = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + wv;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    if (h >= n_heads) return;

    const int kv_h = h / (n_heads / n_kv_heads);
    const float* q_row = q + (static_cast<size_t>(t) * n_heads + h) * HD;
    float q_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        q_reg[2 * i + 0] = q_row[d0 + 0] * scale;
        q_reg[2 * i + 1] = q_row[d0 + 1] * scale;
    }

    const int n_steps = (topk_idx != nullptr) ? top_k : (pos0 + t + 1);
    const int chunk = (n_steps + MQA_SPLIT_K - 1) / MQA_SPLIT_K;
    const int s_beg = sp * chunk;
    const int s_end = min(s_beg + chunk, n_steps);

    const int32_t* idx_row = topk_idx ? (topk_idx + static_cast<size_t>(t) * top_k) : nullptr;
    const size_t kv_row_stride = static_cast<size_t>(n_kv_heads) * (HD / 2);
    const __half2* k_h2 = reinterpret_cast<const __half2*>(k_cache);
    const __half2* v_h2 = reinterpret_cast<const __half2*>(v_cache);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int step = s_beg; step < s_end; ++step) {
        const int ik = idx_row ? idx_row[step] : step;
        if (ik < 0 || ik > pos0 + t) continue;

        const size_t kv_off = static_cast<size_t>(ik) * kv_row_stride + static_cast<size_t>(kv_h) * (HD / 2);
        const __half2* kr = k_h2 + kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __half22float2(kr[i * 32 + lane]);
            dot = fmaf(q_reg[2 * i + 0], kf.x, fmaf(q_reg[2 * i + 1], kf.y, dot));
        }
        dot = warp_sum(dot);

        const float m_new = fmaxf(m_max, dot);
        const float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float exp_cur = expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;

        const __half2* vr = v_h2 + kv_off;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __half22float2(vr[i * 32 + lane]);
            o_acc[2 * i + 0] = fmaf(exp_cur, vf.x, o_acc[2 * i + 0] * exp_old);
            o_acc[2 * i + 1] = fmaf(exp_cur, vf.y, o_acc[2 * i + 1] * exp_old);
        }
        m_max = m_new;
    }

    const size_t row_id = static_cast<size_t>(t) * n_heads + h;
    const size_t slot = row_id * MQA_SPLIT_K + sp;
    if (lane == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
    float* po = part_o + slot * HD;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        po[d0 + 0] = o_acc[2 * i + 0];
        po[d0 + 1] = o_acc[2 * i + 1];
    }
}

// Phase 2: Combine MQA_SPLIT_K partial online-softmax results -> out[T][n_heads][256].
// Grid: (n_heads, T). Block: 256 threads (1 thread per head_dim element).
__global__ void __launch_bounds__(256) k_mqa_attn_d256_split_p2(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float* __restrict__ out,
    int n_heads) {
    constexpr int HD = 256;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const size_t row_id = static_cast<size_t>(t) * n_heads + h;
    const float* pm = part_m + row_id * MQA_SPLIT_K;
    const float* pl = part_l + row_id * MQA_SPLIT_K;
    const float* po = part_o + row_id * MQA_SPLIT_K * HD;

    float m_tot = -INFINITY;
#pragma unroll
    for (int sp = 0; sp < MQA_SPLIT_K; ++sp) m_tot = fmaxf(m_tot, pm[sp]);

    float l_tot = 0.0f;
    float o_tot = 0.0f;
#pragma unroll
    for (int sp = 0; sp < MQA_SPLIT_K; ++sp) {
        const float l = pl[sp];
        if (l > 0.0f) {
            const float w = expf(pm[sp] - m_tot);
            l_tot += l * w;
            o_tot = fmaf(w, po[sp * HD + d], o_tot);
        }
    }
    const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out[row_id * HD + d] = o_tot * inv;
}

// Fast Wave32 NoPE MQA attention (1 warp per Q head, 4 warps = 4 Q heads per CTA, ZERO __syncthreads() per KV step!).
// Specialized for head_dim = 256 (8 dims/lane = 4 __half2 loads per KV step, 18 regs/lane).
__global__ void __launch_bounds__(128) k_mqa_attn_d256(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int32_t* __restrict__ topk_idx,
    int top_k,
    float* __restrict__ out,
    int pos0, int n_heads, int n_kv_heads, float scale) {
    constexpr int HD = 256;
    const int wv = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + wv;
    const int t = blockIdx.y;
    if (h >= n_heads) return;

    const int kv_h = h / (n_heads / n_kv_heads);
    const float* q_row = q + (static_cast<size_t>(t) * n_heads + h) * HD;
    float q_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        q_reg[2 * i + 0] = q_row[d0 + 0] * scale;
        q_reg[2 * i + 1] = q_row[d0 + 1] * scale;
    }

    const int n_steps = (topk_idx != nullptr) ? top_k : (pos0 + t + 1);
    const int32_t* idx_row = topk_idx ? (topk_idx + static_cast<size_t>(t) * top_k) : nullptr;
    const size_t kv_row_stride = static_cast<size_t>(n_kv_heads) * (HD / 2);
    const __half2* k_h2 = reinterpret_cast<const __half2*>(k_cache);
    const __half2* v_h2 = reinterpret_cast<const __half2*>(v_cache);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int step = 0; step < n_steps; ++step) {
        const int ik = idx_row ? idx_row[step] : step;
        if (ik < 0 || ik > pos0 + t) continue;

        const size_t kv_off = static_cast<size_t>(ik) * kv_row_stride + static_cast<size_t>(kv_h) * (HD / 2);
        const __half2* kr = k_h2 + kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __half22float2(kr[i * 32 + lane]);
            dot = fmaf(q_reg[2 * i + 0], kf.x, fmaf(q_reg[2 * i + 1], kf.y, dot));
        }
        dot = warp_sum(dot);

        const float m_new = fmaxf(m_max, dot);
        const float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float exp_cur = expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;

        const __half2* vr = v_h2 + kv_off;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __half22float2(vr[i * 32 + lane]);
            o_acc[2 * i + 0] = fmaf(exp_cur, vf.x, o_acc[2 * i + 0] * exp_old);
            o_acc[2 * i + 1] = fmaf(exp_cur, vf.y, o_acc[2 * i + 1] * exp_old);
        }
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* o_row = out + (static_cast<size_t>(t) * n_heads + h) * HD;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        o_row[d0 + 0] = o_acc[2 * i + 0] * inv_l;
        o_row[d0 + 1] = o_acc[2 * i + 1] * inv_l;
    }
}

// Generic fallback NoPE MQA attention (for head_dim != 256).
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

// Device-pointer pos_d variants for HIP graph capture (zero recapture across pos = 0..idx_topk-1).
__global__ void k_kv_store_f16_posd(const float* __restrict__ k, const float* __restrict__ v,
                                    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
                                    const int32_t* __restrict__ pos_d, int T, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * stride;
    if (idx >= total) return;
    const int pos0 = pos_d[0];
    const int t = idx / stride;
    const int i = idx - t * stride;
    const size_t dst_off = static_cast<size_t>(pos0 + t) * stride + i;
    k_cache[dst_off] = __float2half(hf_sat(k[idx]));
    v_cache[dst_off] = __float2half(hf_sat(v[idx]));
}

__global__ void k_idx_store_f16_posd(const float* __restrict__ ik,
                                     const float* __restrict__ ln_w,
                                     const float* __restrict__ ln_b,
                                     float ln_eps,
                                     __half* __restrict__ k_idx_cache,
                                     const int32_t* __restrict__ pos_d, int idx_dim) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int pos0 = pos_d[0];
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
        dst[i] = __float2half(hf_sat(v));
    }
}

__global__ void __launch_bounds__(128) k_mqa_attn_d256_split_p1_posd(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ pos_d, int n_heads, int n_kv_heads, float scale) {
    constexpr int HD = 256;
    const int wv = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + wv;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    if (h >= n_heads) return;

    const int pos0 = pos_d[0];
    const int kv_h = h / (n_heads / n_kv_heads);
    const float* q_row = q + (static_cast<size_t>(t) * n_heads + h) * HD;
    float q_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        q_reg[2 * i + 0] = q_row[d0 + 0] * scale;
        q_reg[2 * i + 1] = q_row[d0 + 1] * scale;
    }

    const int n_steps = pos0 + t + 1;
    const int chunk = (n_steps + MQA_SPLIT_K - 1) / MQA_SPLIT_K;
    const int s_beg = sp * chunk;
    const int s_end = min(s_beg + chunk, n_steps);

    const size_t kv_row_stride = static_cast<size_t>(n_kv_heads) * (HD / 2);
    const __half2* k_h2 = reinterpret_cast<const __half2*>(k_cache);
    const __half2* v_h2 = reinterpret_cast<const __half2*>(v_cache);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int ik = s_beg; ik < s_end; ++ik) {
        const size_t kv_off = static_cast<size_t>(ik) * kv_row_stride + static_cast<size_t>(kv_h) * (HD / 2);
        const __half2* kr = k_h2 + kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __half22float2(kr[i * 32 + lane]);
            dot = fmaf(q_reg[2 * i + 0], kf.x, fmaf(q_reg[2 * i + 1], kf.y, dot));
        }
        dot = warp_sum(dot);

        const float m_new = fmaxf(m_max, dot);
        const float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float exp_cur = expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;

        const __half2* vr = v_h2 + kv_off;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __half22float2(vr[i * 32 + lane]);
            o_acc[2 * i + 0] = fmaf(exp_cur, vf.x, o_acc[2 * i + 0] * exp_old);
            o_acc[2 * i + 1] = fmaf(exp_cur, vf.y, o_acc[2 * i + 1] * exp_old);
        }
        m_max = m_new;
    }

    const size_t row_id = static_cast<size_t>(t) * n_heads + h;
    const size_t slot = row_id * MQA_SPLIT_K + sp;
    if (lane == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
    float* po = part_o + slot * HD;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        po[d0 + 0] = o_acc[2 * i + 0];
        po[d0 + 1] = o_acc[2 * i + 1];
    }
}

// Graph-capturable sparse DSA indexer scores with device-resident pos_d and fixed grid-stride loop.
// Grid: (G, T), Block: 128 (4 warps). Specialized fast path caches q_idx[t][0..3][0..127] in registers.
__global__ void __launch_bounds__(128) k_idx_scores_posd_4x128(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_idx_cache,
    const float* __restrict__ w_idx,
    float* __restrict__ scores,
    const int32_t* __restrict__ pos_d, int T, int ld_scores, float w_scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int pos0 = pos_d[0];
    const int n_kv = pos0 + T;
    const int max_pos = pos0 + t;

    const float* q_tok = q_idx + static_cast<size_t>(t) * 4 * 128;
    const float* w_tok = w_idx + static_cast<size_t>(t) * 4;
    float qr[4][4];
    float wr[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 qv = reinterpret_cast<const float4*>(q_tok + h * 128)[lane];
        qr[h][0] = qv.x;
        qr[h][1] = qv.y;
        qr[h][2] = qv.z;
        qr[h][3] = qv.w;
        wr[h] = w_tok[h] * w_scale;
    }

    const int stride_ik = gridDim.x * 4;
    float* sc_row = scores + static_cast<size_t>(t) * ld_scores;
    for (int ik = blockIdx.x * 4 + warp; ik < n_kv; ik += stride_ik) {
        if (ik > max_pos) {
            if (lane == 0) sc_row[ik] = -INFINITY;
            continue;
        }
        const __half* k_row = k_idx_cache + static_cast<size_t>(ik) * 128;
        const uint2 kv = reinterpret_cast<const uint2*>(k_row)[lane];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        const float k0 = f0.x, k1 = f0.y, k2 = f1.x, k3 = f1.y;
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = fmaf(qr[h][0], k0, fmaf(qr[h][1], k1, fmaf(qr[h][2], k2, qr[h][3] * k3)));
            dot = warp_sum(dot);
            if (lane == 0) total += fmaxf(dot, 0.0f) * wr[h];
        }
        if (lane == 0) sc_row[ik] = total;
    }
}

__global__ void __launch_bounds__(128) k_idx_scores_host_4x128(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_idx_cache,
    const float* __restrict__ w_idx,
    float* __restrict__ scores,
    int pos0, int T, int n_kv, float w_scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int max_pos = pos0 + t;

    const float* q_tok = q_idx + static_cast<size_t>(t) * 4 * 128;
    const float* w_tok = w_idx + static_cast<size_t>(t) * 4;
    float qr[4][4];
    float wr[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 qv = reinterpret_cast<const float4*>(q_tok + h * 128)[lane];
        qr[h][0] = qv.x;
        qr[h][1] = qv.y;
        qr[h][2] = qv.z;
        qr[h][3] = qv.w;
        wr[h] = w_tok[h] * w_scale;
    }

    const int stride_ik = gridDim.x * 4;
    float* sc_row = scores + static_cast<size_t>(t) * n_kv;
    for (int ik = blockIdx.x * 4 + warp; ik < n_kv; ik += stride_ik) {
        if (ik > max_pos) {
            if (lane == 0) sc_row[ik] = -INFINITY;
            continue;
        }
        const __half* k_row = k_idx_cache + static_cast<size_t>(ik) * 128;
        const uint2 kv = reinterpret_cast<const uint2*>(k_row)[lane];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        const float k0 = f0.x, k1 = f0.y, k2 = f1.x, k3 = f1.y;
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = fmaf(qr[h][0], k0, fmaf(qr[h][1], k1, fmaf(qr[h][2], k2, qr[h][3] * k3)));
            dot = warp_sum(dot);
            if (lane == 0) total += fmaxf(dot, 0.0f) * wr[h];
        }
        if (lane == 0) sc_row[ik] = total;
    }
}

__global__ void k_idx_scores_posd_generic(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_idx_cache,
    const float* __restrict__ w_idx,
    float* __restrict__ scores,
    const int32_t* __restrict__ pos_d, int T, int ld_scores,
    int idx_heads, int idx_dim, float w_scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int pos0 = pos_d[0];
    const int n_kv = pos0 + T;
    const int max_pos = pos0 + t;

    const float* q_tok = q_idx + static_cast<size_t>(t) * idx_heads * idx_dim;
    const float* w_tok = w_idx + static_cast<size_t>(t) * idx_heads;
    float* sc_row = scores + static_cast<size_t>(t) * ld_scores;
    const int stride_ik = gridDim.x * 4;
    for (int ik = blockIdx.x * 4 + warp; ik < n_kv; ik += stride_ik) {
        if (ik > max_pos) {
            if (lane == 0) sc_row[ik] = -INFINITY;
            continue;
        }
        const __half* k_row = k_idx_cache + static_cast<size_t>(ik) * idx_dim;
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = q_tok + static_cast<size_t>(h) * idx_dim;
            float dot = 0.0f;
            for (int i = lane; i < idx_dim; i += 32) {
                dot = fmaf(qh[i], __half2float(k_row[i]), dot);
            }
            dot = warp_sum(dot);
            if (lane == 0) total += fmaxf(dot, 0.0f) * (w_tok[h] * w_scale);
        }
        if (lane == 0) sc_row[ik] = total;
    }
}

// Graph-capturable radix-select top-K reading pos0 from pos_d[0] and scores stride ld_scores.
__global__ void k_idx_topk_posd(const float* __restrict__ scores,
                                int32_t* __restrict__ topk_idx,
                                const int32_t* __restrict__ pos_d, int ld_scores, int top_k) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem;
    __shared__ int s_gt_cnt;
    __shared__ int s_eq_cnt;

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos0 = pos_d[0];
    const int n_valid = min(pos0 + t + 1, ld_scores);
    const float* sc = scores + static_cast<size_t>(t) * ld_scores;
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

    for (int ik = tid; ik < n_valid; ik += blockDim.x) {
        const uint32_t key = float_to_sortable(sc[ik]);
        if (key > thresh) {
            const int pos = atomicAdd(&s_gt_cnt, 1);
            if (pos < top_k) out[pos] = ik;
        }
    }
    __syncthreads();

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

// Graph-capturable Split-K sparse DSA MQA FlashDecoding for head_dim = 256 reading pos0 from pos_d[0].
__global__ void __launch_bounds__(128) k_mqa_attn_d256_split_p1_sparse_posd(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int32_t* __restrict__ topk_idx,
    int top_k,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int32_t* __restrict__ pos_d, int n_heads, int n_kv_heads, float scale) {
    constexpr int HD = 256;
    const int wv = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + wv;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    if (h >= n_heads) return;

    const int max_pos = pos_d[0] + t;
    const int kv_h = h / (n_heads / n_kv_heads);
    const float* q_row = q + (static_cast<size_t>(t) * n_heads + h) * HD;
    float q_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        q_reg[2 * i + 0] = q_row[d0 + 0] * scale;
        q_reg[2 * i + 1] = q_row[d0 + 1] * scale;
    }

    const int chunk = (top_k + MQA_SPLIT_K - 1) / MQA_SPLIT_K;
    const int s_beg = sp * chunk;
    const int s_end = min(s_beg + chunk, top_k);

    const int32_t* idx_row = topk_idx + static_cast<size_t>(t) * top_k;
    const size_t kv_row_stride = static_cast<size_t>(n_kv_heads) * (HD / 2);
    const __half2* k_h2 = reinterpret_cast<const __half2*>(k_cache);
    const __half2* v_h2 = reinterpret_cast<const __half2*>(v_cache);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int step = s_beg; step < s_end; ++step) {
        const int ik = idx_row[step];
        if (ik < 0 || ik > max_pos) continue;

        const size_t kv_off = static_cast<size_t>(ik) * kv_row_stride + static_cast<size_t>(kv_h) * (HD / 2);
        const __half2* kr = k_h2 + kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __half22float2(kr[i * 32 + lane]);
            dot = fmaf(q_reg[2 * i + 0], kf.x, fmaf(q_reg[2 * i + 1], kf.y, dot));
        }
        dot = warp_sum(dot);

        const float m_new = fmaxf(m_max, dot);
        const float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float exp_cur = expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;

        const __half2* vr = v_h2 + kv_off;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __half22float2(vr[i * 32 + lane]);
            o_acc[2 * i + 0] = fmaf(exp_cur, vf.x, o_acc[2 * i + 0] * exp_old);
            o_acc[2 * i + 1] = fmaf(exp_cur, vf.y, o_acc[2 * i + 1] * exp_old);
        }
        m_max = m_new;
    }

    const size_t row_id = static_cast<size_t>(t) * n_heads + h;
    const size_t slot = row_id * MQA_SPLIT_K + sp;
    if (lane == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
    float* po = part_o + slot * HD;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        po[d0 + 0] = o_acc[2 * i + 0];
        po[d0 + 1] = o_acc[2 * i + 1];
    }
}

// ---- Wave32 FP16 WMMA DSA Lightning Indexer Scores (idx_heads == 4, idx_dim == 128, T >= 16) ----
// Grid: (ceil(n_kv / 64), ceil(T / 16)). Block: 128 threads (4 waves; each wave owns 16 keys).
// Shares K tile across all 16 query tokens (16x lower memory traffic) and computes 4-head dots via WMMA!
__global__ void __launch_bounds__(128) k_idx_scores_wmma(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_idx_cache,
    const float* __restrict__ w_idx,
    float* __restrict__ scores,
    int pos0, int T, int n_kv, float w_scale) {
#if TKN_ATTN_GFX11
    constexpr int D = 128;
    constexpr int KS = 136;  // padded stride to eliminate LDS bank conflicts
    __shared__ __attribute__((aligned(16))) _Float16 s_k[64][KS];
    __shared__ __attribute__((aligned(16))) _Float16 s_q[16][KS];
    __shared__ float s_w[16][4];

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int k0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 16;
    const int tn = min(16, T - t0);
    const int kn = min(64, n_kv - k0);

    // Load 64 K rows [64][128] FP16 into LDS (64 * 128 / 128 = 64 halfs/thread = 8 uint4 loads)
    for (int idx = tid; idx < 64 * (D / 8); idx += 128) {
        const int r = idx / (D / 8);
        const int c8 = (idx % (D / 8)) * 8;
        if (r < kn) {
            const uint4 v = *reinterpret_cast<const uint4*>(
                k_idx_cache + static_cast<size_t>(k0 + r) * D + c8);
            *reinterpret_cast<uint4*>(&s_k[r][c8]) = v;
        } else {
            *reinterpret_cast<uint4*>(&s_k[r][c8]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 64) {
        const int r = tid >> 2;
        const int h = tid & 3;
        s_w[r][h] = (r < tn) ? (w_idx[static_cast<size_t>(t0 + r) * 4 + h] * w_scale) : 0.0f;
    }
    __syncthreads();

    f32x8 total = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int h = 0; h < 4; ++h) {
        // Cooperatively cast q_idx[t0..t0+15][h][0..127] -> s_q[16][128] FP16
        for (int idx = tid; idx < 16 * (D / 2); idx += 128) {
            const int r = idx / (D / 2);
            const int c2 = (idx % (D / 2)) * 2;
            if (r < tn) {
                const float* qp = q_idx + (static_cast<size_t>(t0 + r) * 4 + h) * D + c2;
                s_q[r][c2 + 0] = hf_sat_f16(qp[0]);
                s_q[r][c2 + 1] = hf_sat_f16(qp[1]);
            } else {
                s_q[r][c2 + 0] = static_cast<_Float16>(0.0f);
                s_q[r][c2 + 1] = static_cast<_Float16>(0.0f);
            }
        }
        __syncthreads();

        f32x8 dot = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int d = 0; d < D; d += 16) {
            const f16x16 A = *reinterpret_cast<const f16x16*>(&s_q[l16][d]);
            const f16x16 B = *reinterpret_cast<const f16x16*>(&s_k[wv * 16 + l16][d]);
            dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, dot);
        }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int r = 2 * kk + hi;
            total[kk] += fmaxf(dot[kk], 0.0f) * s_w[r][h];
        }
        __syncthreads();
    }

    const int ik = k0 + wv * 16 + l16;
    if (ik < n_kv) {
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int r = 2 * kk + hi;
            const int t = t0 + r;
            if (t < T) {
                const int max_pos = pos0 + t;
                scores[static_cast<size_t>(t) * n_kv + ik] = (ik <= max_pos) ? total[kk] : -INFINITY;
            }
        }
    }
#else
    (void)q_idx; (void)k_idx_cache; (void)w_idx; (void)scores;
    (void)pos0; (void)T; (void)n_kv; (void)w_scale;
#endif
}

// ---- Wave32 FP16 WMMA NoPE MQA FlashAttention (16Q : 1KV, head_dim = 256, dense & sparse DSA!) ----
// Grid: (T). Block: 128 threads (4 waves).
// All 16 Q heads of token `t` share ONE load of each 32-key KV tile (16x lower KV bandwidth!)
// and run 100% FP16 WMMA on both Q@K^T and P@V with Wave32 DPP online softmax!
__global__ void __launch_bounds__(128) k_mqa_attn_d256_wmma(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int32_t* __restrict__ topk_idx,
    int top_k,
    float* __restrict__ out,
    int pos0, int n_kv_heads, float scale) {
#if TKN_ATTN_GFX11
    constexpr int HD = 256;
    constexpr int HS = 264;  // padded stride for bank-conflict-free LDS reads
    constexpr int BK = 32;
    __shared__ __attribute__((aligned(16))) _Float16 s_q[16][HS];
    __shared__ __attribute__((aligned(16))) _Float16 s_kv[BK][HS];
    __shared__ float s_part[2][16][BK];     // 2 D-halves of Q@K^T partial sums -> 4 KiB
    __shared__ __attribute__((aligned(16))) _Float16 s_p[16][BK];
    __shared__ int32_t s_ik[BK];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_rescale[16];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int max_pos = pos0 + t;

    // 1. Load Q[t][0..15][0..255] * scale -> s_q[16][256] FP16
    const float* q_tok = q + static_cast<size_t>(t) * 16 * HD;
    for (int idx = tid; idx < 16 * (HD / 2); idx += 128) {
        const int h = idx / (HD / 2);
        const int d2 = (idx % (HD / 2)) * 2;
        s_q[h][d2 + 0] = hf_sat_f16(q_tok[h * HD + d2 + 0] * scale);
        s_q[h][d2 + 1] = hf_sat_f16(q_tok[h * HD + d2 + 1] * scale);
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_rescale[tid] = 1.0f;
    }
    __syncthreads();

    const int n_steps = (topk_idx != nullptr) ? top_k : (max_pos + 1);
    const int32_t* idx_row = topk_idx ? (topk_idx + static_cast<size_t>(t) * top_k) : nullptr;
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * HD;

    // Persistent output accumulators: each wave wv owns 64 output dims (4 x 16-dim tiles)
    f32x8 o_acc[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        o_acc[m] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    for (int step0 = 0; step0 < n_steps; step0 += BK) {
        const int kn = min(BK, n_steps - step0);
        if (tid < BK) {
            int32_t ik = -1;
            if (tid < kn) {
                const int32_t cand = idx_row ? idx_row[step0 + tid] : (step0 + tid);
                if (cand >= 0 && cand <= max_pos) ik = cand;
            }
            s_ik[tid] = ik;
        }
        __syncthreads();

        // 2. Load 32 K rows into s_kv[32][256] (coalesced uint4 loads)
        for (int idx = tid; idx < BK * (HD / 8); idx += 128) {
            const int j = idx / (HD / 8);
            const int d8 = (idx % (HD / 8)) * 8;
            const int32_t ik = s_ik[j];
            if (ik >= 0) {
                const uint4 v = *reinterpret_cast<const uint4*>(
                    k_cache + static_cast<size_t>(ik) * kv_stride + d8);
                *reinterpret_cast<uint4*>(&s_kv[j][d8]) = v;
            } else {
                *reinterpret_cast<uint4*>(&s_kv[j][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 3. Q[16, 256] @ K[32, 256]^T via FP16 WMMA:
        //    waves 0,1 compute K[0..15] (d=0..127 and d=128..255);
        //    waves 2,3 compute K[16..31] (d=0..127 and d=128..255).
        const int k_blk = (wv >> 1) * 16;
        const int d_half = wv & 1;
        const int d_beg = d_half * 128;
        f32x8 sc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int d = 0; d < 128; d += 16) {
            const f16x16 A = *reinterpret_cast<const f16x16*>(&s_q[l16][d_beg + d]);
            const f16x16 B = *reinterpret_cast<const f16x16*>(&s_kv[k_blk + l16][d_beg + d]);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, sc);
        }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int h = 2 * kk + hi;
            s_part[d_half][h][k_blk + l16] = sc[kk];
        }
        __syncthreads();

        // 4. Online softmax over [16 heads][32 keys]: each wave processes 4 heads, lane 0..31 = keys 0..31!
        const bool key_valid = (s_ik[lane] >= 0);
#pragma unroll
        for (int hr = 0; hr < 4; ++hr) {
            const int h = wv * 4 + hr;
            const float score = key_valid ? (s_part[0][h][lane] + s_part[1][h][lane]) : -INFINITY;
            const float m_tile = warp_max(score);
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_tile);
            const float exp_old = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float p = (key_valid && m_new > -INFINITY) ? expf(score - m_new) : 0.0f;
            const float l_tile = warp_sum(p);
            s_p[h][lane] = static_cast<_Float16>(p);
            if (lane == 0) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * exp_old + l_tile;
                s_rescale[h] = exp_old;
            }
        }
        __syncthreads();

        // 5. Load 32 V rows into s_kv[32][256] (reusing s_kv!)
        for (int idx = tid; idx < BK * (HD / 8); idx += 128) {
            const int j = idx / (HD / 8);
            const int d8 = (idx % (HD / 8)) * 8;
            const int32_t ik = s_ik[j];
            if (ik >= 0) {
                const uint4 v = *reinterpret_cast<const uint4*>(
                    v_cache + static_cast<size_t>(ik) * kv_stride + d8);
                *reinterpret_cast<uint4*>(&s_kv[j][d8]) = v;
            } else {
                *reinterpret_cast<uint4*>(&s_kv[j][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 6. Rescale o_acc and accumulate P[16, 32] @ V[32, 256] via FP16 WMMA!
        float resc[8];
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) resc[kk] = s_rescale[2 * kk + hi];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                o_acc[m][kk] *= resc[kk];
            }
        }
        const int d_base = wv * 64;
#pragma unroll
        for (int jb = 0; jb < 2; ++jb) {
            const f16x16 A = *reinterpret_cast<const f16x16*>(&s_p[l16][jb * 16]);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int d_col = d_base + m * 16 + l16;
                f16x16 B;
#pragma unroll
                for (int jj = 0; jj < 16; ++jj) {
                    B[jj] = s_kv[jb * 16 + jj][d_col];
                }
                o_acc[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, o_acc[m]);
            }
        }
        __syncthreads();
    }

    // 7. Normalize by s_l[h] and store out[t][0..15][0..255]
    float inv_l[8];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const float l = s_l[2 * kk + hi];
        inv_l[kk] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
    const int d_base = wv * 64;
    float* o_tok = out + static_cast<size_t>(t) * 16 * HD;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int d_col = d_base + m * 16 + l16;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int h = 2 * kk + hi;
            o_tok[h * HD + d_col] = o_acc[m][kk] * inv_l[kk];
        }
    }
#else
    (void)q; (void)k_cache; (void)v_cache; (void)topk_idx; (void)top_k;
    (void)out; (void)pos0; (void)n_kv_heads; (void)scale;
#endif
}

// ---- Slot-independent tkn_slot_view_t shims for B=1 HIP graph capture across all slots & KV sizes ----
__global__ void k_kv_store_f16_view(const float* __restrict__ k, const float* __restrict__ v,
                                    const tkn_slot_view_t* __restrict__ view, int layer_idx,
                                    int T, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * stride;
    if (idx >= total) return;
    const int pos0 = view->pos;
    auto* k_cache = static_cast<__half*>(view->mqa_k[layer_idx]);
    auto* v_cache = static_cast<__half*>(view->mqa_v[layer_idx]);
    const int t = idx / stride;
    const int i = idx - t * stride;
    const size_t dst_off = static_cast<size_t>(pos0 + t) * stride + i;
    k_cache[dst_off] = __float2half(hf_sat(k[idx]));
    v_cache[dst_off] = __float2half(hf_sat(v[idx]));
}

__global__ void k_idx_store_f16_view(const float* __restrict__ ik,
                                     const float* __restrict__ ln_w,
                                     const float* __restrict__ ln_b,
                                     float ln_eps,
                                     const tkn_slot_view_t* __restrict__ view, int layer_idx,
                                     int idx_dim) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int pos0 = view->pos;
    auto* k_idx_cache = static_cast<__half*>(view->mqa_k_idx[layer_idx]);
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
        dst[i] = __float2half(hf_sat(v));
    }
}

__global__ void __launch_bounds__(128) k_mqa_attn_d256_split_p1_view(
    const float* __restrict__ q,
    const tkn_slot_view_t* __restrict__ view, int layer_idx,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int n_heads, int n_kv_heads, float scale) {
    constexpr int HD = 256;
    const int wv = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + wv;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    if (h >= n_heads) return;

    const int pos0 = view->pos;
    const auto* k_h2 = static_cast<const __half2*>(view->mqa_k[layer_idx]);
    const auto* v_h2 = static_cast<const __half2*>(view->mqa_v[layer_idx]);
    const int kv_h = h / (n_heads / n_kv_heads);
    const float* q_row = q + (static_cast<size_t>(t) * n_heads + h) * HD;
    float q_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        q_reg[2 * i + 0] = q_row[d0 + 0] * scale;
        q_reg[2 * i + 1] = q_row[d0 + 1] * scale;
    }

    const int n_steps = pos0 + t + 1;
    const int chunk = (n_steps + MQA_SPLIT_K - 1) / MQA_SPLIT_K;
    const int s_beg = sp * chunk;
    const int s_end = min(s_beg + chunk, n_steps);
    const size_t kv_row_stride = static_cast<size_t>(n_kv_heads) * (HD / 2);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int ik = s_beg; ik < s_end; ++ik) {
        const size_t kv_off = static_cast<size_t>(ik) * kv_row_stride + static_cast<size_t>(kv_h) * (HD / 2);
        const __half2* kr = k_h2 + kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __half22float2(kr[i * 32 + lane]);
            dot = fmaf(q_reg[2 * i + 0], kf.x, fmaf(q_reg[2 * i + 1], kf.y, dot));
        }
        dot = warp_sum(dot);

        const float m_new = fmaxf(m_max, dot);
        const float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float exp_cur = expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;

        const __half2* vr = v_h2 + kv_off;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __half22float2(vr[i * 32 + lane]);
            o_acc[2 * i + 0] = fmaf(exp_cur, vf.x, o_acc[2 * i + 0] * exp_old);
            o_acc[2 * i + 1] = fmaf(exp_cur, vf.y, o_acc[2 * i + 1] * exp_old);
        }
        m_max = m_new;
    }

    const size_t row_id = static_cast<size_t>(t) * n_heads + h;
    const size_t slot = row_id * MQA_SPLIT_K + sp;
    if (lane == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
    float* po = part_o + slot * HD;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        po[d0 + 0] = o_acc[2 * i + 0];
        po[d0 + 1] = o_acc[2 * i + 1];
    }
}

// Single-pass k_idx_cache scan for 2 <= T <= 4 verify windows: stages Q[T][4][4][32] in 8 KiB
// bank-conflict-free LDS so k_idx_cache is read ONCE from DRAM instead of T times (3x-4x less BW!).
template <bool USE_VIEW>
__global__ void __launch_bounds__(128) k_idx_scores_4x128_t4(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_idx_cache_in,
    const float* __restrict__ w_idx,
    float* __restrict__ scores,
    const int32_t* __restrict__ pos_d, int ld_in,
    const tkn_slot_view_t* __restrict__ view, int layer_idx,
    int T, float w_scale) {
    __shared__ float s_q[4][4][4][32];  // 8 KiB, zero bank conflicts on lane 0..31
    __shared__ float s_w[4][4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int pos0 = USE_VIEW ? view->pos : pos_d[0];
    const int ld_scores = USE_VIEW ? view->ld_scores : ld_in;
    const __half* k_idx_cache = USE_VIEW
        ? static_cast<const __half*>(view->mqa_k_idx[layer_idx])
        : k_idx_cache_in;
    const int n_kv = pos0 + T;

    // Cooperatively load Q[0..T][4][128] -> s_q[t][h][0..3][lane] (128 threads = 4 warps = 4 heads!)
    for (int t = 0; t < T; ++t) {
        const float4 qv = reinterpret_cast<const float4*>(
            q_idx + (static_cast<size_t>(t) * 4 + warp) * 128)[lane];
        s_q[t][warp][0][lane] = qv.x;
        s_q[t][warp][1][lane] = qv.y;
        s_q[t][warp][2][lane] = qv.z;
        s_q[t][warp][3][lane] = qv.w;
        if (lane == 0) {
            s_w[t][warp] = w_idx[static_cast<size_t>(t) * 4 + warp] * w_scale;
        }
    }
    __syncthreads();

    const int stride_ik = gridDim.x * 4;
    for (int ik = blockIdx.x * 4 + warp; ik < n_kv; ik += stride_ik) {
        const __half* k_row = k_idx_cache + static_cast<size_t>(ik) * 128;
        const uint2 kv = reinterpret_cast<const uint2*>(k_row)[lane];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        const float k0 = f0.x, k1 = f0.y, k2 = f1.x, k3 = f1.y;

        for (int t = 0; t < T; ++t) {
            float* sc_row = scores + static_cast<size_t>(t) * ld_scores;
            if (ik > pos0 + t) {
                if (lane == 0) sc_row[ik] = -INFINITY;
                continue;
            }
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dot = fmaf(s_q[t][h][0][lane], k0,
                            fmaf(s_q[t][h][1][lane], k1,
                            fmaf(s_q[t][h][2][lane], k2,
                                 s_q[t][h][3][lane] * k3)));
                dot = warp_sum(dot);
                if (lane == 0) total += fmaxf(dot, 0.0f) * s_w[t][h];
            }
            if (lane == 0) sc_row[ik] = total;
        }
    }
}

__global__ void __launch_bounds__(128) k_idx_scores_view_4x128(
    const float* __restrict__ q_idx,
    const tkn_slot_view_t* __restrict__ view, int layer_idx,
    const float* __restrict__ w_idx,
    float* __restrict__ scores, int T, float w_scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int pos0 = view->pos;
    const int ld_scores = view->ld_scores;
    const auto* k_idx_cache = static_cast<const __half*>(view->mqa_k_idx[layer_idx]);
    const int n_kv = pos0 + T;
    const int max_pos = pos0 + t;

    const float* q_tok = q_idx + static_cast<size_t>(t) * 4 * 128;
    const float* w_tok = w_idx + static_cast<size_t>(t) * 4;
    float qr[4][4];
    float wr[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 qv = reinterpret_cast<const float4*>(q_tok + h * 128)[lane];
        qr[h][0] = qv.x;
        qr[h][1] = qv.y;
        qr[h][2] = qv.z;
        qr[h][3] = qv.w;
        wr[h] = w_tok[h] * w_scale;
    }

    const int stride_ik = gridDim.x * 4;
    float* sc_row = scores + static_cast<size_t>(t) * ld_scores;
    for (int ik = blockIdx.x * 4 + warp; ik < n_kv; ik += stride_ik) {
        if (ik > max_pos) {
            if (lane == 0) sc_row[ik] = -INFINITY;
            continue;
        }
        const __half* k_row = k_idx_cache + static_cast<size_t>(ik) * 128;
        const uint2 kv = reinterpret_cast<const uint2*>(k_row)[lane];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        const float k0 = f0.x, k1 = f0.y, k2 = f1.x, k3 = f1.y;
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = fmaf(qr[h][0], k0, fmaf(qr[h][1], k1, fmaf(qr[h][2], k2, qr[h][3] * k3)));
            dot = warp_sum(dot);
            if (lane == 0) total += fmaxf(dot, 0.0f) * wr[h];
        }
        if (lane == 0) sc_row[ik] = total;
    }
}

__global__ void k_idx_topk_view(const float* __restrict__ scores,
                                int32_t* __restrict__ topk_idx,
                                const tkn_slot_view_t* __restrict__ view, int top_k) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem;
    __shared__ int s_gt_cnt;
    __shared__ int s_eq_cnt;

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos0 = view->pos;
    const int ld_scores = view->ld_scores;
    const int n_valid = min(pos0 + t + 1, ld_scores);
    const float* sc = scores + static_cast<size_t>(t) * ld_scores;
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

    for (int ik = tid; ik < n_valid; ik += blockDim.x) {
        const uint32_t key = float_to_sortable(sc[ik]);
        if (key > thresh) {
            const int pos = atomicAdd(&s_gt_cnt, 1);
            if (pos < top_k) out[pos] = ik;
        }
    }
    __syncthreads();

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

__global__ void __launch_bounds__(128) k_mqa_attn_d256_split_p1_sparse_view(
    const float* __restrict__ q,
    const tkn_slot_view_t* __restrict__ view, int layer_idx,
    const int32_t* __restrict__ topk_idx, int top_k,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int n_heads, int n_kv_heads, float scale) {
    constexpr int HD = 256;
    const int wv = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + wv;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    if (h >= n_heads) return;

    const int max_pos = view->pos + t;
    const auto* k_h2 = static_cast<const __half2*>(view->mqa_k[layer_idx]);
    const auto* v_h2 = static_cast<const __half2*>(view->mqa_v[layer_idx]);
    const int kv_h = h / (n_heads / n_kv_heads);
    const float* q_row = q + (static_cast<size_t>(t) * n_heads + h) * HD;
    float q_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        q_reg[2 * i + 0] = q_row[d0 + 0] * scale;
        q_reg[2 * i + 1] = q_row[d0 + 1] * scale;
    }

    const int chunk = (top_k + MQA_SPLIT_K - 1) / MQA_SPLIT_K;
    const int s_beg = sp * chunk;
    const int s_end = min(s_beg + chunk, top_k);

    const int32_t* idx_row = topk_idx + static_cast<size_t>(t) * top_k;
    const size_t kv_row_stride = static_cast<size_t>(n_kv_heads) * (HD / 2);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int step = s_beg; step < s_end; ++step) {
        const int ik = idx_row[step];
        if (ik < 0 || ik > max_pos) continue;

        const size_t kv_off = static_cast<size_t>(ik) * kv_row_stride + static_cast<size_t>(kv_h) * (HD / 2);
        const __half2* kr = k_h2 + kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __half22float2(kr[i * 32 + lane]);
            dot = fmaf(q_reg[2 * i + 0], kf.x, fmaf(q_reg[2 * i + 1], kf.y, dot));
        }
        dot = warp_sum(dot);

        const float m_new = fmaxf(m_max, dot);
        const float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float exp_cur = expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;

        const __half2* vr = v_h2 + kv_off;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __half22float2(vr[i * 32 + lane]);
            o_acc[2 * i + 0] = fmaf(exp_cur, vf.x, o_acc[2 * i + 0] * exp_old);
            o_acc[2 * i + 1] = fmaf(exp_cur, vf.y, o_acc[2 * i + 1] * exp_old);
        }
        m_max = m_new;
    }

    const size_t row_id = static_cast<size_t>(t) * n_heads + h;
    const size_t slot = row_id * MQA_SPLIT_K + sp;
    if (lane == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
    float* po = part_o + slot * HD;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        po[d0 + 0] = o_acc[2 * i + 0];
        po[d0 + 1] = o_acc[2 * i + 1];
    }
}

// Pre-allocated scratch for 32-CTA parallel split-K top-K (graph-capturable, zero malloc in capture).
constexpr int TOPK_SPLIT_G = 32;
constexpr int TOPK_BINS = 2048;       // 11-bit MSB histogram (sign + 8-bit exp + top 2 mantissa bits)
constexpr int TOPK_MAX_CAND = 8192;   // per-row candidate buffer for ties in cutoff bin

struct TopkSplitMeta {
    uint32_t b_cut;
    int32_t gt_total;
    int32_t need_eq;
    int32_t gt_cnt;
    int32_t cand_cnt;
    int32_t n_valid;
};

struct TopkSplitScratch {
    uint32_t* part_hist = nullptr;  // [cap_rows][TOPK_SPLIT_G][TOPK_BINS]
    TopkSplitMeta* meta = nullptr;  // [cap_rows]
    int32_t* cand_idx = nullptr;    // [cap_rows][TOPK_MAX_CAND]
    uint32_t* cand_key = nullptr;   // [cap_rows][TOPK_MAX_CAND]
    int cap_rows = 0;

    bool ensure(int rows) {
        if (rows <= cap_rows && part_hist != nullptr) return true;
        const int nr = (rows > 16) ? rows : 16;
        if (part_hist) (void)hipFree(part_hist);
        if (meta) (void)hipFree(meta);
        if (cand_idx) (void)hipFree(cand_idx);
        if (cand_key) (void)hipFree(cand_key);
        part_hist = nullptr; meta = nullptr; cand_idx = nullptr; cand_key = nullptr; cap_rows = 0;
        if (hipMalloc(&part_hist, static_cast<size_t>(nr) * TOPK_SPLIT_G * TOPK_BINS * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(&meta,      static_cast<size_t>(nr) * sizeof(TopkSplitMeta)) != hipSuccess ||
            hipMalloc(&cand_idx,  static_cast<size_t>(nr) * TOPK_MAX_CAND * sizeof(int32_t)) != hipSuccess ||
            hipMalloc(&cand_key,  static_cast<size_t>(nr) * TOPK_MAX_CAND * sizeof(uint32_t)) != hipSuccess) {
            return false;
        }
        cap_rows = nr;
        return true;
    }
};

static TopkSplitScratch g_topk_split;

// MODE: 0 = host pos0, 1 = device pos_d, 2 = device tkn_slot_view_t
template <int MODE>
__device__ __forceinline__ void topk_load_bounds(
    int pos0_host, const int32_t* pos_d, int ld_in, const tkn_slot_view_t* view, int t,
    int& n_valid, int& ld_scores) {
    const int pos0 = (MODE == 2) ? view->pos : ((MODE == 1) ? pos_d[0] : pos0_host);
    ld_scores = (MODE == 2) ? view->ld_scores : ld_in;
    n_valid = min(pos0 + t + 1, ld_scores);
}

// Pass 1: 32 CTAs/row scan scores[t][0..n_valid) once -> 2048-bin 11-bit histograms.
template <int MODE>
__global__ void __launch_bounds__(256) k_topk_split_hist(
    const float* __restrict__ scores,
    int pos0_host, const int32_t* __restrict__ pos_d, int ld_in,
    const tkn_slot_view_t* __restrict__ view,
    int top_k, uint32_t* __restrict__ part_hist) {
    __shared__ uint32_t hist[TOPK_BINS];
    const int g = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;

    int n_valid = 0, ld_scores = 0;
    topk_load_bounds<MODE>(pos0_host, pos_d, ld_in, view, t, n_valid, ld_scores);
    if (n_valid <= top_k) return;

#pragma unroll
    for (int b = tid; b < TOPK_BINS; b += 256) hist[b] = 0u;
    __syncthreads();

    const int chunk = (n_valid + TOPK_SPLIT_G - 1) / TOPK_SPLIT_G;
    const int beg = g * chunk;
    const int end = min(beg + chunk, n_valid);
    const float* sc = scores + static_cast<size_t>(t) * ld_scores;
    for (int ik = beg + tid; ik < end; ik += 256) {
        const uint32_t key = float_to_sortable(sc[ik]);
        atomicAdd(&hist[key >> 21], 1u);
    }
    __syncthreads();

    uint32_t* dst = part_hist + (static_cast<size_t>(t) * TOPK_SPLIT_G + g) * TOPK_BINS;
#pragma unroll
    for (int b = tid; b < TOPK_BINS; b += 256) dst[b] = hist[b];
}

// Pass 2: 1 CTA/row reduces 32 partial histograms -> exact 11-bit cutoff bin b_cut.
template <int MODE>
__global__ void __launch_bounds__(256) k_topk_split_find(
    int pos0_host, const int32_t* __restrict__ pos_d, int ld_in,
    const tkn_slot_view_t* __restrict__ view,
    int top_k, const uint32_t* __restrict__ part_hist,
    TopkSplitMeta* __restrict__ meta_arr) {
    __shared__ uint32_t tot[TOPK_BINS];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;

    int n_valid = 0, ld_scores = 0;
    topk_load_bounds<MODE>(pos0_host, pos_d, ld_in, view, t, n_valid, ld_scores);
    if (n_valid <= top_k) {
        if (tid == 0) {
            meta_arr[t] = {0u, 0, 0, 0, 0, n_valid};
        }
        return;
    }

    const uint32_t* base = part_hist + static_cast<size_t>(t) * TOPK_SPLIT_G * TOPK_BINS;
    for (int b = tid; b < TOPK_BINS; b += 256) {
        uint32_t s = 0u;
#pragma unroll
        for (int g = 0; g < TOPK_SPLIT_G; ++g) {
            s += base[g * TOPK_BINS + b];
        }
        tot[b] = s;
    }
    __syncthreads();

    if (tid == 0) {
        int rem = top_k;
        int gt_tot = 0;
        uint32_t b_cut = 0u;
        for (int b = TOPK_BINS - 1; b >= 0; --b) {
            const int cnt = static_cast<int>(tot[b]);
            if (cnt >= rem) {
                b_cut = static_cast<uint32_t>(b);
                break;
            }
            gt_tot += cnt;
            rem -= cnt;
        }
        meta_arr[t] = {b_cut, gt_tot, rem, 0, 0, n_valid};
    }
}

// Pass 3: 32 CTAs/row emit all bin > b_cut directly to topk_idx, and collect bin == b_cut candidates.
template <int MODE>
__global__ void __launch_bounds__(256) k_topk_split_gather(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_idx,
    int pos0_host, const int32_t* __restrict__ pos_d, int ld_in,
    const tkn_slot_view_t* __restrict__ view,
    int top_k,
    TopkSplitMeta* __restrict__ meta_arr,
    int32_t* __restrict__ cand_idx_all,
    uint32_t* __restrict__ cand_key_all) {
    const int g = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;

    int n_valid = 0, ld_scores = 0;
    topk_load_bounds<MODE>(pos0_host, pos_d, ld_in, view, t, n_valid, ld_scores);
    int32_t* out = topk_idx + static_cast<size_t>(t) * top_k;
    if (n_valid <= top_k) {
        if (g == 0) {
            for (int i = tid; i < top_k; i += 256) {
                out[i] = (i < n_valid) ? i : -1;
            }
        }
        return;
    }

    TopkSplitMeta& m = meta_arr[t];
    const uint32_t b_cut = m.b_cut;
    const int chunk = (n_valid + TOPK_SPLIT_G - 1) / TOPK_SPLIT_G;
    const int beg = g * chunk;
    const int end = min(beg + chunk, n_valid);
    const float* sc = scores + static_cast<size_t>(t) * ld_scores;
    int32_t* c_idx = cand_idx_all + static_cast<size_t>(t) * TOPK_MAX_CAND;
    uint32_t* c_key = cand_key_all + static_cast<size_t>(t) * TOPK_MAX_CAND;

    for (int ik = beg + tid; ik < end; ik += 256) {
        const uint32_t key = float_to_sortable(sc[ik]);
        const uint32_t bin = key >> 21;
        if (bin > b_cut) {
            const int pos = atomicAdd(&m.gt_cnt, 1);
            if (pos < top_k) out[pos] = ik;
        } else if (bin == b_cut) {
            const int pos = atomicAdd(&m.cand_cnt, 1);
            if (pos < TOPK_MAX_CAND) {
                c_idx[pos] = ik;
                c_key[pos] = key;
            }
        }
    }
}

// Pass 4: 1 CTA/row resolves exact remaining need_eq items inside b_cut (fast on small cand list,
// exact full-scan fallback if cand_cnt > TOPK_MAX_CAND).
template <int MODE>
__global__ void __launch_bounds__(256) k_topk_split_finish(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_idx,
    int pos0_host, const int32_t* __restrict__ pos_d, int ld_in,
    const tkn_slot_view_t* __restrict__ view,
    int top_k,
    const TopkSplitMeta* __restrict__ meta_arr,
    const int32_t* __restrict__ cand_idx_all,
    const uint32_t* __restrict__ cand_key_all) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem;
    __shared__ int s_gt_cnt;
    __shared__ int s_eq_cnt;

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const TopkSplitMeta m = meta_arr[t];
    if (m.n_valid <= top_k || m.need_eq <= 0) return;

    int32_t* out = topk_idx + static_cast<size_t>(t) * top_k;
    const int base_out = m.gt_total;
    const int need = m.need_eq;

    if (m.cand_cnt <= TOPK_MAX_CAND) {
        const int nc = m.cand_cnt;
        const int32_t* c_idx = cand_idx_all + static_cast<size_t>(t) * TOPK_MAX_CAND;
        const uint32_t* c_key = cand_key_all + static_cast<size_t>(t) * TOPK_MAX_CAND;

        if (tid == 0) {
            s_prefix = m.b_cut << 21;
            s_mask = 0xFFE00000u;
            s_rem = need;
        }
        __syncthreads();

        const int shifts[3] = {13, 5, 0};
        const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x1Fu};
        for (int pass = 0; pass < 3; ++pass) {
            const int sh = shifts[pass];
            const uint32_t bm = bmasks[pass];
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t prefix = s_prefix;
            const uint32_t mask = s_mask;
            for (int i = tid; i < nc; i += 256) {
                const uint32_t key = c_key[i];
                if ((key & mask) == prefix) {
                    atomicAdd(&hist[(key >> sh) & bm], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int rem = s_rem;
                uint32_t chosen = 0u;
                for (int b = static_cast<int>(bm); b >= 0; --b) {
                    const int cnt = static_cast<int>(hist[b]);
                    if (cnt >= rem) {
                        chosen = static_cast<uint32_t>(b);
                        break;
                    }
                    rem -= cnt;
                }
                s_prefix |= (chosen << sh);
                s_mask |= (bm << sh);
                s_rem = rem;
            }
            __syncthreads();
        }
        const uint32_t thresh = s_prefix;
        const int need_eq = s_rem;
        if (tid == 0) { s_gt_cnt = 0; s_eq_cnt = 0; }
        __syncthreads();
        for (int i = tid; i < nc; i += 256) {
            if (c_key[i] > thresh) {
                const int p = atomicAdd(&s_gt_cnt, 1);
                if (base_out + p < top_k) out[base_out + p] = c_idx[i];
            }
        }
        __syncthreads();
        const int eq_base = base_out + s_gt_cnt;
        for (int i = tid; i < nc; i += 256) {
            if (c_key[i] == thresh) {
                const int p = atomicAdd(&s_eq_cnt, 1);
                if (p < need_eq && eq_base + p < top_k) out[eq_base + p] = c_idx[i];
            }
        }
        return;
    }

    // Rare exact fallback when > TOPK_MAX_CAND elements fall in b_cut (e.g. massive tie flood).
    int n_valid = 0, ld_scores = 0;
    topk_load_bounds<MODE>(pos0_host, pos_d, ld_in, view, t, n_valid, ld_scores);
    const float* sc = scores + static_cast<size_t>(t) * ld_scores;
    if (tid == 0) {
        s_prefix = m.b_cut << 21;
        s_mask = 0xFFE00000u;
        s_rem = need;
    }
    __syncthreads();
    const int shifts[3] = {13, 5, 0};
    const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x1Fu};
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = shifts[pass];
        const uint32_t bm = bmasks[pass];
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t mask = s_mask;
        for (int ik = tid; ik < n_valid; ik += 256) {
            const uint32_t key = float_to_sortable(sc[ik]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> sh) & bm], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = static_cast<int>(bm); b >= 0; --b) {
                const int cnt = static_cast<int>(hist[b]);
                if (cnt >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= cnt;
            }
            s_prefix |= (chosen << sh);
            s_mask |= (bm << sh);
            s_rem = rem;
        }
        __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    const int need_eq = s_rem;
    if (tid == 0) { s_gt_cnt = 0; s_eq_cnt = 0; }
    __syncthreads();
    const uint32_t b_cut = m.b_cut;
    for (int ik = tid; ik < n_valid; ik += 256) {
        const uint32_t key = float_to_sortable(sc[ik]);
        if ((key >> 21) == b_cut && key > thresh) {
            const int p = atomicAdd(&s_gt_cnt, 1);
            if (base_out + p < top_k) out[base_out + p] = ik;
        }
    }
    __syncthreads();
    const int eq_base = base_out + s_gt_cnt;
    for (int ik = tid; ik < n_valid; ik += 256) {
        const uint32_t key = float_to_sortable(sc[ik]);
        if (key == thresh) {
            const int p = atomicAdd(&s_eq_cnt, 1);
            if (p < need_eq && eq_base + p < top_k) out[eq_base + p] = ik;
        }
    }
}

// 2-pass 11-bit LDS histogram top-K for prefill (T > 16, n_kv >= 8192):
// cuts DRAM passes over scores[t][0..n_valid) from 5 down to 2 (20 KiB LDS -> 3 CTAs/WGP).
constexpr int TOPK_LDS_CAND = 1536;
__global__ void __launch_bounds__(256) k_idx_topk_11bit(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_idx,
    int pos0, int n_kv, int top_k) {
    __shared__ uint32_t hist[TOPK_BINS];       // 8 KiB
    __shared__ int32_t  s_cidx[TOPK_LDS_CAND]; // 6 KiB
    __shared__ uint32_t s_ckey[TOPK_LDS_CAND]; // 6 KiB
    __shared__ uint32_t s_bcut;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_gt_tot;
    __shared__ int s_need;
    __shared__ int s_gt_cnt;
    __shared__ int s_cand_cnt;
    __shared__ int s_eq_cnt;

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_valid = min(pos0 + t + 1, n_kv);
    const float* sc = scores + static_cast<size_t>(t) * n_kv;
    int32_t* out = topk_idx + static_cast<size_t>(t) * top_k;

    if (n_valid <= top_k) {
        for (int i = tid; i < top_k; i += 256) {
            out[i] = (i < n_valid) ? i : -1;
        }
        return;
    }

    // Pass 1 (1st DRAM read): 11-bit MSB histogram.
#pragma unroll
    for (int b = tid; b < TOPK_BINS; b += 256) hist[b] = 0u;
    __syncthreads();
    for (int ik = tid; ik < n_valid; ik += 256) {
        const uint32_t key = float_to_sortable(sc[ik]);
        atomicAdd(&hist[key >> 21], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        int rem = top_k;
        int gt_tot = 0;
        uint32_t b_cut = 0u;
        for (int b = TOPK_BINS - 1; b >= 0; --b) {
            const int cnt = static_cast<int>(hist[b]);
            if (cnt >= rem) {
                b_cut = static_cast<uint32_t>(b);
                break;
            }
            gt_tot += cnt;
            rem -= cnt;
        }
        s_bcut = b_cut;
        s_gt_tot = gt_tot;
        s_need = rem;
        s_gt_cnt = 0;
        s_cand_cnt = 0;
    }
    __syncthreads();

    // Pass 2 (2nd DRAM read): emit bin > b_cut directly, collect bin == b_cut into LDS.
    const uint32_t b_cut = s_bcut;
    for (int ik = tid; ik < n_valid; ik += 256) {
        const uint32_t key = float_to_sortable(sc[ik]);
        const uint32_t bin = key >> 21;
        if (bin > b_cut) {
            const int p = atomicAdd(&s_gt_cnt, 1);
            if (p < top_k) out[p] = ik;
        } else if (bin == b_cut) {
            const int p = atomicAdd(&s_cand_cnt, 1);
            if (p < TOPK_LDS_CAND) {
                s_cidx[p] = ik;
                s_ckey[p] = key;
            }
        }
    }
    __syncthreads();

    const int base_out = s_gt_tot;
    const int need = s_need;
    if (need <= 0) return;

    if (tid == 0) {
        s_prefix = b_cut << 21;
        s_mask = 0xFFE00000u;
        s_need = need;
    }
    __syncthreads();

    const int nc = s_cand_cnt;
    const int shifts[3] = {13, 5, 0};
    const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x1Fu};
    if (nc <= TOPK_LDS_CAND) {
        // Pure LDS tie resolution (zero DRAM reads!).
        for (int pass = 0; pass < 3; ++pass) {
            const int sh = shifts[pass];
            const uint32_t bm = bmasks[pass];
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t prefix = s_prefix;
            const uint32_t mask = s_mask;
            for (int i = tid; i < nc; i += 256) {
                const uint32_t key = s_ckey[i];
                if ((key & mask) == prefix) {
                    atomicAdd(&hist[(key >> sh) & bm], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int rem = s_need;
                uint32_t chosen = 0u;
                for (int b = static_cast<int>(bm); b >= 0; --b) {
                    const int cnt = static_cast<int>(hist[b]);
                    if (cnt >= rem) {
                        chosen = static_cast<uint32_t>(b);
                        break;
                    }
                    rem -= cnt;
                }
                s_prefix |= (chosen << sh);
                s_mask |= (bm << sh);
                s_need = rem;
            }
            __syncthreads();
        }
        const uint32_t thresh = s_prefix;
        const int need_eq = s_need;
        if (tid == 0) { s_gt_cnt = 0; s_eq_cnt = 0; }
        __syncthreads();
        for (int i = tid; i < nc; i += 256) {
            if (s_ckey[i] > thresh) {
                const int p = atomicAdd(&s_gt_cnt, 1);
                if (base_out + p < top_k) out[base_out + p] = s_cidx[i];
            }
        }
        __syncthreads();
        const int eq_base = base_out + s_gt_cnt;
        for (int i = tid; i < nc; i += 256) {
            if (s_ckey[i] == thresh) {
                const int p = atomicAdd(&s_eq_cnt, 1);
                if (p < need_eq && eq_base + p < top_k) out[eq_base + p] = s_cidx[i];
            }
        }
        return;
    }

    // Rare exact fallback when > TOPK_LDS_CAND elements fall in b_cut.
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = shifts[pass];
        const uint32_t bm = bmasks[pass];
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t mask = s_mask;
        for (int ik = tid; ik < n_valid; ik += 256) {
            const uint32_t key = float_to_sortable(sc[ik]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> sh) & bm], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = s_need;
            uint32_t chosen = 0u;
            for (int b = static_cast<int>(bm); b >= 0; --b) {
                const int cnt = static_cast<int>(hist[b]);
                if (cnt >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= cnt;
            }
            s_prefix |= (chosen << sh);
            s_mask |= (bm << sh);
            s_need = rem;
        }
        __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    const int need_eq = s_need;
    if (tid == 0) { s_gt_cnt = 0; s_eq_cnt = 0; }
    __syncthreads();
    for (int ik = tid; ik < n_valid; ik += 256) {
        const uint32_t key = float_to_sortable(sc[ik]);
        if ((key >> 21) == b_cut && key > thresh) {
            const int p = atomicAdd(&s_gt_cnt, 1);
            if (base_out + p < top_k) out[base_out + p] = ik;
        }
    }
    __syncthreads();
    const int eq_base = base_out + s_gt_cnt;
    for (int ik = tid; ik < n_valid; ik += 256) {
        const uint32_t key = float_to_sortable(sc[ik]);
        if (key == thresh) {
            const int p = atomicAdd(&s_eq_cnt, 1);
            if (p < need_eq && eq_base + p < top_k) out[eq_base + p] = ik;
        }
    }
}

// 64-query x 64-key Wave32 FP16 WMMA DSA Lightning Indexer Scores (4x less k_idx_cache traffic!).
// Grid: (ceil(n_kv / 64), ceil(T / 64)). Block: 256 threads (8 waves = 4 Q-tiles x 2 K-halves).
__global__ void __launch_bounds__(256) k_idx_scores_wmma_q64(
    const float* __restrict__ q_idx,
    const __half* __restrict__ k_idx_cache,
    const float* __restrict__ w_idx,
    float* __restrict__ scores,
    int pos0, int T, int n_kv, float w_scale) {
#if TKN_ATTN_GFX11
    constexpr int D = 128;
    constexpr int KS = 136;
    __shared__ __attribute__((aligned(16))) _Float16 s_k[64][KS];   // 17.0 KiB
    __shared__ __attribute__((aligned(16))) _Float16 s_q[64][KS];   // 17.0 KiB
    __shared__ float s_w[64][4];                                    //  1.0 KiB

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int q_wv = wv >> 1;  // 0..3 -> 16 Q rows each
    const int k_wv = wv & 1;   // 0..1 -> 32 K cols each (2 tiles of 16)
    const int k0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 64;
    const int tn = min(64, T - t0);
    const int kn = min(64, n_kv - k0);

    // Load 64 K rows [64][128] FP16 once for all 64 queries (4x DRAM reuse vs q16!)
    for (int idx = tid; idx < 64 * (D / 8); idx += 256) {
        const int r = idx / (D / 8);
        const int c8 = (idx % (D / 8)) * 8;
        if (r < kn) {
            const uint4 v = *reinterpret_cast<const uint4*>(
                k_idx_cache + static_cast<size_t>(k0 + r) * D + c8);
            *reinterpret_cast<uint4*>(&s_k[r][c8]) = v;
        } else {
            *reinterpret_cast<uint4*>(&s_k[r][c8]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 256) {
        const int r = tid >> 2;
        const int h = tid & 3;
        s_w[r][h] = (r < tn) ? (w_idx[static_cast<size_t>(t0 + r) * 4 + h] * w_scale) : 0.0f;
    }
    __syncthreads();

    f32x8 tot0 = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 tot1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int h = 0; h < 4; ++h) {
        for (int idx = tid; idx < 64 * (D / 2); idx += 256) {
            const int r = idx / (D / 2);
            const int c2 = (idx % (D / 2)) * 2;
            if (r < tn) {
                const float* qp = q_idx + (static_cast<size_t>(t0 + r) * 4 + h) * D + c2;
                s_q[r][c2 + 0] = hf_sat_f16(qp[0]);
                s_q[r][c2 + 1] = hf_sat_f16(qp[1]);
            } else {
                s_q[r][c2 + 0] = static_cast<_Float16>(0.0f);
                s_q[r][c2 + 1] = static_cast<_Float16>(0.0f);
            }
        }
        __syncthreads();

        f32x8 dot0 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 dot1 = {0, 0, 0, 0, 0, 0, 0, 0};
        const int qr_base = q_wv * 16;
        const int kr_base = k_wv * 32;
#pragma unroll
        for (int d = 0; d < D; d += 16) {
            const f16x16 A  = *reinterpret_cast<const f16x16*>(&s_q[qr_base + l16][d]);
            const f16x16 B0 = *reinterpret_cast<const f16x16*>(&s_k[kr_base + l16][d]);
            const f16x16 B1 = *reinterpret_cast<const f16x16*>(&s_k[kr_base + 16 + l16][d]);
            dot0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B0, dot0);
            dot1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B1, dot1);
        }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const float w = s_w[qr_base + 2 * kk + hi][h];
            tot0[kk] += fmaxf(dot0[kk], 0.0f) * w;
            tot1[kk] += fmaxf(dot1[kk], 0.0f) * w;
        }
        __syncthreads();
    }

    const int qr_base = q_wv * 16;
    const int ik0 = k0 + k_wv * 32 + l16;
    const int ik1 = ik0 + 16;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int r = qr_base + 2 * kk + hi;
        const int t = t0 + r;
        if (t < T) {
            const int max_pos = pos0 + t;
            float* row = scores + static_cast<size_t>(t) * n_kv;
            if (ik0 < n_kv) row[ik0] = (ik0 <= max_pos) ? tot0[kk] : -INFINITY;
            if (ik1 < n_kv) row[ik1] = (ik1 <= max_pos) ? tot1[kk] : -INFINITY;
        }
    }
#else
    (void)q_idx; (void)k_idx_cache; (void)w_idx; (void)scores;
    (void)pos0; (void)T; (void)n_kv; (void)w_scale;
#endif
}

// ================= Quantized KV formats (TKN_KV_INT8 / TKN_KV_Q4_0 / TKN_KV_K8V4) =================
// Row layouts per (token, KV head), head_dim == 256, n_kv_heads == 1 (see header):
//   INT8 : [4 __half scales | 256 int8 codes]                    = 264 B
//   Q4_0 : [8 x block_q4_0] of Hadamard-rotated values           = 144 B
// Quantization mirrors qwen4exp byte-for-byte: int8 = fp16 scale absmax/127 per 64,
// codes = rn(x / sf) with sf read back from the STORED fp16 scale; q4_0 = ggml
// d = mval/-8 per 32 (mval = largest-|x| value, ties -> larger value in every lane),
// q = rz(x/d + 8.5), element j / j+16 packed low / high nibble of byte j.

struct tkn_kv_block_q4_0 {
    __half d;
    uint8_t qs[16];
};
static_assert(sizeof(tkn_kv_block_q4_0) == 18, "q4_0 block size");

constexpr int KV_INT8_ROW_BYTES = 264;  // 4 * 2 + 256
constexpr int KV_Q4_ROW_BYTES = 144;    // 8 * 18

// Orthonormal FWHT-256 (x 1/16) in the attention lane layout: lane l owns dims {64i + 2l + b}.
// Dim bit 0 is intra-lane (register pairs), bits 1..5 across lanes (shfl offsets 1..16),
// bits 6..7 across register groups (steps 2 then 4). Self-inverse: used both to rotate Q
// into the cache's rotated frame and to un-rotate the output accumulator.
__device__ __forceinline__ void warp_hadamard256(float* x, int lane) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = x[2 * i], b = x[2 * i + 1];
        x[2 * i] = a + b;
        x[2 * i + 1] = a - b;
    }
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = x[j];
            const float o = __shfl_xor(val, off, 32);
            x[j] = ((lane & off) == 0) ? (val + o) : (o - val);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; j += 4) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float a = x[j + k], b = x[j + k + 2];
            x[j + k] = a + b;
            x[j + k + 2] = a - b;
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = x[k], b = x[k + 4];
        x[k] = a + b;
        x[k + 4] = a - b;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] *= 0.0625f;  // 1/16: orthonormal
}

// One warp per row; qwen4 lane layout reg[i] = dim 32i + lane so each q4_0 block is one register.
__device__ __forceinline__ void kv_row_store_int8(const float* __restrict__ src,
                                                  uint8_t* __restrict__ dst_row, int lane) {
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = hf_sat(src[i * 32 + lane]);
    auto* scales = reinterpret_cast<__half*>(dst_row);
    auto* codes = reinterpret_cast<int8_t*>(dst_row + 8);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        float a = fmaxf(fabsf(x[2 * g]), fabsf(x[2 * g + 1]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o, 32));
        const __half sb = __float2half(a / 127.0f);
        const float sf = __half2float(sb);
        if (lane == 0) scales[g] = sb;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            int q = 0;
            if (sf > 0.0f) {
                q = __float2int_rn(x[2 * g + s] / sf);
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
            }
            codes[(2 * g + s) * 32 + lane] = static_cast<int8_t>(q);
        }
    }
}

__device__ __forceinline__ void kv_row_store_q4(const float* __restrict__ src,
                                                uint8_t* __restrict__ dst_row, int lane,
                                                bool rotate) {
    float x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = hf_sat(src[i * 32 + lane]);
    if (rotate) {
        // qwen4-layout FWHT-256: low 5 index bits across lanes, high 3 across registers.
#pragma unroll
        for (int h = 1; h < 32; h *= 2) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float val = x[j];
                const float o = __shfl_xor(val, h, 32);
                x[j] = ((lane & h) == 0) ? (val + o) : (o - val);
            }
        }
#pragma unroll
        for (int h = 32; h < 256; h *= 2) {
            const int step = h / 32;
#pragma unroll
            for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
                for (int k = 0; k < step; ++k) {
                    const float a = x[j + k], b = x[j + k + step];
                    x[j + k] = a + b;
                    x[j + k + step] = a - b;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] *= 0.0625f;
    }
    auto* blocks = reinterpret_cast<tkn_kv_block_q4_0*>(dst_row);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float v = x[b];
        float amax = fabsf(v), mval = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float a = __shfl_xor(amax, o, 32);
            const float m = __shfl_xor(mval, o, 32);
            if (a > amax || (a == amax && m > mval)) {
                amax = a;
                mval = m;
            }
        }
        const __half db = __float2half(mval / -8.0f);
        const float d = __half2float(db);  // quantize against the STORED scale
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int q = __float2int_rz(v * id + 8.5f);
        const uint8_t qc = static_cast<uint8_t>(q < 0 ? 0 : (q > 15 ? 15 : q));
        const int qhi = __shfl_down(static_cast<int>(qc), 16, 32);
        if (lane == 0) blocks[b].d = db;
        if (lane < 16) blocks[b].qs[lane] = static_cast<uint8_t>(qc | (qhi << 4));
    }
}

// Quantized KV append: one warp per row (rows [0..T) = K, [T..2T) = V). MODE picks the pos
// source and cache pointers like the topk kernels (0 = host pos0, 1 = pos_d, 2 = slot view).
template <int FMT, int MODE>
__global__ void k_kv_store_fmt(const float* __restrict__ k, const float* __restrict__ v,
                               void* __restrict__ k_cache_in, void* __restrict__ v_cache_in,
                               int pos0_host, const int32_t* __restrict__ pos_d,
                               const tkn_slot_view_t* __restrict__ view, int layer_idx,
                               int T) {
    // Per-tensor row bytes are compile-time (FMT is a template arg): K8V4 mixes int8 K with
    // rotated-q4 V, so the two caches stride differently.
    constexpr int K_RB = (FMT == TKN_KV_Q4_0) ? KV_Q4_ROW_BYTES : KV_INT8_ROW_BYTES;
    constexpr int V_RB = (FMT == TKN_KV_INT8) ? KV_INT8_ROW_BYTES : KV_Q4_ROW_BYTES;
    const int w = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (w >= 2 * T) return;
    const int lane = threadIdx.x & 31;
    const int t = (w < T) ? w : (w - T);
    const bool is_v = w >= T;

    int pos0 = pos0_host;
    void* k_cache = k_cache_in;
    void* v_cache = v_cache_in;
    if (MODE == 1) {
        pos0 = pos_d[0];
    } else if (MODE == 2) {
        pos0 = view->pos;
        k_cache = view->mqa_k[layer_idx];
        v_cache = view->mqa_v[layer_idx];
    }

    const float* src = (is_v ? v : k) + static_cast<size_t>(t) * 256;
    uint8_t* dst = static_cast<uint8_t*>((is_v ? v_cache : k_cache)) +
                   (static_cast<size_t>(pos0 + t)) * (is_v ? V_RB : K_RB);
    constexpr bool K_Q4 = (FMT == TKN_KV_Q4_0);
    constexpr bool V_Q4 = (FMT == TKN_KV_Q4_0 || FMT == TKN_KV_K8V4);
    if (is_v ? V_Q4 : K_Q4) kv_row_store_q4(src, dst, lane, true);
    else kv_row_store_int8(src, dst, lane);
}

// Format-aware Split-K FlashDecoding p1 (dense topk_idx == NULL or sparse), head_dim = 256.
// MODE: 0 = host pos0 + direct caches, 1 = device pos_d, 2 = slot view. Quantized K/V rows are
// dequantized to FP32 in registers before the FMAs (halves DRAM traffic vs F16 at depth).
// Rotated-K formats rotate Q once up front; rotated-V formats un-rotate o_acc once at the end
// (both orthonormal Hadamard, exact up to quantization noise; p2's linear combine commutes).
template <int FMT, int MODE>
__global__ void __launch_bounds__(128) k_mqa_attn_d256_split_p1_fmt(
    const float* __restrict__ q,
    const void* __restrict__ k_cache_in,
    const void* __restrict__ v_cache_in,
    const int32_t* __restrict__ topk_idx,
    int top_k,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int pos0_host, const int32_t* __restrict__ pos_d,
    const tkn_slot_view_t* __restrict__ view, int layer_idx,
    int n_heads, int n_kv_heads, float scale,
    const uint32_t* __restrict__ tree_mask = nullptr) {
    constexpr int HD = 256;
    constexpr bool K_ROT = (FMT == TKN_KV_Q4_0);              // K stored Hadamard-rotated
    constexpr bool V_ROT = (FMT == TKN_KV_Q4_0 || FMT == TKN_KV_K8V4);  // V rotated
    const int wv = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + wv;
    const int t = blockIdx.y;
    const int sp = blockIdx.z;
    if (h >= n_heads) return;

    int pos0 = pos0_host;
    const uint8_t* k_base = static_cast<const uint8_t*>(k_cache_in);
    const uint8_t* v_base = static_cast<const uint8_t*>(v_cache_in);
    if (MODE == 1) {
        pos0 = pos_d[0];
    } else if (MODE == 2) {
        pos0 = view->pos;
        k_base = static_cast<const uint8_t*>(view->mqa_k[layer_idx]);
        v_base = static_cast<const uint8_t*>(view->mqa_v[layer_idx]);
    }

    const int kv_h = h / (n_heads / n_kv_heads);
    const float* q_row = q + (static_cast<size_t>(t) * n_heads + h) * HD;
    float q_reg[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        q_reg[2 * i + 0] = q_row[d0 + 0] * scale;
        q_reg[2 * i + 1] = q_row[d0 + 1] * scale;
    }
    if (K_ROT) warp_hadamard256(q_reg, lane);

    // Per-lane nibble geometry for ggml q4_0 (element j / j+16 in low / high nibble of byte j):
    // this lane's dims {64i + 2l, 64i + 2l + 1} live in block 2i + (l >> 4), bytes (2(l&15)) & 15
    // and its neighbor; both elements share one ushort when (l & 15) < 8 (low nibbles) or >= 8
    // (high nibbles).
    const int e0 = 2 * (lane & 15);
    const int qoff = (e0 < 16) ? e0 : (e0 - 16);
    const int nsh = (e0 < 16) ? 0 : 4;

    const int n_steps = (topk_idx != nullptr) ? top_k : (pos0 + t + 1);
    const int chunk = (n_steps + MQA_SPLIT_K - 1) / MQA_SPLIT_K;
    const int s_beg = sp * chunk;
    const int s_end = min(s_beg + chunk, n_steps);

    const int32_t* idx_row = topk_idx ? (topk_idx + static_cast<size_t>(t) * top_k) : nullptr;
    constexpr size_t k_head_bytes = (FMT == TKN_KV_F16)
                                        ? (HD * 2)
                                        : ((FMT == TKN_KV_INT8 || FMT == TKN_KV_K8V4) ? KV_INT8_ROW_BYTES
                                                                                      : KV_Q4_ROW_BYTES);
    constexpr size_t v_head_bytes = (FMT == TKN_KV_F16)
                                        ? (HD * 2)
                                        : (V_ROT ? KV_Q4_ROW_BYTES : KV_INT8_ROW_BYTES);
    const size_t k_stride = static_cast<size_t>(n_kv_heads) * k_head_bytes;
    const size_t v_stride = static_cast<size_t>(n_kv_heads) * v_head_bytes;
    const uint32_t tmask = tree_mask ? tree_mask[t] : 0xFFFFFFFFu;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int step = s_beg; step < s_end; ++step) {
        const int ik = idx_row ? idx_row[step] : step;
        if (ik < 0 || ik > pos0 + t) continue;
        if (tree_mask && ik >= pos0 && ((tmask >> (ik - pos0)) & 1u) == 0u) continue;

        const uint8_t* kr = k_base + static_cast<size_t>(ik) * k_stride +
                              static_cast<size_t>(kv_h) * k_head_bytes;
        float dot = 0.0f;
        if (FMT == TKN_KV_F16) {
            const __half2* kh2 = reinterpret_cast<const __half2*>(kr);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 kf = __half22float2(kh2[i * 32 + lane]);
                dot = fmaf(q_reg[2 * i + 0], kf.x, fmaf(q_reg[2 * i + 1], kf.y, dot));
            }
        } else if (FMT == TKN_KV_INT8 || FMT == TKN_KV_K8V4) {
            const __half* ks = reinterpret_cast<const __half*>(kr);
            const uint8_t* kc = kr + 8;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float s = __half2float(ks[i]);
                const uint16_t u = *reinterpret_cast<const uint16_t*>(kc + 64 * i + 2 * lane);
                const float c0 = static_cast<float>(static_cast<int8_t>(u & 0xFF));
                const float c1 = static_cast<float>(static_cast<int8_t>(u >> 8));
                dot += s * (q_reg[2 * i + 0] * c0 + q_reg[2 * i + 1] * c1);
            }
        } else {
            const tkn_kv_block_q4_0* kb = reinterpret_cast<const tkn_kv_block_q4_0*>(kr);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int b = 2 * i + (lane >> 4);
                const float d = __half2float(kb[b].d);
                const uint16_t u = *reinterpret_cast<const uint16_t*>(kb[b].qs + qoff);
                const float n0 = static_cast<float>((u >> nsh) & 0xF) - 8.0f;
                const float n1 = static_cast<float>((u >> (nsh + 8)) & 0xF) - 8.0f;
                dot += d * (q_reg[2 * i + 0] * n0 + q_reg[2 * i + 1] * n1);
            }
        }
        dot = warp_sum(dot);

        const float m_new = fmaxf(m_max, dot);
        const float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float exp_cur = expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;

        const uint8_t* vr = v_base + static_cast<size_t>(ik) * v_stride +
                            static_cast<size_t>(kv_h) * v_head_bytes;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v0, v1;
            if (FMT == TKN_KV_F16) {
                const __half2* vh2 = reinterpret_cast<const __half2*>(vr);
                const float2 vf = __half22float2(vh2[i * 32 + lane]);
                v0 = vf.x;
                v1 = vf.y;
            } else if (FMT == TKN_KV_INT8) {
                const __half* vs = reinterpret_cast<const __half*>(vr);
                const uint8_t* vc = vr + 8;
                const float s = __half2float(vs[i]);
                const uint16_t u = *reinterpret_cast<const uint16_t*>(vc + 64 * i + 2 * lane);
                v0 = s * static_cast<float>(static_cast<int8_t>(u & 0xFF));
                v1 = s * static_cast<float>(static_cast<int8_t>(u >> 8));
            } else {
                const tkn_kv_block_q4_0* vb = reinterpret_cast<const tkn_kv_block_q4_0*>(vr);
                const int b = 2 * i + (lane >> 4);
                const float d = __half2float(vb[b].d);
                const uint16_t u = *reinterpret_cast<const uint16_t*>(vb[b].qs + qoff);
                v0 = d * (static_cast<float>((u >> nsh) & 0xF) - 8.0f);
                v1 = d * (static_cast<float>((u >> (nsh + 8)) & 0xF) - 8.0f);
            }
            o_acc[2 * i + 0] = fmaf(exp_cur, v0, o_acc[2 * i + 0] * exp_old);
            o_acc[2 * i + 1] = fmaf(exp_cur, v1, o_acc[2 * i + 1] * exp_old);
        }
        m_max = m_new;
    }

    if (V_ROT) warp_hadamard256(o_acc, lane);  // un-rotate: H/16 is its own inverse

    const size_t row_id = static_cast<size_t>(t) * n_heads + h;
    const size_t slot = row_id * MQA_SPLIT_K + sp;
    if (lane == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
    float* po = part_o + slot * HD;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = (i * 32 + lane) * 2;
        po[d0 + 0] = o_acc[2 * i + 0];
        po[d0 + 1] = o_acc[2 * i + 1];
    }
}

// Helper: dequantize 32 K or V rows of a quantized KV cache into s_kv[32][264] FP16.
// Used by k_mqa_attn_d256_wmma_fmt so all 16 Q heads share one quantized load per tile.
template <bool IS_Q4>
__device__ __forceinline__ void load_kv_tile_to_f16_lds(
    const uint8_t* __restrict__ base, const int32_t* __restrict__ s_ik,
    _Float16 s_kv[32][264], size_t row_stride, int wv, int lane) {
    constexpr int BK = 32;
    for (int j = wv; j < BK; j += 4) {
        const int32_t ik = s_ik[j];
        if (ik < 0) {
#pragma unroll
            for (int c = lane; c < 32; c += 32) {
                *reinterpret_cast<uint4*>(&s_kv[j][c * 8]) = make_uint4(0, 0, 0, 0);
            }
            continue;
        }
        const uint8_t* row = base + static_cast<size_t>(ik) * row_stride;
        if constexpr (!IS_Q4) {
            // INT8 row layout: 4 fp16 absmax/127 scales (8 B) + 256 int8 codes (256 B).
            const __half* sc = reinterpret_cast<const __half*>(row);
            const uint8_t* cd = row + 8;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float s = __half2float(sc[i]);
                const uint16_t u = *reinterpret_cast<const uint16_t*>(cd + 64 * i + 2 * lane);
                const float c0 = static_cast<float>(static_cast<int8_t>(u & 0xFF));
                const float c1 = static_cast<float>(static_cast<int8_t>(u >> 8));
                s_kv[j][64 * i + 2 * lane + 0] = hf_sat_f16(s * c0);
                s_kv[j][64 * i + 2 * lane + 1] = hf_sat_f16(s * c1);
            }
        } else {
            // ggml Q4_0 row layout: 8 blocks x 18 B; element k / k+16 in low / high nibble of qs[k].
            const tkn_kv_block_q4_0* blk = reinterpret_cast<const tkn_kv_block_q4_0*>(row);
            const int q_idx = lane & 15;
            const int nsh = (lane < 16) ? 0 : 4;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const float d = __half2float(blk[b].d);
                const uint8_t byte = blk[b].qs[q_idx];
                const float q = static_cast<float>((byte >> nsh) & 0xF) - 8.0f;
                s_kv[j][b * 32 + lane] = hf_sat_f16(d * q);
            }
        }
    }
}

// Wave32 FP16 WMMA NoPE MQA FlashAttention for quantized KV caches (int8 | q4_0 | k8v4).
// Mirrors k_mqa_attn_d256_wmma: all 16 Q heads of token t share ONE dequantized 32-key tile
// in FP16 LDS, running both Q@K^T and P@V on gfx11 matrix cores with zero part_o scratch!
template <int FMT>
__global__ void __launch_bounds__(128) k_mqa_attn_d256_wmma_fmt(
    const float* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ topk_idx,
    int top_k,
    float* __restrict__ out,
    int pos0, int n_kv_heads, float scale) {
#if TKN_ATTN_GFX11
    constexpr int HD = 256;
    constexpr int HS = 264;
    constexpr int BK = 32;
    constexpr bool K_Q4 = (FMT == TKN_KV_Q4_0);
    constexpr bool V_Q4 = (FMT == TKN_KV_Q4_0 || FMT == TKN_KV_K8V4);
    constexpr int K_RB = K_Q4 ? KV_Q4_ROW_BYTES : KV_INT8_ROW_BYTES;
    constexpr int V_RB = V_Q4 ? KV_Q4_ROW_BYTES : KV_INT8_ROW_BYTES;

    __shared__ __attribute__((aligned(16))) _Float16 s_q[16][HS];
    __shared__ __attribute__((aligned(16))) _Float16 s_kv[BK][HS];
    __shared__ float s_part[2][16][BK];
    __shared__ __attribute__((aligned(16))) _Float16 s_p[16][BK];
    __shared__ int32_t s_ik[BK];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_rescale[16];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int max_pos = pos0 + t;

    // 1. Load Q[t][0..15][0..255] * scale -> s_q[16][256] FP16 (Hadamard-rotate Q for q4_0 K).
    const float* q_tok = q + static_cast<size_t>(t) * 16 * HD;
    if constexpr (K_Q4) {
        for (int h = wv; h < 16; h += 4) {
            const float* q_row = q_tok + h * HD;
            float qr[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d0 = (i * 32 + lane) * 2;
                qr[2 * i + 0] = q_row[d0 + 0] * scale;
                qr[2 * i + 1] = q_row[d0 + 1] * scale;
            }
            warp_hadamard256(qr, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d0 = (i * 32 + lane) * 2;
                s_q[h][d0 + 0] = hf_sat_f16(qr[2 * i + 0]);
                s_q[h][d0 + 1] = hf_sat_f16(qr[2 * i + 1]);
            }
        }
    } else {
        for (int idx = tid; idx < 16 * (HD / 2); idx += 128) {
            const int h = idx / (HD / 2);
            const int d2 = (idx % (HD / 2)) * 2;
            s_q[h][d2 + 0] = hf_sat_f16(q_tok[h * HD + d2 + 0] * scale);
            s_q[h][d2 + 1] = hf_sat_f16(q_tok[h * HD + d2 + 1] * scale);
        }
    }
    if (tid < 16) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_rescale[tid] = 1.0f;
    }
    __syncthreads();

    const int n_steps = (topk_idx != nullptr) ? top_k : (max_pos + 1);
    const int32_t* idx_row = topk_idx ? (topk_idx + static_cast<size_t>(t) * top_k) : nullptr;
    const size_t k_stride = static_cast<size_t>(n_kv_heads) * K_RB;
    const size_t v_stride = static_cast<size_t>(n_kv_heads) * V_RB;
    const uint8_t* k_base = static_cast<const uint8_t*>(k_cache);
    const uint8_t* v_base = static_cast<const uint8_t*>(v_cache);

    f32x8 o_acc[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) o_acc[m] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int step0 = 0; step0 < n_steps; step0 += BK) {
        const int kn = min(BK, n_steps - step0);
        if (tid < BK) {
            int32_t ik = -1;
            if (tid < kn) {
                const int32_t cand = idx_row ? idx_row[step0 + tid] : (step0 + tid);
                if (cand >= 0 && cand <= max_pos) ik = cand;
            }
            s_ik[tid] = ik;
        }
        __syncthreads();

        // 2. Dequantize 32 K rows into s_kv[32][264] FP16.
        load_kv_tile_to_f16_lds<K_Q4>(k_base, s_ik, s_kv, k_stride, wv, lane);
        __syncthreads();

        // 3. Q[16, 256] @ K[32, 256]^T via FP16 WMMA.
        const int k_blk = (wv >> 1) * 16;
        const int d_half = wv & 1;
        const int d_beg = d_half * 128;
        f32x8 sc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int d = 0; d < 128; d += 16) {
            const f16x16 A = *reinterpret_cast<const f16x16*>(&s_q[l16][d_beg + d]);
            const f16x16 B = *reinterpret_cast<const f16x16*>(&s_kv[k_blk + l16][d_beg + d]);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, sc);
        }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            s_part[d_half][2 * kk + hi][k_blk + l16] = sc[kk];
        }
        __syncthreads();

        // 4. Online softmax over [16 heads][32 keys].
        const bool key_valid = (s_ik[lane] >= 0);
#pragma unroll
        for (int hr = 0; hr < 4; ++hr) {
            const int h = wv * 4 + hr;
            const float score = key_valid ? (s_part[0][h][lane] + s_part[1][h][lane]) : -INFINITY;
            const float m_tile = warp_max(score);
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_tile);
            const float exp_old = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float p = (key_valid && m_new > -INFINITY) ? expf(score - m_new) : 0.0f;
            const float l_tile = warp_sum(p);
            s_p[h][lane] = static_cast<_Float16>(p);
            if (lane == 0) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * exp_old + l_tile;
                s_rescale[h] = exp_old;
            }
        }
        __syncthreads();

        // 5. Dequantize 32 V rows into s_kv[32][264] FP16 (reusing s_kv).
        load_kv_tile_to_f16_lds<V_Q4>(v_base, s_ik, s_kv, v_stride, wv, lane);
        __syncthreads();

        // 6. Rescale o_acc and accumulate P[16, 32] @ V[32, 256] via FP16 WMMA.
        float resc[8];
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) resc[kk] = s_rescale[2 * kk + hi];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) o_acc[m][kk] *= resc[kk];
        }
        const int d_base = wv * 64;
#pragma unroll
        for (int jb = 0; jb < 2; ++jb) {
            const f16x16 A = *reinterpret_cast<const f16x16*>(&s_p[l16][jb * 16]);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int d_col = d_base + m * 16 + l16;
                f16x16 B;
#pragma unroll
                for (int jj = 0; jj < 16; ++jj) B[jj] = s_kv[jb * 16 + jj][d_col];
                o_acc[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, o_acc[m]);
            }
        }
        __syncthreads();
    }

    // 7. Normalize by s_l[h] and store out[t][0..15][0..255] (un-rotate V for q4_0/k8v4 via FWHT).
    float inv_l[8];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const float l = s_l[2 * kk + hi];
        inv_l[kk] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
    const int d_base = wv * 64;
    float* o_tok = out + static_cast<size_t>(t) * 16 * HD;
    if constexpr (V_Q4) {
        // Reuse s_kv (16,896 B) as float s_o[16][256] (16,384 B) for exact FP32 FWHT un-rotation.
        float* s_o = reinterpret_cast<float*>(&s_kv[0][0]);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int d_col = d_base + m * 16 + l16;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                s_o[(2 * kk + hi) * HD + d_col] = o_acc[m][kk] * inv_l[kk];
            }
        }
        __syncthreads();
        for (int h = wv; h < 16; h += 4) {
            float oreg[8];
            const float* src_h = s_o + h * HD;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d0 = (i * 32 + lane) * 2;
                oreg[2 * i + 0] = src_h[d0 + 0];
                oreg[2 * i + 1] = src_h[d0 + 1];
            }
            warp_hadamard256(oreg, lane);
            float* dst_h = o_tok + h * HD;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d0 = (i * 32 + lane) * 2;
                dst_h[d0 + 0] = oreg[2 * i + 0];
                dst_h[d0 + 1] = oreg[2 * i + 1];
            }
        }
    } else {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int d_col = d_base + m * 16 + l16;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int h = 2 * kk + hi;
                o_tok[h * HD + d_col] = o_acc[m][kk] * inv_l[kk];
            }
        }
    }
#else
    (void)q; (void)k_cache; (void)v_cache; (void)topk_idx; (void)top_k;
    (void)out; (void)pos0; (void)n_kv_heads; (void)scale;
#endif
}

}  // namespace

extern "C" {

int tkn_mxfp4_prepare_internal(int max_pairs);
int tkn_kernels_graph_prepare(int max_rows);

int tkn_graph_prepare(int max_pairs, int max_mqa_rows) {
    int rc = tkn_mxfp4_prepare_internal(max_pairs);
    if (rc != 0) return rc;
    rc = tkn_kernels_graph_prepare(32);
    if (rc != 0) return rc;
    if (!g_mqa_split.ensure(static_cast<size_t>(max_mqa_rows > 0 ? max_mqa_rows : 512))) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    if (!g_topk_split.ensure(16)) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    return 0;
}

int tkn_kv_store_f16_posd(const float* k, const float* v, void* k_cache_f16, void* v_cache_f16,
                          const int32_t* pos_d, int T, int n_kv_heads, int head_dim, void* stream) {
    if (T <= 0 || n_kv_heads <= 0 || head_dim <= 0) return 0;
    const int stride = n_kv_heads * head_dim;
    const int total = T * stride;
    k_kv_store_f16_posd<<<(total + 255) / 256, 256, 0, S(stream)>>>(
        k, v, static_cast<__half*>(k_cache_f16), static_cast<__half*>(v_cache_f16), pos_d, T, stride);
    return last();
}

int tkn_idx_store_f16_posd(const float* ik, const float* ln_w, const float* ln_b, float ln_eps,
                           void* k_idx_cache_f16, const int32_t* pos_d, int T, int idx_dim, void* stream) {
    if (T <= 0 || idx_dim <= 0) return 0;
    k_idx_store_f16_posd<<<T, 128, 0, S(stream)>>>(
        ik, ln_w, ln_b, ln_eps, static_cast<__half*>(k_idx_cache_f16), pos_d, idx_dim);
    return last();
}

int tkn_mqa_attn_posd(const float* q, const void* k_cache_f16, const void* v_cache_f16,
                      float* out, const int32_t* pos_d, int T, int n_heads, int n_kv_heads,
                      int head_dim, float scale, void* stream) {
    if (T <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim != 256) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (!g_mqa_split.ensure(static_cast<size_t>(T) * n_heads)) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    const dim3 grid1((n_heads + 3) / 4, T, MQA_SPLIT_K);
    k_mqa_attn_d256_split_p1_posd<<<grid1, 128, 0, S(stream)>>>(
        q, static_cast<const __half*>(k_cache_f16), static_cast<const __half*>(v_cache_f16),
        g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l,
        pos_d, n_heads, n_kv_heads, scale);
    const dim3 grid2(n_heads, T, 1);
    k_mqa_attn_d256_split_p2<<<grid2, 256, 0, S(stream)>>>(
        g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l, out, n_heads);
    return last();
}

int tkn_idx_scores_posd(const float* q_idx, const void* k_idx_cache_f16, const float* w_idx,
                        float* scores, const int32_t* pos_d, int T, int ld_scores,
                        int idx_heads, int idx_dim, float w_scale, void* stream) {
    if (T <= 0 || ld_scores <= 0 || idx_heads <= 0 || idx_dim <= 0) return 0;
    const int g_blocks = (ld_scores <= 640) ? ((ld_scores + 3) / 4) : 160;
    if (idx_heads == 4 && idx_dim == 128 && T >= 2 && T <= 4) {
        k_idx_scores_4x128_t4<false><<<g_blocks, 128, 0, S(stream)>>>(
            q_idx, static_cast<const __half*>(k_idx_cache_f16), w_idx, scores,
            pos_d, ld_scores, nullptr, 0, T, w_scale);
        return last();
    }
    const dim3 grid(g_blocks, T, 1);
    if (idx_heads == 4 && idx_dim == 128) {
        k_idx_scores_posd_4x128<<<grid, 128, 0, S(stream)>>>(
            q_idx, static_cast<const __half*>(k_idx_cache_f16), w_idx, scores,
            pos_d, T, ld_scores, w_scale);
    } else {
        k_idx_scores_posd_generic<<<grid, 128, 0, S(stream)>>>(
            q_idx, static_cast<const __half*>(k_idx_cache_f16), w_idx, scores,
            pos_d, T, ld_scores, idx_heads, idx_dim, w_scale);
    }
    return last();
}

int tkn_idx_topk_posd(const float* scores, int32_t* topk_idx,
                      const int32_t* pos_d, int T, int ld_scores, int top_k, void* stream) {
    if (T <= 0 || ld_scores <= 0 || top_k <= 0) return 0;
    if (T <= 16 && ld_scores >= 8192 && g_topk_split.ensure(T)) {
        const dim3 grid_g(TOPK_SPLIT_G, T, 1);
        k_topk_split_hist<1><<<grid_g, 256, 0, S(stream)>>>(
            scores, 0, pos_d, ld_scores, nullptr, top_k, g_topk_split.part_hist);
        k_topk_split_find<1><<<T, 256, 0, S(stream)>>>(
            0, pos_d, ld_scores, nullptr, top_k, g_topk_split.part_hist, g_topk_split.meta);
        k_topk_split_gather<1><<<grid_g, 256, 0, S(stream)>>>(
            scores, topk_idx, 0, pos_d, ld_scores, nullptr, top_k,
            g_topk_split.meta, g_topk_split.cand_idx, g_topk_split.cand_key);
        k_topk_split_finish<1><<<T, 256, 0, S(stream)>>>(
            scores, topk_idx, 0, pos_d, ld_scores, nullptr, top_k,
            g_topk_split.meta, g_topk_split.cand_idx, g_topk_split.cand_key);
        return last();
    }
    k_idx_topk_posd<<<T, 256, 0, S(stream)>>>(scores, topk_idx, pos_d, ld_scores, top_k);
    return last();
}

int tkn_mqa_attn_sparse_posd(const float* q, const void* k_cache_f16, const void* v_cache_f16,
                             const int32_t* topk_idx, int top_k,
                             float* out, const int32_t* pos_d, int T, int n_heads, int n_kv_heads,
                             int head_dim, float scale, void* stream) {
    if (T <= 0 || top_k <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim != 256) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (!g_mqa_split.ensure(static_cast<size_t>(T) * n_heads)) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    const dim3 grid1((n_heads + 3) / 4, T, MQA_SPLIT_K);
    k_mqa_attn_d256_split_p1_sparse_posd<<<grid1, 128, 0, S(stream)>>>(
        q, static_cast<const __half*>(k_cache_f16), static_cast<const __half*>(v_cache_f16),
        topk_idx, top_k, g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l,
        pos_d, n_heads, n_kv_heads, scale);
    const dim3 grid2(n_heads, T, 1);
    k_mqa_attn_d256_split_p2<<<grid2, 256, 0, S(stream)>>>(
        g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l, out, n_heads);
    return last();
}

int tkn_kv_store_f16_view(const float* k, const float* v,
                          const tkn_slot_view_t* view, int layer_idx,
                          int T, int n_kv_heads, int head_dim, void* stream) {
    if (T <= 0 || n_kv_heads <= 0 || head_dim <= 0) return 0;
    if (!view || layer_idx < 0 || layer_idx >= TKN_MAX_MQA_LAYERS) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int stride = n_kv_heads * head_dim;
    const int total = T * stride;
    k_kv_store_f16_view<<<(total + 255) / 256, 256, 0, S(stream)>>>(
        k, v, view, layer_idx, T, stride);
    return last();
}

int tkn_idx_store_f16_view(const float* ik, const float* ln_w, const float* ln_b, float ln_eps,
                           const tkn_slot_view_t* view, int layer_idx,
                           int T, int idx_dim, void* stream) {
    if (T <= 0 || idx_dim <= 0) return 0;
    if (!view || layer_idx < 0 || layer_idx >= TKN_MAX_MQA_LAYERS) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    k_idx_store_f16_view<<<T, 128, 0, S(stream)>>>(
        ik, ln_w, ln_b, ln_eps, view, layer_idx, idx_dim);
    return last();
}

int tkn_mqa_attn_view(const float* q, const tkn_slot_view_t* view, int layer_idx,
                      float* out, int T, int n_heads, int n_kv_heads,
                      int head_dim, float scale, void* stream) {
    if (T <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim != 256
        || !view || layer_idx < 0 || layer_idx >= TKN_MAX_MQA_LAYERS) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (!g_mqa_split.ensure(static_cast<size_t>(T) * n_heads)) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    const dim3 grid1((n_heads + 3) / 4, T, MQA_SPLIT_K);
    k_mqa_attn_d256_split_p1_view<<<grid1, 128, 0, S(stream)>>>(
        q, view, layer_idx, g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l,
        n_heads, n_kv_heads, scale);
    const dim3 grid2(n_heads, T, 1);
    k_mqa_attn_d256_split_p2<<<grid2, 256, 0, S(stream)>>>(
        g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l, out, n_heads);
    return last();
}

int tkn_idx_scores_view(const float* q_idx, const tkn_slot_view_t* view, int layer_idx,
                        const float* w_idx, float* scores, int T,
                        int idx_heads, int idx_dim, float w_scale, void* stream) {
    if (T <= 0 || idx_heads <= 0 || idx_dim <= 0) return 0;
    if (!view || layer_idx < 0 || layer_idx >= TKN_MAX_MQA_LAYERS || idx_heads != 4 || idx_dim != 128) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (T >= 2 && T <= 4) {
        k_idx_scores_4x128_t4<true><<<160, 128, 0, S(stream)>>>(
            q_idx, nullptr, w_idx, scores, nullptr, 0, view, layer_idx, T, w_scale);
        return last();
    }
    const dim3 grid(160, T, 1);
    k_idx_scores_view_4x128<<<grid, 128, 0, S(stream)>>>(
        q_idx, view, layer_idx, w_idx, scores, T, w_scale);
    return last();
}

int tkn_idx_topk_view(const float* scores, int32_t* topk_idx,
                      const tkn_slot_view_t* view, int T, int top_k, void* stream) {
    if (T <= 0 || top_k <= 0) return 0;
    if (!view) return static_cast<int>(hipErrorInvalidValue);
    if (T <= 16 && g_topk_split.ensure(T)) {
        const dim3 grid_g(TOPK_SPLIT_G, T, 1);
        k_topk_split_hist<2><<<grid_g, 256, 0, S(stream)>>>(
            scores, 0, nullptr, 0, view, top_k, g_topk_split.part_hist);
        k_topk_split_find<2><<<T, 256, 0, S(stream)>>>(
            0, nullptr, 0, view, top_k, g_topk_split.part_hist, g_topk_split.meta);
        k_topk_split_gather<2><<<grid_g, 256, 0, S(stream)>>>(
            scores, topk_idx, 0, nullptr, 0, view, top_k,
            g_topk_split.meta, g_topk_split.cand_idx, g_topk_split.cand_key);
        k_topk_split_finish<2><<<T, 256, 0, S(stream)>>>(
            scores, topk_idx, 0, nullptr, 0, view, top_k,
            g_topk_split.meta, g_topk_split.cand_idx, g_topk_split.cand_key);
        return last();
    }
    k_idx_topk_view<<<T, 256, 0, S(stream)>>>(scores, topk_idx, view, top_k);
    return last();
}

int tkn_mqa_attn_sparse_view(const float* q, const tkn_slot_view_t* view, int layer_idx,
                             const int32_t* topk_idx, int top_k,
                             float* out, int T, int n_heads, int n_kv_heads,
                             int head_dim, float scale, void* stream) {
    if (T <= 0 || top_k <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim != 256
        || !view || layer_idx < 0 || layer_idx >= TKN_MAX_MQA_LAYERS) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (!g_mqa_split.ensure(static_cast<size_t>(T) * n_heads)) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    const dim3 grid1((n_heads + 3) / 4, T, MQA_SPLIT_K);
    k_mqa_attn_d256_split_p1_sparse_view<<<grid1, 128, 0, S(stream)>>>(
        q, view, layer_idx, topk_idx, top_k,
        g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l,
        n_heads, n_kv_heads, scale);
    const dim3 grid2(n_heads, T, 1);
    k_mqa_attn_d256_split_p2<<<grid2, 256, 0, S(stream)>>>(
        g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l, out, n_heads);
    return last();
}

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
#if defined(__HIP_PLATFORM_AMD__)
    if (T >= 64 && idx_heads == 4 && idx_dim == 128) {
        const dim3 grid((n_kv + 63) / 64, (T + 63) / 64, 1);
        k_idx_scores_wmma_q64<<<grid, 256, 0, S(stream)>>>(
            q_idx, static_cast<const __half*>(k_idx_cache_f16), w_idx, scores,
            pos0, T, n_kv, w_scale);
        return last();
    }
    if (T >= 16 && idx_heads == 4 && idx_dim == 128) {
        const dim3 grid((n_kv + 63) / 64, (T + 15) / 16, 1);
        k_idx_scores_wmma<<<grid, 128, 0, S(stream)>>>(
            q_idx, static_cast<const __half*>(k_idx_cache_f16), w_idx, scores,
            pos0, T, n_kv, w_scale);
        return last();
    }
#endif
    if (idx_heads == 4 && idx_dim == 128) {
        const int g_blocks = (n_kv <= 640) ? ((n_kv + 3) / 4) : 160;
        const dim3 grid(g_blocks, T, 1);
        k_idx_scores_host_4x128<<<grid, 128, 0, S(stream)>>>(
            q_idx, static_cast<const __half*>(k_idx_cache_f16), w_idx, scores,
            pos0, T, n_kv, w_scale);
        return last();
    }
    const dim3 grid((n_kv + 3) / 4, T, 1);
    k_idx_scores<<<grid, 128, 0, S(stream)>>>(
        q_idx, static_cast<const __half*>(k_idx_cache_f16), w_idx, scores,
        pos0, n_kv, idx_heads, idx_dim, w_scale);
    return last();
}

int tkn_idx_topk(const float* scores, int32_t* topk_idx,
                 int pos0, int T, int n_kv, int top_k, void* stream) {
    if (T <= 0 || n_kv <= 0 || top_k <= 0) return 0;
    if (T <= 16 && n_kv >= 8192 && g_topk_split.ensure(T)) {
        const dim3 grid_g(TOPK_SPLIT_G, T, 1);
        k_topk_split_hist<0><<<grid_g, 256, 0, S(stream)>>>(
            scores, pos0, nullptr, n_kv, nullptr, top_k, g_topk_split.part_hist);
        k_topk_split_find<0><<<T, 256, 0, S(stream)>>>(
            pos0, nullptr, n_kv, nullptr, top_k, g_topk_split.part_hist, g_topk_split.meta);
        k_topk_split_gather<0><<<grid_g, 256, 0, S(stream)>>>(
            scores, topk_idx, pos0, nullptr, n_kv, nullptr, top_k,
            g_topk_split.meta, g_topk_split.cand_idx, g_topk_split.cand_key);
        k_topk_split_finish<0><<<T, 256, 0, S(stream)>>>(
            scores, topk_idx, pos0, nullptr, n_kv, nullptr, top_k,
            g_topk_split.meta, g_topk_split.cand_idx, g_topk_split.cand_key);
        return last();
    }
    if (n_kv >= 8192) {
        k_idx_topk_11bit<<<T, 256, 0, S(stream)>>>(scores, topk_idx, pos0, n_kv, top_k);
        return last();
    }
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
    if (head_dim == 256) {
        const int n_steps = (topk_idx != nullptr) ? top_k : (pos0 + T);
#if defined(__HIP_PLATFORM_AMD__)
        if (T >= 16 && n_heads == 16 && n_kv_heads == 1) {
            k_mqa_attn_d256_wmma<<<T, 128, 0, S(stream)>>>(
                q, static_cast<const __half*>(k_cache_f16), static_cast<const __half*>(v_cache_f16),
                topk_idx, top_k, out, pos0, n_kv_heads, scale);
            return last();
        }
#endif
        if (T <= 16 && n_steps >= 128 && g_mqa_split.ensure(static_cast<size_t>(T) * n_heads)) {
            const dim3 grid1((n_heads + 3) / 4, T, MQA_SPLIT_K);
            k_mqa_attn_d256_split_p1<<<grid1, 128, 0, S(stream)>>>(
                q, static_cast<const __half*>(k_cache_f16), static_cast<const __half*>(v_cache_f16),
                topk_idx, top_k, g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l,
                pos0, n_heads, n_kv_heads, scale);
            const dim3 grid2(n_heads, T, 1);
            k_mqa_attn_d256_split_p2<<<grid2, 256, 0, S(stream)>>>(
                g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l, out, n_heads);
            return last();
        }
        const dim3 grid((n_heads + 3) / 4, T, 1);
        k_mqa_attn_d256<<<grid, 128, 0, S(stream)>>>(
            q, static_cast<const __half*>(k_cache_f16), static_cast<const __half*>(v_cache_f16),
            topk_idx, top_k, out, pos0, n_heads, n_kv_heads, scale);
        return last();
    }
    const dim3 grid(n_heads, T, 1);
    k_mqa_attn<<<grid, 256, 0, S(stream)>>>(
        q, static_cast<const __half*>(k_cache_f16), static_cast<const __half*>(v_cache_f16),
        topk_idx, top_k, out, pos0, n_heads, n_kv_heads, head_dim, scale);
    return last();
}

// ---- Quantized-KV entry points (TKN_KV_*; F16 delegates to the plain entry points) ----

#define TKN_FMT_CHECK()                                                              \
    if (kv_fmt != TKN_KV_F16 && (head_dim != 256 || n_kv_heads != 1)) {              \
        return static_cast<int>(hipErrorInvalidValue);                                \
    }

int tkn_kv_store_fmt(const float* k, const float* v, void* k_cache, void* v_cache,
                     int pos0, int T, int n_kv_heads, int head_dim, int kv_fmt, void* stream) {
    if (T <= 0) return 0;
    TKN_FMT_CHECK();
    if (kv_fmt == TKN_KV_F16) {
        return tkn_kv_store_f16(k, v, k_cache, v_cache, pos0, T, n_kv_heads, head_dim, stream);
    }
    const dim3 grid((2 * T + 3) / 4);
    switch (kv_fmt) {
        case TKN_KV_INT8:
            k_kv_store_fmt<TKN_KV_INT8, 0><<<grid, 128, 0, S(stream)>>>(
                k, v, k_cache, v_cache, pos0, nullptr, nullptr, 0, T);
            break;
        case TKN_KV_Q4_0:
            k_kv_store_fmt<TKN_KV_Q4_0, 0><<<grid, 128, 0, S(stream)>>>(
                k, v, k_cache, v_cache, pos0, nullptr, nullptr, 0, T);
            break;
        case TKN_KV_K8V4:
            k_kv_store_fmt<TKN_KV_K8V4, 0><<<grid, 128, 0, S(stream)>>>(
                k, v, k_cache, v_cache, pos0, nullptr, nullptr, 0, T);
            break;
        default:
            return static_cast<int>(hipErrorInvalidValue);
    }
    return last();
}

int tkn_kv_store_fmt_posd(const float* k, const float* v, void* k_cache, void* v_cache,
                          const int32_t* pos_d, int T, int n_kv_heads, int head_dim,
                          int kv_fmt, void* stream) {
    if (T <= 0) return 0;
    TKN_FMT_CHECK();
    if (kv_fmt == TKN_KV_F16) {
        return tkn_kv_store_f16_posd(k, v, k_cache, v_cache, pos_d, T, n_kv_heads, head_dim, stream);
    }
    const dim3 grid((2 * T + 3) / 4);
    switch (kv_fmt) {
        case TKN_KV_INT8:
            k_kv_store_fmt<TKN_KV_INT8, 1><<<grid, 128, 0, S(stream)>>>(
                k, v, k_cache, v_cache, 0, pos_d, nullptr, 0, T);
            break;
        case TKN_KV_Q4_0:
            k_kv_store_fmt<TKN_KV_Q4_0, 1><<<grid, 128, 0, S(stream)>>>(
                k, v, k_cache, v_cache, 0, pos_d, nullptr, 0, T);
            break;
        case TKN_KV_K8V4:
            k_kv_store_fmt<TKN_KV_K8V4, 1><<<grid, 128, 0, S(stream)>>>(
                k, v, k_cache, v_cache, 0, pos_d, nullptr, 0, T);
            break;
        default:
            return static_cast<int>(hipErrorInvalidValue);
    }
    return last();
}

int tkn_kv_store_fmt_view(const float* k, const float* v,
                          const tkn_slot_view_t* view, int layer_idx,
                          int T, int n_kv_heads, int head_dim, int kv_fmt, void* stream) {
    if (T <= 0) return 0;
    if (!view || layer_idx < 0 || layer_idx >= TKN_MAX_MQA_LAYERS) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    TKN_FMT_CHECK();
    if (kv_fmt == TKN_KV_F16) {
        return tkn_kv_store_f16_view(k, v, view, layer_idx, T, n_kv_heads, head_dim, stream);
    }
    const dim3 grid((2 * T + 3) / 4);
    switch (kv_fmt) {
        case TKN_KV_INT8:
            k_kv_store_fmt<TKN_KV_INT8, 2><<<grid, 128, 0, S(stream)>>>(
                k, v, nullptr, nullptr, 0, nullptr, view, layer_idx, T);
            break;
        case TKN_KV_Q4_0:
            k_kv_store_fmt<TKN_KV_Q4_0, 2><<<grid, 128, 0, S(stream)>>>(
                k, v, nullptr, nullptr, 0, nullptr, view, layer_idx, T);
            break;
        case TKN_KV_K8V4:
            k_kv_store_fmt<TKN_KV_K8V4, 2><<<grid, 128, 0, S(stream)>>>(
                k, v, nullptr, nullptr, 0, nullptr, view, layer_idx, T);
            break;
        default:
            return static_cast<int>(hipErrorInvalidValue);
    }
    return last();
}

int tkn_mqa_attn_fmt(const float* q, const void* k_cache, const void* v_cache,
                     const int32_t* topk_idx, int top_k,
                     float* out, int pos0, int T, int n_heads, int n_kv_heads,
                     int head_dim, float scale, int kv_fmt, void* stream) {
    if (T <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || head_dim > 256) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    TKN_FMT_CHECK();
    if (kv_fmt == TKN_KV_F16) {
        return tkn_mqa_attn(q, k_cache, v_cache, topk_idx, top_k, out, pos0, T,
                            n_heads, n_kv_heads, head_dim, scale, stream);
    }
#if defined(__HIP_PLATFORM_AMD__)
    if (T >= 16 && n_heads == 16 && n_kv_heads == 1 && head_dim == 256) {
        switch (kv_fmt) {
            case TKN_KV_INT8:
                k_mqa_attn_d256_wmma_fmt<TKN_KV_INT8><<<T, 128, 0, S(stream)>>>(
                    q, k_cache, v_cache, topk_idx, top_k, out, pos0, n_kv_heads, scale);
                return last();
            case TKN_KV_Q4_0:
                k_mqa_attn_d256_wmma_fmt<TKN_KV_Q4_0><<<T, 128, 0, S(stream)>>>(
                    q, k_cache, v_cache, topk_idx, top_k, out, pos0, n_kv_heads, scale);
                return last();
            case TKN_KV_K8V4:
                k_mqa_attn_d256_wmma_fmt<TKN_KV_K8V4><<<T, 128, 0, S(stream)>>>(
                    q, k_cache, v_cache, topk_idx, top_k, out, pos0, n_kv_heads, scale);
                return last();
            default:
                return static_cast<int>(hipErrorInvalidValue);
        }
    }
#endif
    // Keep graph-captured g_mqa_split pointers immutable: large prefill T uses a separate
    // scratch buffer so g_mqa_split.ensure() can never hipFree() under pre-captured graphs.
    MqaSplitScratch& split = (static_cast<size_t>(T) * n_heads <= g_mqa_split.cap_rows &&
                              g_mqa_split.part_o != nullptr)
                                 ? g_mqa_split
                                 : g_mqa_split_prefill;
    if (!split.ensure(static_cast<size_t>(T) * n_heads)) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    const dim3 grid1((n_heads + 3) / 4, T, MQA_SPLIT_K);
    const dim3 grid2(n_heads, T, 1);
    switch (kv_fmt) {
        case TKN_KV_INT8:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_INT8, 0><<<grid1, 128, 0, S(stream)>>>(
                q, k_cache, v_cache, topk_idx, top_k, split.part_o, split.part_m,
                split.part_l, pos0, nullptr, nullptr, 0, n_heads, n_kv_heads, scale);
            break;
        case TKN_KV_Q4_0:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_Q4_0, 0><<<grid1, 128, 0, S(stream)>>>(
                q, k_cache, v_cache, topk_idx, top_k, split.part_o, split.part_m,
                split.part_l, pos0, nullptr, nullptr, 0, n_heads, n_kv_heads, scale);
            break;
        case TKN_KV_K8V4:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_K8V4, 0><<<grid1, 128, 0, S(stream)>>>(
                q, k_cache, v_cache, topk_idx, top_k, split.part_o, split.part_m,
                split.part_l, pos0, nullptr, nullptr, 0, n_heads, n_kv_heads, scale);
            break;
        default:
            return static_cast<int>(hipErrorInvalidValue);
    }
    k_mqa_attn_d256_split_p2<<<grid2, 256, 0, S(stream)>>>(
        split.part_o, split.part_m, split.part_l, out, n_heads);
    return last();
}

int tkn_mqa_attn_fmt_posd(const float* q, const void* k_cache, const void* v_cache,
                          float* out, const int32_t* pos_d, int T, int n_heads, int n_kv_heads,
                          int head_dim, float scale, int kv_fmt, void* stream) {
    if (T <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim != 256) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    TKN_FMT_CHECK();
    if (kv_fmt == TKN_KV_F16) {
        return tkn_mqa_attn_posd(q, k_cache, v_cache, out, pos_d, T, n_heads, n_kv_heads,
                                 head_dim, scale, stream);
    }
    if (!g_mqa_split.ensure(static_cast<size_t>(T) * n_heads)) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    const dim3 grid1((n_heads + 3) / 4, T, MQA_SPLIT_K);
    const dim3 grid2(n_heads, T, 1);
    switch (kv_fmt) {
        case TKN_KV_INT8:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_INT8, 1><<<grid1, 128, 0, S(stream)>>>(
                q, k_cache, v_cache, nullptr, 0, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, pos_d, nullptr, 0, n_heads, n_kv_heads, scale);
            break;
        case TKN_KV_Q4_0:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_Q4_0, 1><<<grid1, 128, 0, S(stream)>>>(
                q, k_cache, v_cache, nullptr, 0, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, pos_d, nullptr, 0, n_heads, n_kv_heads, scale);
            break;
        case TKN_KV_K8V4:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_K8V4, 1><<<grid1, 128, 0, S(stream)>>>(
                q, k_cache, v_cache, nullptr, 0, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, pos_d, nullptr, 0, n_heads, n_kv_heads, scale);
            break;
        default:
            return static_cast<int>(hipErrorInvalidValue);
    }
    k_mqa_attn_d256_split_p2<<<grid2, 256, 0, S(stream)>>>(
        g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l, out, n_heads);
    return last();
}

int tkn_mqa_attn_sparse_fmt_posd(const float* q, const void* k_cache, const void* v_cache,
                                 const int32_t* topk_idx, int top_k,
                                 float* out, const int32_t* pos_d, int T, int n_heads,
                                 int n_kv_heads, int head_dim, float scale, int kv_fmt,
                                 void* stream) {
    if (T <= 0 || top_k <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim != 256) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    TKN_FMT_CHECK();
    if (kv_fmt == TKN_KV_F16) {
        return tkn_mqa_attn_sparse_posd(q, k_cache, v_cache, topk_idx, top_k, out, pos_d, T,
                                        n_heads, n_kv_heads, head_dim, scale, stream);
    }
    if (!g_mqa_split.ensure(static_cast<size_t>(T) * n_heads)) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    const dim3 grid1((n_heads + 3) / 4, T, MQA_SPLIT_K);
    const dim3 grid2(n_heads, T, 1);
    switch (kv_fmt) {
        case TKN_KV_INT8:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_INT8, 1><<<grid1, 128, 0, S(stream)>>>(
                q, k_cache, v_cache, topk_idx, top_k, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, pos_d, nullptr, 0, n_heads, n_kv_heads, scale);
            break;
        case TKN_KV_Q4_0:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_Q4_0, 1><<<grid1, 128, 0, S(stream)>>>(
                q, k_cache, v_cache, topk_idx, top_k, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, pos_d, nullptr, 0, n_heads, n_kv_heads, scale);
            break;
        case TKN_KV_K8V4:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_K8V4, 1><<<grid1, 128, 0, S(stream)>>>(
                q, k_cache, v_cache, topk_idx, top_k, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, pos_d, nullptr, 0, n_heads, n_kv_heads, scale);
            break;
        default:
            return static_cast<int>(hipErrorInvalidValue);
    }
    k_mqa_attn_d256_split_p2<<<grid2, 256, 0, S(stream)>>>(
        g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l, out, n_heads);
    return last();
}

int tkn_mqa_attn_fmt_view(const float* q, const tkn_slot_view_t* view, int layer_idx,
                          float* out, int T, int n_heads, int n_kv_heads,
                          int head_dim, float scale, int kv_fmt, void* stream) {
    if (T <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim != 256
        || !view || layer_idx < 0 || layer_idx >= TKN_MAX_MQA_LAYERS) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    TKN_FMT_CHECK();
    if (kv_fmt == TKN_KV_F16) {
        return tkn_mqa_attn_view(q, view, layer_idx, out, T, n_heads, n_kv_heads,
                                 head_dim, scale, stream);
    }
    if (!g_mqa_split.ensure(static_cast<size_t>(T) * n_heads)) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    const dim3 grid1((n_heads + 3) / 4, T, MQA_SPLIT_K);
    const dim3 grid2(n_heads, T, 1);
    switch (kv_fmt) {
        case TKN_KV_INT8:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_INT8, 2><<<grid1, 128, 0, S(stream)>>>(
                q, nullptr, nullptr, nullptr, 0, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, nullptr, view, layer_idx, n_heads, n_kv_heads, scale);
            break;
        case TKN_KV_Q4_0:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_Q4_0, 2><<<grid1, 128, 0, S(stream)>>>(
                q, nullptr, nullptr, nullptr, 0, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, nullptr, view, layer_idx, n_heads, n_kv_heads, scale);
            break;
        case TKN_KV_K8V4:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_K8V4, 2><<<grid1, 128, 0, S(stream)>>>(
                q, nullptr, nullptr, nullptr, 0, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, nullptr, view, layer_idx, n_heads, n_kv_heads, scale);
            break;
        default:
            return static_cast<int>(hipErrorInvalidValue);
    }
    k_mqa_attn_d256_split_p2<<<grid2, 256, 0, S(stream)>>>(
        g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l, out, n_heads);
    return last();
}

int tkn_mqa_attn_sparse_fmt_view(const float* q, const tkn_slot_view_t* view, int layer_idx,
                                 const int32_t* topk_idx, int top_k,
                                 float* out, int T, int n_heads, int n_kv_heads,
                                 int head_dim, float scale, int kv_fmt, void* stream) {
    if (T <= 0 || top_k <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim != 256
        || !view || layer_idx < 0 || layer_idx >= TKN_MAX_MQA_LAYERS) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    TKN_FMT_CHECK();
    if (kv_fmt == TKN_KV_F16) {
        return tkn_mqa_attn_sparse_view(q, view, layer_idx, topk_idx, top_k, out, T,
                                        n_heads, n_kv_heads, head_dim, scale, stream);
    }
    if (!g_mqa_split.ensure(static_cast<size_t>(T) * n_heads)) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    const dim3 grid1((n_heads + 3) / 4, T, MQA_SPLIT_K);
    const dim3 grid2(n_heads, T, 1);
    switch (kv_fmt) {
        case TKN_KV_INT8:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_INT8, 2><<<grid1, 128, 0, S(stream)>>>(
                q, nullptr, nullptr, topk_idx, top_k, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, nullptr, view, layer_idx, n_heads, n_kv_heads, scale);
            break;
        case TKN_KV_Q4_0:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_Q4_0, 2><<<grid1, 128, 0, S(stream)>>>(
                q, nullptr, nullptr, topk_idx, top_k, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, nullptr, view, layer_idx, n_heads, n_kv_heads, scale);
            break;
        case TKN_KV_K8V4:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_K8V4, 2><<<grid1, 128, 0, S(stream)>>>(
                q, nullptr, nullptr, topk_idx, top_k, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, nullptr, view, layer_idx, n_heads, n_kv_heads, scale);
            break;
        default:
            return static_cast<int>(hipErrorInvalidValue);
    }
    k_mqa_attn_d256_split_p2<<<grid2, 256, 0, S(stream)>>>(
        g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l, out, n_heads);
    return last();
}

// Mask out non-ancestor intra-tree indexer scores so `tkn_idx_topk` only selects valid tree paths.
__global__ void k_idx_scores_tree_mask(float* __restrict__ scores, int pos0, int T, int n_kv,
                                       const uint32_t* __restrict__ tree_mask) {
    const int t = blockIdx.x;
    const int j = threadIdx.x;
    if (t >= T || j >= T) return;
    if (((tree_mask[t] >> j) & 1u) == 0u) {
        scores[static_cast<size_t>(t) * n_kv + pos0 + j] = -INFINITY;
    }
}

__global__ void k_idx_scores_tree_mask_view(float* __restrict__ scores,
                                            const tkn_slot_view_t* __restrict__ view, int T,
                                            const uint32_t* __restrict__ tree_mask) {
    const int t = blockIdx.x;
    const int j = threadIdx.x;
    if (t >= T || j >= T) return;
    if (((tree_mask[t] >> j) & 1u) == 0u) {
        scores[static_cast<size_t>(t) * view->ld_scores + view->pos + j] = -INFINITY;
    }
}

// In-place compaction of winning tree path rows `[pos0 + path_nodes[i]] -> [pos0 + i]` for
// strictly increasing `path_nodes[0..k_len-1]` (safe in-place since each thread handles one
// fixed byte offset sequentially across `i = 0..k_len-1` and `path_nodes[i] >= i`).
__global__ void k_compact_rows_bytes(uint8_t* __restrict__ base, int pos0,
                                     const int32_t* __restrict__ path_nodes,
                                     int k_len, size_t row_bytes) {
    const size_t b = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= row_bytes) return;
    for (int i = 0; i < k_len; ++i) {
        const int src = path_nodes[i];
        if (src != i) {
            base[static_cast<size_t>(pos0 + i) * row_bytes + b] =
                base[static_cast<size_t>(pos0 + src) * row_bytes + b];
        }
    }
}

__global__ void k_gather_f32_rows_inplace(float* __restrict__ buf,
                                          const int32_t* __restrict__ path_nodes,
                                          int k_len, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    for (int i = 0; i < k_len; ++i) {
        const int src = path_nodes[i];
        if (src != i) {
            buf[static_cast<size_t>(i) * cols + c] = buf[static_cast<size_t>(src) * cols + c];
        }
    }
}

int tkn_idx_scores_tree_mask(float* scores, int pos0, int T, int n_kv,
                             const uint32_t* tree_mask_d, void* stream) {
    if (T <= 0 || T > 32 || !scores || !tree_mask_d) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    k_idx_scores_tree_mask<<<T, 32, 0, S(stream)>>>(scores, pos0, T, n_kv, tree_mask_d);
    return last();
}

int tkn_idx_scores_tree_mask_view(float* scores, const tkn_slot_view_t* view, int T,
                                  const uint32_t* tree_mask_d, void* stream) {
    if (T <= 0 || T > 32 || !scores || !view || !tree_mask_d) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    k_idx_scores_tree_mask_view<<<T, 32, 0, S(stream)>>>(scores, view, T, tree_mask_d);
    return last();
}

int tkn_mqa_attn_tree_fmt_view(const float* q, const tkn_slot_view_t* view, int layer_idx,
                               const int32_t* topk_idx, int top_k,
                               const uint32_t* tree_mask_d,
                               float* out, int T, int n_heads, int n_kv_heads,
                               int head_dim, float scale, int kv_fmt, void* stream) {
    if (T <= 0 || T > 32 || n_heads <= 0 || n_kv_heads <= 0 || head_dim != 256
        || !view || !tree_mask_d || layer_idx < 0 || layer_idx >= TKN_MAX_MQA_LAYERS) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    TKN_FMT_CHECK();
    if (!g_mqa_split.ensure(static_cast<size_t>(T) * n_heads)) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    const dim3 grid1((n_heads + 3) / 4, T, MQA_SPLIT_K);
    const dim3 grid2(n_heads, T, 1);
    switch (kv_fmt) {
        case TKN_KV_F16:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_F16, 2><<<grid1, 128, 0, S(stream)>>>(
                q, nullptr, nullptr, topk_idx, top_k, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, nullptr, view, layer_idx, n_heads, n_kv_heads, scale, tree_mask_d);
            break;
        case TKN_KV_INT8:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_INT8, 2><<<grid1, 128, 0, S(stream)>>>(
                q, nullptr, nullptr, topk_idx, top_k, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, nullptr, view, layer_idx, n_heads, n_kv_heads, scale, tree_mask_d);
            break;
        case TKN_KV_Q4_0:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_Q4_0, 2><<<grid1, 128, 0, S(stream)>>>(
                q, nullptr, nullptr, topk_idx, top_k, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, nullptr, view, layer_idx, n_heads, n_kv_heads, scale, tree_mask_d);
            break;
        case TKN_KV_K8V4:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_K8V4, 2><<<grid1, 128, 0, S(stream)>>>(
                q, nullptr, nullptr, topk_idx, top_k, g_mqa_split.part_o, g_mqa_split.part_m,
                g_mqa_split.part_l, 0, nullptr, view, layer_idx, n_heads, n_kv_heads, scale, tree_mask_d);
            break;
        default:
            return static_cast<int>(hipErrorInvalidValue);
    }
    k_mqa_attn_d256_split_p2<<<grid2, 256, 0, S(stream)>>>(
        g_mqa_split.part_o, g_mqa_split.part_m, g_mqa_split.part_l, out, n_heads);
    return last();
}

int tkn_mqa_attn_tree_fmt(const float* q, const void* k_cache, const void* v_cache,
                          const int32_t* topk_idx, int top_k,
                          const uint32_t* tree_mask_d,
                          float* out, int pos0, int T, int n_heads, int n_kv_heads,
                          int head_dim, float scale, int kv_fmt, void* stream) {
    if (T <= 0 || T > 32 || n_heads <= 0 || n_kv_heads <= 0 || head_dim != 256 || !tree_mask_d) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    TKN_FMT_CHECK();
    MqaSplitScratch& split = (static_cast<size_t>(T) * n_heads <= g_mqa_split.cap_rows &&
                              g_mqa_split.part_o != nullptr)
                                 ? g_mqa_split
                                 : g_mqa_split_prefill;
    if (!split.ensure(static_cast<size_t>(T) * n_heads)) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    const dim3 grid1((n_heads + 3) / 4, T, MQA_SPLIT_K);
    const dim3 grid2(n_heads, T, 1);
    switch (kv_fmt) {
        case TKN_KV_F16:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_F16, 0><<<grid1, 128, 0, S(stream)>>>(
                q, k_cache, v_cache, topk_idx, top_k, split.part_o, split.part_m,
                split.part_l, pos0, nullptr, nullptr, 0, n_heads, n_kv_heads, scale, tree_mask_d);
            break;
        case TKN_KV_INT8:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_INT8, 0><<<grid1, 128, 0, S(stream)>>>(
                q, k_cache, v_cache, topk_idx, top_k, split.part_o, split.part_m,
                split.part_l, pos0, nullptr, nullptr, 0, n_heads, n_kv_heads, scale, tree_mask_d);
            break;
        case TKN_KV_Q4_0:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_Q4_0, 0><<<grid1, 128, 0, S(stream)>>>(
                q, k_cache, v_cache, topk_idx, top_k, split.part_o, split.part_m,
                split.part_l, pos0, nullptr, nullptr, 0, n_heads, n_kv_heads, scale, tree_mask_d);
            break;
        case TKN_KV_K8V4:
            k_mqa_attn_d256_split_p1_fmt<TKN_KV_K8V4, 0><<<grid1, 128, 0, S(stream)>>>(
                q, k_cache, v_cache, topk_idx, top_k, split.part_o, split.part_m,
                split.part_l, pos0, nullptr, nullptr, 0, n_heads, n_kv_heads, scale, tree_mask_d);
            break;
        default:
            return static_cast<int>(hipErrorInvalidValue);
    }
    k_mqa_attn_d256_split_p2<<<grid2, 256, 0, S(stream)>>>(
        split.part_o, split.part_m, split.part_l, out, n_heads);
    return last();
}

int tkn_mqa_compact_kv(void* k_cache, void* v_cache, void* k_idx_cache,
                       int pos0, const int32_t* path_nodes_d, int k_len,
                       int n_kv_heads, int head_dim, int idx_dim, int kv_fmt, void* stream) {
    if (k_len <= 1) return 0;
    if (!path_nodes_d || n_kv_heads <= 0 || head_dim <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    TKN_FMT_CHECK();
    const size_t k_rb = static_cast<size_t>(n_kv_heads) *
                        (kv_fmt == TKN_KV_F16
                             ? static_cast<size_t>(head_dim) * 2
                             : ((kv_fmt == TKN_KV_INT8 || kv_fmt == TKN_KV_K8V4) ? KV_INT8_ROW_BYTES
                                                                                 : KV_Q4_ROW_BYTES));
    const size_t v_rb = static_cast<size_t>(n_kv_heads) *
                        (kv_fmt == TKN_KV_F16
                             ? static_cast<size_t>(head_dim) * 2
                             : ((kv_fmt == TKN_KV_Q4_0 || kv_fmt == TKN_KV_K8V4) ? KV_Q4_ROW_BYTES
                                                                                 : KV_INT8_ROW_BYTES));
    if (k_cache) {
        k_compact_rows_bytes<<<static_cast<unsigned>((k_rb + 255) / 256), 256, 0, S(stream)>>>(
            static_cast<uint8_t*>(k_cache), pos0, path_nodes_d, k_len, k_rb);
    }
    if (v_cache) {
        k_compact_rows_bytes<<<static_cast<unsigned>((v_rb + 255) / 256), 256, 0, S(stream)>>>(
            static_cast<uint8_t*>(v_cache), pos0, path_nodes_d, k_len, v_rb);
    }
    if (k_idx_cache && idx_dim > 0) {
        const size_t idx_rb = static_cast<size_t>(idx_dim) * 2;
        k_compact_rows_bytes<<<static_cast<unsigned>((idx_rb + 255) / 256), 256, 0, S(stream)>>>(
            static_cast<uint8_t*>(k_idx_cache), pos0, path_nodes_d, k_len, idx_rb);
    }
    return last();
}

int tkn_gather_f32_rows(float* buf, const int32_t* path_nodes_d, int k_len, int cols, void* stream) {
    if (k_len <= 1 || cols <= 0) return 0;
    if (!buf || !path_nodes_d) return static_cast<int>(hipErrorInvalidValue);
    k_gather_f32_rows_inplace<<<(cols + 255) / 256, 256, 0, S(stream)>>>(buf, path_nodes_d, k_len, cols);
    return last();
}

#undef TKN_FMT_CHECK

}  // extern "C"
