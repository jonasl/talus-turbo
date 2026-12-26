// src/inkling2/inkling2_attn.cu - Inkling-2-Mini SWA-1024 Ring & Global (FP16 / Int8 Paged) KV Store + RelPos Sink GQA Attention
//
// Mathematical semantics follow Inkling-2-Mini (Thinking Machines Lab, Apache-2.0) and Strata's
// reference (`engine/src/inkling2/ink_cpu_backend.cpp` + `hip/ink_hip_ops.hip.h`, MIT).
// SPDX-License-Identifier: MIT

#include "talus_inkling2_kernels.h"
#include "talus_kv_codec.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float attn_dot2_f16(__half2 a, __half2 b, float acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));
    f16x2_t va, vb;
    __builtin_memcpy(&va, &a, 4);
    __builtin_memcpy(&vb, &b, 4);
    return __builtin_amdgcn_fdot2(va, vb, acc, false);
#else
    return fmaf(__low2float(a), __low2float(b), fmaf(__high2float(a), __high2float(b), acc));
#endif
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave16_sum(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

__device__ __forceinline__ float wave16_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 8, 16));
    v = fmaxf(v, __shfl_xor(v, 4, 16));
    v = fmaxf(v, __shfl_xor(v, 2, 16));
    v = fmaxf(v, __shfl_xor(v, 1, 16));
    return v;
}

__device__ __forceinline__ size_t phys_row_of(
    int logical_pos, int kv_cap, int is_swa, const int32_t* page_table, int chunk_shift) {
    if (is_swa) {
        return static_cast<size_t>(logical_pos % kv_cap);
    }
    if (page_table != nullptr && chunk_shift > 0) {
        const int c = logical_pos >> chunk_shift;
        const int off = logical_pos & ((1 << chunk_shift) - 1);
        const int pc = page_table[c];
        return (static_cast<size_t>(pc) << chunk_shift) + static_cast<size_t>(off);
    }
    return static_cast<size_t>(logical_pos);
}

__device__ __forceinline__ size_t phys_row_fast(
    int logical_pos, int kv_cap, int is_swa, int swa_mask,
    const int32_t* page_table, int chunk_shift) {
    if (is_swa) {
        return static_cast<size_t>(swa_mask ? (logical_pos & swa_mask) : (logical_pos % kv_cap));
    }
    if (page_table != nullptr && chunk_shift > 0) {
        const int c = logical_pos >> chunk_shift;
        const int off = logical_pos & ((1 << chunk_shift) - 1);
        return (static_cast<size_t>(page_table[c]) << chunk_shift) + static_cast<size_t>(off);
    }
    return static_cast<size_t>(logical_pos);
}

__global__ void __launch_bounds__(32) k_kv_store_slots(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const tki_attn_slot_desc_t* __restrict__ slots_dev,
    int B, int n_kv, int head_dim, int is_swa, int kv_fmt, int chunk_shift) {
    const int kh = blockIdx.x;
    const int b = blockIdx.y;
    if (kh >= n_kv || b >= B) return;
    const int lane = threadIdx.x;

    const tki_attn_slot_desc_t sl = slots_dev[b];
    const size_t row = phys_row_of(sl.pos, sl.kv_cap, is_swa, sl.page_table, chunk_shift);
    const int fmt = is_swa ? TKI_KV_F16 : kv_fmt;

    const float* ks = k_in + (static_cast<size_t>(b) * n_kv + kh) * head_dim;
    const float* vs = v_in + (static_cast<size_t>(b) * n_kv + kh) * head_dim;
    talus::kv::store_vec_head(ks, sl.k_buf, sl.k_scale, row, kh, n_kv, head_dim, fmt, lane, false);
    talus::kv::store_vec_head(vs, sl.v_buf, sl.v_scale, row, kh, n_kv, head_dim, fmt, lane, true);
}

__global__ void __launch_bounds__(32) k_kv_store_seq(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    void* __restrict__ k_buf,
    void* __restrict__ v_buf,
    void* __restrict__ k_scale,
    void* __restrict__ v_scale,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_dev,
    int pos0, int T, int n_kv, int head_dim, int kv_cap,
    int is_swa, int kv_fmt, int chunk_shift) {
    const int kh = blockIdx.x;
    const int t = blockIdx.y;
    if (kh >= n_kv || t >= T) return;
    const int lane = threadIdx.x;

    const int pos = pos_dev ? pos_dev[t] : (pos0 + t);
    const size_t row = phys_row_of(pos, kv_cap, is_swa, page_table, chunk_shift);
    const int fmt = is_swa ? TKI_KV_F16 : kv_fmt;

    const float* ks = k_in + (static_cast<size_t>(t) * n_kv + kh) * head_dim;
    const float* vs = v_in + (static_cast<size_t>(t) * n_kv + kh) * head_dim;
    talus::kv::store_vec_head(ks, k_buf, k_scale, row, kh, n_kv, head_dim, fmt, lane, false);
    talus::kv::store_vec_head(vs, v_buf, v_scale, row, kh, n_kv, head_dim, fmt, lane, true);
}

// Hazard-free sequential KV row compaction for speculative tree commit:
// Grid (n_kv,), Block 32 (1 wave per KV head). Copies src_pos[k] -> dst_pos[k] for k=0..n_moves-1
// in strict sequential order so overlapping chains (e.g. 3->1, 4->2, 5->3) never race.
__global__ void __launch_bounds__(32) k_kv_compact_rows(
    void* __restrict__ k_buf,
    void* __restrict__ v_buf,
    void* __restrict__ k_scale,
    void* __restrict__ v_scale,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ src_pos_dev,
    const int32_t* __restrict__ dst_pos_dev,
    int n_moves, int n_kv, int head_dim, int kv_cap,
    int is_swa, int kv_fmt, int chunk_shift) {
    const int kh = blockIdx.x;
    if (kh >= n_kv) return;
    const int lane = threadIdx.x;

    const int eff_fmt = (is_swa || k_scale == nullptr || v_scale == nullptr ||
                         (talus::kv::is_rht_format(kv_fmt) && head_dim != 128))
                        ? TKI_KV_F16 : kv_fmt;

    int k_bytes = head_dim * 2;
    int v_bytes = head_dim * 2;
    if (eff_fmt == TKI_KV_INT8) {
        k_bytes = head_dim;
        v_bytes = head_dim;
    } else if (eff_fmt == TKI_KV_Q4 || eff_fmt == TKI_KV_RHT_K4V4) {
        k_bytes = head_dim >> 1;
        v_bytes = head_dim >> 1;
    } else if (eff_fmt == TKI_KV_RHT_K4V2) {
        k_bytes = head_dim >> 1;
        v_bytes = head_dim >> 2;
    } else if (eff_fmt == TKI_KV_RHT_K2V2) {
        k_bytes = head_dim >> 2;
        v_bytes = head_dim >> 2;
    }
    const int k_u32 = k_bytes >> 2;
    const int v_u32 = v_bytes >> 2;
    const bool has_sc = (eff_fmt != TKI_KV_F16);
    const int n_grp = head_dim >> 6;

    uint32_t* kb32 = static_cast<uint32_t*>(k_buf);
    uint32_t* vb32 = static_cast<uint32_t*>(v_buf);
    __half* ks16 = static_cast<__half*>(k_scale);
    __half* vs16 = static_cast<__half*>(v_scale);

    for (int k = 0; k < n_moves; ++k) {
        const int sp = src_pos_dev[k];
        const int dp = dst_pos_dev[k];
        if (sp == dp) continue;
        const size_t srow = phys_row_of(sp, kv_cap, is_swa, page_table, chunk_shift);
        const size_t drow = phys_row_of(dp, kv_cap, is_swa, page_table, chunk_shift);
        if (srow == drow) continue;
        const size_t sh = srow * static_cast<size_t>(n_kv) + static_cast<size_t>(kh);
        const size_t dh = drow * static_cast<size_t>(n_kv) + static_cast<size_t>(kh);
        for (int i = lane; i < k_u32; i += 32) {
            kb32[dh * static_cast<size_t>(k_u32) + i] = kb32[sh * static_cast<size_t>(k_u32) + i];
        }
        for (int i = lane; i < v_u32; i += 32) {
            vb32[dh * static_cast<size_t>(v_u32) + i] = vb32[sh * static_cast<size_t>(v_u32) + i];
        }
        if (has_sc) {
            for (int g = lane; g < n_grp; g += 32) {
                ks16[dh * static_cast<size_t>(n_grp) + g] = ks16[sh * static_cast<size_t>(n_grp) + g];
                vs16[dh * static_cast<size_t>(n_grp) + g] = vs16[sh * static_cast<size_t>(n_grp) + g];
            }
        }
    }
}

using talus::kv::load_kv4_f32;
using talus::kv::load_kv4_lds128;

// Single-wave-per-head exact online-softmax RelPos Sink GQA kernel (head_dim == 128, d_rel <= 16).
// 32 lanes hold 4 Q elements and 4 O accumulators each in registers -> zero LDS!
__device__ __forceinline__ void attn_head_wave32(
    const float* __restrict__ qh,
    const float* __restrict__ rh,
    float sink_score,
    const float* __restrict__ gate_h,
    const float* __restrict__ rel_proj_t,
    const void* __restrict__ k_buf,
    const void* __restrict__ v_buf,
    const void* __restrict__ k_scale,
    const void* __restrict__ v_scale,
    const int32_t* __restrict__ page_table,
    float* __restrict__ out_h,
    int pos, int kvh, int n_kv, int head_dim,
    int d_rel, int rel_extent, int swa_win, int kv_cap,
    int is_swa, int kv_fmt, int chunk_shift, int lane) {
    const int d0 = lane * 4;
    float4 qv = *reinterpret_cast<const float4*>(qh + d0);
    const float r_lane = (lane < d_rel) ? rh[lane] : 0.0f;
    const float attn_scale = rsqrtf(static_cast<float>(head_dim));
    const int fmt = is_swa ? TKI_KV_F16 : kv_fmt;
    const bool use_rht = talus::kv::is_rht_format(fmt) && head_dim == 128;
    if (use_rht) {
        talus::kv::rht128_fwd(qv.x, qv.y, qv.z, qv.w, lane, talus::kv::kRhtSeedQK);
    }

    float h_max = sink_score;
    float h_sum = 1.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int k_start = is_swa ? max(0, pos - swa_win + 1) : 0;
    for (int kp = k_start; kp <= pos; ++kp) {
        const size_t row = phys_row_of(kp, kv_cap, is_swa, page_table, chunk_shift);
        float k0, k1, k2, k3, v0, v1, v2, v3;
        load_kv4_f32(k_buf, v_buf, k_scale, v_scale, row, kvh, n_kv, head_dim, fmt, lane,
                     k0, k1, k2, k3, v0, v1, v2, v3);

        float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
        dot = wave32_sum(dot);

        const int dist = pos - kp;
        float rbias = 0.0f;
        if (dist < rel_extent) {
            const float rp = (lane < d_rel) ? rel_proj_t[static_cast<size_t>(dist) * d_rel + lane] : 0.0f;
            float rdot = wave16_sum(r_lane * rp);
            rbias = __shfl(rdot, 0, 32);
        }

        const float sc = dot * attn_scale + rbias;
        if (sc > h_max) {
            const float exp_old = __expf(h_max - sc);
            h_sum = h_sum * exp_old + 1.0f;
            o0 = fmaf(o0, exp_old, v0);
            o1 = fmaf(o1, exp_old, v1);
            o2 = fmaf(o2, exp_old, v2);
            o3 = fmaf(o3, exp_old, v3);
            h_max = sc;
        } else {
            const float w = __expf(sc - h_max);
            h_sum += w;
            o0 = fmaf(w, v0, o0);
            o1 = fmaf(w, v1, o1);
            o2 = fmaf(w, v2, o2);
            o3 = fmaf(w, v3, o3);
        }
    }

    const float inv = 1.0f / h_sum;
    o0 *= inv; o1 *= inv; o2 *= inv; o3 *= inv;
    if (use_rht) {
        talus::kv::rht128_inv(o0, o1, o2, o3, lane, talus::kv::kRhtSeedVO);
    }
    const float4 gv = *reinterpret_cast<const float4*>(gate_h + d0);
    const float s0 = 1.0f / (1.0f + __expf(-gv.x));
    const float s1 = 1.0f / (1.0f + __expf(-gv.y));
    const float s2 = 1.0f / (1.0f + __expf(-gv.z));
    const float s3 = 1.0f / (1.0f + __expf(-gv.w));
    *reinterpret_cast<float4*>(out_h + d0) = make_float4(o0 * s0, o1 * s1, o2 * s2, o3 * s3);
}

__global__ void __launch_bounds__(32) k_attn_decode_slots(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sinks,
    const float* __restrict__ gate_a,
    const float* __restrict__ rel_proj_t,
    const tki_attn_slot_desc_t* __restrict__ slots_dev,
    float* __restrict__ out,
    int B, int n_head, int n_kv, int head_dim,
    int d_rel, int rel_extent, int swa_win,
    int is_swa, int kv_fmt, int chunk_shift) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= n_head || b >= B) return;
    const int lane = threadIdx.x;
    const int kvh = h / (n_head / n_kv);
    const tki_attn_slot_desc_t sl = slots_dev[b];

    attn_head_wave32(
        q + (static_cast<size_t>(b) * n_head + h) * head_dim,
        r + (static_cast<size_t>(b) * n_head + h) * d_rel,
        sinks[static_cast<size_t>(b) * n_head + h],
        gate_a + (static_cast<size_t>(b) * n_head + h) * head_dim,
        rel_proj_t,
        sl.k_buf, sl.v_buf, sl.k_scale, sl.v_scale, sl.page_table,
        out + (static_cast<size_t>(b) * n_head + h) * head_dim,
        sl.pos, kvh, n_kv, head_dim, d_rel, rel_extent, swa_win, sl.kv_cap,
        is_swa, kv_fmt, chunk_shift, lane);
}

// Split-KV Pass 1: Grid (n_head, n_split, B), Block 32 (1 wave per (head, split, batch))
// Each split writes [max_v, sum_exp, o[0..head_dim-1]] into split_scratch.
__global__ void __launch_bounds__(32) k_attn_decode_split_p1(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sinks,
    const float* __restrict__ rel_proj_t,
    const tki_attn_slot_desc_t* __restrict__ slots_dev,
    float* __restrict__ split_scratch,
    int B, int n_head, int n_kv, int head_dim,
    int d_rel, int rel_extent, int swa_win,
    int is_swa, int kv_fmt, int chunk_shift, int n_split) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int b = blockIdx.z;
    if (h >= n_head || sp >= n_split || b >= B) return;
    const int lane = threadIdx.x;
    const int kvh = h / (n_head / n_kv);
    const tki_attn_slot_desc_t sl = slots_dev[b];

    const int pos = sl.pos;
    const int k_start = is_swa ? max(0, pos - swa_win + 1) : 0;
    const int total_k = pos - k_start + 1;
    const int chunk = (total_k + n_split - 1) / n_split;
    const int kp0 = k_start + sp * chunk;
    const int kp1 = min(pos + 1, kp0 + chunk);

    const int stride = head_dim + 2;
    float* dst = split_scratch + ((static_cast<size_t>(b) * n_head + h) * n_split + sp) * stride;

    if (kp0 >= kp1 && sp > 0) {
        if (lane == 0) {
            dst[0] = -1e30f;
            dst[1] = 0.0f;
        }
        return;
    }

    const int d0 = lane * 4;
    const float* qh = q + (static_cast<size_t>(b) * n_head + h) * head_dim;
    const float* rh = r + (static_cast<size_t>(b) * n_head + h) * d_rel;
    float4 qv = *reinterpret_cast<const float4*>(qh + d0);
    const float r_lane = (lane < d_rel) ? rh[lane] : 0.0f;
    const float attn_scale = rsqrtf(static_cast<float>(head_dim));
    const int fmt = is_swa ? TKI_KV_F16 : kv_fmt;
    if (talus::kv::is_rht_format(fmt) && head_dim == 128) {
        talus::kv::rht128_fwd(qv.x, qv.y, qv.z, qv.w, lane, talus::kv::kRhtSeedQK);
    }

    float h_max = (sp == 0) ? sinks[static_cast<size_t>(b) * n_head + h] : -1e30f;
    float h_sum = (sp == 0) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int kp = kp0; kp < kp1; ++kp) {
        const size_t row = phys_row_of(kp, sl.kv_cap, is_swa, sl.page_table, chunk_shift);
        float k0, k1, k2, k3, v0, v1, v2, v3;
        load_kv4_f32(sl.k_buf, sl.v_buf, sl.k_scale, sl.v_scale, row, kvh, n_kv, head_dim, fmt, lane,
                     k0, k1, k2, k3, v0, v1, v2, v3);

        float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
        dot = wave32_sum(dot);

        const int dist = pos - kp;
        float rbias = 0.0f;
        if (dist < rel_extent) {
            const float rp = (lane < d_rel) ? rel_proj_t[static_cast<size_t>(dist) * d_rel + lane] : 0.0f;
            float rdot = wave16_sum(r_lane * rp);
            rbias = __shfl(rdot, 0, 32);
        }

        const float sc = dot * attn_scale + rbias;
        if (sc > h_max) {
            const float exp_old = (h_sum > 0.0f) ? __expf(h_max - sc) : 0.0f;
            h_sum = h_sum * exp_old + 1.0f;
            o0 = fmaf(o0, exp_old, v0);
            o1 = fmaf(o1, exp_old, v1);
            o2 = fmaf(o2, exp_old, v2);
            o3 = fmaf(o3, exp_old, v3);
            h_max = sc;
        } else {
            const float w = __expf(sc - h_max);
            h_sum += w;
            o0 = fmaf(w, v0, o0);
            o1 = fmaf(w, v1, o1);
            o2 = fmaf(w, v2, o2);
            o3 = fmaf(w, v3, o3);
        }
    }

    if (lane == 0) {
        dst[0] = h_max;
        dst[1] = h_sum;
    }
    dst[2 + d0 + 0] = o0;
    dst[2 + d0 + 1] = o1;
    dst[2 + d0 + 2] = o2;
    dst[2 + d0 + 3] = o3;
}

// GQA-3 Shared Split-KV Decode Pass 1 (templated on compile-time FMT, head_dim == 128, n_head == n_kv * 3):
// 24-token LDS tiles (24*32 = 768 = 8*96 exact -> 0 wasted threads), 1-op ds_bpermute_b32 Lloyd-Max LUT,
// vectorized uint2 LDS stores, hoisted swa_mask & tile_has_rel, and log2-scaled exp2f inner loop.
// Grid: (n_kv, n_split, B), Block: 96 (3 waves x 32 lanes).
template <int FMT>
__global__ void __launch_bounds__(96, 4) k_attn_decode_gqa3_split_p1(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sinks,
    const float* __restrict__ rel_proj_t,
    const tki_attn_slot_desc_t* __restrict__ slots_dev,
    float* __restrict__ split_scratch,
    int B, int n_head, int n_kv,
    int d_rel, int rel_extent, int swa_win,
    int is_swa, int chunk_shift, int n_split) {
    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int b = blockIdx.z;
    if (kvh >= n_kv || sp >= n_split || b >= B) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;  // 0..2 -> Q head within GQA group
    const int lane = tid & 31;
    const int h = kvh * 3 + wave;
    const int d0 = lane * 4;
    const tki_attn_slot_desc_t sl = slots_dev[b];

    const int pos = sl.pos;
    const int k_start = is_swa ? max(0, pos - swa_win + 1) : 0;
    const int total_k = pos - k_start + 1;
    const int chunk = (total_k + n_split - 1) / n_split;
    const int kp0_sp = k_start + sp * chunk;
    const int kp1_sp = min(pos + 1, kp0_sp + chunk);

    const int stride = 130; // head_dim (128) + 2
    float* dst = split_scratch + ((static_cast<size_t>(b) * n_head + h) * n_split + sp) * stride;

    if (kp0_sp >= kp1_sp && sp > 0) {
        if (lane == 0) {
            dst[0] = -1e30f;
            dst[1] = 0.0f;
        }
        return;
    }

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    constexpr float kAttnScaleLog2 = 0.08838834764831845f * kLog2E;

    float4 qv = *reinterpret_cast<const float4*>(
        q + (static_cast<size_t>(b) * n_head + h) * 128u + d0);
    if constexpr (FMT == TKI_KV_RHT_K4V4 || FMT == TKI_KV_RHT_K4V2 || FMT == TKI_KV_RHT_K2V2) {
        talus::kv::rht128_fwd(qv.x, qv.y, qv.z, qv.w, lane, talus::kv::kRhtSeedQK);
    }
    const __half2 qha = __floats2half2_rn(qv.x * kAttnScaleLog2, qv.y * kAttnScaleLog2);
    const __half2 qhb = __floats2half2_rn(qv.z * kAttnScaleLog2, qv.w * kAttnScaleLog2);
    const float r_lane = (lane < d_rel)
        ? (r[(static_cast<size_t>(b) * n_head + h) * d_rel + lane] * kLog2E)
        : 0.0f;

    float h_max = (sp == 0) ? (sinks[static_cast<size_t>(b) * n_head + h] * kLog2E) : -1e30f;
    float h_sum = (sp == 0) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const float lm4_lut = (FMT == TKI_KV_RHT_K4V4 || FMT == TKI_KV_RHT_K4V2)
        ? talus::kv::lm4_lut16_lane(lane) : 0.0f;
    const int swa_mask = (is_swa && sl.kv_cap > 0 && (sl.kv_cap & (sl.kv_cap - 1)) == 0)
        ? (sl.kv_cap - 1) : 0;

    constexpr int kTile = 24;
    __shared__ __half s_k[kTile][128]; // 6 KB
    __shared__ __half s_v[kTile][128]; // 6 KB

    for (int kp_tile = kp0_sp; kp_tile < kp1_sp; kp_tile += kTile) {
        const int n_tile = min(kTile, kp1_sp - kp_tile);
        // 96 threads cooperatively load 24*32 = 768 vec4s in 8 exact full-wave passes!
        for (int idx = tid; idx < n_tile * 32; idx += 96) {
            const int j = idx >> 5;
            const int l = idx & 31;
            const size_t row = phys_row_fast(kp_tile + j, sl.kv_cap, is_swa, swa_mask, sl.page_table, chunk_shift);
            talus::kv::load_kv4_lds128_t<FMT>(sl.k_buf, sl.v_buf, sl.k_scale, sl.v_scale,
                                              row, kvh, n_kv, l, lm4_lut,
                                              &s_k[j][l * 4], &s_v[j][l * 4]);
        }
        __syncthreads();

        // Hoist rel_extent check per tile: skips rel_proj_t loads & wave16_sum on >85% of 32K global tiles!
        const bool tile_has_rel = (pos - (kp_tile + n_tile - 1)) < rel_extent;
        if (tile_has_rel) {
            for (int j = 0; j < n_tile; ++j) {
                const uint2 kh2 = *reinterpret_cast<const uint2*>(&s_k[j][d0]);
                const uint2 vh2 = *reinterpret_cast<const uint2*>(&s_v[j][d0]);
                const __half2 ka = *reinterpret_cast<const __half2*>(&kh2.x);
                const __half2 kb = *reinterpret_cast<const __half2*>(&kh2.y);
                const __half2 va = *reinterpret_cast<const __half2*>(&vh2.x);
                const __half2 vb = *reinterpret_cast<const __half2*>(&vh2.y);
                const float v0 = __low2float(va), v1 = __high2float(va);
                const float v2 = __low2float(vb), v3 = __high2float(vb);

                float dot = wave32_sum(attn_dot2_f16(qha, ka, attn_dot2_f16(qhb, kb, 0.0f)));

                const int dist = pos - (kp_tile + j);
                float rbias = 0.0f;
                if (dist < rel_extent) {
                    const float rp = (lane < d_rel) ? rel_proj_t[static_cast<size_t>(dist) * d_rel + lane] : 0.0f;
                    rbias = __shfl(wave16_sum(r_lane * rp), 0, 32);
                }

                const float sc = dot + rbias;
                if (sc > h_max) {
                    const float exp_old = (h_sum > 0.0f) ? exp2f(h_max - sc) : 0.0f;
                    h_sum = h_sum * exp_old + 1.0f;
                    o0 = fmaf(o0, exp_old, v0);
                    o1 = fmaf(o1, exp_old, v1);
                    o2 = fmaf(o2, exp_old, v2);
                    o3 = fmaf(o3, exp_old, v3);
                    h_max = sc;
                } else {
                    const float w = exp2f(sc - h_max);
                    h_sum += w;
                    o0 = fmaf(w, v0, o0);
                    o1 = fmaf(w, v1, o1);
                    o2 = fmaf(w, v2, o2);
                    o3 = fmaf(w, v3, o3);
                }
            }
        } else {
            int j = 0;
            for (; j + 3 < n_tile; j += 4) {
                const uint2 k0h = *reinterpret_cast<const uint2*>(&s_k[j + 0][d0]);
                const uint2 k1h = *reinterpret_cast<const uint2*>(&s_k[j + 1][d0]);
                const uint2 k2h = *reinterpret_cast<const uint2*>(&s_k[j + 2][d0]);
                const uint2 k3h = *reinterpret_cast<const uint2*>(&s_k[j + 3][d0]);

                float s0 = attn_dot2_f16(qha, *reinterpret_cast<const __half2*>(&k0h.x),
                           attn_dot2_f16(qhb, *reinterpret_cast<const __half2*>(&k0h.y), 0.0f));
                float s1 = attn_dot2_f16(qha, *reinterpret_cast<const __half2*>(&k1h.x),
                           attn_dot2_f16(qhb, *reinterpret_cast<const __half2*>(&k1h.y), 0.0f));
                float s2 = attn_dot2_f16(qha, *reinterpret_cast<const __half2*>(&k2h.x),
                           attn_dot2_f16(qhb, *reinterpret_cast<const __half2*>(&k2h.y), 0.0f));
                float s3 = attn_dot2_f16(qha, *reinterpret_cast<const __half2*>(&k3h.x),
                           attn_dot2_f16(qhb, *reinterpret_cast<const __half2*>(&k3h.y), 0.0f));

                // 4-way pipelined wave32 reduction (hides 4x ds_bpermute / ds_swizzle latency!)
                s0 += __shfl_xor(s0, 16, 32); s1 += __shfl_xor(s1, 16, 32);
                s2 += __shfl_xor(s2, 16, 32); s3 += __shfl_xor(s3, 16, 32);
                s0 += __shfl_xor(s0,  8, 32); s1 += __shfl_xor(s1,  8, 32);
                s2 += __shfl_xor(s2,  8, 32); s3 += __shfl_xor(s3,  8, 32);
                s0 += __shfl_xor(s0,  4, 32); s1 += __shfl_xor(s1,  4, 32);
                s2 += __shfl_xor(s2,  4, 32); s3 += __shfl_xor(s3,  4, 32);
                s0 += __shfl_xor(s0,  2, 32); s1 += __shfl_xor(s1,  2, 32);
                s2 += __shfl_xor(s2,  2, 32); s3 += __shfl_xor(s3,  2, 32);
                s0 += __shfl_xor(s0,  1, 32); s1 += __shfl_xor(s1,  1, 32);
                s2 += __shfl_xor(s2,  1, 32); s3 += __shfl_xor(s3,  1, 32);

                const uint2 v0h = *reinterpret_cast<const uint2*>(&s_v[j + 0][d0]);
                const uint2 v1h = *reinterpret_cast<const uint2*>(&s_v[j + 1][d0]);
                const uint2 v2h = *reinterpret_cast<const uint2*>(&s_v[j + 2][d0]);
                const uint2 v3h = *reinterpret_cast<const uint2*>(&s_v[j + 3][d0]);

                const float m4 = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                const float new_max = fmaxf(h_max, m4);
                const float eo = (h_sum > 0.0f) ? exp2f(h_max - new_max) : 0.0f;
                const float w0 = exp2f(s0 - new_max);
                const float w1 = exp2f(s1 - new_max);
                const float w2 = exp2f(s2 - new_max);
                const float w3 = exp2f(s3 - new_max);
                h_max = new_max;
                h_sum = h_sum * eo + (w0 + w1 + w2 + w3);

                const __half2 v0a = *reinterpret_cast<const __half2*>(&v0h.x), v0b = *reinterpret_cast<const __half2*>(&v0h.y);
                const __half2 v1a = *reinterpret_cast<const __half2*>(&v1h.x), v1b = *reinterpret_cast<const __half2*>(&v1h.y);
                const __half2 v2a = *reinterpret_cast<const __half2*>(&v2h.x), v2b = *reinterpret_cast<const __half2*>(&v2h.y);
                const __half2 v3a = *reinterpret_cast<const __half2*>(&v3h.x), v3b = *reinterpret_cast<const __half2*>(&v3h.y);

                o0 = fmaf(w3, __low2float(v3a),  fmaf(w2, __low2float(v2a),  fmaf(w1, __low2float(v1a),  fmaf(w0, __low2float(v0a),  o0 * eo))));
                o1 = fmaf(w3, __high2float(v3a), fmaf(w2, __high2float(v2a), fmaf(w1, __high2float(v1a), fmaf(w0, __high2float(v0a), o1 * eo))));
                o2 = fmaf(w3, __low2float(v3b),  fmaf(w2, __low2float(v2b),  fmaf(w1, __low2float(v1b),  fmaf(w0, __low2float(v0b),  o2 * eo))));
                o3 = fmaf(w3, __high2float(v3b), fmaf(w2, __high2float(v2b), fmaf(w1, __high2float(v1b), fmaf(w0, __high2float(v0b), o3 * eo))));
            }
            for (; j < n_tile; ++j) {
                const uint2 kh2 = *reinterpret_cast<const uint2*>(&s_k[j][d0]);
                const uint2 vh2 = *reinterpret_cast<const uint2*>(&s_v[j][d0]);
                const __half2 ka = *reinterpret_cast<const __half2*>(&kh2.x);
                const __half2 kb = *reinterpret_cast<const __half2*>(&kh2.y);
                const __half2 va = *reinterpret_cast<const __half2*>(&vh2.x);
                const __half2 vb = *reinterpret_cast<const __half2*>(&vh2.y);
                const float v0 = __low2float(va), v1 = __high2float(va);
                const float v2 = __low2float(vb), v3 = __high2float(vb);

                const float sc = wave32_sum(attn_dot2_f16(qha, ka, attn_dot2_f16(qhb, kb, 0.0f)));
                if (sc > h_max) {
                    const float exp_old = (h_sum > 0.0f) ? exp2f(h_max - sc) : 0.0f;
                    h_sum = h_sum * exp_old + 1.0f;
                    o0 = fmaf(o0, exp_old, v0);
                    o1 = fmaf(o1, exp_old, v1);
                    o2 = fmaf(o2, exp_old, v2);
                    o3 = fmaf(o3, exp_old, v3);
                    h_max = sc;
                } else {
                    const float w = exp2f(sc - h_max);
                    h_sum += w;
                    o0 = fmaf(w, v0, o0);
                    o1 = fmaf(w, v1, o1);
                    o2 = fmaf(w, v2, o2);
                    o3 = fmaf(w, v3, o3);
                }
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        dst[0] = (h_sum > 0.0f) ? (h_max * kLn2) : -1e30f;
        dst[1] = h_sum;
    }
    dst[2 + d0 + 0] = o0;
    dst[2 + d0 + 1] = o1;
    dst[2 + d0 + 2] = o2;
    dst[2 + d0 + 3] = o3;
}

// GQA-3 Shared Split-KV Speculative Verify Pass 1 (templated on FMT, T = 1..15, head_dim == 128, n_head == n_kv * 3):
// Up to 8 query tokens x 3 GQA heads = 24 queries share ONE 12 KB LDS load of K/V[24][128]!
// 24*32 = 768 = 2*384 exact full-wave passes, hoisted rel_extent & interior-tile fast path!
// When IS_TREE=true, prefix keys [0..pos_base-1] use the exact same fast paths at full speed and
// tree keys [pos_base..pos_base+T-1] apply `tree_anc_mask[t]` + exact `tree_depth[j]` RelPos distance.
// Grid: (n_kv, n_split, (T + 7) / 8), Block: 384 (12 waves = 4 base tokens x 3 GQA heads).
template <int FMT, bool IS_TREE = false>
__global__ void __launch_bounds__(384, 2) k_attn_verify_gqa3_split_p1(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sinks,
    const float* __restrict__ rel_proj_t,
    const void* __restrict__ k_buf,
    const void* __restrict__ v_buf,
    const void* __restrict__ k_scale,
    const void* __restrict__ v_scale,
    const int32_t* __restrict__ page_table,
    float* __restrict__ split_scratch,
    const int32_t* __restrict__ pos_dev,
    const int32_t* __restrict__ kv_pos0_dev,
    const uint32_t* __restrict__ tree_anc_mask,
    const int32_t* __restrict__ tree_depth,
    int pos0, int T, int n_head, int n_kv,
    int d_rel, int rel_extent, int swa_win, int kv_cap,
    int is_swa, int chunk_shift, int n_split) {
    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int t0 = blockIdx.z * 8;
    if (kvh >= n_kv || sp >= n_split || t0 >= T) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;           // 0..11
    const int lane = tid & 31;
    const int q_loc = wave / 3;          // 0..3
    const int h_loc = wave - q_loc * 3;  // 0..2
    const int h = kvh * 3 + h_loc;
    const int d0 = lane * 4;

    const int ta = t0 + q_loc;
    const int tb = t0 + q_loc + 4;
    const bool va = (ta < T);
    const bool vb = (tb < T);

    const int t_last = min(t0 + 7, T - 1);
    const int pos_base = IS_TREE ? kv_pos0_dev[0] : 0;
    const int pos_first = IS_TREE ? pos_base : (pos_dev ? pos_dev[t0] : (pos0 + t0));
    const int kv_last   = IS_TREE ? (pos_base + t_last) : (pos_dev ? pos_dev[t_last] : (pos0 + t_last));

    const int k_start_tile = is_swa ? max(0, pos_first - swa_win + 1) : 0;
    const int total_k = kv_last - k_start_tile + 1;
    const int chunk = (total_k + n_split - 1) / n_split;
    const int kp0_sp = k_start_tile + sp * chunk;
    const int kp1_sp = min(kv_last + 1, kp0_sp + chunk);

    const int stride = 130;
    if (kp0_sp >= kp1_sp && sp > 0) {
        if (lane == 0) {
            if (va) {
                float* da = split_scratch + ((static_cast<size_t>(ta) * n_head + h) * n_split + sp) * stride;
                da[0] = -1e30f; da[1] = 0.0f;
            }
            if (vb) {
                float* db = split_scratch + ((static_cast<size_t>(tb) * n_head + h) * n_split + sp) * stride;
                db[0] = -1e30f; db[1] = 0.0f;
            }
        }
        return;
    }

    const int pos_a = va ? (pos_dev ? pos_dev[ta] : (pos0 + ta)) : 0;
    const int pos_b = vb ? (pos_dev ? pos_dev[tb] : (pos0 + tb)) : 0;
    const int ks_a = is_swa ? max(0, pos_a - swa_win + 1) : 0;
    const int ks_b = is_swa ? max(0, pos_b - swa_win + 1) : 0;
    const uint32_t mask_a = (IS_TREE && va) ? tree_anc_mask[ta] : 0u;
    const uint32_t mask_b = (IS_TREE && vb) ? tree_anc_mask[tb] : 0u;

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    constexpr float kAttnScaleLog2 = 0.08838834764831845f * kLog2E;
    constexpr bool kUseRht = (FMT == TKI_KV_RHT_K4V4 || FMT == TKI_KV_RHT_K4V2 || FMT == TKI_KV_RHT_K2V2);

    __half2 qha0 = __float2half2_rn(0.0f), qha1 = __float2half2_rn(0.0f);
    __half2 qhb0 = __float2half2_rn(0.0f), qhb1 = __float2half2_rn(0.0f);
    float ra_lane = 0.0f, rb_lane = 0.0f;
    float ma = -1e30f, sa = 0.0f;
    float mb = -1e30f, sb = 0.0f;
    if (va) {
        float4 qva = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(ta) * n_head + h) * 128u + d0);
        if constexpr (kUseRht) talus::kv::rht128_fwd(qva.x, qva.y, qva.z, qva.w, lane, talus::kv::kRhtSeedQK);
        qha0 = __floats2half2_rn(qva.x * kAttnScaleLog2, qva.y * kAttnScaleLog2);
        qha1 = __floats2half2_rn(qva.z * kAttnScaleLog2, qva.w * kAttnScaleLog2);
        if (lane < d_rel) ra_lane = r[(static_cast<size_t>(ta) * n_head + h) * d_rel + lane] * kLog2E;
        if (sp == 0) { ma = sinks[static_cast<size_t>(ta) * n_head + h] * kLog2E; sa = 1.0f; }
    }
    if (vb) {
        float4 qvb = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(tb) * n_head + h) * 128u + d0);
        if constexpr (kUseRht) talus::kv::rht128_fwd(qvb.x, qvb.y, qvb.z, qvb.w, lane, talus::kv::kRhtSeedQK);
        qhb0 = __floats2half2_rn(qvb.x * kAttnScaleLog2, qvb.y * kAttnScaleLog2);
        qhb1 = __floats2half2_rn(qvb.z * kAttnScaleLog2, qvb.w * kAttnScaleLog2);
        if (lane < d_rel) rb_lane = r[(static_cast<size_t>(tb) * n_head + h) * d_rel + lane] * kLog2E;
        if (sp == 0) { mb = sinks[static_cast<size_t>(tb) * n_head + h] * kLog2E; sb = 1.0f; }
    }
    float oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
    float ob0 = 0.0f, ob1 = 0.0f, ob2 = 0.0f, ob3 = 0.0f;

    const float lm4_lut = (FMT == TKI_KV_RHT_K4V4 || FMT == TKI_KV_RHT_K4V2)
        ? talus::kv::lm4_lut16_lane(lane) : 0.0f;
    const int swa_mask = (is_swa && kv_cap > 0 && (kv_cap & (kv_cap - 1)) == 0)
        ? (kv_cap - 1) : 0;

    constexpr int kTile = 24;
    __shared__ __half s_k[kTile][128]; // 6 KB
    __shared__ __half s_v[kTile][128]; // 6 KB

    for (int kp_tile = kp0_sp; kp_tile < kp1_sp; kp_tile += kTile) {
        const int n_tile = min(kTile, kp1_sp - kp_tile);
        // 384 threads cooperatively load 24*32 = 768 vec4s in 2 exact full-wave passes!
        for (int idx = tid; idx < n_tile * 32; idx += 384) {
            const int j = idx >> 5;
            const int l = idx & 31;
            const size_t row = phys_row_fast(kp_tile + j, kv_cap, is_swa, swa_mask, page_table, chunk_shift);
            talus::kv::load_kv4_lds128_t<FMT>(k_buf, v_buf, k_scale, v_scale,
                                              row, kvh, n_kv, l, lm4_lut,
                                              &s_k[j][l * 4], &s_v[j][l * 4]);
        }
        __syncthreads();

        if (va || vb) {
            const int kp_end = kp_tile + n_tile - 1;
            const bool tile_has_tree = IS_TREE && (kp_end >= pos_base);
            const bool tile_has_rel =
                (va && (pos_a - kp_end) < rel_extent) ||
                (vb && (pos_b - kp_end) < rel_extent);
            const bool fast_both = va && vb && !tile_has_rel && !tile_has_tree &&
                kp_tile >= ks_a && kp_end <= pos_a &&
                kp_tile >= ks_b && kp_end <= pos_b;
            const bool fast_a_only = va && !vb && !tile_has_rel && !tile_has_tree &&
                kp_tile >= ks_a && kp_end <= pos_a;
            if (fast_both) {
                int j = 0;
                for (; j + 1 < n_tile; j += 2) {
                    const uint2 k0h = *reinterpret_cast<const uint2*>(&s_k[j + 0][d0]);
                    const uint2 k1h = *reinterpret_cast<const uint2*>(&s_k[j + 1][d0]);
                    const __half2 k0a = *reinterpret_cast<const __half2*>(&k0h.x);
                    const __half2 k0b = *reinterpret_cast<const __half2*>(&k0h.y);
                    const __half2 k1a = *reinterpret_cast<const __half2*>(&k1h.x);
                    const __half2 k1b = *reinterpret_cast<const __half2*>(&k1h.y);

                    float sa0 = attn_dot2_f16(qha0, k0a, attn_dot2_f16(qha1, k0b, 0.0f));
                    float sa1 = attn_dot2_f16(qha0, k1a, attn_dot2_f16(qha1, k1b, 0.0f));
                    float sb0 = attn_dot2_f16(qhb0, k0a, attn_dot2_f16(qhb1, k0b, 0.0f));
                    float sb1 = attn_dot2_f16(qhb0, k1a, attn_dot2_f16(qhb1, k1b, 0.0f));

                    // 4-way pipelined wave32 reduction across (ta, tb) x (j, j+1)!
                    sa0 += __shfl_xor(sa0, 16, 32); sa1 += __shfl_xor(sa1, 16, 32);
                    sb0 += __shfl_xor(sb0, 16, 32); sb1 += __shfl_xor(sb1, 16, 32);
                    sa0 += __shfl_xor(sa0,  8, 32); sa1 += __shfl_xor(sa1,  8, 32);
                    sb0 += __shfl_xor(sb0,  8, 32); sb1 += __shfl_xor(sb1,  8, 32);
                    sa0 += __shfl_xor(sa0,  4, 32); sa1 += __shfl_xor(sa1,  4, 32);
                    sb0 += __shfl_xor(sb0,  4, 32); sb1 += __shfl_xor(sb1,  4, 32);
                    sa0 += __shfl_xor(sa0,  2, 32); sa1 += __shfl_xor(sa1,  2, 32);
                    sb0 += __shfl_xor(sb0,  2, 32); sb1 += __shfl_xor(sb1,  2, 32);
                    sa0 += __shfl_xor(sa0,  1, 32); sa1 += __shfl_xor(sa1,  1, 32);
                    sb0 += __shfl_xor(sb0,  1, 32); sb1 += __shfl_xor(sb1,  1, 32);

                    const uint2 v0h = *reinterpret_cast<const uint2*>(&s_v[j + 0][d0]);
                    const uint2 v1h = *reinterpret_cast<const uint2*>(&s_v[j + 1][d0]);
                    const __half2 v0a = *reinterpret_cast<const __half2*>(&v0h.x), v0b = *reinterpret_cast<const __half2*>(&v0h.y);
                    const __half2 v1a = *reinterpret_cast<const __half2*>(&v1h.x), v1b = *reinterpret_cast<const __half2*>(&v1h.y);
                    const float v00 = __low2float(v0a), v01 = __high2float(v0a), v02 = __low2float(v0b), v03 = __high2float(v0b);
                    const float v10 = __low2float(v1a), v11 = __high2float(v1a), v12 = __low2float(v1b), v13 = __high2float(v1b);

                    const float nma = fmaxf(ma, fmaxf(sa0, sa1));
                    const float eoa = (sa > 0.0f) ? exp2f(ma - nma) : 0.0f;
                    const float wa0 = exp2f(sa0 - nma), wa1 = exp2f(sa1 - nma);
                    ma = nma;
                    sa = sa * eoa + (wa0 + wa1);
                    oa0 = fmaf(wa1, v10, fmaf(wa0, v00, oa0 * eoa));
                    oa1 = fmaf(wa1, v11, fmaf(wa0, v01, oa1 * eoa));
                    oa2 = fmaf(wa1, v12, fmaf(wa0, v02, oa2 * eoa));
                    oa3 = fmaf(wa1, v13, fmaf(wa0, v03, oa3 * eoa));

                    const float nmb = fmaxf(mb, fmaxf(sb0, sb1));
                    const float eob = (sb > 0.0f) ? exp2f(mb - nmb) : 0.0f;
                    const float wb0 = exp2f(sb0 - nmb), wb1 = exp2f(sb1 - nmb);
                    mb = nmb;
                    sb = sb * eob + (wb0 + wb1);
                    ob0 = fmaf(wb1, v10, fmaf(wb0, v00, ob0 * eob));
                    ob1 = fmaf(wb1, v11, fmaf(wb0, v01, ob1 * eob));
                    ob2 = fmaf(wb1, v12, fmaf(wb0, v02, ob2 * eob));
                    ob3 = fmaf(wb1, v13, fmaf(wb0, v03, ob3 * eob));
                }
                for (; j < n_tile; ++j) {
                    const uint2 kh2 = *reinterpret_cast<const uint2*>(&s_k[j][d0]);
                    const uint2 vh2 = *reinterpret_cast<const uint2*>(&s_v[j][d0]);
                    const __half2 ka = *reinterpret_cast<const __half2*>(&kh2.x);
                    const __half2 kb = *reinterpret_cast<const __half2*>(&kh2.y);
                    const __half2 va_h = *reinterpret_cast<const __half2*>(&vh2.x);
                    const __half2 vb_h = *reinterpret_cast<const __half2*>(&vh2.y);
                    const float v0 = __low2float(va_h), v1 = __high2float(va_h);
                    const float v2 = __low2float(vb_h), v3 = __high2float(vb_h);

                    const float sca = wave32_sum(attn_dot2_f16(qha0, ka, attn_dot2_f16(qha1, kb, 0.0f)));
                    if (sca > ma) {
                        const float eo = (sa > 0.0f) ? exp2f(ma - sca) : 0.0f;
                        sa = sa * eo + 1.0f;
                        oa0 = fmaf(oa0, eo, v0); oa1 = fmaf(oa1, eo, v1);
                        oa2 = fmaf(oa2, eo, v2); oa3 = fmaf(oa3, eo, v3);
                        ma = sca;
                    } else {
                        const float w = exp2f(sca - ma);
                        sa += w;
                        oa0 = fmaf(w, v0, oa0); oa1 = fmaf(w, v1, oa1);
                        oa2 = fmaf(w, v2, oa2); oa3 = fmaf(w, v3, oa3);
                    }

                    const float scb = wave32_sum(attn_dot2_f16(qhb0, ka, attn_dot2_f16(qhb1, kb, 0.0f)));
                    if (scb > mb) {
                        const float eo = (sb > 0.0f) ? exp2f(mb - scb) : 0.0f;
                        sb = sb * eo + 1.0f;
                        ob0 = fmaf(ob0, eo, v0); ob1 = fmaf(ob1, eo, v1);
                        ob2 = fmaf(ob2, eo, v2); ob3 = fmaf(ob3, eo, v3);
                        mb = scb;
                    } else {
                        const float w = exp2f(scb - mb);
                        sb += w;
                        ob0 = fmaf(w, v0, ob0); ob1 = fmaf(w, v1, ob1);
                        ob2 = fmaf(w, v2, ob2); ob3 = fmaf(w, v3, ob3);
                    }
                }
            } else if (fast_a_only) {
                // 4-way pipelined wave32 reduction for T=2..7 waves with vb==false!
                int j = 0;
                for (; j + 3 < n_tile; j += 4) {
                    const uint2 k0h = *reinterpret_cast<const uint2*>(&s_k[j + 0][d0]);
                    const uint2 k1h = *reinterpret_cast<const uint2*>(&s_k[j + 1][d0]);
                    const uint2 k2h = *reinterpret_cast<const uint2*>(&s_k[j + 2][d0]);
                    const uint2 k3h = *reinterpret_cast<const uint2*>(&s_k[j + 3][d0]);

                    float d_0 = attn_dot2_f16(qha0, *reinterpret_cast<const __half2*>(&k0h.x),
                                              attn_dot2_f16(qha1, *reinterpret_cast<const __half2*>(&k0h.y), 0.0f));
                    float d_1 = attn_dot2_f16(qha0, *reinterpret_cast<const __half2*>(&k1h.x),
                                              attn_dot2_f16(qha1, *reinterpret_cast<const __half2*>(&k1h.y), 0.0f));
                    float d_2 = attn_dot2_f16(qha0, *reinterpret_cast<const __half2*>(&k2h.x),
                                              attn_dot2_f16(qha1, *reinterpret_cast<const __half2*>(&k2h.y), 0.0f));
                    float d_3 = attn_dot2_f16(qha0, *reinterpret_cast<const __half2*>(&k3h.x),
                                              attn_dot2_f16(qha1, *reinterpret_cast<const __half2*>(&k3h.y), 0.0f));

                    d_0 += __shfl_xor(d_0, 16, 32); d_1 += __shfl_xor(d_1, 16, 32);
                    d_2 += __shfl_xor(d_2, 16, 32); d_3 += __shfl_xor(d_3, 16, 32);
                    d_0 += __shfl_xor(d_0,  8, 32); d_1 += __shfl_xor(d_1,  8, 32);
                    d_2 += __shfl_xor(d_2,  8, 32); d_3 += __shfl_xor(d_3,  8, 32);
                    d_0 += __shfl_xor(d_0,  4, 32); d_1 += __shfl_xor(d_1,  4, 32);
                    d_2 += __shfl_xor(d_2,  4, 32); d_3 += __shfl_xor(d_3,  4, 32);
                    d_0 += __shfl_xor(d_0,  2, 32); d_1 += __shfl_xor(d_1,  2, 32);
                    d_2 += __shfl_xor(d_2,  2, 32); d_3 += __shfl_xor(d_3,  2, 32);
                    d_0 += __shfl_xor(d_0,  1, 32); d_1 += __shfl_xor(d_1,  1, 32);
                    d_2 += __shfl_xor(d_2,  1, 32); d_3 += __shfl_xor(d_3,  1, 32);

                    const uint2 v0h = *reinterpret_cast<const uint2*>(&s_v[j + 0][d0]);
                    const uint2 v1h = *reinterpret_cast<const uint2*>(&s_v[j + 1][d0]);
                    const uint2 v2h = *reinterpret_cast<const uint2*>(&s_v[j + 2][d0]);
                    const uint2 v3h = *reinterpret_cast<const uint2*>(&s_v[j + 3][d0]);

                    const float nm = fmaxf(ma, fmaxf(fmaxf(d_0, d_1), fmaxf(d_2, d_3)));
                    const float eo = (sa > 0.0f) ? exp2f(ma - nm) : 0.0f;
                    const float w0 = exp2f(d_0 - nm), w1 = exp2f(d_1 - nm);
                    const float w2 = exp2f(d_2 - nm), w3 = exp2f(d_3 - nm);
                    ma = nm;
                    sa = sa * eo + (w0 + w1 + w2 + w3);

                    const __half2 v0a = *reinterpret_cast<const __half2*>(&v0h.x), v0b = *reinterpret_cast<const __half2*>(&v0h.y);
                    const __half2 v1a = *reinterpret_cast<const __half2*>(&v1h.x), v1b = *reinterpret_cast<const __half2*>(&v1h.y);
                    const __half2 v2a = *reinterpret_cast<const __half2*>(&v2h.x), v2b = *reinterpret_cast<const __half2*>(&v2h.y);
                    const __half2 v3a = *reinterpret_cast<const __half2*>(&v3h.x), v3b = *reinterpret_cast<const __half2*>(&v3h.y);
                    oa0 = fmaf(w3, __low2float(v3a),  fmaf(w2, __low2float(v2a),  fmaf(w1, __low2float(v1a),  fmaf(w0, __low2float(v0a),  oa0 * eo))));
                    oa1 = fmaf(w3, __high2float(v3a), fmaf(w2, __high2float(v2a), fmaf(w1, __high2float(v1a), fmaf(w0, __high2float(v0a), oa1 * eo))));
                    oa2 = fmaf(w3, __low2float(v3b),  fmaf(w2, __low2float(v2b),  fmaf(w1, __low2float(v1b),  fmaf(w0, __low2float(v0b),  oa2 * eo))));
                    oa3 = fmaf(w3, __high2float(v3b), fmaf(w2, __high2float(v2b), fmaf(w1, __high2float(v1b), fmaf(w0, __high2float(v0b), oa3 * eo))));
                }
                for (; j < n_tile; ++j) {
                    const uint2 kh2 = *reinterpret_cast<const uint2*>(&s_k[j][d0]);
                    const uint2 vh2 = *reinterpret_cast<const uint2*>(&s_v[j][d0]);
                    const __half2 ka = *reinterpret_cast<const __half2*>(&kh2.x);
                    const __half2 kb = *reinterpret_cast<const __half2*>(&kh2.y);
                    const __half2 va_h = *reinterpret_cast<const __half2*>(&vh2.x);
                    const __half2 vb_h = *reinterpret_cast<const __half2*>(&vh2.y);
                    const float sca = wave32_sum(attn_dot2_f16(qha0, ka, attn_dot2_f16(qha1, kb, 0.0f)));
                    if (sca > ma) {
                        const float eo = (sa > 0.0f) ? exp2f(ma - sca) : 0.0f;
                        sa = sa * eo + 1.0f;
                        oa0 = fmaf(oa0, eo, __low2float(va_h));  oa1 = fmaf(oa1, eo, __high2float(va_h));
                        oa2 = fmaf(oa2, eo, __low2float(vb_h));  oa3 = fmaf(oa3, eo, __high2float(vb_h));
                        ma = sca;
                    } else {
                        const float w = exp2f(sca - ma);
                        sa += w;
                        oa0 = fmaf(w, __low2float(va_h), oa0);  oa1 = fmaf(w, __high2float(va_h), oa1);
                        oa2 = fmaf(w, __low2float(vb_h), oa2);  oa3 = fmaf(w, __high2float(vb_h), oa3);
                    }
                }
            } else {
                for (int j = 0; j < n_tile; ++j) {
                    const int kp = kp_tile + j;
                    const uint2 kh2 = *reinterpret_cast<const uint2*>(&s_k[j][d0]);
                    const uint2 vh2 = *reinterpret_cast<const uint2*>(&s_v[j][d0]);
                    const __half2 ka = *reinterpret_cast<const __half2*>(&kh2.x);
                    const __half2 kb = *reinterpret_cast<const __half2*>(&kh2.y);
                    const __half2 va_h = *reinterpret_cast<const __half2*>(&vh2.x);
                    const __half2 vb_h = *reinterpret_cast<const __half2*>(&vh2.y);
                    const float v0 = __low2float(va_h), v1 = __high2float(va_h);
                    const float v2 = __low2float(vb_h), v3 = __high2float(vb_h);

                    const bool is_tree_k = IS_TREE && (kp >= pos_base);
                    const int node_j = is_tree_k ? (kp - pos_base) : 0;
                    const int k_pos = is_tree_k ? (pos_base + tree_depth[node_j]) : kp;
                    const bool ok_a = va && (is_tree_k ? ((mask_a & (1u << node_j)) != 0u)
                                                       : (kp >= ks_a && kp <= pos_a));
                    const bool ok_b = vb && (is_tree_k ? ((mask_b & (1u << node_j)) != 0u)
                                                       : (kp >= ks_b && kp <= pos_b));

                    if (ok_a) {
                        float dot = wave32_sum(attn_dot2_f16(qha0, ka, attn_dot2_f16(qha1, kb, 0.0f)));
                        float rbias = 0.0f;
                        if (tile_has_rel || is_tree_k) {
                            const int dist = pos_a - k_pos;
                            if (dist < rel_extent) {
                                const float rp = (lane < d_rel) ? rel_proj_t[static_cast<size_t>(dist) * d_rel + lane] : 0.0f;
                                rbias = __shfl(wave16_sum(ra_lane * rp), 0, 32);
                            }
                        }
                        const float sc = dot + rbias;
                        if (sc > ma) {
                            const float eo = (sa > 0.0f) ? exp2f(ma - sc) : 0.0f;
                            sa = sa * eo + 1.0f;
                            oa0 = fmaf(oa0, eo, v0); oa1 = fmaf(oa1, eo, v1);
                            oa2 = fmaf(oa2, eo, v2); oa3 = fmaf(oa3, eo, v3);
                            ma = sc;
                        } else {
                            const float w = exp2f(sc - ma);
                            sa += w;
                            oa0 = fmaf(w, v0, oa0); oa1 = fmaf(w, v1, oa1);
                            oa2 = fmaf(w, v2, oa2); oa3 = fmaf(w, v3, oa3);
                        }
                    }
                    if (ok_b) {
                        float dot = wave32_sum(attn_dot2_f16(qhb0, ka, attn_dot2_f16(qhb1, kb, 0.0f)));
                        float rbias = 0.0f;
                        if (tile_has_rel || is_tree_k) {
                            const int dist = pos_b - k_pos;
                            if (dist < rel_extent) {
                                const float rp = (lane < d_rel) ? rel_proj_t[static_cast<size_t>(dist) * d_rel + lane] : 0.0f;
                                rbias = __shfl(wave16_sum(rb_lane * rp), 0, 32);
                            }
                        }
                        const float sc = dot + rbias;
                        if (sc > mb) {
                            const float eo = (sb > 0.0f) ? exp2f(mb - sc) : 0.0f;
                            sb = sb * eo + 1.0f;
                            ob0 = fmaf(ob0, eo, v0); ob1 = fmaf(ob1, eo, v1);
                            ob2 = fmaf(ob2, eo, v2); ob3 = fmaf(ob3, eo, v3);
                            mb = sc;
                        } else {
                            const float w = exp2f(sc - mb);
                            sb += w;
                            ob0 = fmaf(w, v0, ob0); ob1 = fmaf(w, v1, ob1);
                            ob2 = fmaf(w, v2, ob2); ob3 = fmaf(w, v3, ob3);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (va) {
        float* da = split_scratch + ((static_cast<size_t>(ta) * n_head + h) * n_split + sp) * stride;
        if (lane == 0) { da[0] = (sa > 0.0f) ? (ma * kLn2) : -1e30f; da[1] = sa; }
        da[2 + d0 + 0] = oa0; da[2 + d0 + 1] = oa1; da[2 + d0 + 2] = oa2; da[2 + d0 + 3] = oa3;
    }
    if (vb) {
        float* db = split_scratch + ((static_cast<size_t>(tb) * n_head + h) * n_split + sp) * stride;
        if (lane == 0) { db[0] = (sb > 0.0f) ? (mb * kLn2) : -1e30f; db[1] = sb; }
        db[2 + d0 + 0] = ob0; db[2 + d0 + 1] = ob1; db[2 + d0 + 2] = ob2; db[2 + d0 + 3] = ob3;
    }
}

// Split-KV Pass 2: Grid (n_head, B), Block 32 -> merge n_split partials + optional RHT^-1 + fuse sigmoid(gate_a)
__global__ void __launch_bounds__(32) k_attn_decode_split_p2(
    const float* __restrict__ split_scratch,
    const float* __restrict__ gate_a,
    float* __restrict__ out,
    int B, int n_head, int head_dim, int n_split, int apply_rht_inv) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= n_head || b >= B) return;
    const int lane = threadIdx.x;
    const int d0 = lane * 4;
    const int stride = head_dim + 2;
    const float* base = split_scratch + (static_cast<size_t>(b) * n_head + h) * n_split * stride;

    float g_max = -1e30f;
    for (int sp = 0; sp < n_split; ++sp) {
        const float sm = base[sp * stride + 0];
        const float ss = base[sp * stride + 1];
        if (ss > 0.0f) g_max = fmaxf(g_max, sm);
    }

    float g_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int sp = 0; sp < n_split; ++sp) {
        const float* p = base + sp * stride;
        const float ss = p[1];
        if (ss <= 0.0f) continue;
        const float fac = __expf(p[0] - g_max);
        g_sum += ss * fac;
        o0 = fmaf(p[2 + d0 + 0], fac, o0);
        o1 = fmaf(p[2 + d0 + 1], fac, o1);
        o2 = fmaf(p[2 + d0 + 2], fac, o2);
        o3 = fmaf(p[2 + d0 + 3], fac, o3);
    }

    const float inv = 1.0f / fmaxf(g_sum, 1e-30f);
    o0 *= inv; o1 *= inv; o2 *= inv; o3 *= inv;
    if (apply_rht_inv && head_dim == 128) {
        talus::kv::rht128_inv(o0, o1, o2, o3, lane, talus::kv::kRhtSeedVO);
    }
    const float* gate_h = gate_a + (static_cast<size_t>(b) * n_head + h) * head_dim;
    const float4 gv = *reinterpret_cast<const float4*>(gate_h + d0);
    const float s0 = 1.0f / (1.0f + __expf(-gv.x));
    const float s1 = 1.0f / (1.0f + __expf(-gv.y));
    const float s2 = 1.0f / (1.0f + __expf(-gv.z));
    const float s3 = 1.0f / (1.0f + __expf(-gv.w));
    float* out_h = out + (static_cast<size_t>(b) * n_head + h) * head_dim;
    *reinterpret_cast<float4*>(out_h + d0) = make_float4(o0 * s0, o1 * s1, o2 * s2, o3 * s3);
}

__global__ void __launch_bounds__(32) k_attn_prefill_seq(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sinks,
    const float* __restrict__ gate_a,
    const float* __restrict__ rel_proj_t,
    const void* __restrict__ k_buf,
    const void* __restrict__ v_buf,
    const void* __restrict__ k_scale,
    const void* __restrict__ v_scale,
    const int32_t* __restrict__ page_table,
    float* __restrict__ out,
    const int32_t* __restrict__ pos_dev,
    int pos0, int T, int n_head, int n_kv, int head_dim,
    int d_rel, int rel_extent, int swa_win, int kv_cap,
    int is_swa, int kv_fmt, int chunk_shift) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= n_head || t >= T) return;
    const int lane = threadIdx.x;
    const int kvh = h / (n_head / n_kv);
    const int pos = pos_dev ? pos_dev[t] : (pos0 + t);

    attn_head_wave32(
        q + (static_cast<size_t>(t) * n_head + h) * head_dim,
        r + (static_cast<size_t>(t) * n_head + h) * d_rel,
        sinks[static_cast<size_t>(t) * n_head + h],
        gate_a + (static_cast<size_t>(t) * n_head + h) * head_dim,
        rel_proj_t,
        k_buf, v_buf, k_scale, v_scale, page_table,
        out + (static_cast<size_t>(t) * n_head + h) * head_dim,
        pos, kvh, n_kv, head_dim, d_rel, rel_extent, swa_win, kv_cap,
        is_swa, kv_fmt, chunk_shift, lane);
}

// Tiled LDS RelPos Sink GQA Prefill Attention (4 Q positions x 3 Q heads = 12 waves sharing 1 KV head!)
// Loads BKV=16 KV rows into 8 KB LDS once per tile -> 12x fewer global K/V reads on LPDDR5X!
// Grid: (n_kv, (T + 3) / 4), Block: 384 (12 waves of 32 lanes; requires gqa == 3, head_dim == 128)
__global__ void __launch_bounds__(384) k_attn_prefill_tiled_gqa3_128(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sinks,
    const float* __restrict__ gate_a,
    const float* __restrict__ rel_proj_t,
    const void* __restrict__ k_buf,
    const void* __restrict__ v_buf,
    const void* __restrict__ k_scale,
    const void* __restrict__ v_scale,
    const int32_t* __restrict__ page_table,
    float* __restrict__ out,
    const int32_t* __restrict__ pos_dev,
    int pos0, int T, int n_head, int n_kv,
    int d_rel, int rel_extent, int swa_win, int kv_cap,
    int is_swa, int kv_fmt, int chunk_shift) {
    const int kvh = blockIdx.x;
    const int t0 = blockIdx.y * 4;
    if (kvh >= n_kv || t0 >= T) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..11
    const int lane = tid & 31;
    const int q_loc = wave / 3;  // 0..3
    const int h_loc = wave - q_loc * 3; // 0..2
    const int t = t0 + q_loc;
    const int h = kvh * 3 + h_loc;
    const bool valid = (t < T);
    const int d0 = lane * 4;

    const int t_last = (t0 + 3 < T) ? (t0 + 3) : (T - 1);
    const int pos_first = pos_dev ? pos_dev[t0] : (pos0 + t0);
    const int pos_last  = pos_dev ? pos_dev[t_last] : (pos0 + t_last);
    const int pos = valid ? (pos_dev ? pos_dev[t] : (pos0 + t)) : 0;

    const int k_start_tile = is_swa ? max(0, pos_first - swa_win + 1) : 0;
    const int k_start_me   = is_swa ? max(0, pos - swa_win + 1) : 0;

    float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float r_lane = 0.0f;
    float h_max = -1e30f;
    float h_sum = 1.0f;
    if (valid) {
        qv = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(t) * n_head + h) * 128 + d0);
        if (lane < d_rel) {
            r_lane = r[(static_cast<size_t>(t) * n_head + h) * d_rel + lane];
        }
        h_max = sinks[static_cast<size_t>(t) * n_head + h];
    }
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const float attn_scale = 0.08838834764831845f; // 1 / sqrt(128)
    const int fmt = is_swa ? TKI_KV_F16 : kv_fmt;
    const bool use_rht = talus::kv::is_rht_format(fmt);
    if (valid && use_rht) {
        talus::kv::rht128_fwd(qv.x, qv.y, qv.z, qv.w, lane, talus::kv::kRhtSeedQK);
    }

    __shared__ __half s_k[16][128];  // 4 KB
    __shared__ __half s_v[16][128];  // 4 KB

    for (int kp0 = k_start_tile; kp0 <= pos_last; kp0 += 16) {
        const int n_tile = (pos_last - kp0 + 1 < 16) ? (pos_last - kp0 + 1) : 16;
        // 384 threads cooperatively load n_tile x 128 (up to 512 float4/uint2s = 2 passes of 256)
        for (int idx = tid; idx < n_tile * 32; idx += 384) {
            const int j = idx >> 5;
            const int l = idx & 31;
            const size_t row = phys_row_of(kp0 + j, kv_cap, is_swa, page_table, chunk_shift);
            load_kv4_lds128(k_buf, v_buf, k_scale, v_scale, row, kvh, n_kv, fmt, l,
                            &s_k[j][l * 4], &s_v[j][l * 4]);
        }
        __syncthreads();

        if (valid) {
            for (int j = 0; j < n_tile; ++j) {
                const int kp = kp0 + j;
                if (kp < k_start_me || kp > pos) continue;
                const uint2 kh2 = *reinterpret_cast<const uint2*>(&s_k[j][d0]);
                const uint2 vh2 = *reinterpret_cast<const uint2*>(&s_v[j][d0]);
                const __half2 ka = *reinterpret_cast<const __half2*>(&kh2.x);
                const __half2 kb = *reinterpret_cast<const __half2*>(&kh2.y);
                const __half2 va = *reinterpret_cast<const __half2*>(&vh2.x);
                const __half2 vb = *reinterpret_cast<const __half2*>(&vh2.y);
                const float k0 = __low2float(ka), k1 = __high2float(ka);
                const float k2 = __low2float(kb), k3 = __high2float(kb);
                const float v0 = __low2float(va), v1 = __high2float(va);
                const float v2 = __low2float(vb), v3 = __high2float(vb);

                float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
                dot = wave32_sum(dot);

                const int dist = pos - kp;
                float rbias = 0.0f;
                if (dist < rel_extent) {
                    const float rp = (lane < d_rel) ? rel_proj_t[static_cast<size_t>(dist) * d_rel + lane] : 0.0f;
                    const float rdot = wave16_sum(r_lane * rp);
                    rbias = __shfl(rdot, 0, 32);
                }

                const float sc = dot * attn_scale + rbias;
                if (sc > h_max) {
                    const float exp_old = __expf(h_max - sc);
                    h_sum = h_sum * exp_old + 1.0f;
                    o0 = fmaf(o0, exp_old, v0);
                    o1 = fmaf(o1, exp_old, v1);
                    o2 = fmaf(o2, exp_old, v2);
                    o3 = fmaf(o3, exp_old, v3);
                    h_max = sc;
                } else {
                    const float w = __expf(sc - h_max);
                    h_sum += w;
                    o0 = fmaf(w, v0, o0);
                    o1 = fmaf(w, v1, o1);
                    o2 = fmaf(w, v2, o2);
                    o3 = fmaf(w, v3, o3);
                }
            }
        }
        __syncthreads();
    }

    if (valid) {
        const float inv = 1.0f / h_sum;
        o0 *= inv; o1 *= inv; o2 *= inv; o3 *= inv;
        if (use_rht) {
            talus::kv::rht128_inv(o0, o1, o2, o3, lane, talus::kv::kRhtSeedVO);
        }
        const float4 gv = *reinterpret_cast<const float4*>(gate_a + (static_cast<size_t>(t) * n_head + h) * 128 + d0);
        const float s0 = 1.0f / (1.0f + __expf(-gv.x));
        const float s1 = 1.0f / (1.0f + __expf(-gv.y));
        const float s2 = 1.0f / (1.0f + __expf(-gv.z));
        const float s3 = 1.0f / (1.0f + __expf(-gv.w));
        *reinterpret_cast<float4*>(out + (static_cast<size_t>(t) * n_head + h) * 128 + d0) = make_float4(
            o0 * s0, o1 * s1, o2 * s2, o3 * s3);
    }
}

// RDNA 3.5 (gfx1151) WMMA 16x16x16 FlashAttention Prefill for Inkling-2-Mini RelPos Sink GQA!
// Grid: (n_head, (T + 15) / 16), Block: 32 (1 wave32 per (head, 16-token Q tile) -> zero inter-wave sync!)
// Computes S = Q @ K^T (8 WMMAs) + exact RelPos bias + online softmax + O += P @ V (8 WMMAs)!
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define TKI_ATTN_HAS_WMMA 1
#else
#define TKI_ATTN_HAS_WMMA 0
#endif

using tki_fa_f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using tki_fa_f32x8  = float    __attribute__((ext_vector_type(8)));

template <int FMT>
__global__ void __launch_bounds__(32) k_attn_prefill_wmma_128(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sinks,
    const float* __restrict__ gate_a,
    const float* __restrict__ rel_proj_t,
    const void* __restrict__ k_buf,
    const void* __restrict__ v_buf,
    const void* __restrict__ k_scale,
    const void* __restrict__ v_scale,
    const int32_t* __restrict__ page_table,
    float* __restrict__ out,
    const int32_t* __restrict__ pos_dev,
    int pos0, int T, int n_head, int n_kv,
    int d_rel, int rel_extent, int swa_win, int kv_cap,
    int is_swa, int chunk_shift) {
#if TKI_ATTN_HAS_WMMA
    const int h = blockIdx.x;
    const int t0 = blockIdx.y * 16;
    if (h >= n_head || t0 >= T) return;

    const int lane = threadIdx.x;
    const int l16 = lane & 15;
    const int hi = lane >> 4;  // 0 or 1
    const int kvh = h / (n_head / n_kv);
    const int n_q = (T - t0) < 16 ? (T - t0) : 16;
    constexpr float kLog2E = 1.4426950408889634f;
    const float attn_scale = 0.08838834764831845f * kLog2E; // (1 / sqrt(128)) * log2(e)
    constexpr bool kUseRht = (FMT == TKI_KV_RHT_K4V4 || FMT == TKI_KV_RHT_K4V2 || FMT == TKI_KV_RHT_K2V2);
    constexpr bool kHasScales = (FMT != TKI_KV_F16);
    const float lm4_lut = (FMT == TKI_KV_RHT_K4V4 || FMT == TKI_KV_RHT_K4V2)
        ? talus::kv::lm4_lut16_lane(lane) : 0.0f;

    // Small LDS tables (total ~7.5 KB): s_r[16][16], s_pos[16], s_p[16][24], s_mem (vt[128][24] / o_tmp[8][128])
    __shared__ float    s_r[16][16];
    __shared__ int32_t  s_pos[16];
    __shared__ _Float16 s_p[16][24];
    __shared__ union {
        _Float16 vt[128][24];
        float    o_tmp[8][128];
    } s_mem;

    // Cache Q[16, 128] in 8 register fragments (pre-scaled by attn_scale, optionally RHT-rotated!)
    tki_fa_f16x16 q_frag[8];
    if constexpr (kUseRht) {
        const int d0 = lane * 4;
        for (int ql = 0; ql < n_q; ++ql) {
            float4 qv = *reinterpret_cast<const float4*>(
                q + (static_cast<size_t>(t0 + ql) * n_head + h) * 128u + d0);
            talus::kv::rht128_fwd(qv.x, qv.y, qv.z, qv.w, lane, talus::kv::kRhtSeedQK);
            s_mem.vt[d0 + 0][ql] = static_cast<_Float16>(qv.x * attn_scale);
            s_mem.vt[d0 + 1][ql] = static_cast<_Float16>(qv.y * attn_scale);
            s_mem.vt[d0 + 2][ql] = static_cast<_Float16>(qv.z * attn_scale);
            s_mem.vt[d0 + 3][ql] = static_cast<_Float16>(qv.w * attn_scale);
        }
        __syncthreads();
        if (l16 < n_q) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    q_frag[db][j] = s_mem.vt[db * 16 + j][l16];
                }
            }
        } else {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#pragma unroll
                for (int j = 0; j < 16; ++j) q_frag[db][j] = static_cast<_Float16>(0.0f);
            }
        }
        __syncthreads();
    } else if (l16 < n_q) {
        const float* qr = q + (static_cast<size_t>(t0 + l16) * n_head + h) * 128u;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                q_frag[db][j] = static_cast<_Float16>(qr[db * 16 + j] * attn_scale);
            }
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 16; ++j) q_frag[db][j] = static_cast<_Float16>(0.0f);
        }
    }

    if (lane < 16) {
        s_pos[lane] = (lane < n_q) ? (pos_dev ? pos_dev[t0 + lane] : (pos0 + t0 + lane)) : 0;
    }
    for (int idx = lane; idx < 256; idx += 32) {
        const int ql = idx >> 4;
        const int rl = idx & 15;
        s_r[ql][rl] = (ql < n_q && rl < d_rel)
            ? (r[(static_cast<size_t>(t0 + ql) * n_head + h) * d_rel + rl] * kLog2E)
            : 0.0f;
    }

    const int pos_first = s_pos[0];
    const int pos_last  = s_pos[n_q - 1];
    const int k_start_tile = is_swa ? max(0, pos_first - swa_win + 1) : 0;

    float m_max[8];
    float l_sum[8];
    tki_fa_f32x8 o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int ql = 2 * i + hi;
        m_max[i] = (ql < n_q) ? (sinks[static_cast<size_t>(t0 + ql) * n_head + h] * kLog2E) : -1e30f;
        l_sum[i] = 1.0f;
        o_acc[i] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    for (int kp0 = k_start_tile; kp0 <= pos_last; kp0 += 16) {
        const int n_k = (pos_last - kp0 + 1 < 16) ? (pos_last - kp0 + 1) : 16;

        // 1. Stream K[n_k, 16] one db block at a time directly into v_wmma (saves 56 VGPRs vs k_frag[8]!),
        //    and load V[n_k, 128] transposed into s_mem.vt[128][24]!
        //    Clamp kp_safe to kp0 for !k_valid so ALL 16 lanes stay EXEC-active during
        //    lm4_dequant_shfl (ds_bpermute_b32 zeroes masked-off source lanes on RDNA3!).
        const bool k_valid = (l16 < n_k);
        const int kp_safe = kp0 + (k_valid ? l16 : 0);
        const size_t row = phys_row_of(kp_safe, kv_cap, is_swa, page_table, chunk_shift);
        const size_t base = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 128u;
        float ksc0 = 1.0f, ksc1 = 1.0f;
        if constexpr (kHasScales) {
            const size_t sbase = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 2u;
            ksc0 = __half2float(static_cast<const __half*>(k_scale)[sbase + 0]);
            ksc1 = __half2float(static_cast<const __half*>(k_scale)[sbase + 1]);
        }
        if (hi == 0) {
            talus::kv::load_row128_wmma_v_t<FMT>(v_buf, v_scale, row, kvh, n_kv, l16, lm4_lut, s_mem.vt);
            if (!k_valid) {
#pragma unroll
                for (int db = 0; db < 8; ++db) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) s_mem.vt[db * 16 + j][l16] = static_cast<_Float16>(0.0f);
                }
            }
        }
        tki_fa_f32x8 s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            tki_fa_f16x16 kf = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            talus::kv::load_block16_wmma_k<FMT>(k_buf, ksc0, ksc1, base, db, lm4_lut, kf);
            if (!k_valid) {
                kf = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            }
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_frag[db], kf, s_acc);
        }

        // 2. Add RelPos bias + causal/SWA mask + row-wise online softmax over l16=0..15!
        const int kp = kp0 + l16;
        const bool tile_has_rel = (pos_first - (kp0 + n_k - 1)) < rel_extent;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ql = 2 * i + hi;
            const int qpos = s_pos[ql];
            const int k_start_me = is_swa ? max(0, qpos - swa_win + 1) : 0;
            float sc = -1e30f;
            if (ql < n_q && l16 < n_k && kp >= k_start_me && kp <= qpos) {
                sc = s_acc[i];
                if (tile_has_rel) {
                    const int dist = qpos - kp;
                    if (dist < rel_extent) {
                        const float* rp = rel_proj_t + static_cast<size_t>(dist) * d_rel;
                        float rb = 0.0f;
#pragma unroll
                        for (int d = 0; d < 16; ++d) rb = fmaf(s_r[ql][d], rp[d], rb);
                        sc += rb;
                    }
                }
            }
            const float tmax = wave16_max(sc);
            const float nmax = fmaxf(m_max[i], tmax);
            const float alpha = exp2f(m_max[i] - nmax);
            const float p = (sc > -1e29f) ? exp2f(sc - nmax) : 0.0f;
            l_sum[i] = l_sum[i] * alpha + wave16_sum(p);
            m_max[i] = nmax;
            s_p[ql][l16] = static_cast<_Float16>(p);
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                o_acc[db][i] *= alpha;
            }
        }

        // 3. O += P[16, 16] @ V[16, 128] via 8 WMMA ops!
        tki_fa_f16x16 p_frag;
        __builtin_memcpy(&p_frag, &s_p[l16][0], sizeof(p_frag));
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            tki_fa_f16x16 vf;
            __builtin_memcpy(&vf, &s_mem.vt[db * 16 + l16][0], sizeof(vf));
            o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, vf, o_acc[db]);
        }
    }

    // 4. Final normalize + optional RHT^-1 + sigmoid(gate_a) + store!
    if constexpr (kUseRht) {
        const int d0 = lane * 4;
        for (int half = 0; half < 2; ++half) {
            const int q_base = half * 8;
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
                const int i = half * 4 + ii;
                const int ql = 2 * i + hi;
                if (ql < n_q) {
                    const float inv = 1.0f / l_sum[i];
#pragma unroll
                    for (int db = 0; db < 8; ++db) {
                        s_mem.o_tmp[ql - q_base][db * 16 + l16] = o_acc[db][i] * inv;
                    }
                }
            }
            __syncthreads();
            for (int r_loc = 0; r_loc < 8; ++r_loc) {
                const int ql = q_base + r_loc;
                if (ql >= n_q) break;
                float o0 = s_mem.o_tmp[r_loc][d0 + 0];
                float o1 = s_mem.o_tmp[r_loc][d0 + 1];
                float o2 = s_mem.o_tmp[r_loc][d0 + 2];
                float o3 = s_mem.o_tmp[r_loc][d0 + 3];
                talus::kv::rht128_inv(o0, o1, o2, o3, lane, talus::kv::kRhtSeedVO);
                const size_t base = (static_cast<size_t>(t0 + ql) * n_head + h) * 128u + d0;
                const float4 gv = *reinterpret_cast<const float4*>(gate_a + base);
                const float s0 = 1.0f / (1.0f + __expf(-gv.x));
                const float s1 = 1.0f / (1.0f + __expf(-gv.y));
                const float s2 = 1.0f / (1.0f + __expf(-gv.z));
                const float s3 = 1.0f / (1.0f + __expf(-gv.w));
                *reinterpret_cast<float4*>(out + base) = make_float4(o0 * s0, o1 * s1, o2 * s2, o3 * s3);
            }
            __syncthreads();
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ql = 2 * i + hi;
            if (ql < n_q) {
                const float inv = 1.0f / l_sum[i];
                const size_t base = (static_cast<size_t>(t0 + ql) * n_head + h) * 128u;
                const float* gr = gate_a + base;
                float* orow = out + base;
#pragma unroll
                for (int db = 0; db < 8; ++db) {
                    const int col = db * 16 + l16;
                    const float g = 1.0f / (1.0f + __expf(-gr[col]));
                    orow[col] = (o_acc[db][i] * inv) * g;
                }
            }
        }
    }
#else
    (void)q; (void)r; (void)sinks; (void)gate_a; (void)rel_proj_t;
    (void)k_buf; (void)v_buf; (void)k_scale; (void)v_scale; (void)page_table;
    (void)out; (void)pos_dev; (void)pos0; (void)T; (void)n_head; (void)n_kv;
    (void)d_rel; (void)rel_extent; (void)swa_win; (void)kv_cap;
    (void)is_swa; (void)chunk_shift;
#endif
}

}  // namespace

extern "C" {

int tki_kv_store_slots(const float* k_in, const float* v_in,
                       const tki_attn_slot_desc_t* slots_dev,
                       int B, int n_kv, int head_dim,
                       int is_swa, int kv_fmt, int chunk_shift, void* stream) {
    if (B <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>(n_kv), static_cast<unsigned>(B));
    hipLaunchKernelGGL(k_kv_store_slots, grid, dim3(32), 0, s,
                       k_in, v_in, slots_dev, B, n_kv, head_dim, is_swa, kv_fmt, chunk_shift);
    return static_cast<int>(hipGetLastError());
}

int tki_kv_store_seq(const float* k_in, const float* v_in,
                     void* k_buf, void* v_buf, void* k_scale, void* v_scale,
                     const int32_t* page_table,
                     int pos0, int T, int n_kv, int head_dim, int kv_cap,
                     int is_swa, int kv_fmt, int chunk_shift, void* stream) {
    if (T <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>(n_kv), static_cast<unsigned>(T));
    hipLaunchKernelGGL(k_kv_store_seq, grid, dim3(32), 0, s,
                       k_in, v_in, k_buf, v_buf, k_scale, v_scale, page_table,
                       nullptr, pos0, T, n_kv, head_dim, kv_cap, is_swa, kv_fmt, chunk_shift);
    return static_cast<int>(hipGetLastError());
}

int tki_kv_store_seq_dev(const float* k_in, const float* v_in,
                         void* k_buf, void* v_buf, void* k_scale, void* v_scale,
                         const int32_t* page_table,
                         const int32_t* pos_dev, int T, int n_kv, int head_dim, int kv_cap,
                         int is_swa, int kv_fmt, int chunk_shift, void* stream) {
    if (T <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>(n_kv), static_cast<unsigned>(T));
    hipLaunchKernelGGL(k_kv_store_seq, grid, dim3(32), 0, s,
                       k_in, v_in, k_buf, v_buf, k_scale, v_scale, page_table,
                       pos_dev, 0, T, n_kv, head_dim, kv_cap, is_swa, kv_fmt, chunk_shift);
    return static_cast<int>(hipGetLastError());
}

int tki_kv_compact_rows(void* k_buf, void* v_buf, void* k_scale, void* v_scale,
                        const int32_t* page_table,
                        const int32_t* src_pos_dev, const int32_t* dst_pos_dev,
                        int n_moves, int n_kv, int head_dim, int kv_cap,
                        int is_swa, int kv_fmt, int chunk_shift, void* stream) {
    if (n_moves <= 0 || n_kv <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_kv_compact_rows, dim3(static_cast<unsigned>(n_kv)), dim3(32), 0, s,
                       k_buf, v_buf, k_scale, v_scale, page_table,
                       src_pos_dev, dst_pos_dev, n_moves, n_kv, head_dim, kv_cap,
                       is_swa, kv_fmt, chunk_shift);
    return static_cast<int>(hipGetLastError());
}

int tki_attn_decode_slots(const float* q, const float* r, const float* sinks, const float* gate_a,
                          const float* rel_proj_t,
                          const tki_attn_slot_desc_t* slots_dev,
                          float* out,
                          int B, int n_head, int n_kv, int head_dim,
                          int d_rel, int rel_extent, int swa_win,
                          int is_swa, int kv_fmt, int chunk_shift, void* stream) {
    if (B <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(B));
    hipLaunchKernelGGL(k_attn_decode_slots, grid, dim3(32), 0, s,
                       q, r, sinks, gate_a, rel_proj_t, slots_dev, out,
                       B, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win,
                       is_swa, kv_fmt, chunk_shift);
    return static_cast<int>(hipGetLastError());
}

int tki_attn_decode_slots_split(const float* q, const float* r, const float* sinks,
                                const float* gate_a, const float* rel_proj_t,
                                const tki_attn_slot_desc_t* slots_dev,
                                float* split_scratch, float* out,
                                int B, int n_head, int n_kv, int head_dim,
                                int d_rel, int rel_extent, int swa_win,
                                int is_swa, int kv_fmt, int chunk_shift, int n_split,
                                void* stream) {
    if (B <= 0) return 0;
    if (n_split <= 1 || split_scratch == nullptr) {
        return tki_attn_decode_slots(q, r, sinks, gate_a, rel_proj_t, slots_dev, out,
                                     B, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win,
                                     is_swa, kv_fmt, chunk_shift, stream);
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (head_dim == 128 && n_head == n_kv * 3) {
        dim3 g1(static_cast<unsigned>(n_kv), static_cast<unsigned>(n_split), static_cast<unsigned>(B));
        const int eff_fmt = is_swa ? TKI_KV_F16 : kv_fmt;
#define LAUNCH_DEC_GQA3(F) \
    hipLaunchKernelGGL(k_attn_decode_gqa3_split_p1<F>, g1, dim3(96), 0, s, \
                       q, r, sinks, rel_proj_t, slots_dev, split_scratch, \
                       B, n_head, n_kv, d_rel, rel_extent, swa_win, \
                       is_swa, chunk_shift, n_split)
        switch (eff_fmt) {
            case TKI_KV_INT8:     LAUNCH_DEC_GQA3(TKI_KV_INT8);     break;
            case TKI_KV_Q4:       LAUNCH_DEC_GQA3(TKI_KV_Q4);       break;
            case TKI_KV_RHT_K4V4: LAUNCH_DEC_GQA3(TKI_KV_RHT_K4V4); break;
            case TKI_KV_RHT_K4V2: LAUNCH_DEC_GQA3(TKI_KV_RHT_K4V2); break;
            case TKI_KV_RHT_K2V2: LAUNCH_DEC_GQA3(TKI_KV_RHT_K2V2); break;
            default:              LAUNCH_DEC_GQA3(TKI_KV_F16);      break;
        }
#undef LAUNCH_DEC_GQA3
    } else {
        dim3 g1(static_cast<unsigned>(n_head), static_cast<unsigned>(n_split), static_cast<unsigned>(B));
        hipLaunchKernelGGL(k_attn_decode_split_p1, g1, dim3(32), 0, s,
                           q, r, sinks, rel_proj_t, slots_dev, split_scratch,
                           B, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win,
                           is_swa, kv_fmt, chunk_shift, n_split);
    }
    const int apply_rht_inv = (!is_swa && talus::kv::is_rht_format(kv_fmt)) ? 1 : 0;
    dim3 g2(static_cast<unsigned>(n_head), static_cast<unsigned>(B));
    hipLaunchKernelGGL(k_attn_decode_split_p2, g2, dim3(32), 0, s,
                       split_scratch, gate_a, out, B, n_head, head_dim, n_split, apply_rht_inv);
    return static_cast<int>(hipGetLastError());
}

int tki_attn_prefill_seq(const float* q, const float* r, const float* sinks, const float* gate_a,
                         const float* rel_proj_t,
                         const void* k_buf, const void* v_buf,
                         const void* k_scale, const void* v_scale,
                         const int32_t* page_table,
                         float* out,
                         int pos0, int T, int n_head, int n_kv, int head_dim,
                         int d_rel, int rel_extent, int swa_win, int kv_cap,
                         int is_swa, int kv_fmt, int chunk_shift, void* stream) {
    if (T <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(T));
    hipLaunchKernelGGL(k_attn_prefill_seq, grid, dim3(32), 0, s,
                       q, r, sinks, gate_a, rel_proj_t,
                       k_buf, v_buf, k_scale, v_scale, page_table, out,
                       nullptr, pos0, T, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win, kv_cap,
                       is_swa, kv_fmt, chunk_shift);
    return static_cast<int>(hipGetLastError());
}

int tki_attn_prefill_seq_dev_split(const float* q, const float* r, const float* sinks, const float* gate_a,
                                   const float* rel_proj_t,
                                   const void* k_buf, const void* v_buf,
                                   const void* k_scale, const void* v_scale,
                                   const int32_t* page_table,
                                   float* split_scratch, float* out,
                                   const int32_t* pos_dev, int T, int n_head, int n_kv, int head_dim,
                                   int d_rel, int rel_extent, int swa_win, int kv_cap,
                                   int is_swa, int kv_fmt, int chunk_shift, int n_split, void* stream) {
    if (T <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (T > 16 && head_dim == 128 && d_rel == 16) {
        dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>((T + 15) / 16));
        const int eff_fmt = (is_swa || k_scale == nullptr || v_scale == nullptr) ? TKI_KV_F16 : kv_fmt;
#define LAUNCH_WMMA(F) \
    hipLaunchKernelGGL(k_attn_prefill_wmma_128<F>, grid, dim3(32), 0, s, \
                       q, r, sinks, gate_a, rel_proj_t, \
                       k_buf, v_buf, k_scale, v_scale, page_table, out, \
                       pos_dev, 0, T, n_head, n_kv, d_rel, rel_extent, swa_win, kv_cap, \
                       is_swa, chunk_shift)
        switch (eff_fmt) {
            case TKI_KV_INT8:     LAUNCH_WMMA(TKI_KV_INT8);     break;
            case TKI_KV_Q4:       LAUNCH_WMMA(TKI_KV_Q4);       break;
            case TKI_KV_RHT_K4V4: LAUNCH_WMMA(TKI_KV_RHT_K4V4); break;
            case TKI_KV_RHT_K4V2: LAUNCH_WMMA(TKI_KV_RHT_K4V2); break;
            case TKI_KV_RHT_K2V2: LAUNCH_WMMA(TKI_KV_RHT_K2V2); break;
            default:              LAUNCH_WMMA(TKI_KV_F16);      break;
        }
#undef LAUNCH_WMMA
        return static_cast<int>(hipGetLastError());
    }
    if (head_dim == 128 && n_head == n_kv * 3 && split_scratch != nullptr && n_split >= 1) {
        dim3 g1(static_cast<unsigned>(n_kv), static_cast<unsigned>(n_split),
                static_cast<unsigned>((T + 7) / 8));
        const int eff_fmt = (is_swa || k_scale == nullptr || v_scale == nullptr) ? TKI_KV_F16 : kv_fmt;
#define LAUNCH_VER_GQA3(F) \
    hipLaunchKernelGGL((k_attn_verify_gqa3_split_p1<F, false>), g1, dim3(384), 0, s, \
                       q, r, sinks, rel_proj_t, \
                       k_buf, v_buf, k_scale, v_scale, page_table, split_scratch, \
                       pos_dev, nullptr, nullptr, nullptr, \
                       0, T, n_head, n_kv, d_rel, rel_extent, swa_win, kv_cap, \
                       is_swa, chunk_shift, n_split)
        switch (eff_fmt) {
            case TKI_KV_INT8:     LAUNCH_VER_GQA3(TKI_KV_INT8);     break;
            case TKI_KV_Q4:       LAUNCH_VER_GQA3(TKI_KV_Q4);       break;
            case TKI_KV_RHT_K4V4: LAUNCH_VER_GQA3(TKI_KV_RHT_K4V4); break;
            case TKI_KV_RHT_K4V2: LAUNCH_VER_GQA3(TKI_KV_RHT_K4V2); break;
            case TKI_KV_RHT_K2V2: LAUNCH_VER_GQA3(TKI_KV_RHT_K2V2); break;
            default:              LAUNCH_VER_GQA3(TKI_KV_F16);      break;
        }
#undef LAUNCH_VER_GQA3
        const int apply_rht_inv = (!is_swa && talus::kv::is_rht_format(kv_fmt)) ? 1 : 0;
        dim3 g2(static_cast<unsigned>(n_head), static_cast<unsigned>(T));
        hipLaunchKernelGGL(k_attn_decode_split_p2, g2, dim3(32), 0, s,
                           split_scratch, gate_a, out, T, n_head, head_dim, n_split, apply_rht_inv);
        return static_cast<int>(hipGetLastError());
    }
    dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(T));
    hipLaunchKernelGGL(k_attn_prefill_seq, grid, dim3(32), 0, s,
                       q, r, sinks, gate_a, rel_proj_t,
                       k_buf, v_buf, k_scale, v_scale, page_table, out,
                       pos_dev, 0, T, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win, kv_cap,
                       is_swa, kv_fmt, chunk_shift);
    return static_cast<int>(hipGetLastError());
}

int tki_attn_prefill_seq_dev(const float* q, const float* r, const float* sinks, const float* gate_a,
                             const float* rel_proj_t,
                             const void* k_buf, const void* v_buf,
                             const void* k_scale, const void* v_scale,
                             const int32_t* page_table,
                             float* out,
                             const int32_t* pos_dev, int T, int n_head, int n_kv, int head_dim,
                             int d_rel, int rel_extent, int swa_win, int kv_cap,
                             int is_swa, int kv_fmt, int chunk_shift, void* stream) {
    return tki_attn_prefill_seq_dev_split(q, r, sinks, gate_a, rel_proj_t,
                                          k_buf, v_buf, k_scale, v_scale, page_table,
                                          nullptr, out, pos_dev, T, n_head, n_kv, head_dim,
                                          d_rel, rel_extent, swa_win, kv_cap,
                                          is_swa, kv_fmt, chunk_shift, 0, stream);
}

int tki_attn_verify_tree_split(const float* q, const float* r, const float* sinks,
                               const float* gate_a, const float* rel_proj_t,
                               const void* k_buf, const void* v_buf,
                               const void* k_scale, const void* v_scale,
                               const int32_t* page_table,
                               float* split_scratch, float* out,
                               const int32_t* pos_dev, const int32_t* kv_pos0_dev,
                               const uint32_t* tree_anc_mask, const int32_t* tree_depth,
                               int T, int n_head, int n_kv, int head_dim,
                               int d_rel, int rel_extent, int swa_win, int kv_cap,
                               int is_swa, int kv_fmt, int chunk_shift, int n_split, void* stream) {
    if (T <= 0) return 0;
    if (T > 32 || head_dim != 128 || n_head != n_kv * 3 || split_scratch == nullptr || n_split < 1) {
        return -1;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 g1(static_cast<unsigned>(n_kv), static_cast<unsigned>(n_split),
            static_cast<unsigned>((T + 7) / 8));
    const int eff_fmt = (is_swa || k_scale == nullptr || v_scale == nullptr) ? TKI_KV_F16 : kv_fmt;
#define LAUNCH_TREE_GQA3(F) \
    hipLaunchKernelGGL((k_attn_verify_gqa3_split_p1<F, true>), g1, dim3(384), 0, s, \
                       q, r, sinks, rel_proj_t, \
                       k_buf, v_buf, k_scale, v_scale, page_table, split_scratch, \
                       pos_dev, kv_pos0_dev, tree_anc_mask, tree_depth, \
                       0, T, n_head, n_kv, d_rel, rel_extent, swa_win, kv_cap, \
                       is_swa, chunk_shift, n_split)
    switch (eff_fmt) {
        case TKI_KV_INT8:     LAUNCH_TREE_GQA3(TKI_KV_INT8);     break;
        case TKI_KV_Q4:       LAUNCH_TREE_GQA3(TKI_KV_Q4);       break;
        case TKI_KV_RHT_K4V4: LAUNCH_TREE_GQA3(TKI_KV_RHT_K4V4); break;
        case TKI_KV_RHT_K4V2: LAUNCH_TREE_GQA3(TKI_KV_RHT_K4V2); break;
        case TKI_KV_RHT_K2V2: LAUNCH_TREE_GQA3(TKI_KV_RHT_K2V2); break;
        default:              LAUNCH_TREE_GQA3(TKI_KV_F16);      break;
    }
#undef LAUNCH_TREE_GQA3
    const int apply_rht_inv = (!is_swa && talus::kv::is_rht_format(kv_fmt)) ? 1 : 0;
    dim3 g2(static_cast<unsigned>(n_head), static_cast<unsigned>(T));
    hipLaunchKernelGGL(k_attn_decode_split_p2, g2, dim3(32), 0, s,
                       split_scratch, gate_a, out, T, n_head, head_dim, n_split, apply_rht_inv);
    return static_cast<int>(hipGetLastError());
}

}  // extern "C"
