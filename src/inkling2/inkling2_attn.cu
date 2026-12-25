// src/inkling2/inkling2_attn.cu - Inkling-2-Mini SWA-1024 Ring & Global (FP16 / Int8 Paged) KV Store + RelPos Sink GQA Attention
//
// Mathematical semantics follow Inkling-2-Mini (Thinking Machines Lab, Apache-2.0) and Strata's
// reference (`engine/src/inkling2/ink_cpu_backend.cpp` + `hip/ink_hip_ops.hip.h`, MIT).
// SPDX-License-Identifier: MIT

#include "talus_inkling2_kernels.h"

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

// Store one [head_dim] vector (per head kh, 32 lanes, head_dim == 128 -> 4 elems/lane) into F16, Int8 (g64), or Q4 (g64)
__device__ __forceinline__ void store_vec_head(
    const float* __restrict__ src,
    void* __restrict__ dst_buf,
    void* __restrict__ dst_scale,
    size_t row, int kh, int n_kv, int head_dim, int kv_fmt, int lane) {
    const size_t base = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
    if (kv_fmt == TKI_KV_INT8 && dst_scale != nullptr) {
        // 64-element symmetric quantization: lanes 0..15 cover elements 0..63, lanes 16..31 cover 64..127
        const int grp = lane >> 4; // 0 or 1 for head_dim == 128
        const int d0 = lane * 4;
        float v0 = src[d0 + 0], v1 = src[d0 + 1], v2 = src[d0 + 2], v3 = src[d0 + 3];
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = wave16_max(amax);
        const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int8_t* out_q = static_cast<int8_t*>(dst_buf) + base + d0;
        out_q[0] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v0 * inv))));
        out_q[1] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v1 * inv))));
        out_q[2] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v2 * inv))));
        out_q[3] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v3 * inv))));
        if ((lane & 15) == 0) {
            const int n_grp = head_dim >> 6;
            const size_t sidx = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kh)) * static_cast<size_t>(n_grp) + grp;
            static_cast<__half*>(dst_scale)[sidx] = __float2half(sc);
        }
    } else if (kv_fmt == TKI_KV_Q4 && dst_scale != nullptr) {
        // 64-element symmetric 4-bit quantization (q in [-7..7], stored offset +8 as 2 nibbles/byte -> head_dim/2 bytes!)
        const int grp = lane >> 4;
        const int d0 = lane * 4;
        float v0 = src[d0 + 0], v1 = src[d0 + 1], v2 = src[d0 + 2], v3 = src[d0 + 3];
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = wave16_max(amax);
        const float sc = (amax > 0.0f) ? (amax * (1.0f / 7.0f)) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const uint8_t q0 = static_cast<uint8_t>(static_cast<int>(rintf(fmaxf(-7.0f, fminf(7.0f, v0 * inv)))) + 8);
        const uint8_t q1 = static_cast<uint8_t>(static_cast<int>(rintf(fmaxf(-7.0f, fminf(7.0f, v1 * inv)))) + 8);
        const uint8_t q2 = static_cast<uint8_t>(static_cast<int>(rintf(fmaxf(-7.0f, fminf(7.0f, v2 * inv)))) + 8);
        const uint8_t q3 = static_cast<uint8_t>(static_cast<int>(rintf(fmaxf(-7.0f, fminf(7.0f, v3 * inv)))) + 8);
        uint8_t* out_q = static_cast<uint8_t*>(dst_buf) + (base >> 1) + (d0 >> 1);
        out_q[0] = static_cast<uint8_t>((q0 & 0x0Fu) | (q1 << 4));
        out_q[1] = static_cast<uint8_t>((q2 & 0x0Fu) | (q3 << 4));
        if ((lane & 15) == 0) {
            const int n_grp = head_dim >> 6;
            const size_t sidx = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kh)) * static_cast<size_t>(n_grp) + grp;
            static_cast<__half*>(dst_scale)[sidx] = __float2half(sc);
        }
    } else {
        __half* out_h = static_cast<__half*>(dst_buf) + base;
        for (int j = lane; j < head_dim; j += 32) {
            out_h[j] = __float2half(src[j]);
        }
    }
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
    store_vec_head(ks, sl.k_buf, sl.k_scale, row, kh, n_kv, head_dim, fmt, lane);
    store_vec_head(vs, sl.v_buf, sl.v_scale, row, kh, n_kv, head_dim, fmt, lane);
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
    store_vec_head(ks, k_buf, k_scale, row, kh, n_kv, head_dim, fmt, lane);
    store_vec_head(vs, v_buf, v_scale, row, kh, n_kv, head_dim, fmt, lane);
}

// Load 4 K and 4 V elements for (row, kvh, d0 = lane*4) into floats (supports F16, INT8 g64, Q4 g64).
__device__ __forceinline__ void load_kv4_f32(
    const void* __restrict__ k_buf, const void* __restrict__ v_buf,
    const void* __restrict__ k_scale, const void* __restrict__ v_scale,
    size_t row, int kvh, int n_kv, int head_dim, int fmt, int lane,
    float& k0, float& k1, float& k2, float& k3,
    float& v0, float& v1, float& v2, float& v3) {
    const int d0 = lane * 4;
    const int n_grp = head_dim >> 6;
    const int grp = lane >> 4;
    const size_t base = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * static_cast<size_t>(head_dim);
    if (fmt == TKI_KV_INT8 && k_scale != nullptr && v_scale != nullptr) {
        const size_t sidx = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * static_cast<size_t>(n_grp) + grp;
        const float ksc = __half2float(static_cast<const __half*>(k_scale)[sidx]);
        const float vsc = __half2float(static_cast<const __half*>(v_scale)[sidx]);
        const char4 kq = *reinterpret_cast<const char4*>(static_cast<const int8_t*>(k_buf) + base + d0);
        const char4 vq = *reinterpret_cast<const char4*>(static_cast<const int8_t*>(v_buf) + base + d0);
        k0 = static_cast<float>(kq.x) * ksc; k1 = static_cast<float>(kq.y) * ksc;
        k2 = static_cast<float>(kq.z) * ksc; k3 = static_cast<float>(kq.w) * ksc;
        v0 = static_cast<float>(vq.x) * vsc; v1 = static_cast<float>(vq.y) * vsc;
        v2 = static_cast<float>(vq.z) * vsc; v3 = static_cast<float>(vq.w) * vsc;
    } else if (fmt == TKI_KV_Q4 && k_scale != nullptr && v_scale != nullptr) {
        const size_t sidx = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * static_cast<size_t>(n_grp) + grp;
        const float ksc = __half2float(static_cast<const __half*>(k_scale)[sidx]);
        const float vsc = __half2float(static_cast<const __half*>(v_scale)[sidx]);
        const size_t bq = (base >> 1) + (static_cast<size_t>(d0) >> 1);
        const uint8_t kp0 = static_cast<const uint8_t*>(k_buf)[bq + 0];
        const uint8_t kp1 = static_cast<const uint8_t*>(k_buf)[bq + 1];
        const uint8_t vp0 = static_cast<const uint8_t*>(v_buf)[bq + 0];
        const uint8_t vp1 = static_cast<const uint8_t*>(v_buf)[bq + 1];
        k0 = static_cast<float>(static_cast<int>(kp0 & 0x0Fu) - 8) * ksc;
        k1 = static_cast<float>(static_cast<int>(kp0 >> 4) - 8) * ksc;
        k2 = static_cast<float>(static_cast<int>(kp1 & 0x0Fu) - 8) * ksc;
        k3 = static_cast<float>(static_cast<int>(kp1 >> 4) - 8) * ksc;
        v0 = static_cast<float>(static_cast<int>(vp0 & 0x0Fu) - 8) * vsc;
        v1 = static_cast<float>(static_cast<int>(vp0 >> 4) - 8) * vsc;
        v2 = static_cast<float>(static_cast<int>(vp1 & 0x0Fu) - 8) * vsc;
        v3 = static_cast<float>(static_cast<int>(vp1 >> 4) - 8) * vsc;
    } else {
        const uint2 kh2 = *reinterpret_cast<const uint2*>(static_cast<const __half*>(k_buf) + base + d0);
        const uint2 vh2 = *reinterpret_cast<const uint2*>(static_cast<const __half*>(v_buf) + base + d0);
        const __half2 ka = *reinterpret_cast<const __half2*>(&kh2.x);
        const __half2 kb = *reinterpret_cast<const __half2*>(&kh2.y);
        const __half2 va = *reinterpret_cast<const __half2*>(&vh2.x);
        const __half2 vb = *reinterpret_cast<const __half2*>(&vh2.y);
        k0 = __low2float(ka);  k1 = __high2float(ka);
        k2 = __low2float(kb);  k3 = __high2float(kb);
        v0 = __low2float(va);  v1 = __high2float(va);
        v2 = __low2float(vb);  v3 = __high2float(vb);
    }
}

// Cooperatively load 4 K and 4 V elements (head_dim == 128) into FP16 LDS [j][l*4..l*4+3].
__device__ __forceinline__ void load_kv4_lds128(
    const void* __restrict__ k_buf, const void* __restrict__ v_buf,
    const void* __restrict__ k_scale, const void* __restrict__ v_scale,
    size_t row, int kvh, int n_kv, int fmt, int l,
    __half* dst_k4, __half* dst_v4) {
    const size_t base = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 128u + static_cast<size_t>(l) * 4u;
    if (fmt == TKI_KV_INT8 && k_scale != nullptr && v_scale != nullptr) {
        const int grp = l >> 4;
        const size_t sidx = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 2u + grp;
        const float ksc = __half2float(static_cast<const __half*>(k_scale)[sidx]);
        const float vsc = __half2float(static_cast<const __half*>(v_scale)[sidx]);
        const char4 kq = *reinterpret_cast<const char4*>(static_cast<const int8_t*>(k_buf) + base);
        const char4 vq = *reinterpret_cast<const char4*>(static_cast<const int8_t*>(v_buf) + base);
        dst_k4[0] = __float2half(static_cast<float>(kq.x) * ksc);
        dst_k4[1] = __float2half(static_cast<float>(kq.y) * ksc);
        dst_k4[2] = __float2half(static_cast<float>(kq.z) * ksc);
        dst_k4[3] = __float2half(static_cast<float>(kq.w) * ksc);
        dst_v4[0] = __float2half(static_cast<float>(vq.x) * vsc);
        dst_v4[1] = __float2half(static_cast<float>(vq.y) * vsc);
        dst_v4[2] = __float2half(static_cast<float>(vq.z) * vsc);
        dst_v4[3] = __float2half(static_cast<float>(vq.w) * vsc);
    } else if (fmt == TKI_KV_Q4 && k_scale != nullptr && v_scale != nullptr) {
        const int grp = l >> 4;
        const size_t sidx = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 2u + grp;
        const float ksc = __half2float(static_cast<const __half*>(k_scale)[sidx]);
        const float vsc = __half2float(static_cast<const __half*>(v_scale)[sidx]);
        const size_t bq = base >> 1;
        const uint8_t kp0 = static_cast<const uint8_t*>(k_buf)[bq + 0];
        const uint8_t kp1 = static_cast<const uint8_t*>(k_buf)[bq + 1];
        const uint8_t vp0 = static_cast<const uint8_t*>(v_buf)[bq + 0];
        const uint8_t vp1 = static_cast<const uint8_t*>(v_buf)[bq + 1];
        dst_k4[0] = __float2half(static_cast<float>(static_cast<int>(kp0 & 0x0Fu) - 8) * ksc);
        dst_k4[1] = __float2half(static_cast<float>(static_cast<int>(kp0 >> 4) - 8) * ksc);
        dst_k4[2] = __float2half(static_cast<float>(static_cast<int>(kp1 & 0x0Fu) - 8) * ksc);
        dst_k4[3] = __float2half(static_cast<float>(static_cast<int>(kp1 >> 4) - 8) * ksc);
        dst_v4[0] = __float2half(static_cast<float>(static_cast<int>(vp0 & 0x0Fu) - 8) * vsc);
        dst_v4[1] = __float2half(static_cast<float>(static_cast<int>(vp0 >> 4) - 8) * vsc);
        dst_v4[2] = __float2half(static_cast<float>(static_cast<int>(vp1 & 0x0Fu) - 8) * vsc);
        dst_v4[3] = __float2half(static_cast<float>(static_cast<int>(vp1 >> 4) - 8) * vsc);
    } else {
        *reinterpret_cast<uint2*>(dst_k4) = *reinterpret_cast<const uint2*>(static_cast<const __half*>(k_buf) + base);
        *reinterpret_cast<uint2*>(dst_v4) = *reinterpret_cast<const uint2*>(static_cast<const __half*>(v_buf) + base);
    }
}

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
    const float4 qv = *reinterpret_cast<const float4*>(qh + d0);
    const float r_lane = (lane < d_rel) ? rh[lane] : 0.0f;
    const float attn_scale = rsqrtf(static_cast<float>(head_dim));
    const int fmt = is_swa ? TKI_KV_F16 : kv_fmt;
    const int n_grp = head_dim >> 6;
    const int grp = lane >> 4;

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
    const float4 gv = *reinterpret_cast<const float4*>(gate_h + d0);
    const float s0 = 1.0f / (1.0f + __expf(-gv.x));
    const float s1 = 1.0f / (1.0f + __expf(-gv.y));
    const float s2 = 1.0f / (1.0f + __expf(-gv.z));
    const float s3 = 1.0f / (1.0f + __expf(-gv.w));
    *reinterpret_cast<float4*>(out_h + d0) = make_float4(
        (o0 * inv) * s0, (o1 * inv) * s1, (o2 * inv) * s2, (o3 * inv) * s3);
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
    const float4 qv = *reinterpret_cast<const float4*>(qh + d0);
    const float r_lane = (lane < d_rel) ? rh[lane] : 0.0f;
    const float attn_scale = rsqrtf(static_cast<float>(head_dim));
    const int fmt = is_swa ? TKI_KV_F16 : kv_fmt;
    const int n_grp = head_dim >> 6;
    const int grp = lane >> 4;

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

// GQA-3 Shared Split-KV Decode Pass 1 (head_dim == 128, n_head == n_kv * 3):
// 3 waves (96 threads) share ONE 8 KB LDS load of K/V[16][128] -> 3x fewer global KV reads
// and full CU saturation on BOTH SWA (n_split=8) and Global (n_split=32)!
// Grid: (n_kv, n_split, B), Block: 96 (3 waves x 32 lanes).
__global__ void __launch_bounds__(96, 6) k_attn_decode_gqa3_split_p1(
    const float* __restrict__ q,
    const float* __restrict__ r,
    const float* __restrict__ sinks,
    const float* __restrict__ rel_proj_t,
    const tki_attn_slot_desc_t* __restrict__ slots_dev,
    float* __restrict__ split_scratch,
    int B, int n_head, int n_kv,
    int d_rel, int rel_extent, int swa_win,
    int is_swa, int kv_fmt, int chunk_shift, int n_split) {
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

    const float4 qv = *reinterpret_cast<const float4*>(
        q + (static_cast<size_t>(b) * n_head + h) * 128u + d0);
    const float attn_scale = 0.08838834764831845f; // 1 / sqrt(128)
    const __half2 qha = __floats2half2_rn(qv.x * attn_scale, qv.y * attn_scale);
    const __half2 qhb = __floats2half2_rn(qv.z * attn_scale, qv.w * attn_scale);
    const float r_lane = (lane < d_rel)
        ? r[(static_cast<size_t>(b) * n_head + h) * d_rel + lane]
        : 0.0f;
    const int fmt = is_swa ? TKI_KV_F16 : kv_fmt;
    const int n_grp = 2; // 128 / 64

    float h_max = (sp == 0) ? sinks[static_cast<size_t>(b) * n_head + h] : -1e30f;
    float h_sum = (sp == 0) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    __shared__ __half s_k[16][128]; // 4 KB
    __shared__ __half s_v[16][128]; // 4 KB

    for (int kp_tile = kp0_sp; kp_tile < kp1_sp; kp_tile += 16) {
        const int n_tile = min(16, kp1_sp - kp_tile);
        // 96 threads cooperatively load n_tile x 128 K and V into LDS once for all 3 Q heads!
        for (int idx = tid; idx < n_tile * 32; idx += 96) {
            const int j = idx >> 5;
            const int l = idx & 31;
            const size_t row = phys_row_of(kp_tile + j, sl.kv_cap, is_swa, sl.page_table, chunk_shift);
            load_kv4_lds128(sl.k_buf, sl.v_buf, sl.k_scale, sl.v_scale, row, kvh, n_kv, fmt, l,
                            &s_k[j][l * 4], &s_v[j][l * 4]);
        }
        __syncthreads();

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
        __syncthreads();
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

// GQA-3 Shared Split-KV Speculative Verify Pass 1 (T = 1..15, head_dim == 128, n_head == n_kv * 3):
// Up to 8 query tokens x 3 GQA heads = 24 queries share ONE 8 KB LDS load of K/V[16][128]!
// Reduces 32K global KV traffic for an 8-token FEAG3 verify step by 24x (48x with INT8 KV!).
// Grid: (n_kv, n_split, (T + 7) / 8), Block: 384 (12 waves = 4 base tokens x 3 GQA heads;
// each wave processes 2 tokens [t0 + q_loc, t0 + q_loc + 4] when T > 4!).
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
    int pos0, int T, int n_head, int n_kv,
    int d_rel, int rel_extent, int swa_win, int kv_cap,
    int is_swa, int kv_fmt, int chunk_shift, int n_split) {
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
    const int pos_first = pos_dev ? pos_dev[t0] : (pos0 + t0);
    const int pos_last  = pos_dev ? pos_dev[t_last] : (pos0 + t_last);

    const int k_start_tile = is_swa ? max(0, pos_first - swa_win + 1) : 0;
    const int total_k = pos_last - k_start_tile + 1;
    const int chunk = (total_k + n_split - 1) / n_split;
    const int kp0_sp = k_start_tile + sp * chunk;
    const int kp1_sp = min(pos_last + 1, kp0_sp + chunk);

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

    const float attn_scale = 0.08838834764831845f;
    __half2 qha0 = __float2half2_rn(0.0f), qha1 = __float2half2_rn(0.0f);
    __half2 qhb0 = __float2half2_rn(0.0f), qhb1 = __float2half2_rn(0.0f);
    float ra_lane = 0.0f, rb_lane = 0.0f;
    float ma = -1e30f, sa = 0.0f;
    float mb = -1e30f, sb = 0.0f;
    if (va) {
        const float4 qva = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(ta) * n_head + h) * 128u + d0);
        qha0 = __floats2half2_rn(qva.x * attn_scale, qva.y * attn_scale);
        qha1 = __floats2half2_rn(qva.z * attn_scale, qva.w * attn_scale);
        if (lane < d_rel) ra_lane = r[(static_cast<size_t>(ta) * n_head + h) * d_rel + lane];
        if (sp == 0) { ma = sinks[static_cast<size_t>(ta) * n_head + h]; sa = 1.0f; }
    }
    if (vb) {
        const float4 qvb = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(tb) * n_head + h) * 128u + d0);
        qhb0 = __floats2half2_rn(qvb.x * attn_scale, qvb.y * attn_scale);
        qhb1 = __floats2half2_rn(qvb.z * attn_scale, qvb.w * attn_scale);
        if (lane < d_rel) rb_lane = r[(static_cast<size_t>(tb) * n_head + h) * d_rel + lane];
        if (sp == 0) { mb = sinks[static_cast<size_t>(tb) * n_head + h]; sb = 1.0f; }
    }
    float oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
    float ob0 = 0.0f, ob1 = 0.0f, ob2 = 0.0f, ob3 = 0.0f;
    const int fmt = is_swa ? TKI_KV_F16 : kv_fmt;
    const int n_grp = 2;

    __shared__ __half s_k[16][128]; // 4 KB
    __shared__ __half s_v[16][128]; // 4 KB

    for (int kp_tile = kp0_sp; kp_tile < kp1_sp; kp_tile += 16) {
        const int n_tile = min(16, kp1_sp - kp_tile);
        for (int idx = tid; idx < n_tile * 32; idx += 384) {
            const int j = idx >> 5;
            const int l = idx & 31;
            const size_t row = phys_row_of(kp_tile + j, kv_cap, is_swa, page_table, chunk_shift);
            load_kv4_lds128(k_buf, v_buf, k_scale, v_scale, row, kvh, n_kv, fmt, l,
                            &s_k[j][l * 4], &s_v[j][l * 4]);
        }
        __syncthreads();

        if (va || vb) {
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

                if (va && kp >= ks_a && kp <= pos_a) {
                    float dot = wave32_sum(attn_dot2_f16(qha0, ka, attn_dot2_f16(qha1, kb, 0.0f)));
                    const int dist = pos_a - kp;
                    float rbias = 0.0f;
                    if (dist < rel_extent) {
                        const float rp = (lane < d_rel) ? rel_proj_t[static_cast<size_t>(dist) * d_rel + lane] : 0.0f;
                        rbias = __shfl(wave16_sum(ra_lane * rp), 0, 32);
                    }
                    const float sc = dot + rbias;
                    if (sc > ma) {
                        const float eo = (sa > 0.0f) ? __expf(ma - sc) : 0.0f;
                        sa = sa * eo + 1.0f;
                        oa0 = fmaf(oa0, eo, v0); oa1 = fmaf(oa1, eo, v1);
                        oa2 = fmaf(oa2, eo, v2); oa3 = fmaf(oa3, eo, v3);
                        ma = sc;
                    } else {
                        const float w = __expf(sc - ma);
                        sa += w;
                        oa0 = fmaf(w, v0, oa0); oa1 = fmaf(w, v1, oa1);
                        oa2 = fmaf(w, v2, oa2); oa3 = fmaf(w, v3, oa3);
                    }
                }
                if (vb && kp >= ks_b && kp <= pos_b) {
                    float dot = wave32_sum(attn_dot2_f16(qhb0, ka, attn_dot2_f16(qhb1, kb, 0.0f)));
                    const int dist = pos_b - kp;
                    float rbias = 0.0f;
                    if (dist < rel_extent) {
                        const float rp = (lane < d_rel) ? rel_proj_t[static_cast<size_t>(dist) * d_rel + lane] : 0.0f;
                        rbias = __shfl(wave16_sum(rb_lane * rp), 0, 32);
                    }
                    const float sc = dot + rbias;
                    if (sc > mb) {
                        const float eo = (sb > 0.0f) ? __expf(mb - sc) : 0.0f;
                        sb = sb * eo + 1.0f;
                        ob0 = fmaf(ob0, eo, v0); ob1 = fmaf(ob1, eo, v1);
                        ob2 = fmaf(ob2, eo, v2); ob3 = fmaf(ob3, eo, v3);
                        mb = sc;
                    } else {
                        const float w = __expf(sc - mb);
                        sb += w;
                        ob0 = fmaf(w, v0, ob0); ob1 = fmaf(w, v1, ob1);
                        ob2 = fmaf(w, v2, ob2); ob3 = fmaf(w, v3, ob3);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (va) {
        float* da = split_scratch + ((static_cast<size_t>(ta) * n_head + h) * n_split + sp) * stride;
        if (lane == 0) { da[0] = ma; da[1] = sa; }
        da[2 + d0 + 0] = oa0; da[2 + d0 + 1] = oa1; da[2 + d0 + 2] = oa2; da[2 + d0 + 3] = oa3;
    }
    if (vb) {
        float* db = split_scratch + ((static_cast<size_t>(tb) * n_head + h) * n_split + sp) * stride;
        if (lane == 0) { db[0] = mb; db[1] = sb; }
        db[2 + d0 + 0] = ob0; db[2 + d0 + 1] = ob1; db[2 + d0 + 2] = ob2; db[2 + d0 + 3] = ob3;
    }
}

// Split-KV Pass 2: Grid (n_head, B), Block 32 -> merge n_split partials + fuse sigmoid(gate_a)
__global__ void __launch_bounds__(32) k_attn_decode_split_p2(
    const float* __restrict__ split_scratch,
    const float* __restrict__ gate_a,
    float* __restrict__ out,
    int B, int n_head, int head_dim, int n_split) {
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
    const float* gate_h = gate_a + (static_cast<size_t>(b) * n_head + h) * head_dim;
    const float4 gv = *reinterpret_cast<const float4*>(gate_h + d0);
    const float s0 = 1.0f / (1.0f + __expf(-gv.x));
    const float s1 = 1.0f / (1.0f + __expf(-gv.y));
    const float s2 = 1.0f / (1.0f + __expf(-gv.z));
    const float s3 = 1.0f / (1.0f + __expf(-gv.w));
    float* out_h = out + (static_cast<size_t>(b) * n_head + h) * head_dim;
    *reinterpret_cast<float4*>(out_h + d0) = make_float4(
        (o0 * inv) * s0, (o1 * inv) * s1, (o2 * inv) * s2, (o3 * inv) * s3);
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
    const int n_grp = 2; // 128 / 64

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
        const float4 gv = *reinterpret_cast<const float4*>(gate_a + (static_cast<size_t>(t) * n_head + h) * 128 + d0);
        const float s0 = 1.0f / (1.0f + __expf(-gv.x));
        const float s1 = 1.0f / (1.0f + __expf(-gv.y));
        const float s2 = 1.0f / (1.0f + __expf(-gv.z));
        const float s3 = 1.0f / (1.0f + __expf(-gv.w));
        *reinterpret_cast<float4*>(out + (static_cast<size_t>(t) * n_head + h) * 128 + d0) = make_float4(
            (o0 * inv) * s0, (o1 * inv) * s1, (o2 * inv) * s2, (o3 * inv) * s3);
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
    int is_swa, int kv_fmt, int chunk_shift) {
#if TKI_ATTN_HAS_WMMA
    const int h = blockIdx.x;
    const int t0 = blockIdx.y * 16;
    if (h >= n_head || t0 >= T) return;

    const int lane = threadIdx.x;
    const int l16 = lane & 15;
    const int hi = lane >> 4;  // 0 or 1
    const int kvh = h / (n_head / n_kv);
    const int n_q = (T - t0) < 16 ? (T - t0) : 16;
    const float attn_scale = 0.08838834764831845f; // 1 / sqrt(128)
    const int fmt = is_swa ? TKI_KV_F16 : kv_fmt;
    const int n_grp = 2; // 128 / 64

    // Cache Q[16, 128] in 8 register fragments (pre-scaled by attn_scale!)
    tki_fa_f16x16 q_frag[8];
    if (l16 < n_q) {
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

    // Small LDS tables (total ~7.5 KB): s_r[16][16], s_pos[16], s_p[16][24], s_vt[128][24]
    __shared__ float    s_r[16][16];
    __shared__ int32_t  s_pos[16];
    __shared__ _Float16 s_p[16][24];
    __shared__ _Float16 s_vt[128][24];

    if (lane < 16) {
        s_pos[lane] = (lane < n_q) ? (pos_dev ? pos_dev[t0 + lane] : (pos0 + t0 + lane)) : 0;
    }
    for (int idx = lane; idx < 256; idx += 32) {
        const int ql = idx >> 4;
        const int rl = idx & 15;
        s_r[ql][rl] = (ql < n_q && rl < d_rel)
            ? r[(static_cast<size_t>(t0 + ql) * n_head + h) * d_rel + rl]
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
        m_max[i] = (ql < n_q) ? sinks[static_cast<size_t>(t0 + ql) * n_head + h] : -1e30f;
        l_sum[i] = 1.0f;
        o_acc[i] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    for (int kp0 = k_start_tile; kp0 <= pos_last; kp0 += 16) {
        const int n_k = (pos_last - kp0 + 1 < 16) ? (pos_last - kp0 + 1) : 16;

        // 1. Load K[n_k, 128] into k_frag[8] (l16 = k_loc) and V[n_k, 128] transposed into s_vt[128][24]!
        // IMPORTANT: v_wmma MUST execute with all 32 lanes converged (outside any l16 < n_k branch)!
        tki_fa_f16x16 k_frag[8];
        if (l16 < n_k) {
            const int kp = kp0 + l16;
            const size_t row = phys_row_of(kp, kv_cap, is_swa, page_table, chunk_shift);
            const size_t base = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 128u;
            if (fmt == TKI_KV_INT8 && k_scale != nullptr && v_scale != nullptr) {
                const size_t sbase = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * n_grp;
                const float ksc0 = __half2float(static_cast<const __half*>(k_scale)[sbase + 0]);
                const float ksc1 = __half2float(static_cast<const __half*>(k_scale)[sbase + 1]);
                const float vsc0 = __half2float(static_cast<const __half*>(v_scale)[sbase + 0]);
                const float vsc1 = __half2float(static_cast<const __half*>(v_scale)[sbase + 1]);
                const uint4* kp_u4 = reinterpret_cast<const uint4*>(static_cast<const int8_t*>(k_buf) + base);
                const uint4* vp_u4 = reinterpret_cast<const uint4*>(static_cast<const int8_t*>(v_buf) + base);
#pragma unroll
                for (int db = 0; db < 8; ++db) {
                    const float ksc = (db < 4) ? ksc0 : ksc1;
                    const float vsc = (db < 4) ? vsc0 : vsc1;
                    const uint4 kv = kp_u4[db];
                    const uint32_t kw[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t u = kw[w];
                        k_frag[db][w * 4 + 0] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u & 0xFFu)) * ksc);
                        k_frag[db][w * 4 + 1] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)) * ksc);
                        k_frag[db][w * 4 + 2] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)) * ksc);
                        k_frag[db][w * 4 + 3] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u >> 24)) * ksc);
                    }
                    if (hi == 0) {
                        const uint4 vv = vp_u4[db];
                        const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint32_t u = vw[w];
                            s_vt[db * 16 + w * 4 + 0][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u & 0xFFu)) * vsc);
                            s_vt[db * 16 + w * 4 + 1][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)) * vsc);
                            s_vt[db * 16 + w * 4 + 2][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)) * vsc);
                            s_vt[db * 16 + w * 4 + 3][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u >> 24)) * vsc);
                        }
                    }
                }
            } else if (fmt == TKI_KV_Q4 && k_scale != nullptr && v_scale != nullptr) {
                const size_t sbase = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * n_grp;
                const float ksc0 = __half2float(static_cast<const __half*>(k_scale)[sbase + 0]);
                const float ksc1 = __half2float(static_cast<const __half*>(k_scale)[sbase + 1]);
                const float vsc0 = __half2float(static_cast<const __half*>(v_scale)[sbase + 0]);
                const float vsc1 = __half2float(static_cast<const __half*>(v_scale)[sbase + 1]);
                const uint2* kp_u2 = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(k_buf) + (base >> 1));
                const uint2* vp_u2 = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(v_buf) + (base >> 1));
#pragma unroll
                for (int db = 0; db < 8; ++db) {
                    const float ksc = (db < 4) ? ksc0 : ksc1;
                    const float vsc = (db < 4) ? vsc0 : vsc1;
                    const uint2 kv = kp_u2[db];
                    const uint32_t kw[2] = {kv.x, kv.y};
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const uint32_t u = kw[w];
#pragma unroll
                        for (int n = 0; n < 8; ++n) {
                            k_frag[db][w * 8 + n] = static_cast<_Float16>(static_cast<float>(static_cast<int>((u >> (n * 4)) & 0x0Fu) - 8) * ksc);
                        }
                    }
                    if (hi == 0) {
                        const uint2 vv = vp_u2[db];
                        const uint32_t vw[2] = {vv.x, vv.y};
#pragma unroll
                        for (int w = 0; w < 2; ++w) {
                            const uint32_t u = vw[w];
#pragma unroll
                            for (int n = 0; n < 8; ++n) {
                                s_vt[db * 16 + w * 8 + n][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int>((u >> (n * 4)) & 0x0Fu) - 8) * vsc);
                            }
                        }
                    }
                }
            } else {
                const _Float16* kp_h = static_cast<const _Float16*>(k_buf) + base;
                const _Float16* vp_h = static_cast<const _Float16*>(v_buf) + base;
#pragma unroll
                for (int db = 0; db < 8; ++db) {
                    __builtin_memcpy(&k_frag[db], kp_h + db * 16, sizeof(k_frag[db]));
                    if (hi == 0) {
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            s_vt[db * 16 + j][l16] = vp_h[db * 16 + j];
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    k_frag[db][j] = static_cast<_Float16>(0.0f);
                    if (hi == 0) s_vt[db * 16 + j][l16] = static_cast<_Float16>(0.0f);
                }
            }
        }
        tki_fa_f32x8 s_acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_frag[db], k_frag[db], s_acc);
        }

        // 2. Add RelPos bias + causal/SWA mask + row-wise online softmax over l16=0..15!
        const int kp = kp0 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ql = 2 * i + hi;
            const int qpos = s_pos[ql];
            const int k_start_me = is_swa ? max(0, qpos - swa_win + 1) : 0;
            float sc = -1e30f;
            if (ql < n_q && l16 < n_k && kp >= k_start_me && kp <= qpos) {
                sc = s_acc[i];
                const int dist = qpos - kp;
                if (dist < rel_extent) {
                    const float* rp = rel_proj_t + static_cast<size_t>(dist) * d_rel;
                    float rb = 0.0f;
#pragma unroll
                    for (int d = 0; d < 16; ++d) rb = fmaf(s_r[ql][d], rp[d], rb);
                    sc += rb;
                }
            }
            const float tmax = wave16_max(sc);
            const float nmax = fmaxf(m_max[i], tmax);
            const float alpha = __expf(m_max[i] - nmax);
            const float p = (sc > -1e29f) ? __expf(sc - nmax) : 0.0f;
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
            __builtin_memcpy(&vf, &s_vt[db * 16 + l16][0], sizeof(vf));
            o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, vf, o_acc[db]);
        }
    }

    // 4. Final normalize + sigmoid(gate_a) + store!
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
#else
    (void)q; (void)r; (void)sinks; (void)gate_a; (void)rel_proj_t;
    (void)k_buf; (void)v_buf; (void)k_scale; (void)v_scale; (void)page_table;
    (void)out; (void)pos_dev; (void)pos0; (void)T; (void)n_head; (void)n_kv;
    (void)d_rel; (void)rel_extent; (void)swa_win; (void)kv_cap;
    (void)is_swa; (void)kv_fmt; (void)chunk_shift;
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
        hipLaunchKernelGGL(k_attn_decode_gqa3_split_p1, g1, dim3(96), 0, s,
                           q, r, sinks, rel_proj_t, slots_dev, split_scratch,
                           B, n_head, n_kv, d_rel, rel_extent, swa_win,
                           is_swa, kv_fmt, chunk_shift, n_split);
    } else {
        dim3 g1(static_cast<unsigned>(n_head), static_cast<unsigned>(n_split), static_cast<unsigned>(B));
        hipLaunchKernelGGL(k_attn_decode_split_p1, g1, dim3(32), 0, s,
                           q, r, sinks, rel_proj_t, slots_dev, split_scratch,
                           B, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win,
                           is_swa, kv_fmt, chunk_shift, n_split);
    }
    dim3 g2(static_cast<unsigned>(n_head), static_cast<unsigned>(B));
    hipLaunchKernelGGL(k_attn_decode_split_p2, g2, dim3(32), 0, s,
                       split_scratch, gate_a, out, B, n_head, head_dim, n_split);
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
        hipLaunchKernelGGL(k_attn_prefill_wmma_128, grid, dim3(32), 0, s,
                           q, r, sinks, gate_a, rel_proj_t,
                           k_buf, v_buf, k_scale, v_scale, page_table, out,
                           pos_dev, 0, T, n_head, n_kv, d_rel, rel_extent, swa_win, kv_cap,
                           is_swa, kv_fmt, chunk_shift);
        return static_cast<int>(hipGetLastError());
    }
    if (head_dim == 128 && n_head == n_kv * 3 && split_scratch != nullptr && n_split >= 1) {
        dim3 g1(static_cast<unsigned>(n_kv), static_cast<unsigned>(n_split),
                static_cast<unsigned>((T + 7) / 8));
        hipLaunchKernelGGL(k_attn_verify_gqa3_split_p1, g1, dim3(384), 0, s,
                           q, r, sinks, rel_proj_t,
                           k_buf, v_buf, k_scale, v_scale, page_table, split_scratch,
                           pos_dev, 0, T, n_head, n_kv, d_rel, rel_extent, swa_win, kv_cap,
                           is_swa, kv_fmt, chunk_shift, n_split);
        dim3 g2(static_cast<unsigned>(n_head), static_cast<unsigned>(T));
        hipLaunchKernelGGL(k_attn_decode_split_p2, g2, dim3(32), 0, s,
                           split_scratch, gate_a, out, T, n_head, head_dim, n_split);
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

}  // extern "C"
