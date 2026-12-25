// include/talus_kv_codec.cuh - Shared Wave32 HIP KV-cache quantization & RHT codec for all Talus engines.
//
// Single source of truth for KV formats across pure-Rust engines (inkling2/neutrino2, nemochonk,
// gemma4, qwen4exp). Provides zero-LDS in-register 128-point Randomized Walsh-Hadamard Transform
// (RHT) + RMS-scaled optimal Gaussian Lloyd-Max 4-bit (3.36 eff bits) & 2-bit (1.54 eff bits)
// codecs so rotated attention runs natively in the rotated basis with exact Q*K^T invariance
// and a single inverse RHT on the output vector.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

// Canonical KV format IDs (kept in sync with talus_inkling2_kernels.h and Rust ffi/config).
#define TKV_FMT_F16       0
#define TKV_FMT_INT8      1
#define TKV_FMT_Q4        2
#define TKV_FMT_RHT_K4V4  3
#define TKV_FMT_RHT_K4V2  4
#define TKV_FMT_RHT_K2V2  5

namespace talus::kv {

constexpr uint32_t kRhtSeedQK = 0x5A3Cu;
constexpr uint32_t kRhtSeedVO = 0xA5C3u;
constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)

// Exact 16-level symmetric Lloyd-Max optimal quantizer centroids for N(0, 1) (Max 1960, MSE=0.009497).
// Decision boundaries are exact midpoints between adjacent centroids; RMS-scaled RHT activations
// match N(0, 1) closely, giving ~3.36 effective bits (vs 3.15 for uniform amax INT4).
static __device__ __constant__ float kLm4Centroids[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9424f, -0.6568f, -0.3881f, -0.1284f,
    +0.1284f, +0.3881f, +0.6568f, +0.9424f,
    +1.2562f, +1.6180f, +2.0690f, +2.7326f,
};

// Exact 4-level symmetric Lloyd-Max optimal quantizer centroids for N(0, 1) (Max 1960, MSE=0.1175).
// Midpoint threshold on |u| is 0.9816f -> 2-comparison branchless encode & decode!
constexpr float kLm2Inner = 0.4528f;
constexpr float kLm2Outer = 1.5104f;
constexpr float kLm2Thresh = 0.9816f;

__host__ __device__ __forceinline__ bool is_rht_format(int fmt) {
    return fmt == TKV_FMT_RHT_K4V4 || fmt == TKV_FMT_RHT_K4V2 || fmt == TKV_FMT_RHT_K2V2;
}

__host__ __device__ __forceinline__ bool has_scales(int fmt) {
    return fmt == TKV_FMT_INT8 || fmt == TKV_FMT_Q4 ||
           fmt == TKV_FMT_RHT_K4V4 || fmt == TKV_FMT_RHT_K4V2 || fmt == TKV_FMT_RHT_K2V2;
}

__device__ __forceinline__ float rht_sign(uint32_t d, uint32_t seed) {
    return (__popc((d ^ seed) * 0x9E3779B9u) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float wave16_sum_f(float v) {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

__device__ __forceinline__ float wave16_max_f(float v) {
    v = fmaxf(v, __shfl_xor(v, 8, 16));
    v = fmaxf(v, __shfl_xor(v, 4, 16));
    v = fmaxf(v, __shfl_xor(v, 2, 16));
    v = fmaxf(v, __shfl_xor(v, 1, 16));
    return v;
}

// Zero-LDS in-register 128-point normalized FWHT across a Wave32 (4 elements/lane at d0 = lane*4).
__device__ __forceinline__ void fwht128_wave32(float& v0, float& v1, float& v2, float& v3, int lane) {
    // Stride 1 & 2 in registers
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    // Strides 1, 2, 4, 8, 16 across 32 lanes (total 4 * 32 = 128)
#pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        const bool hi = (lane & delta) != 0;
        const float p0 = __shfl_xor(v0, delta, 32);
        const float p1 = __shfl_xor(v1, delta, 32);
        const float p2 = __shfl_xor(v2, delta, 32);
        const float p3 = __shfl_xor(v3, delta, 32);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

// Forward Randomized Hadamard Transform: y = H_128 * diag(s) * x (orthogonal: ||y|| == ||x||).
__device__ __forceinline__ void rht128_fwd(float& v0, float& v1, float& v2, float& v3,
                                           int lane, uint32_t seed) {
    const uint32_t d0 = static_cast<uint32_t>(lane * 4);
    v0 *= rht_sign(d0 + 0u, seed);
    v1 *= rht_sign(d0 + 1u, seed);
    v2 *= rht_sign(d0 + 2u, seed);
    v3 *= rht_sign(d0 + 3u, seed);
    fwht128_wave32(v0, v1, v2, v3, lane);
}

// Inverse Randomized Hadamard Transform: x = diag(s) * H_128 * y (exact inverse of rht128_fwd).
__device__ __forceinline__ void rht128_inv(float& v0, float& v1, float& v2, float& v3,
                                           int lane, uint32_t seed) {
    fwht128_wave32(v0, v1, v2, v3, lane);
    const uint32_t d0 = static_cast<uint32_t>(lane * 4);
    v0 *= rht_sign(d0 + 0u, seed);
    v1 *= rht_sign(d0 + 1u, seed);
    v2 *= rht_sign(d0 + 2u, seed);
    v3 *= rht_sign(d0 + 3u, seed);
}

// Quantize unit-RMS scalar u into 4-bit Lloyd-Max index [0..15] via 3-step binary search.
__device__ __forceinline__ uint8_t lm4_quant(float u) {
    const float a = fabsf(u);
    int k;
    if (a < 1.0993f) {
        if (a < 0.52245f) {
            k = (a < 0.25825f) ? 0 : 1;
        } else {
            k = (a < 0.7996f) ? 2 : 3;
        }
    } else {
        if (a < 1.8435f) {
            k = (a < 1.4371f) ? 4 : 5;
        } else {
            k = (a < 2.4008f) ? 6 : 7;
        }
    }
    return static_cast<uint8_t>((u >= 0.0f) ? (8 + k) : (7 - k));
}

__device__ __forceinline__ float lm4_dequant(uint8_t idx) {
    return kLm4Centroids[idx & 0x0Fu];
}

// Quantize unit-RMS scalar u into 2-bit Lloyd-Max index [0..3].
__device__ __forceinline__ uint8_t lm2_quant(float u) {
    const bool pos = (u >= 0.0f);
    const bool outer = (fabsf(u) >= kLm2Thresh);
    return static_cast<uint8_t>(pos ? (outer ? 3u : 2u) : (outer ? 0u : 1u));
}

__device__ __forceinline__ float lm2_dequant(uint8_t idx) {
    const uint32_t i = idx & 3u;
    const float mag = (i == 0u || i == 3u) ? kLm2Outer : kLm2Inner;
    return (i >= 2u) ? mag : -mag;
}

// Store one [head_dim] vector (per head kh, 32 lanes, head_dim == 128 -> 4 elems/lane)
// into F16, INT8 (g64), Q4 (g64), RHT-K4V4 (Lloyd-Max 4-bit), RHT-K4V2, or RHT-K2V2.
__device__ __forceinline__ void store_vec_head(
    const float* __restrict__ src,
    void* __restrict__ dst_buf,
    void* __restrict__ dst_scale,
    size_t row, int kh, int n_kv, int head_dim, int kv_fmt, int lane, bool is_v) {
    const size_t base = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
    const int d0 = lane * 4;
    const int grp = lane >> 4;
    const int n_grp = head_dim >> 6;

    if (kv_fmt == TKV_FMT_INT8 && dst_scale != nullptr) {
        float v0 = src[d0 + 0], v1 = src[d0 + 1], v2 = src[d0 + 2], v3 = src[d0 + 3];
        float amax = wave16_max_f(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int8_t* out_q = static_cast<int8_t*>(dst_buf) + base + d0;
        out_q[0] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v0 * inv))));
        out_q[1] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v1 * inv))));
        out_q[2] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v2 * inv))));
        out_q[3] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, v3 * inv))));
        if ((lane & 15) == 0) {
            const size_t sidx = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kh)) * static_cast<size_t>(n_grp) + grp;
            static_cast<__half*>(dst_scale)[sidx] = __float2half(sc);
        }
    } else if (kv_fmt == TKV_FMT_Q4 && dst_scale != nullptr) {
        float v0 = src[d0 + 0], v1 = src[d0 + 1], v2 = src[d0 + 2], v3 = src[d0 + 3];
        float amax = wave16_max_f(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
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
            const size_t sidx = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kh)) * static_cast<size_t>(n_grp) + grp;
            static_cast<__half*>(dst_scale)[sidx] = __float2half(sc);
        }
    } else if (is_rht_format(kv_fmt) && head_dim == 128 && dst_scale != nullptr) {
        float v0 = src[d0 + 0], v1 = src[d0 + 1], v2 = src[d0 + 2], v3 = src[d0 + 3];
        rht128_fwd(v0, v1, v2, v3, lane, is_v ? kRhtSeedVO : kRhtSeedQK);
        // RMS per 64-element group (16 lanes x 4 elems = 64) maps rotated Gaussian onto N(0, 1)!
        const float ss = wave16_sum_f(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        const float rms = sqrtf(ss * (1.0f / 64.0f));
        const float inv = (rms > 1e-8f) ? (1.0f / rms) : 0.0f;
        const bool use_2bit = (kv_fmt == TKV_FMT_RHT_K2V2) || (is_v && kv_fmt == TKV_FMT_RHT_K4V2);
        if (use_2bit) {
            const uint8_t q0 = lm2_quant(v0 * inv);
            const uint8_t q1 = lm2_quant(v1 * inv);
            const uint8_t q2 = lm2_quant(v2 * inv);
            const uint8_t q3 = lm2_quant(v3 * inv);
            uint8_t* out_q = static_cast<uint8_t*>(dst_buf) + (base >> 2) + lane;
            out_q[0] = static_cast<uint8_t>(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
        } else {
            const uint8_t q0 = lm4_quant(v0 * inv);
            const uint8_t q1 = lm4_quant(v1 * inv);
            const uint8_t q2 = lm4_quant(v2 * inv);
            const uint8_t q3 = lm4_quant(v3 * inv);
            uint8_t* out_q = static_cast<uint8_t*>(dst_buf) + (base >> 1) + (d0 >> 1);
            out_q[0] = static_cast<uint8_t>((q0 & 0x0Fu) | (q1 << 4));
            out_q[1] = static_cast<uint8_t>((q2 & 0x0Fu) | (q3 << 4));
        }
        if ((lane & 15) == 0) {
            const size_t sidx = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kh)) * 2u + grp;
            static_cast<__half*>(dst_scale)[sidx] = __float2half(rms);
        }
    } else {
        __half* out_h = static_cast<__half*>(dst_buf) + base;
        for (int j = lane; j < head_dim; j += 32) {
            out_h[j] = __float2half(src[j]);
        }
    }
}

// Helper: decode 4 values from one buffer (either K or V) into floats.
__device__ __forceinline__ void load_vec4_f32(
    const void* __restrict__ buf, const void* __restrict__ scale,
    size_t base, size_t sidx, int fmt, bool is_v, int d0,
    float& o0, float& o1, float& o2, float& o3) {
    if (fmt == TKV_FMT_INT8 && scale != nullptr) {
        const float sc = __half2float(static_cast<const __half*>(scale)[sidx]);
        const char4 q = *reinterpret_cast<const char4*>(static_cast<const int8_t*>(buf) + base + d0);
        o0 = static_cast<float>(q.x) * sc; o1 = static_cast<float>(q.y) * sc;
        o2 = static_cast<float>(q.z) * sc; o3 = static_cast<float>(q.w) * sc;
    } else if (fmt == TKV_FMT_Q4 && scale != nullptr) {
        const float sc = __half2float(static_cast<const __half*>(scale)[sidx]);
        const size_t bq = (base >> 1) + (static_cast<size_t>(d0) >> 1);
        const uint8_t p0 = static_cast<const uint8_t*>(buf)[bq + 0];
        const uint8_t p1 = static_cast<const uint8_t*>(buf)[bq + 1];
        o0 = static_cast<float>(static_cast<int>(p0 & 0x0Fu) - 8) * sc;
        o1 = static_cast<float>(static_cast<int>(p0 >> 4) - 8) * sc;
        o2 = static_cast<float>(static_cast<int>(p1 & 0x0Fu) - 8) * sc;
        o3 = static_cast<float>(static_cast<int>(p1 >> 4) - 8) * sc;
    } else if (is_rht_format(fmt) && scale != nullptr) {
        const float sc = __half2float(static_cast<const __half*>(scale)[sidx]);
        const bool use_2bit = (fmt == TKV_FMT_RHT_K2V2) || (is_v && fmt == TKV_FMT_RHT_K4V2);
        if (use_2bit) {
            const uint8_t b = static_cast<const uint8_t*>(buf)[(base >> 2) + (static_cast<size_t>(d0) >> 2)];
            o0 = lm2_dequant(b & 3u) * sc;
            o1 = lm2_dequant((b >> 2) & 3u) * sc;
            o2 = lm2_dequant((b >> 4) & 3u) * sc;
            o3 = lm2_dequant(b >> 6) * sc;
        } else {
            const size_t bq = (base >> 1) + (static_cast<size_t>(d0) >> 1);
            const uint8_t p0 = static_cast<const uint8_t*>(buf)[bq + 0];
            const uint8_t p1 = static_cast<const uint8_t*>(buf)[bq + 1];
            o0 = lm4_dequant(p0 & 0x0Fu) * sc;
            o1 = lm4_dequant(p0 >> 4) * sc;
            o2 = lm4_dequant(p1 & 0x0Fu) * sc;
            o3 = lm4_dequant(p1 >> 4) * sc;
        }
    } else {
        const uint2 h2 = *reinterpret_cast<const uint2*>(static_cast<const __half*>(buf) + base + d0);
        const __half2 a = *reinterpret_cast<const __half2*>(&h2.x);
        const __half2 b = *reinterpret_cast<const __half2*>(&h2.y);
        o0 = __low2float(a); o1 = __high2float(a);
        o2 = __low2float(b); o3 = __high2float(b);
    }
}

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
    const size_t sidx = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * static_cast<size_t>(n_grp) + grp;
    load_vec4_f32(k_buf, k_scale, base, sidx, fmt, false, d0, k0, k1, k2, k3);
    load_vec4_f32(v_buf, v_scale, base, sidx, fmt, true, d0, v0, v1, v2, v3);
}

// Cooperatively load 4 K and 4 V elements (head_dim == 128) into FP16 LDS [j][l*4..l*4+3].
__device__ __forceinline__ void load_kv4_lds128(
    const void* __restrict__ k_buf, const void* __restrict__ v_buf,
    const void* __restrict__ k_scale, const void* __restrict__ v_scale,
    size_t row, int kvh, int n_kv, int fmt, int l,
    __half* dst_k4, __half* dst_v4) {
    if (fmt == TKV_FMT_F16 || k_scale == nullptr || v_scale == nullptr) {
        const size_t base = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 128u + static_cast<size_t>(l) * 4u;
        *reinterpret_cast<uint2*>(dst_k4) = *reinterpret_cast<const uint2*>(static_cast<const __half*>(k_buf) + base);
        *reinterpret_cast<uint2*>(dst_v4) = *reinterpret_cast<const uint2*>(static_cast<const __half*>(v_buf) + base);
        return;
    }
    float k0, k1, k2, k3, v0, v1, v2, v3;
    load_kv4_f32(k_buf, v_buf, k_scale, v_scale, row, kvh, n_kv, 128, fmt, l,
                 k0, k1, k2, k3, v0, v1, v2, v3);
    dst_k4[0] = __float2half(k0); dst_k4[1] = __float2half(k1);
    dst_k4[2] = __float2half(k2); dst_k4[3] = __float2half(k3);
    dst_v4[0] = __float2half(v0); dst_v4[1] = __float2half(v1);
    dst_v4[2] = __float2half(v2); dst_v4[3] = __float2half(v3);
}

// Streaming single-block (16-element) K unpack for zero-spill WMMA prefill (compile-time FMT).
template <int FMT, typename FragT>
__device__ __forceinline__ void load_block16_wmma_k(
    const void* __restrict__ buf, float sc0, float sc1,
    size_t base, int db, FragT& kf) {
    const float sc = (db < 4) ? sc0 : sc1;
    if constexpr (FMT == TKV_FMT_INT8) {
        const uint4 v = reinterpret_cast<const uint4*>(static_cast<const int8_t*>(buf) + base)[db];
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = w[j];
            kf[j * 4 + 0] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u & 0xFFu)) * sc);
            kf[j * 4 + 1] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)) * sc);
            kf[j * 4 + 2] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)) * sc);
            kf[j * 4 + 3] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u >> 24)) * sc);
        }
    } else if constexpr (FMT == TKV_FMT_Q4) {
        const uint2 v = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(buf) + (base >> 1))[db];
        const uint32_t w[2] = {v.x, v.y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t u = w[j];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                kf[j * 8 + n] = static_cast<_Float16>(static_cast<float>(static_cast<int>((u >> (n * 4)) & 0x0Fu) - 8) * sc);
            }
        }
    } else if constexpr (FMT == TKV_FMT_RHT_K2V2) {
        const uint32_t u = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(buf) + (base >> 2))[db];
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            kf[n] = static_cast<_Float16>(lm2_dequant((u >> (n * 2)) & 3u) * sc);
        }
    } else if constexpr (FMT == TKV_FMT_RHT_K4V4 || FMT == TKV_FMT_RHT_K4V2) {
        const uint2 v = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(buf) + (base >> 1))[db];
        const uint32_t w[2] = {v.x, v.y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t u = w[j];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                kf[j * 8 + n] = static_cast<_Float16>(lm4_dequant((u >> (n * 4)) & 0x0Fu) * sc);
            }
        }
    } else {
        const _Float16* ph = static_cast<const _Float16*>(buf) + base + db * 16;
        __builtin_memcpy(&kf, ph, 32);
    }
}

template <int FMT>
__device__ __forceinline__ void load_row128_wmma_v_t(
    const void* __restrict__ buf, const void* __restrict__ scale,
    size_t row, int kvh, int n_kv, int l16,
    _Float16 (&s_vt)[128][24]) {
    const size_t base = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 128u;
    const size_t sbase = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 2u;
    if constexpr (FMT == TKV_FMT_INT8) {
        const float sc0 = __half2float(static_cast<const __half*>(scale)[sbase + 0]);
        const float sc1 = __half2float(static_cast<const __half*>(scale)[sbase + 1]);
        const uint4* p4 = reinterpret_cast<const uint4*>(static_cast<const int8_t*>(buf) + base);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            const float sc = (db < 4) ? sc0 : sc1;
            const uint4 v = p4[db];
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u = w[j];
                s_vt[db * 16 + j * 4 + 0][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u & 0xFFu)) * sc);
                s_vt[db * 16 + j * 4 + 1][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)) * sc);
                s_vt[db * 16 + j * 4 + 2][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)) * sc);
                s_vt[db * 16 + j * 4 + 3][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u >> 24)) * sc);
            }
        }
    } else if constexpr (FMT == TKV_FMT_Q4) {
        const float sc0 = __half2float(static_cast<const __half*>(scale)[sbase + 0]);
        const float sc1 = __half2float(static_cast<const __half*>(scale)[sbase + 1]);
        const uint2* p2 = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(buf) + (base >> 1));
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            const float sc = (db < 4) ? sc0 : sc1;
            const uint2 v = p2[db];
            const uint32_t w[2] = {v.x, v.y};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t u = w[j];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    s_vt[db * 16 + j * 8 + n][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int>((u >> (n * 4)) & 0x0Fu) - 8) * sc);
                }
            }
        }
    } else if constexpr (FMT == TKV_FMT_RHT_K4V2 || FMT == TKV_FMT_RHT_K2V2) {
        const float sc0 = __half2float(static_cast<const __half*>(scale)[sbase + 0]);
        const float sc1 = __half2float(static_cast<const __half*>(scale)[sbase + 1]);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(buf) + (base >> 2));
#pragma unroll 1
        for (int db = 0; db < 8; ++db) {
            const float sc = (db < 4) ? sc0 : sc1;
            const uint32_t u = p1[db];
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                s_vt[db * 16 + n][l16] = static_cast<_Float16>(lm2_dequant((u >> (n * 2)) & 3u) * sc);
            }
        }
    } else if constexpr (FMT == TKV_FMT_RHT_K4V4) {
        const float sc0 = __half2float(static_cast<const __half*>(scale)[sbase + 0]);
        const float sc1 = __half2float(static_cast<const __half*>(scale)[sbase + 1]);
        const uint2* p2 = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(buf) + (base >> 1));
#pragma unroll 1
        for (int db = 0; db < 8; ++db) {
            const float sc = (db < 4) ? sc0 : sc1;
            const uint2 v = p2[db];
            const uint32_t w[2] = {v.x, v.y};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t u = w[j];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    s_vt[db * 16 + j * 8 + n][l16] = static_cast<_Float16>(lm4_dequant((u >> (n * 4)) & 0x0Fu) * sc);
                }
            }
        }
    } else {
        const _Float16* ph = static_cast<const _Float16*>(buf) + base;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                s_vt[db * 16 + j][l16] = ph[db * 16 + j];
            }
        }
    }
}

// Vectorized 16-element row unpack for WMMA prefill (128 elements per row, 8 blocks of 16).
template <typename FragT>
__device__ __forceinline__ void load_row128_wmma_k(
    const void* __restrict__ buf, const void* __restrict__ scale,
    size_t row, int kvh, int n_kv, int fmt,
    FragT (&k_frag)[8]) {
    const size_t base = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 128u;
    const size_t sbase = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 2u;
    if (fmt == TKV_FMT_INT8 && scale != nullptr) {
        const float sc0 = __half2float(static_cast<const __half*>(scale)[sbase + 0]);
        const float sc1 = __half2float(static_cast<const __half*>(scale)[sbase + 1]);
        const uint4* p4 = reinterpret_cast<const uint4*>(static_cast<const int8_t*>(buf) + base);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            const float sc = (db < 4) ? sc0 : sc1;
            const uint4 v = p4[db];
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u = w[j];
                k_frag[db][j * 4 + 0] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u & 0xFFu)) * sc);
                k_frag[db][j * 4 + 1] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)) * sc);
                k_frag[db][j * 4 + 2] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)) * sc);
                k_frag[db][j * 4 + 3] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u >> 24)) * sc);
            }
        }
    } else if (fmt == TKV_FMT_Q4 && scale != nullptr) {
        const float sc0 = __half2float(static_cast<const __half*>(scale)[sbase + 0]);
        const float sc1 = __half2float(static_cast<const __half*>(scale)[sbase + 1]);
        const uint2* p2 = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(buf) + (base >> 1));
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            const float sc = (db < 4) ? sc0 : sc1;
            const uint2 v = p2[db];
            const uint32_t w[2] = {v.x, v.y};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t u = w[j];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    k_frag[db][j * 8 + n] = static_cast<_Float16>(static_cast<float>(static_cast<int>((u >> (n * 4)) & 0x0Fu) - 8) * sc);
                }
            }
        }
    } else if (is_rht_format(fmt) && scale != nullptr) {
        const float sc0 = __half2float(static_cast<const __half*>(scale)[sbase + 0]);
        const float sc1 = __half2float(static_cast<const __half*>(scale)[sbase + 1]);
        if (fmt == TKV_FMT_RHT_K2V2) {
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(buf) + (base >> 2));
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                const float sc = (db < 4) ? sc0 : sc1;
                const uint32_t u = p1[db];
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    k_frag[db][n] = static_cast<_Float16>(lm2_dequant((u >> (n * 2)) & 3u) * sc);
                }
            }
        } else {
            const uint2* p2 = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(buf) + (base >> 1));
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                const float sc = (db < 4) ? sc0 : sc1;
                const uint2 v = p2[db];
                const uint32_t w[2] = {v.x, v.y};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t u = w[j];
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        k_frag[db][j * 8 + n] = static_cast<_Float16>(lm4_dequant((u >> (n * 4)) & 0x0Fu) * sc);
                    }
                }
            }
        }
    } else {
        const _Float16* ph = static_cast<const _Float16*>(buf) + base;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            __builtin_memcpy(&k_frag[db], ph + db * 16, 32);
        }
    }
}

__device__ __forceinline__ void load_row128_wmma_v(
    const void* __restrict__ buf, const void* __restrict__ scale,
    size_t row, int kvh, int n_kv, int fmt, int l16,
    _Float16 (&s_vt)[128][24]) {
    const size_t base = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 128u;
    const size_t sbase = (row * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * 2u;
    if (fmt == TKV_FMT_INT8 && scale != nullptr) {
        const float sc0 = __half2float(static_cast<const __half*>(scale)[sbase + 0]);
        const float sc1 = __half2float(static_cast<const __half*>(scale)[sbase + 1]);
        const uint4* p4 = reinterpret_cast<const uint4*>(static_cast<const int8_t*>(buf) + base);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            const float sc = (db < 4) ? sc0 : sc1;
            const uint4 v = p4[db];
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t u = w[j];
                s_vt[db * 16 + j * 4 + 0][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u & 0xFFu)) * sc);
                s_vt[db * 16 + j * 4 + 1][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)) * sc);
                s_vt[db * 16 + j * 4 + 2][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)) * sc);
                s_vt[db * 16 + j * 4 + 3][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(u >> 24)) * sc);
            }
        }
    } else if (fmt == TKV_FMT_Q4 && scale != nullptr) {
        const float sc0 = __half2float(static_cast<const __half*>(scale)[sbase + 0]);
        const float sc1 = __half2float(static_cast<const __half*>(scale)[sbase + 1]);
        const uint2* p2 = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(buf) + (base >> 1));
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            const float sc = (db < 4) ? sc0 : sc1;
            const uint2 v = p2[db];
            const uint32_t w[2] = {v.x, v.y};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t u = w[j];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    s_vt[db * 16 + j * 8 + n][l16] = static_cast<_Float16>(static_cast<float>(static_cast<int>((u >> (n * 4)) & 0x0Fu) - 8) * sc);
                }
            }
        }
    } else if (is_rht_format(fmt) && scale != nullptr) {
        const float sc0 = __half2float(static_cast<const __half*>(scale)[sbase + 0]);
        const float sc1 = __half2float(static_cast<const __half*>(scale)[sbase + 1]);
        if (fmt == TKV_FMT_RHT_K4V2 || fmt == TKV_FMT_RHT_K2V2) {
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(buf) + (base >> 2));
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                const float sc = (db < 4) ? sc0 : sc1;
                const uint32_t u = p1[db];
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    s_vt[db * 16 + n][l16] = static_cast<_Float16>(lm2_dequant((u >> (n * 2)) & 3u) * sc);
                }
            }
        } else {
            const uint2* p2 = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(buf) + (base >> 1));
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                const float sc = (db < 4) ? sc0 : sc1;
                const uint2 v = p2[db];
                const uint32_t w[2] = {v.x, v.y};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t u = w[j];
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        s_vt[db * 16 + j * 8 + n][l16] = static_cast<_Float16>(lm4_dequant((u >> (n * 4)) & 0x0Fu) * sc);
                    }
                }
            }
        }
    } else {
        const _Float16* ph = static_cast<const _Float16*>(buf) + base;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                s_vt[db * 16 + j][l16] = ph[db * 16 + j];
            }
        }
    }
}

}  // namespace talus::kv
