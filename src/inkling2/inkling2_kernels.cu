// src/inkling2/inkling2_kernels.cu - Inkling-2-Mini HIP kernels (AttnRes, Loop Ctrl, ShortConv, QKVR, MoE Route, SITU)
//
// Ported from Strata (`engine/src/inkling2/hip/ink_hip_ops.hip.h`, MIT License,
// Copyright (c) 2026 Niko1221 and the Strata contributors) for Talus's thin per-engine plugin ABI.
// SPDX-License-Identifier: MIT

#include "talus_inkling2_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// ============================================================================
// 1. Attention-Residual Depth Mix
// ============================================================================

__global__ void __launch_bounds__(256) k_attn_res_mix(
    tki_block_ptrs12_t bp,
    int n_blocks,
    const float* __restrict__ cur,
    const float* __restrict__ queries,
    float* __restrict__ out,
    int M, int n_queries, int D, float rms_eps) {
    const int q = blockIdx.x;
    const int m = blockIdx.y;
    if (q >= n_queries || m >= M) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n_states = n_blocks + 1;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const float* qv = queries + static_cast<size_t>(q) * D;
    const int d4 = D >> 2;
    const float4* qv4 = reinterpret_cast<const float4*>(qv);

    __shared__ float s_ss[8];
    __shared__ float s_dot[8];
    __shared__ float s_scores[16];
    __shared__ float s_inv_rms[16];

    for (int s = 0; s < n_states; ++s) {
        const float4* sv4 = reinterpret_cast<const float4*>(
            (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                           : (cur + static_cast<size_t>(m) * D));
        float ss = 0.0f;
        float dot = 0.0f;
        for (int i = tid; i < d4; i += 256) {
            const float4 x = sv4[i];
            const float4 q4 = qv4[i];
            ss  = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, ss))));
            dot = fmaf(x.x, q4.x, fmaf(x.y, q4.y, fmaf(x.z, q4.z, fmaf(x.w, q4.w, dot))));
        }
        ss = wave32_sum(ss);
        dot = wave32_sum(dot);
        if (lane == 0) { s_ss[wave] = ss; s_dot[wave] = dot; }
        __syncthreads();
        if (tid == 0) {
            float tss = 0.0f, tdot = 0.0f;
            for (int w = 0; w < 8; ++w) { tss += s_ss[w]; tdot += s_dot[w]; }
            const float ir = rsqrtf(tss / static_cast<float>(D) + rms_eps);
            s_inv_rms[s] = ir;
            s_scores[s] = tdot * ir * inv_sqrt_d;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < n_states; ++s) mx = fmaxf(mx, s_scores[s]);
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            s_scores[s] = __expf(s_scores[s] - mx);
            sum += s_scores[s];
        }
        const float inv = 1.0f / fmaxf(sum, 1e-30f);
        for (int s = 0; s < n_states; ++s) s_scores[s] = (s_scores[s] * inv) * s_inv_rms[s];
    }
    __syncthreads();

    float4* dst4 = reinterpret_cast<float4*>(out + (static_cast<size_t>(m) * n_queries + q) * D);
    for (int i = tid; i < d4; i += 256) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            const float4* sv4 = reinterpret_cast<const float4*>(
                (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                               : (cur + static_cast<size_t>(m) * D));
            const float4 x = sv4[i];
            const float w = s_scores[s];
            a0 = fmaf(w, x.x, a0); a1 = fmaf(w, x.y, a1);
            a2 = fmaf(w, x.z, a2); a3 = fmaf(w, x.w, a3);
        }
        dst4[i] = make_float4(a0, a1, a2, a3);
    }
}

__global__ void __launch_bounds__(256) k_attn_res_mix_norm_fused(
    tki_block_ptrs12_t bp,
    int n_blocks,
    const float* __restrict__ cur,
    const float* __restrict__ query,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int M, int D, float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n_states = n_blocks + 1;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const int d4 = D >> 2;
    const float4* qv4 = reinterpret_cast<const float4*>(query);

    __shared__ float s_ss[8];
    __shared__ float s_dot[8];
    __shared__ float s_scores[16];
    __shared__ float s_inv_rms[16];
    __shared__ float s_out_inv;

    for (int s = 0; s < n_states; ++s) {
        const float4* sv4 = reinterpret_cast<const float4*>(
            (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                           : (cur + static_cast<size_t>(m) * D));
        float ss = 0.0f, dot = 0.0f;
        for (int i = tid; i < d4; i += 256) {
            const float4 x = sv4[i];
            const float4 q4 = qv4[i];
            ss  = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, ss))));
            dot = fmaf(x.x, q4.x, fmaf(x.y, q4.y, fmaf(x.z, q4.z, fmaf(x.w, q4.w, dot))));
        }
        ss = wave32_sum(ss);
        dot = wave32_sum(dot);
        if (lane == 0) { s_ss[wave] = ss; s_dot[wave] = dot; }
        __syncthreads();
        if (tid == 0) {
            float tss = 0.0f, tdot = 0.0f;
            for (int w = 0; w < 8; ++w) { tss += s_ss[w]; tdot += s_dot[w]; }
            const float ir = rsqrtf(tss / static_cast<float>(D) + rms_eps);
            s_inv_rms[s] = ir;
            s_scores[s] = tdot * ir * inv_sqrt_d;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < n_states; ++s) mx = fmaxf(mx, s_scores[s]);
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            s_scores[s] = __expf(s_scores[s] - mx);
            sum += s_scores[s];
        }
        const float inv = 1.0f / fmaxf(sum, 1e-30f);
        for (int s = 0; s < n_states; ++s) s_scores[s] = (s_scores[s] * inv) * s_inv_rms[s];
    }
    __syncthreads();

    float4 reg[4];
    float oss = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i = tid + it * 256;
        if (i < d4) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int s = 0; s < n_states; ++s) {
                const float4* sv4 = reinterpret_cast<const float4*>(
                    (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                                   : (cur + static_cast<size_t>(m) * D));
                const float4 x = sv4[i];
                const float w = s_scores[s];
                a0 = fmaf(w, x.x, a0); a1 = fmaf(w, x.y, a1);
                a2 = fmaf(w, x.z, a2); a3 = fmaf(w, x.w, a3);
            }
            reg[it] = make_float4(a0, a1, a2, a3);
            oss = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, oss))));
        }
    }
    oss = wave32_sum(oss);
    if (lane == 0) s_ss[wave] = oss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_ss[w];
        s_out_inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float oinv = s_out_inv;
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    float4* dst4 = reinterpret_cast<float4*>(out + static_cast<size_t>(m) * D);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i = tid + it * 256;
        if (i < d4) {
            const float4 v = reg[it];
            const float4 ww = nw4[i];
            dst4[i] = make_float4(v.x * oinv * ww.x, v.y * oinv * ww.y,
                                  v.z * oinv * ww.z, v.w * oinv * ww.w);
        }
    }
}

template <int NQ>
__global__ void __launch_bounds__(256) k_attn_res_mix_multi(
    tki_block_ptrs12_t bp,
    int n_blocks,
    const float* __restrict__ cur,
    const float* __restrict__ queries,
    float* __restrict__ out,
    int M, int D, float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n_states = n_blocks + 1;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const int d4 = D >> 2;

    __shared__ float s_ss[8];
    __shared__ float s_dot[NQ][8];
    __shared__ float s_w[NQ][16];
    __shared__ float s_ir[16];

    for (int s = 0; s < n_states; ++s) {
        const float4* sv4 = reinterpret_cast<const float4*>(
            (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                           : (cur + static_cast<size_t>(m) * D));
        float ss = 0.0f;
        float dot[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) dot[q] = 0.0f;

        for (int i = tid; i < d4; i += 256) {
            const float4 x = sv4[i];
            ss = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, ss))));
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float4 q4 = reinterpret_cast<const float4*>(queries + static_cast<size_t>(q) * D)[i];
                dot[q] = fmaf(x.x, q4.x, fmaf(x.y, q4.y, fmaf(x.z, q4.z, fmaf(x.w, q4.w, dot[q]))));
            }
        }
        ss = wave32_sum(ss);
        if (lane == 0) s_ss[wave] = ss;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            dot[q] = wave32_sum(dot[q]);
            if (lane == 0) s_dot[q][wave] = dot[q];
        }
        __syncthreads();
        if (tid == 0) {
            float tss = 0.0f;
            for (int w = 0; w < 8; ++w) tss += s_ss[w];
            const float ir = rsqrtf(tss / static_cast<float>(D) + rms_eps);
            s_ir[s] = ir;
            for (int q = 0; q < NQ; ++q) {
                float td = 0.0f;
                for (int w = 0; w < 8; ++w) td += s_dot[q][w];
                s_w[q][s] = td * ir * inv_sqrt_d;
            }
        }
        __syncthreads();
    }

    if (tid < NQ) {
        const int q = tid;
        float mx = -1e30f;
        for (int s = 0; s < n_states; ++s) mx = fmaxf(mx, s_w[q][s]);
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            s_w[q][s] = __expf(s_w[q][s] - mx);
            sum += s_w[q][s];
        }
        const float inv = 1.0f / fmaxf(sum, 1e-30f);
        for (int s = 0; s < n_states; ++s) s_w[q][s] = (s_w[q][s] * inv) * s_ir[s];
    }
    __syncthreads();

    for (int i = tid; i < d4; i += 256) {
        float a0[NQ], a1[NQ], a2[NQ], a3[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) { a0[q] = 0.0f; a1[q] = 0.0f; a2[q] = 0.0f; a3[q] = 0.0f; }
        for (int s = 0; s < n_states; ++s) {
            const float4* sv4 = reinterpret_cast<const float4*>(
                (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                               : (cur + static_cast<size_t>(m) * D));
            const float4 x = sv4[i];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float w = s_w[q][s];
                a0[q] = fmaf(w, x.x, a0[q]); a1[q] = fmaf(w, x.y, a1[q]);
                a2[q] = fmaf(w, x.z, a2[q]); a3[q] = fmaf(w, x.w, a3[q]);
            }
        }
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            reinterpret_cast<float4*>(out + (static_cast<size_t>(m) * NQ + q) * D)[i] =
                make_float4(a0[q], a1[q], a2[q], a3[q]);
        }
    }
}

// Fused 3-query AttnRes writing directly into separate (out0, out1, out2) buffers,
// with optional per-branch RMSNorm (WITH_NORM=true) — eliminates deinterleave3 + 3x tk_rms_norm!
template <bool WITH_NORM>
__global__ void __launch_bounds__(256) k_attn_res_mix3(
    tki_block_ptrs12_t bp,
    int n_blocks,
    const float* __restrict__ cur,
    const float* __restrict__ queries,
    tki_mut_fptr3_t out_ptrs,
    tki_fptr3_t norm_w,
    int M, int D, float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n_states = n_blocks + 1;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const int d4 = D >> 2;

    __shared__ float s_ss[8];
    __shared__ float s_dot[3][8];
    __shared__ float s_w[3][16];
    __shared__ float s_ir[16];

    for (int s = 0; s < n_states; ++s) {
        const float4* sv4 = reinterpret_cast<const float4*>(
            (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                           : (cur + static_cast<size_t>(m) * D));
        float ss = 0.0f;
        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f;
        for (int i = tid; i < d4; i += 256) {
            const float4 x = sv4[i];
            ss = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, ss))));
            const float4 q0 = reinterpret_cast<const float4*>(queries)[i];
            const float4 q1 = reinterpret_cast<const float4*>(queries + D)[i];
            const float4 q2 = reinterpret_cast<const float4*>(queries + 2 * D)[i];
            dot0 = fmaf(x.x, q0.x, fmaf(x.y, q0.y, fmaf(x.z, q0.z, fmaf(x.w, q0.w, dot0))));
            dot1 = fmaf(x.x, q1.x, fmaf(x.y, q1.y, fmaf(x.z, q1.z, fmaf(x.w, q1.w, dot1))));
            dot2 = fmaf(x.x, q2.x, fmaf(x.y, q2.y, fmaf(x.z, q2.z, fmaf(x.w, q2.w, dot2))));
        }
        ss = wave32_sum(ss);
        dot0 = wave32_sum(dot0);
        dot1 = wave32_sum(dot1);
        dot2 = wave32_sum(dot2);
        if (lane == 0) {
            s_ss[wave] = ss;
            s_dot[0][wave] = dot0;
            s_dot[1][wave] = dot1;
            s_dot[2][wave] = dot2;
        }
        __syncthreads();
        if (tid == 0) {
            float tss = 0.0f;
            for (int w = 0; w < 8; ++w) tss += s_ss[w];
            const float ir = rsqrtf(tss / static_cast<float>(D) + rms_eps);
            s_ir[s] = ir;
            for (int q = 0; q < 3; ++q) {
                float td = 0.0f;
                for (int w = 0; w < 8; ++w) td += s_dot[q][w];
                s_w[q][s] = td * ir * inv_sqrt_d;
            }
        }
        __syncthreads();
    }

    if (tid < 3) {
        const int q = tid;
        float mx = -1e30f;
        for (int s = 0; s < n_states; ++s) mx = fmaxf(mx, s_w[q][s]);
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            s_w[q][s] = __expf(s_w[q][s] - mx);
            sum += s_w[q][s];
        }
        const float inv = 1.0f / fmaxf(sum, 1e-30f);
        for (int s = 0; s < n_states; ++s) s_w[q][s] = (s_w[q][s] * inv) * s_ir[s];
    }
    __syncthreads();

    if constexpr (WITH_NORM) {
        float4 r0[4], r1[4], r2[4];
        float oss0 = 0.0f, oss1 = 0.0f, oss2 = 0.0f;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + it * 256;
            if (i < d4) {
                float a0[3] = {0, 0, 0}, a1[3] = {0, 0, 0}, a2[3] = {0, 0, 0}, a3[3] = {0, 0, 0};
                for (int s = 0; s < n_states; ++s) {
                    const float4* sv4 = reinterpret_cast<const float4*>(
                        (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                                       : (cur + static_cast<size_t>(m) * D));
                    const float4 x = sv4[i];
#pragma unroll
                    for (int q = 0; q < 3; ++q) {
                        const float w = s_w[q][s];
                        a0[q] = fmaf(w, x.x, a0[q]); a1[q] = fmaf(w, x.y, a1[q]);
                        a2[q] = fmaf(w, x.z, a2[q]); a3[q] = fmaf(w, x.w, a3[q]);
                    }
                }
                r0[it] = make_float4(a0[0], a1[0], a2[0], a3[0]);
                r1[it] = make_float4(a0[1], a1[1], a2[1], a3[1]);
                r2[it] = make_float4(a0[2], a1[2], a2[2], a3[2]);
                oss0 = fmaf(a0[0], a0[0], fmaf(a1[0], a1[0], fmaf(a2[0], a2[0], fmaf(a3[0], a3[0], oss0))));
                oss1 = fmaf(a0[1], a0[1], fmaf(a1[1], a1[1], fmaf(a2[1], a2[1], fmaf(a3[1], a3[1], oss1))));
                oss2 = fmaf(a0[2], a0[2], fmaf(a1[2], a1[2], fmaf(a2[2], a2[2], fmaf(a3[2], a3[2], oss2))));
            }
        }
        oss0 = wave32_sum(oss0);
        oss1 = wave32_sum(oss1);
        oss2 = wave32_sum(oss2);
        if (lane == 0) {
            s_dot[0][wave] = oss0;
            s_dot[1][wave] = oss1;
            s_dot[2][wave] = oss2;
        }
        __syncthreads();
        __shared__ float s_oinv[3];
        if (tid < 3) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_dot[tid][w];
            s_oinv[tid] = rsqrtf(tot / static_cast<float>(D) + rms_eps);
        }
        __syncthreads();
        const float oi0 = s_oinv[0], oi1 = s_oinv[1], oi2 = s_oinv[2];
        const float4* nw0 = reinterpret_cast<const float4*>(norm_w.p[0]);
        const float4* nw1 = reinterpret_cast<const float4*>(norm_w.p[1]);
        const float4* nw2 = reinterpret_cast<const float4*>(norm_w.p[2]);
        float4* d0 = reinterpret_cast<float4*>(out_ptrs.p[0] + static_cast<size_t>(m) * D);
        float4* d1 = reinterpret_cast<float4*>(out_ptrs.p[1] + static_cast<size_t>(m) * D);
        float4* d2 = reinterpret_cast<float4*>(out_ptrs.p[2] + static_cast<size_t>(m) * D);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + it * 256;
            if (i < d4) {
                const float4 w0 = nw0[i], w1 = nw1[i], w2 = nw2[i];
                const float4 v0 = r0[it], v1 = r1[it], v2 = r2[it];
                d0[i] = make_float4(v0.x * oi0 * w0.x, v0.y * oi0 * w0.y, v0.z * oi0 * w0.z, v0.w * oi0 * w0.w);
                d1[i] = make_float4(v1.x * oi1 * w1.x, v1.y * oi1 * w1.y, v1.z * oi1 * w1.z, v1.w * oi1 * w1.w);
                d2[i] = make_float4(v2.x * oi2 * w2.x, v2.y * oi2 * w2.y, v2.z * oi2 * w2.z, v2.w * oi2 * w2.w);
            }
        }
    } else {
        float4* d0 = reinterpret_cast<float4*>(out_ptrs.p[0] + static_cast<size_t>(m) * D);
        float4* d1 = reinterpret_cast<float4*>(out_ptrs.p[1] + static_cast<size_t>(m) * D);
        float4* d2 = reinterpret_cast<float4*>(out_ptrs.p[2] + static_cast<size_t>(m) * D);
        for (int i = tid; i < d4; i += 256) {
            float a0[3] = {0, 0, 0}, a1[3] = {0, 0, 0}, a2[3] = {0, 0, 0}, a3[3] = {0, 0, 0};
            for (int s = 0; s < n_states; ++s) {
                const float4* sv4 = reinterpret_cast<const float4*>(
                    (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                                   : (cur + static_cast<size_t>(m) * D));
                const float4 x = sv4[i];
#pragma unroll
                for (int q = 0; q < 3; ++q) {
                    const float w = s_w[q][s];
                    a0[q] = fmaf(w, x.x, a0[q]); a1[q] = fmaf(w, x.y, a1[q]);
                    a2[q] = fmaf(w, x.z, a2[q]); a3[q] = fmaf(w, x.w, a3[q]);
                }
            }
            d0[i] = make_float4(a0[0], a1[0], a2[0], a3[0]);
            d1[i] = make_float4(a0[1], a1[1], a2[1], a3[1]);
            d2[i] = make_float4(a0[2], a1[2], a2[2], a3[2]);
        }
    }
}

// Batched 3-branch in-place RMSNorm: Grid (3, M), Block 256.
__global__ void __launch_bounds__(256) k_rmsnorm3(
    tki_mut_fptr3_t out_ptrs,
    tki_fptr3_t norm_w,
    int M, int D, float rms_eps) {
    const int ch = blockIdx.x;
    const int m = blockIdx.y;
    if (ch >= 3 || m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d4 = D >> 2;
    float4* dst4 = reinterpret_cast<float4*>(out_ptrs.p[ch] + static_cast<size_t>(m) * D);
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w.p[ch]);

    float ss = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        const float4 x = dst4[i];
        ss = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, ss))));
    }
    ss = wave32_sum(ss);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wave] = ss;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        s_inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int i = tid; i < d4; i += 256) {
        const float4 x = dst4[i];
        const float4 w = nw4[i];
        dst4[i] = make_float4(x.x * inv * w.x, x.y * inv * w.y, x.z * inv * w.z, x.w * inv * w.w);
    }
}

// ============================================================================
// 2. Rank-64 Tanh Gain/Forget Loop Message Controller
// ============================================================================

__global__ void __launch_bounds__(256) k_loop_ctrl_rms(
    const float* __restrict__ cur,
    const float* __restrict__ msg_base,
    int msg_stride_ch, int msg_ch,
    float* __restrict__ inv_c_out,
    float* __restrict__ inv_m_out,
    int M, int D, float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float4* c4 = reinterpret_cast<const float4*>(cur + static_cast<size_t>(m) * D);
    const float4* m4 = reinterpret_cast<const float4*>(msg_base + (static_cast<size_t>(m) * msg_stride_ch + msg_ch) * D);
    const int d4 = D >> 2;
    float ssc = 0.0f, ssm = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        const float4 cv = c4[i];
        const float4 mv = m4[i];
        ssc = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, ssc))));
        ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ssm))));
    }
    ssc = wave32_sum(ssc);
    ssm = wave32_sum(ssm);
    __shared__ float s_wc[8], s_wm[8];
    if (lane == 0) { s_wc[wave] = ssc; s_wm[wave] = ssm; }
    __syncthreads();
    if (tid == 0) {
        float tc = 0.0f, tm = 0.0f;
        for (int w = 0; w < 8; ++w) { tc += s_wc[w]; tm += s_wm[w]; }
        inv_c_out[m] = rsqrtf(tc / static_cast<float>(D) + rms_eps);
        inv_m_out[m] = rsqrtf(tm / static_cast<float>(D) + rms_eps);
    }
}

template <bool BF16_W>
__global__ void __launch_bounds__(256) k_loop_ctrl_down_hiocc(
    const float* __restrict__ cur,
    const float* __restrict__ msg_base,
    int msg_stride_ch, int msg_ch,
    const float* __restrict__ inv_c_in,
    const float* __restrict__ inv_m_in,
    const void* __restrict__ w_down,
    float* __restrict__ gate_out,
    int M, int D, int rank) {
    const int r = blockIdx.x;
    const int m = blockIdx.y;
    if (r >= rank || m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float inv_c = inv_c_in[m];
    const float inv_m = inv_m_in[m];
    const int d4 = D >> 2;
    const float4* c4 = reinterpret_cast<const float4*>(cur + static_cast<size_t>(m) * D);
    const float4* m4 = reinterpret_cast<const float4*>(msg_base + (static_cast<size_t>(m) * msg_stride_ch + msg_ch) * D);

    float dot_c = 0.0f, dot_m = 0.0f;
    if constexpr (BF16_W) {
        const uint16_t* wd = static_cast<const uint16_t*>(w_down) + static_cast<size_t>(r) * (2 * D);
        const uint2* wc2 = reinterpret_cast<const uint2*>(wd);
        const uint2* wm2 = reinterpret_cast<const uint2*>(wd + D);
        for (int i = tid; i < d4; i += 256) {
            const uint2 wc = wc2[i];
            const uint2 wm = wm2[i];
            const float4 xc = c4[i];
            const float4 xm = m4[i];
            dot_c = fmaf(bf16_to_f32(wc.x & 0xFFFFu), xc.x, fmaf(bf16_to_f32(wc.x >> 16), xc.y,
                    fmaf(bf16_to_f32(wc.y & 0xFFFFu), xc.z, fmaf(bf16_to_f32(wc.y >> 16), xc.w, dot_c))));
            dot_m = fmaf(bf16_to_f32(wm.x & 0xFFFFu), xm.x, fmaf(bf16_to_f32(wm.x >> 16), xm.y,
                    fmaf(bf16_to_f32(wm.y & 0xFFFFu), xm.z, fmaf(bf16_to_f32(wm.y >> 16), xm.w, dot_m))));
        }
    } else {
        const float* wd = static_cast<const float*>(w_down) + static_cast<size_t>(r) * (2 * D);
        const float4* wc4 = reinterpret_cast<const float4*>(wd);
        const float4* wm4 = reinterpret_cast<const float4*>(wd + D);
        for (int i = tid; i < d4; i += 256) {
            const float4 wc = wc4[i];
            const float4 wm = wm4[i];
            const float4 xc = c4[i];
            const float4 xm = m4[i];
            dot_c = fmaf(wc.x, xc.x, fmaf(wc.y, xc.y, fmaf(wc.z, xc.z, fmaf(wc.w, xc.w, dot_c))));
            dot_m = fmaf(wm.x, xm.x, fmaf(wm.y, xm.y, fmaf(wm.z, xm.z, fmaf(wm.w, xm.w, dot_m))));
        }
    }
    const float wsum = wave32_sum(dot_c * inv_c + dot_m * inv_m);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wave] = wsum;
    __syncthreads();
    if (tid == 0) {
        gate_out[static_cast<size_t>(m) * rank + r] =
            s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
    }
}

// Fast 8-token-tiled Loop Controller Down Projection (single channel, M >= 2):
// Reads w_down [rank, 2*D] ONCE per 8 tokens -> up to 8x less weight bandwidth!
// Grid: (rank, (M + 7) / 8), Block: 256
template <bool BF16_W>
__global__ void __launch_bounds__(256) k_loop_ctrl_down_tiled(
    const float* __restrict__ cur,
    const float* __restrict__ msg_base,
    int msg_stride_ch, int msg_ch,
    const float* __restrict__ inv_c_in,
    const float* __restrict__ inv_m_in,
    const void* __restrict__ w_down,
    float* __restrict__ gate_out,
    int M, int D, int rank) {
    const int r = blockIdx.x;
    const int m0 = blockIdx.y * 8;
    if (r >= rank || m0 >= M) return;
    const int mc = (M - m0) < 8 ? (M - m0) : 8;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d4 = D >> 2;

    float dc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float dm[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (BF16_W) {
        const uint16_t* wd = static_cast<const uint16_t*>(w_down) + static_cast<size_t>(r) * (2 * D);
        const uint2* wc2 = reinterpret_cast<const uint2*>(wd);
        const uint2* wm2 = reinterpret_cast<const uint2*>(wd + D);
        for (int i = tid; i < d4; i += 256) {
            const uint2 wc = wc2[i];
            const uint2 wm = wm2[i];
            const float c0 = bf16_to_f32(wc.x & 0xFFFFu), c1 = bf16_to_f32(wc.x >> 16);
            const float c2 = bf16_to_f32(wc.y & 0xFFFFu), c3 = bf16_to_f32(wc.y >> 16);
            const float m_0 = bf16_to_f32(wm.x & 0xFFFFu), m_1 = bf16_to_f32(wm.x >> 16);
            const float m_2 = bf16_to_f32(wm.y & 0xFFFFu), m_3 = bf16_to_f32(wm.y >> 16);
            for (int j = 0; j < mc; ++j) {
                const int m = m0 + j;
                const float4 xc = reinterpret_cast<const float4*>(cur + static_cast<size_t>(m) * D)[i];
                const float4 xm = reinterpret_cast<const float4*>(
                    msg_base + (static_cast<size_t>(m) * msg_stride_ch + msg_ch) * D)[i];
                dc[j] = fmaf(c0, xc.x, fmaf(c1, xc.y, fmaf(c2, xc.z, fmaf(c3, xc.w, dc[j]))));
                dm[j] = fmaf(m_0, xm.x, fmaf(m_1, xm.y, fmaf(m_2, xm.z, fmaf(m_3, xm.w, dm[j]))));
            }
        }
    } else {
        const float* wd = static_cast<const float*>(w_down) + static_cast<size_t>(r) * (2 * D);
        const float4* wc4 = reinterpret_cast<const float4*>(wd);
        const float4* wm4 = reinterpret_cast<const float4*>(wd + D);
        for (int i = tid; i < d4; i += 256) {
            const float4 wc = wc4[i];
            const float4 wm = wm4[i];
            for (int j = 0; j < mc; ++j) {
                const int m = m0 + j;
                const float4 xc = reinterpret_cast<const float4*>(cur + static_cast<size_t>(m) * D)[i];
                const float4 xm = reinterpret_cast<const float4*>(
                    msg_base + (static_cast<size_t>(m) * msg_stride_ch + msg_ch) * D)[i];
                dc[j] = fmaf(wc.x, xc.x, fmaf(wc.y, xc.y, fmaf(wc.z, xc.z, fmaf(wc.w, xc.w, dc[j]))));
                dm[j] = fmaf(wm.x, xm.x, fmaf(wm.y, xm.y, fmaf(wm.z, xm.z, fmaf(wm.w, xm.w, dm[j]))));
            }
        }
    }
    __shared__ float s_w[8][8];
    for (int j = 0; j < mc; ++j) {
        const int m = m0 + j;
        const float v = wave32_sum(dc[j] * inv_c_in[m] + dm[j] * inv_m_in[m]);
        if (lane == 0) s_w[j][wave] = v;
    }
    __syncthreads();
    if (tid < mc) {
        const int m = m0 + tid;
        gate_out[static_cast<size_t>(m) * rank + r] =
            s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3] +
            s_w[tid][4] + s_w[tid][5] + s_w[tid][6] + s_w[tid][7];
    }
}

// Coalesced 128-byte uint4 + multi-token-tiled Loop Controller Up Projection (BF16, rank == 64):
// 8 lanes/row x 4 rows/wave x 8 waves/WG = 32 output rows per WG.
// Each wave issues ONE 512-byte coalesced global_load_b128 for w_gain and w_forget, reused across
// up to MAX_M (1 or 8) tokens! Eliminates 16x uncoalesced stride-128B loads and 8x redundant reads.
// Grid: ((D + 31) / 32, (M + MAX_M - 1) / MAX_M), Block: 256
template <int MAX_M>
__global__ void __launch_bounds__(256) k_loop_ctrl_up_bf16_r64(
    const float* __restrict__ cur,
    const float* __restrict__ msg_base,
    int msg_stride_ch, int msg_ch,
    const float* __restrict__ gate_in,
    const void* __restrict__ w_gain,
    const void* __restrict__ w_forget,
    float* __restrict__ out,
    int M, int D) {
    const int m0 = blockIdx.y * MAX_M;
    if (m0 >= M) return;
    const int mc = (M - m0) < MAX_M ? (M - m0) : MAX_M;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_gate[MAX_M][64];
    for (int i = tid; i < mc * 64; i += 256) {
        const int j = i >> 6;
        const int r = i & 63;
        s_gate[j][r] = gate_in[static_cast<size_t>(m0 + j) * 64 + r];
    }
    __syncthreads();

    const int sub_row = lane >> 3;  // 0..3
    const int sub_lane = lane & 7;  // 0..7 (each handles 8 consecutive BF16s = 16 bytes)
    const int d = blockIdx.x * 32 + wave * 4 + sub_row;
    if (d >= D) return;

    const uint4 g8 = reinterpret_cast<const uint4*>(w_gain)[static_cast<size_t>(d) * 8u + sub_lane];
    const uint4 f8 = reinterpret_cast<const uint4*>(w_forget)[static_cast<size_t>(d) * 8u + sub_lane];
    const float gv0 = bf16_to_f32(g8.x & 0xFFFFu), gv1 = bf16_to_f32(g8.x >> 16);
    const float gv2 = bf16_to_f32(g8.y & 0xFFFFu), gv3 = bf16_to_f32(g8.y >> 16);
    const float gv4 = bf16_to_f32(g8.z & 0xFFFFu), gv5 = bf16_to_f32(g8.z >> 16);
    const float gv6 = bf16_to_f32(g8.w & 0xFFFFu), gv7 = bf16_to_f32(g8.w >> 16);
    const float fv0 = bf16_to_f32(f8.x & 0xFFFFu), fv1 = bf16_to_f32(f8.x >> 16);
    const float fv2 = bf16_to_f32(f8.y & 0xFFFFu), fv3 = bf16_to_f32(f8.y >> 16);
    const float fv4 = bf16_to_f32(f8.z & 0xFFFFu), fv5 = bf16_to_f32(f8.z >> 16);
    const float fv6 = bf16_to_f32(f8.w & 0xFFFFu), fv7 = bf16_to_f32(f8.w >> 16);
    const int r0 = sub_lane << 3;

    float ga[MAX_M];
    float fa[MAX_M];
    for (int j = 0; j < mc; ++j) {
        const float4 s0 = *reinterpret_cast<const float4*>(&s_gate[j][r0]);
        const float4 s1 = *reinterpret_cast<const float4*>(&s_gate[j][r0 + 4]);
        float g = fmaf(gv0, s0.x, fmaf(gv1, s0.y, fmaf(gv2, s0.z, gv3 * s0.w)));
        g = fmaf(gv4, s1.x, fmaf(gv5, s1.y, fmaf(gv6, s1.z, fmaf(gv7, s1.w, g))));
        float f = fmaf(fv0, s0.x, fmaf(fv1, s0.y, fmaf(fv2, s0.z, fv3 * s0.w)));
        f = fmaf(fv4, s1.x, fmaf(fv5, s1.y, fmaf(fv6, s1.z, fmaf(fv7, s1.w, f))));
        g += __shfl_xor(g, 4, 32); g += __shfl_xor(g, 2, 32); g += __shfl_xor(g, 1, 32);
        f += __shfl_xor(f, 4, 32); f += __shfl_xor(f, 2, 32); f += __shfl_xor(f, 1, 32);
        ga[j] = g;
        fa[j] = f;
    }
    if (sub_lane == 0) {
        for (int j = 0; j < mc; ++j) {
            const int m = m0 + j;
            const float c = cur[static_cast<size_t>(m) * D + d];
            const float mv = msg_base[(static_cast<size_t>(m) * msg_stride_ch + msg_ch) * D + d];
            out[static_cast<size_t>(m) * D + d] = fmaf(1.0f - tanhf(fa[j]), c, tanhf(ga[j]) * mv);
        }
    }
}

template <bool BF16_W>
__global__ void __launch_bounds__(256) k_loop_ctrl_up(
    const float* __restrict__ cur,
    const float* __restrict__ msg_base,
    int msg_stride_ch, int msg_ch,
    const float* __restrict__ gate_in,
    const void* __restrict__ w_gain,
    const void* __restrict__ w_forget,
    float* __restrict__ out,
    int M, int D, int rank) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M) return;

    __shared__ float s_gate[64];
    if (static_cast<int>(threadIdx.x) < rank) {
        s_gate[threadIdx.x] = gate_in[static_cast<size_t>(m) * rank + threadIdx.x];
    }
    __syncthreads();
    if (d >= D) return;

    float g_acc = 0.0f, f_acc = 0.0f;
    if constexpr (BF16_W) {
        const uint16_t* wg = static_cast<const uint16_t*>(w_gain) + static_cast<size_t>(d) * rank;
        const uint16_t* wf = static_cast<const uint16_t*>(w_forget) + static_cast<size_t>(d) * rank;
        for (int r = 0; r < rank; r += 4) {
            const uint2 g4 = *reinterpret_cast<const uint2*>(wg + r);
            const uint2 f4 = *reinterpret_cast<const uint2*>(wf + r);
            g_acc = fmaf(bf16_to_f32(g4.x & 0xFFFFu), s_gate[r + 0], g_acc);
            g_acc = fmaf(bf16_to_f32(g4.x >> 16),     s_gate[r + 1], g_acc);
            g_acc = fmaf(bf16_to_f32(g4.y & 0xFFFFu), s_gate[r + 2], g_acc);
            g_acc = fmaf(bf16_to_f32(g4.y >> 16),     s_gate[r + 3], g_acc);
            f_acc = fmaf(bf16_to_f32(f4.x & 0xFFFFu), s_gate[r + 0], f_acc);
            f_acc = fmaf(bf16_to_f32(f4.x >> 16),     s_gate[r + 1], f_acc);
            f_acc = fmaf(bf16_to_f32(f4.y & 0xFFFFu), s_gate[r + 2], f_acc);
            f_acc = fmaf(bf16_to_f32(f4.y >> 16),     s_gate[r + 3], f_acc);
        }
    } else {
        const float* wg = static_cast<const float*>(w_gain) + static_cast<size_t>(d) * rank;
        const float* wf = static_cast<const float*>(w_forget) + static_cast<size_t>(d) * rank;
        for (int r = 0; r < rank; ++r) {
            const float gr = s_gate[r];
            g_acc = fmaf(wg[r], gr, g_acc);
            f_acc = fmaf(wf[r], gr, f_acc);
        }
    }
    const float c = cur[static_cast<size_t>(m) * D + d];
    const float mv = msg_base[(static_cast<size_t>(m) * msg_stride_ch + msg_ch) * D + d];
    out[static_cast<size_t>(m) * D + d] = fmaf(1.0f - tanhf(f_acc), c, tanhf(g_acc) * mv);
}

__global__ void __launch_bounds__(256) k_loop_ctrl_rms3(
    tki_fptr3_t cur_in,
    const float* __restrict__ msg_base,
    float* __restrict__ inv_c_out,
    float* __restrict__ inv_m_out,
    int M, int D, float rms_eps) {
    const int ch = blockIdx.x;
    const int m = blockIdx.y;
    if (ch >= 3 || m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d4 = D >> 2;
    const float4* c4 = reinterpret_cast<const float4*>(cur_in.p[ch] + static_cast<size_t>(m) * D);
    const float4* m4 = reinterpret_cast<const float4*>(msg_base + (static_cast<size_t>(m) * 4 + ch) * D);
    float ssc = 0.0f, ssm = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        const float4 cv = c4[i];
        const float4 mv = m4[i];
        ssc = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, ssc))));
        ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ssm))));
    }
    ssc = wave32_sum(ssc);
    ssm = wave32_sum(ssm);
    __shared__ float s_wc[8], s_wm[8];
    if (lane == 0) { s_wc[wave] = ssc; s_wm[wave] = ssm; }
    __syncthreads();
    if (tid == 0) {
        float tc = 0.0f, tm = 0.0f;
        for (int w = 0; w < 8; ++w) { tc += s_wc[w]; tm += s_wm[w]; }
        inv_c_out[ch * M + m] = rsqrtf(tc / static_cast<float>(D) + rms_eps);
        inv_m_out[ch * M + m] = rsqrtf(tm / static_cast<float>(D) + rms_eps);
    }
}

template <bool BF16_W>
__global__ void __launch_bounds__(256) k_loop_ctrl_down_hiocc3(
    tki_fptr3_t cur_in,
    const float* __restrict__ msg_base,
    const float* __restrict__ inv_c_in,
    const float* __restrict__ inv_m_in,
    tki_ptr3_t w_down,
    float* __restrict__ gate_out,
    int M, int D, int rank) {
    const int r = blockIdx.x;
    const int m = blockIdx.y;
    const int ch = blockIdx.z;
    if (r >= rank || m >= M || ch >= 3) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float inv_c = inv_c_in[ch * M + m];
    const float inv_m = inv_m_in[ch * M + m];
    const int d4 = D >> 2;
    const float4* c4 = reinterpret_cast<const float4*>(cur_in.p[ch] + static_cast<size_t>(m) * D);
    const float4* m4 = reinterpret_cast<const float4*>(msg_base + (static_cast<size_t>(m) * 4 + ch) * D);

    float dot_c = 0.0f, dot_m = 0.0f;
    if constexpr (BF16_W) {
        const uint16_t* wd = static_cast<const uint16_t*>(w_down.p[ch]) + static_cast<size_t>(r) * (2 * D);
        const uint2* wc2 = reinterpret_cast<const uint2*>(wd);
        const uint2* wm2 = reinterpret_cast<const uint2*>(wd + D);
        for (int i = tid; i < d4; i += 256) {
            const uint2 wc = wc2[i];
            const uint2 wm = wm2[i];
            const float4 xc = c4[i];
            const float4 xm = m4[i];
            dot_c = fmaf(bf16_to_f32(wc.x & 0xFFFFu), xc.x, fmaf(bf16_to_f32(wc.x >> 16), xc.y,
                    fmaf(bf16_to_f32(wc.y & 0xFFFFu), xc.z, fmaf(bf16_to_f32(wc.y >> 16), xc.w, dot_c))));
            dot_m = fmaf(bf16_to_f32(wm.x & 0xFFFFu), xm.x, fmaf(bf16_to_f32(wm.x >> 16), xm.y,
                    fmaf(bf16_to_f32(wm.y & 0xFFFFu), xm.z, fmaf(bf16_to_f32(wm.y >> 16), xm.w, dot_m))));
        }
    } else {
        const float* wd = static_cast<const float*>(w_down.p[ch]) + static_cast<size_t>(r) * (2 * D);
        const float4* wc4 = reinterpret_cast<const float4*>(wd);
        const float4* wm4 = reinterpret_cast<const float4*>(wd + D);
        for (int i = tid; i < d4; i += 256) {
            const float4 wc = wc4[i];
            const float4 wm = wm4[i];
            const float4 xc = c4[i];
            const float4 xm = m4[i];
            dot_c = fmaf(wc.x, xc.x, fmaf(wc.y, xc.y, fmaf(wc.z, xc.z, fmaf(wc.w, xc.w, dot_c))));
            dot_m = fmaf(wm.x, xm.x, fmaf(wm.y, xm.y, fmaf(wm.z, xm.z, fmaf(wm.w, xm.w, dot_m))));
        }
    }
    const float wsum = wave32_sum(dot_c * inv_c + dot_m * inv_m);
    __shared__ float s_w[8];
    if (lane == 0) s_w[wave] = wsum;
    __syncthreads();
    if (tid == 0) {
        gate_out[(static_cast<size_t>(ch) * M + m) * rank + r] =
            s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
    }
}

// Fast 8-token-tiled Loop Controller Down Projection for prefill (M >= 16):
// Reads w_down [rank, 2*D] ONCE per 8 tokens -> 8x less BF16 weight bandwidth (21.6 GB -> 2.7 GB)!
// Grid: (rank, (M + 7) / 8, 3), Block: 256
template <bool BF16_W>
__global__ void __launch_bounds__(256) k_loop_ctrl_down_tiled3(
    tki_fptr3_t cur_in,
    const float* __restrict__ msg_base,
    const float* __restrict__ inv_c_in,
    const float* __restrict__ inv_m_in,
    tki_ptr3_t w_down,
    float* __restrict__ gate_out,
    int M, int D, int rank) {
    const int r = blockIdx.x;
    const int m0 = blockIdx.y * 8;
    const int ch = blockIdx.z;
    if (r >= rank || m0 >= M || ch >= 3) return;
    const int mc = (M - m0) < 8 ? (M - m0) : 8;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d4 = D >> 2;

    float dc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float dm[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (BF16_W) {
        const uint16_t* wd = static_cast<const uint16_t*>(w_down.p[ch]) + static_cast<size_t>(r) * (2 * D);
        const uint2* wc2 = reinterpret_cast<const uint2*>(wd);
        const uint2* wm2 = reinterpret_cast<const uint2*>(wd + D);
        for (int i = tid; i < d4; i += 256) {
            const uint2 wc = wc2[i];
            const uint2 wm = wm2[i];
            const float c0 = bf16_to_f32(wc.x & 0xFFFFu), c1 = bf16_to_f32(wc.x >> 16);
            const float c2 = bf16_to_f32(wc.y & 0xFFFFu), c3 = bf16_to_f32(wc.y >> 16);
            const float m_0 = bf16_to_f32(wm.x & 0xFFFFu), m_1 = bf16_to_f32(wm.x >> 16);
            const float m_2 = bf16_to_f32(wm.y & 0xFFFFu), m_3 = bf16_to_f32(wm.y >> 16);
            for (int j = 0; j < mc; ++j) {
                const int m = m0 + j;
                const float4 xc = reinterpret_cast<const float4*>(cur_in.p[ch] + static_cast<size_t>(m) * D)[i];
                const float4 xm = reinterpret_cast<const float4*>(msg_base + (static_cast<size_t>(m) * 4 + ch) * D)[i];
                dc[j] = fmaf(c0, xc.x, fmaf(c1, xc.y, fmaf(c2, xc.z, fmaf(c3, xc.w, dc[j]))));
                dm[j] = fmaf(m_0, xm.x, fmaf(m_1, xm.y, fmaf(m_2, xm.z, fmaf(m_3, xm.w, dm[j]))));
            }
        }
    } else {
        const float* wd = static_cast<const float*>(w_down.p[ch]) + static_cast<size_t>(r) * (2 * D);
        const float4* wc4 = reinterpret_cast<const float4*>(wd);
        const float4* wm4 = reinterpret_cast<const float4*>(wd + D);
        for (int i = tid; i < d4; i += 256) {
            const float4 wc = wc4[i];
            const float4 wm = wm4[i];
            for (int j = 0; j < mc; ++j) {
                const int m = m0 + j;
                const float4 xc = reinterpret_cast<const float4*>(cur_in.p[ch] + static_cast<size_t>(m) * D)[i];
                const float4 xm = reinterpret_cast<const float4*>(msg_base + (static_cast<size_t>(m) * 4 + ch) * D)[i];
                dc[j] = fmaf(wc.x, xc.x, fmaf(wc.y, xc.y, fmaf(wc.z, xc.z, fmaf(wc.w, xc.w, dc[j]))));
                dm[j] = fmaf(wm.x, xm.x, fmaf(wm.y, xm.y, fmaf(wm.z, xm.z, fmaf(wm.w, xm.w, dm[j]))));
            }
        }
    }
    __shared__ float s_w[8][8];
    for (int j = 0; j < mc; ++j) {
        const int m = m0 + j;
        const float v = wave32_sum(dc[j] * inv_c_in[ch * M + m] + dm[j] * inv_m_in[ch * M + m]);
        if (lane == 0) s_w[j][wave] = v;
    }
    __syncthreads();
    if (tid < mc) {
        const int m = m0 + tid;
        gate_out[(static_cast<size_t>(ch) * M + m) * rank + r] =
            s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3] +
            s_w[tid][4] + s_w[tid][5] + s_w[tid][6] + s_w[tid][7];
    }
}

template <bool BF16_W>
__global__ void __launch_bounds__(64) k_loop_ctrl_up3(
    tki_fptr3_t cur_in,
    const float* __restrict__ msg_base,
    const float* __restrict__ gate_in,
    tki_ptr3_t w_gain,
    tki_ptr3_t w_forget,
    tki_mut_fptr3_t out_ptrs,
    int M, int D, int rank) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    const int ch = blockIdx.z;
    if (m >= M || ch >= 3) return;

    __shared__ float s_gate[64];
    if (static_cast<int>(threadIdx.x) < rank) {
        s_gate[threadIdx.x] = gate_in[(static_cast<size_t>(ch) * M + m) * rank + threadIdx.x];
    }
    __syncthreads();
    if (d >= D) return;

    float g_acc = 0.0f, f_acc = 0.0f;
    if constexpr (BF16_W) {
        const uint16_t* wg = static_cast<const uint16_t*>(w_gain.p[ch]) + static_cast<size_t>(d) * rank;
        const uint16_t* wf = static_cast<const uint16_t*>(w_forget.p[ch]) + static_cast<size_t>(d) * rank;
        for (int r = 0; r < rank; r += 4) {
            const uint2 g4 = *reinterpret_cast<const uint2*>(wg + r);
            const uint2 f4 = *reinterpret_cast<const uint2*>(wf + r);
            g_acc = fmaf(bf16_to_f32(g4.x & 0xFFFFu), s_gate[r + 0], g_acc);
            g_acc = fmaf(bf16_to_f32(g4.x >> 16),     s_gate[r + 1], g_acc);
            g_acc = fmaf(bf16_to_f32(g4.y & 0xFFFFu), s_gate[r + 2], g_acc);
            g_acc = fmaf(bf16_to_f32(g4.y >> 16),     s_gate[r + 3], g_acc);
            f_acc = fmaf(bf16_to_f32(f4.x & 0xFFFFu), s_gate[r + 0], f_acc);
            f_acc = fmaf(bf16_to_f32(f4.x >> 16),     s_gate[r + 1], f_acc);
            f_acc = fmaf(bf16_to_f32(f4.y & 0xFFFFu), s_gate[r + 2], f_acc);
            f_acc = fmaf(bf16_to_f32(f4.y >> 16),     s_gate[r + 3], f_acc);
        }
    } else {
        const float* wg = static_cast<const float*>(w_gain.p[ch]) + static_cast<size_t>(d) * rank;
        const float* wf = static_cast<const float*>(w_forget.p[ch]) + static_cast<size_t>(d) * rank;
        for (int r = 0; r < rank; ++r) {
            const float gr = s_gate[r];
            g_acc = fmaf(wg[r], gr, g_acc);
            f_acc = fmaf(wf[r], gr, f_acc);
        }
    }
    const float c = cur_in.p[ch][static_cast<size_t>(m) * D + d];
    const float mv = msg_base[(static_cast<size_t>(m) * 4 + ch) * D + d];
    out_ptrs.p[ch][static_cast<size_t>(m) * D + d] = fmaf(1.0f - tanhf(f_acc), c, tanhf(g_acc) * mv);
}

// Coalesced 128-byte uint4 + multi-token-tiled 3-channel Loop Controller Up Projection (BF16, rank == 64):
// Grid: ((D + 31) / 32, (M + MAX_M - 1) / MAX_M, 3), Block: 256
template <int MAX_M>
__global__ void __launch_bounds__(256) k_loop_ctrl_up3_bf16_r64(
    tki_fptr3_t cur_in,
    const float* __restrict__ msg_base,
    const float* __restrict__ gate_in,
    tki_ptr3_t w_gain,
    tki_ptr3_t w_forget,
    tki_mut_fptr3_t out_ptrs,
    int M, int D) {
    const int m0 = blockIdx.y * MAX_M;
    const int ch = blockIdx.z;
    if (m0 >= M || ch >= 3) return;
    const int mc = (M - m0) < MAX_M ? (M - m0) : MAX_M;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_gate[MAX_M][64];
    for (int i = tid; i < mc * 64; i += 256) {
        const int j = i >> 6;
        const int r = i & 63;
        s_gate[j][r] = gate_in[(static_cast<size_t>(ch) * M + m0 + j) * 64 + r];
    }
    __syncthreads();

    const int sub_row = lane >> 3;
    const int sub_lane = lane & 7;
    const int d = blockIdx.x * 32 + wave * 4 + sub_row;
    if (d >= D) return;

    const uint4 g8 = reinterpret_cast<const uint4*>(w_gain.p[ch])[static_cast<size_t>(d) * 8u + sub_lane];
    const uint4 f8 = reinterpret_cast<const uint4*>(w_forget.p[ch])[static_cast<size_t>(d) * 8u + sub_lane];
    const float gv0 = bf16_to_f32(g8.x & 0xFFFFu), gv1 = bf16_to_f32(g8.x >> 16);
    const float gv2 = bf16_to_f32(g8.y & 0xFFFFu), gv3 = bf16_to_f32(g8.y >> 16);
    const float gv4 = bf16_to_f32(g8.z & 0xFFFFu), gv5 = bf16_to_f32(g8.z >> 16);
    const float gv6 = bf16_to_f32(g8.w & 0xFFFFu), gv7 = bf16_to_f32(g8.w >> 16);
    const float fv0 = bf16_to_f32(f8.x & 0xFFFFu), fv1 = bf16_to_f32(f8.x >> 16);
    const float fv2 = bf16_to_f32(f8.y & 0xFFFFu), fv3 = bf16_to_f32(f8.y >> 16);
    const float fv4 = bf16_to_f32(f8.z & 0xFFFFu), fv5 = bf16_to_f32(f8.z >> 16);
    const float fv6 = bf16_to_f32(f8.w & 0xFFFFu), fv7 = bf16_to_f32(f8.w >> 16);
    const int r0 = sub_lane << 3;

    float ga[MAX_M];
    float fa[MAX_M];
    for (int j = 0; j < mc; ++j) {
        const float4 s0 = *reinterpret_cast<const float4*>(&s_gate[j][r0]);
        const float4 s1 = *reinterpret_cast<const float4*>(&s_gate[j][r0 + 4]);
        float g = fmaf(gv0, s0.x, fmaf(gv1, s0.y, fmaf(gv2, s0.z, gv3 * s0.w)));
        g = fmaf(gv4, s1.x, fmaf(gv5, s1.y, fmaf(gv6, s1.z, fmaf(gv7, s1.w, g))));
        float f = fmaf(fv0, s0.x, fmaf(fv1, s0.y, fmaf(fv2, s0.z, fv3 * s0.w)));
        f = fmaf(fv4, s1.x, fmaf(fv5, s1.y, fmaf(fv6, s1.z, fmaf(fv7, s1.w, f))));
        g += __shfl_xor(g, 4, 32); g += __shfl_xor(g, 2, 32); g += __shfl_xor(g, 1, 32);
        f += __shfl_xor(f, 4, 32); f += __shfl_xor(f, 2, 32); f += __shfl_xor(f, 1, 32);
        ga[j] = g;
        fa[j] = f;
    }
    if (sub_lane == 0) {
        for (int j = 0; j < mc; ++j) {
            const int m = m0 + j;
            const float c = cur_in.p[ch][static_cast<size_t>(m) * D + d];
            const float mv = msg_base[(static_cast<size_t>(m) * 4 + ch) * D + d];
            out_ptrs.p[ch][static_cast<size_t>(m) * D + d] =
                fmaf(1.0f - tanhf(fa[j]), c, tanhf(ga[j]) * mv);
        }
    }
}

// ============================================================================
// 3. 4-Tap Causal ShortConv (Step & Sequential Prefill)
// ============================================================================

template <bool ADD_OUT>
__global__ void __launch_bounds__(256) k_sconv4_step_slots_t(
    const float* __restrict__ cur,
    const float* __restrict__ static_w,
    const float* __restrict__ dyn_taps,
    float* const* __restrict__ history_ptrs,
    float* __restrict__ out,
    int B, int C, int n_heads) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B) return;

    float* hist = history_ptrs[b];
    const float h0 = hist[0 * C + c];
    const float h1 = hist[1 * C + c];
    const float h2 = hist[2 * C + c];
    const float x = cur[static_cast<size_t>(b) * C + c];

    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    float acc = fmaf(h0, sw.x, fmaf(h1, sw.y, fmaf(h2, sw.z, x * sw.w)));
    float scale = 0.44721359549995793f; // 1 / sqrt(5)
    if (dyn_taps != nullptr && n_heads > 0) {
        const int head_dim = C / n_heads;
        const int hd = c / head_dim;
        const float* dt = dyn_taps + (static_cast<size_t>(b) * n_heads + hd) * 4;
        acc = fmaf(x, dt[0], fmaf(h2, dt[1], fmaf(h1, dt[2], fmaf(h0, dt[3], acc))));
        scale = 1.0f / 3.0f;
    }
    const float y = (x + acc) * scale;
    if constexpr (ADD_OUT) {
        out[static_cast<size_t>(b) * C + c] += y;
    } else {
        out[static_cast<size_t>(b) * C + c] = y;
    }
    hist[0 * C + c] = h1;
    hist[1 * C + c] = h2;
    hist[2 * C + c] = x;
}

template <bool ADD_OUT>
__global__ void __launch_bounds__(256) k_sconv4_seq_t(
    const float* __restrict__ cur,
    const float* __restrict__ static_w,
    const float* __restrict__ dyn_taps,
    float* __restrict__ history,
    float* __restrict__ hist_trace,
    float* __restrict__ out,
    int T, int C, int n_heads) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float h0 = history[0 * C + c];
    float h1 = history[1 * C + c];
    float h2 = history[2 * C + c];
    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    const bool has_dyn = (dyn_taps != nullptr && n_heads > 0);
    const int hd = has_dyn ? (c / (C / n_heads)) : 0;
    const float scale = has_dyn ? (1.0f / 3.0f) : 0.44721359549995793f;

    for (int t = 0; t < T; ++t) {
        const float x = cur[static_cast<size_t>(t) * C + c];
        float acc = fmaf(h0, sw.x, fmaf(h1, sw.y, fmaf(h2, sw.z, x * sw.w)));
        if (has_dyn) {
            const float* dt = dyn_taps + (static_cast<size_t>(t) * n_heads + hd) * 4;
            acc = fmaf(x, dt[0], fmaf(h2, dt[1], fmaf(h1, dt[2], fmaf(h0, dt[3], acc))));
        }
        const float y = (x + acc) * scale;
        if constexpr (ADD_OUT) {
            out[static_cast<size_t>(t) * C + c] += y;
        } else {
            out[static_cast<size_t>(t) * C + c] = y;
        }
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (hist_trace != nullptr) {
            float* tr = hist_trace + static_cast<size_t>(t) * (3 * static_cast<size_t>(C));
            tr[0 * C + c] = h0;
            tr[1 * C + c] = h1;
            tr[2 * C + c] = h2;
        }
    }
    history[0 * C + c] = h0;
    history[1 * C + c] = h1;
    history[2 * C + c] = h2;
}

// Fused K+V ShortConv-4 step/seq: blockIdx.z == 0 -> K, blockIdx.z == 1 -> V (halves launches!).
__global__ void __launch_bounds__(256) k_sconv4_kv_step_slots(
    const float* __restrict__ k_cur, const float* __restrict__ k_w, const float* __restrict__ k_dyn,
    float* const* __restrict__ k_hist_ptrs, float* __restrict__ k_out,
    const float* __restrict__ v_cur, const float* __restrict__ v_w, const float* __restrict__ v_dyn,
    float* const* __restrict__ v_hist_ptrs, float* __restrict__ v_out,
    int B, int C, int n_heads) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B) return;
    const bool is_v = (blockIdx.z != 0u);
    const float* cur = is_v ? v_cur : k_cur;
    const float* static_w = is_v ? v_w : k_w;
    const float* dyn_taps = is_v ? v_dyn : k_dyn;
    float* hist = (is_v ? v_hist_ptrs : k_hist_ptrs)[b];
    float* out = is_v ? v_out : k_out;

    const float h0 = hist[0 * C + c];
    const float h1 = hist[1 * C + c];
    const float h2 = hist[2 * C + c];
    const float x = cur[static_cast<size_t>(b) * C + c];
    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    float acc = fmaf(h0, sw.x, fmaf(h1, sw.y, fmaf(h2, sw.z, x * sw.w)));
    float scale = 0.44721359549995793f;
    if (dyn_taps != nullptr && n_heads > 0) {
        const int hd = c / (C / n_heads);
        const float* dt = dyn_taps + (static_cast<size_t>(b) * n_heads + hd) * 4;
        acc = fmaf(x, dt[0], fmaf(h2, dt[1], fmaf(h1, dt[2], fmaf(h0, dt[3], acc))));
        scale = 1.0f / 3.0f;
    }
    out[static_cast<size_t>(b) * C + c] = (x + acc) * scale;
    hist[0 * C + c] = h1;
    hist[1 * C + c] = h2;
    hist[2 * C + c] = x;
}

__global__ void __launch_bounds__(256) k_sconv4_kv_seq(
    const float* __restrict__ k_cur, const float* __restrict__ k_w, const float* __restrict__ k_dyn,
    float* __restrict__ k_hist, float* __restrict__ k_trace, float* __restrict__ k_out,
    const float* __restrict__ v_cur, const float* __restrict__ v_w, const float* __restrict__ v_dyn,
    float* __restrict__ v_hist, float* __restrict__ v_trace, float* __restrict__ v_out,
    int T, int C, int n_heads) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const bool is_v = (blockIdx.y != 0u);
    const float* cur = is_v ? v_cur : k_cur;
    const float* static_w = is_v ? v_w : k_w;
    const float* dyn_taps = is_v ? v_dyn : k_dyn;
    float* history = is_v ? v_hist : k_hist;
    float* hist_trace = is_v ? v_trace : k_trace;
    float* out = is_v ? v_out : k_out;

    float h0 = history[0 * C + c];
    float h1 = history[1 * C + c];
    float h2 = history[2 * C + c];
    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    const bool has_dyn = (dyn_taps != nullptr && n_heads > 0);
    const int hd = has_dyn ? (c / (C / n_heads)) : 0;
    const float scale = has_dyn ? (1.0f / 3.0f) : 0.44721359549995793f;

    for (int t = 0; t < T; ++t) {
        const float x = cur[static_cast<size_t>(t) * C + c];
        float acc = fmaf(h0, sw.x, fmaf(h1, sw.y, fmaf(h2, sw.z, x * sw.w)));
        if (has_dyn) {
            const float* dt = dyn_taps + (static_cast<size_t>(t) * n_heads + hd) * 4;
            acc = fmaf(x, dt[0], fmaf(h2, dt[1], fmaf(h1, dt[2], fmaf(h0, dt[3], acc))));
        }
        out[static_cast<size_t>(t) * C + c] = (x + acc) * scale;
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (hist_trace != nullptr) {
            float* tr = hist_trace + static_cast<size_t>(t) * (3 * static_cast<size_t>(C));
            tr[0 * C + c] = h0;
            tr[1 * C + c] = h1;
            tr[2 * C + c] = h2;
        }
    }
    history[0 * C + c] = h0;
    history[1 * C + c] = h1;
    history[2 * C + c] = h2;
}

// Tree-topology ShortConv-4 for speculative tree verify (T <= 32 nodes):
// tree_lags[t * 3 + 0..2]: lag-(3, 2, 1) source indices; < 0 reads history[s + 3], >= 0 reads cur[s].
// Leaves `history` untouched and writes per-node post-step [3, C] history into `hist_trace[t]`.
template <bool ADD_OUT>
__global__ void __launch_bounds__(256) k_sconv4_tree_t(
    const float* __restrict__ cur,
    const float* __restrict__ static_w,
    const float* __restrict__ dyn_taps,
    const float* __restrict__ history,
    float* __restrict__ hist_trace,
    float* __restrict__ out,
    const int32_t* __restrict__ tree_lags,
    int T, int C, int n_heads) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float h_init0 = history[0 * C + c];
    const float h_init1 = history[1 * C + c];
    const float h_init2 = history[2 * C + c];
    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    const bool has_dyn = (dyn_taps != nullptr && n_heads > 0);
    const int hd = has_dyn ? (c / (C / n_heads)) : 0;
    const float scale = has_dyn ? (1.0f / 3.0f) : 0.44721359549995793f;

    auto fetch = [&](int s) -> float {
        if (s < 0) {
            return (s == -3) ? h_init0 : ((s == -2) ? h_init1 : h_init2);
        }
        return cur[static_cast<size_t>(s) * C + c];
    };

    for (int t = 0; t < T; ++t) {
        const float h0 = fetch(tree_lags[t * 3 + 0]);
        const float h1 = fetch(tree_lags[t * 3 + 1]);
        const float h2 = fetch(tree_lags[t * 3 + 2]);
        const float x  = cur[static_cast<size_t>(t) * C + c];
        float acc = fmaf(h0, sw.x, fmaf(h1, sw.y, fmaf(h2, sw.z, x * sw.w)));
        if (has_dyn) {
            const float* dt = dyn_taps + (static_cast<size_t>(t) * n_heads + hd) * 4;
            acc = fmaf(x, dt[0], fmaf(h2, dt[1], fmaf(h1, dt[2], fmaf(h0, dt[3], acc))));
        }
        const float y = (x + acc) * scale;
        if constexpr (ADD_OUT) {
            out[static_cast<size_t>(t) * C + c] += y;
        } else {
            out[static_cast<size_t>(t) * C + c] = y;
        }
        if (hist_trace != nullptr) {
            float* tr = hist_trace + static_cast<size_t>(t) * (3 * static_cast<size_t>(C));
            tr[0 * C + c] = h1;
            tr[1 * C + c] = h2;
            tr[2 * C + c] = x;
        }
    }
}

__global__ void __launch_bounds__(256) k_sconv4_kv_tree(
    const float* __restrict__ k_cur, const float* __restrict__ k_w, const float* __restrict__ k_dyn,
    const float* __restrict__ k_hist, float* __restrict__ k_trace, float* __restrict__ k_out,
    const float* __restrict__ v_cur, const float* __restrict__ v_w, const float* __restrict__ v_dyn,
    const float* __restrict__ v_hist, float* __restrict__ v_trace, float* __restrict__ v_out,
    const int32_t* __restrict__ tree_lags,
    int T, int C, int n_heads) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const bool is_v = (blockIdx.y != 0u);
    const float* cur = is_v ? v_cur : k_cur;
    const float* static_w = is_v ? v_w : k_w;
    const float* dyn_taps = is_v ? v_dyn : k_dyn;
    const float* history = is_v ? v_hist : k_hist;
    float* hist_trace = is_v ? v_trace : k_trace;
    float* out = is_v ? v_out : k_out;

    const float h_init0 = history[0 * C + c];
    const float h_init1 = history[1 * C + c];
    const float h_init2 = history[2 * C + c];
    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    const bool has_dyn = (dyn_taps != nullptr && n_heads > 0);
    const int hd = has_dyn ? (c / (C / n_heads)) : 0;
    const float scale = has_dyn ? (1.0f / 3.0f) : 0.44721359549995793f;

    auto fetch = [&](int s) -> float {
        if (s < 0) {
            return (s == -3) ? h_init0 : ((s == -2) ? h_init1 : h_init2);
        }
        return cur[static_cast<size_t>(s) * C + c];
    };

    for (int t = 0; t < T; ++t) {
        const float h0 = fetch(tree_lags[t * 3 + 0]);
        const float h1 = fetch(tree_lags[t * 3 + 1]);
        const float h2 = fetch(tree_lags[t * 3 + 2]);
        const float x  = cur[static_cast<size_t>(t) * C + c];
        float acc = fmaf(h0, sw.x, fmaf(h1, sw.y, fmaf(h2, sw.z, x * sw.w)));
        if (has_dyn) {
            const float* dt = dyn_taps + (static_cast<size_t>(t) * n_heads + hd) * 4;
            acc = fmaf(x, dt[0], fmaf(h2, dt[1], fmaf(h1, dt[2], fmaf(h0, dt[3], acc))));
        }
        out[static_cast<size_t>(t) * C + c] = (x + acc) * scale;
        if (hist_trace != nullptr) {
            float* tr = hist_trace + static_cast<size_t>(t) * (3 * static_cast<size_t>(C));
            tr[0 * C + c] = h1;
            tr[1 * C + c] = h2;
            tr[2 * C + c] = x;
        }
    }
}

// ============================================================================
// 4. QK/Rel L2 Clip + Weightless V RMSNorm + Log-Pos Tau
// ============================================================================

__device__ __forceinline__ float log_pos_tau_dev(int pos, int n_floor, float alpha) {
    const float r = static_cast<float>(pos + 1) / static_cast<float>(n_floor);
    return (r > 1.0f) ? (1.0f + alpha * __logf(r)) : 1.0f;
}

// Grid: (n_head + n_kv, B), Block: 32 (1 wave per head)
//   blockIdx.x in [0, n_head)         -> Q head h (L2 clip + optional tau) AND R head h (L2 clip + optional tau)
//   blockIdx.x in [n_head, n_head+n_kv) -> K head kh (L2 clip) AND V head kh (weightless RMSNorm)
__global__ void __launch_bounds__(32) k_qkvr_prep(
    float* __restrict__ q,
    float* __restrict__ r,
    float* __restrict__ k,
    float* __restrict__ v,
    const float* __restrict__ q_clip_scale, int q_clip_per_head,
    const float* __restrict__ r_clip_scale, int r_clip_per_head,
    const int32_t* __restrict__ pos_dev, int is_global,
    int B, int n_head, int n_kv, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float rms_eps,
    int log_floor, float log_alpha) {
    const int bid = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= B) return;
    const int lane = threadIdx.x;

    if (bid < n_head) {
        const int h = bid;
        const float tau = is_global ? log_pos_tau_dev(pos_dev[b], log_floor, log_alpha) : 1.0f;

        // Q [B, n_head, head_dim]
        float* qh = q + (static_cast<size_t>(b) * n_head + h) * head_dim;
        const float* qsc = q_clip_scale ? (q_clip_per_head ? (q_clip_scale + static_cast<size_t>(h) * head_dim) : q_clip_scale) : nullptr;
        float ss = 0.0f;
        for (int j = lane; j < head_dim; j += 32) {
            float val = qsc ? (qh[j] * qsc[j]) : qh[j];
            qh[j] = val;
            ss = fmaf(val, val, ss);
        }
        ss = wave32_sum(ss);
        const float q_fac = fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f)) * tau;
        for (int j = lane; j < head_dim; j += 32) {
            qh[j] *= q_fac;
        }

        // R [B, n_head, d_rel]
        float* rh = r + (static_cast<size_t>(b) * n_head + h) * d_rel;
        const float* rsc = r_clip_scale ? (r_clip_per_head ? (r_clip_scale + static_cast<size_t>(h) * d_rel) : r_clip_scale) : nullptr;
        float rss = 0.0f;
        for (int j = lane; j < d_rel; j += 32) {
            float val = rsc ? (rh[j] * rsc[j]) : rh[j];
            rh[j] = val;
            rss = fmaf(val, val, rss);
        }
        rss = wave32_sum(rss);
        const float r_fac = fminf(1.0f, rel_clip / (sqrtf(rss) + 1e-6f)) * tau;
        for (int j = lane; j < d_rel; j += 32) {
            rh[j] *= r_fac;
        }
    } else {
        const int kh = bid - n_head;
        if (kh >= n_kv) return;

        // K [B, n_kv, head_dim]: L2 clip (no scale)
        float* kptr = k + (static_cast<size_t>(b) * n_kv + kh) * head_dim;
        float kss = 0.0f;
        for (int j = lane; j < head_dim; j += 32) {
            const float val = kptr[j];
            kss = fmaf(val, val, kss);
        }
        kss = wave32_sum(kss);
        const float k_fac = fminf(1.0f, qk_clip / (sqrtf(kss) + 1e-6f));
        for (int j = lane; j < head_dim; j += 32) {
            kptr[j] *= k_fac;
        }

        // V [B, n_kv, head_dim]: weightless RMSNorm
        float* vptr = v + (static_cast<size_t>(b) * n_kv + kh) * head_dim;
        float vss = 0.0f;
        for (int j = lane; j < head_dim; j += 32) {
            const float val = vptr[j];
            vss = fmaf(val, val, vss);
        }
        vss = wave32_sum(vss);
        const float v_inv = rsqrtf(vss / static_cast<float>(head_dim) + rms_eps);
        for (int j = lane; j < head_dim; j += 32) {
            vptr[j] *= v_inv;
        }
    }
}

// ============================================================================
// 6. MoE Sigmoid + Bias Top-K Routing & SITU Activation
// ============================================================================

// Grid: (T,), Block: 32 (1 wave per token, wave32 register top-K, supports n_experts <= 256, top_k <= 16)
__global__ void __launch_bounds__(32) k_route_sigmoid_bias_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int T, int n_experts, int top_k, float route_scale) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int lane = threadIdx.x;
    const float* lrow = logits + static_cast<size_t>(t) * n_experts;
    const int n_slots = (n_experts + 31) >> 5;

    float probs[8];
    float scores[8];
    for (int s = 0; s < n_slots; ++s) {
        const int e = s * 32 + lane;
        if (e < n_experts) {
            const float p = 1.0f / (1.0f + expf(-lrow[e]));
            probs[s] = p;
            scores[s] = p + (bias ? bias[e] : 0.0f);
        } else {
            probs[s] = 0.0f;
            scores[s] = -1e38f;
        }
    }

    int32_t ids[16];
    float ps[16];
    float wsum = 0.0f;
    const float p0_lane0 = __shfl(probs[0], 0, 32);
    for (int k = 0; k < top_k; ++k) {
        float lv = -1e38f;
        float lp = 0.0f;
        int le = -1;
        for (int s = 0; s < n_slots; ++s) {
            const float sc = scores[s];
            if (sc > lv) {
                lv = sc;
                lp = probs[s];
                le = s * 32 + lane;
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(lv, off, 32);
            const float op = __shfl_xor(lp, off, 32);
            const int oe = __shfl_xor(le, off, 32);
            if (ov > lv || (ov == lv && oe >= 0 && (le < 0 || oe < le))) {
                lv = ov;
                lp = op;
                le = oe;
            }
        }
        if (le < 0) {
            le = 0;
            lp = p0_lane0;
        }
        if ((le & 31) == lane) {
            scores[le >> 5] = -1e38f;
        }
        if (lane == 0) {
            ids[k] = le;
            ps[k] = lp;
            wsum += lp;
        }
    }
    if (lane == 0) {
        const float inv_w = route_scale / (wsum + 1e-20f);
        int32_t* id_dst = out_ids + static_cast<size_t>(t) * top_k;
        float* w_dst = out_weights + static_cast<size_t>(t) * top_k;
        for (int k = 0; k < top_k; ++k) {
            id_dst[k] = ids[k];
            w_dst[k] = ps[k] * inv_w;
        }
    }
}

__device__ __forceinline__ float situ_f32(float g, float u, float inv_beta, float beta, float inv_lb, float lb) {
    const float sig = 1.0f / (1.0f + expf(-g));
    const float g_act = beta * tanhf(g * inv_beta) * sig;
    const float u_act = lb * tanhf(u * inv_lb);
    return g_act * u_act;
}

__global__ void __launch_bounds__(256) k_situ_concat(
    const float* __restrict__ gu,
    float* __restrict__ out,
    int rows, int inter, float beta, float lb) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_total = rows * inter;
    if (idx >= n_total) return;
    const int r = idx / inter;
    const int j = idx - r * inter;
    const float* row = gu + static_cast<size_t>(r) * (2 * inter);
    out[idx] = situ_f32(row[j], row[inter + j], 1.0f / beta, beta, 1.0f / lb, lb);
}

__global__ void __launch_bounds__(256) k_situ_interleaved(
    const float* __restrict__ gu,
    float* __restrict__ out,
    int n_total, float beta, float lb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_total) return;
    const float2 p = reinterpret_cast<const float2*>(gu)[i];
    out[i] = situ_f32(p.x, p.y, 1.0f / beta, beta, 1.0f / lb, lb);
}

__global__ void __launch_bounds__(256) k_situ_split(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n_total, float beta, float lb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_total) return;
    out[i] = situ_f32(gate[i], up[i], 1.0f / beta, beta, 1.0f / lb, lb);
}

__global__ void __launch_bounds__(256) k_softcap(float* __restrict__ x, int n, float cap, float inv_cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] * inv_cap);
}

__global__ void __launch_bounds__(256) k_add(const float* __restrict__ a, const float* __restrict__ b,
                                             float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void __launch_bounds__(256) k_deinterleave3(
    const float* __restrict__ src,
    float* __restrict__ out0,
    float* __restrict__ out1,
    float* __restrict__ out2,
    int M, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * D;
    if (idx >= total) return;
    const int m = idx / D;
    const int d = idx - m * D;
    const float* base = src + static_cast<size_t>(m) * (3 * D);
    out0[idx] = base[d];
    out1[idx] = base[D + d];
    out2[idx] = base[2 * D + d];
}

__global__ void __launch_bounds__(256) k_gather_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ idx,
    float* __restrict__ dst,
    int n_rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols || r >= n_rows) return;
    dst[static_cast<size_t>(r) * cols + c] = src[static_cast<size_t>(idx[r]) * cols + c];
}

__global__ void __launch_bounds__(256) k_scatter_add_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ idx,
    const float* __restrict__ weights,
    float* __restrict__ dst,
    int n_rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols || r >= n_rows) return;
    const float v = src[static_cast<size_t>(r) * cols + c] * weights[r];
    atomicAdd(&dst[static_cast<size_t>(idx[r]) * cols + c], v);
}

__global__ void __launch_bounds__(256) k_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

struct block_q8_0_tki {
    __half d;
    int8_t qs[32];
};

__global__ void __launch_bounds__(256) k_q8_0_dequant_f16(
    const block_q8_0_tki* __restrict__ w,
    __half* __restrict__ out_f16,
    int n_in, int n_out) {
    const int n_blk_row = n_in >> 5;
    const int total_blk = n_out * n_blk_row;
    const int bidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (bidx >= total_blk) return;
    const block_q8_0_tki* blk = w + bidx;
    const float d = __half2float(blk->d);
    __half* dst = out_f16 + static_cast<size_t>(bidx) * 32;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        dst[j] = __float2half(static_cast<float>(blk->qs[j]) * d);
    }
}

// ============================================================================
// 7. NVFP4 MoE & BF16 Small-Matrix Helpers
// ============================================================================

struct block_nvfp4_tki {
    uint8_t d[4];
    uint8_t qs[32];
};

__device__ __forceinline__ float tki_ue4m3_to_f32_half(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xFu;
    const uint32_t man = x & 0x7u;
    return (exp == 0) ? (static_cast<float>(man) * 0.0009765625f)
                      : __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

__device__ __constant__ float k_fp4_e2m1_x2[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
   -0.0f,-1.0f,-2.0f,-3.0f,-4.0f,-6.0f,-8.0f,-12.0f
};

__device__ __forceinline__ float fp4_e2m1_x2_reg(uint32_t nib) {
    // Branchless E2M1*2 decode from 4-bit nibble: {0,1,2,3,4,6,8,12} * (-1 if bit3)
    const uint32_t mag = nib & 7u;
    const float v = (mag <= 4u) ? static_cast<float>(mag)
                                : ((mag == 5u) ? 6.0f : ((mag == 6u) ? 8.0f : 12.0f));
    return (nib & 8u) ? -v : v;
}

// Grid: ((n_out + 7) / 8, n_ids), Block: 256 (8 waves, 1 wave per output row)
__global__ void __launch_bounds__(256) k_nvfp4_mmvq_ids(
    const uint8_t* __restrict__ w_exps,
    size_t expert_bytes,
    const float* __restrict__ expert_scales,
    const int32_t* __restrict__ ids_dev,
    int n_ids, int x_group,
    const float* __restrict__ x, int x_per_id,
    float* __restrict__ y,
    int n_in, int n_out) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 8 + wave;
    const int k = blockIdx.y;
    if (o >= n_out || k >= n_ids) return;

    const int eid = ids_dev[k];
    const int n_blk = n_in >> 6;
    const block_nvfp4_tki* row_w =
        reinterpret_cast<const block_nvfp4_tki*>(w_exps + static_cast<size_t>(eid) * expert_bytes)
        + static_cast<size_t>(o) * n_blk;
    const int x_idx = x_per_id ? k : (k / x_group);
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(x_idx) * n_in);

    float acc = 0.0f;
    const int n_sb = n_in >> 4; // 144 for 2304, 72 for 1152
    for (int sb = lane; sb < n_sb; sb += 32) {
        const int b = sb >> 2;
        const int s = sb & 3;
        const block_nvfp4_tki* blk = row_w + b;
        const float sc = tki_ue4m3_to_f32_half(blk->d[s]);
        // Load 8 bytes (16 nibbles) as two 32-bit words (block_nvfp4 is 36B = 4B-aligned!)
        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk->qs + s * 8);
        const uint32_t w0 = q32[0];
        const uint32_t w1 = q32[1];
        const float4 xa = x4[sb * 4 + 0];
        const float4 xb = x4[sb * 4 + 1];
        const float4 xc = x4[sb * 4 + 2];
        const float4 xd = x4[sb * 4 + 3];
        float sub = 0.0f;
        sub = fmaf(fp4_e2m1_x2_reg((w0 >>  0) & 0xFu), xa.x, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w0 >>  8) & 0xFu), xa.y, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w0 >> 16) & 0xFu), xa.z, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w0 >> 24) & 0xFu), xa.w, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w1 >>  0) & 0xFu), xb.x, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w1 >>  8) & 0xFu), xb.y, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w1 >> 16) & 0xFu), xb.z, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w1 >> 24) & 0xFu), xb.w, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w0 >>  4) & 0xFu), xc.x, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w0 >> 12) & 0xFu), xc.y, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w0 >> 20) & 0xFu), xc.z, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w0 >> 28) & 0xFu), xc.w, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w1 >>  4) & 0xFu), xd.x, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w1 >> 12) & 0xFu), xd.y, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w1 >> 20) & 0xFu), xd.z, sub);
        sub = fmaf(fp4_e2m1_x2_reg((w1 >> 28) & 0xFu), xd.w, sub);
        acc = fmaf(sc, sub, acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0) {
        const float esc = expert_scales ? expert_scales[eid] : 1.0f;
        y[static_cast<size_t>(k) * n_out + o] = acc * esc;
    }
}

__global__ void __launch_bounds__(256) k_nvfp4_dequant_f16(
    const block_nvfp4_tki* __restrict__ w,
    float scale,
    __half* __restrict__ out_f16,
    int n_in, int n_out) {
    const int n_sb_row = n_in >> 4;
    const int total_sb = n_out * n_sb_row;
    const int sb_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sb_idx >= total_sb) return;
    const int o = sb_idx / n_sb_row;
    const int sb = sb_idx - o * n_sb_row;
    const int b = sb >> 2;
    const int s = sb & 3;
    const block_nvfp4_tki* blk = w + static_cast<size_t>(o) * (n_in >> 6) + b;
    const float sc = tki_ue4m3_to_f32_half(blk->d[s]) * scale;
    const uint8_t* qs = blk->qs + s * 8;
    __half* dst = out_f16 + static_cast<size_t>(o) * n_in + sb * 16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t byte = qs[j];
        dst[j]     = __float2half(k_fp4_e2m1_x2[byte & 0x0Fu] * sc);
        dst[j + 8] = __float2half(k_fp4_e2m1_x2[byte >> 4]    * sc);
    }
}

// On-GPU MoE bucket sort (1 block of 256 threads; supports n_experts <= 256).
__global__ void __launch_bounds__(256) k_moe_group_tokens(
    const int32_t* __restrict__ route_ids,
    const float* __restrict__ route_w,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_tok_idx,
    float* __restrict__ exp_weights,
    int n_tok, int top_k, int n_experts) {
    __shared__ int32_t counts[256];
    __shared__ int32_t cursor[256];
    const int tid = threadIdx.x;
    const int n_ids = n_tok * top_k;
    if (tid < n_experts) counts[tid] = 0;
    __syncthreads();

    for (int i = tid; i < n_ids; i += 256) {
        const int e = route_ids[i];
        if (e >= 0 && e < n_experts) atomicAdd(&counts[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int32_t acc = 0;
        for (int e = 0; e < n_experts; ++e) {
            exp_offsets[e] = acc;
            cursor[e] = acc;
            acc += counts[e];
        }
        exp_offsets[n_experts] = acc;
    }
    __syncthreads();

    for (int i = tid; i < n_ids; i += 256) {
        const int e = route_ids[i];
        if (e >= 0 && e < n_experts) {
            const int32_t pos = atomicAdd(&cursor[e], 1);
            exp_tok_idx[pos] = i / top_k;
            exp_weights[pos] = route_w[i];
        }
    }
}

// Single-launch GPU grouped NVFP4 MoE GEMM: reads each active expert's weights ONCE per tile of 8 tokens!
// Grid: ((n_out + 7) / 8, n_experts), Block: 256 (8 waves, 1 wave per output row)
template <bool GATHER_X>
__global__ void __launch_bounds__(256) k_nvfp4_grouped_mm(
    const uint8_t* __restrict__ w_exps,
    size_t expert_bytes,
    const float* __restrict__ expert_scales,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tok_idx,
    const float* __restrict__ exp_weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_experts, int n_in, int n_out) {
    const int eid = blockIdx.y;
    if (eid >= n_experts) return;
    const int start = exp_offsets[eid];
    const int end = exp_offsets[eid + 1];
    if (start >= end) return;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 8 + wave;
    if (o >= n_out) return;

    const int n_blk = n_in >> 6;
    const int n_sb = n_in >> 4;
    const block_nvfp4_tki* row_w =
        reinterpret_cast<const block_nvfp4_tki*>(w_exps + static_cast<size_t>(eid) * expert_bytes)
        + static_cast<size_t>(o) * n_blk;
    const float esc = expert_scales ? expert_scales[eid] : 1.0f;

    for (int p0 = start; p0 < end; p0 += 8) {
        const int mc = (end - p0) < 8 ? (end - p0) : 8;
        const float4* x4_ptrs[8];
        int32_t tids[8];
        float wts[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < mc) {
                const int pos = p0 + j;
                tids[j] = exp_tok_idx[pos];
                wts[j] = exp_weights ? exp_weights[pos] : 1.0f;
                const int x_row = GATHER_X ? tids[j] : pos;
                x4_ptrs[j] = reinterpret_cast<const float4*>(x + static_cast<size_t>(x_row) * n_in);
            } else {
                x4_ptrs[j] = nullptr;
                tids[j] = 0;
                wts[j] = 0.0f;
            }
        }

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int sb = lane; sb < n_sb; sb += 32) {
            const int b = sb >> 2;
            const int s = sb & 3;
            const block_nvfp4_tki* blk = row_w + b;
            const float sc = tki_ue4m3_to_f32_half(blk->d[s]);
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk->qs + s * 8);
            const uint32_t w0 = q32[0];
            const uint32_t w1 = q32[1];
            const float f0  = fp4_e2m1_x2_reg((w0 >>  0) & 0xFu);
            const float f1  = fp4_e2m1_x2_reg((w0 >>  8) & 0xFu);
            const float f2  = fp4_e2m1_x2_reg((w0 >> 16) & 0xFu);
            const float f3  = fp4_e2m1_x2_reg((w0 >> 24) & 0xFu);
            const float f4  = fp4_e2m1_x2_reg((w1 >>  0) & 0xFu);
            const float f5  = fp4_e2m1_x2_reg((w1 >>  8) & 0xFu);
            const float f6  = fp4_e2m1_x2_reg((w1 >> 16) & 0xFu);
            const float f7  = fp4_e2m1_x2_reg((w1 >> 24) & 0xFu);
            const float f8  = fp4_e2m1_x2_reg((w0 >>  4) & 0xFu);
            const float f9  = fp4_e2m1_x2_reg((w0 >> 12) & 0xFu);
            const float f10 = fp4_e2m1_x2_reg((w0 >> 20) & 0xFu);
            const float f11 = fp4_e2m1_x2_reg((w0 >> 28) & 0xFu);
            const float f12 = fp4_e2m1_x2_reg((w1 >>  4) & 0xFu);
            const float f13 = fp4_e2m1_x2_reg((w1 >> 12) & 0xFu);
            const float f14 = fp4_e2m1_x2_reg((w1 >> 20) & 0xFu);
            const float f15 = fp4_e2m1_x2_reg((w1 >> 28) & 0xFu);

            for (int j = 0; j < mc; ++j) {
                const float4* xp = x4_ptrs[j];
                const float4 xa = xp[sb * 4 + 0];
                const float4 xb = xp[sb * 4 + 1];
                const float4 xc = xp[sb * 4 + 2];
                const float4 xd = xp[sb * 4 + 3];
                float sub = 0.0f;
                sub = fmaf(f0,  xa.x, sub); sub = fmaf(f1,  xa.y, sub);
                sub = fmaf(f2,  xa.z, sub); sub = fmaf(f3,  xa.w, sub);
                sub = fmaf(f4,  xb.x, sub); sub = fmaf(f5,  xb.y, sub);
                sub = fmaf(f6,  xb.z, sub); sub = fmaf(f7,  xb.w, sub);
                sub = fmaf(f8,  xc.x, sub); sub = fmaf(f9,  xc.y, sub);
                sub = fmaf(f10, xc.z, sub); sub = fmaf(f11, xc.w, sub);
                sub = fmaf(f12, xd.x, sub); sub = fmaf(f13, xd.y, sub);
                sub = fmaf(f14, xd.z, sub); sub = fmaf(f15, xd.w, sub);
                acc[j] = fmaf(sc, sub, acc[j]);
            }
        }
        for (int j = 0; j < mc; ++j) {
            const float sum = wave32_sum(acc[j]);
            if (lane == 0) {
                if constexpr (GATHER_X) {
                    y[static_cast<size_t>(p0 + j) * n_out + o] = sum * esc;
                } else {
                    atomicAdd(&y[static_cast<size_t>(tids[j]) * n_out + o], sum * esc * wts[j]);
                }
            }
        }
    }
}

// RDNA 3.5 (gfx1151) FP16->FP32 WMMA Grouped NVFP4 MoE Kernel (BM=16, BN=64, BK=32)
// Grid: ((n_out + 63) / 64, n_experts), Block: 128 (4 waves x 16 output rows)
// Uses __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 directly with register-dequantized NVFP4 B fragments
// and 1 KB LDS-cached FP16 X tiles (zero host sync, 100% HIP-graph capturable!).
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define TKI_HAS_GFX11_WMMA 1
#else
#define TKI_HAS_GFX11_WMMA 0
#endif

using tki_f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using tki_f32x8  = float    __attribute__((ext_vector_type(8)));

// RDNA 3.5 (gfx1151) Bank-Conflict-Free Coalesced FP16->FP32 WMMA Grouped NVFP4 MoE (BM=64, BN=64, BK=64)
// Grid: ((n_out + 63) / 64, n_experts), Block: 128 (4 waves: each wave computes up to 64 tokens x 16 rows!)
// Padded LDS [64][72] eliminates 16-way LDS bank conflicts; FP16 LUT + direct _Float16 multiply cuts dequant VALU 3x.
// Pure-register E2M1*2 -> _Float16 decode (2 integer ops, zero memory lookups, zero f32->f16 converts!)
__device__ __forceinline__ _Float16 fp4_e2m1_x2_f16_reg(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    uint16_t bits = (mag == 0u) ? 0u : ((mag == 1u) ? 0x3C00u : static_cast<uint16_t>(0x3C00u + (mag << 9)));
    bits |= static_cast<uint16_t>((nib & 8u) << 12);
    _Float16 h;
    __builtin_memcpy(&h, &bits, 2);
    return h;
}

template <bool GATHER_X>
__global__ void __launch_bounds__(256) k_nvfp4_grouped_wmma(
    const uint8_t* __restrict__ w_exps,
    size_t expert_bytes,
    const float* __restrict__ expert_scales,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tok_idx,
    const float* __restrict__ exp_weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_experts, int n_in, int n_out) {
#if TKI_HAS_GFX11_WMMA
    const int eid = blockIdx.y;
    if (eid >= n_experts) return;
    const int start = exp_offsets[eid];
    const int end = exp_offsets[eid + 1];
    if (start >= end) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..7 (8 waves -> BN=128 output rows!)
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n_cta = blockIdx.x * 128;
    const int n_wave = n_cta + wave * 16;
    const int n_row = n_wave + l16;
    const bool n_valid = (n_row < n_out);

    const int n_blk = n_in >> 6;
    const block_nvfp4_tki* exp_w =
        reinterpret_cast<const block_nvfp4_tki*>(w_exps + static_cast<size_t>(eid) * expert_bytes);
    const float esc = expert_scales ? expert_scales[eid] : 1.0f;

    // +8 half padding eliminates 16-way LDS bank conflicts! Total = 9 + 18 = 27 KB LDS.
    __shared__ _Float16 s_x[64][72];
    __shared__ _Float16 s_w[128][72];
    __shared__ int32_t s_tids[64];
    __shared__ float s_wts[64];

    for (int p0 = start; p0 < end; p0 += 64) {
        const int mc = (end - p0) < 64 ? (end - p0) : 64;
        if (tid < 64) {
            if (tid < mc) {
                const int pos = p0 + tid;
                s_tids[tid] = exp_tok_idx[pos];
                s_wts[tid] = exp_weights ? exp_weights[pos] : 1.0f;
            } else {
                s_tids[tid] = 0;
                s_wts[tid] = 0.0f;
            }
        }
        __syncthreads();

        tki_f32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
        tki_f32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
        tki_f32x8 c2 = {0, 0, 0, 0, 0, 0, 0, 0};
        tki_f32x8 c3 = {0, 0, 0, 0, 0, 0, 0, 0};

        const int m_pad = (mc + 15) & ~15;
        const int n_f4 = m_pad << 4;
        for (int b = 0; b < n_blk; ++b) {
            const int k0 = b << 6;
            // 1. 256 threads load s_x[mc][64] (up to 4 float4s/thread -> 2x faster than 128 threads!)
            for (int elem4 = tid; elem4 < n_f4; elem4 += 256) {
                const int m_ld = elem4 >> 4;
                const int k_ld = (elem4 & 15) << 2;
                if (m_ld < mc) {
                    const int x_row = GATHER_X ? s_tids[m_ld] : (p0 + m_ld);
                    const float4 xv = *reinterpret_cast<const float4*>(
                        x + static_cast<size_t>(x_row) * n_in + k0 + k_ld);
                    s_x[m_ld][k_ld + 0] = static_cast<_Float16>(xv.x);
                    s_x[m_ld][k_ld + 1] = static_cast<_Float16>(xv.y);
                    s_x[m_ld][k_ld + 2] = static_cast<_Float16>(xv.z);
                    s_x[m_ld][k_ld + 3] = static_cast<_Float16>(xv.w);
                } else {
                    s_x[m_ld][k_ld + 0] = static_cast<_Float16>(0.0f);
                    s_x[m_ld][k_ld + 1] = static_cast<_Float16>(0.0f);
                    s_x[m_ld][k_ld + 2] = static_cast<_Float16>(0.0f);
                    s_x[m_ld][k_ld + 3] = static_cast<_Float16>(0.0f);
                }
            }

            // 2. Coalesced register-only dequant of s_w[128][64]: 512 sub-blocks / 256 threads = 2 iters!
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 256;  // 0..511
                const int r_loc = idx >> 2;      // 0..127
                const int sb = idx & 3;          // 0..3
                const int r_glob = n_cta + r_loc;
                _Float16* dst = &s_w[r_loc][sb * 16];
                if (r_glob < n_out) {
                    const block_nvfp4_tki* blk = exp_w + static_cast<size_t>(r_glob) * n_blk + b;
                    const _Float16 sc = static_cast<_Float16>(tki_ue4m3_to_f32_half(blk->d[sb]));
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk->qs + sb * 8);
                    const uint32_t w0 = q32[0];
                    const uint32_t w1 = q32[1];
                    dst[0]  = fp4_e2m1_x2_f16_reg((w0 >>  0) & 0xFu) * sc;
                    dst[1]  = fp4_e2m1_x2_f16_reg((w0 >>  8) & 0xFu) * sc;
                    dst[2]  = fp4_e2m1_x2_f16_reg((w0 >> 16) & 0xFu) * sc;
                    dst[3]  = fp4_e2m1_x2_f16_reg((w0 >> 24) & 0xFu) * sc;
                    dst[4]  = fp4_e2m1_x2_f16_reg((w1 >>  0) & 0xFu) * sc;
                    dst[5]  = fp4_e2m1_x2_f16_reg((w1 >>  8) & 0xFu) * sc;
                    dst[6]  = fp4_e2m1_x2_f16_reg((w1 >> 16) & 0xFu) * sc;
                    dst[7]  = fp4_e2m1_x2_f16_reg((w1 >> 24) & 0xFu) * sc;
                    dst[8]  = fp4_e2m1_x2_f16_reg((w0 >>  4) & 0xFu) * sc;
                    dst[9]  = fp4_e2m1_x2_f16_reg((w0 >> 12) & 0xFu) * sc;
                    dst[10] = fp4_e2m1_x2_f16_reg((w0 >> 20) & 0xFu) * sc;
                    dst[11] = fp4_e2m1_x2_f16_reg((w0 >> 28) & 0xFu) * sc;
                    dst[12] = fp4_e2m1_x2_f16_reg((w1 >>  4) & 0xFu) * sc;
                    dst[13] = fp4_e2m1_x2_f16_reg((w1 >> 12) & 0xFu) * sc;
                    dst[14] = fp4_e2m1_x2_f16_reg((w1 >> 20) & 0xFu) * sc;
                    dst[15] = fp4_e2m1_x2_f16_reg((w1 >> 28) & 0xFu) * sc;
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) dst[i] = static_cast<_Float16>(0.0f);
                }
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                tki_f16x16 b_frag, a_frag;
                __builtin_memcpy(&b_frag, &s_w[wave * 16 + l16][ks * 16], sizeof(b_frag));
                __builtin_memcpy(&a_frag, &s_x[l16][ks * 16], sizeof(a_frag));
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
                if (mc > 16) {
                    __builtin_memcpy(&a_frag, &s_x[16 + l16][ks * 16], sizeof(a_frag));
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
                }
                if (mc > 32) {
                    __builtin_memcpy(&a_frag, &s_x[32 + l16][ks * 16], sizeof(a_frag));
                    c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c2);
                }
                if (mc > 48) {
                    __builtin_memcpy(&a_frag, &s_x[48 + l16][ks * 16], sizeof(a_frag));
                    c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c3);
                }
            }
            __syncthreads();
        }

        if (n_valid) {
            auto store_m = [&](int m_loc, float val) {
                if (m_loc < mc) {
                    if constexpr (GATHER_X) {
                        y[static_cast<size_t>(p0 + m_loc) * n_out + n_row] = val * esc;
                    } else {
                        atomicAdd(&y[static_cast<size_t>(s_tids[m_loc]) * n_out + n_row],
                                  val * esc * s_wts[m_loc]);
                    }
                }
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                store_m(2 * i + hi, c0[i]);
                if (mc > 16) store_m(16 + 2 * i + hi, c1[i]);
                if (mc > 32) store_m(32 + 2 * i + hi, c2[i]);
                if (mc > 48) store_m(48 + 2 * i + hi, c3[i]);
            }
        }
        __syncthreads();
    }
#else
    (void)w_exps; (void)expert_bytes; (void)expert_scales; (void)exp_offsets;
    (void)exp_tok_idx; (void)exp_weights; (void)x; (void)y; (void)n_experts; (void)n_in; (void)n_out;
#endif
}

// RDNA 3.5 (gfx1151) Bank-Conflict-Free Coalesced FP16->FP32 WMMA Grouped Q8_0 MoE (BM=64, BN=64, BK=64)
template <bool GATHER_X>
__global__ void __launch_bounds__(128) k_q8_0_grouped_wmma(
    const uint8_t* __restrict__ w_exps,
    size_t expert_bytes,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tok_idx,
    const float* __restrict__ exp_weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_experts, int n_in, int n_out) {
#if TKI_HAS_GFX11_WMMA
    const int eid = blockIdx.y;
    if (eid >= n_experts) return;
    const int start = exp_offsets[eid];
    const int end = exp_offsets[eid + 1];
    if (start >= end) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n_cta = blockIdx.x * 64;
    const int n_wave = n_cta + wave * 16;
    const int n_row = n_wave + l16;
    const bool n_valid = (n_row < n_out);

    const int n_blk = n_in >> 5;  // 32 elems per Q8_0 block (34 bytes)
    const uint8_t* exp_w = w_exps + static_cast<size_t>(eid) * expert_bytes;

    __shared__ _Float16 s_x[64][72];  // 9 KB (padded to avoid LDS bank conflicts)
    __shared__ _Float16 s_w[64][72];  // 9 KB
    __shared__ int32_t s_tids[64];
    __shared__ float s_wts[64];

    for (int p0 = start; p0 < end; p0 += 64) {
        const int mc = (end - p0) < 64 ? (end - p0) : 64;
        if (tid < 64) {
            if (tid < mc) {
                const int pos = p0 + tid;
                s_tids[tid] = exp_tok_idx[pos];
                s_wts[tid] = exp_weights ? exp_weights[pos] : 1.0f;
            } else {
                s_tids[tid] = 0;
                s_wts[tid] = 0.0f;
            }
        }
        __syncthreads();

        tki_f32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
        tki_f32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
        tki_f32x8 c2 = {0, 0, 0, 0, 0, 0, 0, 0};
        tki_f32x8 c3 = {0, 0, 0, 0, 0, 0, 0, 0};

        const int m_pad = (mc + 15) & ~15;
        const int n_f4 = m_pad << 4;
        for (int b0 = 0; b0 < n_blk; b0 += 2) {
            const int k0 = b0 << 5;
            // 1. Load s_x[mc][64]
            for (int elem4 = tid; elem4 < n_f4; elem4 += 128) {
                const int m_ld = elem4 >> 4;
                const int k_ld = (elem4 & 15) << 2;
                if (m_ld < mc) {
                    const int x_row = GATHER_X ? s_tids[m_ld] : (p0 + m_ld);
                    const float4 xv = *reinterpret_cast<const float4*>(
                        x + static_cast<size_t>(x_row) * n_in + k0 + k_ld);
                    s_x[m_ld][k_ld + 0] = static_cast<_Float16>(xv.x);
                    s_x[m_ld][k_ld + 1] = static_cast<_Float16>(xv.y);
                    s_x[m_ld][k_ld + 2] = static_cast<_Float16>(xv.z);
                    s_x[m_ld][k_ld + 3] = static_cast<_Float16>(xv.w);
                } else {
                    s_x[m_ld][k_ld + 0] = static_cast<_Float16>(0.0f);
                    s_x[m_ld][k_ld + 1] = static_cast<_Float16>(0.0f);
                    s_x[m_ld][k_ld + 2] = static_cast<_Float16>(0.0f);
                    s_x[m_ld][k_ld + 3] = static_cast<_Float16>(0.0f);
                }
            }

            // 2. Coalesced dequant of s_w[64][64]: 64 rows x 2 Q8_0 blocks = 128 blocks = 1 per thread!
            const int r_loc = tid >> 1;  // 0..63
            const int b_off = tid & 1;   // 0 or 1
            const int r_glob = n_cta + r_loc;
            _Float16* dst = &s_w[r_loc][b_off * 32];
            if (r_glob < n_out) {
                const uint8_t* bp = exp_w
                    + static_cast<size_t>(r_glob) * static_cast<size_t>(n_blk) * 34u
                    + static_cast<size_t>(b0 + b_off) * 34u;
                uint16_t d_bits;
                memcpy(&d_bits, bp, 2);
                const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    dst[i] = static_cast<_Float16>(static_cast<float>(qs[i]) * d);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) dst[i] = static_cast<_Float16>(0.0f);
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                tki_f16x16 b_frag, a_frag;
                __builtin_memcpy(&b_frag, &s_w[wave * 16 + l16][ks * 16], sizeof(b_frag));
                __builtin_memcpy(&a_frag, &s_x[l16][ks * 16], sizeof(a_frag));
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
                if (mc > 16) {
                    __builtin_memcpy(&a_frag, &s_x[16 + l16][ks * 16], sizeof(a_frag));
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
                }
                if (mc > 32) {
                    __builtin_memcpy(&a_frag, &s_x[32 + l16][ks * 16], sizeof(a_frag));
                    c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c2);
                }
                if (mc > 48) {
                    __builtin_memcpy(&a_frag, &s_x[48 + l16][ks * 16], sizeof(a_frag));
                    c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c3);
                }
            }
            __syncthreads();
        }

        if (n_valid) {
            auto store_m = [&](int m_loc, float val) {
                if (m_loc < mc) {
                    if constexpr (GATHER_X) {
                        y[static_cast<size_t>(p0 + m_loc) * n_out + n_row] = val;
                    } else {
                        atomicAdd(&y[static_cast<size_t>(s_tids[m_loc]) * n_out + n_row],
                                  val * s_wts[m_loc]);
                    }
                }
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                store_m(2 * i + hi, c0[i]);
                if (mc > 16) store_m(16 + 2 * i + hi, c1[i]);
                if (mc > 32) store_m(32 + 2 * i + hi, c2[i]);
                if (mc > 48) store_m(48 + 2 * i + hi, c3[i]);
            }
        }
        __syncthreads();
    }
#else
    (void)w_exps; (void)expert_bytes; (void)exp_offsets;
    (void)exp_tok_idx; (void)exp_weights; (void)x; (void)y; (void)n_experts; (void)n_in; (void)n_out;
#endif
}

// Single-launch GPU grouped Q8_0 MoE GEMM: reads each active Q8_0 expert row ONCE per 8-token tile!
// Grid: ((n_out + 7) / 8, n_experts), Block: 256 (8 waves, 1 wave per output row)
template <bool GATHER_X>
__global__ void __launch_bounds__(256) k_q8_0_grouped_mm(
    const uint8_t* __restrict__ w_exps,
    size_t expert_bytes,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tok_idx,
    const float* __restrict__ exp_weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_experts, int n_in, int n_out) {
    const int eid = blockIdx.y;
    if (eid >= n_experts) return;
    const int start = exp_offsets[eid];
    const int end = exp_offsets[eid + 1];
    if (start >= end) return;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 8 + wave;
    if (o >= n_out) return;

    const int n_blk = n_in >> 5;  // 32 elems per Q8_0 block (34 bytes each)
    const uint8_t* row_w = w_exps + static_cast<size_t>(eid) * expert_bytes
                         + static_cast<size_t>(o) * static_cast<size_t>(n_blk) * 34u;

    for (int p0 = start; p0 < end; p0 += 8) {
        const int mc = (end - p0) < 8 ? (end - p0) : 8;
        const float* x_ptrs[8];
        int32_t tids[8];
        float wts[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < mc) {
                const int pos = p0 + j;
                tids[j] = exp_tok_idx[pos];
                wts[j] = exp_weights ? exp_weights[pos] : 1.0f;
                const int x_row = GATHER_X ? tids[j] : pos;
                x_ptrs[j] = x + static_cast<size_t>(x_row) * n_in;
            } else {
                x_ptrs[j] = nullptr;
                tids[j] = 0;
                wts[j] = 0.0f;
            }
        }

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = lane; b < n_blk; b += 32) {
            const uint8_t* bp = row_w + static_cast<size_t>(b) * 34u;
            uint16_t d_bits;
            memcpy(&d_bits, bp, 2);
            const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
            const int base = b << 5;
            for (int j = 0; j < mc; ++j) {
                const float* xp = x_ptrs[j] + base;
                float sub = 0.0f;
#pragma unroll
                for (int q = 0; q < 32; q += 4) {
                    const float4 xv = *reinterpret_cast<const float4*>(xp + q);
                    sub = fmaf(static_cast<float>(qs[q + 0]), xv.x, sub);
                    sub = fmaf(static_cast<float>(qs[q + 1]), xv.y, sub);
                    sub = fmaf(static_cast<float>(qs[q + 2]), xv.z, sub);
                    sub = fmaf(static_cast<float>(qs[q + 3]), xv.w, sub);
                }
                acc[j] = fmaf(d, sub, acc[j]);
            }
        }
        for (int j = 0; j < mc; ++j) {
            const float sum = wave32_sum(acc[j]);
            if (lane == 0) {
                if constexpr (GATHER_X) {
                    y[static_cast<size_t>(p0 + j) * n_out + o] = sum;
                } else {
                    atomicAdd(&y[static_cast<size_t>(tids[j]) * n_out + o], sum * wts[j]);
                }
            }
        }
    }
}

// Direct in-register Q8_0 FP16->FP32 WMMA GEMM (BM=64, BN=64, BK=64, padded LDS [64][72])
// Eliminates global-memory Q8_0->FP16 dequant scratch + f32->f16 scratch round-trips!
// Grid: ((n_out + 63) / 64, (n_tok + 63) / 64), Block: 128 (4 waves x 16 output rows)
__global__ void __launch_bounds__(128) k_q8_0_wmma_gemm(
    const uint8_t* __restrict__ w_q8_0,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_tok, int n_in, int n_out) {
#if TKI_HAS_GFX11_WMMA
    const int n_cta = blockIdx.x * 64;
    const int m_cta = blockIdx.y * 64;
    if (n_cta >= n_out || m_cta >= n_tok) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n_row = n_cta + wave * 16 + l16;
    const bool n_valid = (n_row < n_out);
    const int mc = (n_tok - m_cta) < 64 ? (n_tok - m_cta) : 64;
    const int n_blk = n_in >> 5;

    __shared__ _Float16 s_x[64][72];
    __shared__ _Float16 s_w[64][72];

    tki_f32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    tki_f32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
    tki_f32x8 c2 = {0, 0, 0, 0, 0, 0, 0, 0};
    tki_f32x8 c3 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int m_pad = (mc + 15) & ~15;
    const int n_f4 = m_pad << 4;
    for (int b0 = 0; b0 < n_blk; b0 += 2) {
        const int k0 = b0 << 5;
        for (int elem4 = tid; elem4 < n_f4; elem4 += 128) {
            const int m_ld = elem4 >> 4;
            const int k_ld = (elem4 & 15) << 2;
            if (m_ld < mc) {
                const float4 xv = *reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(m_cta + m_ld) * n_in + k0 + k_ld);
                s_x[m_ld][k_ld + 0] = static_cast<_Float16>(xv.x);
                s_x[m_ld][k_ld + 1] = static_cast<_Float16>(xv.y);
                s_x[m_ld][k_ld + 2] = static_cast<_Float16>(xv.z);
                s_x[m_ld][k_ld + 3] = static_cast<_Float16>(xv.w);
            } else {
                s_x[m_ld][k_ld + 0] = static_cast<_Float16>(0.0f);
                s_x[m_ld][k_ld + 1] = static_cast<_Float16>(0.0f);
                s_x[m_ld][k_ld + 2] = static_cast<_Float16>(0.0f);
                s_x[m_ld][k_ld + 3] = static_cast<_Float16>(0.0f);
            }
        }
        const int r_loc = tid >> 1;
        const int b_off = tid & 1;
        const int r_glob = n_cta + r_loc;
        _Float16* dst = &s_w[r_loc][b_off * 32];
        if (r_glob < n_out) {
            const uint8_t* bp = w_q8_0
                + static_cast<size_t>(r_glob) * static_cast<size_t>(n_blk) * 34u
                + static_cast<size_t>(b0 + b_off) * 34u;
            uint16_t d_bits;
            memcpy(&d_bits, bp, 2);
            const _Float16 d = *reinterpret_cast<const _Float16*>(&d_bits);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                dst[i] = static_cast<_Float16>(qs[i]) * d;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) dst[i] = static_cast<_Float16>(0.0f);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            tki_f16x16 b_frag, a_frag;
            __builtin_memcpy(&b_frag, &s_w[wave * 16 + l16][ks * 16], sizeof(b_frag));
            __builtin_memcpy(&a_frag, &s_x[l16][ks * 16], sizeof(a_frag));
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
            if (mc > 16) {
                __builtin_memcpy(&a_frag, &s_x[16 + l16][ks * 16], sizeof(a_frag));
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
            }
            if (mc > 32) {
                __builtin_memcpy(&a_frag, &s_x[32 + l16][ks * 16], sizeof(a_frag));
                c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c2);
            }
            if (mc > 48) {
                __builtin_memcpy(&a_frag, &s_x[48 + l16][ks * 16], sizeof(a_frag));
                c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c3);
            }
        }
        __syncthreads();
    }

    if (n_valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m0 = 2 * i + hi;
            if (m0 < mc) y[static_cast<size_t>(m_cta + m0) * n_out + n_row] = c0[i];
            if (mc > 16) {
                const int m1 = 16 + 2 * i + hi;
                if (m1 < mc) y[static_cast<size_t>(m_cta + m1) * n_out + n_row] = c1[i];
            }
            if (mc > 32) {
                const int m2 = 32 + 2 * i + hi;
                if (m2 < mc) y[static_cast<size_t>(m_cta + m2) * n_out + n_row] = c2[i];
            }
            if (mc > 48) {
                const int m3 = 48 + 2 * i + hi;
                if (m3 < mc) y[static_cast<size_t>(m_cta + m3) * n_out + n_row] = c3[i];
            }
        }
    }
#else
    (void)w_q8_0; (void)x; (void)y; (void)n_tok; (void)n_in; (void)n_out;
#endif
}

// Grid: ((N + 7) / 8, M), Block: 256 (8 waves, 1 wave per output row)
__global__ void __launch_bounds__(256) k_bf16_matmul(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ y,
    int M, int N, int K) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + wave;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);
    const uint2* w2 = reinterpret_cast<const uint2*>(w_bf16 + static_cast<size_t>(n) * K);
    const int k4 = K >> 2;
    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const float4 xv = x4[i];
        const uint2 wv = w2[i];
        acc = fmaf(bf16_to_f32(wv.x & 0xFFFFu), xv.x, acc);
        acc = fmaf(bf16_to_f32(wv.x >> 16),     xv.y, acc);
        acc = fmaf(bf16_to_f32(wv.y & 0xFFFFu), xv.z, acc);
        acc = fmaf(bf16_to_f32(wv.y >> 16),     xv.w, acc);
    }
    acc = wave32_sum(acc);
    if (lane == 0) y[static_cast<size_t>(m) * N + n] = acc;
}

}  // namespace

extern "C" {

int tki_abi_version(void) {
    return TKI_ABI_VERSION;
}

int tki_attn_res_mix(tki_block_ptrs12_t bp, int n_blocks,
                     const float* cur, const float* queries, float* out,
                     int M, int n_queries, int D, float rms_eps, void* stream) {
    if (M <= 0 || n_queries <= 0 || D <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>(n_queries), static_cast<unsigned>(M));
    hipLaunchKernelGGL(k_attn_res_mix, grid, dim3(256), 0, s,
                       bp, n_blocks, cur, queries, out, M, n_queries, D, rms_eps);
    return static_cast<int>(hipGetLastError());
}

int tki_attn_res_mix_norm(tki_block_ptrs12_t bp, int n_blocks,
                          const float* cur, const float* query, const float* norm_w, float* out,
                          int M, int D, float rms_eps, void* stream) {
    if (M <= 0 || D <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_attn_res_mix_norm_fused, dim3(static_cast<unsigned>(M)), dim3(256), 0, s,
                       bp, n_blocks, cur, query, norm_w, out, M, D, rms_eps);
    return static_cast<int>(hipGetLastError());
}

int tki_attn_res_mix_multi(tki_block_ptrs12_t bp, int n_blocks,
                           const float* cur, const float* queries, float* out,
                           int M, int n_queries, int D, float rms_eps, void* stream) {
    if (M <= 0 || n_queries <= 0 || D <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (n_queries == 3) {
        hipLaunchKernelGGL((k_attn_res_mix_multi<3>), dim3(static_cast<unsigned>(M)), dim3(256), 0, s,
                           bp, n_blocks, cur, queries, out, M, D, rms_eps);
    } else if (n_queries == 4) {
        hipLaunchKernelGGL((k_attn_res_mix_multi<4>), dim3(static_cast<unsigned>(M)), dim3(256), 0, s,
                           bp, n_blocks, cur, queries, out, M, D, rms_eps);
    } else {
        return tki_attn_res_mix(bp, n_blocks, cur, queries, out, M, n_queries, D, rms_eps, stream);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_attn_res_mix3(tki_block_ptrs12_t bp, int n_blocks,
                      const float* cur, const float* queries,
                      tki_mut_fptr3_t out_ptrs, tki_fptr3_t norm_w,
                      int M, int D, float rms_eps, void* stream) {
    if (M <= 0 || D <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (norm_w.p[0] != nullptr) {
        hipLaunchKernelGGL((k_attn_res_mix3<true>), dim3(static_cast<unsigned>(M)), dim3(256), 0, s,
                           bp, n_blocks, cur, queries, out_ptrs, norm_w, M, D, rms_eps);
    } else {
        hipLaunchKernelGGL((k_attn_res_mix3<false>), dim3(static_cast<unsigned>(M)), dim3(256), 0, s,
                           bp, n_blocks, cur, queries, out_ptrs, norm_w, M, D, rms_eps);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_rmsnorm3(tki_mut_fptr3_t out_ptrs, tki_fptr3_t norm_w,
                 int M, int D, float rms_eps, void* stream) {
    if (M <= 0 || D <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_rmsnorm3, dim3(3, static_cast<unsigned>(M)), dim3(256), 0, s,
                       out_ptrs, norm_w, M, D, rms_eps);
    return static_cast<int>(hipGetLastError());
}

int tki_loop_ctrl_step(const float* cur, const float* msg_base,
                       int msg_stride_ch, int msg_ch,
                       const void* w_down, const void* w_gain, const void* w_forget,
                       int bf16_weights,
                       float* scratch_inv, float* scratch_gate,
                       float* out, int M, int D, int rank, float rms_eps, void* stream) {
    if (M <= 0 || D <= 0 || rank <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    float* inv_c = scratch_inv;
    float* inv_m = scratch_inv + M;
    hipLaunchKernelGGL(k_loop_ctrl_rms, dim3(static_cast<unsigned>(M)), dim3(256), 0, s,
                       cur, msg_base, msg_stride_ch, msg_ch, inv_c, inv_m, M, D, rms_eps);
    dim3 g_dn(static_cast<unsigned>(rank), static_cast<unsigned>(M >= 2 ? ((M + 7) / 8) : M));
    if (bf16_weights) {
        if (M >= 2) {
            hipLaunchKernelGGL((k_loop_ctrl_down_tiled<true>), g_dn, dim3(256), 0, s,
                               cur, msg_base, msg_stride_ch, msg_ch, inv_c, inv_m, w_down, scratch_gate, M, D, rank);
        } else {
            hipLaunchKernelGGL((k_loop_ctrl_down_hiocc<true>), g_dn, dim3(256), 0, s,
                               cur, msg_base, msg_stride_ch, msg_ch, inv_c, inv_m, w_down, scratch_gate, M, D, rank);
        }
        if (rank == 64) {
            if (M == 1) {
                hipLaunchKernelGGL((k_loop_ctrl_up_bf16_r64<1>), dim3(static_cast<unsigned>((D + 31) / 32), 1),
                                   dim3(256), 0, s,
                                   cur, msg_base, msg_stride_ch, msg_ch, scratch_gate, w_gain, w_forget, out, M, D);
            } else {
                hipLaunchKernelGGL((k_loop_ctrl_up_bf16_r64<8>),
                                   dim3(static_cast<unsigned>((D + 31) / 32), static_cast<unsigned>((M + 7) / 8)),
                                   dim3(256), 0, s,
                                   cur, msg_base, msg_stride_ch, msg_ch, scratch_gate, w_gain, w_forget, out, M, D);
            }
        } else {
            dim3 g_up(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(M));
            hipLaunchKernelGGL((k_loop_ctrl_up<true>), g_up, dim3(256), 0, s,
                               cur, msg_base, msg_stride_ch, msg_ch, scratch_gate, w_gain, w_forget, out, M, D, rank);
        }
    } else {
        if (M >= 2) {
            hipLaunchKernelGGL((k_loop_ctrl_down_tiled<false>), g_dn, dim3(256), 0, s,
                               cur, msg_base, msg_stride_ch, msg_ch, inv_c, inv_m, w_down, scratch_gate, M, D, rank);
        } else {
            hipLaunchKernelGGL((k_loop_ctrl_down_hiocc<false>), g_dn, dim3(256), 0, s,
                               cur, msg_base, msg_stride_ch, msg_ch, inv_c, inv_m, w_down, scratch_gate, M, D, rank);
        }
        dim3 g_up(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(M));
        hipLaunchKernelGGL((k_loop_ctrl_up<false>), g_up, dim3(256), 0, s,
                           cur, msg_base, msg_stride_ch, msg_ch, scratch_gate, w_gain, w_forget, out, M, D, rank);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_loop_ctrl_step3(tki_fptr3_t cur_in, const float* msg_base,
                        tki_ptr3_t w_down, tki_ptr3_t w_gain, tki_ptr3_t w_forget,
                        int bf16_weights,
                        float* scratch_inv, float* scratch_gate,
                        tki_mut_fptr3_t out_ptrs, int M, int D, int rank, float rms_eps,
                        void* stream) {
    if (M <= 0 || D <= 0 || rank <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    float* inv_c = scratch_inv;
    float* inv_m = scratch_inv + 3 * M;
    hipLaunchKernelGGL(k_loop_ctrl_rms3, dim3(3, static_cast<unsigned>(M)), dim3(256), 0, s,
                       cur_in, msg_base, inv_c, inv_m, M, D, rms_eps);
    dim3 g_dn(static_cast<unsigned>(rank), static_cast<unsigned>(M >= 2 ? ((M + 7) / 8) : M), 3);
    if (bf16_weights) {
        if (M >= 2) {
            hipLaunchKernelGGL((k_loop_ctrl_down_tiled3<true>), g_dn, dim3(256), 0, s,
                               cur_in, msg_base, inv_c, inv_m, w_down, scratch_gate, M, D, rank);
        } else {
            hipLaunchKernelGGL((k_loop_ctrl_down_hiocc3<true>), g_dn, dim3(256), 0, s,
                               cur_in, msg_base, inv_c, inv_m, w_down, scratch_gate, M, D, rank);
        }
        if (rank == 64) {
            if (M == 1) {
                hipLaunchKernelGGL((k_loop_ctrl_up3_bf16_r64<1>),
                                   dim3(static_cast<unsigned>((D + 31) / 32), 1, 3), dim3(256), 0, s,
                                   cur_in, msg_base, scratch_gate, w_gain, w_forget, out_ptrs, M, D);
            } else {
                hipLaunchKernelGGL((k_loop_ctrl_up3_bf16_r64<8>),
                                   dim3(static_cast<unsigned>((D + 31) / 32), static_cast<unsigned>((M + 7) / 8), 3),
                                   dim3(256), 0, s,
                                   cur_in, msg_base, scratch_gate, w_gain, w_forget, out_ptrs, M, D);
            }
        } else {
            dim3 g_up(static_cast<unsigned>((D + 63) / 64), static_cast<unsigned>(M), 3);
            hipLaunchKernelGGL((k_loop_ctrl_up3<true>), g_up, dim3(64), 0, s,
                               cur_in, msg_base, scratch_gate, w_gain, w_forget, out_ptrs, M, D, rank);
        }
    } else {
        if (M >= 2) {
            hipLaunchKernelGGL((k_loop_ctrl_down_tiled3<false>), g_dn, dim3(256), 0, s,
                               cur_in, msg_base, inv_c, inv_m, w_down, scratch_gate, M, D, rank);
        } else {
            hipLaunchKernelGGL((k_loop_ctrl_down_hiocc3<false>), g_dn, dim3(256), 0, s,
                               cur_in, msg_base, inv_c, inv_m, w_down, scratch_gate, M, D, rank);
        }
        dim3 g_up(static_cast<unsigned>((D + 63) / 64), static_cast<unsigned>(M), 3);
        hipLaunchKernelGGL((k_loop_ctrl_up3<false>), g_up, dim3(64), 0, s,
                           cur_in, msg_base, scratch_gate, w_gain, w_forget, out_ptrs, M, D, rank);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_sconv4_step_slots(const float* cur, const float* static_w, const float* dyn_taps,
                          float* const* history_ptrs, float* out,
                          int B, int C, int n_heads, void* stream) {
    if (B <= 0 || C <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>((C + 255) / 256), static_cast<unsigned>(B));
    hipLaunchKernelGGL((k_sconv4_step_slots_t<false>), grid, dim3(256), 0, s,
                       cur, static_w, dyn_taps, history_ptrs, out, B, C, n_heads);
    return static_cast<int>(hipGetLastError());
}

int tki_sconv4_step_slots_add(const float* cur, const float* static_w, const float* dyn_taps,
                              float* const* history_ptrs, float* accum,
                              int B, int C, int n_heads, void* stream) {
    if (B <= 0 || C <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>((C + 255) / 256), static_cast<unsigned>(B));
    hipLaunchKernelGGL((k_sconv4_step_slots_t<true>), grid, dim3(256), 0, s,
                       cur, static_w, dyn_taps, history_ptrs, accum, B, C, n_heads);
    return static_cast<int>(hipGetLastError());
}

int tki_sconv4_seq(const float* cur, const float* static_w, const float* dyn_taps,
                   float* history, float* out,
                   int T, int C, int n_heads, void* stream) {
    return tki_sconv4_seq_trace(cur, static_w, dyn_taps, history, nullptr, out, T, C, n_heads, stream);
}

int tki_sconv4_seq_trace(const float* cur, const float* static_w, const float* dyn_taps,
                         float* history, float* hist_trace, float* out,
                         int T, int C, int n_heads, void* stream) {
    if (T <= 0 || C <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>((C + 255) / 256));
    hipLaunchKernelGGL((k_sconv4_seq_t<false>), grid, dim3(256), 0, s,
                       cur, static_w, dyn_taps, history, hist_trace, out, T, C, n_heads);
    return static_cast<int>(hipGetLastError());
}

int tki_sconv4_seq_trace_add(const float* cur, const float* static_w, const float* dyn_taps,
                             float* history, float* hist_trace, float* accum,
                             int T, int C, int n_heads, void* stream) {
    if (T <= 0 || C <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>((C + 255) / 256));
    hipLaunchKernelGGL((k_sconv4_seq_t<true>), grid, dim3(256), 0, s,
                       cur, static_w, dyn_taps, history, hist_trace, accum, T, C, n_heads);
    return static_cast<int>(hipGetLastError());
}

int tki_sconv4_kv_step_slots(const float* k_cur, const float* k_w, const float* k_dyn,
                             float* const* k_hist_ptrs, float* k_out,
                             const float* v_cur, const float* v_w, const float* v_dyn,
                             float* const* v_hist_ptrs, float* v_out,
                             int B, int C, int n_heads, void* stream) {
    if (B <= 0 || C <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>((C + 255) / 256), static_cast<unsigned>(B), 2u);
    hipLaunchKernelGGL(k_sconv4_kv_step_slots, grid, dim3(256), 0, s,
                       k_cur, k_w, k_dyn, k_hist_ptrs, k_out,
                       v_cur, v_w, v_dyn, v_hist_ptrs, v_out, B, C, n_heads);
    return static_cast<int>(hipGetLastError());
}

int tki_sconv4_kv_seq_trace(const float* k_cur, const float* k_w, const float* k_dyn,
                            float* k_hist, float* k_trace, float* k_out,
                            const float* v_cur, const float* v_w, const float* v_dyn,
                            float* v_hist, float* v_trace, float* v_out,
                            int T, int C, int n_heads, void* stream) {
    if (T <= 0 || C <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>((C + 255) / 256), 2u);
    hipLaunchKernelGGL(k_sconv4_kv_seq, grid, dim3(256), 0, s,
                       k_cur, k_w, k_dyn, k_hist, k_trace, k_out,
                       v_cur, v_w, v_dyn, v_hist, v_trace, v_out, T, C, n_heads);
    return static_cast<int>(hipGetLastError());
}

int tki_sconv4_tree_trace(const float* cur, const float* static_w, const float* dyn_taps,
                          const float* history, float* hist_trace, float* out,
                          const int32_t* tree_lags, int T, int C, int n_heads, void* stream) {
    if (T <= 0 || C <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>((C + 255) / 256));
    hipLaunchKernelGGL((k_sconv4_tree_t<false>), grid, dim3(256), 0, s,
                       cur, static_w, dyn_taps, history, hist_trace, out, tree_lags, T, C, n_heads);
    return static_cast<int>(hipGetLastError());
}

int tki_sconv4_tree_trace_add(const float* cur, const float* static_w, const float* dyn_taps,
                              const float* history, float* hist_trace, float* accum,
                              const int32_t* tree_lags, int T, int C, int n_heads, void* stream) {
    if (T <= 0 || C <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>((C + 255) / 256));
    hipLaunchKernelGGL((k_sconv4_tree_t<true>), grid, dim3(256), 0, s,
                       cur, static_w, dyn_taps, history, hist_trace, accum, tree_lags, T, C, n_heads);
    return static_cast<int>(hipGetLastError());
}

int tki_sconv4_kv_tree_trace(const float* k_cur, const float* k_w, const float* k_dyn,
                             const float* k_hist, float* k_trace, float* k_out,
                             const float* v_cur, const float* v_w, const float* v_dyn,
                             const float* v_hist, float* v_trace, float* v_out,
                             const int32_t* tree_lags, int T, int C, int n_heads, void* stream) {
    if (T <= 0 || C <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>((C + 255) / 256), 2u);
    hipLaunchKernelGGL(k_sconv4_kv_tree, grid, dim3(256), 0, s,
                       k_cur, k_w, k_dyn, k_hist, k_trace, k_out,
                       v_cur, v_w, v_dyn, v_hist, v_trace, v_out, tree_lags, T, C, n_heads);
    return static_cast<int>(hipGetLastError());
}

int tki_qkvr_prep(float* q, float* r, float* k, float* v,
                  const float* q_clip_scale, int q_clip_per_head,
                  const float* r_clip_scale, int r_clip_per_head,
                  const int32_t* pos_dev, int is_global,
                  int B, int n_head, int n_kv, int head_dim, int d_rel,
                  float qk_clip, float rel_clip, float rms_eps,
                  int log_floor, float log_alpha, void* stream) {
    if (B <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>(n_head + n_kv), static_cast<unsigned>(B));
    hipLaunchKernelGGL(k_qkvr_prep, grid, dim3(32), 0, s,
                       q, r, k, v, q_clip_scale, q_clip_per_head,
                       r_clip_scale, r_clip_per_head, pos_dev, is_global,
                       B, n_head, n_kv, head_dim, d_rel,
                       qk_clip, rel_clip, rms_eps, log_floor, log_alpha);
    return static_cast<int>(hipGetLastError());
}

int tki_route_sigmoid_bias_topk(const float* logits, const float* bias,
                                int32_t* out_ids, float* out_weights,
                                int T, int n_experts, int top_k, float route_scale,
                                void* stream) {
    if (T <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_route_sigmoid_bias_topk, dim3(static_cast<unsigned>(T)), dim3(32), 0, s,
                       logits, bias, out_ids, out_weights, T, n_experts, top_k, route_scale);
    return static_cast<int>(hipGetLastError());
}

int tki_situ_concat(const float* gu, float* out,
                    int rows, int inter, float beta, float lb, void* stream) {
    const int n = rows * inter;
    if (n <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_situ_concat, dim3(static_cast<unsigned>((n + 255) / 256)), dim3(256), 0, s,
                       gu, out, rows, inter, beta, lb);
    return static_cast<int>(hipGetLastError());
}

int tki_situ_interleaved(const float* gu, float* out,
                         int rows, int inter, float beta, float lb, void* stream) {
    const int n = rows * inter;
    if (n <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_situ_interleaved, dim3(static_cast<unsigned>((n + 255) / 256)), dim3(256), 0, s,
                       gu, out, n, beta, lb);
    return static_cast<int>(hipGetLastError());
}

int tki_situ_split(const float* gate, const float* up, float* out,
                   int rows, int inter, float beta, float lb, void* stream) {
    const int n = rows * inter;
    if (n <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_situ_split, dim3(static_cast<unsigned>((n + 255) / 256)), dim3(256), 0, s,
                       gate, up, out, n, beta, lb);
    return static_cast<int>(hipGetLastError());
}

int tki_blas_create(void** out_handle) {
    if (!out_handle) return -1;
    hipblasHandle_t h = nullptr;
    hipblasStatus_t st = hipblasCreate(&h);
    if (st != HIPBLAS_STATUS_SUCCESS) return static_cast<int>(st);
    *out_handle = static_cast<void*>(h);
    return 0;
}

int tki_blas_destroy(void* handle) {
    if (!handle) return 0;
    return static_cast<int>(hipblasDestroy(static_cast<hipblasHandle_t>(handle)));
}

int tki_deinterleave3(const float* src, float* out0, float* out1, float* out2,
                      int M, int D, void* stream) {
    const int total = M * D;
    if (total <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_deinterleave3, dim3(static_cast<unsigned>((total + 255) / 256)),
                       dim3(256), 0, s, src, out0, out1, out2, M, D);
    return static_cast<int>(hipGetLastError());
}

int tki_gather_f32(const float* src, const int32_t* idx_dev, float* dst,
                   int n_rows, int cols, void* stream) {
    if (n_rows <= 0 || cols <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>((cols + 255) / 256), static_cast<unsigned>(n_rows));
    hipLaunchKernelGGL(k_gather_f32, grid, dim3(256), 0, s, src, idx_dev, dst, n_rows, cols);
    return static_cast<int>(hipGetLastError());
}

int tki_scatter_add_f32(const float* src, const int32_t* idx_dev, const float* weights_dev,
                        float* dst, int n_rows, int cols, void* stream) {
    if (n_rows <= 0 || cols <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>((cols + 255) / 256), static_cast<unsigned>(n_rows));
    hipLaunchKernelGGL(k_scatter_add_f32, grid, dim3(256), 0, s,
                       src, idx_dev, weights_dev, dst, n_rows, cols);
    return static_cast<int>(hipGetLastError());
}

int tki_q8_0_gemm_f16(void* blas_handle, const void* w_q8_0, const float* x_f32, float* y_f32,
                      void* scratch_w_f16, void* scratch_x_f16,
                      int n_tok, int n_in, int n_out, void* stream) {
    if (n_tok <= 0 || n_in <= 0 || n_out <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (n_tok >= 32 && (n_in % 64) == 0) {
        dim3 grid(static_cast<unsigned>((n_out + 63) / 64), static_cast<unsigned>((n_tok + 63) / 64));
        hipLaunchKernelGGL(k_q8_0_wmma_gemm, grid, dim3(128), 0, s,
                           static_cast<const uint8_t*>(w_q8_0), x_f32, y_f32, n_tok, n_in, n_out);
        return static_cast<int>(hipGetLastError());
    }
    const int total_blk = n_out * (n_in >> 5);
    hipLaunchKernelGGL(k_q8_0_dequant_f16, dim3(static_cast<unsigned>((total_blk + 255) / 256)),
                       dim3(256), 0, s,
                       static_cast<const block_q8_0_tki*>(w_q8_0),
                       static_cast<__half*>(scratch_w_f16), n_in, n_out);
    const int nx = n_tok * n_in;
    hipLaunchKernelGGL(k_f32_to_f16, dim3(static_cast<unsigned>((nx + 255) / 256)),
                       dim3(256), 0, s, x_f32, static_cast<__half*>(scratch_x_f16), nx);
    hipblasHandle_t h = static_cast<hipblasHandle_t>(blas_handle);
    hipblasSetStream(h, s);
    const float alpha = 1.0f, beta = 0.0f;
    hipblasStatus_t st = hipblasGemmEx(
        h, HIPBLAS_OP_T, HIPBLAS_OP_N,
        n_out, n_tok, n_in,
        &alpha,
        scratch_w_f16, HIP_R_16F, n_in,
        scratch_x_f16, HIP_R_16F, n_in,
        &beta,
        y_f32, HIP_R_32F, n_out,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    return (st == HIPBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(st);
}

int tki_nvfp4_gemm_f16(void* blas_handle, const void* w_nvfp4, float scale,
                       const float* x_f32, float* y_f32,
                       void* scratch_w_f16, void* scratch_x_f16,
                       int n_tok, int n_in, int n_out, void* stream) {
    if (n_tok <= 0 || n_in <= 0 || n_out <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int total_sb = n_out * (n_in >> 4);
    hipLaunchKernelGGL(k_nvfp4_dequant_f16, dim3(static_cast<unsigned>((total_sb + 255) / 256)),
                       dim3(256), 0, s,
                       static_cast<const block_nvfp4_tki*>(w_nvfp4), scale,
                       static_cast<__half*>(scratch_w_f16), n_in, n_out);
    const int nx = n_tok * n_in;
    hipLaunchKernelGGL(k_f32_to_f16, dim3(static_cast<unsigned>((nx + 255) / 256)),
                       dim3(256), 0, s, x_f32, static_cast<__half*>(scratch_x_f16), nx);
    hipblasHandle_t h = static_cast<hipblasHandle_t>(blas_handle);
    hipblasSetStream(h, s);
    const float alpha = 1.0f, beta = 0.0f;
    hipblasStatus_t st = hipblasGemmEx(
        h, HIPBLAS_OP_T, HIPBLAS_OP_N,
        n_out, n_tok, n_in,
        &alpha,
        scratch_w_f16, HIP_R_16F, n_in,
        scratch_x_f16, HIP_R_16F, n_in,
        &beta,
        y_f32, HIP_R_32F, n_out,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    return (st == HIPBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(st);
}

int tki_nvfp4_mmvq_ids(const void* w_exps, size_t expert_bytes,
                       const float* expert_scales,
                       const int32_t* ids_dev, int n_ids, int x_group,
                       const float* x, int x_per_id,
                       float* y, int n_in, int n_out, void* stream) {
    if (n_ids <= 0 || n_in <= 0 || n_out <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>((n_out + 7) / 8), static_cast<unsigned>(n_ids));
    hipLaunchKernelGGL(k_nvfp4_mmvq_ids, grid, dim3(256), 0, s,
                       static_cast<const uint8_t*>(w_exps), expert_bytes, expert_scales,
                       ids_dev, n_ids, x_group > 0 ? x_group : 1, x, x_per_id, y, n_in, n_out);
    return static_cast<int>(hipGetLastError());
}

int tki_nvfp4_dequant_f16(const void* w_nvfp4, float scale,
                          void* out_f16, int n_in, int n_out, void* stream) {
    const int total_sb = n_out * (n_in >> 4);
    if (total_sb <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_nvfp4_dequant_f16, dim3(static_cast<unsigned>((total_sb + 255) / 256)),
                       dim3(256), 0, s,
                       static_cast<const block_nvfp4_tki*>(w_nvfp4), scale,
                       static_cast<__half*>(out_f16), n_in, n_out);
    return static_cast<int>(hipGetLastError());
}

int tki_moe_group_tokens(const int32_t* route_ids, const float* route_w,
                         int32_t* exp_offsets, int32_t* exp_tok_idx, float* exp_weights,
                         int n_tok, int top_k, int n_experts, void* stream) {
    if (n_tok <= 0 || top_k <= 0 || n_experts <= 0 || n_experts > 256) return -1;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_moe_group_tokens, dim3(1), dim3(256), 0, s,
                       route_ids, route_w, exp_offsets, exp_tok_idx, exp_weights,
                       n_tok, top_k, n_experts);
    return static_cast<int>(hipGetLastError());
}

int tki_nvfp4_grouped_mm(const void* w_exps, size_t expert_bytes,
                         const float* expert_scales,
                         const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                         const float* exp_weights,
                         const float* x, float* y,
                         int n_experts, int n_in, int n_out, int gather_x, void* stream) {
    if (n_experts <= 0 || n_in <= 0 || n_out <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const bool gx = (gather_x & 1) != 0;
    const bool use_wmma = (gather_x & 2) != 0;
    if (use_wmma) {
        dim3 grid(static_cast<unsigned>((n_out + 127) / 128), static_cast<unsigned>(n_experts));
        if (gx) {
            hipLaunchKernelGGL((k_nvfp4_grouped_wmma<true>), grid, dim3(256), 0, s,
                               static_cast<const uint8_t*>(w_exps), expert_bytes, expert_scales,
                               exp_offsets, exp_tok_idx, exp_weights, x, y, n_experts, n_in, n_out);
        } else {
            hipLaunchKernelGGL((k_nvfp4_grouped_wmma<false>), grid, dim3(256), 0, s,
                               static_cast<const uint8_t*>(w_exps), expert_bytes, expert_scales,
                               exp_offsets, exp_tok_idx, exp_weights, x, y, n_experts, n_in, n_out);
        }
    } else {
        dim3 grid(static_cast<unsigned>((n_out + 7) / 8), static_cast<unsigned>(n_experts));
        if (gx) {
            hipLaunchKernelGGL((k_nvfp4_grouped_mm<true>), grid, dim3(256), 0, s,
                               static_cast<const uint8_t*>(w_exps), expert_bytes, expert_scales,
                               exp_offsets, exp_tok_idx, exp_weights, x, y, n_experts, n_in, n_out);
        } else {
            hipLaunchKernelGGL((k_nvfp4_grouped_mm<false>), grid, dim3(256), 0, s,
                               static_cast<const uint8_t*>(w_exps), expert_bytes, expert_scales,
                               exp_offsets, exp_tok_idx, exp_weights, x, y, n_experts, n_in, n_out);
        }
    }
    return static_cast<int>(hipGetLastError());
}

int tki_q8_0_grouped_mm(const void* w_exps, size_t expert_bytes,
                        const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                        const float* exp_weights,
                        const float* x, float* y,
                        int n_experts, int n_in, int n_out, int gather_x, void* stream) {
    if (n_experts <= 0 || n_in <= 0 || n_out <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const bool gx = (gather_x & 1) != 0;
    const bool use_wmma = (gather_x & 2) != 0;
    if (use_wmma) {
        dim3 grid(static_cast<unsigned>((n_out + 63) / 64), static_cast<unsigned>(n_experts));
        if (gx) {
            hipLaunchKernelGGL((k_q8_0_grouped_wmma<true>), grid, dim3(128), 0, s,
                               static_cast<const uint8_t*>(w_exps), expert_bytes,
                               exp_offsets, exp_tok_idx, exp_weights, x, y, n_experts, n_in, n_out);
        } else {
            hipLaunchKernelGGL((k_q8_0_grouped_wmma<false>), grid, dim3(128), 0, s,
                               static_cast<const uint8_t*>(w_exps), expert_bytes,
                               exp_offsets, exp_tok_idx, exp_weights, x, y, n_experts, n_in, n_out);
        }
    } else {
        dim3 grid(static_cast<unsigned>((n_out + 7) / 8), static_cast<unsigned>(n_experts));
        if (gx) {
            hipLaunchKernelGGL((k_q8_0_grouped_mm<true>), grid, dim3(256), 0, s,
                               static_cast<const uint8_t*>(w_exps), expert_bytes,
                               exp_offsets, exp_tok_idx, exp_weights, x, y, n_experts, n_in, n_out);
        } else {
            hipLaunchKernelGGL((k_q8_0_grouped_mm<false>), grid, dim3(256), 0, s,
                               static_cast<const uint8_t*>(w_exps), expert_bytes,
                               exp_offsets, exp_tok_idx, exp_weights, x, y, n_experts, n_in, n_out);
        }
    }
    return static_cast<int>(hipGetLastError());
}

int tki_bf16_matmul(const float* x, const uint16_t* w_bf16, float* y,
                    int M, int N, int K, void* stream) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    dim3 grid(static_cast<unsigned>((N + 7) / 8), static_cast<unsigned>(M));
    hipLaunchKernelGGL(k_bf16_matmul, grid, dim3(256), 0, s, x, w_bf16, y, M, N, K);
    return static_cast<int>(hipGetLastError());
}

int tki_softcap(float* x, int n, float cap, void* stream) {
    if (n <= 0 || cap <= 0.0f) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_softcap, dim3(static_cast<unsigned>((n + 255) / 256)), dim3(256), 0, s,
                       x, n, cap, 1.0f / cap);
    return static_cast<int>(hipGetLastError());
}

int tki_add(const float* a, const float* b, float* out, int n, void* stream) {
    if (n <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_add, dim3(static_cast<unsigned>((n + 255) / 256)), dim3(256), 0, s,
                       a, b, out, n);
    return static_cast<int>(hipGetLastError());
}

int tki_copy_f32(const float* src, float* dst, size_t n_floats, void* stream) {
    if (n_floats == 0) return 0;
    return static_cast<int>(hipMemcpyAsync(dst, src, n_floats * sizeof(float),
                                           hipMemcpyDeviceToDevice,
                                           static_cast<hipStream_t>(stream)));
}

}  // extern "C"
