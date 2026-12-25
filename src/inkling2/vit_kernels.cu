// src/inkling2/vit_kernels.cu - Inkling-2-Mini 23-layer ViT HIP kernels
//
// Wave32-native for AMD RDNA 3.5 (gfx1151): LayerNorm, pairwise axial 2D RoPE,
// bidirectional self-attention (head_dim=64), exact GELU, LayerScale residual add,
// and hipBLAS FP16 WMMA BF16 linear + bias.
// Ported from Strata (`engine/src/inkling2/ink_vision.h`, MIT License).
// SPDX-License-Identifier: MIT

#include "talus_inkling2_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float vit_bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ float vit_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float vit_block_sum_256(float v, float* sh) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    v = vit_warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < 8) ? sh[lane] : 0.0f;
        v = vit_warp_sum(v);
        if (lane == 0) sh[0] = v;
    }
    __syncthreads();
    return sh[0];
}

__global__ void __launch_bounds__(256) k_vit_layernorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int rows, int D, float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8];
    const float* xr = x + static_cast<size_t>(r) * D;
    float* yr = out + static_cast<size_t>(r) * D;

    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) sum += xr[d];
    const float mean = vit_block_sum_256(sum, sh) / static_cast<float>(D);

    float var = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float df = xr[d] - mean;
        var += df * df;
    }
    const float inv = rsqrtf(vit_block_sum_256(var, sh) / static_cast<float>(D) + eps);
    for (int d = tid; d < D; d += 256) {
        const float n = (xr[d] - mean) * inv;
        yr[d] = (w ? n * w[d] : n) + (b ? b[d] : 0.0f);
    }
}

__global__ void __launch_bounds__(256) k_vit_rope_2d(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int S, int n_head, int head_dim) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int j2 = threadIdx.x * 2;
    if (t >= S || h >= n_head || j2 + 1 >= head_dim) return;

    const float c0 = cos_tbl[static_cast<size_t>(t) * head_dim + j2];
    const float s0 = sin_tbl[static_cast<size_t>(t) * head_dim + j2];
    const float c1 = cos_tbl[static_cast<size_t>(t) * head_dim + j2 + 1];
    const float s1 = sin_tbl[static_cast<size_t>(t) * head_dim + j2 + 1];

    const size_t base = (static_cast<size_t>(t) * n_head + h) * head_dim + j2;
    const float q0 = q[base], q1 = q[base + 1];
    q[base]     = q0 * c0 - q1 * s0;
    q[base + 1] = q1 * c1 + q0 * s1;

    const float k0 = k[base], k1 = k[base + 1];
    k[base]     = k0 * c0 - k1 * s0;
    k[base + 1] = k1 * c1 + k0 * s1;
}

// Bidirectional self-attention for head_dim == 64: 1 wave32 per (head, qi), 2 elems/lane.
__global__ void __launch_bounds__(32) k_vit_attn_bidir_64(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int S, int n_head) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    if (h >= n_head || qi >= S) return;
    const int lane = threadIdx.x;
    const float scale = 0.125f;  // 1 / sqrt(64)

    const size_t qbase = (static_cast<size_t>(qi) * n_head + h) * 64 + lane * 2;
    const float q0 = q[qbase];
    const float q1 = q[qbase + 1];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    for (int ki = 0; ki < S; ++ki) {
        const size_t kbase = (static_cast<size_t>(ki) * n_head + h) * 64 + lane * 2;
        const float k0 = k[kbase];
        const float k1 = k[kbase + 1];
        const float v0 = v[kbase];
        const float v1 = v[kbase + 1];
        float dot = vit_warp_sum(q0 * k0 + q1 * k1) * scale;
        if (dot > m_max) {
            const float ex = (l_sum > 0.0f) ? __expf(m_max - dot) : 0.0f;
            l_sum = l_sum * ex + 1.0f;
            o0 = fmaf(o0, ex, v0);
            o1 = fmaf(o1, ex, v1);
            m_max = dot;
        } else {
            const float w = __expf(dot - m_max);
            l_sum += w;
            o0 = fmaf(w, v0, o0);
            o1 = fmaf(w, v1, o1);
        }
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[qbase]     = o0 * inv;
    out[qbase + 1] = o1 * inv;
}

__global__ void __launch_bounds__(256) k_vit_gelu_exact(float* __restrict__ x, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

__global__ void __launch_bounds__(256) k_vit_layerscale_add(
    float* __restrict__ cur,
    const float* __restrict__ proj,
    const float* __restrict__ gamma,
    int rows, int D) {
    const int r = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (r >= rows || d >= D) return;
    const size_t idx = static_cast<size_t>(r) * D + d;
    cur[idx] = fmaf(gamma[d], proj[idx], cur[idx]);
}

__global__ void __launch_bounds__(256) k_vit_bf16_to_f16(
    const uint16_t* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(vit_bf16_to_f32(src[i]));
}

__global__ void __launch_bounds__(256) k_vit_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void __launch_bounds__(256) k_vit_add_bias(
    float* __restrict__ y, const float* __restrict__ bias, int M, int N) {
    const int r = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (r >= M || c >= N) return;
    y[static_cast<size_t>(r) * N + c] += bias[c];
}

}  // namespace

extern "C" {

int tki_vit_layernorm(const float* x, const float* w, const float* b, float* out,
                      int rows, int D, float eps, void* stream) {
    if (rows <= 0 || D <= 0) return 0;
    hipLaunchKernelGGL(k_vit_layernorm, dim3(static_cast<unsigned>(rows)), dim3(256), 0,
                       static_cast<hipStream_t>(stream), x, w, b, out, rows, D, eps);
    return static_cast<int>(hipGetLastError());
}

int tki_vit_rope_2d(float* q, float* k, const float* cos_tbl, const float* sin_tbl,
                    int S, int n_head, int head_dim, void* stream) {
    if (S <= 0 || n_head <= 0) return 0;
    dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(S));
    hipLaunchKernelGGL(k_vit_rope_2d, grid, dim3(static_cast<unsigned>(head_dim / 2)), 0,
                       static_cast<hipStream_t>(stream), q, k, cos_tbl, sin_tbl, S, n_head, head_dim);
    return static_cast<int>(hipGetLastError());
}

int tki_vit_attn_bidir(const float* q, const float* k, const float* v, float* out,
                       int S, int n_head, int head_dim, void* stream) {
    if (S <= 0 || n_head <= 0) return 0;
    if (head_dim != 64) return -2;
    dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(S));
    hipLaunchKernelGGL(k_vit_attn_bidir_64, grid, dim3(32), 0,
                       static_cast<hipStream_t>(stream), q, k, v, out, S, n_head);
    return static_cast<int>(hipGetLastError());
}

int tki_vit_gelu_exact(float* x, int n, void* stream) {
    if (n <= 0) return 0;
    hipLaunchKernelGGL(k_vit_gelu_exact, dim3(static_cast<unsigned>((n + 255) / 256)), dim3(256), 0,
                       static_cast<hipStream_t>(stream), x, n);
    return static_cast<int>(hipGetLastError());
}

int tki_vit_layerscale_add(float* cur, const float* proj, const float* gamma,
                           int rows, int D, void* stream) {
    if (rows <= 0 || D <= 0) return 0;
    dim3 grid(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(rows));
    hipLaunchKernelGGL(k_vit_layerscale_add, grid, dim3(256), 0,
                       static_cast<hipStream_t>(stream), cur, proj, gamma, rows, D);
    return static_cast<int>(hipGetLastError());
}

int tki_vit_bf16_gemm_bias(void* blas_handle, const uint16_t* w_bf16, const float* bias,
                           const float* x_f32, float* y_f32,
                           void* scratch_w_f16, void* scratch_x_f16,
                           int M, int K, int N, void* stream) {
    if (M <= 0 || K <= 0 || N <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    __half* wf = static_cast<__half*>(scratch_w_f16);
    __half* xf = static_cast<__half*>(scratch_x_f16);
    const size_t nw = static_cast<size_t>(N) * K;
    const size_t nx = static_cast<size_t>(M) * K;
    hipLaunchKernelGGL(k_vit_bf16_to_f16, dim3(static_cast<unsigned>((nw + 255) / 256)), dim3(256), 0, s,
                       w_bf16, wf, nw);
    hipLaunchKernelGGL(k_vit_f32_to_f16, dim3(static_cast<unsigned>((nx + 255) / 256)), dim3(256), 0, s,
                       x_f32, xf, nx);

    hipblasHandle_t h = static_cast<hipblasHandle_t>(blas_handle);
    hipblasSetStream(h, s);
    const float alpha = 1.0f, beta = 0.0f;
    hipblasStatus_t st = hipblasGemmEx(
        h, HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K,
        &alpha,
        wf, HIP_R_16F, K,
        xf, HIP_R_16F, K,
        &beta,
        y_f32, HIP_R_32F, N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    if (st != HIPBLAS_STATUS_SUCCESS) return -10 - static_cast<int>(st);
    if (bias != nullptr) {
        dim3 grid(static_cast<unsigned>((N + 255) / 256), static_cast<unsigned>(M));
        hipLaunchKernelGGL(k_vit_add_bias, grid, dim3(256), 0, s, y_f32, bias, M, N);
    }
    return static_cast<int>(hipGetLastError());
}

}  // extern "C"
