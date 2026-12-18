// Native Pixtral 30-layer Vision Tower + 2x2 Patch-Merge Projector for NemoChonk.
//
// Semantics follow Mistral 5 Nano params.json and llama.cpp tools/mtmd/models/pixtral.cpp
// + tools/mtmd/mtmd-image.cpp (MIT, see THIRD_PARTY_NOTICES.md):
// - Image decode via vendored stb_image.h (third_party/stb)
// - OpenCV INTER_CUBIC float32 resize (a = -0.75, no antialiasing/clipping) + longest-edge align=28
// - Patch conv2d (14x14x3 -> 2048) + pre_ln RMSNorm
// - 30 ViT blocks: RMSNorm -> Q/K/V BF16 GEMM (FP32 acc) -> 2D interleaved RoPE (theta=10000) ->
//   bidirectional self-attention (16H x 128) -> attn_out + residual -> RMSNorm -> SwiGLU FFN (6144) + residual
// - Patch merger: mm.input_norm RMSNorm -> 2x2 unfold (8192) -> mm.patch_merger F32 GEMM (2048)
// - Projector: mm.1 BF16 GEMM (2048 -> 3072) -> GELU-tanh -> mm.2 BF16 GEMM (3072 -> 3072)
// - Row break insertion: v.token_embd.img_break inserted after each merged row except the last
//   (total output rows = p_x * p_y + p_y - 1).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"

#include "talus_nemochonk_kernels.h"
#include "nemochonk_lt.hpp"

namespace {

constexpr int WS = 32;

static void set_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg.c_str());
}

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

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t r = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + r) >> 16);
}

__device__ __forceinline__ float bf16_to_f32_u(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = f32_to_bf16_rn(src[i]);
}

__global__ void k_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i2 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n2 = n >> 1;
    if (i2 < n2) {
        const uint32_t pair = reinterpret_cast<const uint32_t*>(src)[i2];
        float2 v;
        v.x = __uint_as_float((pair & 0xFFFFu) << 16);
        v.y = __uint_as_float(pair & 0xFFFF0000u);
        reinterpret_cast<float2*>(dst)[i2] = v;
    } else if (i2 == n2 && (n & 1)) {
        dst[n - 1] = bf16_to_f32_u(src[n - 1]);
    }
}

// Fused RMSNorm(F32) -> BF16 directly (eliminates FP32 norm buffer + separate cast).
__global__ void __launch_bounds__(256) k_vit_rms_norm_bf16(
    const float* __restrict__ x, const float* __restrict__ w,
    uint16_t* __restrict__ y, int cols, float eps) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const float* xr = x + static_cast<size_t>(r) * cols;
    uint16_t* yr = y + static_cast<size_t>(r) * cols;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / static_cast<float>(cols) + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        yr[i] = f32_to_bf16_rn(xr[i] * inv * w[i]);
    }
}

// Fused 2D Pixtral RoPE + [N][H][HD] BF16 -> [H][N][HD] BF16 transpose (zero FP32 Q/K roundtrip!).
__global__ void k_pixtral_rope_2d_bf16_to_hnd(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
    int n_patches, int nx, int n_heads, int d_head, float theta) {
    const int p = blockIdx.y;
    const int h = blockIdx.x;
    const int pair = threadIdx.x;
    const int half_pairs = d_head / 4;
    if (p >= n_patches || h >= n_heads || pair >= d_head / 2) return;

    const int pos_h = p / nx;
    const int pos_w = p - pos_h * nx;
    float angle;
    if (pair < half_pairs) {
        angle = static_cast<float>(pos_h) * powf(theta, -static_cast<float>(4 * pair) / static_cast<float>(d_head));
    } else {
        const int j = pair - half_pairs;
        angle = static_cast<float>(pos_w) * powf(theta, -static_cast<float>(4 * j + 2) / static_cast<float>(d_head));
    }
    const float c = cosf(angle);
    const float s = sinf(angle);
    const uint16_t* sr = src + (static_cast<size_t>(p) * n_heads + h) * d_head;
    uint16_t* dr = dst + (static_cast<size_t>(h) * n_patches + p) * d_head;
    const int i0 = 2 * pair;
    const float x0 = bf16_to_f32_u(sr[i0]);
    const float x1 = bf16_to_f32_u(sr[i0 + 1]);
    dr[i0]     = f32_to_bf16_rn(x0 * c - x1 * s);
    dr[i0 + 1] = f32_to_bf16_rn(x0 * s + x1 * c);
}

// Direct [N][H][HD] BF16 -> [H][N][HD] BF16 transpose for V.
__global__ void k_nhd_bf16_to_hnd_bf16(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                                       int N, int H, int HD) {
    const int p = blockIdx.y;
    const int h = blockIdx.x;
    if (p >= N || h >= H) return;
    const uint16_t* s = src + (static_cast<size_t>(p) * H + h) * HD;
    uint16_t* d = dst + (static_cast<size_t>(h) * N + p) * HD;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) d[i] = s[i];
}

// Fused BF16 residual add into FP32 hidden state: dst[i] += bf16_to_f32(src[i]).
__global__ void __launch_bounds__(256) k_add_bf16_to_f32(
    float* __restrict__ dst, const uint16_t* __restrict__ src, int64_t n) {
    const int64_t i2 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n2 = n >> 1;
    if (i2 < n2) {
        const uint32_t pair = reinterpret_cast<const uint32_t*>(src)[i2];
        float2 d = reinterpret_cast<const float2*>(dst)[i2];
        d.x += __uint_as_float((pair & 0xFFFFu) << 16);
        d.y += __uint_as_float(pair & 0xFFFF0000u);
        reinterpret_cast<float2*>(dst)[i2] = d;
    } else if (i2 == n2 && (n & 1)) {
        dst[n - 1] += bf16_to_f32_u(src[n - 1]);
    }
}

// Fused SwiGLU directly on BF16 gate/up -> BF16 out (zero FP32 gate/up roundtrip!).
__global__ void __launch_bounds__(256) k_swiglu_bf16(
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
    uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = bf16_to_f32_u(gate[i]);
    const float u = bf16_to_f32_u(up[i]);
    out[i] = f32_to_bf16_rn((g / (1.0f + expf(-g))) * u);
}

struct vit_block_q8_0 {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(vit_block_q8_0) == 34, "vit_block_q8_0");

__global__ void __launch_bounds__(256) k_vit_bf16_to_q8_0(
    const uint16_t* __restrict__ src, vit_block_q8_0* __restrict__ dst, int64_t n_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (ib >= n_blocks) return;
    const float v = bf16_to_f32_u(src[ib * 32 + lane]);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, WS));
    const float d = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    vit_block_q8_0* out = dst + ib;
    out->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) out->d = __float2half(d);
}

__global__ void __launch_bounds__(256) k_vit_q8_0_to_bf16(
    const vit_block_q8_0* __restrict__ src, uint16_t* __restrict__ dst, int64_t n_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (ib >= n_blocks) return;
    const vit_block_q8_0* b = src + ib;
    const float d = __half2float(b->d);
    dst[ib * 32 + lane] = f32_to_bf16_rn(d * static_cast<float>(b->qs[lane]));
}

__global__ void k_hnd_to_nhd_bf16(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                                  int N, int H, int HD) {
    const int p = blockIdx.y;
    const int h = blockIdx.x;
    if (p >= N || h >= H) return;
    const uint16_t* s = src + (static_cast<size_t>(h) * N + p) * HD;
    uint16_t* d = dst + (static_cast<size_t>(p) * H + h) * HD;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) {
        d[i] = s[i];
    }
}

__global__ void __launch_bounds__(256) k_softmax_bf16_to_bf16(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int N) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const uint16_t* row = src + static_cast<size_t>(r) * N;
    uint16_t* out = dst + static_cast<size_t>(r) * N;

    float m = -INFINITY;
    for (int i = threadIdx.x; i < N; i += blockDim.x) m = fmaxf(m, bf16_to_f32_u(row[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, WS));
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    if (lane == 0) sh[w] = m;
    __syncthreads();
    if (w == 0) {
        float bm = (lane < 8) ? sh[lane] : -INFINITY;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor(bm, o, WS));
        if (lane == 0) sh[0] = bm;
    }
    __syncthreads();
    const float mv = sh[0];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) sum += expf(bf16_to_f32_u(row[i]) - mv);
    const float inv = 1.0f / block_sum(sum, sh);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        out[i] = f32_to_bf16_rn(expf(bf16_to_f32_u(row[i]) - mv) * inv);
    }
}

// Transpose [N][H][HD] F32 -> [H][N][HD] BF16 for strided-batched hipBLASLt attention.
__global__ void k_nhd_f32_to_hnd_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                      int N, int H, int HD) {
    const int p = blockIdx.y;
    const int h = blockIdx.x;
    if (p >= N || h >= H) return;
    const float* s = src + (static_cast<size_t>(p) * H + h) * HD;
    uint16_t* d = dst + (static_cast<size_t>(h) * N + p) * HD;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) {
        d[i] = f32_to_bf16_rn(s[i]);
    }
}

// Transpose [H][N][HD] F32 -> [N][H][HD] F32.
__global__ void k_hnd_to_nhd_f32(const float* __restrict__ src, float* __restrict__ dst,
                                 int N, int H, int HD) {
    const int p = blockIdx.y;
    const int h = blockIdx.x;
    if (p >= N || h >= H) return;
    const float* s = src + (static_cast<size_t>(h) * N + p) * HD;
    float* d = dst + (static_cast<size_t>(p) * H + h) * HD;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) {
        d[i] = s[i];
    }
}

// Row-wise FP32 softmax -> F16 output: [rows][N].
__global__ void __launch_bounds__(256) k_softmax_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ dst, int N) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const float* row = src + static_cast<size_t>(r) * N;
    __half* out = dst + static_cast<size_t>(r) * N;

    float m = -INFINITY;
    for (int i = threadIdx.x; i < N; i += blockDim.x) m = fmaxf(m, row[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, WS));
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    if (lane == 0) sh[w] = m;
    __syncthreads();
    if (w == 0) {
        float bm = (lane < 8) ? sh[lane] : -INFINITY;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor(bm, o, WS));
        if (lane == 0) sh[0] = bm;
    }
    __syncthreads();
    const float mv = sh[0];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) sum += expf(row[i] - mv);
    const float inv = 1.0f / block_sum(sum, sh);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        out[i] = __float2half(expf(row[i] - mv) * inv);
    }
}

// 2D interleaved RoPE for Pixtral (interleave_freq = true, mode = 0 standard adjacent pairs).
// qk: [n_patches][n_heads][d_head] (d_head = 128).
// First half [0..63]: pairs (2j, 2j+1), freq = theta^(-4j / d_head), pos = pos_h = p / nx.
// Second half [64..127]: pairs (64+2j, 64+2j+1), freq = theta^(-(4j+2) / d_head), pos = pos_w = p % nx.
__global__ void k_pixtral_rope_2d(float* __restrict__ qk, int n_patches, int nx,
                                  int n_heads, int d_head, float theta) {
    const int p = blockIdx.y;
    const int h = blockIdx.x;
    const int pair = threadIdx.x;  // 0 .. d_head/2 - 1 (0..63)
    const int half_pairs = d_head / 4;  // 32
    if (p >= n_patches || h >= n_heads || pair >= d_head / 2) return;

    const int pos_h = p / nx;
    const int pos_w = p - pos_h * nx;

    float angle;
    if (pair < half_pairs) {
        const float exp_val = -static_cast<float>(4 * pair) / static_cast<float>(d_head);
        angle = static_cast<float>(pos_h) * powf(theta, exp_val);
    } else {
        const int j = pair - half_pairs;
        const float exp_val = -static_cast<float>(4 * j + 2) / static_cast<float>(d_head);
        angle = static_cast<float>(pos_w) * powf(theta, exp_val);
    }
    const float c = cosf(angle);
    const float s = sinf(angle);

    float* row = qk + (static_cast<size_t>(p) * n_heads + h) * d_head;
    const int i0 = 2 * pair;
    const float x0 = row[i0];
    const float x1 = row[i0 + 1];
    row[i0]     = x0 * c - x1 * s;
    row[i0 + 1] = x0 * s + x1 * c;
}

// Bidirectional online-softmax self-attention for Pixtral ViT (d_head = 128, n_heads = 16).
// Grid: (n_heads, n_patches). Block: 128 threads = 1 thread per d_head element.
__global__ void k_pixtral_attn(const float* __restrict__ q,
                               const float* __restrict__ k,
                               const float* __restrict__ v,
                               float* __restrict__ out,
                               int n_patches, int n_heads, int d_head, float scale) {
    __shared__ float sh[32];
    const int h = blockIdx.x;
    const int pq = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= d_head) return;

    const size_t head_stride = static_cast<size_t>(n_heads) * d_head;
    const float q_val = q[static_cast<size_t>(pq) * head_stride + static_cast<size_t>(h) * d_head + d];

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    const float* k_base = k + static_cast<size_t>(h) * d_head + d;
    const float* v_base = v + static_cast<size_t>(h) * d_head + d;

    for (int pk = 0; pk < n_patches; ++pk) {
        const float k_val = k_base[static_cast<size_t>(pk) * head_stride];
        const float dot = block_sum(q_val * k_val, sh) * scale;
        const float m_new = fmaxf(m_max, dot);
        const float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float exp_cur = expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        const float v_val = v_base[static_cast<size_t>(pk) * head_stride];
        o_acc = o_acc * exp_old + exp_cur * v_val;
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[static_cast<size_t>(pq) * head_stride + static_cast<size_t>(h) * d_head + d] = o_acc * inv_l;
}

__global__ void k_swiglu_mul(const float* __restrict__ gate, const float* __restrict__ up,
                             float* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void k_gelu_tanh(float* __restrict__ x, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    x[i] = 0.5f * v * (1.0f + tanhf(kSqrt2OverPi * (v + kCoeff * v * v * v)));
}

// 2x2 unfold matching ggml_im2col on [ny, nx, C]:
// dst[(oy * p_x + ox) * (4 * C) + c * 4 + ky * 2 + kx] = src[((oy*2 + ky) * nx + (ox*2 + kx)) * C + c]
__global__ void k_pixtral_unfold_2x2(const float* __restrict__ src, float* __restrict__ dst,
                                     int nx, int p_x, int p_y, int C) {
    const int cell = blockIdx.x;
    const int oy = cell / p_x;
    const int ox = cell - oy * p_x;
    if (oy >= p_y) return;

    float* out = dst + static_cast<size_t>(cell) * (4 * C);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const int r00 = (oy * 2 + 0) * nx + (ox * 2 + 0);
        const int r01 = (oy * 2 + 0) * nx + (ox * 2 + 1);
        const int r10 = (oy * 2 + 1) * nx + (ox * 2 + 0);
        const int r11 = (oy * 2 + 1) * nx + (ox * 2 + 1);
        out[c * 4 + 0] = src[static_cast<size_t>(r00) * C + c];
        out[c * 4 + 1] = src[static_cast<size_t>(r01) * C + c];
        out[c * 4 + 2] = src[static_cast<size_t>(r10) * C + c];
        out[c * 4 + 3] = src[static_cast<size_t>(r11) * C + c];
    }
}

// Insert v.token_embd.img_break after each merged row (except the last).
// src: [p_y * p_x][D], dst: [p_y * p_x + p_y - 1][D].
__global__ void k_pixtral_insert_breaks(const float* __restrict__ src,
                                        const float* __restrict__ img_break,
                                        float* __restrict__ dst,
                                        int p_x, int p_y, int D) {
    const int out_row = blockIdx.x;
    const int n_out = p_x * p_y + p_y - 1;
    if (out_row >= n_out) return;

    const int stride = p_x + 1;
    const int ry = out_row / stride;
    const int rx = out_row - ry * stride;
    float* d = dst + static_cast<size_t>(out_row) * D;
    const float* s = (rx < p_x) ? (src + static_cast<size_t>(ry * p_x + rx) * D) : img_break;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        d[i] = s[i];
    }
}

// ---- Minimal GGUF v2/v3 reader for mmproj ----

struct GgufTensorInfo {
    std::string name;
    uint32_t qtype = 0;
    uint64_t offset = 0;
    std::vector<uint64_t> dims;
    size_t byte_size() const {
        size_t n = 1;
        for (auto d : dims) n *= static_cast<size_t>(d);
        if (qtype == 0) return n * 4;
        if (qtype == 1 || qtype == 30) return n * 2;
        return 0;
    }
};

struct MmprojMeta {
    int n_layers = 30;
    int v_dim = 2048;
    int v_heads = 16;
    int v_ff = 6144;
    int proj_dim = 3072;
    int patch_size = 14;
    int merge_size = 2;
    int longest_edge = 1540;
    float eps = 1e-5f;
    float rope_theta = 10000.0f;
    float mean[3] = {0.48145467f, 0.45782750f, 0.40821072f};
    float std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

static bool parse_mmproj_gguf(const char* path, MmprojMeta& meta,
                              std::unordered_map<std::string, GgufTensorInfo>& tensors,
                              uint64_t& data_offset, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = std::string("cannot open mmproj: ") + path;
        return false;
    }
    auto rd = [&](void* p, size_t n) -> bool { return bool(f.read(static_cast<char*>(p), n)); };
    auto rstr = [&](std::string& s) -> bool {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1ULL << 24)) return false;
        s.resize(static_cast<size_t>(n));
        return rd(s.data(), static_cast<size_t>(n));
    };

    char magic[4];
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !rd(&ver, 4) || (ver != 2 && ver != 3) ||
        !rd(&n_tensors, 8) || !rd(&n_kv, 8)) {
        err = "invalid GGUF header in mmproj";
        return false;
    }

    auto skip_val = [&](uint32_t vt) -> bool {
        auto skip_scalar = [&](uint32_t t) -> bool {
            switch (t) {
                case 0: case 1: case 7: f.seekg(1, std::ios::cur); return bool(f);
                case 2: case 3: f.seekg(2, std::ios::cur); return bool(f);
                case 4: case 5: case 6: f.seekg(4, std::ios::cur); return bool(f);
                case 10: case 11: case 12: f.seekg(8, std::ios::cur); return bool(f);
                case 8: { std::string tmp; return rstr(tmp); }
                default: return false;
            }
        };
        if (vt != 9) return skip_scalar(vt);
        uint32_t et = 0; uint64_t cnt = 0;
        if (!rd(&et, 4) || !rd(&cnt, 8)) return false;
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_scalar(et)) return false;
        }
        return true;
    };

    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!rstr(key) || !rd(&vt, 4)) {
            err = "truncated GGUF metadata in mmproj";
            return false;
        }
        auto read_int = [&](int& dst) -> bool {
            if (vt == 4) { uint32_t v; if (!rd(&v, 4)) return false; dst = int(v); return true; }
            if (vt == 5) { int32_t v; if (!rd(&v, 4)) return false; dst = int(v); return true; }
            return skip_val(vt);
        };
        auto read_f32 = [&](float& dst) -> bool {
            if (vt == 6) { return rd(&dst, 4); }
            return skip_val(vt);
        };
        if (key == "general.alignment" && vt == 4) {
            if (!rd(&alignment, 4)) return false;
        } else if (key == "clip.vision.block_count") {
            if (!read_int(meta.n_layers)) return false;
        } else if (key == "clip.vision.embedding_length") {
            if (!read_int(meta.v_dim)) return false;
        } else if (key == "clip.vision.attention.head_count") {
            if (!read_int(meta.v_heads)) return false;
        } else if (key == "clip.vision.feed_forward_length") {
            if (!read_int(meta.v_ff)) return false;
        } else if (key == "clip.vision.projection_dim") {
            if (!read_int(meta.proj_dim)) return false;
        } else if (key == "clip.vision.patch_size") {
            if (!read_int(meta.patch_size)) return false;
        } else if (key == "clip.vision.spatial_merge_size") {
            if (!read_int(meta.merge_size)) return false;
        } else if (key == "clip.vision.preproc_image_size" || key == "clip.vision.image_size") {
            if (!read_int(meta.longest_edge)) return false;
        } else if (key == "clip.vision.attention.layer_norm_epsilon") {
            if (!read_f32(meta.eps)) return false;
        } else if (key == "clip.rope.freq_base") {
            if (!read_f32(meta.rope_theta)) return false;
        } else if ((key == "clip.vision.image_mean" || key == "clip.vision.image_std") && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!rd(&et, 4) || !rd(&cnt, 8) || et != 6 || cnt != 3) {
                err = "invalid image_mean/std array";
                return false;
            }
            float* dst = (key == "clip.vision.image_mean") ? meta.mean : meta.std;
            if (!rd(dst, 12)) return false;
        } else {
            if (!skip_val(vt)) {
                err = "unsupported GGUF kv type for " + key;
                return false;
            }
        }
    }

    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo ti;
        uint32_t nd = 0;
        if (!rstr(ti.name) || !rd(&nd, 4) || nd > 4) {
            err = "invalid tensor header in mmproj";
            return false;
        }
        ti.dims.resize(nd);
        if (!rd(ti.dims.data(), nd * 8) || !rd(&ti.qtype, 4) || !rd(&ti.offset, 8)) {
            err = "truncated tensor header in mmproj";
            return false;
        }
        tensors[ti.name] = std::move(ti);
    }

    const uint64_t pos = static_cast<uint64_t>(f.tellg());
    const uint64_t a = std::max<uint64_t>(alignment, 1);
    data_offset = (pos + a - 1) / a * a;
    return true;
}

struct PixtralLayer {
    const float* ln1 = nullptr;
    const float* ln2 = nullptr;
    const uint16_t* wq = nullptr;
    const uint16_t* wk = nullptr;
    const uint16_t* wv = nullptr;
    const uint16_t* wo = nullptr;
    const uint16_t* wgate = nullptr;
    const uint16_t* wup = nullptr;
    const uint16_t* wdown = nullptr;
};

struct PixtralScratch {
    int cap_patches = 0;
    int cap_merged = 0;
    int cap_out = 0;
    size_t cap_scores_elems = 0;

    float* d_patches = nullptr;
    float* d_cur = nullptr;
    uint16_t* d_bf16 = nullptr;
    uint16_t* d_ybf16 = nullptr;
    uint16_t* d_q_bf = nullptr;
    uint16_t* d_k_bf = nullptr;
    uint16_t* d_v_bf = nullptr;
    uint16_t* d_gate_bf = nullptr;
    uint16_t* d_up_bf = nullptr;
    uint16_t* d_qh = nullptr;
    uint16_t* d_kh = nullptr;
    uint16_t* d_vh = nullptr;
    uint16_t* d_oh = nullptr;
    uint16_t* d_scores = nullptr;
    uint16_t* d_prob = nullptr;
    float* d_unfold = nullptr;
    float* d_merged = nullptr;
    float* d_proj1 = nullptr;
    float* d_proj2 = nullptr;
    float* d_out = nullptr;
    uint16_t* d_w_bf16 = nullptr;  // 24 MiB reusable weight dequant buffer when q8_weights == true

    void release() {
        for (void** pp : {
                reinterpret_cast<void**>(&d_patches), reinterpret_cast<void**>(&d_cur),
                reinterpret_cast<void**>(&d_bf16), reinterpret_cast<void**>(&d_ybf16),
                reinterpret_cast<void**>(&d_q_bf), reinterpret_cast<void**>(&d_k_bf),
                reinterpret_cast<void**>(&d_v_bf), reinterpret_cast<void**>(&d_gate_bf),
                reinterpret_cast<void**>(&d_up_bf), reinterpret_cast<void**>(&d_qh),
                reinterpret_cast<void**>(&d_kh), reinterpret_cast<void**>(&d_vh),
                reinterpret_cast<void**>(&d_oh), reinterpret_cast<void**>(&d_scores),
                reinterpret_cast<void**>(&d_prob), reinterpret_cast<void**>(&d_unfold),
                reinterpret_cast<void**>(&d_merged), reinterpret_cast<void**>(&d_proj1),
                reinterpret_cast<void**>(&d_proj2), reinterpret_cast<void**>(&d_out),
                reinterpret_cast<void**>(&d_w_bf16)}) {
            if (*pp) {
                (void)hipFree(*pp);
                *pp = nullptr;
            }
        }
        cap_patches = cap_merged = cap_out = 0;
        cap_scores_elems = 0;
    }

    ~PixtralScratch() { release(); }

    bool ensure(int n_patches, int n_merged, int n_out, int patch_dim,
                int D, int FF, int H, int TD, int BQ, bool need_w_dequant) {
        const size_t sc_elems = static_cast<size_t>(H) * BQ * n_patches;
        if (n_patches <= cap_patches && n_merged <= cap_merged && n_out <= cap_out
            && sc_elems <= cap_scores_elems && d_cur != nullptr
            && (!need_w_dequant || d_w_bf16 != nullptr)) {
            return true;
        }
        release();
        auto alloc = [](size_t bytes) -> void* {
            void* p = nullptr;
            if (hipMalloc(&p, std::max<size_t>(bytes, 256)) != hipSuccess) return nullptr;
            return p;
        };
        const size_t np = static_cast<size_t>(n_patches);
        const size_t nm = static_cast<size_t>(n_merged);
        const size_t no = static_cast<size_t>(n_out);
        const size_t max_w = static_cast<size_t>(std::max(FF, TD));
        d_patches = static_cast<float*>(alloc(np * patch_dim * 4));
        d_cur     = static_cast<float*>(alloc(np * D * 4));
        d_bf16    = static_cast<uint16_t*>(alloc(np * max_w * 2));
        d_ybf16   = static_cast<uint16_t*>(alloc(np * max_w * 2));
        d_q_bf    = static_cast<uint16_t*>(alloc(np * D * 2));
        d_k_bf    = static_cast<uint16_t*>(alloc(np * D * 2));
        d_v_bf    = static_cast<uint16_t*>(alloc(np * D * 2));
        d_gate_bf = static_cast<uint16_t*>(alloc(np * FF * 2));
        d_up_bf   = static_cast<uint16_t*>(alloc(np * FF * 2));
        d_qh      = static_cast<uint16_t*>(alloc(np * D * 2));
        d_kh      = static_cast<uint16_t*>(alloc(np * D * 2));
        d_vh      = static_cast<uint16_t*>(alloc(np * D * 2));
        d_oh      = static_cast<uint16_t*>(alloc(np * D * 2));
        d_scores  = static_cast<uint16_t*>(alloc(sc_elems * 2));
        d_prob    = static_cast<uint16_t*>(alloc(sc_elems * 2));
        d_unfold  = static_cast<float*>(alloc(nm * 4 * D * 4));
        d_merged  = static_cast<float*>(alloc(nm * D * 4));
        d_proj1   = static_cast<float*>(alloc(nm * TD * 4));
        d_proj2   = static_cast<float*>(alloc(nm * TD * 4));
        d_out     = static_cast<float*>(alloc(no * TD * 4));
        if (need_w_dequant) {
            d_w_bf16 = static_cast<uint16_t*>(alloc(static_cast<size_t>(FF) * D * 2));
        }
        if (!d_patches || !d_cur || !d_bf16 || !d_ybf16 || !d_q_bf || !d_k_bf || !d_v_bf
            || !d_gate_bf || !d_up_bf || !d_qh || !d_kh || !d_vh || !d_oh || !d_scores || !d_prob
            || !d_unfold || !d_merged || !d_proj1 || !d_proj2 || !d_out
            || (need_w_dequant && !d_w_bf16)) {
            release();
            return false;
        }
        cap_patches = n_patches;
        cap_merged = n_merged;
        cap_out = n_out;
        cap_scores_elems = sc_elems;
        return true;
    }
};

struct PixtralCtx {
    MmprojMeta meta;
    hipStream_t stream = nullptr;
    hipblasHandle_t blas = nullptr;
    void* weight_arena = nullptr;
    size_t weight_bytes = 0;
    bool q8_weights = false;
    PixtralScratch scratch;

    // Weights
    const float* patch_embd = nullptr;      // F32 [2048][588]
    const float* pre_ln = nullptr;          // F32 [2048]
    const float* mm_input_norm = nullptr;   // F32 [2048]
    const float* mm_patch_merger = nullptr; // F32 [2048][8192]
    const uint16_t* mm_1 = nullptr;         // BF16 [3072][2048]
    const uint16_t* mm_2 = nullptr;         // BF16 [3072][3072]
    const float* img_break = nullptr;       // F32 [3072]
    std::vector<PixtralLayer> layers;

    ~PixtralCtx() {
        scratch.release();
        if (weight_arena) (void)hipFree(weight_arena);
        if (blas) (void)hipblasDestroy(blas);
        if (stream) (void)hipStreamDestroy(stream);
    }
};

// Exact Pixtral longest-edge target size matching llama.cpp mtmd-image.cpp
static void pixtral_target_size(const MmprojMeta& m, int in_w, int in_h, int& out_w, int& out_h) {
    int w = in_w, h = in_h;
    const double ratio = double(std::max(w, h)) / double(m.longest_edge);
    if (ratio > 1.0) {
        w = std::max(1, static_cast<int>(std::nearbyint(w / ratio)));
        h = std::max(1, static_cast<int>(std::nearbyint(h / ratio)));
    }
    const int align = m.patch_size * m.merge_size;  // 28
    const int n_side = (m.longest_edge + align - 1) / align;
    const int64_t max_pixels = int64_t(n_side * align) * int64_t(n_side * align);
    const int long_edge = std::min(m.longest_edge, std::max(w, h));
    const float scale = std::min(float(long_edge) / float(w), float(long_edge) / float(h));
    auto ceil_align = [&](float x) { return std::max(align, int(std::ceil(x / float(align))) * align); };
    auto floor_align = [&](float x) { return std::max(align, int(std::floor(x / float(align))) * align); };

    int w_bar = ceil_align(w * scale);
    int h_bar = ceil_align(h * scale);
    if (int64_t(w_bar) * int64_t(h_bar) > max_pixels) {
        const float beta = std::sqrt(float(h) * float(w) / float(max_pixels));
        h_bar = floor_align(h / beta);
        w_bar = floor_align(w / beta);
    }
    out_w = w_bar;
    out_h = h_bar;
}

// OpenCV INTER_CUBIC float32 resize (a = -0.75, no antialiasing or clipping)
static std::vector<float> resize_bicubic_opencv_rgb(const uint8_t* src, int sw, int sh, int dw, int dh) {
    std::vector<float> out(static_cast<size_t>(dw) * dh * 3);
    if (sw == dw && sh == dh) {
        for (size_t i = 0; i < out.size(); ++i) out[i] = float(src[i]) / 255.0f;
        return out;
    }
    struct Filter { int idx[4]; float w[4]; };
    auto make_filters = [](int in_n, int out_n) {
        std::vector<Filter> res(out_n);
        const double scale = double(in_n) / double(out_n);
        constexpr float a = -0.75f;
        for (int i = 0; i < out_n; ++i) {
            const float pos = float((i + 0.5) * scale - 0.5);
            const int base = int(std::floor(pos));
            const float x = pos - base;
            const float y = 1.0f - x;
            auto& fl = res[i];
            for (int j = 0; j < 4; ++j) {
                fl.idx[j] = std::max(0, std::min(base + j - 1, in_n - 1));
            }
            fl.w[0] = a * x * y * y;
            fl.w[1] = ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
            fl.w[2] = ((a + 2.0f) * y - (a + 3.0f)) * y * y + 1.0f;
            fl.w[3] = 1.0f - fl.w[0] - fl.w[1] - fl.w[2];
        }
        return res;
    };
    const auto cols = make_filters(sw, dw);
    const auto rows = make_filters(sh, dh);
    size_t off = 0;
    for (int y = 0; y < dh; ++y) {
        const auto& rf = rows[y];
        for (int x = 0; x < dw; ++x) {
            const auto& cf = cols[x];
            float rgb[3] = {0.0f, 0.0f, 0.0f};
            for (int j = 0; j < 4; ++j) {
                const uint8_t* srow = src + static_cast<size_t>(rf.idx[j]) * sw * 3;
                for (int i = 0; i < 4; ++i) {
                    const uint8_t* px = srow + cf.idx[i] * 3;
                    const float w = cf.w[i] * rf.w[j];
                    rgb[0] += px[0] * w;
                    rgb[1] += px[1] * w;
                    rgb[2] += px[2] * w;
                }
            }
            out[off++] = rgb[0] / 255.0f;
            out[off++] = rgb[1] / 255.0f;
            out[off++] = rgb[2] / 255.0f;
        }
    }
    return out;
}

static bool gemm_bf16_raw(hipblasHandle_t blas, hipStream_t stream,
                          const void* W_ptr, bool q8_w, uint16_t* W_bf16_scratch,
                          const uint16_t* X_bf16, uint16_t* Y_bf16,
                          int n_in, int n_out, int T) {
    const uint16_t* W_bf = static_cast<const uint16_t*>(W_ptr);
    if (q8_w) {
        const int64_t w_blks = (static_cast<int64_t>(n_out) * n_in) / 32;
        k_vit_q8_0_to_bf16<<<(w_blks + 7) / 8, 256, 0, stream>>>(
            static_cast<const vit_block_q8_0*>(W_ptr), W_bf16_scratch, w_blks);
        if (hipGetLastError() != hipSuccess) return false;
        W_bf = W_bf16_scratch;
    }
    return tkn_lt::gemm_bf16_bf16_acc32_vision(
        blas, stream, true, false, n_out, T, n_in,
        1.0f, W_bf, n_in, 0,
        X_bf16, n_in, 0,
        0.0f, Y_bf16, n_out, 0, 1);
}

static bool gemm_bf16_precast(hipblasHandle_t blas, hipStream_t stream,
                              const uint16_t* W_bf16, const uint16_t* X_bf16, uint16_t* Y_bf16_scratch,
                              float* Y_f32, int n_in, int n_out, int T) {
    if (!tkn_lt::gemm_bf16_bf16_acc32_vision(
            blas, stream, true, false, n_out, T, n_in,
            1.0f, W_bf16, n_in, 0,
            X_bf16, n_in, 0,
            0.0f, Y_bf16_scratch, n_out, 0, 1)) {
        return false;
    }
    const int64_t n = static_cast<int64_t>(T) * n_out;
    const int64_t n2 = (n + 1) / 2;
    k_bf16_to_f32<<<(n2 + 255) / 256, 256, 0, stream>>>(Y_bf16_scratch, Y_f32, n);
    return hipGetLastError() == hipSuccess;
}

static bool gemm_bf16_f32out(hipblasHandle_t blas, hipStream_t stream,
                             const uint16_t* W_bf16, const float* X_f32,
                             uint16_t* X_bf16_scratch, uint16_t* Y_bf16_scratch,
                             float* Y_f32, int n_in, int n_out, int T) {
    const int64_t x_elems = static_cast<int64_t>(T) * n_in;
    k_f32_to_bf16<<<(x_elems + 255) / 256, 256, 0, stream>>>(X_f32, X_bf16_scratch, x_elems);
    if (hipGetLastError() != hipSuccess) return false;
    return gemm_bf16_precast(blas, stream, W_bf16, X_bf16_scratch, Y_bf16_scratch, Y_f32, n_in, n_out, T);
}

static bool gemm_f32(hipblasHandle_t blas, hipStream_t stream,
                     const float* W_f32, const float* X_f32, float* Y_f32,
                     int n_in, int n_out, int T) {
    hipblasSetStream(blas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    hipblasStatus_t st = hipblasSgemm(
        blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        n_out, T, n_in,
        &alpha,
        W_f32, n_in,
        X_f32, n_in,
        &beta,
        Y_f32, n_out);
    return st == HIPBLAS_STATUS_SUCCESS;
}

}  // namespace

extern "C" {

int tkn_vision_load(const char* mmproj_path, void** out_ctx, char* err_buf, size_t err_cap) {
    if (!mmproj_path || !out_ctx) {
        set_err(err_buf, err_cap, "null argument to tkn_vision_load");
        return static_cast<int>(hipErrorInvalidValue);
    }
    MmprojMeta meta;
    std::unordered_map<std::string, GgufTensorInfo> tmap;
    uint64_t data_off = 0;
    std::string perr;
    if (!parse_mmproj_gguf(mmproj_path, meta, tmap, data_off, perr)) {
        set_err(err_buf, err_cap, perr);
        return -1;
    }

    // Plan required tensors
    std::vector<std::string> names = {
        "v.patch_embd.weight", "v.pre_ln.weight",
        "mm.input_norm.weight", "mm.patch_merger.weight",
        "mm.1.weight", "mm.2.weight", "v.token_embd.img_break"
    };
    for (int i = 0; i < meta.n_layers; ++i) {
        std::string p = "v.blk." + std::to_string(i) + ".";
        for (const char* s : {"ln1.weight", "ln2.weight", "attn_q.weight", "attn_k.weight",
                              "attn_v.weight", "attn_out.weight",
                              "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
            names.push_back(p + s);
        }
    }

    const bool want_q8 = []() {
        const char* e = std::getenv("TALUS_VISION_Q8");
        return e && (e[0] == '1' || e[0] == 't' || e[0] == 'T');
    }();
    auto is_blk_linear = [](const std::string& name) {
        return name.rfind("v.blk.", 0) == 0 && name.find("ln") == std::string::npos;
    };

    auto align_up = [](size_t v) { return (v + 255) & ~size_t(255); };
    size_t total_bytes = 0;
    size_t max_blk_bf16_bytes = 0;
    for (const auto& name : names) {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            set_err(err_buf, err_cap, "mmproj missing tensor: " + name);
            return -1;
        }
        size_t sz = it->second.byte_size();
        if (want_q8 && is_blk_linear(name) && it->second.qtype == 30) {
            max_blk_bf16_bytes = std::max(max_blk_bf16_bytes, sz);
            sz = (sz / 2 / 32) * sizeof(vit_block_q8_0);
        }
        total_bytes = align_up(total_bytes) + sz;
    }

    auto* ctx = new PixtralCtx();
    ctx->meta = meta;
    ctx->weight_bytes = total_bytes;
    ctx->q8_weights = want_q8;
    int low_prio = 0, high_prio = 0;
    (void)hipDeviceGetStreamPriorityRange(&low_prio, &high_prio);
    if (hipStreamCreateWithPriority(&ctx->stream, hipStreamNonBlocking, low_prio) != hipSuccess ||
        hipblasCreate(&ctx->blas) != HIPBLAS_STATUS_SUCCESS ||
        hipMalloc(&ctx->weight_arena, total_bytes) != hipSuccess) {
        set_err(err_buf, err_cap, "HIP allocation failed for mmproj");
        delete ctx;
        return static_cast<int>(hipErrorOutOfMemory);
    }

    uint16_t* tmp_bf16 = nullptr;
    if (want_q8 && max_blk_bf16_bytes > 0) {
        if (hipMalloc(&tmp_bf16, max_blk_bf16_bytes) != hipSuccess) {
            set_err(err_buf, err_cap, "HIP temp allocation failed for Q8_0 mmproj");
            delete ctx;
            return static_cast<int>(hipErrorOutOfMemory);
        }
    }

    std::ifstream f(mmproj_path, std::ios::binary);
    if (!f) {
        if (tmp_bf16) (void)hipFree(tmp_bf16);
        set_err(err_buf, err_cap, "cannot reopen mmproj");
        delete ctx;
        return -1;
    }
    std::vector<uint8_t> stage(64 * 1024 * 1024);
    std::unordered_map<std::string, const void*> ptrs;
    size_t cur_off = 0;
    for (const auto& name : names) {
        const auto& ti = tmap[name];
        cur_off = align_up(cur_off);
        const size_t src_sz = ti.byte_size();
        const bool conv_q8 = want_q8 && is_blk_linear(name) && ti.qtype == 30;
        const size_t dst_sz = conv_q8 ? ((src_sz / 2 / 32) * sizeof(vit_block_q8_0)) : src_sz;
        uint8_t* dst = static_cast<uint8_t*>(ctx->weight_arena) + cur_off;
        uint8_t* upload_dst = conv_q8 ? reinterpret_cast<uint8_t*>(tmp_bf16) : dst;
        f.seekg(static_cast<std::streamoff>(data_off + ti.offset), std::ios::beg);
        size_t done = 0;
        while (done < src_sz) {
            const size_t n = std::min(src_sz - done, stage.size());
            if (!f.read(reinterpret_cast<char*>(stage.data()), n)) {
                if (tmp_bf16) (void)hipFree(tmp_bf16);
                set_err(err_buf, err_cap, "read error on mmproj tensor " + name);
                delete ctx;
                return -1;
            }
            if (hipMemcpy(upload_dst + done, stage.data(), n, hipMemcpyHostToDevice) != hipSuccess) {
                if (tmp_bf16) (void)hipFree(tmp_bf16);
                set_err(err_buf, err_cap, "hipMemcpy failed on mmproj tensor " + name);
                delete ctx;
                return -1;
            }
            done += n;
        }
        if (conv_q8) {
            const int64_t n_blks = static_cast<int64_t>(src_sz / 2 / 32);
            k_vit_bf16_to_q8_0<<<(n_blks + 7) / 8, 256, 0, ctx->stream>>>(
                tmp_bf16, reinterpret_cast<vit_block_q8_0*>(dst), n_blks);
            if (hipStreamSynchronize(ctx->stream) != hipSuccess) {
                if (tmp_bf16) (void)hipFree(tmp_bf16);
                set_err(err_buf, err_cap, "Q8_0 requantize failed on mmproj tensor " + name);
                delete ctx;
                return -1;
            }
        }
        ptrs[name] = dst;
        cur_off += dst_sz;
    }
    if (tmp_bf16) (void)hipFree(tmp_bf16);

    ctx->patch_embd      = static_cast<const float*>(ptrs["v.patch_embd.weight"]);
    ctx->pre_ln          = static_cast<const float*>(ptrs["v.pre_ln.weight"]);
    ctx->mm_input_norm   = static_cast<const float*>(ptrs["mm.input_norm.weight"]);
    ctx->mm_patch_merger = static_cast<const float*>(ptrs["mm.patch_merger.weight"]);
    ctx->mm_1            = static_cast<const uint16_t*>(ptrs["mm.1.weight"]);
    ctx->mm_2            = static_cast<const uint16_t*>(ptrs["mm.2.weight"]);
    ctx->img_break       = static_cast<const float*>(ptrs["v.token_embd.img_break"]);
    ctx->layers.resize(meta.n_layers);
    for (int i = 0; i < meta.n_layers; ++i) {
        std::string p = "v.blk." + std::to_string(i) + ".";
        auto& l = ctx->layers[i];
        l.ln1   = static_cast<const float*>(ptrs[p + "ln1.weight"]);
        l.ln2   = static_cast<const float*>(ptrs[p + "ln2.weight"]);
        l.wq    = static_cast<const uint16_t*>(ptrs[p + "attn_q.weight"]);
        l.wk    = static_cast<const uint16_t*>(ptrs[p + "attn_k.weight"]);
        l.wv    = static_cast<const uint16_t*>(ptrs[p + "attn_v.weight"]);
        l.wo    = static_cast<const uint16_t*>(ptrs[p + "attn_out.weight"]);
        l.wgate = static_cast<const uint16_t*>(ptrs[p + "ffn_gate.weight"]);
        l.wup   = static_cast<const uint16_t*>(ptrs[p + "ffn_up.weight"]);
        l.wdown = static_cast<const uint16_t*>(ptrs[p + "ffn_down.weight"]);
    }

    *out_ctx = ctx;
    return 0;
}

void tkn_vision_destroy(void* ctx) {
    delete static_cast<PixtralCtx*>(ctx);
}

size_t tkn_vision_mem_bytes(const void* ctx) {
    const auto* c = static_cast<const PixtralCtx*>(ctx);
    return c ? c->weight_bytes : 0;
}

void tkn_vision_geom(const void* ctx, int* align, int* longest_edge, int* max_tokens, int* proj_dim) {
    const auto* c = static_cast<const PixtralCtx*>(ctx);
    if (!c) return;
    const int al = c->meta.patch_size * c->meta.merge_size;
    const int side = (c->meta.longest_edge + al - 1) / al;
    if (align) *align = al;
    if (longest_edge) *longest_edge = c->meta.longest_edge;
    if (max_tokens) *max_tokens = side * side + side - 1;
    if (proj_dim) *proj_dim = c->meta.proj_dim;
}

int tkn_vision_predict_rows(const void* ctx, int w, int h, int* out_w, int* out_h, int* out_rows) {
    const auto* c = static_cast<const PixtralCtx*>(ctx);
    if (!c || w <= 0 || h <= 0) return -1;
    int rw = 0, rh = 0;
    pixtral_target_size(c->meta, w, h, rw, rh);
    const int px = rw / (c->meta.patch_size * c->meta.merge_size);
    const int py = rh / (c->meta.patch_size * c->meta.merge_size);
    if (out_w) *out_w = rw;
    if (out_h) *out_h = rh;
    if (out_rows) *out_rows = px * py + py - 1;
    return 0;
}

int tkn_vision_encode(void* vctx, const uint8_t* img_bytes, size_t img_len,
                      float* out_rows_host, int max_rows, int* out_n_rows,
                      double* out_prep_ms, double* out_tower_ms,
                      char* err_buf, size_t err_cap) {
    auto* ctx = static_cast<PixtralCtx*>(vctx);
    if (!ctx || !img_bytes || img_len == 0 || !out_rows_host || !out_n_rows) {
        set_err(err_buf, err_cap, "invalid arguments to tkn_vision_encode");
        return -1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    int sw = 0, sh = 0, comp = 0;
    unsigned char* rgb = stbi_load_from_memory(
        img_bytes, static_cast<int>(img_len), &sw, &sh, &comp, 3);
    if (!rgb || sw <= 0 || sh <= 0) {
        set_err(err_buf, err_cap, "stb_image failed to decode image");
        return -1;
    }

    int dw = 0, dh = 0;
    pixtral_target_size(ctx->meta, sw, sh, dw, dh);
    const int ps = ctx->meta.patch_size;
    const int ms = ctx->meta.merge_size;
    const int nx = dw / ps;
    const int ny = dh / ps;
    const int n_patches = nx * ny;
    const int p_x = nx / ms;
    const int p_y = ny / ms;
    const int n_merged = p_x * p_y;
    const int n_out = n_merged + p_y - 1;
    if (n_out > max_rows) {
        stbi_image_free(rgb);
        set_err(err_buf, err_cap, "image rows exceed max_rows");
        return -1;
    }

    // OpenCV bicubic float32 resize + normalize + pack patches [n_patches][3 * 14 * 14]
    auto fimg = resize_bicubic_opencv_rgb(rgb, sw, sh, dw, dh);
    stbi_image_free(rgb);

    const int patch_dim = 3 * ps * ps;  // 588
    std::vector<float> patches_h(static_cast<size_t>(n_patches) * patch_dim);
    for (int py_i = 0; py_i < ny; ++py_i) {
        for (int px_i = 0; px_i < nx; ++px_i) {
            float* dst = patches_h.data() + static_cast<size_t>(py_i * nx + px_i) * patch_dim;
            for (int c = 0; c < 3; ++c) {
                const float mean_c = ctx->meta.mean[c];
                const float inv_std = 1.0f / ctx->meta.std[c];
                for (int ky = 0; ky < ps; ++ky) {
                    const int iy = py_i * ps + ky;
                    for (int kx = 0; kx < ps; ++kx) {
                        const int ix = px_i * ps + kx;
                        const float v = fimg[(static_cast<size_t>(iy) * dw + ix) * 3 + c];
                        dst[(c * ps + ky) * ps + kx] = (v - mean_c) * inv_std;
                    }
                }
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    // Reusable persistent GPU scratch (zero per-image hipMalloc/hipFree stalls!)
    const int D = ctx->meta.v_dim;       // 2048
    const int FF = ctx->meta.v_ff;       // 6144
    const int H = ctx->meta.v_heads;     // 16
    const int HD = D / H;                // 128
    const int TD = ctx->meta.proj_dim;   // 3072
    const float eps = ctx->meta.eps;
    const int BQ = (n_patches > 4096) ? 256 : 512;

    if (!ctx->scratch.ensure(n_patches, n_merged, n_out, patch_dim, D, FF, H, TD, BQ, ctx->q8_weights)) {
        set_err(err_buf, err_cap, "HIP scratch OOM during Pixtral vision encode");
        return -1;
    }
    auto& sc = ctx->scratch;
    auto st = ctx->stream;
    bool ok = hipMemcpyAsync(sc.d_patches, patches_h.data(), patches_h.size() * 4,
                             hipMemcpyHostToDevice, st) == hipSuccess;
    // Patch conv2d + pre_ln
    if (ok) ok = gemm_f32(ctx->blas, st, ctx->patch_embd, sc.d_patches, sc.d_cur, patch_dim, D, n_patches);
    if (ok) ok = tkn_rms_norm(sc.d_cur, ctx->pre_ln, sc.d_cur, n_patches, D, eps, st) == 0;

    // 30 Pixtral ViT blocks — 100% BF16-native intermediates (zero F32<->BF16 roundtrips!)
    const float attn_scale = 1.0f / std::sqrt(float(HD));
    const dim3 rope_grid(H, n_patches, 1);
    const int64_t norm_elems = static_cast<int64_t>(n_patches) * D;
    const int64_t norm_n2 = (norm_elems + 1) / 2;
    const int64_t ff_elems = static_cast<int64_t>(n_patches) * FF;
    const long long stride_qkv = static_cast<long long>(n_patches) * HD;
    const bool q8w = ctx->q8_weights;
    for (int il = 0; ok && il < ctx->meta.n_layers; ++il) {
        const auto& l = ctx->layers[il];
        k_vit_rms_norm_bf16<<<n_patches, 256, 0, st>>>(sc.d_cur, l.ln1, sc.d_bf16, D, eps);
        ok = hipGetLastError() == hipSuccess;
        if (ok) ok = gemm_bf16_raw(ctx->blas, st, l.wq, q8w, sc.d_w_bf16, sc.d_bf16, sc.d_q_bf, D, D, n_patches);
        if (ok) ok = gemm_bf16_raw(ctx->blas, st, l.wk, q8w, sc.d_w_bf16, sc.d_bf16, sc.d_k_bf, D, D, n_patches);
        if (ok) ok = gemm_bf16_raw(ctx->blas, st, l.wv, q8w, sc.d_w_bf16, sc.d_bf16, sc.d_v_bf, D, D, n_patches);
        if (ok) {
            k_pixtral_rope_2d_bf16_to_hnd<<<rope_grid, HD / 2, 0, st>>>(
                sc.d_q_bf, sc.d_qh, n_patches, nx, H, HD, ctx->meta.rope_theta);
            k_pixtral_rope_2d_bf16_to_hnd<<<rope_grid, HD / 2, 0, st>>>(
                sc.d_k_bf, sc.d_kh, n_patches, nx, H, HD, ctx->meta.rope_theta);
            k_nhd_bf16_to_hnd_bf16<<<rope_grid, HD, 0, st>>>(sc.d_v_bf, sc.d_vh, n_patches, H, HD);
            ok = hipGetLastError() == hipSuccess;
        }
        for (int q0 = 0; ok && q0 < n_patches; q0 += BQ) {
            const int bq = std::min(BQ, n_patches - q0);
            const long long stride_sp = static_cast<long long>(bq) * n_patches;
            if (!tkn_lt::gemm_bf16_bf16_acc32_vision(
                    ctx->blas, st, true, false, n_patches, bq, HD,
                    attn_scale, sc.d_kh, HD, stride_qkv,
                    sc.d_qh + static_cast<size_t>(q0) * HD, HD, stride_qkv,
                    0.0f, sc.d_scores, n_patches, stride_sp, H)) {
                ok = false; break;
            }
            k_softmax_bf16_to_bf16<<<H * bq, 256, 0, st>>>(sc.d_scores, sc.d_prob, n_patches);
            if (hipGetLastError() != hipSuccess) { ok = false; break; }
            if (!tkn_lt::gemm_bf16_bf16_acc32_vision(
                    ctx->blas, st, false, false, HD, bq, n_patches,
                    1.0f, sc.d_vh, HD, stride_qkv,
                    sc.d_prob, n_patches, stride_sp,
                    0.0f, sc.d_oh + static_cast<size_t>(q0) * HD, HD, stride_qkv, H)) {
                ok = false; break;
            }
        }
        if (ok) {
            k_hnd_to_nhd_bf16<<<rope_grid, HD, 0, st>>>(sc.d_oh, sc.d_bf16, n_patches, H, HD);
            ok = hipGetLastError() == hipSuccess;
        }
        if (ok) ok = gemm_bf16_raw(ctx->blas, st, l.wo, q8w, sc.d_w_bf16, sc.d_bf16, sc.d_ybf16, D, D, n_patches);
        if (ok) {
            k_add_bf16_to_f32<<<(norm_n2 + 255) / 256, 256, 0, st>>>(sc.d_cur, sc.d_ybf16, norm_elems);
            ok = hipGetLastError() == hipSuccess;
        }

        if (ok) {
            k_vit_rms_norm_bf16<<<n_patches, 256, 0, st>>>(sc.d_cur, l.ln2, sc.d_bf16, D, eps);
            ok = hipGetLastError() == hipSuccess;
        }
        if (ok) ok = gemm_bf16_raw(ctx->blas, st, l.wgate, q8w, sc.d_w_bf16, sc.d_bf16, sc.d_gate_bf, D, FF, n_patches);
        if (ok) ok = gemm_bf16_raw(ctx->blas, st, l.wup, q8w, sc.d_w_bf16, sc.d_bf16, sc.d_up_bf, D, FF, n_patches);
        if (ok) {
            k_swiglu_bf16<<<(ff_elems + 255) / 256, 256, 0, st>>>(sc.d_gate_bf, sc.d_up_bf, sc.d_bf16, ff_elems);
            ok = hipGetLastError() == hipSuccess;
        }
        if (ok) ok = gemm_bf16_raw(ctx->blas, st, l.wdown, q8w, sc.d_w_bf16, sc.d_bf16, sc.d_ybf16, FF, D, n_patches);
        if (ok) {
            k_add_bf16_to_f32<<<(norm_n2 + 255) / 256, 256, 0, st>>>(sc.d_cur, sc.d_ybf16, norm_elems);
            ok = hipGetLastError() == hipSuccess;
        }
    }

    // 2x2 Patch merger + multimodal projector + [IMG_BREAK] insertion
    if (ok) ok = tkn_rms_norm(sc.d_cur, ctx->mm_input_norm, sc.d_cur, n_patches, D, eps, st) == 0;
    if (ok) {
        k_pixtral_unfold_2x2<<<n_merged, 256, 0, st>>>(sc.d_cur, sc.d_unfold, nx, p_x, p_y, D);
        ok = hipGetLastError() == hipSuccess;
    }
    if (ok) ok = gemm_f32(ctx->blas, st, ctx->mm_patch_merger, sc.d_unfold, sc.d_merged, 4 * D, D, n_merged);
    if (ok) ok = gemm_bf16_f32out(ctx->blas, st, ctx->mm_1, sc.d_merged, sc.d_bf16, sc.d_ybf16, sc.d_proj1, D, TD, n_merged);
    if (ok) {
        const int64_t np = static_cast<int64_t>(n_merged) * TD;
        k_gelu_tanh<<<(np + 255) / 256, 256, 0, st>>>(sc.d_proj1, np);
        ok = hipGetLastError() == hipSuccess;
    }
    if (ok) ok = gemm_bf16_f32out(ctx->blas, st, ctx->mm_2, sc.d_proj1, sc.d_bf16, sc.d_ybf16, sc.d_proj2, TD, TD, n_merged);
    if (ok) {
        k_pixtral_insert_breaks<<<n_out, 256, 0, st>>>(sc.d_proj2, ctx->img_break, sc.d_out, p_x, p_y, TD);
        ok = hipGetLastError() == hipSuccess;
    }
    if (ok) {
        ok = hipMemcpyAsync(out_rows_host, sc.d_out, static_cast<size_t>(n_out) * TD * 4,
                            hipMemcpyDeviceToHost, st) == hipSuccess;
    }
    if (ok) ok = hipStreamSynchronize(st) == hipSuccess;

    if (!ok) {
        set_err(err_buf, err_cap, "HIP error during Pixtral vision forward pass");
        return -1;
    }

    const auto t2 = std::chrono::steady_clock::now();
    *out_n_rows = n_out;
    if (out_prep_ms)  *out_prep_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_tower_ms) *out_tower_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return 0;
}

}  // extern "C"
