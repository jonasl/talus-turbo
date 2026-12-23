// src/prefill/kernels.cu - see include/strata/prefill/kernels.hpp.
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/qsa_query_rows.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>

#include <algorithm>
#include <cfloat>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::prefill {
namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc, D = N * HC,
              LR = strata::core::kCompiledGeometry.hc_lr;
constexpr int S = strata::core::kCompiledGeometry.ssm_state_size, HK = strata::core::kCompiledGeometry.ssm_k_heads,
              HV = strata::core::kCompiledGeometry.ssm_v_heads, C = strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int FF = strata::core::kCompiledGeometry.n_ff, K_USED = strata::core::kCompiledGeometry.n_expert_used;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// The BF16 GEMMs' second operand (STRATA_PREFILL_BF16X2): what the BF16 image `hi` left out of f, itself in BF16.
// W.hi + W.lo carries ~16 mantissa bits of the activation - the decode path's FP32 x to within ~1e-5.
__device__ __forceinline__ uint16_t bf_lo(float f, uint16_t hi) { return bf(f - __uint_as_float((uint32_t) hi << 16)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
// A SwiGLU product for an FP16 GEMM: saturated, so a token with a massive activation cannot turn into inf and then
// NaN in the down projection (decode's q8_1 has room to ~8e6; FP16 ends at 65504).  A NaN stays NaN (fminf/fmaxf
// would make it -65504 and hide where it came from); finite values below 65504 round exactly as before.
__device__ __forceinline__ uint16_t hf_sat(float f) { return hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)); }
// The prompt path's 16-bit activation image for the BF16-weight GEMMs: BF16, or FP16 where the GEMM library is fast
// only in FP16 (prompt_f16() in gemm.cu: rocBLAS on gfx103x).  Set once per device before the first prompt.
#if defined(__HIPCC__)   // HIP only (#835): the CUDA kernels stay exactly as they were, they never read the flag
__device__ int g_act_f16 = 0;
__device__ __forceinline__ uint16_t act16(float f) { return g_act_f16 ? hf_sat(f) : bf(f); }
#else
__device__ __forceinline__ uint16_t act16(float f) { return bf(f); }
#endif
// block-wide sum for blockDim.x <= 1024, result broadcast
__device__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "prefill %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

// ---------------------------------------------------------------- hyper-connection
__global__ void gr_norm_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                               float* __restrict__ xn, uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        xn[row * N + d] = v;
        const uint16_t h = act16(v);
        xn16[row * N + d] = h;
        if (xn16_lo) xn16_lo[row * N + d] = bf_lo(v, h);
    }
}
// F-1: the row scale only (and the BF16 image); gr_mix_r_kernel recomputes r * rs * w itself, in the same order,
// so the FP32 copy of the normalized rows (T x 10240 floats) is neither written nor read
__global__ void gr_norm_rs_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                                  float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                  uint16_t* __restrict__ xn16_lo, int64_t ldx) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    const int64_t xo = (row / HC) * ldx + (int64_t) c * N;   // the BF16 image's row (token stride ldx)
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        const uint16_t h = act16(v);
        xn16[xo + d] = h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(v, h);
    }
}
__global__ void gr_mix_r_kernel(const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                                const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                int64_t T, uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float x = R[j] * rs[t * HC + c] * w[c * N + d];   // gr_norm_kernel's value, bit for bit
        s = fmaf(x, sigm(g[j]), s);
    }
    s /= (float) HC;
    mixed[i] = s;
    if (mixed16) {
        const uint16_t h = act16(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
// F-2: gr_write_kernel for one row (t, c), then gr_norm_rs_kernel's reduction over it with the next half's norm
// weights - the same thread-to-element mapping (256 threads, stride 256) and block_sum, so rs and the BF16 image are
// the same bits, and R is not read back
constexpr int GRW_PER = (N + 255) / 256;
__global__ void __launch_bounds__(256) gr_write_norm_rs_kernel(float* __restrict__ R, const float* __restrict__ bo,
                                                               const float* __restrict__ inj, int64_t inj_ld,
                                                               const float* __restrict__ w, float eps,
                                                               float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                                               uint16_t* __restrict__ xn16_lo, int64_t ldx) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int64_t t = row / HC;
    const int c = (int) (row % HC);
    float* r = R + row * N;
    const int64_t xo = t * ldx + (int64_t) c * N;
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
    float v[GRW_PER];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < GRW_PER; ++k) {
        const int d = k * 256 + (int) threadIdx.x;
        if constexpr (N % 256 != 0) { if (d >= N) break; }
        const float x = fmaf(bo[t * N + d], sc, r[d]);
        r[d] = x;
        v[k] = x;
        ss += x * x;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
#pragma unroll
    for (int k = 0; k < GRW_PER; ++k) {
        const int d = k * 256 + (int) threadIdx.x;
        if constexpr (N % 256 != 0) { if (d >= N) break; }
        const float x = v[k] * rs * w[c * N + d];
        const uint16_t h = act16(x);
        xn16[xo + d] = h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(x, h);
    }
}
// S23 (opt-in STRATA_CVEC_FUSE=1): a steered layer's FFN write, its control vector and the next half's norm in one
// pass over R (was gr_write + cvec_apply + gr_norm_rs: three).  The write is gr_write_kernel's, the vector
// cvec_kernel's (the same per-thread dot order over d = tid + 256 k, the same two-level xor reduction), the norm
// gr_norm_rs_kernel's (the same ss order and block_sum): the same bits.
__global__ void __launch_bounds__(256) gr_write_cvec_norm_rs_kernel(
    float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj, int64_t inj_ld,
    const float* __restrict__ v_l, const float* __restrict__ s_l, const int* __restrict__ on, int mode,
    const float* __restrict__ w, float eps, float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
    uint16_t* __restrict__ xn16_lo, int64_t ldx) {
    __shared__ float sh[32];
    __shared__ float part[8];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int64_t t = row / HC;
    const int c = (int) (row % HC);
    float* r = R + row * N;
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
    const float s = *s_l;
    const bool steer = *on != 0 && s != 0.0f;
    float x[GRW_PER];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < GRW_PER; ++k) {
        const int d = k * 256 + (int) threadIdx.x;
        if constexpr (N % 256 != 0) { if (d >= N) break; }
        const float xv = fmaf(bo[t * N + d], sc, r[d]);
        x[k] = xv;
        if (steer && mode == 0) dot = fmaf(xv, v_l[d], dot);
    }
    if (steer && mode == 0) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < 8 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * s;
    }
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < GRW_PER; ++k) {
        const int d = k * 256 + (int) threadIdx.x;
        if constexpr (N % 256 != 0) { if (d >= N) break; }
        float xv = x[k];
        if (steer) xv = mode == 0 ? fmaf(-dot, v_l[d], xv) : xv + v_l[d];
        r[d] = xv;
        x[k] = xv;
        ss += xv * xv;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
#pragma unroll
    for (int k = 0; k < GRW_PER; ++k) {
        const int d = k * 256 + (int) threadIdx.x;
        if constexpr (N % 256 != 0) { if (d >= N) break; }
        const float y = x[k] * rs * w[c * N + d];
        const uint16_t h = act16(y);
        xn16[t * ldx + (int64_t) c * N + d] = h;
        if (xn16_lo) xn16_lo[t * ldx + (int64_t) c * N + d] = bf_lo(y, h);
    }
}
__global__ void gr_silu_kernel(const float* __restrict__ lo, uint16_t* __restrict__ lo16, uint16_t* __restrict__ lo16_lo,
                               int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] / (float) HC;
    const float v = x / (1.0f + __expf(-x));
    const uint16_t h = act16(v);
    lo16[i] = h;
    if (lo16_lo) lo16_lo[i] = bf_lo(v, h);
}
__global__ void gr_mix_kernel(const float* __restrict__ xn, const float* __restrict__ g, float* __restrict__ mixed,
                              uint16_t* __restrict__ mixed16, int64_t T, uint16_t* __restrict__ mixed_h,
                              uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        s = fmaf(xn[j], sigm(g[j]), s);
    }
    s /= (float) HC;
    mixed[i] = s;
    if (mixed16) {
        const uint16_t h = act16(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
__global__ void gr_write_kernel(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
                                int64_t inj_ld, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, c = (i % D) / N, d = i % N;
    R[i] = fmaf(bo[t * N + d], 2.0f * sigm(inj[t * inj_ld + c] / (float) HC), R[i]);
}
__global__ void gr_broadcast_kernel(const float* __restrict__ e, float* __restrict__ R, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, d = i % N;
    R[i] = e[t * N + d];
}

// ---------------------------------------------------------------- GDN
__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                 int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = sigm(ab[t * 2 * HV + HV + h]);
}
// one thread per channel, walks the chunk; then a second kernel normalises
__global__ void gdn_conv_kernel(float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                                float* __restrict__ h, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = 0; t < T; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
    hist[c * 3] = v0; hist[c * 3 + 1] = v1; hist[c * 3 + 2] = v2;
}
// C-3: the same 4-tap causal conv, tiled over tokens: thread (c, tile) reads its tile's 3 predecessors from the
// chunk (or the history before it) instead of carrying them - the conv reads inputs, not its own outputs, so the
// tiles are independent. The same expression per element (so the same bits); the history is written afterwards.
constexpr int CONV_TILE = 64;
__global__ void gdn_conv_tiled_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                      const float* __restrict__ w, float* __restrict__ h, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
}
// Aurora (S23, opt-in STRATA_GDN_CONVL2=1): gdn_conv_tiled_kernel with gdn_l2_kernel folded in.  A block's 128 threads
// are the 128 channels of one head, so for the q / k heads (block < 2 HK) the norm's sum of squares is the block's:
// the same warp_sum, the same four partials added in the same order, the same v * rsqrtf(ss + eps) on the same
// stored value - the same bits, without writing h and reading it back (16 tokens per round).
__global__ void gdn_conv_l2_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                   const float* __restrict__ w, float* __restrict__ h, int64_t T, float eps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {   // gdn_conv_tiled_kernel's loop, verbatim
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
    if (blockIdx.x >= 2 * HK) return;   // v channels: no norm
    __shared__ float part[16][4];
    for (int64_t tb = t0; tb < t1; tb += 16) {
        const int n = (int) (t1 - tb < 16 ? t1 - tb : 16);
        for (int j = 0; j < n; ++j) {   // (each thread reads back its own stored value)
            const float v = h[(tb + j) * C + c];
            // gdn_l2_kernel as the compiler built it: the first xor step adds the partner's rounded square to an
            // unrounded own one (an fma), the other steps are plain adds - spelled out so no contraction can differ
            float sq = __fmaf_rn(v, v, __shfl_xor_sync(0xffffffffu, __fmul_rn(v, v), 16));
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
            if ((threadIdx.x & 31) == 0) part[j][threadIdx.x >> 5] = sq;
        }
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            const float ss = part[j][0] + part[j][1] + part[j][2] + part[j][3];
            h[(tb + j) * C + c] = h[(tb + j) * C + c] * rsqrtf(ss + eps);
        }
        __syncthreads();
    }
}
// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int64_t T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}
__global__ void gdn_l2_kernel(float* __restrict__ h, float eps) {
    // block (t, head) over the 32 q/k heads, 128 threads
    const int64_t t = blockIdx.y;
    const int head = blockIdx.x;
    float* x = h + t * C + head * S;
    const float v = x[threadIdx.x];
    float sq = warp_sum(v * v);
    __shared__ float part[4];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    x[threadIdx.x] = v * rsqrtf(ss + eps);
}
constexpr int RG = 4, RPG = S / RG;
__global__ void __launch_bounds__(S * RG) gdn_rec_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                         const float* __restrict__ gate,
                                                         const float* __restrict__ beta, const float* __restrict__ z,
                                                         const float* __restrict__ gamma, float eps,
                                                         float* __restrict__ y, uint16_t* __restrict__ y16, int64_t T,
                                                         int64_t ld16) {
    __shared__ float sk[S], sq[S], red[RG][S], wsum[16];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    const float g_col = gamma[col];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col] = kv;
        __syncthreads();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sp = 0.0f;
        if (rg == 0) {
            oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
            sp = oc * oc;
        }
        sp = warp_sum(sp);
        if ((tid & 31) == 0) wsum[tid >> 5] = sp;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float v = oc * rsqrtf(ss / (float) S + eps) * g_col * sigm(z[t * HV * S + head * S + col]);
            y[t * HV * S + head * S + col] = v;
            y16[t * ld16 + head * S + col] = hf(v);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}

// D-2: the recurrence with the value columns split over 4 blocks per head (4x the blocks of the kernel above, a
// quarter of its threads per __syncthreads), and the output norm - the only step that couples the head's columns -
// in its own kernel. Per column the same arithmetic in the same order (the 4 row-group partial sums added as
// red[0] + red[1] + red[2] + red[3]; the norm's warp sums over the same 32-column warps): the same bits.
constexpr int CB = 32, NCB = S / CB;
__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                const float* __restrict__ gate,
                                                                const float* __restrict__ beta,
                                                                float* __restrict__ oc_out, int64_t T) {
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) oc_out[t * HV * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}
// gdn_rec_cols_kernel with the next token's inputs (q/k rows, v, gate, beta) loaded into registers while this token
// computes (software pipelining).  The same arithmetic in the same order: the same bits, and the same CB-column split.
// STRATA_GDN_PIPELINE=0: gdn_rec_cols_kernel.
__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_pipe_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ oc_out, int64_t T) {
    constexpr int NT = CB * RG, LPT = S / NT;   // threads, q/k rows loaded per thread
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    float nq[LPT], nk[LPT], nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * C;
#pragma unroll
        for (int u = 0; u < LPT; ++u) { nq[u] = ht[qh * S + tid + u * NT]; nk[u] = ht[HK * S + qh * S + tid + u * NT]; }
        nv = ht[2 * HK * S + head * S + col];
        ng = gate[t * HV + head];
        nb = beta[t * HV + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        float cq[LPT], ck[LPT];
#pragma unroll
        for (int u = 0; u < LPT; ++u) { cq[u] = nq[u]; ck[u] = nk[u]; }
        const float cv = nv, cg = ng, cbt = nb;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < LPT; ++u) { sq[tid + u * NT] = cq[u]; sk[tid + u * NT] = ck[u]; }
        __syncthreads();
        if (t + 1 < T) fetch(t + 1);
        const float g = __expf(cg);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) oc_out[t * HV * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}
#if !defined(__HIPCC__)
// The recurrence with one thread for the three value heads that share a key head (head % HK): column c of heads
// qh, qh + 16 and qh + 32, row group rg.  gdn_rec_cols_pipe_kernel spends its time in shared memory, not in
// arithmetic: every thread of a warp needs the same 32 q and k values per token (the k twice), and a warp receives one
// such broadcast value per clock however wide the load.  Here every q/k value a thread loads feeds three heads, and a
// token's k row goes into registers once for both of its uses.  The inputs come in blocks of GDN_TB tokens, copied to
// shared memory by cp.async while the block before computes (one token ahead is shorter than a load from L2 takes),
// and the two cross-row-group sums have their own arrays, so a token needs 2 __syncthreads instead of 5: the second
// one of a token orders every read of rkv before the next token's writes, the next token's first one every read of ro
// before the writes after it.  64 blocks instead of 192.  Per value head and column the same arithmetic in the same
// order: the same bits (src/prefill/gdn_rec_parity.cu checks them and times the variants: 1.41x on a 4080 Super).
// sm_80+ cards that hold its 64 blocks at once (gdn_keyhead_ok); STRATA_GDN_KEYHEAD=0: gdn_rec_cols_pipe_kernel.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define STRATA_GDN_CP_ASYNC 0   // Turing builds: plain copies (never launched there, see gdn_keyhead_ok)
#else
#define STRATA_GDN_CP_ASYNC 1
#endif
__device__ __forceinline__ void gdn_cp4(float* smem, const float* gmem) {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *smem = *gmem;
#endif
}
__device__ __forceinline__ void gdn_cp16(float* smem, const float* gmem) {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void gdn_cp_commit() {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void gdn_cp_wait_prev() {   // every group but the newest has landed
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}
constexpr int GDN_TB = 8, VPK = HV / HK;   // tokens per staged block, value heads per key head
__global__ void __launch_bounds__(CB * RG) gdn_rec_kh_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                               const float* __restrict__ gate,
                                                               const float* __restrict__ beta,
                                                               float* __restrict__ oc_out, int64_t T) {
    constexpr int TB = GDN_TB, NT = CB * RG, QKP = S / 4, VP = CB / 4;   // threads, 16-byte pieces of a q/k row, of v
    __shared__ __align__(16) float sq[2][TB][S];
    __shared__ __align__(16) float sk[2][TB][S];
    __shared__ __align__(16) float sv[2][TB][VPK][CB];
    __shared__ float sg[2][TB][VPK], sb[2][TB][VPK], rkv[VPK][RG][CB], ro[VPK][RG][CB];
    const int qh = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    float s[VPK][RPG];
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        const float* base = state + ((size_t) (rg * RPG) * HV + qh + j * HK) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[j][r] = base[r * rs];
    }
    const int64_t nblk = (T + TB - 1) / TB;
    auto stage = [&](int64_t k) {   // tokens [k * TB, k * TB + TB) into buffer k & 1
        const int bb = (int) (k & 1);
        const int64_t t0 = k * TB;
        for (int p = tid; p < TB * 2 * QKP; p += NT) {
            const int i = p / (2 * QKP), w = p % (2 * QKP), isk = w / QKP, jj = (w % QKP) * 4;
            if (t0 + i < T)
                gdn_cp16(isk ? &sk[bb][i][jj] : &sq[bb][i][jj], h + (t0 + i) * C + (isk ? HK * S : 0) + qh * S + jj);
        }
        for (int p = tid; p < TB * VPK * VP; p += NT) {
            const int i = p / (VPK * VP), w = p % (VPK * VP), j = w / VP, jj = (w % VP) * 4;
            if (t0 + i < T)
                gdn_cp16(&sv[bb][i][j][jj], h + (t0 + i) * C + 2 * HK * S + (qh + j * HK) * S + cb * CB + jj);
        }
        for (int p = tid; p < 2 * TB * VPK; p += NT) {
            const int isb = p / (TB * VPK), w = p % (TB * VPK), i = w / VPK, j = w % VPK;
            if (t0 + i < T)
                gdn_cp4(isb ? &sb[bb][i][j] : &sg[bb][i][j], (isb ? beta : gate) + (t0 + i) * HV + qh + j * HK);
        }
    };
    if (nblk > 0) stage(0);
    gdn_cp_commit();
    for (int64_t k = 0; k < nblk; ++k) {
        // buffer (k + 1) & 1 was read by block k - 1, whose last token's second __syncthreads every thread has passed
        if (k + 1 < nblk) stage(k + 1);
        gdn_cp_commit();
        gdn_cp_wait_prev();
        __syncthreads();
        const int bb = (int) (k & 1);
        const int n = (int) ((T - k * TB) < TB ? (T - k * TB) : TB);
        for (int i = 0; i < n; ++i) {
            const int64_t t = k * TB + i;
            float kc[RPG];
#pragma unroll
            for (int r = 0; r < RPG; ++r) kc[r] = sk[bb][i][rg * RPG + r];
            float g[VPK], kv[VPK], delta[VPK], o[VPK];
#pragma unroll
            for (int j = 0; j < VPK; ++j) { g[j] = __expf(sg[bb][i][j]); kv[j] = 0.0f; o[j] = 0.0f; }
#pragma unroll
            for (int r = 0; r < RPG; ++r)
#pragma unroll
                for (int j = 0; j < VPK; ++j) kv[j] = fmaf(s[j][r], kc[r], kv[j]);
#pragma unroll
            for (int j = 0; j < VPK; ++j) rkv[j][rg][c] = kv[j];
            __syncthreads();
#pragma unroll
            for (int j = 0; j < VPK; ++j) {
                const float kv_col = rkv[j][0][c] + rkv[j][1][c] + rkv[j][2][c] + rkv[j][3][c];
                delta[j] = (sv[bb][i][j][c] - g[j] * kv_col) * sb[bb][i][j];
            }
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float qr = sq[bb][i][rg * RPG + r];
#pragma unroll
                for (int j = 0; j < VPK; ++j) {
                    s[j][r] = fmaf(g[j], s[j][r], kc[r] * delta[j]);
                    o[j] = fmaf(s[j][r], qr, o[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < VPK; ++j) ro[j][rg][c] = o[j];
            __syncthreads();
            if (rg < VPK)   // row group j writes head j's output
                oc_out[t * HV * S + (qh + rg * HK) * S + col] =
                    (ro[rg][0][c] + ro[rg][1][c] + ro[rg][2][c] + ro[rg][3][c]) * rsqrtf((float) S);
        }
    }
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        float* base = state + ((size_t) (rg * RPG) * HV + qh + j * HK) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * rs] = s[j][r];
    }
}
// gdn_rec_kh_kernel where it pays: a CUDA card with cp.async (sm_80+) that holds all 64 of its blocks at once (each
// walks the whole chunk, so blocks left for a second wave would double the time).  The busiest SM sets the pace: from
// 64 SMs up this kernel has one block per SM, below that two on some SMs, while the kernel before has ceil(192 / SMs).
// With the engine's grids on fewer SMs (gdn_rec_parity --bench), on a 4080 SUPER / a 3090: 1.40-1.42x / 1.28-1.29x at
// 64 SMs and more, 1.02-1.04x / 1.03-1.06x at 48 to 63 (two blocks against four: a draw, slower on neither),
// 1.28-1.31x / 1.28-1.30x at 39 to 47, 1.53-1.57x / 1.54-1.55x at 32 to 38.  Per call, from the current device (a
// layer split can mix cards).
bool gdn_keyhead_ok() {
    static const bool off = [] { const char* v = std::getenv("STRATA_GDN_KEYHEAD"); return v != nullptr && std::atoi(v) == 0; }();
    if (off) return false;
    static int known[64] = {};   // per device: 0 not asked yet, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (known[dev] == 0) {
        int major = 0, sms = 0, per_sm = 0;
        const bool yes = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && major >= 8 &&
                         cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, gdn_rec_kh_kernel, CB * RG, 0) ==
                             cudaSuccess &&
                         (int64_t) per_sm * sms >= (int64_t) HK * NCB;
        if (!yes) cudaGetLastError();
        known[dev] = yes ? 1 : 2;
    }
    return known[dev] == 1;
}
// STRATA_GDN_CHUNKED=1 (opt-in): the recurrence in chunks of GCH tokens (the WY form of the gated delta rule, as
// flash-linear-attention computes it), all in FP32.  Per value head, with g_t = exp(gate_t), gamma_t the gate's sum
// from the chunk's start to t (inclusive) and S0 the state before the chunk:
//   A[t][i] = beta_t exp(gamma_t - gamma_i) k_t.k_i (i < t),   T = (I + A)^-1 (unit lower triangular),
//   Y_t = beta_t (v_t - exp(gamma_t) S0^T k_t),   D = T Y (the delta rule's corrections, one per token),
//   o_t = exp(gamma_t) S0^T q_t + sum_{i <= t} exp(gamma_t - gamma_i) (q_t.k_i) D_i,
//   S = exp(gamma_last) S0 + sum_t exp(gamma_last - gamma_t) k_t D_t^T,
// the same state and outputs as the token-by-token kernels up to FP32 rounding (another order of the sums).
// gdn_chunk_prep_kernel builds T, P = exp(gamma_t - gamma_i) q_t.k_i (i <= t) and gamma for every chunk of a
// super-block at once (a block per chunk and key head: its three value heads share k and q); gdn_chunk_scan_kernel then
// walks the super-block's chunks per (value head, 16 columns): the state slice in registers, the products as small
// register-tiled matmuls from shared memory.  Every exponent is <= 0 (gates are negative), so nothing overflows.
// STRATA_GDN_CHUNKED=1 takes prompt chunks of this many tokens and more: on an RTX 5090 the two launches cost more
// than they save below ~100 tokens (gdn_rec_parity --bench: 32 tokens 0.58x gdn_rec_kh_kernel, 96 1.03x, 128 1.20x,
// 512 1.67x, 2048+ 1.81x)
constexpr int64_t kGdnChunkedMin = 128;
constexpr int GCH = 32;            // tokens per chunk (the prep's solve is a lane per token)
constexpr int GSB = 2048;          // tokens per super-block: the prep's scratch is GSB / GCH chunks of T, P and gamma
constexpr int GDV = 16;            // value columns per scan block
constexpr int GKP = S + 4;         // the scan's padded q / k rows (8 rows of a warp land on 8 banks)
constexpr int GTP = GCH + 1;       // padded T / P rows
static_assert(GCH == 32, "gdn_chunk_prep_kernel: a lane per token of the chunk");
constexpr size_t kChunkPrepSmem = sizeof(float) * (2 * GCH * (S + 1) + 2 * GCH * GTP);   // A over k / q
static_assert(VPK * GCH * GTP <= 2 * GCH * (S + 1), "gdn_chunk_prep_kernel: A fits where k and q were");
constexpr size_t kChunkScanSmem = sizeof(float) * (3 * GCH * GKP + VPK * (S * GDV + 3 * GCH * GDV));

__global__ void __launch_bounds__(256) gdn_chunk_prep_kernel(const float* __restrict__ h, const float* __restrict__ gate,
                                                             const float* __restrict__ beta, float* __restrict__ tm,
                                                             float* __restrict__ pm, float* __restrict__ gm, int64_t t0,
                                                             int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    float* sk = gsm;                       // [GCH][S + 1]
    float* sq = sk + GCH * (S + 1);        // [GCH][S + 1]
    float* skk = sq + GCH * (S + 1);       // [GCH][GTP]  k_t.k_i
    float* sqk = skk + GCH * GTP;          // [GCH][GTP]  q_t.k_i
    float* sa = gsm;                       // [VPK][GCH][GTP]  A, then T below the diagonal (over k and q:
                                           // read by then, so two blocks share an SM)
    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);
    {   // k and q as float4, every load issued before the first store
        constexpr int NP = GCH * S / 4 / 256;   // float4 a thread, each of k and q
        float4 kv[NP], qv[NP];
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            kv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + HK * S + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            float* dk = sk + t * (S + 1) + r;
            float* dq = sq + t * (S + 1) + r;
            dk[0] = kv[m].x; dk[1] = kv[m].y; dk[2] = kv[m].z; dk[3] = kv[m].w;
            dq[0] = qv[m].x; dq[1] = qv[m].y; dq[2] = qv[m].z; dq[3] = qv[m].w;
        }
    }
    __syncthreads();
    {   // lane i, rows warp + 8m: k_t.k_i and q_t.k_i on eight independent sums (rows 129 apart: 32 banks)
        constexpr int RW = GCH / 8;
        float kk[RW] = {}, qk[RW] = {};
        for (int r = 0; r < S; ++r) {
            const float ki = sk[lane * (S + 1) + r];
#pragma unroll
            for (int m = 0; m < RW; ++m) {
                kk[m] = fmaf(sk[(warp + 8 * m) * (S + 1) + r], ki, kk[m]);
                qk[m] = fmaf(sq[(warp + 8 * m) * (S + 1) + r], ki, qk[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < RW; ++m) {
            const int t = warp + 8 * m;
            skk[t * GTP + lane] = lane <= t ? kk[m] : 0.0f;
            sqk[t * GTP + lane] = lane <= t ? qk[m] : 0.0f;
        }
    }
    __syncthreads();
    if (warp >= VPK) return;
    const int vh = qh + warp * HK, i = lane;   // warp j: value head j of the key head; lane i: token i (column i)
    float* a = sa + warp * GCH * GTP;
    const float b = i < n ? beta[(tb + i) * HV + vh] : 0.0f;
    float gam = i < n ? gate[(tb + i) * HV + vh] : 0.0f;   // past the end: gate 0, beta 0 (no effect on S)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    // T = (I + A)^-1 by forward substitution, row by row in place: T[t][i] = -sum_{k < t} A[t][k] T[k][i] over the
    // finished rows (diagonal 1, zeros above it: the terms k < i add an exact 0, so the same bits as summing from k = i)
    // - a trip the whole warp shares, so the loads go ahead of the sums
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
#pragma unroll 8
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], a[k * GTP + i], v);
        __syncwarp();
        if (i < t) a[t * GTP + i] = v;
        __syncwarp();
    }
    float* T_ = tm + ((int64_t) ch * HV + vh) * GCH * GCH;
    float* P_ = pm + ((int64_t) ch * HV + vh) * GCH * GCH;
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t);
        T_[t * GCH + i] = a[t * GTP + i];
        P_[t * GCH + i] = i <= t ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f;
    }
    gm[((int64_t) ch * HV + vh) * GCH + i] = gam;
}

__device__ __forceinline__ void gdn_pf_l2(const float* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ void gdn_cp_wait_all() {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}
// A block per (key head, 16 value columns): 128 threads for each of the key head's three value heads, which share the
// staged k and q rows.  128 blocks, one an SM, in one wave (each walks every chunk: a second wave would double the
// time).  A thread owns one token's row of the products (4 columns) and holds that token's T and P rows in registers,
// loaded at the chunk's start so they land during the first product; the next chunk's k (a second buffer), q (after
// this chunk's last read of q), v, gamma and beta load while this chunk computes.  Three barriers a chunk.
__global__ void __launch_bounds__(128 * VPK) gdn_chunk_scan_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                   const float* __restrict__ beta, const float* __restrict__ tm,
                                                                   const float* __restrict__ pm, const float* __restrict__ gm,
                                                                   float* __restrict__ oc_out, int64_t t0, int nch, int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    constexpr int NT = 128 * VPK, HEAD = S * GDV + 3 * GCH * GDV;   // threads; a head's shared floats
    float* kbuf = gsm;                     // [2][GCH][GKP]  k, double-buffered
    float* sq = kbuf + 2 * GCH * GKP;      // [GCH][GKP]
    const int qh = blockIdx.x, c0 = blockIdx.y * GDV, j = threadIdx.x / 128, tid = threadIdx.x % 128;
    const int vh = qh + j * HK;
    float* ss = sq + GCH * GKP + j * HEAD; // [S][GDV]  the state slice at the chunk's start
    float* sy = ss + S * GDV;              // [GCH][GDV]  Y
    float* sd = sy + GCH * GDV;            // [GCH][GDV]  D
    float* sdd = sd + GCH * GDV;           // [GCH][GDV]  exp(gamma_last - gamma_t) D
    const int rq = tid >> 2, vq = tid & 3;   // the update's tile: rows 4rq..4rq+3; both tiles: columns 4vq..4vq+3
    const int tt = tid >> 2, vv = 4 * vq;    // the products' tile: token tt
    const size_t rs = (size_t) HV * S;
    auto stage_kq = [&](int64_t c_t0, int n, float* dst, bool isq) {   // k or q rows of a chunk, cp.async
        for (int p = threadIdx.x; p < GCH * (S / 4); p += NT) {
            const int t = p / (S / 4), r = (p % (S / 4)) * 4;
            if (t < n) gdn_cp16(dst + t * GKP + r, h + (c_t0 + t) * C + (isq ? 0 : HK * S) + qh * S + r);
            else *reinterpret_cast<float4*>(dst + t * GKP + r) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    // this tile's v, gamma, beta and the chunk's last gamma (registers)
    auto load_vgb = [&](int ch, int64_t c_t0, int n, float4& v4, float& gam, float& bet, float& glast) {
        v4 = tt < n ? __ldg(reinterpret_cast<const float4*>(h + (c_t0 + tt) * C + 2 * HK * S + vh * S + c0 + vv))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float* g = gm + ((int64_t) ch * HV + vh) * GCH;
        gam = __ldg(g + tt);
        glast = __ldg(g + GCH - 1);
        bet = tt < n ? __ldg(beta + (c_t0 + tt) * HV + vh) : 0.0f;
    };
    float s[4][4];
#pragma unroll
    for (int x = 0; x < 4; ++x) {
#pragma unroll
        for (int y = 0; y < 4; ++y) s[x][y] = state[(size_t) (4 * rq + x) * rs + (size_t) vh * S + c0 + vv + y];
        *reinterpret_cast<float4*>(&ss[(4 * rq + x) * GDV + vv]) = make_float4(s[x][0], s[x][1], s[x][2], s[x][3]);
    }
    const float out_scale = rsqrtf((float) S);
    float4 v4;
    float gam, bet, glast;
    {
        const int n0 = (int) min((int64_t) GCH, T - t0);
        stage_kq(t0, n0, kbuf, false);
        stage_kq(t0, n0, sq, true);
        gdn_cp_commit();
        load_vgb(0, t0, n0, v4, gam, bet, glast);
        gdn_cp_wait_all();
        __syncthreads();
    }
    for (int ch = 0; ch < nch; ++ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        const bool more = ch + 1 < nch;
        const int64_t n_t0 = c_t0 + GCH;
        const int nn = more ? (int) min((int64_t) GCH, T - n_t0) : 0;
        const float* sk = kbuf + (ch & 1) * GCH * GKP;
        // this token's T and P rows into registers now: they land while the first product runs
        float tr[GCH], pr[GCH];
        {
            const float4* T4 = reinterpret_cast<const float4*>(tm + (((int64_t) ch * HV + vh) * GCH + tt) * GCH);
            const float4* P4 = reinterpret_cast<const float4*>(pm + (((int64_t) ch * HV + vh) * GCH + tt) * GCH);
#pragma unroll
            for (int i = 0; i < GCH / 4; ++i) {
                const float4 a = __ldg(T4 + i), b = __ldg(P4 + i);
                tr[4 * i] = a.x; tr[4 * i + 1] = a.y; tr[4 * i + 2] = a.z; tr[4 * i + 3] = a.w;
                pr[4 * i] = b.x; pr[4 * i + 1] = b.y; pr[4 * i + 2] = b.z; pr[4 * i + 3] = b.w;
            }
        }
        float4 nv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float ngam = 0.0f, nbet = 0.0f, nglast = 0.0f;
        if (more) {   // the next chunk's v, gamma and beta; the one after into L2 (its k and q: after barrier A)
            load_vgb(ch + 1, n_t0, nn, nv4, ngam, nbet, nglast);
            const int64_t f_t0 = n_t0 + GCH;
            const int t = threadIdx.x >> 3, l = threadIdx.x & 7;
            if (t < GCH && f_t0 + t < T) gdn_pf_l2(h + (f_t0 + t) * C + (l < 4 ? HK * S : 0) + qh * S + 32 * (l & 3));
            if (tid < GCH) {
                gdn_pf_l2(tm + (((int64_t) (ch + 1) * HV + vh) * GCH + tid) * GCH);
                gdn_pf_l2(pm + (((int64_t) (ch + 1) * HV + vh) * GCH + tid) * GCH);
            }
        }
        // X = K S0 and Q S0 for token tt, then Y = beta (V - exp(gamma) X)
        float x[4] = {0.f, 0.f, 0.f, 0.f}, qs[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int r = 0; r < S; r += 4) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sk[tt * GKP + r]);
            const float4 q4 = *reinterpret_cast<const float4*>(&sq[tt * GKP + r]);
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w}, qq[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const float4 s4 = *reinterpret_cast<const float4*>(&ss[(r + jj) * GDV + vv]);
                x[0] = fmaf(kk[jj], s4.x, x[0]); x[1] = fmaf(kk[jj], s4.y, x[1]);
                x[2] = fmaf(kk[jj], s4.z, x[2]); x[3] = fmaf(kk[jj], s4.w, x[3]);
                qs[0] = fmaf(qq[jj], s4.x, qs[0]); qs[1] = fmaf(qq[jj], s4.y, qs[1]);
                qs[2] = fmaf(qq[jj], s4.z, qs[2]); qs[3] = fmaf(qq[jj], s4.w, qs[3]);
            }
        }
        const float e = expf(gam);
        *reinterpret_cast<float4*>(&sy[tt * GDV + vv]) = make_float4(bet * (v4.x - e * x[0]), bet * (v4.y - e * x[1]),
                                                                     bet * (v4.z - e * x[2]), bet * (v4.w - e * x[3]));
        __syncthreads();   // (A) Y complete; every read of q done
        if (more) {        // the next chunk's k into the other buffer, its q into the single q buffer
            stage_kq(n_t0, nn, kbuf + ((ch + 1) & 1) * GCH * GKP, false);
            stage_kq(n_t0, nn, sq, true);
            gdn_cp_commit();
        }
        // D = T Y (T is zero above its diagonal), and D decayed to the chunk's end for the update
        float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < GCH; ++i) {
            const float4 y4 = *reinterpret_cast<const float4*>(&sy[i * GDV + vv]);
            d[0] = fmaf(tr[i], y4.x, d[0]); d[1] = fmaf(tr[i], y4.y, d[1]);
            d[2] = fmaf(tr[i], y4.z, d[2]); d[3] = fmaf(tr[i], y4.w, d[3]);
        }
        const float f = expf(glast - gam);
        *reinterpret_cast<float4*>(&sd[tt * GDV + vv]) = make_float4(d[0], d[1], d[2], d[3]);
        *reinterpret_cast<float4*>(&sdd[tt * GDV + vv]) = make_float4(f * d[0], f * d[1], f * d[2], f * d[3]);
        __syncthreads();   // (B) D complete
        // o = exp(gamma) Q S0 + P D (P is zero above its diagonal), the output
        float o[4] = {e * qs[0], e * qs[1], e * qs[2], e * qs[3]};
#pragma unroll
        for (int i = 0; i < GCH; ++i) {
            const float4 d4 = *reinterpret_cast<const float4*>(&sd[i * GDV + vv]);
            o[0] = fmaf(pr[i], d4.x, o[0]); o[1] = fmaf(pr[i], d4.y, o[1]);
            o[2] = fmaf(pr[i], d4.z, o[2]); o[3] = fmaf(pr[i], d4.w, o[3]);
        }
        if (tt < n)
            *reinterpret_cast<float4*>(oc_out + (c_t0 + tt) * HV * S + vh * S + c0 + vv) =
                make_float4(o[0] * out_scale, o[1] * out_scale, o[2] * out_scale, o[3] * out_scale);
        // S = exp(gamma_last) S0 + K^T (decayed D)
        const float gL = expf(glast);
#pragma unroll
        for (int xx = 0; xx < 4; ++xx)
#pragma unroll
            for (int y = 0; y < 4; ++y) s[xx][y] *= gL;
#pragma unroll 4
        for (int t = 0; t < GCH; ++t) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sk[t * GKP + 4 * rq]);
            const float4 d4 = *reinterpret_cast<const float4*>(&sdd[t * GDV + vv]);
            const float kx[4] = {k4.x, k4.y, k4.z, k4.w}, dy[4] = {d4.x, d4.y, d4.z, d4.w};
#pragma unroll
            for (int xx = 0; xx < 4; ++xx)
#pragma unroll
                for (int y = 0; y < 4; ++y) s[xx][y] = fmaf(kx[xx], dy[y], s[xx][y]);
        }
#pragma unroll
        for (int xx = 0; xx < 4; ++xx)
            *reinterpret_cast<float4*>(&ss[(4 * rq + xx) * GDV + vv]) = make_float4(s[xx][0], s[xx][1], s[xx][2], s[xx][3]);
        v4 = nv4; gam = ngam; bet = nbet; glast = nglast;
        gdn_cp_wait_all();
        __syncthreads();   // (C) the new ss, the next k and q landed; every read of sd, sdd and this k buffer done
    }
#pragma unroll
    for (int xx = 0; xx < 4; ++xx)
#pragma unroll
        for (int y = 0; y < 4; ++y) state[(size_t) (4 * rq + xx) * rs + (size_t) vh * S + c0 + vv + y] = s[xx][y];
}

// The scratch, one a device: allocated on first use at its largest (GSB / GCH chunks of T, P and gamma: 25.6 MB) and
// kept (a device runs its prompt on one stream).  A stream-ordered allocation and free per call, even from a pool that
// keeps its memory, cost host time the GPU waited for (a 2K prompt's recurrence took 78 ms against 34 ms for
// gdn_rec_kh_kernel).
float* gdn_chunk_scratch() {
    static float* bufs[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return nullptr; }
    if (bufs[dev] == nullptr) {
        const size_t n = (size_t) (GSB / GCH) * HV * (2 * GCH * GCH + GCH);
        if (cudaMalloc((void**) &bufs[dev], n * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            bufs[dev] = nullptr;
        }
    }
    return bufs[dev];
}

// The whole recurrence of T tokens in super-blocks of GSB: a prep and a scan launch each, the scratch (T, P and gamma
// of a super-block's chunks: up to GSB / GCH x 48 heads x (2 x 32 x 32 + 32) floats, 25.6 MB) from gdn_chunk_scratch.
// y: the [T][HV][S] output.  An error return means nothing was launched (the caller takes another kernel): the scratch
// could not be had, or the card has fewer than 128 SMs (a second wave of the scan would double it) or too little
// shared memory for it (Turing).
cudaError_t gdn_rec_chunked(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                            cudaStream_t s) {
    if (T <= 0) return cudaSuccess;
    {   // sm_80+ (cp.async), the scan's 128 blocks one an SM in one wave, and its 93.7 KB of shared memory (else:
        // another kernel)
        int dev = 0, major = 0, sms = 0, smem = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
            cudaGetLastError();
            return cudaErrorNotSupported;
        }
        // STRATA_GDN_CHUNKED=2 skips the SM-count test (measurement on a card under 128 SMs: the scan then runs in
        // several waves and is expected to be slower than the default kernel; the architecture and shared-memory
        // tests stay)
        static const bool any_sms = [] { const char* v = std::getenv("STRATA_GDN_CHUNKED"); return v != nullptr && std::atoi(v) >= 2; }();
        if (strata::cc_major_of(major) < 8 || (!any_sms && sms < HK * (S / GDV)) || (size_t) strata::smem_optin_of(smem) < kChunkScanSmem)
            return cudaErrorNotSupported;
    }
    float* scratch = gdn_chunk_scratch();
    if (scratch == nullptr) return cudaErrorMemoryAllocation;
    const int nb = (int) ((std::min<int64_t>(GSB, T) + GCH - 1) / GCH);
    const size_t tsz = (size_t) nb * HV * GCH * GCH;
    float *tm = scratch, *pm = tm + tsz, *gm = pm + tsz;
    {   // once a device
        static bool attrs[64] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && !attrs[dev]) {
            cudaFuncSetAttribute(gdn_chunk_prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kChunkPrepSmem);
            cudaFuncSetAttribute(gdn_chunk_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kChunkScanSmem);
            attrs[dev] = true;
        }
    }
    for (int64_t t0 = 0; t0 < T; t0 += GSB) {
        const int nch = (int) ((std::min<int64_t>(GSB, T - t0) + GCH - 1) / GCH);
        gdn_chunk_prep_kernel<<<dim3((unsigned) nch, HK), 256, kChunkPrepSmem, s>>>(h, gate, beta, tm, pm, gm, t0, T);
        gdn_chunk_scan_kernel<<<dim3(HK, S / GDV), 128 * VPK, kChunkScanSmem, s>>>(state, h, beta, tm, pm, gm, y, t0, nch, T);
    }
    return cudaSuccess;   // launch errors surface at the caller's check; an error above means nothing ran
}
#endif
#if defined(__HIPCC__)   // the Aurora (gfx11) recurrence kernels: AMD builds only
// Aurora (S23): the recurrence with the column-split grid of gdn_rec_cols_pipe_kernel (four 32-column blocks per value
// head) but FOUR LANES per column, lane g holding the column's state rows 32g .. 32g + 31 in registers - exactly the
// row group the old kernel's thread (col, rg = g) held - so a token needs no __syncthreads: the four kv / o partials
// meet through wave shuffles and are added in the old order red[0] + red[1] + red[2] + red[3] (the same bits;
// tests/hip/gdn_rec_head.cpp).  The q/k rows, v, gate and beta are staged in LDS HT tokens at a time, the next chunk
// loaded into registers while this one computes, and a token's k and q rows are read into registers before its
// products (one LDS latency per token, not one per load).  The old kernels took ~4 barriers per token and ~3.5 us
// per token and layer on the Radeon 8060S; the output norm runs after it in gdn_out_norm_warp_kernel.
// STRATA_GDN_HEAD=0: the old kernels.
constexpr int HT = 4;                           // tokens per staged chunk (LDS ~10 KB: all 192 blocks resident)
constexpr int QCB = 32;                         // columns per block
constexpr int QTH = QCB * 4;                    // threads per block: 4 lanes per column
constexpr int QRS = 36;                         // staged row-group stride (32 rows + 4 pad: the 4 groups' reads
                                                // land in different LDS banks)
constexpr int QPF = HT * 2 * S / 4 / QTH;       // float4 of q/k each thread prefetches per chunk (2)
__global__ void __launch_bounds__(QTH) gdn_rec_quad_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                           const float* __restrict__ gate, const float* __restrict__ beta,
                                                           float* __restrict__ oc_out, int64_t T) {
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];   // [buffer][token][q | k][group][row (padded)]
    __shared__ float sgb[2][2][HT];                         // [buffer][gate | beta][token]
    __shared__ float sv[2][HT][QCB];                        // [buffer][token][column] v
    const int head = blockIdx.x / (S / QCB), cb = blockIdx.x % (S / QCB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane >> 3, cl = wave * 8 + (lane & 7), col = cb * QCB + cl;   // row group, column in block / head
    const int qh = head % HK;
    float s[32];
    {
        const float* base = state + ((size_t) (g * 32) * HV + head) * S + col;
#pragma unroll
        for (int r = 0; r < 32; ++r) s[r] = base[(size_t) r * HV * S];
    }
    float4 pf[QPF];
    float pv[HT], pgb = 0.0f;
    // chunk c's inputs into registers: q/k (float4 i of the chunk's [token][q|k][S/4] block), the column's v (lanes of
    // group 0) and gate (threads 0..HT-1) / beta (HT..2HT-1) of token `tid % HT`
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[tt] = t < T ? h[t * C + 2 * HK * S + head * S + col] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? gate : beta)[t * HV + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int src0 = lane & 7;                       // lane of group 0 for this column; group j is src0 + 8 j
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) sv[b][tt][cl] = pv[tt];
        }
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();                               // chunk c staged (buffer b was last read two chunks ago)
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        for (int tt = 0; tt < nt; ++tt) {
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kv = fmaf(s[r], k[r], kv);
            const float p0 = __shfl_sync(0xffffffffu, kv, src0), p1 = __shfl_sync(0xffffffffu, kv, src0 + 8),
                        p2 = __shfl_sync(0xffffffffu, kv, src0 + 16), p3 = __shfl_sync(0xffffffffu, kv, src0 + 24);
            const float kv_col = p0 + p1 + p2 + p3;
            const float cvt = sv[b][tt][cl], cbt = sgb[b][1][tt];
            const float delta = (cvt - g_exp * kv_col) * cbt;
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                s[r] = fmaf(g_exp, s[r], k[r] * delta);
                o = fmaf(s[r], q[r], o);
            }
            const float o0 = __shfl_sync(0xffffffffu, o, src0), o1 = __shfl_sync(0xffffffffu, o, src0 + 8),
                        o2 = __shfl_sync(0xffffffffu, o, src0 + 16), o3 = __shfl_sync(0xffffffffu, o, src0 + 24);
            if (g == 0) oc_out[(t0 + tt) * HV * S + head * S + col] = (o0 + o1 + o2 + o3) * rs_s;
        }
    }
    {
        float* base = state + ((size_t) (g * 32) * HV + head) * S + col;
#pragma unroll
        for (int r = 0; r < 32; ++r) base[(size_t) r * HV * S] = s[r];
    }
}
// Aurora (S23, opt-in STRATA_GDN_PP=1): gdn_rec_quad_kernel with the same arithmetic in the same order, two changes in
// how it is compiled.  (1) The VGPR count: the 32 state-row addresses of the first loads were kept live across the
// whole walk to be reused by the final stores (64 VGPRs, 196 in all = 7 waves a SIMD for the 192 blocks of 4 waves
// that need 9.6): the stores' lane offset goes through an asm so the addresses are made again, 133 VGPRs, all blocks
// resident.  (2) A full chunk's four tokens run with the state alternating between two register sets (the update
// writes the other set), so the compiler emits no 32 register copies after the update.
__global__ void __launch_bounds__(QTH) gdn_rec_quad_pp_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                           const float* __restrict__ gate, const float* __restrict__ beta,
                                                           float* __restrict__ oc_out, int64_t T) {
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];   // [buffer][token][q | k][group][row (padded)]
    __shared__ float sgb[2][2][HT];                         // [buffer][gate | beta][token]
    __shared__ float sv[2][HT][QCB];                        // [buffer][token][column] v
    const int head = blockIdx.x / (S / QCB), cb = blockIdx.x % (S / QCB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane >> 3, cl = wave * 8 + (lane & 7), col = cb * QCB + cl;   // row group, column in block / head
    const int qh = head % HK;
    float s[32];
    {
        const float* sb = state + (size_t) head * S;
        const uint32_t voff = (uint32_t) ((g * 32) * HV * S + col);
#pragma unroll
        for (int r = 0; r < 32; ++r) s[r] = sb[(size_t) r * HV * S + voff];
    }
    float4 pf[QPF];
    float pv[HT], pgb = 0.0f;
    // chunk c's inputs into registers: q/k (float4 i of the chunk's [token][q|k][S/4] block), the column's v (lanes of
    // group 0) and gate (threads 0..HT-1) / beta (HT..2HT-1) of token `tid % HT`
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[tt] = t < T ? h[t * C + 2 * HK * S + head * S + col] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? gate : beta)[t * HV + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int src0 = lane & 7;                       // lane of group 0 for this column; group j is src0 + 8 j
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) sv[b][tt][cl] = pv[tt];
        }
#pragma unroll
        for (int u = 0; u < QPF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();                               // chunk c staged (buffer b was last read two chunks ago)
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        auto token = [&](int tt, float (&sin)[32], float (&sout)[32]) {
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) kv = fmaf(sin[r], k[r], kv);
            const float p0 = __shfl_sync(0xffffffffu, kv, src0), p1 = __shfl_sync(0xffffffffu, kv, src0 + 8),
                        p2 = __shfl_sync(0xffffffffu, kv, src0 + 16), p3 = __shfl_sync(0xffffffffu, kv, src0 + 24);
            const float kv_col = p0 + p1 + p2 + p3;
            const float cvt = sv[b][tt][cl], cbt = sgb[b][1][tt];
            const float delta = (cvt - g_exp * kv_col) * cbt;
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                sout[r] = fmaf(g_exp, sin[r], k[r] * delta);
                o = fmaf(sout[r], q[r], o);
            }
            const float o0 = __shfl_sync(0xffffffffu, o, src0), o1 = __shfl_sync(0xffffffffu, o, src0 + 8),
                        o2 = __shfl_sync(0xffffffffu, o, src0 + 16), o3 = __shfl_sync(0xffffffffu, o, src0 + 24);
            if (g == 0) oc_out[(t0 + tt) * HV * S + head * S + col] = (o0 + o1 + o2 + o3) * rs_s;
        };
        if (nt == HT) {   // the state alternates between two register sets: no copy after the update
            float s2[32];
            token(0, s, s2);
            token(1, s2, s);
            token(2, s, s2);
            token(3, s2, s);
        } else {
            for (int tt = 0; tt < nt; ++tt) {
                float s2[32];
                token(tt, s, s2);
#pragma unroll
                for (int r = 0; r < 32; ++r) s[r] = s2[r];
            }
        }
    }
    {
        float* sb = state + (size_t) head * S;
        uint32_t voff = (uint32_t) ((g * 32) * HV * S + col);
        asm volatile("" : "+v"(voff));   // (so the loads' 32 addresses are not kept alive across the whole loop)
#pragma unroll
        for (int r = 0; r < 32; ++r) sb[(size_t) r * HV * S + voff] = s[r];
    }
}

// Aurora (S23, opt-in STRATA_GDN_PP=2): gdn_rec_quad_kernel with two columns per lane (a wave: 4 row groups x 8 lanes x
// 2 columns = 16 columns; a block of 4 waves 64 columns, 96 blocks).  A lane's two columns share the k / q rows it
// reads from shared memory (half the LDS reads and shuffles per column, the kernel's limit) and give each wave two
// independent dependency chains; the 384 waves fit in one round at 230 VGPRs.  Per column the same arithmetic in
// the same order (the same bits as gdn_rec_quad_kernel).  The store of the state goes through an asm for the reason
// given at gdn_rec_quad_pp_kernel.

// ---- C2: two columns per lane (a wave: 4 row groups x 8 lanes x 2 columns = 16 columns; a block of 4 waves 64
// columns).  A lane's two columns share the k / q rows it reads from LDS (half the LDS reads and shuffles per column
// and two independent dependency chains in each wave).  Per column the same arithmetic in the same order.
constexpr int C2CB = 64;                          // columns per block
constexpr int C2PF = HT * 2 * S / 4 / QTH;        // float4 of q/k each thread prefetches per chunk (2)
__global__ void __launch_bounds__(QTH) gdn_rec_quad2c_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                             const float* __restrict__ gate, const float* __restrict__ beta,
                                                             float* __restrict__ oc_out, int64_t T) {
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];
    __shared__ float sgb[2][2][HT];
    __shared__ float sv[2][HT][C2CB];
    const int head = blockIdx.x / (S / C2CB), cb = blockIdx.x % (S / C2CB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane >> 3, cl0 = wave * 16 + (lane & 7), cl1 = cl0 + 8;   // the lane's two columns in the block
    const int col0 = cb * C2CB + cl0, col1 = cb * C2CB + cl1;
    const int qh = head % HK;
    float s0[32], s1[32];
    {
        const float* sb = state + (size_t) head * S;
        const uint32_t voff = (uint32_t) ((g * 32) * HV * S);
#pragma unroll
        for (int r = 0; r < 32; ++r) { s0[r] = sb[(size_t) r * HV * S + voff + col0]; s1[r] = sb[(size_t) r * HV * S + voff + col1]; }
    }
    float4 pf[C2PF];
    float pv[2][HT], pgb = 0.0f;
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < C2PF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[0][tt] = t < T ? h[t * C + 2 * HK * S + head * S + col0] : 0.0f;
                pv[1][tt] = t < T ? h[t * C + 2 * HK * S + head * S + col1] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? gate : beta)[t * HV + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int src0 = lane & 7;
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) { sv[b][tt][cl0] = pv[0][tt]; sv[b][tt][cl1] = pv[1][tt]; }
        }
#pragma unroll
        for (int u = 0; u < C2PF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        for (int tt = 0; tt < nt; ++tt) {
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) { kv0 = fmaf(s0[r], k[r], kv0); kv1 = fmaf(s1[r], k[r], kv1); }
            const float a0 = __shfl_sync(0xffffffffu, kv0, src0), a1 = __shfl_sync(0xffffffffu, kv0, src0 + 8),
                        a2 = __shfl_sync(0xffffffffu, kv0, src0 + 16), a3 = __shfl_sync(0xffffffffu, kv0, src0 + 24);
            const float b0 = __shfl_sync(0xffffffffu, kv1, src0), b1 = __shfl_sync(0xffffffffu, kv1, src0 + 8),
                        b2 = __shfl_sync(0xffffffffu, kv1, src0 + 16), b3 = __shfl_sync(0xffffffffu, kv1, src0 + 24);
            const float kvc0 = a0 + a1 + a2 + a3, kvc1 = b0 + b1 + b2 + b3;
            const float cbt = sgb[b][1][tt];
            const float d0 = (sv[b][tt][cl0] - g_exp * kvc0) * cbt, d1 = (sv[b][tt][cl1] - g_exp * kvc1) * cbt;
            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                s0[r] = fmaf(g_exp, s0[r], k[r] * d0);
                s1[r] = fmaf(g_exp, s1[r], k[r] * d1);
                o0 = fmaf(s0[r], q[r], o0);
                o1 = fmaf(s1[r], q[r], o1);
            }
            const float x0 = __shfl_sync(0xffffffffu, o0, src0), x1 = __shfl_sync(0xffffffffu, o0, src0 + 8),
                        x2 = __shfl_sync(0xffffffffu, o0, src0 + 16), x3 = __shfl_sync(0xffffffffu, o0, src0 + 24);
            const float y0 = __shfl_sync(0xffffffffu, o1, src0), y1 = __shfl_sync(0xffffffffu, o1, src0 + 8),
                        y2 = __shfl_sync(0xffffffffu, o1, src0 + 16), y3 = __shfl_sync(0xffffffffu, o1, src0 + 24);
            if (g == 0) {
                oc_out[(t0 + tt) * HV * S + head * S + col0] = (x0 + x1 + x2 + x3) * rs_s;
                oc_out[(t0 + tt) * HV * S + head * S + col1] = (y0 + y1 + y2 + y3) * rs_s;
            }
        }
    }
    {
        float* sb = state + (size_t) head * S;
        uint32_t voff = (uint32_t) ((g * 32) * HV * S);
        asm volatile("" : "+v"(voff));
#pragma unroll
        for (int r = 0; r < 32; ++r) { sb[(size_t) r * HV * S + voff + col0] = s0[r]; sb[(size_t) r * HV * S + voff + col1] = s1[r]; }
    }
}

// rb-fn (STRATA_GDN_PP=3, gfx1151 default): gdn_rec_quad2c_kernel with the four row groups of a column in four
// CONSECUTIVE lanes (lane = 4 p + g) instead of lanes 8 apart, so the kv / o partials meet through DPP quad_perm
// broadcasts (VALU, no LDS) instead of 16 ds_bpermute_b32 per token and the waits on them.  Per column every operation
// is the same as gdn_rec_quad2c_kernel's, in the same order: the same four 32-row fma chains from +0, then
// ((p0 + p1) + p2) + p3 (IEEE addition is commutative, so the operand order inside one add does not change a bit), the
// same delta / update / output expressions.  tests/hip/gdn_scan_bench.cpp checks y16 and the state bitwise.
template <int J> __device__ __forceinline__ float gdn_qb(float v) {   // lane 4 (lane / 4) + J's v, every lane
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), J * 0x55, 0xF, 0xF, false));
}
__device__ __forceinline__ float gdn_q4sum(float v) {
    float t = gdn_qb<0>(v) + gdn_qb<1>(v);
    t = t + gdn_qb<2>(v);
    return t + gdn_qb<3>(v);
}
// Two forms (both the same bits as gdn_rec_quad2c_kernel; tests/hip/gdn_scan_bench.cpp):
//  * gdn_rec_dpp2c_kernel: the state alternates between two register sets (the update writes the other set: the
//    compiler's v_fmac puts the new value in the product's register, and with one set it copies 64 registers back
//    after every token).
//  * gdn_rec_dpp2f_kernel<HTF>: one register set, the update an in-place v_fma_f32 (the same single-rounding fma), and
//    inside a full chunk token t + 1's kv products computed in the same loop over the rows as token t's update and
//    output (they read the updated state row by row as the separate loop would: the same chain in the same order), so
//    the loop runs four independent fma chains instead of two.
__device__ __forceinline__ void gdn_fma_inplace(float& a, float g, float p) {   // a = fmaf(g, a, p)
    asm("v_fma_f32 %0, %1, %0, %2" : "+v"(a) : "v"(g), "v"(p));
}
__global__ void __launch_bounds__(QTH) gdn_rec_dpp2c_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                            const float* __restrict__ gate, const float* __restrict__ beta,
                                                            float* __restrict__ oc_out, int64_t T) {
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];
    __shared__ float sgb[2][2][HT];
    __shared__ float sv[2][HT][C2CB];
    const int head = blockIdx.x / (S / C2CB), cb = blockIdx.x % (S / C2CB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane & 3, cl0 = wave * 16 + (lane >> 2), cl1 = cl0 + 8;   // row group; the lane's two columns
    const int col0 = cb * C2CB + cl0, col1 = cb * C2CB + cl1;
    const int qh = head % HK;
    float s0[32], s1[32], u0[32], u1[32];
    {
        const float* sb = state + (size_t) head * S;
        const uint32_t voff = (uint32_t) ((g * 32) * HV * S);
#pragma unroll
        for (int r = 0; r < 32; ++r) { s0[r] = sb[(size_t) r * HV * S + voff + col0]; s1[r] = sb[(size_t) r * HV * S + voff + col1]; }
    }
    float4 pf[C2PF];
    float pv[2][HT], pgb = 0.0f;
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < C2PF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[0][tt] = t < T ? h[t * C + 2 * HK * S + head * S + col0] : 0.0f;
                pv[1][tt] = t < T ? h[t * C + 2 * HK * S + head * S + col1] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? gate : beta)[t * HV + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) { sv[b][tt][cl0] = pv[0][tt]; sv[b][tt][cl1] = pv[1][tt]; }
        }
#pragma unroll
        for (int u = 0; u < C2PF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HT) sgb[b][tid / HT][tid % HT] = pgb;
        __syncthreads();
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        auto step = [&](int tt, float (&a0)[32], float (&a1)[32], float (&n0)[32], float (&n1)[32]) {
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) { kv0 = fmaf(a0[r], k[r], kv0); kv1 = fmaf(a1[r], k[r], kv1); }
            const float kvc0 = gdn_q4sum(kv0), kvc1 = gdn_q4sum(kv1);
            const float cbt = sgb[b][1][tt];
            const float d0 = (sv[b][tt][cl0] - g_exp * kvc0) * cbt, d1 = (sv[b][tt][cl1] - g_exp * kvc1) * cbt;
            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                n0[r] = fmaf(g_exp, a0[r], k[r] * d0);
                n1[r] = fmaf(g_exp, a1[r], k[r] * d1);
                o0 = fmaf(n0[r], q[r], o0);
                o1 = fmaf(n1[r], q[r], o1);
            }
            const float x = gdn_q4sum(o0), y = gdn_q4sum(o1);
            if (g == 0) {
                oc_out[(t0 + tt) * HV * S + head * S + col0] = x * rs_s;
                oc_out[(t0 + tt) * HV * S + head * S + col1] = y * rs_s;
            }
        };
        int tt = 0;
        for (; tt + 1 < nt; tt += 2) {
            step(tt, s0, s1, u0, u1);
            step(tt + 1, u0, u1, s0, s1);
        }
        if (tt < nt) {   // an odd last token (the prompt's last chunk only)
            step(tt, s0, s1, u0, u1);
#pragma unroll
            for (int r = 0; r < 32; ++r) { s0[r] = u0[r]; s1[r] = u1[r]; }
        }
    }
    {
        float* sb = state + (size_t) head * S;
        uint32_t voff = (uint32_t) ((g * 32) * HV * S);
        asm volatile("" : "+v"(voff));
#pragma unroll
        for (int r = 0; r < 32; ++r) { sb[(size_t) r * HV * S + voff + col0] = s0[r]; sb[(size_t) r * HV * S + voff + col1] = s1[r]; }
    }
}

template <int HTF>
__global__ void __launch_bounds__(QTH) gdn_rec_dpp2f_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                            const float* __restrict__ gate, const float* __restrict__ beta,
                                                            float* __restrict__ oc_out, int64_t T) {
    constexpr int PF = HTF * 2 * S / 4 / QTH;   // float4 of q/k each thread prefetches per chunk
    __shared__ __align__(16) float sqk[2][HTF][2][4 * QRS];
    __shared__ float sgb[2][2][HTF];
    __shared__ float sv[2][HTF][C2CB];
    const int head = blockIdx.x / (S / C2CB), cb = blockIdx.x % (S / C2CB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane & 3, cl0 = wave * 16 + (lane >> 2), cl1 = cl0 + 8;   // row group; the lane's two columns
    const int col0 = cb * C2CB + cl0, col1 = cb * C2CB + cl1;
    const int qh = head % HK;
    float s0[32], s1[32];
    {
        const float* sb = state + (size_t) head * S;
        const uint32_t voff = (uint32_t) ((g * 32) * HV * S);
#pragma unroll
        for (int r = 0; r < 32; ++r) { s0[r] = sb[(size_t) r * HV * S + voff + col0]; s1[r] = sb[(size_t) r * HV * S + voff + col1]; }
    }
    float4 pf[PF];
    float pv[2][HTF], pgb = 0.0f;
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HTF;
#pragma unroll
        for (int u = 0; u < PF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HTF; ++tt) {
                const int64_t t = t0 + tt;
                pv[0][tt] = t < T ? h[t * C + 2 * HK * S + head * S + col0] : 0.0f;
                pv[1][tt] = t < T ? h[t * C + 2 * HK * S + head * S + col1] : 0.0f;
            }
        }
        if (tid < 2 * HTF) {
            const int64_t t = t0 + (tid % HTF);
            pgb = t < T ? (tid < HTF ? gate : beta)[t * HV + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int64_t nch = (T + HTF - 1) / HTF;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < HTF; ++tt) { sv[b][tt][cl0] = pv[0][tt]; sv[b][tt][cl1] = pv[1][tt]; }
        }
#pragma unroll
        for (int u = 0; u < PF; ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * HTF) sgb[b][tid / HTF][tid % HTF] = pgb;
        __syncthreads();
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * HTF;
        const int nt = (int) (T - t0 < HTF ? T - t0 : HTF);
        auto ldrow = [&](int tt, int part, float (&x)[32]) {   // token tt's k (part 1) or q (part 0) rows of group g
            const float4* x4 = reinterpret_cast<const float4*>(&sqk[b][tt][part][g * QRS]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 v = x4[j];
                x[4 * j] = v.x; x[4 * j + 1] = v.y; x[4 * j + 2] = v.z; x[4 * j + 3] = v.w;
            }
        };
        // token tt, its kv partials (kv0, kv1) already summed over the rows of group g; with NX also token tt + 1's
        // partials from the new state and its k rows (loaded into kn)
        auto step = [&](auto nx, int tt, const float (&kk)[32], float (&kn)[32], float& kv0, float& kv1) {
            constexpr bool NX = decltype(nx)::value;
            float q[32];
            ldrow(tt, 0, q);
            if constexpr (NX) ldrow(tt + 1, 1, kn);
            const float g_exp = __expf(sgb[b][0][tt]);
            const float kvc0 = gdn_q4sum(kv0), kvc1 = gdn_q4sum(kv1);
            const float cbt = sgb[b][1][tt];
            const float d0 = (sv[b][tt][cl0] - g_exp * kvc0) * cbt, d1 = (sv[b][tt][cl1] - g_exp * kvc1) * cbt;
            float o0 = 0.0f, o1 = 0.0f, m0 = 0.0f, m1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                gdn_fma_inplace(s0[r], g_exp, kk[r] * d0);
                gdn_fma_inplace(s1[r], g_exp, kk[r] * d1);
                o0 = fmaf(s0[r], q[r], o0);
                o1 = fmaf(s1[r], q[r], o1);
                if constexpr (NX) { m0 = fmaf(s0[r], kn[r], m0); m1 = fmaf(s1[r], kn[r], m1); }
            }
            if constexpr (NX) { kv0 = m0; kv1 = m1; }
            const float x = gdn_q4sum(o0), y = gdn_q4sum(o1);
            if (g == 0) {
                oc_out[(t0 + tt) * HV * S + head * S + col0] = x * rs_s;
                oc_out[(t0 + tt) * HV * S + head * S + col1] = y * rs_s;
            }
        };
        using Y = std::integral_constant<bool, true>;
        using N = std::integral_constant<bool, false>;
        float kA[32], kB[32], kv0 = 0.0f, kv1 = 0.0f;
        auto kvchain = [&](const float (&kk)[32]) {
            kv0 = 0.0f; kv1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) { kv0 = fmaf(s0[r], kk[r], kv0); kv1 = fmaf(s1[r], kk[r], kv1); }
        };
        if (nt == HTF) {   // a full chunk: every token but the last also makes the next token's kv
            ldrow(0, 1, kA);
            kvchain(kA);
#pragma unroll
            for (int tt = 0; tt < HTF - 2; tt += 2) {
                step(Y{}, tt, kA, kB, kv0, kv1);
                step(Y{}, tt + 1, kB, kA, kv0, kv1);
            }
            step(Y{}, HTF - 2, kA, kB, kv0, kv1);
            step(N{}, HTF - 1, kB, kA, kv0, kv1);
        } else {           // the prompt's last, partial chunk: token by token
            for (int tt = 0; tt < nt; ++tt) {
                ldrow(tt, 1, kA);
                kvchain(kA);
                step(N{}, tt, kA, kB, kv0, kv1);
            }
        }
    }
    {
        float* sb = state + (size_t) head * S;
        uint32_t voff = (uint32_t) ((g * 32) * HV * S);
        asm volatile("" : "+v"(voff));
#pragma unroll
        for (int r = 0; r < 32; ++r) { sb[(size_t) r * HV * S + voff + col0] = s0[r]; sb[(size_t) r * HV * S + voff + col1] = s1[r]; }
    }
}

// gdn_out_norm_kernel's body over a grid-stride walk of the (token, head) rows: the old kernel launched a 128-thread
// block per row (T * 48 blocks; ~45 GB/s on the 8060S).  The same code per row (the same compiled arithmetic: a wave
// per row with four values per lane rounded differently in its first xor step).
#if defined(__HIPCC__)
__device__ __forceinline__ float npu_stream_z_val(const uint8_t* stream, uint32_t tl, uint32_t cc,
                                                 uint32_t tile_rows_c) {
    constexpr uint32_t kTileN = 128;
    const uint32_t groups_per_tile = tile_rows_c * kTileN / 8;
    constexpr uint32_t kTilesN = 1024 / kTileN;
    const uint32_t tile_row = tl / tile_rows_c;
    const uint32_t r = tl % tile_rows_c;
    const uint32_t tile_col = cc / kTileN;
    const uint32_t c = cc % kTileN;
    const uint32_t rib = r & 7;
    const uint32_t br = (r >> 3) & 1;
    const uint32_t sr = r >> 4;
    const uint32_t bc = (c >> 3) & 1;
    const uint32_t sc = c >> 4;
    const uint32_t gi = rib | (bc << 3) | (br << 4) | (sc << 5) | (sr << 8);
    const uint8_t* p = stream + (size_t{tile_row * kTilesN + tile_col} * groups_per_tile + gi) * 9;
    return static_cast<float>(static_cast<int8_t>(p[1 + (c & 7)])) *
           (ldexpf(1.0f, static_cast<int>(p[0]) - 127) / 64.0f);
}

template <bool WY>
__global__ void __launch_bounds__(S) gdn_out_norm_npu_kernel(
    const float* __restrict__ z, const float* __restrict__ gamma, float eps, float* __restrict__ y,
    uint16_t* __restrict__ y16, int64_t rows, int64_t ld16,
    const uint8_t* const* z_streams, uint32_t z_stream_stride, uint32_t z_tokens, uint32_t z_gpu_cols,
    uint32_t z_npu_valid_tokens) {
    __shared__ float wsum[4];
    const uint32_t tile_rows_c = z_tokens < 512u ? z_tokens : 512u;
    const int col = threadIdx.x;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const size_t at = (size_t) row * S + col;
        const float oc = y[at];
        float sp = __fmaf_rn(oc, oc, __shfl_xor_sync(0xffffffffu, __fmul_rn(oc, oc), 16));
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sp = __fadd_rn(sp, __shfl_xor_sync(0xffffffffu, sp, o));
        __syncthreads();
        if ((col & 31) == 0) wsum[col >> 5] = sp;
        __syncthreads();
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const int64_t t = row / HV;
        const uint32_t gcol = static_cast<uint32_t>((row % HV) * S + col);
        float zv;
        if (z_streams != nullptr && gcol >= z_gpu_cols && static_cast<uint32_t>(t) < z_npu_valid_tokens) {
            const uint32_t ncol = gcol - z_gpu_cols;
            const uint32_t g = static_cast<uint32_t>(t) / z_tokens;
            const uint32_t tl = static_cast<uint32_t>(t) % z_tokens;
            zv = npu_stream_z_val(z_streams[g * z_stream_stride + ncol / 1024], tl, ncol % 1024, tile_rows_c);
        } else {
            zv = z[at];
        }
        const float bp = oc * rsqrtf(ss / (float) S + eps) * gamma[col], sg = sigm(zv);
        const size_t o16 = (size_t) t * ld16 + gcol;
        if constexpr (WY) {
            const float v = bp * sg;
            y[at] = v;
            y16[o16] = hf(v);
        } else {
            unsigned r;
            asm("v_fma_mixlo_f16 %0, %1, %2, 0" : "=v"(r) : "v"(sg), "v"(bp));
            y16[o16] = (uint16_t) r;
        }
    }
}
#endif

// RDNA 3.5 (gfx11) FP16-WMMA chunked WY-transform GDN recurrence (variant 10 / TALUS_GDN_WMMA_CHUNK).
// Keeps the 128x128 recurrent state S in FP32 registers across chunks while running all five per-chunk
// GEMMs (K S0, Q S0, T Y, P D, K^T D_dec) and prep Gram products (K K^T, Q K^T) on FP16 WMMA tensor
// cores with GCH = 32.  20.25 KB LDS fits 3 blocks/CU (120 slots on gfx1151's 40 CUs), so both
// q4_lite (HV=32 -> 64 blocks) and flash_next (HV=48 -> 96 blocks) execute in a single wave.
using gdn_h16 = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using gdn_f8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ gdn_f8 gdn_wmma_f16(gdn_h16 a, gdn_h16 b, gdn_f8 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    return c;
#endif
}

__device__ __forceinline__ gdn_h16 gdn_cat16(uint4 lo, uint4 hi) {
    struct { uint4 a, b; } w{lo, hi};
    return __builtin_bit_cast(gdn_h16, w);
}

__device__ __forceinline__ uint4 gdn_f4_to_h8(float4 a, float4 b) {
    _Float16 h[8] = {
        (_Float16) a.x, (_Float16) a.y, (_Float16) a.z, (_Float16) a.w,
        (_Float16) b.x, (_Float16) b.y, (_Float16) b.z, (_Float16) b.w,
    };
    return __builtin_bit_cast(uint4, h);
}

template <int MASK>
__device__ __forceinline__ gdn_h16 gdn_ld16_swz(const _Float16* row_ptr, int row, int ks) {
    const int c8 = ks >> 3;
    const int m = row & MASK;
    const uint4 lo = *reinterpret_cast<const uint4*>(row_ptr + ((c8 ^ m) << 3));
    const uint4 hi = *reinterpret_cast<const uint4*>(row_ptr + (((c8 + 1) ^ m) << 3));
    return gdn_cat16(lo, hi);
}

template <int MASK>
__device__ __forceinline__ int gdn_swz_idx(int row, int col) {
    return (((col >> 3) ^ (row & MASK)) << 3) | (col & 7);
}

constexpr int kGdnWmmaCh = 32;
constexpr int64_t kGdnWmmaMin = 128;
constexpr int kGdnWmmaVpk = HV / HK;

// Fast 16 KB LDS, 4-wave (128-thread) prep kernel for variant 10.
// Grid: dim3(HK, nch) so all HK key heads of the same 32-token chunk execute concurrently and share
// contiguous rows of h in L2.  Writes T and P as coalesced uint4 (16-byte) stores.
struct GdnWmmaPrepSmem {
    _Float16 sk[32][128];                      // 8,192 B: K[32][128] (swz mask 7)
    union {
        struct {
            _Float16 sq[32][64];               // 4,096 B: Q half [32][64] (swz mask 7)
            float skk[32][32];                 // 4,096 B: K K^T
        } p1;
        struct {
            float a[kGdnWmmaVpk][32][32];      // VPK=2: 8,192 B (for VPK=3 handled via serial pass)
        } inv;
    } u;
};
// Note: when VPK == 2 (q4_lite), sizeof(GdnWmmaPrepSmem) == 16,384 B (4 blocks/CU!).
// When VPK == 3 (flash_next), sizeof == 20,480 B (3 blocks/CU!).

__global__ void __launch_bounds__(128, 6) gdn_chunk_prep_fast_kernel(const float* __restrict__ h,
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ beta,
                                                                     _Float16* __restrict__ tm,
                                                                     _Float16* __restrict__ pm,
                                                                     float* __restrict__ gm,
                                                                     int64_t t0, int64_t T) {
    __shared__ __align__(16) GdnWmmaPrepSmem sm;
    const int qh = blockIdx.x, ch = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int l16 = lane & 15, hi = lane >> 4;
    const int owm = wave >> 1, own = wave & 1;
    const int a_row = owm * 16 + l16, b_col = own * 16 + l16;
    const int64_t tb = t0 + (int64_t) ch * kGdnWmmaCh;
    const int n = (int) min((int64_t) kGdnWmmaCh, T - tb);

    // Stage full K (32x128) and Q half 0 (32x64).
    {
        const int t = tid >> 2, g4 = tid & 3;
        const float* hk = h + (tb + t) * C + HK * S + qh * S;
        const float* hq = h + (tb + t) * C + qh * S;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int c8 = g4 * 4 + m;
            uint4 kv = make_uint4(0, 0, 0, 0);
            if (t < n) {
                kv = gdn_f4_to_h8(*reinterpret_cast<const float4*>(hk + c8 * 8),
                                  *reinterpret_cast<const float4*>(hk + c8 * 8 + 4));
            }
            *reinterpret_cast<uint4*>(&sm.sk[t][(c8 ^ (t & 7)) << 3]) = kv;
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int c8 = g4 * 2 + m;
            uint4 qv = make_uint4(0, 0, 0, 0);
            if (t < n) {
                qv = gdn_f4_to_h8(*reinterpret_cast<const float4*>(hq + c8 * 8),
                                  *reinterpret_cast<const float4*>(hq + c8 * 8 + 4));
            }
            *reinterpret_cast<uint4*>(&sm.u.p1.sq[t][(c8 ^ (t & 7)) << 3]) = qv;
        }
    }
    __syncthreads();

    // Compute KK and QK half 0 (4 waves = all 4 16x16 tiles).
    gdn_f8 kk_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    gdn_f8 qk_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int ks = 0; ks < 64; ks += 16) {
        const gdn_h16 bk = gdn_ld16_swz<7>(sm.sk[b_col], b_col, ks);
        kk_acc = gdn_wmma_f16(gdn_ld16_swz<7>(sm.sk[a_row], a_row, ks), bk, kk_acc);
        qk_acc = gdn_wmma_f16(gdn_ld16_swz<7>(sm.u.p1.sq[a_row], a_row, ks), bk, qk_acc);
    }
    __syncthreads();

    // Stage Q half 1 (64..127).
    {
        const int t = tid >> 2, g4 = tid & 3;
        const float* hq = h + (tb + t) * C + qh * S + 64;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int c8 = g4 * 2 + m;
            uint4 qv = make_uint4(0, 0, 0, 0);
            if (t < n) {
                qv = gdn_f4_to_h8(*reinterpret_cast<const float4*>(hq + c8 * 8),
                                  *reinterpret_cast<const float4*>(hq + c8 * 8 + 4));
            }
            *reinterpret_cast<uint4*>(&sm.u.p1.sq[t][(c8 ^ (t & 7)) << 3]) = qv;
        }
    }
    __syncthreads();

    // Finish KK and QK half 1 (64..127).
#pragma unroll 1
    for (int ks = 0; ks < 64; ks += 16) {
        const gdn_h16 bk = gdn_ld16_swz<7>(sm.sk[b_col], b_col, 64 + ks);
        kk_acc = gdn_wmma_f16(gdn_ld16_swz<7>(sm.sk[a_row], a_row, 64 + ks), bk, kk_acc);
        qk_acc = gdn_wmma_f16(gdn_ld16_swz<7>(sm.u.p1.sq[a_row], a_row, ks), bk, qk_acc);
    }
    __syncthreads();

    // Stage KK into skk (overwriting nothing yet) and write P directly from qk_acc into sk (as staging)
    // -> coalesced uint4 writes to pm for every value head!
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = owm * 16 + 2 * i + hi;
        sm.u.p1.skk[t][b_col] = kk_acc[i];
    }
    __syncthreads();

    // Write P for all VPK value heads using ALL 4 waves (coalesced uint4 stores via sm.sk staging!).
    // Note: sm.sk is 8,192 B = 4 x 32x32 FP16 matrices; we use sm.sk[0..31][0..31] (2 KB) per v_idx!
    _Float16 (*p_stg)[32] = reinterpret_cast<_Float16 (*)[32]>(&sm.sk[0][0]);
    for (int v_idx = 0; v_idx < kGdnWmmaVpk; ++v_idx) {
        const int vh = qh + v_idx * HK;
        float gam = (lane < n) ? gate[(tb + lane) * HV + vh] : 0.0f;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const float u = __shfl_up(gam, o, 32);
            if (lane >= o) gam += u;
        }
        if (wave == 0) gm[((int64_t) ch * HV + vh) * 32 + lane] = gam;
        const float gam_col = __shfl(gam, b_col, 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            const float gt = __shfl(gam, t, 32);
            p_stg[t][b_col] = (_Float16) ((b_col <= t) ? (__expf(gt - gam_col) * qk_acc[i]) : 0.0f);
        }
        __syncthreads();
        // Coalesced uint4 stores: 128 threads x 8 halfs = 1024 halfs = 32x32!
        const int r = tid >> 2, c8 = (tid & 3) * 8;
        _Float16* P_ = pm + ((int64_t) ch * HV + vh) * (32 * 32);
        *reinterpret_cast<uint4*>(P_ + r * 32 + c8) = *reinterpret_cast<const uint4*>(&p_stg[r][c8]);
        __syncthreads();
    }

    // Copy skk into per-head scratch? No: we already have 2 waves (0..VPK-1) — copy skk into sm.sk
    // (as float skk_copy[32][32] = 4 KB) so u.inv.a[VPK] can run in parallel across waves 0..VPK-1!
    float (*skk_c)[32] = reinterpret_cast<float (*)[32]>(&sm.sk[0][0]);
    {
        const int r = tid >> 2, c8 = (tid & 3) * 8;
        *reinterpret_cast<float4*>(&skk_c[r][c8]) = *reinterpret_cast<const float4*>(&sm.u.p1.skk[r][c8]);
        *reinterpret_cast<float4*>(&skk_c[r][c8 + 4]) = *reinterpret_cast<const float4*>(&sm.u.p1.skk[r][c8 + 4]);
    }
    __syncthreads();

    // Waves 0..VPK-1 invert (I + A) in parallel using sm.u.inv.a[wave], then write T via coalesced uint4!
    if (wave < kGdnWmmaVpk) {
        const int vh = qh + wave * HK;
        float gam = gm[((int64_t) ch * HV + vh) * 32 + lane];
        const float b = (lane < n) ? beta[(tb + lane) * HV + vh] : 0.0f;
        float (*a)[32] = sm.u.inv.a[wave];
        const int base = hi * 16;
        for (int t = 0; t < 16; ++t) {
            const float gt = __shfl(gam, base + t, 32);
            const float bt = __shfl(b, base + t, 32);
            a[base + t][base + l16] = (l16 < t) ? (bt * __expf(gt - gam) * skk_c[base + t][base + l16])
                                                : ((l16 == t) ? 1.0f : 0.0f);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        for (int t = 1; t < 16; ++t) {
            float v = 0.0f;
            for (int k = 0; k < t; ++k) v = fmaf(-a[base + t][base + k], a[base + k][base + l16], v);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
            if (l16 < t) a[base + t][base + l16] = v;
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        }
        {
            gdn_h16 frag_l10, frag_l00_inv_T;
            const float gt16 = __shfl(gam, 16 + l16, 32);
            const float bt16 = __shfl(b, 16 + l16, 32);
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                frag_l10[k] = (_Float16) (bt16 * __expf(gt16 - __shfl(gam, k, 32)) * skk_c[16 + l16][k]);
                frag_l00_inv_T[k] = (_Float16) a[k][l16];
            }
            gdn_f8 m_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            m_acc = gdn_wmma_f16(frag_l10, frag_l00_inv_T, m_acc);
#pragma unroll
            for (int r = 0; r < 8; ++r) a[2 * r + hi][16 + l16] = m_acc[r];
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        {
            gdn_h16 frag_l11_inv, frag_m_T;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                frag_l11_inv[k] = (_Float16) a[16 + l16][16 + k];
                frag_m_T[k] = (_Float16) a[k][16 + l16];
            }
            gdn_f8 t10_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            t10_acc = gdn_wmma_f16(frag_l11_inv, frag_m_T, t10_acc);
#pragma unroll
            for (int r = 0; r < 8; ++r) a[16 + 2 * r + hi][l16] = -t10_acc[r];
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    }
    __syncthreads();

    // All 4 waves convert sm.u.inv.a[v_idx] -> coalesced uint4 global writes to tm!
    for (int v_idx = 0; v_idx < kGdnWmmaVpk; ++v_idx) {
        const int vh = qh + v_idx * HK;
        const int r = tid >> 2, c8 = (tid & 3) * 8;
        const float* src = &sm.u.inv.a[v_idx][r][c8];
        uint4 tv;
        if (r < 16 && c8 >= 16) {
            tv = make_uint4(0, 0, 0, 0);
        } else {
            tv = gdn_f4_to_h8(*reinterpret_cast<const float4*>(src),
                              *reinterpret_cast<const float4*>(src + 4));
        }
        _Float16* T_ = tm + ((int64_t) ch * HV + vh) * (32 * 32);
        *reinterpret_cast<uint4*>(T_ + r * 32 + c8) = tv;
    }
}

struct GdnWmmaScanSmem {
    _Float16 sk[32][128];                  // 8,192 B: K[t][r] (swz mask 7)
    union {
        struct {
            _Float16 sq[32][64];           // 4,096 B: Q half [t][r_h] (swz mask 7)
            _Float16 ssT[64][64];          // 8,192 B: S_0^T half [c][r_h] (swz mask 7)
        } p1;
        struct {
            _Float16 sMT[64][32];          // 4,096 B: Y^T (Step 3), D_dec^T (Step 5) (swz mask 3)
            union {
                struct {
                    _Float16 sDT[64][32];  // 4,096 B: D^T (Step 4) (swz mask 3)
                    _Float16 sT[32][32];   // 2,048 B: T (Step 3) (swz mask 3)
                    _Float16 sP[32][32];   // 2,048 B: P (Step 4) (swz mask 3)
                } tp;
                _Float16 sKT[128][32];     // 8,192 B: K^T (Step 5) (swz mask 3)
            } sub;
        } p2;
    } u;
    float sgam[32];                        // 128 B
    float sbet[32];                        // 128 B
};
static_assert(sizeof(GdnWmmaScanSmem) == 20736, "GdnWmmaScanSmem must stay <= 21.3 KB for 3 blocks/CU");

constexpr int kGdnWmmaSb = 4096;

__global__ void __launch_bounds__(256, 4) gdn_chunk_scan_wmma_kernel(float* __restrict__ state,
                                                                     const float* __restrict__ h,
                                                                     const float* __restrict__ beta,
                                                                     const _Float16* __restrict__ tm,
                                                                     const _Float16* __restrict__ pm,
                                                                     const float* __restrict__ gm,
                                                                     float* __restrict__ oc_out,
                                                                     int64_t t0, int nch, int64_t T) {
    __shared__ __align__(16) GdnWmmaScanSmem sm;

    const int qh = blockIdx.y;
    const int v_idx = blockIdx.x >> 1;
    const int cb = blockIdx.x & 1;
    const int vh = qh + v_idx * HK;
    const int c0 = cb * 64;

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int l16 = lane & 15, hi = lane >> 4;
    const int wm = wave >> 1, wn = wave & 1;
    const int owm = wave >> 2, own = wave & 3;
    const int a_row = owm * 16 + l16;
    const int b_col = own * 16 + l16;
    const size_t rs = (size_t) HV * S;
    const float out_scale = rsqrtf((float) S);

    gdn_f8 s[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = c0 + wn * 32 + ni * 16 + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = wm * 32 + mi * 16 + 2 * i + hi;
                s[mi][ni][i] = state[(size_t) row * rs + (size_t) vh * S + col];
            }
        }
    }

    for (int ch = 0; ch < nch; ++ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * kGdnWmmaCh;
        const int n = (int) min((int64_t) kGdnWmmaCh, T - c_t0);

        {
            const int t = tid >> 3, c8_0 = tid & 7, c8_1 = c8_0 + 8;
            const float* hk = h + (c_t0 + t) * C + HK * S + qh * S;
            const float* hq = h + (c_t0 + t) * C + qh * S;
            uint4 k0 = make_uint4(0, 0, 0, 0), k1 = make_uint4(0, 0, 0, 0), q0 = make_uint4(0, 0, 0, 0);
            if (t < n) {
                k0 = gdn_f4_to_h8(*reinterpret_cast<const float4*>(hk + c8_0 * 8),
                                  *reinterpret_cast<const float4*>(hk + c8_0 * 8 + 4));
                k1 = gdn_f4_to_h8(*reinterpret_cast<const float4*>(hk + c8_1 * 8),
                                  *reinterpret_cast<const float4*>(hk + c8_1 * 8 + 4));
                q0 = gdn_f4_to_h8(*reinterpret_cast<const float4*>(hq + c8_0 * 8),
                                  *reinterpret_cast<const float4*>(hq + c8_0 * 8 + 4));
            }
            *reinterpret_cast<uint4*>(&sm.sk[t][(c8_0 ^ (t & 7)) << 3]) = k0;
            *reinterpret_cast<uint4*>(&sm.sk[t][(c8_1 ^ (t & 7)) << 3]) = k1;
            *reinterpret_cast<uint4*>(&sm.u.p1.sq[t][(c8_0 ^ (t & 7)) << 3]) = q0;
        }
        if (tid < 32) {
            sm.sgam[tid] = gm[((int64_t) ch * HV + vh) * 32 + tid];
            sm.sbet[tid] = (tid < n) ? beta[(c_t0 + tid) * HV + vh] : 0.0f;
        }
        if (wm < 2) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int col = wn * 32 + ni * 16 + l16;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = wm * 32 + mi * 16 + 2 * i + hi;
                        sm.u.p1.ssT[col][gdn_swz_idx<7>(col, r)] = (_Float16) s[mi][ni][i];
                    }
                }
            }
        }
        __syncthreads();

        gdn_f8 x_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        gdn_f8 qs_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int ks = 0; ks < 64; ks += 16) {
            const gdn_h16 bs = gdn_ld16_swz<7>(sm.u.p1.ssT[b_col], b_col, ks);
            x_acc = gdn_wmma_f16(gdn_ld16_swz<7>(sm.sk[a_row], a_row, ks), bs, x_acc);
            qs_acc = gdn_wmma_f16(gdn_ld16_swz<7>(sm.u.p1.sq[a_row], a_row, ks), bs, qs_acc);
        }
        __syncthreads();

        {
            const int t = tid >> 3, c8 = tid & 7;
            const float* hq = h + (c_t0 + t) * C + qh * S + 64;
            uint4 q1 = make_uint4(0, 0, 0, 0);
            if (t < n) {
                q1 = gdn_f4_to_h8(*reinterpret_cast<const float4*>(hq + c8 * 8),
                                  *reinterpret_cast<const float4*>(hq + c8 * 8 + 4));
            }
            *reinterpret_cast<uint4*>(&sm.u.p1.sq[t][(c8 ^ (t & 7)) << 3]) = q1;
        }
        if (wm >= 2) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int col = wn * 32 + ni * 16 + l16;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = (wm - 2) * 32 + mi * 16 + 2 * i + hi;
                        sm.u.p1.ssT[col][gdn_swz_idx<7>(col, r)] = (_Float16) s[mi][ni][i];
                    }
                }
            }
        }
        float v_reg[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            v_reg[i] = (t < n) ? h[(c_t0 + t) * C + 2 * HK * S + vh * S + c0 + b_col] : 0.0f;
        }
        __syncthreads();

#pragma unroll 1
        for (int ks = 0; ks < 64; ks += 16) {
            const gdn_h16 bs = gdn_ld16_swz<7>(sm.u.p1.ssT[b_col], b_col, ks);
            x_acc = gdn_wmma_f16(gdn_ld16_swz<7>(sm.sk[a_row], a_row, 64 + ks), bs, x_acc);
            qs_acc = gdn_wmma_f16(gdn_ld16_swz<7>(sm.u.p1.sq[a_row], a_row, ks), bs, qs_acc);
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            v_reg[i] = sm.sbet[t] * (v_reg[i] - __expf(sm.sgam[t]) * x_acc[i]);
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            sm.u.p2.sMT[b_col][gdn_swz_idx<3>(b_col, t)] = (_Float16) v_reg[i];
        }
        {
            const int row = tid >> 3, q4 = tid & 7;
            const int c8 = q4 >> 1, sub = (q4 & 1) << 2;
            const int dst_col = ((c8 ^ (row & 3)) << 3) + sub;
            const _Float16* T_ = tm + ((int64_t) ch * HV + vh) * (32 * 32);
            const _Float16* P_ = pm + ((int64_t) ch * HV + vh) * (32 * 32);
            *reinterpret_cast<uint2*>(&sm.u.p2.sub.tp.sT[row][dst_col]) =
                *reinterpret_cast<const uint2*>(T_ + row * 32 + q4 * 4);
            *reinterpret_cast<uint2*>(&sm.u.p2.sub.tp.sP[row][dst_col]) =
                *reinterpret_cast<const uint2*>(P_ + row * 32 + q4 * 4);
        }
        __syncthreads();

        x_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int ks = 0; ks < 32; ks += 16) {
            x_acc = gdn_wmma_f16(gdn_ld16_swz<3>(sm.u.p2.sub.tp.sT[a_row], a_row, ks),
                                 gdn_ld16_swz<3>(sm.u.p2.sMT[b_col], b_col, ks), x_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            sm.u.p2.sub.tp.sDT[b_col][gdn_swz_idx<3>(b_col, t)] = (_Float16) x_acc[i];
        }
        __syncthreads();

        const float glast = sm.sgam[31];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            qs_acc[i] = __expf(sm.sgam[t]) * qs_acc[i];
        }
#pragma unroll 1
        for (int ks = 0; ks < 32; ks += 16) {
            qs_acc = gdn_wmma_f16(gdn_ld16_swz<3>(sm.u.p2.sub.tp.sP[a_row], a_row, ks),
                                  gdn_ld16_swz<3>(sm.u.p2.sub.tp.sDT[b_col], b_col, ks), qs_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            if (t < n) oc_out[(c_t0 + t) * HV * S + vh * S + c0 + b_col] = qs_acc[i] * out_scale;
            sm.u.p2.sMT[b_col][gdn_swz_idx<3>(b_col, t)] = (_Float16) (__expf(glast - sm.sgam[t]) * x_acc[i]);
        }
        __syncthreads();

        {
            const int t = lane;
            const int r0 = wave * 16;
            const gdn_h16 kv = gdn_ld16_swz<7>(sm.sk[t], t, r0);
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int r = r0 + k;
                sm.u.p2.sub.sKT[r][gdn_swz_idx<3>(r, t)] = kv[k];
            }
        }
        __syncthreads();

        const float gL = __expf(glast);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
                for (int i = 0; i < 8; ++i) s[mi][ni][i] *= gL;
            }
        }
#pragma unroll 1
        for (int ks = 0; ks < 32; ks += 16) {
            const gdn_h16 ak0 = gdn_ld16_swz<3>(sm.u.p2.sub.sKT[wm * 32 + l16], wm * 32 + l16, ks);
            const gdn_h16 ak1 = gdn_ld16_swz<3>(sm.u.p2.sub.sKT[wm * 32 + 16 + l16], wm * 32 + 16 + l16, ks);
            const gdn_h16 bd0 = gdn_ld16_swz<3>(sm.u.p2.sMT[wn * 32 + l16], wn * 32 + l16, ks);
            const gdn_h16 bd1 = gdn_ld16_swz<3>(sm.u.p2.sMT[wn * 32 + 16 + l16], wn * 32 + 16 + l16, ks);
            s[0][0] = gdn_wmma_f16(ak0, bd0, s[0][0]);
            s[0][1] = gdn_wmma_f16(ak0, bd1, s[0][1]);
            s[1][0] = gdn_wmma_f16(ak1, bd0, s[1][0]);
            s[1][1] = gdn_wmma_f16(ak1, bd1, s[1][1]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = c0 + wn * 32 + ni * 16 + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = wm * 32 + mi * 16 + 2 * i + hi;
                state[(size_t) row * rs + (size_t) vh * S + col] = s[mi][ni][i];
            }
        }
    }
}

struct GdnWmmaScratch {
    _Float16* tm = nullptr;
    _Float16* pm = nullptr;
    float* gm = nullptr;
};

GdnWmmaScratch gdn_wmma_scratch() {
    static GdnWmmaScratch bufs[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return {};
    }
    if (bufs[dev].tm == nullptr) {
        const size_t nch = (size_t) (kGdnWmmaSb / kGdnWmmaCh);
        const size_t tp_bytes = nch * HV * kGdnWmmaCh * kGdnWmmaCh * sizeof(_Float16);
        const size_t gm_bytes = nch * HV * kGdnWmmaCh * sizeof(float);
        void* p = nullptr;
        if (cudaMalloc(&p, 2 * tp_bytes + gm_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return {};
        }
        auto* base = static_cast<uint8_t*>(p);
        bufs[dev].tm = reinterpret_cast<_Float16*>(base);
        bufs[dev].pm = reinterpret_cast<_Float16*>(base + tp_bytes);
        bufs[dev].gm = reinterpret_cast<float*>(base + 2 * tp_bytes);
    }
    return bufs[dev];
}

bool gdn_wmma_gfx11_ok() {
    static const bool ok = [] {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName);
    }();
    return ok;
}

cudaError_t gdn_rec_wmma_chunked(float* state, const float* h, const float* gate, const float* beta,
                                 float* y, int64_t T, cudaStream_t s) {
    if (T <= 0) return cudaSuccess;
    if (!gdn_wmma_gfx11_ok()) return hipErrorNotSupported;
    const auto sc = gdn_wmma_scratch();
    if (sc.tm == nullptr) return cudaErrorMemoryAllocation;
    for (int64_t t0 = 0; t0 < T; t0 += kGdnWmmaSb) {
        const int nch = (int) ((std::min<int64_t>(kGdnWmmaSb, T - t0) + kGdnWmmaCh - 1) / kGdnWmmaCh);
        gdn_chunk_prep_fast_kernel<<<dim3(HK, (unsigned) nch), 128, 0, s>>>(
            h, gate, beta, sc.tm, sc.pm, sc.gm, t0, T);
        gdn_chunk_scan_wmma_kernel<<<dim3((unsigned) (kGdnWmmaVpk * (S / 64)), HK), 256, 0, s>>>(
            state, h, beta, sc.tm, sc.pm, sc.gm, y, t0, nch, T);
    }
    return cudaSuccess;
}

// 49.5 KB LDS, 16-wave (512-thread), 1-block-per-head fused scan + RMSNorm/SiLU kernel (variant 11).
// Eliminates the entire oc_out FP32 global write + read round-trip (537 MB at 16K) and skips
// gdn_out_norm_loop_kernel completely.  Ideal for HV <= 40 (q4_lite HV=32 -> 32 blocks on 40 CUs,
// 1 block/CU, 16 waves/CU, <=192 VGPRs, zero spill).
struct GdnWmmaScan128Smem {
    _Float16 sk[32][128];                  // 8,192 B: K[t][r] (swz mask 7)
    union {
        struct {
            _Float16 sq[32][128];          // 8,192 B: Q[t][r] (swz mask 7)
            _Float16 ssT[128][128];        // 32,768 B: S_0^T[c][r] (swz mask 7)
        } p1;                              // 40,960 B
        struct {
            _Float16 sMT[128][32];         // 8,192 B: Y^T (Step 3), D_dec^T (Step 5) (swz mask 3)
            union {
                struct {
                    _Float16 sDT[128][32]; // 8,192 B: D^T (Step 4) (swz mask 3)
                    _Float16 sT[32][32];   // 2,048 B: T (Step 3) (swz mask 3)
                    _Float16 sP[32][32];   // 2,048 B: P (Step 4) (swz mask 3)
                } tp;                      // 12,288 B
                struct {
                    _Float16 sKT[128][32]; // 8,192 B: K^T (Step 5) (swz mask 3)
                    float sO[32][128];     // 16,384 B: pre-norm O[t][c] for fused RMSNorm
                } fin;                     // 24,576 B
            } sub;
        } p2;                              // 32,768 B <= 40,960 B
    } u;
    float sgam[32];                        // 128 B
    float sbet[32];                        // 128 B
    float sgamma[128];                     // 512 B
    float wsum[32][4];                     // 512 B (all 32 rows x 4 waves/row -> 1 barrier for norm!)
};
static_assert(sizeof(GdnWmmaScan128Smem) <= 65536, "GdnWmmaScan128Smem must fit in 64 KB LDS");

// Grid: dim3(kGdnWmmaVpk, HK), 512 threads (16 waves).
// amdgpu_waves_per_eu(8, 8) enforces <=192 VGPRs so a 16-wave workgroup fits on 1 CU (2 SIMDs x 8 waves)
// and all 32 blocks of q4_lite run in a single wave instead of spilling to 2 waves (>192 VGPRs).
__global__ __attribute__((amdgpu_waves_per_eu(8, 8))) __launch_bounds__(512, 2)
void gdn_chunk_scan128_norm_wmma_kernel(float* __restrict__ state,
                                                                             const float* __restrict__ h,
                                                                             const float* __restrict__ beta,
                                                                             const _Float16* __restrict__ tm,
                                                                             const _Float16* __restrict__ pm,
                                                                             const float* __restrict__ gm,
                                                                             const float* __restrict__ z,
                                                                             const float* __restrict__ gamma,
                                                                             float eps,
                                                                             uint16_t* __restrict__ y16,
                                                                             int64_t t0, int nch, int64_t T,
                                                                             int64_t ld16) {
    __shared__ __align__(16) GdnWmmaScan128Smem sm;

    const int qh = blockIdx.y;
    const int v_idx = blockIdx.x;
    const int vh = qh + v_idx * HK;

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int l16 = lane & 15, hi = lane >> 4;
    // State 128x128 across 16 waves: 4x4 grid of 32x32 tiles -> 2x2 WMMA tiles = 32 VGPRs/lane.
    const int wm = wave >> 2, wn = wave & 3;
    // Chunk product 32x128 across 16 waves: 2x8 grid of 16x16 tiles -> 1 WMMA tile/wave.
    const int owm = wave >> 3, own = wave & 7;
    const int a_row = owm * 16 + l16;
    const int b_col = own * 16 + l16;
    const size_t rs = (size_t) HV * S;
    const float out_scale = rsqrtf((float) S);

    if (tid < S) sm.sgamma[tid] = gamma[tid];

    gdn_f8 s[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = wn * 32 + ni * 16 + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = wm * 32 + mi * 16 + 2 * i + hi;
                s[mi][ni][i] = state[(size_t) row * rs + (size_t) vh * S + col];
            }
        }
    }

    auto fetch_kq = [&](int64_t c_t0, int n, uint4& kv, uint4& qv) {
        const int t = tid >> 4, c8 = tid & 15;
        kv = make_uint4(0, 0, 0, 0);
        qv = make_uint4(0, 0, 0, 0);
        if (t < n) {
            const float* hk = h + (c_t0 + t) * C + HK * S + qh * S + c8 * 8;
            const float* hq = h + (c_t0 + t) * C + qh * S + c8 * 8;
            kv = gdn_f4_to_h8(*reinterpret_cast<const float4*>(hk),
                              *reinterpret_cast<const float4*>(hk + 4));
            qv = gdn_f4_to_h8(*reinterpret_cast<const float4*>(hq),
                              *reinterpret_cast<const float4*>(hq + 4));
        }
    };

    uint4 cur_k, cur_q;
    fetch_kq(t0, (int) min((int64_t) kGdnWmmaCh, T - t0), cur_k, cur_q);

    for (int ch = 0; ch < nch; ++ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * kGdnWmmaCh;
        const int n = (int) min((int64_t) kGdnWmmaCh, T - c_t0);

        // Stage FULL K (32x128), FULL Q (32x128), FULL S_0^T (128x128), gamma, beta in ONE shot!
        {
            const int t = tid >> 4, c8 = tid & 15;
            const int dst = (c8 ^ (t & 7)) << 3;
            *reinterpret_cast<uint4*>(&sm.sk[t][dst]) = cur_k;
            *reinterpret_cast<uint4*>(&sm.u.p1.sq[t][dst]) = cur_q;
        }
        if (tid < 32) {
            sm.sgam[tid] = gm[((int64_t) ch * HV + vh) * 32 + tid];
            sm.sbet[tid] = (tid < n) ? beta[(c_t0 + tid) * HV + vh] : 0.0f;
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = wn * 32 + ni * 16 + l16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = wm * 32 + mi * 16 + 2 * i + hi;
                    sm.u.p1.ssT[col][gdn_swz_idx<7>(col, r)] = (_Float16) s[mi][ni][i];
                }
            }
        }
        // Prefetch V into registers before Barrier 1 (keeps live VGPRs <= 192 for full 16 waves/CU).
        float v_reg[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            v_reg[i] = (t < n) ? h[(c_t0 + t) * C + 2 * HK * S + vh * S + b_col] : 0.0f;
        }
        __syncthreads();

        // Step 1 (full K=128 in one pass): X = K S0, QS = Q S0.
        gdn_f8 x_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        gdn_f8 qs_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int ks = 0; ks < 128; ks += 16) {
            const gdn_h16 bs = gdn_ld16_swz<7>(sm.u.p1.ssT[b_col], b_col, ks);
            x_acc = gdn_wmma_f16(gdn_ld16_swz<7>(sm.sk[a_row], a_row, ks), bs, x_acc);
            qs_acc = gdn_wmma_f16(gdn_ld16_swz<7>(sm.u.p1.sq[a_row], a_row, ks), bs, qs_acc);
        }

        // Step 2: Y = beta * (V - exp(gamma) * X).
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            v_reg[i] = sm.sbet[t] * (v_reg[i] - __expf(sm.sgam[t]) * x_acc[i]);
        }
        __syncthreads();

        // Stage Y^T, T (threads 0..255), and P (threads 256..511) concurrently into u.p2.
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            sm.u.p2.sMT[b_col][gdn_swz_idx<3>(b_col, t)] = (_Float16) v_reg[i];
        }
        if (tid < 256) {
            const int row = tid >> 3, q4 = tid & 7;
            const int c8 = q4 >> 1, sub = (q4 & 1) << 2;
            const int dst_col = ((c8 ^ (row & 3)) << 3) + sub;
            const _Float16* T_ = tm + ((int64_t) ch * HV + vh) * (32 * 32);
            const _Float16* P_ = pm + ((int64_t) ch * HV + vh) * (32 * 32);
            *reinterpret_cast<uint2*>(&sm.u.p2.sub.tp.sT[row][dst_col]) =
                *reinterpret_cast<const uint2*>(T_ + row * 32 + q4 * 4);
            *reinterpret_cast<uint2*>(&sm.u.p2.sub.tp.sP[row][dst_col]) =
                *reinterpret_cast<const uint2*>(P_ + row * 32 + q4 * 4);
        }
        __syncthreads();

        // Step 3: D = T @ Y, stage D^T into sDT.
        x_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int ks = 0; ks < 32; ks += 16) {
            x_acc = gdn_wmma_f16(gdn_ld16_swz<3>(sm.u.p2.sub.tp.sT[a_row], a_row, ks),
                                 gdn_ld16_swz<3>(sm.u.p2.sMT[b_col], b_col, ks), x_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            sm.u.p2.sub.tp.sDT[b_col][gdn_swz_idx<3>(b_col, t)] = (_Float16) x_acc[i];
        }
        __syncthreads();

        // Step 4: O = (exp(gamma) * QS + P @ D) / sqrt(S); stage D_dec^T into sMT.
        const float glast = sm.sgam[31];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            qs_acc[i] = __expf(sm.sgam[t]) * qs_acc[i];
        }
#pragma unroll 1
        for (int ks = 0; ks < 32; ks += 16) {
            qs_acc = gdn_wmma_f16(gdn_ld16_swz<3>(sm.u.p2.sub.tp.sP[a_row], a_row, ks),
                                  gdn_ld16_swz<3>(sm.u.p2.sub.tp.sDT[b_col], b_col, ks), qs_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            sm.u.p2.sMT[b_col][gdn_swz_idx<3>(b_col, t)] = (_Float16) (__expf(glast - sm.sgam[t]) * x_acc[i]);
        }
        __syncthreads();

        // Now sDT/sT/sP are dead! Stage O into sO[32][128] and transpose K -> sKT[128][32].
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = owm * 16 + 2 * i + hi;
            sm.u.p2.sub.fin.sO[t][b_col] = qs_acc[i] * out_scale;
        }
        if (wave < 8) {
            const int t = lane;
            const int r0 = wave * 16;
            const gdn_h16 kv = gdn_ld16_swz<7>(sm.sk[t], t, r0);
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int r = r0 + k;
                sm.u.p2.sub.fin.sKT[r][gdn_swz_idx<3>(r, t)] = kv[k];
            }
        }
        __syncthreads();

        // Step 5a (Fused RMSNorm + SiLU(z) -> y16): prefetch z alongside partial sum-of-squares!
        {
            const int row_grp = tid >> 7;
            const int col = tid & 127;
            const int w4 = col >> 5;
            float oc_reg[8], z_reg[8];
#pragma unroll
            for (int r_it = 0; r_it < 8; ++r_it) {
                const int t = r_it * 4 + row_grp;
                const float oc = (t < n) ? sm.u.p2.sub.fin.sO[t][col] : 0.0f;
                oc_reg[r_it] = oc;
                z_reg[r_it] = (t < n) ? z[(size_t) (c_t0 + t) * HV * S + (size_t) vh * S + col] : 0.0f;
                float sp = oc * oc;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor(sp, o, 32);
                if (lane == 0) sm.wsum[t][w4] = sp;
            }
            __syncthreads();
            const float g_col = sm.sgamma[col];
#pragma unroll
            for (int r_it = 0; r_it < 8; ++r_it) {
                const int t = r_it * 4 + row_grp;
                if (t < n) {
                    const float ss = sm.wsum[t][0] + sm.wsum[t][1] + sm.wsum[t][2] + sm.wsum[t][3];
                    const float bp = oc_reg[r_it] * rsqrtf(ss / (float) S + eps) * g_col;
                    y16[(size_t) (c_t0 + t) * ld16 + (size_t) vh * S + col] = hf(bp * sigm(z_reg[r_it]));
                }
            }
        }

        // Prefetch next chunk's K and Q while Step 5b runs WMMAs!
        if (ch + 1 < nch) {
            const int64_t n_t0 = c_t0 + kGdnWmmaCh;
            fetch_kq(n_t0, (int) min((int64_t) kGdnWmmaCh, T - n_t0), cur_k, cur_q);
        }

        // Step 5b: S = exp(gamma_last) * S + K^T @ D_dec in FP32 registers.
        const float gL = __expf(glast);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
                for (int i = 0; i < 8; ++i) s[mi][ni][i] *= gL;
            }
        }
#pragma unroll 1
        for (int ks = 0; ks < 32; ks += 16) {
            const gdn_h16 ak0 = gdn_ld16_swz<3>(sm.u.p2.sub.fin.sKT[wm * 32 + l16], wm * 32 + l16, ks);
            const gdn_h16 ak1 = gdn_ld16_swz<3>(sm.u.p2.sub.fin.sKT[wm * 32 + 16 + l16], wm * 32 + 16 + l16, ks);
            const gdn_h16 bd0 = gdn_ld16_swz<3>(sm.u.p2.sMT[wn * 32 + l16], wn * 32 + l16, ks);
            const gdn_h16 bd1 = gdn_ld16_swz<3>(sm.u.p2.sMT[wn * 32 + 16 + l16], wn * 32 + 16 + l16, ks);
            s[0][0] = gdn_wmma_f16(ak0, bd0, s[0][0]);
            s[0][1] = gdn_wmma_f16(ak0, bd1, s[0][1]);
            s[1][0] = gdn_wmma_f16(ak1, bd0, s[1][0]);
            s[1][1] = gdn_wmma_f16(ak1, bd1, s[1][1]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = wn * 32 + ni * 16 + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = wm * 32 + mi * 16 + 2 * i + hi;
                state[(size_t) row * rs + (size_t) vh * S + col] = s[mi][ni][i];
            }
        }
    }
}

cudaError_t gdn_rec_wmma128_norm_chunked(float* state, const float* h, const float* gate, const float* beta,
                                         const float* z, const float* gamma, float eps, uint16_t* y16,
                                         int64_t T, cudaStream_t s, int64_t ld16) {
    if (T <= 0) return cudaSuccess;
    if (!gdn_wmma_gfx11_ok()) return hipErrorNotSupported;
    const auto sc = gdn_wmma_scratch();
    if (sc.tm == nullptr) return cudaErrorMemoryAllocation;
    for (int64_t t0 = 0; t0 < T; t0 += kGdnWmmaSb) {
        const int nch = (int) ((std::min<int64_t>(kGdnWmmaSb, T - t0) + kGdnWmmaCh - 1) / kGdnWmmaCh);
        gdn_chunk_prep_fast_kernel<<<dim3(HK, (unsigned) nch), 128, 0, s>>>(
            h, gate, beta, sc.tm, sc.pm, sc.gm, t0, T);
        gdn_chunk_scan128_norm_wmma_kernel<<<dim3((unsigned) kGdnWmmaVpk, HK), 512, 0, s>>>(
            state, h, beta, sc.tm, sc.pm, sc.gm, z, gamma, eps, y16, t0, nch, T, ld16);
    }
    return cudaSuccess;
}

template <bool WY>
__global__ void __launch_bounds__(S) gdn_out_norm_loop_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                              float eps, float* __restrict__ y, uint16_t* __restrict__ y16,
                                                              int64_t rows, int64_t ld16) {
    __shared__ float wsum[4];
    const int col = threadIdx.x;
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const size_t at = (size_t) row * S + col;
        const float oc = y[at];
        // (warp_sum as the compiler built it: the first xor step adds the partner's rounded square to an unrounded own
        // one, an fma; spelled out so neither instance's contraction can differ)
        float sp = __fmaf_rn(oc, oc, __shfl_xor_sync(0xffffffffu, __fmul_rn(oc, oc), 16));
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sp = __fadd_rn(sp, __shfl_xor_sync(0xffffffffu, sp, o));
        __syncthreads();                               // the previous row's sums are read
        if ((col & 31) == 0) wsum[col >> 5] = sp;
        __syncthreads();
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float bp = oc * rsqrtf(ss / (float) S + eps) * gamma[col], sg = sigm(z[at]);
        const size_t o16 = (size_t) (row / HV) * ld16 + (size_t) (row % HV) * S + col;
        if constexpr (WY) {
            const float v = bp * sg;
            y[at] = v;
            y16[o16] = hf(v);
        } else {
            // STRATA_GDN_NOY=1: nothing reads the FP32 result (403 MB per 16K chunk).  The FP16 value is what the
            // compiler makes of hf(v) next to the store: v_fma_mixlo_f16, the product rounded to FP16 once
            unsigned r;
            asm("v_fma_mixlo_f16 %0, %1, %2, 0" : "=v"(r) : "v"(sg), "v"(bp));
            y16[o16] = (uint16_t) r;
        }
    }
}
#endif   // __HIPCC__
__global__ void __launch_bounds__(S) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                         float eps, float* __restrict__ y, uint16_t* __restrict__ y16,
                                                         int64_t ld16) {
    __shared__ float wsum[4];
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const size_t at = (size_t) t * HV * S + (size_t) head * S + col;
    const float oc = y[at];
    float sp = warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float v = oc * rsqrtf(ss / (float) S + eps) * gamma[col] * sigm(z[t * HV * S + head * S + col]);
    y16[(size_t) t * ld16 + (size_t) head * S + col] = hf(v);   // (the FP32 normalized value is not stored: nothing reads it)
}

// ---------------------------------------------------------------- MoE
template <int REG>
__global__ void route_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ wout,
                             int64_t T) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * (REG * 32);
    float v[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) v[i] = lg[lane + i * 32];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) mx = fmaxf(mx, v[i]);
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    const float rcp = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] *= rcp; if (isnan(v[i])) v[i] = -FLT_MAX; }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K_USED; ++rank) {
        float best = v[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oi = __shfl_xor_sync(0xffffffffu, ex, m);
            if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
        }
        if ((ex & 31) == lane) { v[ex / 32] = -INFINITY; selected_sum += best; }
        if (lane == 0) ids[t * K_USED + rank] = ex;
        if (rank == lane) selected = best;
    }
    selected_sum = fmaxf(warp_sum(selected_sum), 6.103515625e-5f);
    if (lane < K_USED) wout[t * K_USED + lane] = selected / selected_sum;
}
// Strata blob: gate/up codes [2*FF][N/4 B], down codes [N][FF/4 B], gate/up scales [2*FF][N/64] f16, down scales [N][FF/64] f16
template <bool HALF>
__global__ void blob_dequant_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu16,
                                    uint16_t* __restrict__ d16) {
    constexpr int64_t GU_R = 2 * FF, GU_B = N / 4, GU_S = N / 64, D_B = FF / 4, D_S = FF / 64;
    constexpr size_t O_D_CODES = (size_t) GU_R * GU_B, O_GU_SC = O_D_CODES + (size_t) N * D_B,
                     O_D_SC = O_GU_SC + (size_t) GU_R * GU_S * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one thread per 4 weights (one code byte)
    const int64_t n_gu = GU_R * GU_B, n_d = (int64_t) N * D_B;
    if (i < n_gu) {
        const int64_t row = i / GU_B, byte = i % GU_B;
        const uint8_t c = blob[row * GU_B + byte];
        const uint8_t* sp = blob + O_GU_SC + (size_t) (row * GU_S + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = gu16 + row * N + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / D_B, byte = j % D_B;
        const uint8_t c = blob[O_D_CODES + row * D_B + byte];
        const uint8_t* sp = blob + O_D_SC + (size_t) (row * D_S + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = d16 + row * FF + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    }
}
__global__ void swiglu_il_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FF) return;
    const int64_t r = i / FF, k = i % FF;
    const float g = gu[r * (2 * FF) + 2 * k], u = gu[r * (2 * FF) + 2 * k + 1];
    h16[i] = hf_sat(g / (1.0f + __expf(-g)) * u);
}
__global__ void swiglu_pair_kernel(const float* __restrict__ g, const float* __restrict__ u, uint16_t* __restrict__ h16,
                                   int64_t n, int64_t ld16) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FF) return;
    const int64_t r = i / FF, k = i % FF;
    const float a = u ? g[i] : g[r * (2 * FF) + k];
    const float b = u ? u[i] : g[r * (2 * FF) + FF + k];
    const int64_t dst = ld16 == FF ? i : r * ld16 + k;
    h16[dst] = hf_sat(a / (1.0f + __expf(-a)) * b);
}
__global__ void gather_rows16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ src,
                                     uint16_t* __restrict__ dst, int64_t n, int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one uint4 (8 bf16)
    const int64_t per = width / 8;
    if (i >= n * per) return;
    const int64_t r = i / per, j = i % per;
    reinterpret_cast<uint4*>(dst)[r * per + j] = reinterpret_cast<const uint4*>(x)[(int64_t) src[r] * per + j];
}
__global__ void moe_combine_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                   const float* __restrict__ w, const float* __restrict__ shared,
                                   const float* __restrict__ sg, float* __restrict__ bo, int64_t T,
                                   const float* __restrict__ row_sd) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        const int64_t r = slot[t * K_USED + k];
        const float v = row_sd ? Dm[r * N + d] * row_sd[r] : Dm[r * N + d];   // the product scale_down_rows stored
        s = fmaf(w[t * K_USED + k], v, s);
    }
    bo[i] = s + shared[i] * sigm(sg[t]);
}

// W (X5): four columns per thread, one float4 load per slot; the per-element expression and the k order are unchanged
// (bitwise equal to moe_combine_kernel). Needs 16-byte aligned Dm / shared / bo (N * 4 bytes per row is a multiple of 16).
__global__ void moe_combine4_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                    const float* __restrict__ w, const float4* __restrict__ shared,
                                    const float* __restrict__ sg, float4* __restrict__ bo, int64_t T,
                                    const float* __restrict__ row_sd) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // float4 index
    if (i >= T * (N / 4)) return;
    const int64_t t = i / (N / 4), d = (i % (N / 4)) * 4;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v[K_USED];
    float ww[K_USED];
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        ww[k] = w[t * K_USED + k];
        const int64_t r = slot[t * K_USED + k];
        v[k] = *reinterpret_cast<const float4*>(Dm + r * N + d);
        if (row_sd) {   // NVFP4 in MMQ: the row's s_down, as moe_combine_kernel applies it
            const float sd = row_sd[r];
            v[k] = make_float4(v[k].x * sd, v[k].y * sd, v[k].z * sd, v[k].w * sd);
        }
    }
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        s.x = fmaf(ww[k], v[k].x, s.x); s.y = fmaf(ww[k], v[k].y, s.y);
        s.z = fmaf(ww[k], v[k].z, s.z); s.w = fmaf(ww[k], v[k].w, s.w);
    }
    const float g = sigm(sg[t]);
    const float4 sh = shared[i];
    bo[i] = make_float4(s.x + sh.x * g, s.y + sh.y * g, s.z + sh.z * g, s.w + sh.w * g);
}

// #12: moe_combine4_kernel + gr_write_norm_rs_kernel in one launch, a block per token: the MoE row is summed (combine4's
// per-float4 expression and k order) into LDS instead of bo, then each of the 4 streams is written and normed as
// gr_write_norm_rs_kernel does (the same thread-to-element mapping and block_sum): same bits, with no bo write + 4 reads.
__global__ void __launch_bounds__(256) moe_write_norm_rs_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                                                const float* __restrict__ w, const float4* __restrict__ shared,
                                                                const float* __restrict__ sg, float* __restrict__ R,
                                                                const float* __restrict__ inj, int64_t inj_ld,
                                                                const float* __restrict__ wn, float eps,
                                                                float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                                                uint16_t* __restrict__ xn16_lo, int64_t ldx) {
    __shared__ float sh[32];
    __shared__ __align__(16) float sbo[N];
    const int64_t t = blockIdx.x;
    float ww[K_USED];
    int64_t rr[K_USED];
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        ww[k] = w[t * K_USED + k];
        rr[k] = slot[t * K_USED + k];
    }
    const float g = sigm(sg[t]);
#pragma unroll 1
    for (int i = threadIdx.x; i < N / 4; i += 256) {
        const int d = i * 4;
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 v[K_USED];
#pragma unroll
        for (int k = 0; k < K_USED; ++k) v[k] = *reinterpret_cast<const float4*>(Dm + rr[k] * N + d);
#pragma unroll
        for (int k = 0; k < K_USED; ++k) {
            s.x = fmaf(ww[k], v[k].x, s.x); s.y = fmaf(ww[k], v[k].y, s.y);
            s.z = fmaf(ww[k], v[k].z, s.z); s.w = fmaf(ww[k], v[k].w, s.w);
        }
        const float4 shv = shared[t * (N / 4) + i];
        *reinterpret_cast<float4*>(&sbo[d]) = make_float4(s.x + shv.x * g, s.y + shv.y * g, s.z + shv.z * g, s.w + shv.w * g);
    }
    __syncthreads();
#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        const int64_t row = t * HC + c;
        float* r = R + row * N;
        const int64_t xo = t * ldx + (int64_t) c * N;
        const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
        float v[GRW_PER];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < GRW_PER; ++k) {
            const int d = k * 256 + (int) threadIdx.x;
            if constexpr (N % 256 != 0) { if (d >= N) break; }
            const float x = fmaf(sbo[d], sc, r[d]);
            r[d] = x;
            v[k] = x;
            ss += x * x;
        }
        const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
        if (threadIdx.x == 0) rs_out[row] = rs;
#pragma unroll
        for (int k = 0; k < GRW_PER; ++k) {
            const int d = k * 256 + (int) threadIdx.x;
            if constexpr (N % 256 != 0) { if (d >= N) break; }
            const float x = v[k] * rs * wn[c * N + d];
            const uint16_t h = act16(x);
            xn16[xo + d] = h;
            if (xn16_lo) xn16_lo[xo + d] = bf_lo(x, h);
        }
    }
}

// ---------------------------------------------------------------- QSA helpers
__global__ void rms_rows_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t cols, int64_t ld, float eps) {
    __shared__ float sh[32];
    float* r = x + (int64_t) blockIdx.x * ld;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss += r[c] * r[c];
    const float s = rsqrtf(block_sum(ss, sh) / (float) cols + eps);
    __syncthreads();
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) r[c] = s * r[c] * w[c];
}
// TAB (#280, STRATA_ROPE_TABLE=1): the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel is 0.1.31's code exactly (the table read is not in it;
// with it merely skipped at run time, the compiled default path changed its results).
template <bool TAB>
__global__ void rope_kernel(float* __restrict__ x, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
                            float theta_scale, float freq_scale, float corr_low, float corr_high,
                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                            strata::kernels::RopeTab rt) {
    const int64_t row = blockIdx.x;             // t * heads + h
    const int pair = threadIdx.x;               // 0..31
    const int64_t t = row / heads, h = row % heads;
    float* p = x + t * ld + h * dim;
    float c, s;
    if (!(TAB && strata::kernels::rope_tab_cs(rt, strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair, c,
                                              s))) {
        const float theta_extrap =
            (float) strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
        strata::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                           pair, c, s);
    }
    const float a = p[pair], b = p[pair + 32];
    p[pair] = a * c - b * s;
    p[pair + 32] = a * s + b * c;
}
// STRATA_QSA_FUSE_NR (default on, =0 runs the chain below as before; upstream 14a85eca9 + 66545a497):
// rms_rows_kernel + rope_kernel (+ split_q_kernel for the query) in ONE pass over a head's row.  The same arithmetic
// in the same order as the pair: the sum of squares goes through the same block_sum, the scaled value is (s * x) * w
// as a float (the pair stored it and reloaded it), and a rotated pair is rotated with rope_kernel's own expressions.
// What changes is the traffic: the q chain read and wrote the 24 heads' rows four times (split, norm read, norm
// write, rope read/write); this reads the source once and writes the result once, and the rope runs in the block
// that already holds the row instead of 32-thread blocks - about 1.1 GB -> 0.4 GB a QSA layer at 8K tokens.
// Idea: halo-box/strix-llama.cpp #213 ("fused RMS norm + multi-section RoPE", MIT, The ggml authors); the kernel is ours.
// in[t * in_ts + h * in_hs + d] -> out[t * out_ts + h * dim + d]; in and out may be the same buffer (a block reads
// its whole row before it writes).  dim <= 256 and >= 64; the first 64 dims are rotated (pair, pair + 32).
template <bool TAB>
__global__ void __launch_bounds__(256) rms_rope_rows_kernel(const float* in, int64_t in_ts, int64_t in_hs, float* out,
                                                            int64_t out_ts, const float* __restrict__ w, int64_t heads,
                                                            int64_t dim, float eps, int64_t pos0, float theta_scale,
                                                            float freq_scale, float corr_low, float corr_high,
                                                            float ext_factor, float mscale,
                                                            const int32_t* __restrict__ mtab,
                                                            strata::kernels::RopeTab rt) {
    __shared__ float sh[32];
    __shared__ float sv[256];
    const int64_t row = blockIdx.x;             // t * heads + h
    const int64_t t = row / heads, h = row % heads;
    const int tid = threadIdx.x;
    const float x = tid < dim ? in[t * in_ts + h * in_hs + tid] : 0.0f;
    // rms_rows_kernel: ss += r[c] * r[c] from 0, one column a thread (dim <= 256) = the rounded square.  The empty
    // asm makes the square a value the compiler cannot fold into the first add of block_sum's butterfly (it did:
    // fma(x, x, the other lane's square) is another rounding than the sum of two rounded squares; upstream's
    // hip_qsa_nr_parity found it on gfx1151, and __fmul_rn does not stop it: it compiles to the same v_fmac).
    float ss = x * x;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(ss));
#endif
    const float sc = rsqrtf(block_sum(ss, sh) / (float) dim + eps);
    if (tid < dim) sv[tid] = sc * x * w[tid];
    __syncthreads();
    float* o = out + t * out_ts + h * dim;
    if (tid < 32) {                             // rope_kernel: one thread a (pair, pair + 32)
        const int pair = tid;
        float c, s;
        if (!(TAB && strata::kernels::rope_tab_cs(rt, strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair, c,
                                                  s))) {
            const float theta_extrap =
                (float) strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
            strata::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                               pair, c, s);
        }
        const float a = sv[pair], b = sv[pair + 32];
        o[pair] = a * c - b * s;
        o[pair + 32] = a * s + b * c;
    } else if (tid >= 64 && tid < dim) {
        o[tid] = sv[tid];
    }
}
template <bool TAB, int DIM>
__global__ void __launch_bounds__(256) rms_rope_rows_warp_kernel(const float* in, int64_t in_ts, int64_t in_hs,
                                                                 float* out, int64_t out_ts,
                                                                 const float* __restrict__ w, int64_t total_rows,
                                                                 int64_t heads, float eps, int64_t pos0,
                                                                 float theta_scale, float freq_scale, float corr_low,
                                                                 float corr_high, float ext_factor, float mscale,
                                                                 const int32_t* __restrict__ mtab,
                                                                 strata::kernels::RopeTab rt) {
    static_assert(DIM == 128 || DIM == 256, "rms_rope_rows_warp_kernel supports dim 128 or 256");
    constexpr int K_ELEMS = DIM / 32;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t row = (int64_t) blockIdx.x * 8 + wave;
    if (row >= total_rows) return;
    const int64_t t = row / heads, h = row % heads;
    const float* src = in + t * in_ts + h * in_hs;
    float* dst = out + t * out_ts + h * DIM;
    float v[K_ELEMS], ws[K_ELEMS];
#pragma unroll
    for (int k = 0; k < K_ELEMS; ++k) {
        v[k] = src[k * 32 + lane];
        float sq = v[k] * v[k];
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(sq));
#endif
        ws[k] = warp_sum(sq);
    }
    // Exact binary-tree reduction order of block_sum(ss, sh) for blockDim.x == 256 (8 warps).
    float tot;
    if constexpr (K_ELEMS == 8) {
        const float a0 = __fadd_rn(ws[0], ws[4]), a1 = __fadd_rn(ws[1], ws[5]);
        const float a2 = __fadd_rn(ws[2], ws[6]), a3 = __fadd_rn(ws[3], ws[7]);
        tot = __fadd_rn(__fadd_rn(a0, a2), __fadd_rn(a1, a3));
    } else {
        tot = __fadd_rn(__fadd_rn(ws[0], ws[2]), __fadd_rn(ws[1], ws[3]));
    }
    const float sc = rsqrtf(tot / (float) DIM + eps);
#pragma unroll
    for (int k = 0; k < K_ELEMS; ++k) v[k] = sc * v[k] * w[k * 32 + lane];
    float a = v[0], b = v[1];
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(a), "+v"(b));
#endif
    float c, s;
    if (!(TAB && strata::kernels::rope_tab_cs(rt, strata::kernels::mrope_pos(mtab, (int) (pos0 + t), lane), lane, c,
                                              s))) {
        const float theta_extrap =
            (float) strata::kernels::mrope_pos(mtab, (int) (pos0 + t), lane) * powf(theta_scale, (float) lane);
        strata::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, lane, c,
                                           s);
    }
    dst[lane] = a * c - b * s;
    dst[lane + 32] = a * s + b * c;
#pragma unroll
    for (int k = 2; k < K_ELEMS; ++k) dst[k * 32 + lane] = v[k];
}
__global__ void split_q_kernel(const float* __restrict__ qf, float* __restrict__ q, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    q[i] = qf[CompiledQsaQueryRows::query_offset(i)];
}
__global__ void gate_attn_kernel(const float* __restrict__ a, const float* __restrict__ qf, uint16_t* __restrict__ o16,
                                 int64_t n, int64_t ld16) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gate = qf[CompiledQsaQueryRows::query_offset(i) + CompiledQsaQueryRows::head_dim];
    o16[CompiledQsaQueryRows::output_offset(i, ld16)] = hf(a[i] * (1.0f / (1.0f + expf(-gate))));
}

// One 256-thread block (8 waves) per token: wave (kvh, g) processes both K and V for 64 dims
// with coalesced float2 loads and warp-shuffle max reduction (zero LDS, zero barriers, 16x fewer CTAs).
__global__ void __launch_bounds__(256)
kv_append_warp_kernel(const float* __restrict__ K, const float* __restrict__ V, int64_t pos0,
                      const int32_t* __restrict__ table, int64_t page_size, uint16_t* k_pool, uint16_t* v_pool,
                      int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                      strata::kernels::KvHostPools host, strata::kernels::KvHostPools stage) {
    const int64_t t = blockIdx.x;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = wave >> 2, g = wave & 3;
    const int d0 = g * 64 + 2 * lane;
    const int64_t pos = pos0 + t;
    const int64_t p_idx = pos / page_size, p_rem = pos % page_size;
    const int64_t page = table[p_idx];
    const int64_t row = (page * 2 + kvh) * page_size + p_rem;
    const int64_t row_id = (p_idx * 2 + kvh) * page_size + p_rem;
    const int64_t hrow = host.k_pool != nullptr || host.k_q != nullptr
                             ? (host.block(p_idx) * 2 + kvh) * page_size + p_rem : 0;
#pragma unroll
    for (int iv = 0; iv < 2; ++iv) {
        const float2 x2 = *reinterpret_cast<const float2*>((iv ? V : K) + t * 512 + kvh * 256 + d0);
        if (k_pool != nullptr) {
            const uint32_t pair_h = (uint32_t) hf(x2.x) | ((uint32_t) hf(x2.y) << 16);
            if (page >= 0) *reinterpret_cast<uint32_t*>((iv ? v_pool : k_pool) + row * 256 + d0) = pair_h;
            if (host.k_pool != nullptr)
                *reinterpret_cast<uint32_t*>((iv ? host.v_pool : host.k_pool) + hrow * 256 + d0) = pair_h;
            if (stage.k_pool != nullptr)
                *reinterpret_cast<uint32_t*>((iv ? stage.v_pool : stage.k_pool) + row_id * 256 + d0) = pair_h;
            continue;
        }
        float a = fmaxf(fabsf(x2.x), fabsf(x2.y));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        const uint16_t sb = hf(a / 127.0f);
        const float sf = __half2float(__ushort_as_half(sb));
        int q0 = 0, q1 = 0;
        if (sf > 0.0f) {
            q0 = __float2int_rn(x2.x / sf); q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
            q1 = __float2int_rn(x2.y / sf); q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        }
        const uint16_t pair_q = (uint16_t) (uint8_t) q0 | ((uint16_t) (uint8_t) q1 << 8);
        if (page >= 0) {
            *reinterpret_cast<uint16_t*>((iv ? v_q : k_q) + row * 256 + d0) = pair_q;
            if (lane == 0) (iv ? v_scale : k_scale)[row * 4 + g] = sb;
        }
        if (host.k_q != nullptr) {
            *reinterpret_cast<uint16_t*>((iv ? host.v_q : host.k_q) + hrow * 256 + d0) = pair_q;
            if (lane == 0) (iv ? host.v_scale : host.k_scale)[hrow * 4 + g] = sb;
        }
        if (stage.k_q != nullptr) {
            *reinterpret_cast<uint16_t*>((iv ? stage.v_q : stage.k_q) + row_id * 256 + d0) = pair_q;
            if (lane == 0) (iv ? stage.v_scale : stage.k_scale)[row_id * 4 + g] = sb;
        }
    }
}
__global__ void to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = hf(x[i]);
}
__global__ void round_f16_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __half2float(__float2half_rn(x[i]));
}
__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, uint16_t* __restrict__ ylo,
                               int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const uint16_t h = act16(x[i]);
        y[i] = h;
        if (ylo) ylo[i] = bf_lo(x[i], h);
    }
}

// S23 (opt-in STRATA_HC_UPMIX=1, gfx11): the hyper-connection read's up projection with gr_mix_r as its epilogue.  The
// up GEMM's FP32 output `gated` (T x 10240: 671 MB per 16K chunk) is never written or read back: a block computes a
// tile of 64 tokens x 64 columns for all 4 streams on the matrix cores (BF16 in, FP32 accumulate over K = 320; the
// lo16 and w_up tiles staged in LDS), and each lane already holds the 4 streams' values of its (token, column) - the
// mix (x_c = R * rs * w, sum of x_c * sigmoid(gated_c), / 4) runs in registers, in gr_mix_r_kernel's order.  The
// GEMM sums K in another order than hipBLASLt: rounding-level, hence opt-in and quality-gated.
#if defined(__HIPCC__)
typedef __bf16 um_b16 __attribute__((ext_vector_type(16)));
typedef float um_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ um_f8 um_wmma(um_b16 a, um_b16 b, um_f8 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void) a; (void) b; return c;   // not a gfx11 device pass: never launched (runtime gate)
#endif
}
// 512 threads (16 waves x 16 tokens = UM_T): staging the block's w_up rows once per 256 instead of 128 tokens
// halves that staging traffic per token (upstream 09dc5c52b: 8K prefill gr_upmix ~0.55 -> 0.50 ms; bitwise the same)
constexpr int UM_T = 256, UM_D = 16, UM_LD = LR + 8;   // a block: 256 tokens x 16 columns x the 4 streams
__device__ __forceinline__ um_b16 um_frag(const uint16_t* p) {   // 16 BF16 (32 bytes, 16-byte aligned)
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(um_b16, w);
}
// The block's w_up rows (16 columns x 4 streams x all 320 k) are staged in LDS once; each wave streams its own 16
// tokens' lo16 rows from global memory (every A fragment feeds the 4 streams' WMMAs) - one barrier per block.
template <int NTT>
__global__ void __launch_bounds__(512) gr_upmix_kernel(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ wu,
                                                       const float* __restrict__ R, const float* __restrict__ rs,
                                                       const float* __restrict__ w, float* __restrict__ mixed,
                                                       uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h,
                                                       int64_t T, int64_t ldm16, int64_t ldh) {
    __shared__ __align__(16) uint16_t sB[HC * UM_D][UM_LD];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    // blocks ordered column-tile fastest: the blocks in flight share a token tile, so the epilogue's R reads run
    // along rows (token-tile fastest scattered them over 512 rows x 40 KB per block: 28 ms instead of 3.7 at 8K)
    const int64_t tb0 = (int64_t) blockIdx.y * UM_T * NTT + 16 * wave;
    const int d0 = blockIdx.x * UM_D;
    for (int i = tid; i < HC * UM_D * (LR / 8); i += 512) {
        const int rr = i / (LR / 8), q = i % (LR / 8);
        const int c = rr / UM_D, dd = rr % UM_D;
        *reinterpret_cast<uint4*>(&sB[rr][8 * q]) = *reinterpret_cast<const uint4*>(wu + (size_t) (c * N + d0 + dd) * LR + 8 * q);
    }
    __syncthreads();
#pragma unroll 1
    for (int tt = 0; tt < NTT; ++tt) {
    const int64_t t0 = tb0 + (int64_t) tt * UM_T;
    if (t0 >= T) return;
    const int64_t ta = t0 + l16 < T ? t0 + l16 : T - 1;
    const uint16_t* arow = lo16 + ta * LR;
    um_f8 acc[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) acc[c] = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ks = 0; ks < LR; ks += 16) {
        const um_b16 a = um_frag(arow + ks);
#pragma unroll
        for (int c = 0; c < HC; ++c) acc[c] = um_wmma(a, um_frag(&sB[c * UM_D + l16][ks]), acc[c]);
    }
    const int d = d0 + l16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t t = t0 + 2 * i + hi;
        if (t >= T) continue;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float x = R[t * D + c * N + d] * rs[t * HC + c] * w[c * N + d];   // gr_mix_r_kernel's order
            s = fmaf(x, sigm(acc[c][i]), s);
        }
        s /= (float) HC;
        if (mixed) mixed[t * N + d] = s;
        if (mixed16) mixed16[t * (ldm16 > 0 ? ldm16 : N) + d] = act16(s);
        if (mixed_h) mixed_h[t * (ldh > 0 ? ldh : N) + d] = hf(s);
    }
    }
}
#endif
// ---------------------------------------------------------------- 16-bit residual streams (opt-in)
// TALUS_FN_HC_BF16=1 (BF16) / =2 (FP16): the prompt path's 4-stream residual R (T x 4 x 2560) is stored in 16 bits.
// Every kernel below is a new copy of its FP32 counterpart above (those are untouched: the default path is the same
// code); the math stays FP32 and only the store of R rounds (FP16 saturates at +-65504, as hf_sat).  The fused
// write+norm reads back the ROUNDED value, so rs and the 16-bit GEMM image describe exactly the R that later reads see.
// Rounding-level numerics: opt-in and quality-gated.  Pairs of elements per thread (one 32-bit access).
template <int RF> __device__ __forceinline__ float r16_ld(uint16_t u) {
    if constexpr (RF == 1) return __uint_as_float((uint32_t) u << 16);
    else return __half2float(__ushort_as_half(u));
}
template <int RF> __device__ __forceinline__ uint16_t r16_st(float v) {
    if constexpr (RF == 1) return bf(v);
    else return hf_sat(v);
}
template <int RF> __device__ __forceinline__ float2 r16_ld2(uint32_t u) {
    return make_float2(r16_ld<RF>((uint16_t) (u & 0xffffu)), r16_ld<RF>((uint16_t) (u >> 16)));
}
template <int RF> __device__ __forceinline__ uint32_t r16_st2(float a, float b) {
    return (uint32_t) r16_st<RF>(a) | ((uint32_t) r16_st<RF>(b) << 16);
}
constexpr int N2 = N / 2, D2 = D / 2;
constexpr int GRW2_PER = (N2 + 255) / 256;   // 5
template <int RF>
__global__ void gr16_broadcast_kernel(const float* __restrict__ e, uint32_t* __restrict__ R2, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D2) return;
    const int64_t t = i / D2, d = (2 * i) % N;
    const float2 v = *reinterpret_cast<const float2*>(e + t * N + d);
    R2[i] = r16_st2<RF>(v.x, v.y);
}
template <int RF>
__global__ void gr16_write_kernel(uint32_t* __restrict__ R2, const float* __restrict__ bo, const float* __restrict__ inj,
                                  int64_t inj_ld, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D2) return;
    const int64_t t = i / D2, c = (2 * i % D) / N, d = (2 * i) % N;
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
    const float2 r = r16_ld2<RF>(R2[i]);
    const float2 b = *reinterpret_cast<const float2*>(bo + t * N + d);
    R2[i] = r16_st2<RF>(fmaf(b.x, sc, r.x), fmaf(b.y, sc, r.y));
}
template <int RF>
__global__ void gr16_widen_kernel(const uint32_t* __restrict__ R2, float2* __restrict__ out, int64_t n2) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n2) out[i] = r16_ld2<RF>(R2[i]);
}
template <int RF>
__global__ void gr16_narrow_kernel(const float2* __restrict__ in, uint32_t* __restrict__ R2, int64_t n2) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n2) { const float2 v = in[i]; R2[i] = r16_st2<RF>(v.x, v.y); }
}
// gr_norm_rs_kernel on 16-bit R (pairs; the reduction order is its own, not the FP32 kernel's)
template <int RF>
__global__ void __launch_bounds__(256) gr16_norm_rs_kernel(const uint32_t* __restrict__ R2, const float* __restrict__ w,
                                                           float eps, float* __restrict__ rs_out,
                                                           uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo,
                                                           int64_t ldx) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const uint32_t* r = R2 + row * N2;
    const int64_t xo = (row / HC) * ldx + (int64_t) c * N;
    float2 v[GRW2_PER];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int p = threadIdx.x; p < N2; p += 256, ++k) {
        v[k] = r16_ld2<RF>(r[p]);
        ss = fmaf(v[k].x, v[k].x, ss);
        ss = fmaf(v[k].y, v[k].y, ss);
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int p = threadIdx.x; p < N2; p += 256, ++k) {
        const int d = 2 * p;
        const float x0 = v[k].x * rs * w[c * N + d], x1 = v[k].y * rs * w[c * N + d + 1];
        const uint16_t h0 = act16(x0), h1 = act16(x1);
        xn16[xo + d] = h0;
        xn16[xo + d + 1] = h1;
        if (xn16_lo) { xn16_lo[xo + d] = bf_lo(x0, h0); xn16_lo[xo + d + 1] = bf_lo(x1, h1); }
    }
}
// gr_write_norm_rs_kernel on 16-bit R: the write, its rounding, the next half's norm over the rounded rows
template <int RF>
__global__ void __launch_bounds__(256) gr16_write_norm_rs_kernel(uint32_t* __restrict__ R2, const float* __restrict__ bo,
                                                                 const float* __restrict__ inj, int64_t inj_ld,
                                                                 const float* __restrict__ w, float eps,
                                                                 float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                                                 uint16_t* __restrict__ xn16_lo, int64_t ldx) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int64_t t = row / HC;
    const int c = (int) (row % HC);
    uint32_t* r = R2 + row * N2;
    const int64_t xo = t * ldx + (int64_t) c * N;
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
    float2 v[GRW2_PER];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int p = threadIdx.x; p < N2; p += 256, ++k) {
        const float2 x = r16_ld2<RF>(r[p]);
        const float2 b = *reinterpret_cast<const float2*>(bo + t * N + 2 * p);
        const uint32_t s = r16_st2<RF>(fmaf(b.x, sc, x.x), fmaf(b.y, sc, x.y));
        r[p] = s;
        v[k] = r16_ld2<RF>(s);
        ss = fmaf(v[k].x, v[k].x, ss);
        ss = fmaf(v[k].y, v[k].y, ss);
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int p = threadIdx.x; p < N2; p += 256, ++k) {
        const int d = 2 * p;
        const float x0 = v[k].x * rs * w[c * N + d], x1 = v[k].y * rs * w[c * N + d + 1];
        const uint16_t h0 = act16(x0), h1 = act16(x1);
        xn16[xo + d] = h0;
        xn16[xo + d + 1] = h1;
        if (xn16_lo) { xn16_lo[xo + d] = bf_lo(x0, h0); xn16_lo[xo + d + 1] = bf_lo(x1, h1); }
    }
}
// Fused moe_combine16 + gr16_write_norm_rs in one launch (keeps bo in LDS across all HC streams,
// eliminating 100% of bo DRAM writes and 4x HC reads across all MoE layers).
template <int RF>
__global__ void __launch_bounds__(256) moe16_write_norm_rs_kernel(
    const uint16_t* __restrict__ Dm16, const int32_t* __restrict__ slot, const float* __restrict__ w,
    const float4* __restrict__ shared, const float* __restrict__ sg, uint32_t* __restrict__ R2,
    const float* __restrict__ inj, int64_t inj_ld, const float* __restrict__ wn, float eps,
    float* __restrict__ rs_out, uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo, int64_t ldx) {
    __shared__ float sh[32];
    __shared__ __align__(16) float sbo[N];
    const int64_t t = blockIdx.x;
    float ww[K_USED];
    int64_t rr[K_USED];
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        ww[k] = w[t * K_USED + k];
        rr[k] = slot[t * K_USED + k];
    }
    const float g = sigm(sg[t]);
#pragma unroll 1
    for (int i = threadIdx.x; i < N / 4; i += 256) {
        const int d = i * 4;
        uint2 raw[K_USED];
#pragma unroll
        for (int k = 0; k < K_USED; ++k) raw[k] = *reinterpret_cast<const uint2*>(Dm16 + rr[k] * N + d);
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < K_USED; ++k) {
            const float a = __half2float(__ushort_as_half((unsigned short) (raw[k].x & 0xffffu))),
                        b = __half2float(__ushort_as_half((unsigned short) (raw[k].x >> 16)));
            const float c = __half2float(__ushort_as_half((unsigned short) (raw[k].y & 0xffffu))),
                        e = __half2float(__ushort_as_half((unsigned short) (raw[k].y >> 16)));
            s.x = fmaf(ww[k], a, s.x); s.y = fmaf(ww[k], b, s.y);
            s.z = fmaf(ww[k], c, s.z); s.w = fmaf(ww[k], e, s.w);
        }
        const float4 shv = shared[t * (N / 4) + i];
        *reinterpret_cast<float4*>(&sbo[d]) = make_float4(s.x + shv.x * g, s.y + shv.y * g, s.z + shv.z * g, s.w + shv.w * g);
    }
    __syncthreads();
#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        const int64_t row = t * HC + c;
        uint32_t* r = R2 + row * N2;
        const int64_t xo = t * ldx + (int64_t) c * N;
        const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
        float2 v[GRW2_PER];
        float ss = 0.0f;
        int k = 0;
#pragma unroll
        for (int p = threadIdx.x; p < N2; p += 256, ++k) {
            const float2 x = r16_ld2<RF>(r[p]);
            const float2 b = *reinterpret_cast<const float2*>(&sbo[2 * p]);
            const uint32_t s = r16_st2<RF>(fmaf(b.x, sc, x.x), fmaf(b.y, sc, x.y));
            r[p] = s;
            v[k] = r16_ld2<RF>(s);
            ss = fmaf(v[k].x, v[k].x, ss);
            ss = fmaf(v[k].y, v[k].y, ss);
        }
        const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
        if (threadIdx.x == 0) rs_out[row] = rs;
        k = 0;
#pragma unroll
        for (int p = threadIdx.x; p < N2; p += 256, ++k) {
            const int d = 2 * p;
            const float x0 = v[k].x * rs * wn[c * N + d], x1 = v[k].y * rs * wn[c * N + d + 1];
            const uint16_t h0 = act16(x0), h1 = act16(x1);
            xn16[xo + d] = h0;
            xn16[xo + d + 1] = h1;
            if (xn16_lo) { xn16_lo[xo + d] = bf_lo(x0, h0); xn16_lo[xo + d + 1] = bf_lo(x1, h1); }
        }
    }
}
template <int RF>
__global__ void gr16_mix_r_kernel(const uint16_t* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                                  const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                  int64_t T, uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float x = r16_ld<RF>(R[j]) * rs[t * HC + c] * w[c * N + d];
        s = fmaf(x, sigm(g[j]), s);
    }
    s /= (float) HC;
    mixed[i] = s;
    if (mixed16) {
        const uint16_t h = act16(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
#if defined(__HIPCC__)
// gr_upmix_kernel with the epilogue's R read from 16-bit R (a copy; the FP32 kernel is untouched)
template <int NTT, int RF>
__global__ void __launch_bounds__(512) gr16_upmix_kernel(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ wu,
                                                         const uint16_t* __restrict__ R, const float* __restrict__ rs,
                                                         const float* __restrict__ w, float* __restrict__ mixed,
                                                         uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h,
                                                         int64_t T, int64_t ldh, int64_t ldm16) {
    __shared__ __align__(16) uint16_t sB[HC * UM_D][UM_LD];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int64_t tb0 = (int64_t) blockIdx.y * UM_T * NTT + 16 * wave;
    const int d0 = blockIdx.x * UM_D;
    for (int i = tid; i < HC * UM_D * (LR / 8); i += 512) {
        const int rr = i / (LR / 8), q = i % (LR / 8);
        const int c = rr / UM_D, dd = rr % UM_D;
        *reinterpret_cast<uint4*>(&sB[rr][8 * q]) = *reinterpret_cast<const uint4*>(wu + (size_t) (c * N + d0 + dd) * LR + 8 * q);
    }
    __syncthreads();
#pragma unroll 1
    for (int tt = 0; tt < NTT; ++tt) {
    const int64_t t0 = tb0 + (int64_t) tt * UM_T;
    if (t0 >= T) return;
    const int64_t ta = t0 + l16 < T ? t0 + l16 : T - 1;
    const uint16_t* arow = lo16 + ta * LR;
    um_f8 acc[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) acc[c] = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ks = 0; ks < LR; ks += 16) {
        const um_b16 a = um_frag(arow + ks);
#pragma unroll
        for (int c = 0; c < HC; ++c) acc[c] = um_wmma(a, um_frag(&sB[c * UM_D + l16][ks]), acc[c]);
    }
    const int d = d0 + l16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t t = t0 + 2 * i + hi;
        if (t >= T) continue;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float x = r16_ld<RF>(R[t * D + c * N + d]) * rs[t * HC + c] * w[c * N + d];
            s = fmaf(x, sigm(acc[c][i]), s);
        }
        s /= (float) HC;
        if (mixed) mixed[t * N + d] = s;
        if (mixed16) mixed16[t * ldm16 + d] = act16(s);
        if (mixed_h) mixed_h[t * ldh + d] = hf(s);
    }
    }
}
// Coalesced 64x64 (BM=64 tokens x BN=64 cols x 4 HC streams, BK=32) gr16_upmix kernel for gfx11:
// - Stages lo16 (sA) and wu (sB) in 25.6 KB LDS (shared across 4 col-waves, 2 CTAs/CU).
// - Loads R in 100% coalesced 128-byte uint4 cache lines into sR, eliminating the 4x overfetch of UM_D=16.
// - Transposes outputs through sOut for 100% coalesced 128-byte uint4/float4 stores to mixed/mixed16/mixed_h.
template <int RF, bool QACT = false>
__global__ void __launch_bounds__(256, 2) gr16_upmix_64x64_kernel(const uint16_t* __restrict__ lo16,
                                                                  const uint16_t* __restrict__ wu,
                                                                  const uint16_t* __restrict__ R,
                                                                  const float* __restrict__ rs,
                                                                  const float* __restrict__ w,
                                                                  float* __restrict__ mixed,
                                                                  uint16_t* __restrict__ mixed16,
                                                                  uint16_t* __restrict__ mixed_h,
                                                                  uint8_t* __restrict__ xq,
                                                                  int64_t T, int64_t ldh, int64_t ldm16) {
    constexpr int BMT = 64, BND = 64, BK32 = 32, LDK32 = BK32 + 8;
    union SharedBuf {
        struct {
            uint16_t sA[BMT][LDK32];          // 64 * 40 * 2 =  5,120 B
            uint16_t sB[HC * BND][LDK32];     // 256 * 40 * 2 = 20,480 B (total 25,600 B)
        } gemm;
        struct {
            uint16_t sR[BMT][BND + 8];        // 64 * 72 * 2 =  9,216 B
            float sRs[BMT][HC];               // 64 * 4 * 4  =  1,024 B
        } ep;
        float sOut[BMT][BND + 4];             // 64 * 68 * 4 = 17,408 B
    };
    __shared__ __align__(16) SharedBuf smem;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;   // wm in 0..1 (32 tok/wave), wn in 0..3 (16 col/wave)
    const int64_t t0 = (int64_t) blockIdx.y * BMT;
    const int d0 = (int) blockIdx.x * BND;

    const int sr = tid >> 2, sq = tid & 3;     // 64 rows x 4 uint4 (32 halves)
    const int64_t t_a = min(t0 + sr, T - 1);
    uint4 ra, rb0, rb1, rb2, rb3;
    auto load = [&](int k0) {
        ra = *reinterpret_cast<const uint4*>(lo16 + t_a * LR + k0 + 8 * sq);
        rb0 = *reinterpret_cast<const uint4*>(wu + (size_t) (0 * N + d0 + sr) * LR + k0 + 8 * sq);
        rb1 = *reinterpret_cast<const uint4*>(wu + (size_t) (1 * N + d0 + sr) * LR + k0 + 8 * sq);
        rb2 = *reinterpret_cast<const uint4*>(wu + (size_t) (2 * N + d0 + sr) * LR + k0 + 8 * sq);
        rb3 = *reinterpret_cast<const uint4*>(wu + (size_t) (3 * N + d0 + sr) * LR + k0 + 8 * sq);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&smem.gemm.sA[sr][8 * sq]) = ra;
        *reinterpret_cast<uint4*>(&smem.gemm.sB[0 * BND + sr][8 * sq]) = rb0;
        *reinterpret_cast<uint4*>(&smem.gemm.sB[1 * BND + sr][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&smem.gemm.sB[2 * BND + sr][8 * sq]) = rb2;
        *reinterpret_cast<uint4*>(&smem.gemm.sB[3 * BND + sr][8 * sq]) = rb3;
    };

    um_f8 acc00 = {0}, acc01 = {0}, acc02 = {0}, acc03 = {0};
    um_f8 acc10 = {0}, acc11 = {0}, acc12 = {0}, acc13 = {0};

    load(0);
    store();
    __syncthreads();
    const int ar = wm * 32 + l16, br = wn * 16 + l16;
    for (int k0 = 0; k0 < LR; k0 += BK32) {
        const bool more = k0 + BK32 < LR;
        if (more) load(k0 + BK32);
#pragma unroll
        for (int ks = 0; ks < BK32; ks += 16) {
            const um_b16 a0 = um_frag(&smem.gemm.sA[ar][ks]);
            const um_b16 a1 = um_frag(&smem.gemm.sA[ar + 16][ks]);
            const um_b16 b0 = um_frag(&smem.gemm.sB[0 * BND + br][ks]);
            acc00 = um_wmma(a0, b0, acc00); acc10 = um_wmma(a1, b0, acc10);
            const um_b16 b1 = um_frag(&smem.gemm.sB[1 * BND + br][ks]);
            acc01 = um_wmma(a0, b1, acc01); acc11 = um_wmma(a1, b1, acc11);
            const um_b16 b2 = um_frag(&smem.gemm.sB[2 * BND + br][ks]);
            acc02 = um_wmma(a0, b2, acc02); acc12 = um_wmma(a1, b2, acc12);
            const um_b16 b3 = um_frag(&smem.gemm.sB[3 * BND + br][ks]);
            acc03 = um_wmma(a0, b3, acc03); acc13 = um_wmma(a1, b3, acc13);
        }
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
    __syncthreads();

    // Epilogue Phase A: preload rs[64][4] once into sRs, load R per stream c coalesced (128 B/row), accumulate in acc00/acc10.
    if (t0 + sr < T) smem.ep.sRs[sr][sq] = rs[(t0 + sr) * HC + sq];
    const int d_col = d0 + wn * 16 + l16;
    const int r_ld = tid >> 3, q_ld = tid & 7;   // 32 rows/pass x 8 uint4 (64 halves = 128 B/row)
    const int64_t t_ld0 = t0 + r_ld, t_ld1 = t0 + r_ld + 32;
    um_f8 sum0 = {0}, sum1 = {0};

    auto accum_stream = [&](int c, const um_f8& g0, const um_f8& g1) {
        if (t_ld0 < T)
            *reinterpret_cast<uint4*>(&smem.ep.sR[r_ld][8 * q_ld]) =
                *reinterpret_cast<const uint4*>(R + t_ld0 * D + c * N + d0 + 8 * q_ld);
        if (t_ld1 < T)
            *reinterpret_cast<uint4*>(&smem.ep.sR[r_ld + 32][8 * q_ld]) =
                *reinterpret_cast<const uint4*>(R + t_ld1 * D + c * N + d0 + 8 * q_ld);
        __syncthreads();
        const float wc = w[c * N + d_col];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tr0 = wm * 32 + 2 * i + hi;
            const int tr1 = tr0 + 16;
            if (t0 + tr0 < T) {
                const float x0 = r16_ld<RF>(smem.ep.sR[tr0][wn * 16 + l16]) * smem.ep.sRs[tr0][c] * wc;
                sum0[i] = fmaf(x0, sigm(g0[i]), sum0[i]);
            }
            if (t0 + tr1 < T) {
                const float x1 = r16_ld<RF>(smem.ep.sR[tr1][wn * 16 + l16]) * smem.ep.sRs[tr1][c] * wc;
                sum1[i] = fmaf(x1, sigm(g1[i]), sum1[i]);
            }
        }
        __syncthreads();
    };
    accum_stream(0, acc00, acc10);
    accum_stream(1, acc01, acc11);
    accum_stream(2, acc02, acc12);
    accum_stream(3, acc03, acc13);

    // Epilogue Phase B: transpose into sOut and write coalesced 128-byte vector stores.
    const float inv_hc = 1.0f / (float) HC;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tr0 = wm * 32 + 2 * i + hi;
        smem.sOut[tr0][wn * 16 + l16] = sum0[i] * inv_hc;
        smem.sOut[tr0 + 16][wn * 16 + l16] = sum1[i] * inv_hc;
    }
    __syncthreads();

    auto pack8_act16 = [](float4 a, float4 b) -> uint4 {
        return make_uint4(
            (uint32_t) act16(a.x) | ((uint32_t) act16(a.y) << 16),
            (uint32_t) act16(a.z) | ((uint32_t) act16(a.w) << 16),
            (uint32_t) act16(b.x) | ((uint32_t) act16(b.y) << 16),
            (uint32_t) act16(b.z) | ((uint32_t) act16(b.w) << 16));
    };
    auto pack8_hf = [](float4 a, float4 b) -> uint4 {
        return make_uint4(
            (uint32_t) hf(a.x) | ((uint32_t) hf(a.y) << 16),
            (uint32_t) hf(a.z) | ((uint32_t) hf(a.w) << 16),
            (uint32_t) hf(b.x) | ((uint32_t) hf(b.y) << 16),
            (uint32_t) hf(b.z) | ((uint32_t) hf(b.w) << 16));
    };
    auto emit_row = [&](int r_loc, int64_t t) {
        if (t >= T) return;
        const float* p = &smem.sOut[r_loc][8 * q_ld];
        const float4 f0 = *reinterpret_cast<const float4*>(p);
        const float4 f1 = *reinterpret_cast<const float4*>(p + 4);
        const int64_t off = t * N + d0 + 8 * q_ld;
        if (mixed) {
            *reinterpret_cast<float4*>(mixed + off) = f0;
            *reinterpret_cast<float4*>(mixed + off + 4) = f1;
        }
        if (mixed16) *reinterpret_cast<uint4*>(mixed16 + t * ldm16 + d0 + 8 * q_ld) = pack8_act16(f0, f1);
        if (mixed_h) *reinterpret_cast<uint4*>(mixed_h + t * ldh + d0 + 8 * q_ld) = pack8_hf(f0, f1);
    };
    emit_row(r_ld, t_ld0);
    emit_row(r_ld + 32, t_ld1);
    if constexpr (QACT) {
        // Fused inline quant_act_nat_kernel directly from smem.sOut[64][64] (BND == 64 is one AB=80 block):
        // 8 waves handle 8 rows each with identical warp reductions and rounding as quant_act_nat_kernel.
        constexpr int AB = 80;
        const int blk_col = (int) blockIdx.x;
        const int nblk_row = N / 64;
#pragma unroll
        for (int r = wave; r < BMT; r += 8) {
            const int64_t t = t0 + r;
            if (t >= T) break;
            const float v0 = smem.sOut[r][lane], v1 = smem.sOut[r][32 + lane];
            float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
                a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
            }
            const int c0 = a0 > 0.0f ? __float2int_rn(v0 * (127.0f / a0)) : 0;
            const int c1 = a1 > 0.0f ? __float2int_rn(v1 * (127.0f / a1)) : 0;
            uint8_t* out = xq + (t * nblk_row + blk_col) * AB;
            out[lane] = (uint8_t) (int8_t) c0;
            out[32 + lane] = (uint8_t) (int8_t) c1;
            int s0 = c0, s1 = c1;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                s0 += __shfl_xor_sync(0xffffffffu, s0, o);
                s1 += __shfl_xor_sync(0xffffffffu, s1, o);
            }
            if (lane == 0) *reinterpret_cast<float4*>(out + 64) = make_float4(a0 / 127.0f, a1 / 127.0f, (float) s0, (float) s1);
        }
    }
}
#endif
}  // namespace

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host, const strata::kernels::KvHostPools* stage) {
    if (T <= 0) return;
    const auto h = host ? *host : strata::kernels::KvHostPools{};
    const auto st = stage ? *stage : strata::kernels::KvHostPools{};
    kv_append_warp_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        K, V, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, h, st);
    check("kv_append");
}
void set_act_f16(bool on) {
#if !defined(__HIPCC__)
    (void) on;   // CUDA: the activation image is always BF16
    return;
#else
    const int v = on ? 1 : 0;
    if (cudaMemcpyToSymbol(g_act_f16, &v, sizeof v) != cudaSuccess) {
        std::fprintf(stderr, "prefill: setting the FP16 activation image failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
#endif
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("to_f16");
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    round_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("round_f16");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (n <= 0) return;
    to_bf16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, ylo, n);
    check("to_bf16");
}

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo) {
    gr_norm_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, xn, xn16, xn16_lo);
    check("gr_norm");
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo, int64_t ldx) {
    gr_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, rs, xn16, xn16_lo,
                                                                                ldx > 0 ? ldx : D);
    check("gr_norm_rs");
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_r_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(R, rs, w_norm, gated, mixed, mixed16, T,
                                                                          mixed_h, mixed16_lo);
    check("gr_mix_r");
}
bool gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
              float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream,
              int64_t ldm16, int64_t ldh) {
#if defined(__HIPCC__)
    static const bool gfx11 = [] {
        int dev = 0;
        cudaDeviceProp p;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
        return strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
    }();
    if (!gfx11 || T <= 0) return false;
    // Talus: STRATA_HC_UPMIX_TT=N token tiles of 128 per block (default 4) share one staging of the w_up rows (the same
    // WMMAs and epilogue per output: the same bits); 1 = the original grid. gfx1151 8K: 454 -> 389 ms with 4
    static const int ntt = [] { const char* v = std::getenv("STRATA_HC_UPMIX_TT"); return v ? std::atoi(v) : 4; }();
    if (ntt == 4)
        gr_upmix_kernel<4><<<dim3(N / UM_D, (unsigned) ((T + 4 * UM_T - 1) / (4 * UM_T))), 512, 0, (cudaStream_t) stream>>>(
            lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, ldm16, ldh);
    else if (ntt == 2)
        gr_upmix_kernel<2><<<dim3(N / UM_D, (unsigned) ((T + 2 * UM_T - 1) / (2 * UM_T))), 512, 0, (cudaStream_t) stream>>>(
            lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, ldm16, ldh);
    else
        gr_upmix_kernel<1><<<dim3(N / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)), 512, 0, (cudaStream_t) stream>>>(
            lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, ldm16, ldh);
    check("gr_upmix");
    return true;
#else
    (void) lo16; (void) w_up; (void) R; (void) rs; (void) w_norm; (void) mixed; (void) mixed16; (void) mixed_h;
    (void) T; (void) stream;
    return false;
#endif
}
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx) {
    gr_write_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, inj_ld, w_norm_next, eps,
                                                                                      rs, xn16, xn16_lo,
                                                                                      ldx > 0 ? ldx : D);
    check("gr_write_norm_rs");
}
void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* v_l,
                           const float* s_l, const int* on, int mode, const float* w_norm_next, float eps, float* rs,
                           uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx) {
    gr_write_cvec_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(
        R, bo, inj, inj_ld, v_l, s_l, on, mode, w_norm_next, eps, rs, xn16, xn16_lo, ldx > 0 ? ldx : D);
    check("gr_write_cvec_norm_rs");
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    gr_silu_kernel<<<blocks_for(T * LR), 256, 0, (cudaStream_t) stream>>>(lo, lo16, lo16_lo, T * LR);
    check("gr_silu");
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(xn, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
    check("gr_mix");
}
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    gr_write_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, inj_ld, T);
    check("gr_write");
}
void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    gr_broadcast_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(e, R, T);
    check("gr_broadcast");
}
// ---------------------------------------------------------------- 16-bit residual streams (fmt 1 BF16, 2 FP16)
void gr16_broadcast(const float* e, uint16_t* R, int64_t T, int fmt, void* stream) {
    if (T <= 0) return;
    const unsigned g = blocks_for(T * (D / 2));
    if (fmt == 1) gr16_broadcast_kernel<1><<<g, 256, 0, (cudaStream_t) stream>>>(e, (uint32_t*) R, T);
    else gr16_broadcast_kernel<2><<<g, 256, 0, (cudaStream_t) stream>>>(e, (uint32_t*) R, T);
    check("gr16_broadcast");
}
void gr16_norm_rs(const uint16_t* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, int fmt,
                  void* stream, uint16_t* xn16_lo, int64_t ldx) {
    if (T <= 0) return;
    const int64_t l = ldx > 0 ? ldx : D;
    if (fmt == 1)
        gr16_norm_rs_kernel<1><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>((const uint32_t*) R, w_norm, eps, rs, xn16, xn16_lo, l);
    else
        gr16_norm_rs_kernel<2><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>((const uint32_t*) R, w_norm, eps, rs, xn16, xn16_lo, l);
    check("gr16_norm_rs");
}
void gr16_mix_r(const uint16_t* R, const float* rs, const float* w_norm, const float* gated, float* mixed,
                uint16_t* mixed16, int64_t T, int fmt, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    if (T <= 0) return;
    if (fmt == 1)
        gr16_mix_r_kernel<1><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(R, rs, w_norm, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
    else
        gr16_mix_r_kernel<2><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(R, rs, w_norm, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
    check("gr16_mix_r");
}
bool gr16_upmix(const uint16_t* lo16, const uint16_t* w_up, const uint16_t* R, const float* rs, const float* w_norm,
                float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, int fmt, void* stream,
                int64_t ldh, int64_t ldm16, uint8_t* xq) {
#if defined(__HIPCC__)
    static const bool gfx11 = [] {
        int dev = 0;
        cudaDeviceProp p;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
        return strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
    }();
    if (!gfx11 || T <= 0) return false;
    const int64_t ld_mh = ldh > 0 ? ldh : N;
    const int64_t ld_m16 = ldm16 > 0 ? ldm16 : N;
    cudaStream_t s = (cudaStream_t) stream;
    static const bool upmix64 = [] {
        const char* v = std::getenv("STRATA_HC_UPMIX_64");
        return v == nullptr || v[0] != '0';
    }();
    if (upmix64 && (N % 64 == 0) && (LR % 32 == 0)) {
        const dim3 g64((unsigned) (N / 64), (unsigned) ((T + 63) / 64));
        if (xq != nullptr) {
            if (fmt == 1) gr16_upmix_64x64_kernel<1, true><<<g64, 256, 0, s>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, xq, T, ld_mh, ld_m16);
            else gr16_upmix_64x64_kernel<2, true><<<g64, 256, 0, s>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, xq, T, ld_mh, ld_m16);
        } else {
            if (fmt == 1) gr16_upmix_64x64_kernel<1, false><<<g64, 256, 0, s>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, nullptr, T, ld_mh, ld_m16);
            else gr16_upmix_64x64_kernel<2, false><<<g64, 256, 0, s>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, nullptr, T, ld_mh, ld_m16);
        }
        check("gr16_upmix");
        return true;
    }
    if (xq != nullptr) return false;
    static const int ntt = [] { const char* v = std::getenv("STRATA_HC_UPMIX_TT"); return v ? std::atoi(v) : 4; }();
    const int nt = ntt == 4 ? 4 : ntt == 2 ? 2 : 1;
    const dim3 g(N / UM_D, (unsigned) ((T + nt * UM_T - 1) / (nt * UM_T)));
    if (fmt == 1) {
        if (nt == 4) gr16_upmix_kernel<4, 1><<<g, 512, 0, s>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, ld_mh, ld_m16);
        else if (nt == 2) gr16_upmix_kernel<2, 1><<<g, 512, 0, s>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, ld_mh, ld_m16);
        else gr16_upmix_kernel<1, 1><<<g, 512, 0, s>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, ld_mh, ld_m16);
    } else {
        if (nt == 4) gr16_upmix_kernel<4, 2><<<g, 512, 0, s>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, ld_mh, ld_m16);
        else if (nt == 2) gr16_upmix_kernel<2, 2><<<g, 512, 0, s>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, ld_mh, ld_m16);
        else gr16_upmix_kernel<1, 2><<<g, 512, 0, s>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, ld_mh, ld_m16);
    }
    check("gr16_upmix");
    return true;
#else
    (void) lo16; (void) w_up; (void) R; (void) rs; (void) w_norm; (void) mixed; (void) mixed16; (void) mixed_h;
    (void) T; (void) fmt; (void) stream; (void) ldh; (void) ldm16; (void) xq;
    return false;
#endif
}
void gr16_write_norm_rs(uint16_t* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next,
                        float eps, float* rs, uint16_t* xn16, int64_t T, int fmt, void* stream, uint16_t* xn16_lo,
                        int64_t ldx) {
    if (T <= 0) return;
    const int64_t l = ldx > 0 ? ldx : D;
    if (fmt == 1)
        gr16_write_norm_rs_kernel<1><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>((uint32_t*) R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16, xn16_lo, l);
    else
        gr16_write_norm_rs_kernel<2><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>((uint32_t*) R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16, xn16_lo, l);
    check("gr16_write_norm_rs");
}
void gr16_write(uint16_t* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, int fmt, void* stream) {
    if (T <= 0) return;
    const unsigned g = blocks_for(T * (D / 2));
    if (fmt == 1) gr16_write_kernel<1><<<g, 256, 0, (cudaStream_t) stream>>>((uint32_t*) R, bo, inj, inj_ld, T);
    else gr16_write_kernel<2><<<g, 256, 0, (cudaStream_t) stream>>>((uint32_t*) R, bo, inj, inj_ld, T);
    check("gr16_write");
}
void gr16_widen(const uint16_t* R16, float* R, int64_t T, int fmt, void* stream) {
    if (T <= 0) return;
    const int64_t n2 = T * (D / 2);
    if (fmt == 1) gr16_widen_kernel<1><<<blocks_for(n2), 256, 0, (cudaStream_t) stream>>>((const uint32_t*) R16, (float2*) R, n2);
    else gr16_widen_kernel<2><<<blocks_for(n2), 256, 0, (cudaStream_t) stream>>>((const uint32_t*) R16, (float2*) R, n2);
    check("gr16_widen");
}
void gr16_narrow(const float* R, uint16_t* R16, int64_t T, int fmt, void* stream) {
    if (T <= 0) return;
    const int64_t n2 = T * (D / 2);
    if (fmt == 1) gr16_narrow_kernel<1><<<blocks_for(n2), 256, 0, (cudaStream_t) stream>>>((const float2*) R, (uint32_t*) R16, n2);
    else gr16_narrow_kernel<2><<<blocks_for(n2), 256, 0, (cudaStream_t) stream>>>((const float2*) R, (uint32_t*) R16, n2);
    check("gr16_narrow");
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    gdn_gates_kernel<<<blocks_for(T * HV), 256, 0, (cudaStream_t) stream>>>(ab, dt, ssm_a, gate, beta, T);
    check("gdn_gates");
}
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    static const bool serial = std::getenv("STRATA_GDN_CONV_SERIAL") != nullptr;   // the old walk (A/B)
    if (serial || T <= CONV_TILE) {
        gdn_conv_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, T);
    } else {
        static const bool fused = [] { const char* v = std::getenv("STRATA_GDN_CONVL2"); return v && std::atoi(v) != 0; }();
        if (fused) {
            gdn_conv_l2_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0,
                                 (cudaStream_t) stream>>>(history, qkv, conv_w, h, T, eps);
            gdn_conv_hist_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T);
            check("gdn_conv");
            return;
        }
        gdn_conv_tiled_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0,
                                (cudaStream_t) stream>>>(history, qkv, conv_w, h, T);
        gdn_conv_hist_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T);
    }
    gdn_l2_kernel<<<dim3(2 * HK, (unsigned) T), S, 0, (cudaStream_t) stream>>>(h, eps);
    check("gdn_conv");
}
void gdn_recurrence_variant(int variant, float* state, const float* h, const float* gate, const float* beta,
                            const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                            void* stream, int64_t ld16) {
    if (ld16 <= 0) ld16 = (int64_t) HV * S;
#if defined(__HIPCC__)
    if (variant == 3) {   // diagnostics: the quad recurrence + the old norm kernel
        if (T > 0) {
            gdn_rec_quad_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
        }
        return;
    }
    if (variant == 11) {   // RDNA 3.5 FP16-WMMA 1-block/head chunked WY-transform + fused RMSNorm/SiLU
        if (T > 0) {
            if (gdn_rec_wmma128_norm_chunked(state, h, gate, beta, z, gamma, eps, y16, T, (cudaStream_t) stream,
                                             ld16) != cudaSuccess) {
                gdn_rec_dpp2c_kernel<<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
                gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, (cudaStream_t) stream>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
            }
        }
        check("gdn_recurrence (wmma128 norm)");
        return;
    }
    if (variant == 10) {   // RDNA 3.5 FP16-WMMA chunked WY-transform recurrence + norm
        if (T > 0) {
            if (gdn_rec_wmma_chunked(state, h, gate, beta, y, T, (cudaStream_t) stream) != cudaSuccess) {
                gdn_rec_dpp2c_kernel<<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            }
            gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, (cudaStream_t) stream>>>(
                z, gamma, eps, y, y16, T * HV, ld16);
        }
        check("gdn_recurrence (wmma chunked)");
        return;
    }
    if (variant >= 4 && variant <= 8) {   // diagnostics: the quad recurrence's PP / two-column / DPP
                                                             // kernels + the norm
        if (T > 0) {
            if (variant == 6)
                gdn_rec_dpp2c_kernel<<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else if (variant == 7)
                gdn_rec_dpp2f_kernel<4><<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else if (variant == 8)
                gdn_rec_dpp2f_kernel<8><<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else if (variant == 5)
                gdn_rec_quad2c_kernel<<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else
                gdn_rec_quad_pp_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, (cudaStream_t) stream>>>(
                z, gamma, eps, y, y16, T * HV, ld16);
        }
        check("gdn_recurrence (quad pp)");
        return;
    }
    if (variant == 1) {
        if (T > 0) {
            static const int wmma_chunk = [] {
                const char* v = std::getenv("TALUS_GDN_WMMA_CHUNK");
                if (v != nullptr) return std::atoi(v);
                // Default on for HV <= 40 (q4_lite HV=32: 1 block/CU fused scan128+norm beats dpp2c+norm by ~26%).
                return (HV <= 40) ? 1 : 0;
            }();
            if (wmma_chunk != 0 && T >= kGdnWmmaMin) {
                if constexpr (HV <= 40) {
                    if (gdn_rec_wmma128_norm_chunked(state, h, gate, beta, z, gamma, eps, y16, T,
                                                     (cudaStream_t) stream, ld16) == cudaSuccess) {
                        check("gdn_recurrence (wmma128 norm)");
                        return;
                    }
                } else {
                    if (gdn_rec_wmma_chunked(state, h, gate, beta, y, T, (cudaStream_t) stream) == cudaSuccess) {
                        static const bool noy = [] { const char* v = std::getenv("STRATA_GDN_NOY"); return v && std::atoi(v) != 0; }();
                        if (noy)
                            gdn_out_norm_loop_kernel<false><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, (cudaStream_t) stream>>>(
                                z, gamma, eps, y, y16, T * HV, ld16);
                        else
                            gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, (cudaStream_t) stream>>>(
                                z, gamma, eps, y, y16, T * HV, ld16);
                        check("gdn_recurrence (wmma chunked)");
                        return;
                    }
                }
            }
            static const int pp = [] { const char* v = std::getenv("STRATA_GDN_PP"); return v ? std::atoi(v) : 0; }();
            if (pp == 3)
                gdn_rec_dpp2c_kernel<<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else if (pp == 4)
                gdn_rec_dpp2f_kernel<4><<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else if (pp == 5)
                gdn_rec_dpp2f_kernel<8><<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else if (pp == 2)
                gdn_rec_quad2c_kernel<<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else if (pp)
                gdn_rec_quad_pp_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            else
                gdn_rec_quad_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
            static const bool noy = [] { const char* v = std::getenv("STRATA_GDN_NOY"); return v && std::atoi(v) != 0; }();
            if (noy)
                gdn_out_norm_loop_kernel<false><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, (cudaStream_t) stream>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
            else
                gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, (cudaStream_t) stream>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
        }
        check("gdn_recurrence (quad)");
        return;
    }
#else
    (void) variant;   // the quad recurrence kernels are AMD-only
#endif
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;   // the one-block-per-head kernel (A/B)
    if (serial || T <= 0 || variant == 2) {
        gdn_rec_kernel<<<HV, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, z, gamma, eps, y, y16, T, ld16);
    } else {
        static const bool pipe = [] { const char* v = std::getenv("STRATA_GDN_PIPELINE"); return v == nullptr || std::atoi(v) != 0; }();
#if !defined(__HIPCC__)
        // STRATA_GDN_CHUNKED=1 (opt-in): the recurrence in chunks for prompt chunks of kGdnChunkedMin+ tokens (other
        // bits; a shorter chunk, a card it does not fit or a failed scratch allocation takes the kernels below)
        static const bool chunked = [] { const char* v = std::getenv("STRATA_GDN_CHUNKED"); return v != nullptr && std::atoi(v) != 0; }();
        if (chunked && T >= kGdnChunkedMin && gdn_rec_chunked(state, h, gate, beta, y, T, (cudaStream_t) stream) == cudaSuccess) {
        } else if (pipe && gdn_keyhead_ok())   // the value heads of a key head in one thread (same bits)
            gdn_rec_kh_kernel<<<HK * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        else
#endif
        if (pipe)   // the software-pipelined loads (same bits)
            gdn_rec_cols_pipe_kernel<<<HV * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        else
            gdn_rec_cols_kernel<<<HV * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, y16, ld16);
    }
    check("gdn_recurrence");
}
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16) {
    // Aurora (S23): four lanes per column + the grid-stride norm, the same bits (tests/hip/gdn_rec_head.cpp);
    // STRATA_GDN_HEAD=1 (on by default on gfx1151; off with STRATA_GDN_HEAD=0 or STRATA_GDN_REC_HEADS) takes them
    // (AMD builds only; the arch defaults set STRATA_GDN_HEAD=1 on gfx1151 and leave other cards on the earlier kernels)
    static const bool head = [] { const char* v = std::getenv("STRATA_GDN_HEAD"); return v != nullptr && std::atoi(v) != 0; }();
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    gdn_recurrence_variant(head && !serial ? 1 : 0, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16);
}
void gdn_recurrence_npu(float* state, const float* h, const float* gate, const float* beta, const float* z,
                        const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream,
                        int64_t ld16, void (*before_epilogue)(void*), void* before_arg,
                        const uint8_t* const* z_streams, uint32_t z_stream_stride,
                        uint32_t z_tokens, uint32_t z_gpu_cols, uint32_t z_npu_valid_tokens) {
#if defined(__HIPCC__)
    if (T <= 0) return;
    if (ld16 <= 0) ld16 = (int64_t) HV * S;
    if (z_npu_valid_tokens == 0) z_npu_valid_tokens = static_cast<uint32_t>(T);
    static const bool head = [] { const char* v = std::getenv("STRATA_GDN_HEAD"); return v != nullptr && std::atoi(v) != 0; }();
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    if (head && !serial) {
        static const int pp = [] { const char* v = std::getenv("STRATA_GDN_PP"); return v ? std::atoi(v) : 0; }();
        if (pp == 3)
            gdn_rec_dpp2c_kernel<<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        else if (pp == 4)
            gdn_rec_dpp2f_kernel<4><<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        else if (pp == 5)
            gdn_rec_dpp2f_kernel<8><<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        else if (pp == 2)
            gdn_rec_quad2c_kernel<<<HV * (S / C2CB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        else if (pp)
            gdn_rec_quad_pp_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
        else
            gdn_rec_quad_kernel<<<HV * (S / QCB), QTH, 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
    } else {
        gdn_rec_cols_pipe_kernel<<<HV * NCB, dim3(CB, RG), 0, (cudaStream_t) stream>>>(state, h, gate, beta, y, T);
    }
    if (before_epilogue) before_epilogue(before_arg);
    static const bool noy = [] { const char* v = std::getenv("STRATA_GDN_NOY"); return v && std::atoi(v) != 0; }();
    const unsigned grid = (unsigned) std::min<int64_t>(T * HV, 4096);
    if (noy)
        gdn_out_norm_npu_kernel<false><<<grid, S, 0, (cudaStream_t) stream>>>(
            z, gamma, eps, y, y16, T * HV, ld16, z_streams, z_stream_stride, z_tokens, z_gpu_cols,
            z_npu_valid_tokens);
    else
        gdn_out_norm_npu_kernel<true><<<grid, S, 0, (cudaStream_t) stream>>>(
            z, gamma, eps, y, y16, T * HV, ld16, z_streams, z_stream_stride, z_tokens, z_gpu_cols,
            z_npu_valid_tokens);
    check("gdn_recurrence_npu");
#else
    if (before_epilogue) before_epilogue(before_arg);
    gdn_recurrence(state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16);
#endif
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream) {
    if (n_expert == 512)
        route_kernel<16><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 256)
        route_kernel<8><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else
        strata::kernels::router_top10(logits, (int) T, (int) n_expert, K_USED, ids, weights, stream);
    check("route");
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    constexpr int64_t n_bytes = (int64_t) (2 * FF) * (N / 4) + (int64_t) N * (FF / 4);
    blob_dequant_kernel<false><<<blocks_for(n_bytes), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant");
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    constexpr int64_t n_bytes = (int64_t) (2 * FF) * (N / 4) + (int64_t) N * (FF / 4);
    blob_dequant_kernel<true><<<blocks_for(n_bytes), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant_f16");
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    swiglu_il_kernel<<<blocks_for(n * FF), 256, 0, (cudaStream_t) stream>>>(gu, h16, n);
    check("swiglu_interleaved");
}
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream, int64_t ld16) {
    const int64_t ld = ld16 > 0 ? ld16 : FF;
    swiglu_pair_kernel<<<blocks_for(n * FF), 256, 0, (cudaStream_t) stream>>>(g, u, h16, n, ld);
    check("swiglu_pair");
}
namespace {
__global__ void copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace
namespace {
__global__ void copy_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n / 4, b = std::min<int64_t>((n4 + 255) / 256, 4096);
    if (n4 > 0) copy_f4_kernel<<<(unsigned) b, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, n4);
    if (n % 4) copy_i32((int32_t*) dst + n4 * 4, (const int32_t*) src + n4 * 4, n % 4, stream);
    check("copy_f32_wide");
}
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t b = (n + 255) / 256;
    copy_i32_kernel<<<(unsigned) (b < 256 ? b : 256), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("copy_i32");
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    gather_rows16_kernel<<<blocks_for(n * (width / 8)), 256, 0, (cudaStream_t) stream>>>(x16, src, dst16, n, width);
    check("gather_rows16");
}
namespace {
__global__ void moe_combine_peer_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                        const float* __restrict__ w, const float* __restrict__ shared,
                                        const float* __restrict__ sg, const float* __restrict__ peer, int64_t rows_local,
                                        float* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        const int32_t r = slot[t * K_USED + k];
        if (r < rows_local) s = fmaf(w[t * K_USED + k], Dm[(int64_t) r * N + d], s);
    }
    bo[i] = (s + peer[i]) + shared[i] * sigm(sg[t]);
}
__global__ void peer_scatter_add_kernel(float* __restrict__ sum, const float* __restrict__ rows,
                                        const float* __restrict__ wk, const int32_t* __restrict__ pair, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * N) return;
    const int64_t r = i / N, d = i % N;
    const int32_t p = pair[r];
    float* o = sum + (int64_t) (p / K_USED) * N + d;
    *o = fmaf(wk[p], rows[i], *o);
}
__global__ void moe_combine_peer16_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                          const float* __restrict__ w, const float* __restrict__ shared,
                                          const float* __restrict__ sg, const uint16_t* __restrict__ peer16,
                                          int64_t rows_local, float* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        const int32_t r = slot[t * K_USED + k];
        if (r < rows_local) s = fmaf(w[t * K_USED + k], Dm[(int64_t) r * N + d], s);
    }
    bo[i] = (s + __half2float(__ushort_as_half(peer16[i]))) + shared[i] * sigm(sg[t]);
}
__global__ void peer_gather_add_kernel(float* __restrict__ sum, const float* __restrict__ rows, int64_t r0,
                                       const float* __restrict__ wk, const int32_t* __restrict__ pair,
                                       const int32_t* __restrict__ tok, const int32_t* __restrict__ start,
                                       const int32_t* __restrict__ list) {
    const int64_t d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= N) return;
    const int b = blockIdx.y;
    float* o = sum + (int64_t) tok[b] * N + d;
    float s = *o;
    for (int i = start[b]; i < start[b + 1]; ++i) {
        const int r = list[i];
        s = fmaf(wk[pair[r]], rows[(r - r0) * N + d], s);
    }
    *o = s;
}
__global__ void sums_to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = hf_sat(x[i]);
}
__global__ void f16_to_f32_wide_kernel(float4* __restrict__ dst, const uint4* __restrict__ src, int64_t n8) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // eight values
    if (i >= n8) return;
    const uint4 v = src[i];
    const __half2* h = reinterpret_cast<const __half2*>(&v);
    const float2 a = __half22float2(h[0]), b = __half22float2(h[1]), c = __half22float2(h[2]), e = __half22float2(h[3]);
    dst[2 * i] = make_float4(a.x, a.y, b.x, b.y);
    dst[2 * i + 1] = make_float4(c.x, c.y, e.x, e.y);
}
}  // namespace
void moe_combine_peer16(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                        const uint16_t* peer16, int64_t rows_local, float* bo, int64_t T, void* stream) {
    moe_combine_peer16_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, peer16,
                                                                                      rows_local, bo, T);
    check("moe_combine_peer16");
}
void peer_gather_add(float* sum, const float* rows, int64_t r0, const float* wk, const int32_t* pair, const int32_t* tok,
                     const int32_t* start, const int32_t* list, int64_t n_tok, void* stream) {
    if (n_tok <= 0) return;
    peer_gather_add_kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) n_tok), 256, 0, (cudaStream_t) stream>>>(
        sum, rows, r0, wk, pair, tok, start, list);
    check("peer_gather_add");
}
void sums_to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    sums_to_f16_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("sums_to_f16");
}
void f16_to_f32_wide(float* dst, const uint16_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    f16_to_f32_wide_kernel<<<blocks_for(n / 8), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<float4*>(dst),
                                                                                    reinterpret_cast<const uint4*>(src), n / 8);
    check("f16_to_f32_wide");
}
void moe_combine_peer(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                      const float* peer, int64_t rows_local, float* bo, int64_t T, void* stream) {
    moe_combine_peer_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, peer, rows_local,
                                                                                    bo, T);
    check("moe_combine_peer");
}
void peer_scatter_add(float* sum, const float* rows, const float* wk, const int32_t* pair, int64_t n, void* stream) {
    if (n <= 0) return;
    peer_scatter_add_kernel<<<blocks_for(n * N), 256, 0, (cudaStream_t) stream>>>(sum, rows, wk, pair, n);
    check("peer_scatter_add");
}
// moe_combine4_kernel with the expert rows as FP16 (fused::dm_f16_used(): the w16 down kernels wrote 2,560 halves a
// row, upstream 6e31946cb): the same fmaf order, the rows widened to FP32 as they load. Half the bytes of the
// layer's rows, written by the down and read once here. shared and bo must be 16-byte aligned (the float4 views).
namespace {
__global__ void moe_combine16_kernel(const uint16_t* __restrict__ Dm, const int32_t* __restrict__ slot,
                                     const float* __restrict__ w, const float4* __restrict__ shared,
                                     const float* __restrict__ sg, float4* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // float4 index
    if (i >= T * (N / 4)) return;
    const int64_t t = i / (N / 4), d = (i % (N / 4)) * 4;
    uint2 raw[K_USED];
    float ww[K_USED];
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        ww[k] = w[t * K_USED + k];
        const int64_t r = slot[t * K_USED + k];
        raw[k] = *reinterpret_cast<const uint2*>(Dm + r * N + d);
    }
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < K_USED; ++k) {
        const float a = __half2float(__ushort_as_half((unsigned short) (raw[k].x & 0xffffu))),
                    b = __half2float(__ushort_as_half((unsigned short) (raw[k].x >> 16)));
        const float c = __half2float(__ushort_as_half((unsigned short) (raw[k].y & 0xffffu))),
                    e = __half2float(__ushort_as_half((unsigned short) (raw[k].y >> 16)));
        s.x = fmaf(ww[k], a, s.x); s.y = fmaf(ww[k], b, s.y);
        s.z = fmaf(ww[k], c, s.z); s.w = fmaf(ww[k], e, s.w);
    }
    const float g = sigm(sg[t]);
    const float4 sh = shared[i];
    bo[i] = make_float4(s.x + sh.x * g, s.y + sh.y * g, s.z + sh.z * g, s.w + sh.w * g);
}
}  // namespace

void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, const float* row_sd) {
#ifndef STRATA_W_NO_COMB
    if (((reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(shared) | reinterpret_cast<uintptr_t>(bo)) & 15) == 0) {
        moe_combine4_kernel<<<blocks_for(T * (N / 4)), 256, 0, (cudaStream_t) stream>>>(
            Dm, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T, row_sd);
        check("moe_combine");
        return;
    }
#endif
    moe_combine_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T, row_sd);
    check("moe_combine");
}
void moe_combine16(const uint16_t* Dm16, const int32_t* slot, const float* w, const float* shared, const float* sg,
                   float* bo, int64_t T, void* stream) {
    if (T <= 0) return;
    moe_combine16_kernel<<<blocks_for(T * (N / 4)), 256, 0, (cudaStream_t) stream>>>(
        Dm16, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T);
    check("moe_combine16");
}

void moe_write_norm_rs(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* R,
                       const float* inj, int64_t inj_ld, const float* w_norm_next, float eps, float* rs, uint16_t* xn16, int64_t T,
                       void* stream, uint16_t* xn16_lo, int64_t ldx) {
    moe_write_norm_rs_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, reinterpret_cast<const float4*>(shared), sg, R, inj,
                                                                              inj_ld, w_norm_next, eps, rs, xn16, xn16_lo,
                                                                              ldx > 0 ? ldx : D);
    check("moe_write_norm_rs");
}
void moe16_write_norm_rs(const uint16_t* Dm16, const int32_t* slot, const float* w, const float* shared, const float* sg,
                         uint16_t* R, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps, float* rs,
                         uint16_t* xn16, int64_t T, int fmt, void* stream, uint16_t* xn16_lo, int64_t ldx) {
    if (T <= 0) return;
    const int64_t l = ldx > 0 ? ldx : D;
    if (fmt == 1)
        moe16_write_norm_rs_kernel<1><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            Dm16, slot, w, reinterpret_cast<const float4*>(shared), sg, (uint32_t*) R, inj, inj_ld, w_norm_next, eps,
            rs, xn16, xn16_lo, l);
    else
        moe16_write_norm_rs_kernel<2><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
            Dm16, slot, w, reinterpret_cast<const float4*>(shared), sg, (uint32_t*) R, inj, inj_ld, w_norm_next, eps,
            rs, xn16, xn16_lo, l);
    check("moe16_write_norm_rs");
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0) return;
    rms_rows_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, w, cols, ld, eps);
    check("rms_rows");
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const strata::kernels::RopeScaling& scaling, void* stream) {
    // The engine validates the resolved config at startup with the same rule (generate.cpp), so this only
    // fires for a caller that bypassed it; the prompt path has no error return here, so it stops the process.
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(64);   // none: the identity constants
    const strata::kernels::RopeTab rt = strata::kernels::rope_table_for(scaling);
    if (rt.cos != nullptr)
        rope_kernel<true><<<(unsigned) (T * heads), 32, 0, (cudaStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            strata::kernels::mrope_table(), rt);
    else
        rope_kernel<false><<<(unsigned) (T * heads), 32, 0, (cudaStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            strata::kernels::mrope_table(), rt);
    check("rope");
}
void rms_rope_rows(const float* in, int64_t in_ts, int64_t in_hs, float* out, int64_t out_ts, const float* w,
                   int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0,
                   const strata::kernels::RopeScaling& scaling, void* stream) {
    if (T <= 0) return;
    if (dim < 64 || dim > 256) {
        std::fprintf(stderr, "prefill rms_rope_rows: dim %lld is outside 64..256\n", (long long) dim);
        std::exit(1);
    }
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(64);   // none: the identity constants
    const strata::kernels::RopeTab rt = strata::kernels::rope_table_for(scaling);
    const int32_t* mtab = strata::kernels::mrope_table();
    const int64_t total_rows = T * heads;
    if (dim == 256) {
        const unsigned grid = (unsigned) ((total_rows + 7) / 8);
        if (rt.cos != nullptr)
            rms_rope_rows_warp_kernel<true, 256><<<grid, 256, 0, (cudaStream_t) stream>>>(
                in, in_ts, in_hs, out, out_ts, w, total_rows, heads, eps, pos0, theta_scale, k.freq_scale, k.corr_low,
                k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
        else
            rms_rope_rows_warp_kernel<false, 256><<<grid, 256, 0, (cudaStream_t) stream>>>(
                in, in_ts, in_hs, out, out_ts, w, total_rows, heads, eps, pos0, theta_scale, k.freq_scale, k.corr_low,
                k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
    } else if (dim == 128) {
        const unsigned grid = (unsigned) ((total_rows + 7) / 8);
        if (rt.cos != nullptr)
            rms_rope_rows_warp_kernel<true, 128><<<grid, 256, 0, (cudaStream_t) stream>>>(
                in, in_ts, in_hs, out, out_ts, w, total_rows, heads, eps, pos0, theta_scale, k.freq_scale, k.corr_low,
                k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
        else
            rms_rope_rows_warp_kernel<false, 128><<<grid, 256, 0, (cudaStream_t) stream>>>(
                in, in_ts, in_hs, out, out_ts, w, total_rows, heads, eps, pos0, theta_scale, k.freq_scale, k.corr_low,
                k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
    } else if (rt.cos != nullptr)
        rms_rope_rows_kernel<true><<<(unsigned) total_rows, 256, 0, (cudaStream_t) stream>>>(
            in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low,
            k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
    else
        rms_rope_rows_kernel<false><<<(unsigned) total_rows, 256, 0, (cudaStream_t) stream>>>(
            in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low,
            k.corr_high, k.ext_factor, k.attn_factor, mtab, rt);
    check("rms_rope_rows");
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    const int64_t n = CompiledQsaQueryRows::elements(T);
    split_q_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(q_full, q, n);
    check("split_q");
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ld16) {
    const int64_t n = CompiledQsaQueryRows::elements(T);
    gate_attn_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out16, n,
                                                                      CompiledQsaQueryRows::output_stride(ld16));
    check("gate_attn");
}

}  // namespace strata::prefill
