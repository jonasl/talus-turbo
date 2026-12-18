// MXFP4 dequantization, Wave32 sudot4 routed experts (1-lane/block with LDS LUT -> 1 scale FMA per 32 elems),
// fused up-projection + clamped ReLU^2 + Q8_1 quantization, and GPU-grouped MXFP4 expert GEMM
// for NemoChonk (512 experts, d_lat = 768 <-> n_ff_exp = 4096).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>

#include "talus_nemochonk_kernels.h"

namespace {

constexpr int WS = 32;
constexpr int QK_MXFP4 = 32;
constexpr int MXFP4_BLOCK_BYTES = 17;
constexpr int MAX_EXPERTS = 512;

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define TKN_MX_GFX11 1
#else
#define TKN_MX_GFX11 0
#endif

__constant__ int8_t c_mxfp4_lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

inline int last() { return static_cast<int>(hipGetLastError()); }
inline hipStream_t S(void* s) { return reinterpret_cast<hipStream_t>(s); }

__device__ __forceinline__ float warp_sum(float v) {
#if TKN_MX_GFX11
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

__device__ __forceinline__ int dot4_s8(int w, int a, int acc) {
#if TKN_MX_GFX11 || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    const int8_t* wb = reinterpret_cast<const int8_t*>(&w);
    const int8_t* ab = reinterpret_cast<const int8_t*>(&a);
    return acc + int(wb[0]) * ab[0] + int(wb[1]) * ab[1] + int(wb[2]) * ab[2] + int(wb[3]) * ab[3];
#endif
}

__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int pack4_s8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (static_cast<int>(static_cast<uint8_t>(a)))
         | (static_cast<int>(static_cast<uint8_t>(b)) << 8)
         | (static_cast<int>(static_cast<uint8_t>(c)) << 16)
         | (static_cast<int>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ float relu_clamp_sqr_f(float v, float limit) {
    if (limit > 0.0f) v = limit * tanhf(v / limit);
    return (v > 0.0f) ? (v * v) : 0.0f;
}

struct block_q8_1 {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_1) == 36, "q8_1");

__device__ __forceinline__ void warp_write_q8_1(float v, block_q8_1* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) dst->ds = __floats2half2_rn(d, 0.0f);
}

struct Mxfp4Scratch {
    block_q8_1* xq = nullptr;
    size_t xq_cap = 0;
    int32_t* grp_exp = nullptr;
    int32_t* grp_off = nullptr;
    int32_t* grp_pairs = nullptr;
    int32_t* grp_n_active = nullptr;
    size_t pairs_cap = 0;

    bool ensure(size_t need_xq_blocks, size_t need_pairs) {
        if (need_xq_blocks > 0 && (need_xq_blocks > xq_cap || !xq)) {
            const size_t alloc = (need_xq_blocks > 327680) ? need_xq_blocks : 327680;
            if (xq) (void)hipFree(xq);
            xq = nullptr; xq_cap = 0;
            if (hipMalloc(&xq, alloc * sizeof(block_q8_1)) != hipSuccess) return false;
            xq_cap = alloc;
        }
        if (!grp_exp) {
            if (hipMalloc(&grp_exp, MAX_EXPERTS * sizeof(int32_t)) != hipSuccess ||
                hipMalloc(&grp_off, (MAX_EXPERTS + 1) * sizeof(int32_t)) != hipSuccess ||
                hipMalloc(&grp_n_active, sizeof(int32_t)) != hipSuccess) {
                return false;
            }
        }
        if (need_pairs > pairs_cap || !grp_pairs) {
            const size_t alloc = (need_pairs > 8192) ? need_pairs : 8192;
            if (grp_pairs) (void)hipFree(grp_pairs);
            grp_pairs = nullptr; pairs_cap = 0;
            if (hipMalloc(&grp_pairs, alloc * sizeof(int32_t)) != hipSuccess) return false;
            pairs_cap = alloc;
        }
        return true;
    }
};

static Mxfp4Scratch g_mx_scratch;

__global__ void __launch_bounds__(256) k_mx_quantize_q8_1(const float* __restrict__ x,
                                                          block_q8_1* __restrict__ out,
                                                          int64_t n_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (ib >= n_blocks) return;
    warp_write_q8_1(x[ib * 32 + lane], out + ib, lane);
}

__global__ void k_dequant_mxfp4_f32(const uint8_t* __restrict__ src, float* __restrict__ dst,
                                    int64_t total_blocks) {
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ib >= total_blocks) return;
    const uint8_t* b = src + ib * MXFP4_BLOCK_BYTES;
    const float d = e8m0_to_fp32_half(b[0]);
    float* out = dst + ib * QK_MXFP4;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = b[1 + j];
        out[j]      = static_cast<float>(c_mxfp4_lut[q & 0x0F]) * d;
        out[j + 16] = static_cast<float>(c_mxfp4_lut[q >> 4])   * d;
    }
}

__global__ void k_dequant_mxfp4_f16(const uint8_t* __restrict__ src, __half* __restrict__ dst,
                                    int64_t total_blocks) {
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ib >= total_blocks) return;
    const uint8_t* b = src + ib * MXFP4_BLOCK_BYTES;
    const float d = e8m0_to_fp32_half(b[0]);
    __half* out = dst + ib * QK_MXFP4;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = b[1 + j];
        out[j]      = __float2half(static_cast<float>(c_mxfp4_lut[q & 0x0F]) * d);
        out[j + 16] = __float2half(static_cast<float>(c_mxfp4_lut[q >> 4])   * d);
    }
}

__global__ void __launch_bounds__(256) k_group_experts(
    const int32_t* __restrict__ ids, int n_pairs,
    int32_t* __restrict__ grp_exp, int32_t* __restrict__ grp_off,
    int32_t* __restrict__ grp_pairs, int32_t* __restrict__ grp_n_active) {
    __shared__ int32_t counts[MAX_EXPERTS];
    __shared__ int32_t write_pos[MAX_EXPERTS];

    for (int e = threadIdx.x; e < MAX_EXPERTS; e += blockDim.x) counts[e] = 0;
    __syncthreads();

    for (int i = threadIdx.x; i < n_pairs; i += blockDim.x) {
        const int e = ids[i];
        if (e >= 0 && e < MAX_EXPERTS) atomicAdd(&counts[e], 1);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int active = 0;
        int off = 0;
        for (int e = 0; e < MAX_EXPERTS; ++e) {
            const int c = counts[e];
            write_pos[e] = off;
            if (c > 0) {
                grp_exp[active] = e;
                grp_off[active] = off;
                active += 1;
                off += c;
            }
        }
        grp_off[active] = off;
        grp_n_active[0] = active;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_pairs; i += blockDim.x) {
        const int e = ids[i];
        if (e >= 0 && e < MAX_EXPERTS) {
            const int pos = atomicAdd(&write_pos[e], 1);
            grp_pairs[pos] = i;
        }
    }
}

// Helper: decode one 17-byte MXFP4 block into 4 low + 4 high int8x4 words using LDS LUT.
__device__ __forceinline__ void decode_mxfp4_block(const uint8_t* b, const int8_t* s_lut,
                                                   int w_lo[4], int w_hi[4]) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint8_t q0 = b[1 + 4 * g + 0];
        const uint8_t q1 = b[1 + 4 * g + 1];
        const uint8_t q2 = b[1 + 4 * g + 2];
        const uint8_t q3 = b[1 + 4 * g + 3];
        w_lo[g] = pack4_s8(s_lut[q0 & 0x0F], s_lut[q1 & 0x0F], s_lut[q2 & 0x0F], s_lut[q3 & 0x0F]);
        w_hi[g] = pack4_s8(s_lut[q0 >> 4],   s_lut[q1 >> 4],   s_lut[q2 >> 4],   s_lut[q3 >> 4]);
    }
}

__device__ __forceinline__ int dot_mxfp4_q8_1(const int w_lo[4], const int w_hi[4], const int* x32) {
    int sumi = 0;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        sumi = dot4_s8(w_lo[g], x32[g], sumi);
        sumi = dot4_s8(w_hi[g], x32[4 + g], sumi);
    }
    return sumi;
}

// ---- 1-lane/block Wave32 sudot4 MXFP4 x Q8_1 matvec for T = 1 (1 scale FMA per 32 elements!) ----
__global__ void __launch_bounds__(128) k_mxfp4_ids_sudot4_t1(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ ids, int k,
    const block_q8_1* __restrict__ xq, int x_per_id,
    float* __restrict__ y, int n_in, int n_out) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_mxfp4_lut[threadIdx.x];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;

    const int idx = blockIdx.y;
    const int e = ids[idx];
    const int nb = n_in / QK_MXFP4;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* row = W + static_cast<size_t>(e) * expert_bytes + static_cast<size_t>(r) * row_bytes;
    const block_q8_1* xrow = xq + static_cast<size_t>(x_per_id ? idx : (idx / k)) * nb;

    float acc = 0.0f;
    for (int ib = lane; ib < nb; ib += 32) {
        const uint8_t* b = row + static_cast<size_t>(ib) * MXFP4_BLOCK_BYTES;
        const float d = e8m0_to_fp32_half(b[0]);
        int w_lo[4], w_hi[4];
        decode_mxfp4_block(b, s_lut, w_lo, w_hi);
        const block_q8_1* xb = xrow + ib;
        const int sumi = dot_mxfp4_q8_1(w_lo, w_hi, reinterpret_cast<const int*>(xb->qs));
        acc = fmaf(d * __low2float(xb->ds), static_cast<float>(sumi), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y[static_cast<size_t>(idx) * n_out + r] = acc;
    }
}

// ---- Grouped 1-lane/block MXFP4 x Q8_1 matvec for T >= 2 ----
__global__ void __launch_bounds__(128) k_mxfp4_grouped_sudot4(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_n_active,
    int k, const block_q8_1* __restrict__ xq, int x_per_id,
    float* __restrict__ y, int n_in, int n_out) {
    const int g_idx = blockIdx.y;
    if (g_idx >= grp_n_active[0]) return;

    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_mxfp4_lut[threadIdx.x];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;

    const int e = grp_exp[g_idx];
    const int p_beg = grp_off[g_idx];
    const int p_end = grp_off[g_idx + 1];
    const int nb = n_in / QK_MXFP4;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* row = W + static_cast<size_t>(e) * expert_bytes + static_cast<size_t>(r) * row_bytes;

    for (int p0 = p_beg; p0 < p_end; p0 += 8) {
        const int pn = min(8, p_end - p0);
        int pid[8];
        int xrow_idx[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < pn) {
                const int idx = grp_pairs[p0 + c];
                pid[c] = idx;
                xrow_idx[c] = x_per_id ? idx : (idx / k);
            } else {
                pid[c] = 0;
                xrow_idx[c] = 0;
            }
        }

        if (pn == 1) {
            const block_q8_1* xrow = xq + static_cast<size_t>(xrow_idx[0]) * nb;
            float acc = 0.0f;
            for (int ib = lane; ib < nb; ib += 32) {
                const uint8_t* b = row + static_cast<size_t>(ib) * MXFP4_BLOCK_BYTES;
                const float d = e8m0_to_fp32_half(b[0]);
                int w_lo[4], w_hi[4];
                decode_mxfp4_block(b, s_lut, w_lo, w_hi);
                const block_q8_1* xb = xrow + ib;
                const int sumi = dot_mxfp4_q8_1(w_lo, w_hi, reinterpret_cast<const int*>(xb->qs));
                acc = fmaf(d * __low2float(xb->ds), static_cast<float>(sumi), acc);
            }
            acc = warp_sum(acc);
            if (lane == 0) y[static_cast<size_t>(pid[0]) * n_out + r] = acc;
        } else {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int ib = lane; ib < nb; ib += 32) {
                const uint8_t* b = row + static_cast<size_t>(ib) * MXFP4_BLOCK_BYTES;
                const float d = e8m0_to_fp32_half(b[0]);
                int w_lo[4], w_hi[4];
                decode_mxfp4_block(b, s_lut, w_lo, w_hi);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    if (c < pn) {
                        const block_q8_1* xb = xq + static_cast<size_t>(xrow_idx[c]) * nb + ib;
                        const int sumi = dot_mxfp4_q8_1(w_lo, w_hi, reinterpret_cast<const int*>(xb->qs));
                        acc[c] = fmaf(d * __low2float(xb->ds), static_cast<float>(sumi), acc[c]);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c < pn) {
                    const float v = warp_sum(acc[c]);
                    if (lane == 0) y[static_cast<size_t>(pid[c]) * n_out + r] = v;
                }
            }
        }
    }
}

// ---- Fused 1-lane/block MXFP4 up-projection + relu_clamp_sqr + direct Q8_1 output (T = 1) ----
__global__ void __launch_bounds__(256) k_mxfp4_up_relu2_q8_t1(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ ids, int k,
    const block_q8_1* __restrict__ xq, int x_per_id,
    block_q8_1* __restrict__ out_q8, int n_in, int n_out, float relu_limit) {
    __shared__ int8_t s_lut[16];
    __shared__ float s_out[32];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_mxfp4_lut[threadIdx.x];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ob = blockIdx.x;
    const int idx = blockIdx.y;
    const int e = ids[idx];
    const int nb = n_in / QK_MXFP4;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* exp_base = W + static_cast<size_t>(e) * expert_bytes;
    const block_q8_1* xrow = xq + static_cast<size_t>(x_per_id ? idx : (idx / k)) * nb;

#pragma unroll
    for (int rc = 0; rc < 4; ++rc) {
        const int r_loc = warp * 4 + rc;
        const int r = ob * 32 + r_loc;
        const uint8_t* row = exp_base + static_cast<size_t>(r) * row_bytes;
        float acc = 0.0f;
        for (int ib = lane; ib < nb; ib += 32) {
            const uint8_t* b = row + static_cast<size_t>(ib) * MXFP4_BLOCK_BYTES;
            const float d = e8m0_to_fp32_half(b[0]);
            int w_lo[4], w_hi[4];
            decode_mxfp4_block(b, s_lut, w_lo, w_hi);
            const block_q8_1* xb = xrow + ib;
            const int sumi = dot_mxfp4_q8_1(w_lo, w_hi, reinterpret_cast<const int*>(xb->qs));
            acc = fmaf(d * __low2float(xb->ds), static_cast<float>(sumi), acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) s_out[r_loc] = relu_clamp_sqr_f(acc, relu_limit);
    }
    __syncthreads();

    if (warp == 0) {
        const int nb_out = n_out >> 5;
        warp_write_q8_1(s_out[lane], out_q8 + static_cast<size_t>(idx) * nb_out + ob, lane);
    }
}

// ---- Fused Grouped 1-lane/block MXFP4 up-projection + relu_clamp_sqr + direct Q8_1 (T >= 2) ----
__global__ void __launch_bounds__(256) k_mxfp4_up_relu2_q8_grouped(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_n_active,
    int k, const block_q8_1* __restrict__ xq, int x_per_id,
    block_q8_1* __restrict__ out_q8, int n_in, int n_out, float relu_limit) {
    const int g_idx = blockIdx.y;
    if (g_idx >= grp_n_active[0]) return;

    __shared__ int8_t s_lut[16];
    __shared__ float s_out[8][32];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_mxfp4_lut[threadIdx.x];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ob = blockIdx.x;
    const int e = grp_exp[g_idx];
    const int p_beg = grp_off[g_idx];
    const int p_end = grp_off[g_idx + 1];
    const int nb = n_in / QK_MXFP4;
    const int nb_out = n_out >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* exp_base = W + static_cast<size_t>(e) * expert_bytes;

    for (int p0 = p_beg; p0 < p_end; p0 += 8) {
        const int pn = min(8, p_end - p0);
        int pid[8];
        int xrow_idx[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < pn) {
                const int idx = grp_pairs[p0 + c];
                pid[c] = idx;
                xrow_idx[c] = x_per_id ? idx : (idx / k);
            } else {
                pid[c] = 0;
                xrow_idx[c] = 0;
            }
        }

#pragma unroll
        for (int rc = 0; rc < 4; ++rc) {
            const int r_loc = warp * 4 + rc;
            const int r = ob * 32 + r_loc;
            const uint8_t* row = exp_base + static_cast<size_t>(r) * row_bytes;
            if (pn == 1) {
                const block_q8_1* xrow = xq + static_cast<size_t>(xrow_idx[0]) * nb;
                float acc = 0.0f;
                for (int ib = lane; ib < nb; ib += 32) {
                    const uint8_t* b = row + static_cast<size_t>(ib) * MXFP4_BLOCK_BYTES;
                    const float d = e8m0_to_fp32_half(b[0]);
                    int w_lo[4], w_hi[4];
                    decode_mxfp4_block(b, s_lut, w_lo, w_hi);
                    const block_q8_1* xb = xrow + ib;
                    const int sumi = dot_mxfp4_q8_1(w_lo, w_hi, reinterpret_cast<const int*>(xb->qs));
                    acc = fmaf(d * __low2float(xb->ds), static_cast<float>(sumi), acc);
                }
                acc = warp_sum(acc);
                if (lane == 0) s_out[0][r_loc] = relu_clamp_sqr_f(acc, relu_limit);
            } else {
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (int ib = lane; ib < nb; ib += 32) {
                    const uint8_t* b = row + static_cast<size_t>(ib) * MXFP4_BLOCK_BYTES;
                    const float d = e8m0_to_fp32_half(b[0]);
                    int w_lo[4], w_hi[4];
                    decode_mxfp4_block(b, s_lut, w_lo, w_hi);
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        if (c < pn) {
                            const block_q8_1* xb = xq + static_cast<size_t>(xrow_idx[c]) * nb + ib;
                            const int sumi = dot_mxfp4_q8_1(w_lo, w_hi, reinterpret_cast<const int*>(xb->qs));
                            acc[c] = fmaf(d * __low2float(xb->ds), static_cast<float>(sumi), acc[c]);
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    if (c < pn) {
                        const float v = warp_sum(acc[c]);
                        if (lane == 0) s_out[c][r_loc] = relu_clamp_sqr_f(v, relu_limit);
                    }
                }
            }
        }
        __syncthreads();

        if (warp < pn) {
            warp_write_q8_1(s_out[warp][lane],
                            out_q8 + static_cast<size_t>(pid[warp]) * nb_out + ob, lane);
        }
        __syncthreads();
    }
}

}  // namespace

extern "C" {

int tkn_mxfp4_prepare_internal(int max_pairs) {
    return g_mx_scratch.ensure(0, static_cast<size_t>(max_pairs > 0 ? max_pairs : 256))
        ? 0 : static_cast<int>(hipErrorOutOfMemory);
}

int tkn_dequant_mxfp4_f32(const void* src, float* dst, int n_rows, int n_cols, void* stream) {
    if (n_rows <= 0 || n_cols <= 0) return 0;
    if ((n_cols % QK_MXFP4) != 0) return static_cast<int>(hipErrorInvalidValue);
    const int64_t total_blocks = static_cast<int64_t>(n_rows) * (n_cols / QK_MXFP4);
    k_dequant_mxfp4_f32<<<(total_blocks + 255) / 256, 256, 0, S(stream)>>>(
        static_cast<const uint8_t*>(src), dst, total_blocks);
    return last();
}

int tkn_dequant_mxfp4_f16(const void* src, void* dst_f16, int n_rows, int n_cols, void* stream) {
    if (n_rows <= 0 || n_cols <= 0) return 0;
    if ((n_cols % QK_MXFP4) != 0) return static_cast<int>(hipErrorInvalidValue);
    const int64_t total_blocks = static_cast<int64_t>(n_rows) * (n_cols / QK_MXFP4);
    k_dequant_mxfp4_f16<<<(total_blocks + 255) / 256, 256, 0, S(stream)>>>(
        static_cast<const uint8_t*>(src), static_cast<__half*>(dst_f16), total_blocks);
    return last();
}

int tkn_mxfp4_ids_matvec_q8(const void* W, size_t expert_bytes, const int32_t* ids,
                            int T, int k, const void* x_q8, int x_per_id,
                            float* y, int n_in, int n_out, void* stream) {
    if (T <= 0 || k <= 0 || n_in <= 0 || n_out <= 0) return 0;
    if ((n_in % QK_MXFP4) != 0) return static_cast<int>(hipErrorInvalidValue);

    const auto* xq = static_cast<const block_q8_1*>(x_q8);
    if (T == 1) {
        const dim3 grid((n_out + 3) / 4, k, 1);
        k_mxfp4_ids_sudot4_t1<<<grid, 128, 0, S(stream)>>>(
            static_cast<const uint8_t*>(W), expert_bytes, ids, k,
            xq, x_per_id, y, n_in, n_out);
        return last();
    }

    const int n_pairs = T * k;
    if (!g_mx_scratch.ensure(0, static_cast<size_t>(n_pairs))) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    k_group_experts<<<1, 256, 0, S(stream)>>>(
        ids, n_pairs, g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
        g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active);
    const int max_y = (n_pairs < MAX_EXPERTS) ? n_pairs : MAX_EXPERTS;
    const dim3 grid((n_out + 3) / 4, max_y, 1);
    k_mxfp4_grouped_sudot4<<<grid, 128, 0, S(stream)>>>(
        static_cast<const uint8_t*>(W), expert_bytes,
        g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
        g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
        k, xq, x_per_id, y, n_in, n_out);
    return last();
}

int tkn_mxfp4_ids_matvec(const void* W, size_t expert_bytes, const int32_t* ids,
                         int T, int k, const float* x, int x_per_id,
                         float* y, int n_in, int n_out, void* stream) {
    if (T <= 0 || k <= 0 || n_in <= 0 || n_out <= 0) return 0;
    if ((n_in % QK_MXFP4) != 0) return static_cast<int>(hipErrorInvalidValue);

    const int n_pairs = T * k;
    const int x_rows = x_per_id ? n_pairs : T;
    const int64_t x_blocks = static_cast<int64_t>(x_rows) * (n_in / QK_MXFP4);
    if (!g_mx_scratch.ensure(static_cast<size_t>(x_blocks), static_cast<size_t>(n_pairs))) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    k_mx_quantize_q8_1<<<(x_blocks + 7) / 8, 256, 0, S(stream)>>>(x, g_mx_scratch.xq, x_blocks);
    return tkn_mxfp4_ids_matvec_q8(W, expert_bytes, ids, T, k, g_mx_scratch.xq, x_per_id, y, n_in, n_out, stream);
}

int tkn_mxfp4_up_relu2_q8(const void* W, size_t expert_bytes, const int32_t* ids,
                          int T, int k, const void* x_q8, int x_per_id,
                          void* out_q8, int n_in, int n_out, float relu_limit, void* stream) {
    if (T <= 0 || k <= 0 || n_in <= 0 || n_out <= 0) return 0;
    if ((n_in % QK_MXFP4) != 0 || (n_out % 32) != 0) return static_cast<int>(hipErrorInvalidValue);

    const auto* xq = static_cast<const block_q8_1*>(x_q8);
    auto* yq = static_cast<block_q8_1*>(out_q8);
    if (T == 1) {
        const dim3 grid(n_out / 32, k, 1);
        k_mxfp4_up_relu2_q8_t1<<<grid, 256, 0, S(stream)>>>(
            static_cast<const uint8_t*>(W), expert_bytes, ids, k,
            xq, x_per_id, yq, n_in, n_out, relu_limit);
        return last();
    }

    const int n_pairs = T * k;
    if (!g_mx_scratch.ensure(0, static_cast<size_t>(n_pairs))) {
        return static_cast<int>(hipErrorOutOfMemory);
    }
    k_group_experts<<<1, 256, 0, S(stream)>>>(
        ids, n_pairs, g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
        g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active);
    const int max_y = (n_pairs < MAX_EXPERTS) ? n_pairs : MAX_EXPERTS;
    const dim3 grid(n_out / 32, max_y, 1);
    k_mxfp4_up_relu2_q8_grouped<<<grid, 256, 0, S(stream)>>>(
        static_cast<const uint8_t*>(W), expert_bytes,
        g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
        g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
        k, xq, x_per_id, yq, n_in, n_out, relu_limit);
    return last();
}

}  // extern "C"
