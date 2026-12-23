// MXFP4 dequantization, Wave32 sudot4 routed experts (1-lane/block with LDS LUT -> 1 scale FMA per 32 elems),
// fused up-projection + clamped ReLU^2 + Q8_1 quantization, and GPU-grouped MXFP4 expert GEMM
// for NemoChonk (512 experts, d_lat = 768 <-> n_ff_exp = 4096).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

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

// Exact iu8 WMMA toggle for grouped MXFP4 routed MoE prefill (-1 = read TALUS_NEMOCHONK_MXFP4_I8 once).
std::atomic<int> g_mxfp4_i8{-1};

inline bool mxfp4_i8_enabled() {
    int v = g_mxfp4_i8.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* env = std::getenv("TALUS_NEMOCHONK_MXFP4_I8");
        v = (env && env[0] != '\0' && std::atoi(env) != 0) ? 1 : 0;
        int expected = -1;
        if (!g_mxfp4_i8.compare_exchange_strong(expected, v, std::memory_order_relaxed)) {
            v = expected;
        }
    }
    return v != 0;
}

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
    const float s = d * warp_sum(static_cast<float>(q));
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) dst->ds = __floats2half2_rn(d, s);
}

struct Mxfp4Scratch {
    block_q8_1* xq = nullptr;
    size_t xq_cap = 0;
    uint16_t* x_bf16 = nullptr;
    size_t x_bf16_cap = 0;
    int32_t* grp_exp = nullptr;
    int32_t* grp_off = nullptr;
    int32_t* grp_pairs = nullptr;
    int32_t* grp_n_active = nullptr;
    size_t pairs_cap = 0;

    bool ensure_bf16(size_t need_elems) {
        if (need_elems <= x_bf16_cap && x_bf16) return true;
        const size_t alloc = (need_elems > (4096ULL * 1024ULL)) ? need_elems : (4096ULL * 1024ULL);
        if (x_bf16) (void)hipFree(x_bf16);
        x_bf16 = nullptr; x_bf16_cap = 0;
        if (hipMalloc(&x_bf16, alloc * sizeof(uint16_t)) != hipSuccess) return false;
        x_bf16_cap = alloc;
        return true;
    }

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
            // Pre-size >= 65536 pairs (256 KiB, covers T=4096 x k=10) so HIP graphs never see a realloc!
            const size_t alloc = (need_pairs > 65536) ? need_pairs : 65536;
            if (grp_pairs) (void)hipFree(grp_pairs);
            grp_pairs = nullptr; pairs_cap = 0;
            if (hipMalloc(&grp_pairs, alloc * sizeof(int32_t)) != hipSuccess) return false;
            pairs_cap = alloc;
        }
        return true;
    }
};

static Mxfp4Scratch g_mx_scratch;

__global__ void __launch_bounds__(256) k_mx_q8_1_to_bf16(
    const block_q8_1* __restrict__ src, uint16_t* __restrict__ dst, int64_t n_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (ib >= n_blocks) return;
    const block_q8_1* b = src + ib;
    const float d = __low2float(b->ds);
    const uint32_t u = __float_as_uint(d * static_cast<float>(b->qs[lane]));
    dst[ib * 32 + lane] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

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
                xrow_idx[c] = (x_per_id == 2) ? (p0 + c) : (x_per_id ? idx : (idx / k));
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
                pid[c] = (x_per_id == 2) ? (p0 + c) : idx;
                xrow_idx[c] = (x_per_id == 1) ? idx : (idx / k);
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

using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = __float_as_uint(v);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Bit-exact MXFP4 -> packed BF16x2 decode with zero LDS LUT lookups (pure VALU!).
// e2m1*2 magnitudes for m=0..7 are {0,1,2,3,4,6,8,12} == hex nibbles of 0xC8643210u.
__device__ __forceinline__ uint32_t mxfp4_nibble_to_fp32_bits(uint32_t nib, float d) {
    const uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    return __float_as_uint(d * static_cast<float>(mag)) | ((nib & 8u) << 28);
}

// Extract 17 bytes (block kb) from a uint32-packed LDS row using ONLY 5 aligned uint32 loads (zero ds_load_u8!).
__device__ __forceinline__ void unpack_mxfp4_block_5w(
    const uint32_t* w, int byte_off, uint8_t& e_byte, uint32_t q[4]) {
    const int wi = byte_off >> 2;
    const int sh = (byte_off & 3) << 3;
    const uint32_t w0 = w[wi + 0];
    const uint32_t w1 = w[wi + 1];
    const uint32_t w2 = w[wi + 2];
    const uint32_t w3 = w[wi + 3];
    const uint32_t w4 = w[wi + 4];
    if (sh == 0) {
        e_byte = static_cast<uint8_t>(w0 & 0xFFu);
        q[0] = (w0 >> 8) | (w1 << 24);
        q[1] = (w1 >> 8) | (w2 << 24);
        q[2] = (w2 >> 8) | (w3 << 24);
        q[3] = (w3 >> 8) | (w4 << 24);
    } else if (sh == 8) {
        e_byte = static_cast<uint8_t>((w0 >> 8) & 0xFFu);
        q[0] = (w0 >> 16) | (w1 << 16);
        q[1] = (w1 >> 16) | (w2 << 16);
        q[2] = (w2 >> 16) | (w3 << 16);
        q[3] = (w3 >> 16) | (w4 << 16);
    } else if (sh == 16) {
        e_byte = static_cast<uint8_t>((w0 >> 16) & 0xFFu);
        q[0] = (w0 >> 24) | (w1 << 8);
        q[1] = (w1 >> 24) | (w2 << 8);
        q[2] = (w2 >> 24) | (w3 << 8);
        q[3] = (w3 >> 24) | (w4 << 8);
    } else {
        e_byte = static_cast<uint8_t>(w0 >> 24);
        q[0] = w1;
        q[1] = w2;
        q[2] = w3;
        q[3] = w4;
    }
}

// Decode EITHER low nibbles (is_hi=false) OR high nibbles (is_hi=true) of 16 packed bytes into packed BF16x2 (8 uint32).
// Splitting lo and hi halves cuts live VGPRs in half (~153 -> ~92 VGPRs) for higher Wave32 occupancy!
template <bool IS_HI>
__device__ __forceinline__ void decode_mxfp4_half_bf16(
    float d, const uint32_t q[4], u32x8& own) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = q[i];
        const uint32_t n0 = IS_HI ? ((w >> 4)  & 0xFu) : (w        & 0xFu);
        const uint32_t n1 = IS_HI ? ((w >> 12) & 0xFu) : ((w >> 8)  & 0xFu);
        const uint32_t n2 = IS_HI ? ((w >> 20) & 0xFu) : ((w >> 16) & 0xFu);
        const uint32_t n3 = IS_HI ? ((w >> 28) & 0xFu) : ((w >> 24) & 0xFu);
        const uint32_t f0 = mxfp4_nibble_to_fp32_bits(n0, d);
        const uint32_t f1 = mxfp4_nibble_to_fp32_bits(n1, d);
        const uint32_t f2 = mxfp4_nibble_to_fp32_bits(n2, d);
        const uint32_t f3 = mxfp4_nibble_to_fp32_bits(n3, d);
        own[2 * i + 0] = (f0 >> 16) | (f1 & 0xFFFF0000u);
        own[2 * i + 1] = (f2 >> 16) | (f3 & 0xFFFF0000u);
    }
}

// Coalesced load of 32 rows x 4 MXFP4 blocks (68 bytes = 17 uint32/row) into LDS s_w[32][17].
// Lanes 0..15 load 64 bytes (1 full cache line!) of row 2*i; lanes 16..31 load 64 bytes of row 2*i+1!
// Stride 17 uint32 is odd -> ZERO LDS bank conflicts when 32 lanes read s_w[lane][*] in parallel!
__device__ __forceinline__ void load_32x4blk_mxfp4_coalesced(
    const uint8_t* exp_base, int row0, int n_out, size_t row_bytes, int blk0,
    int lane, uint32_t s_w[32][17]) {
    const int half = lane >> 4;   // 0 or 1
    const int l16 = lane & 15;    // 0..15 (uint32 word within first 64 bytes)
    const size_t byte_off = static_cast<size_t>(blk0) * MXFP4_BLOCK_BYTES;
#pragma unroll
    for (int r2 = 0; r2 < 32; r2 += 2) {
        const int r = r2 + half;
        const int gr = row0 + r;
        if (gr < n_out) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                exp_base + static_cast<size_t>(gr) * row_bytes + byte_off);
            s_w[r][l16] = src[l16];
        } else {
            s_w[r][l16] = 0u;
        }
    }
    const int gr = row0 + lane;
    if (gr < n_out) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(
            exp_base + static_cast<size_t>(gr) * row_bytes + byte_off);
        s_w[lane][16] = src[16];
    } else {
        s_w[lane][16] = 0u;
    }
}

__device__ __forceinline__ void exchange_32rows_bf16(
    const u32x8& own, int hi, bf16x16& A0, bf16x16& A1) {
    u32x8 a0, a1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t pt = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
            static_cast<int>(own[j]), static_cast<int>(own[j]), 0x76543210, 0xfedcba98, false, false));
        a0[j] = hi ? pt : own[j];
        a1[j] = hi ? own[j] : pt;
    }
    A0 = __builtin_bit_cast(bf16x16, a0);
    A1 = __builtin_bit_cast(bf16x16, a1);
}

// Direct Wave32 BF16 WMMA grouped MXFP4 x Q8_1 matmul (moe_w16 style, 256 rows/CTA x 32 tokens/tile, K=128 coalesced!).
// Grid: (n_out / 256, max_active). Block: 256 threads = 8 waves (3 CTAs/expert for n_out=768!).
// Uses 5-word LDS unpack + split lo/hi decode to keep VGPRs low and 0 LDS byte loads.
__global__ void __launch_bounds__(256) k_mxfp4_grouped_wmma_down(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_n_active,
    int k, const block_q8_1* __restrict__ xq, int x_per_id,
    float* __restrict__ y, int n_in, int n_out) {
#if TKN_MX_GFX11
    const int g_idx = blockIdx.y;
    if (g_idx >= grp_n_active[0]) return;

    constexpr int ASTR = 136;  // 128 bf16 (4 blocks) + 8 pad
    __shared__ __attribute__((aligned(16))) uint16_t s_x[32][ASTR];  // 8.5 KiB
    __shared__ union {
        uint32_t s_w[8][32][17];                                      // 17.0 KiB (odd stride -> 0 bank conflicts)
        float s_out[8][16][32];                                       // 16.0 KiB (coalesced output staging)
    } smem_w;
    __shared__ int s_pid[32];
    __shared__ int s_xrow[32];

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int row0 = (blockIdx.x * 8 + wv) * 32;  // 32 rows/wave -> 256 rows/CTA
    const int e = grp_exp[g_idx];
    const int p_beg = grp_off[g_idx];
    const int p_end = grp_off[g_idx + 1];
    const int nb = n_in / QK_MXFP4;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* exp_base = W + static_cast<size_t>(e) * expert_bytes;

    for (int p0 = p_beg; p0 < p_end; p0 += 32) {
        const int pn = min(32, p_end - p0);
        const bool has_t1 = (pn > 16);
        if (tid < 32) {
            if (tid < pn) {
                const int idx = grp_pairs[p0 + tid];
                s_pid[tid] = idx;
                s_xrow[tid] = (x_per_id == 2) ? (p0 + tid) : (x_per_id ? idx : (idx / k));
            } else {
                s_pid[tid] = 0;
                s_xrow[tid] = 0;
            }
        }
        __syncthreads();

        f32x8 acc00 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc10 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc01 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc11 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int blk0 = 0; blk0 < nb; blk0 += 4) {
#pragma unroll
            for (int c_base = 0; c_base < 32; c_base += 8) {
                const int sc = c_base + wv;
                if (sc < pn) {
                    const block_q8_1* xbase = xq + static_cast<size_t>(s_xrow[sc]) * nb + blk0;
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        const float xd = __low2float(xbase[kb].ds);
                        s_x[sc][kb * 32 + lane] = f32_to_bf16_rn(xd * static_cast<float>(xbase[kb].qs[lane]));
                    }
                } else {
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        s_x[sc][kb * 32 + lane] = 0u;
                    }
                }
            }
            load_32x4blk_mxfp4_coalesced(exp_base, row0, n_out, row_bytes, blk0, lane, smem_w.s_w[wv]);
            __syncthreads();

#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint8_t eb;
                uint32_t q[4];
                unpack_mxfp4_block_5w(smem_w.s_w[wv][lane], kb * MXFP4_BLOCK_BYTES, eb, q);
                const float d = e8m0_to_fp32_half(eb);

                {
                    u32x8 own;
                    decode_mxfp4_half_bf16<false>(d, q, own);
                    bf16x16 A0, A1;
                    exchange_32rows_bf16(own, hi, A0, A1);
                    const bf16x16 B0 = *reinterpret_cast<const bf16x16*>(&s_x[l16][kb * 32]);
                    acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B0, acc00);
                    acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B0, acc10);
                    if (has_t1) {
                        const bf16x16 B1 = *reinterpret_cast<const bf16x16*>(&s_x[16 + l16][kb * 32]);
                        acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B1, acc01);
                        acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B1, acc11);
                    }
                }
                {
                    u32x8 own;
                    decode_mxfp4_half_bf16<true>(d, q, own);
                    bf16x16 A0, A1;
                    exchange_32rows_bf16(own, hi, A0, A1);
                    const bf16x16 B0 = *reinterpret_cast<const bf16x16*>(&s_x[l16][kb * 32 + 16]);
                    acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B0, acc00);
                    acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B0, acc10);
                    if (has_t1) {
                        const bf16x16 B1 = *reinterpret_cast<const bf16x16*>(&s_x[16 + l16][kb * 32 + 16]);
                        acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B1, acc01);
                        acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B1, acc11);
                    }
                }
            }
            __syncthreads();
        }

        auto store_tile = [&](int t_off, int cnt, const f32x8& a0, const f32x8& a1) {
            if (l16 < cnt) {
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    smem_w.s_out[wv][l16][2 * kk + hi]      = a0[kk];
                    smem_w.s_out[wv][l16][16 + 2 * kk + hi] = a1[kk];
                }
            }
            __builtin_amdgcn_wave_barrier();
            const int gr = row0 + lane;
            if (gr < n_out) {
                for (int c_i = 0; c_i < cnt; ++c_i) {
                    y[static_cast<size_t>(s_pid[t_off + c_i]) * n_out + gr] = smem_w.s_out[wv][c_i][lane];
                }
            }
            __builtin_amdgcn_wave_barrier();
        };
        store_tile(0, min(16, pn), acc00, acc10);
        if (has_t1) store_tile(16, pn - 16, acc01, acc11);
        __syncthreads();
    }
#else
    (void)W; (void)expert_bytes; (void)grp_exp; (void)grp_off; (void)grp_pairs;
    (void)grp_n_active; (void)k; (void)xq; (void)x_per_id; (void)y; (void)n_in; (void)n_out;
#endif
}

// Direct Wave32 BF16 WMMA fused MXFP4 up-projection + relu_clamp_sqr + Q8_1 quantization (256 rows/CTA, direct L1-resident load!).
// Grid: (n_out / 256, max_active). Block: 256 threads = 8 waves (8 exact Q8_1 output blocks x 32 routed tokens/tile!).
// For up (n_in=768, row_bytes=408B), 32 rows = 13 KiB fits directly in L1D without LDS weight staging,
// and unioning s_out[8][16][32] (16 KiB) with s_x[32][136] (8.5 KiB) gives 16 KiB total LDS -> 3 CTAs/CU!
__global__ void __launch_bounds__(256) k_mxfp4_grouped_wmma_up_relu2_q8(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_n_active,
    int k, const block_q8_1* __restrict__ xq, int x_per_id,
    block_q8_1* __restrict__ out_q8, int n_in, int n_out, float relu_limit) {
#if TKN_MX_GFX11
    const int g_idx = blockIdx.y;
    if (g_idx >= grp_n_active[0]) return;

    constexpr int ASTR = 136;
    __shared__ union {
        __attribute__((aligned(16))) uint16_t s_x[32][ASTR];  // 8.5 KiB
        float s_out[8][16][32];                               // 16.0 KiB (half-batch of 16 tokens at a time!)
    } smem;
    __shared__ int s_pid[32];
    __shared__ int s_xrow[32];

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int ob = blockIdx.x * 8 + wv;
    const int row0 = ob * 32;
    const int my_row = row0 + lane;
    const int e = grp_exp[g_idx];
    const int p_beg = grp_off[g_idx];
    const int p_end = grp_off[g_idx + 1];
    const int nb = n_in / QK_MXFP4;
    const int nb_out = n_out >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* wrow = W + static_cast<size_t>(e) * expert_bytes + static_cast<size_t>(my_row) * row_bytes;

    for (int p0 = p_beg; p0 < p_end; p0 += 32) {
        const int pn = min(32, p_end - p0);
        const bool has_t1 = (pn > 16);
        if (tid < 32) {
            if (tid < pn) {
                const int idx = grp_pairs[p0 + tid];
                s_pid[tid] = (x_per_id == 2) ? (p0 + tid) : idx;
                s_xrow[tid] = (x_per_id == 1) ? idx : (idx / k);
            } else {
                s_pid[tid] = 0;
                s_xrow[tid] = 0;
            }
        }
        __syncthreads();

        f32x8 acc00 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc10 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc01 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc11 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int blk0 = 0; blk0 < nb; blk0 += 4) {
#pragma unroll
            for (int c_base = 0; c_base < 32; c_base += 8) {
                const int sc = c_base + wv;
                if (sc < pn) {
                    const block_q8_1* xbase = xq + static_cast<size_t>(s_xrow[sc]) * nb + blk0;
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        const float xd = __low2float(xbase[kb].ds);
                        smem.s_x[sc][kb * 32 + lane] = f32_to_bf16_rn(xd * static_cast<float>(xbase[kb].qs[lane]));
                    }
                } else {
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        smem.s_x[sc][kb * 32 + lane] = 0u;
                    }
                }
            }
            __syncthreads();

            // Load 4 MXFP4 blocks (68 bytes = 17 uint32, 4-byte aligned!) directly from L1-resident wrow
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
                wrow + static_cast<size_t>(blk0) * MXFP4_BLOCK_BYTES);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint8_t eb;
                uint32_t q[4];
                unpack_mxfp4_block_5w(w32, kb * MXFP4_BLOCK_BYTES, eb, q);
                const float d = e8m0_to_fp32_half(eb);

                {
                    u32x8 own;
                    decode_mxfp4_half_bf16<false>(d, q, own);
                    bf16x16 A0, A1;
                    exchange_32rows_bf16(own, hi, A0, A1);
                    const bf16x16 B0 = *reinterpret_cast<const bf16x16*>(&smem.s_x[l16][kb * 32]);
                    acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B0, acc00);
                    acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B0, acc10);
                    if (has_t1) {
                        const bf16x16 B1 = *reinterpret_cast<const bf16x16*>(&smem.s_x[16 + l16][kb * 32]);
                        acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B1, acc01);
                        acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B1, acc11);
                    }
                }
                {
                    u32x8 own;
                    decode_mxfp4_half_bf16<true>(d, q, own);
                    bf16x16 A0, A1;
                    exchange_32rows_bf16(own, hi, A0, A1);
                    const bf16x16 B0 = *reinterpret_cast<const bf16x16*>(&smem.s_x[l16][kb * 32 + 16]);
                    acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B0, acc00);
                    acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B0, acc10);
                    if (has_t1) {
                        const bf16x16 B1 = *reinterpret_cast<const bf16x16*>(&smem.s_x[16 + l16][kb * 32 + 16]);
                        acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B1, acc01);
                        acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B1, acc11);
                    }
                }
            }
            __syncthreads();
        }

        // First 16 tokens -> smem.s_out[wv][0..pn0-1][0..31]
        const int pn0 = min(16, pn);
        if (l16 < pn0) {
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                smem.s_out[wv][l16][2 * kk + hi]      = relu_clamp_sqr_f(acc00[kk], relu_limit);
                smem.s_out[wv][l16][16 + 2 * kk + hi] = relu_clamp_sqr_f(acc10[kk], relu_limit);
            }
        }
        __builtin_amdgcn_wave_barrier();
        for (int c_i = 0; c_i < pn0; ++c_i) {
            warp_write_q8_1(smem.s_out[wv][c_i][lane],
                            out_q8 + static_cast<size_t>(s_pid[c_i]) * nb_out + ob, lane);
        }
        if (has_t1) {
            const int pn1 = pn - 16;
            __builtin_amdgcn_wave_barrier();
            if (l16 < pn1) {
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    smem.s_out[wv][l16][2 * kk + hi]      = relu_clamp_sqr_f(acc01[kk], relu_limit);
                    smem.s_out[wv][l16][16 + 2 * kk + hi] = relu_clamp_sqr_f(acc11[kk], relu_limit);
                }
            }
            __builtin_amdgcn_wave_barrier();
            for (int c_i = 0; c_i < pn1; ++c_i) {
                warp_write_q8_1(smem.s_out[wv][c_i][lane],
                                out_q8 + static_cast<size_t>(s_pid[16 + c_i]) * nb_out + ob, lane);
            }
        }
        __syncthreads();
    }
#else
    (void)W; (void)expert_bytes; (void)grp_exp; (void)grp_off; (void)grp_pairs;
    (void)grp_n_active; (void)k; (void)xq; (void)x_per_id; (void)out_q8;
    (void)n_in; (void)n_out; (void)relu_limit;
#endif
}

// 64-token single-pass Wave32 BF16 WMMA grouped MXFP4 x Q8_1 matmul for T >= 1536 (chunk=2048/4096).
// At T=2048 (512 experts, k=10), mean tokens/expert = 40 -> 99% of experts run in ONE pass over W!
// Uses 2-block s_x[64][72] (9.2 KiB) + 4-block coalesced s_w[8][32][17] (17.0 KiB) = 26.2 KiB LDS (2 CTAs/CU).
__global__ void __launch_bounds__(256) k_mxfp4_grouped_wmma_down_m64(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_n_active,
    int k, const block_q8_1* __restrict__ xq, int x_per_id,
    float* __restrict__ y, int n_in, int n_out) {
#if TKN_MX_GFX11
    const int g_idx = blockIdx.y;
    if (g_idx >= grp_n_active[0]) return;

    constexpr int ASTR = 72;  // 64 bf16 (2 blocks) + 8 pad
    __shared__ __attribute__((aligned(16))) uint16_t s_x[64][ASTR];  //  9.2 KiB
    __shared__ union {
        uint32_t s_w[8][32][17];                                      // 17.0 KiB
        float s_out[8][16][32];                                       // 16.0 KiB (coalesced output staging)
    } smem_w;
    __shared__ int s_pid[64];
    __shared__ int s_xrow[64];

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int row0 = (blockIdx.x * 8 + wv) * 32;
    const int e = grp_exp[g_idx];
    const int p_beg = grp_off[g_idx];
    const int p_end = grp_off[g_idx + 1];
    const int nb = n_in / QK_MXFP4;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* exp_base = W + static_cast<size_t>(e) * expert_bytes;

    for (int p0 = p_beg; p0 < p_end; p0 += 64) {
        const int pn = min(64, p_end - p0);
        const bool has_t1 = (pn > 16);
        const bool has_t2 = (pn > 32);
        const bool has_t3 = (pn > 48);
        if (tid < 64) {
            if (tid < pn) {
                const int idx = grp_pairs[p0 + tid];
                s_pid[tid] = idx;
                s_xrow[tid] = (x_per_id == 2) ? (p0 + tid) : (x_per_id ? idx : (idx / k));
            } else {
                s_pid[tid] = 0;
                s_xrow[tid] = 0;
            }
        }
        __syncthreads();

        f32x8 acc00 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc10 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc01 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc11 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc02 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc12 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc03 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc13 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int blk0 = 0; blk0 < nb; blk0 += 4) {
            load_32x4blk_mxfp4_coalesced(exp_base, row0, n_out, row_bytes, blk0, lane, smem_w.s_w[wv]);
#pragma unroll
            for (int half_k = 0; half_k < 2; ++half_k) {
                const int bk_off = blk0 + half_k * 2;
#pragma unroll
                for (int c_base = 0; c_base < 64; c_base += 8) {
                    const int sc = c_base + wv;
                    if (sc < pn) {
                        const block_q8_1* xbase = xq + static_cast<size_t>(s_xrow[sc]) * nb + bk_off;
                        const float xd0 = __low2float(xbase[0].ds);
                        const float xd1 = __low2float(xbase[1].ds);
                        s_x[sc][lane]      = f32_to_bf16_rn(xd0 * static_cast<float>(xbase[0].qs[lane]));
                        s_x[sc][32 + lane] = f32_to_bf16_rn(xd1 * static_cast<float>(xbase[1].qs[lane]));
                    } else {
                        s_x[sc][lane]      = 0u;
                        s_x[sc][32 + lane] = 0u;
                    }
                }
                __syncthreads();

#pragma unroll
                for (int kbi = 0; kbi < 2; ++kbi) {
                    const int kb = half_k * 2 + kbi;
                    uint8_t eb;
                    uint32_t q[4];
                    unpack_mxfp4_block_5w(smem_w.s_w[wv][lane], kb * MXFP4_BLOCK_BYTES, eb, q);
                    const float d = e8m0_to_fp32_half(eb);
                    {
                        u32x8 own;
                        decode_mxfp4_half_bf16<false>(d, q, own);
                        bf16x16 A0, A1;
                        exchange_32rows_bf16(own, hi, A0, A1);
                        const bf16x16 B0 = *reinterpret_cast<const bf16x16*>(&s_x[l16][kbi * 32]);
                        acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B0, acc00);
                        acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B0, acc10);
                        if (has_t1) {
                            const bf16x16 B1 = *reinterpret_cast<const bf16x16*>(&s_x[16 + l16][kbi * 32]);
                            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B1, acc01);
                            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B1, acc11);
                        }
                        if (has_t2) {
                            const bf16x16 B2 = *reinterpret_cast<const bf16x16*>(&s_x[32 + l16][kbi * 32]);
                            acc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B2, acc02);
                            acc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B2, acc12);
                        }
                        if (has_t3) {
                            const bf16x16 B3 = *reinterpret_cast<const bf16x16*>(&s_x[48 + l16][kbi * 32]);
                            acc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B3, acc03);
                            acc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B3, acc13);
                        }
                    }
                    {
                        u32x8 own;
                        decode_mxfp4_half_bf16<true>(d, q, own);
                        bf16x16 A0, A1;
                        exchange_32rows_bf16(own, hi, A0, A1);
                        const bf16x16 B0 = *reinterpret_cast<const bf16x16*>(&s_x[l16][kbi * 32 + 16]);
                        acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B0, acc00);
                        acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B0, acc10);
                        if (has_t1) {
                            const bf16x16 B1 = *reinterpret_cast<const bf16x16*>(&s_x[16 + l16][kbi * 32 + 16]);
                            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B1, acc01);
                            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B1, acc11);
                        }
                        if (has_t2) {
                            const bf16x16 B2 = *reinterpret_cast<const bf16x16*>(&s_x[32 + l16][kbi * 32 + 16]);
                            acc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B2, acc02);
                            acc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B2, acc12);
                        }
                        if (has_t3) {
                            const bf16x16 B3 = *reinterpret_cast<const bf16x16*>(&s_x[48 + l16][kbi * 32 + 16]);
                            acc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B3, acc03);
                            acc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B3, acc13);
                        }
                    }
                }
                __syncthreads();
            }
        }

        auto store_tile = [&](int t_off, int cnt, const f32x8& a0, const f32x8& a1) {
            if (l16 < cnt) {
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    smem_w.s_out[wv][l16][2 * kk + hi]      = a0[kk];
                    smem_w.s_out[wv][l16][16 + 2 * kk + hi] = a1[kk];
                }
            }
            __builtin_amdgcn_wave_barrier();
            const int gr = row0 + lane;
            if (gr < n_out) {
                for (int c_i = 0; c_i < cnt; ++c_i) {
                    y[static_cast<size_t>(s_pid[t_off + c_i]) * n_out + gr] = smem_w.s_out[wv][c_i][lane];
                }
            }
            __builtin_amdgcn_wave_barrier();
        };
        store_tile(0, min(16, pn), acc00, acc10);
        if (has_t1) store_tile(16, min(16, pn - 16), acc01, acc11);
        if (has_t2) store_tile(32, min(16, pn - 32), acc02, acc12);
        if (has_t3) store_tile(48, pn - 48, acc03, acc13);
        __syncthreads();
    }
#else
    (void)W; (void)expert_bytes; (void)grp_exp; (void)grp_off; (void)grp_pairs;
    (void)grp_n_active; (void)k; (void)xq; (void)x_per_id; (void)y; (void)n_in; (void)n_out;
#endif
}

// Coalesced load of 16 rows x 4 MXFP4 blocks (68 bytes = 17 uint32/row) into LDS s_w[16][17].
__device__ __forceinline__ void load_16x4blk_mxfp4_coalesced(
    const uint8_t* exp_base, int row0, int n_out, size_t row_bytes, int blk0,
    int lane, uint32_t s_w[16][17]) {
    const int half = lane >> 4;   // 0 or 1
    const int l16 = lane & 15;    // 0..15 (uint32 word within first 64 bytes)
    const size_t byte_off = static_cast<size_t>(blk0) * MXFP4_BLOCK_BYTES;
#pragma unroll
    for (int r2 = 0; r2 < 16; r2 += 2) {
        const int r = r2 + half;
        const int gr = row0 + r;
        if (gr < n_out) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                exp_base + static_cast<size_t>(gr) * row_bytes + byte_off);
            s_w[r][l16] = src[l16];
        } else {
            s_w[r][l16] = 0u;
        }
    }
    if (half == 0) {
        const int gr = row0 + l16;
        if (gr < n_out) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                exp_base + static_cast<size_t>(gr) * row_bytes + byte_off);
            s_w[l16][16] = src[16];
        } else {
            s_w[l16][16] = 0u;
        }
    }
}

// 128-token single-pass Wave32 BF16 WMMA grouped MXFP4 down-projection (128 rows/CTA = 16 rows/wave x 8 waves).
// - Uses 18.5 KiB LDS (s_w 8.5 KiB + s_x 10.0 KiB) -> 3 CTAs/CU (24 waves/CU) vs 2 CTAs/CU in m64!
// - ZERO permlanex16 (each wave owns 16 rows, broadcast directly across both half-waves)!
// - 8 token tiles x 1 row tile = 64 FP32 accumulator VGPRs (identical to m64), covers up to 128 tokens/expert
//   in ONE pass over W at both T=2048 (Zipf-hot experts) and T=4096 (80 tok/expert avg)!
__global__ void __launch_bounds__(256) k_mxfp4_grouped_wmma_down_m128(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_n_active,
    int k, const block_q8_1* __restrict__ xq, int x_per_id,
    float* __restrict__ y, int n_in, int n_out) {
#if TKN_MX_GFX11
    const int g_idx = blockIdx.y;
    if (g_idx >= grp_n_active[0]) return;

    constexpr int ASTR = 40;  // 32 bf16 (1 block) + 8 pad (16-byte aligned, bank-conflict-free)
    __shared__ __attribute__((aligned(16))) uint16_t s_x[128][ASTR];  // 10.0 KiB
    __shared__ union {
        uint32_t s_w[8][16][17];                                      //  8.5 KiB
        float s_out[8][16][16];                                       //  8.0 KiB coalesced store staging
    } smem_w;
    __shared__ int s_pid[128];
    __shared__ int s_xrow[128];

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int row0 = (blockIdx.x * 8 + wv) * 16;  // 16 rows/wave -> 128 rows/CTA (6 CTAs/expert for n_out=768)
    const int e = grp_exp[g_idx];
    const int p_beg = grp_off[g_idx];
    const int p_end = grp_off[g_idx + 1];
    const int nb = n_in / QK_MXFP4;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* exp_base = W + static_cast<size_t>(e) * expert_bytes;

    for (int p0 = p_beg; p0 < p_end; p0 += 128) {
        const int pn = min(128, p_end - p0);
        if (tid < 128) {
            if (tid < pn) {
                const int idx = grp_pairs[p0 + tid];
                s_pid[tid] = idx;
                s_xrow[tid] = (x_per_id == 2) ? (p0 + tid) : (x_per_id ? idx : (idx / k));
            } else {
                s_pid[tid] = 0;
                s_xrow[tid] = 0;
            }
        }
        __syncthreads();

        f32x8 acc[8];
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) acc[ti] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};

        for (int blk0 = 0; blk0 < nb; blk0 += 4) {
            load_16x4blk_mxfp4_coalesced(exp_base, row0, n_out, row_bytes, blk0, lane, smem_w.s_w[wv]);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k_blk = blk0 + kb;
#pragma unroll
                for (int c_base = 0; c_base < 128; c_base += 8) {
                    const int sc = c_base + wv;
                    if (sc < pn) {
                        const block_q8_1* xb = xq + static_cast<size_t>(s_xrow[sc]) * nb + k_blk;
                        const float xd = __low2float(xb->ds);
                        s_x[sc][lane] = f32_to_bf16_rn(xd * static_cast<float>(xb->qs[lane]));
                    } else {
                        s_x[sc][lane] = 0u;
                    }
                }
                __syncthreads();

                uint8_t eb;
                uint32_t q[4];
                unpack_mxfp4_block_5w(smem_w.s_w[wv][l16], kb * MXFP4_BLOCK_BYTES, eb, q);
                const float d = e8m0_to_fp32_half(eb);
                {
                    u32x8 own;
                    decode_mxfp4_half_bf16<false>(d, q, own);
                    const bf16x16 A = __builtin_bit_cast(bf16x16, own);
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti) {
                        if (ti == 0 || pn > ti * 16) {
                            const bf16x16 B = *reinterpret_cast<const bf16x16*>(&s_x[ti * 16 + l16][0]);
                            acc[ti] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A, B, acc[ti]);
                        }
                    }
                }
                {
                    u32x8 own;
                    decode_mxfp4_half_bf16<true>(d, q, own);
                    const bf16x16 A = __builtin_bit_cast(bf16x16, own);
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti) {
                        if (ti == 0 || pn > ti * 16) {
                            const bf16x16 B = *reinterpret_cast<const bf16x16*>(&s_x[ti * 16 + l16][16]);
                            acc[ti] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A, B, acc[ti]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Coalesced 64-byte (16-float) stores per token using dead smem_w.s_out[wv][16][16]!
        const int gr = row0 + l16;
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            const int cnt = min(16, pn - ti * 16);
            if (cnt <= 0) break;
            if (l16 < cnt) {
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    smem_w.s_out[wv][l16][2 * kk + hi] = acc[ti][kk];
                }
            }
            __builtin_amdgcn_wave_barrier();
            if (gr < n_out) {
                // hi=0 writes even tokens, hi=1 writes odd tokens -> 2 tokens/iter, 16 contiguous floats each!
                for (int c_i = hi; c_i < cnt; c_i += 2) {
                    y[static_cast<size_t>(s_pid[ti * 16 + c_i]) * n_out + gr] = smem_w.s_out[wv][c_i][l16];
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
        __syncthreads();
    }
#else
    (void)W; (void)expert_bytes; (void)grp_exp; (void)grp_off; (void)grp_pairs;
    (void)grp_n_active; (void)k; (void)xq; (void)x_per_id; (void)y; (void)n_in; (void)n_out;
#endif
}

// 128-token single-pass Wave32 BF16 WMMA grouped MXFP4 down-projection reading contiguous grouped BF16 x_bf16!
// Double-buffered ping-pong s_x[2][128][40] (20 KiB) + union s_w/s_out (8.5 KiB) = 28.5 KiB LDS (2 CTAs/CU = 16 waves/CU):
// cuts __syncthreads() in half (256 -> 128) and overlaps 128-bit uint4 x_bf16 global loads with BF16 WMMA compute!
__global__ void __launch_bounds__(256) k_mxfp4_grouped_wmma_down_m128_bf16x(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_n_active,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ y, int n_in, int n_out) {
#if TKN_MX_GFX11
    const int g_idx = blockIdx.y;
    if (g_idx >= grp_n_active[0]) return;

    constexpr int ASTR = 40;  // 32 bf16 (1 block) + 8 pad
    __shared__ __attribute__((aligned(16))) uint16_t s_x[2][128][ASTR];  // 20.0 KiB ping-pong
    __shared__ union {
        uint32_t s_w[8][16][17];                                         //  8.5 KiB
        float s_out[8][16][16];                                          //  8.0 KiB coalesced store staging
    } smem_w;
    __shared__ int s_pid[128];

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int row0 = (blockIdx.x * 8 + wv) * 16;
    const int e = grp_exp[g_idx];
    const int p_beg = grp_off[g_idx];
    const int p_end = grp_off[g_idx + 1];
    const int nb = n_in / QK_MXFP4;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* exp_base = W + static_cast<size_t>(e) * expert_bytes;

    for (int p0 = p_beg; p0 < p_end; p0 += 128) {
        const int pn = min(128, p_end - p0);
        if (tid < 128) {
            s_pid[tid] = (tid < pn) ? grp_pairs[p0 + tid] : 0;
        }
        __syncthreads();

        f32x8 acc[8];
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) acc[ti] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};

        const int r0 = tid >> 2;         // 0..63
        const int c8 = (tid & 3) << 3;   // 0, 8, 16, 24
        const int r1 = r0 + 64;
        const bool v0 = (r0 < pn);
        const bool v1 = (r1 < pn);
        const uint16_t* x_row0 = x_bf16 + static_cast<size_t>(p0 + r0) * n_in + c8;
        const uint16_t* x_row1 = x_bf16 + static_cast<size_t>(p0 + r1) * n_in + c8;

        // Pre-fetch block 0 of x_bf16 into registers
        uint4 nxt0 = v0 ? *reinterpret_cast<const uint4*>(x_row0) : make_uint4(0, 0, 0, 0);
        uint4 nxt1 = v1 ? *reinterpret_cast<const uint4*>(x_row1) : make_uint4(0, 0, 0, 0);

        for (int blk0 = 0; blk0 < nb; blk0 += 4) {
            load_16x4blk_mxfp4_coalesced(exp_base, row0, n_out, row_bytes, blk0, lane, smem_w.s_w[wv]);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int buf = kb & 1;
                *reinterpret_cast<uint4*>(&s_x[buf][r0][c8]) = nxt0;
                *reinterpret_cast<uint4*>(&s_x[buf][r1][c8]) = nxt1;
                __syncthreads();

                // Issue global prefetch for next K-block while WMMAs consume s_x[buf]!
                const int next_blk = blk0 + kb + 1;
                if (next_blk < nb) {
                    const int next_off = next_blk * 32;
                    nxt0 = v0 ? *reinterpret_cast<const uint4*>(x_row0 + next_off) : make_uint4(0, 0, 0, 0);
                    nxt1 = v1 ? *reinterpret_cast<const uint4*>(x_row1 + next_off) : make_uint4(0, 0, 0, 0);
                }

                uint8_t eb;
                uint32_t q[4];
                unpack_mxfp4_block_5w(smem_w.s_w[wv][l16], kb * MXFP4_BLOCK_BYTES, eb, q);
                const float d = e8m0_to_fp32_half(eb);
                {
                    u32x8 own;
                    decode_mxfp4_half_bf16<false>(d, q, own);
                    const bf16x16 A = __builtin_bit_cast(bf16x16, own);
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti) {
                        if (ti == 0 || pn > ti * 16) {
                            const bf16x16 B = *reinterpret_cast<const bf16x16*>(&s_x[buf][ti * 16 + l16][0]);
                            acc[ti] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A, B, acc[ti]);
                        }
                    }
                }
                {
                    u32x8 own;
                    decode_mxfp4_half_bf16<true>(d, q, own);
                    const bf16x16 A = __builtin_bit_cast(bf16x16, own);
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti) {
                        if (ti == 0 || pn > ti * 16) {
                            const bf16x16 B = *reinterpret_cast<const bf16x16*>(&s_x[buf][ti * 16 + l16][16]);
                            acc[ti] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A, B, acc[ti]);
                        }
                    }
                }
            }
        }
        __syncthreads();

        const int gr = row0 + l16;
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            const int cnt = min(16, pn - ti * 16);
            if (cnt <= 0) break;
            if (l16 < cnt) {
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    smem_w.s_out[wv][l16][2 * kk + hi] = acc[ti][kk];
                }
            }
            __builtin_amdgcn_wave_barrier();
            if (gr < n_out) {
                for (int c_i = hi; c_i < cnt; c_i += 2) {
                    y[static_cast<size_t>(s_pid[ti * 16 + c_i]) * n_out + gr] = smem_w.s_out[wv][c_i][l16];
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
        __syncthreads();
    }
#else
    (void)W; (void)expert_bytes; (void)grp_exp; (void)grp_off; (void)grp_pairs;
    (void)grp_n_active; (void)x_bf16; (void)y; (void)n_in; (void)n_out;
#endif
}

// 128-token single-pass Wave32 BF16 WMMA fused MXFP4 up-projection + relu_clamp_sqr -> contiguous grouped BF16!
// Ping-pong s_x[2][128][40] (20 KiB LDS -> 2 CTAs/CU = 16 waves/CU) halves __syncthreads() and overlaps x_bf16 loads!
__global__ void __launch_bounds__(256) k_mxfp4_grouped_wmma_up_relu2_bf16_m128(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_n_active,
    int k, const uint16_t* __restrict__ x_bf16,
    uint16_t* __restrict__ out_bf16, int n_in, int n_out, float relu_limit) {
#if TKN_MX_GFX11
    const int g_idx = blockIdx.y;
    if (g_idx >= grp_n_active[0]) return;

    constexpr int ASTR = 40;
    __shared__ union {
        __attribute__((aligned(16))) uint16_t s_x[2][128][ASTR];  // 20.0 KiB ping-pong
        uint16_t s_out[8][16][16];                                //  4.0 KiB coalesced BF16 output staging
    } smem;
    __shared__ int s_xrow[128];

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int row0 = (blockIdx.x * 8 + wv) * 16;
    const int my_row = row0 + l16;
    const int e = grp_exp[g_idx];
    const int p_beg = grp_off[g_idx];
    const int p_end = grp_off[g_idx + 1];
    const int nb = n_in / QK_MXFP4;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* wrow = W + static_cast<size_t>(e) * expert_bytes + static_cast<size_t>(my_row) * row_bytes;

    for (int p0 = p_beg; p0 < p_end; p0 += 128) {
        const int pn = min(128, p_end - p0);
        if (tid < 128) {
            s_xrow[tid] = (tid < pn) ? (grp_pairs[p0 + tid] / k) : 0;
        }
        __syncthreads();

        f32x8 acc[8];
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) acc[ti] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};

        const int r0 = tid >> 2;
        const int c8 = (tid & 3) << 3;
        const int r1 = r0 + 64;
        const bool v0 = (r0 < pn);
        const bool v1 = (r1 < pn);
        const uint16_t* x_row0 = x_bf16 + static_cast<size_t>(s_xrow[r0]) * n_in + c8;
        const uint16_t* x_row1 = x_bf16 + static_cast<size_t>(s_xrow[r1]) * n_in + c8;

        uint4 nxt0 = v0 ? *reinterpret_cast<const uint4*>(x_row0) : make_uint4(0, 0, 0, 0);
        uint4 nxt1 = v1 ? *reinterpret_cast<const uint4*>(x_row1) : make_uint4(0, 0, 0, 0);

        for (int blk0 = 0; blk0 < nb; blk0 += 4) {
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
                wrow + static_cast<size_t>(blk0) * MXFP4_BLOCK_BYTES);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int buf = kb & 1;
                *reinterpret_cast<uint4*>(&smem.s_x[buf][r0][c8]) = nxt0;
                *reinterpret_cast<uint4*>(&smem.s_x[buf][r1][c8]) = nxt1;
                __syncthreads();

                const int next_blk = blk0 + kb + 1;
                if (next_blk < nb) {
                    const int next_off = next_blk * 32;
                    nxt0 = v0 ? *reinterpret_cast<const uint4*>(x_row0 + next_off) : make_uint4(0, 0, 0, 0);
                    nxt1 = v1 ? *reinterpret_cast<const uint4*>(x_row1 + next_off) : make_uint4(0, 0, 0, 0);
                }

                uint8_t eb;
                uint32_t q[4];
                unpack_mxfp4_block_5w(w32, kb * MXFP4_BLOCK_BYTES, eb, q);
                const float d = e8m0_to_fp32_half(eb);
                {
                    u32x8 own;
                    decode_mxfp4_half_bf16<false>(d, q, own);
                    const bf16x16 A = __builtin_bit_cast(bf16x16, own);
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti) {
                        if (ti == 0 || pn > ti * 16) {
                            const bf16x16 B = *reinterpret_cast<const bf16x16*>(&smem.s_x[buf][ti * 16 + l16][0]);
                            acc[ti] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A, B, acc[ti]);
                        }
                    }
                }
                {
                    u32x8 own;
                    decode_mxfp4_half_bf16<true>(d, q, own);
                    const bf16x16 A = __builtin_bit_cast(bf16x16, own);
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti) {
                        if (ti == 0 || pn > ti * 16) {
                            const bf16x16 B = *reinterpret_cast<const bf16x16*>(&smem.s_x[buf][ti * 16 + l16][16]);
                            acc[ti] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A, B, acc[ti]);
                        }
                    }
                }
            }
        }
        __syncthreads();

        // Wave-local coalesced 32-byte BF16 stores (zero __syncthreads inside epilogue!)
        const int gr = row0 + l16;
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            const int cnt = min(16, pn - ti * 16);
            if (cnt <= 0) break;
            if (l16 < cnt) {
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    smem.s_out[wv][l16][2 * kk + hi] = f32_to_bf16_rn(relu_clamp_sqr_f(acc[ti][kk], relu_limit));
                }
            }
            __builtin_amdgcn_wave_barrier();
            if (gr < n_out) {
                for (int c_i = hi; c_i < cnt; c_i += 2) {
                    out_bf16[static_cast<size_t>(p0 + ti * 16 + c_i) * n_out + gr] = smem.s_out[wv][c_i][l16];
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
        __syncthreads();
    }
#else
    (void)W; (void)expert_bytes; (void)grp_exp; (void)grp_off; (void)grp_pairs;
    (void)grp_n_active; (void)k; (void)x_bf16; (void)out_bf16; (void)n_in; (void)n_out; (void)relu_limit;
#endif
}

// 128-token single-pass Wave32 BF16 WMMA fused MXFP4 up-projection + relu_clamp_sqr + Q8_1 (128 rows/CTA, 10 KiB LDS!).
// - 8 waves x 16 rows/wave = 4 Q8_1 output blocks/CTA (2 waves collaborate per 32-elem Q8_1 block).
// - ZERO permlanex16, 128-bit uint4 BF16 x loads, 64 accum VGPRs, 10.0 KiB LDS -> max CU occupancy!
// - Covers Zipf-hot experts (>64 tok) at T=2048 AND 95%+ of experts at T=4096 in ONE pass over W!
__global__ void __launch_bounds__(256) k_mxfp4_grouped_wmma_up_relu2_q8_m128_bf16x(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_n_active,
    int k, const uint16_t* __restrict__ x_bf16, int x_per_id,
    block_q8_1* __restrict__ out_q8, int n_in, int n_out, float relu_limit) {
#if TKN_MX_GFX11
    const int g_idx = blockIdx.y;
    if (g_idx >= grp_n_active[0]) return;

    constexpr int ASTR = 40;  // 32 bf16 (1 block) + 8 pad
    __shared__ union {
        __attribute__((aligned(16))) uint16_t s_x[128][ASTR];  // 10.0 KiB
        float s_out[4][16][32];                                //  8.0 KiB (4 Q8_1 blocks x 16 tok x 32 elems)
    } smem;
    __shared__ int s_pid[128];
    __shared__ int s_xrow[128];

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int w_pair = wv >> 1;   // 0..3 (which 32-elem Q8_1 block)
    const int w_half = wv & 1;    // 0 (rows 0..15) or 1 (rows 16..31)
    const int ob = blockIdx.x * 4 + w_pair;
    const int my_row = (blockIdx.x * 8 + wv) * 16 + l16;
    const int e = grp_exp[g_idx];
    const int p_beg = grp_off[g_idx];
    const int p_end = grp_off[g_idx + 1];
    const int nb = n_in / QK_MXFP4;
    const int nb_out = n_out >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* wrow = W + static_cast<size_t>(e) * expert_bytes + static_cast<size_t>(my_row) * row_bytes;

    for (int p0 = p_beg; p0 < p_end; p0 += 128) {
        const int pn = min(128, p_end - p0);
        if (tid < 128) {
            if (tid < pn) {
                const int idx = grp_pairs[p0 + tid];
                s_pid[tid] = (x_per_id == 2) ? (p0 + tid) : idx;
                s_xrow[tid] = (x_per_id == 1) ? idx : (idx / k);
            } else {
                s_pid[tid] = 0;
                s_xrow[tid] = 0;
            }
        }
        __syncthreads();

        f32x8 acc[8];
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) acc[ti] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};

        for (int blk0 = 0; blk0 < nb; blk0 += 4) {
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
                wrow + static_cast<size_t>(blk0) * MXFP4_BLOCK_BYTES);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int col_off = (blk0 + kb) * 32;
                // 128 rows x 32 bf16 = 128 rows x 4 uint4s = 512 uint4s / 256 threads = 2 uint4s/thread!
                const int r0 = tid >> 2;         // 0..63
                const int c8 = (tid & 3) << 3;   // 0, 8, 16, 24
                const int r1 = r0 + 64;
                *reinterpret_cast<uint4*>(&smem.s_x[r0][c8]) = (r0 < pn)
                    ? *reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(s_xrow[r0]) * n_in + col_off + c8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem.s_x[r1][c8]) = (r1 < pn)
                    ? *reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(s_xrow[r1]) * n_in + col_off + c8)
                    : make_uint4(0, 0, 0, 0);
                __syncthreads();

                uint8_t eb;
                uint32_t q[4];
                unpack_mxfp4_block_5w(w32, kb * MXFP4_BLOCK_BYTES, eb, q);
                const float d = e8m0_to_fp32_half(eb);
                {
                    u32x8 own;
                    decode_mxfp4_half_bf16<false>(d, q, own);
                    const bf16x16 A = __builtin_bit_cast(bf16x16, own);
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti) {
                        if (ti == 0 || pn > ti * 16) {
                            const bf16x16 B = *reinterpret_cast<const bf16x16*>(&smem.s_x[ti * 16 + l16][0]);
                            acc[ti] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A, B, acc[ti]);
                        }
                    }
                }
                {
                    u32x8 own;
                    decode_mxfp4_half_bf16<true>(d, q, own);
                    const bf16x16 A = __builtin_bit_cast(bf16x16, own);
#pragma unroll
                    for (int ti = 0; ti < 8; ++ti) {
                        if (ti == 0 || pn > ti * 16) {
                            const bf16x16 B = *reinterpret_cast<const bf16x16*>(&smem.s_x[ti * 16 + l16][16]);
                            acc[ti] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A, B, acc[ti]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        // 2 waves collaborate per 32-elem Q8_1 block: w_half=0 writes [0..15], w_half=1 writes [16..31],
        // then w_half=0 quantizes even tokens and w_half=1 quantizes odd tokens in parallel!
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            const int cnt = min(16, pn - ti * 16);
            if (cnt <= 0) break;
            if (l16 < cnt) {
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    smem.s_out[w_pair][l16][w_half * 16 + 2 * kk + hi] = relu_clamp_sqr_f(acc[ti][kk], relu_limit);
                }
            }
            __syncthreads();
            for (int c_i = w_half; c_i < cnt; c_i += 2) {
                warp_write_q8_1(smem.s_out[w_pair][c_i][lane],
                                out_q8 + static_cast<size_t>(s_pid[ti * 16 + c_i]) * nb_out + ob, lane);
            }
            __syncthreads();
        }
    }
#else
    (void)W; (void)expert_bytes; (void)grp_exp; (void)grp_off; (void)grp_pairs;
    (void)grp_n_active; (void)k; (void)x_bf16; (void)x_per_id; (void)out_q8;
    (void)n_in; (void)n_out; (void)relu_limit;
#endif
}

// 64-token single-pass Wave32 BF16 WMMA fused MXFP4 up-projection reading pre-converted BF16 x_bf16 (128-bit uint4 loads!).
__global__ void __launch_bounds__(256) k_mxfp4_grouped_wmma_up_relu2_q8_m64_bf16x(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_n_active,
    int k, const uint16_t* __restrict__ x_bf16, int x_per_id,
    block_q8_1* __restrict__ out_q8, int n_in, int n_out, float relu_limit) {
#if TKN_MX_GFX11
    const int g_idx = blockIdx.y;
    if (g_idx >= grp_n_active[0]) return;

    constexpr int ASTR = 72;  // 64 bf16 (2 blocks) + 8 pad
    __shared__ union {
        __attribute__((aligned(16))) uint16_t s_x[64][ASTR];  //  9.2 KiB
        float s_out[8][16][32];                               // 16.0 KiB -> 3 CTAs/CU!
    } smem;
    __shared__ int s_pid[64];
    __shared__ int s_xrow[64];

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int ob = blockIdx.x * 8 + wv;
    const int row0 = ob * 32;
    const int my_row = row0 + lane;
    const int e = grp_exp[g_idx];
    const int p_beg = grp_off[g_idx];
    const int p_end = grp_off[g_idx + 1];
    const int nb = n_in / QK_MXFP4;
    const int nb_out = n_out >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* wrow = W + static_cast<size_t>(e) * expert_bytes + static_cast<size_t>(my_row) * row_bytes;

    for (int p0 = p_beg; p0 < p_end; p0 += 64) {
        const int pn = min(64, p_end - p0);
        const bool has_t1 = (pn > 16);
        const bool has_t2 = (pn > 32);
        const bool has_t3 = (pn > 48);
        if (tid < 64) {
            if (tid < pn) {
                const int idx = grp_pairs[p0 + tid];
                s_pid[tid] = (x_per_id == 2) ? (p0 + tid) : idx;
                s_xrow[tid] = (x_per_id == 1) ? idx : (idx / k);
            } else {
                s_pid[tid] = 0;
                s_xrow[tid] = 0;
            }
        }
        __syncthreads();

        f32x8 acc00 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc10 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc01 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc11 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc02 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc12 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc03 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc13 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int blk0 = 0; blk0 < nb; blk0 += 4) {
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
                wrow + static_cast<size_t>(blk0) * MXFP4_BLOCK_BYTES);
#pragma unroll
            for (int half_k = 0; half_k < 2; ++half_k) {
                const int col_off = (blk0 + half_k * 2) * 32;
                // 64 rows x 64 bf16 = 64 rows x 8 uint4s = 512 uint4s / 256 threads = 2 uint4s/thread!
                const int r0 = tid >> 3;         // 0..31
                const int c8 = (tid & 7) << 3;   // 0, 8, ..., 56
                const int r1 = r0 + 32;
                *reinterpret_cast<uint4*>(&smem.s_x[r0][c8]) = (r0 < pn)
                    ? *reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(s_xrow[r0]) * n_in + col_off + c8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem.s_x[r1][c8]) = (r1 < pn)
                    ? *reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(s_xrow[r1]) * n_in + col_off + c8)
                    : make_uint4(0, 0, 0, 0);
                __syncthreads();

#pragma unroll
                for (int kbi = 0; kbi < 2; ++kbi) {
                    const int kb = half_k * 2 + kbi;
                    uint8_t eb;
                    uint32_t q[4];
                    unpack_mxfp4_block_5w(w32, kb * MXFP4_BLOCK_BYTES, eb, q);
                    const float d = e8m0_to_fp32_half(eb);
                    {
                        u32x8 own;
                        decode_mxfp4_half_bf16<false>(d, q, own);
                        bf16x16 A0, A1;
                        exchange_32rows_bf16(own, hi, A0, A1);
                        const bf16x16 B0 = *reinterpret_cast<const bf16x16*>(&smem.s_x[l16][kbi * 32]);
                        acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B0, acc00);
                        acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B0, acc10);
                        if (has_t1) {
                            const bf16x16 B1 = *reinterpret_cast<const bf16x16*>(&smem.s_x[16 + l16][kbi * 32]);
                            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B1, acc01);
                            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B1, acc11);
                        }
                        if (has_t2) {
                            const bf16x16 B2 = *reinterpret_cast<const bf16x16*>(&smem.s_x[32 + l16][kbi * 32]);
                            acc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B2, acc02);
                            acc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B2, acc12);
                        }
                        if (has_t3) {
                            const bf16x16 B3 = *reinterpret_cast<const bf16x16*>(&smem.s_x[48 + l16][kbi * 32]);
                            acc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B3, acc03);
                            acc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B3, acc13);
                        }
                    }
                    {
                        u32x8 own;
                        decode_mxfp4_half_bf16<true>(d, q, own);
                        bf16x16 A0, A1;
                        exchange_32rows_bf16(own, hi, A0, A1);
                        const bf16x16 B0 = *reinterpret_cast<const bf16x16*>(&smem.s_x[l16][kbi * 32 + 16]);
                        acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B0, acc00);
                        acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B0, acc10);
                        if (has_t1) {
                            const bf16x16 B1 = *reinterpret_cast<const bf16x16*>(&smem.s_x[16 + l16][kbi * 32 + 16]);
                            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B1, acc01);
                            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B1, acc11);
                        }
                        if (has_t2) {
                            const bf16x16 B2 = *reinterpret_cast<const bf16x16*>(&smem.s_x[32 + l16][kbi * 32 + 16]);
                            acc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B2, acc02);
                            acc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B2, acc12);
                        }
                        if (has_t3) {
                            const bf16x16 B3 = *reinterpret_cast<const bf16x16*>(&smem.s_x[48 + l16][kbi * 32 + 16]);
                            acc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B3, acc03);
                            acc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B3, acc13);
                        }
                    }
                }
                __syncthreads();
            }
        }

        auto emit_q8_tile = [&](int t_off, int cnt, const f32x8& a0, const f32x8& a1) {
            if (l16 < cnt) {
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    smem.s_out[wv][l16][2 * kk + hi]      = relu_clamp_sqr_f(a0[kk], relu_limit);
                    smem.s_out[wv][l16][16 + 2 * kk + hi] = relu_clamp_sqr_f(a1[kk], relu_limit);
                }
            }
            __builtin_amdgcn_wave_barrier();
            for (int c_i = 0; c_i < cnt; ++c_i) {
                warp_write_q8_1(smem.s_out[wv][c_i][lane],
                                out_q8 + static_cast<size_t>(s_pid[t_off + c_i]) * nb_out + ob, lane);
            }
            __builtin_amdgcn_wave_barrier();
        };
        emit_q8_tile(0, min(16, pn), acc00, acc10);
        if (has_t1) emit_q8_tile(16, min(16, pn - 16), acc01, acc11);
        if (has_t2) emit_q8_tile(32, min(16, pn - 32), acc02, acc12);
        if (has_t3) emit_q8_tile(48, pn - 48, acc03, acc13);
        __syncthreads();
    }
#else
    (void)W; (void)expert_bytes; (void)grp_exp; (void)grp_off; (void)grp_pairs;
    (void)grp_n_active; (void)k; (void)x_bf16; (void)x_per_id; (void)out_q8;
    (void)n_in; (void)n_out; (void)relu_limit;
#endif
}

// 64-token single-pass Wave32 BF16 WMMA fused MXFP4 up-projection + relu_clamp_sqr + Q8_1 (16.0 KiB LDS -> 3 CTAs/CU!).
__global__ void __launch_bounds__(256) k_mxfp4_grouped_wmma_up_relu2_q8_m64(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_n_active,
    int k, const block_q8_1* __restrict__ xq, int x_per_id,
    block_q8_1* __restrict__ out_q8, int n_in, int n_out, float relu_limit) {
#if TKN_MX_GFX11
    const int g_idx = blockIdx.y;
    if (g_idx >= grp_n_active[0]) return;

    constexpr int ASTR = 72;
    __shared__ union {
        __attribute__((aligned(16))) uint16_t s_x[64][ASTR];  //  9.2 KiB (2 blocks x 64 tokens)
        float s_out[8][16][32];                               // 16.0 KiB (total LDS = 16 KiB -> 3 CTAs/CU!)
    } smem;
    __shared__ int s_pid[64];
    __shared__ int s_xrow[64];

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int ob = blockIdx.x * 8 + wv;
    const int row0 = ob * 32;
    const int my_row = row0 + lane;
    const int e = grp_exp[g_idx];
    const int p_beg = grp_off[g_idx];
    const int p_end = grp_off[g_idx + 1];
    const int nb = n_in / QK_MXFP4;
    const int nb_out = n_out >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* wrow = W + static_cast<size_t>(e) * expert_bytes + static_cast<size_t>(my_row) * row_bytes;

    for (int p0 = p_beg; p0 < p_end; p0 += 64) {
        const int pn = min(64, p_end - p0);
        const bool has_t1 = (pn > 16);
        const bool has_t2 = (pn > 32);
        const bool has_t3 = (pn > 48);
        if (tid < 64) {
            if (tid < pn) {
                const int idx = grp_pairs[p0 + tid];
                s_pid[tid] = (x_per_id == 2) ? (p0 + tid) : idx;
                s_xrow[tid] = (x_per_id == 1) ? idx : (idx / k);
            } else {
                s_pid[tid] = 0;
                s_xrow[tid] = 0;
            }
        }
        __syncthreads();

        f32x8 acc00 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc10 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc01 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc11 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc02 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc12 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc03 = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc13 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int blk0 = 0; blk0 < nb; blk0 += 4) {
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
                wrow + static_cast<size_t>(blk0) * MXFP4_BLOCK_BYTES);
#pragma unroll
            for (int half_k = 0; half_k < 2; ++half_k) {
                const int bk_off = blk0 + half_k * 2;
#pragma unroll
                for (int c_base = 0; c_base < 64; c_base += 8) {
                    const int sc = c_base + wv;
                    if (sc < pn) {
                        const block_q8_1* xbase = xq + static_cast<size_t>(s_xrow[sc]) * nb + bk_off;
                        const float xd0 = __low2float(xbase[0].ds);
                        const float xd1 = __low2float(xbase[1].ds);
                        smem.s_x[sc][lane]      = f32_to_bf16_rn(xd0 * static_cast<float>(xbase[0].qs[lane]));
                        smem.s_x[sc][32 + lane] = f32_to_bf16_rn(xd1 * static_cast<float>(xbase[1].qs[lane]));
                    } else {
                        smem.s_x[sc][lane]      = 0u;
                        smem.s_x[sc][32 + lane] = 0u;
                    }
                }
                __syncthreads();

#pragma unroll
                for (int kbi = 0; kbi < 2; ++kbi) {
                    const int kb = half_k * 2 + kbi;
                    uint8_t eb;
                    uint32_t q[4];
                    unpack_mxfp4_block_5w(w32, kb * MXFP4_BLOCK_BYTES, eb, q);
                    const float d = e8m0_to_fp32_half(eb);
                    {
                        u32x8 own;
                        decode_mxfp4_half_bf16<false>(d, q, own);
                        bf16x16 A0, A1;
                        exchange_32rows_bf16(own, hi, A0, A1);
                        const bf16x16 B0 = *reinterpret_cast<const bf16x16*>(&smem.s_x[l16][kbi * 32]);
                        acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B0, acc00);
                        acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B0, acc10);
                        if (has_t1) {
                            const bf16x16 B1 = *reinterpret_cast<const bf16x16*>(&smem.s_x[16 + l16][kbi * 32]);
                            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B1, acc01);
                            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B1, acc11);
                        }
                        if (has_t2) {
                            const bf16x16 B2 = *reinterpret_cast<const bf16x16*>(&smem.s_x[32 + l16][kbi * 32]);
                            acc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B2, acc02);
                            acc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B2, acc12);
                        }
                        if (has_t3) {
                            const bf16x16 B3 = *reinterpret_cast<const bf16x16*>(&smem.s_x[48 + l16][kbi * 32]);
                            acc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B3, acc03);
                            acc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B3, acc13);
                        }
                    }
                    {
                        u32x8 own;
                        decode_mxfp4_half_bf16<true>(d, q, own);
                        bf16x16 A0, A1;
                        exchange_32rows_bf16(own, hi, A0, A1);
                        const bf16x16 B0 = *reinterpret_cast<const bf16x16*>(&smem.s_x[l16][kbi * 32 + 16]);
                        acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B0, acc00);
                        acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B0, acc10);
                        if (has_t1) {
                            const bf16x16 B1 = *reinterpret_cast<const bf16x16*>(&smem.s_x[16 + l16][kbi * 32 + 16]);
                            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B1, acc01);
                            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B1, acc11);
                        }
                        if (has_t2) {
                            const bf16x16 B2 = *reinterpret_cast<const bf16x16*>(&smem.s_x[32 + l16][kbi * 32 + 16]);
                            acc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B2, acc02);
                            acc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B2, acc12);
                        }
                        if (has_t3) {
                            const bf16x16 B3 = *reinterpret_cast<const bf16x16*>(&smem.s_x[48 + l16][kbi * 32 + 16]);
                            acc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A0, B3, acc03);
                            acc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A1, B3, acc13);
                        }
                    }
                }
                __syncthreads();
            }
        }

        auto emit_q8_tile = [&](int t_off, int cnt, const f32x8& a0, const f32x8& a1) {
            if (l16 < cnt) {
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    smem.s_out[wv][l16][2 * kk + hi]      = relu_clamp_sqr_f(a0[kk], relu_limit);
                    smem.s_out[wv][l16][16 + 2 * kk + hi] = relu_clamp_sqr_f(a1[kk], relu_limit);
                }
            }
            __builtin_amdgcn_wave_barrier();
            for (int c_i = 0; c_i < cnt; ++c_i) {
                warp_write_q8_1(smem.s_out[wv][c_i][lane],
                                out_q8 + static_cast<size_t>(s_pid[t_off + c_i]) * nb_out + ob, lane);
            }
            __builtin_amdgcn_wave_barrier();
        };
        emit_q8_tile(0, min(16, pn), acc00, acc10);
        if (has_t1) emit_q8_tile(16, min(16, pn - 16), acc01, acc11);
        if (has_t2) emit_q8_tile(32, min(16, pn - 32), acc02, acc12);
        if (has_t3) emit_q8_tile(48, pn - 48, acc03, acc13);
        __syncthreads();
    }
#else
    (void)W; (void)expert_bytes; (void)grp_exp; (void)grp_off; (void)grp_pairs;
    (void)grp_n_active; (void)k; (void)xq; (void)x_per_id; (void)out_q8;
    (void)n_in; (void)n_out; (void)relu_limit;
#endif
}

// ---- Exact Wave32 INT8 (iu8) WMMA grouped MXFP4 x Q8_1 prefill kernels (zero extra VRAM, zero accuracy loss) ----
// MXFP4 e2m1*2 values map exact-integer to {-12,-8,-6,-4,-3,-2,-1,0,+1,+2,+3,+4,+6,+8,+12},
// eliminating BF16 conversion on both weights and activations and halving s_x LDS footprint.
__device__ __forceinline__ uint32_t mxfp4_nibble_to_i8_byte(uint32_t nib) {
    const int32_t mag = static_cast<int32_t>((0xC8643210u >> ((nib & 7u) << 2)) & 0xFu);
    const int32_t sgn = -static_cast<int32_t>(nib >> 3);  // 0 or -1
    return static_cast<uint32_t>((mag ^ sgn) - sgn) & 0xFFu;
}

template <bool IS_HI>
__device__ __forceinline__ v4i decode_mxfp4_half_i8(const uint32_t q[4]) {
    v4i own;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = q[i];
        const uint32_t n0 = IS_HI ? ((w >> 4)  & 0xFu) : (w        & 0xFu);
        const uint32_t n1 = IS_HI ? ((w >> 12) & 0xFu) : ((w >> 8)  & 0xFu);
        const uint32_t n2 = IS_HI ? ((w >> 20) & 0xFu) : ((w >> 16) & 0xFu);
        const uint32_t n3 = IS_HI ? ((w >> 28) & 0xFu) : ((w >> 24) & 0xFu);
        own[i] = static_cast<int>(
              mxfp4_nibble_to_i8_byte(n0)
            | (mxfp4_nibble_to_i8_byte(n1) << 8)
            | (mxfp4_nibble_to_i8_byte(n2) << 16)
            | (mxfp4_nibble_to_i8_byte(n3) << 24));
    }
    return own;
}

__device__ __forceinline__ void exchange_32rows_i8(
    const v4i& own, int hi, v4i& A0, v4i& A1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int pt = __builtin_amdgcn_permlanex16(own[j], own[j], 0x76543210, 0xfedcba98, false, false);
        A0[j] = hi ? pt : own[j];
        A1[j] = hi ? own[j] : pt;
    }
}

template <int MT>
__global__ void __launch_bounds__(256) k_mxfp4_grouped_i8_down(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_n_active,
    int k, const block_q8_1* __restrict__ xq, int x_per_id,
    float* __restrict__ y, int n_in, int n_out) {
#if TKN_MX_GFX11
    constexpr int NT = MT / 16;  // 2 (MT=32) or 4 (MT=64)
    const int g_idx = blockIdx.y;
    if (g_idx >= grp_n_active[0]) return;

    __shared__ __attribute__((aligned(16))) int8_t s_x[MT][128];  // 4.0 KiB (MT=32) or 8.0 KiB (MT=64)
    __shared__ float s_xd[MT][4];                                 // 0.5 KiB or 1.0 KiB
    __shared__ union {
        uint32_t s_w[8][32][17];                                  // 17.0 KiB
        float s_out[8][16][32];                                   // 16.0 KiB (coalesced output staging)
    } smem_w;
    __shared__ int s_pid[MT];
    __shared__ int s_xrow[MT];

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int row0 = (blockIdx.x * 8 + wv) * 32;
    const int e = grp_exp[g_idx];
    const int p_beg = grp_off[g_idx];
    const int p_end = grp_off[g_idx + 1];
    const int nb = n_in / QK_MXFP4;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* exp_base = W + static_cast<size_t>(e) * expert_bytes;

    for (int p0 = p_beg; p0 < p_end; p0 += MT) {
        const int pn = min(MT, p_end - p0);
        if (tid < MT) {
            if (tid < pn) {
                const int idx = grp_pairs[p0 + tid];
                s_pid[tid] = idx;
                s_xrow[tid] = (x_per_id == 2) ? (p0 + tid) : (x_per_id ? idx : (idx / k));
            } else {
                s_pid[tid] = 0;
                s_xrow[tid] = 0;
            }
        }
        __syncthreads();

        f32x8 acc0[NT], acc1[NT];
#pragma unroll
        for (int ti = 0; ti < NT; ++ti) {
            acc0[ti] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
            acc1[ti] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
        }

        for (int blk0 = 0; blk0 < nb; blk0 += 4) {
            // Copy 4 Q8_1 blocks (128 int8 + 4 scales) per token directly into LDS (0 BF16 conversion!).
#pragma unroll
            for (int c_base = 0; c_base < MT; c_base += 8) {
                const int sc = c_base + wv;
                if (sc < pn) {
                    const block_q8_1* xbase = xq + static_cast<size_t>(s_xrow[sc]) * nb + blk0;
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        s_x[sc][kb * 32 + lane] = xbase[kb].qs[lane];
                        if (lane == 0) s_xd[sc][kb] = __low2float(xbase[kb].ds);
                    }
                } else {
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        s_x[sc][kb * 32 + lane] = 0;
                        if (lane == 0) s_xd[sc][kb] = 0.0f;
                    }
                }
            }
            load_32x4blk_mxfp4_coalesced(exp_base, row0, n_out, row_bytes, blk0, lane, smem_w.s_w[wv]);
            __syncthreads();

            constexpr int kB = 0x4B400000;
            constexpr float kM = 12582912.0f;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint8_t eb;
                uint32_t q[4];
                unpack_mxfp4_block_5w(smem_w.s_w[wv][lane], kb * MXFP4_BLOCK_BYTES, eb, q);
                const float d = e8m0_to_fp32_half(eb);
                float wd0[8], wd1[8];
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    wd0[kk] = __shfl(d, 2 * kk + hi, WS);
                    wd1[kk] = __shfl(d, 16 + 2 * kk + hi, WS);
                }

                const v4i own_lo = decode_mxfp4_half_i8<false>(q);
                const v4i own_hi = decode_mxfp4_half_i8<true>(q);
                v4i A0_lo, A1_lo, A0_hi, A1_hi;
                exchange_32rows_i8(own_lo, hi, A0_lo, A1_lo);
                exchange_32rows_i8(own_hi, hi, A0_hi, A1_hi);

#pragma unroll
                for (int ti = 0; ti < NT; ++ti) {
                    if (ti == 0 || pn > ti * 16) {
                        const int tok = ti * 16 + l16;
                        const v4i B_lo = *reinterpret_cast<const v4i*>(&s_x[tok][kb * 32]);
                        const v4i B_hi = *reinterpret_cast<const v4i*>(&s_x[tok][kb * 32 + 16]);
                        const float xd = s_xd[tok][kb];
                        v8i c0 = (v8i){kB, kB, kB, kB, kB, kB, kB, kB};
                        v8i c1 = c0;
                        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A0_lo, true, B_lo, c0, false);
                        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A0_hi, true, B_hi, c0, false);
                        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1_lo, true, B_lo, c1, false);
                        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1_hi, true, B_hi, c1, false);
#pragma unroll
                        for (int kk = 0; kk < 8; ++kk) {
                            acc0[ti][kk] = fmaf((__int_as_float(c0[kk]) - kM) * wd0[kk], xd, acc0[ti][kk]);
                            acc1[ti][kk] = fmaf((__int_as_float(c1[kk]) - kM) * wd1[kk], xd, acc1[ti][kk]);
                        }
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int ti = 0; ti < NT; ++ti) {
            const int cnt = min(16, pn - ti * 16);
            if (cnt > 0) {
                if (l16 < cnt) {
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        smem_w.s_out[wv][l16][2 * kk + hi]      = acc0[ti][kk];
                        smem_w.s_out[wv][l16][16 + 2 * kk + hi] = acc1[ti][kk];
                    }
                }
                __builtin_amdgcn_wave_barrier();
                const int gr = row0 + lane;
                if (gr < n_out) {
                    for (int c_i = 0; c_i < cnt; ++c_i) {
                        y[static_cast<size_t>(s_pid[ti * 16 + c_i]) * n_out + gr] = smem_w.s_out[wv][c_i][lane];
                    }
                }
                __builtin_amdgcn_wave_barrier();
            }
        }
        __syncthreads();
    }
#else
    (void)W; (void)expert_bytes; (void)grp_exp; (void)grp_off; (void)grp_pairs;
    (void)grp_n_active; (void)k; (void)xq; (void)x_per_id; (void)y; (void)n_in; (void)n_out;
#endif
}

template <int MT>
__global__ void __launch_bounds__(256) k_mxfp4_grouped_i8_up_relu2_q8(
    const uint8_t* __restrict__ W, size_t expert_bytes,
    const int32_t* __restrict__ grp_exp, const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_pairs, const int32_t* __restrict__ grp_n_active,
    int k, const block_q8_1* __restrict__ xq, int x_per_id,
    block_q8_1* __restrict__ out_q8, int n_in, int n_out, float relu_limit) {
#if TKN_MX_GFX11
    constexpr int NT = MT / 16;  // 2 (MT=32) or 4 (MT=64)
    const int g_idx = blockIdx.y;
    if (g_idx >= grp_n_active[0]) return;

    __shared__ union {
        struct {
            __attribute__((aligned(16))) int8_t s_x[MT][128];  // 4.0 KiB (MT=32) or 8.0 KiB (MT=64)
            float s_xd[MT][4];                                 // 0.5 KiB or 1.0 KiB
        } x;
        float s_out[8][16][32];                                // 16.0 KiB
    } smem;
    __shared__ int s_pid[MT];
    __shared__ int s_xrow[MT];

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int ob = blockIdx.x * 8 + wv;
    const int row0 = ob * 32;
    const int my_row = row0 + lane;
    const int e = grp_exp[g_idx];
    const int p_beg = grp_off[g_idx];
    const int p_end = grp_off[g_idx + 1];
    const int nb = n_in / QK_MXFP4;
    const int nb_out = n_out >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* wrow = W + static_cast<size_t>(e) * expert_bytes + static_cast<size_t>(my_row) * row_bytes;

    for (int p0 = p_beg; p0 < p_end; p0 += MT) {
        const int pn = min(MT, p_end - p0);
        if (tid < MT) {
            if (tid < pn) {
                const int idx = grp_pairs[p0 + tid];
                s_pid[tid] = (x_per_id == 2) ? (p0 + tid) : idx;
                s_xrow[tid] = (x_per_id == 1) ? idx : (idx / k);
            } else {
                s_pid[tid] = 0;
                s_xrow[tid] = 0;
            }
        }
        __syncthreads();

        f32x8 acc0[NT], acc1[NT];
#pragma unroll
        for (int ti = 0; ti < NT; ++ti) {
            acc0[ti] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
            acc1[ti] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
        }

        for (int blk0 = 0; blk0 < nb; blk0 += 4) {
#pragma unroll
            for (int c_base = 0; c_base < MT; c_base += 8) {
                const int sc = c_base + wv;
                if (sc < pn) {
                    const block_q8_1* xbase = xq + static_cast<size_t>(s_xrow[sc]) * nb + blk0;
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        smem.x.s_x[sc][kb * 32 + lane] = xbase[kb].qs[lane];
                        if (lane == 0) smem.x.s_xd[sc][kb] = __low2float(xbase[kb].ds);
                    }
                } else {
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        smem.x.s_x[sc][kb * 32 + lane] = 0;
                        if (lane == 0) smem.x.s_xd[sc][kb] = 0.0f;
                    }
                }
            }
            __syncthreads();

            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
                wrow + static_cast<size_t>(blk0) * MXFP4_BLOCK_BYTES);
            constexpr int kB = 0x4B400000;
            constexpr float kM = 12582912.0f;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint8_t eb;
                uint32_t q[4];
                unpack_mxfp4_block_5w(w32, kb * MXFP4_BLOCK_BYTES, eb, q);
                const float d = e8m0_to_fp32_half(eb);
                float wd0[8], wd1[8];
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    wd0[kk] = __shfl(d, 2 * kk + hi, WS);
                    wd1[kk] = __shfl(d, 16 + 2 * kk + hi, WS);
                }

                const v4i own_lo = decode_mxfp4_half_i8<false>(q);
                const v4i own_hi = decode_mxfp4_half_i8<true>(q);
                v4i A0_lo, A1_lo, A0_hi, A1_hi;
                exchange_32rows_i8(own_lo, hi, A0_lo, A1_lo);
                exchange_32rows_i8(own_hi, hi, A0_hi, A1_hi);

#pragma unroll
                for (int ti = 0; ti < NT; ++ti) {
                    if (ti == 0 || pn > ti * 16) {
                        const int tok = ti * 16 + l16;
                        const v4i B_lo = *reinterpret_cast<const v4i*>(&smem.x.s_x[tok][kb * 32]);
                        const v4i B_hi = *reinterpret_cast<const v4i*>(&smem.x.s_x[tok][kb * 32 + 16]);
                        const float xd = smem.x.s_xd[tok][kb];
                        v8i c0 = (v8i){kB, kB, kB, kB, kB, kB, kB, kB};
                        v8i c1 = c0;
                        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A0_lo, true, B_lo, c0, false);
                        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A0_hi, true, B_hi, c0, false);
                        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1_lo, true, B_lo, c1, false);
                        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1_hi, true, B_hi, c1, false);
#pragma unroll
                        for (int kk = 0; kk < 8; ++kk) {
                            acc0[ti][kk] = fmaf((__int_as_float(c0[kk]) - kM) * wd0[kk], xd, acc0[ti][kk]);
                            acc1[ti][kk] = fmaf((__int_as_float(c1[kk]) - kM) * wd1[kk], xd, acc1[ti][kk]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        auto emit_q8_tile = [&](int t_off, int cnt, const f32x8& a0, const f32x8& a1) {
            if (l16 < cnt) {
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    smem.s_out[wv][l16][2 * kk + hi]      = relu_clamp_sqr_f(a0[kk], relu_limit);
                    smem.s_out[wv][l16][16 + 2 * kk + hi] = relu_clamp_sqr_f(a1[kk], relu_limit);
                }
            }
            __builtin_amdgcn_wave_barrier();
            for (int c_i = 0; c_i < cnt; ++c_i) {
                warp_write_q8_1(smem.s_out[wv][c_i][lane],
                                out_q8 + static_cast<size_t>(s_pid[t_off + c_i]) * nb_out + ob, lane);
            }
            __builtin_amdgcn_wave_barrier();
        };
#pragma unroll
        for (int ti = 0; ti < NT; ++ti) {
            if (ti == 0 || pn > ti * 16) {
                emit_q8_tile(ti * 16, min(16, pn - ti * 16), acc0[ti], acc1[ti]);
            }
        }
        __syncthreads();
    }
#else
    (void)W; (void)expert_bytes; (void)grp_exp; (void)grp_off; (void)grp_pairs;
    (void)grp_n_active; (void)k; (void)xq; (void)x_per_id; (void)out_q8;
    (void)n_in; (void)n_out; (void)relu_limit;
#endif
}

}  // namespace

extern "C" {

void tkn_set_mxfp4_i8(int enable) {
    g_mxfp4_i8.store(enable ? 1 : 0, std::memory_order_relaxed);
}

int tkn_get_mxfp4_i8(void) {
    return mxfp4_i8_enabled() ? 1 : 0;
}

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
    // x_per_id == 2 or 3 reuses the exact expert grouping just built by tkn_mxfp4_up_relu2_q8
    // on the same stream; x_per_id == 3 reads contiguous grouped BF16 directly (zero Q8_1 dequant!).
    if (x_per_id != 2 && x_per_id != 3) {
        k_group_experts<<<1, 256, 0, S(stream)>>>(
            ids, n_pairs, g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
            g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active);
    }
    const int max_y = (n_pairs < MAX_EXPERTS) ? n_pairs : MAX_EXPERTS;
#if defined(__HIP_PLATFORM_AMD__)
    if (T >= 32 && (n_out % 256) == 0 && (n_in % 128) == 0) {
        const dim3 grid(n_out / 256, max_y, 1);
        if (x_per_id == 3 && T >= 1536) {
            const dim3 grid128(n_out / 128, max_y, 1);
            k_mxfp4_grouped_wmma_down_m128_bf16x<<<grid128, 256, 0, S(stream)>>>(
                static_cast<const uint8_t*>(W), expert_bytes,
                g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
                g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
                static_cast<const uint16_t*>(x_q8), y, n_in, n_out);
            return last();
        }
        if (mxfp4_i8_enabled()) {
            if (T >= 1536) {
                k_mxfp4_grouped_i8_down<64><<<grid, 256, 0, S(stream)>>>(
                    static_cast<const uint8_t*>(W), expert_bytes,
                    g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
                    g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
                    k, xq, x_per_id, y, n_in, n_out);
            } else {
                k_mxfp4_grouped_i8_down<32><<<grid, 256, 0, S(stream)>>>(
                    static_cast<const uint8_t*>(W), expert_bytes,
                    g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
                    g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
                    k, xq, x_per_id, y, n_in, n_out);
            }
            return last();
        }
        if (T >= 1536) {
            const dim3 grid128(n_out / 128, max_y, 1);
            k_mxfp4_grouped_wmma_down_m128<<<grid128, 256, 0, S(stream)>>>(
                static_cast<const uint8_t*>(W), expert_bytes,
                g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
                g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
                k, xq, x_per_id, y, n_in, n_out);
        } else {
            k_mxfp4_grouped_wmma_down<<<grid, 256, 0, S(stream)>>>(
                static_cast<const uint8_t*>(W), expert_bytes,
                g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
                g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
                k, xq, x_per_id, y, n_in, n_out);
        }
        return last();
    }
#endif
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
#if defined(__HIP_PLATFORM_AMD__)
    if (T >= 32 && (n_out % 256) == 0 && (n_in % 128) == 0) {
        const dim3 grid(n_out / 256, max_y, 1);
        if (mxfp4_i8_enabled()) {
            if (T >= 1536) {
                k_mxfp4_grouped_i8_up_relu2_q8<64><<<grid, 256, 0, S(stream)>>>(
                    static_cast<const uint8_t*>(W), expert_bytes,
                    g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
                    g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
                    k, xq, x_per_id, yq, n_in, n_out, relu_limit);
            } else {
                k_mxfp4_grouped_i8_up_relu2_q8<32><<<grid, 256, 0, S(stream)>>>(
                    static_cast<const uint8_t*>(W), expert_bytes,
                    g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
                    g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
                    k, xq, x_per_id, yq, n_in, n_out, relu_limit);
            }
            return last();
        }
        if (T >= 1536) {
            if (x_per_id == 3 && g_mx_scratch.ensure_bf16(static_cast<size_t>(T) * n_in)) {
                const int64_t x_blks = static_cast<int64_t>(T) * (n_in / QK_MXFP4);
                k_mx_q8_1_to_bf16<<<(x_blks + 7) / 8, 256, 0, S(stream)>>>(
                    xq, g_mx_scratch.x_bf16, x_blks);
                const dim3 grid128(n_out / 128, max_y, 1);
                k_mxfp4_grouped_wmma_up_relu2_bf16_m128<<<grid128, 256, 0, S(stream)>>>(
                    static_cast<const uint8_t*>(W), expert_bytes,
                    g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
                    g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
                    k, g_mx_scratch.x_bf16, static_cast<uint16_t*>(out_q8), n_in, n_out, relu_limit);
                return last();
            }
            if (x_per_id != 1 && g_mx_scratch.ensure_bf16(static_cast<size_t>(T) * n_in)) {
                const int64_t x_blks = static_cast<int64_t>(T) * (n_in / QK_MXFP4);
                k_mx_q8_1_to_bf16<<<(x_blks + 7) / 8, 256, 0, S(stream)>>>(
                    xq, g_mx_scratch.x_bf16, x_blks);
                const dim3 grid128(n_out / 128, max_y, 1);
                k_mxfp4_grouped_wmma_up_relu2_q8_m128_bf16x<<<grid128, 256, 0, S(stream)>>>(
                    static_cast<const uint8_t*>(W), expert_bytes,
                    g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
                    g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
                    k, g_mx_scratch.x_bf16, x_per_id, yq, n_in, n_out, relu_limit);
            } else {
                k_mxfp4_grouped_wmma_up_relu2_q8_m64<<<grid, 256, 0, S(stream)>>>(
                    static_cast<const uint8_t*>(W), expert_bytes,
                    g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
                    g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
                    k, xq, x_per_id, yq, n_in, n_out, relu_limit);
            }
        } else {
            k_mxfp4_grouped_wmma_up_relu2_q8<<<grid, 256, 0, S(stream)>>>(
                static_cast<const uint8_t*>(W), expert_bytes,
                g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
                g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
                k, xq, x_per_id, yq, n_in, n_out, relu_limit);
        }
        return last();
    }
#endif
    const dim3 grid(n_out / 32, max_y, 1);
    k_mxfp4_up_relu2_q8_grouped<<<grid, 256, 0, S(stream)>>>(
        static_cast<const uint8_t*>(W), expert_bytes,
        g_mx_scratch.grp_exp, g_mx_scratch.grp_off,
        g_mx_scratch.grp_pairs, g_mx_scratch.grp_n_active,
        k, xq, x_per_id, yq, n_in, n_out, relu_limit);
    return last();
}

}  // extern "C"
