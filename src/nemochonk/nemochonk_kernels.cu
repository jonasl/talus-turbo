// Core NemoChonk HIP kernels:
// - Wide-residual HC (including fused hc_read_norm_q8 and hc_write_read_norm_q8)
// - Norms, clamped ReLU^2 (+ fused Q8_1 variants), embeddings, argmax (+ softmax top-1 prob)
// - Lossless packed Q8_0 (STRATA_Q8_PACKED, 0 extra VRAM): persistent 4-lane/block streaming
//   Wave32 sudot4 (T=1..7) + aligned int4 direct Wave32 INT8 WMMA (T>=8)
// - MoE router & fused combine+norm+Q8_1
//
// RDNA3/3.5 (gfx1151) packed Q8_0 streaming / INT8 WMMA designs adapted from Talus/Strata
// native_mmvq.cu & rdna_mmvq.cu (MIT).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "talus_nemochonk_kernels.h"
#include "nemochonk_lt.hpp"

namespace {

constexpr int WS = 32;
constexpr int Q8P_PERSIST_GRID = 640;
constexpr int Q8P_PERSIST_MAX_IN = 4096;

inline int last() { return static_cast<int>(hipGetLastError()); }
inline hipStream_t S(void* s) { return reinterpret_cast<hipStream_t>(s); }

// Zero-extra-VRAM W8A8 (iu8 WMMA) dense trunk prefill toggle (-1 = read TALUS_NEMOCHONK_PF_I8 once).
std::atomic<int> g_prefill_i8{-1};

inline bool prefill_i8_enabled() {
    int v = g_prefill_i8.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* env = std::getenv("TALUS_NEMOCHONK_PF_I8");
        v = (env && env[0] != '\0' && std::atoi(env) != 0) ? 1 : 0;
        int expected = -1;
        if (!g_prefill_i8.compare_exchange_strong(expected, v, std::memory_order_relaxed)) {
            v = expected;
        }
    }
    return v != 0;
}

// Opt-in Hadamard-rotated W4A4 (iu4 WMMA) dense trunk prefill toggle (-1 = read TALUS_NEMOCHONK_PF_I4 once).
std::atomic<int> g_prefill_i4{-1};

inline bool prefill_i4_enabled() {
    int v = g_prefill_i4.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* env = std::getenv("TALUS_NEMOCHONK_PF_I4");
        v = (env && env[0] != '\0' && std::atoi(env) != 0) ? 1 : 0;
        int expected = -1;
        if (!g_prefill_i4.compare_exchange_strong(expected, v, std::memory_order_relaxed)) {
            v = expected;
        }
    }
    return v != 0;
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define TKN_GFX11 1
#else
#define TKN_GFX11 0
#endif

__device__ __forceinline__ float warp_sum(float v) {
#if TKN_GFX11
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

__device__ __forceinline__ int dot4_s8(int w, int a, int acc) {
#if TKN_GFX11 || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    const int8_t* wb = reinterpret_cast<const int8_t*>(&w);
    const int8_t* ab = reinterpret_cast<const int8_t*>(&a);
    return acc + int(wb[0]) * ab[0] + int(wb[1]) * ab[1] + int(wb[2]) * ab[2] + int(wb[3]) * ab[3];
#endif
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + expf(-x));
}

struct block_q4_0 {
    __half d;
    uint8_t qs[16];
};
static_assert(sizeof(block_q4_0) == 18, "q4_0 size");

struct block_q5_0 {
    __half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
static_assert(sizeof(block_q5_0) == 22, "q5_0 size");

struct block_q6_0 {
    __half d;
    uint8_t ql[16];
    uint8_t qh[8];
};
static_assert(sizeof(block_q6_0) == 26, "q6_0 size");

struct block_q8_0 {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "q8_0 size");

struct block_q8_1 {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_1) == 36, "q8_1 size");

// Saturate finite floats to FP16 range (preserving NaN) so massive activations never overflow to +-inf.
__device__ __forceinline__ float hf_sat(float v) {
    return isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f);
}

// Write one 32-element block_q8_1 from a warp holding 1 element per lane (v).
// Stores (d, s = d * sum(q)) in ds so Q4_0 / Q5_0 / Q6_0 offset dots are exact!
__device__ __forceinline__ void warp_write_q8_1(float v, block_q8_1* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));
    const float s = d * warp_sum(static_cast<float>(q));
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst->ds = __floats2half2_rn(hf_sat(d), hf_sat(s));
    }
}

// Fixed device scratch for fallback tkn_linear() Q8_1 quantization (lazy-allocated once, graph-safe).
struct ActQ8Scratch {
    block_q8_1* ptr = nullptr;
    size_t cap_blocks = 0;

    block_q8_1* ensure(size_t need_blocks) {
        if (need_blocks <= cap_blocks && ptr != nullptr) return ptr;
        // Pre-size >= 524288 blocks (18 MiB, covers T=4096 x 4096) so HIP graphs never see a realloc!
        const size_t alloc_blocks = (need_blocks > 524288) ? need_blocks : 524288;
        if (ptr) (void)hipFree(ptr);
        ptr = nullptr;
        cap_blocks = 0;
        if (hipMalloc(&ptr, alloc_blocks * sizeof(block_q8_1)) != hipSuccess) return nullptr;
        cap_blocks = alloc_blocks;
        return ptr;
    }
};

static ActQ8Scratch g_q8_scratch;

// Reusable FP16 prefill scratch for 38-TFLOPS hipBLASLt Q8_0 GEMMs (T >= 32, lazy-allocated once).
struct PrefillF16Scratch {
    __half* w_f16 = nullptr;
    size_t w_cap = 0;
    __half* x_f16 = nullptr;
    size_t x_cap = 0;
    __half* y_f16 = nullptr;
    size_t y_cap = 0;

    bool ensure(size_t w_n, size_t x_n, size_t y_n) {
        if (w_n > w_cap || !w_f16) {
            const size_t alloc = (w_n > (40ULL << 20)) ? w_n : (40ULL << 20);  // >= 80 MiB (covers 3072*12288)
            if (w_f16) (void)hipFree(w_f16);
            w_f16 = nullptr; w_cap = 0;
            if (hipMalloc(&w_f16, alloc * sizeof(__half)) != hipSuccess) return false;
            w_cap = alloc;
        }
        if (x_n > x_cap || !x_f16) {
            const size_t alloc = (x_n > (16ULL << 20)) ? x_n : (16ULL << 20);  // >= 32 MiB
            if (x_f16) (void)hipFree(x_f16);
            x_f16 = nullptr; x_cap = 0;
            if (hipMalloc(&x_f16, alloc * sizeof(__half)) != hipSuccess) return false;
            x_cap = alloc;
        }
        if (y_n > y_cap || !y_f16) {
            const size_t alloc = (y_n > (16ULL << 20)) ? y_n : (16ULL << 20);  // >= 32 MiB
            if (y_f16) (void)hipFree(y_f16);
            y_f16 = nullptr; y_cap = 0;
            if (hipMalloc(&y_f16, alloc * sizeof(__half)) != hipSuccess) return false;
            y_cap = alloc;
        }
        return true;
    }
};

static PrefillF16Scratch g_pf_f16;

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t r = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + r) >> 16);
}

// Fast vectorized Q8_0 -> BF16 dequant: 1 warp per 32-element block, 8 warps/block (zero overflow, 41 TFLOPS!).
__global__ void __launch_bounds__(256) k_dequant_q8_0_to_bf16(
    const block_q8_0* __restrict__ src, uint16_t* __restrict__ dst, int64_t n_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (ib >= n_blocks) return;
    const block_q8_0* b = src + ib;
    const float d = __half2float(b->d);
    dst[ib * 32 + lane] = f32_to_bf16_rn(d * static_cast<float>(b->qs[lane]));
}

__global__ void __launch_bounds__(256) k_dequant_q8_0_packed_to_bf16(
    const void* __restrict__ src, int64_t n_out_total, int64_t n_in,
    uint16_t* __restrict__ dst, int64_t n_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (ib >= n_blocks) return;
    const auto* qs = static_cast<const int8_t*>(src);
    const auto* dpl = reinterpret_cast<const __half*>(qs + n_out_total * n_in);
    const float d = __half2float(dpl[ib]);
    dst[ib * 32 + lane] = f32_to_bf16_rn(d * static_cast<float>(qs[ib * 32 + lane]));
}

__global__ void __launch_bounds__(256) k_pack_q8_0(
    const block_q8_0* __restrict__ src, void* __restrict__ dst,
    int64_t n_rows, int64_t n_in) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n_blocks = n_rows * (n_in >> 5);
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (ib >= n_blocks) return;
    const block_q8_0* b = src + ib;
    auto* qs = static_cast<int8_t*>(dst);
    auto* dpl = reinterpret_cast<__half*>(qs + n_rows * n_in);
    qs[ib * 32 + lane] = b->qs[lane];
    if (lane == 0) dpl[ib] = b->d;
}

__global__ void __launch_bounds__(256) k_dequant_q8_1_to_bf16(
    const block_q8_1* __restrict__ src, uint16_t* __restrict__ dst, int64_t n_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (ib >= n_blocks) return;
    const block_q8_1* b = src + ib;
    const float d = __low2float(b->ds);
    dst[ib * 32 + lane] = f32_to_bf16_rn(d * static_cast<float>(b->qs[lane]));
}

__global__ void __launch_bounds__(256) k_dequant_q4_0_to_bf16(
    const block_q4_0* __restrict__ src, uint16_t* __restrict__ dst, int64_t n_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (ib >= n_blocks) return;
    const block_q4_0* b = src + ib;
    const float d = __half2float(b->d);
    const uint8_t qb = b->qs[lane & 15];
    const int q = (lane < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
    dst[ib * 32 + lane] = f32_to_bf16_rn(d * static_cast<float>(q - 8));
}

__global__ void __launch_bounds__(256) k_dequant_q5_0_to_bf16(
    const block_q5_0* __restrict__ src, uint16_t* __restrict__ dst, int64_t n_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (ib >= n_blocks) return;
    const block_q5_0* b = src + ib;
    const float d = __half2float(b->d);
    const uint8_t qb = b->qs[lane & 15];
    const int lo = (lane < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
    const int hi = (b->qh[lane >> 3] >> (lane & 7)) & 1;
    dst[ib * 32 + lane] = f32_to_bf16_rn(d * static_cast<float>((lo | (hi << 4)) - 16));
}

__global__ void __launch_bounds__(256) k_dequant_q6_0_to_bf16(
    const block_q6_0* __restrict__ src, uint16_t* __restrict__ dst, int64_t n_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (ib >= n_blocks) return;
    const block_q6_0* b = src + ib;
    const float d = __half2float(b->d);
    const uint8_t qb = b->ql[lane & 15];
    const int lo = (lane < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
    const int hi = (b->qh[lane >> 2] >> ((lane & 3) * 2)) & 3;
    dst[ib * 32 + lane] = f32_to_bf16_rn(d * static_cast<float>((lo | (hi << 4)) - 32));
}

// ---- On-the-fly GPU requantization kernels: Q8_0 -> Q4_0 / Q5_0 / Q6_0 (1 thread per 32-elem block) ----
__global__ void __launch_bounds__(256) k_requant_q8_0_to_q4_0(
    const block_q8_0* __restrict__ src, block_q4_0* __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ib >= n_blocks) return;
    const block_q8_0 b = src[ib];
    const float d8 = __half2float(b.d);
    float amax = 0.0f;
    float max_v = 0.0f;
    float vals[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = d8 * static_cast<float>(b.qs[j]);
        vals[j] = v;
        if (fabsf(v) > amax) {
            amax = fabsf(v);
            max_v = v;
        }
    }
    const float d = max_v / -8.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    block_q4_0 out;
    out.d = __float2half(d);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int q0 = max(0, min(15, static_cast<int>(vals[j] * id + 8.5f)));
        const int q1 = max(0, min(15, static_cast<int>(vals[j + 16] * id + 8.5f)));
        out.qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
    dst[ib] = out;
}

__global__ void __launch_bounds__(256) k_requant_q8_0_to_q5_0(
    const block_q8_0* __restrict__ src, block_q5_0* __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ib >= n_blocks) return;
    const block_q8_0 b = src[ib];
    const float d8 = __half2float(b.d);
    float amax = 0.0f;
    float max_v = 0.0f;
    float vals[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = d8 * static_cast<float>(b.qs[j]);
        vals[j] = v;
        if (fabsf(v) > amax) {
            amax = fabsf(v);
            max_v = v;
        }
    }
    const float d = max_v / -16.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    block_q5_0 out;
    out.d = __float2half(d);
    uint32_t qh = 0u;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int q0 = max(0, min(31, static_cast<int>(vals[j] * id + 16.5f)));
        const int q1 = max(0, min(31, static_cast<int>(vals[j + 16] * id + 16.5f)));
        out.qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        qh |= static_cast<uint32_t>((q0 >> 4) & 1) << j;
        qh |= static_cast<uint32_t>((q1 >> 4) & 1) << (j + 16);
    }
    out.qh[0] = static_cast<uint8_t>(qh & 0xFFu);
    out.qh[1] = static_cast<uint8_t>((qh >> 8) & 0xFFu);
    out.qh[2] = static_cast<uint8_t>((qh >> 16) & 0xFFu);
    out.qh[3] = static_cast<uint8_t>((qh >> 24) & 0xFFu);
    dst[ib] = out;
}

__global__ void __launch_bounds__(256) k_requant_q8_0_to_q6_0(
    const block_q8_0* __restrict__ src, block_q6_0* __restrict__ dst, int64_t n_blocks) {
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ib >= n_blocks) return;
    const block_q8_0 b = src[ib];
    const float d8 = __half2float(b.d);
    float amax = 0.0f;
    float max_v = 0.0f;
    float vals[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = d8 * static_cast<float>(b.qs[j]);
        vals[j] = v;
        if (fabsf(v) > amax) {
            amax = fabsf(v);
            max_v = v;
        }
    }
    const float d = max_v / -32.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    block_q6_0 out;
    out.d = __float2half(d);
    uint8_t q[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        q[j] = static_cast<uint8_t>(max(0, min(63, static_cast<int>(vals[j] * id + 32.5f))));
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        out.ql[j] = static_cast<uint8_t>((q[j] & 0x0Fu) | ((q[j + 16] & 0x0Fu) << 4));
    }
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        out.qh[g] = static_cast<uint8_t>(
            ((q[4 * g + 0] >> 4) & 3u)
          | (((q[4 * g + 1] >> 4) & 3u) << 2)
          | (((q[4 * g + 2] >> 4) & 3u) << 4)
          | (((q[4 * g + 3] >> 4) & 3u) << 6));
    }
    dst[ib] = out;
}

__global__ void __launch_bounds__(256) k_bf16_to_f32(
    const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i2 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n2 = n >> 1;
    if (i2 < n2) {
        const uint32_t pair = reinterpret_cast<const uint32_t*>(src)[i2];
        float2 v;
        v.x = __uint_as_float((pair & 0xFFFFu) << 16);
        v.y = __uint_as_float(pair & 0xFFFF0000u);
        reinterpret_cast<float2*>(dst)[i2] = v;
    } else if (i2 == n2 && (n & 1)) {
        dst[n - 1] = __uint_as_float(static_cast<uint32_t>(src[n - 1]) << 16);
    }
}

__global__ void __launch_bounds__(256) k_quantize_q8_1(const float* __restrict__ x,
                                                       block_q8_1* __restrict__ out,
                                                       int64_t n_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (ib >= n_blocks) return;
    warp_write_q8_1(x[ib * 32 + lane], out + ib, lane);
}

// ---- Wide-Residual (HC) + Fused Q8_1 variants ----

__global__ void k_hc_repeat(const float* __restrict__ x, float* __restrict__ streams,
                            int T, int n_stream, int n_embd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * n_embd;
    if (idx >= total) return;
    const int t = idx / n_embd;
    const int i = idx - t * n_embd;
    const float v = x[idx];
    float* dst = streams + static_cast<size_t>(t) * n_stream * n_embd + i;
    for (int s = 0; s < n_stream; ++s) {
        dst[static_cast<size_t>(s) * n_embd] = v;
    }
}

__global__ void k_hc_read_norm(const float* __restrict__ streams, const float* __restrict__ w_read,
                               const float* __restrict__ norm_w, float* __restrict__ out,
                               int n_stream, int n_embd, float eps) {
    __shared__ float sh[32];
    __shared__ float wr[8];
    const int t = blockIdx.x;
    if (threadIdx.x < n_stream) wr[threadIdx.x] = w_read[threadIdx.x];
    __syncthreads();

    const float* base = streams + static_cast<size_t>(t) * n_stream * n_embd;
    float* y = out + static_cast<size_t>(t) * n_embd;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n_stream; ++s) {
            acc += wr[s] * base[static_cast<size_t>(s) * n_embd + i];
        }
        y[i] = acc;
        ss += acc * acc;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / static_cast<float>(n_embd) + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        y[i] = y[i] * inv * (norm_w ? norm_w[i] : 1.0f);
    }
}

// Fused hc_read_norm + optional F32 output + Q8_1 quantization (n_embd % 32 == 0).
// Uses dynamic LDS (n_embd * 4 bytes) to avoid writing/reading intermediate unnormalized F32.
__global__ void __launch_bounds__(256) k_hc_read_norm_q8(
    const float* __restrict__ streams, const float* __restrict__ w_read,
    const float* __restrict__ norm_w, float* __restrict__ out_f32,
    block_q8_1* __restrict__ out_q8, int n_stream, int n_embd, float eps) {
    extern __shared__ float s_tmp[];
    __shared__ float sh[32];
    __shared__ float wr[8];
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = n_embd >> 5;
    if (threadIdx.x < n_stream) wr[threadIdx.x] = w_read[threadIdx.x];
    __syncthreads();

    const float* base = streams + static_cast<size_t>(t) * n_stream * n_embd;
    float ss = 0.0f;
    for (int ib = warp; ib < nb; ib += 8) {
        const int i = (ib << 5) + lane;
        float acc = 0.0f;
        for (int s = 0; s < n_stream; ++s) {
            acc += wr[s] * base[static_cast<size_t>(s) * n_embd + i];
        }
        s_tmp[i] = acc;
        ss += acc * acc;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / static_cast<float>(n_embd) + eps);

    float* yf = out_f32 ? (out_f32 + static_cast<size_t>(t) * n_embd) : nullptr;
    block_q8_1* yq = out_q8 + static_cast<size_t>(t) * nb;
    for (int ib = warp; ib < nb; ib += 8) {
        const int i = (ib << 5) + lane;
        const float v = s_tmp[i] * inv * (norm_w ? norm_w[i] : 1.0f);
        if (yf) yf[i] = v;
        warp_write_q8_1(v, yq + ib, lane);
    }
}

// Fused hc_write(streams, mix, w_write, update) + next hc_read_norm_q8(streams, next_w_read, next_norm_w).
// Eliminates an entire launch + full streams VRAM round-trip at every subblock boundary!
__global__ void __launch_bounds__(256) k_hc_write_read_norm_q8(
    float* __restrict__ streams, const float* __restrict__ mix,
    const float* __restrict__ w_write, const float* __restrict__ update,
    const float* __restrict__ next_w_read, const float* __restrict__ next_norm_w,
    float* __restrict__ next_out_f32, block_q8_1* __restrict__ next_out_q8,
    int n_stream, int n_embd, float eps) {
    extern __shared__ float s_tmp[];
    __shared__ float sh[32];
    __shared__ float m_sh[64];
    __shared__ float ww_sh[8];
    __shared__ float wr_sh[8];

    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = n_embd >> 5;
    if (threadIdx.x < n_stream * n_stream) m_sh[threadIdx.x] = mix[threadIdx.x];
    if (threadIdx.x < n_stream) {
        ww_sh[threadIdx.x] = w_write[threadIdx.x];
        wr_sh[threadIdx.x] = next_w_read[threadIdx.x];
    }
    __syncthreads();

    float* base = streams + static_cast<size_t>(t) * n_stream * n_embd;
    const float* upd = update + static_cast<size_t>(t) * n_embd;

    float ss = 0.0f;
    for (int ib = warp; ib < nb; ib += 8) {
        const int i = (ib << 5) + lane;
        float cur[8];
        for (int s = 0; s < n_stream; ++s) {
            cur[s] = base[static_cast<size_t>(s) * n_embd + i];
        }
        const float u = upd[i];
        float read_acc = 0.0f;
        for (int d = 0; d < n_stream; ++d) {
            float acc = ww_sh[d] * u;
            for (int s = 0; s < n_stream; ++s) {
                acc += m_sh[d * n_stream + s] * cur[s];
            }
            base[static_cast<size_t>(d) * n_embd + i] = acc;
            read_acc += wr_sh[d] * acc;
        }
        s_tmp[i] = read_acc;
        ss += read_acc * read_acc;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / static_cast<float>(n_embd) + eps);

    float* yf = next_out_f32 ? (next_out_f32 + static_cast<size_t>(t) * n_embd) : nullptr;
    block_q8_1* yq = next_out_q8 + static_cast<size_t>(t) * nb;
    for (int ib = warp; ib < nb; ib += 8) {
        const int i = (ib << 5) + lane;
        const float v = s_tmp[i] * inv * (next_norm_w ? next_norm_w[i] : 1.0f);
        if (yf) yf[i] = v;
        warp_write_q8_1(v, yq + ib, lane);
    }
}

// Register-resident fused optional hc_write + 1 or 2 hc_read_norm_q8 outputs in ONE streams VRAM pass!
// Eliminates both dynamic LDS round-trips (0 dynamic smem for n_embd <= 4096) AND inter-layer / MoE-shortcut
// redundant streams reads (~5.0 GB DRAM saved per 2048-token chunk!).
template <bool DO_WRITE, bool HAS_READ2, bool S3>
__global__ void __launch_bounds__(256) k_hc_write_read2_norm_q8_reg(
    float* __restrict__ streams,
    const float* __restrict__ mix, const float* __restrict__ w_write, const float* __restrict__ update,
    const float* __restrict__ w_read1, const float* __restrict__ norm_w1,
    float* __restrict__ out_f32_1, block_q8_1* __restrict__ out_q8_1,
    const float* __restrict__ w_read2, const float* __restrict__ norm_w2,
    float* __restrict__ out_f32_2, block_q8_1* __restrict__ out_q8_2,
    int n_stream, int n_embd, float eps) {
    __shared__ float sh[32];
    __shared__ float m_sh[64];
    __shared__ float ww_sh[8];
    __shared__ float wr1_sh[8];
    __shared__ float wr2_sh[8];

    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = n_embd >> 5;

    if constexpr (DO_WRITE) {
        if (threadIdx.x < n_stream * n_stream) m_sh[threadIdx.x] = mix[threadIdx.x];
        if (threadIdx.x < n_stream) ww_sh[threadIdx.x] = w_write[threadIdx.x];
    }
    if (threadIdx.x < n_stream) {
        wr1_sh[threadIdx.x] = w_read1[threadIdx.x];
        if constexpr (HAS_READ2) wr2_sh[threadIdx.x] = w_read2[threadIdx.x];
    }
    __syncthreads();

    float* base = streams + static_cast<size_t>(t) * n_stream * n_embd;
    const float* upd = DO_WRITE ? (update + static_cast<size_t>(t) * n_embd) : nullptr;

    float reg1[16];
    float reg2[16];
    float ss1 = 0.0f;
    float ss2 = 0.0f;
    int k = 0;

    if constexpr (S3) {
        const float wr1_0 = wr1_sh[0], wr1_1 = wr1_sh[1], wr1_2 = wr1_sh[2];
        const float wr2_0 = HAS_READ2 ? wr2_sh[0] : 0.0f;
        const float wr2_1 = HAS_READ2 ? wr2_sh[1] : 0.0f;
        const float wr2_2 = HAS_READ2 ? wr2_sh[2] : 0.0f;
        const float ww0 = DO_WRITE ? ww_sh[0] : 0.0f;
        const float ww1 = DO_WRITE ? ww_sh[1] : 0.0f;
        const float ww2 = DO_WRITE ? ww_sh[2] : 0.0f;
        const float m00 = DO_WRITE ? m_sh[0] : 0.0f, m01 = DO_WRITE ? m_sh[1] : 0.0f, m02 = DO_WRITE ? m_sh[2] : 0.0f;
        const float m10 = DO_WRITE ? m_sh[3] : 0.0f, m11 = DO_WRITE ? m_sh[4] : 0.0f, m12 = DO_WRITE ? m_sh[5] : 0.0f;
        const float m20 = DO_WRITE ? m_sh[6] : 0.0f, m21 = DO_WRITE ? m_sh[7] : 0.0f, m22 = DO_WRITE ? m_sh[8] : 0.0f;

        for (int ib = warp; ib < nb; ib += 8, ++k) {
            const int i = (ib << 5) + lane;
            float s0 = base[i];
            float s1 = base[static_cast<size_t>(n_embd) + i];
            float s2 = base[static_cast<size_t>(2 * n_embd) + i];
            if constexpr (DO_WRITE) {
                const float u = upd[i];
                const float n0 = ww0 * u + m00 * s0 + m01 * s1 + m02 * s2;
                const float n1 = ww1 * u + m10 * s0 + m11 * s1 + m12 * s2;
                const float n2 = ww2 * u + m20 * s0 + m21 * s1 + m22 * s2;
                base[i] = n0;
                base[static_cast<size_t>(n_embd) + i] = n1;
                base[static_cast<size_t>(2 * n_embd) + i] = n2;
                s0 = n0; s1 = n1; s2 = n2;
            }
            const float a1 = wr1_0 * s0 + wr1_1 * s1 + wr1_2 * s2;
            reg1[k] = a1;
            ss1 += a1 * a1;
            if constexpr (HAS_READ2) {
                const float a2 = wr2_0 * s0 + wr2_1 * s1 + wr2_2 * s2;
                reg2[k] = a2;
                ss2 += a2 * a2;
            }
        }
    } else {
        for (int ib = warp; ib < nb; ib += 8, ++k) {
            const int i = (ib << 5) + lane;
            float cur[8];
            for (int s = 0; s < n_stream; ++s) {
                cur[s] = base[static_cast<size_t>(s) * n_embd + i];
            }
            float a1 = 0.0f;
            float a2 = 0.0f;
            if constexpr (DO_WRITE) {
                const float u = upd[i];
                for (int d = 0; d < n_stream; ++d) {
                    float acc = ww_sh[d] * u;
                    for (int s = 0; s < n_stream; ++s) acc += m_sh[d * n_stream + s] * cur[s];
                    base[static_cast<size_t>(d) * n_embd + i] = acc;
                    a1 += wr1_sh[d] * acc;
                    if constexpr (HAS_READ2) a2 += wr2_sh[d] * acc;
                }
            } else {
                for (int s = 0; s < n_stream; ++s) {
                    a1 += wr1_sh[s] * cur[s];
                    if constexpr (HAS_READ2) a2 += wr2_sh[s] * cur[s];
                }
            }
            reg1[k] = a1;
            ss1 += a1 * a1;
            if constexpr (HAS_READ2) {
                reg2[k] = a2;
                ss2 += a2 * a2;
            }
        }
    }

    const float inv1 = rsqrtf(block_sum(ss1, sh) / static_cast<float>(n_embd) + eps);
    float inv2 = 0.0f;
    if constexpr (HAS_READ2) {
        inv2 = rsqrtf(block_sum(ss2, sh) / static_cast<float>(n_embd) + eps);
    }

    float* yf1 = out_f32_1 ? (out_f32_1 + static_cast<size_t>(t) * n_embd) : nullptr;
    block_q8_1* yq1 = out_q8_1 + static_cast<size_t>(t) * nb;
    float* yf2 = (HAS_READ2 && out_f32_2) ? (out_f32_2 + static_cast<size_t>(t) * n_embd) : nullptr;
    block_q8_1* yq2 = HAS_READ2 ? (out_q8_2 + static_cast<size_t>(t) * nb) : nullptr;

    k = 0;
    for (int ib = warp; ib < nb; ib += 8, ++k) {
        const int i = (ib << 5) + lane;
        const float v1 = reg1[k] * inv1 * (norm_w1 ? norm_w1[i] : 1.0f);
        if (yf1) yf1[i] = v1;
        warp_write_q8_1(v1, yq1 + ib, lane);
        if constexpr (HAS_READ2) {
            const float v2 = reg2[k] * inv2 * (norm_w2 ? norm_w2[i] : 1.0f);
            if (yf2) yf2[i] = v2;
            warp_write_q8_1(v2, yq2 + ib, lane);
        }
    }
}

__global__ void __launch_bounds__(256) k_hc_read(
    const float* __restrict__ streams, const float* __restrict__ w_read,
    float* __restrict__ out, int T, int n_stream, int n_embd) {
    const int pick = (n_stream < 0) ? ((-n_stream) - 1) : -1;
    const int ns = (n_stream < 0) ? 3 : n_stream;
    __shared__ float wr[8];
    if (threadIdx.x < ns) {
        if (pick >= 0) {
            wr[threadIdx.x] = (threadIdx.x == pick) ? 1.0f : 0.0f;
        } else {
            wr[threadIdx.x] = w_read ? w_read[threadIdx.x] : (1.0f / static_cast<float>(ns));
        }
    }
    __syncthreads();
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(T) * n_embd;
    if (idx >= total) return;
    const int64_t t = idx / n_embd;
    const int64_t i = idx - t * n_embd;
    const float* base = streams + t * ns * n_embd + i;
    float acc = 0.0f;
    for (int s = 0; s < ns; ++s) {
        acc += wr[s] * base[static_cast<size_t>(s) * n_embd];
    }
    out[idx] = acc;
}

__global__ void k_hc_write(float* __restrict__ streams, const float* __restrict__ mix,
                           const float* __restrict__ w_write, const float* __restrict__ update,
                           int T, int n_stream, int n_embd) {
    __shared__ float m_sh[64];
    __shared__ float ww_sh[8];
    if (threadIdx.x < n_stream * n_stream) m_sh[threadIdx.x] = mix[threadIdx.x];
    if (threadIdx.x < n_stream) ww_sh[threadIdx.x] = w_write[threadIdx.x];
    __syncthreads();

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * n_embd;
    if (idx >= total) return;
    const int t = idx / n_embd;
    const int i = idx - t * n_embd;

    float* base = streams + static_cast<size_t>(t) * n_stream * n_embd + i;
    float cur[8];
    for (int s = 0; s < n_stream; ++s) {
        cur[s] = base[static_cast<size_t>(s) * n_embd];
    }
    const float u = update[idx];
    for (int d = 0; d < n_stream; ++d) {
        float acc = ww_sh[d] * u;
        for (int s = 0; s < n_stream; ++s) {
            acc += m_sh[d * n_stream + s] * cur[s];
        }
        base[static_cast<size_t>(d) * n_embd] = acc;
    }
}

// ---- Generic norms / elementwise / embed / argmax ----

__global__ void k_rms_norm(const float* __restrict__ x, const float* __restrict__ w,
                           float* __restrict__ y, int cols, float eps) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const float* xr = x + static_cast<size_t>(r) * cols;
    float* yr = y + static_cast<size_t>(r) * cols;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / static_cast<float>(cols) + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        yr[i] = xr[i] * inv * (w ? w[i] : 1.0f);
    }
}

__global__ void __launch_bounds__(256) k_rms_norm_q8(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ out_f32, block_q8_1* __restrict__ out_q8,
    int cols, float eps) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = cols >> 5;
    const float* xr = x + static_cast<size_t>(r) * cols;
    float ss = 0.0f;
    for (int ib = warp; ib < nb; ib += 8) {
        const float v = xr[(ib << 5) + lane];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / static_cast<float>(cols) + eps);

    float* yf = out_f32 ? (out_f32 + static_cast<size_t>(r) * cols) : nullptr;
    block_q8_1* yq = out_q8 + static_cast<size_t>(r) * nb;
    for (int ib = warp; ib < nb; ib += 8) {
        const int i = (ib << 5) + lane;
        const float v = xr[i] * inv * (w ? w[i] : 1.0f);
        if (yf) yf[i] = v;
        warp_write_q8_1(v, yq + ib, lane);
    }
}

__global__ void k_layer_norm(const float* __restrict__ x, const float* __restrict__ w,
                             const float* __restrict__ b, float* __restrict__ y,
                             int cols, float eps) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const float* xr = x + static_cast<size_t>(r) * cols;
    float* yr = y + static_cast<size_t>(r) * cols;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += xr[i];
    const float mean = block_sum(sum, sh) / static_cast<float>(cols);

    float var = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float d = xr[i] - mean;
        var += d * d;
    }
    const float inv = rsqrtf(block_sum(var, sh) / static_cast<float>(cols) + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = (xr[i] - mean) * inv;
        if (w) v *= w[i];
        if (b) v += b[i];
        yr[i] = v;
    }
}

__global__ void k_relu_clamp_sqr(const float* __restrict__ x, float* __restrict__ y,
                                 int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (limit > 0.0f) {
        v = limit * tanhf(v / limit);
    }
    v = v > 0.0f ? v : 0.0f;
    y[i] = v * v;
}

__global__ void __launch_bounds__(256) k_relu_clamp_sqr_q8(
    const float* __restrict__ x, block_q8_1* __restrict__ out_q8,
    int64_t n_blocks, float limit) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (ib >= n_blocks) return;
    float v = x[ib * 32 + lane];
    if (limit > 0.0f) v = limit * tanhf(v / limit);
    v = v > 0.0f ? (v * v) : 0.0f;
    warp_write_q8_1(v, out_q8 + ib, lane);
}

__global__ void k_add(float* __restrict__ y, const float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

__global__ void k_concat_norm2(const float* __restrict__ e, const float* __restrict__ enorm,
                               const float* __restrict__ h, const float* __restrict__ hnorm,
                               float* __restrict__ out, int cols, float eps) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const float* er = e + static_cast<size_t>(t) * cols;
    const float* hr = h + static_cast<size_t>(t) * cols;
    float* dst = out + static_cast<size_t>(t) * (2 * cols);

    float sse = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sse += er[i] * er[i];
    const float inve = rsqrtf(block_sum(sse, sh) / static_cast<float>(cols) + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        dst[i] = er[i] * inve * (enorm ? enorm[i] : 1.0f);
    }

    float ssh = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) ssh += hr[i] * hr[i];
    const float invh = rsqrtf(block_sum(ssh, sh) / static_cast<float>(cols) + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        dst[cols + i] = hr[i] * invh * (hnorm ? hnorm[i] : 1.0f);
    }
}

__global__ void __launch_bounds__(256) k_concat_norm2_q8(
    const float* __restrict__ e, const float* __restrict__ enorm,
    const float* __restrict__ h, const float* __restrict__ hnorm,
    block_q8_1* __restrict__ out_q8, int cols, float eps) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = cols >> 5;
    const float* er = e + static_cast<size_t>(t) * cols;
    const float* hr = h + static_cast<size_t>(t) * cols;
    block_q8_1* dst = out_q8 + static_cast<size_t>(t) * (2 * nb);

    float sse = 0.0f;
    for (int ib = warp; ib < nb; ib += 8) {
        const float v = er[(ib << 5) + lane];
        sse += v * v;
    }
    const float inve = rsqrtf(block_sum(sse, sh) / static_cast<float>(cols) + eps);
    for (int ib = warp; ib < nb; ib += 8) {
        const int i = (ib << 5) + lane;
        const float v = er[i] * inve * (enorm ? enorm[i] : 1.0f);
        warp_write_q8_1(v, dst + ib, lane);
    }

    float ssh = 0.0f;
    for (int ib = warp; ib < nb; ib += 8) {
        const float v = hr[(ib << 5) + lane];
        ssh += v * v;
    }
    const float invh = rsqrtf(block_sum(ssh, sh) / static_cast<float>(cols) + eps);
    for (int ib = warp; ib < nb; ib += 8) {
        const int i = (ib << 5) + lane;
        const float v = hr[i] * invh * (hnorm ? hnorm[i] : 1.0f);
        warp_write_q8_1(v, dst + nb + ib, lane);
    }
}

__global__ void k_embed_q8_0(const block_q8_0* __restrict__ table, const int32_t* __restrict__ tok,
                             float* __restrict__ out, int n_embd) {
    const int t = blockIdx.x;
    const int tid = tok[t];
    const int nb = n_embd / 32;
    const block_q8_0* row = table + static_cast<size_t>(tid) * nb;
    float* dst = out + static_cast<size_t>(t) * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const int ib = i >> 5;
        const int iq = i & 31;
        dst[i] = __half2float(row[ib].d) * static_cast<float>(row[ib].qs[iq]);
    }
}

__global__ void k_embed_bf16(const uint16_t* __restrict__ table, const int32_t* __restrict__ tok,
                             float* __restrict__ out, int n_embd) {
    const int t = blockIdx.x;
    const int tid = tok[t];
    const uint16_t* row = table + static_cast<size_t>(tid) * n_embd;
    float* dst = out + static_cast<size_t>(t) * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) dst[i] = bf16_to_f32(row[i]);
}

__global__ void k_embed_f16(const __half* __restrict__ table, const int32_t* __restrict__ tok,
                            float* __restrict__ out, int n_embd) {
    const int t = blockIdx.x;
    const int tid = tok[t];
    const __half* row = table + static_cast<size_t>(tid) * n_embd;
    float* dst = out + static_cast<size_t>(t) * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) dst[i] = __half2float(row[i]);
}

__global__ void k_embed_f32(const float* __restrict__ table, const int32_t* __restrict__ tok,
                            float* __restrict__ out, int n_embd) {
    const int t = blockIdx.x;
    const int tid = tok[t];
    const float* row = table + static_cast<size_t>(tid) * n_embd;
    float* dst = out + static_cast<size_t>(t) * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) dst[i] = row[i];
}

__global__ void k_argmax_rows(const float* __restrict__ x, int n, int ld, int32_t* __restrict__ out_idx) {
    __shared__ float sh_v[32];
    __shared__ int sh_i[32];
    const int r = blockIdx.x;
    const float* row = x + static_cast<size_t>(r) * ld;

    float best_v = -FLT_MAX;
    int best_i = 0;
    bool have = false;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        if (!isnan(v) && (!have || v > best_v || (v == best_v && i < best_i))) {
            best_v = v;
            best_i = i;
            have = true;
        }
    }
    if (!have) best_v = -INFINITY;

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(best_v, o, WS);
        const int oi = __shfl_xor(best_i, o, WS);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        sh_v[w] = best_v;
        sh_i[w] = best_i;
    }
    __syncthreads();
    if (w == 0) {
        float bv = (lane < nw) ? sh_v[lane] : -INFINITY;
        int bi = (lane < nw) ? sh_i[lane] : n;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, WS);
            const int oi = __shfl_xor(bi, o, WS);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) out_idx[r] = isfinite(bv) ? bi : -1;
    }
}

__global__ void k_argmax_prob_rows(const float* __restrict__ x, int n, int ld,
                                   int32_t* __restrict__ out_idx, float* __restrict__ out_prob) {
    __shared__ float sh_v[32];
    __shared__ int sh_i[32];
    __shared__ float s_max;
    const int r = blockIdx.x;
    const float* row = x + static_cast<size_t>(r) * ld;

    float best_v = -FLT_MAX;
    int best_i = 0;
    bool have = false;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        if (!isnan(v) && (!have || v > best_v || (v == best_v && i < best_i))) {
            best_v = v;
            best_i = i;
            have = true;
        }
    }
    if (!have) best_v = -INFINITY;

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(best_v, o, WS);
        const int oi = __shfl_xor(best_i, o, WS);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        sh_v[w] = best_v;
        sh_i[w] = best_i;
    }
    __syncthreads();
    if (w == 0) {
        float bv = (lane < nw) ? sh_v[lane] : -INFINITY;
        int bi = (lane < nw) ? sh_i[lane] : n;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, WS);
            const int oi = __shfl_xor(bi, o, WS);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            out_idx[r] = bi;
            s_max = bv;
        }
    }
    __syncthreads();
    const float mv = s_max;
    float esum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        if (!isnan(v)) esum += expf(v - mv);
    }
    const float denom = block_sum(esum, sh_v);
    if (threadIdx.x == 0) {
        out_prob[r] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
}

// ---- Packed Q8_0 x Q8_1 Wave32 sudot4 (1 warp/row, 4 rows/CTA, ZERO __syncthreads(), aligned int2 loads) ----
// 4 lanes per 32-element block (8 blocks/warp): 100% active on n_in = 768, 1536, 3072, 4096.
// Normal cached loads (no nontemporal bypass!) so Strix Halo 32 MiB MALL/L3 stays hot.
template <int TN>
__global__ void __launch_bounds__(128) k_q8p_matvec_t(
    const int8_t* __restrict__ qs,
    const __half* __restrict__ dpl,
    const block_q8_1* __restrict__ X,
    float* __restrict__ y,
    int n_in, int n_out, int t0, int T) {
    const int wv = threadIdx.x >> 5;     // 0..3
    const int lane = threadIdx.x & 31;   // 0..31
    const int row = blockIdx.x * 4 + wv;
    if (row >= n_out) return;

    const int nb = n_in >> 5;
    const int q_lane = lane & 3;         // 0..3 (4 lanes per 32B block -> 8B per lane)
    const int blk0 = lane >> 2;          // 0..7 (8 blocks per warp)
    const int kqs = 2 * q_lane;          // 0, 2, 4, 6
    const int8_t* qs_row = qs + static_cast<size_t>(row) * n_in;
    const __half* d_row = dpl + static_cast<size_t>(row) * nb;

    float acc[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[j] = 0.0f;

    for (int kbx = blk0; kbx < nb; kbx += 8) {
        const int2 v = reinterpret_cast<const int2*>(qs_row + kbx * 32)[q_lane];
        const float d0 = __half2float(d_row[kbx]);
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (t0 + j < T) {
                const block_q8_1* xb = X + static_cast<size_t>(t0 + j) * nb + kbx;
                const int2 u = reinterpret_cast<const int2*>(xb->qs)[q_lane];
                int sumi = 0;
                sumi = dot4_s8(v.x, u.x, sumi);
                sumi = dot4_s8(v.y, u.y, sumi);
                acc[j] = fmaf(d0 * __low2float(xb->ds), static_cast<float>(sumi), acc[j]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < TN; ++j) {
        if (t0 + j < T) {
            const float s = warp_sum(acc[j]);
            if (lane == 0) y[static_cast<size_t>(t0 + j) * n_out + row] = s;
        }
    }
}

// ---- Direct Wave32 INT8 WMMA GEMM for Packed Q8_0 x Q8_1 (T >= 8, aligned int4 loads!) ----
using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__global__ void __launch_bounds__(128) k_q8p_wmma(
    const int8_t* __restrict__ qs,
    const __half* __restrict__ dpl,
    const block_q8_1* __restrict__ X,
    float* __restrict__ y,
    int n_in, int n_out, int T) {
#if TKN_GFX11
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (blockIdx.x * 4 + wv) * 16;
    const int col0 = blockIdx.y * 16;
    const int ncols = min(16, T - col0);
    const int nb = n_in >> 5;

    __shared__ int s_x[16][8];
    __shared__ float s_xd[16];

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = 0; blk < nb; ++blk) {
        const int sc = tid >> 3;
        const int si = tid & 7;
        if (sc < ncols) {
            const block_q8_1* xb = X + static_cast<size_t>(col0 + sc) * nb + blk;
            s_x[sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
            if (si == 0) s_xd[sc] = __low2float(xb->ds);
        } else {
            s_x[sc][si] = 0;
            if (si == 0) s_xd[sc] = 0.0f;
        }
        __syncthreads();

        const int row = row0 + r16;
        v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
        float wd = 0.0f;
        if (row < n_out) {
            const size_t bidx = static_cast<size_t>(row) * nb + blk;
            wd = __half2float(dpl[bidx]);
            const int4* p16 = reinterpret_cast<const int4*>(qs + bidx * 32);
            const int4 lo = p16[0];
            const int4 hi = p16[1];
            a0[0] = lo.x; a0[1] = lo.y; a0[2] = lo.z; a0[3] = lo.w;
            a1[0] = hi.x; a1[1] = hi.y; a1[2] = hi.z; a1[3] = hi.w;
        }
        v4i b0 = {s_x[r16][0], s_x[r16][1], s_x[r16][2], s_x[r16][3]};
        v4i b1 = {s_x[r16][4], s_x[r16][5], s_x[r16][6], s_x[r16][7]};
        v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci, false);
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci, false);

        const float xd = s_xd[r16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wdk = __shfl(wd, 2 * k + half, WS);
            acc[k] = fmaf(wdk * xd, static_cast<float>(ci[k]), acc[k]);
        }
        __syncthreads();
    }

    if (r16 < ncols) {
        const size_t col = static_cast<size_t>(col0 + r16);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[col * n_out + out_row] = acc[k];
        }
    }
#else
    (void)qs; (void)dpl; (void)X; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- Wave32 sudot4 matvec kernels for Q4_0 / Q5_0 / Q6_0 x Q8_1 (1 lane per 32-elem block, 4 rows/CTA) ----
template <int TN>
__global__ void __launch_bounds__(128) k_q4_0_q8_1_matvec_t(
    const block_q4_0* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ y,
    int n_in, int n_out, int t0, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    const int nb = n_in >> 5;
    const block_q4_0* wrow = W + static_cast<size_t>(r) * nb;

    float acc[TN];
#pragma unroll
    for (int k = 0; k < TN; ++k) acc[k] = 0.0f;

    for (int ib = lane; ib < nb; ib += 32) {
        const block_q4_0* wb = wrow + ib;
        const float wd = __half2float(wb->d);
        const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
        int w_lo[4], w_hi[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t v = static_cast<uint32_t>(q16[2 * g]) | (static_cast<uint32_t>(q16[2 * g + 1]) << 16);
            w_lo[g] = static_cast<int>(v & 0x0F0F0F0Fu);
            w_hi[g] = static_cast<int>((v >> 4) & 0x0F0F0F0Fu);
        }
#pragma unroll
        for (int k = 0; k < TN; ++k) {
            if (t0 + k < T) {
                const block_q8_1* xb = X + static_cast<size_t>(t0 + k) * nb + ib;
                const int* x32 = reinterpret_cast<const int*>(xb->qs);
                int sumi = 0;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    sumi = dot4_s8(w_lo[g], x32[g], sumi);
                    sumi = dot4_s8(w_hi[g], x32[4 + g], sumi);
                }
                const float2 ds = __half22float2(xb->ds);
                acc[k] = fmaf(wd, fmaf(ds.x, static_cast<float>(sumi), -8.0f * ds.y), acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < TN; ++k) {
        if (t0 + k < T) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) y[static_cast<size_t>(t0 + k) * n_out + r] = v;
        }
    }
}

template <int TN>
__global__ void __launch_bounds__(128) k_q5_0_q8_1_matvec_t(
    const block_q5_0* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ y,
    int n_in, int n_out, int t0, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    const int nb = n_in >> 5;
    const block_q5_0* wrow = W + static_cast<size_t>(r) * nb;

    float acc[TN];
#pragma unroll
    for (int k = 0; k < TN; ++k) acc[k] = 0.0f;

    for (int ib = lane; ib < nb; ib += 32) {
        const block_q5_0* wb = wrow + ib;
        const float wd = __half2float(wb->d);
        const auto* h16 = reinterpret_cast<const uint16_t*>(wb->qh);
        const uint32_t qh = static_cast<uint32_t>(h16[0]) | (static_cast<uint32_t>(h16[1]) << 16);
        const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
        int w_lo[4], w_hi[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t v = static_cast<uint32_t>(q16[2 * g]) | (static_cast<uint32_t>(q16[2 * g + 1]) << 16);
            const uint32_t h_lo = ((qh >> (4 * g + 0)) & 1u) << 4
                                | ((qh >> (4 * g + 1)) & 1u) << 12
                                | ((qh >> (4 * g + 2)) & 1u) << 20
                                | ((qh >> (4 * g + 3)) & 1u) << 28;
            const uint32_t h_hi = ((qh >> (16 + 4 * g + 0)) & 1u) << 4
                                | ((qh >> (16 + 4 * g + 1)) & 1u) << 12
                                | ((qh >> (16 + 4 * g + 2)) & 1u) << 20
                                | ((qh >> (16 + 4 * g + 3)) & 1u) << 28;
            w_lo[g] = static_cast<int>((v & 0x0F0F0F0Fu) | h_lo);
            w_hi[g] = static_cast<int>(((v >> 4) & 0x0F0F0F0Fu) | h_hi);
        }
#pragma unroll
        for (int k = 0; k < TN; ++k) {
            if (t0 + k < T) {
                const block_q8_1* xb = X + static_cast<size_t>(t0 + k) * nb + ib;
                const int* x32 = reinterpret_cast<const int*>(xb->qs);
                int sumi = 0;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    sumi = dot4_s8(w_lo[g], x32[g], sumi);
                    sumi = dot4_s8(w_hi[g], x32[4 + g], sumi);
                }
                const float2 ds = __half22float2(xb->ds);
                acc[k] = fmaf(wd, fmaf(ds.x, static_cast<float>(sumi), -16.0f * ds.y), acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < TN; ++k) {
        if (t0 + k < T) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) y[static_cast<size_t>(t0 + k) * n_out + r] = v;
        }
    }
}

template <int TN>
__global__ void __launch_bounds__(128) k_q6_0_q8_1_matvec_t(
    const block_q6_0* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ y,
    int n_in, int n_out, int t0, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    const int nb = n_in >> 5;
    const block_q6_0* wrow = W + static_cast<size_t>(r) * nb;

    float acc[TN];
#pragma unroll
    for (int k = 0; k < TN; ++k) acc[k] = 0.0f;

    for (int ib = lane; ib < nb; ib += 32) {
        const block_q6_0* wb = wrow + ib;
        const float wd = __half2float(wb->d);
        const auto* q16 = reinterpret_cast<const uint16_t*>(wb->ql);
        int w_lo[4], w_hi[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t v = static_cast<uint32_t>(q16[2 * g]) | (static_cast<uint32_t>(q16[2 * g + 1]) << 16);
            const uint32_t hb0 = wb->qh[g];
            const uint32_t hb1 = wb->qh[4 + g];
            const uint32_t h_lo = ((hb0 & 3u) << 4)
                                | (((hb0 >> 2) & 3u) << 12)
                                | (((hb0 >> 4) & 3u) << 20)
                                | (((hb0 >> 6) & 3u) << 28);
            const uint32_t h_hi = ((hb1 & 3u) << 4)
                                | (((hb1 >> 2) & 3u) << 12)
                                | (((hb1 >> 4) & 3u) << 20)
                                | (((hb1 >> 6) & 3u) << 28);
            w_lo[g] = static_cast<int>((v & 0x0F0F0F0Fu) | h_lo);
            w_hi[g] = static_cast<int>(((v >> 4) & 0x0F0F0F0Fu) | h_hi);
        }
#pragma unroll
        for (int k = 0; k < TN; ++k) {
            if (t0 + k < T) {
                const block_q8_1* xb = X + static_cast<size_t>(t0 + k) * nb + ib;
                const int* x32 = reinterpret_cast<const int*>(xb->qs);
                int sumi = 0;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    sumi = dot4_s8(w_lo[g], x32[g], sumi);
                    sumi = dot4_s8(w_hi[g], x32[4 + g], sumi);
                }
                const float2 ds = __half22float2(xb->ds);
                acc[k] = fmaf(wd, fmaf(ds.x, static_cast<float>(sumi), -32.0f * ds.y), acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < TN; ++k) {
        if (t0 + k < T) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) y[static_cast<size_t>(t0 + k) * n_out + r] = v;
        }
    }
}

// ---- Unpacked Q8_0 x Q8_1 (kept for unit tests & non-packed fallback) ----
template <int TN>
__global__ void __launch_bounds__(128) k_q8_0_q8_1_matvec_t(
    const block_q8_0* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ y,
    int n_in, int n_out, int t0, int T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    const int nb = n_in / 32;
    const block_q8_0* wrow = W + static_cast<size_t>(r) * nb;

    float acc[TN];
#pragma unroll
    for (int k = 0; k < TN; ++k) acc[k] = 0.0f;

    for (int ib = lane; ib < nb; ib += 32) {
        const block_q8_0* wb = wrow + ib;
        const float wd = __half2float(wb->d);
        const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
        int w32[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            w32[i] = static_cast<int>(q16[2 * i]) | (static_cast<int>(q16[2 * i + 1]) << 16);
        }
#pragma unroll
        for (int k = 0; k < TN; ++k) {
            if (t0 + k < T) {
                const block_q8_1* xb = X + static_cast<size_t>(t0 + k) * nb + ib;
                const int* x32 = reinterpret_cast<const int*>(xb->qs);
                int sumi = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sumi = dot4_s8(w32[i], x32[i], sumi);
                }
                acc[k] = fmaf(wd * __low2float(xb->ds), static_cast<float>(sumi), acc[k]);
            }
        }
    }

#pragma unroll
    for (int k = 0; k < TN; ++k) {
        if (t0 + k < T) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) y[static_cast<size_t>(t0 + k) * n_out + r] = v;
        }
    }
}

__global__ void __launch_bounds__(128) k_q8_0_q8_1_wmma(
    const block_q8_0* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ y,
    int n_in, int n_out, int T) {
#if TKN_GFX11
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (blockIdx.x * 4 + wv) * 16;
    const int col0 = blockIdx.y * 16;
    const int ncols = min(16, T - col0);
    const int nb = n_in / 32;

    __shared__ int s_x[16][8];
    __shared__ float s_xd[16];

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = 0; blk < nb; ++blk) {
        const int sc = tid >> 3;
        const int si = tid & 7;
        if (sc < ncols) {
            const block_q8_1* xb = X + static_cast<size_t>(col0 + sc) * nb + blk;
            s_x[sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
            if (si == 0) s_xd[sc] = __low2float(xb->ds);
        } else {
            s_x[sc][si] = 0;
            if (si == 0) s_xd[sc] = 0.0f;
        }
        __syncthreads();

        const int row = row0 + r16;
        v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
        float wd = 0.0f;
        if (row < n_out) {
            const block_q8_0* wb = W + static_cast<size_t>(row) * nb + blk;
            wd = __half2float(wb->d);
            const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
            auto ld32 = [&](int idx) -> int {
                return static_cast<int>(q16[2 * idx]) | (static_cast<int>(q16[2 * idx + 1]) << 16);
            };
            a0[0] = ld32(0); a0[1] = ld32(1); a0[2] = ld32(2); a0[3] = ld32(3);
            a1[0] = ld32(4); a1[1] = ld32(5); a1[2] = ld32(6); a1[3] = ld32(7);
        }
        v4i b0 = {s_x[r16][0], s_x[r16][1], s_x[r16][2], s_x[r16][3]};
        v4i b1 = {s_x[r16][4], s_x[r16][5], s_x[r16][6], s_x[r16][7]};
        v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci, false);
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci, false);

        const float xd = s_xd[r16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wdk = __shfl(wd, 2 * k + half, WS);
            acc[k] = fmaf(wdk * xd, static_cast<float>(ci[k]), acc[k]);
        }
        __syncthreads();
    }

    if (r16 < ncols) {
        const size_t col = static_cast<size_t>(col0 + r16);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[col * n_out + out_row] = acc[k];
        }
    }
#else
    (void)W; (void)X; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- Zero-extra-VRAM 128x128 Double-Buffered Wave32 BF16 WMMA Prefill GEMM ----
// Dequantizes Q8_0/Q8_0_PACKED/Q4_0/Q5_0/Q6_0 weights and Q8_1 activations directly into 32.0 KiB
// double-buffered XOR-swizzled LDS (2 CTAs/CU = 16 waves/CU, ZERO bank conflicts, ZERO DRAM
// dequant round-trip, and ZERO per-K=32 FP32 rescale VALU overhead in the inner WMMA loop!).
typedef __bf16 bf16x16_k __attribute__((ext_vector_type(16)));
typedef _Float16 f16x16_k __attribute__((ext_vector_type(16)));
typedef float f32x8_k __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t pack2_bf16(float a, float b) {
    return static_cast<uint32_t>(f32_to_bf16_rn(a))
         | (static_cast<uint32_t>(f32_to_bf16_rn(b)) << 16);
}

__device__ __forceinline__ uint32_t pack2_f16_fast(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

template <int QTYPE, bool USE_F16 = false>
__global__ void __launch_bounds__(256) k_bf16_prefill_lds(
    const void* __restrict__ W,
    int n_out_total,
    const block_q8_1* __restrict__ X,
    float* __restrict__ y,
    int n_in, int n_out, int T) {
#if TKN_GFX11
    constexpr int WM = 2, WT = 4;
    // Exactly 16 KiB per stage x 2 = 32.0 KiB -> 2 CTAs/CU on gfx1151!
    // Stored as 4 uint4 chunks (8 halves each) per row, XOR-swizzled by (row >> 1) & 3 -> 0 bank conflicts!
    struct Bf16Stage {
        uint4 a[128][4];  // 8 KiB
        uint4 b[128][4];  // 8 KiB
    };
    __shared__ union {
        __attribute__((aligned(16))) Bf16Stage st[2];  // 32 KiB total
        float out[8][16][32];                          // 16 KiB coalesced output staging
    } smem;

    const int nb = n_in >> 5;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wn = w & 3;
    const int wt = w >> 2;
    const int mb0 = blockIdx.y * 8;
    const int tb0 = blockIdx.x * 128;

    const int a_row = tid >> 1;      // 0..127
    const int a_half = tid & 1;      // 0 or 1 (16 elems)
    const int a_sw0 = (a_half * 2 + 0) ^ ((a_row >> 1) & 3);
    const int a_sw1 = (a_half * 2 + 1) ^ ((a_row >> 1) & 3);
    const int gr = mb0 * 16 + a_row;

    const int b_tok = tid >> 1;      // 0..127
    const int b_half = tid & 1;      // 0 or 1 (16 elems)
    const int b_sw0 = (b_half * 2 + 0) ^ ((b_tok >> 1) & 3);
    const int b_sw1 = (b_half * 2 + 1) ^ ((b_tok >> 1) & 3);
    const int gt = min(tb0 + b_tok, T - 1);

    uint4 ra0, ra1, rb0, rb1;

    auto pk2 = [](float u, float v) -> uint32_t {
        if constexpr (USE_F16) return pack2_f16_fast(u, v);
        else return pack2_bf16(u, v);
    };

    auto cvt4_s8 = [&](uint32_t w32, float d, uint32_t& p0, uint32_t& p1) {
        const float f0 = d * static_cast<float>(static_cast<int8_t>(w32 & 0xFFu));
        const float f1 = d * static_cast<float>(static_cast<int8_t>((w32 >> 8) & 0xFFu));
        const float f2 = d * static_cast<float>(static_cast<int8_t>((w32 >> 16) & 0xFFu));
        const float f3 = d * static_cast<float>(static_cast<int8_t>(w32 >> 24));
        p0 = pk2(f0, f1);
        p1 = pk2(f2, f3);
    };

    auto cvt16_u32 = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, float d, uint4& o0, uint4& o1) {
        cvt4_s8(u0, d, o0.x, o0.y);
        cvt4_s8(u1, d, o0.z, o0.w);
        cvt4_s8(u2, d, o1.x, o1.y);
        cvt4_s8(u3, d, o1.z, o1.w);
    };

    auto gload = [&](int kb) {
        if (gr < n_out) {
            if constexpr (QTYPE == TKN_QTYPE_Q8_0) {
                const block_q8_0* wb = static_cast<const block_q8_0*>(W) + static_cast<size_t>(gr) * nb + kb;
                float d = __half2float(wb->d);
                if constexpr (USE_F16) d = fminf(fmaxf(d, -512.0f), 512.0f);
                const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs + a_half * 16);
                const uint32_t u0 = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);
                const uint32_t u1 = static_cast<uint32_t>(q16[2]) | (static_cast<uint32_t>(q16[3]) << 16);
                const uint32_t u2 = static_cast<uint32_t>(q16[4]) | (static_cast<uint32_t>(q16[5]) << 16);
                const uint32_t u3 = static_cast<uint32_t>(q16[6]) | (static_cast<uint32_t>(q16[7]) << 16);
                cvt16_u32(u0, u1, u2, u3, d, ra0, ra1);
            } else if constexpr (QTYPE == TKN_QTYPE_Q8_0_PACKED) {
                const auto* qs = static_cast<const int8_t*>(W);
                const auto* dpl = reinterpret_cast<const __half*>(
                    qs + static_cast<size_t>(n_out_total) * n_in);
                const size_t bidx = static_cast<size_t>(gr) * nb + kb;
                float d = __half2float(dpl[bidx]);
                if constexpr (USE_F16) d = fminf(fmaxf(d, -512.0f), 512.0f);
                const uint4 u = *reinterpret_cast<const uint4*>(qs + bidx * 32 + a_half * 16);
                cvt16_u32(u.x, u.y, u.z, u.w, d, ra0, ra1);
            } else if constexpr (QTYPE == TKN_QTYPE_Q4_0) {
                const block_q4_0* wb = static_cast<const block_q4_0*>(W) + static_cast<size_t>(gr) * nb + kb;
                float d = __half2float(wb->d);
                if constexpr (USE_F16) d = fminf(fmaxf(d, -4096.0f), 4096.0f);
                const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
                uint32_t u[4];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t v = static_cast<uint32_t>(q16[2 * g]) | (static_cast<uint32_t>(q16[2 * g + 1]) << 16);
                    const uint32_t nib = a_half ? ((v >> 4) & 0x0F0F0F0Fu) : (v & 0x0F0F0F0Fu);
                    u[g] = (nib + 0x78787878u) ^ 0x80808080u;
                }
                cvt16_u32(u[0], u[1], u[2], u[3], d, ra0, ra1);
            } else if constexpr (QTYPE == TKN_QTYPE_Q5_0) {
                const block_q5_0* wb = static_cast<const block_q5_0*>(W) + static_cast<size_t>(gr) * nb + kb;
                float d = __half2float(wb->d);
                if constexpr (USE_F16) d = fminf(fmaxf(d, -2048.0f), 2048.0f);
                const uint32_t qh = static_cast<uint32_t>(wb->qh[0])
                                  | (static_cast<uint32_t>(wb->qh[1]) << 8)
                                  | (static_cast<uint32_t>(wb->qh[2]) << 16)
                                  | (static_cast<uint32_t>(wb->qh[3]) << 24);
                const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
                const int sh = a_half * 16;
                uint32_t u[4];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t v = static_cast<uint32_t>(q16[2 * g]) | (static_cast<uint32_t>(q16[2 * g + 1]) << 16);
                    const uint32_t nib = a_half ? ((v >> 4) & 0x0F0F0F0Fu) : (v & 0x0F0F0F0Fu);
                    const uint32_t hb = (((qh >> (sh + 4 * g + 0)) & 1u) << 4)
                                      | (((qh >> (sh + 4 * g + 1)) & 1u) << 12)
                                      | (((qh >> (sh + 4 * g + 2)) & 1u) << 20)
                                      | (((qh >> (sh + 4 * g + 3)) & 1u) << 28);
                    u[g] = ((nib | hb) + 0x70707070u) ^ 0x80808080u;
                }
                cvt16_u32(u[0], u[1], u[2], u[3], d, ra0, ra1);
            } else if constexpr (QTYPE == TKN_QTYPE_Q6_0) {
                const block_q6_0* wb = static_cast<const block_q6_0*>(W) + static_cast<size_t>(gr) * nb + kb;
                float d = __half2float(wb->d);
                if constexpr (USE_F16) d = fminf(fmaxf(d, -1024.0f), 1024.0f);
                const auto* q16 = reinterpret_cast<const uint16_t*>(wb->ql);
                const uint8_t* qh = wb->qh + a_half * 4;
                uint32_t u[4];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t v = static_cast<uint32_t>(q16[2 * g]) | (static_cast<uint32_t>(q16[2 * g + 1]) << 16);
                    const uint32_t nib = a_half ? ((v >> 4) & 0x0F0F0F0Fu) : (v & 0x0F0F0F0Fu);
                    const uint32_t h0 = qh[g];
                    const uint32_t hb = ((h0 & 3u) << 4)
                                      | (((h0 >> 2) & 3u) << 12)
                                      | (((h0 >> 4) & 3u) << 20)
                                      | (((h0 >> 6) & 3u) << 28);
                    u[g] = ((nib | hb) + 0x60606060u) ^ 0x80808080u;
                }
                cvt16_u32(u[0], u[1], u[2], u[3], d, ra0, ra1);
            }
        } else {
            ra0 = make_uint4(0, 0, 0, 0);
            ra1 = make_uint4(0, 0, 0, 0);
        }

        const block_q8_1* xb = X + static_cast<size_t>(gt) * nb + kb;
        float xd = __low2float(xb->ds);
        if constexpr (USE_F16) xd = fminf(fmaxf(xd, -512.0f), 512.0f);
        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(xb->qs + b_half * 16);
        cvt16_u32(x32[0], x32[1], x32[2], x32[3], xd, rb0, rb1);
    };

    auto lstore = [&](Bf16Stage& S) {
        S.a[a_row][a_sw0] = ra0;
        S.a[a_row][a_sw1] = ra1;
        S.b[b_tok][b_sw0] = rb0;
        S.b[b_tok][b_sw1] = rb1;
    };

    f32x8_k sum[WM][WT];
#pragma unroll
    for (int a = 0; a < WM; ++a)
#pragma unroll
        for (int b = 0; b < WT; ++b) sum[a][b] = (f32x8_k){0, 0, 0, 0, 0, 0, 0, 0};

    gload(0);
    lstore(smem.st[0]);
    __syncthreads();

#pragma unroll 1
    for (int kb = 0; kb < nb; ++kb) {
        const bool next = (kb + 1) < nb;
        if (next) gload(kb + 1);
        const Bf16Stage& S = smem.st[kb & 1];

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int c0 = kk * 2;
            const int c1 = kk * 2 + 1;
            if constexpr (USE_F16) {
                f16x16_k A[WM];
                f16x16_k B[WT];
#pragma unroll
                for (int a = 0; a < WM; ++a) {
                    const int row = (wn * WM + a) * 16 + l16;
                    const int sw = (row >> 1) & 3;
                    uint4 v[2];
                    v[0] = S.a[row][c0 ^ sw];
                    v[1] = S.a[row][c1 ^ sw];
                    A[a] = __builtin_bit_cast(f16x16_k, v);
                }
#pragma unroll
                for (int b = 0; b < WT; ++b) {
                    const int tok = wt * 64 + b * 16 + l16;
                    const int sw = (tok >> 1) & 3;
                    uint4 v[2];
                    v[0] = S.b[tok][c0 ^ sw];
                    v[1] = S.b[tok][c1 ^ sw];
                    B[b] = __builtin_bit_cast(f16x16_k, v);
                }
#pragma unroll
                for (int a = 0; a < WM; ++a)
#pragma unroll
                    for (int b = 0; b < WT; ++b)
                        sum[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A[a], B[b], sum[a][b]);
            } else {
                bf16x16_k A[WM];
                bf16x16_k B[WT];
#pragma unroll
                for (int a = 0; a < WM; ++a) {
                    const int row = (wn * WM + a) * 16 + l16;
                    const int sw = (row >> 1) & 3;
                    uint4 v[2];
                    v[0] = S.a[row][c0 ^ sw];
                    v[1] = S.a[row][c1 ^ sw];
                    A[a] = __builtin_bit_cast(bf16x16_k, v);
                }
#pragma unroll
                for (int b = 0; b < WT; ++b) {
                    const int tok = wt * 64 + b * 16 + l16;
                    const int sw = (tok >> 1) & 3;
                    uint4 v[2];
                    v[0] = S.b[tok][c0 ^ sw];
                    v[1] = S.b[tok][c1 ^ sw];
                    B[b] = __builtin_bit_cast(bf16x16_k, v);
                }
#pragma unroll
                for (int a = 0; a < WM; ++a)
#pragma unroll
                    for (int b = 0; b < WT; ++b)
                        sum[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A[a], B[b], sum[a][b]);
            }
        }

        if (next) lstore(smem.st[(kb + 1) & 1]);
        __syncthreads();
    }

    // Coalesced 128-byte stores to y using dead smem.out[8][16][32]!
    const int rbase = (mb0 + wn * WM) * 16;
    const int gr_out = rbase + lane;
#pragma unroll
    for (int b = 0; b < WT; ++b) {
        const int t0 = tb0 + wt * 64 + b * 16;
        const int cnt = min(16, T - t0);
        if (cnt <= 0) continue;
        if (l16 < cnt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.out[w][l16][2 * i + hi]      = sum[0][b][i];
                smem.out[w][l16][16 + 2 * i + hi] = sum[1][b][i];
            }
        }
        __builtin_amdgcn_wave_barrier();
        if (gr_out < n_out) {
            for (int ti = 0; ti < cnt; ++ti) {
                y[static_cast<size_t>(t0 + ti) * n_out + gr_out] = smem.out[w][ti][lane];
            }
        }
        __builtin_amdgcn_wave_barrier();
    }
#else
    (void)W; (void)n_out_total; (void)X; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- Zero-extra-VRAM 128x128 Wave32 INT8 WMMA Prefill GEMM (Q8_0/Q8_0_PACKED/Q4_0/Q5_0/Q6_0 x Q8_1) ----
// Adapted from Talus src/prefill/tp_i8gemm.cu (k_i8gemm_lds Variant 7):
//   - 256 threads = 8 waves = 4 (rows) x 2 (tokens); each wave owns WM=2 x WT=4 = 8 16x16 tiles (128x128/CTA)
//   - Double-buffered 36 KiB LDS (64 K-cols = 2 blocks of 32 per stage); global loads overlapped with WMMAs
//   - Accumulates int32 dots onto 0x4B400000 (1.5 * 2^23) for exact VOPD-pairable FP32 conversion
//   - Reads native GGUF/requantized weight blocks directly with ZERO extra VRAM!
template <int QTYPE>
__global__ void __launch_bounds__(256) k_i8_prefill_lds(
    const void* __restrict__ W,
    int n_out_total,
    const block_q8_1* __restrict__ X,
    float* __restrict__ y,
    int n_in, int n_out, int T) {
#if TKN_GFX11
    constexpr int WM = 2, WT = 4;
    struct I8Stage {
        int8_t a[8][2][16][32];  // 8 KiB: [row_tile][kk][row][32 int8]
        float  as[8][2][16];     // 1 KiB: [row_tile][kk][rows 0,2,..,14 then 1,3,..,15]
        int8_t b[2][128][32];    // 8 KiB: [kk][token][32 int8]
        float  bs[2][128];       // 1 KiB: [kk][token]
    };
    __shared__ __attribute__((aligned(16))) I8Stage st[2];  // 36 KiB total

    const int nb = n_in >> 5;
    const int ns = nb >> 1;  // n_in % 64 == 0
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wn = w & 3;
    const int wt = w >> 2;
    const int mb0 = blockIdx.y * 8;
    const int tb0 = blockIdx.x * 128;

    const int a_mt = tid >> 5;             // 0..7
    const int a_r = (tid & 31) >> 1;       // 0..15
    const int a_kb = tid & 1;              // 0..1
    const int a_so = (a_r & 1) * 8 + (a_r >> 1);
    const int gr = (mb0 + a_mt) * 16 + a_r;

    const int b_t = tid >> 1;              // 0..127
    const int b_kb = tid & 1;              // 0..1
    const int gt = min(tb0 + b_t, T - 1);

    v4i ra[2], rb[2];
    float ras, rbs;

    auto gload = [&](int s) {
        const int kb = 2 * s + a_kb;
        if (gr < n_out) {
            if constexpr (QTYPE == TKN_QTYPE_Q8_0) {
                // 2 consecutive block_q8_0 = 68 bytes = 17 aligned uint32 (nb is even -> 4B aligned).
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(
                    static_cast<const block_q8_0*>(W) + static_cast<size_t>(gr) * nb + 2 * s);
                if (a_kb == 0) {
                    const uint32_t u0 = p32[0];
                    const uint32_t u1 = p32[1];
                    const uint32_t u2 = p32[2];
                    const uint32_t u3 = p32[3];
                    const uint32_t u4 = p32[4];
                    const uint32_t u5 = p32[5];
                    const uint32_t u6 = p32[6];
                    const uint32_t u7 = p32[7];
                    const uint32_t u8 = p32[8];
                    ras = __half2float(__ushort_as_half(static_cast<uint16_t>(u0 & 0xFFFFu)));
                    ra[0] = (v4i){
                        static_cast<int>((u0 >> 16) | (u1 << 16)),
                        static_cast<int>((u1 >> 16) | (u2 << 16)),
                        static_cast<int>((u2 >> 16) | (u3 << 16)),
                        static_cast<int>((u3 >> 16) | (u4 << 16)),
                    };
                    ra[1] = (v4i){
                        static_cast<int>((u4 >> 16) | (u5 << 16)),
                        static_cast<int>((u5 >> 16) | (u6 << 16)),
                        static_cast<int>((u6 >> 16) | (u7 << 16)),
                        static_cast<int>((u7 >> 16) | (u8 << 16)),
                    };
                } else {
                    const uint32_t u8 = p32[8];
                    ras = __half2float(__ushort_as_half(static_cast<uint16_t>(u8 >> 16)));
                    ra[0] = (v4i){
                        static_cast<int>(p32[9]),  static_cast<int>(p32[10]),
                        static_cast<int>(p32[11]), static_cast<int>(p32[12]),
                    };
                    ra[1] = (v4i){
                        static_cast<int>(p32[13]), static_cast<int>(p32[14]),
                        static_cast<int>(p32[15]), static_cast<int>(p32[16]),
                    };
                }
            } else if constexpr (QTYPE == TKN_QTYPE_Q8_0_PACKED) {
                const auto* qs = static_cast<const int8_t*>(W);
                const auto* dpl = reinterpret_cast<const __half*>(
                    qs + static_cast<size_t>(n_out_total) * n_in);
                const size_t bidx = static_cast<size_t>(gr) * nb + kb;
                ras = __half2float(dpl[bidx]);
                const v4i* p = reinterpret_cast<const v4i*>(qs + bidx * 32);
                ra[0] = p[0];
                ra[1] = p[1];
            } else if constexpr (QTYPE == TKN_QTYPE_Q4_0) {
                const block_q4_0* wb = static_cast<const block_q4_0*>(W) + static_cast<size_t>(gr) * nb + kb;
                ras = __half2float(wb->d);
                const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t v = static_cast<uint32_t>(q16[2 * g])
                                     | (static_cast<uint32_t>(q16[2 * g + 1]) << 16);
                    // Carry-free bytewise (nibble - 8) into signed int8: (x + 0x78) ^ 0x80.
                    ra[0][g] = static_cast<int>(((v & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                    ra[1][g] = static_cast<int>((((v >> 4) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u);
                }
            } else if constexpr (QTYPE == TKN_QTYPE_Q5_0) {
                const block_q5_0* wb = static_cast<const block_q5_0*>(W) + static_cast<size_t>(gr) * nb + kb;
                ras = __half2float(wb->d);
                const uint32_t qh = static_cast<uint32_t>(wb->qh[0])
                                  | (static_cast<uint32_t>(wb->qh[1]) << 8)
                                  | (static_cast<uint32_t>(wb->qh[2]) << 16)
                                  | (static_cast<uint32_t>(wb->qh[3]) << 24);
                const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t v = static_cast<uint32_t>(q16[2 * g])
                                     | (static_cast<uint32_t>(q16[2 * g + 1]) << 16);
                    const uint32_t h_lo = ((qh >> (4 * g + 0)) & 1u) << 4
                                        | (((qh >> (4 * g + 1)) & 1u) << 12)
                                        | (((qh >> (4 * g + 2)) & 1u) << 20)
                                        | (((qh >> (4 * g + 3)) & 1u) << 28);
                    const uint32_t h_hi = ((qh >> (16 + 4 * g + 0)) & 1u) << 4
                                        | (((qh >> (16 + 4 * g + 1)) & 1u) << 12)
                                        | (((qh >> (16 + 4 * g + 2)) & 1u) << 20)
                                        | (((qh >> (16 + 4 * g + 3)) & 1u) << 28);
                    ra[0][g] = static_cast<int>((((v & 0x0F0F0F0Fu) | h_lo) + 0x70707070u) ^ 0x80808080u);
                    ra[1][g] = static_cast<int>(((((v >> 4) & 0x0F0F0F0Fu) | h_hi) + 0x70707070u) ^ 0x80808080u);
                }
            } else if constexpr (QTYPE == TKN_QTYPE_Q6_0) {
                const block_q6_0* wb = static_cast<const block_q6_0*>(W) + static_cast<size_t>(gr) * nb + kb;
                ras = __half2float(wb->d);
                const auto* q16 = reinterpret_cast<const uint16_t*>(wb->ql);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t v = static_cast<uint32_t>(q16[2 * g])
                                     | (static_cast<uint32_t>(q16[2 * g + 1]) << 16);
                    const uint32_t h0 = wb->qh[g];
                    const uint32_t h1 = wb->qh[4 + g];
                    const uint32_t h_lo = ((h0 & 0x03u) << 4)
                                        | (((h0 >> 2) & 0x03u) << 12)
                                        | (((h0 >> 4) & 0x03u) << 20)
                                        | (((h0 >> 6) & 0x03u) << 28);
                    const uint32_t h_hi = ((h1 & 0x03u) << 4)
                                        | (((h1 >> 2) & 0x03u) << 12)
                                        | (((h1 >> 4) & 0x03u) << 20)
                                        | (((h1 >> 6) & 0x03u) << 28);
                    ra[0][g] = static_cast<int>((((v & 0x0F0F0F0Fu) | h_lo) + 0x60606060u) ^ 0x80808080u);
                    ra[1][g] = static_cast<int>(((((v >> 4) & 0x0F0F0F0Fu) | h_hi) + 0x60606060u) ^ 0x80808080u);
                }
            }
        } else {
            ras = 0.0f;
            ra[0] = (v4i){0, 0, 0, 0};
            ra[1] = (v4i){0, 0, 0, 0};
        }

        const int kbb = 2 * s + b_kb;
        const block_q8_1* xb = X + static_cast<size_t>(gt) * nb + kbb;
        rbs = __low2float(xb->ds);
        const int* xqs = reinterpret_cast<const int*>(xb->qs);
        rb[0] = (v4i){xqs[0], xqs[1], xqs[2], xqs[3]};
        rb[1] = (v4i){xqs[4], xqs[5], xqs[6], xqs[7]};
    };

    auto lstore = [&](I8Stage& S) {
        *reinterpret_cast<v4i*>(&S.a[a_mt][a_kb][a_r][0])  = ra[0];
        *reinterpret_cast<v4i*>(&S.a[a_mt][a_kb][a_r][16]) = ra[1];
        S.as[a_mt][a_kb][a_so] = ras;
        *reinterpret_cast<v4i*>(&S.b[b_kb][b_t][0])  = rb[0];
        *reinterpret_cast<v4i*>(&S.b[b_kb][b_t][16]) = rb[1];
        S.bs[b_kb][b_t] = rbs;
    };

    float sum[WM][WT][8];
#pragma unroll
    for (int a = 0; a < WM; ++a)
#pragma unroll
        for (int b = 0; b < WT; ++b)
#pragma unroll
            for (int i = 0; i < 8; ++i) sum[a][b][i] = 0.0f;

    gload(0);
    lstore(st[0]);
    __syncthreads();

#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        const bool next = (s + 1) < ns;
        if (next) gload(s + 1);
        const I8Stage& S = st[s & 1];
#pragma unroll 1
        for (int kk = 0; kk < 2; ++kk) {
            v4i B[WT][2];
            float dx[WT];
#pragma unroll
            for (int b = 0; b < WT; ++b) {
                const int t = wt * 64 + b * 16 + l16;
                B[b][0] = *reinterpret_cast<const v4i*>(&S.b[kk][t][0]);
                B[b][1] = *reinterpret_cast<const v4i*>(&S.b[kk][t][16]);
                dx[b] = S.bs[kk][t];
            }
#pragma unroll
            for (int a = 0; a < WM; ++a) {
                const int mt = wn * WM + a;
                const v4i A0 = *reinterpret_cast<const v4i*>(&S.a[mt][kk][l16][0]);
                const v4i A1 = *reinterpret_cast<const v4i*>(&S.a[mt][kk][l16][16]);
                const float4 s0 = *reinterpret_cast<const float4*>(&S.as[mt][kk][hi * 8]);
                const float4 s1 = *reinterpret_cast<const float4*>(&S.as[mt][kk][hi * 8 + 4]);
                const float dw[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

                constexpr int kB = 0x4B400000;
                constexpr float kM = 12582912.0f;
                v8i c[WT];
#pragma unroll
                for (int b = 0; b < WT; ++b) {
                    c[b] = (v8i){kB, kB, kB, kB, kB, kB, kB, kB};
                    c[b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A0, true, B[b][0], c[b], false);
                    c[b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, B[b][1], c[b], false);
                }
                float f[WT][8];
#pragma unroll
                for (int b = 0; b < WT; ++b)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        f[b][i] = (__int_as_float(c[b][i]) - kM) * dw[i];
#pragma unroll
                for (int b = 0; b < WT; ++b)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        sum[a][b][i] = __builtin_fmaf(f[b][i], dx[b], sum[a][b][i]);
            }
        }
        if (next) lstore(st[(s + 1) & 1]);
        __syncthreads();
    }

#pragma unroll
    for (int b = 0; b < WT; ++b) {
        const int t = tb0 + wt * 64 + b * 16 + l16;
        if (t >= T) continue;
        float* yrow = y + static_cast<size_t>(t) * n_out;
#pragma unroll
        for (int a = 0; a < WM; ++a) {
            const int rbase = (mb0 + wn * WM + a) * 16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = rbase + 2 * i + hi;
                if (row < n_out) yrow[row] = sum[a][b][i];
            }
        }
    }
#else
    (void)W; (void)n_out_total; (void)X; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- Opt-in Hadamard-rotated W4A4 (v_wmma_i32_16x16x16_iu4_w32) Dense Trunk Prefill ----
// Adapted from Talus src/prefill/tp_w4a4.cu:
//   - Applies deterministic 256-point Sylvester Walsh-Hadamard transform R v = H(D v) / 16 to both
//     weights (256-col groups) and Q8_1 activations (64-col scale groups, AG=64) on the fly into
//     a small reusable scratch buffer (~20 MiB max, zero per-layer weight VRAM overhead).
//   - Runs 128x128 Wave32 iu4 WMMA GEMM (WM=2, WT=4, 8 waves/CTA).
using v2i = __attribute__((__vector_size__(2 * sizeof(int)))) int;

struct PfI4Scratch {
    uint8_t* wq = nullptr; size_t wq_cap = 0;
    float*   ws = nullptr; size_t ws_cap = 0;
    uint8_t* xq = nullptr; size_t xq_cap = 0;
    float*   xs = nullptr; size_t xs_cap = 0;

    bool ensure(size_t wq_n, size_t ws_n, size_t xq_n, size_t xs_n) {
        if (wq_n > wq_cap) {
            if (wq) (void)hipFree(wq);
            wq = nullptr; wq_cap = 0;
            if (hipMalloc(&wq, wq_n) != hipSuccess) return false;
            wq_cap = wq_n;
        }
        if (ws_n > ws_cap) {
            if (ws) (void)hipFree(ws);
            ws = nullptr; ws_cap = 0;
            if (hipMalloc(&ws, ws_n * sizeof(float)) != hipSuccess) return false;
            ws_cap = ws_n;
        }
        if (xq_n > xq_cap) {
            if (xq) (void)hipFree(xq);
            xq = nullptr; xq_cap = 0;
            if (hipMalloc(&xq, xq_n) != hipSuccess) return false;
            xq_cap = xq_n;
        }
        if (xs_n > xs_cap) {
            if (xs) (void)hipFree(xs);
            xs = nullptr; xs_cap = 0;
            if (hipMalloc(&xs, xs_n * sizeof(float)) != hipSuccess) return false;
            xs_cap = xs_n;
        }
        return true;
    }
};
static PfI4Scratch g_pf_i4;

__device__ __forceinline__ float w4_sign(int col) {
    uint32_t h = static_cast<uint32_t>(col) * 2654435761u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

template <int AG>
__device__ __forceinline__ void w4_hadamard256_quant(
    float v[8], int c0, int lane, uint8_t* __restrict__ q_out, float* __restrict__ s_out, int s_stride) {
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] *= w4_sign(c0 + e);
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (!(e & h)) {
                const float a = v[e], b = v[e + h];
                v[e] = a + b;
                v[e + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float p = __shfl_xor(v[e], m, WS);
            v[e] = (lane & m) ? (p - v[e]) : (v[e] + p);
        }
    }
    float amax = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] *= 0.0625f;
        amax = fmaxf(amax, fabsf(v[e]));
    }
#pragma unroll
    for (int m = 1; m < AG / 8; m <<= 1) amax = fmaxf(amax, __shfl_xor(amax, m, WS));

    // Best-of-4 MSE clip search over {1.0, 0.9, 0.8, 0.7} to avoid outlier waste in 4-bit range.
    float best_sc = amax / 7.0f;
    if (amax > 0.0f) {
        constexpr float kClips[4] = {1.0f, 0.9f, 0.8f, 0.7f};
        float best_err = 1e30f;
#pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
            const float sc = (amax * kClips[ci]) / 7.0f;
            const float inv_c = 1.0f / sc;
            float err = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float q = fminf(fmaxf(rintf(v[e] * inv_c), -7.0f), 7.0f);
                const float diff = v[e] - q * sc;
                err = fmaf(diff, diff, err);
            }
#pragma unroll
            for (int m = 1; m < AG / 8; m <<= 1) err += __shfl_xor(err, m, WS);
            if (err < best_err) {
                best_err = err;
                best_sc = sc;
            }
        }
    }
    const float inv = (best_sc > 0.0f) ? (1.0f / best_sc) : 0.0f;
    uint32_t word = 0u;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int q = static_cast<int>(fminf(fmaxf(rintf(v[e] * inv), -7.0f), 7.0f));
        word |= static_cast<uint32_t>(q & 0xF) << (4 * e);
    }
    *reinterpret_cast<uint32_t*>(q_out + lane * 4) = word;
    if ((lane % (AG / 8)) == 0) s_out[(lane / (AG / 8)) * s_stride] = best_sc;
}

// Grid: (ceil(G / 8), n_out_pad), Block: 256 (8 waves, 1 wave per 256-value weight group).
// Uses 256-point Hadamard rotation with 64-element weight scale sub-groups (WG = 64).
template <int QTYPE>
__global__ void __launch_bounds__(256) k_w4_pack_w(
    const void* __restrict__ W, int n_out_total,
    uint8_t* __restrict__ wq, float* __restrict__ ws,
    int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int G = n_in >> 8;
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int r = blockIdx.y;
    if (g >= G) return;

    const int m_tile = r >> 4;
    const int r16 = r & 15;
    const int so = (r16 & 1) * 8 + (r16 >> 1);
    uint8_t* q_dst = wq + (static_cast<size_t>(m_tile) * G + g) * 2048 + r16 * 128;
    float* s_dst = ws + (static_cast<size_t>(m_tile) * (G * 4) + g * 4) * 16 + so;

    if (r >= n_out) {
        *reinterpret_cast<uint32_t*>(q_dst + lane * 4) = 0u;
        if ((lane & 7) == 0) s_dst[(lane >> 3) * 16] = 0.0f;
        return;
    }

    const int nb = n_in >> 5;
    const int blk = g * 8 + (lane >> 2);
    const int sub = (lane & 3) * 8;
    const int c0 = g * 256 + lane * 8;
    float v[8];

    if constexpr (QTYPE == TKN_QTYPE_Q8_0) {
        const block_q8_0* wb = static_cast<const block_q8_0*>(W) + static_cast<size_t>(r) * nb + blk;
        const float d = __half2float(wb->d);
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = d * static_cast<float>(wb->qs[sub + e]);
    } else if constexpr (QTYPE == TKN_QTYPE_Q8_0_PACKED) {
        const auto* qs = static_cast<const int8_t*>(W);
        const auto* dpl = reinterpret_cast<const __half*>(
            qs + static_cast<size_t>(n_out_total) * n_in);
        const size_t bidx = static_cast<size_t>(r) * nb + blk;
        const float d = __half2float(dpl[bidx]);
        const int8_t* qrow = qs + bidx * 32 + sub;
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = d * static_cast<float>(qrow[e]);
    } else if constexpr (QTYPE == TKN_QTYPE_Q4_0) {
        const block_q4_0* wb = static_cast<const block_q4_0*>(W) + static_cast<size_t>(r) * nb + blk;
        const float d = __half2float(wb->d);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int j = sub + e;
            const uint8_t qb = wb->qs[j & 15];
            const int q = (j < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
            v[e] = d * static_cast<float>(q - 8);
        }
    } else if constexpr (QTYPE == TKN_QTYPE_Q5_0) {
        const block_q5_0* wb = static_cast<const block_q5_0*>(W) + static_cast<size_t>(r) * nb + blk;
        const float d = __half2float(wb->d);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int j = sub + e;
            const uint8_t qb = wb->qs[j & 15];
            const int lo = (j < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
            const int hi = (wb->qh[j >> 3] >> (j & 7)) & 1;
            v[e] = d * static_cast<float>((lo | (hi << 4)) - 16);
        }
    } else if constexpr (QTYPE == TKN_QTYPE_Q6_0) {
        const block_q6_0* wb = static_cast<const block_q6_0*>(W) + static_cast<size_t>(r) * nb + blk;
        const float d = __half2float(wb->d);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int j = sub + e;
            const uint8_t qb = wb->ql[j & 15];
            const int lo = (j < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
            const int hi = (wb->qh[j >> 2] >> ((j & 3) * 2)) & 3;
            v[e] = d * static_cast<float>((lo | (hi << 4)) - 32);
        }
    }

    w4_hadamard256_quant<64>(v, c0, lane, q_dst, s_dst, 16);
}

// Grid: (ceil(G / 8), T), Block: 256 (8 waves, 1 wave per 256-value activation group).
template <int AG>
__global__ void __launch_bounds__(256) k_w4_pack_x_q8(
    const block_q8_1* __restrict__ X,
    uint8_t* __restrict__ xq, float* __restrict__ xs,
    int n_in) {
    const int lane = threadIdx.x & 31;
    const int G = n_in >> 8;
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t = blockIdx.y;
    if (g >= G) return;

    const int nb = n_in >> 5;
    const int blk = g * 8 + (lane >> 2);
    const int sub = (lane & 3) * 8;
    const int c0 = g * 256 + lane * 8;
    const block_q8_1* xb = X + static_cast<size_t>(t) * nb + blk;
    const float xd = __low2float(xb->ds);
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = xd * static_cast<float>(xb->qs[sub + e]);

    uint8_t* q_dst = xq + static_cast<size_t>(t) * (n_in >> 1) + g * 128;
    float* s_dst = xs + static_cast<size_t>(t) * (n_in / AG) + g * (256 / AG);
    w4_hadamard256_quant<AG>(v, c0, lane, q_dst, s_dst, 1);
}

// Grid: (ceil(T / 128), ceil(n_out / 128)), Block: 256 = 4 (rows) x 2 (tokens) waves, WM=2 x WT=4 tiles.
template <int WM, int WT, int AG>
__global__ void __launch_bounds__(256) k_w4_gemm(
    const uint8_t* __restrict__ wq, const float* __restrict__ ws,
    const uint8_t* __restrict__ xq, const float* __restrict__ xs,
    float* __restrict__ dst, int K, int n_out, int T) {
#if TKN_GFX11
    const int G = K >> 8;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wn = w & 3;
    const int wt = w >> 2;
    const int m0 = blockIdx.y * 8 + wn * WM;
    const int t0 = blockIdx.x * 128 + wt * (16 * WT);

    float sum[WM][WT][8];
#pragma unroll
    for (int a = 0; a < WM; ++a)
#pragma unroll
        for (int b = 0; b < WT; ++b)
#pragma unroll
            for (int i = 0; i < 8; ++i) sum[a][b][i] = 0.0f;

    const uint8_t* xr[WT];
    const float* xsr[WT];
#pragma unroll
    for (int b = 0; b < WT; ++b) {
        const int t = min(t0 + b * 16 + l16, T - 1);
        xr[b] = xq + static_cast<size_t>(t) * (K >> 1);
        xsr[b] = xs + static_cast<size_t>(t) * (K / AG);
    }

    for (int g = 0; g < G; ++g) {
        v8i acc[WM][WT];
#pragma unroll
        for (int a = 0; a < WM; ++a)
#pragma unroll
            for (int b = 0; b < WT; ++b) acc[a][b] = (v8i){0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            v4i A[WM][2], B[WT][2];
#pragma unroll
            for (int a = 0; a < WM; ++a) {
                const uint8_t* p = wq + (static_cast<size_t>(m0 + a) * G + g) * 2048 + l16 * 128 + c * 32;
                A[a][0] = *reinterpret_cast<const v4i*>(p);
                A[a][1] = *reinterpret_cast<const v4i*>(p + 16);
            }
#pragma unroll
            for (int b = 0; b < WT; ++b) {
                const uint8_t* p = xr[b] + g * 128 + c * 32;
                B[b][0] = *reinterpret_cast<const v4i*>(p);
                B[b][1] = *reinterpret_cast<const v4i*>(p + 16);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int a = 0; a < WM; ++a) {
#pragma unroll
                    for (int b = 0; b < WT; ++b) {
                        const v2i av = {A[a][j >> 1][(j & 1) * 2], A[a][j >> 1][(j & 1) * 2 + 1]};
                        const v2i bv = {B[b][j >> 1][(j & 1) * 2], B[b][j >> 1][(j & 1) * 2 + 1]};
                        acc[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, av, true, bv, acc[a][b], false);
                    }
                }
            }
            float dwg[WM][8];
#pragma unroll
            for (int a = 0; a < WM; ++a) {
                const float* sp = ws + (static_cast<size_t>(m0 + a) * (G * 4) + g * 4 + c) * 16 + hi * 8;
                const float4 s0 = *reinterpret_cast<const float4*>(sp);
                const float4 s1 = *reinterpret_cast<const float4*>(sp + 4);
                dwg[a][0] = s0.x; dwg[a][1] = s0.y; dwg[a][2] = s0.z; dwg[a][3] = s0.w;
                dwg[a][4] = s1.x; dwg[a][5] = s1.y; dwg[a][6] = s1.z; dwg[a][7] = s1.w;
            }
            float dx[WT];
#pragma unroll
            for (int b = 0; b < WT; ++b) dx[b] = xsr[b][(AG == 64) ? (g * 4 + c) : g];
#pragma unroll
            for (int a = 0; a < WM; ++a) {
#pragma unroll
                for (int b = 0; b < WT; ++b) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        sum[a][b][i] = fmaf(static_cast<float>(acc[a][b][i]), dwg[a][i] * dx[b], sum[a][b][i]);
                        acc[a][b][i] = 0;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int b = 0; b < WT; ++b) {
        const int t = t0 + b * 16 + l16;
        if (t >= T) continue;
        float* yrow = dst + static_cast<size_t>(t) * n_out;
#pragma unroll
        for (int a = 0; a < WM; ++a) {
            const int rbase = (m0 + a) * 16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = rbase + 2 * i + hi;
                if (row < n_out) yrow[row] = sum[a][b][i];
            }
        }
    }
#else
    (void)wq; (void)ws; (void)xq; (void)xs; (void)dst; (void)K; (void)n_out; (void)T;
#endif
}

template <int QTYPE>
static bool launch_prefill_i4(const void* W, int n_out_total, const block_q8_1* xq,
                              float* y, int n_in, int n_out, int T, hipStream_t stream) {
    constexpr int AG = 64;
    const int G = n_in >> 8;
    const int n_out_pad = ((n_out + 127) / 128) * 128;
    const size_t wq_bytes = static_cast<size_t>(n_out_pad) * (n_in >> 1);
    const size_t ws_elems = static_cast<size_t>(n_out_pad) * (G * 4);
    const size_t xq_bytes = static_cast<size_t>(T) * (n_in >> 1);
    const size_t xs_elems = static_cast<size_t>(T) * (n_in / AG);
    if (!g_pf_i4.ensure(wq_bytes, ws_elems, xq_bytes, xs_elems)) return false;

    const dim3 g_pw((G + 7) / 8, n_out_pad, 1);
    k_w4_pack_w<QTYPE><<<g_pw, 256, 0, stream>>>(W, n_out_total, g_pf_i4.wq, g_pf_i4.ws, n_in, n_out);
    const dim3 g_px((G + 7) / 8, T, 1);
    k_w4_pack_x_q8<AG><<<g_px, 256, 0, stream>>>(xq, g_pf_i4.xq, g_pf_i4.xs, n_in);
    const dim3 g_mm((T + 127) / 128, n_out_pad / 128, 1);
    k_w4_gemm<2, 4, AG><<<g_mm, 256, 0, stream>>>(
        g_pf_i4.wq, g_pf_i4.ws, g_pf_i4.xq, g_pf_i4.xs, y, n_in, n_out, T);
    return true;
}

static int launch_q8p(const void* W, int n_out_total, const block_q8_1* xq, float* y,
                      int n_in, int n_out, int T, hipStream_t stream) {
    const auto* qs = static_cast<const int8_t*>(W);
    const auto* dpl = reinterpret_cast<const __half*>(qs + static_cast<size_t>(n_out_total) * n_in);
#if defined(__HIP_PLATFORM_AMD__)
    if (prefill_i4_enabled() && T >= 64 && n_out >= 128 && (n_in % 256) == 0) {
        if (launch_prefill_i4<TKN_QTYPE_Q8_0_PACKED>(W, n_out_total, xq, y, n_in, n_out, T, stream)) {
            return last();
        }
    }
    if (prefill_i8_enabled() && T >= 64 && n_out >= 128 && (n_in % 64) == 0) {
        const dim3 grid((T + 127) / 128, (n_out + 127) / 128, 1);
        const int mode = g_prefill_i8.load(std::memory_order_relaxed);
        if (mode == 2) {
            k_bf16_prefill_lds<TKN_QTYPE_Q8_0_PACKED, false><<<grid, 256, 0, stream>>>(
                W, n_out_total, xq, y, n_in, n_out, T);
        } else if (mode == 3) {
            k_bf16_prefill_lds<TKN_QTYPE_Q8_0_PACKED, true><<<grid, 256, 0, stream>>>(
                W, n_out_total, xq, y, n_in, n_out, T);
        } else {
            k_i8_prefill_lds<TKN_QTYPE_Q8_0_PACKED><<<grid, 256, 0, stream>>>(
                W, n_out_total, xq, y, n_in, n_out, T);
        }
        return last();
    }
    if (T >= 64 && n_out >= 128 && n_out <= 32768) {
        const size_t w_elems = static_cast<size_t>(n_out) * n_in;
        const size_t x_elems = static_cast<size_t>(T) * n_in;
        const size_t y_elems = static_cast<size_t>(T) * n_out;
        if (g_pf_f16.ensure(w_elems, x_elems, y_elems)) {
            const int64_t w_blks = static_cast<int64_t>(w_elems / 32);
            const int64_t x_blks = static_cast<int64_t>(x_elems / 32);
            auto* w_bf = reinterpret_cast<uint16_t*>(g_pf_f16.w_f16);
            auto* x_bf = reinterpret_cast<uint16_t*>(g_pf_f16.x_f16);
            auto* y_bf = reinterpret_cast<uint16_t*>(g_pf_f16.y_f16);
            k_dequant_q8_0_packed_to_bf16<<<(w_blks + 7) / 8, 256, 0, stream>>>(
                W, static_cast<int64_t>(n_out_total), static_cast<int64_t>(n_in), w_bf, w_blks);
            k_dequant_q8_1_to_bf16<<<(x_blks + 7) / 8, 256, 0, stream>>>(
                xq, x_bf, x_blks);
            if (tkn_lt::gemm_bf16_bf16_acc32(
                    nullptr, stream, true, false, n_out, T, n_in,
                    1.0f, w_bf, n_in, 0,
                    x_bf, n_in, 0,
                    0.0f, y_bf, n_out, 0, 1)) {
                const int64_t n2 = static_cast<int64_t>((y_elems + 1) / 2);
                k_bf16_to_f32<<<(n2 + 255) / 256, 256, 0, stream>>>(
                    y_bf, y, static_cast<int64_t>(y_elems));
                return last();
            }
        }
    }
    if (T >= 32 && n_out >= 16) {
        const dim3 grid((n_out + 63) / 64, (T + 15) / 16, 1);
        k_q8p_wmma<<<grid, 128, 0, stream>>>(qs, dpl, xq, y, n_in, n_out, T);
        return last();
    }
#endif
    const int grid = (n_out + 3) / 4;
    int t0 = 0;
    while (t0 < T) {
        const int rem = T - t0;
        if (rem >= 8) {
            k_q8p_matvec_t<8><<<grid, 128, 0, stream>>>(qs, dpl, xq, y, n_in, n_out, t0, T);
            t0 += 8;
        } else if (rem >= 4) {
            k_q8p_matvec_t<4><<<grid, 128, 0, stream>>>(qs, dpl, xq, y, n_in, n_out, t0, T);
            t0 += 4;
        } else if (rem == 3) {
            k_q8p_matvec_t<3><<<grid, 128, 0, stream>>>(qs, dpl, xq, y, n_in, n_out, t0, T);
            t0 += 3;
        } else if (rem == 2) {
            k_q8p_matvec_t<2><<<grid, 128, 0, stream>>>(qs, dpl, xq, y, n_in, n_out, t0, T);
            t0 += 2;
        } else {
            k_q8p_matvec_t<1><<<grid, 128, 0, stream>>>(qs, dpl, xq, y, n_in, n_out, t0, T);
            t0 += 1;
        }
    }
    return last();
}

// ---- Generic F32 / BF16 / F16 multi-row matvecs ----

template <int TN>
__global__ void __launch_bounds__(128) k_f32_matvec_t(
    const float* __restrict__ W, const float* __restrict__ x,
    float* __restrict__ y, int n_in, int n_out, int t0, int T) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp_in_block;
    if (r >= n_out) return;
    const float* wr = W + static_cast<size_t>(r) * n_in;

    float acc[TN];
#pragma unroll
    for (int k = 0; k < TN; ++k) acc[k] = 0.0f;
    if ((n_in & 3) == 0) {
        const int n4 = n_in >> 2;
        const float4* wr4 = reinterpret_cast<const float4*>(wr);
        for (int i = lane; i < n4; i += 32) {
            const float4 wv = wr4[i];
#pragma unroll
            for (int k = 0; k < TN; ++k) {
                if (t0 + k < T) {
                    const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + k) * n_in)[i];
                    acc[k] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[k]))));
                }
            }
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float wv = wr[i];
#pragma unroll
            for (int k = 0; k < TN; ++k) {
                if (t0 + k < T) {
                    acc[k] = fmaf(wv, x[static_cast<size_t>(t0 + k) * n_in + i], acc[k]);
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < TN; ++k) {
        if (t0 + k < T) {
            float v = warp_sum(acc[k]);
            if (lane == 0) y[static_cast<size_t>(t0 + k) * n_out + r] = v;
        }
    }
}

template <int TN>
__global__ void k_bf16_matvec_t(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                float* __restrict__ y, int n_in, int n_out, int t0, int T) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp_in_block;
    if (r >= n_out) return;
    const uint16_t* wr = W + static_cast<size_t>(r) * n_in;

    float acc[TN];
#pragma unroll
    for (int k = 0; k < TN; ++k) acc[k] = 0.0f;
    for (int i = lane; i < n_in; i += 32) {
        const float wv = bf16_to_f32(wr[i]);
#pragma unroll
        for (int k = 0; k < TN; ++k) {
            if (t0 + k < T) {
                acc[k] = fmaf(wv, x[static_cast<size_t>(t0 + k) * n_in + i], acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < TN; ++k) {
        if (t0 + k < T) {
            float v = warp_sum(acc[k]);
            if (lane == 0) y[static_cast<size_t>(t0 + k) * n_out + r] = v;
        }
    }
}

template <int TN>
__global__ void k_f16_matvec_t(const __half* __restrict__ W, const float* __restrict__ x,
                               float* __restrict__ y, int n_in, int n_out, int t0, int T) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp_in_block;
    if (r >= n_out) return;
    const __half* wr = W + static_cast<size_t>(r) * n_in;

    float acc[TN];
#pragma unroll
    for (int k = 0; k < TN; ++k) acc[k] = 0.0f;
    for (int i = lane; i < n_in; i += 32) {
        const float wv = __half2float(wr[i]);
#pragma unroll
        for (int k = 0; k < TN; ++k) {
            if (t0 + k < T) {
                acc[k] = fmaf(wv, x[static_cast<size_t>(t0 + k) * n_in + i], acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < TN; ++k) {
        if (t0 + k < T) {
            float v = warp_sum(acc[k]);
            if (lane == 0) y[static_cast<size_t>(t0 + k) * n_out + r] = v;
        }
    }
}

#define LAUNCH_MATVEC(KERNEL, W, X, Y, NIN, NOUT, T, STREAM) do {              \
    const int _blocks = ((NOUT) + 3) / 4;                                       \
    int _t0 = 0;                                                                \
    while (_t0 < (T)) {                                                         \
        const int _rem = (T) - _t0;                                             \
        if (_rem >= 16) {                                                       \
            KERNEL<16><<<_blocks, 128, 0, (STREAM)>>>((W), (X), (Y), (NIN), (NOUT), _t0, (T)); \
            _t0 += 16;                                                          \
        } else if (_rem >= 9) {                                                 \
            KERNEL<16><<<_blocks, 128, 0, (STREAM)>>>((W), (X), (Y), (NIN), (NOUT), _t0, (T)); \
            _t0 = (T);                                                          \
        } else if (_rem >= 8) {                                                 \
            KERNEL<8><<<_blocks, 128, 0, (STREAM)>>>((W), (X), (Y), (NIN), (NOUT), _t0, (T)); \
            _t0 += 8;                                                           \
        } else if (_rem >= 5) {                                                 \
            KERNEL<8><<<_blocks, 128, 0, (STREAM)>>>((W), (X), (Y), (NIN), (NOUT), _t0, (T)); \
            _t0 = (T);                                                          \
        } else if (_rem == 4) {                                                 \
            KERNEL<4><<<_blocks, 128, 0, (STREAM)>>>((W), (X), (Y), (NIN), (NOUT), _t0, (T)); \
            _t0 += 4;                                                           \
        } else if (_rem == 3) {                                                 \
            KERNEL<3><<<_blocks, 128, 0, (STREAM)>>>((W), (X), (Y), (NIN), (NOUT), _t0, (T)); \
            _t0 += 3;                                                           \
        } else if (_rem == 2) {                                                 \
            KERNEL<2><<<_blocks, 128, 0, (STREAM)>>>((W), (X), (Y), (NIN), (NOUT), _t0, (T)); \
            _t0 += 2;                                                           \
        } else {                                                                \
            KERNEL<1><<<_blocks, 128, 0, (STREAM)>>>((W), (X), (Y), (NIN), (NOUT), _t0, (T)); \
            _t0 += 1;                                                           \
        }                                                                       \
    }                                                                           \
} while (0)

__global__ void k_cast_bf16_to_f16(const uint16_t* __restrict__ src, __half* __restrict__ dst,
                                   int64_t total_elems) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total_elems) dst[i] = __float2half(bf16_to_f32(src[i]));
}

__global__ void k_cast_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst,
                                  int64_t total_elems) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total_elems) dst[i] = __float2half(src[i]);
}

// ---- MoE router & combine (+ fused combine+norm+Q8_1) ----

__global__ void __launch_bounds__(256) k_router(const float* __restrict__ logits, const float* __restrict__ bias,
                         int32_t* __restrict__ ids, float* __restrict__ weights,
                         int n_exp, int k, float scale, int norm_w, int bias_on_logits) {
    extern __shared__ float smem[];
    float* sel_sh = smem;
    float* prob_sh = smem + n_exp;
    __shared__ float w_best_s[8];
    __shared__ int32_t w_best_e[8];
    __shared__ float s_wsum;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + static_cast<size_t>(t) * n_exp;

    for (int e = tid; e < n_exp; e += blockDim.x) {
        const float l = row[e];
        const float p = sigmoidf_(l);
        prob_sh[e] = p;
        const float b = bias ? bias[e] : 0.0f;
        sel_sh[e] = (bias_on_logits ? l : p) + b;
    }
    if (tid == 0) s_wsum = 0.0f;
    __syncthreads();

    int32_t* out_ids = ids + static_cast<size_t>(t) * k;
    float* out_w = weights + static_cast<size_t>(t) * k;
    for (int j = 0; j < k; ++j) {
        float best_s = -FLT_MAX;
        int32_t best_e = n_exp;
        for (int e = tid; e < n_exp; e += blockDim.x) {
            const float s = sel_sh[e];
            if (s > best_s || (s == best_s && e < best_e)) {
                best_s = s;
                best_e = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float os = __shfl_xor(best_s, o, WS);
            const int32_t oe = __shfl_xor(best_e, o, WS);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
            }
        }
        if (lane == 0) {
            w_best_s[warp] = best_s;
            w_best_e[warp] = best_e;
        }
        __syncthreads();
        if (tid == 0) {
            float gs = -FLT_MAX;
            int32_t ge = 0;
            for (int w = 0; w < 8; ++w) {
                const float ws = w_best_s[w];
                const int32_t we = w_best_e[w];
                if (we < n_exp && (ws > gs || (ws == gs && we < ge))) {
                    gs = ws;
                    ge = we;
                }
            }
            sel_sh[ge] = -FLT_MAX;
            out_ids[j] = ge;
            const float pw = prob_sh[ge];
            out_w[j] = pw;
            s_wsum += pw;
        }
        __syncthreads();
    }
    if (tid < k) {
        const float denom = norm_w ? fmaxf(s_wsum, 6.103515625e-5f) : 1.0f;
        out_w[tid] *= (scale / denom);
    }
}

__global__ void k_moe_combine(const float* __restrict__ expert_out, const float* __restrict__ weights,
                              float* __restrict__ out, int T, int k, int dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * dim;
    if (idx >= total) return;
    const int t = idx / dim;
    const int i = idx - t * dim;
    const float* wt = weights + static_cast<size_t>(t) * k;
    const float* base = expert_out + static_cast<size_t>(t) * k * dim + i;
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        acc = fmaf(wt[j], base[static_cast<size_t>(j) * dim], acc);
    }
    out[idx] = acc;
}

__global__ void __launch_bounds__(256) k_moe_combine_norm_q8(
    const float* __restrict__ expert_out, const float* __restrict__ weights,
    const float* __restrict__ norm_w, float* __restrict__ out_f32,
    block_q8_1* __restrict__ out_q8, int k, int dim, float eps) {
    extern __shared__ float s_tmp[];
    __shared__ float sh[32];
    __shared__ float wt_sh[32];
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = dim >> 5;
    if (threadIdx.x < k) wt_sh[threadIdx.x] = weights[static_cast<size_t>(t) * k + threadIdx.x];
    __syncthreads();

    const float* base = expert_out + static_cast<size_t>(t) * k * dim;
    float ss = 0.0f;
    for (int ib = warp; ib < nb; ib += 8) {
        const int i = (ib << 5) + lane;
        float acc = 0.0f;
        for (int j = 0; j < k; ++j) {
            acc = fmaf(wt_sh[j], base[static_cast<size_t>(j) * dim + i], acc);
        }
        s_tmp[i] = acc;
        ss += acc * acc;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / static_cast<float>(dim) + eps);

    float* yf = out_f32 ? (out_f32 + static_cast<size_t>(t) * dim) : nullptr;
    block_q8_1* yq = out_q8 + static_cast<size_t>(t) * nb;
    for (int ib = warp; ib < nb; ib += 8) {
        const int i = (ib << 5) + lane;
        const float v = s_tmp[i] * inv * (norm_w ? norm_w[i] : 1.0f);
        if (yf) yf[i] = v;
        warp_write_q8_1(v, yq + ib, lane);
    }
}

__global__ void k_gather_rows(const uint8_t* __restrict__ src, const int32_t* __restrict__ row_ids,
                              uint8_t* __restrict__ dst, size_t row_bytes) {
    const int r = blockIdx.x;
    const int src_r = row_ids[r];
    const uint8_t* s = src + static_cast<size_t>(src_r) * row_bytes;
    uint8_t* d = dst + static_cast<size_t>(r) * row_bytes;
    for (size_t i = threadIdx.x; i < row_bytes; i += blockDim.x) {
        d[i] = s[i];
    }
}

__device__ __forceinline__ float block_max(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = (threadIdx.x < nw) ? sh[threadIdx.x] : -INFINITY;
    if (w == 0) r = warp_max(r);
    if (threadIdx.x == 0) sh[0] = r;
    __syncthreads();
    r = sh[0];
    __syncthreads();
    return r;
}

// ---- Exact 2-stage split-16 GPU top-K (k <= 128) + exact full-vocab (max, sum_exp) ----

constexpr int TOPK_SPLITS = 16;
constexpr int TOPK_MAX_K  = 128;

__device__ __forceinline__ uint32_t tkn_float_to_sortable(float f) {
    if (isnan(f)) return 0u;
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

struct TopkScratch {
    int32_t* part_ids  = nullptr;
    float*   part_vals = nullptr;
    float*   part_max  = nullptr;
    float*   part_sum  = nullptr;
    int      cap_rows  = 0;

    bool ensure(int rows) {
        if (rows <= cap_rows && part_ids != nullptr) return true;
        const int alloc_rows = (rows > 32) ? rows : 32;
        if (part_ids)  (void)hipFree(part_ids);
        if (part_vals) (void)hipFree(part_vals);
        if (part_max)  (void)hipFree(part_max);
        if (part_sum)  (void)hipFree(part_sum);
        part_ids = nullptr; part_vals = nullptr; part_max = nullptr; part_sum = nullptr;
        cap_rows = 0;
        const size_t n_cand = static_cast<size_t>(alloc_rows) * TOPK_SPLITS * TOPK_MAX_K;
        const size_t n_sp   = static_cast<size_t>(alloc_rows) * TOPK_SPLITS;
        if (hipMalloc(&part_ids,  n_cand * sizeof(int32_t)) != hipSuccess ||
            hipMalloc(&part_vals, n_cand * sizeof(float))   != hipSuccess ||
            hipMalloc(&part_max,  n_sp   * sizeof(float))   != hipSuccess ||
            hipMalloc(&part_sum,  n_sp   * sizeof(float))   != hipSuccess) {
            return false;
        }
        cap_rows = alloc_rows;
        return true;
    }
};

static TopkScratch g_topk_scratch;

__global__ void __launch_bounds__(256) k_topk_split_p1(
    const float* __restrict__ x, int n, int ld, int k, float inv_temp,
    int32_t* __restrict__ part_ids, float* __restrict__ part_vals,
    float* __restrict__ part_max, float* __restrict__ part_sum) {
    __shared__ uint32_t hist[256];
    __shared__ float    sh_f[32];
    __shared__ int      w_cnt[8];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int      s_rem, s_gt_cnt;

    const int sp  = blockIdx.x;
    const int r   = blockIdx.y;
    const int tid = threadIdx.x;
    const int w   = tid >> 5;
    const int ln  = tid & 31;

    const int chunk = (n + TOPK_SPLITS - 1) / TOPK_SPLITS;
    const int beg   = sp * chunk;
    const int end   = min(beg + chunk, n);
    const int cnt   = max(0, end - beg);
    const int k_loc = min(k, cnt);

    const float* row = x + static_cast<size_t>(r) * ld;
    const size_t out_base = (static_cast<size_t>(r) * TOPK_SPLITS + sp) * k;
    int32_t* o_ids  = part_ids  + out_base;
    float*   o_vals = part_vals + out_base;

    float m_loc = -INFINITY;
    for (int i = beg + tid; i < end; i += 256) {
        const float v = row[i];
        if (!isnan(v) && v > m_loc) m_loc = v;
    }
    m_loc = block_max(m_loc, sh_f);

    float z_loc = 0.0f;
    if (inv_temp > 0.0f && m_loc > -INFINITY) {
        for (int i = beg + tid; i < end; i += 256) {
            const float v = row[i];
            if (!isnan(v)) z_loc += expf((v - m_loc) * inv_temp);
        }
        z_loc = block_sum(z_loc, sh_f);
    }
    if (tid == 0) {
        part_max[static_cast<size_t>(r) * TOPK_SPLITS + sp] = m_loc;
        part_sum[static_cast<size_t>(r) * TOPK_SPLITS + sp] = z_loc;
    }

    if (cnt <= k) {
        for (int i = tid; i < k; i += 256) {
            if (i < cnt) {
                const float v = row[beg + i];
                o_ids[i]  = beg + i;
                o_vals[i] = isnan(v) ? -INFINITY : v;
            } else {
                o_ids[i]  = -1;
                o_vals[i] = -INFINITY;
            }
        }
        return;
    }

    if (tid == 0) {
        s_prefix = 0u;
        s_mask   = 0u;
        s_rem    = k_loc;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t mask = s_mask;
        for (int i = beg + tid; i < end; i += 256) {
            const uint32_t key = tkn_float_to_sortable(row[i]);
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int c = static_cast<int>(hist[b]);
                if (c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            s_prefix |= (chosen << shift);
            s_mask   |= (0xFFu << shift);
            s_rem     = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const int need_eq = s_rem;
    if (tid == 0) s_gt_cnt = 0;
    __syncthreads();

    for (int i = beg + tid; i < end; i += 256) {
        const float v = row[i];
        const uint32_t key = tkn_float_to_sortable(v);
        if (key > thresh) {
            const int pos = atomicAdd(&s_gt_cnt, 1);
            if (pos < k_loc) {
                o_ids[pos]  = i;
                o_vals[pos] = isnan(v) ? -INFINITY : v;
            }
        }
    }
    __syncthreads();

    const int base_eq = s_gt_cnt;
    int cur_eq = 0;
    const uint64_t lane_mask = (1ULL << ln) - 1ULL;
    for (int base = beg; base < end && cur_eq < need_eq; base += 256) {
        const int idx = base + tid;
        const bool match = (idx < end) && (tkn_float_to_sortable(row[idx]) == thresh);
        const uint64_t bm = __ballot(match);
        const int wc = __popcll(bm);
        const int wo = __popcll(bm & lane_mask);
        if (ln == 0) w_cnt[w] = wc;
        __syncthreads();
        int bo = 0;
        for (int j = 0; j < w; ++j) bo += w_cnt[j];
        int tot = 0;
        for (int j = 0; j < 8; ++j) tot += w_cnt[j];
        if (match) {
            const int eq_pos = cur_eq + bo + wo;
            if (eq_pos < need_eq && (base_eq + eq_pos) < k_loc) {
                const float v = row[idx];
                o_ids[base_eq + eq_pos]  = idx;
                o_vals[base_eq + eq_pos] = isnan(v) ? -INFINITY : v;
            }
        }
        cur_eq += tot;
        __syncthreads();
    }
}

__device__ __forceinline__ bool tkn_cand_better(float va, int32_t ia, float vb, int32_t ib) {
    if (va != vb) return va > vb;
    return static_cast<uint32_t>(ia) < static_cast<uint32_t>(ib);
}

__global__ void __launch_bounds__(256) k_topk_split_p2(
    const int32_t* __restrict__ part_ids, const float* __restrict__ part_vals,
    const float* __restrict__ part_max, const float* __restrict__ part_sum,
    int k, float inv_temp,
    int32_t* __restrict__ out_ids, float* __restrict__ out_vals,
    float* __restrict__ out_max, float* __restrict__ out_sum_exp) {
    __shared__ int32_t  s_ids[TOPK_SPLITS * TOPK_MAX_K];
    __shared__ float    s_vals[TOPK_SPLITS * TOPK_MAX_K];
    __shared__ int32_t  sel_ids[TOPK_MAX_K];
    __shared__ float    sel_vals[TOPK_MAX_K];
    __shared__ uint32_t hist[256];
    __shared__ int      w_cnt[8];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int      s_rem, s_gt_cnt;

    const int r   = blockIdx.x;
    const int tid = threadIdx.x;
    const int w   = tid >> 5;
    const int ln  = tid & 31;

    if (tid == 0) {
        const float* pm = part_max + static_cast<size_t>(r) * TOPK_SPLITS;
        const float* ps = part_sum + static_cast<size_t>(r) * TOPK_SPLITS;
        float m_glob = -INFINITY;
        for (int sp = 0; sp < TOPK_SPLITS; ++sp) {
            if (pm[sp] > m_glob) m_glob = pm[sp];
        }
        float z_glob = 0.0f;
        if (inv_temp > 0.0f && m_glob > -INFINITY) {
            for (int sp = 0; sp < TOPK_SPLITS; ++sp) {
                if (ps[sp] > 0.0f) {
                    z_glob += ps[sp] * expf((pm[sp] - m_glob) * inv_temp);
                }
            }
        } else {
            z_glob = 1.0f;
        }
        if (out_max)     out_max[r]     = m_glob;
        if (out_sum_exp) out_sum_exp[r] = z_glob;
    }

    const int M = TOPK_SPLITS * k;
    const size_t in_base = static_cast<size_t>(r) * M;
    for (int i = tid; i < M; i += 256) {
        s_ids[i]  = part_ids[in_base + i];
        s_vals[i] = part_vals[in_base + i];
    }
    if (tid < TOPK_MAX_K) {
        sel_ids[tid]  = -1;
        sel_vals[tid] = -INFINITY;
    }
    __syncthreads();

    if (tid == 0) {
        s_prefix = 0u;
        s_mask   = 0u;
        s_rem    = k;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t mask = s_mask;
        for (int i = tid; i < M; i += 256) {
            const uint32_t key = (s_ids[i] >= 0) ? tkn_float_to_sortable(s_vals[i]) : 0u;
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int c = static_cast<int>(hist[b]);
                if (c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            s_prefix |= (chosen << shift);
            s_mask   |= (0xFFu << shift);
            s_rem     = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const int need_eq = s_rem;
    if (tid == 0) s_gt_cnt = 0;
    __syncthreads();

    for (int i = tid; i < M; i += 256) {
        const int32_t id = s_ids[i];
        const uint32_t key = (id >= 0) ? tkn_float_to_sortable(s_vals[i]) : 0u;
        if (key > thresh) {
            const int pos = atomicAdd(&s_gt_cnt, 1);
            if (pos < k) {
                sel_ids[pos]  = id;
                sel_vals[pos] = s_vals[i];
            }
        }
    }
    __syncthreads();

    const int base_eq = s_gt_cnt;
    int cur_eq = 0;
    const uint64_t lane_mask = (1ULL << ln) - 1ULL;
    for (int base = 0; base < M && cur_eq < need_eq; base += 256) {
        const int idx = base + tid;
        const bool match = (idx < M) && (s_ids[idx] >= 0) && (tkn_float_to_sortable(s_vals[idx]) == thresh);
        const uint64_t bm = __ballot(match);
        const int wc = __popcll(bm);
        const int wo = __popcll(bm & lane_mask);
        if (ln == 0) w_cnt[w] = wc;
        __syncthreads();
        int bo = 0;
        for (int j = 0; j < w; ++j) bo += w_cnt[j];
        int tot = 0;
        for (int j = 0; j < 8; ++j) tot += w_cnt[j];
        if (match) {
            const int eq_pos = cur_eq + bo + wo;
            if (eq_pos < need_eq && (base_eq + eq_pos) < k) {
                sel_ids[base_eq + eq_pos]  = s_ids[idx];
                sel_vals[base_eq + eq_pos] = s_vals[idx];
            }
        }
        cur_eq += tot;
        __syncthreads();
    }

    for (int sz = 2; sz <= TOPK_MAX_K; sz <<= 1) {
        for (int stride = sz >> 1; stride > 0; stride >>= 1) {
            if (tid < TOPK_MAX_K) {
                const int ixj = tid ^ stride;
                if (ixj > tid) {
                    const bool asc = ((tid & sz) != 0);
                    const float   va = sel_vals[tid], vb = sel_vals[ixj];
                    const int32_t ia = sel_ids[tid],  ib = sel_ids[ixj];
                    const bool swap_it = asc ? tkn_cand_better(va, ia, vb, ib)
                                             : tkn_cand_better(vb, ib, va, ia);
                    if (swap_it) {
                        sel_vals[tid] = vb; sel_ids[tid] = ib;
                        sel_vals[ixj] = va; sel_ids[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < k) {
        out_ids[static_cast<size_t>(r) * k + tid]  = sel_ids[tid];
        out_vals[static_cast<size_t>(r) * k + tid] = sel_vals[tid];
    }
}

__global__ void __launch_bounds__(256) k_check_finite_f32(
    const float* __restrict__ x, int n, int32_t* __restrict__ out, int32_t tag) {
    if (out[0] != 0) return;
    const int idx0 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int stride = static_cast<int>(gridDim.x) * blockDim.x;
    for (int i = idx0; i < n; i += stride) {
        if (!isfinite(x[i])) {
            if (atomicCAS(&out[0], 0, tag) == 0) {
                out[1] = i;
            }
            return;
        }
    }
}

}  // namespace

extern "C" {

int tkn_kernels_graph_prepare(int max_rows) {
    if (g_q8_scratch.ensure(static_cast<size_t>(max_rows) * 1024) == nullptr) {
        return static_cast<int>(hipErrorMemoryAllocation);
    }
    if (!g_topk_scratch.ensure(max_rows)) {
        return static_cast<int>(hipErrorMemoryAllocation);
    }
    return 0;
}

int tkn_abi_version(void) { return TKN_ABI_VERSION; }

void tkn_set_prefill_i8(int enable) {
    g_prefill_i8.store(enable > 0 ? enable : 0, std::memory_order_relaxed);
}

int tkn_get_prefill_i8(void) {
    return prefill_i8_enabled() ? 1 : 0;
}

void tkn_set_prefill_i4(int enable) {
    g_prefill_i4.store(enable ? 1 : 0, std::memory_order_relaxed);
}

int tkn_get_prefill_i4(void) {
    return prefill_i4_enabled() ? 1 : 0;
}

int tkn_linear_q8_i4(int qtype, const void* W, int n_out_total, const void* x_q8, float* y,
                     int n_in, int n_out, int T, void* stream) {
    if (T < 64 || n_out < 128 || (n_in % 256) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
#if defined(__HIP_PLATFORM_AMD__)
    const auto* xq = static_cast<const block_q8_1*>(x_q8);
    bool ok = false;
    if (qtype == TKN_QTYPE_Q8_0) {
        ok = launch_prefill_i4<TKN_QTYPE_Q8_0>(W, n_out_total, xq, y, n_in, n_out, T, S(stream));
    } else if (qtype == TKN_QTYPE_Q8_0_PACKED) {
        ok = launch_prefill_i4<TKN_QTYPE_Q8_0_PACKED>(W, n_out_total, xq, y, n_in, n_out, T, S(stream));
    } else if (qtype == TKN_QTYPE_Q4_0) {
        ok = launch_prefill_i4<TKN_QTYPE_Q4_0>(W, n_out_total, xq, y, n_in, n_out, T, S(stream));
    } else if (qtype == TKN_QTYPE_Q5_0) {
        ok = launch_prefill_i4<TKN_QTYPE_Q5_0>(W, n_out_total, xq, y, n_in, n_out, T, S(stream));
    } else if (qtype == TKN_QTYPE_Q6_0) {
        ok = launch_prefill_i4<TKN_QTYPE_Q6_0>(W, n_out_total, xq, y, n_in, n_out, T, S(stream));
    }
    return ok ? last() : static_cast<int>(hipErrorOutOfMemory);
#else
    (void)qtype; (void)W; (void)n_out_total; (void)x_q8; (void)y;
    (void)n_in; (void)n_out; (void)T; (void)stream;
    return static_cast<int>(hipErrorInvalidValue);
#endif
}

int tkn_blas_create(void** out_handle) {
    if (!out_handle) return static_cast<int>(hipErrorInvalidValue);
    hipblasHandle_t h = nullptr;
    hipblasStatus_t st = hipblasCreate(&h);
    if (st != HIPBLAS_STATUS_SUCCESS) return static_cast<int>(hipErrorUnknown);
    *out_handle = reinterpret_cast<void*>(h);
    return 0;
}

int tkn_blas_destroy(void* handle) {
    if (!handle) return 0;
    hipblasStatus_t st = hipblasDestroy(reinterpret_cast<hipblasHandle_t>(handle));
    return st == HIPBLAS_STATUS_SUCCESS ? 0 : static_cast<int>(hipErrorUnknown);
}

int tkn_hc_repeat(const float* x, float* streams, int T, int n_stream, int n_embd, void* stream) {
    if (T <= 0 || n_stream <= 0 || n_embd <= 0) return 0;
    const int total = T * n_embd;
    k_hc_repeat<<<(total + 255) / 256, 256, 0, S(stream)>>>(x, streams, T, n_stream, n_embd);
    return last();
}

int tkn_hc_read_norm(const float* streams, const float* w_read, const float* norm_w,
                     float* out, int T, int n_stream, int n_embd, float eps, void* stream) {
    if (T <= 0 || n_stream <= 0 || n_stream > 8 || n_embd <= 0) return static_cast<int>(hipErrorInvalidValue);
    k_hc_read_norm<<<T, 256, 0, S(stream)>>>(streams, w_read, norm_w, out, n_stream, n_embd, eps);
    return last();
}

int tkn_hc_write(float* streams, const float* mix, const float* w_write, const float* update,
                 int T, int n_stream, int n_embd, void* stream) {
    if (T <= 0 || n_stream <= 0 || n_stream > 8 || n_embd <= 0) return static_cast<int>(hipErrorInvalidValue);
    const int total = T * n_embd;
    k_hc_write<<<(total + 255) / 256, 256, 0, S(stream)>>>(streams, mix, w_write, update, T, n_stream, n_embd);
    return last();
}

int tkn_quantize_q8_1(const float* x, void* out_q8, int T, int n_in, void* stream) {
    if (T <= 0 || n_in <= 0) return 0;
    if ((n_in % 32) != 0) return static_cast<int>(hipErrorInvalidValue);
    const int64_t n_blocks = static_cast<int64_t>(T) * (n_in / 32);
    k_quantize_q8_1<<<(n_blocks + 7) / 8, 256, 0, S(stream)>>>(
        x, static_cast<block_q8_1*>(out_q8), n_blocks);
    return last();
}

int tkn_hc_read(const float* streams, const float* w_read, float* out,
                int T, int n_stream, int n_embd, void* stream) {
    if (T <= 0 || n_stream == 0 || n_stream < -3 || n_stream > 8 || n_embd <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int64_t total = static_cast<int64_t>(T) * n_embd;
    k_hc_read<<<static_cast<unsigned>((total + 255) / 256), 256, 0, S(stream)>>>(
        streams, w_read, out, T, n_stream, n_embd);
    return last();
}

int tkn_hc_read_norm_q8(const float* streams, const float* w_read, const float* norm_w,
                        float* out_f32, void* out_q8,
                        int T, int n_stream, int n_embd, float eps, void* stream) {
    if (T <= 0 || n_stream <= 0 || n_stream > 8 || n_embd <= 0 || (n_embd % 32) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (n_embd <= 4096) {
        if (n_stream == 3) {
            k_hc_write_read2_norm_q8_reg<false, false, true><<<T, 256, 0, S(stream)>>>(
                const_cast<float*>(streams), nullptr, nullptr, nullptr,
                w_read, norm_w, out_f32, static_cast<block_q8_1*>(out_q8),
                nullptr, nullptr, nullptr, nullptr, n_stream, n_embd, eps);
        } else {
            k_hc_write_read2_norm_q8_reg<false, false, false><<<T, 256, 0, S(stream)>>>(
                const_cast<float*>(streams), nullptr, nullptr, nullptr,
                w_read, norm_w, out_f32, static_cast<block_q8_1*>(out_q8),
                nullptr, nullptr, nullptr, nullptr, n_stream, n_embd, eps);
        }
        return last();
    }
    const size_t smem = static_cast<size_t>(n_embd) * sizeof(float);
    k_hc_read_norm_q8<<<T, 256, smem, S(stream)>>>(
        streams, w_read, norm_w, out_f32, static_cast<block_q8_1*>(out_q8), n_stream, n_embd, eps);
    return last();
}

int tkn_hc_write_read_norm_q8(float* streams, const float* mix, const float* w_write, const float* update,
                              const float* next_w_read, const float* next_norm_w,
                              float* next_out_f32, void* next_out_q8,
                              int T, int n_stream, int n_embd, float eps, void* stream) {
    if (T <= 0 || n_stream <= 0 || n_stream > 8 || n_embd <= 0 || (n_embd % 32) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    if (n_embd <= 4096) {
        if (n_stream == 3) {
            k_hc_write_read2_norm_q8_reg<true, false, true><<<T, 256, 0, S(stream)>>>(
                streams, mix, w_write, update,
                next_w_read, next_norm_w, next_out_f32, static_cast<block_q8_1*>(next_out_q8),
                nullptr, nullptr, nullptr, nullptr, n_stream, n_embd, eps);
        } else {
            k_hc_write_read2_norm_q8_reg<true, false, false><<<T, 256, 0, S(stream)>>>(
                streams, mix, w_write, update,
                next_w_read, next_norm_w, next_out_f32, static_cast<block_q8_1*>(next_out_q8),
                nullptr, nullptr, nullptr, nullptr, n_stream, n_embd, eps);
        }
        return last();
    }
    const size_t smem = static_cast<size_t>(n_embd) * sizeof(float);
    k_hc_write_read_norm_q8<<<T, 256, smem, S(stream)>>>(
        streams, mix, w_write, update, next_w_read, next_norm_w,
        next_out_f32, static_cast<block_q8_1*>(next_out_q8), n_stream, n_embd, eps);
    return last();
}

int tkn_hc_write_read2_norm_q8(float* streams, const float* mix, const float* w_write, const float* update,
                               const float* w_read1, const float* norm_w1,
                               float* out_f32_1, void* out_q8_1,
                               const float* w_read2, const float* norm_w2,
                               float* out_f32_2, void* out_q8_2,
                               int T, int n_stream, int n_embd, float eps, void* stream) {
    if (T <= 0 || n_stream <= 0 || n_stream > 8 || n_embd <= 0 || (n_embd % 32) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const bool do_write = (mix != nullptr && w_write != nullptr && update != nullptr);
    const bool has_r2 = (w_read2 != nullptr && out_q8_2 != nullptr);
    if (n_embd <= 4096) {
        auto* q1 = static_cast<block_q8_1*>(out_q8_1);
        auto* q2 = static_cast<block_q8_1*>(out_q8_2);
        if (n_stream == 3) {
            if (do_write && has_r2) {
                k_hc_write_read2_norm_q8_reg<true, true, true><<<T, 256, 0, S(stream)>>>(
                    streams, mix, w_write, update, w_read1, norm_w1, out_f32_1, q1,
                    w_read2, norm_w2, out_f32_2, q2, n_stream, n_embd, eps);
            } else if (do_write) {
                k_hc_write_read2_norm_q8_reg<true, false, true><<<T, 256, 0, S(stream)>>>(
                    streams, mix, w_write, update, w_read1, norm_w1, out_f32_1, q1,
                    nullptr, nullptr, nullptr, nullptr, n_stream, n_embd, eps);
            } else if (has_r2) {
                k_hc_write_read2_norm_q8_reg<false, true, true><<<T, 256, 0, S(stream)>>>(
                    streams, nullptr, nullptr, nullptr, w_read1, norm_w1, out_f32_1, q1,
                    w_read2, norm_w2, out_f32_2, q2, n_stream, n_embd, eps);
            } else {
                k_hc_write_read2_norm_q8_reg<false, false, true><<<T, 256, 0, S(stream)>>>(
                    streams, nullptr, nullptr, nullptr, w_read1, norm_w1, out_f32_1, q1,
                    nullptr, nullptr, nullptr, nullptr, n_stream, n_embd, eps);
            }
        } else {
            if (do_write && has_r2) {
                k_hc_write_read2_norm_q8_reg<true, true, false><<<T, 256, 0, S(stream)>>>(
                    streams, mix, w_write, update, w_read1, norm_w1, out_f32_1, q1,
                    w_read2, norm_w2, out_f32_2, q2, n_stream, n_embd, eps);
            } else if (do_write) {
                k_hc_write_read2_norm_q8_reg<true, false, false><<<T, 256, 0, S(stream)>>>(
                    streams, mix, w_write, update, w_read1, norm_w1, out_f32_1, q1,
                    nullptr, nullptr, nullptr, nullptr, n_stream, n_embd, eps);
            } else if (has_r2) {
                k_hc_write_read2_norm_q8_reg<false, true, false><<<T, 256, 0, S(stream)>>>(
                    streams, nullptr, nullptr, nullptr, w_read1, norm_w1, out_f32_1, q1,
                    w_read2, norm_w2, out_f32_2, q2, n_stream, n_embd, eps);
            } else {
                k_hc_write_read2_norm_q8_reg<false, false, false><<<T, 256, 0, S(stream)>>>(
                    streams, nullptr, nullptr, nullptr, w_read1, norm_w1, out_f32_1, q1,
                    nullptr, nullptr, nullptr, nullptr, n_stream, n_embd, eps);
            }
        }
        return last();
    }
    int rc = 0;
    if (do_write) {
        rc = tkn_hc_write_read_norm_q8(streams, mix, w_write, update, w_read1, norm_w1, out_f32_1, out_q8_1,
                                       T, n_stream, n_embd, eps, stream);
    } else {
        rc = tkn_hc_read_norm_q8(streams, w_read1, norm_w1, out_f32_1, out_q8_1,
                                 T, n_stream, n_embd, eps, stream);
    }
    if (rc != 0 || !has_r2) return rc;
    return tkn_hc_read_norm_q8(streams, w_read2, norm_w2, out_f32_2, out_q8_2,
                               T, n_stream, n_embd, eps, stream);
}

int tkn_rms_norm(const float* x, const float* w, float* y, int rows, int cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return 0;
    k_rms_norm<<<rows, 256, 0, S(stream)>>>(x, w, y, cols, eps);
    return last();
}

int tkn_rms_norm_q8(const float* x, const float* w, float* out_f32, void* out_q8,
                    int rows, int cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return 0;
    if ((cols % 32) != 0) return static_cast<int>(hipErrorInvalidValue);
    k_rms_norm_q8<<<rows, 256, 0, S(stream)>>>(
        x, w, out_f32, static_cast<block_q8_1*>(out_q8), cols, eps);
    return last();
}

int tkn_layer_norm(const float* x, const float* w, const float* b, float* y,
                   int rows, int cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return 0;
    k_layer_norm<<<rows, 256, 0, S(stream)>>>(x, w, b, y, cols, eps);
    return last();
}

int tkn_relu_clamp_sqr(const float* x, float* y, int n, float limit, void* stream) {
    if (n <= 0) return 0;
    k_relu_clamp_sqr<<<(n + 255) / 256, 256, 0, S(stream)>>>(x, y, n, limit);
    return last();
}

int tkn_relu_clamp_sqr_q8(const float* x, void* out_q8, int T, int cols, float limit, void* stream) {
    if (T <= 0 || cols <= 0) return 0;
    if ((cols % 32) != 0) return static_cast<int>(hipErrorInvalidValue);
    const int64_t n_blocks = static_cast<int64_t>(T) * (cols / 32);
    k_relu_clamp_sqr_q8<<<(n_blocks + 7) / 8, 256, 0, S(stream)>>>(
        x, static_cast<block_q8_1*>(out_q8), n_blocks, limit);
    return last();
}

int tkn_add(float* y, const float* x, int n, void* stream) {
    if (n <= 0) return 0;
    k_add<<<(n + 255) / 256, 256, 0, S(stream)>>>(y, x, n);
    return last();
}

int tkn_concat_norm2(const float* e, const float* enorm, const float* h, const float* hnorm,
                     float* out, int T, int cols, float eps, void* stream) {
    if (T <= 0 || cols <= 0) return 0;
    k_concat_norm2<<<T, 256, 0, S(stream)>>>(e, enorm, h, hnorm, out, cols, eps);
    return last();
}

int tkn_concat_norm2_q8(const float* e, const float* enorm, const float* h, const float* hnorm,
                        void* out_q8, int T, int cols, float eps, void* stream) {
    if (T <= 0 || cols <= 0) return 0;
    if ((cols % 32) != 0) return static_cast<int>(hipErrorInvalidValue);
    k_concat_norm2_q8<<<T, 256, 0, S(stream)>>>(
        e, enorm, h, hnorm, static_cast<block_q8_1*>(out_q8), cols, eps);
    return last();
}

int tkn_embed(int qtype, const void* table, const int32_t* tok, float* out,
              int T, int n_embd, void* stream) {
    if (T <= 0 || n_embd <= 0) return 0;
    switch (qtype) {
        case TKN_QTYPE_Q8_0:
            k_embed_q8_0<<<T, 256, 0, S(stream)>>>(static_cast<const block_q8_0*>(table), tok, out, n_embd);
            return last();
        case TKN_QTYPE_BF16:
            k_embed_bf16<<<T, 256, 0, S(stream)>>>(static_cast<const uint16_t*>(table), tok, out, n_embd);
            return last();
        case TKN_QTYPE_F16:
            k_embed_f16<<<T, 256, 0, S(stream)>>>(static_cast<const __half*>(table), tok, out, n_embd);
            return last();
        case TKN_QTYPE_F32:
            k_embed_f32<<<T, 256, 0, S(stream)>>>(static_cast<const float*>(table), tok, out, n_embd);
            return last();
        default:
            return static_cast<int>(hipErrorInvalidValue);
    }
}

int tkn_argmax_rows(const float* x, int n, int rows, int ld, int32_t* out_idx, void* stream) {
    if (rows <= 0 || n <= 0) return 0;
    k_argmax_rows<<<rows, 256, 0, S(stream)>>>(x, n, ld, out_idx);
    return last();
}

int tkn_argmax_prob_rows(const float* x, int n, int rows, int ld,
                         int32_t* out_idx, float* out_prob, void* stream) {
    if (rows <= 0 || n <= 0) return 0;
    k_argmax_prob_rows<<<rows, 256, 0, S(stream)>>>(x, n, ld, out_idx, out_prob);
    return last();
}

int tkn_topk_logits_rows(const float* x, int n, int rows, int ld,
                         int k, float inv_temp,
                         int32_t* out_ids, float* out_vals,
                         float* out_max, float* out_sum_exp, void* stream) {
    if (rows <= 0 || n <= 0) return 0;
    if (k <= 0 || k > TOPK_MAX_K || ld < n) return static_cast<int>(hipErrorInvalidValue);
    if (!g_topk_scratch.ensure(rows)) return static_cast<int>(hipErrorMemoryAllocation);
    dim3 g1(TOPK_SPLITS, rows);
    k_topk_split_p1<<<g1, 256, 0, S(stream)>>>(
        x, n, ld, k, inv_temp,
        g_topk_scratch.part_ids, g_topk_scratch.part_vals,
        g_topk_scratch.part_max, g_topk_scratch.part_sum);
    int rc = last();
    if (rc != 0) return rc;
    k_topk_split_p2<<<rows, 256, 0, S(stream)>>>(
        g_topk_scratch.part_ids, g_topk_scratch.part_vals,
        g_topk_scratch.part_max, g_topk_scratch.part_sum,
        k, inv_temp, out_ids, out_vals, out_max, out_sum_exp);
    return last();
}

int tkn_f32_matvec(const float* W, const float* x, float* y, int n_in, int n_out, int T, void* stream) {
    if (T <= 0 || n_in <= 0 || n_out <= 0) return 0;
#if defined(__HIP_PLATFORM_AMD__)
    // Prefill fast path (T >= 32): exact FP32 hipBLASLt GEMM (25x faster than k_f32_matvec_t on router!).
    if (T >= 32 && n_out >= 16) {
        if (tkn_lt::gemm_f32(nullptr, S(stream), true, false, n_out, T, n_in,
                             1.0f, W, n_in, 0, x, n_in, 0, 0.0f, y, n_out, 0, 1)) {
            return last();
        }
    }
#endif
    LAUNCH_MATVEC(k_f32_matvec_t, W, x, y, n_in, n_out, T, S(stream));
    return last();
}

int tkn_linear_q8(int qtype, const void* W, int n_out_total, const void* x_q8, float* y,
                  int n_in, int n_out, int T, void* stream) {
    if (T <= 0 || n_in <= 0 || n_out <= 0) return 0;
    if ((n_in % 32) != 0) return static_cast<int>(hipErrorInvalidValue);
    const auto* xq = static_cast<const block_q8_1*>(x_q8);
    if (qtype == TKN_QTYPE_Q8_0_PACKED) {
        return launch_q8p(W, n_out_total, xq, y, n_in, n_out, T, S(stream));
    }
    if (qtype == TKN_QTYPE_Q8_0) {
#if defined(__HIP_PLATFORM_AMD__)
        // Opt-in Hadamard-rotated W4A4 (iu4 WMMA) dense prefill (T >= 64, n_in % 256 == 0).
        if (prefill_i4_enabled() && T >= 64 && n_out >= 128 && (n_in % 256) == 0) {
            if (launch_prefill_i4<TKN_QTYPE_Q8_0>(W, n_out_total, xq, y, n_in, n_out, T, S(stream))) {
                return last();
            }
        }
        // Opt-in zero-extra-VRAM fused LDS WMMA dense prefill (T >= 64, n_in % 64 == 0).
        // mode=1: exact iu8, mode=2: BF16 LDS WMMA, mode=3: FP16 LDS WMMA
        if (prefill_i8_enabled() && T >= 64 && n_out >= 128 && (n_in % 64) == 0) {
            const dim3 grid((T + 127) / 128, (n_out + 127) / 128, 1);
            const int mode = g_prefill_i8.load(std::memory_order_relaxed);
            if (mode == 2) {
                k_bf16_prefill_lds<TKN_QTYPE_Q8_0, false><<<grid, 256, 0, S(stream)>>>(
                    W, n_out_total, xq, y, n_in, n_out, T);
            } else if (mode == 3) {
                k_bf16_prefill_lds<TKN_QTYPE_Q8_0, true><<<grid, 256, 0, S(stream)>>>(
                    W, n_out_total, xq, y, n_in, n_out, T);
            } else {
                k_i8_prefill_lds<TKN_QTYPE_Q8_0><<<grid, 256, 0, S(stream)>>>(
                    W, n_out_total, xq, y, n_in, n_out, T);
            }
            return last();
        }
        // Prefill fast path (T >= 64): dequant Q8_0 + Q8_1 -> BF16 and run 41-TFLOPS hipBLASLt BF16->BF16 (FP32 acc)!
        if (T >= 64 && n_out >= 128 && n_out <= 32768) {
            const size_t w_elems = static_cast<size_t>(n_out) * n_in;
            const size_t x_elems = static_cast<size_t>(T) * n_in;
            const size_t y_elems = static_cast<size_t>(T) * n_out;
            if (g_pf_f16.ensure(w_elems, x_elems, y_elems)) {
                const int64_t w_blks = static_cast<int64_t>(w_elems / 32);
                const int64_t x_blks = static_cast<int64_t>(x_elems / 32);
                auto* w_bf = reinterpret_cast<uint16_t*>(g_pf_f16.w_f16);
                auto* x_bf = reinterpret_cast<uint16_t*>(g_pf_f16.x_f16);
                auto* y_bf = reinterpret_cast<uint16_t*>(g_pf_f16.y_f16);
                k_dequant_q8_0_to_bf16<<<(w_blks + 7) / 8, 256, 0, S(stream)>>>(
                    static_cast<const block_q8_0*>(W), w_bf, w_blks);
                k_dequant_q8_1_to_bf16<<<(x_blks + 7) / 8, 256, 0, S(stream)>>>(
                    xq, x_bf, x_blks);
                if (tkn_lt::gemm_bf16_bf16_acc32(
                        nullptr, S(stream), true, false, n_out, T, n_in,
                        1.0f, w_bf, n_in, 0,
                        x_bf, n_in, 0,
                        0.0f, y_bf, n_out, 0, 1)) {
                    const int64_t n2 = static_cast<int64_t>((y_elems + 1) / 2);
                    k_bf16_to_f32<<<(n2 + 255) / 256, 256, 0, S(stream)>>>(
                        y_bf, y, static_cast<int64_t>(y_elems));
                    return last();
                }
            }
        }
        if (T >= 32 && n_out >= 16) {
            const dim3 grid((n_out + 63) / 64, (T + 15) / 16, 1);
            k_q8_0_q8_1_wmma<<<grid, 128, 0, S(stream)>>>(
                static_cast<const block_q8_0*>(W), xq, y, n_in, n_out, T);
            return last();
        }
#endif
        LAUNCH_MATVEC(k_q8_0_q8_1_matvec_t, static_cast<const block_q8_0*>(W), xq, y, n_in, n_out, T, S(stream));
        return last();
    }
    if (qtype == TKN_QTYPE_Q4_0 || qtype == TKN_QTYPE_Q5_0 || qtype == TKN_QTYPE_Q6_0) {
#if defined(__HIP_PLATFORM_AMD__)
        if (prefill_i4_enabled() && T >= 64 && n_out >= 128 && (n_in % 256) == 0) {
            bool ok = false;
            if (qtype == TKN_QTYPE_Q4_0) {
                ok = launch_prefill_i4<TKN_QTYPE_Q4_0>(W, n_out_total, xq, y, n_in, n_out, T, S(stream));
            } else if (qtype == TKN_QTYPE_Q5_0) {
                ok = launch_prefill_i4<TKN_QTYPE_Q5_0>(W, n_out_total, xq, y, n_in, n_out, T, S(stream));
            } else {
                ok = launch_prefill_i4<TKN_QTYPE_Q6_0>(W, n_out_total, xq, y, n_in, n_out, T, S(stream));
            }
            if (ok) return last();
        }
        if (prefill_i8_enabled() && T >= 64 && n_out >= 128 && (n_in % 64) == 0) {
            const dim3 grid((T + 127) / 128, (n_out + 127) / 128, 1);
            const int mode = g_prefill_i8.load(std::memory_order_relaxed);
            if (mode == 2) {
                if (qtype == TKN_QTYPE_Q4_0) {
                    k_bf16_prefill_lds<TKN_QTYPE_Q4_0, false><<<grid, 256, 0, S(stream)>>>(
                        W, n_out_total, xq, y, n_in, n_out, T);
                } else if (qtype == TKN_QTYPE_Q5_0) {
                    k_bf16_prefill_lds<TKN_QTYPE_Q5_0, false><<<grid, 256, 0, S(stream)>>>(
                        W, n_out_total, xq, y, n_in, n_out, T);
                } else {
                    k_bf16_prefill_lds<TKN_QTYPE_Q6_0, false><<<grid, 256, 0, S(stream)>>>(
                        W, n_out_total, xq, y, n_in, n_out, T);
                }
            } else if (mode == 3) {
                if (qtype == TKN_QTYPE_Q4_0) {
                    k_bf16_prefill_lds<TKN_QTYPE_Q4_0, true><<<grid, 256, 0, S(stream)>>>(
                        W, n_out_total, xq, y, n_in, n_out, T);
                } else if (qtype == TKN_QTYPE_Q5_0) {
                    k_bf16_prefill_lds<TKN_QTYPE_Q5_0, true><<<grid, 256, 0, S(stream)>>>(
                        W, n_out_total, xq, y, n_in, n_out, T);
                } else {
                    k_bf16_prefill_lds<TKN_QTYPE_Q6_0, true><<<grid, 256, 0, S(stream)>>>(
                        W, n_out_total, xq, y, n_in, n_out, T);
                }
            } else {
                if (qtype == TKN_QTYPE_Q4_0) {
                    k_i8_prefill_lds<TKN_QTYPE_Q4_0><<<grid, 256, 0, S(stream)>>>(
                        W, n_out_total, xq, y, n_in, n_out, T);
                } else if (qtype == TKN_QTYPE_Q5_0) {
                    k_i8_prefill_lds<TKN_QTYPE_Q5_0><<<grid, 256, 0, S(stream)>>>(
                        W, n_out_total, xq, y, n_in, n_out, T);
                } else {
                    k_i8_prefill_lds<TKN_QTYPE_Q6_0><<<grid, 256, 0, S(stream)>>>(
                        W, n_out_total, xq, y, n_in, n_out, T);
                }
            }
            return last();
        }
        if (T >= 64 && n_out >= 128 && n_out <= 32768) {
            const size_t w_elems = static_cast<size_t>(n_out) * n_in;
            const size_t x_elems = static_cast<size_t>(T) * n_in;
            const size_t y_elems = static_cast<size_t>(T) * n_out;
            if (g_pf_f16.ensure(w_elems, x_elems, y_elems)) {
                const int64_t w_blks = static_cast<int64_t>(w_elems / 32);
                const int64_t x_blks = static_cast<int64_t>(x_elems / 32);
                auto* w_bf = reinterpret_cast<uint16_t*>(g_pf_f16.w_f16);
                auto* x_bf = reinterpret_cast<uint16_t*>(g_pf_f16.x_f16);
                auto* y_bf = reinterpret_cast<uint16_t*>(g_pf_f16.y_f16);
                if (qtype == TKN_QTYPE_Q4_0) {
                    k_dequant_q4_0_to_bf16<<<(w_blks + 7) / 8, 256, 0, S(stream)>>>(
                        static_cast<const block_q4_0*>(W), w_bf, w_blks);
                } else if (qtype == TKN_QTYPE_Q5_0) {
                    k_dequant_q5_0_to_bf16<<<(w_blks + 7) / 8, 256, 0, S(stream)>>>(
                        static_cast<const block_q5_0*>(W), w_bf, w_blks);
                } else {
                    k_dequant_q6_0_to_bf16<<<(w_blks + 7) / 8, 256, 0, S(stream)>>>(
                        static_cast<const block_q6_0*>(W), w_bf, w_blks);
                }
                k_dequant_q8_1_to_bf16<<<(x_blks + 7) / 8, 256, 0, S(stream)>>>(
                    xq, x_bf, x_blks);
                if (tkn_lt::gemm_bf16_bf16_acc32(
                        nullptr, S(stream), true, false, n_out, T, n_in,
                        1.0f, w_bf, n_in, 0,
                        x_bf, n_in, 0,
                        0.0f, y_bf, n_out, 0, 1)) {
                    const int64_t n2 = static_cast<int64_t>((y_elems + 1) / 2);
                    k_bf16_to_f32<<<(n2 + 255) / 256, 256, 0, S(stream)>>>(
                        y_bf, y, static_cast<int64_t>(y_elems));
                    return last();
                }
            }
        }
#endif
        if (qtype == TKN_QTYPE_Q4_0) {
            LAUNCH_MATVEC(k_q4_0_q8_1_matvec_t, static_cast<const block_q4_0*>(W), xq, y, n_in, n_out, T, S(stream));
        } else if (qtype == TKN_QTYPE_Q5_0) {
            LAUNCH_MATVEC(k_q5_0_q8_1_matvec_t, static_cast<const block_q5_0*>(W), xq, y, n_in, n_out, T, S(stream));
        } else {
            LAUNCH_MATVEC(k_q6_0_q8_1_matvec_t, static_cast<const block_q6_0*>(W), xq, y, n_in, n_out, T, S(stream));
        }
        return last();
    }
    return static_cast<int>(hipErrorInvalidValue);
}

int tkn_dequant_q8_1_to_bf16(const void* x_q8, void* x_bf16, int T, int n_in, void* stream) {
    if (T <= 0 || n_in <= 0) return 0;
    if ((n_in % 32) != 0) return static_cast<int>(hipErrorInvalidValue);
    const int64_t x_blks = static_cast<int64_t>(T) * (n_in / 32);
    k_dequant_q8_1_to_bf16<<<(x_blks + 7) / 8, 256, 0, S(stream)>>>(
        static_cast<const block_q8_1*>(x_q8), static_cast<uint16_t*>(x_bf16), x_blks);
    return last();
}

int tkn_linear_bf16_x(int qtype, const void* W, int n_out_total, const void* x_bf16, float* y,
                      int n_in, int n_out, int T, void* stream) {
    if (T <= 0 || n_in <= 0 || n_out <= 0) return 0;
    if ((n_in % 32) != 0) return static_cast<int>(hipErrorInvalidValue);
#if defined(__HIP_PLATFORM_AMD__)
    if (T >= 64 && n_out >= 128 && n_out <= 32768
        && (qtype == TKN_QTYPE_Q8_0 || qtype == TKN_QTYPE_Q8_0_PACKED
            || qtype == TKN_QTYPE_Q4_0 || qtype == TKN_QTYPE_Q5_0 || qtype == TKN_QTYPE_Q6_0)) {
        const size_t w_elems = static_cast<size_t>(n_out) * n_in;
        const size_t y_elems = static_cast<size_t>(T) * n_out;
        if (g_pf_f16.ensure(w_elems, 0, y_elems)) {
            const int64_t w_blks = static_cast<int64_t>(w_elems / 32);
            auto* w_bf = reinterpret_cast<uint16_t*>(g_pf_f16.w_f16);
            auto* y_bf = reinterpret_cast<uint16_t*>(g_pf_f16.y_f16);
            if (qtype == TKN_QTYPE_Q8_0) {
                k_dequant_q8_0_to_bf16<<<(w_blks + 7) / 8, 256, 0, S(stream)>>>(
                    static_cast<const block_q8_0*>(W), w_bf, w_blks);
            } else if (qtype == TKN_QTYPE_Q8_0_PACKED) {
                k_dequant_q8_0_packed_to_bf16<<<(w_blks + 7) / 8, 256, 0, S(stream)>>>(
                    W, static_cast<int64_t>(n_out_total), static_cast<int64_t>(n_in), w_bf, w_blks);
            } else if (qtype == TKN_QTYPE_Q4_0) {
                k_dequant_q4_0_to_bf16<<<(w_blks + 7) / 8, 256, 0, S(stream)>>>(
                    static_cast<const block_q4_0*>(W), w_bf, w_blks);
            } else if (qtype == TKN_QTYPE_Q5_0) {
                k_dequant_q5_0_to_bf16<<<(w_blks + 7) / 8, 256, 0, S(stream)>>>(
                    static_cast<const block_q5_0*>(W), w_bf, w_blks);
            } else {
                k_dequant_q6_0_to_bf16<<<(w_blks + 7) / 8, 256, 0, S(stream)>>>(
                    static_cast<const block_q6_0*>(W), w_bf, w_blks);
            }
            if (tkn_lt::gemm_bf16_bf16_acc32(
                    nullptr, S(stream), true, false, n_out, T, n_in,
                    1.0f, w_bf, n_in, 0,
                    x_bf16, n_in, 0,
                    0.0f, y_bf, n_out, 0, 1)) {
                const int64_t n2 = static_cast<int64_t>((y_elems + 1) / 2);
                k_bf16_to_f32<<<(n2 + 255) / 256, 256, 0, S(stream)>>>(
                    y_bf, y, static_cast<int64_t>(y_elems));
                return last();
            }
        }
    }
#endif
    return static_cast<int>(hipErrorInvalidValue);
}

int tkn_gather_rows(const void* src, const int32_t* row_ids, void* dst,
                    int n_rows, size_t row_bytes, void* stream) {
    if (n_rows <= 0 || row_bytes == 0) return 0;
    k_gather_rows<<<n_rows, 256, 0, S(stream)>>>(
        static_cast<const uint8_t*>(src), row_ids, static_cast<uint8_t*>(dst), row_bytes);
    return last();
}

int tkn_requant_q8_0(const void* src_q8_0, void* dst, int dst_qtype,
                     int n_rows, int n_in, void* stream) {
    if (n_rows <= 0 || n_in <= 0) return 0;
    if ((n_in % 32) != 0) return static_cast<int>(hipErrorInvalidValue);
    const int64_t n_blocks = static_cast<int64_t>(n_rows) * (n_in / 32);
    const int grid = static_cast<int>((n_blocks + 255) / 256);
    switch (dst_qtype) {
        case TKN_QTYPE_Q4_0:
            k_requant_q8_0_to_q4_0<<<grid, 256, 0, S(stream)>>>(
                static_cast<const block_q8_0*>(src_q8_0), static_cast<block_q4_0*>(dst), n_blocks);
            return last();
        case TKN_QTYPE_Q5_0:
            k_requant_q8_0_to_q5_0<<<grid, 256, 0, S(stream)>>>(
                static_cast<const block_q8_0*>(src_q8_0), static_cast<block_q5_0*>(dst), n_blocks);
            return last();
        case TKN_QTYPE_Q6_0:
            k_requant_q8_0_to_q6_0<<<grid, 256, 0, S(stream)>>>(
                static_cast<const block_q8_0*>(src_q8_0), static_cast<block_q6_0*>(dst), n_blocks);
            return last();
        case TKN_QTYPE_Q8_0_PACKED:
            k_pack_q8_0<<<static_cast<int>((n_blocks + 7) / 8), 256, 0, S(stream)>>>(
                static_cast<const block_q8_0*>(src_q8_0), dst,
                static_cast<int64_t>(n_rows), static_cast<int64_t>(n_in));
            return last();
        default:
            return static_cast<int>(hipErrorInvalidValue);
    }
}

int tkn_linear(void* blas_handle, int qtype, const void* W, const float* x, float* y,
               int n_in, int n_out, int T, void* scratch_f16, void* stream) {
    if (T <= 0 || n_in <= 0 || n_out <= 0) return 0;

    if ((qtype == TKN_QTYPE_Q8_0_PACKED || qtype == TKN_QTYPE_Q8_0 ||
         qtype == TKN_QTYPE_Q4_0 || qtype == TKN_QTYPE_Q5_0 || qtype == TKN_QTYPE_Q6_0) &&
        (n_in % 32) == 0) {
        const int64_t n_blocks = static_cast<int64_t>(T) * (n_in / 32);
        block_q8_1* xq = g_q8_scratch.ensure(static_cast<size_t>(n_blocks));
        if (xq != nullptr) {
            k_quantize_q8_1<<<(n_blocks + 7) / 8, 256, 0, S(stream)>>>(x, xq, n_blocks);
            return tkn_linear_q8(qtype, W, n_out, xq, y, n_in, n_out, T, stream);
        }
    }

    if (T > 16 && blas_handle != nullptr && scratch_f16 != nullptr &&
        (qtype == TKN_QTYPE_BF16 || qtype == TKN_QTYPE_F32 || qtype == TKN_QTYPE_F16)) {
        const int64_t w_elems = static_cast<int64_t>(n_out) * n_in;
        const int64_t x_elems = static_cast<int64_t>(T) * n_in;
        __half* w_f16 = static_cast<__half*>(scratch_f16);
        __half* x_f16 = w_f16 + w_elems;

        const void* w_ptr = w_f16;
        if (qtype == TKN_QTYPE_BF16) {
            k_cast_bf16_to_f16<<<(w_elems + 255) / 256, 256, 0, S(stream)>>>(
                static_cast<const uint16_t*>(W), w_f16, w_elems);
        } else if (qtype == TKN_QTYPE_F32) {
            k_cast_f32_to_f16<<<(w_elems + 255) / 256, 256, 0, S(stream)>>>(
                static_cast<const float*>(W), w_f16, w_elems);
        } else {
            w_ptr = W;
            x_f16 = w_f16;
        }
        k_cast_f32_to_f16<<<(x_elems + 255) / 256, 256, 0, S(stream)>>>(x, x_f16, x_elems);
        const int rc = last();
        if (rc != 0) return rc;

        auto h = reinterpret_cast<hipblasHandle_t>(blas_handle);
        hipblasSetStream(h, S(stream));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        hipblasStatus_t st = hipblasGemmEx(
            h, HIPBLAS_OP_T, HIPBLAS_OP_N,
            n_out, T, n_in,
            &alpha,
            w_ptr, HIP_R_16F, n_in,
            x_f16, HIP_R_16F, n_in,
            &beta,
            y, HIP_R_32F, n_out,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
        return st == HIPBLAS_STATUS_SUCCESS ? 0 : static_cast<int>(hipErrorUnknown);
    }

    switch (qtype) {
        case TKN_QTYPE_BF16:
            LAUNCH_MATVEC(k_bf16_matvec_t, static_cast<const uint16_t*>(W), x, y, n_in, n_out, T, S(stream));
            return last();
        case TKN_QTYPE_F16:
            LAUNCH_MATVEC(k_f16_matvec_t, static_cast<const __half*>(W), x, y, n_in, n_out, T, S(stream));
            return last();
        case TKN_QTYPE_F32:
            LAUNCH_MATVEC(k_f32_matvec_t, static_cast<const float*>(W), x, y, n_in, n_out, T, S(stream));
            return last();
        default:
            return static_cast<int>(hipErrorInvalidValue);
    }
}

int tkn_router(const float* logits, const float* bias, int32_t* ids, float* weights,
               int T, int n_exp, int k, float scale, int norm_w, int bias_on_logits, void* stream) {
    if (T <= 0 || n_exp <= 0 || k <= 0 || k > n_exp) return static_cast<int>(hipErrorInvalidValue);
    const size_t smem = static_cast<size_t>(n_exp) * 2 * sizeof(float);
    k_router<<<T, 256, smem, S(stream)>>>(logits, bias, ids, weights, n_exp, k, scale, norm_w, bias_on_logits);
    return last();
}

int tkn_moe_combine(const float* expert_out, const float* weights, float* out,
                    int T, int k, int dim, void* stream) {
    if (T <= 0 || k <= 0 || dim <= 0) return 0;
    const int total = T * dim;
    k_moe_combine<<<(total + 255) / 256, 256, 0, S(stream)>>>(expert_out, weights, out, T, k, dim);
    return last();
}

int tkn_moe_combine_norm_q8(const float* expert_out, const float* weights, const float* norm_w,
                            float* out_f32, void* out_q8,
                            int T, int k, int dim, float eps, void* stream) {
    if (T <= 0 || k <= 0 || k > 32 || dim <= 0 || (dim % 32) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const size_t smem = static_cast<size_t>(dim) * sizeof(float);
    k_moe_combine_norm_q8<<<T, 256, smem, S(stream)>>>(
        expert_out, weights, norm_w, out_f32, static_cast<block_q8_1*>(out_q8), k, dim, eps);
    return last();
}

__global__ void k_expert_residency_guard(
    int32_t* __restrict__ route_ids, int n_ids, const uint8_t* __restrict__ resident_a,
    const uint8_t* __restrict__ resident_b, int n_experts, const int32_t* __restrict__ fallback_ptr,
    int layer_id, uint32_t* __restrict__ miss_count, int32_t* __restrict__ miss_pairs,
    int max_misses) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
                + static_cast<int>(threadIdx.x);
    if (i >= n_ids) return;
    const int32_t eid = route_ids[i];
    if (eid < 0 || eid >= n_experts) return;
    const bool ok = (resident_a[eid] != 0) && (resident_b == nullptr || resident_b[eid] != 0);
    if (!ok) {
        const uint32_t slot = atomicAdd(miss_count, 1u);
        if (static_cast<int>(slot) < max_misses) {
            miss_pairs[slot * 2] = layer_id;
            miss_pairs[slot * 2 + 1] = eid;
        }
        route_ids[i] = *fallback_ptr;
    }
}

int tkn_check_finite_f32(const float* x, int n, int32_t* out_tag_elem, int tag, void* stream) {
    if (n <= 0 || !x || !out_tag_elem) return 0;
    const int blocks = min((n + 255) / 256, 64);
    k_check_finite_f32<<<blocks, 256, 0, S(stream)>>>(x, n, out_tag_elem, tag);
    return last();
}

int tkn_expert_residency_guard(int32_t* route_ids, int n_ids, const uint8_t* resident_a,
                               const uint8_t* resident_b, int n_experts,
                               const int32_t* fallback_ptr, int layer_id, uint32_t* miss_count,
                               int32_t* miss_pairs, int max_misses, void* stream) {
    if (n_ids <= 0 || n_experts <= 0) return 0;
    if (!route_ids || !resident_a || !fallback_ptr || !miss_count || !miss_pairs) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const int blocks = (n_ids + 63) / 64;
    k_expert_residency_guard<<<blocks, 64, 0, S(stream)>>>(
        route_ids, n_ids, resident_a, resident_b, n_experts, fallback_ptr, layer_id,
        miss_count, miss_pairs, max_misses);
    return last();
}

}  // extern "C"
