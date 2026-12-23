// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#if defined(STRATA_HIP_GFX906)
#include "strata/kernels/gfx_arch.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;
static_assert(G % 4 == 0 && G <= 16, "qsa_decode_attn: query heads per KV head must be 4, 8, 12 or 16");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_decode_attn is compiled for core/geometry.hpp");
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;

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

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = *reinterpret_cast<const uint4*>(base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
    const uint16_t sbits = (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(blk->d));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint8_t* bytes = blk->qs + j;
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] & 0x0F) - 8) * d;
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) out[k] = (float) ((int)(bytes[k] >> 4) - 8) * d;
    }
}
template <int KV_MODE>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4(p, value, row, d0, out);
        else load8_q8(p, value, row, d0, out);
    } else load8_q4(p, value, row, d0, out);
}

// Exact-intent score reduce-scatter: the same butterfly pairs as twelve warp_sum calls,
// with 16 shuffle exchanges instead of 60. Used only by the opt-in gfx906 INT8
// query-swizzled specialization; softmax, value accumulation and merge are unchanged.
[[maybe_unused]] __device__ __forceinline__ float reduce12_gfx906(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
[[maybe_unused]] __device__ __forceinline__ int reduce12_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false>
__device__ __forceinline__ void attn_chunk_body(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads
    __shared__ float sp[G][CHUNK];                // scores, then probabilities
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // Opt-in gfx906 batched attention: a bijective XOR of query dimensions in LDS only. It swaps the two
    // float4 halves of lanes whose bit 2 is set, retaining 16-byte alignment and the 12 KB tile.
    // The scoring reads undo this permutation; FP operands and operation order are unchanged.
    static_assert(!QUERY_SWIZZLE || !LANE_CELL, "query swizzle is for warp scoring only");
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        const int sd = QUERY_SWIZZLE ? (d ^ ((d >> 3) & 4)) : d;
        sq[i / HD][sd] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    if constexpr (LANE_CELL) {
        // S25 (STRATA_ATTN_LANECELL=1): thread t scores cell t % 64 for heads 3 (t / 64) .. +2 by itself - the same
        // 8-dimension partial per former lane (the identical expression), then the former warp_sum's butterfly as
        // lane 0 ran it (a[l] += a[l + o] for o = 16 .. 1), so every score is bit-identical without 12 shuffle
        // reductions per cell
        constexpr int HPT = G * CHUNK / THREADS;   // heads per thread (3)
        const int c = t % CHUNK, h0 = (t / CHUNK) * HPT;
        if (c >= n_here || srow[c] < 0) {
#pragma unroll
            for (int j = 0; j < HPT; ++j) sp[h0 + j][c] = -FLT_MAX;
        } else {
            float a[HPT][32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], l * 8, k8);
#pragma unroll
                for (int j = 0; j < HPT; ++j) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8 + 4]);
                    float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    a[j][l] = s;
                }
            }
#pragma unroll
            for (int j = 0; j < HPT; ++j) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int l = 0; l < o; ++l) a[j][l] = a[j][l] + a[j][l + o];
                sp[h0 + j][c] = a[j][0] * scale;
            }
        }
    } else
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        if constexpr (REDUCE12) {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            part[h] = s;
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12_gfx906(part, lane);
        const int head = reduce12_head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) sp[head][c] = score * scale;
        } else {
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = QUERY_SWIZZLE ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = warp_sum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        float v;
        if constexpr (KV_MODE == 0) {
            v = __half2float(__ushort_as_half(p.v_pool[srow[c] * HD + t]));
        } else if constexpr (KV_MODE == 1) {
            const float sc = __half2float(__ushort_as_half(p.v_scale[srow[c] * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
            v = (float) p.v_q[srow[c] * HD + t] * sc;
        } else {   // modes 2 and 3: V is rotated Q4_0 (`kv_q4.hpp`); the caller rotates the output back
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0;
            const int rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + srow[c] * bytes_per_head) + b;
            const float dd = __half2float(__ushort_as_half(blk->d));
            const int j = rem < 16 ? rem : (rem - 16);
            const uint8_t byte = blk->qs[j];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            v = (float) nibble * dd;
        }
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

// The globals the host launches: the base kernel unchanged (the bodies above are bit-identical to what they ran),
// and the multi-slot variant, where row blockIdx.z picks its pools out of the by-value slot array and shares the
// rest of the arguments.  Same launch bounds as before, so register allocation and thus the arithmetic are too.
template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_body<KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                                  part_acc, part_m, part_l, n_chunks, cap,
                                                                  scratch_stride);
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_slots(const QsaAttnBatchSlots slots,
                                                                   const float* __restrict__ q,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m,
                                                                   float* __restrict__ part_l,
                                                                   int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_body<KV_MODE, false, false, false>(q, slots.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                  part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// PR #540 (sskver): the same attention with fewer shuffles and less shared-memory traffic, bit for bit the kernel
// above (same operands, same order); +7% prompt speed on a V100, where this kernel reads every prompt chunk.  It
// uses more registers (80 vs 38 on sm_70), so on CUDA it runs on cards below sm_75 only, and exists only in the
// experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON).  HIP: built for wave32 cards (not the gfx906 wave64 backend) and
// run on gfx103x (RDNA2), with 8 cells per step and the butterfly's lane exchanges in registers (DPP / permlanex16)
// instead of ds_bpermute: there the score loop is bound by the LDS pipe (the q reads and ds_bpermute share it), not by
// occupancy - 8 cells per step at 7 waves/SIMD beat 1 cell at 9.  Every other card keeps exactly the kernel above.
#if defined(STRATA_EXPERIMENTAL_SM60) || (defined(__HIPCC__) && !defined(STRATA_HIP_GFX906))
#define STRATA_ATTN_PRE75_BUILT 1
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
// A butterfly step's lane exchange, `M` = 1, 2, 4, 8 or 16.  DPP (HIP, wave32): in registers - DPP row_xmask within a
// 16-lane row, v_permlanex16 across the two rows - instead of ds_bpermute; the same value moves, so every sum is
// unchanged bit for bit.
template <bool DPP, int M> __device__ __forceinline__ float shfl_x(float v) {
#if defined(__HIPCC__)
    if constexpr (DPP) {
        const int x = __float_as_int(v);
        if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
        else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));   // row_xmask:M
    }
#endif
    return __shfl_xor_sync(0xffffffffu, v, M);
}
// warp_sum / warp_max with the same pairing order (xor 16, 8, 4, 2, 1)
template <bool DPP> __device__ __forceinline__ float warp_sum_x(float v) {
    v += shfl_x<DPP, 16>(v); v += shfl_x<DPP, 8>(v); v += shfl_x<DPP, 4>(v); v += shfl_x<DPP, 2>(v); v += shfl_x<DPP, 1>(v);
    return v;
}
template <bool DPP> __device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, shfl_x<DPP, 16>(v)); v = fmaxf(v, shfl_x<DPP, 8>(v)); v = fmaxf(v, shfl_x<DPP, 4>(v));
    v = fmaxf(v, shfl_x<DPP, 2>(v)); v = fmaxf(v, shfl_x<DPP, 1>(v));
    return v;
}
// The 12 heads' lane sums (`part[12..15]` zero), reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1):
// every output adds the same two operands at every level, so each sum is bit for bit warp_sum's (float add commutes),
// for 16 shuffles instead of 12 x 5.  Lane l ends holding head head_of_lane(l); lanes l and l^1 agree.
template <bool DPP> __device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + shfl_x<DPP, 16>(hi ? part[i] : part[i + 8]);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + shfl_x<DPP, 8>(hi ? r8[i] : r8[i + 4]);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + shfl_x<DPP, 4>(hi ? r4[i] : r4[i + 2]);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + shfl_x<DPP, 2>(hi2 ? r2[0] : r2[1]);
    return r1 + shfl_x<DPP, 1>(r1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// One V element of pool row `row`, dimension `d` (the value loop's own thread index), per KV format.
template <int KV_MODE>
__device__ __forceinline__ float load_v1(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + d]));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return (float) p.v_q[row * HD + d] * sc;
    } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__device__ __forceinline__ void attn_chunk_pre75_body(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads (dead once the scores are done)
    __shared__ float sp[G][CHUNK];                // scores
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    // probabilities, cell-major: the value loop reads one cell's 12 as three float4.  They are first written after the
    // __syncthreads that ends the score phase, the last reader of sq, so they share its storage (64 x 12 of its 256 x 12
    // floats) and the block's shared memory stays what it was before the cell-major layout.
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(CHUNK * G <= G * HD, "spt must fit in sq");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.  NC cells per step
    // (warp + 8 * (i + j)): a lane's q slice comes out of shared memory once for all of them, which cuts the traffic
    // that bounds this phase (24 x 16 B per lane per cell, against the FMAs) by NC; every dot product is the same
    // expression as for a single cell, so the scores are unchanged.
    constexpr int NC = NC_;   // CUDA 2 (4 measured slower on a V100: the registers cost occupancy); HIP gfx103x 8
    const int hd = head_of_lane(lane);
    for (int i = 0; i < CHUNK / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {   // a masked or out-of-range cell in the group: one cell at a time
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<DPP_>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<DPP_>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    // One cell's 12 weights (three broadcast float4 loads) into the 12 accumulators; the cells are folded in
    // ascending order, so the sums are the plain loop's, bit for bit.
    const auto fold = [&](int c, float v) {
        const float4* w4 = reinterpret_cast<const float4*>(spt[c]);
        const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
        acc[0] = fmaf(w0.x, v, acc[0]);  acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);  acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);  acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);  acc[7] = fmaf(w1.w, v, acc[7]);
        acc[8] = fmaf(w2.x, v, acc[8]);  acc[9] = fmaf(w2.y, v, acc[9]);
        acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
    };
    int c = 0;
    // four cells at a time with their V loads issued together (the loop was one dependent load chain per cell);
    // a group holding a masked cell (page -1, rare) leaves this loop and the scalar one below finishes the chunk.
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
        const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
        fold(c, v0);
        fold(c + 1, v1);
        fold(c + 2, v2);
        fold(c + 3, v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

// The pre75 globals, mirroring the base pair above: unchanged launches of the same body, plus the multi-slot
// variant whose row blockIdx.z takes its pools from the by-value slot array.
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_pre75(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                              n_chunks, cap, scratch_stride);
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_pre75_slots(const QsaAttnBatchSlots slots,
                                                                         const float* __restrict__ q,
                                                                         const int32_t* __restrict__ ids,
                                                                         const int32_t* __restrict__ step,
                                                                         int n_kv_heads, int page_size, float scale,
                                                                         float* __restrict__ part_acc,
                                                                         float* __restrict__ part_m,
                                                                         float* __restrict__ part_l,
                                                                         int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, slots.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                              part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}
#endif  // STRATA_ATTN_PRE75_BUILT

__global__ void __launch_bounds__(HD) attn_merge_kernel(const float* __restrict__ part_acc,
                                                        const float* __restrict__ part_m,
                                                        const float* __restrict__ part_l, int n_chunks,
                                                        float* __restrict__ attn, long long scratch_stride = 0) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;                 // global query head
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

// ---- Intra-slot speculative K/V sharing (2..8 same-slot rows) ----
constexpr int kSharedMaxQ = 8;

__device__ __forceinline__ int lower_bound_i32(const int32_t* a, int n, int32_t target) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (a[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void __launch_bounds__(THREADS) qsa_union_ids_kernel(const int32_t* __restrict__ ids,
                                                                  const int32_t* __restrict__ steps, int cap, int n_q,
                                                                  int32_t* __restrict__ u_ids, uint8_t* __restrict__ u_mask,
                                                                  int32_t* __restrict__ u_n_out) {
    __shared__ int32_t piv[THREADS + 1];
    __shared__ int s_len[kSharedMaxQ];
    __shared__ int s_off[THREADS];
    const int t = threadIdx.x;
    if (t < n_q) s_len[t] = __ldg(steps + t * kStepCount + kStepWidth);
    __syncthreads();
    const int n0 = s_len[0];
    const int step_sz = max(1, (n0 + THREADS - 1) / THREADS);
    if (t == 0) piv[0] = 0;
    else {
        const int idx = t * step_sz;
        piv[t] = (idx < n0) ? ids[idx] : 0x7fffffff;
    }
    if (t == 0) piv[THREADS] = 0x7fffffff;
    __syncthreads();

    const int32_t lo_val = piv[t], hi_val = piv[t + 1];
    int start_pos[kSharedMaxQ], end_pos[kSharedMaxQ];
    for (int qi = 0; qi < n_q; ++qi) {
        if (lo_val < hi_val) {
            const int32_t* iq = ids + (size_t) qi * cap;
            const int len = s_len[qi];
            start_pos[qi] = lower_bound_i32(iq, len, lo_val);
            end_pos[qi] = (hi_val == 0x7fffffff) ? len : lower_bound_i32(iq, len, hi_val);
        } else {
            start_pos[qi] = 0;
            end_pos[qi] = 0;
        }
    }

    auto merge_pass = [&](bool write, int base_out) -> int {
        int pos[kSharedMaxQ];
        for (int qi = 0; qi < n_q; ++qi) pos[qi] = start_pos[qi];
        int cnt = 0;
        for (;;) {
            int32_t mn = 0x7fffffff;
            for (int qi = 0; qi < n_q; ++qi) {
                if (pos[qi] < end_pos[qi]) {
                    const int32_t v = ids[(size_t) qi * cap + pos[qi]];
                    if (v < mn) mn = v;
                }
            }
            if (mn == 0x7fffffff) break;
            uint8_t m = 0;
            for (int qi = 0; qi < n_q; ++qi) {
                if (pos[qi] < end_pos[qi] && ids[(size_t) qi * cap + pos[qi]] == mn) {
                    m |= (uint8_t) (1u << qi);
                    ++pos[qi];
                }
            }
            if (write) {
                u_ids[base_out + cnt] = mn;
                u_mask[base_out + cnt] = m;
            }
            ++cnt;
        }
        return cnt;
    };

    const int my_cnt = merge_pass(false, 0);
    s_off[t] = my_cnt;
    __syncthreads();
    // 8-warp parallel exclusive prefix sum over THREADS=256 entries.
    {
        const int lane = t & 31, warp = t >> 5;
        int v = my_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, v, off);
            if (lane >= off) v += x;
        }
        __shared__ int s_warp[WARPS];
        if (lane == 31) s_warp[warp] = v;
        __syncthreads();
        if (warp == 0) {
            int wv = (lane < WARPS) ? s_warp[lane] : 0;
#pragma unroll
            for (int off = 1; off < WARPS; off <<= 1) {
                const int x = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) wv += x;
            }
            if (lane < WARPS) s_warp[lane] = wv;
        }
        __syncthreads();
        const int w_base = (warp > 0) ? s_warp[warp - 1] : 0;
        if (t == THREADS - 1) *u_n_out = w_base + v;
        s_off[t] = w_base + v - my_cnt;
    }
    __syncthreads();
    (void) merge_pass(true, s_off[t]);
}

template <int KV_MODE, int K>
__global__ void __launch_bounds__(THREADS) attn_chunk_shared_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                     const int32_t* __restrict__ u_ids,
                                                                     const uint8_t* __restrict__ u_mask,
                                                                     const int32_t* __restrict__ u_n_dev,
                                                                     int n_kv_heads, int page_size, float scale,
                                                                     float* __restrict__ part_acc,
                                                                     float* __restrict__ part_m,
                                                                     float* __restrict__ part_l, int n_chunks_grid,
                                                                     long long scratch_stride) {
    __shared__ __align__(16) float spt[K][CHUNK][G];
    __shared__ long long srow[CHUNK];
    __shared__ uint8_t smask[CHUNK];
    const int u_n = *u_n_dev;
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, u_n - c0);
    if (n_here <= 0) return;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int slot = kvh * n_chunks_grid + chunk;
    if (t < CHUNK) {
        long long r = -1;
        uint8_t m = 0;
        if (t < n_here) {
            const int cell = u_ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            m = u_mask[c0 + t];
        }
        srow[t] = r;
        smask[t] = m;
    }
    __syncthreads();

#if defined(STRATA_ATTN_PRE75_BUILT)
#if defined(__HIPCC__)
    constexpr bool kUseDpp = true;
#else
    constexpr bool kUseDpp = false;
#endif
    const int hd = head_of_lane(lane);
#endif

    // Score phase: load K once per cell (4 cells batched per warp step), dot against all K query rows.
    constexpr int kScoreNC = 4;
    for (int i = 0; i < CHUNK / WARPS; i += kScoreNC) {
        int cc[kScoreNC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < kScoreNC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[kScoreNC][8];
            uint8_t m[kScoreNC];
#pragma unroll
            for (int j = 0; j < kScoreNC; ++j) {
                load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
                m[j] = smask[cc[j]];
            }
            for (int qi = 0; qi < K; ++qi) {
                const uint8_t qbit = (uint8_t) (1u << qi);
                bool any_q = false;
#pragma unroll
                for (int j = 0; j < kScoreNC; ++j) any_q = any_q || ((m[j] & qbit) != 0);
                if (!any_q) {
                    if (lane < G) {
#pragma unroll
                        for (int j = 0; j < kScoreNC; ++j) spt[qi][cc[j]][lane] = -FLT_MAX;
                    }
                    continue;
                }
                const float* q_qi = q + (size_t) qi * (size_t) (n_kv_heads * G) * HD + (size_t) (kvh * G) * HD;
                float pp[kScoreNC][16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = __ldg(reinterpret_cast<const float4*>(&q_qi[h * HD + lane * 8]));
                    const float4 qb = __ldg(reinterpret_cast<const float4*>(&q_qi[h * HD + lane * 8 + 4]));
#pragma unroll
                    for (int j = 0; j < kScoreNC; ++j) {
                        pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                   kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                    }
                }
#pragma unroll
                for (int j = 0; j < kScoreNC; ++j) {
                    if (!(m[j] & qbit)) {
                        if (lane < G) spt[qi][cc[j]][lane] = -FLT_MAX;
                    } else {
#if defined(STRATA_ATTN_PRE75_BUILT)
#pragma unroll
                        for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                        const float sj = reduce12<kUseDpp>(pp[j], lane);
                        if ((lane & 1) == 0 && hd < G) spt[qi][cc[j]][hd] = sj * scale;
#else
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float sj = warp_sum(pp[j][h]);
                            if (lane == 0) spt[qi][cc[j]][h] = sj * scale;
                        }
#endif
                    }
                }
            }
        } else {
            for (int j = 0; j < kScoreNC; ++j) {
                const int c = cc[j];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) {
#pragma unroll
                        for (int qi = 0; qi < K; ++qi) spt[qi][c][lane] = -FLT_MAX;
                    }
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                const uint8_t m = smask[c];
                for (int qi = 0; qi < K; ++qi) {
                    if (!(m & (1u << qi))) {
                        if (lane < G) spt[qi][c][lane] = -FLT_MAX;
                    } else {
                        const float* q_qi = q + (size_t) qi * (size_t) (n_kv_heads * G) * HD + (size_t) (kvh * G) * HD;
#if defined(STRATA_ATTN_PRE75_BUILT)
                        float part[16];
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float4 qa = __ldg(reinterpret_cast<const float4*>(&q_qi[h * HD + lane * 8]));
                            const float4 qb = __ldg(reinterpret_cast<const float4*>(&q_qi[h * HD + lane * 8 + 4]));
                            part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                        }
#pragma unroll
                        for (int h = G; h < 16; ++h) part[h] = 0.0f;
                        const float sj = reduce12<kUseDpp>(part, lane);
                        if ((lane & 1) == 0 && hd < G) spt[qi][c][hd] = sj * scale;
#else
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float4 qa = __ldg(reinterpret_cast<const float4*>(&q_qi[h * HD + lane * 8]));
                            const float4 qb = __ldg(reinterpret_cast<const float4*>(&q_qi[h * HD + lane * 8 + 4]));
                            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                            s = warp_sum(s);
                            if (lane == 0) spt[qi][c][h] = s * scale;
                        }
#endif
                    }
                }
            }
        }
    }
    __syncthreads();

    // Softmax phase per (query, head).
    for (int qh = warp; qh < K * G; qh += WARPS) {
        const int qi = qh / G, h = qh % G;
        const uint8_t bit = (uint8_t) (1u << qi);
        const bool va = (lane < n_here && srow[lane] >= 0 && (smask[lane] & bit) != 0);
        const bool vb = (lane + 32 < n_here && srow[lane + 32] >= 0 && (smask[lane + 32] & bit) != 0);
        const float a = va ? spt[qi][lane][h] : -FLT_MAX;
        const float b = vb ? spt[qi][lane + 32][h] : -FLT_MAX;
#if defined(STRATA_ATTN_PRE75_BUILT)
        const float m = warp_max_x<kUseDpp>(fmaxf(a, b));
        const float ea = va ? __expf(a - m) : 0.0f;
        const float eb = vb ? __expf(b - m) : 0.0f;
        spt[qi][lane][h] = ea;
        spt[qi][lane + 32][h] = eb;
        const float l = warp_sum_x<kUseDpp>(ea + eb);
#else
        const float m = warp_max(fmaxf(a, b));
        const float ea = va ? __expf(a - m) : 0.0f;
        const float eb = vb ? __expf(b - m) : 0.0f;
        spt[qi][lane][h] = ea;
        spt[qi][lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
#endif
        if (lane == 0) {
            part_m[(size_t) qi * scratch_stride + (size_t) slot * G + h] = m;
            part_l[(size_t) qi * scratch_stride + (size_t) slot * G + h] = l;
        }
    }
    __syncthreads();

    // Value phase: load V once per cell (4 cells batched across threads 0..255), broadcast float4 weights across K queries.
    float acc[K][G];
#pragma unroll
    for (int qi = 0; qi < K; ++qi)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[qi][h] = 0.0f;
    auto load_v_cell = [&](long long r) -> float {
#if defined(STRATA_ATTN_PRE75_BUILT)
        return load_v1<KV_MODE>(p, r, t);
#else
        if constexpr (KV_MODE == 0) return __half2float(__ushort_as_half(p.v_pool[r * HD + t]));
        else if constexpr (KV_MODE == 1) {
            const float sc = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
            return (float) p.v_q[r * HD + t] * sc;
        } else {
            constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
            const int b = t / QK4_0, rem = t % QK4_0;
            const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * bytes_per_head) + b;
            const float dd = __half2float(__ushort_as_half(blk->d));
            const uint8_t byte = blk->qs[rem < 16 ? rem : (rem - 16)];
            const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
            return (float) nibble * dd;
        }
#endif
    };
    const auto fold = [&](int c, uint8_t m, float v) {
#pragma unroll
        for (int qi = 0; qi < K; ++qi) {
            if (m & (1u << qi)) {
                const float4* w4 = reinterpret_cast<const float4*>(spt[qi][c]);
                const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
                acc[qi][0] = fmaf(w0.x, v, acc[qi][0]);   acc[qi][1] = fmaf(w0.y, v, acc[qi][1]);
                acc[qi][2] = fmaf(w0.z, v, acc[qi][2]);   acc[qi][3] = fmaf(w0.w, v, acc[qi][3]);
                acc[qi][4] = fmaf(w1.x, v, acc[qi][4]);   acc[qi][5] = fmaf(w1.y, v, acc[qi][5]);
                acc[qi][6] = fmaf(w1.z, v, acc[qi][6]);   acc[qi][7] = fmaf(w1.w, v, acc[qi][7]);
                acc[qi][8] = fmaf(w2.x, v, acc[qi][8]);   acc[qi][9] = fmaf(w2.y, v, acc[qi][9]);
                acc[qi][10] = fmaf(w2.z, v, acc[qi][10]); acc[qi][11] = fmaf(w2.w, v, acc[qi][11]);
            }
        }
    };
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v_cell(r0), v1 = load_v_cell(r1), v2 = load_v_cell(r2), v3 = load_v_cell(r3);
        const uint8_t m0 = smask[c], m1 = smask[c + 1], m2 = smask[c + 2], m3 = smask[c + 3];
        fold(c, m0, v0);
        fold(c + 1, m1, v1);
        fold(c + 2, m2, v2);
        fold(c + 3, m3, v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        fold(c, smask[c], load_v_cell(srow[c]));
    }
#pragma unroll
    for (int qi = 0; qi < K; ++qi) {
#pragma unroll
        for (int h = 0; h < G; ++h)
            part_acc[(size_t) qi * scratch_stride + ((size_t) slot * G + h) * HD + t] = acc[qi][h];
    }
}

__global__ void __launch_bounds__(HD) attn_merge_shared_kernel(const float* __restrict__ part_acc,
                                                               const float* __restrict__ part_m,
                                                               const float* __restrict__ part_l,
                                                               const int32_t* __restrict__ u_n_dev, int n_chunks_grid,
                                                               float* __restrict__ attn, long long scratch_stride) {
    const int n_chunks = (*u_n_dev + CHUNK - 1) / CHUNK;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x;
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks_grid + c) * G + hl]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks_grid + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}

#if defined(STRATA_HIP_GFX906)
// The compat backend can target other architectures. Check the calling thread's current device,
// caching only its last ordinal so a layer split or another thread cannot reuse the wrong answer.
bool query_swizzle_gfx906_device() {
    static thread_local int cached_device = -1;
    static thread_local bool cached_supported = false;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0) {
        cached_device = -1;
        cached_supported = false;
        (void) hipGetLastError();
        return false;
    }
    if (device != cached_device) {
        cached_device = -1;
        cached_supported = false;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        cached_supported = gfx_arch_is(prop.gcnArchName, "gfx906") && prop.warpSize == 64;
        cached_device = device;
    }
    return cached_supported;
}
#endif

#if defined(STRATA_ATTN_PRE75_BUILT)
// CUDA: the current device is below sm_75; HIP: wave32 DPP kernel (1 = gfx103x NC=8, 2 = gfx11xx NC=4).
// STRATA_ATTN_PRE75=0 turns PR #540's kernel off (A/B); on HIP =1 forces the wave32 DPP kernel on any card.
int pre75_attn_mode() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_ATTN_PRE75");
        return e == nullptr ? -1 : e[0] == '0' ? 0 : e[0] == '1' ? 1 : -1;
    }();
    static int cc[64] = {};
    int dev = 0;
    if (env == 0) return 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
#if defined(__HIPCC__)
    if (cc[dev] == 0) {   // 3: gfx11xx wave32 (NC=4), 2: gfx103x (NC=8), 1: other card
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return 0; }
        if (std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 && prop.warpSize == 32) cc[dev] = 2;
        else if (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 && prop.warpSize == 32) cc[dev] = 3;
        else cc[dev] = 1;
    }
    if (cc[dev] == 3) return 2;
    if (cc[dev] == 2) return 1;
    return env == 1 ? 1 : 0;
#else
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        cc[dev] = 10 * major + minor;
    }
    return cc[dev] < 75 ? 1 : 0;
#endif
}
#if defined(__HIPCC__)
#define STRATA_ATTN_CHUNK(M) \
    (pre75_attn_mode() == 2 ? attn_chunk_kernel_pre75<M, 4, true> \
                            : (pre75_attn_mode() == 1 ? attn_chunk_kernel_pre75<M, 8, true> : attn_chunk_kernel<M>))
#define STRATA_ATTN_CHUNK_SLOTS(M) \
    (pre75_attn_mode() == 2 ? attn_chunk_kernel_pre75_slots<M, 4, true> \
                            : (pre75_attn_mode() == 1 ? attn_chunk_kernel_pre75_slots<M, 8, true> \
                                                      : attn_chunk_kernel_slots<M>))
#else
#define STRATA_ATTN_CHUNK(M) (pre75_attn_mode() ? attn_chunk_kernel_pre75<M> : attn_chunk_kernel<M>)
#define STRATA_ATTN_CHUNK_SLOTS(M) (pre75_attn_mode() ? attn_chunk_kernel_pre75_slots<M> : attn_chunk_kernel_slots<M>)
#endif
#else
#define STRATA_ATTN_CHUNK(M) attn_chunk_kernel<M>
#define STRATA_ATTN_CHUNK_SLOTS(M) attn_chunk_kernel_slots<M>
#endif

}  // namespace

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
    // S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
    static const bool lane_cell = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    const bool use_query_swizzle = query_swizzle && !lane_cell && kv_mode == 1 && query_swizzle_gfx906_device();
    static const bool query_swizzle_trace = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE") != nullptr;
    static thread_local bool query_swizzle_said = false;
    if (query_swizzle_trace && !query_swizzle_said) {
        query_swizzle_said = true;
        std::fprintf(stderr, "talus attn-query-swizzle: active=%d nq=%lld cap=%lld kv_mode=%d lane_cell=%d\n",
                     use_query_swizzle, (long long) n_q, (long long) cap, kv_mode, lane_cell);
    }
#endif
#define STRATA_ATTN_LC(M) attn_chunk_kernel<M, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
        if (kv_mode == 3) STRATA_ATTN_LC(3);
        else if (kv_mode == 2) STRATA_ATTN_LC(2);
        else if (kv_mode == 1) STRATA_ATTN_LC(1);
        else STRATA_ATTN_LC(0);
    } else
#undef STRATA_ATTN_LC
#if defined(STRATA_HIP_GFX906)
    // Opt-in INT8 batched attention: prefill, verification and MTP (including n_q=1).
    // Other pool formats and lane-cell scoring keep their paths; qsa_decode_attn_step is unchanged.
    // A k8v4 model's MTP drafter uses INT8 pools and can therefore take this path.
    if (use_query_swizzle) {
        // use_query_swizzle already requires INT8, warp scoring, and the calling
        // thread's current device to be exactly gfx906 with a 64-lane wavefront.
        static const bool reduce12 = [] {
            const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (reduce12) {
            attn_chunk_kernel<1, false, true, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps,
                (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            static const bool trace = [] {
                const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12_TRACE");
                return v && v[0] == '1' && v[1] == '\0';
            }();
            static thread_local bool said = false;
            if (trace && !said) {
                said = true;
                std::fprintf(stderr, "talus attn-reduce12: selected=1 query_swizzle=1 kv_mode=1 nq=%lld cap=%lld\n",
                             (long long) n_q, (long long) cap);
            }
        } else {
            attn_chunk_kernel<1, false, true><<<grid, THREADS, 0, st>>>(q, pools, ids, steps,
                (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else
#endif
    if (kv_mode == 3)
        STRATA_ATTN_CHUNK(3)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 2)
        STRATA_ATTN_CHUNK(2)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 1)
        STRATA_ATTN_CHUNK(1)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
        STRATA_ATTN_CHUNK(0)<<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    attn_merge_kernel<<<dim3((unsigned) s.n_head, (unsigned) n_q), HD, 0, st>>>(part_acc, part_m, part_l, n_chunks,
                                                                                  attn, stride);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// The pool format one pool set is in, as the launch selection needs it: 0 fp16, 1 int8, 2 q4_0, 3 int8+q4_0 V.
static int qsa_attn_kv_mode(const QsaAttnPools& pools) {
    return pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                                       : (pools.k_q != nullptr ? 1 : 0));
}

void qsa_decode_attn_batch_slots(const float* q, const QsaAttnBatchSlots& slots, const int32_t* ids,
                                 const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
                                 float* attn, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    // The multi-slot kernel exists for the batch window's width and for pool formats all rows agree on; the
    // env-gated single-pool paths (lane-cell scoring, the gfx906 query swizzle) have no slots form either.  All
    // fall back to the per-row launches, which are what the old callers did: bit-identical, just not batched.
    const int kv_mode = qsa_attn_kv_mode(slots.p[0]);
    bool one_kernel = n_rows <= QsaAttnBatchSlots::kMax;
    for (int64_t r = 0; r < n_rows && one_kernel; ++r)
        one_kernel = slots.p[r].page_table != nullptr && qsa_attn_kv_mode(slots.p[r]) == kv_mode;
    static const bool lane_cell = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    const bool use_query_swizzle = query_swizzle && !lane_cell && kv_mode == 1 && query_swizzle_gfx906_device();
#else
    const bool use_query_swizzle = false;
#endif
    if (!one_kernel || lane_cell || use_query_swizzle) {
        for (int64_t r = 0; r < n_rows; ++r)
            qsa_decode_attn_batch(q + (size_t) r * (size_t) s.n_head * HD, slots.p[r], ids + (size_t) r * (size_t) cap,
                                  steps + (size_t) r * kStepCount, cap, s, scratch,
                                  attn + (size_t) r * (size_t) s.n_head * HD, 1, stream);
        return;
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_rows);
    cudaStream_t st = (cudaStream_t) stream;
#define STRATA_ATTN_LCS(M) \
    STRATA_ATTN_CHUNK_SLOTS(M)<<<grid, THREADS, 0, st>>>(slots, q, ids, steps, (int) s.n_head_kv, (int) s.page_size, \
                                                         scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (kv_mode == 3) STRATA_ATTN_LCS(3);
    else if (kv_mode == 2) STRATA_ATTN_LCS(2);
    else if (kv_mode == 1) STRATA_ATTN_LCS(1);
    else STRATA_ATTN_LCS(0);
#undef STRATA_ATTN_LCS
    attn_merge_kernel<<<dim3((unsigned) s.n_head, (unsigned) n_rows), HD, 0, st>>>(part_acc, part_m, part_l, n_chunks,
                                                                                      attn, stride);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_slots: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

constexpr int kSharedLaunchMaxQ = 4;

uint64_t qsa_decode_attn_shared_scratch_floats(int64_t max_q, int64_t cap, const QsaShapes& s) {
    const int64_t mq = max_q < 1 ? 1 : (max_q > kSharedLaunchMaxQ ? kSharedLaunchMaxQ : max_q);
    const uint64_t max_u = (uint64_t) mq * (uint64_t) cap;
    const uint64_t hdr = 64 + ((max_u + 63) & ~63ull) + ((((max_u + 3) / 4) + 63) & ~63ull);
    const uint64_t max_chunks = (max_u + CHUNK - 1) / CHUNK;
    const uint64_t per_q = max_chunks * (uint64_t) s.n_head * (HD + 2) + 64;
    return hdr + (uint64_t) mq * per_q;
}

void qsa_decode_attn_shared(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                            int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (n_q == 1) {
        qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, 1, stream);
        return;
    }
    if (n_q > kSharedLaunchMaxQ) {
        for (int64_t off = 0; off < n_q; off += kSharedLaunchMaxQ) {
            const int64_t cur = std::min<int64_t>(kSharedLaunchMaxQ, n_q - off);
            qsa_decode_attn_shared(q + (size_t) off * (size_t) s.n_head * HD, pools, ids + (size_t) off * cap,
                                   steps + (size_t) off * kStepCount, cap, s, scratch,
                                   attn + (size_t) off * (size_t) s.n_head * HD, cur, stream);
        }
        return;
    }
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn_shared: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    const uint64_t max_u = (uint64_t) n_q * (uint64_t) cap;
    const uint64_t u_ids_off = 64;
    const uint64_t u_mask_off = u_ids_off + ((max_u + 63) & ~63ull);
    const uint64_t hdr = u_mask_off + ((((max_u + 3) / 4) + 63) & ~63ull);
    int32_t* u_n_dev = reinterpret_cast<int32_t*>(scratch);
    int32_t* u_ids = reinterpret_cast<int32_t*>(scratch + u_ids_off);
    uint8_t* u_mask = reinterpret_cast<uint8_t*>(scratch + u_mask_off);

    const int n_chunks = (int) ((max_u + CHUNK - 1) / CHUNK);
    const long long stride = (long long) n_chunks * s.n_head * (HD + 2) + 64;
    float* part_acc = scratch + hdr;
    float* part_m = part_acc + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    cudaStream_t st = (cudaStream_t) stream;

    qsa_union_ids_kernel<<<1, THREADS, 0, st>>>(ids, steps, (int) cap, (int) n_q, u_ids, u_mask, u_n_dev);

    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
    auto launch_chunks = [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        if (kv_mode == 3)
            attn_chunk_shared_kernel<3, K><<<grid, THREADS, 0, st>>>(
                q, pools, u_ids, u_mask, u_n_dev, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, stride);
        else if (kv_mode == 2)
            attn_chunk_shared_kernel<2, K><<<grid, THREADS, 0, st>>>(
                q, pools, u_ids, u_mask, u_n_dev, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, stride);
        else if (kv_mode == 1)
            attn_chunk_shared_kernel<1, K><<<grid, THREADS, 0, st>>>(
                q, pools, u_ids, u_mask, u_n_dev, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, stride);
        else
            attn_chunk_shared_kernel<0, K><<<grid, THREADS, 0, st>>>(
                q, pools, u_ids, u_mask, u_n_dev, (int) s.n_head_kv, (int) s.page_size, scale,
                part_acc, part_m, part_l, n_chunks, stride);
    };
    if (n_q == 2) launch_chunks(std::integral_constant<int, 2>{});
    else if (n_q == 3) launch_chunks(std::integral_constant<int, 3>{});
    else launch_chunks(std::integral_constant<int, 4>{});

    attn_merge_shared_kernel<<<dim3((unsigned) s.n_head, (unsigned) n_q), HD, 0, st>>>(
        part_acc, part_m, part_l, u_n_dev, n_chunks, attn, stride);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_shared: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !step ||
        !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                        : (pools.k_q != nullptr ? 1 : 0));
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
    if (kv_mode == 3)
        STRATA_ATTN_CHUNK(3)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 2)
        STRATA_ATTN_CHUNK(2)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 1)
        STRATA_ATTN_CHUNK(1)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
        STRATA_ATTN_CHUNK(0)<<<grid, THREADS, 0, st>>>(q, pools, ids, step, (int) s.n_head_kv, (int) s.page_size,
                                                        scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    attn_merge_kernel<<<(unsigned) s.n_head, HD, 0, st>>>(part_acc, part_m, part_l, n_chunks, attn);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels
