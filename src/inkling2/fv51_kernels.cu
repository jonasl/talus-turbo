// src/inkling2/fv51_kernels.cu - Neutrino-2 (FV51MAC1) optimized Wave32 HIP kernels
//
// Wave32 HIP kernels for Fermion Research's Neutrino-2 (`FV51MAC1` / `fermion_v51_mac_v1`)
// compressed weights on the Inkling-2-Mini (`inkling2_loop`) architecture:
//   - Packed FP16 (__half2 / v_pk_fma_f16) NF4 (256-entry byte-pair LUT), NF5, NF3, & Trellis
//   - Branchless XOR sign-flip Trellis decode (r=4..8) with wave-uniform x_rot broadcast
//   - Fused R51-2304 + EoRA-B + BF16 Sink, fused Q/OG/REL/K/V NF4, fused K/V NF5, fused R51 + FP16 router
//   - 8-token expert-grouped Trellis MoE (gu_grouped & dn_grouped with fused weighted atomicAdd combine)
//   - 4-tier Embedding + inverse R51-2304, 4-tier LM head + tail-mask for DSpark screening
//
// Format specification & kernel math adapted from incoai/splash (`runtime/metal/kernels/shared/fv51.metal`,
// Apache-2.0). All entry points are HIP-graph capturable (device pointers + stream only).
// SPDX-License-Identifier: MIT

#include "talus_inkling2_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define FV51_HAS_GFX11_WMMA 1
#else
#define FV51_HAS_GFX11_WMMA 0
#endif

using fv51_f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using fv51_f32x8  = float    __attribute__((ext_vector_type(8)));

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

struct alignas(8) half4_t {
    __half2 lo;
    __half2 hi;
};

__device__ __constant__ uint32_t kNf4PairU32[256] = {
    0xC177C177u, 0xC177C023u, 0xC177BE79u, 0xC177BD06u, 0xC177BB8Au, 0xC177B941u, 0xC177B635u, 0xC177B01Cu,
    0xC177301Cu, 0xC1773635u, 0xC1773941u, 0xC1773B8Au, 0xC1773D06u, 0xC1773E79u, 0xC1774023u, 0xC1774177u,
    0xC023C177u, 0xC023C023u, 0xC023BE79u, 0xC023BD06u, 0xC023BB8Au, 0xC023B941u, 0xC023B635u, 0xC023B01Cu,
    0xC023301Cu, 0xC0233635u, 0xC0233941u, 0xC0233B8Au, 0xC0233D06u, 0xC0233E79u, 0xC0234023u, 0xC0234177u,
    0xBE79C177u, 0xBE79C023u, 0xBE79BE79u, 0xBE79BD06u, 0xBE79BB8Au, 0xBE79B941u, 0xBE79B635u, 0xBE79B01Cu,
    0xBE79301Cu, 0xBE793635u, 0xBE793941u, 0xBE793B8Au, 0xBE793D06u, 0xBE793E79u, 0xBE794023u, 0xBE794177u,
    0xBD06C177u, 0xBD06C023u, 0xBD06BE79u, 0xBD06BD06u, 0xBD06BB8Au, 0xBD06B941u, 0xBD06B635u, 0xBD06B01Cu,
    0xBD06301Cu, 0xBD063635u, 0xBD063941u, 0xBD063B8Au, 0xBD063D06u, 0xBD063E79u, 0xBD064023u, 0xBD064177u,
    0xBB8AC177u, 0xBB8AC023u, 0xBB8ABE79u, 0xBB8ABD06u, 0xBB8ABB8Au, 0xBB8AB941u, 0xBB8AB635u, 0xBB8AB01Cu,
    0xBB8A301Cu, 0xBB8A3635u, 0xBB8A3941u, 0xBB8A3B8Au, 0xBB8A3D06u, 0xBB8A3E79u, 0xBB8A4023u, 0xBB8A4177u,
    0xB941C177u, 0xB941C023u, 0xB941BE79u, 0xB941BD06u, 0xB941BB8Au, 0xB941B941u, 0xB941B635u, 0xB941B01Cu,
    0xB941301Cu, 0xB9413635u, 0xB9413941u, 0xB9413B8Au, 0xB9413D06u, 0xB9413E79u, 0xB9414023u, 0xB9414177u,
    0xB635C177u, 0xB635C023u, 0xB635BE79u, 0xB635BD06u, 0xB635BB8Au, 0xB635B941u, 0xB635B635u, 0xB635B01Cu,
    0xB635301Cu, 0xB6353635u, 0xB6353941u, 0xB6353B8Au, 0xB6353D06u, 0xB6353E79u, 0xB6354023u, 0xB6354177u,
    0xB01CC177u, 0xB01CC023u, 0xB01CBE79u, 0xB01CBD06u, 0xB01CBB8Au, 0xB01CB941u, 0xB01CB635u, 0xB01CB01Cu,
    0xB01C301Cu, 0xB01C3635u, 0xB01C3941u, 0xB01C3B8Au, 0xB01C3D06u, 0xB01C3E79u, 0xB01C4023u, 0xB01C4177u,
    0x301CC177u, 0x301CC023u, 0x301CBE79u, 0x301CBD06u, 0x301CBB8Au, 0x301CB941u, 0x301CB635u, 0x301CB01Cu,
    0x301C301Cu, 0x301C3635u, 0x301C3941u, 0x301C3B8Au, 0x301C3D06u, 0x301C3E79u, 0x301C4023u, 0x301C4177u,
    0x3635C177u, 0x3635C023u, 0x3635BE79u, 0x3635BD06u, 0x3635BB8Au, 0x3635B941u, 0x3635B635u, 0x3635B01Cu,
    0x3635301Cu, 0x36353635u, 0x36353941u, 0x36353B8Au, 0x36353D06u, 0x36353E79u, 0x36354023u, 0x36354177u,
    0x3941C177u, 0x3941C023u, 0x3941BE79u, 0x3941BD06u, 0x3941BB8Au, 0x3941B941u, 0x3941B635u, 0x3941B01Cu,
    0x3941301Cu, 0x39413635u, 0x39413941u, 0x39413B8Au, 0x39413D06u, 0x39413E79u, 0x39414023u, 0x39414177u,
    0x3B8AC177u, 0x3B8AC023u, 0x3B8ABE79u, 0x3B8ABD06u, 0x3B8ABB8Au, 0x3B8AB941u, 0x3B8AB635u, 0x3B8AB01Cu,
    0x3B8A301Cu, 0x3B8A3635u, 0x3B8A3941u, 0x3B8A3B8Au, 0x3B8A3D06u, 0x3B8A3E79u, 0x3B8A4023u, 0x3B8A4177u,
    0x3D06C177u, 0x3D06C023u, 0x3D06BE79u, 0x3D06BD06u, 0x3D06BB8Au, 0x3D06B941u, 0x3D06B635u, 0x3D06B01Cu,
    0x3D06301Cu, 0x3D063635u, 0x3D063941u, 0x3D063B8Au, 0x3D063D06u, 0x3D063E79u, 0x3D064023u, 0x3D064177u,
    0x3E79C177u, 0x3E79C023u, 0x3E79BE79u, 0x3E79BD06u, 0x3E79BB8Au, 0x3E79B941u, 0x3E79B635u, 0x3E79B01Cu,
    0x3E79301Cu, 0x3E793635u, 0x3E793941u, 0x3E793B8Au, 0x3E793D06u, 0x3E793E79u, 0x3E794023u, 0x3E794177u,
    0x4023C177u, 0x4023C023u, 0x4023BE79u, 0x4023BD06u, 0x4023BB8Au, 0x4023B941u, 0x4023B635u, 0x4023B01Cu,
    0x4023301Cu, 0x40233635u, 0x40233941u, 0x40233B8Au, 0x40233D06u, 0x40233E79u, 0x40234023u, 0x40234177u,
    0x4177C177u, 0x4177C023u, 0x4177BE79u, 0x4177BD06u, 0x4177BB8Au, 0x4177B941u, 0x4177B635u, 0x4177B01Cu,
    0x4177301Cu, 0x41773635u, 0x41773941u, 0x41773B8Au, 0x41773D06u, 0x41773E79u, 0x41774023u, 0x41774177u,
};

__device__ __constant__ uint16_t kNf3U16[8] = {
    0xC04Eu, 0xBD60u, 0xBA0Cu, 0xB3D8u, 0x33D8u, 0x3A0Cu, 0x3D60u, 0x404Eu,
};

__device__ __constant__ uint16_t kNf5U16[32] = {
    0xC286u, 0xC162u, 0xC0A3u, 0xC00Fu, 0xBF27u, 0xBE4Fu, 0xBD8Du, 0xBCDAu,
    0xBC33u, 0xBB2Au, 0xB9FCu, 0xB8D8u, 0xB77Au, 0xB54Fu, 0xB259u, 0xAC39u,
    0x2C39u, 0x3259u, 0x354Fu, 0x377Au, 0x38D8u, 0x39FCu, 0x3B2Au, 0x3C33u,
    0x3CDAu, 0x3D8Du, 0x3E4Fu, 0x3F27u, 0x400Fu, 0x40A3u, 0x4162u, 0x4286u,
};

__device__ __constant__ float kEmbedNf4F[16] = {
    -2.7325895f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325895f,
};

__device__ __constant__ float kEmbedNf3F[8] = {
    -2.1519456f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519456f,
};

constexpr float kTrellisScale = 8.0f / 9.0f;
constexpr float kEmbedTailScale = 1.0f / 36.0f;
constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kInvSqrt8 = 0.35355339059327373f;

using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    __half2 h;
    std::memcpy(&h, &u, sizeof(h));
    return h;
}

__device__ __forceinline__ __half2 pack_u16_h2(uint16_t lo, uint16_t hi) {
    return u32_to_h2(static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16));
}

// Hardware RDNA3.5 v_dot2_f32_f16: 2 FP16 MACs per instruction with full FP32 accumulation!
__device__ __forceinline__ float dot2_f32_f16(__half2 a, __half2 b, float acc) {
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1151__)
    f16x2_t va, vb;
    std::memcpy(&va, &a, sizeof(va));
    std::memcpy(&vb, &b, sizeof(vb));
    return __builtin_amdgcn_fdot2(va, vb, acc, false);
#else
    const float2 fa = __half22float2(a);
    const float2 fb = __half22float2(b);
    return fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
#endif
}

__device__ __forceinline__ float dot4_f32_h4(half4_t a, half4_t b, float acc) {
    acc = dot2_f32_f16(a.lo, b.lo, acc);
    return dot2_f32_f16(a.hi, b.hi, acc);
}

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

__device__ __forceinline__ float fwht32_lane(float v, uint32_t lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float other = __shfl_xor(v, s, 32);
        v = ((lane & static_cast<uint32_t>(s)) == 0u) ? (v + other) : (other - v);
    }
    return v;
}

__device__ __forceinline__ float fwht128_block(float v, uint32_t wave, uint32_t lane,
                                               float buf[4][32]) {
    v = fwht32_lane(v, lane);
    buf[wave][lane] = v;
    __syncthreads();
    const float v0 = buf[0][lane], v1 = buf[1][lane], v2 = buf[2][lane], v3 = buf[3][lane];
    const float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    const float r = (wave == 0u) ? (a0 + a2) :
                    (wave == 1u) ? (a1 + a3) :
                    (wave == 2u) ? (a0 - a2) : (a1 - a3);
    return r * kInvSqrt128;
}

__device__ __forceinline__ float fwht256_block(float v, uint32_t wave, uint32_t lane,
                                               float buf[8][32]) {
    v = fwht32_lane(v, lane);
    buf[wave][lane] = v;
    __syncthreads();
    const float x0 = buf[0][lane], x1 = buf[1][lane], x2 = buf[2][lane], x3 = buf[3][lane];
    const float x4 = buf[4][lane], x5 = buf[5][lane], x6 = buf[6][lane], x7 = buf[7][lane];
    const float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
    const float a4 = x4 + x5, a5 = x4 - x5, a6 = x6 + x7, a7 = x6 - x7;
    const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    float r;
    switch (wave) {
        case 0u: r = b0 + b4; break;
        case 1u: r = b1 + b5; break;
        case 2u: r = b2 + b6; break;
        case 3u: r = b3 + b7; break;
        case 4u: r = b0 - b4; break;
        case 5u: r = b1 - b5; break;
        case 6u: r = b2 - b6; break;
        default: r = b3 - b7; break;
    }
    return r * 0.0625f;
}

__device__ __forceinline__ uint32_t fshl32(uint32_t hi, uint32_t lo, uint32_t shift) {
    return (hi << shift) | (lo >> (32u - shift));
}

__device__ __forceinline__ float dot_half4_f32(float4 w, half4_t x) {
    const float2 x01 = __half22float2(x.lo);
    const float2 x23 = __half22float2(x.hi);
    return fmaf(w.x, x01.x, fmaf(w.y, x01.y, fmaf(w.z, x23.x, w.w * x23.y)));
}

__device__ __forceinline__ float4 load_half4_as_f4(half4_t h) {
    const float2 a = __half22float2(h.lo);
    const float2 b = __half22float2(h.hi);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ const uint4* uniform_ptr_u4(const half4_t* p) {
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1151__)
    const uint64_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32));
    return reinterpret_cast<const uint4*>((static_cast<uint64_t>(hi) << 32) | lo);
#else
    return reinterpret_cast<const uint4*>(p);
#endif
}

// Branchless 8 KB LDS Trellis decode from cb128k[0..1024] using single-cycle u24 muls & v_alignbit_b32
// (bit-exact to cb128k[0..16384], zero EXEC-mask divergence, zero L1/L2 cache misses on gfx1151!).
__device__ __forceinline__ half4_t trellis_load_lds(uint16_t s, const uint64_t* __restrict__ sh_lut) {
    const uint32_t s32 = static_cast<uint32_t>(s);
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1151__)
    uint32_t h = __umul24(s32 ^ (s32 >> 8), 34997u) & 0xFFFFu;
    h = __umul24(h ^ (h >> 7), 56109u);
#else
    uint32_t h = ((s32 ^ (s32 >> 8)) * 34997u) & 0xFFFFu;
    h = ((h ^ (h >> 7)) * 56109u) & 0xFFFFu;
#endif
    const uint32_t idx = ((h >> 9) & 0x7Fu) ^ (h & 0x3FFu);
    const uint64_t raw = sh_lut[idx];
    const uint32_t w0 = static_cast<uint32_t>(raw);
    const uint32_t w1 = static_cast<uint32_t>(raw >> 32);
    const bool swap = (h & 0x8000u) != 0u;
    const uint32_t a = swap ? w1 : w0;
    const uint32_t b = swap ? w0 : w1;
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1151__)
    const uint32_t sh16 = (h >> 10) & 16u; // 0 if (rot&1)==0, 16 if (rot&1)==1
    uint32_t lo = __builtin_amdgcn_alignbit(b, a, sh16);
    uint32_t hi = __builtin_amdgcn_alignbit(a, b, sh16);
#else
    const bool rot1 = (h & 0x4000u) != 0u;
    uint32_t lo = rot1 ? ((a >> 16) | (b << 16)) : a;
    uint32_t hi = rot1 ? ((b >> 16) | (a << 16)) : b;
#endif
    lo ^= ((h & 0x0400u) << 5) | ((h & 0x0800u) << 20);
    hi ^= ((h & 0x1000u) << 3) | ((h & 0x2000u) << 18);
    half4_t w;
    std::memcpy(&w.lo, &lo, 4);
    std::memcpy(&w.hi, &hi, 4);
    return w;
}

template <int NTHREADS>
__device__ __forceinline__ void load_lut1024_lds(const half4_t* __restrict__ cb128k,
                                                 uint64_t* __restrict__ sh_lut,
                                                 uint32_t tid) {
    const uint64_t* src = reinterpret_cast<const uint64_t*>(cb128k);
#pragma unroll
    for (uint32_t i = tid; i < 1024u; i += static_cast<uint32_t>(NTHREADS)) {
        sh_lut[i] = src[i];
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t trellis_init_prev(const uint8_t* __restrict__ chunk,
                                                      uint32_t r, uint32_t lane) {
    if (r == 4u) return reinterpret_cast<const uint2*>(chunk)[256u + lane].y;
    if (r == 5u) return static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(chunk + 2816u)[lane]);
    if (r == 6u) return reinterpret_cast<const uint32_t*>(chunk + 3328u)[lane];
    if (r == 7u) return static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(chunk + 3968u)[lane]);
    return reinterpret_cast<const uint4*>(chunk)[256u + lane].w;
}

template <bool PREFETCH, typename Emit4>
__device__ __forceinline__ void trellis_walk_chunk_576(const uint8_t* __restrict__ chunk,
                                                       uint32_t r, uint32_t lane,
                                                       Emit4 emit4) {
    if (r == 4u) {
        const uint2* p = reinterpret_cast<const uint2*>(chunk);
        uint32_t prev = p[256u + lane].y;
        uint2 v_cur = PREFETCH ? p[lane] : make_uint2(0u, 0u);
#pragma nounroll
        for (uint32_t g = 0u; g < 9u; ++g) {
            if constexpr (!PREFETCH) v_cur = p[g * 32u + lane];
            const uint2 v_nxt = (PREFETCH && g < 8u) ? p[(g + 1u) * 32u + lane] : v_cur;
            const uint32_t a = v_cur.x, b = v_cur.y;
            emit4(static_cast<uint16_t>(fshl32(prev, a, 4u)),
                  static_cast<uint16_t>(fshl32(prev, a, 8u)),
                  static_cast<uint16_t>(fshl32(prev, a, 12u)),
                  static_cast<uint16_t>(a >> 16), g * 16u + 0u);
            emit4(static_cast<uint16_t>(a >> 12),
                  static_cast<uint16_t>(a >> 8),
                  static_cast<uint16_t>(a >> 4),
                  static_cast<uint16_t>(a), g * 16u + 4u);
            emit4(static_cast<uint16_t>(fshl32(a, b, 4u)),
                  static_cast<uint16_t>(fshl32(a, b, 8u)),
                  static_cast<uint16_t>(fshl32(a, b, 12u)),
                  static_cast<uint16_t>(b >> 16), g * 16u + 8u);
            emit4(static_cast<uint16_t>(b >> 12),
                  static_cast<uint16_t>(b >> 8),
                  static_cast<uint16_t>(b >> 4),
                  static_cast<uint16_t>(b), g * 16u + 12u);
            prev = b;
            if constexpr (PREFETCH) v_cur = v_nxt;
        }
    } else if (r == 5u) {
        uint32_t prev = static_cast<uint32_t>(
            reinterpret_cast<const uint16_t*>(chunk + 2816u)[lane]);
        uint2 v_cur = PREFETCH ? reinterpret_cast<const uint2*>(chunk)[lane] : make_uint2(0u, 0u);
        uint16_t w_cur = PREFETCH ? reinterpret_cast<const uint16_t*>(chunk + 256u)[lane] : 0u;
#pragma nounroll
        for (uint32_t g = 0u; g < 9u; ++g) {
            if constexpr (!PREFETCH) {
                const uint8_t* gp = chunk + g * 320u;
                v_cur = reinterpret_cast<const uint2*>(gp)[lane];
                w_cur = reinterpret_cast<const uint16_t*>(gp + 256u)[lane];
            }
            uint2 v_nxt = v_cur;
            uint16_t w_nxt = w_cur;
            if constexpr (PREFETCH) {
                if (g < 8u) {
                    const uint8_t* gp_n = chunk + (g + 1u) * 320u;
                    v_nxt = reinterpret_cast<const uint2*>(gp_n)[lane];
                    w_nxt = reinterpret_cast<const uint16_t*>(gp_n + 256u)[lane];
                }
            }
            const uint32_t a = v_cur.x, b = v_cur.y, c = static_cast<uint32_t>(w_cur);
            emit4(static_cast<uint16_t>(fshl32(prev, a, 5u)),
                  static_cast<uint16_t>(fshl32(prev, a, 10u)),
                  static_cast<uint16_t>(fshl32(prev, a, 15u)),
                  static_cast<uint16_t>(a >> 12), g * 16u + 0u);
            emit4(static_cast<uint16_t>(a >> 7),
                  static_cast<uint16_t>(a >> 2),
                  static_cast<uint16_t>(fshl32(a, b, 3u)),
                  static_cast<uint16_t>(fshl32(a, b, 8u)), g * 16u + 4u);
            emit4(static_cast<uint16_t>(fshl32(a, b, 13u)),
                  static_cast<uint16_t>(b >> 14),
                  static_cast<uint16_t>(b >> 9),
                  static_cast<uint16_t>(b >> 4), g * 16u + 8u);
            emit4(static_cast<uint16_t>((b << 1) | (c >> 15)),
                  static_cast<uint16_t>((b << 6) | (c >> 10)),
                  static_cast<uint16_t>((b << 11) | (c >> 5)),
                  w_cur, g * 16u + 12u);
            prev = c;
            if constexpr (PREFETCH) { v_cur = v_nxt; w_cur = w_nxt; }
        }
    } else if (r == 6u) {
        uint32_t prev = reinterpret_cast<const uint32_t*>(chunk + 3328u)[lane];
        uint2 v_cur = PREFETCH ? reinterpret_cast<const uint2*>(chunk)[lane] : make_uint2(0u, 0u);
        uint32_t c_cur = PREFETCH ? reinterpret_cast<const uint32_t*>(chunk + 256u)[lane] : 0u;
#pragma nounroll
        for (uint32_t g = 0u; g < 9u; ++g) {
            if constexpr (!PREFETCH) {
                const uint8_t* gp = chunk + g * 384u;
                v_cur = reinterpret_cast<const uint2*>(gp)[lane];
                c_cur = reinterpret_cast<const uint32_t*>(gp + 256u)[lane];
            }
            uint2 v_nxt = v_cur;
            uint32_t c_nxt = c_cur;
            if constexpr (PREFETCH) {
                if (g < 8u) {
                    const uint8_t* gp_n = chunk + (g + 1u) * 384u;
                    v_nxt = reinterpret_cast<const uint2*>(gp_n)[lane];
                    c_nxt = reinterpret_cast<const uint32_t*>(gp_n + 256u)[lane];
                }
            }
            const uint32_t a = v_cur.x, b = v_cur.y, c = c_cur;
            emit4(static_cast<uint16_t>(fshl32(prev, a, 6u)),
                  static_cast<uint16_t>(fshl32(prev, a, 12u)),
                  static_cast<uint16_t>(a >> 14),
                  static_cast<uint16_t>(a >> 8), g * 16u + 0u);
            emit4(static_cast<uint16_t>(a >> 2),
                  static_cast<uint16_t>(fshl32(a, b, 4u)),
                  static_cast<uint16_t>(fshl32(a, b, 10u)),
                  static_cast<uint16_t>(b >> 16), g * 16u + 4u);
            emit4(static_cast<uint16_t>(b >> 10),
                  static_cast<uint16_t>(b >> 4),
                  static_cast<uint16_t>(fshl32(b, c, 2u)),
                  static_cast<uint16_t>(fshl32(b, c, 8u)), g * 16u + 8u);
            emit4(static_cast<uint16_t>(fshl32(b, c, 14u)),
                  static_cast<uint16_t>(c >> 12),
                  static_cast<uint16_t>(c >> 6),
                  static_cast<uint16_t>(c), g * 16u + 12u);
            prev = c;
            if constexpr (PREFETCH) { v_cur = v_nxt; c_cur = c_nxt; }
        }
    } else if (r == 7u) {
        uint32_t prev = static_cast<uint32_t>(
            reinterpret_cast<const uint16_t*>(chunk + 3968u)[lane]);
        uint2 v_cur = PREFETCH ? reinterpret_cast<const uint2*>(chunk)[lane] : make_uint2(0u, 0u);
        uint32_t c_cur = PREFETCH ? reinterpret_cast<const uint32_t*>(chunk + 256u)[lane] : 0u;
        uint16_t d_cur = PREFETCH ? reinterpret_cast<const uint16_t*>(chunk + 384u)[lane] : 0u;
#pragma nounroll
        for (uint32_t g = 0u; g < 9u; ++g) {
            if constexpr (!PREFETCH) {
                const uint8_t* gp = chunk + g * 448u;
                v_cur = reinterpret_cast<const uint2*>(gp)[lane];
                c_cur = reinterpret_cast<const uint32_t*>(gp + 256u)[lane];
                d_cur = reinterpret_cast<const uint16_t*>(gp + 384u)[lane];
            }
            uint2 v_nxt = v_cur;
            uint32_t c_nxt = c_cur;
            uint16_t d_nxt = d_cur;
            if constexpr (PREFETCH) {
                if (g < 8u) {
                    const uint8_t* gp_n = chunk + (g + 1u) * 448u;
                    v_nxt = reinterpret_cast<const uint2*>(gp_n)[lane];
                    c_nxt = reinterpret_cast<const uint32_t*>(gp_n + 256u)[lane];
                    d_nxt = reinterpret_cast<const uint16_t*>(gp_n + 384u)[lane];
                }
            }
            const uint32_t a = v_cur.x, b = v_cur.y, c = c_cur, d = static_cast<uint32_t>(d_cur);
            emit4(static_cast<uint16_t>(fshl32(prev, a, 7u)),
                  static_cast<uint16_t>(fshl32(prev, a, 14u)),
                  static_cast<uint16_t>(a >> 11),
                  static_cast<uint16_t>(a >> 4), g * 16u + 0u);
            emit4(static_cast<uint16_t>(fshl32(a, b, 3u)),
                  static_cast<uint16_t>(fshl32(a, b, 10u)),
                  static_cast<uint16_t>(b >> 15),
                  static_cast<uint16_t>(b >> 8), g * 16u + 4u);
            emit4(static_cast<uint16_t>(b >> 1),
                  static_cast<uint16_t>(fshl32(b, c, 6u)),
                  static_cast<uint16_t>(fshl32(b, c, 13u)),
                  static_cast<uint16_t>(c >> 12), g * 16u + 8u);
            emit4(static_cast<uint16_t>(c >> 5),
                  static_cast<uint16_t>((c << 2) | (d >> 14)),
                  static_cast<uint16_t>((c << 9) | (d >> 7)),
                  d_cur, g * 16u + 12u);
            prev = d;
            if constexpr (PREFETCH) { v_cur = v_nxt; c_cur = c_nxt; d_cur = d_nxt; }
        }
    } else { // r == 8u
        const uint4* p = reinterpret_cast<const uint4*>(chunk);
        uint32_t prev = p[256u + lane].w;
        uint4 v_cur = PREFETCH ? p[lane] : make_uint4(0u, 0u, 0u, 0u);
#pragma nounroll
        for (uint32_t g = 0u; g < 9u; ++g) {
            if constexpr (!PREFETCH) v_cur = p[g * 32u + lane];
            const uint4 v_nxt = (PREFETCH && g < 8u) ? p[(g + 1u) * 32u + lane] : v_cur;
            const uint32_t a = v_cur.x, b = v_cur.y, c = v_cur.z, d = v_cur.w;
            emit4(static_cast<uint16_t>(fshl32(prev, a, 8u)),
                  static_cast<uint16_t>(a >> 16),
                  static_cast<uint16_t>(a >> 8),
                  static_cast<uint16_t>(a), g * 16u + 0u);
            emit4(static_cast<uint16_t>(fshl32(a, b, 8u)),
                  static_cast<uint16_t>(b >> 16),
                  static_cast<uint16_t>(b >> 8),
                  static_cast<uint16_t>(b), g * 16u + 4u);
            emit4(static_cast<uint16_t>(fshl32(b, c, 8u)),
                  static_cast<uint16_t>(c >> 16),
                  static_cast<uint16_t>(c >> 8),
                  static_cast<uint16_t>(c), g * 16u + 8u);
            emit4(static_cast<uint16_t>(fshl32(c, d, 8u)),
                  static_cast<uint16_t>(d >> 16),
                  static_cast<uint16_t>(d >> 8),
                  static_cast<uint16_t>(d), g * 16u + 12u);
            prev = d;
            if constexpr (PREFETCH) v_cur = v_nxt;
        }
    }
}

template <int MAX_M>
__device__ __forceinline__ void trellis_emit4_dyn(uint16_t s0, uint16_t s1, uint16_t s2, uint16_t s3,
                                                  uint32_t x_base,
                                                  const uint4* const xp[MAX_M],
                                                  int cnt,
                                                  const uint64_t* __restrict__ sh_lut,
                                                  float acc[MAX_M]) {
    // Issue all 4 branchless LDS decodes back-to-back to hide LDS latency 4x!
    const half4_t w0 = trellis_load_lds(s0, sh_lut);
    const half4_t w1 = trellis_load_lds(s1, sh_lut);
    const half4_t w2 = trellis_load_lds(s2, sh_lut);
    const half4_t w3 = trellis_load_lds(s3, sh_lut);
    const uint32_t u4b = x_base >> 1;
    auto dot_row = [&](int m) __attribute__((always_inline)) {
        const uint4 x01 = xp[m][u4b + 0u];
        const uint4 x23 = xp[m][u4b + 1u];
        float a = acc[m];
        a = dot2_f32_f16(u32_to_h2(x01.x), w0.lo, a);
        a = dot2_f32_f16(u32_to_h2(x01.y), w0.hi, a);
        a = dot2_f32_f16(u32_to_h2(x01.z), w1.lo, a);
        a = dot2_f32_f16(u32_to_h2(x01.w), w1.hi, a);
        a = dot2_f32_f16(u32_to_h2(x23.x), w2.lo, a);
        a = dot2_f32_f16(u32_to_h2(x23.y), w2.hi, a);
        a = dot2_f32_f16(u32_to_h2(x23.z), w3.lo, a);
        a = dot2_f32_f16(u32_to_h2(x23.w), w3.hi, a);
        acc[m] = a;
    };
    dot_row(0);
    if constexpr (MAX_M >= 2) {
        if (cnt > 1) {
            dot_row(1);
            if constexpr (MAX_M >= 3) {
                if (cnt > 2) {
                    dot_row(2);
                    if constexpr (MAX_M >= 4) {
                        if (cnt > 3) {
                            dot_row(3);
                            if constexpr (MAX_M >= 8) {
                                if (cnt > 4) {
                                    dot_row(4);
                                    if (cnt > 5) {
                                        dot_row(5);
                                        if (cnt > 6) {
                                            dot_row(6);
                                            if (cnt > 7) dot_row(7);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int MAX_M, bool PREFETCH = false>
__device__ __forceinline__ void trellis_chunk_576_dyn(const uint8_t* __restrict__ chunk,
                                                      uint32_t r, uint32_t lane,
                                                      const uint4* const xp[MAX_M],
                                                      int cnt,
                                                      const uint64_t* __restrict__ sh_lut,
                                                      float out[MAX_M]) {
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) out[m] = 0.0f;
    trellis_walk_chunk_576<PREFETCH>(chunk, r, lane,
                           [&](uint16_t s0, uint16_t s1, uint16_t s2, uint16_t s3, uint32_t xb) {
                               trellis_emit4_dyn<MAX_M>(s0, s1, s2, s3, xb, xp, cnt, sh_lut, out);
                           });
}

__device__ __forceinline__ float trellis_chunk_576_1r(const uint8_t* __restrict__ chunk,
                                                      uint32_t r, uint32_t lane,
                                                      const half4_t* __restrict__ x_chunk,
                                                      const uint64_t* __restrict__ sh_lut) {
    const uint4* xp[1] = {uniform_ptr_u4(x_chunk)};
    float out[1];
    trellis_chunk_576_dyn<1, false>(chunk, r, lane, xp, 1, sh_lut, out);
    return out[0];
}

__device__ __forceinline__ float eora_a_dot(const half4_t* __restrict__ eora_a,
                                            const float4* __restrict__ eora_t,
                                            uint32_t row_blk, uint32_t lane, uint32_t row) {
    const half4_t* ap = eora_a + static_cast<size_t>(row_blk) * 256u + lane;
    const float4* tp = eora_t + static_cast<size_t>(row) * 8u;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const float4 a = load_half4_as_f4(ap[k * 32u]);
        const float4 t = tp[k];
        acc = fmaf(a.x, t.x, fmaf(a.y, t.y, fmaf(a.z, t.z, fmaf(a.w, t.w, acc))));
    }
    return acc;
}

// ============================================================================
// Packed __half2 NF4 / NF5 / NF3 group-range evaluators
// ============================================================================

__device__ __forceinline__ float nf4_g128_range_1r(const uint4* __restrict__ pay,
                                                   const __half* __restrict__ sc,
                                                   const half4_t* __restrict__ xr,
                                                   uint32_t row_blk, uint32_t lane,
                                                   uint32_t groups, uint32_t g0, uint32_t g1) {
    const uint4* xpu = uniform_ptr_u4(xr);
    float acc = 0.0f;
    for (uint32_t g = g0; g < g1; ++g) {
        const size_t idx_g = static_cast<size_t>(row_blk) * groups + g;
        const float scale = __half2float(sc[idx_g * 32u + lane]);
        const uint4* wp = pay + idx_g * 128u + lane;
        float gacc = 0.0f;
        const uint32_t xb4 = g * 16u;
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint4 w = wp[k * 32u];
            const uint32_t xk = xb4 + k * 4u;
            const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t wd = words[j];
                const uint4 xv = xpu[xk + j];
                gacc = dot2_f32_f16(u32_to_h2(xv.x), u32_to_h2(kNf4PairU32[wd & 0xFFu]), gacc);
                gacc = dot2_f32_f16(u32_to_h2(xv.y), u32_to_h2(kNf4PairU32[(wd >> 8) & 0xFFu]), gacc);
                gacc = dot2_f32_f16(u32_to_h2(xv.z), u32_to_h2(kNf4PairU32[(wd >> 16) & 0xFFu]), gacc);
                gacc = dot2_f32_f16(u32_to_h2(xv.w), u32_to_h2(kNf4PairU32[wd >> 24]), gacc);
            }
        }
        acc = fmaf(gacc, scale, acc);
    }
    return acc;
}

__device__ __forceinline__ float4 nf4_g128_range_4r(const uint4* __restrict__ pay,
                                                    const __half* __restrict__ sc,
                                                    const half4_t* __restrict__ xr0,
                                                    const half4_t* __restrict__ xr1,
                                                    const half4_t* __restrict__ xr2,
                                                    const half4_t* __restrict__ xr3,
                                                    uint32_t row_blk, uint32_t lane,
                                                    uint32_t groups, uint32_t g0, uint32_t g1) {
    const uint4* xp0 = uniform_ptr_u4(xr0);
    const uint4* xp1 = uniform_ptr_u4(xr1);
    const uint4* xp2 = uniform_ptr_u4(xr2);
    const uint4* xp3 = uniform_ptr_u4(xr3);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t g = g0; g < g1; ++g) {
        const size_t idx_g = static_cast<size_t>(row_blk) * groups + g;
        const float scale = __half2float(sc[idx_g * 32u + lane]);
        const uint4* wp = pay + idx_g * 128u + lane;
        float g0v = 0.0f, g1v = 0.0f, g2v = 0.0f, g3v = 0.0f;
        const uint32_t xb4 = g * 16u;
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint4 w = wp[k * 32u];
            const uint32_t xk = xb4 + k * 4u;
            const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t wd = words[j];
                const __half2 w0 = u32_to_h2(kNf4PairU32[wd & 0xFFu]);
                const __half2 w1 = u32_to_h2(kNf4PairU32[(wd >> 8) & 0xFFu]);
                const __half2 w2 = u32_to_h2(kNf4PairU32[(wd >> 16) & 0xFFu]);
                const __half2 w3 = u32_to_h2(kNf4PairU32[wd >> 24]);
                const uint32_t xo = xk + j;
                auto dot_u4 = [&](const uint4& xv, float a) __attribute__((always_inline)) {
                    a = dot2_f32_f16(u32_to_h2(xv.x), w0, a);
                    a = dot2_f32_f16(u32_to_h2(xv.y), w1, a);
                    a = dot2_f32_f16(u32_to_h2(xv.z), w2, a);
                    return dot2_f32_f16(u32_to_h2(xv.w), w3, a);
                };
                g0v = dot_u4(xp0[xo], g0v);
                g1v = dot_u4(xp1[xo], g1v);
                g2v = dot_u4(xp2[xo], g2v);
                g3v = dot_u4(xp3[xo], g3v);
            }
        }
        acc0 = fmaf(g0v, scale, acc0);
        acc1 = fmaf(g1v, scale, acc1);
        acc2 = fmaf(g2v, scale, acc2);
        acc3 = fmaf(g3v, scale, acc3);
    }
    return make_float4(acc0, acc1, acc2, acc3);
}

__device__ __forceinline__ void nf4_g128_range_8r(const uint4* __restrict__ pay,
                                                  const __half* __restrict__ sc,
                                                  const half4_t* const xr[8],
                                                  uint32_t row_blk, uint32_t lane,
                                                  uint32_t groups, uint32_t g0, uint32_t g1,
                                                  float acc[8]) {
    const uint4* xp[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        xp[m] = uniform_ptr_u4(xr[m]);
        acc[m] = 0.0f;
    }
    for (uint32_t g = g0; g < g1; ++g) {
        const size_t idx_g = static_cast<size_t>(row_blk) * groups + g;
        const float scale = __half2float(sc[idx_g * 32u + lane]);
        const uint4* wp = pay + idx_g * 128u + lane;
        float gv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t xb4 = g * 16u;
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint4 w = wp[k * 32u];
            const uint32_t xk = xb4 + k * 4u;
            const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t wd = words[j];
                const __half2 w0 = u32_to_h2(kNf4PairU32[wd & 0xFFu]);
                const __half2 w1 = u32_to_h2(kNf4PairU32[(wd >> 8) & 0xFFu]);
                const __half2 w2 = u32_to_h2(kNf4PairU32[(wd >> 16) & 0xFFu]);
                const __half2 w3 = u32_to_h2(kNf4PairU32[wd >> 24]);
                const uint32_t xo = xk + j;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const uint4 xv = xp[m][xo];
                    float a = gv[m];
                    a = dot2_f32_f16(u32_to_h2(xv.x), w0, a);
                    a = dot2_f32_f16(u32_to_h2(xv.y), w1, a);
                    a = dot2_f32_f16(u32_to_h2(xv.z), w2, a);
                    gv[m] = dot2_f32_f16(u32_to_h2(xv.w), w3, a);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) acc[m] = fmaf(gv[m], scale, acc[m]);
    }
}

__device__ __forceinline__ void nf5_decode_h2(uint32_t lw, uint32_t hw,
                                              __half2& w0, __half2& w1,
                                              __half2& w2, __half2& w3) {
    w0 = pack_u16_h2(kNf5U16[(lw & 15u) | ((hw << 4) & 16u)],
                     kNf5U16[((lw >> 4) & 15u) | ((hw << 3) & 16u)]);
    w1 = pack_u16_h2(kNf5U16[((lw >> 8) & 15u) | ((hw << 2) & 16u)],
                     kNf5U16[((lw >> 12) & 15u) | ((hw << 1) & 16u)]);
    w2 = pack_u16_h2(kNf5U16[((lw >> 16) & 15u) | (hw & 16u)],
                     kNf5U16[((lw >> 20) & 15u) | ((hw >> 1) & 16u)]);
    w3 = pack_u16_h2(kNf5U16[((lw >> 24) & 15u) | ((hw >> 2) & 16u)],
                     kNf5U16[((lw >> 28) & 15u) | ((hw >> 3) & 16u)]);
}

__device__ __forceinline__ float nf5_g64_range_1r(const uint8_t* __restrict__ pay,
                                                  const __half* __restrict__ sc,
                                                  const half4_t* __restrict__ xr,
                                                  uint32_t row_blk, uint32_t lane,
                                                  uint32_t groups, uint32_t g0, uint32_t g1) {
    const uint4* xp = uniform_ptr_u4(xr);
    float acc = 0.0f;
    for (uint32_t g = g0; g < g1; ++g) {
        const size_t idx_g = static_cast<size_t>(row_blk) * groups + g;
        const float scale = __half2float(sc[idx_g * 32u + lane]);
        const uint8_t* gp = pay + idx_g * 1280u;
        const uint4 lo0 = reinterpret_cast<const uint4*>(gp)[lane];
        const uint4 lo1 = reinterpret_cast<const uint4*>(gp + 512u)[lane];
        const uint2 hi = reinterpret_cast<const uint2*>(gp + 1024u)[lane];
        const uint32_t lo_w[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
        float gacc = 0.0f;
        const uint32_t xb4 = g * 8u;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t hw = ((k < 4u) ? hi.x : hi.y) >> ((k & 3u) * 8u);
            __half2 w0, w1, w2, w3;
            nf5_decode_h2(lo_w[k], hw, w0, w1, w2, w3);
            const uint4 xv = xp[xb4 + k];
            gacc = dot2_f32_f16(u32_to_h2(xv.x), w0, gacc);
            gacc = dot2_f32_f16(u32_to_h2(xv.y), w1, gacc);
            gacc = dot2_f32_f16(u32_to_h2(xv.z), w2, gacc);
            gacc = dot2_f32_f16(u32_to_h2(xv.w), w3, gacc);
        }
        acc = fmaf(gacc, scale, acc);
    }
    return acc;
}

__device__ __forceinline__ float4 nf5_g64_range_4r(const uint8_t* __restrict__ pay,
                                                   const __half* __restrict__ sc,
                                                   const half4_t* __restrict__ xr0,
                                                   const half4_t* __restrict__ xr1,
                                                   const half4_t* __restrict__ xr2,
                                                   const half4_t* __restrict__ xr3,
                                                   uint32_t row_blk, uint32_t lane,
                                                   uint32_t groups, uint32_t g0, uint32_t g1) {
    const uint4* xp0 = uniform_ptr_u4(xr0);
    const uint4* xp1 = uniform_ptr_u4(xr1);
    const uint4* xp2 = uniform_ptr_u4(xr2);
    const uint4* xp3 = uniform_ptr_u4(xr3);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t g = g0; g < g1; ++g) {
        const size_t idx_g = static_cast<size_t>(row_blk) * groups + g;
        const float scale = __half2float(sc[idx_g * 32u + lane]);
        const uint8_t* gp = pay + idx_g * 1280u;
        const uint4 lo0 = reinterpret_cast<const uint4*>(gp)[lane];
        const uint4 lo1 = reinterpret_cast<const uint4*>(gp + 512u)[lane];
        const uint2 hi = reinterpret_cast<const uint2*>(gp + 1024u)[lane];
        const uint32_t lo_w[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
        float g0v = 0.0f, g1v = 0.0f, g2v = 0.0f, g3v = 0.0f;
        const uint32_t xb4 = g * 8u;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t hw = ((k < 4u) ? hi.x : hi.y) >> ((k & 3u) * 8u);
            __half2 w0, w1, w2, w3;
            nf5_decode_h2(lo_w[k], hw, w0, w1, w2, w3);
            const uint32_t xo = xb4 + k;
            const uint4 x0 = xp0[xo], x1 = xp1[xo], x2 = xp2[xo], x3 = xp3[xo];
            g0v = dot2_f32_f16(u32_to_h2(x0.x), w0, g0v); g0v = dot2_f32_f16(u32_to_h2(x0.y), w1, g0v);
            g0v = dot2_f32_f16(u32_to_h2(x0.z), w2, g0v); g0v = dot2_f32_f16(u32_to_h2(x0.w), w3, g0v);
            g1v = dot2_f32_f16(u32_to_h2(x1.x), w0, g1v); g1v = dot2_f32_f16(u32_to_h2(x1.y), w1, g1v);
            g1v = dot2_f32_f16(u32_to_h2(x1.z), w2, g1v); g1v = dot2_f32_f16(u32_to_h2(x1.w), w3, g1v);
            g2v = dot2_f32_f16(u32_to_h2(x2.x), w0, g2v); g2v = dot2_f32_f16(u32_to_h2(x2.y), w1, g2v);
            g2v = dot2_f32_f16(u32_to_h2(x2.z), w2, g2v); g2v = dot2_f32_f16(u32_to_h2(x2.w), w3, g2v);
            g3v = dot2_f32_f16(u32_to_h2(x3.x), w0, g3v); g3v = dot2_f32_f16(u32_to_h2(x3.y), w1, g3v);
            g3v = dot2_f32_f16(u32_to_h2(x3.z), w2, g3v); g3v = dot2_f32_f16(u32_to_h2(x3.w), w3, g3v);
        }
        acc0 = fmaf(g0v, scale, acc0);
        acc1 = fmaf(g1v, scale, acc1);
        acc2 = fmaf(g2v, scale, acc2);
        acc3 = fmaf(g3v, scale, acc3);
    }
    return make_float4(acc0, acc1, acc2, acc3);
}

__device__ __forceinline__ void nf5_g64_range_8r(const uint8_t* __restrict__ pay,
                                                 const __half* __restrict__ sc,
                                                 const half4_t* const xr[8],
                                                 uint32_t row_blk, uint32_t lane,
                                                 uint32_t groups, uint32_t g0, uint32_t g1,
                                                 float acc[8]) {
    const uint4* xp[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        xp[m] = uniform_ptr_u4(xr[m]);
        acc[m] = 0.0f;
    }
    for (uint32_t g = g0; g < g1; ++g) {
        const size_t idx_g = static_cast<size_t>(row_blk) * groups + g;
        const float scale = __half2float(sc[idx_g * 32u + lane]);
        const uint8_t* gp = pay + idx_g * 1280u;
        const uint4 lo0 = reinterpret_cast<const uint4*>(gp)[lane];
        const uint4 lo1 = reinterpret_cast<const uint4*>(gp + 512u)[lane];
        const uint2 hi = reinterpret_cast<const uint2*>(gp + 1024u)[lane];
        const uint32_t lo_w[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
        float gv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t xb4 = g * 8u;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t hw = ((k < 4u) ? hi.x : hi.y) >> ((k & 3u) * 8u);
            __half2 w0, w1, w2, w3;
            nf5_decode_h2(lo_w[k], hw, w0, w1, w2, w3);
            const uint32_t xo = xb4 + k;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const uint4 xv = xp[m][xo];
                float a = gv[m];
                a = dot2_f32_f16(u32_to_h2(xv.x), w0, a);
                a = dot2_f32_f16(u32_to_h2(xv.y), w1, a);
                a = dot2_f32_f16(u32_to_h2(xv.z), w2, a);
                gv[m] = dot2_f32_f16(u32_to_h2(xv.w), w3, a);
            }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) acc[m] = fmaf(gv[m], scale, acc[m]);
    }
}

__device__ __forceinline__ void nf3_decode16_h2(uint32_t lw, uint32_t hw, __half2 w[8]) {
    w[0] = pack_u16_h2(kNf3U16[(lw & 3u) | ((hw << 2) & 4u)],
                       kNf3U16[((lw >> 2) & 3u) | ((hw << 1) & 4u)]);
    w[1] = pack_u16_h2(kNf3U16[((lw >> 4) & 3u) | (hw & 4u)],
                       kNf3U16[((lw >> 6) & 3u) | ((hw >> 1) & 4u)]);
    w[2] = pack_u16_h2(kNf3U16[((lw >> 8) & 3u) | ((hw >> 2) & 4u)],
                       kNf3U16[((lw >> 10) & 3u) | ((hw >> 3) & 4u)]);
    w[3] = pack_u16_h2(kNf3U16[((lw >> 12) & 3u) | ((hw >> 4) & 4u)],
                       kNf3U16[((lw >> 14) & 3u) | ((hw >> 5) & 4u)]);
    w[4] = pack_u16_h2(kNf3U16[((lw >> 16) & 3u) | ((hw >> 6) & 4u)],
                       kNf3U16[((lw >> 18) & 3u) | ((hw >> 7) & 4u)]);
    w[5] = pack_u16_h2(kNf3U16[((lw >> 20) & 3u) | ((hw >> 8) & 4u)],
                       kNf3U16[((lw >> 22) & 3u) | ((hw >> 9) & 4u)]);
    w[6] = pack_u16_h2(kNf3U16[((lw >> 24) & 3u) | ((hw >> 10) & 4u)],
                       kNf3U16[((lw >> 26) & 3u) | ((hw >> 11) & 4u)]);
    w[7] = pack_u16_h2(kNf3U16[((lw >> 28) & 3u) | ((hw >> 12) & 4u)],
                       kNf3U16[((lw >> 30) & 3u) | ((hw >> 13) & 4u)]);
}

// ============================================================================
// 1. 4-Tier Embedding + Inverse R51-2304
// ============================================================================

__global__ void __launch_bounds__(256) k_fv51_embed(
    const uint8_t* __restrict__ tier_of_tok,
    const uint32_t* __restrict__ row_of_tok,
    const uint8_t* __restrict__ q4_q,
    const __half* __restrict__ q4_sc,
    const uint8_t* __restrict__ q3_q,
    const __half* __restrict__ q3_sc,
    const uint8_t* __restrict__ tail_p,
    const __half* __restrict__ tail_al,
    const float* __restrict__ t0_w,
    const float* __restrict__ embed_sg,
    const float* __restrict__ embed_q9,
    const int8_t* __restrict__ vocab_lut_i8,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out,
    int rows, int vocab_size, int tail_r) {
    const uint32_t row = blockIdx.x;
    if (static_cast<int>(row) >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    int tok_i = tokens[row];
    if (tok_i < 0 || tok_i >= vocab_size) tok_i = 0;
    const uint32_t tok = static_cast<uint32_t>(tok_i);
    const uint8_t tier = tier_of_tok[tok];
    const uint32_t trow = row_of_tok[tok];

    if (tier == 3u) {
        const float* src = t0_w + static_cast<size_t>(trow) * 2304u;
        float* dst = out + static_cast<size_t>(row) * 2304u;
        for (uint32_t b = 0u; b < 9u; ++b) {
            const uint32_t idx = b * 256u + tid;
            dst[idx] = src[idx];
        }
        return;
    }

    float vals[9];
    __shared__ float sh_q[2304];
    __shared__ uint16_t sh_bits[4][152];
    __shared__ float buf[8][32];

    if (tier == 0u) {
        const uint8_t* qp = q4_q + static_cast<size_t>(trow) * 1152u;
        const __half* sp = q4_sc + static_cast<size_t>(trow) * 18u;
        for (uint32_t b = 0u; b < 9u; ++b) {
            const uint32_t idx = b * 256u + tid;
            const uint8_t byte = qp[idx >> 1];
            const uint32_t q = ((idx & 1u) == 0u) ? (byte & 0xFu) : (byte >> 4);
            vals[b] = kEmbedNf4F[q] * __half2float(sp[idx >> 7]);
        }
    } else if (tier == 1u) {
        const uint8_t* qp = q3_q + static_cast<size_t>(trow) * 864u;
        const __half* sp = q3_sc + static_cast<size_t>(trow) * 18u;
        const uint32_t bit_off = (tid & 7u) * 3u;
        for (uint32_t b = 0u; b < 9u; ++b) {
            const uint32_t idx = b * 256u + tid;
            const uint32_t grp = idx >> 7;
            const uint32_t oct = (idx >> 3) & 15u;
            const uint32_t bo = grp * 48u + oct * 3u;
            const uint32_t word = static_cast<uint32_t>(qp[bo]) |
                                  (static_cast<uint32_t>(qp[bo + 1u]) << 8) |
                                  (static_cast<uint32_t>(qp[bo + 2u]) << 16);
            const uint32_t q = (word >> bit_off) & 7u;
            vals[b] = kEmbedNf3F[q] * __half2float(sp[grp]);
        }
    } else {
        const uint32_t r = static_cast<uint32_t>(tail_r);
        const uint32_t pad = (r + 15u) / r;
        const uint64_t mask = (uint64_t{1} << r) - 1u;
        if (tid < 72u) {
            const uint32_t ch = tid / 18u;
            const uint32_t g18 = tid % 18u;
            const uint8_t* src =
                tail_p + ((static_cast<size_t>(trow) * 4u + ch) * 18u + g18) * r;
            uint64_t acc = 0u;
            for (uint32_t k = 0u; k < r; ++k) acc = (acc << 8) | static_cast<uint64_t>(src[k]);
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t sh = (7u - k) * r;
                sh_bits[ch][pad + g18 * 8u + k] = static_cast<uint16_t>((acc >> sh) & mask);
            }
        }
        __syncthreads();
        if (tid < pad * 4u) {
            const uint32_t ch = tid / pad;
            const uint32_t k = tid % pad;
            sh_bits[ch][k] = sh_bits[ch][144u + k];
        }
        __syncthreads();

        const float al = __half2float(tail_al[trow]);
        for (uint32_t pos = tid; pos < 576u; pos += 256u) {
            const uint32_t ch = pos / 144u;
            const uint32_t j = pos % 144u;
            uint32_t state = 0u;
            for (uint32_t k = 0u; k < pad; ++k) {
                state = (state << r) | static_cast<uint32_t>(sh_bits[ch][j + k + 1u]);
            }
            uint32_t h = (state ^ ((state >> 8) & 0xFFu)) * 34997u;
            h = (h ^ ((h >> 7) & 0x1FFu)) * 56109u;
            const uint32_t idx = ((h >> 9) & 0x7Fu) ^ (h & 0x3FFu);
            const uint32_t signs = (h >> 10) & 0xFu;
            const uint32_t rot = (h >> 14) & 3u;
            const uint32_t base = ch * 576u + j * 4u;
            for (uint32_t lane4 = 0u; lane4 < 4u; ++lane4) {
                const int8_t lv = vocab_lut_i8[idx * 4u + ((lane4 + rot) & 3u)];
                float fv = static_cast<float>(lv) * kEmbedTailScale;
                if (signs & (1u << lane4)) fv = -fv;
                sh_q[base + lane4] = fv * al;
            }
        }
        __syncthreads();
        for (uint32_t b = 0u; b < 9u; ++b) vals[b] = sh_q[b * 256u + tid];
    }

    float* dst = out + static_cast<size_t>(row) * 2304u;
    for (uint32_t b = 0u; b < 9u; ++b) {
        float acc = 0.0f;
        for (uint32_t j = 0u; j < 9u; ++j) {
            acc = fmaf(embed_q9[j * 9u + b], vals[j], acc);
        }
        const float res = fwht256_block(acc, wave, lane, buf);
        __syncthreads();
        const uint32_t idx = b * 256u + tid;
        dst[idx] = res * embed_sg[idx];
    }
}

// ============================================================================
// 2. R51 Rotations (2304, Fused QKV+EoRA-B+Sink, 3072, Fused MoE R51+Router)
// ============================================================================

__device__ __forceinline__ __half r51_block_2304(const float* __restrict__ xr,
                                                 const float* __restrict__ signs,
                                                 const float* __restrict__ q9,
                                                 uint32_t blk, uint32_t tid,
                                                 uint32_t wave, uint32_t lane,
                                                 float buf[8][32]) {
    float acc = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 9u; ++j) {
        const uint32_t idx = j * 256u + tid;
        acc = fmaf(q9[blk * 9u + j], signs[idx] * xr[idx], acc);
    }
    return __float2half(fwht256_block(acc, wave, lane, buf));
}

__global__ void __launch_bounds__(256) k_fv51_r51_2304(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    const float* __restrict__ q9,
    __half* __restrict__ x_rot,
    const __half* __restrict__ eora_b,
    float* __restrict__ eora_t,
    int rows) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (static_cast<int>(row) >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* xr = x + static_cast<size_t>(row) * 2304u;

    if (blk < 9u) {
        __shared__ float buf[8][32];
        x_rot[static_cast<size_t>(row) * 2304u + blk * 256u + tid] =
            r51_block_2304(xr, signs, q9, blk, tid, wave, lane, buf);
        return;
    }

    const uint32_t r = blk - 9u;
    const half4_t* br4 = reinterpret_cast<const half4_t*>(eora_b + static_cast<size_t>(r) * 2304u);
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    float acc = 0.0f;
    for (uint32_t k = tid; k < 576u; k += 256u) {
        acc += dot_half4_f32(xr4[k], br4[k]);
    }
    acc = wave32_sum(acc);
    __shared__ float red[8];
    if (lane == 0u) red[wave] = acc;
    __syncthreads();
    if (tid == 0u) {
        eora_t[static_cast<size_t>(row) * 32u + r] =
            red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    }
}

// Fused R51-2304 for 1..3 inputs (x0, optional x1, optional x2) + optional Q EoRA-B + 24-row BF16 sink_proj.
__global__ void __launch_bounds__(256) k_fv51_r51_qkv_2304(
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const float* __restrict__ signs,
    const float* __restrict__ q9,
    __half* __restrict__ x_rot,
    const __half* __restrict__ eora_b,
    float* __restrict__ eora_t,
    const uint16_t* __restrict__ sink_w_bf16,
    float* __restrict__ sinks_out,
    int rows, int rot_mask) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (static_cast<int>(row) >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const bool do1 = (rot_mask & 1) != 0;
    const bool do2 = (rot_mask & 2) != 0;
    const uint32_t rot_tgs = 9u + (do1 ? 9u : 0u) + (do2 ? 9u : 0u);

    if (blk < rot_tgs) {
        const uint32_t slot = blk / 9u;
        const uint32_t sub = blk - slot * 9u;
        const float* src;
        uint32_t dst_slot;
        if (slot == 0u) {
            src = x0; dst_slot = 0u;
        } else if (slot == 1u && do1) {
            src = x1; dst_slot = 1u;
        } else {
            src = x2; dst_slot = 2u;
        }
        __shared__ float buf[8][32];
        x_rot[(static_cast<size_t>(dst_slot) * static_cast<size_t>(rows) + row) * 2304u +
              sub * 256u + tid] =
            r51_block_2304(src + static_cast<size_t>(row) * 2304u, signs, q9, sub, tid, wave, lane, buf);
        return;
    }

    const float4* xr4 = reinterpret_cast<const float4*>(x0 + static_cast<size_t>(row) * 2304u);
    const uint32_t eora_end = rot_tgs + (eora_b != nullptr ? 32u : 0u);
    if (blk < eora_end) {
        const uint32_t r = blk - rot_tgs;
        const half4_t* br4 = reinterpret_cast<const half4_t*>(eora_b + static_cast<size_t>(r) * 2304u);
        float acc = 0.0f;
        for (uint32_t k = tid; k < 576u; k += 256u) {
            acc += dot_half4_f32(xr4[k], br4[k]);
        }
        acc = wave32_sum(acc);
        __shared__ float red[8];
        if (lane == 0u) red[wave] = acc;
        __syncthreads();
        if (tid == 0u) {
            eora_t[static_cast<size_t>(row) * 32u + r] =
                red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
        }
        return;
    }

    // 24-row BF16 sink_proj
    const uint32_t h = blk - eora_end;
    const uint2* wr2 = reinterpret_cast<const uint2*>(sink_w_bf16 + static_cast<size_t>(h) * 2304u);
    float acc = 0.0f;
    for (uint32_t k = tid; k < 576u; k += 256u) {
        const uint2 w = wr2[k];
        const float4 x = xr4[k];
        acc = fmaf(bf16_to_f32(w.x & 0xFFFFu), x.x,
              fmaf(bf16_to_f32(w.x >> 16), x.y,
              fmaf(bf16_to_f32(w.y & 0xFFFFu), x.z,
              fmaf(bf16_to_f32(w.y >> 16), x.w, acc))));
    }
    acc = wave32_sum(acc);
    __shared__ float red[8];
    if (lane == 0u) red[wave] = acc;
    __syncthreads();
    if (tid == 0u) {
        sinks_out[static_cast<size_t>(row) * 24u + h] =
            red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    }
}

// 8-row-batched R51-2304 + Q EoRA-B (4 blocks x 8 waves) + BF16 sink_proj (3 blocks x 8 waves).
// Cuts eora_b + sink_w weight reads 8x and cuts block launch count 3-4x for rows >= 2!
__global__ void __launch_bounds__(256) k_fv51_r51_qkv_2304_8r(
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const float* __restrict__ signs,
    const float* __restrict__ q9,
    __half* __restrict__ x_rot,
    const __half* __restrict__ eora_b,
    float* __restrict__ eora_t,
    const uint16_t* __restrict__ sink_w_bf16,
    float* __restrict__ sinks_out,
    int rows, int rot_mask, uint32_t g_rows_max) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 8u;
    if (static_cast<int>(row_base) >= rows) return;
    const uint32_t mc = min(8u, static_cast<uint32_t>(rows) - row_base);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const bool do1 = (rot_mask & 1) != 0;
    const bool do2 = (rot_mask & 2) != 0;
    const uint32_t rot_per_row = 9u + (do1 ? 9u : 0u) + (do2 ? 9u : 0u);
    const uint32_t rot_blks = rot_per_row * g_rows_max;

    if (blk < rot_blks) {
        const uint32_t r_off = blk / rot_per_row;
        if (r_off >= mc) return;
        const uint32_t row = row_base + r_off;
        const uint32_t local_blk = blk - r_off * rot_per_row;
        const uint32_t slot = local_blk / 9u;
        const uint32_t sub = local_blk - slot * 9u;
        const float* src;
        uint32_t dst_slot;
        if (slot == 0u) {
            src = x0; dst_slot = 0u;
        } else if (slot == 1u && do1) {
            src = x1; dst_slot = 1u;
        } else {
            src = x2; dst_slot = 2u;
        }
        __shared__ float buf[8][32];
        x_rot[(static_cast<size_t>(dst_slot) * static_cast<size_t>(rows) + row) * 2304u +
              sub * 256u + tid] =
            r51_block_2304(src + static_cast<size_t>(row) * 2304u, signs, q9, sub, tid, wave, lane, buf);
        return;
    }

    const uint32_t eora_end = rot_blks + (eora_b != nullptr ? 32u : 0u);
    if (blk < eora_end) {
        const uint32_t r = blk - rot_blks;
        const half4_t* br4 = reinterpret_cast<const half4_t*>(eora_b + static_cast<size_t>(r) * 2304u);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t k = tid; k < 576u; k += 256u) {
            const float4 wf = load_half4_as_f4(br4[k]);
            for (uint32_t j = 0u; j < mc; ++j) {
                const float4 xv = reinterpret_cast<const float4*>(
                    x0 + static_cast<size_t>(row_base + j) * 2304u)[k];
                acc[j] = fmaf(wf.x, xv.x, fmaf(wf.y, xv.y, fmaf(wf.z, xv.z, fmaf(wf.w, xv.w, acc[j]))));
            }
        }
        __shared__ float red[8][8];
        for (uint32_t j = 0u; j < mc; ++j) {
            const float ws = wave32_sum(acc[j]);
            if (lane == 0u) red[j][wave] = ws;
        }
        __syncthreads();
        if (tid < mc) {
            eora_t[static_cast<size_t>(row_base + tid) * 32u + r] =
                red[tid][0] + red[tid][1] + red[tid][2] + red[tid][3] +
                red[tid][4] + red[tid][5] + red[tid][6] + red[tid][7];
        }
        return;
    }

    // 24-row BF16 sink_proj (24 blocks x 256 threads, 8x weight reuse, zero tail straggler!)
    const uint32_t h = blk - eora_end;
    const uint2* wr2 = reinterpret_cast<const uint2*>(sink_w_bf16 + static_cast<size_t>(h) * 2304u);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t k = tid; k < 576u; k += 256u) {
        const uint2 w = wr2[k];
        const float w0 = bf16_to_f32(w.x & 0xFFFFu), w1 = bf16_to_f32(w.x >> 16);
        const float w2 = bf16_to_f32(w.y & 0xFFFFu), w3 = bf16_to_f32(w.y >> 16);
        for (uint32_t j = 0u; j < mc; ++j) {
            const float4 xv = reinterpret_cast<const float4*>(
                x0 + static_cast<size_t>(row_base + j) * 2304u)[k];
            acc[j] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[j]))));
        }
    }
    __shared__ float red[8][8];
    for (uint32_t j = 0u; j < mc; ++j) {
        const float ws = wave32_sum(acc[j]);
        if (lane == 0u) red[j][wave] = ws;
    }
    __syncthreads();
    if (tid < mc) {
        sinks_out[static_cast<size_t>(row_base + tid) * 24u + h] =
            red[tid][0] + red[tid][1] + red[tid][2] + red[tid][3] +
            red[tid][4] + red[tid][5] + red[tid][6] + red[tid][7];
    }
}

__global__ void __launch_bounds__(128) k_fv51_r51_3072(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    const float* __restrict__ q3,
    __half* __restrict__ x_rot,
    const __half* __restrict__ eora_b,
    float* __restrict__ eora_t,
    int rows) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (static_cast<int>(row) >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* xr = x + static_cast<size_t>(row) * 3072u;

    if (blk < 24u) {
        const uint32_t g_out = blk >> 3;
        const uint32_t h_out = blk & 7u;
        const float q0 = q3[g_out * 3u + 0u];
        const float q1 = q3[g_out * 3u + 1u];
        const float q2 = q3[g_out * 3u + 2u];
        float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < 8u; ++h) {
            const float sgn = ((__popc(h_out & h) & 1) != 0) ? -kInvSqrt8 : kInvSqrt8;
            const uint32_t i0 = (0u * 8u + h) * 128u + tid;
            const uint32_t i1 = (1u * 8u + h) * 128u + tid;
            const uint32_t i2 = (2u * 8u + h) * 128u + tid;
            z0 = fmaf(sgn, xr[i0] * signs[i0], z0);
            z1 = fmaf(sgn, xr[i1] * signs[i1], z1);
            z2 = fmaf(sgn, xr[i2] * signs[i2], z2);
        }
        const float acc = fmaf(q0, z0, fmaf(q1, z1, q2 * z2));
        __shared__ float buf[4][32];
        const float out_v = fwht128_block(acc, wave, lane, buf);
        x_rot[static_cast<size_t>(row) * 3072u + blk * 128u + tid] = __float2half(out_v);
        return;
    }

    const uint32_t r = blk - 24u;
    const half4_t* br4 = reinterpret_cast<const half4_t*>(eora_b + static_cast<size_t>(r) * 3072u);
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    float acc = 0.0f;
    for (uint32_t k = tid; k < 768u; k += 128u) {
        acc += dot_half4_f32(xr4[k], br4[k]);
    }
    acc = wave32_sum(acc);
    __shared__ float red[4];
    if (lane == 0u) red[wave] = acc;
    __syncthreads();
    if (tid == 0u) {
        eora_t[static_cast<size_t>(row) * 32u + r] = red[0] + red[1] + red[2] + red[3];
    }
}

// 8-row-batched R51-3072 + EoRA-B (8 blocks x 4 waves = 32 rank rows).
__global__ void __launch_bounds__(128) k_fv51_r51_3072_8r(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    const float* __restrict__ q3,
    __half* __restrict__ x_rot,
    const __half* __restrict__ eora_b,
    float* __restrict__ eora_t,
    int rows, uint32_t g_rows_max) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 8u;
    if (static_cast<int>(row_base) >= rows) return;
    const uint32_t mc = min(8u, static_cast<uint32_t>(rows) - row_base);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rot_blks = 24u * g_rows_max;

    if (blk < rot_blks) {
        const uint32_t r_off = blk / 24u;
        if (r_off >= mc) return;
        const uint32_t row = row_base + r_off;
        const uint32_t local_blk = blk - r_off * 24u;
        const float* xr = x + static_cast<size_t>(row) * 3072u;
        const uint32_t g_out = local_blk >> 3;
        const uint32_t h_out = local_blk & 7u;
        const float q0 = q3[g_out * 3u + 0u];
        const float q1 = q3[g_out * 3u + 1u];
        const float q2 = q3[g_out * 3u + 2u];
        float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < 8u; ++h) {
            const float sgn = ((__popc(h_out & h) & 1) != 0) ? -kInvSqrt8 : kInvSqrt8;
            const uint32_t i0 = (0u * 8u + h) * 128u + tid;
            const uint32_t i1 = (1u * 8u + h) * 128u + tid;
            const uint32_t i2 = (2u * 8u + h) * 128u + tid;
            z0 = fmaf(sgn, xr[i0] * signs[i0], z0);
            z1 = fmaf(sgn, xr[i1] * signs[i1], z1);
            z2 = fmaf(sgn, xr[i2] * signs[i2], z2);
        }
        const float acc = fmaf(q0, z0, fmaf(q1, z1, q2 * z2));
        __shared__ float buf[4][32];
        const float out_v = fwht128_block(acc, wave, lane, buf);
        x_rot[static_cast<size_t>(row) * 3072u + local_blk * 128u + tid] = __float2half(out_v);
        return;
    }

    const uint32_t r = blk - rot_blks;
    const half4_t* br4 = reinterpret_cast<const half4_t*>(eora_b + static_cast<size_t>(r) * 3072u);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t k = tid; k < 768u; k += 128u) {
        const float4 wf = load_half4_as_f4(br4[k]);
        for (uint32_t j = 0u; j < mc; ++j) {
            const float4 xv = reinterpret_cast<const float4*>(
                x + static_cast<size_t>(row_base + j) * 3072u)[k];
            acc[j] = fmaf(wf.x, xv.x, fmaf(wf.y, xv.y, fmaf(wf.z, xv.z, fmaf(wf.w, xv.w, acc[j]))));
        }
    }
    __shared__ float red[8][4];
    for (uint32_t j = 0u; j < mc; ++j) {
        const float ws = wave32_sum(acc[j]);
        if (lane == 0u) red[j][wave] = ws;
    }
    __syncthreads();
    if (tid < mc) {
        eora_t[static_cast<size_t>(row_base + tid) * 32u + r] =
            red[tid][0] + red[tid][1] + red[tid][2] + red[tid][3];
    }
}

// Fused R51-2304 (9 blocks) + 128-expert FP16 router matvec (16 blocks x 8 waves = 128 experts).
__global__ void __launch_bounds__(256) k_fv51_moe_r51_router(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    const float* __restrict__ q9,
    __half* __restrict__ x_rot,
    const half4_t* __restrict__ router_w_f16,
    float* __restrict__ router_logits,
    int rows) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (static_cast<int>(row) >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* xr = x + static_cast<size_t>(row) * 2304u;

    if (blk < 9u) {
        __shared__ float buf[8][32];
        x_rot[static_cast<size_t>(row) * 2304u + blk * 256u + tid] =
            r51_block_2304(xr, signs, q9, blk, tid, wave, lane, buf);
        return;
    }

    const uint32_t expert = (blk - 9u) * 8u + wave;
    const half4_t* wr4 = router_w_f16 + static_cast<size_t>(expert) * 576u;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    float acc = 0.0f;
    for (uint32_t k = lane; k < 576u; k += 32u) {
        acc += dot_half4_f32(xr4[k], wr4[k]);
    }
    acc = wave32_sum(acc);
    if (lane == 0u) {
        router_logits[static_cast<size_t>(row) * 128u + expert] = acc;
    }
}

// 8-row-batched R51-2304 + 128-expert FP16 router matvec (16 blocks x 8 waves).
// Reads 590 KB router_w_f16 ONCE per 8 rows instead of once per row (8x less bandwidth, bit-exact!).
__global__ void __launch_bounds__(256) k_fv51_moe_r51_router_8r(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    const float* __restrict__ q9,
    __half* __restrict__ x_rot,
    const half4_t* __restrict__ router_w_f16,
    float* __restrict__ router_logits,
    int rows, uint32_t g_rows_max) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 8u;
    if (static_cast<int>(row_base) >= rows) return;
    const uint32_t mc = min(8u, static_cast<uint32_t>(rows) - row_base);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rot_blks = 9u * g_rows_max;

    if (blk < rot_blks) {
        const uint32_t r_off = blk / 9u;
        if (r_off >= mc) return;
        const uint32_t row = row_base + r_off;
        const uint32_t sub = blk - r_off * 9u;
        __shared__ float buf[8][32];
        x_rot[static_cast<size_t>(row) * 2304u + sub * 256u + tid] =
            r51_block_2304(x + static_cast<size_t>(row) * 2304u, signs, q9, sub, tid, wave, lane, buf);
        return;
    }

    // 128-expert FP16 router across 64 blocks (2 experts/block = 4 waves = 128 threads/expert)!
    // 4x less latency per block vs 1 wave/expert + 8x less router_w_f16 bandwidth vs 1-row!
    const uint32_t sub_exp = tid >> 7;        // 0 or 1
    const uint32_t sub_tid = tid & 127u;      // 0..127
    const uint32_t sub_wave = sub_tid >> 5;   // 0..3
    const uint32_t expert = (blk - rot_blks) * 2u + sub_exp;
    const half4_t* wr4 = router_w_f16 + static_cast<size_t>(expert) * 576u;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t k = sub_tid; k < 576u; k += 128u) {
        const float4 wf = load_half4_as_f4(wr4[k]);
        for (uint32_t j = 0u; j < mc; ++j) {
            const float4 xv = reinterpret_cast<const float4*>(
                x + static_cast<size_t>(row_base + j) * 2304u)[k];
            acc[j] = fmaf(wf.x, xv.x, fmaf(wf.y, xv.y, fmaf(wf.z, xv.z, fmaf(wf.w, xv.w, acc[j]))));
        }
    }
    __shared__ float red[2][8][4];
    for (uint32_t j = 0u; j < mc; ++j) {
        const float ws = wave32_sum(acc[j]);
        if (lane == 0u) red[sub_exp][j][sub_wave] = ws;
    }
    __syncthreads();
    if (sub_tid < mc) {
        router_logits[static_cast<size_t>(row_base + sub_tid) * 128u + expert] =
            red[sub_exp][sub_tid][0] + red[sub_exp][sub_tid][1] +
            red[sub_exp][sub_tid][2] + red[sub_exp][sub_tid][3];
    }
}

// ============================================================================
// 3. NF4-g128 Linear & Fused Attention Q/OG/REL(+K/V) NF4
// ============================================================================

__global__ void __launch_bounds__(192) k_fv51_nf4_g128_1r(
    const uint4* __restrict__ pay,
    const __half* __restrict__ sc,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ out,
    const half4_t* __restrict__ eora_a,
    const float4* __restrict__ eora_t,
    const uint32_t* __restrict__ perm,
    int perm_offset,
    int rows, int in_cols, int out_cols, int out_stride) {
    const uint32_t row_blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (static_cast<int>(row) >= rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = static_cast<uint32_t>(in_cols) >> 7;
    const uint32_t g_per_w = groups / 6u;
    const half4_t* xr = x_rot + static_cast<size_t>(row) * (static_cast<size_t>(in_cols) >> 2);

    const float acc = nf4_g128_range_1r(pay, sc, xr, row_blk, lane, groups,
                                        wave * g_per_w, (wave + 1u) * g_per_w);

    __shared__ float red[6][32];
    red[wave][lane] = acc;
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = row_blk * 32u + lane;
        if (static_cast<int>(col) < out_cols) {
            float tot = red[0][lane] + red[1][lane] + red[2][lane] +
                        red[3][lane] + red[4][lane] + red[5][lane];
            if (eora_a != nullptr) tot += eora_a_dot(eora_a, eora_t, row_blk, lane, row);
            const uint32_t dst_col = perm ? perm[static_cast<uint32_t>(perm_offset) + col] : col;
            out[static_cast<size_t>(row) * static_cast<size_t>(out_stride) + dst_col] = tot;
        }
    }
}

__global__ void __launch_bounds__(192) k_fv51_nf4_g128_4r(
    const uint4* __restrict__ pay,
    const __half* __restrict__ sc,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ out,
    const half4_t* __restrict__ eora_a,
    const float4* __restrict__ eora_t,
    const uint32_t* __restrict__ perm,
    int perm_offset,
    int rows, int in_cols, int out_cols, int out_stride) {
    const uint32_t row_blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 4u;
    if (static_cast<int>(row_base) >= rows) return;

    const uint32_t last = static_cast<uint32_t>(rows - 1);
    const size_t x_stride = static_cast<size_t>(in_cols) >> 2;
    const half4_t* xr0 = x_rot + static_cast<size_t>(row_base) * x_stride;
    const half4_t* xr1 = x_rot + static_cast<size_t>(min(row_base + 1u, last)) * x_stride;
    const half4_t* xr2 = x_rot + static_cast<size_t>(min(row_base + 2u, last)) * x_stride;
    const half4_t* xr3 = x_rot + static_cast<size_t>(min(row_base + 3u, last)) * x_stride;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = static_cast<uint32_t>(in_cols) >> 7;
    const uint32_t g_per_w = groups / 6u;

    const float4 partial = nf4_g128_range_4r(pay, sc, xr0, xr1, xr2, xr3, row_blk, lane, groups,
                                             wave * g_per_w, (wave + 1u) * g_per_w);

    __shared__ float4 red[6][32];
    red[wave][lane] = partial;
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = row_blk * 32u + lane;
        if (static_cast<int>(col) < out_cols) {
            float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < 6u; ++w) {
                const float4 r = red[w][lane];
                tot.x += r.x; tot.y += r.y; tot.z += r.z; tot.w += r.w;
            }
            const uint32_t dst_col = perm ? perm[static_cast<uint32_t>(perm_offset) + col] : col;
            const float vals[4] = {tot.x, tot.y, tot.z, tot.w};
#pragma unroll
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                const uint32_t r = row_base + ri;
                if (static_cast<int>(r) < rows) {
                    float v = vals[ri];
                    if (eora_a != nullptr) v += eora_a_dot(eora_a, eora_t, row_blk, lane, r);
                    out[static_cast<size_t>(r) * static_cast<size_t>(out_stride) + dst_col] = v;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(192) k_fv51_nf4_g128_8r(
    const uint4* __restrict__ pay,
    const __half* __restrict__ sc,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ out,
    const half4_t* __restrict__ eora_a,
    const float4* __restrict__ eora_t,
    const uint32_t* __restrict__ perm,
    int perm_offset,
    int rows, int in_cols, int out_cols, int out_stride) {
    const uint32_t row_blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 8u;
    if (static_cast<int>(row_base) >= rows) return;

    const uint32_t last = static_cast<uint32_t>(rows - 1);
    const size_t x_stride = static_cast<size_t>(in_cols) >> 2;
    const half4_t* xr[8];
#pragma unroll
    for (uint32_t ri = 0u; ri < 8u; ++ri) {
        xr[ri] = x_rot + static_cast<size_t>(min(row_base + ri, last)) * x_stride;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = static_cast<uint32_t>(in_cols) >> 7;
    const uint32_t g_per_w = groups / 6u;

    float partial[8];
    nf4_g128_range_8r(pay, sc, xr, row_blk, lane, groups,
                      wave * g_per_w, (wave + 1u) * g_per_w, partial);

    __shared__ float red[6][8][32];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) red[wave][ri][lane] = partial[ri];
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = row_blk * 32u + lane;
        if (static_cast<int>(col) < out_cols) {
            const uint32_t dst_col = perm ? perm[static_cast<uint32_t>(perm_offset) + col] : col;
#pragma unroll
            for (uint32_t ri = 0u; ri < 8u; ++ri) {
                const uint32_t r = row_base + ri;
                if (static_cast<int>(r) >= rows) break;
                float v = red[0][ri][lane] + red[1][ri][lane] + red[2][ri][lane] +
                          red[3][ri][lane] + red[4][ri][lane] + red[5][ri][lane];
                if (eora_a != nullptr) v += eora_a_dot(eora_a, eora_t, row_blk, lane, r);
                out[static_cast<size_t>(r) * static_cast<size_t>(out_stride) + dst_col] = v;
            }
        }
    }
}

// Fused Attention Q (96) + OG (96) + REL (12) + optional NF4 K (32) + optional NF4 V (32)
// Grid: (204 + (inc_k?32:0) + (inc_v?32:0), rows_or_batches), Block: 192 (6 waves x 3 groups)
__global__ void __launch_bounds__(192) k_fv51_attn_qkv_nf4_1r(
    const uint4* __restrict__ q_pay, const __half* __restrict__ q_sc,
    const uint4* __restrict__ og_pay, const __half* __restrict__ og_sc,
    const uint4* __restrict__ rel_pay, const __half* __restrict__ rel_sc,
    const uint4* __restrict__ k_pay, const __half* __restrict__ k_sc,
    const uint4* __restrict__ v_pay, const __half* __restrict__ v_sc,
    const half4_t* __restrict__ q_eora_a, const float4* __restrict__ q_eora_t,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ q_out, float* __restrict__ og_out, float* __restrict__ rel_out,
    float* __restrict__ k_out, float* __restrict__ v_out,
    int rows, int include_kv, int k_slot, int v_slot) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (static_cast<int>(row) >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint4* pay;
    const __half* sc;
    uint32_t rb, kind;
    size_t slot_off = 0u;
    if (blk < 96u) {
        pay = q_pay; sc = q_sc; rb = blk; kind = 0u;
    } else if (blk < 192u) {
        pay = og_pay; sc = og_sc; rb = blk - 96u; kind = 1u;
    } else if (blk < 204u) {
        pay = rel_pay; sc = rel_sc; rb = blk - 192u; kind = 2u;
    } else {
        const bool inc_k = (include_kv & 1) != 0;
        if (inc_k && blk < 236u) {
            pay = k_pay; sc = k_sc; rb = blk - 204u; kind = 3u;
            slot_off = static_cast<size_t>(k_slot) * static_cast<size_t>(rows);
        } else {
            pay = v_pay; sc = v_sc; rb = blk - (inc_k ? 236u : 204u); kind = 4u;
            slot_off = static_cast<size_t>(v_slot) * static_cast<size_t>(rows);
        }
    }

    const half4_t* xr = x_rot + (slot_off + row) * 576u;
    const float partial = nf4_g128_range_1r(pay, sc, xr, rb, lane, 18u, wave * 3u, wave * 3u + 3u);
    __shared__ float red[6][32];
    red[wave][lane] = partial;
    __syncthreads();
    if (tid < 32u) {
        float tot = red[0][lane] + red[1][lane] + red[2][lane] +
                    red[3][lane] + red[4][lane] + red[5][lane];
        const uint32_t col = rb * 32u + lane;
        if (kind == 0u) {
            if (q_eora_a != nullptr) tot += eora_a_dot(q_eora_a, q_eora_t, rb, lane, row);
            q_out[static_cast<size_t>(row) * 3072u + col] = tot;
        } else if (kind == 1u) {
            og_out[static_cast<size_t>(row) * 3072u + col] = tot;
        } else if (kind == 2u) {
            rel_out[static_cast<size_t>(row) * 384u + col] = tot;
        } else if (kind == 3u) {
            k_out[static_cast<size_t>(row) * 1024u + col] = tot;
        } else {
            v_out[static_cast<size_t>(row) * 1024u + col] = tot;
        }
    }
}

__global__ void __launch_bounds__(192) k_fv51_attn_qkv_nf4_4r(
    const uint4* __restrict__ q_pay, const __half* __restrict__ q_sc,
    const uint4* __restrict__ og_pay, const __half* __restrict__ og_sc,
    const uint4* __restrict__ rel_pay, const __half* __restrict__ rel_sc,
    const uint4* __restrict__ k_pay, const __half* __restrict__ k_sc,
    const uint4* __restrict__ v_pay, const __half* __restrict__ v_sc,
    const half4_t* __restrict__ q_eora_a, const float4* __restrict__ q_eora_t,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ q_out, float* __restrict__ og_out, float* __restrict__ rel_out,
    float* __restrict__ k_out, float* __restrict__ v_out,
    int rows, int include_kv, int k_slot, int v_slot) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 4u;
    if (static_cast<int>(row_base) >= rows) return;
    const uint32_t last = static_cast<uint32_t>(rows - 1);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint4* pay;
    const __half* sc;
    uint32_t rb, kind;
    size_t slot_off = 0u;
    if (blk < 96u) {
        pay = q_pay; sc = q_sc; rb = blk; kind = 0u;
    } else if (blk < 192u) {
        pay = og_pay; sc = og_sc; rb = blk - 96u; kind = 1u;
    } else if (blk < 204u) {
        pay = rel_pay; sc = rel_sc; rb = blk - 192u; kind = 2u;
    } else {
        const bool inc_k = (include_kv & 1) != 0;
        if (inc_k && blk < 236u) {
            pay = k_pay; sc = k_sc; rb = blk - 204u; kind = 3u;
            slot_off = static_cast<size_t>(k_slot) * static_cast<size_t>(rows);
        } else {
            pay = v_pay; sc = v_sc; rb = blk - (inc_k ? 236u : 204u); kind = 4u;
            slot_off = static_cast<size_t>(v_slot) * static_cast<size_t>(rows);
        }
    }

    const float4 partial = nf4_g128_range_4r(
        pay, sc,
        x_rot + (slot_off + row_base) * 576u,
        x_rot + (slot_off + min(row_base + 1u, last)) * 576u,
        x_rot + (slot_off + min(row_base + 2u, last)) * 576u,
        x_rot + (slot_off + min(row_base + 3u, last)) * 576u,
        rb, lane, 18u, wave * 3u, wave * 3u + 3u);

    __shared__ float4 red[6][32];
    red[wave][lane] = partial;
    __syncthreads();
    if (tid < 32u) {
        float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t w = 0u; w < 6u; ++w) {
            const float4 r = red[w][lane];
            tot.x += r.x; tot.y += r.y; tot.z += r.z; tot.w += r.w;
        }
        const uint32_t col = rb * 32u + lane;
        const float vals[4] = {tot.x, tot.y, tot.z, tot.w};
#pragma unroll
        for (uint32_t ri = 0u; ri < 4u; ++ri) {
            const uint32_t r = row_base + ri;
            if (static_cast<int>(r) >= rows) break;
            float v = vals[ri];
            if (kind == 0u) {
                if (q_eora_a != nullptr) v += eora_a_dot(q_eora_a, q_eora_t, rb, lane, r);
                q_out[static_cast<size_t>(r) * 3072u + col] = v;
            } else if (kind == 1u) {
                og_out[static_cast<size_t>(r) * 3072u + col] = v;
            } else if (kind == 2u) {
                rel_out[static_cast<size_t>(r) * 384u + col] = v;
            } else if (kind == 3u) {
                k_out[static_cast<size_t>(r) * 1024u + col] = v;
            } else {
                v_out[static_cast<size_t>(r) * 1024u + col] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(192) k_fv51_attn_qkv_nf4_8r(
    const uint4* __restrict__ q_pay, const __half* __restrict__ q_sc,
    const uint4* __restrict__ og_pay, const __half* __restrict__ og_sc,
    const uint4* __restrict__ rel_pay, const __half* __restrict__ rel_sc,
    const uint4* __restrict__ k_pay, const __half* __restrict__ k_sc,
    const uint4* __restrict__ v_pay, const __half* __restrict__ v_sc,
    const half4_t* __restrict__ q_eora_a, const float4* __restrict__ q_eora_t,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ q_out, float* __restrict__ og_out, float* __restrict__ rel_out,
    float* __restrict__ k_out, float* __restrict__ v_out,
    int rows, int include_kv, int k_slot, int v_slot) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 8u;
    if (static_cast<int>(row_base) >= rows) return;
    const uint32_t last = static_cast<uint32_t>(rows - 1);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint4* pay;
    const __half* sc;
    uint32_t rb, kind;
    size_t slot_off = 0u;
    if (blk < 96u) {
        pay = q_pay; sc = q_sc; rb = blk; kind = 0u;
    } else if (blk < 192u) {
        pay = og_pay; sc = og_sc; rb = blk - 96u; kind = 1u;
    } else if (blk < 204u) {
        pay = rel_pay; sc = rel_sc; rb = blk - 192u; kind = 2u;
    } else {
        const bool inc_k = (include_kv & 1) != 0;
        if (inc_k && blk < 236u) {
            pay = k_pay; sc = k_sc; rb = blk - 204u; kind = 3u;
            slot_off = static_cast<size_t>(k_slot) * static_cast<size_t>(rows);
        } else {
            pay = v_pay; sc = v_sc; rb = blk - (inc_k ? 236u : 204u); kind = 4u;
            slot_off = static_cast<size_t>(v_slot) * static_cast<size_t>(rows);
        }
    }

    const half4_t* xr[8];
#pragma unroll
    for (uint32_t ri = 0u; ri < 8u; ++ri) {
        xr[ri] = x_rot + (slot_off + min(row_base + ri, last)) * 576u;
    }
    float partial[8];
    nf4_g128_range_8r(pay, sc, xr, rb, lane, 18u, wave * 3u, wave * 3u + 3u, partial);

    __shared__ float red[6][8][32];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) red[wave][ri][lane] = partial[ri];
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = rb * 32u + lane;
#pragma unroll
        for (uint32_t ri = 0u; ri < 8u; ++ri) {
            const uint32_t r = row_base + ri;
            if (static_cast<int>(r) >= rows) break;
            float v = red[0][ri][lane] + red[1][ri][lane] + red[2][ri][lane] +
                      red[3][ri][lane] + red[4][ri][lane] + red[5][ri][lane];
            if (kind == 0u) {
                if (q_eora_a != nullptr) v += eora_a_dot(q_eora_a, q_eora_t, rb, lane, r);
                q_out[static_cast<size_t>(r) * 3072u + col] = v;
            } else if (kind == 1u) {
                og_out[static_cast<size_t>(r) * 3072u + col] = v;
            } else if (kind == 2u) {
                rel_out[static_cast<size_t>(r) * 384u + col] = v;
            } else if (kind == 3u) {
                k_out[static_cast<size_t>(r) * 1024u + col] = v;
            } else {
                v_out[static_cast<size_t>(r) * 1024u + col] = v;
            }
        }
    }
}

// ============================================================================
// 4. NF5-g64 Linear & Fused Attention K/V NF5
// ============================================================================

__global__ void __launch_bounds__(192, 4) k_fv51_nf5_g64_1r(
    const uint8_t* __restrict__ pay,
    const __half* __restrict__ sc,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ out,
    int rows, int in_cols, int out_cols, int out_stride) {
    const uint32_t row_blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (static_cast<int>(row) >= rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = static_cast<uint32_t>(in_cols) >> 6;
    const uint32_t g_per_w = groups / 6u;
    const half4_t* xr = x_rot + static_cast<size_t>(row) * (static_cast<size_t>(in_cols) >> 2);

    const float acc = nf5_g64_range_1r(pay, sc, xr, row_blk, lane, groups,
                                       wave * g_per_w, (wave + 1u) * g_per_w);

    __shared__ float red[6][32];
    red[wave][lane] = acc;
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = row_blk * 32u + lane;
        if (static_cast<int>(col) < out_cols) {
            out[static_cast<size_t>(row) * static_cast<size_t>(out_stride) + col] =
                red[0][lane] + red[1][lane] + red[2][lane] +
                red[3][lane] + red[4][lane] + red[5][lane];
        }
    }
}

__global__ void __launch_bounds__(192) k_fv51_nf5_g64_4r(
    const uint8_t* __restrict__ pay,
    const __half* __restrict__ sc,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ out,
    int rows, int in_cols, int out_cols, int out_stride) {
    const uint32_t row_blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 4u;
    if (static_cast<int>(row_base) >= rows) return;

    const uint32_t last = static_cast<uint32_t>(rows - 1);
    const size_t x_stride = static_cast<size_t>(in_cols) >> 2;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = static_cast<uint32_t>(in_cols) >> 6;
    const uint32_t g_per_w = groups / 6u;

    const float4 partial = nf5_g64_range_4r(
        pay, sc,
        x_rot + static_cast<size_t>(row_base) * x_stride,
        x_rot + static_cast<size_t>(min(row_base + 1u, last)) * x_stride,
        x_rot + static_cast<size_t>(min(row_base + 2u, last)) * x_stride,
        x_rot + static_cast<size_t>(min(row_base + 3u, last)) * x_stride,
        row_blk, lane, groups, wave * g_per_w, (wave + 1u) * g_per_w);

    __shared__ float4 red[6][32];
    red[wave][lane] = partial;
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = row_blk * 32u + lane;
        if (static_cast<int>(col) < out_cols) {
            float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < 6u; ++w) {
                const float4 r = red[w][lane];
                tot.x += r.x; tot.y += r.y; tot.z += r.z; tot.w += r.w;
            }
            out[static_cast<size_t>(row_base + 0u) * static_cast<size_t>(out_stride) + col] = tot.x;
            if (static_cast<int>(row_base + 1u) < rows)
                out[static_cast<size_t>(row_base + 1u) * static_cast<size_t>(out_stride) + col] = tot.y;
            if (static_cast<int>(row_base + 2u) < rows)
                out[static_cast<size_t>(row_base + 2u) * static_cast<size_t>(out_stride) + col] = tot.z;
            if (static_cast<int>(row_base + 3u) < rows)
                out[static_cast<size_t>(row_base + 3u) * static_cast<size_t>(out_stride) + col] = tot.w;
        }
    }
}

__global__ void __launch_bounds__(192) k_fv51_nf5_g64_8r(
    const uint8_t* __restrict__ pay,
    const __half* __restrict__ sc,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ out,
    int rows, int in_cols, int out_cols, int out_stride) {
    const uint32_t row_blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 8u;
    if (static_cast<int>(row_base) >= rows) return;

    const uint32_t last = static_cast<uint32_t>(rows - 1);
    const size_t x_stride = static_cast<size_t>(in_cols) >> 2;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = static_cast<uint32_t>(in_cols) >> 6;
    const uint32_t g_per_w = groups / 6u;

    const half4_t* xr[8];
#pragma unroll
    for (uint32_t ri = 0u; ri < 8u; ++ri) {
        xr[ri] = x_rot + static_cast<size_t>(min(row_base + ri, last)) * x_stride;
    }
    float partial[8];
    nf5_g64_range_8r(pay, sc, xr, row_blk, lane, groups,
                     wave * g_per_w, (wave + 1u) * g_per_w, partial);

    __shared__ float red[6][8][32];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) red[wave][ri][lane] = partial[ri];
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = row_blk * 32u + lane;
        if (static_cast<int>(col) < out_cols) {
#pragma unroll
            for (uint32_t ri = 0u; ri < 8u; ++ri) {
                const uint32_t r = row_base + ri;
                if (static_cast<int>(r) >= rows) break;
                const float v = red[0][ri][lane] + red[1][ri][lane] + red[2][ri][lane] +
                                red[3][ri][lane] + red[4][ri][lane] + red[5][ri][lane];
                out[static_cast<size_t>(r) * static_cast<size_t>(out_stride) + col] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(192, 4) k_fv51_attn_kv_nf5_1r(
    const uint8_t* __restrict__ k_pay, const __half* __restrict__ k_sc,
    const uint8_t* __restrict__ v_pay, const __half* __restrict__ v_sc,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ k_out, float* __restrict__ v_out,
    int rows, int do_k, int k_slot, int v_slot) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (static_cast<int>(row) >= rows) return;
    const bool is_v = (do_k == 0) || (blk >= 32u);
    const uint32_t rb = (do_k != 0 && is_v) ? (blk - 32u) : blk;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const size_t slot_off = static_cast<size_t>(is_v ? v_slot : k_slot) * static_cast<size_t>(rows);
    const half4_t* xr = x_rot + (slot_off + row) * 576u;

    const float acc = nf5_g64_range_1r(is_v ? v_pay : k_pay, is_v ? v_sc : k_sc,
                                       xr, rb, lane, 36u, wave * 6u, wave * 6u + 6u);
    __shared__ float red[6][32];
    red[wave][lane] = acc;
    __syncthreads();
    if (tid < 32u) {
        const float tot = red[0][lane] + red[1][lane] + red[2][lane] +
                          red[3][lane] + red[4][lane] + red[5][lane];
        const uint32_t col = rb * 32u + lane;
        (is_v ? v_out : k_out)[static_cast<size_t>(row) * 1024u + col] = tot;
    }
}

__global__ void __launch_bounds__(192) k_fv51_attn_kv_nf5_4r(
    const uint8_t* __restrict__ k_pay, const __half* __restrict__ k_sc,
    const uint8_t* __restrict__ v_pay, const __half* __restrict__ v_sc,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ k_out, float* __restrict__ v_out,
    int rows, int do_k, int k_slot, int v_slot) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 4u;
    if (static_cast<int>(row_base) >= rows) return;
    const uint32_t last = static_cast<uint32_t>(rows - 1);
    const bool is_v = (do_k == 0) || (blk >= 32u);
    const uint32_t rb = (do_k != 0 && is_v) ? (blk - 32u) : blk;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const size_t slot_off = static_cast<size_t>(is_v ? v_slot : k_slot) * static_cast<size_t>(rows);

    const float4 partial = nf5_g64_range_4r(
        is_v ? v_pay : k_pay, is_v ? v_sc : k_sc,
        x_rot + (slot_off + row_base) * 576u,
        x_rot + (slot_off + min(row_base + 1u, last)) * 576u,
        x_rot + (slot_off + min(row_base + 2u, last)) * 576u,
        x_rot + (slot_off + min(row_base + 3u, last)) * 576u,
        rb, lane, 36u, wave * 6u, wave * 6u + 6u);

    __shared__ float4 red[6][32];
    red[wave][lane] = partial;
    __syncthreads();
    if (tid < 32u) {
        float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (uint32_t w = 0u; w < 6u; ++w) {
            const float4 r = red[w][lane];
            tot.x += r.x; tot.y += r.y; tot.z += r.z; tot.w += r.w;
        }
        const uint32_t col = rb * 32u + lane;
        float* dst = is_v ? v_out : k_out;
        dst[static_cast<size_t>(row_base + 0u) * 1024u + col] = tot.x;
        if (static_cast<int>(row_base + 1u) < rows)
            dst[static_cast<size_t>(row_base + 1u) * 1024u + col] = tot.y;
        if (static_cast<int>(row_base + 2u) < rows)
            dst[static_cast<size_t>(row_base + 2u) * 1024u + col] = tot.z;
        if (static_cast<int>(row_base + 3u) < rows)
            dst[static_cast<size_t>(row_base + 3u) * 1024u + col] = tot.w;
    }
}

__global__ void __launch_bounds__(192) k_fv51_attn_kv_nf5_8r(
    const uint8_t* __restrict__ k_pay, const __half* __restrict__ k_sc,
    const uint8_t* __restrict__ v_pay, const __half* __restrict__ v_sc,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ k_out, float* __restrict__ v_out,
    int rows, int do_k, int k_slot, int v_slot) {
    const uint32_t blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 8u;
    if (static_cast<int>(row_base) >= rows) return;
    const uint32_t last = static_cast<uint32_t>(rows - 1);
    const bool is_v = (do_k == 0) || (blk >= 32u);
    const uint32_t rb = (do_k != 0 && is_v) ? (blk - 32u) : blk;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const size_t slot_off = static_cast<size_t>(is_v ? v_slot : k_slot) * static_cast<size_t>(rows);

    const half4_t* xr[8];
#pragma unroll
    for (uint32_t ri = 0u; ri < 8u; ++ri) {
        xr[ri] = x_rot + (slot_off + min(row_base + ri, last)) * 576u;
    }
    float partial[8];
    nf5_g64_range_8r(is_v ? v_pay : k_pay, is_v ? v_sc : k_sc,
                     xr, rb, lane, 36u, wave * 6u, wave * 6u + 6u, partial);

    __shared__ float red[6][8][32];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) red[wave][ri][lane] = partial[ri];
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = rb * 32u + lane;
        float* dst = is_v ? v_out : k_out;
#pragma unroll
        for (uint32_t ri = 0u; ri < 8u; ++ri) {
            const uint32_t r = row_base + ri;
            if (static_cast<int>(r) >= rows) break;
            dst[static_cast<size_t>(r) * 1024u + col] =
                red[0][ri][lane] + red[1][ri][lane] + red[2][ri][lane] +
                red[3][ri][lane] + red[4][ri][lane] + red[5][ri][lane];
        }
    }
}

// ============================================================================
// 5. NF3-g128 Linear (LM Head Tier 2, packed __half2, 1-row & 4-row batched)
// ============================================================================

__global__ void __launch_bounds__(192, 4) k_fv51_nf3_g128_1r(
    const uint8_t* __restrict__ pay,
    const __half* __restrict__ sc,
    const half4_t* __restrict__ x_rot,
    const uint32_t* __restrict__ perm,
    int perm_offset,
    float* __restrict__ out,
    int rows, int in_cols, int out_cols, int out_stride) {
    const uint32_t row_blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (static_cast<int>(row) >= rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = static_cast<uint32_t>(in_cols) >> 7;
    const uint32_t g_per_w = groups / 6u;
    const uint32_t g0 = wave * g_per_w;
    const uint32_t g1 = g0 + g_per_w;
    const uint4* xp = uniform_ptr_u4(x_rot + static_cast<size_t>(row) * (static_cast<size_t>(in_cols) >> 2));

    float acc = 0.0f;
    for (uint32_t g = g0; g < g1; ++g) {
        const size_t idx_g = static_cast<size_t>(row_blk) * groups + g;
        const float scale = __half2float(sc[idx_g * 32u + lane]);
        const uint8_t* gp = pay + idx_g * 1536u;
        const uint4 lo0 = reinterpret_cast<const uint4*>(gp)[lane];
        const uint4 lo1 = reinterpret_cast<const uint4*>(gp + 512u)[lane];
        const uint4 hi = reinterpret_cast<const uint4*>(gp + 1024u)[lane];
        const uint32_t lo_w[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
        const uint32_t hi_w[4] = {hi.x, hi.y, hi.z, hi.w};
        float gacc = 0.0f;
        const uint32_t xb4 = g * 16u;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t hw = hi_w[k >> 1] >> ((k & 1u) * 16u);
            __half2 w[8];
            nf3_decode16_h2(lo_w[k], hw, w);
            const uint32_t xk4 = xb4 + k * 2u;
            const uint4 x01 = xp[xk4];
            const uint4 x23 = xp[xk4 + 1u];
            gacc = dot2_f32_f16(u32_to_h2(x01.x), w[0], gacc); gacc = dot2_f32_f16(u32_to_h2(x01.y), w[1], gacc);
            gacc = dot2_f32_f16(u32_to_h2(x01.z), w[2], gacc); gacc = dot2_f32_f16(u32_to_h2(x01.w), w[3], gacc);
            gacc = dot2_f32_f16(u32_to_h2(x23.x), w[4], gacc); gacc = dot2_f32_f16(u32_to_h2(x23.y), w[5], gacc);
            gacc = dot2_f32_f16(u32_to_h2(x23.z), w[6], gacc); gacc = dot2_f32_f16(u32_to_h2(x23.w), w[7], gacc);
        }
        acc = fmaf(gacc, scale, acc);
    }

    __shared__ float red[6][32];
    red[wave][lane] = acc;
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = row_blk * 32u + lane;
        if (static_cast<int>(col) < out_cols) {
            const float tot = red[0][lane] + red[1][lane] + red[2][lane] +
                              red[3][lane] + red[4][lane] + red[5][lane];
            const uint32_t dst_col = perm ? perm[static_cast<uint32_t>(perm_offset) + col] : col;
            out[static_cast<size_t>(row) * static_cast<size_t>(out_stride) + dst_col] = tot;
        }
    }
}

__global__ void __launch_bounds__(192) k_fv51_nf3_g128_4r(
    const uint8_t* __restrict__ pay,
    const __half* __restrict__ sc,
    const half4_t* __restrict__ x_rot,
    const uint32_t* __restrict__ perm,
    int perm_offset,
    float* __restrict__ out,
    int rows, int in_cols, int out_cols, int out_stride) {
    const uint32_t row_blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 4u;
    if (static_cast<int>(row_base) >= rows) return;

    const uint32_t last = static_cast<uint32_t>(rows - 1);
    const size_t x_stride = static_cast<size_t>(in_cols) >> 2;
    const uint4* xp0 = uniform_ptr_u4(x_rot + static_cast<size_t>(row_base) * x_stride);
    const uint4* xp1 = uniform_ptr_u4(x_rot + static_cast<size_t>(min(row_base + 1u, last)) * x_stride);
    const uint4* xp2 = uniform_ptr_u4(x_rot + static_cast<size_t>(min(row_base + 2u, last)) * x_stride);
    const uint4* xp3 = uniform_ptr_u4(x_rot + static_cast<size_t>(min(row_base + 3u, last)) * x_stride);

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = static_cast<uint32_t>(in_cols) >> 7;
    const uint32_t g_per_w = groups / 6u;
    const uint32_t g0 = wave * g_per_w;
    const uint32_t g1 = g0 + g_per_w;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t g = g0; g < g1; ++g) {
        const size_t idx_g = static_cast<size_t>(row_blk) * groups + g;
        const float scale = __half2float(sc[idx_g * 32u + lane]);
        const uint8_t* gp = pay + idx_g * 1536u;
        const uint4 lo0 = reinterpret_cast<const uint4*>(gp)[lane];
        const uint4 lo1 = reinterpret_cast<const uint4*>(gp + 512u)[lane];
        const uint4 hi = reinterpret_cast<const uint4*>(gp + 1024u)[lane];
        const uint32_t lo_w[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
        const uint32_t hi_w[4] = {hi.x, hi.y, hi.z, hi.w};
        float g0v = 0.0f, g1v = 0.0f, g2v = 0.0f, g3v = 0.0f;
        const uint32_t xb4 = g * 16u;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t hw = hi_w[k >> 1] >> ((k & 1u) * 16u);
            __half2 w[8];
            nf3_decode16_h2(lo_w[k], hw, w);
            const uint32_t xk4 = xb4 + k * 2u;
#pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                const uint4 x0 = xp0[xk4 + q], x1 = xp1[xk4 + q], x2 = xp2[xk4 + q], x3 = xp3[xk4 + q];
                const __half2 w0 = w[q * 4u + 0u], w1 = w[q * 4u + 1u], w2 = w[q * 4u + 2u], w3 = w[q * 4u + 3u];
                g0v = dot2_f32_f16(u32_to_h2(x0.x), w0, g0v); g0v = dot2_f32_f16(u32_to_h2(x0.y), w1, g0v);
                g0v = dot2_f32_f16(u32_to_h2(x0.z), w2, g0v); g0v = dot2_f32_f16(u32_to_h2(x0.w), w3, g0v);
                g1v = dot2_f32_f16(u32_to_h2(x1.x), w0, g1v); g1v = dot2_f32_f16(u32_to_h2(x1.y), w1, g1v);
                g1v = dot2_f32_f16(u32_to_h2(x1.z), w2, g1v); g1v = dot2_f32_f16(u32_to_h2(x1.w), w3, g1v);
                g2v = dot2_f32_f16(u32_to_h2(x2.x), w0, g2v); g2v = dot2_f32_f16(u32_to_h2(x2.y), w1, g2v);
                g2v = dot2_f32_f16(u32_to_h2(x2.z), w2, g2v); g2v = dot2_f32_f16(u32_to_h2(x2.w), w3, g2v);
                g3v = dot2_f32_f16(u32_to_h2(x3.x), w0, g3v); g3v = dot2_f32_f16(u32_to_h2(x3.y), w1, g3v);
                g3v = dot2_f32_f16(u32_to_h2(x3.z), w2, g3v); g3v = dot2_f32_f16(u32_to_h2(x3.w), w3, g3v);
            }
        }
        acc0 = fmaf(g0v, scale, acc0);
        acc1 = fmaf(g1v, scale, acc1);
        acc2 = fmaf(g2v, scale, acc2);
        acc3 = fmaf(g3v, scale, acc3);
    }

    __shared__ float4 red[6][32];
    red[wave][lane] = make_float4(acc0, acc1, acc2, acc3);
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = row_blk * 32u + lane;
        if (static_cast<int>(col) < out_cols) {
            float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (uint32_t w = 0u; w < 6u; ++w) {
                const float4 r = red[w][lane];
                tot.x += r.x; tot.y += r.y; tot.z += r.z; tot.w += r.w;
            }
            const uint32_t dst_col = perm ? perm[static_cast<uint32_t>(perm_offset) + col] : col;
            out[static_cast<size_t>(row_base + 0u) * static_cast<size_t>(out_stride) + dst_col] = tot.x;
            if (static_cast<int>(row_base + 1u) < rows)
                out[static_cast<size_t>(row_base + 1u) * static_cast<size_t>(out_stride) + dst_col] = tot.y;
            if (static_cast<int>(row_base + 2u) < rows)
                out[static_cast<size_t>(row_base + 2u) * static_cast<size_t>(out_stride) + dst_col] = tot.z;
            if (static_cast<int>(row_base + 3u) < rows)
                out[static_cast<size_t>(row_base + 3u) * static_cast<size_t>(out_stride) + dst_col] = tot.w;
        }
    }
}

__global__ void __launch_bounds__(192) k_fv51_nf3_g128_8r(
    const uint8_t* __restrict__ pay,
    const __half* __restrict__ sc,
    const half4_t* __restrict__ x_rot,
    const uint32_t* __restrict__ perm,
    int perm_offset,
    float* __restrict__ out,
    int rows, int in_cols, int out_cols, int out_stride) {
    const uint32_t row_blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 8u;
    if (static_cast<int>(row_base) >= rows) return;

    const uint32_t last = static_cast<uint32_t>(rows - 1);
    const size_t x_stride = static_cast<size_t>(in_cols) >> 2;
    const uint4* xp[8];
#pragma unroll
    for (uint32_t ri = 0u; ri < 8u; ++ri) {
        xp[ri] = uniform_ptr_u4(x_rot + static_cast<size_t>(min(row_base + ri, last)) * x_stride);
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = static_cast<uint32_t>(in_cols) >> 7;
    const uint32_t g_per_w = groups / 6u;
    const uint32_t g0 = wave * g_per_w;
    const uint32_t g1 = g0 + g_per_w;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t g = g0; g < g1; ++g) {
        const size_t idx_g = static_cast<size_t>(row_blk) * groups + g;
        const float scale = __half2float(sc[idx_g * 32u + lane]);
        const uint8_t* gp = pay + idx_g * 1536u;
        const uint4 lo0 = reinterpret_cast<const uint4*>(gp)[lane];
        const uint4 lo1 = reinterpret_cast<const uint4*>(gp + 512u)[lane];
        const uint4 hi = reinterpret_cast<const uint4*>(gp + 1024u)[lane];
        const uint32_t lo_w[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
        const uint32_t hi_w[4] = {hi.x, hi.y, hi.z, hi.w};
        float gv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t xb4 = g * 16u;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t hw = hi_w[k >> 1] >> ((k & 1u) * 16u);
            __half2 w[8];
            nf3_decode16_h2(lo_w[k], hw, w);
            const uint32_t xk4 = xb4 + k * 2u;
#pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                const __half2 w0 = w[q * 4u + 0u], w1 = w[q * 4u + 1u], w2 = w[q * 4u + 2u], w3 = w[q * 4u + 3u];
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const uint4 xv = xp[m][xk4 + q];
                    float a = gv[m];
                    a = dot2_f32_f16(u32_to_h2(xv.x), w0, a);
                    a = dot2_f32_f16(u32_to_h2(xv.y), w1, a);
                    a = dot2_f32_f16(u32_to_h2(xv.z), w2, a);
                    gv[m] = dot2_f32_f16(u32_to_h2(xv.w), w3, a);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) acc[m] = fmaf(gv[m], scale, acc[m]);
    }

    __shared__ float red[6][8][32];
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) red[wave][ri][lane] = acc[ri];
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = row_blk * 32u + lane;
        if (static_cast<int>(col) < out_cols) {
            const uint32_t dst_col = perm ? perm[static_cast<uint32_t>(perm_offset) + col] : col;
#pragma unroll
            for (uint32_t ri = 0u; ri < 8u; ++ri) {
                const uint32_t r = row_base + ri;
                if (static_cast<int>(r) >= rows) break;
                out[static_cast<size_t>(r) * static_cast<size_t>(out_stride) + dst_col] =
                    red[0][ri][lane] + red[1][ri][lane] + red[2][ri][lane] +
                    red[3][ri][lane] + red[4][ri][lane] + red[5][ri][lane];
            }
        }
    }
}

// ============================================================================
// 6. LM Head Tier 0 (FP16 unrotated + zero padding), Tier 3 (Trellis r=8), & Tail Mask
// ============================================================================

__global__ void __launch_bounds__(256) k_fv51_lmhead_t0(
    const half4_t* __restrict__ t0_w,
    const float4* __restrict__ x_unrot,
    const uint32_t* __restrict__ perm,
    int perm_offset,
    float* __restrict__ logits,
    int rows, int tier_rows, int vocab_unpadded, int vocab_padded) {
    const uint32_t i = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (static_cast<int>(row) >= rows || static_cast<int>(i) >= tier_rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const half4_t* wr = t0_w + static_cast<size_t>(i) * 576u;
    const float4* xr = x_unrot + static_cast<size_t>(row) * 576u;
    float acc = 0.0f;
    for (uint32_t k = tid; k < 576u; k += 256u) {
        acc += dot_half4_f32(xr[k], wr[k]);
    }
    acc = wave32_sum(acc);
    __shared__ float red[8];
    if (lane == 0u) red[wave] = acc;
    __syncthreads();
    if (tid == 0u) {
        const float sum = red[0] + red[1] + red[2] + red[3] +
                          red[4] + red[5] + red[6] + red[7];
        const uint32_t tok =
            perm ? perm[static_cast<uint32_t>(perm_offset) + i]
                 : (static_cast<uint32_t>(perm_offset) + i);
        logits[static_cast<size_t>(row) * static_cast<size_t>(vocab_padded) + tok] = sum;
    }
    if (i == 0u && perm != nullptr) {
        for (int c = vocab_unpadded + static_cast<int>(tid); c < vocab_padded; c += 256) {
            logits[static_cast<size_t>(row) * static_cast<size_t>(vocab_padded) + c] = 0.0f;
        }
    }
}

__global__ void __launch_bounds__(128) k_fv51_lmhead_t3_1r(
    const uint8_t* __restrict__ pay,
    const __half* __restrict__ al,
    const half4_t* __restrict__ x_rot,
    const half4_t* __restrict__ vocab_cb128k,
    const uint32_t* __restrict__ perm,
    int perm_offset,
    float* __restrict__ logits,
    int rows, int tier_rows, int vocab_padded) {
    const uint32_t row_blk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (static_cast<int>(row) >= rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint64_t sh_lut[1024];
    load_lut1024_lds<128>(vocab_cb128k, sh_lut, tid);
    const size_t chunk_idx = static_cast<size_t>(row_blk) * 4u + wave;
    const uint8_t* chunk = pay + chunk_idx * 4608u;
    const half4_t* x_chunk = x_rot + static_cast<size_t>(row) * 576u + wave * 144u;

    const float partial = trellis_chunk_576_1r(chunk, 8u, lane, x_chunk, sh_lut);
    __shared__ float red[4][32];
    red[wave][lane] = partial;
    __syncthreads();
    if (tid < 32u) {
        const uint32_t i = row_blk * 32u + lane;
        if (static_cast<int>(i) < tier_rows) {
            const float scale = __half2float(al[i]) * kTrellisScale;
            const float sum = (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]) * scale;
            const uint32_t tok = perm[static_cast<uint32_t>(perm_offset) + i];
            logits[static_cast<size_t>(row) * static_cast<size_t>(vocab_padded) + tok] = sum;
        }
    }
}

// Register-lean R=8 Trellis chunk dot for 4 or 8 contiguous rows (zero VGPR spill!).
// Evaluates one 4-element state at a time so LLVM never hoists 32 half4 loads simultaneously.
template <int M>
__device__ __forceinline__ void trellis_chunk_576_r8_contig(
    const uint8_t* __restrict__ chunk,
    uint32_t lane,
    const half4_t* __restrict__ x_base,
    uint32_t rem_rows, // valid rows in [1..M]
    const uint64_t* __restrict__ sh_lut,
    float acc[M]) {
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    const uint4* p = reinterpret_cast<const uint4*>(chunk);
    uint32_t prev = p[256u + lane].w;

    auto step1 = [&](uint16_t s, uint32_t col) __attribute__((always_inline)) {
        const half4_t w = trellis_load_lds(s, sh_lut);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint32_t rm = (static_cast<uint32_t>(m) < rem_rows) ? static_cast<uint32_t>(m) : (rem_rows - 1u);
            acc[m] = dot4_f32_h4(w, x_base[static_cast<size_t>(rm) * 576u + col], acc[m]);
        }
    };

    for (uint32_t g = 0u; g < 9u; ++g) {
        const uint4 v = p[g * 32u + lane];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma nounroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t cur = words[j];
            const uint32_t base = g * 16u + j * 4u;
            step1(static_cast<uint16_t>(fshl32(prev, cur, 8u)), base + 0u);
            step1(static_cast<uint16_t>(cur >> 16),             base + 1u);
            step1(static_cast<uint16_t>(cur >> 8),              base + 2u);
            step1(static_cast<uint16_t>(cur),                   base + 3u);
            prev = cur;
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_fv51_lmhead_t3_4r(
    const uint8_t* __restrict__ pay,
    const __half* __restrict__ al,
    const half4_t* __restrict__ x_rot,
    const half4_t* __restrict__ vocab_cb128k,
    const uint32_t* __restrict__ perm,
    int perm_offset,
    float* __restrict__ logits,
    int rows, int tier_rows, int vocab_padded) {
    const uint32_t row_blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 4u;
    if (static_cast<int>(row_base) >= rows) return;

    const uint32_t rem = min(4u, static_cast<uint32_t>(rows) - row_base);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint64_t sh_lut[1024];
    load_lut1024_lds<128>(vocab_cb128k, sh_lut, tid);
    const size_t chunk_idx = static_cast<size_t>(row_blk) * 4u + wave;
    const uint8_t* chunk = pay + chunk_idx * 4608u;
    const half4_t* x_base = x_rot + static_cast<size_t>(row_base) * 576u + static_cast<size_t>(wave) * 144u;

    float p[4];
    trellis_chunk_576_r8_contig<4>(chunk, lane, x_base, rem, sh_lut, p);

    __shared__ float4 red[4][32];
    red[wave][lane] = make_float4(p[0], p[1], p[2], p[3]);
    __syncthreads();
    if (tid < 32u) {
        const uint32_t i = row_blk * 32u + lane;
        if (static_cast<int>(i) < tier_rows) {
            const float scale = __half2float(al[i]) * kTrellisScale;
            const float4 s0 = red[0][lane], s1 = red[1][lane], s2 = red[2][lane], s3 = red[3][lane];
            const uint32_t tok = perm[static_cast<uint32_t>(perm_offset) + i];
            logits[static_cast<size_t>(row_base + 0u) * static_cast<size_t>(vocab_padded) + tok] =
                (s0.x + s1.x + s2.x + s3.x) * scale;
            if (static_cast<int>(row_base + 1u) < rows)
                logits[static_cast<size_t>(row_base + 1u) * static_cast<size_t>(vocab_padded) + tok] =
                    (s0.y + s1.y + s2.y + s3.y) * scale;
            if (static_cast<int>(row_base + 2u) < rows)
                logits[static_cast<size_t>(row_base + 2u) * static_cast<size_t>(vocab_padded) + tok] =
                    (s0.z + s1.z + s2.z + s3.z) * scale;
            if (static_cast<int>(row_base + 3u) < rows)
                logits[static_cast<size_t>(row_base + 3u) * static_cast<size_t>(vocab_padded) + tok] =
                    (s0.w + s1.w + s2.w + s3.w) * scale;
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_fv51_lmhead_t3_8r(
    const uint8_t* __restrict__ pay,
    const __half* __restrict__ al,
    const half4_t* __restrict__ x_rot,
    const half4_t* __restrict__ vocab_cb128k,
    const uint32_t* __restrict__ perm,
    int perm_offset,
    float* __restrict__ logits,
    int rows, int tier_rows, int vocab_padded) {
    const uint32_t row_blk = blockIdx.x;
    const uint32_t row_base = blockIdx.y * 8u;
    if (static_cast<int>(row_base) >= rows) return;

    const uint32_t rem = min(8u, static_cast<uint32_t>(rows) - row_base);
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint64_t sh_lut[1024];
    load_lut1024_lds<128>(vocab_cb128k, sh_lut, tid);
    const size_t chunk_idx = static_cast<size_t>(row_blk) * 4u + wave;
    const uint8_t* chunk = pay + chunk_idx * 4608u;
    const half4_t* x_base = x_rot + static_cast<size_t>(row_base) * 576u + static_cast<size_t>(wave) * 144u;

    float p[8];
    trellis_chunk_576_r8_contig<8>(chunk, lane, x_base, rem, sh_lut, p);

    __shared__ float red[4][8][32];
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) red[wave][k][lane] = p[k];
    __syncthreads();
    if (tid < 32u) {
        const uint32_t i = row_blk * 32u + lane;
        if (static_cast<int>(i) < tier_rows) {
            const float scale = __half2float(al[i]) * kTrellisScale;
            const uint32_t tok = perm[static_cast<uint32_t>(perm_offset) + i];
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t r = row_base + k;
                if (static_cast<int>(r) < rows) {
                    const float sum = (red[0][k][lane] + red[1][k][lane] +
                                       red[2][k][lane] + red[3][k][lane]) * scale;
                    logits[static_cast<size_t>(r) * static_cast<size_t>(vocab_padded) + tok] = sum;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_fv51_lmhead_t3_mask(
    const uint32_t* __restrict__ perm,
    int perm_offset,
    float* __restrict__ logits,
    int rows, int tier_rows, int vocab_padded) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (static_cast<int>(idx) >= tier_rows) return;
    const uint32_t tok = perm[static_cast<uint32_t>(perm_offset) + idx];
    for (int r = 0; r < rows; ++r) {
        logits[static_cast<size_t>(r) * static_cast<size_t>(vocab_padded) + tok] = -INFINITY;
    }
}

// ============================================================================
// 7. Trellis MoE (1-route fast decode + 8-token Expert-Grouped Prefill/Verify)
// ============================================================================

// Persistent 3-row_blk Trellis MoE Gate+Up decode (n_tok==1): loads 8 KB sh_lut ONCE per 3 row_blks
// (3x fewer LDS LUT reloads -> 24 x 8 = 192 WGs across 40 CUs = 19.2 waves/CU!).
// Grid: (24, n_routes), Block: 128 (4 waves x 32 lanes).
__global__ void __launch_bounds__(128, 4) k_fv51_moe_gu(
    const uint8_t* __restrict__ gu_pay,
    const __half* __restrict__ gu_al,
    const uint4* __restrict__ meta,
    const int32_t* __restrict__ route_ids,
    const half4_t* __restrict__ x_rot,
    const half4_t* __restrict__ exp_cb128k,
    float* __restrict__ gu_out,
    int n_tok, int top_k) {
    const uint32_t rb_base = blockIdx.x * 3u;
    const uint32_t route = blockIdx.y;
    const uint32_t n_routes = static_cast<uint32_t>(n_tok * top_k);
    if (route >= n_routes) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint64_t sh_lut[1024];
    load_lut1024_lds<128>(exp_cb128k, sh_lut, tid);
    const uint32_t expert = static_cast<uint32_t>(route_ids[route]);
    const uint32_t row = route / static_cast<uint32_t>(top_k);

    const uint4 m = meta[expert];
    const uint32_t r = m.x;
    const size_t off = static_cast<size_t>(m.z);
    const half4_t* x_chunk = x_rot + static_cast<size_t>(row) * 576u + wave * 144u;
    const size_t chunk_stride = static_cast<size_t>(r * 576u);

    __shared__ float red[4][32];
#pragma nounroll
    for (uint32_t k = 0u; k < 3u; ++k) {
        const uint32_t row_blk = rb_base + k;
        const size_t chunk_idx = static_cast<size_t>(row_blk) * 4u + wave;
        const uint8_t* chunk = gu_pay + off + chunk_idx * chunk_stride;
        red[wave][lane] = trellis_chunk_576_1r(chunk, r, lane, x_chunk, sh_lut);
        __syncthreads();
        if (tid < 32u) {
            const float sum = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
            const uint32_t col = row_blk * 32u + lane;
            const float scale = __half2float(gu_al[static_cast<size_t>(expert) * 2304u + col]) * kTrellisScale;
            gu_out[static_cast<size_t>(route) * 2304u + col] = sum * scale;
        }
        __syncthreads();
    }
}

// Persistent 3-row_blk x up-to-8-token expert-grouped Trellis MoE Gate+Up:
// Grid: (24, n_experts, 1), Block: 128 (4 waves x 32 lanes).
__global__ void __launch_bounds__(128, 4) k_fv51_moe_gu_grouped(
    const uint8_t* __restrict__ gu_pay,
    const __half* __restrict__ gu_al,
    const uint4* __restrict__ meta,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tok_idx,
    const half4_t* __restrict__ x_rot,
    const half4_t* __restrict__ exp_cb128k,
    float* __restrict__ gu_out,
    int n_experts) {
    const uint32_t rb_base = blockIdx.x * 3u;
    const uint32_t expert = blockIdx.y;
    if (static_cast<int>(expert) >= n_experts) return;

    const int start = exp_offsets[expert];
    const int end = exp_offsets[expert + 1u];
    if (start >= end) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint64_t sh_lut[1024];
    load_lut1024_lds<128>(exp_cb128k, sh_lut, tid);

    const uint4 m = meta[expert];
    const uint32_t r = m.x;
    const size_t off = static_cast<size_t>(m.z);
    const size_t wg_off = static_cast<size_t>(wave) * 144u;
    const size_t chunk_stride = static_cast<size_t>(r * 576u);

    __shared__ float red[4][8][32];

    for (int base = start; base < end; base += 8) {
        const int cnt = min(8, end - base);
        const uint4* xp[8];
        xp[0] = uniform_ptr_u4(x_rot + static_cast<size_t>(exp_tok_idx[base]) * 576u + wg_off);
        if (cnt > 1) {
            xp[1] = uniform_ptr_u4(x_rot + static_cast<size_t>(exp_tok_idx[base + 1]) * 576u + wg_off);
            if (cnt > 2) {
                xp[2] = uniform_ptr_u4(x_rot + static_cast<size_t>(exp_tok_idx[base + 2]) * 576u + wg_off);
                if (cnt > 3) {
                    xp[3] = uniform_ptr_u4(x_rot + static_cast<size_t>(exp_tok_idx[base + 3]) * 576u + wg_off);
                    if (cnt > 4) {
                        xp[4] = uniform_ptr_u4(x_rot + static_cast<size_t>(exp_tok_idx[base + 4]) * 576u + wg_off);
                        if (cnt > 5) {
                            xp[5] = uniform_ptr_u4(x_rot + static_cast<size_t>(exp_tok_idx[base + 5]) * 576u + wg_off);
                            if (cnt > 6) {
                                xp[6] = uniform_ptr_u4(x_rot + static_cast<size_t>(exp_tok_idx[base + 6]) * 576u + wg_off);
                                if (cnt > 7) {
                                    xp[7] = uniform_ptr_u4(x_rot + static_cast<size_t>(exp_tok_idx[base + 7]) * 576u + wg_off);
                                }
                            }
                        }
                    }
                }
            }
        }
#pragma nounroll
        for (uint32_t rk = 0u; rk < 3u; ++rk) {
            const uint32_t row_blk = rb_base + rk;
            const size_t chunk_idx = static_cast<size_t>(row_blk) * 4u + wave;
            const uint8_t* chunk = gu_pay + off + chunk_idx * chunk_stride;
            float p[8];
            trellis_chunk_576_dyn<8>(chunk, r, lane, xp, cnt, sh_lut, p);
            for (int k = 0; k < cnt; ++k) red[wave][k][lane] = p[k];
            __syncthreads();
            if (tid < 32u) {
                const uint32_t col = row_blk * 32u + lane;
                const float scale =
                    __half2float(gu_al[static_cast<size_t>(expert) * 2304u + col]) * kTrellisScale;
                for (int k = 0; k < cnt; ++k) {
                    const float sum = red[0][k][lane] + red[1][k][lane] +
                                      red[2][k][lane] + red[3][k][lane];
                    gu_out[static_cast<size_t>(base + k) * 2304u + col] = sum * scale;
                }
            }
            __syncthreads();
        }
    }
}

// Fused SITU activation + R51-1152 rotation: computes tanhf/expf ONCE into 9 VGPRs per route
// (9x fewer gu_in DRAM reads & transcendentals for n_routes >= 32; 3x fewer for n_routes < 32!).
template <int BLKS_PER_WG>
__global__ void __launch_bounds__(128) k_fv51_moe_situ_r51_t(
    const float* __restrict__ gu_in,
    const float* __restrict__ dn_signs,
    const float* __restrict__ dn_q9,
    __half* __restrict__ dn_rot,
    int n_routes, float beta, float lb) {
    const uint32_t blk0 = blockIdx.x * static_cast<uint32_t>(BLKS_PER_WG);
    const uint32_t route = blockIdx.y;
    if (blk0 >= 9u || static_cast<int>(route) >= n_routes) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float inv_beta = 1.0f / beta;
    const float inv_lb = 1.0f / lb;
    const float beta_lb = beta * lb;

    __shared__ float s_q9[81];
    if (tid < 81u) s_q9[tid] = dn_q9[tid];

    const float* gr = gu_in + static_cast<size_t>(route) * 2304u;
    float v[9];
#pragma unroll
    for (uint32_t j = 0u; j < 9u; ++j) {
        const uint32_t idx = j * 128u + tid;
        const float g = gr[idx];
        const float u = gr[idx + 1152u];
        const float act = (beta_lb * tanhf(g * inv_beta) * tanhf(u * inv_lb)) / (1.0f + __expf(-g));
        v[j] = dn_signs[idx] * act;
    }
    __syncthreads();

    __shared__ float buf[4][32];
    __half* dst = dn_rot + static_cast<size_t>(route) * 1152u;
#pragma unroll
    for (uint32_t bk = 0u; bk < static_cast<uint32_t>(BLKS_PER_WG); ++bk) {
        const uint32_t blk = blk0 + bk;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 9u; ++j) {
            acc = fmaf(s_q9[blk * 9u + j], v[j], acc);
        }
        const float out_v = fwht128_block(acc, wave, lane, buf);
        dst[blk * 128u + tid] = __float2half(out_v);
        if (bk + 1u < static_cast<uint32_t>(BLKS_PER_WG)) __syncthreads();
    }
}

// Persistent 2-row_blk Trellis MoE Down decode (n_tok==1): loads 8 KB sh_lut ONCE per 2 row_blks
// (2x fewer LDS LUT reloads -> 36 x 8 = 288 WGs across 40 CUs = 14.4 waves/CU!).
// Grid: (36, n_routes), Block: 64 (2 waves x 32 lanes).
__global__ void __launch_bounds__(64, 6) k_fv51_moe_dn(
    const uint8_t* __restrict__ dn_pay,
    const __half* __restrict__ dn_al,
    const uint4* __restrict__ meta,
    const int32_t* __restrict__ route_ids,
    const half4_t* __restrict__ dn_rot,
    const half4_t* __restrict__ exp_cb128k,
    float* __restrict__ dn_out,
    int n_routes) {
    const uint32_t rb_base = blockIdx.x * 2u;
    const uint32_t route = blockIdx.y;
    if (static_cast<int>(route) >= n_routes) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint64_t sh_lut[1024];
    load_lut1024_lds<64>(exp_cb128k, sh_lut, tid);
    const uint32_t expert = static_cast<uint32_t>(route_ids[route]);

    const uint4 m = meta[expert];
    const uint32_t r = m.y;
    const size_t off = static_cast<size_t>(m.w);
    const half4_t* x_chunk = dn_rot + static_cast<size_t>(route) * 288u + wave * 144u;
    const size_t chunk_stride = static_cast<size_t>(r * 576u);

    __shared__ float red[2][32];
#pragma nounroll
    for (uint32_t k = 0u; k < 2u; ++k) {
        const uint32_t row_blk = rb_base + k;
        const size_t chunk_idx = static_cast<size_t>(row_blk) * 2u + wave;
        const uint8_t* chunk = dn_pay + off + chunk_idx * chunk_stride;
        red[wave][lane] = trellis_chunk_576_1r(chunk, r, lane, x_chunk, sh_lut);
        __syncthreads();
        if (tid < 32u) {
            const float sum = red[0][lane] + red[1][lane];
            const uint32_t col = row_blk * 32u + lane;
            const float scale = __half2float(dn_al[static_cast<size_t>(expert) * 2304u + col]) * kTrellisScale;
            dn_out[static_cast<size_t>(route) * 2304u + col] = sum * scale;
        }
        __syncthreads();
    }
}

// 128-thread (2 parallel row_blks/WG) x up-to-8-token Trellis MoE Down!
// Shares ONE 8 KB sh_lut across 4 waves (20 waves/CU occupancy!) with 2x finer tail load balancing!
// Grid: (36, n_experts, 1), Block: 128 (2 parallel row_blks x 2 K-waves).
__global__ void __launch_bounds__(128, 4) k_fv51_moe_dn_grouped(
    const uint8_t* __restrict__ dn_pay,
    const __half* __restrict__ dn_al,
    const uint4* __restrict__ meta,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tok_idx,
    const float* __restrict__ exp_weights,
    const half4_t* __restrict__ dn_rot,
    const half4_t* __restrict__ exp_cb128k,
    float* __restrict__ moe_out,
    int n_experts) {
    const uint32_t row_blk = blockIdx.x * 2u + (threadIdx.x >> 6);
    const uint32_t expert = blockIdx.y;
    if (static_cast<int>(expert) >= n_experts) return;

    const int start = exp_offsets[expert];
    const int end = exp_offsets[expert + 1u];
    if (start >= end) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;    // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t sub_rb = wave >> 1; // 0 or 1 (2 parallel row_blks!)
    const uint32_t sub_w = wave & 1u;  // 0 or 1 (2 K-halves of 576 each!)
    __shared__ uint64_t sh_lut[1024];
    load_lut1024_lds<128>(exp_cb128k, sh_lut, tid);

    const uint4 m = meta[expert];
    const uint32_t r = m.y;
    const size_t off = static_cast<size_t>(m.w);
    const size_t wg_off = static_cast<size_t>(sub_w) * 144u;
    const size_t chunk_stride = static_cast<size_t>(r * 576u);
    const size_t chunk_idx = static_cast<size_t>(row_blk) * 2u + sub_w;
    const uint8_t* chunk = dn_pay + off + chunk_idx * chunk_stride;
    const uint32_t col = row_blk * 32u + lane;
    const float scale =
        (sub_w == 0u) ? (__half2float(dn_al[static_cast<size_t>(expert) * 2304u + col]) * kTrellisScale) : 0.0f;

    __shared__ float red[2][2][8][32]; // [sub_rb][sub_w][k][lane] = 4 KB -> total 12 KB LDS!

    for (int base = start; base < end; base += 8) {
        const int cnt = min(8, end - base);
        const uint4* xp[8];
        const half4_t* base_p = dn_rot + static_cast<size_t>(base) * 288u + wg_off;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            xp[k] = uniform_ptr_u4(base_p + static_cast<size_t>(k) * 288u);
        }
        float p[8];
        trellis_chunk_576_dyn<8>(chunk, r, lane, xp, cnt, sh_lut, p);
        for (int k = 0; k < cnt; ++k) red[sub_rb][sub_w][k][lane] = p[k];
        __syncthreads();
        if (sub_w == 0u) {
            for (int k = 0; k < cnt; ++k) {
                const float val = (red[sub_rb][0][k][lane] + red[sub_rb][1][k][lane]) * scale * exp_weights[base + k];
                const int tok = exp_tok_idx[base + k];
                atomicAdd(&moe_out[static_cast<size_t>(tok) * 2304u + col], val);
            }
        }
        if (base + 8 < end) __syncthreads();
    }
}

// Fused single-token MoE down + weighted atomicAdd combine directly into zeroed moe_out.
__global__ void __launch_bounds__(64, 6) k_fv51_moe_dn_combine(
    const uint8_t* __restrict__ dn_pay,
    const __half* __restrict__ dn_al,
    const uint4* __restrict__ meta,
    const int32_t* __restrict__ route_ids,
    const float* __restrict__ route_w,
    const half4_t* __restrict__ dn_rot,
    const half4_t* __restrict__ exp_cb128k,
    float* __restrict__ moe_out,
    int top_k) {
    const uint32_t row_blk = blockIdx.x;
    const uint32_t route = blockIdx.y;
    if (static_cast<int>(route) >= top_k) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint64_t sh_lut[1024];
    load_lut1024_lds<64>(exp_cb128k, sh_lut, tid);
    const uint32_t expert = static_cast<uint32_t>(route_ids[route]);

    const uint4 m = meta[expert];
    const uint32_t r = m.y;
    const size_t off = static_cast<size_t>(m.w);
    const size_t chunk_idx = static_cast<size_t>(row_blk) * 2u + wave;
    const uint8_t* chunk = dn_pay + off + chunk_idx * static_cast<size_t>(r * 576u);
    const half4_t* x_chunk = dn_rot + static_cast<size_t>(route) * 288u + wave * 144u;

    __shared__ float red[2][32];
    red[wave][lane] = trellis_chunk_576_1r(chunk, r, lane, x_chunk, sh_lut);
    __syncthreads();
    if (tid < 32u) {
        const float sum = red[0][lane] + red[1][lane];
        const uint32_t col = row_blk * 32u + lane;
        const float scale = __half2float(dn_al[static_cast<size_t>(expert) * 2304u + col]) *
                            kTrellisScale * route_w[route];
        atomicAdd(&moe_out[col], sum * scale);
    }
}

// ============================================================================
// 7b. RDNA 3.5 FP16 WMMA Prefill Kernels (NF4/NF5 dequant + Streaming BK=64 LDS Trellis->WMMA)
// ============================================================================

// Direct RDNA 3.5 FP16->FP32 WMMA GEMM for NF4-g128 (BM=64, BN=64, BK=128, zero hipBLAS / zero global W scratch!).
// Grid: ((out_cols + 63) / 64, (n_tok + 63) / 64), Block: 128 (4 waves -> BN=64 = 4x16 rows, each wave computes BM=64x16!).
__global__ void __launch_bounds__(128) k_fv51_nf4_wmma_gemm(
    const uint4* __restrict__ pay,
    const __half* __restrict__ sc,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ out,
    const half4_t* __restrict__ eora_a,
    const float4* __restrict__ eora_t,
    int n_tok, int in_cols, int out_cols, int col_start, int col_end) {
#if FV51_HAS_GFX11_WMMA
    const int n_cta = col_start + static_cast<int>(blockIdx.x) * 64;
    const int m_cta = static_cast<int>(blockIdx.y) * 64;
    if (m_cta >= n_tok || n_cta >= col_end) return;
    const int mc = min(64, n_tok - m_cta);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..3 -> 16 rows each = 64 rows
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n_row = n_cta + wave * 16 + l16;

    const int groups = in_cols >> 7;
    const size_t x_row_h4 = static_cast<size_t>(in_cols) >> 2;
    const int rb0 = n_cta >> 5; // first 32-row block (we process rb0 and rb0+1)

    // Padded LDS [64][72] eliminates bank conflicts. Total = 9 + 9 = 18 KB LDS!
    __shared__ _Float16 s_x[64][72];
    __shared__ _Float16 s_w[64][72];

    fv51_f32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    fv51_f32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
    fv51_f32x8 c2 = {0, 0, 0, 0, 0, 0, 0, 0};
    fv51_f32x8 c3 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int m_pad = (mc + 15) & ~15;
    const int n_h4 = m_pad << 4; // m_pad * 16 half4s per BK=64

    for (int g = 0; g < groups; ++g) {
        // Two BK=64 sub-tiles per 128-element NF4 group (half = 0, 1)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const size_t k_h4 = static_cast<size_t>(g) * 32u + static_cast<size_t>(half) * 16u;
            // 1. Load s_x[mc][64]
            for (int e4 = tid; e4 < n_h4; e4 += 128) {
                const int m_ld = e4 >> 4;
                const int k_ld = (e4 & 15) << 2;
                if (m_ld < mc) {
                    const half4_t xv = x_rot[static_cast<size_t>(m_cta + m_ld) * x_row_h4 + k_h4 + (e4 & 15)];
                    std::memcpy(&s_x[m_ld][k_ld], &xv, 8);
                } else {
                    const uint64_t z = 0u;
                    std::memcpy(&s_x[m_ld][k_ld], &z, 8);
                }
            }
            // 2. All 4 waves unpack s_w[64][64]: wave 0,1 -> rb0 (k=half*2+0,1), wave 2,3 -> rb0+1 (k=half*2+0,1)
            const int rb_off = wave >> 1;      // 0 or 1
            const int k_sub = half * 2 + (wave & 1); // 0..3
            const int rb = rb0 + rb_off;
            const int r_loc = rb_off * 32 + lane;
            if (n_cta + r_loc < out_cols) {
                const size_t idx_g = static_cast<size_t>(rb) * static_cast<size_t>(groups) + g;
                const __half2 sc2 = __half2half2(sc[idx_g * 32u + lane]);
                const uint4 w = pay[idx_g * 128u + static_cast<size_t>(k_sub) * 32u + lane];
                const uint32_t words[4] = {w.x, w.y, w.z, w.w};
                const int col0 = (wave & 1) * 32;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t wd = words[j];
                    const __half2 h0 = __hmul2(u32_to_h2(kNf4PairU32[wd & 0xFFu]), sc2);
                    const __half2 h1 = __hmul2(u32_to_h2(kNf4PairU32[(wd >> 8) & 0xFFu]), sc2);
                    const __half2 h2 = __hmul2(u32_to_h2(kNf4PairU32[(wd >> 16) & 0xFFu]), sc2);
                    const __half2 h3 = __hmul2(u32_to_h2(kNf4PairU32[wd >> 24]), sc2);
                    std::memcpy(&s_w[r_loc][col0 + j * 8 + 0], &h0, 4);
                    std::memcpy(&s_w[r_loc][col0 + j * 8 + 2], &h1, 4);
                    std::memcpy(&s_w[r_loc][col0 + j * 8 + 4], &h2, 4);
                    std::memcpy(&s_w[r_loc][col0 + j * 8 + 6], &h3, 4);
                }
            } else {
                const int col0 = (wave & 1) * 32;
                const uint64_t z = 0u;
#pragma unroll
                for (int j = 0; j < 8; ++j) std::memcpy(&s_w[r_loc][col0 + j * 4], &z, 8);
            }
            __syncthreads();

            // 3. Hardware RDNA 3.5 FP16 WMMA across BK=64 (4 steps)
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                fv51_f16x16 b_frag, a_frag;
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
    }

    if (n_row < col_end) {
        const uint32_t rb_e = static_cast<uint32_t>(n_row) >> 5;
        const uint32_t ln_e = static_cast<uint32_t>(n_row) & 31u;
        auto store_m = [&](int m_loc, float val) {
            if (m_loc < mc) {
                const int r = m_cta + m_loc;
                if (eora_a != nullptr) val += eora_a_dot(eora_a, eora_t, rb_e, ln_e, static_cast<uint32_t>(r));
                out[static_cast<size_t>(r) * static_cast<size_t>(out_cols) + n_row] = val;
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
#else
    (void)pay; (void)sc; (void)x_rot; (void)out; (void)eora_a; (void)eora_t;
    (void)n_tok; (void)in_cols; (void)out_cols; (void)col_start; (void)col_end;
#endif
}

// Small-M RDNA 3.5 FP16->FP32 WMMA NF4-g128 GEMM for speculative verify (m = 5..32):
// BN=32 (1 NF4 row_blk), BK=128 (1 full NF4 group, 1 sync/group!), 4 waves = 2 N-waves x 2 K-waves.
// LDS: 1 KB (sh_nf4) + 8.7 KB (s_w[32][136] / s_red union) + 4.35/8.7 KB (s_x[BM][136]) = 14.1/18.4 KB!
// Grid: ((out_cols + 31) / 32, 1, 1), Block: 128.
template <int BM>
__global__ void __launch_bounds__(128, 3) k_fv51_nf4_wmma_small(
    const uint4* __restrict__ pay,
    const __half* __restrict__ sc,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ out,
    const half4_t* __restrict__ eora_a,
    const float4* __restrict__ eora_t,
    const uint32_t* __restrict__ perm,
    int perm_offset,
    int rows, int in_cols, int out_cols, int out_stride) {
#if FV51_HAS_GFX11_WMMA
    const uint32_t rb = blockIdx.x;
    const int n_cta = static_cast<int>(rb) * 32;
    if (n_cta >= out_cols) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;  // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t hi = lane >> 4;
    const uint32_t wave_n = wave & 1u;  // 0 -> n 0..15, 1 -> n 16..31
    const uint32_t wave_k = wave >> 1;  // 0 -> k 0..63, 1 -> k 64..127
    const uint32_t n_base = wave_n * 16u;
    const uint32_t k_base = wave_k * 64u;

    const uint32_t groups = static_cast<uint32_t>(in_cols) >> 7;
    const size_t x_row_h4 = static_cast<size_t>(in_cols) >> 2;

    __shared__ _Float16 s_x[BM][136];
    __shared__ union {
        _Float16 s_w[32][136];
        float    s_red[BM][32];
    } s_mem;

    fv51_f32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    fv51_f32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t m_pad = static_cast<uint32_t>((rows + 15) & ~15);
    const uint32_t n_h4 = m_pad << 5; // m_pad * 32 half4s per BK=128

    for (uint32_t g = 0u; g < groups; ++g) {
        const size_t k_h4 = static_cast<size_t>(g) * 32u;
        // 1. Load s_x[m_pad][128]
        for (uint32_t e4 = tid; e4 < n_h4; e4 += 128u) {
            const uint32_t m_ld = e4 >> 5;
            const uint32_t k_ld = (e4 & 31u) << 2;
            if (static_cast<int>(m_ld) < rows) {
                const half4_t xv = x_rot[static_cast<size_t>(m_ld) * x_row_h4 + k_h4 + (e4 & 31u)];
                std::memcpy(&s_x[m_ld][k_ld], &xv, 8);
            } else {
                const uint64_t z = 0u;
                std::memcpy(&s_x[m_ld][k_ld], &z, 8);
            }
        }
        // 2. Unpack full 32x128 NF4 group: wave 0..3 -> k_sub 0..3 (32 cols each), lane -> row 0..31!
        const size_t idx_g = static_cast<size_t>(rb) * groups + g;
        const __half2 sc2 = __half2half2(sc[idx_g * 32u + lane]);
        const uint4 w = pay[idx_g * 128u + static_cast<size_t>(wave) * 32u + lane];
        const uint32_t words[4] = {w.x, w.y, w.z, w.w};
        const uint32_t col0 = wave * 32u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t wd = words[j];
            const __half2 h0 = __hmul2(u32_to_h2(kNf4PairU32[wd & 0xFFu]), sc2);
            const __half2 h1 = __hmul2(u32_to_h2(kNf4PairU32[(wd >> 8) & 0xFFu]), sc2);
            const __half2 h2 = __hmul2(u32_to_h2(kNf4PairU32[(wd >> 16) & 0xFFu]), sc2);
            const __half2 h3 = __hmul2(u32_to_h2(kNf4PairU32[wd >> 24]), sc2);
            std::memcpy(&s_mem.s_w[lane][col0 + j * 8u + 0u], &h0, 4);
            std::memcpy(&s_mem.s_w[lane][col0 + j * 8u + 2u], &h1, 4);
            std::memcpy(&s_mem.s_w[lane][col0 + j * 8u + 4u], &h2, 4);
            std::memcpy(&s_mem.s_w[lane][col0 + j * 8u + 6u], &h3, 4);
        }
        __syncthreads();

        // 3. Hardware WMMA across wave's 64-col K half (4 steps)
#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            fv51_f16x16 b_frag, a_frag;
            __builtin_memcpy(&b_frag, &s_mem.s_w[n_base + l16][k_base + ks * 16u], sizeof(b_frag));
            __builtin_memcpy(&a_frag, &s_x[l16][k_base + ks * 16u], sizeof(a_frag));
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
            if constexpr (BM == 32) {
                __builtin_memcpy(&a_frag, &s_x[16u + l16][k_base + ks * 16u], sizeof(a_frag));
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
            }
        }
        __syncthreads();
    }

    // 4. Final K-wave reduction (wave_k==1 -> LDS, wave_k==0 sums + optional EoRA/perm + stores)
    const uint32_t n_loc = n_base + l16;
    if (wave_k == 1u) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_mem.s_red[2u * i + hi][n_loc] = c0[i];
            if constexpr (BM == 32) {
                s_mem.s_red[16u + 2u * i + hi][n_loc] = c1[i];
            }
        }
    }
    __syncthreads();

    if (wave_k == 0u) {
        const uint32_t col = static_cast<uint32_t>(n_cta) + n_loc;
        if (static_cast<int>(col) < out_cols) {
            const uint32_t dst_col = perm ? perm[static_cast<uint32_t>(perm_offset) + col] : col;
            auto store_m = [&](uint32_t m_loc, float val) {
                if (static_cast<int>(m_loc) < rows) {
                    val += s_mem.s_red[m_loc][n_loc];
                    if (eora_a != nullptr) val += eora_a_dot(eora_a, eora_t, rb, n_loc, m_loc);
                    out[static_cast<size_t>(m_loc) * static_cast<size_t>(out_stride) + dst_col] = val;
                }
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                store_m(2u * i + hi, c0[i]);
                if constexpr (BM == 32) {
                    store_m(16u + 2u * i + hi, c1[i]);
                }
            }
        }
    }
#else
    (void)pay; (void)sc; (void)x_rot; (void)out; (void)eora_a; (void)eora_t;
    (void)perm; (void)perm_offset; (void)rows; (void)in_cols; (void)out_cols; (void)out_stride;
#endif
}

// Fused Small-M WMMA Attention Q (96) + OG (96) + REL (12) + optional NF4 K (32) + optional NF4 V (32).
// Grid: (204 + (inc_k?32:0) + (inc_v?32:0), 1, 1), Block: 128 (2 N-waves x 2 K-waves).
template <int BM>
__global__ void __launch_bounds__(128, 3) k_fv51_attn_qkv_nf4_wmma(
    const uint4* __restrict__ q_pay, const __half* __restrict__ q_sc,
    const uint4* __restrict__ og_pay, const __half* __restrict__ og_sc,
    const uint4* __restrict__ rel_pay, const __half* __restrict__ rel_sc,
    const uint4* __restrict__ k_pay, const __half* __restrict__ k_sc,
    const uint4* __restrict__ v_pay, const __half* __restrict__ v_sc,
    const half4_t* __restrict__ q_eora_a, const float4* __restrict__ q_eora_t,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ q_out, float* __restrict__ og_out, float* __restrict__ rel_out,
    float* __restrict__ k_out, float* __restrict__ v_out,
    int rows, int include_kv, int k_slot, int v_slot) {
#if FV51_HAS_GFX11_WMMA
    const uint32_t blk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t hi = lane >> 4;
    const uint32_t wave_n = wave & 1u;
    const uint32_t wave_k = wave >> 1;
    const uint32_t n_base = wave_n * 16u;
    const uint32_t k_base = wave_k * 64u;

    const uint4* pay;
    const __half* sc;
    uint32_t rb, kind;
    size_t slot_off = 0u;
    if (blk < 96u) {
        pay = q_pay; sc = q_sc; rb = blk; kind = 0u;
    } else if (blk < 192u) {
        pay = og_pay; sc = og_sc; rb = blk - 96u; kind = 1u;
    } else if (blk < 204u) {
        pay = rel_pay; sc = rel_sc; rb = blk - 192u; kind = 2u;
    } else {
        const bool inc_k = (include_kv & 1) != 0;
        if (inc_k && blk < 236u) {
            pay = k_pay; sc = k_sc; rb = blk - 204u; kind = 3u;
            slot_off = static_cast<size_t>(k_slot) * static_cast<size_t>(rows);
        } else {
            pay = v_pay; sc = v_sc; rb = blk - (inc_k ? 236u : 204u); kind = 4u;
            slot_off = static_cast<size_t>(v_slot) * static_cast<size_t>(rows);
        }
    }

    __shared__ _Float16 s_x[BM][136];
    __shared__ union {
        _Float16 s_w[32][136];
        float    s_red[BM][32];
    } s_mem;

    fv51_f32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    fv51_f32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t m_pad = static_cast<uint32_t>((rows + 15) & ~15);
    const uint32_t n_h4 = m_pad << 5;
    const half4_t* xr_base = x_rot + slot_off * 576u;

    for (uint32_t g = 0u; g < 18u; ++g) {
        const size_t k_h4 = static_cast<size_t>(g) * 32u;
        for (uint32_t e4 = tid; e4 < n_h4; e4 += 128u) {
            const uint32_t m_ld = e4 >> 5;
            const uint32_t k_ld = (e4 & 31u) << 2;
            if (static_cast<int>(m_ld) < rows) {
                const half4_t xv = xr_base[static_cast<size_t>(m_ld) * 576u + k_h4 + (e4 & 31u)];
                std::memcpy(&s_x[m_ld][k_ld], &xv, 8);
            } else {
                const uint64_t z = 0u;
                std::memcpy(&s_x[m_ld][k_ld], &z, 8);
            }
        }
        const size_t idx_g = static_cast<size_t>(rb) * 18u + g;
        const __half2 sc2 = __half2half2(sc[idx_g * 32u + lane]);
        const uint4 w = pay[idx_g * 128u + static_cast<size_t>(wave) * 32u + lane];
        const uint32_t words[4] = {w.x, w.y, w.z, w.w};
        const uint32_t col0 = wave * 32u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t wd = words[j];
            const __half2 h0 = __hmul2(u32_to_h2(kNf4PairU32[wd & 0xFFu]), sc2);
            const __half2 h1 = __hmul2(u32_to_h2(kNf4PairU32[(wd >> 8) & 0xFFu]), sc2);
            const __half2 h2 = __hmul2(u32_to_h2(kNf4PairU32[(wd >> 16) & 0xFFu]), sc2);
            const __half2 h3 = __hmul2(u32_to_h2(kNf4PairU32[wd >> 24]), sc2);
            std::memcpy(&s_mem.s_w[lane][col0 + j * 8u + 0u], &h0, 4);
            std::memcpy(&s_mem.s_w[lane][col0 + j * 8u + 2u], &h1, 4);
            std::memcpy(&s_mem.s_w[lane][col0 + j * 8u + 4u], &h2, 4);
            std::memcpy(&s_mem.s_w[lane][col0 + j * 8u + 6u], &h3, 4);
        }
        __syncthreads();

#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            fv51_f16x16 b_frag, a_frag;
            __builtin_memcpy(&b_frag, &s_mem.s_w[n_base + l16][k_base + ks * 16u], sizeof(b_frag));
            __builtin_memcpy(&a_frag, &s_x[l16][k_base + ks * 16u], sizeof(a_frag));
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
            if constexpr (BM == 32) {
                __builtin_memcpy(&a_frag, &s_x[16u + l16][k_base + ks * 16u], sizeof(a_frag));
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
            }
        }
        __syncthreads();
    }

    const uint32_t n_loc = n_base + l16;
    if (wave_k == 1u) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_mem.s_red[2u * i + hi][n_loc] = c0[i];
            if constexpr (BM == 32) {
                s_mem.s_red[16u + 2u * i + hi][n_loc] = c1[i];
            }
        }
    }
    __syncthreads();

    if (wave_k == 0u) {
        const uint32_t col = rb * 32u + n_loc;
        float* dst = (kind == 0u) ? q_out
                   : (kind == 1u) ? og_out
                   : (kind == 2u) ? rel_out
                   : (kind == 3u) ? k_out : v_out;
        const size_t stride = (kind <= 1u) ? 3072u : ((kind == 2u) ? 384u : 1024u);
        auto store_m = [&](uint32_t m_loc, float val) {
            if (static_cast<int>(m_loc) < rows) {
                val += s_mem.s_red[m_loc][n_loc];
                if (kind == 0u && q_eora_a != nullptr) {
                    val += eora_a_dot(q_eora_a, q_eora_t, rb, n_loc, m_loc);
                }
                dst[static_cast<size_t>(m_loc) * stride + col] = val;
            }
        };
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            store_m(2u * i + hi, c0[i]);
            if constexpr (BM == 32) {
                store_m(16u + 2u * i + hi, c1[i]);
            }
        }
    }
#else
    (void)q_pay; (void)q_sc; (void)og_pay; (void)og_sc; (void)rel_pay; (void)rel_sc;
    (void)k_pay; (void)k_sc; (void)v_pay; (void)v_sc; (void)q_eora_a; (void)q_eora_t;
    (void)x_rot; (void)q_out; (void)og_out; (void)rel_out; (void)k_out; (void)v_out;
    (void)rows; (void)include_kv; (void)k_slot; (void)v_slot;
#endif
}

// Zero-spill BN=32, BK=128 fused WMMA NF5-g64 Attention K/V kernel for small verify windows (rows = 9..32).
// 4 waves (128 threads): waves 0..3 decode 2 consecutive NF5-g64 groups (128 K-elements) in parallel,
// then 2 N-tiles x 2 K-halves run 16x16x16 FP16->FP32 WMMA in ONE pass over NF5 K/V weights (2-4x less BW!).
template <int BM>
__global__ void __launch_bounds__(128, 3) k_fv51_attn_kv_nf5_wmma(
    const uint8_t* __restrict__ k_pay, const __half* __restrict__ k_sc,
    const uint8_t* __restrict__ v_pay, const __half* __restrict__ v_sc,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ k_out, float* __restrict__ v_out,
    int rows, int do_k, int k_slot, int v_slot) {
#if FV51_HAS_GFX11_WMMA
    const uint32_t blk = blockIdx.x;
    const bool is_v = (do_k == 0) || (blk >= 32u);
    const uint32_t rb = (do_k != 0 && is_v) ? (blk - 32u) : blk;
    const uint8_t* pay = is_v ? v_pay : k_pay;
    const __half* sc = is_v ? v_sc : k_sc;
    float* dst = is_v ? v_out : k_out;
    const size_t slot_off = static_cast<size_t>(is_v ? v_slot : k_slot) * static_cast<size_t>(rows);

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t hi = lane >> 4;
    const uint32_t wave_n = wave & 1u;
    const uint32_t wave_k = wave >> 1;
    const uint32_t n_base = wave_n * 16u;
    const uint32_t k_base = wave_k * 64u;

    __shared__ _Float16 s_x[BM][136];
    __shared__ union {
        _Float16 s_w[32][136];
        float    s_red[BM][32];
    } s_mem;

    fv51_f32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    fv51_f32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t m_pad = static_cast<uint32_t>((rows + 15) & ~15);
    const uint32_t n_h4 = m_pad << 5;
    const half4_t* xr_base = x_rot + slot_off * 576u;

    // 36 NF5-g64 groups = 18 pairs of 128 K-elements
    const uint32_t grp_sub = wave >> 1;  // 0 or 1 (which of the 2 NF5 groups in this BK=128 step)
    const uint32_t half_sub = wave & 1u; // 0 or 1 (lower or upper 32 cols within the 64-col group)
    const uint32_t col0 = wave * 32u;

    for (uint32_t gp_i = 0u; gp_i < 18u; ++gp_i) {
        const size_t k_h4 = static_cast<size_t>(gp_i) * 32u;
        for (uint32_t e4 = tid; e4 < n_h4; e4 += 128u) {
            const uint32_t m_ld = e4 >> 5;
            const uint32_t k_ld = (e4 & 31u) << 2;
            if (static_cast<int>(m_ld) < rows) {
                const half4_t xv = xr_base[static_cast<size_t>(m_ld) * 576u + k_h4 + (e4 & 31u)];
                std::memcpy(&s_x[m_ld][k_ld], &xv, 8);
            } else {
                const uint64_t z = 0u;
                std::memcpy(&s_x[m_ld][k_ld], &z, 8);
            }
        }
        const uint32_t g = gp_i * 2u + grp_sub;
        const size_t idx_g = static_cast<size_t>(rb) * 36u + g;
        const __half2 sc2 = __half2half2(sc[idx_g * 32u + lane]);
        const uint8_t* gp = pay + idx_g * 1280u;
        const uint4 lo = reinterpret_cast<const uint4*>(gp + half_sub * 512u)[lane];
        const uint2 hi_p = reinterpret_cast<const uint2*>(gp + 1024u)[lane];
        const uint32_t hi_word = (half_sub == 0u) ? hi_p.x : hi_p.y;
        const uint32_t lo_w[4] = {lo.x, lo.y, lo.z, lo.w};
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t hw = hi_word >> (k * 8u);
            __half2 w0, w1, w2, w3;
            nf5_decode_h2(lo_w[k], hw, w0, w1, w2, w3);
            w0 = __hmul2(w0, sc2); w1 = __hmul2(w1, sc2);
            w2 = __hmul2(w2, sc2); w3 = __hmul2(w3, sc2);
            std::memcpy(&s_mem.s_w[lane][col0 + k * 8u + 0u], &w0, 4);
            std::memcpy(&s_mem.s_w[lane][col0 + k * 8u + 2u], &w1, 4);
            std::memcpy(&s_mem.s_w[lane][col0 + k * 8u + 4u], &w2, 4);
            std::memcpy(&s_mem.s_w[lane][col0 + k * 8u + 6u], &w3, 4);
        }
        __syncthreads();

#pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            fv51_f16x16 b_frag, a_frag;
            __builtin_memcpy(&b_frag, &s_mem.s_w[n_base + l16][k_base + ks * 16u], sizeof(b_frag));
            __builtin_memcpy(&a_frag, &s_x[l16][k_base + ks * 16u], sizeof(a_frag));
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
            if constexpr (BM == 32) {
                __builtin_memcpy(&a_frag, &s_x[16u + l16][k_base + ks * 16u], sizeof(a_frag));
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
            }
        }
        __syncthreads();
    }

    const uint32_t n_loc = n_base + l16;
    if (wave_k == 1u) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_mem.s_red[2u * i + hi][n_loc] = c0[i];
            if constexpr (BM == 32) {
                s_mem.s_red[16u + 2u * i + hi][n_loc] = c1[i];
            }
        }
    }
    __syncthreads();

    if (wave_k == 0u) {
        const uint32_t col = rb * 32u + n_loc;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t m0 = 2u * i + hi;
            if (static_cast<int>(m0) < rows) {
                dst[static_cast<size_t>(m0) * 1024u + col] = c0[i] + s_mem.s_red[m0][n_loc];
            }
            if constexpr (BM == 32) {
                const uint32_t m1 = 16u + 2u * i + hi;
                if (static_cast<int>(m1) < rows) {
                    dst[static_cast<size_t>(m1) * 1024u + col] = c1[i] + s_mem.s_red[m1][n_loc];
                }
            }
        }
    }
#else
    (void)k_pay; (void)k_sc; (void)v_pay; (void)v_sc; (void)x_rot;
    (void)k_out; (void)v_out; (void)rows; (void)do_k; (void)k_slot; (void)v_slot;
#endif
}

// Direct RDNA 3.5 FP16->FP32 WMMA GEMM for NF5-g64 (BM=64, BN=64, BK=64, zero hipBLAS!).
__global__ void __launch_bounds__(128) k_fv51_nf5_wmma_gemm(
    const uint8_t* __restrict__ pay,
    const __half* __restrict__ sc,
    const half4_t* __restrict__ x_rot,
    float* __restrict__ out,
    int n_tok, int in_cols, int out_cols) {
#if FV51_HAS_GFX11_WMMA
    const int n_cta = static_cast<int>(blockIdx.x) * 64;
    const int m_cta = static_cast<int>(blockIdx.y) * 64;
    if (m_cta >= n_tok || n_cta >= out_cols) return;
    const int mc = min(64, n_tok - m_cta);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n_row = n_cta + wave * 16 + l16;

    const int groups = in_cols >> 6;
    const size_t x_row_h4 = static_cast<size_t>(in_cols) >> 2;
    const int rb0 = n_cta >> 5;

    __shared__ _Float16 s_x[64][72];
    __shared__ _Float16 s_w[64][72];

    fv51_f32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    fv51_f32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
    fv51_f32x8 c2 = {0, 0, 0, 0, 0, 0, 0, 0};
    fv51_f32x8 c3 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int m_pad = (mc + 15) & ~15;
    const int n_h4 = m_pad << 4;

    for (int g = 0; g < groups; ++g) {
        const size_t k_h4 = static_cast<size_t>(g) * 16u;
        for (int e4 = tid; e4 < n_h4; e4 += 128) {
            const int m_ld = e4 >> 4;
            const int k_ld = (e4 & 15) << 2;
            if (m_ld < mc) {
                const half4_t xv = x_rot[static_cast<size_t>(m_cta + m_ld) * x_row_h4 + k_h4 + (e4 & 15)];
                std::memcpy(&s_x[m_ld][k_ld], &xv, 8);
            } else {
                const uint64_t z = 0u;
                std::memcpy(&s_x[m_ld][k_ld], &z, 8);
            }
        }
        // Waves 0,1 -> rb0 (half 0/1 = 32 cols each), Waves 2,3 -> rb0+1
        const int rb_off = wave >> 1;
        const int half = wave & 1;
        const int rb = rb0 + rb_off;
        const int r_loc = rb_off * 32 + lane;
        if (n_cta + r_loc < out_cols) {
            const size_t idx_g = static_cast<size_t>(rb) * static_cast<size_t>(groups) + g;
            const __half2 sc2 = __half2half2(sc[idx_g * 32u + lane]);
            const uint8_t* gp = pay + idx_g * 1280u;
            const uint4 lo = reinterpret_cast<const uint4*>(gp + half * 512u)[lane];
            const uint2 hi_p = reinterpret_cast<const uint2*>(gp + 1024u)[lane];
            const uint32_t hi_word = (half == 0) ? hi_p.x : hi_p.y;
            const uint32_t lo_w[4] = {lo.x, lo.y, lo.z, lo.w};
            const int col0 = half * 32;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t hw = hi_word >> (k * 8);
                __half2 w0, w1, w2, w3;
                nf5_decode_h2(lo_w[k], hw, w0, w1, w2, w3);
                w0 = __hmul2(w0, sc2); w1 = __hmul2(w1, sc2);
                w2 = __hmul2(w2, sc2); w3 = __hmul2(w3, sc2);
                std::memcpy(&s_w[r_loc][col0 + k * 8 + 0], &w0, 4);
                std::memcpy(&s_w[r_loc][col0 + k * 8 + 2], &w1, 4);
                std::memcpy(&s_w[r_loc][col0 + k * 8 + 4], &w2, 4);
                std::memcpy(&s_w[r_loc][col0 + k * 8 + 6], &w3, 4);
            }
        } else {
            const int col0 = half * 32;
            const uint64_t z = 0u;
#pragma unroll
            for (int j = 0; j < 8; ++j) std::memcpy(&s_w[r_loc][col0 + j * 4], &z, 8);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            fv51_f16x16 b_frag, a_frag;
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

    if (n_row < out_cols) {
        auto store_m = [&](int m_loc, float val) {
            if (m_loc < mc) {
                out[static_cast<size_t>(m_cta + m_loc) * static_cast<size_t>(out_cols) + n_row] = val;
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
#else
    (void)pay; (void)sc; (void)x_rot; (void)out; (void)n_tok; (void)in_cols; (void)out_cols;
#endif
}

// Helper: unpack 16 trellis states of group g for one lane and write 64 _Float16 weights to dst_w[64].
__device__ __forceinline__ void trellis_unpack_group_f16(
    const uint8_t* __restrict__ chunk, uint32_t r, uint32_t g, uint32_t lane,
    uint32_t& prev, const uint64_t* __restrict__ sh_lut, _Float16* __restrict__ dst_w) {
    auto emit4 = [&](uint16_t s0, uint16_t s1, uint16_t s2, uint16_t s3, uint32_t base_f16) {
        const uint16_t st[4] = {s0, s1, s2, s3};
#pragma nounroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const half4_t w = trellis_load_lds(st[q], sh_lut);
            std::memcpy(dst_w + base_f16 + q * 4u, &w, 8);
        }
    };
    if (r == 4u) {
        const uint2 v = reinterpret_cast<const uint2*>(chunk)[g * 32u + lane];
        const uint32_t a = v.x, b = v.y;
        emit4(static_cast<uint16_t>(fshl32(prev, a, 4u)), static_cast<uint16_t>(fshl32(prev, a, 8u)),
              static_cast<uint16_t>(fshl32(prev, a, 12u)), static_cast<uint16_t>(a >> 16), 0u);
        emit4(static_cast<uint16_t>(a >> 12), static_cast<uint16_t>(a >> 8),
              static_cast<uint16_t>(a >> 4), static_cast<uint16_t>(a), 16u);
        emit4(static_cast<uint16_t>(fshl32(a, b, 4u)), static_cast<uint16_t>(fshl32(a, b, 8u)),
              static_cast<uint16_t>(fshl32(a, b, 12u)), static_cast<uint16_t>(b >> 16), 32u);
        emit4(static_cast<uint16_t>(b >> 12), static_cast<uint16_t>(b >> 8),
              static_cast<uint16_t>(b >> 4), static_cast<uint16_t>(b), 48u);
        prev = b;
    } else if (r == 5u) {
        const uint8_t* gp = chunk + g * 320u;
        const uint2 v = reinterpret_cast<const uint2*>(gp)[lane];
        const uint16_t w2s = reinterpret_cast<const uint16_t*>(gp + 256u)[lane];
        const uint32_t a = v.x, b = v.y, c = static_cast<uint32_t>(w2s);
        emit4(static_cast<uint16_t>(fshl32(prev, a, 5u)), static_cast<uint16_t>(fshl32(prev, a, 10u)),
              static_cast<uint16_t>(fshl32(prev, a, 15u)), static_cast<uint16_t>(a >> 12), 0u);
        emit4(static_cast<uint16_t>(a >> 7), static_cast<uint16_t>(a >> 2),
              static_cast<uint16_t>(fshl32(a, b, 3u)), static_cast<uint16_t>(fshl32(a, b, 8u)), 16u);
        emit4(static_cast<uint16_t>(fshl32(a, b, 13u)), static_cast<uint16_t>(b >> 14),
              static_cast<uint16_t>(b >> 9), static_cast<uint16_t>(b >> 4), 32u);
        emit4(static_cast<uint16_t>((b << 1) | (c >> 15)), static_cast<uint16_t>((b << 6) | (c >> 10)),
              static_cast<uint16_t>((b << 11) | (c >> 5)), w2s, 48u);
        prev = c;
    } else if (r == 6u) {
        const uint8_t* gp = chunk + g * 384u;
        const uint2 v = reinterpret_cast<const uint2*>(gp)[lane];
        const uint32_t c = reinterpret_cast<const uint32_t*>(gp + 256u)[lane];
        const uint32_t a = v.x, b = v.y;
        emit4(static_cast<uint16_t>(fshl32(prev, a, 6u)), static_cast<uint16_t>(fshl32(prev, a, 12u)),
              static_cast<uint16_t>(a >> 14), static_cast<uint16_t>(a >> 8), 0u);
        emit4(static_cast<uint16_t>(a >> 2), static_cast<uint16_t>(fshl32(a, b, 4u)),
              static_cast<uint16_t>(fshl32(a, b, 10u)), static_cast<uint16_t>(b >> 16), 16u);
        emit4(static_cast<uint16_t>(b >> 10), static_cast<uint16_t>(b >> 4),
              static_cast<uint16_t>(fshl32(b, c, 2u)), static_cast<uint16_t>(fshl32(b, c, 8u)), 32u);
        emit4(static_cast<uint16_t>(fshl32(b, c, 14u)), static_cast<uint16_t>(c >> 12),
              static_cast<uint16_t>(c >> 6), static_cast<uint16_t>(c), 48u);
        prev = c;
    } else if (r == 7u) {
        const uint8_t* gp = chunk + g * 448u;
        const uint2 v = reinterpret_cast<const uint2*>(gp)[lane];
        const uint32_t c = reinterpret_cast<const uint32_t*>(gp + 256u)[lane];
        const uint16_t d_s = reinterpret_cast<const uint16_t*>(gp + 384u)[lane];
        const uint32_t a = v.x, b = v.y, d = static_cast<uint32_t>(d_s);
        emit4(static_cast<uint16_t>(fshl32(prev, a, 7u)), static_cast<uint16_t>(fshl32(prev, a, 14u)),
              static_cast<uint16_t>(a >> 11), static_cast<uint16_t>(a >> 4), 0u);
        emit4(static_cast<uint16_t>(fshl32(a, b, 3u)), static_cast<uint16_t>(fshl32(a, b, 10u)),
              static_cast<uint16_t>(b >> 15), static_cast<uint16_t>(b >> 8), 16u);
        emit4(static_cast<uint16_t>(b >> 1), static_cast<uint16_t>(fshl32(b, c, 6u)),
              static_cast<uint16_t>(fshl32(b, c, 13u)), static_cast<uint16_t>(c >> 12), 32u);
        emit4(static_cast<uint16_t>(c >> 5), static_cast<uint16_t>((c << 2) | (d >> 14)),
              static_cast<uint16_t>((c << 9) | (d >> 7)), d_s, 48u);
        prev = d;
    } else { // r == 8u
        const uint4 v = reinterpret_cast<const uint4*>(chunk)[g * 32u + lane];
        const uint32_t a = v.x, b = v.y, c = v.z, d = v.w;
        emit4(static_cast<uint16_t>(fshl32(prev, a, 8u)), static_cast<uint16_t>(a >> 16),
              static_cast<uint16_t>(a >> 8), static_cast<uint16_t>(a), 0u);
        emit4(static_cast<uint16_t>(fshl32(a, b, 8u)), static_cast<uint16_t>(b >> 16),
              static_cast<uint16_t>(b >> 8), static_cast<uint16_t>(b), 16u);
        emit4(static_cast<uint16_t>(fshl32(b, c, 8u)), static_cast<uint16_t>(c >> 16),
              static_cast<uint16_t>(c >> 8), static_cast<uint16_t>(c), 32u);
        emit4(static_cast<uint16_t>(fshl32(c, d, 8u)), static_cast<uint16_t>(d >> 16),
              static_cast<uint16_t>(d >> 8), static_cast<uint16_t>(d), 48u);
        prev = d;
    }
}

// Streaming BM=32, BN=32, BK=64 RDNA 3.5 FP16 WMMA Grouped Trellis MoE!
// Exact 1-to-1 match between Trellis group g (64 cols x 32 rows) and WMMA BK=64 x BN=32.
// BM=128 (4x 32-token slices per Trellis unpack -> cuts Trellis DRAM reads & Viterbi dequants 2.5-4x!).
// LDS: 8 KB (sh_lut) + 17 KB (s_w[4][32][68]) + 4.25 KB (s_x[32][68]) + 1 KB (s_tids/s_wts[128]) = 30.8 KB (< 32 KB -> 2 WGs/CU!).
// Grid: (72, n_experts, 1), Block: 128 (4 waves: wave_n = wave & 1, wave_m = wave >> 1 -> 16x16 per wave!).
template <bool GATHER_X, int N_CHUNKS>
__global__ void __launch_bounds__(128, 2) k_fv51_moe_wmma(
    const uint8_t* __restrict__ pay,
    const __half* __restrict__ al,
    const uint4* __restrict__ meta,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tok_idx,
    const float* __restrict__ exp_weights,
    const half4_t* __restrict__ x_rot,
    const half4_t* __restrict__ exp_cb128k,
    float* __restrict__ y_out,
    const uint8_t* __restrict__ skip_expert,
    int n_experts) {
#if FV51_HAS_GFX11_WMMA
    const uint32_t row_blk = blockIdx.x;
    const uint32_t expert = blockIdx.y;
    if (static_cast<int>(expert) >= n_experts) return;
    // When skip_expert[expert] != 0, XDNA2 NPU handles slices 0..1 (cols 0..2048, row_blk < 64)
    // while GPU computes only the trailing 256 cols (row_blk 64..71), avoiding a 75%-padded 3rd NPU slice!
    if (skip_expert != nullptr && skip_expert[expert] != 0u && row_blk < 64u) return;

    const int start = exp_offsets[expert];
    const int end = exp_offsets[expert + 1u];
    if (start >= end) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t hi = lane >> 4;
    const uint32_t wave_n = wave & 1u;
    const uint32_t wave_m = wave >> 1;
    const uint32_t n_base = wave_n * 16u;
    const uint32_t m_base = wave_m * 16u;
    const uint32_t n_row = row_blk * 32u + n_base + l16;

    const uint4 m = meta[expert];
    const uint32_t r = GATHER_X ? m.x : m.y;
    const size_t off = static_cast<size_t>(GATHER_X ? m.z : m.w);
    const size_t x_row_h4 = GATHER_X ? 576u : 288u;

    __shared__ uint64_t sh_lut[1024];
    __shared__ _Float16 s_w[N_CHUNKS][32][68];
    __shared__ _Float16 s_x[32][68];
    __shared__ int32_t s_tids[128];
    __shared__ float s_wts[128];

    load_lut1024_lds<128>(exp_cb128k, sh_lut, tid);
    const float scale = __half2float(al[static_cast<size_t>(expert) * 2304u + n_row]) * kTrellisScale;

    for (int p0 = start; p0 < end; p0 += 128) {
        const int mc = min(128, end - p0);
        const int n_m32 = (mc + 31) >> 5; // 1..4
        if (static_cast<int>(tid) < mc) {
            const int pos = p0 + static_cast<int>(tid);
            s_tids[tid] = exp_tok_idx[pos];
            s_wts[tid] = exp_weights ? exp_weights[pos] : 1.0f;
        } else {
            s_tids[tid] = 0;
            s_wts[tid] = 0.0f;
        }
        __syncthreads();

        fv51_f32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
        fv51_f32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};
        fv51_f32x8 c2 = {0, 0, 0, 0, 0, 0, 0, 0};
        fv51_f32x8 c3 = {0, 0, 0, 0, 0, 0, 0, 0};

        const uint8_t* my_chunk = nullptr;
        uint32_t my_prev = 0u;
        if (static_cast<int>(wave) < N_CHUNKS) {
            const size_t chunk_idx = static_cast<size_t>(row_blk) * static_cast<size_t>(N_CHUNKS) + wave;
            my_chunk = pay + off + chunk_idx * static_cast<size_t>(r * 576u);
            my_prev = trellis_init_prev(my_chunk, r, lane);
        }

        for (uint32_t g = 0u; g < 9u; ++g) {
            if (static_cast<int>(wave) < N_CHUNKS) {
                trellis_unpack_group_f16(my_chunk, r, g, lane, my_prev, sh_lut, &s_w[wave][lane][0]);
            }
            __syncthreads();

            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                const size_t k_h4 = static_cast<size_t>(ch) * 144u + g * 16u;
                // Load B weight fragments ONCE into registers and reuse across all 1..4 M-slices!
                fv51_f16x16 b0, b1, b2, b3;
                __builtin_memcpy(&b0, &s_w[ch][n_base + l16][0],  sizeof(b0));
                __builtin_memcpy(&b1, &s_w[ch][n_base + l16][16], sizeof(b1));
                __builtin_memcpy(&b2, &s_w[ch][n_base + l16][32], sizeof(b2));
                __builtin_memcpy(&b3, &s_w[ch][n_base + l16][48], sizeof(b3));

                for (int mi = 0; mi < n_m32; ++mi) {
                    const int m_off = mi * 32;
                    const int mc_sub = min(32, mc - m_off);
                    const int m_pad = (mc_sub + 15) & ~15;
                    const int n_h4 = m_pad << 4;
                    for (int e4 = static_cast<int>(tid); e4 < n_h4; e4 += 128) {
                        const int m_ld = e4 >> 4;
                        const int k_ld = (e4 & 15) << 2;
                        if (m_ld < mc_sub) {
                            const int x_row = GATHER_X ? s_tids[m_off + m_ld] : (p0 + m_off + m_ld);
                            const half4_t xv = x_rot[static_cast<size_t>(x_row) * x_row_h4 + k_h4 + (e4 & 15)];
                            std::memcpy(&s_x[m_ld][k_ld], &xv, 8);
                        } else {
                            const uint64_t zero = 0u;
                            std::memcpy(&s_x[m_ld][k_ld], &zero, 8);
                        }
                    }
                    __syncthreads();

                    if (static_cast<int>(m_base) < mc_sub) {
                        fv51_f16x16 a0, a1, a2, a3;
                        __builtin_memcpy(&a0, &s_x[m_base + l16][0],  sizeof(a0));
                        __builtin_memcpy(&a1, &s_x[m_base + l16][16], sizeof(a1));
                        __builtin_memcpy(&a2, &s_x[m_base + l16][32], sizeof(a2));
                        __builtin_memcpy(&a3, &s_x[m_base + l16][48], sizeof(a3));
                        fv51_f32x8 acc = (mi == 0) ? c0 : (mi == 1) ? c1 : (mi == 2) ? c2 : c3;
                        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc);
                        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc);
                        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b2, acc);
                        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b3, acc);
                        if (mi == 0) c0 = acc;
                        else if (mi == 1) c1 = acc;
                        else if (mi == 2) c2 = acc;
                        else c3 = acc;
                    }
                    __syncthreads();
                }
            }
        }

        auto store_sub = [&](int mi, const fv51_f32x8& cv) {
            const int m_off = mi * 32;
            const int mc_sub = min(32, mc - m_off);
            if (static_cast<int>(m_base) < mc_sub) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m_loc = static_cast<int>(m_base) + 2 * i + static_cast<int>(hi);
                    if (m_loc < mc_sub) {
                        if constexpr (GATHER_X) {
                            y_out[static_cast<size_t>(p0 + m_off + m_loc) * 2304u + n_row] = cv[i] * scale;
                        } else {
                            atomicAdd(&y_out[static_cast<size_t>(s_tids[m_off + m_loc]) * 2304u + n_row],
                                      cv[i] * scale * s_wts[m_off + m_loc]);
                        }
                    }
                }
            }
        };
        store_sub(0, c0);
        if (n_m32 > 1) store_sub(1, c1);
        if (n_m32 > 2) store_sub(2, c2);
        if (n_m32 > 3) store_sub(3, c3);
        __syncthreads();
    }
#else
    (void)pay; (void)al; (void)meta; (void)exp_offsets; (void)exp_tok_idx;
    (void)exp_weights; (void)x_rot; (void)exp_cb128k; (void)y_out; (void)skip_expert; (void)n_experts;
#endif
}

// ============================================================================
// 8. NPU Staging Helpers (Coalesced NF4 & Single-Expert Trellis -> Row-Major FP16)
// ============================================================================

// Unpack NF4-g128 rows [row0 .. row0 + valid_rows) into row-major FP16 [valid_rows, in_cols].
// row0 must be a multiple of 32. Grid: ((valid_rows + 31) / 32, in_cols / 128), Block: 128.
__global__ void __launch_bounds__(128) k_fv51_dequant_nf4_slice_f16(
    const uint4* __restrict__ pay,
    const __half* __restrict__ sc,
    __half2* __restrict__ dst_h2,
    int in_cols, int row0, int valid_rows) {
    const uint32_t rb_local = blockIdx.x;
    const uint32_t rb_glob = (static_cast<uint32_t>(row0) >> 5) + rb_local;
    const uint32_t g = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = static_cast<uint32_t>(in_cols) >> 7;
    const size_t idx_g = static_cast<size_t>(rb_glob) * groups + g;

    __shared__ __half2 sh[32][64];
    const __half2 sc2 = __half2half2(sc[idx_g * 32u + lane]);
    const uint4 w = pay[idx_g * 128u + wave * 32u + lane];
    const uint32_t words[4] = {w.x, w.y, w.z, w.w};
    const uint32_t o0 = wave * 16u;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t wd = words[j];
        const uint32_t o = o0 + j * 4u;
        sh[lane][o + 0u] = __hmul2(u32_to_h2(kNf4PairU32[wd & 0xFFu]), sc2);
        sh[lane][o + 1u] = __hmul2(u32_to_h2(kNf4PairU32[(wd >> 8) & 0xFFu]), sc2);
        sh[lane][o + 2u] = __hmul2(u32_to_h2(kNf4PairU32[(wd >> 16) & 0xFFu]), sc2);
        sh[lane][o + 3u] = __hmul2(u32_to_h2(kNf4PairU32[wd >> 24]), sc2);
    }
    __syncthreads();

    const uint32_t row_in_iter = tid >> 4; // 0..7
    const uint32_t col4 = tid & 15u;       // 0..15 (x4 half2 = 8 FP16)
    const size_t row_stride_h2 = static_cast<size_t>(in_cols) >> 1;
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t r_loc = it * 8u + row_in_iter;
        const uint32_t r_out = rb_local * 32u + r_loc;
        if (static_cast<int>(r_out) < valid_rows) {
            uint4 v;
            std::memcpy(&v, &sh[r_loc][col4 * 4u], 16);
            *reinterpret_cast<uint4*>(dst_h2 + static_cast<size_t>(r_out) * row_stride_h2 +
                                      g * 64u + col4 * 4u) = v;
        }
    }
}

// Unpack ONE MoE expert's Trellis slice [row0 .. row0 + valid_rows, 0 .. N_CHUNKS*576) to FP16.
// Grid: ((valid_rows + 31) / 32), Block: 128 (4 waves -> all N_CHUNKS chunks in parallel!).
template <bool IS_GU, int N_CHUNKS>
__global__ void __launch_bounds__(128) k_fv51_dequant_trellis_expert_f16(
    const uint8_t* __restrict__ pay,
    const __half* __restrict__ al,
    const uint4* __restrict__ meta,
    const half4_t* __restrict__ exp_cb128k,
    __half* __restrict__ dst_f16,
    int expert, int row0, int valid_rows) {
    const uint32_t rb_local = blockIdx.x;
    const uint32_t row_blk = (static_cast<uint32_t>(row0) >> 5) + rb_local;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint4 m = meta[expert];
    const uint32_t r = IS_GU ? m.x : m.y;
    const size_t off = static_cast<size_t>(IS_GU ? m.z : m.w);
    const size_t in_cols = static_cast<size_t>(N_CHUNKS) * 576u;

    __shared__ uint64_t sh_lut[1024];
    __shared__ _Float16 sh_w[N_CHUNKS][32][64];
    load_lut1024_lds<128>(exp_cb128k, sh_lut, tid);

    const uint32_t r_glob = row_blk * 32u + lane;
    const float sc_f = (r_glob < 2304u)
        ? (__half2float(al[static_cast<size_t>(expert) * 2304u + r_glob]) * kTrellisScale)
        : 0.0f;
    const __half2 sc2 = __float2half2_rn(sc_f);

    const uint8_t* my_chunk = nullptr;
    uint32_t my_prev = 0u;
    if (static_cast<int>(wave) < N_CHUNKS) {
        const size_t chunk_idx = static_cast<size_t>(row_blk) * static_cast<size_t>(N_CHUNKS) + wave;
        my_chunk = pay + off + chunk_idx * static_cast<size_t>(r * 576u);
        my_prev = trellis_init_prev(my_chunk, r, lane);
    }

    const uint32_t row_in_iter = tid >> 3; // 0..15
    const uint32_t col8 = tid & 7u;        // 0..7 (8 FP16 = 16 B)

    for (uint32_t g = 0u; g < 9u; ++g) {
        if (static_cast<int>(wave) < N_CHUNKS) {
            _Float16* dst_row = &sh_w[wave][lane][0];
            trellis_unpack_group_f16(my_chunk, r, g, lane, my_prev, sh_lut, dst_row);
            __half2* h2p = reinterpret_cast<__half2*>(dst_row);
#pragma unroll
            for (int k = 0; k < 32; ++k) h2p[k] = __hmul2(h2p[k], sc2);
        }
        __syncthreads();

        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            const size_t col_base = static_cast<size_t>(ch) * 576u + static_cast<size_t>(g) * 64u + col8 * 8u;
#pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t r_loc = it * 16u + row_in_iter;
                const uint32_t r_out = rb_local * 32u + r_loc;
                if (static_cast<int>(r_out) < valid_rows) {
                    uint4 v;
                    std::memcpy(&v, &sh_w[ch][r_loc][col8 * 8u], 16);
                    *reinterpret_cast<uint4*>(dst_f16 + static_cast<size_t>(r_out) * in_cols + col_base) = v;
                }
            }
        }
        __syncthreads();
    }
}

// Bit-identical v8bfp16ebs8 8-element encoder (matches src/npu/npu_stage.cu::NpuEncodeGroupPacked<true>).
__device__ __forceinline__ void fv51_bfp16_encode8(const float* v,
                                                   uint32_t& u0, uint32_t& u1, uint32_t& u2) {
    unsigned max_exp = 0u;
    float max_pos = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        max_exp = max(max_exp, (__float_as_uint(v[i]) >> 23) & 0xFFu);
        max_pos = fmaxf(max_pos, v[i]);
    }
    if (max_exp >= 7u && max_exp < 255u) {
        const float step0 = __uint_as_float((max_exp - 6u) << 23);
        if (max_pos >= 127.5f * step0) {
            const float inv0 = __uint_as_float((260u - max_exp) << 23);
            const float inv1 = inv0 * 0.5f;
            const float step1 = step0 * 2.0f;
            float err0 = 0.0f, err1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float q0 = fminf(127.0f, fmaxf(-128.0f, rintf(v[i] * inv0)));
                const float q1 = fminf(127.0f, fmaxf(-128.0f, rintf(v[i] * inv1)));
                const float d0 = v[i] - q0 * step0;
                const float d1 = v[i] - q1 * step1;
                err0 += d0 * d0;
                err1 += d1 * d1;
            }
            if (err1 < err0) max_exp += 1u;
        }
    }
    const float inv = __uint_as_float(max_exp >= 7u ? (260u - max_exp) << 23 : 0u);
    uint32_t qb[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float q = fminf(127.0f, fmaxf(-128.0f, rintf(v[i] * inv)));
        qb[i] = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    }
    u0 = (max_exp & 0xFFu) | (qb[0] << 8) | (qb[1] << 16) | (qb[2] << 24);
    u1 = qb[3] | (qb[4] << 8) | (qb[5] << 16) | (qb[6] << 24);
    u2 = qb[7];
}

__device__ __forceinline__ uint32_t fv51_read_packed_u32(const uint32_t* p, uint32_t w) {
    const uint32_t bo = w * 4u;
    const uint32_t g0 = bo / 9u;
    const uint32_t r0 = bo % 9u;
    const uint32_t* gp = p + g0 * 3u;
    if (r0 == 0u) return gp[0];
    if (r0 < 4u) return (gp[0] >> (r0 * 8u)) | (gp[1] << (32u - r0 * 8u));
    if (r0 == 4u) return gp[1];
    if (r0 == 5u) return (gp[1] >> 8) | (gp[2] << 24);
    if (r0 == 6u) return (gp[1] >> 16) | (gp[2] << 16) | (gp[3] << 24);
    if (r0 == 7u) return (gp[1] >> 24) | (gp[2] << 8) | (gp[3] << 16);
    return gp[2] | (gp[3] << 8);
}

// Direct fused Trellis -> XDNA2 v8bfp16ebs8 weight encoder (zero intermediate FP16 DRAM traffic!).
// Eliminates 27+ GB/chunk of d_w_f16 DRAM writes/reads and halves NPU staging kernel launches!
// Grid: (32) covering all 1024 output cols of one NPU slice (tile_n=128, tile_k=64), Block: 128.
template <bool IS_GU, int N_CHUNKS>
__global__ void __launch_bounds__(128, 2) k_fv51_dequant_trellis_expert_bfp16(
    const uint8_t* __restrict__ pay,
    const __half* __restrict__ al,
    const uint4* __restrict__ meta,
    const half4_t* __restrict__ exp_cb128k,
    uint8_t* __restrict__ dst_bfp16,
    int expert, int row0, int valid_rows) {
    const uint32_t rb_local = blockIdx.x;  // 0..31 (32 rows per block -> 1024 cols total)
    const uint32_t row_blk = (static_cast<uint32_t>(row0) >> 5) + rb_local;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint4 m = meta[expert];
    const uint32_t r = IS_GU ? m.x : m.y;
    const size_t off = static_cast<size_t>(IS_GU ? m.z : m.w);
    constexpr uint32_t kTilesK = static_cast<uint32_t>(N_CHUNKS) * 9u; // 36 (gu) or 18 (dn)

    __shared__ uint64_t sh_lut[1024];
    __shared__ _Float16 sh_w[N_CHUNKS][32][64];
    __shared__ __align__(16) uint32_t lds_packed[128 * 3 + 1];
    load_lut1024_lds<128>(exp_cb128k, sh_lut, tid);

    const uint32_t r_glob = row_blk * 32u + lane;
    const float sc_f = (r_glob < 2304u)
        ? (__half2float(al[static_cast<size_t>(expert) * 2304u + r_glob]) * kTrellisScale)
        : 0.0f;
    const __half2 sc2 = __float2half2_rn(sc_f);

    const uint8_t* my_chunk = nullptr;
    uint32_t my_prev = 0u;
    if (static_cast<int>(wave) < N_CHUNKS && rb_local * 32u < static_cast<uint32_t>(valid_rows)) {
        const size_t chunk_idx = static_cast<size_t>(row_blk) * static_cast<size_t>(N_CHUNKS) + wave;
        my_chunk = pay + off + chunk_idx * static_cast<size_t>(r * 576u);
        my_prev = trellis_init_prev(my_chunk, r, lane);
    }

    const uint32_t tile_col = rb_local >> 2;             // 0..7 (8 tiles of tile_n=128)
    const uint32_t sc2_base = (rb_local & 3u) * 2u;      // 0, 2, 4, 6
    const uint32_t cib = tid & 7u;                       // 0..7
    const uint32_t blk8 = (tid >> 3) & 1u;               // 0..1
    const uint32_t sr = tid >> 4;                        // 0..7 (kk offset = sr * 8)

    for (uint32_t g = 0u; g < 9u; ++g) {
        if (my_chunk != nullptr) {
            _Float16* dst_row = &sh_w[wave][lane][0];
            trellis_unpack_group_f16(my_chunk, r, g, lane, my_prev, sh_lut, dst_row);
            __half2* h2p = reinterpret_cast<__half2*>(dst_row);
#pragma unroll
            for (int k = 0; k < 32; ++k) h2p[k] = __hmul2(h2p[k], sc2);
        }
        __syncthreads();

        for (uint32_t ch = 0u; ch < static_cast<uint32_t>(N_CHUNKS); ++ch) {
            const uint32_t tile_row = ch * 9u + g;
            const size_t tile = static_cast<size_t>(tile_col) * kTilesK + tile_row;
#pragma unroll
            for (uint32_t half_r = 0u; half_r < 2u; ++half_r) {
                const uint32_t r_loc = half_r * 16u + blk8 * 8u + cib;
                const uint32_t nn = rb_local * 32u + r_loc;
                float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (static_cast<int>(nn) < valid_rows) {
                    const __half* hp = reinterpret_cast<const __half*>(&sh_w[ch][r_loc][sr * 8u]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) v[i] = __half2float(hp[i]);
                }
                uint32_t u0, u1, u2;
                fv51_bfp16_encode8(v, u0, u1, u2);
                lds_packed[tid * 3u + 0u] = u0;
                lds_packed[tid * 3u + 1u] = u1;
                lds_packed[tid * 3u + 2u] = u2;
                __syncthreads();

                // 128 groups * 9 bytes = 1152 bytes = 72 exact aligned uint4 stores!
                if (tid < 72u) {
                    const size_t g_base = tile * 1024u + static_cast<size_t>(sc2_base + half_r) * 128u;
                    uint4* dst4 = reinterpret_cast<uint4*>(dst_bfp16 + g_base * 9u);
                    const uint32_t w0 = tid * 4u;
                    dst4[tid] = make_uint4(
                        fv51_read_packed_u32(lds_packed, w0 + 0u),
                        fv51_read_packed_u32(lds_packed, w0 + 1u),
                        fv51_read_packed_u32(lds_packed, w0 + 2u),
                        fv51_read_packed_u32(lds_packed, w0 + 3u));
                }
                __syncthreads();
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_fv51_eora_a_add_cols(
    const half4_t* __restrict__ eora_a,
    const float4* __restrict__ eora_t,
    float* __restrict__ out,
    int rows, int col_start, int col_count, int out_cols) {
    const int c_loc = static_cast<int>(blockIdx.x * 256u + threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (c_loc >= col_count || row >= rows) return;
    const int col = col_start + c_loc;
    if (col >= out_cols) return;
    const uint32_t rb = static_cast<uint32_t>(col) >> 5;
    const uint32_t lane = static_cast<uint32_t>(col) & 31u;
    out[static_cast<size_t>(row) * static_cast<size_t>(out_cols) + col] +=
        eora_a_dot(eora_a, eora_t, rb, lane, static_cast<uint32_t>(row));
}

// ============================================================================
// 8. Neutrino-2 FEAG3M01 (Eagle-3 v2 NF4) Drafter Helpers
// ============================================================================

__global__ void __launch_bounds__(256) k_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int n) {
    const int i = static_cast<int>(blockIdx.x * 256u + threadIdx.x);
    if (i < n) dst[i] = __float2half(src[i]);
}

// One block per token: computes RMS of all 4 taps, fuses per-channel into 4 streams,
// and applies per-layer dflare_norm + input_dflare_norm (last token -> in_feat_last_out).
__global__ void __launch_bounds__(256) k_feag_fuse_taps(
    const float* __restrict__ tap0,
    const float* __restrict__ tap1,
    const float* __restrict__ tap2,
    const float* __restrict__ tap3,
    const float* __restrict__ tap_norm0,
    const float* __restrict__ tap_norm1,
    const float* __restrict__ tap_norm2,
    const float* __restrict__ tap_norm3,
    const float* __restrict__ fuse_ch,
    const float* __restrict__ dn0,
    const float* __restrict__ dn1,
    const float* __restrict__ dn2,
    const float* __restrict__ in_dn,
    float* __restrict__ cf0_out,
    float* __restrict__ cf1_out,
    float* __restrict__ cf2_out,
    float* __restrict__ in_feat_last_out,
    int n_tok, int D, float rms_eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tok) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const size_t off = static_cast<size_t>(t) * static_cast<size_t>(D);

    const float* ts[4] = {tap0 + off, tap1 + off, tap2 + off, tap3 + off};
    const float* tns[4] = {tap_norm0, tap_norm1, tap_norm2, tap_norm3};
    const float* dns[4] = {dn0, dn1, dn2, in_dn};
    const bool do_in = (t == n_tok - 1) && (in_feat_last_out != nullptr);
    const int n_out = do_in ? 4 : 3;

    __shared__ float s_red[4][8];
    __shared__ float s_inv[4];

    // 1. Compute inv_rms for all 4 input taps.
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = tid; i < D; i += 256) {
        const float v0 = ts[0][i], v1 = ts[1][i], v2 = ts[2][i], v3 = ts[3][i];
        ss[0] = fmaf(v0, v0, ss[0]);
        ss[1] = fmaf(v1, v1, ss[1]);
        ss[2] = fmaf(v2, v2, ss[2]);
        ss[3] = fmaf(v3, v3, ss[3]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float ws = wave32_sum(ss[k]);
        if (lane == 0) s_red[k][wave] = ws;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
        s_inv[tid] = rsqrtf(tot / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float ir0 = s_inv[0], ir1 = s_inv[1], ir2 = s_inv[2], ir3 = s_inv[3];

    // 2. Fuse per-channel and compute inv_rms for each output stream (r = 0..n_out-1).
    float oss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = tid; i < D; i += 256) {
        const float a0 = ts[0][i] * ir0 * tns[0][i];
        const float a1 = ts[1][i] * ir1 * tns[1][i];
        const float a2 = ts[2][i] * ir2 * tns[2][i];
        const float a3 = ts[3][i] * ir3 * tns[3][i];
        for (int r = 0; r < n_out; ++r) {
            const float* fr = fuse_ch + static_cast<size_t>(r) * 4u * static_cast<size_t>(D);
            const float v = fmaf(fr[0 * D + i], a0,
                            fmaf(fr[1 * D + i], a1,
                            fmaf(fr[2 * D + i], a2, fr[3 * D + i] * a3)));
            oss[r] = fmaf(v, v, oss[r]);
            if (r == 0) cf0_out[off + i] = v;
            else if (r == 1) cf1_out[off + i] = v;
            else if (r == 2) cf2_out[off + i] = v;
            else in_feat_last_out[i] = v;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float ws = wave32_sum(oss[r]);
        if (lane == 0) s_red[r][wave] = ws;
    }
    __syncthreads();
    if (tid < n_out) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
        s_inv[tid] = rsqrtf(tot / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();

    // 3. Apply per-stream dflare_norm in-place.
    for (int i = tid; i < D; i += 256) {
        cf0_out[off + i] *= s_inv[0] * dns[0][i];
        cf1_out[off + i] *= s_inv[1] * dns[1][i];
        cf2_out[off + i] *= s_inv[2] * dns[2][i];
        if (do_in) in_feat_last_out[i] *= s_inv[3] * dns[3][i];
    }
}

__global__ void __launch_bounds__(256) k_feag_step_input(
    const float* __restrict__ emb,
    const float* __restrict__ feat,
    const float* __restrict__ rec_norm,
    const float* __restrict__ gate,
    const float* __restrict__ step_bias,
    float* __restrict__ out,
    int D, float rms_eps) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float inv_r = 1.0f;
    if (rec_norm != nullptr) {
        float ss = 0.0f;
        for (int i = tid; i < D; i += 256) {
            const float v = feat[i];
            ss = fmaf(v, v, ss);
        }
        ss = wave32_sum(ss);
        __shared__ float red[8];
        if (lane == 0) red[wave] = ss;
        __syncthreads();
        __shared__ float s_inv;
        if (tid == 0) {
            float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
            s_inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
        }
        __syncthreads();
        inv_r = s_inv;
    }

    for (int i = tid; i < D; i += 256) {
        const float f = rec_norm ? (feat[i] * inv_r * rec_norm[i]) : feat[i];
        out[i] = emb[i] + gate[i] * f + step_bias[i];
    }
}

// Causal single-token GQA attention: Grid (n_head, 1, 1), Block 512 (16 waves x 32 lanes).
// Hoisted pow2 ctx_mask (zero integer % div!), hardware v_dot2_f32_f16, 4-way pipelined wave32_sum + exp2f!
template <bool OUT_F16>
__global__ void __launch_bounds__(512) k_feag_attn_step_t(
    const float* __restrict__ q,
    const __half* __restrict__ ctx_k_f16,
    const __half* __restrict__ ctx_v_f16,
    const float* __restrict__ draft_k,
    const float* __restrict__ draft_v,
    const int32_t* __restrict__ apos_dev,
    int n_draft, int ctx_cap,
    int n_head, int n_kv, int head_dim,
    void* __restrict__ out) {
    const int h = static_cast<int>(blockIdx.x);
    if (h >= n_head) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;   // 0..15
    const int lane = tid & 31;
    const int kh = h / (n_head / n_kv);
    const int kv_dim = n_kv * head_dim;

    const int apos = *apos_dev;
    const int c0 = (apos > ctx_cap) ? (apos - ctx_cap) : 0;
    const int n_ctx = apos - c0;
    const int ctx_mask = (ctx_cap > 0 && (ctx_cap & (ctx_cap - 1)) == 0) ? (ctx_cap - 1) : 0;

    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_l2 = rsqrtf(static_cast<float>(head_dim)) * kLog2E;
    const float4 qv = reinterpret_cast<const float4*>(q + static_cast<size_t>(h) * head_dim)[lane];
    const float4 qs = make_float4(qv.x * scale_l2, qv.y * scale_l2, qv.z * scale_l2, qv.w * scale_l2);
    const half4_t qh = { __floats2half2_rn(qs.x, qs.y), __floats2half2_rn(qs.z, qs.w) };

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const size_t kh_off = static_cast<size_t>(kh) * head_dim;

    // 1. Context KV loop (4-way pipelined wave32_sum + branchless exp2f)
    int idx = wave;
    for (; idx + 48 < n_ctx; idx += 64) {
        const int i0 = c0 + idx;
        const int i1 = c0 + idx + 16;
        const int i2 = c0 + idx + 32;
        const int i3 = c0 + idx + 48;
        const size_t s0 = static_cast<size_t>(ctx_mask ? (i0 & ctx_mask) : (i0 % ctx_cap)) * kv_dim + kh_off;
        const size_t s1 = static_cast<size_t>(ctx_mask ? (i1 & ctx_mask) : (i1 % ctx_cap)) * kv_dim + kh_off;
        const size_t s2 = static_cast<size_t>(ctx_mask ? (i2 & ctx_mask) : (i2 % ctx_cap)) * kv_dim + kh_off;
        const size_t s3 = static_cast<size_t>(ctx_mask ? (i3 & ctx_mask) : (i3 % ctx_cap)) * kv_dim + kh_off;

        const half4_t k0 = reinterpret_cast<const half4_t*>(ctx_k_f16 + s0)[lane];
        const half4_t k1 = reinterpret_cast<const half4_t*>(ctx_k_f16 + s1)[lane];
        const half4_t k2 = reinterpret_cast<const half4_t*>(ctx_k_f16 + s2)[lane];
        const half4_t k3 = reinterpret_cast<const half4_t*>(ctx_k_f16 + s3)[lane];

        float d0 = dot4_f32_h4(qh, k0, 0.0f);
        float d1 = dot4_f32_h4(qh, k1, 0.0f);
        float d2 = dot4_f32_h4(qh, k2, 0.0f);
        float d3 = dot4_f32_h4(qh, k3, 0.0f);

        d0 += __shfl_xor(d0, 16, 32); d1 += __shfl_xor(d1, 16, 32);
        d2 += __shfl_xor(d2, 16, 32); d3 += __shfl_xor(d3, 16, 32);
        d0 += __shfl_xor(d0,  8, 32); d1 += __shfl_xor(d1,  8, 32);
        d2 += __shfl_xor(d2,  8, 32); d3 += __shfl_xor(d3,  8, 32);
        d0 += __shfl_xor(d0,  4, 32); d1 += __shfl_xor(d1,  4, 32);
        d2 += __shfl_xor(d2,  4, 32); d3 += __shfl_xor(d3,  4, 32);
        d0 += __shfl_xor(d0,  2, 32); d1 += __shfl_xor(d1,  2, 32);
        d2 += __shfl_xor(d2,  2, 32); d3 += __shfl_xor(d3,  2, 32);
        d0 += __shfl_xor(d0,  1, 32); d1 += __shfl_xor(d1,  1, 32);
        d2 += __shfl_xor(d2,  1, 32); d3 += __shfl_xor(d3,  1, 32);

        const float4 v0 = load_half4_as_f4(reinterpret_cast<const half4_t*>(ctx_v_f16 + s0)[lane]);
        const float4 v1 = load_half4_as_f4(reinterpret_cast<const half4_t*>(ctx_v_f16 + s1)[lane]);
        const float4 v2 = load_half4_as_f4(reinterpret_cast<const half4_t*>(ctx_v_f16 + s2)[lane]);
        const float4 v3 = load_half4_as_f4(reinterpret_cast<const half4_t*>(ctx_v_f16 + s3)[lane]);

        const float m_new = fmaxf(m, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
        const float eo = (l > 0.0f) ? exp2f(m - m_new) : 0.0f;
        const float w0 = exp2f(d0 - m_new);
        const float w1 = exp2f(d1 - m_new);
        const float w2 = exp2f(d2 - m_new);
        const float w3 = exp2f(d3 - m_new);
        m = m_new;
        l = l * eo + (w0 + w1 + w2 + w3);
        a0 = fmaf(w3, v3.x, fmaf(w2, v2.x, fmaf(w1, v1.x, fmaf(w0, v0.x, a0 * eo))));
        a1 = fmaf(w3, v3.y, fmaf(w2, v2.y, fmaf(w1, v1.y, fmaf(w0, v0.y, a1 * eo))));
        a2 = fmaf(w3, v3.z, fmaf(w2, v2.z, fmaf(w1, v1.z, fmaf(w0, v0.z, a2 * eo))));
        a3 = fmaf(w3, v3.w, fmaf(w2, v2.w, fmaf(w1, v1.w, fmaf(w0, v0.w, a3 * eo))));
    }
    for (; idx < n_ctx; idx += 16) {
        const int ii = c0 + idx;
        const size_t base = static_cast<size_t>(ctx_mask ? (ii & ctx_mask) : (ii % ctx_cap)) * kv_dim + kh_off;
        const half4_t kh4 = reinterpret_cast<const half4_t*>(ctx_k_f16 + base)[lane];
        const float4 vv = load_half4_as_f4(reinterpret_cast<const half4_t*>(ctx_v_f16 + base)[lane]);
        const float dot = wave32_sum(dot4_f32_h4(qh, kh4, 0.0f));
        if (dot > m) {
            const float eo = (l > 0.0f) ? exp2f(m - dot) : 0.0f;
            l = l * eo + 1.0f;
            a0 = fmaf(a0, eo, vv.x); a1 = fmaf(a1, eo, vv.y);
            a2 = fmaf(a2, eo, vv.z); a3 = fmaf(a3, eo, vv.w);
            m = dot;
        } else {
            const float w = exp2f(dot - m);
            l += w;
            a0 = fmaf(w, vv.x, a0); a1 = fmaf(w, vv.y, a1);
            a2 = fmaf(w, vv.z, a2); a3 = fmaf(w, vv.w, a3);
        }
    }

    // 2. Draft KV tail (1..7 tokens, handled by waves 0..n_draft-1)
    if (wave < n_draft) {
        const size_t base = static_cast<size_t>(wave) * kv_dim + kh_off;
        const float4 kv = reinterpret_cast<const float4*>(draft_k + base)[lane];
        const float4 vv = reinterpret_cast<const float4*>(draft_v + base)[lane];
        const float dot = wave32_sum(fmaf(qs.x, kv.x, fmaf(qs.y, kv.y, fmaf(qs.z, kv.z, qs.w * kv.w))));
        if (dot > m) {
            const float eo = (l > 0.0f) ? exp2f(m - dot) : 0.0f;
            l = l * eo + 1.0f;
            a0 = fmaf(a0, eo, vv.x); a1 = fmaf(a1, eo, vv.y);
            a2 = fmaf(a2, eo, vv.z); a3 = fmaf(a3, eo, vv.w);
            m = dot;
        } else {
            const float w = exp2f(dot - m);
            l += w;
            a0 = fmaf(w, vv.x, a0); a1 = fmaf(w, vv.y, a1);
            a2 = fmaf(w, vv.z, a2); a3 = fmaf(w, vv.w, a3);
        }
    }

    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float4 s_a[16][32];
    if (lane == 0) { s_m[wave] = m; s_l[wave] = l; }
    s_a[wave][lane] = make_float4(a0, a1, a2, a3);
    __syncthreads();

    if (wave == 0) {
        float mg = -1e30f;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            if (s_l[w] > 0.0f) mg = fmaxf(mg, s_m[w]);
        }
        float lg = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = exp2f(s_m[w] - mg);
                lg += s_l[w] * sc;
                const float4 av = s_a[w][lane];
                o0 = fmaf(sc, av.x, o0);
                o1 = fmaf(sc, av.y, o1);
                o2 = fmaf(sc, av.z, o2);
                o3 = fmaf(sc, av.w, o3);
            }
        }
        const float inv = 1.0f / fmaxf(lg, 1e-30f);
        if constexpr (OUT_F16) {
            const half4_t oh = {
                __floats2half2_rn(o0 * inv, o1 * inv),
                __floats2half2_rn(o2 * inv, o3 * inv),
            };
            reinterpret_cast<half4_t*>(static_cast<__half*>(out) + static_cast<size_t>(h) * head_dim)[lane] = oh;
        } else {
            reinterpret_cast<float4*>(static_cast<float*>(out) + static_cast<size_t>(h) * head_dim)[lane] =
                make_float4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);
        }
    }
}

// Single-block softcap + argmax + softmax top-1 probability over 32,826 shortlist logits.
// Grid (1, 1, 1), Block 1024 (32 waves x 32 lanes): skips monotone tanhf in Pass 1!
__global__ void __launch_bounds__(1024) k_feag_shortlist_top1(
    const float* __restrict__ logits,
    const int32_t* __restrict__ vocab_ids,
    int n_vocab, float softcap,
    int32_t* __restrict__ out_tok,
    float* __restrict__ out_conf) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..31
    const int lane = tid & 31;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    // Pass 1: tanhf is strictly increasing, so argmax on raw logits == argmax on softcapped logits!
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < n_vocab; i += 1024) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    // Wave32 argmax
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        const float ov = __shfl_xor(best_v, s, 32);
        const int oi = __shfl_xor(best_i, s, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_val[32];
    __shared__ int s_idx[32];
    if (lane == 0) { s_val[wave] = best_v; s_idx[wave] = best_i; }
    __syncthreads();
    __shared__ float s_max;
    __shared__ int s_best;
    if (wave == 0) {
        float mv = s_val[lane];
        int mi = s_idx[lane];
#pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            const float ov = __shfl_xor(mv, s, 32);
            const int oi = __shfl_xor(mi, s, 32);
            if (ov > mv || (ov == mv && oi < mi)) {
                mv = ov;
                mi = oi;
            }
        }
        if (lane == 0) {
            s_max = (softcap > 0.0f) ? (softcap * tanhf(mv * inv_cap)) : mv;
            s_best = mi;
        }
    }
    __syncthreads();

    // Softmax denominator for top-1 confidence (log2-scaled exp2f!)
    constexpr float kLog2E = 1.4426950408889634f;
    const float mx = s_max;
    float sum_exp = 0.0f;
    for (int i = tid; i < n_vocab; i += 1024) {
        float v = logits[i];
        if (softcap > 0.0f) v = softcap * tanhf(v * inv_cap);
        const float d = v - mx;
        if (d > -20.0f) sum_exp += exp2f(d * kLog2E);
    }
    sum_exp = wave32_sum(sum_exp);
    if (lane == 0) s_val[wave] = sum_exp;
    __syncthreads();
    if (wave == 0) {
        const float tot = wave32_sum(s_val[lane]);
        if (lane == 0) {
            *out_tok = vocab_ids[s_best];
            *out_conf = 1.0f / fmaxf(tot, 1.0f);
        }
    }
}

// Single-block softcap + top-2 argmax + softmax top-2 probabilities over shortlist logits.
// Grid (1, 1, 1), Block 1024 (32 waves x 32 lanes): skips monotone tanhf in Pass 1!
__global__ void __launch_bounds__(1024) k_feag_shortlist_top2(
    const float* __restrict__ logits,
    const int32_t* __restrict__ vocab_ids,
    int n_vocab, float softcap,
    int32_t* __restrict__ out_tok2,
    float* __restrict__ out_conf2) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..31
    const int lane = tid & 31;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    auto push_cand = [](float& b1v, int& b1i, float& b2v, int& b2i, float v, int idx) {
        if (idx < 0) return;
        if (v > b1v || (v == b1v && idx < b1i)) {
            b2v = b1v; b2i = b1i;
            b1v = v;   b1i = idx;
        } else if (idx != b1i && (v > b2v || (v == b2v && idx < b2i))) {
            b2v = v;   b2i = idx;
        }
    };

    float b1v = -1e30f, b2v = -1e30f;
    int b1i = -1, b2i = -1;
    for (int i = tid; i < n_vocab; i += 1024) {
        push_cand(b1v, b1i, b2v, b2i, logits[i], i);
    }
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        const float o1v = __shfl_xor(b1v, s, 32);
        const int   o1i = __shfl_xor(b1i, s, 32);
        const float o2v = __shfl_xor(b2v, s, 32);
        const int   o2i = __shfl_xor(b2i, s, 32);
        push_cand(b1v, b1i, b2v, b2i, o1v, o1i);
        push_cand(b1v, b1i, b2v, b2i, o2v, o2i);
    }
    __shared__ float s_v1[32], s_v2[32];
    __shared__ int   s_i1[32], s_i2[32];
    if (lane == 0) {
        s_v1[wave] = b1v; s_i1[wave] = b1i;
        s_v2[wave] = b2v; s_i2[wave] = b2i;
    }
    __syncthreads();
    __shared__ float s_max1, s_max2;
    __shared__ int   s_best1, s_best2;
    if (wave == 0) {
        float m1v = s_v1[lane], m2v = s_v2[lane];
        int   m1i = s_i1[lane], m2i = s_i2[lane];
#pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            const float o1v = __shfl_xor(m1v, s, 32);
            const int   o1i = __shfl_xor(m1i, s, 32);
            const float o2v = __shfl_xor(m2v, s, 32);
            const int   o2i = __shfl_xor(m2i, s, 32);
            push_cand(m1v, m1i, m2v, m2i, o1v, o1i);
            push_cand(m1v, m1i, m2v, m2i, o2v, o2i);
        }
        if (lane == 0) {
            if (m1i < 0) m1i = 0;
            if (m2i < 0) m2i = (n_vocab > 1) ? (m1i == 0 ? 1 : 0) : m1i;
            s_max1 = (softcap > 0.0f) ? (softcap * tanhf(m1v * inv_cap)) : m1v;
            s_max2 = (softcap > 0.0f) ? (softcap * tanhf(m2v * inv_cap)) : m2v;
            s_best1 = m1i;
            s_best2 = m2i;
        }
    }
    __syncthreads();

    constexpr float kLog2E = 1.4426950408889634f;
    const float mx = s_max1;
    float sum_exp = 0.0f;
    for (int i = tid; i < n_vocab; i += 1024) {
        float v = logits[i];
        if (softcap > 0.0f) v = softcap * tanhf(v * inv_cap);
        const float d = v - mx;
        if (d > -20.0f) sum_exp += exp2f(d * kLog2E);
    }
    sum_exp = wave32_sum(sum_exp);
    if (lane == 0) s_v1[wave] = sum_exp;
    __syncthreads();
    if (wave == 0) {
        const float tot = wave32_sum(s_v1[lane]);
        if (lane == 0) {
            const float inv_tot = 1.0f / fmaxf(tot, 1.0f);
            out_tok2[0] = vocab_ids[s_best1];
            out_tok2[1] = vocab_ids[s_best2];
            out_conf2[0] = inv_tot;
            const float d2 = s_max2 - s_max1;
            out_conf2[1] = (d2 > -20.0f) ? (exp2f(d2 * kLog2E) * inv_tot) : 0.0f;
        }
    }
}

// Single-block exact sparse softmax shortlist extraction for lossless sampled speculative drafting.
// Grid (1), Block 1024: Pass 1 finds global argmax/max, Pass 2 computes exact full-vocab sum_exp
// and collects all entries within log_thresh of max into LDS (slot 0 reserved for argmax).
// Writes 1032-byte tki_feag_sparse_out_t (or count = -1 + exact max_p on overflow > 128).
__global__ void __launch_bounds__(1024) k_feag_shortlist_sparse(
    const float* __restrict__ logits,
    const int32_t* __restrict__ vocab_ids,
    int n_vocab, float softcap, float inv_temp, float log_thresh,
    tki_feag_sparse_out_t* __restrict__ out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (n_vocab <= 0) {
        if (tid == 0) { out->count = 0; out->max_p = 0.0f; }
        return;
    }
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    // Pass 1: monotone global max over raw logits
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < n_vocab; i += 1024) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        const float ov = __shfl_xor(best_v, s, 32);
        const int oi = __shfl_xor(best_i, s, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_val[32];
    __shared__ int s_idx[32];
    if (lane == 0) { s_val[wave] = best_v; s_idx[wave] = best_i; }
    __syncthreads();
    __shared__ float s_max;
    __shared__ int s_best;
    __shared__ int s_cnt;
    __shared__ int s_cand_i[128];
    __shared__ float s_cand_d[128];
    if (wave == 0) {
        float mv = s_val[lane];
        int mi = s_idx[lane];
#pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            const float ov = __shfl_xor(mv, s, 32);
            const int oi = __shfl_xor(mi, s, 32);
            if (ov > mv || (ov == mv && oi < mi)) {
                mv = ov;
                mi = oi;
            }
        }
        if (lane == 0) {
            const float mc = (softcap > 0.0f) ? (softcap * tanhf(mv * inv_cap)) : mv;
            s_max = mc * inv_temp;
            s_best = mi;
            s_cnt = 1;
            s_cand_i[0] = mi;
            s_cand_d[0] = 0.0f;
        }
    }
    __syncthreads();

    // Pass 2: exact full-vocab softmax denominator + sparse threshold collection
    constexpr float kLog2E = 1.4426950408889634f;
    const float mx = s_max;
    const int best_idx = s_best;
    float sum_exp = 0.0f;
    for (int i = tid; i < n_vocab; i += 1024) {
        float v = logits[i];
        if (softcap > 0.0f) v = softcap * tanhf(v * inv_cap);
        const float d = fminf(v * inv_temp - mx, 0.0f);
        if (d > -20.0f) sum_exp += exp2f(d * kLog2E);
        if (i != best_idx && d > log_thresh) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < 128) {
                s_cand_i[pos] = i;
                s_cand_d[pos] = d;
            }
        }
    }
    sum_exp = wave32_sum(sum_exp);
    if (lane == 0) s_val[wave] = sum_exp;
    __syncthreads();
    __shared__ float s_inv_tot;
    if (wave == 0) {
        const float tot = wave32_sum(s_val[lane]);
        if (lane == 0) {
            s_inv_tot = 1.0f / fmaxf(tot, 1.0f);
        }
    }
    __syncthreads();

    const int cnt = s_cnt;
    const float inv_tot = s_inv_tot;
    if (tid == 0) {
        out->count = (cnt <= 128) ? cnt : -1;
        out->max_p = inv_tot;
    }
    if (cnt <= 128 && tid < cnt) {
        out->ids[tid] = vocab_ids[s_cand_i[tid]];
        out->probs[tid] = exp2f(s_cand_d[tid] * kLog2E) * inv_tot;
    }
}

// Single-block fused RMSNorm -> optional FP16 and/or F32 outputs (eliminates D2D memcpy + f32_to_f16).
__global__ void __launch_bounds__(256) k_feag_rms_norm_out(
    const float* __restrict__ src,
    const float* __restrict__ w,
    __half* __restrict__ dst_f16,
    float* __restrict__ dst_f32,
    int D, float rms_eps) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    ss = wave32_sum(ss);
    __shared__ float red[8];
    if (lane == 0) red[wave] = ss;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        const float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
        s_inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int i = tid; i < D; i += 256) {
        const float y = src[i] * inv * w[i];
        if (dst_f16) dst_f16[i] = __float2half(y);
        if (dst_f32) dst_f32[i] = y;
    }
}

// Fused single-token NF4-g128 Q+K+V projection for FEAG3M01.
// Grid: (q_blks + 2 * kv_blks), Block: 192 (6 waves x 32 lanes).
__global__ void __launch_bounds__(192, 4) k_feag_qkv_nf4(
    const uint4* __restrict__ q_pay, const __half* __restrict__ q_sc,
    const uint4* __restrict__ k_pay, const __half* __restrict__ k_sc,
    const uint4* __restrict__ v_pay, const __half* __restrict__ v_sc,
    const half4_t* __restrict__ x_f16,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    int d, int q_dim, int kv_dim) {
    const uint32_t blk = blockIdx.x;
    const uint32_t q_blks = static_cast<uint32_t>((q_dim + 31) / 32);
    const uint32_t kv_blks = static_cast<uint32_t>((kv_dim + 31) / 32);

    const uint4* pay;
    const __half* sc;
    float* out;
    uint32_t rb;
    int out_cols;
    if (blk < q_blks) {
        pay = q_pay; sc = q_sc; out = q_out; rb = blk; out_cols = q_dim;
    } else if (blk < q_blks + kv_blks) {
        pay = k_pay; sc = k_sc; out = k_out; rb = blk - q_blks; out_cols = kv_dim;
    } else {
        pay = v_pay; sc = v_sc; out = v_out; rb = blk - q_blks - kv_blks; out_cols = kv_dim;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = static_cast<uint32_t>(d) >> 7;
    const uint32_t g0 = (wave * groups) / 6u;
    const uint32_t g1 = ((wave + 1u) * groups) / 6u;

    const float acc = nf4_g128_range_1r(pay, sc, x_f16, rb, lane, groups, g0, g1);
    __shared__ float red[6][32];
    red[wave][lane] = acc;
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = rb * 32u + lane;
        if (static_cast<int>(col) < out_cols) {
            out[col] = red[0][lane] + red[1][lane] + red[2][lane] +
                       red[3][lane] + red[4][lane] + red[5][lane];
        }
    }
}

// Fused single-token per-head RMSNorm + NeoX half-split RoPE for both Q and K.
// Grid: (n_head + n_kv), Block: head_dim (128).
__global__ void __launch_bounds__(128) k_feag_qk_rope(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const int32_t* __restrict__ pos_dev,
    float rope_theta, float rms_eps,
    int n_head, int n_kv, int head_dim) {
    const int blk = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (blk >= n_head + n_kv || d >= head_dim) return;

    const bool is_k = (blk >= n_head);
    const int h = is_k ? (blk - n_head) : blk;
    float* xp = (is_k ? k : q) + static_cast<size_t>(h) * head_dim;
    const float* nw = is_k ? k_norm : q_norm;

    __shared__ float s_x[256];
    __shared__ float sh[8];
    const float v = xp[d];
    const int wave = d >> 5;
    const int lane = d & 31;
    const float wsum = wave32_sum(v * v);
    if (lane == 0) sh[wave] = wsum;
    __syncthreads();
    const int n_waves = (head_dim + 31) >> 5;
    if (wave == 0) {
        float tot = (lane < n_waves) ? sh[lane] : 0.0f;
        tot = wave32_sum(tot);
        if (lane == 0) sh[0] = tot;
    }
    __syncthreads();
    const float inv = rsqrtf(sh[0] / static_cast<float>(head_dim) + rms_eps);
    s_x[d] = v * inv * nw[d];
    __syncthreads();

    const int half = head_dim >> 1;
    if (d < half) {
        const float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * d) / static_cast<float>(head_dim));
        const float ang = static_cast<float>(*pos_dev) * freq;
        float sv, cv;
        __sincosf(ang, &sv, &cv);
        const float x0 = s_x[d];
        const float x1 = s_x[d + half];
        xp[d]        = x0 * cv - x1 * sv;
        xp[d + half] = x0 * sv + x1 * cv;
    }
}

// Fused single-token NF4-g128 Gate+Up projection for FEAG3M01.
// Grid: (2 * inter_blks), Block: 192 (6 waves x 32 lanes).
__global__ void __launch_bounds__(192, 4) k_feag_gate_up_nf4(
    const uint4* __restrict__ g_pay, const __half* __restrict__ g_sc,
    const uint4* __restrict__ u_pay, const __half* __restrict__ u_sc,
    const half4_t* __restrict__ x_f16,
    float* __restrict__ g_out, float* __restrict__ u_out,
    int d, int inter) {
    const uint32_t blk = blockIdx.x;
    const uint32_t n_blks = static_cast<uint32_t>((inter + 31) / 32);
    const bool is_u = (blk >= n_blks);
    const uint32_t rb = is_u ? (blk - n_blks) : blk;
    const uint4* pay = is_u ? u_pay : g_pay;
    const __half* sc = is_u ? u_sc : g_sc;
    float* out = is_u ? u_out : g_out;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = static_cast<uint32_t>(d) >> 7;
    const uint32_t g0 = (wave * groups) / 6u;
    const uint32_t g1 = ((wave + 1u) * groups) / 6u;

    const float acc = nf4_g128_range_1r(pay, sc, x_f16, rb, lane, groups, g0, g1);
    __shared__ float red[6][32];
    red[wave][lane] = acc;
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = rb * 32u + lane;
        if (static_cast<int>(col) < inter) {
            out[col] = red[0][lane] + red[1][lane] + red[2][lane] +
                       red[3][lane] + red[4][lane] + red[5][lane];
        }
    }
}

// Fused SwiGLU -> FP16 output (eliminates standalone f32_to_f16).
__global__ void __launch_bounds__(256) k_feag_swiglu_f16(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __half* __restrict__ out_f16,
    int n) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) {
        const float g = gate[i];
        out_f16[i] = __float2half((g / (1.0f + __expf(-g))) * up[i]);
    }
}

// Fused single-token NF4-g128 projection + in-place residual add: accum[col] += W @ x_f16.
__global__ void __launch_bounds__(192, 4) k_feag_nf4_add(
    const uint4* __restrict__ pay,
    const __half* __restrict__ sc,
    const half4_t* __restrict__ x_f16,
    float* __restrict__ accum,
    int in_cols, int out_cols) {
    const uint32_t rb = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t groups = static_cast<uint32_t>(in_cols) >> 7;
    const uint32_t g0 = (wave * groups) / 6u;
    const uint32_t g1 = ((wave + 1u) * groups) / 6u;

    const float acc = nf4_g128_range_1r(pay, sc, x_f16, rb, lane, groups, g0, g1);
    __shared__ float red[6][32];
    red[wave][lane] = acc;
    __syncthreads();
    if (tid < 32u) {
        const uint32_t col = rb * 32u + lane;
        if (static_cast<int>(col) < out_cols) {
            accum[col] += red[0][lane] + red[1][lane] + red[2][lane] +
                          red[3][lane] + red[4][lane] + red[5][lane];
        }
    }
}

// ============================================================================
// 14. Experimental Gated INT8 dp4a Trellis MoE (TALUS_FV51_MOE_DP4A=1|2)
// ============================================================================

__device__ __forceinline__ int32_t dot4_i32_i8(uint32_t a, uint32_t b, int32_t acc) {
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1151__)
    return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a), true, static_cast<int32_t>(b), acc, false);
#else
    int32_t s = acc;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int8_t av = static_cast<int8_t>((a >> (i * 8)) & 0xFFu);
        int8_t bv = static_cast<int8_t>((b >> (i * 8)) & 0xFFu);
        s += static_cast<int32_t>(av) * static_cast<int32_t>(bv);
    }
    return s;
#endif
}

__device__ __forceinline__ uint32_t bfi_u32(uint32_t mask, uint32_t a, uint32_t b) {
    return (a & mask) | (b & ~mask);
}

__device__ __forceinline__ const uint4* uniform_ptr_u4_raw(const uint32_t* p) {
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1151__)
    const uint64_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32));
    return reinterpret_cast<const uint4*>((static_cast<uint64_t>(hi) << 32) | lo);
#else
    return reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint32_t trellis_hash16(uint16_t s) {
    const uint32_t s32 = static_cast<uint32_t>(s);
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1151__)
    uint32_t h = __umul24(s32 ^ (s32 >> 8), 34997u) & 0xFFFFu;
    h = __umul24(h ^ (h >> 7), 56109u) & 0xFFFFu;
#else
    uint32_t h = ((s32 ^ (s32 >> 8)) * 34997u) & 0xFFFFu;
    h = ((h ^ (h >> 7)) * 56109u) & 0xFFFFu;
#endif
    return h;
}

__device__ __forceinline__ uint32_t trellis_sign_mask(uint32_t h) {
    const uint32_t mm = (((h >> 10) & 0xFu) * 0x00204081u) & 0x01010101u;
    return (mm << 8u) - mm;
}

__device__ __forceinline__ uint32_t neg_i8x4(uint32_t v) {
    const int b0 = -static_cast<int>(static_cast<int8_t>(v & 0xFFu));
    const int b1 = -static_cast<int>(static_cast<int8_t>((v >> 8u) & 0xFFu));
    const int b2 = -static_cast<int>(static_cast<int8_t>((v >> 16u) & 0xFFu));
    const int b3 = -static_cast<int>(static_cast<int8_t>((v >> 24u) & 0xFFu));
    return (static_cast<uint32_t>(b0) & 0xFFu) |
           ((static_cast<uint32_t>(b1) & 0xFFu) << 8u) |
           ((static_cast<uint32_t>(b2) & 0xFFu) << 16u) |
           ((static_cast<uint32_t>(b3) & 0xFFu) << 24u);
}

// 8 KB LDS paired {pos, neg} int8x4 LUT from exact native exp_lut_i8[1024].
template <int NTHREADS>
__device__ __forceinline__ void load_lut1024_i8_pn_lds(
    const uint32_t* __restrict__ lut_i8_u32,
    uint64_t* __restrict__ sh_lut_pn,
    uint32_t tid) {
#pragma unroll
    for (uint32_t i = tid; i < 1024u; i += static_cast<uint32_t>(NTHREADS)) {
        const uint32_t p = lut_i8_u32[i];
        const uint32_t np = neg_i8x4(p);
        sh_lut_pn[i] = static_cast<uint64_t>(p) | (static_cast<uint64_t>(np) << 32u);
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t trellis_load_i8_lds(
    uint16_t s, const uint64_t* __restrict__ sh_lut_pn) {
    const uint32_t h = trellis_hash16(s);
    const uint32_t idx = ((h >> 9) ^ h) & 0x3FFu;
    const uint64_t pn = sh_lut_pn[idx];
    const uint32_t p  = static_cast<uint32_t>(pn);
    const uint32_t np = static_cast<uint32_t>(pn >> 32u);
    const uint32_t sh8 = (h >> 11) & 24u; // rot * 8 in {0, 8, 16, 24}
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1151__)
    const uint32_t pr  = __builtin_amdgcn_alignbit(p, p, sh8);
    const uint32_t npr = __builtin_amdgcn_alignbit(np, np, sh8);
#else
    const uint32_t pr  = (sh8 == 0u) ? p  : ((p  >> sh8) | (p  << (32u - sh8)));
    const uint32_t npr = (sh8 == 0u) ? np : ((np >> sh8) | (np << (32u - sh8)));
#endif
    return bfi_u32(trellis_sign_mask(h), npr, pr);
}

// Quantize rotated FP16 activations [n_rows, n_chunks * 576] into packed int8x4 u32 words
// with dynamic symmetric scales pre-divided by 32*127.
// Grid: (n_chunks, n_rows), Block: 288 (9 waves x 32 lanes = 1 wave per 64-element group).
template <bool PER_G64>
__global__ void __launch_bounds__(288) k_fv51_quant_x_i8(
    const __half2* __restrict__ x_rot_h2,
    uint32_t* __restrict__ x_i8_u32,
    float* __restrict__ x_sc_f32,
    int n_rows, int n_chunks) {
    const uint32_t chunk = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (static_cast<int>(chunk) >= n_chunks || static_cast<int>(row) >= n_rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t g = tid >> 5;       // 0..8 (64-element group)
    const uint32_t lane = tid & 31u;   // 0..31 (2 elements per lane)

    const size_t chunk_id = static_cast<size_t>(row) * static_cast<size_t>(n_chunks) + chunk;
    const float2 fv = __half22float2(x_rot_h2[chunk_id * 288u + g * 32u + lane]);
    float amax = fmaxf(fabsf(fv.x), fabsf(fv.y));
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    float use_amax = amax;
    if constexpr (!PER_G64) {
        __shared__ float sh_max[9];
        if (lane == 0u) sh_max[g] = amax;
        __syncthreads();
        float cmax = sh_max[0];
#pragma unroll
        for (int i = 1; i < 9; ++i) cmax = fmaxf(cmax, sh_max[i]);
        use_amax = cmax;
    }

    const float inv_s = (use_amax > 1e-12f) ? (127.0f / use_amax) : 0.0f;
    if constexpr (PER_G64) {
        if (lane == 0u) {
            x_sc_f32[chunk_id * 9u + g] = use_amax * (1.0f / (127.0f * 32.0f));
        }
    } else {
        if (tid == 0u) {
            x_sc_f32[chunk_id] = use_amax * (1.0f / (127.0f * 32.0f));
        }
    }

    int q0 = max(-127, min(127, __float2int_rn(fv.x * inv_s)));
    int q1 = max(-127, min(127, __float2int_rn(fv.y * inv_s)));
    const uint32_t pos_lo = (static_cast<uint32_t>(q0) & 0xFFu) |
                            ((static_cast<uint32_t>(q1) & 0xFFu) << 8u);
    const uint32_t pos_hi = __shfl_xor(pos_lo, 1, 32);

    if ((lane & 1u) == 0u) {
        const size_t out_idx = chunk_id * 144u + g * 16u + (lane >> 1);
        x_i8_u32[out_idx] = pos_lo | (pos_hi << 16u);
    }
}

template <bool PER_G64>
__device__ __forceinline__ float trellis_chunk_576_dp4a_1r(
    const uint8_t* __restrict__ chunk,
    uint32_t r, uint32_t lane,
    const uint4* __restrict__ sh_x_wave,
    const float* __restrict__ x_sc_wave,
    const uint64_t* __restrict__ sh_lut_pn) {
    int32_t i_acc = 0;
    float f_acc = 0.0f;
    trellis_walk_chunk_576<false>(chunk, r, lane,
        [&](uint16_t s0, uint16_t s1, uint16_t s2, uint16_t s3, uint32_t xb) {
            const uint32_t w0 = trellis_load_i8_lds(s0, sh_lut_pn);
            const uint32_t w1 = trellis_load_i8_lds(s1, sh_lut_pn);
            const uint32_t w2 = trellis_load_i8_lds(s2, sh_lut_pn);
            const uint32_t w3 = trellis_load_i8_lds(s3, sh_lut_pn);
            const uint4 x4 = sh_x_wave[xb >> 2];
            i_acc = dot4_i32_i8(w0, x4.x, i_acc);
            i_acc = dot4_i32_i8(w1, x4.y, i_acc);
            i_acc = dot4_i32_i8(w2, x4.z, i_acc);
            i_acc = dot4_i32_i8(w3, x4.w, i_acc);
            if constexpr (PER_G64) {
                if ((xb & 15u) == 12u) {
                    f_acc = fmaf(static_cast<float>(i_acc), x_sc_wave[xb >> 4], f_acc);
                    i_acc = 0;
                }
            }
        });
    if constexpr (!PER_G64) {
        f_acc = static_cast<float>(i_acc) * x_sc_wave[0];
    }
    return f_acc;
}

template <int MAX_M, bool PER_G64>
__device__ __forceinline__ void trellis_chunk_576_dp4a_dyn(
    const uint8_t* __restrict__ chunk,
    uint32_t r, uint32_t lane,
    const uint4* const xp[MAX_M],
    const float* const scp[MAX_M],
    int cnt,
    const uint64_t* __restrict__ sh_lut_pn,
    float out[MAX_M]) {
    int32_t i_acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        i_acc[m] = 0;
        out[m] = 0.0f;
    }
    trellis_walk_chunk_576<false>(chunk, r, lane,
        [&](uint16_t s0, uint16_t s1, uint16_t s2, uint16_t s3, uint32_t xb) {
            const uint32_t w0 = trellis_load_i8_lds(s0, sh_lut_pn);
            const uint32_t w1 = trellis_load_i8_lds(s1, sh_lut_pn);
            const uint32_t w2 = trellis_load_i8_lds(s2, sh_lut_pn);
            const uint32_t w3 = trellis_load_i8_lds(s3, sh_lut_pn);
            const uint32_t u4b = xb >> 2;
            const bool flush_g = PER_G64 && ((xb & 15u) == 12u);
            const uint32_t g_idx = xb >> 4;
            auto dot_row = [&](int m) __attribute__((always_inline)) {
                const uint4 x4 = xp[m][u4b];
                int32_t a = i_acc[m];
                a = dot4_i32_i8(w0, x4.x, a);
                a = dot4_i32_i8(w1, x4.y, a);
                a = dot4_i32_i8(w2, x4.z, a);
                a = dot4_i32_i8(w3, x4.w, a);
                if constexpr (PER_G64) {
                    if (flush_g) {
                        out[m] = fmaf(static_cast<float>(a), scp[m][g_idx], out[m]);
                        a = 0;
                    }
                }
                i_acc[m] = a;
            };
            dot_row(0);
            if constexpr (MAX_M >= 2) {
                if (cnt > 1) {
                    dot_row(1);
                    if constexpr (MAX_M >= 3) {
                        if (cnt > 2) {
                            dot_row(2);
                            if constexpr (MAX_M >= 4) {
                                if (cnt > 3) {
                                    dot_row(3);
                                    if constexpr (MAX_M >= 8) {
                                        if (cnt > 4) {
                                            dot_row(4);
                                            if (cnt > 5) {
                                                dot_row(5);
                                                if (cnt > 6) {
                                                    dot_row(6);
                                                    if (cnt > 7) dot_row(7);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    if constexpr (!PER_G64) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < cnt) out[m] = static_cast<float>(i_acc[m]) * scp[m][0];
        }
    }
}

// Persistent 3-row_blk Trellis MoE Gate+Up decode (n_tok==1) using exact exp_lut_i8 + dp4a.
// Grid: (24, n_routes), Block: 128 (4 waves x 32 lanes). Total LDS ~11.0 KB -> 5 WGs/CU!
template <bool PER_G64>
__global__ void __launch_bounds__(128, 4) k_fv51_moe_gu_dp4a(
    const uint8_t* __restrict__ gu_pay,
    const __half* __restrict__ gu_al,
    const uint4* __restrict__ meta,
    const int32_t* __restrict__ route_ids,
    const uint32_t* __restrict__ x_i8_u32,
    const float* __restrict__ x_sc_f32,
    const uint32_t* __restrict__ exp_lut_i8_u32,
    float* __restrict__ gu_out,
    int n_tok, int top_k) {
    const uint32_t rb_base = blockIdx.x * 3u;
    const uint32_t route = blockIdx.y;
    const uint32_t n_routes = static_cast<uint32_t>(n_tok * top_k);
    if (route >= n_routes) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint64_t sh_lut_pn[1024];
    __shared__ uint4 sh_x[4][36];
    __shared__ float sh_sc[4][9];
    __shared__ float red[4][32];

    const uint32_t row = route / static_cast<uint32_t>(top_k);
    const uint4* gx = reinterpret_cast<const uint4*>(x_i8_u32 + static_cast<size_t>(row) * 576u);
    for (uint32_t i = tid; i < 144u; i += 128u) {
        sh_x[i / 36u][i % 36u] = gx[i];
    }
    if constexpr (PER_G64) {
        if (tid < 36u) {
            sh_sc[tid / 9u][tid % 9u] = x_sc_f32[static_cast<size_t>(row) * 36u + tid];
        }
    } else {
        if (tid < 4u) {
            sh_sc[tid][0] = x_sc_f32[static_cast<size_t>(row) * 4u + tid];
        }
    }
    load_lut1024_i8_pn_lds<128>(exp_lut_i8_u32, sh_lut_pn, tid);

    const uint32_t expert = static_cast<uint32_t>(route_ids[route]);
    const uint4 m = meta[expert];
    const uint32_t r = m.x;
    const size_t off = static_cast<size_t>(m.z);
    const size_t chunk_stride = static_cast<size_t>(r * 576u);

#pragma nounroll
    for (uint32_t k = 0u; k < 3u; ++k) {
        const uint32_t row_blk = rb_base + k;
        const size_t chunk_idx = static_cast<size_t>(row_blk) * 4u + wave;
        const uint8_t* chunk = gu_pay + off + chunk_idx * chunk_stride;
        red[wave][lane] = trellis_chunk_576_dp4a_1r<PER_G64>(
            chunk, r, lane, &sh_x[wave][0], &sh_sc[wave][0], sh_lut_pn);
        __syncthreads();
        if (tid < 32u) {
            const float sum = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
            const uint32_t col = row_blk * 32u + lane;
            const float scale = __half2float(gu_al[static_cast<size_t>(expert) * 2304u + col]) * kTrellisScale;
            gu_out[static_cast<size_t>(route) * 2304u + col] = sum * scale;
        }
        __syncthreads();
    }
}

// Persistent 2x2-row_blk Trellis MoE Down decode (n_tok==1) using exact exp_lut_i8 + dp4a.
// Grid: (18, n_routes), Block: 128 (2 parallel row_blks x 2 K-waves). Total LDS ~9.9 KB -> 6 WGs/CU!
template <bool PER_G64>
__global__ void __launch_bounds__(128, 4) k_fv51_moe_dn_dp4a(
    const uint8_t* __restrict__ dn_pay,
    const __half* __restrict__ dn_al,
    const uint4* __restrict__ meta,
    const int32_t* __restrict__ route_ids,
    const uint32_t* __restrict__ x_i8_u32,
    const float* __restrict__ x_sc_f32,
    const uint32_t* __restrict__ exp_lut_i8_u32,
    float* __restrict__ dn_out,
    int n_routes) {
    const uint32_t pair_base = blockIdx.x * 2u;
    const uint32_t route = blockIdx.y;
    if (static_cast<int>(route) >= n_routes) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub_rb = wave >> 1;
    const uint32_t sub_w = wave & 1u;

    __shared__ uint64_t sh_lut_pn[1024];
    __shared__ uint4 sh_x[2][36];
    __shared__ float sh_sc[2][9];
    __shared__ float red[2][2][32];

    const uint4* gx = reinterpret_cast<const uint4*>(x_i8_u32 + static_cast<size_t>(route) * 288u);
    if (tid < 72u) {
        sh_x[tid / 36u][tid % 36u] = gx[tid];
    }
    if constexpr (PER_G64) {
        if (tid < 18u) {
            sh_sc[tid / 9u][tid % 9u] = x_sc_f32[static_cast<size_t>(route) * 18u + tid];
        }
    } else {
        if (tid < 2u) {
            sh_sc[tid][0] = x_sc_f32[static_cast<size_t>(route) * 2u + tid];
        }
    }
    load_lut1024_i8_pn_lds<128>(exp_lut_i8_u32, sh_lut_pn, tid);

    const uint32_t expert = static_cast<uint32_t>(route_ids[route]);
    const uint4 m = meta[expert];
    const uint32_t r = m.y;
    const size_t off = static_cast<size_t>(m.w);
    const size_t chunk_stride = static_cast<size_t>(r * 576u);

#pragma nounroll
    for (uint32_t pk = 0u; pk < 2u; ++pk) {
        const uint32_t row_blk = (pair_base + pk) * 2u + sub_rb;
        const size_t chunk_idx = static_cast<size_t>(row_blk) * 2u + sub_w;
        const uint8_t* chunk = dn_pay + off + chunk_idx * chunk_stride;
        red[sub_rb][sub_w][lane] = trellis_chunk_576_dp4a_1r<PER_G64>(
            chunk, r, lane, &sh_x[sub_w][0], &sh_sc[sub_w][0], sh_lut_pn);
        __syncthreads();
        if (sub_w == 0u) {
            const float sum = red[sub_rb][0][lane] + red[sub_rb][1][lane];
            const uint32_t col = row_blk * 32u + lane;
            const float scale = __half2float(dn_al[static_cast<size_t>(expert) * 2304u + col]) * kTrellisScale;
            dn_out[static_cast<size_t>(route) * 2304u + col] = sum * scale;
        }
        if (pk == 0u) __syncthreads();
    }
}

// Persistent 3-row_blk x up-to-8-token expert-grouped Trellis MoE Gate+Up (dp4a).
// Grid: (24, n_experts), Block: 128. Total LDS 12.0 KB -> 5 WGs/CU!
template <bool PER_G64>
__global__ void __launch_bounds__(128, 4) k_fv51_moe_gu_grouped_dp4a(
    const uint8_t* __restrict__ gu_pay,
    const __half* __restrict__ gu_al,
    const uint4* __restrict__ meta,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tok_idx,
    const uint32_t* __restrict__ x_i8_u32,
    const float* __restrict__ x_sc_f32,
    const uint32_t* __restrict__ exp_lut_i8_u32,
    float* __restrict__ gu_out,
    int n_experts) {
    const uint32_t rb_base = blockIdx.x * 3u;
    const uint32_t expert = blockIdx.y;
    if (static_cast<int>(expert) >= n_experts) return;

    const int start = exp_offsets[expert];
    const int end = exp_offsets[expert + 1u];
    if (start >= end) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint64_t sh_lut_pn[1024];
    load_lut1024_i8_pn_lds<128>(exp_lut_i8_u32, sh_lut_pn, tid);

    const uint4 m = meta[expert];
    const uint32_t r = m.x;
    const size_t off = static_cast<size_t>(m.z);
    const size_t wg_off = static_cast<size_t>(wave) * 144u;
    const size_t sc_stride = PER_G64 ? 36u : 4u;
    const size_t sc_wave_off = PER_G64 ? (static_cast<size_t>(wave) * 9u) : static_cast<size_t>(wave);
    const size_t chunk_stride = static_cast<size_t>(r * 576u);

    __shared__ float red[4][8][32];

    for (int base = start; base < end; base += 8) {
        const int cnt = min(8, end - base);
        const uint4* xp[8];
        const float* scp[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = (k < cnt) ? exp_tok_idx[base + k] : exp_tok_idx[base];
            xp[k]  = uniform_ptr_u4_raw(x_i8_u32 + static_cast<size_t>(idx) * 576u + wg_off);
            scp[k] = x_sc_f32 + static_cast<size_t>(idx) * sc_stride + sc_wave_off;
        }
#pragma nounroll
        for (uint32_t rk = 0u; rk < 3u; ++rk) {
            const uint32_t row_blk = rb_base + rk;
            const size_t chunk_idx = static_cast<size_t>(row_blk) * 4u + wave;
            const uint8_t* chunk = gu_pay + off + chunk_idx * chunk_stride;
            float p[8];
            trellis_chunk_576_dp4a_dyn<8, PER_G64>(chunk, r, lane, xp, scp, cnt, sh_lut_pn, p);
            for (int k = 0; k < cnt; ++k) red[wave][k][lane] = p[k];
            __syncthreads();
            if (tid < 32u) {
                const uint32_t col = row_blk * 32u + lane;
                const float scale =
                    __half2float(gu_al[static_cast<size_t>(expert) * 2304u + col]) * kTrellisScale;
                for (int k = 0; k < cnt; ++k) {
                    const float sum = red[0][k][lane] + red[1][k][lane] +
                                      red[2][k][lane] + red[3][k][lane];
                    gu_out[static_cast<size_t>(base + k) * 2304u + col] = sum * scale;
                }
            }
            __syncthreads();
        }
    }
}

// 128-thread (2 parallel row_blks/WG) x up-to-8-token Trellis MoE Down (dp4a).
// Grid: (36, n_experts), Block: 128. Total LDS 12.0 KB -> 5 WGs/CU!
template <bool PER_G64>
__global__ void __launch_bounds__(128, 4) k_fv51_moe_dn_grouped_dp4a(
    const uint8_t* __restrict__ dn_pay,
    const __half* __restrict__ dn_al,
    const uint4* __restrict__ meta,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ exp_tok_idx,
    const float* __restrict__ exp_weights,
    const uint32_t* __restrict__ x_i8_u32,
    const float* __restrict__ x_sc_f32,
    const uint32_t* __restrict__ exp_lut_i8_u32,
    float* __restrict__ moe_out,
    int n_experts) {
    const uint32_t row_blk = blockIdx.x * 2u + (threadIdx.x >> 6);
    const uint32_t expert = blockIdx.y;
    if (static_cast<int>(expert) >= n_experts) return;

    const int start = exp_offsets[expert];
    const int end = exp_offsets[expert + 1u];
    if (start >= end) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub_rb = wave >> 1;
    const uint32_t sub_w = wave & 1u;
    __shared__ uint64_t sh_lut_pn[1024];
    load_lut1024_i8_pn_lds<128>(exp_lut_i8_u32, sh_lut_pn, tid);

    const uint4 m = meta[expert];
    const uint32_t r = m.y;
    const size_t off = static_cast<size_t>(m.w);
    const size_t wg_off = static_cast<size_t>(sub_w) * 144u;
    const size_t sc_stride = PER_G64 ? 18u : 2u;
    const size_t sc_wave_off = PER_G64 ? (static_cast<size_t>(sub_w) * 9u) : static_cast<size_t>(sub_w);
    const size_t chunk_stride = static_cast<size_t>(r * 576u);
    const size_t chunk_idx = static_cast<size_t>(row_blk) * 2u + sub_w;
    const uint8_t* chunk = dn_pay + off + chunk_idx * chunk_stride;
    const uint32_t col = row_blk * 32u + lane;
    const float scale =
        (sub_w == 0u) ? (__half2float(dn_al[static_cast<size_t>(expert) * 2304u + col]) * kTrellisScale) : 0.0f;

    __shared__ float red[2][2][8][32];

    for (int base = start; base < end; base += 8) {
        const int cnt = min(8, end - base);
        const uint4* xp[8];
        const float* scp[8];
        const uint32_t* bp_x = x_i8_u32 + static_cast<size_t>(base) * 288u + wg_off;
        const float* bp_sc = x_sc_f32 + static_cast<size_t>(base) * sc_stride + sc_wave_off;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int kk = (k < cnt) ? k : 0;
            xp[k]  = uniform_ptr_u4_raw(bp_x + static_cast<size_t>(kk) * 288u);
            scp[k] = bp_sc + static_cast<size_t>(kk) * sc_stride;
        }
        float p[8];
        trellis_chunk_576_dp4a_dyn<8, PER_G64>(chunk, r, lane, xp, scp, cnt, sh_lut_pn, p);
        for (int k = 0; k < cnt; ++k) red[sub_rb][sub_w][k][lane] = p[k];
        __syncthreads();
        if (sub_w == 0u) {
            for (int k = 0; k < cnt; ++k) {
                const float val = (red[sub_rb][0][k][lane] + red[sub_rb][1][k][lane]) * scale * exp_weights[base + k];
                const int tok = exp_tok_idx[base + k];
                atomicAdd(&moe_out[static_cast<size_t>(tok) * 2304u + col], val);
            }
        }
        if (base + 8 < end) __syncthreads();
    }
}

} // namespace

extern "C" {

int tki_fv51_embed(const uint8_t* tier_of_tok, const uint32_t* row_of_tok,
                   const uint8_t* q4_q, const void* q4_sc,
                   const uint8_t* q3_q, const void* q3_sc,
                   const uint8_t* tail_p, const void* tail_al,
                   const float* t0_w,
                   const float* embed_sg, const float* embed_q9,
                   const int8_t* vocab_lut_i8,
                   const int32_t* tokens, float* out,
                   int rows, int vocab_size, int tail_r, void* stream) {
    if (rows <= 0) return 0;
    hipLaunchKernelGGL(k_fv51_embed, dim3(rows), dim3(256), 0, static_cast<hipStream_t>(stream),
                       tier_of_tok, row_of_tok,
                       q4_q, static_cast<const __half*>(q4_sc),
                       q3_q, static_cast<const __half*>(q3_sc),
                       tail_p, static_cast<const __half*>(tail_al),
                       t0_w, embed_sg, embed_q9, vocab_lut_i8, tokens, out,
                       rows, vocab_size, tail_r);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_r51_2304(const float* x, const float* signs, const float* q9,
                      void* x_rot_f16,
                      const void* eora_b_f16, float* eora_t,
                      int rows, void* stream) {
    if (rows <= 0) return 0;
    const uint32_t gx = 9u + (eora_b_f16 != nullptr ? 32u : 0u);
    hipLaunchKernelGGL(k_fv51_r51_2304, dim3(gx, rows), dim3(256), 0,
                       static_cast<hipStream_t>(stream),
                       x, signs, q9, static_cast<__half*>(x_rot_f16),
                       static_cast<const __half*>(eora_b_f16), eora_t, rows);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_r51_qkv_2304(const float* x0, const float* x1, const float* x2,
                          const float* signs, const float* q9,
                          void* x_rot_f16,
                          const void* eora_b_f16, float* eora_t,
                          const uint16_t* sink_w_bf16, float* sinks_out,
                          int rows, int rot_mask, void* stream) {
    if (rows <= 0) return 0;
    const uint32_t rot_tgs = 9u + ((rot_mask & 1) ? 9u : 0u) + ((rot_mask & 2) ? 9u : 0u);
    if (rows == 1) {
        const uint32_t gx = rot_tgs + (eora_b_f16 != nullptr ? 32u : 0u) + 24u;
        hipLaunchKernelGGL(k_fv51_r51_qkv_2304, dim3(gx, 1), dim3(256), 0,
                           static_cast<hipStream_t>(stream),
                           x0, x1, x2, signs, q9, static_cast<__half*>(x_rot_f16),
                           static_cast<const __half*>(eora_b_f16), eora_t,
                           sink_w_bf16, sinks_out, rows, rot_mask);
    } else {
        const uint32_t g_rows_max = rows < 8 ? static_cast<uint32_t>(rows) : 8u;
        const uint32_t gx = rot_tgs * g_rows_max + (eora_b_f16 != nullptr ? 32u : 0u) + 24u;
        const uint32_t gy = static_cast<uint32_t>((rows + 7) / 8);
        hipLaunchKernelGGL(k_fv51_r51_qkv_2304_8r, dim3(gx, gy), dim3(256), 0,
                           static_cast<hipStream_t>(stream),
                           x0, x1, x2, signs, q9, static_cast<__half*>(x_rot_f16),
                           static_cast<const __half*>(eora_b_f16), eora_t,
                           sink_w_bf16, sinks_out, rows, rot_mask, g_rows_max);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_r51_3072(const float* x, const float* signs, const float* q3,
                      void* x_rot_f16,
                      const void* eora_b_f16, float* eora_t,
                      int rows, void* stream) {
    if (rows <= 0) return 0;
    if (rows <= 16) {
        // eora_b (196 KB) is L2-resident on small verify windows; per-row blocks avoid tail stragglers.
        const uint32_t gx = 24u + (eora_b_f16 != nullptr ? 32u : 0u);
        hipLaunchKernelGGL(k_fv51_r51_3072, dim3(gx, static_cast<uint32_t>(rows)), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           x, signs, q3, static_cast<__half*>(x_rot_f16),
                           static_cast<const __half*>(eora_b_f16), eora_t, rows);
    } else {
        const uint32_t g_rows_max = 8u;
        const uint32_t gx = 24u * g_rows_max + (eora_b_f16 != nullptr ? 32u : 0u);
        const uint32_t gy = static_cast<uint32_t>((rows + 7) / 8);
        hipLaunchKernelGGL(k_fv51_r51_3072_8r, dim3(gx, gy), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           x, signs, q3, static_cast<__half*>(x_rot_f16),
                           static_cast<const __half*>(eora_b_f16), eora_t, rows, g_rows_max);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_r51_router(const float* x, const float* signs, const float* q9,
                            void* x_rot_f16,
                            const void* router_w_f16, float* router_logits,
                            int rows, void* stream) {
    if (rows <= 0) return 0;
    if (rows == 1) {
        hipLaunchKernelGGL(k_fv51_moe_r51_router, dim3(25, 1), dim3(256), 0,
                           static_cast<hipStream_t>(stream),
                           x, signs, q9, static_cast<__half*>(x_rot_f16),
                           static_cast<const half4_t*>(router_w_f16), router_logits, rows);
    } else {
        const uint32_t g_rows_max = rows < 8 ? static_cast<uint32_t>(rows) : 8u;
        const uint32_t gx = 9u * g_rows_max + 64u;
        const uint32_t gy = static_cast<uint32_t>((rows + 7) / 8);
        hipLaunchKernelGGL(k_fv51_moe_r51_router_8r, dim3(gx, gy), dim3(256), 0,
                           static_cast<hipStream_t>(stream),
                           x, signs, q9, static_cast<__half*>(x_rot_f16),
                           static_cast<const half4_t*>(router_w_f16), router_logits, rows, g_rows_max);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_nf4_g128(const void* pay, const void* sc_f16,
                      const void* x_rot_f16, float* out,
                      const void* eora_a_f16, const float* eora_t,
                      const uint32_t* perm, int perm_offset,
                      int rows, int in_cols, int out_cols, int out_stride,
                      void* stream) {
    if (rows <= 0 || out_cols <= 0) return 0;
    const uint32_t n_blks = static_cast<uint32_t>((out_cols + 31) / 32);
    if (rows == 1) {
        hipLaunchKernelGGL(k_fv51_nf4_g128_1r, dim3(n_blks, 1), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint4*>(pay), static_cast<const __half*>(sc_f16),
                           static_cast<const half4_t*>(x_rot_f16), out,
                           static_cast<const half4_t*>(eora_a_f16),
                           reinterpret_cast<const float4*>(eora_t),
                           perm, perm_offset, rows, in_cols, out_cols, out_stride);
    } else if (rows <= 4) {
        hipLaunchKernelGGL(k_fv51_nf4_g128_4r, dim3(n_blks, (rows + 3) / 4), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint4*>(pay), static_cast<const __half*>(sc_f16),
                           static_cast<const half4_t*>(x_rot_f16), out,
                           static_cast<const half4_t*>(eora_a_f16),
                           reinterpret_cast<const float4*>(eora_t),
                           perm, perm_offset, rows, in_cols, out_cols, out_stride);
    } else if (rows <= 8) {
        hipLaunchKernelGGL(k_fv51_nf4_g128_8r, dim3(n_blks, 1), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint4*>(pay), static_cast<const __half*>(sc_f16),
                           static_cast<const half4_t*>(x_rot_f16), out,
                           static_cast<const half4_t*>(eora_a_f16),
                           reinterpret_cast<const float4*>(eora_t),
                           perm, perm_offset, rows, in_cols, out_cols, out_stride);
    } else if (rows <= 16 && (in_cols & 127) == 0) {
        hipLaunchKernelGGL((k_fv51_nf4_wmma_small<16>), dim3(n_blks, 1), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint4*>(pay), static_cast<const __half*>(sc_f16),
                           static_cast<const half4_t*>(x_rot_f16), out,
                           static_cast<const half4_t*>(eora_a_f16),
                           reinterpret_cast<const float4*>(eora_t),
                           perm, perm_offset, rows, in_cols, out_cols, out_stride);
    } else if (rows <= 32 && (in_cols & 127) == 0) {
        hipLaunchKernelGGL((k_fv51_nf4_wmma_small<32>), dim3(n_blks, 1), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint4*>(pay), static_cast<const __half*>(sc_f16),
                           static_cast<const half4_t*>(x_rot_f16), out,
                           static_cast<const half4_t*>(eora_a_f16),
                           reinterpret_cast<const float4*>(eora_t),
                           perm, perm_offset, rows, in_cols, out_cols, out_stride);
    } else {
        hipLaunchKernelGGL(k_fv51_nf4_g128_8r, dim3(n_blks, (rows + 7) / 8), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint4*>(pay), static_cast<const __half*>(sc_f16),
                           static_cast<const half4_t*>(x_rot_f16), out,
                           static_cast<const half4_t*>(eora_a_f16),
                           reinterpret_cast<const float4*>(eora_t),
                           perm, perm_offset, rows, in_cols, out_cols, out_stride);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_attn_qkv_nf4(const void* q_pay, const void* q_sc,
                          const void* og_pay, const void* og_sc,
                          const void* rel_pay, const void* rel_sc,
                          const void* k_pay, const void* k_sc,
                          const void* v_pay, const void* v_sc,
                          const void* q_eora_a, const float* q_eora_t,
                          const void* x_rot_f16,
                          float* q_out, float* og_out, float* rel_out,
                          float* k_out, float* v_out,
                          int rows, int include_kv, int k_slot, int v_slot,
                          void* stream) {
    if (rows <= 0) return 0;
    const uint32_t gx = 204u + ((include_kv & 1) ? 32u : 0u) + ((include_kv & 2) ? 32u : 0u);
    if (rows == 1) {
        hipLaunchKernelGGL(k_fv51_attn_qkv_nf4_1r, dim3(gx, 1), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint4*>(q_pay), static_cast<const __half*>(q_sc),
                           static_cast<const uint4*>(og_pay), static_cast<const __half*>(og_sc),
                           static_cast<const uint4*>(rel_pay), static_cast<const __half*>(rel_sc),
                           static_cast<const uint4*>(k_pay), static_cast<const __half*>(k_sc),
                           static_cast<const uint4*>(v_pay), static_cast<const __half*>(v_sc),
                           static_cast<const half4_t*>(q_eora_a),
                           reinterpret_cast<const float4*>(q_eora_t),
                           static_cast<const half4_t*>(x_rot_f16),
                           q_out, og_out, rel_out, k_out, v_out, rows, include_kv, k_slot, v_slot);
    } else if (rows <= 4) {
        hipLaunchKernelGGL(k_fv51_attn_qkv_nf4_4r, dim3(gx, (rows + 3) / 4), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint4*>(q_pay), static_cast<const __half*>(q_sc),
                           static_cast<const uint4*>(og_pay), static_cast<const __half*>(og_sc),
                           static_cast<const uint4*>(rel_pay), static_cast<const __half*>(rel_sc),
                           static_cast<const uint4*>(k_pay), static_cast<const __half*>(k_sc),
                           static_cast<const uint4*>(v_pay), static_cast<const __half*>(v_sc),
                           static_cast<const half4_t*>(q_eora_a),
                           reinterpret_cast<const float4*>(q_eora_t),
                           static_cast<const half4_t*>(x_rot_f16),
                           q_out, og_out, rel_out, k_out, v_out, rows, include_kv, k_slot, v_slot);
    } else if (rows <= 8) {
        hipLaunchKernelGGL(k_fv51_attn_qkv_nf4_8r, dim3(gx, 1), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint4*>(q_pay), static_cast<const __half*>(q_sc),
                           static_cast<const uint4*>(og_pay), static_cast<const __half*>(og_sc),
                           static_cast<const uint4*>(rel_pay), static_cast<const __half*>(rel_sc),
                           static_cast<const uint4*>(k_pay), static_cast<const __half*>(k_sc),
                           static_cast<const uint4*>(v_pay), static_cast<const __half*>(v_sc),
                           static_cast<const half4_t*>(q_eora_a),
                           reinterpret_cast<const float4*>(q_eora_t),
                           static_cast<const half4_t*>(x_rot_f16),
                           q_out, og_out, rel_out, k_out, v_out, rows, include_kv, k_slot, v_slot);
    } else if (rows <= 16) {
        hipLaunchKernelGGL((k_fv51_attn_qkv_nf4_wmma<16>), dim3(gx, 1), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint4*>(q_pay), static_cast<const __half*>(q_sc),
                           static_cast<const uint4*>(og_pay), static_cast<const __half*>(og_sc),
                           static_cast<const uint4*>(rel_pay), static_cast<const __half*>(rel_sc),
                           static_cast<const uint4*>(k_pay), static_cast<const __half*>(k_sc),
                           static_cast<const uint4*>(v_pay), static_cast<const __half*>(v_sc),
                           static_cast<const half4_t*>(q_eora_a),
                           reinterpret_cast<const float4*>(q_eora_t),
                           static_cast<const half4_t*>(x_rot_f16),
                           q_out, og_out, rel_out, k_out, v_out, rows, include_kv, k_slot, v_slot);
    } else if (rows <= 32) {
        hipLaunchKernelGGL((k_fv51_attn_qkv_nf4_wmma<32>), dim3(gx, 1), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint4*>(q_pay), static_cast<const __half*>(q_sc),
                           static_cast<const uint4*>(og_pay), static_cast<const __half*>(og_sc),
                           static_cast<const uint4*>(rel_pay), static_cast<const __half*>(rel_sc),
                           static_cast<const uint4*>(k_pay), static_cast<const __half*>(k_sc),
                           static_cast<const uint4*>(v_pay), static_cast<const __half*>(v_sc),
                           static_cast<const half4_t*>(q_eora_a),
                           reinterpret_cast<const float4*>(q_eora_t),
                           static_cast<const half4_t*>(x_rot_f16),
                           q_out, og_out, rel_out, k_out, v_out, rows, include_kv, k_slot, v_slot);
    } else {
        hipLaunchKernelGGL(k_fv51_attn_qkv_nf4_8r, dim3(gx, (rows + 7) / 8), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint4*>(q_pay), static_cast<const __half*>(q_sc),
                           static_cast<const uint4*>(og_pay), static_cast<const __half*>(og_sc),
                           static_cast<const uint4*>(rel_pay), static_cast<const __half*>(rel_sc),
                           static_cast<const uint4*>(k_pay), static_cast<const __half*>(k_sc),
                           static_cast<const uint4*>(v_pay), static_cast<const __half*>(v_sc),
                           static_cast<const half4_t*>(q_eora_a),
                           reinterpret_cast<const float4*>(q_eora_t),
                           static_cast<const half4_t*>(x_rot_f16),
                           q_out, og_out, rel_out, k_out, v_out, rows, include_kv, k_slot, v_slot);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_nf5_g64(const void* pay, const void* sc_f16,
                     const void* x_rot_f16, float* out,
                     int rows, int in_cols, int out_cols, int out_stride,
                     void* stream) {
    if (rows <= 0 || out_cols <= 0) return 0;
    const uint32_t n_blks = static_cast<uint32_t>((out_cols + 31) / 32);
    if (rows == 1) {
        hipLaunchKernelGGL(k_fv51_nf5_g64_1r, dim3(n_blks, 1), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(pay), static_cast<const __half*>(sc_f16),
                           static_cast<const half4_t*>(x_rot_f16), out,
                           rows, in_cols, out_cols, out_stride);
    } else if (rows <= 4) {
        hipLaunchKernelGGL(k_fv51_nf5_g64_4r, dim3(n_blks, (rows + 3) / 4), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(pay), static_cast<const __half*>(sc_f16),
                           static_cast<const half4_t*>(x_rot_f16), out,
                           rows, in_cols, out_cols, out_stride);
    } else {
        hipLaunchKernelGGL(k_fv51_nf5_g64_8r, dim3(n_blks, (rows + 7) / 8), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(pay), static_cast<const __half*>(sc_f16),
                           static_cast<const half4_t*>(x_rot_f16), out,
                           rows, in_cols, out_cols, out_stride);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_attn_kv_nf5(const void* k_pay, const void* k_sc,
                         const void* v_pay, const void* v_sc,
                         const void* x_rot_f16,
                         float* k_out, float* v_out,
                         int rows, int do_k, int do_v, int k_slot, int v_slot,
                         void* stream) {
    const uint32_t gx = (do_k ? 32u : 0u) + (do_v ? 32u : 0u);
    if (rows <= 0 || gx == 0u) return 0;
    if (rows == 1) {
        hipLaunchKernelGGL(k_fv51_attn_kv_nf5_1r, dim3(gx, 1), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(k_pay), static_cast<const __half*>(k_sc),
                           static_cast<const uint8_t*>(v_pay), static_cast<const __half*>(v_sc),
                           static_cast<const half4_t*>(x_rot_f16),
                           k_out, v_out, rows, do_k, k_slot, v_slot);
    } else if (rows <= 4) {
        hipLaunchKernelGGL(k_fv51_attn_kv_nf5_4r, dim3(gx, (rows + 3) / 4), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(k_pay), static_cast<const __half*>(k_sc),
                           static_cast<const uint8_t*>(v_pay), static_cast<const __half*>(v_sc),
                           static_cast<const half4_t*>(x_rot_f16),
                           k_out, v_out, rows, do_k, k_slot, v_slot);
    } else if (rows <= 8) {
        hipLaunchKernelGGL(k_fv51_attn_kv_nf5_8r, dim3(gx, 1), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(k_pay), static_cast<const __half*>(k_sc),
                           static_cast<const uint8_t*>(v_pay), static_cast<const __half*>(v_sc),
                           static_cast<const half4_t*>(x_rot_f16),
                           k_out, v_out, rows, do_k, k_slot, v_slot);
    } else if (rows <= 16) {
        hipLaunchKernelGGL((k_fv51_attn_kv_nf5_wmma<16>), dim3(gx, 1), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(k_pay), static_cast<const __half*>(k_sc),
                           static_cast<const uint8_t*>(v_pay), static_cast<const __half*>(v_sc),
                           static_cast<const half4_t*>(x_rot_f16),
                           k_out, v_out, rows, do_k, k_slot, v_slot);
    } else if (rows <= 32) {
        hipLaunchKernelGGL((k_fv51_attn_kv_nf5_wmma<32>), dim3(gx, 1), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(k_pay), static_cast<const __half*>(k_sc),
                           static_cast<const uint8_t*>(v_pay), static_cast<const __half*>(v_sc),
                           static_cast<const half4_t*>(x_rot_f16),
                           k_out, v_out, rows, do_k, k_slot, v_slot);
    } else {
        hipLaunchKernelGGL(k_fv51_attn_kv_nf5_8r, dim3(gx, (rows + 7) / 8), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(k_pay), static_cast<const __half*>(k_sc),
                           static_cast<const uint8_t*>(v_pay), static_cast<const __half*>(v_sc),
                           static_cast<const half4_t*>(x_rot_f16),
                           k_out, v_out, rows, do_k, k_slot, v_slot);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_nf3_g128(const void* pay, const void* sc_f16,
                      const void* x_rot_f16,
                      const uint32_t* perm, int perm_offset,
                      float* out,
                      int rows, int in_cols, int out_cols, int out_stride,
                      void* stream) {
    if (rows <= 0 || out_cols <= 0) return 0;
    const uint32_t n_blks = static_cast<uint32_t>((out_cols + 31) / 32);
    if (rows == 1) {
        hipLaunchKernelGGL(k_fv51_nf3_g128_1r, dim3(n_blks, 1), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(pay), static_cast<const __half*>(sc_f16),
                           static_cast<const half4_t*>(x_rot_f16),
                           perm, perm_offset, out, rows, in_cols, out_cols, out_stride);
    } else if (rows <= 4) {
        hipLaunchKernelGGL(k_fv51_nf3_g128_4r, dim3(n_blks, (rows + 3) / 4), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(pay), static_cast<const __half*>(sc_f16),
                           static_cast<const half4_t*>(x_rot_f16),
                           perm, perm_offset, out, rows, in_cols, out_cols, out_stride);
    } else {
        hipLaunchKernelGGL(k_fv51_nf3_g128_8r, dim3(n_blks, (rows + 7) / 8), dim3(192), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(pay), static_cast<const __half*>(sc_f16),
                           static_cast<const half4_t*>(x_rot_f16),
                           perm, perm_offset, out, rows, in_cols, out_cols, out_stride);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_lmhead_t0(const void* t0_w_f16, const float* x_unrot,
                       const uint32_t* perm, int perm_offset,
                       float* logits,
                       int rows, int tier_rows, int vocab_unpadded, int vocab_padded,
                       void* stream) {
    if (rows <= 0 || tier_rows <= 0) return 0;
    hipLaunchKernelGGL(k_fv51_lmhead_t0, dim3(tier_rows, rows), dim3(256), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const half4_t*>(t0_w_f16),
                       reinterpret_cast<const float4*>(x_unrot),
                       perm, perm_offset, logits, rows, tier_rows, vocab_unpadded, vocab_padded);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_lmhead_t3_trellis(const void* pay, const void* al_f16,
                               const void* x_rot_f16, const void* vocab_cb128k_f16,
                               const uint32_t* perm, int perm_offset,
                               float* logits,
                               int rows, int tier_rows, int vocab_padded,
                               void* stream) {
    if (rows <= 0 || tier_rows <= 0) return 0;
    const uint32_t n_blks = static_cast<uint32_t>((tier_rows + 31) / 32);
    if (rows == 1) {
        hipLaunchKernelGGL(k_fv51_lmhead_t3_1r, dim3(n_blks, 1), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(pay), static_cast<const __half*>(al_f16),
                           static_cast<const half4_t*>(x_rot_f16),
                           static_cast<const half4_t*>(vocab_cb128k_f16),
                           perm, perm_offset, logits, rows, tier_rows, vocab_padded);
    } else if (rows <= 4) {
        hipLaunchKernelGGL(k_fv51_lmhead_t3_4r, dim3(n_blks, (rows + 3) / 4), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(pay), static_cast<const __half*>(al_f16),
                           static_cast<const half4_t*>(x_rot_f16),
                           static_cast<const half4_t*>(vocab_cb128k_f16),
                           perm, perm_offset, logits, rows, tier_rows, vocab_padded);
    } else {
        hipLaunchKernelGGL(k_fv51_lmhead_t3_8r, dim3(n_blks, (rows + 7) / 8), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(pay), static_cast<const __half*>(al_f16),
                           static_cast<const half4_t*>(x_rot_f16),
                           static_cast<const half4_t*>(vocab_cb128k_f16),
                           perm, perm_offset, logits, rows, tier_rows, vocab_padded);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_lmhead_t3_mask(const uint32_t* perm, int perm_offset,
                            float* logits,
                            int rows, int tier_rows, int vocab_padded,
                            void* stream) {
    if (rows <= 0 || tier_rows <= 0) return 0;
    hipLaunchKernelGGL(k_fv51_lmhead_t3_mask, dim3((tier_rows + 255) / 256), dim3(256), 0,
                       static_cast<hipStream_t>(stream),
                       perm, perm_offset, logits, rows, tier_rows, vocab_padded);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_gu(const void* gu_pay, const void* gu_al_f16, const void* meta_u4,
                    const int32_t* route_ids,
                    const void* x_rot_f16, const void* exp_cb128k_f16,
                    float* gu_out,
                    int n_tok, int top_k, void* stream) {
    const int n_routes = n_tok * top_k;
    if (n_routes <= 0) return 0;
    hipLaunchKernelGGL(k_fv51_moe_gu, dim3(24, n_routes), dim3(128), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(gu_pay), static_cast<const __half*>(gu_al_f16),
                       static_cast<const uint4*>(meta_u4), route_ids,
                       static_cast<const half4_t*>(x_rot_f16),
                       static_cast<const half4_t*>(exp_cb128k_f16),
                       gu_out, n_tok, top_k);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_gu_grouped(const void* gu_pay, const void* gu_al_f16, const void* meta_u4,
                            const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                            const void* x_rot_f16, const void* exp_cb128k_f16,
                            float* gu_out,
                            int n_experts, void* stream) {
    if (n_experts <= 0) return 0;
    hipLaunchKernelGGL(k_fv51_moe_gu_grouped, dim3(24, n_experts), dim3(128), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(gu_pay), static_cast<const __half*>(gu_al_f16),
                       static_cast<const uint4*>(meta_u4), exp_offsets, exp_tok_idx,
                       static_cast<const half4_t*>(x_rot_f16),
                       static_cast<const half4_t*>(exp_cb128k_f16),
                       gu_out, n_experts);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_situ_r51(const float* gu_in, const float* dn_signs, const float* dn_q9,
                          void* dn_rot_f16,
                          int n_routes, float beta, float lb, void* stream) {
    if (n_routes <= 0) return 0;
    if (n_routes >= 32) {
        hipLaunchKernelGGL((k_fv51_moe_situ_r51_t<9>), dim3(1, n_routes), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           gu_in, dn_signs, dn_q9, static_cast<__half*>(dn_rot_f16),
                           n_routes, beta, lb);
    } else {
        hipLaunchKernelGGL((k_fv51_moe_situ_r51_t<3>), dim3(3, n_routes), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           gu_in, dn_signs, dn_q9, static_cast<__half*>(dn_rot_f16),
                           n_routes, beta, lb);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_dn(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                    const int32_t* route_ids,
                    const void* dn_rot_f16, const void* exp_cb128k_f16,
                    float* dn_out,
                    int n_routes, void* stream) {
    if (n_routes <= 0) return 0;
    hipLaunchKernelGGL(k_fv51_moe_dn, dim3(36, n_routes), dim3(64), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(dn_pay), static_cast<const __half*>(dn_al_f16),
                       static_cast<const uint4*>(meta_u4), route_ids,
                       static_cast<const half4_t*>(dn_rot_f16),
                       static_cast<const half4_t*>(exp_cb128k_f16),
                       dn_out, n_routes);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_dn_grouped(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                            const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                            const float* exp_weights,
                            const void* dn_rot_f16, const void* exp_cb128k_f16,
                            float* moe_out,
                            int n_experts, void* stream) {
    if (n_experts <= 0) return 0;
    hipLaunchKernelGGL(k_fv51_moe_dn_grouped, dim3(36, n_experts), dim3(128), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(dn_pay), static_cast<const __half*>(dn_al_f16),
                       static_cast<const uint4*>(meta_u4), exp_offsets, exp_tok_idx, exp_weights,
                       static_cast<const half4_t*>(dn_rot_f16),
                       static_cast<const half4_t*>(exp_cb128k_f16),
                       moe_out, n_experts);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_dn_combine(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                            const int32_t* route_ids, const float* route_w,
                            const void* dn_rot_f16, const void* exp_cb128k_f16,
                            float* moe_out,
                            int top_k, void* stream) {
    if (top_k <= 0) return 0;
    hipLaunchKernelGGL(k_fv51_moe_dn_combine, dim3(72, top_k), dim3(64), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(dn_pay), static_cast<const __half*>(dn_al_f16),
                       static_cast<const uint4*>(meta_u4), route_ids, route_w,
                       static_cast<const half4_t*>(dn_rot_f16),
                       static_cast<const half4_t*>(exp_cb128k_f16),
                       moe_out, top_k);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_nf4_gemm_f16_cols(const void* pay, const void* sc_f16,
                               const void* x_rot_f16, float* out_f32,
                               const void* eora_a_f16, const float* eora_t,
                               int n_tok, int in_cols, int out_cols,
                               int col_start, int col_count, void* stream) {
    if (n_tok <= 0 || in_cols <= 0 || out_cols <= 0 || col_count <= 0) return 0;
    const int col_end = min(out_cols, col_start + col_count);
    const int eff = col_end - col_start;
    if (eff <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_fv51_nf4_wmma_gemm,
                       dim3(static_cast<uint32_t>((eff + 63) / 64),
                            static_cast<uint32_t>((n_tok + 63) / 64)),
                       dim3(128), 0, s,
                       static_cast<const uint4*>(pay), static_cast<const __half*>(sc_f16),
                       static_cast<const half4_t*>(x_rot_f16), out_f32,
                       static_cast<const half4_t*>(eora_a_f16),
                       reinterpret_cast<const float4*>(eora_t),
                       n_tok, in_cols, out_cols, col_start, col_end);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_nf4_gemm_f16(void* blas_handle, const void* pay, const void* sc_f16,
                          const void* x_rot_f16, float* out_f32,
                          const void* eora_a_f16, const float* eora_t,
                          void* scratch_w_f16,
                          int n_tok, int in_cols, int out_cols, void* stream) {
    (void)blas_handle;
    (void)scratch_w_f16;
    return tki_fv51_nf4_gemm_f16_cols(pay, sc_f16, x_rot_f16, out_f32, eora_a_f16, eora_t,
                                      n_tok, in_cols, out_cols, 0, out_cols, stream);
}

int tki_fv51_nf5_gemm_f16(void* blas_handle, const void* pay, const void* sc_f16,
                          const void* x_rot_f16, float* out_f32,
                          void* scratch_w_f16,
                          int n_tok, int in_cols, int out_cols, void* stream) {
    (void)blas_handle;
    (void)scratch_w_f16;
    if (n_tok <= 0 || in_cols <= 0 || out_cols <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(k_fv51_nf5_wmma_gemm,
                       dim3(static_cast<uint32_t>((out_cols + 63) / 64),
                            static_cast<uint32_t>((n_tok + 63) / 64)),
                       dim3(128), 0, s,
                       static_cast<const uint8_t*>(pay), static_cast<const __half*>(sc_f16),
                       static_cast<const half4_t*>(x_rot_f16), out_f32,
                       n_tok, in_cols, out_cols);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_gu_wmma_masked(const void* gu_pay, const void* gu_al_f16, const void* meta_u4,
                                const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                                const void* x_rot_f16, const void* exp_cb128k_f16,
                                float* gu_out, const uint8_t* skip_expert,
                                int n_experts, void* stream) {
    if (n_experts <= 0) return 0;
    hipLaunchKernelGGL((k_fv51_moe_wmma<true, 4>), dim3(72, n_experts), dim3(128), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(gu_pay), static_cast<const __half*>(gu_al_f16),
                       static_cast<const uint4*>(meta_u4), exp_offsets, exp_tok_idx, nullptr,
                       static_cast<const half4_t*>(x_rot_f16),
                       static_cast<const half4_t*>(exp_cb128k_f16),
                       gu_out, skip_expert, n_experts);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_gu_wmma(const void* gu_pay, const void* gu_al_f16, const void* meta_u4,
                         const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                         const void* x_rot_f16, const void* exp_cb128k_f16,
                         float* gu_out,
                         int n_experts, void* stream) {
    return tki_fv51_moe_gu_wmma_masked(gu_pay, gu_al_f16, meta_u4, exp_offsets, exp_tok_idx,
                                       x_rot_f16, exp_cb128k_f16, gu_out, nullptr, n_experts, stream);
}

int tki_fv51_moe_dn_wmma_masked(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                                const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                                const float* exp_weights,
                                const void* dn_rot_f16, const void* exp_cb128k_f16,
                                float* moe_out, const uint8_t* skip_expert,
                                int n_experts, void* stream) {
    if (n_experts <= 0) return 0;
    hipLaunchKernelGGL((k_fv51_moe_wmma<false, 2>), dim3(72, n_experts), dim3(128), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(dn_pay), static_cast<const __half*>(dn_al_f16),
                       static_cast<const uint4*>(meta_u4), exp_offsets, exp_tok_idx, exp_weights,
                       static_cast<const half4_t*>(dn_rot_f16),
                       static_cast<const half4_t*>(exp_cb128k_f16),
                       moe_out, skip_expert, n_experts);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_dn_wmma(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                         const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                         const float* exp_weights,
                         const void* dn_rot_f16, const void* exp_cb128k_f16,
                         float* moe_out,
                         int n_experts, void* stream) {
    return tki_fv51_moe_dn_wmma_masked(dn_pay, dn_al_f16, meta_u4, exp_offsets, exp_tok_idx,
                                       exp_weights, dn_rot_f16, exp_cb128k_f16, moe_out, nullptr,
                                       n_experts, stream);
}

int tki_fv51_dequant_nf4_slice_f16(const void* pay, const void* sc_f16,
                                   void* dst_f16, int in_cols, int row0, int valid_rows,
                                   void* stream) {
    if (in_cols <= 0 || valid_rows <= 0) return 0;
    hipLaunchKernelGGL(k_fv51_dequant_nf4_slice_f16,
                       dim3(static_cast<uint32_t>((valid_rows + 31) / 32),
                            static_cast<uint32_t>(in_cols >> 7)),
                       dim3(128), 0, static_cast<hipStream_t>(stream),
                       static_cast<const uint4*>(pay), static_cast<const __half*>(sc_f16),
                       static_cast<__half2*>(dst_f16), in_cols, row0, valid_rows);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_dequant_trellis_expert_f16(const void* pay, const void* al_f16, const void* meta_u4,
                                        const void* exp_cb128k_f16, void* dst_f16,
                                        int is_gu, int expert, int row0, int valid_rows,
                                        void* stream) {
    if (valid_rows <= 0) return 0;
    const uint32_t n_rb = static_cast<uint32_t>((valid_rows + 31) / 32);
    if (is_gu) {
        hipLaunchKernelGGL((k_fv51_dequant_trellis_expert_f16<true, 4>), dim3(n_rb), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(pay), static_cast<const __half*>(al_f16),
                           static_cast<const uint4*>(meta_u4),
                           static_cast<const half4_t*>(exp_cb128k_f16),
                           static_cast<__half*>(dst_f16), expert, row0, valid_rows);
    } else {
        hipLaunchKernelGGL((k_fv51_dequant_trellis_expert_f16<false, 2>), dim3(n_rb), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(pay), static_cast<const __half*>(al_f16),
                           static_cast<const uint4*>(meta_u4),
                           static_cast<const half4_t*>(exp_cb128k_f16),
                           static_cast<__half*>(dst_f16), expert, row0, valid_rows);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_dequant_trellis_expert_bfp16(const void* pay, const void* al_f16, const void* meta_u4,
                                          const void* exp_cb128k_f16, void* dst_bfp16,
                                          int is_gu, int expert, int row0, int valid_rows,
                                          void* stream) {
    if (valid_rows <= 0) return 0;
    if (is_gu) {
        hipLaunchKernelGGL((k_fv51_dequant_trellis_expert_bfp16<true, 4>), dim3(32), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(pay), static_cast<const __half*>(al_f16),
                           static_cast<const uint4*>(meta_u4),
                           static_cast<const half4_t*>(exp_cb128k_f16),
                           static_cast<uint8_t*>(dst_bfp16), expert, row0, valid_rows);
    } else {
        hipLaunchKernelGGL((k_fv51_dequant_trellis_expert_bfp16<false, 2>), dim3(32), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(pay), static_cast<const __half*>(al_f16),
                           static_cast<const uint4*>(meta_u4),
                           static_cast<const half4_t*>(exp_cb128k_f16),
                           static_cast<uint8_t*>(dst_bfp16), expert, row0, valid_rows);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_eora_a_add_f32(const void* eora_a_f16, const float* eora_t,
                            float* out_f32, int rows, int col_start, int col_count, int out_cols,
                            void* stream) {
    if (rows <= 0 || col_count <= 0 || eora_a_f16 == nullptr || eora_t == nullptr) return 0;
    hipLaunchKernelGGL(k_fv51_eora_a_add_cols,
                       dim3(static_cast<uint32_t>((col_count + 255) / 256),
                            static_cast<uint32_t>(rows)),
                       dim3(256), 0, static_cast<hipStream_t>(stream),
                       static_cast<const half4_t*>(eora_a_f16),
                       reinterpret_cast<const float4*>(eora_t),
                       out_f32, rows, col_start, col_count, out_cols);
    return static_cast<int>(hipGetLastError());
}

int tki_f32_to_f16(const float* src, void* dst_f16, int n, void* stream) {
    if (n <= 0) return 0;
    hipLaunchKernelGGL(k_f32_to_f16, dim3((n + 255) / 256), dim3(256), 0,
                       static_cast<hipStream_t>(stream),
                       src, static_cast<__half*>(dst_f16), n);
    return static_cast<int>(hipGetLastError());
}

int tki_feag_fuse_taps(const float* tap0, const float* tap1,
                       const float* tap2, const float* tap3,
                       const float* tap_norm0, const float* tap_norm1,
                       const float* tap_norm2, const float* tap_norm3,
                       const float* fuse_ch_weight,
                       const float* dflare_norm0, const float* dflare_norm1,
                       const float* dflare_norm2, const float* input_dflare_norm,
                       float* cf0_out, float* cf1_out, float* cf2_out,
                       float* in_feat_last_out,
                       int n_tok, int D, float rms_eps, void* stream) {
    if (n_tok <= 0) return 0;
    hipLaunchKernelGGL(k_feag_fuse_taps, dim3(n_tok), dim3(256), 0,
                       static_cast<hipStream_t>(stream),
                       tap0, tap1, tap2, tap3,
                       tap_norm0, tap_norm1, tap_norm2, tap_norm3,
                       fuse_ch_weight, dflare_norm0, dflare_norm1, dflare_norm2, input_dflare_norm,
                       cf0_out, cf1_out, cf2_out, in_feat_last_out,
                       n_tok, D, rms_eps);
    return static_cast<int>(hipGetLastError());
}

int tki_feag_step_input(const float* emb, const float* feat,
                        const float* rec_norm, const float* gate,
                        const float* step_bias, float* out,
                        int D, float rms_eps, void* stream) {
    hipLaunchKernelGGL(k_feag_step_input, dim3(1), dim3(256), 0,
                       static_cast<hipStream_t>(stream),
                       emb, feat, rec_norm, gate, step_bias, out, D, rms_eps);
    return static_cast<int>(hipGetLastError());
}

int tki_feag_attn_step(const float* q, const void* ctx_k_f16, const void* ctx_v_f16,
                       const float* draft_k, const float* draft_v,
                       const int32_t* apos_dev, int n_draft, int ctx_cap,
                       int n_head, int n_kv, int head_dim,
                       float* out, void* stream) {
    hipLaunchKernelGGL((k_feag_attn_step_t<false>), dim3(n_head), dim3(512), 0,
                       static_cast<hipStream_t>(stream),
                       q, static_cast<const __half*>(ctx_k_f16), static_cast<const __half*>(ctx_v_f16),
                       draft_k, draft_v, apos_dev, n_draft, ctx_cap, n_head, n_kv, head_dim, out);
    return static_cast<int>(hipGetLastError());
}

int tki_feag_attn_step_f16(const float* q, const void* ctx_k_f16, const void* ctx_v_f16,
                           const float* draft_k, const float* draft_v,
                           const int32_t* apos_dev, int n_draft, int ctx_cap,
                           int n_head, int n_kv, int head_dim,
                           void* out_f16, void* stream) {
    hipLaunchKernelGGL((k_feag_attn_step_t<true>), dim3(n_head), dim3(512), 0,
                       static_cast<hipStream_t>(stream),
                       q, static_cast<const __half*>(ctx_k_f16), static_cast<const __half*>(ctx_v_f16),
                       draft_k, draft_v, apos_dev, n_draft, ctx_cap, n_head, n_kv, head_dim, out_f16);
    return static_cast<int>(hipGetLastError());
}

int tki_feag_shortlist_top1(const float* logits, const int32_t* vocab_ids,
                            int n_vocab, float softcap,
                            int32_t* out_tok, float* out_conf, void* stream) {
    hipLaunchKernelGGL(k_feag_shortlist_top1, dim3(1), dim3(1024), 0,
                       static_cast<hipStream_t>(stream),
                       logits, vocab_ids, n_vocab, softcap, out_tok, out_conf);
    return static_cast<int>(hipGetLastError());
}

int tki_feag_shortlist_top2(const float* logits, const int32_t* vocab_ids,
                            int n_vocab, float softcap,
                            int32_t* out_tok2, float* out_conf2, void* stream) {
    hipLaunchKernelGGL(k_feag_shortlist_top2, dim3(1), dim3(1024), 0,
                       static_cast<hipStream_t>(stream),
                       logits, vocab_ids, n_vocab, softcap, out_tok2, out_conf2);
    return static_cast<int>(hipGetLastError());
}

int tki_feag_shortlist_sparse(const float* logits, const int32_t* vocab_ids,
                              int n_vocab, float softcap, float inv_temp,
                              float log_thresh, tki_feag_sparse_out_t* out,
                              void* stream) {
    hipLaunchKernelGGL(k_feag_shortlist_sparse, dim3(1), dim3(1024), 0,
                       static_cast<hipStream_t>(stream),
                       logits, vocab_ids, n_vocab, softcap, inv_temp, log_thresh, out);
    return static_cast<int>(hipGetLastError());
}

int tki_feag_rms_norm_out(const float* src, const float* w,
                          void* dst_f16, float* dst_f32,
                          int D, float rms_eps, void* stream) {
    hipLaunchKernelGGL(k_feag_rms_norm_out, dim3(1), dim3(256), 0,
                       static_cast<hipStream_t>(stream),
                       src, w, static_cast<__half*>(dst_f16), dst_f32, D, rms_eps);
    return static_cast<int>(hipGetLastError());
}

int tki_feag_qkv_nf4(const void* q_pay, const void* q_sc,
                     const void* k_pay, const void* k_sc,
                     const void* v_pay, const void* v_sc,
                     const void* x_f16,
                     float* q_out, float* k_out, float* v_out,
                     int d, int q_dim, int kv_dim, void* stream) {
    const uint32_t gx = static_cast<uint32_t>((q_dim + 31) / 32 + 2 * ((kv_dim + 31) / 32));
    hipLaunchKernelGGL(k_feag_qkv_nf4, dim3(gx), dim3(192), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint4*>(q_pay), static_cast<const __half*>(q_sc),
                       static_cast<const uint4*>(k_pay), static_cast<const __half*>(k_sc),
                       static_cast<const uint4*>(v_pay), static_cast<const __half*>(v_sc),
                       static_cast<const half4_t*>(x_f16),
                       q_out, k_out, v_out, d, q_dim, kv_dim);
    return static_cast<int>(hipGetLastError());
}

int tki_feag_qk_rope(float* q, float* k,
                     const float* q_norm, const float* k_norm,
                     const int32_t* pos_dev, float rope_theta, float rms_eps,
                     int n_head, int n_kv, int head_dim, void* stream) {
    hipLaunchKernelGGL(k_feag_qk_rope, dim3(n_head + n_kv), dim3(head_dim), 0,
                       static_cast<hipStream_t>(stream),
                       q, k, q_norm, k_norm, pos_dev, rope_theta, rms_eps, n_head, n_kv, head_dim);
    return static_cast<int>(hipGetLastError());
}

int tki_feag_gate_up_nf4(const void* g_pay, const void* g_sc,
                         const void* u_pay, const void* u_sc,
                         const void* x_f16, float* g_out, float* u_out,
                         int d, int inter, void* stream) {
    const uint32_t gx = static_cast<uint32_t>(2 * ((inter + 31) / 32));
    hipLaunchKernelGGL(k_feag_gate_up_nf4, dim3(gx), dim3(192), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint4*>(g_pay), static_cast<const __half*>(g_sc),
                       static_cast<const uint4*>(u_pay), static_cast<const __half*>(u_sc),
                       static_cast<const half4_t*>(x_f16), g_out, u_out, d, inter);
    return static_cast<int>(hipGetLastError());
}

int tki_feag_swiglu_f16(const float* gate, const float* up, void* out_f16,
                        int n, void* stream) {
    if (n <= 0) return 0;
    hipLaunchKernelGGL(k_feag_swiglu_f16, dim3((n + 255) / 256), dim3(256), 0,
                       static_cast<hipStream_t>(stream),
                       gate, up, static_cast<__half*>(out_f16), n);
    return static_cast<int>(hipGetLastError());
}

int tki_feag_nf4_add(const void* pay, const void* sc_f16,
                     const void* x_f16, float* accum_f32,
                     int n_in, int n_out, void* stream) {
    if (n_out <= 0) return 0;
    const uint32_t n_blks = static_cast<uint32_t>((n_out + 31) / 32);
    hipLaunchKernelGGL(k_feag_nf4_add, dim3(n_blks), dim3(192), 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const uint4*>(pay), static_cast<const __half*>(sc_f16),
                       static_cast<const half4_t*>(x_f16), accum_f32, n_in, n_out);
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_quant_x_i8(const void* x_rot_f16,
                        uint32_t* x_i8_u32,
                        float* x_sc_f32,
                        int n_rows, int n_chunks, int per_g64,
                        void* stream) {
    if (n_rows <= 0 || n_chunks <= 0) return 0;
    if (per_g64) {
        hipLaunchKernelGGL((k_fv51_quant_x_i8<true>), dim3(n_chunks, n_rows), dim3(288), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const __half2*>(x_rot_f16),
                           x_i8_u32, x_sc_f32, n_rows, n_chunks);
    } else {
        hipLaunchKernelGGL((k_fv51_quant_x_i8<false>), dim3(n_chunks, n_rows), dim3(288), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const __half2*>(x_rot_f16),
                           x_i8_u32, x_sc_f32, n_rows, n_chunks);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_gu_dp4a(const void* gu_pay, const void* gu_al_f16, const void* meta_u4,
                         const int32_t* route_ids,
                         const uint32_t* x_i8_u32, const float* x_sc_f32,
                         const void* exp_lut_i8,
                         float* gu_out,
                         int n_tok, int top_k, int per_g64, void* stream) {
    const int n_routes = n_tok * top_k;
    if (n_routes <= 0) return 0;
    if (per_g64) {
        hipLaunchKernelGGL((k_fv51_moe_gu_dp4a<true>), dim3(24, n_routes), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(gu_pay), static_cast<const __half*>(gu_al_f16),
                           static_cast<const uint4*>(meta_u4), route_ids,
                           x_i8_u32, x_sc_f32,
                           static_cast<const uint32_t*>(exp_lut_i8),
                           gu_out, n_tok, top_k);
    } else {
        hipLaunchKernelGGL((k_fv51_moe_gu_dp4a<false>), dim3(24, n_routes), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(gu_pay), static_cast<const __half*>(gu_al_f16),
                           static_cast<const uint4*>(meta_u4), route_ids,
                           x_i8_u32, x_sc_f32,
                           static_cast<const uint32_t*>(exp_lut_i8),
                           gu_out, n_tok, top_k);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_dn_dp4a(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                         const int32_t* route_ids,
                         const uint32_t* x_i8_u32, const float* x_sc_f32,
                         const void* exp_lut_i8,
                         float* dn_out,
                         int n_routes, int per_g64, void* stream) {
    if (n_routes <= 0) return 0;
    if (per_g64) {
        hipLaunchKernelGGL((k_fv51_moe_dn_dp4a<true>), dim3(18, n_routes), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(dn_pay), static_cast<const __half*>(dn_al_f16),
                           static_cast<const uint4*>(meta_u4), route_ids,
                           x_i8_u32, x_sc_f32,
                           static_cast<const uint32_t*>(exp_lut_i8),
                           dn_out, n_routes);
    } else {
        hipLaunchKernelGGL((k_fv51_moe_dn_dp4a<false>), dim3(18, n_routes), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(dn_pay), static_cast<const __half*>(dn_al_f16),
                           static_cast<const uint4*>(meta_u4), route_ids,
                           x_i8_u32, x_sc_f32,
                           static_cast<const uint32_t*>(exp_lut_i8),
                           dn_out, n_routes);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_gu_grouped_dp4a(const void* gu_pay, const void* gu_al_f16, const void* meta_u4,
                                 const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                                 const uint32_t* x_i8_u32, const float* x_sc_f32,
                                 const void* exp_lut_i8,
                                 float* gu_out,
                                 int n_experts, int per_g64, void* stream) {
    if (n_experts <= 0) return 0;
    if (per_g64) {
        hipLaunchKernelGGL((k_fv51_moe_gu_grouped_dp4a<true>), dim3(24, n_experts), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(gu_pay), static_cast<const __half*>(gu_al_f16),
                           static_cast<const uint4*>(meta_u4), exp_offsets, exp_tok_idx,
                           x_i8_u32, x_sc_f32,
                           static_cast<const uint32_t*>(exp_lut_i8),
                           gu_out, n_experts);
    } else {
        hipLaunchKernelGGL((k_fv51_moe_gu_grouped_dp4a<false>), dim3(24, n_experts), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(gu_pay), static_cast<const __half*>(gu_al_f16),
                           static_cast<const uint4*>(meta_u4), exp_offsets, exp_tok_idx,
                           x_i8_u32, x_sc_f32,
                           static_cast<const uint32_t*>(exp_lut_i8),
                           gu_out, n_experts);
    }
    return static_cast<int>(hipGetLastError());
}

int tki_fv51_moe_dn_grouped_dp4a(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                                 const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                                 const float* exp_weights,
                                 const uint32_t* x_i8_u32, const float* x_sc_f32,
                                 const void* exp_lut_i8,
                                 float* moe_out,
                                 int n_experts, int per_g64, void* stream) {
    if (n_experts <= 0) return 0;
    if (per_g64) {
        hipLaunchKernelGGL((k_fv51_moe_dn_grouped_dp4a<true>), dim3(36, n_experts), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(dn_pay), static_cast<const __half*>(dn_al_f16),
                           static_cast<const uint4*>(meta_u4), exp_offsets, exp_tok_idx, exp_weights,
                           x_i8_u32, x_sc_f32,
                           static_cast<const uint32_t*>(exp_lut_i8),
                           moe_out, n_experts);
    } else {
        hipLaunchKernelGGL((k_fv51_moe_dn_grouped_dp4a<false>), dim3(36, n_experts), dim3(128), 0,
                           static_cast<hipStream_t>(stream),
                           static_cast<const uint8_t*>(dn_pay), static_cast<const __half*>(dn_al_f16),
                           static_cast<const uint4*>(meta_u4), exp_offsets, exp_tok_idx, exp_weights,
                           x_i8_u32, x_sc_f32,
                           static_cast<const uint32_t*>(exp_lut_i8),
                           moe_out, n_experts);
    }
    return static_cast<int>(hipGetLastError());
}

} // extern "C"
