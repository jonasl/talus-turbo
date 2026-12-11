// src/kernels/cuda/q8_1_il.cuh - the interleaved copy of 2..8 q8_1 activation columns (native_mmvq.hpp) as the
// multi-column dot products read it, for native_mmvq.cu and iq_kernels.cu.
#pragma once

#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::kernels {
namespace {

// NC columns of the block-major (PM false) or position-major copy: u(b, p, o) = int p of q8_1 block b of every column,
// scales(b, o) = their scales
template <int NC, bool PM> struct Q81Il {
    static constexpr int CP = native_q8_1_il_cp(NC);
    const int* __restrict__ q;
    const float* __restrict__ d;
    int nb;   // blocks a column
    __device__ __forceinline__ void u(int b, int p, int (&o)[NC]) const {
        const int* s = q + std::size_t(PM ? p * nb + b : b * 8 + p) * CP;
        if constexpr (CP == 2) {
            const int2 a = *reinterpret_cast<const int2*>(s);
            o[0] = a.x;
            o[1] = a.y;
        } else {
            const int4 a = *reinterpret_cast<const int4*>(s);
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
            if constexpr (NC > 2) o[2] = a.z;
            if constexpr (NC > 3) o[3] = a.w;
            if constexpr (NC > 4) {
                const int4 e = *reinterpret_cast<const int4*>(s + 4);
                o[4] = e.x;
                if constexpr (NC > 5) o[5] = e.y;
                if constexpr (NC > 6) o[6] = e.z;
                if constexpr (NC > 7) o[7] = e.w;
            }
            if constexpr (NC > 8) {
                const int4 f = *reinterpret_cast<const int4*>(s + 8);
                o[8] = f.x;
                if constexpr (NC > 9) o[9] = f.y;
                if constexpr (NC > 10) o[10] = f.z;
                if constexpr (NC > 11) o[11] = f.w;
            }
            if constexpr (NC > 12) {
                const int4 g = *reinterpret_cast<const int4*>(s + 12);
                o[12] = g.x;
                if constexpr (NC > 13) o[13] = g.y;
                if constexpr (NC > 14) o[14] = g.z;
                if constexpr (NC > 15) o[15] = g.w;
            }
        }
    }
    __device__ __forceinline__ int4 u4(int b, int p, int c0) const {
        const int* s = q + std::size_t(PM ? p * nb + b : b * 8 + p) * CP + c0;
        return *reinterpret_cast<const int4*>(s);
    }
    __device__ __forceinline__ void scales(int b, float (&o)[NC]) const {
        const float* s = d + std::size_t(b) * CP;
        if constexpr (CP == 2) {
            const float2 a = *reinterpret_cast<const float2*>(s);
            o[0] = a.x;
            o[1] = a.y;
        } else {
            const float4 a = *reinterpret_cast<const float4*>(s);
            o[0] = a.x;
            if constexpr (NC > 1) o[1] = a.y;
            if constexpr (NC > 2) o[2] = a.z;
            if constexpr (NC > 3) o[3] = a.w;
            if constexpr (NC > 4) {
                const float4 e = *reinterpret_cast<const float4*>(s + 4);
                o[4] = e.x;
                if constexpr (NC > 5) o[5] = e.y;
                if constexpr (NC > 6) o[6] = e.z;
                if constexpr (NC > 7) o[7] = e.w;
            }
            if constexpr (NC > 8) {
                const float4 f = *reinterpret_cast<const float4*>(s + 8);
                o[8] = f.x;
                if constexpr (NC > 9) o[9] = f.y;
                if constexpr (NC > 10) o[10] = f.z;
                if constexpr (NC > 11) o[11] = f.w;
            }
            if constexpr (NC > 12) {
                const float4 g = *reinterpret_cast<const float4*>(s + 12);
                o[12] = g.x;
                if constexpr (NC > 13) o[13] = g.y;
                if constexpr (NC > 14) o[14] = g.z;
                if constexpr (NC > 15) o[15] = g.w;
            }
        }
    }
    __device__ __forceinline__ float4 scales4(int b, int c0) const {
        const float* s = d + std::size_t(b) * CP + c0;
        return *reinterpret_cast<const float4*>(s);
    }
};

// One column's plain q8_1 blocks (36 bytes: the half2 scale and sum, then 32 codes) behind Q81Il's interface
struct Q81One {
    const uint8_t* __restrict__ x;
    __device__ __forceinline__ void u(int b, int p, int (&o)[1]) const {
        o[0] = reinterpret_cast<const int*>(x + std::size_t(b) * 36 + 4)[p];
    }
    __device__ __forceinline__ void scales(int b, float (&o)[1]) const {
        o[0] = __low2float(*reinterpret_cast<const half2*>(x + std::size_t(b) * 36));
    }
};

// The activations a kernel for NC columns reads: one column's q8_1 blocks, 2+ columns' interleaved copy (nb blocks a
// column)
template <int NC, bool PM>
__device__ __forceinline__ auto q8_1_cols(const void* xq, const float* xd, int nb) {
    if constexpr (NC == 1) return Q81One{static_cast<const uint8_t*>(xq)};
    else return Q81Il<NC, PM>{static_cast<const int*>(xq), xd, nb};
}

// The copy's parts inside the buffer native_q8_1_il_bytes sizes: bm, pm (int32) and d (float).
struct Q81IlParts {
    const int* bm;
    const int* pm;
    const float* d;
};
inline Q81IlParts q8_1_il_parts(const void* x_il, int n_in, int ncols) {
    const std::size_t words = std::size_t(n_in / 32) * 8 * std::size_t(native_q8_1_il_cp(ncols));
    const int* bm = static_cast<const int*>(x_il);
    return {bm, bm + words, reinterpret_cast<const float*>(bm + 2 * words)};
}

}  // namespace
}  // namespace strata::kernels
