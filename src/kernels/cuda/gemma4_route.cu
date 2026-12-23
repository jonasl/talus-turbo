// src/kernels/cuda/gemma4_route.cu - Gemma 4 26B A4B device-side MoE routing;
// see include/strata/kernels/gemma4_route.hpp.  The selection arithmetic
// mirrors the vendored gufo `TopKRow` (wave argmax rounds, lower-id tie-break,
// softmax over the chosen logits); the engine's host top-k renormalizes the
// full-row f64 softmax over the same survivors, which is the same quotient —
// only rounding and exact-tie order can differ, so this path is gated by the
// engine's identity/needle batteries behind TALUS_GEMMA4_ROUTE_DEV.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT

#include "strata/kernels/gemma4_route.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace strata::kernels {
namespace {

constexpr int kWave = 32;
constexpr int kRowsPerBlock = 8;  // blockDim 256
constexpr int kMaxExpertsPerLane = 8;  // up to 256 experts

[[maybe_unused]] __device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = kWave / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void __launch_bounds__(kWave * kRowsPerBlock)
    gemma4_route_topk_kernel(const float* __restrict__ logits, const float* __restrict__ down_scale,
                             int32_t* __restrict__ ids, float* __restrict__ weights, uint32_t* __restrict__ counts,
                             int rows, int experts, int used) {
    const int lane = threadIdx.x & (kWave - 1);
    const int r = blockIdx.x * kRowsPerBlock + (threadIdx.x / kWave);
    if (r >= rows) return;

    // This lane's slice of the row: experts lane, lane+32, ... (NaN -> -INF so
    // no comparison picks it; +INF clamps to FLT_MAX so the softmax splits
    // instead of computing exp(+INF - +INF)).
    float v[kMaxExpertsPerLane];
#pragma unroll
    for (int i = 0; i < kMaxExpertsPerLane; ++i) {
        const int e = lane + kWave * i;
        v[i] = e < experts ? logits[static_cast<long long>(r) * experts + e] : -INFINITY;
        if (isnan(v[i])) {
            v[i] = -INFINITY;
        } else if (v[i] == INFINITY) {
            v[i] = FLT_MAX;
        }
    }

    float chosen[kMaxExpertsPerLane];
    int chosen_id[kMaxExpertsPerLane];
    for (int j = 0; j < used; ++j) {
        float best = -INFINITY;
        int best_id = 0x7FFFFFFF;
#pragma unroll
        for (int i = 0; i < kMaxExpertsPerLane; ++i) {
            const int e = lane + kWave * i;
            if (v[i] > best || (v[i] == best && e < best_id)) {
                best = v[i];
                best_id = e;
            }
        }
#pragma unroll
        for (int o = kWave / 2; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, best_id, o);
            if (ob > best || (ob == best && oi < best_id)) {
                best = ob;
                best_id = oi;
            }
        }
        chosen[j] = best;
        chosen_id[j] = best_id;
#pragma unroll
        for (int i = 0; i < kMaxExpertsPerLane; ++i) {
            if (lane + kWave * i == best_id) v[i] = NAN;
        }
    }

    if (lane == 0) {
        float total = 0.f;
        float p[kMaxExpertsPerLane];
        for (int j = 0; j < used; ++j) {
            p[j] = expf(chosen[j] - chosen[0]);
            total += p[j];
        }
        const float inv = 1.f / fmaxf(total, 1e-30f);
        for (int j = 0; j < used; ++j) {
            const long long slot = static_cast<long long>(r) * used + j;
            ids[slot] = chosen_id[j];
            float w = p[j] * inv;
            if (down_scale != nullptr) w *= down_scale[chosen_id[j]];
            weights[slot] = w;
            if (counts != nullptr) atomicAdd(counts + chosen_id[j], 1U);
        }
    }
}

}  // namespace

void gemma4_route_topk(const float* logits, const float* down_scale, int32_t* ids, float* weights,
                       uint32_t* counts, int rows, int experts, int used, void* stream) {
    const dim3 grid(static_cast<unsigned>((rows + kRowsPerBlock - 1) / kRowsPerBlock));
    gemma4_route_topk_kernel<<<grid, kWave * kRowsPerBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, down_scale, ids, weights, counts, rows, experts, used);
}

}  // namespace strata::kernels
