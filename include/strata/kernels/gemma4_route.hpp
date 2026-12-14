// include/strata/kernels/gemma4_route.hpp - Gemma 4 26B A4B device-side MoE
// routing: top-k selection + renormalized weights + per-expert counts in one
// launch, so the router logits never make the D2H -> host top-k -> H2D round
// trip per MoE layer (the prefill routing bubble).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT

#include <cstdint>

namespace strata::kernels {

/// Top-`used` experts per row of `logits` ([rows][experts] FP32, already
/// scale/temperature-folded) with renormalized softmax weights.
///
/// One wave (32 lanes) per row: `used` rounds of a wave argmax — larger
/// logit wins, ties take the lower expert id — then the softmax over the
/// chosen logits (`expf(l_j - l_0) / Σ`, mathematically the renormalization
/// of the full-row softmax).  With `down_scale` each weight is additionally
/// multiplied by that expert's down-projection scale, producing the combine
/// vector directly.  `counts[e]` receives an atomicAdd per selection and must
/// be zeroed by the caller.
///
/// NaN logits select as -INF (a NaN row picks experts 0..used-1 with NaN
/// weights rather than an out-of-range id); +INF selects as FLT_MAX.
///
/// `ids`     [rows * used] int32 device array
/// `weights` [rows * used] FP32 device array
void gemma4_route_topk(const float* logits, const float* down_scale, int32_t* ids, float* weights,
                       uint32_t* counts, int rows, int experts, int used, void* stream);

}  // namespace strata::kernels
