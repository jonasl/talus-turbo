#pragma once
// include/strata/kernels/gemma4_attn.hpp - Gemma 4 26B A4B attention over FP32
// KV pools.  Both pool flavours address rows by *logical age*:
//
//     base = max(0, filled - rows);  row r holds logical token
//     ℓ(r) = (r - base) mod rows.
//
// `filled` counts every row written since sequence start, `rows` is the pool
// capacity, and the newest chunk (the one the caller just stored) occupies
// logical ages [filled - n_tok, filled).  Global layers (head_dim 512, V ≡ K
// via a null `v_pool`) keep every age ≤ the query's; sliding-window layers
// (head_dim 256) additionally require `ℓ(q) - ℓ(row) ≤ window`.
//
// Two passes per row (scores → softmax → V) keep results equal to the
// engine's FP32 host oracle up to re-association; no tensor cores until
// parity is signed off.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT

#include <cstdint>

namespace strata::kernels {

/// Decode-style attention (query rows are not in the pool's counted range):
/// pass `filled` = rows stored BEFORE the current chunk was written.
///
/// `q`       [n_tok, n_head, head_dim] FP32 (normed + rope'd)
/// `pos_dev` [n_tok] device array with each query's logical position
/// `out`     [n_tok, n_head, head_dim] FP32
/// `scratch` reserved (v0: unused)
void gemma4_attn_decode_step(const float* q, const void* k_pool, const void* v_pool, float* out, float* scratch,
                             int n_tok, int n_head, int n_kv, int head_dim, int kv_stride, int window, int filled,
                             float scale, const int32_t* pos_dev, void* stream);

/// Chunked causal prefill: the chunk's rows ARE counted (`filled` includes
/// them; `p0` is the physical offset the chunk was written at, so the chunk
/// spans ages [filled - n_tok, filled)).  Queries attend to every pool row
/// whose logical age is ≤ their own, modulo the SWA window.  `mask` optionally
/// adds [n_tok, n_tok] FP32 biases (null = pure causal).
///
/// The pool capacity is recovered from `(v_pool - k_pool)/sizeof(float)/
/// (n_kv*head_dim)` when `v_pool` is non-null; a null `v_pool` means the pool
/// is exactly full (SWA cannot prefill before `filled == rows` on that path).
void gemma4_attn_prefill_step(const float* q, const void* k_pool, const void* v_pool, float* out, int n_tok,
                              int n_head, int n_kv, int head_dim, int p0, int window, int filled, int pool_rows,
                              float scale, const float* mask, void* stream);

/// In-place per-head RMSNorm + NEOX p-RoPE over rows [rows, head_dim] FP32.
/// `omega` carries head_dim/2 pair frequencies (identity tail = 0.0); the
/// rotation is computed with runtime `sincosf`, so positions need no table.
/// Row `r` belongs to token `r / pos_div` (GQA de-mux); positions are
/// absolute logical ages — SWA and global layers alike.
void gemma4_head_norm_rope(float* x, const float* w, int rows, float eps, int head_dim, const float* omega,
                           const int32_t* pos, int pos_div, void* stream);

/// P19 derived keys: the same call with an extra per-dim post-weight applied
/// AFTER rope on the unrotated dims (`d % (head_dim/2) >= pairs`).  For a
/// global layer's QUERY this folds k_norm in, so prefill attention can read
/// the shrunk rotated-dims K cache and take the other key dims from V.
void gemma4_head_norm_rope_post(float* x, const float* w, int rows, float eps, int head_dim, const float* omega,
                                const int32_t* pos, int pos_div, const float* post_w, int pairs, void* stream);

/// Narrow FP32 KV pool rows [log_start, log_start + count) into a binary16
/// mirror that keeps the pool's exact physical layout (same slot mapping,
/// `row_floats` = n_kv * head_dim halfs per row; `ring_rows` = 0 for a linear
/// pool).  Used to feed the WMMA prefill attention without touching the FP32
/// pools decode reads.
void gemma4_kv_mirror_sync(const float* k_src, const float* v_src, void* k_dst, void* v_dst, long long log_start,
                           long long count, int ring_rows, int row_floats, void* stream);

/// P19 derived keys: mirror only the ROTATED dims of a global layer's K pool
/// into the shrunk cache layout `[slot][n_kv][2 * pairs]` that the vendored
/// WMMA attention's kGlobal path reads (unrotated key dims come from V, with
/// k_norm folded into the query — see gemma4_head_norm_rope_post).
void gemma4_kv_mirror_kder(const float* k_src, void* k_dst, long long log_start, long long count, int ring_rows,
                           int n_kv, int head_dim, int pairs, void* stream);

/// P29 fused QKV post-pass (WMMA prefill): per-head RMSNorm+roPE in place on
/// the q/k rows and the weightless norm on the v rows, with the k/v rows
/// written into BOTH the FP32 pool slot (`phys = (p0 + tok) % pool_rows`) and
/// the binary16 mirror — one launch replacing head_norm_rope x3 + the store
/// d2d pair + kv_mirror (+ kder).  Bit-identical to the split chain: same
/// reduction tree, same sincosf, same __float2half.  `post_w`/`pairs` carry
/// the P19 derived-key query fold (null/0 = none); `kder` selects the shrunk
/// rotated-dims K mirror layout (the FP32 pool stays full width).
void gemma4_qkv_post_store(float* q, float* k, float* v, const float* q_norm, const float* k_norm, float eps,
                           int head_dim, int n_kv, int q_heads, int t, const float* omega, const int32_t* pos,
                           const float* post_w, int pairs, float* kp_pool, float* vp_pool, void* k16, void* v16,
                           long long p0, int pool_rows, int kder, long long qstride, long long stride, int vk,
                           float* q_out, void* stream);

/// In-place sampled-path head post-pass over `n` FP32 logits: undo the tied
/// table's √h prescale, then tanh softcap —
///
///     x[i] = cap * tanhf((x[i] * inv_embd) * (1/cap))
///
/// Each step is a separate IEEE f32 multiply/tanhf so the result matches the
/// host sequence (`*= 1/EMBD_SCALE`, then `cap*tanh(v/cap)`) operation for
/// operation; whether device `tanhf` is bitwise equal to host libm `tanhf`
/// is verified by the engine's parity probe, not assumed.  `cap <= 0` makes
/// the softcap a pass-through (only the EMBD scale is applied).
void gemma4_softcap_rows(float* x, long long n, float cap, float inv_embd, void* stream);

/// Quantized inline-scale KV store (`kv_fmt`: 0=fp16, 1=int8, 2=q4_0, 3=k8v4,
/// 4=rht_k4v4, 5=rht_k4v2, 6=rht_k2v2; shared `include/talus_kv_codec.cuh`).
/// Writes `n_tok` rows starting at physical cursor `(p0 + tok) % pool_rows`.
void gemma4_kv_store_fmt(const float* k, const float* v, void* k_pool, void* v_pool, int n_tok, int n_kv,
                         int head_dim, int p0, int pool_rows, int kv_fmt, void* stream);

/// Format-aware decode attention (serial + split-K FlashDecoding) over inline-scale
/// quantized KV pools (`kv_fmt` in 0..6, `head_dim` in {256, 512}).
void gemma4_attn_decode_fmt(const float* q, const void* k_pool, const void* v_pool, float* out, float* scratch,
                            int n_tok, int n_head, int n_kv, int head_dim, int pool_rows, int window, int filled,
                            float scale, const int32_t* pos_dev, int kv_fmt, void* stream);

/// Format-aware chunked causal prefill attention (gfx11 WMMA tiled + Wave32 fallback)
/// over inline-scale quantized KV pools (`kv_fmt` in 0..6, `head_dim` in {256, 512}).
void gemma4_attn_prefill_fmt(const float* q, const void* k_pool, const void* v_pool, float* out, int n_tok,
                             int n_head, int n_kv, int head_dim, int p0, int window, int filled, int pool_rows,
                             float scale, const float* mask, int kv_fmt, void* stream);

}  // namespace strata::kernels
