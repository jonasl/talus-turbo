// src/qwen35/q36_dflash.hpp - Talus (talus-next, lever 6): the kernels of the DFlash2 block-diffusion drafter
// (z-lab's Qwen3.8-27B-DFlash2; the host side is q36_dflash_model.{hpp,cpp}).  Launchers only; every launch goes to
// `stream`, reads positions from the device and has a fixed grid, so the draft and the context injection can be
// captured in the engine's round graphs.  Reference: llama.cpp (branch halo) src/models/dflash.cpp.
#pragma once

#include <cstdint>

namespace talus::q36::dflash {

/// out[r] = rms(x[r]) * w  (rows of n; out may be x); optional q8_1 output (n % 32 == 0)
void rms_rows(const float* x, const float* w, float* out, int n, int rows, float eps, void* stream,
              void* q8 = nullptr);
/// out[r] = rms(y0[r] + .. + y4[r]) * w: the context features' five fc slices summed, then enc.output_norm
void sum5_rms(const float* const* ys, const float* w, float* out, int n, int rows, float eps, void* stream,
              void* q8 = nullptr);
/// DFlash2's per-token dynamic depthwise conv over a block of `rows` tokens (kernel 2, causal inside the block):
/// out[i][c] = sum_t (base[side][t][c] + dyn[i][side][t][c / group]) * in[i - t][c]   (in[-1] = 0)
/// dyn rows are [2 sides][2 taps][n / group]; base is [2 sides][2 taps][n]
void dyn_conv(const float* in, const float* dyn, const float* base, float* out, int n, int rows, int group, int side,
              void* stream, void* q8 = nullptr);
/// Arbitrary-tap-count (ksize = 2 or 4) variant of dyn_conv.
void dyn_conv_k(const float* in, const float* dyn, const float* base, float* out, int n, int rows, int group, int side,
                int ksize, void* stream, void* q8 = nullptr);
/// per (row, head): rms over hd (weight w[hd]), then NEOX RoPE over the whole head at position *pos + row
/// (theta <= 0 skips RoPE for NoPE drafter layers).
void qk_norm_rope(float* x, const float* w, int heads, int hd, int rows, const int32_t* pos, float theta, float eps,
                  void* stream);
/// the K / V rows (heads_kv * hd floats each) into the ring caches at cells (*pos + r) mod ring
void kv_store(const float* k, const float* v, float* kring, float* vring, int width, int rows, const int32_t* pos,
              int ring, void* stream);
/// the K / V rows (k_width / v_width floats each) into F16 ring caches at cells (*pos + r) mod ring
void kv_store_f16(const float* k, const float* v, void* kring_f16, void* vring_f16, int k_width, int v_width,
                  int rows, const int32_t* pos, int ring, void* stream);
/// The block's attention: queries q [8][heads][hd] at positions *pos .. *pos + 7 over the ring cells of positions
/// max(0, *pos - window + 1) .. *pos + 7 (key kp visible to query qp when qp - kp < window; non-causal inside the
/// block).  part / pm / pl: split-K scratch (attn_scratch_floats).  out [8][heads][hd].
int attn_chunks(int window);
size_t attn_scratch_floats(int heads, int hd, int window);
void block_attn(const float* q, const float* kring, const float* vring, const int32_t* pos, int heads, int heads_kv,
                int hd, int ring, int window, float scale, float* part, float* out, void* stream);
/// block_attn for a block of `rows` rows (1 .. 16): queries q [rows][heads][hd] at positions *pos .. *pos + rows - 1
/// over the ring cells of positions max(0, *pos - window + 1) .. *pos + rows - 1, the same visibility rule.  rows = 8
/// gives block_attn's result.  attn_rows_ok: whether the shape is one the kernel handles (heads = 4 * heads_kv,
/// hd = 128).  part: attn_scratch_floats_rows floats.  out [rows][heads][hd].
int attn_rows_ok(int heads, int heads_kv, int hd, int rows);
size_t attn_scratch_floats_rows(int heads, int hd, int window, int rows);
void block_attn_rows(const float* q, const float* kring, const float* vring, const int32_t* pos, int heads,
                     int heads_kv, int hd, int ring, int window, float scale, int rows, float* part, float* out,
                     void* stream);
/// out = silu(g) * u
void swiglu(const float* g, const float* u, float* out, int64_t n, void* stream, void* q8 = nullptr);
/// x += y
void add_inplace(float* x, const float* y, int64_t n, void* stream);
/// the block's tokens: [*anchor, mask x (n - 1)]
void block_tokens(const int32_t* anchor, int32_t* out, int n, int32_t mask, void* stream);
/// *p = v (eager positions for the prompt's context injection)
void set_i32(int32_t* p, int32_t v, void* stream);
/// rows 1 .. rows - 1 of the head's logits [rows][nv]: the top 16 (cand: token ids through map, or the row index;
/// unary: their logits), descending, ties to the lower index
void top16(const float* logits, int nv, int rows, const int32_t* map, int32_t* cand, float* unary, void* stream);
/// DFlash2's selector walk on the device: d_0 = *anchor; for i = 1 .. n: d_i = cand_i[argmax_j unary_i[j] +
/// sum_r succ[cand_i[j]][r] * pred[d_{i-1}][r] * gate_i[r]].  pred / succ: Q4_K tables of 256-wide rows (one block
/// each, by token id); gate [rows][256].  The drafts into out[0 .. n - 1]; score[i - 1] the winner's softmax weight.
void select_chain(const int32_t* cand, const float* unary, const float* gate, const void* pred, const void* succ,
                  const int32_t* anchor, int32_t* out, float* score, int n, void* stream);
/// The same walk for a sampled request (talus-next): *tau > 0 draws d_i from q_i = softmax(score_i / tau) over the 16
/// candidates (Gumbel-max, noise from (*seed, *ctr, i, j)); q[(i - 1) * 16 + j] gets q_i, score[i - 1] max_j q_i (known
/// before the draw: the stop rule's input).  *tau <= 0: the greedy walk (q = softmax at T 1).
void select_chain_q(const int32_t* cand, const float* unary, const float* gate, const void* pred, const void* succ,
                    const int32_t* anchor, int32_t* out, float* score, float* q, const float* tau, const uint32_t* seed,
                    const uint32_t* ctr, int n, void* stream);
/// Top-32 candidate selector chain walk (for drafters with selector_top_k = 32 such as NemoChonk DFlash2).
void select_chain32_q(const int32_t* cand, const float* unary, const float* gate, const void* pred, const void* succ,
                      const int32_t* anchor, int32_t* out, float* score, float* q, const float* tau,
                      const uint32_t* seed, const uint32_t* ctr, int n, void* stream);
/// Adaptive priority-expanded candidate tree selector (TOPK = 16 or 32) on the device.
/// Expands the highest cumulative-probability frontier nodes up to `max_nodes` (<= 32) and
/// `max_depth` (<= block_size - 1), branching up to `max_branch` children per node with
/// cumulative path prob >= `min_branch_p`. Writes topological arrays `out_tok`, `out_parent`
/// (`parent[0] = -1`, `0 <= parent[i] < i`), `out_prob`, and `*out_count`.
void select_tree16(const int32_t* cand, const float* unary, const float* gate, const void* pred, const void* succ,
                   const int32_t* anchor, int32_t* out_tok, int32_t* out_parent, float* out_prob, int32_t* out_count,
                   int max_nodes, int max_depth, int max_branch, float min_branch_p, void* stream);
void select_tree32(const int32_t* cand, const float* unary, const float* gate, const void* pred, const void* succ,
                   const int32_t* anchor, int32_t* out_tok, int32_t* out_parent, float* out_prob, int32_t* out_count,
                   int max_nodes, int max_depth, int max_branch, float min_branch_p, void* stream);
/// Dequantize a row-major Q4_K matrix [n_out, n_in] (n_in % 256 == 0) into FP16 [n_out, n_in].
void dequant_q4k_f16(const void* q4k, uint16_t* out_f16, int n_in, int n_out, void* stream);
/// Dequantize a row-major Q6_K matrix [n_out, n_in] (n_in % 256 == 0) into FP16 [n_out, n_in].
void dequant_q6k_f16(const void* q6k, uint16_t* out_f16, int n_in, int n_out, void* stream);
/// Fused side-1 dyn_conv + residual add (x += conv(in)) + RMSNorm (h = rms(x) * w) + optional Q8_1 quantization.
void conv_add_norm(const float* in, const float* dyn, const float* base, float* x, const float* w, float* h_out,
                   int n, int rows, int group, float eps, void* stream, void* q8 = nullptr);
/// Arbitrary-tap-count (ksize = 2 or 4) variant of conv_add_norm.
void conv_add_norm_k(const float* in, const float* dyn, const float* base, float* x, const float* w, float* h_out,
                     int n, int rows, int group, int ksize, float eps, void* stream, void* q8 = nullptr);
/// F16 KV-ring WMMA block-causal attention (rows = 8 or -8 for causal, heads = 4*k*heads_kv, hd = 128) + optional Q8_1 output.
void block_attn_f16_q8(const float* q, const void* kring_f16, const void* vring_f16, const int32_t* pos, int heads,
                       int heads_kv, int hd, int ring, int window, float scale, int rows, float* part, float* out,
                       void* q8, void* stream);
/// FP16 WMMA GEMM Y[T, N] = beta * Y + X[T, K] @ W[N, K]^T; converts x_f32 -> x_f16 when x_f32 != nullptr.
void gemm_f16(const float* x_f32, uint16_t* x_f16, const uint16_t* w_f16, float* y_f32, int T, int N, int K,
              float beta, void* stream);

/// Quantize target output head (Q6_K=14, Q8_0=8, Q4_K=12, Q4_0=2) [n_out, n_in] into draft-only 84-byte/256
/// DFlashQ2 blocks for fast 1-pass shortlist head projection (167 MiB for 248320 x 2048).
void quant_head_q2(const void* src, int src_type, void* dst_q2, int n_in, int n_out, void* stream);
/// Quantize a mapped subset `src[map[0..n_out-1]]` of the target output head into compact DFlashQ2 blocks.
void quant_head_q2_map(const void* src, int src_type, const int32_t* map, void* dst_q2, int n_in, int n_out,
                       void* stream);
/// Single-pass multi-column DFlashQ2 x Q8_1 GEMV for 1 <= ncols <= 32.
/// When prefix_rows > 0 and tail_delta > 0, rows [prefix_rows..n_out) read weight rows [prefix_rows+tail_delta..).
void gemv_q2_head(const void* w_q2, const void* x_q8, float* y, int n_in, int n_out, int ncols, void* stream,
                  int prefix_rows = 0, int tail_delta = 0);
/// Single-pass multi-column Q4_K (12) / Q6_K (14) x Q8_1 GEMV for 1 <= ncols <= 32.
int gemv_kq_multi(int ggml_type, const void* w, const void* x_q8, float* y, int n_in, int n_out, int ncols,
                  void* stream);
/// 2-stage parallel top-16 across all ng * b1 rows in one launch pair, with optional exact Q6_K/Q8_0 rescore
/// of top-32 shortlist candidates when exact_head != nullptr. scratch_i needs >= ng*b1*((nv+31)/32) uint32 elements.
void top16_batched(const float* logits, int nv, int ng, int b1, const int32_t* map, const void* exact_head,
                   int exact_head_type, const void* x_q8, int n_in, int32_t* cand, float* unary, float* scratch_v,
                   int32_t* scratch_i, void* stream, int prefix_rows = 0, int tail_delta = 0);
/// Same 2-stage parallel selector + exact rescore outputting all 32 candidates (selector_top_k = 32).
void top32_batched(const float* logits, int nv, int ng, int b1, const int32_t* map, const void* exact_head,
                   int exact_head_type, const void* x_q8, int n_in, int32_t* cand, float* unary, float* scratch_v,
                   int32_t* scratch_i, void* stream, int prefix_rows = 0, int tail_delta = 0);
/// Repack row-major Q4_K [n_out, n_in] into 16-row coalesced tiles (2304 B per 16x256 tile; pad n_out to 16).
void pack_q4k_tile16(const void* src_q4k, void* dst_tiled, int n_in, int n_out, void* stream);
/// Repack row-major Q6_K [n_out, n_in] into 16-row coalesced tiles (3584 B per 16x256 tile; pad n_out to 16).
void pack_q6k_tile16(const void* src_q6k, void* dst_tiled, int n_in, int n_out, void* stream);
/// Multi-output tiled Q4_K (ggml_type=12) or Q6_K (ggml_type=14) x Q8_1 GEMV for 1 <= ncols <= 32, 1 <= n_mats <= 8.
int gemv_tiled_multi(int ggml_type, int n_mats, const void* const* w_ptrs, float* const* y_ptrs, const int32_t* m_outs,
                     const void* x_q8, int n_in, int ncols, void* stream);
/// Quantize 5 separate [rows, d_model] FP32 tap buffers directly into contiguous [rows, 5 * d_model] Q8_1.
void quant_taps5_q8(const float* const* taps, void* out_q8, int d_model, int rows, void* stream);
/// Fused K QK-norm + RoPE + F16 K/V ring store across all n_layers (<= 8) in one launch.
/// Bit `l` in `no_rope_mask` skips RoPE on layer `l` (NoPE drafter layers).
void inject_kv_scatter_f16(int n_layers, float* const* k_ptrs, const float* const* v_ptrs, const float* const* k_norms,
                           void* const* k_rings, void* const* v_rings, int n_kv, int hd, int rows, const int32_t* pos_d,
                           int ring_len, float rope_theta, float rms_eps, void* stream, uint32_t no_rope_mask = 0);

}  // namespace talus::q36::dflash
