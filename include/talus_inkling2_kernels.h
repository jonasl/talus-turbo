/*
 * talus_inkling2_kernels.h - Inkling-2-Mini ("inkling2" / "inkling2_loop") HIP kernels for Talus.
 *
 * Thin per-engine specialization library (`build/libtalus_kernels_inkling2.so`) linking
 * `libtalus_kernels_common.so` for standard GGML MMVQ/MMQ/MoE/RMSNorm primitives and adding only
 * Inkling-2-specific ops:
 *   - Attention-Residual depth mixing (single, fused-norm, multi-query nq=3/4)
 *   - Rank-64 tanh gain/forget loop message controller (single + 3-channel)
 *   - 4-tap causal ShortConv (static + global dynamic taps, step + prefill seq + snap/rollback)
 *   - QK/Rel L2 clip + weightless V RMSNorm + log-position scaling tau
 *   - Paged SWA-1024 ring & Global (FP16 / Int8) KV store + RelPos Sink GQA attention + output gate
 *   - Sigmoid+bias top-k MoE routing (`route_scale`) & SITU activation (interleaved & split)
 *
 * All entry points take plain device pointers + hipStream_t (void*), are noexcept, return 0 on
 * success or a hipError_t code, and are HIP-graph capturable (no host sync or allocations).
 *
 * Attributions (MIT):
 *   - Mathematical semantics: Inkling-2-Mini by Thinking Machines Lab (Apache-2.0)
 *   - Kernel designs ported from Strata (`engine/src/inkling2/hip/`, Copyright (c) 2026 Niko1221
 *     and the Strata contributors, MIT). See THIRD_PARTY_NOTICES.md.
 */
#ifndef TALUS_INKLING2_KERNELS_H
#define TALUS_INKLING2_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TKI_ABI_VERSION 1

/* Global KV storage formats (aligned with talus-mem::kv_vmm::KvFormat). */
#define TKI_KV_F16      0
#define TKI_KV_INT8     1
#define TKI_KV_Q4       2
#define TKI_KV_RHT_K4V4 3
#define TKI_KV_RHT_K4V2 4
#define TKI_KV_RHT_K2V2 5

/* Up to 12 depth-block base pointers passed BY VALUE (zero H2D, 100% HIP-graph safe). */
typedef struct tki_block_ptrs12 {
    const float* p[12];
} tki_block_ptrs12_t;

typedef struct tki_ptr3 {
    const void* p[3];
} tki_ptr3_t;

typedef struct tki_fptr3 {
    const float* p[3];
} tki_fptr3_t;

typedef struct tki_mut_fptr3 {
    float* p[3];
} tki_mut_fptr3_t;

/* Device-resident slot descriptor for batched B=1..N decode/verify launches. */
typedef struct tki_attn_slot_desc {
    void*   k_buf;        /* SWA ring [swa_ring, kv_dim] f16, OR global pool base */
    void*   v_buf;        /* SWA ring [swa_ring, kv_dim] f16, OR global pool base */
    void*   k_scale;      /* NULL for F16; global Int8 scale pool base */
    void*   v_scale;      /* NULL for F16; global Int8 scale pool base */
    const int32_t* page_table; /* NULL for contiguous buffer; else chunk map for KvVmmPool */
    int32_t pos;          /* logical position of this token */
    int32_t kv_cap;       /* SWA ring capacity (e.g. 1024/4096) OR global max rows */
} tki_attn_slot_desc_t;

int tki_abi_version(void);

/* ---- 1. Attention-Residual Depth Mix ---- */

/* out[m, q, d] = sum_s softmax(dot(rms(state[s]), queries[q]) / sqrt(D)) * rms(state[s])[m, d]
 * where states = [bp.p[0..n_blocks-1], cur]. */
int tki_attn_res_mix(tki_block_ptrs12_t bp, int n_blocks,
                     const float* cur, const float* queries, float* out,
                     int M, int n_queries, int D, float rms_eps, void* stream);

/* Fused AttnRes (nq=1) + RMSNorm(out, norm_w, rms_eps). */
int tki_attn_res_mix_norm(tki_block_ptrs12_t bp, int n_blocks,
                          const float* cur, const float* query, const float* norm_w, float* out,
                          int M, int D, float rms_eps, void* stream);

/* Single-pass multi-query AttnRes for nq == 3 (global Q/K/V) or nq == 4 (cross-pass messages). */
int tki_attn_res_mix_multi(tki_block_ptrs12_t bp, int n_blocks,
                           const float* cur, const float* queries, float* out,
                           int M, int n_queries, int D, float rms_eps, void* stream);

/* Fused 3-query AttnRes writing directly to (out0, out1, out2), with optional per-branch RMSNorm
 * (when norm_w.p[0] != NULL). Eliminates deinterleave3 + 3x tk_rms_norm on global visits. */
int tki_attn_res_mix3(tki_block_ptrs12_t bp, int n_blocks,
                      const float* cur, const float* queries,
                      tki_mut_fptr3_t out_ptrs, tki_fptr3_t norm_w,
                      int M, int D, float rms_eps, void* stream);

/* Batched 3-branch in-place RMSNorm over (out_ptrs.p[0..2], norm_w.p[0..2]) in ONE launch. */
int tki_rmsnorm3(tki_mut_fptr3_t out_ptrs, tki_fptr3_t norm_w,
                 int M, int D, float rms_eps, void* stream);

/* ---- 2. Rank-64 Tanh Gain/Forget Loop Message Controller ---- */

/* Single channel:
 *   gate = W_down @ [rms(cur); rms(msg)]
 *   out  = (1 - tanh(W_forget @ gate)) * cur + tanh(W_gain @ gate) * msg
 * scratch_inv: [2 * M] floats; scratch_gate: [M * rank] floats.
 * bf16_weights: 0 = F32, 1 = BF16. */
int tki_loop_ctrl_step(const float* cur, const float* msg_base,
                       int msg_stride_ch, int msg_ch,
                       const void* w_down, const void* w_gain, const void* w_forget,
                       int bf16_weights,
                       float* scratch_inv, float* scratch_gate,
                       float* out, int M, int D, int rank, float rms_eps, void* stream);

/* Batched 3-channel (attn/q, k, v) loop controller.
 * scratch_inv: [6 * M] floats; scratch_gate: [3 * M * rank] floats. */
int tki_loop_ctrl_step3(tki_fptr3_t cur_in, const float* msg_base,
                        tki_ptr3_t w_down, tki_ptr3_t w_gain, tki_ptr3_t w_forget,
                        int bf16_weights,
                        float* scratch_inv, float* scratch_gate,
                        tki_mut_fptr3_t out_ptrs, int M, int D, int rank, float rms_eps,
                        void* stream);

/* ---- 3. 4-Tap Causal ShortConv (static + optional global dynamic taps) ---- */

/* Single-token step for B independent slots (or sequential positions of one slot if B==1).
 * history_ptrs[b] points to [3, C] float history (lag t-3, t-2, t-1), updated in-place.
 * static_w: [C, 4] float (lag 3, 2, 1, 0).
 * dyn_taps: NULL for static (scale = 1/sqrt(5)), or [B, n_heads, 4] float (lag 0, 1, 2, 3; scale = 1/3). */
int tki_sconv4_step_slots(const float* cur, const float* static_w, const float* dyn_taps,
                          float* const* history_ptrs, float* out,
                          int B, int C, int n_heads, void* stream);

/* Contiguous multi-token causal prefill for ONE slot: processes T sequential tokens [0..T-1]
 * reading/updating a single [3, C] float history buffer in-place in ONE kernel launch! */
int tki_sconv4_seq(const float* cur, const float* static_w, const float* dyn_taps,
                   float* history, float* out,
                   int T, int C, int n_heads, void* stream);

/* Same as tki_sconv4_seq, plus saves post-step [3, C] history after each t in 0..T-1 into
 * hist_trace[T * 3 * C] for zero-recompute speculative verify rollback. */
int tki_sconv4_seq_trace(const float* cur, const float* static_w, const float* dyn_taps,
                         float* history, float* hist_trace, float* out,
                         int T, int C, int n_heads, void* stream);

/* Same as tki_sconv4_step_slots / tki_sconv4_seq_trace, adding result into accum[t, c] += y. */
int tki_sconv4_step_slots_add(const float* cur, const float* static_w, const float* dyn_taps,
                              float* const* history_ptrs, float* accum,
                              int B, int C, int n_heads, void* stream);

int tki_sconv4_seq_trace_add(const float* cur, const float* static_w, const float* dyn_taps,
                             float* history, float* hist_trace, float* accum,
                             int T, int C, int n_heads, void* stream);

/* Fused K+V ShortConv-4 step/seq in ONE kernel launch (grid.z = 2). */
int tki_sconv4_kv_step_slots(const float* k_cur, const float* k_w, const float* k_dyn,
                             float* const* k_hist_ptrs, float* k_out,
                             const float* v_cur, const float* v_w, const float* v_dyn,
                             float* const* v_hist_ptrs, float* v_out,
                             int B, int C, int n_heads, void* stream);

int tki_sconv4_kv_seq_trace(const float* k_cur, const float* k_w, const float* k_dyn,
                            float* k_hist, float* k_trace, float* k_out,
                            const float* v_cur, const float* v_w, const float* v_dyn,
                            float* v_hist, float* v_trace, float* v_out,
                            int T, int C, int n_heads, void* stream);

/* Tree-topology ShortConv-4 for speculative tree verify (T <= 16 nodes):
 * tree_lags[t * 3 + 0..2]: lag-(3, 2, 1) source indices; < 0 reads history[s + 3], >= 0 reads cur[s].
 * Leaves `history` untouched and writes per-node post-step [3, C] history into `hist_trace[t]`. */
int tki_sconv4_tree_trace(const float* cur, const float* static_w, const float* dyn_taps,
                          const float* history, float* hist_trace, float* out,
                          const int32_t* tree_lags, int T, int C, int n_heads, void* stream);

int tki_sconv4_tree_trace_add(const float* cur, const float* static_w, const float* dyn_taps,
                              const float* history, float* hist_trace, float* accum,
                              const int32_t* tree_lags, int T, int C, int n_heads, void* stream);

int tki_sconv4_kv_tree_trace(const float* k_cur, const float* k_w, const float* k_dyn,
                             const float* k_hist, float* k_trace, float* k_out,
                             const float* v_cur, const float* v_w, const float* v_dyn,
                             const float* v_hist, float* v_trace, float* v_out,
                             const int32_t* tree_lags, int T, int C, int n_heads, void* stream);

/* ---- 4. QK/Rel L2 Clip + Weightless V Norm + Log-Pos Tau ---- */

/* In-place prep for B tokens:
 *   - Q [B, n_head, head_dim]: scale by q_clip_scale (per-head if q_clip_per_head else shared),
 *     L2-clip to qk_clip, multiply by tau(pos) if is_global.
 *   - R [B, n_head, d_rel]: scale by r_clip_scale (per-head if r_clip_per_head else shared),
 *     L2-clip to rel_clip, multiply by tau(pos) if is_global.
 *   - K [B, n_kv, head_dim]: L2-clip (no scale) to qk_clip.
 *   - V [B, n_kv, head_dim]: weightless RMSNorm (eps = rms_eps).
 * pos_dev: device int32[B] (only read when is_global != 0). */
int tki_qkvr_prep(float* q, float* r, float* k, float* v,
                  const float* q_clip_scale, int q_clip_per_head,
                  const float* r_clip_scale, int r_clip_per_head,
                  const int32_t* pos_dev, int is_global,
                  int B, int n_head, int n_kv, int head_dim, int d_rel,
                  float qk_clip, float rel_clip, float rms_eps,
                  int log_floor, float log_alpha, void* stream);

/* ---- 5. KV Store & RelPos Sink GQA Attention ---- */

/* Store B tokens of K, V [B, kv_dim] f32 into per-slot SWA-1024 FP16 rings or Global (F16/Int8)
 * contiguous/paged pools. `chunk_shift`: 0 for contiguous, else log2(rows_per_chunk) (e.g. 10 -> 1024). */
int tki_kv_store_slots(const float* k_in, const float* v_in,
                       const tki_attn_slot_desc_t* slots_dev,
                       int B, int n_kv, int head_dim,
                       int is_swa, int kv_fmt, int chunk_shift, void* stream);

/* Store T contiguous prefill tokens [T, kv_dim] starting at pos0 into one slot's SWA ring or Global pool. */
int tki_kv_store_seq(const float* k_in, const float* v_in,
                     void* k_buf, void* v_buf, void* k_scale, void* v_scale,
                     const int32_t* page_table,
                     int pos0, int T, int n_kv, int head_dim, int kv_cap,
                     int is_swa, int kv_fmt, int chunk_shift, void* stream);

/* Device-pos variant of tki_kv_store_seq (reads pos_dev[t] on GPU; 100% HIP-graph capturable). */
int tki_kv_store_seq_dev(const float* k_in, const float* v_in,
                         void* k_buf, void* v_buf, void* k_scale, void* v_scale,
                         const int32_t* page_table,
                         const int32_t* pos_dev, int T, int n_kv, int head_dim, int kv_cap,
                         int is_swa, int kv_fmt, int chunk_shift, void* stream);

/* Compact winning tree-path KV rows from temporary tree slots `src_pos[k]` into logical `dst_pos[k]`
 * (for k = 0..n_moves-1 in ascending dst_pos order; handles all 6 KV formats + scales + paging). */
int tki_kv_compact_rows(void* k_buf, void* v_buf, void* k_scale, void* v_scale,
                        const int32_t* page_table,
                        const int32_t* src_pos_dev, const int32_t* dst_pos_dev,
                        int n_moves, int n_kv, int head_dim, int kv_cap,
                        int is_swa, int kv_fmt, int chunk_shift, void* stream);

/* Decode / batched-slots RelPos Sink GQA attention with fused sigmoid(gate_a) output gating.
 * rel_proj_t: [rel_extent, d_rel] float (row-major by distance d=0..rel_extent-1).
 * sinks: [B, n_head] float; gate_a: [B, n_head * head_dim] float; out: [B, n_head * head_dim] float. */
int tki_attn_decode_slots(const float* q, const float* r, const float* sinks, const float* gate_a,
                          const float* rel_proj_t,
                          const tki_attn_slot_desc_t* slots_dev,
                          float* out,
                          int B, int n_head, int n_kv, int head_dim,
                          int d_rel, int rel_extent, int swa_win,
                          int is_swa, int kv_fmt, int chunk_shift, void* stream);

/* Split-KV Global decode/batched-slots RelPos Sink GQA attention (2-pass, HIP-graph safe).
 * n_split: number of KV splits (e.g. 16).
 * split_scratch: [B * n_head * n_split * (head_dim + 2)] floats. */
int tki_attn_decode_slots_split(const float* q, const float* r, const float* sinks,
                                const float* gate_a, const float* rel_proj_t,
                                const tki_attn_slot_desc_t* slots_dev,
                                float* split_scratch, float* out,
                                int B, int n_head, int n_kv, int head_dim,
                                int d_rel, int rel_extent, int swa_win,
                                int is_swa, int kv_fmt, int chunk_shift, int n_split,
                                void* stream);

/* Causal prefill RelPos Sink GQA attention for T contiguous tokens of ONE slot starting at pos0.
 * K/V for positions 0..pos0+T-1 must already be stored in k_buf/v_buf. */
int tki_attn_prefill_seq(const float* q, const float* r, const float* sinks, const float* gate_a,
                         const float* rel_proj_t,
                         const void* k_buf, const void* v_buf,
                         const void* k_scale, const void* v_scale,
                         const int32_t* page_table,
                         float* out,
                         int pos0, int T, int n_head, int n_kv, int head_dim,
                         int d_rel, int rel_extent, int swa_win, int kv_cap,
                         int is_swa, int kv_fmt, int chunk_shift, void* stream);

/* Device-pos variant of tki_attn_prefill_seq (reads pos_dev[t] on GPU; 100% HIP-graph capturable). */
int tki_attn_prefill_seq_dev_split(const float* q, const float* r, const float* sinks, const float* gate_a,
                                   const float* rel_proj_t,
                                   const void* k_buf, const void* v_buf,
                                   const void* k_scale, const void* v_scale,
                                   const int32_t* page_table,
                                   float* split_scratch, float* out,
                                   const int32_t* pos_dev, int T, int n_head, int n_kv, int head_dim,
                                   int d_rel, int rel_extent, int swa_win, int kv_cap,
                                   int is_swa, int kv_fmt, int chunk_shift, int n_split, void* stream);

int tki_attn_prefill_seq_dev(const float* q, const float* r, const float* sinks, const float* gate_a,
                             const float* rel_proj_t,
                             const void* k_buf, const void* v_buf,
                             const void* k_scale, const void* v_scale,
                             const int32_t* page_table,
                             float* out,
                             const int32_t* pos_dev, int T, int n_head, int n_kv, int head_dim,
                             int d_rel, int rel_extent, int swa_win, int kv_cap,
                             int is_swa, int kv_fmt, int chunk_shift, void* stream);

/* Split-KV GQA-3 tree-masked speculative verify (T <= 16 tree nodes stored at KV slots [pos0..pos0+T-1]):
 * pos_dev[t] = pos0 + depth[t] (logical position); kv_pos0_dev points to pos0;
 * tree_anc_mask[t] has bit j set iff tree node j is an ancestor of node t (including t);
 * tree_depth[j] gives depth of tree node j for exact RelPos distance `pos_dev[t] - (pos0 + tree_depth[j])`. */
int tki_attn_verify_tree_split(const float* q, const float* r, const float* sinks,
                               const float* gate_a, const float* rel_proj_t,
                               const void* k_buf, const void* v_buf,
                               const void* k_scale, const void* v_scale,
                               const int32_t* page_table,
                               float* split_scratch, float* out,
                               const int32_t* pos_dev, const int32_t* kv_pos0_dev,
                               const uint32_t* tree_anc_mask, const int32_t* tree_depth,
                               int T, int n_head, int n_kv, int head_dim,
                               int d_rel, int rel_extent, int swa_win, int kv_cap,
                               int is_swa, int kv_fmt, int chunk_shift, int n_split, void* stream);

/* ---- 6. MoE Routing (Sigmoid + Bias + Top-K + Route Scale) & SITU Activation ---- */

/* logits: [T, n_experts] f32, bias: [n_experts] f32.
 * Outputs: out_ids [T, top_k] i32, out_weights [T, top_k] f32. */
int tki_route_sigmoid_bias_topk(const float* logits, const float* bias,
                                int32_t* out_ids, float* out_weights,
                                int T, int n_experts, int top_k, float route_scale,
                                void* stream);

/* Concatenated SITU: gu is [rows, 2 * inter] where [0..inter)=gate, [inter..2*inter)=up; out is [rows, inter]. */
int tki_situ_concat(const float* gu, float* out,
                    int rows, int inter, float beta, float lb, void* stream);

/* Interleaved SITU: gu is [rows, 2 * inter] where even=gate, odd=up; out is [rows, inter].
 * act = (beta * tanh(g / beta) * sigmoid(g)) * (lb * tanh(u / lb)). */
int tki_situ_interleaved(const float* gu, float* out,
                         int rows, int inter, float beta, float lb, void* stream);

/* Split SITU: gate is [rows, inter], up is [rows, inter]; out is [rows, inter]. */
int tki_situ_split(const float* gate, const float* up, float* out,
                   int rows, int inter, float beta, float lb, void* stream);

/* ---- 7. NVFP4 MoE, Q8_0 WMMA Prefill & BF16 small-matrix helpers ---- */

/* hipBLAS handle lifecycle (host-owned, used for FP16 WMMA prefill GEMMs). */
int tki_blas_create(void** out_handle);
int tki_blas_destroy(void* handle);

/* Deinterleave [M, 3, D] -> three separate [M, D] buffers in ONE launch (HIP-graph safe). */
int tki_deinterleave3(const float* src, float* out0, float* out1, float* out2,
                      int M, int D, void* stream);

/* Gather rows: dst[i, :] = src[idx[i], :] for i in [0..n_rows-1]. */
int tki_gather_f32(const float* src, const int32_t* idx_dev, float* dst,
                   int n_rows, int cols, void* stream);

/* Weighted scatter-add: dst[idx[i], :] += w[i] * src[i, :] for i in [0..n_rows-1]. */
int tki_scatter_add_f32(const float* src, const int32_t* idx_dev, const float* weights_dev,
                        float* dst, int n_rows, int cols, void* stream);

/* FP16 WMMA prefill GEMM for Q8_0 weights:
 * Dequantizes W_q8_0 [n_out, n_in] -> scratch_w_f16, converts x [n_tok, n_in] -> scratch_x_f16,
 * and computes y [n_tok, n_out] = x @ W^T via hipBLAS FP16->FP32 GEMM. */
int tki_q8_0_gemm_f16(void* blas_handle, const void* w_q8_0, const float* x_f32, float* y_f32,
                      void* scratch_w_f16, void* scratch_x_f16,
                      int n_tok, int n_in, int n_out, void* stream);

/* FP16 WMMA prefill GEMM for one NVFP4 matrix [n_out, n_in] with scalar scale:
 * Dequantizes W_nvfp4 -> scratch_w_f16, converts x [n_tok, n_in] -> scratch_x_f16,
 * and computes y [n_tok, n_out] = x @ W^T via hipBLAS FP16->FP32 GEMM. */
int tki_nvfp4_gemm_f16(void* blas_handle, const void* w_nvfp4, float scale,
                       const float* x_f32, float* y_f32,
                       void* scratch_w_f16, void* scratch_x_f16,
                       int n_tok, int n_in, int n_out, void* stream);

/* Indirect NVFP4 MoE mat-vec: for each invocation k in [0..n_ids-1],
 *   eid = ids_dev[k]
 *   x_k = x + (x_per_id ? k : (k / x_group)) * n_in
 *   y[k, o] = (expert_scales ? expert_scales[eid] : 1.0f) * dot(W_nvfp4[eid, o], x_k)
 * Supports n_in % 64 == 0 (e.g. 2304, 1152). */
int tki_nvfp4_mmvq_ids(const void* w_exps, size_t expert_bytes,
                       const float* expert_scales,
                       const int32_t* ids_dev, int n_ids, int x_group,
                       const float* x, int x_per_id,
                       float* y, int n_in, int n_out, void* stream);

/* Dequantize one NVFP4 matrix [n_out, n_in] to FP16 [n_out, n_in] with scalar `scale`. */
int tki_nvfp4_dequant_f16(const void* w_nvfp4, float scale,
                          void* out_f16, int n_in, int n_out, void* stream);

/* On-GPU MoE routing bucket sort (zero host sync, 100% HIP-graph capturable):
 * Groups route_ids[n_tok * top_k] + route_w[n_tok * top_k] by expert e in 0..n_experts-1 into:
 *   exp_offsets[n_experts + 1] (prefix sums),
 *   exp_tok_idx[n_tok * top_k] (source token index t in 0..n_tok-1),
 *   exp_weights[n_tok * top_k] (route weight w). */
int tki_moe_group_tokens(const int32_t* route_ids, const float* route_w,
                         int32_t* exp_offsets, int32_t* exp_tok_idx, float* exp_weights,
                         int n_tok, int top_k, int n_experts, void* stream);

/* Single-launch GPU grouped NVFP4 MoE GEMM (reads each active expert row once per 8 tokens!):
 *   - If gather_x == 1 (gate_up): reads x[exp_tok_idx[pos], :] -> writes y[pos, :]
 *   - If gather_x == 0 (down):    reads x[pos, :] -> atomicAdds exp_weights[pos] * dot into y[exp_tok_idx[pos], :] */
int tki_nvfp4_grouped_mm(const void* w_exps, size_t expert_bytes,
                         const float* expert_scales,
                         const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                         const float* exp_weights,
                         const float* x, float* y,
                         int n_experts, int n_in, int n_out, int gather_x, void* stream);

/* Single-launch GPU grouped Q8_0 MoE GEMM (reads each active Q8_0 expert row once per 8 tokens!):
 *   - If gather_x == 1 (gate_up): reads x[exp_tok_idx[pos], :] -> writes y[pos, :]
 *   - If gather_x == 0 (down):    reads x[pos, :] -> atomicAdds exp_weights[pos] * dot into y[exp_tok_idx[pos], :] */
int tki_q8_0_grouped_mm(const void* w_exps, size_t expert_bytes,
                        const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                        const float* exp_weights,
                        const float* x, float* y,
                        int n_experts, int n_in, int n_out, int gather_x, void* stream);

/* Small BF16 weight matrix multiply: y[M, N] = x[M, K] @ W_bf16[N, K]^T (for sink_proj, dyn_conv_proj). */
int tki_bf16_matmul(const float* x, const uint16_t* w_bf16, float* y,
                    int M, int N, int K, void* stream);

/* ---- 8. Elementwise helpers ---- */

/* out[i] = cap * tanh(x[i] / cap) (in-place allowed). */
int tki_softcap(float* x, int n, float cap, void* stream);

/* out[i] = a[i] + b[i] (may alias out == a or out == b). */
int tki_add(const float* a, const float* b, float* out, int n, void* stream);

/* Copy all 48 visits' ShortConv-4 histories between two flat buffers (for speculative snapshot/rollback). */
int tki_copy_f32(const float* src, float* dst, size_t n_floats, void* stream);

/* ---- 9. Generic DSpark Block-8 Recurrent Markov Drafter kernels ---- */

/* Mix 4 target hidden-state taps with pre-softmaxed mix_w[4] + RMSNorm(norm_w, rms_eps).
 * If pos_arr != NULL and ring_cap > 0, row m is written to out[(pos_arr[m] % ring_cap) * hidden]. */
int tki_dspark_mix_taps(const float* tap0, const float* tap1,
                        const float* tap2, const float* tap3,
                        const float* mix_w_4, const float* norm_w,
                        float* out, const int32_t* pos_arr, int ring_cap,
                        int n_tok, int hidden, float rms_eps, void* stream);

/* Per-head RMSNorm + NeoX half-split RoPE (pairs (d, d + head_dim/2)) on x[n_tok, n_heads, head_dim]. */
int tki_dspark_rmsnorm_rope(float* x, const float* norm_w, const int32_t* pos_arr,
                            float rope_theta, float rms_eps,
                            int n_tok, int n_heads, int head_dim, void* stream);

/* Store K/V [n_tok, n_kv, head_dim] F32 into FP16 context cache [cap, n_kv, head_dim]. */
int tki_dspark_kv_store_f16(const float* k_f32, const float* v_f32,
                            void* k_cache, void* v_cache,
                            const int32_t* pos_arr, int n_tok,
                            int n_kv, int head_dim, int cap, int is_swa, void* stream);

/* Fill cur[1..block_size-1] from mask_embd[(s-1)*hidden]. */
int tki_dspark_fill_mask(const float* mask_embd, float* cur,
                         int block_size, int hidden, void* stream);

/* Non-causal Block-B attention: attends committed FP16 ctx [c0..*apos_dev-1] + all B draft tokens. */
int tki_dspark_block_attn(const float* q, const float* kd, const float* vd,
                          const void* ctx_k_f16, const void* ctx_v_f16,
                          const int32_t* apos_dev, int is_swa, int swa_win, int ctx_cap,
                          int block_size, int n_head, int n_kv, int head_dim,
                          float* out, void* stream);

/* Standard SwiGLU: out[i] = silu(gate[i]) * up[i]. */
int tki_dspark_swiglu(const float* gate, const float* up, float* out, int n, void* stream);

/* Build compact symmetric per-row INT4 screening plane [vocab, hidden/2] + scales [vocab] from Q8_0 lm_head. */
int tki_dspark_build_screen_i4(const void* w_q8_0, uint8_t* out_i4, float* out_scales,
                               int vocab, int hidden, void* stream);

/* Fast 7-slot INT4 screening GEMM: base_logits[n_dr, vocab] = h[n_dr, hidden] @ W_i4[vocab, hidden]^T. */
int tki_dspark_screen_i4(const uint8_t* w_i4, const float* w_scales,
                         const float* h_f32, float* base_logits,
                         int vocab, int hidden, int n_dr, void* stream);

/* Two-stage parallel Top-K candidate extraction from base_logits[n_slots, ld] (vocab <= ld).
 * tmp_ids/tmp_vals must hold [n_slots, 2048] elements; cand_ids/cand_base hold [n_slots, k_cand]. */
int tki_dspark_top_cand(const float* base_logits, int vocab, int ld,
                        int n_slots, int k_cand,
                        int32_t* tmp_ids, float* tmp_vals,
                        int32_t* cand_ids, float* cand_base, void* stream);

/* Build joint_out[2*rank + 2*hidden] = [state, bf16(markov_w1[*prev_tok_dev]), hidden_s, f_rnn[(*apos_dev-1)%frnn_cap]]. */
int tki_dspark_markov_prep(const int32_t* prev_tok_dev, const float* state,
                           const float* hidden_s, const float* f_rnn_ring,
                           const int32_t* apos_dev, int frnn_cap,
                           const uint16_t* markov_w1_bf16,
                           float* joint_out, int rank, int hidden, void* stream);

/* Wave32 BF16 GEMV with bias: y[n_out] = W_bf16[n_out, n_in] @ x[n_in] + bias[n_out]. */
int tki_dspark_bf16_matvec_bias(const uint16_t* w_bf16, const float* bias,
                                const float* x, float* y,
                                int n_in, int n_out, void* stream);

/* GRU state update: proj[3*rank] -> updates state[rank] in-place, writes lat_out[rank] = tanh(p2). */
int tki_dspark_markov_gru_upd(const float* proj, float* state, float* lat_out,
                              int rank, void* stream);

/* Score k_cand candidates against markov_w2[row, 0..rank] BF16 + markov_w2_bias[row] + cand_base[k],
 * apply softcap*tanh(x/softcap), pick top-1 -> writes *prev_tok_dev, *out_id_slot, *out_conf_slot. */
int tki_dspark_markov_score_top1(const uint16_t* markov_w2_bf16,
                                 const float* markov_w2_bias,
                                 const float* lat,
                                 const int32_t* cand_ids,
                                 const float* cand_base,
                                 int k_cand, int rank, float softcap,
                                 int32_t* prev_tok_dev,
                                 int32_t* out_id_slot,
                                 float* out_conf_slot,
                                 void* stream);

/* ---- 10. Inkling-2-Mini 23-layer ViT kernels (LayerNorm, Axial 2D RoPE, Bidir Attn, LayerScale, GELU, BF16->FP16 WMMA) ---- */

int tki_vit_layernorm(const float* x, const float* w, const float* b, float* out,
                      int rows, int D, float eps, void* stream);

int tki_vit_rope_2d(float* q, float* k, const float* cos_tbl, const float* sin_tbl,
                    int S, int n_head, int head_dim, void* stream);

int tki_vit_attn_bidir(const float* q, const float* k, const float* v, float* out,
                       int S, int n_head, int head_dim, void* stream);

int tki_vit_gelu_exact(float* x, int n, void* stream);

int tki_vit_layerscale_add(float* cur, const float* proj, const float* gamma,
                           int rows, int D, void* stream);

int tki_vit_bf16_gemm_bias(void* blas_handle, const uint16_t* w_bf16, const float* bias,
                           const float* x_f32, float* y_f32,
                           void* scratch_w_f16, void* scratch_x_f16,
                           int M, int K, int N, void* stream);

/* ---- 11. Neutrino-2 (FV51MAC1) native compressed weight kernels ----
 *
 * Format semantics & kernel math adapted from incoai/splash (Apache-2.0) for Fermion Research's
 * Neutrino-2 (`FV51MAC1` / `fermion_v51_mac_v1`) on Inkling-2-Mini (`inkling2_loop`).
 * All entry points are HIP-graph capturable (device pointers + stream only). */

int tki_fv51_embed(const uint8_t* tier_of_tok, const uint32_t* row_of_tok,
                   const uint8_t* q4_q, const void* q4_sc,
                   const uint8_t* q3_q, const void* q3_sc,
                   const uint8_t* tail_p, const void* tail_al,
                   const float* t0_w,
                   const float* embed_sg, const float* embed_q9,
                   const int8_t* vocab_lut_i8,
                   const int32_t* tokens, float* out,
                   int rows, int vocab_size, int tail_r, void* stream);

int tki_fv51_r51_2304(const float* x, const float* signs, const float* q9,
                      void* x_rot_f16,
                      const void* eora_b_f16, float* eora_t,
                      int rows, void* stream);

int tki_fv51_r51_3072(const float* x, const float* signs, const float* q3,
                      void* x_rot_f16,
                      const void* eora_b_f16, float* eora_t,
                      int rows, void* stream);

int tki_fv51_nf4_g128(const void* pay, const void* sc_f16,
                      const void* x_rot_f16, float* out,
                      const void* eora_a_f16, const float* eora_t,
                      const uint32_t* perm, int perm_offset,
                      int rows, int in_cols, int out_cols, int out_stride,
                      void* stream);

int tki_fv51_nf5_g64(const void* pay, const void* sc_f16,
                     const void* x_rot_f16, float* out,
                     int rows, int in_cols, int out_cols, int out_stride,
                     void* stream);

int tki_fv51_nf3_g128(const void* pay, const void* sc_f16,
                      const void* x_rot_f16,
                      const uint32_t* perm, int perm_offset,
                      float* out,
                      int rows, int in_cols, int out_cols, int out_stride,
                      void* stream);

int tki_fv51_lmhead_t0(const void* t0_w_f16, const float* x_unrot,
                       const uint32_t* perm, int perm_offset,
                       float* logits,
                       int rows, int tier_rows, int vocab_unpadded, int vocab_padded,
                       void* stream);

int tki_fv51_lmhead_t3_trellis(const void* pay, const void* al_f16,
                               const void* x_rot_f16, const void* vocab_cb128k_f16,
                               const uint32_t* perm, int perm_offset,
                               float* logits,
                               int rows, int tier_rows, int vocab_padded,
                               void* stream);

int tki_fv51_moe_gu(const void* gu_pay, const void* gu_al_f16, const void* meta_u4,
                    const int32_t* route_ids,
                    const void* x_rot_f16, const void* exp_cb128k_f16,
                    float* gu_out,
                    int n_tok, int top_k, void* stream);

int tki_fv51_moe_situ_r51(const float* gu_in, const float* dn_signs, const float* dn_q9,
                          void* dn_rot_f16,
                          int n_routes, float beta, float lb, void* stream);

int tki_fv51_moe_dn(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                    const int32_t* route_ids,
                    const void* dn_rot_f16, const void* exp_cb128k_f16,
                    float* dn_out,
                    int n_routes, void* stream);

/* Stage-2 fused & expert-grouped FV51 kernels */
int tki_fv51_r51_qkv_2304(const float* x0, const float* x1, const float* x2,
                          const float* signs, const float* q9,
                          void* x_rot_f16,
                          const void* eora_b_f16, float* eora_t,
                          const uint16_t* sink_w_bf16, float* sinks_out,
                          int rows, int rot_mask, void* stream);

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
                          void* stream);

int tki_fv51_attn_kv_nf5(const void* k_pay, const void* k_sc,
                         const void* v_pay, const void* v_sc,
                         const void* x_rot_f16,
                         float* k_out, float* v_out,
                         int rows, int do_k, int do_v, int k_slot, int v_slot,
                         void* stream);

int tki_fv51_moe_r51_router(const float* x, const float* signs, const float* q9,
                            void* x_rot_f16,
                            const void* router_w_f16, float* router_logits,
                            int rows, void* stream);

int tki_fv51_moe_gu_grouped(const void* gu_pay, const void* gu_al_f16, const void* meta_u4,
                            const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                            const void* x_rot_f16, const void* exp_cb128k_f16,
                            float* gu_out,
                            int n_experts, void* stream);

int tki_fv51_moe_dn_grouped(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                            const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                            const float* exp_weights,
                            const void* dn_rot_f16, const void* exp_cb128k_f16,
                            float* moe_out,
                            int n_experts, void* stream);

/* Fused single-token MoE down + weighted atomicAdd combine into zeroed moe_out. */
int tki_fv51_moe_dn_combine(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                            const int32_t* route_ids, const float* route_w,
                            const void* dn_rot_f16, const void* exp_cb128k_f16,
                            float* moe_out,
                            int top_k, void* stream);

/* RDNA 3.5 FP16 WMMA prefill GEMMs for NF4-g128 / NF5-g64 + Streaming BK=64 LDS Trellis->WMMA MoE. */
int tki_fv51_nf4_gemm_f16(void* blas_handle, const void* pay, const void* sc_f16,
                          const void* x_rot_f16, float* out_f32,
                          const void* eora_a_f16, const float* eora_t,
                          void* scratch_w_f16,
                          int n_tok, int in_cols, int out_cols, void* stream);

int tki_fv51_nf5_gemm_f16(void* blas_handle, const void* pay, const void* sc_f16,
                          const void* x_rot_f16, float* out_f32,
                          void* scratch_w_f16,
                          int n_tok, int in_cols, int out_cols, void* stream);

int tki_fv51_moe_gu_wmma(const void* gu_pay, const void* gu_al_f16, const void* meta_u4,
                         const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                         const void* x_rot_f16, const void* exp_cb128k_f16,
                         float* gu_out,
                         int n_experts, void* stream);

int tki_fv51_moe_dn_wmma(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                         const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                         const float* exp_weights,
                         const void* dn_rot_f16, const void* exp_cb128k_f16,
                         float* moe_out,
                         int n_experts, void* stream);

int tki_fv51_lmhead_t3_mask(const uint32_t* perm, int perm_offset,
                            float* logits,
                            int rows, int tier_rows, int vocab_padded,
                            void* stream);

/* ---- 12. Neutrino-2 native FEAG3M01 (Eagle-3 v2 NF4) drafter helpers ---- */

int tki_f32_to_f16(const float* src, void* dst_f16, int n, void* stream);

/* Fuse 4 target taps [n_tok, D] via per-tap RMSNorm + direct per-channel fuse_ch_weight[4,4,D]:
 *   cf_out[0..2] = rms_norm(sum_k fuse_ch[l,k] * rms(tap_k, tap_norm_k), dflare_norm_l)  (3 layers)
 *   in_feat_out  = rms_norm(sum_k fuse_ch[3,k] * rms(tap_k, tap_norm_k), input_dflare_norm) (last row only if last_only!=0) */
int tki_feag_fuse_taps(const float* tap0, const float* tap1,
                       const float* tap2, const float* tap3,
                       const float* tap_norm0, const float* tap_norm1,
                       const float* tap_norm2, const float* tap_norm3,
                       const float* fuse_ch_weight,
                       const float* dflare_norm0, const float* dflare_norm1,
                       const float* dflare_norm2, const float* input_dflare_norm,
                       float* cf0_out, float* cf1_out, float* cf2_out,
                       float* in_feat_last_out,
                       int n_tok, int D, float rms_eps, void* stream);

/* Autoregressive step input:
 *   If rec_norm == NULL (step 0): out = emb + gate * feat + step_bias
 *   If rec_norm != NULL (step>0): out = emb + gate * rms_norm(feat, rec_norm, rms_eps) + step_bias */
int tki_feag_step_input(const float* emb, const float* feat,
                        const float* rec_norm, const float* gate,
                        const float* step_bias, float* out,
                        int D, float rms_eps, void* stream);

/* Causal single-token GQA attention over FP16 ring ctx_k/v [ctx_cap, n_kv, head_dim]
 * (up to *apos_dev tokens, sliding window ctx_cap) + F32 draft_k/v [n_draft, n_kv, head_dim]. */
int tki_feag_attn_step(const float* q, const void* ctx_k_f16, const void* ctx_v_f16,
                       const float* draft_k, const float* draft_v,
                       const int32_t* apos_dev, int n_draft, int ctx_cap,
                       int n_head, int n_kv, int head_dim,
                       float* out, void* stream);

/* Softcap(cap) + parallel argmax + softmax top-1 probability over n_vocab shortlist logits.
 * Writes vocab_ids[best_idx] to *out_tok and top-1 prob to *out_conf. */
int tki_feag_shortlist_top1(const float* logits, const int32_t* vocab_ids,
                            int n_vocab, float softcap,
                            int32_t* out_tok, float* out_conf, void* stream);

/* Same as tki_feag_shortlist_top1, returning top-2 (out_tok2[0..1], out_conf2[0..1]) in one pass. */
int tki_feag_shortlist_top2(const float* logits, const int32_t* vocab_ids,
                            int n_vocab, float softcap,
                            int32_t* out_tok2, float* out_conf2, void* stream);

/* Exact sparse softmax shortlist extraction for lossless sampled speculative drafting.
 * Output buffer layout (1032 bytes): { int32_t count; float max_p; int32_t ids[128]; float probs[128]; }.
 * If <= 128 shortlist entries have (scaled_logit - max) > log_thresh, writes count = N (1..128),
 * exact full-vocab max_p = 1/sum_exp, and their mapped vocab_ids + exact softmax probs.
 * Otherwise writes count = -1 and exact max_p so the host can skip or fall back to full logits. */
typedef struct {
    int32_t count;
    float max_p;
    int32_t ids[128];
    float probs[128];
} tki_feag_sparse_out_t;

int tki_feag_shortlist_sparse(const float* logits, const int32_t* vocab_ids,
                              int n_vocab, float softcap, float inv_temp,
                              float log_thresh, tki_feag_sparse_out_t* out,
                              void* stream);

/* Fused single-row RMSNorm -> optional FP16 and/or F32 outputs (eliminates D2D copy + f32_to_f16). */
int tki_feag_rms_norm_out(const float* src, const float* w,
                          void* dst_f16, float* dst_f32,
                          int D, float rms_eps, void* stream);

/* Fused single-token NF4-g128 Q+K+V projection (writes K/V directly to draft KV slots). */
int tki_feag_qkv_nf4(const void* q_pay, const void* q_sc,
                     const void* k_pay, const void* k_sc,
                     const void* v_pay, const void* v_sc,
                     const void* x_f16,
                     float* q_out, float* k_out, float* v_out,
                     int d, int q_dim, int kv_dim, void* stream);

/* Fused single-token per-head RMSNorm + NeoX half-split RoPE for both Q and K. */
int tki_feag_qk_rope(float* q, float* k,
                     const float* q_norm, const float* k_norm,
                     const int32_t* pos_dev, float rope_theta, float rms_eps,
                     int n_head, int n_kv, int head_dim, void* stream);

/* Causal single-token GQA attention writing FP16 directly for o_proj (skips f32_to_f16). */
int tki_feag_attn_step_f16(const float* q, const void* ctx_k_f16, const void* ctx_v_f16,
                           const float* draft_k, const float* draft_v,
                           const int32_t* apos_dev, int n_draft, int ctx_cap,
                           int n_head, int n_kv, int head_dim,
                           void* out_f16, void* stream);

/* Fused single-token NF4-g128 Gate+Up projection. */
int tki_feag_gate_up_nf4(const void* g_pay, const void* g_sc,
                         const void* u_pay, const void* u_sc,
                         const void* x_f16, float* g_out, float* u_out,
                         int d, int inter, void* stream);

/* Fused SwiGLU -> FP16 output (eliminates f32_to_f16). */
int tki_feag_swiglu_f16(const float* gate, const float* up, void* out_f16,
                        int n, void* stream);

/* Fused single-token NF4-g128 projection + residual add: accum_f32[col] += W @ x_f16. */
int tki_feag_nf4_add(const void* pay, const void* sc_f16,
                     const void* x_f16, float* accum_f32,
                     int n_in, int n_out, void* stream);

/* ---- 13. Neutrino-2 XDNA2 NPU hybrid GPU+NPU prefill helpers ---- */

int tki_fv51_nf4_gemm_f16_cols(const void* pay, const void* sc_f16,
                               const void* x_rot_f16, float* out_f32,
                               const void* eora_a_f16, const float* eora_t,
                               int n_tok, int in_cols, int out_cols,
                               int col_start, int col_count, void* stream);

int tki_fv51_moe_gu_wmma_masked(const void* gu_pay, const void* gu_al_f16, const void* meta_u4,
                                const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                                const void* x_rot_f16, const void* exp_cb128k_f16,
                                float* gu_out, const uint8_t* skip_expert,
                                int n_experts, void* stream);

int tki_fv51_moe_dn_wmma_masked(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                                const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                                const float* exp_weights,
                                const void* dn_rot_f16, const void* exp_cb128k_f16,
                                float* moe_out, const uint8_t* skip_expert,
                                int n_experts, void* stream);

int tki_fv51_dequant_nf4_slice_f16(const void* pay, const void* sc_f16,
                                   void* dst_f16, int in_cols, int row0, int valid_rows,
                                   void* stream);

int tki_fv51_dequant_trellis_expert_f16(const void* pay, const void* al_f16, const void* meta_u4,
                                        const void* exp_cb128k_f16, void* dst_f16,
                                        int is_gu, int expert, int row0, int valid_rows,
                                        void* stream);

/* Direct fused Trellis -> XDNA2 v8bfp16ebs8 weight encoder (zero intermediate FP16 DRAM traffic!). */
int tki_fv51_dequant_trellis_expert_bfp16(const void* pay, const void* al_f16, const void* meta_u4,
                                          const void* exp_cb128k_f16, void* dst_bfp16,
                                          int is_gu, int expert, int row0, int valid_rows,
                                          void* stream);

int tki_fv51_eora_a_add_f32(const void* eora_a_f16, const float* eora_t,
                            float* out_f32, int rows, int col_start, int col_count, int out_cols,
                            void* stream);

int tki_fv51_npu_create(const char* npu_dir, void** out_ctx, char* err_buf, size_t err_cap);
void tki_fv51_npu_destroy(void* ctx);
int tki_fv51_npu_healthy(const void* ctx);
int tki_fv51_npu_has_shape(const void* ctx, int M, int K, int N);
void tki_fv51_npu_get_stats(const void* ctx,
                            uint64_t* submits, uint64_t* waits, uint64_t* slices_run,
                            uint64_t* npu_wait_us, uint64_t* host_wait_us);

int tki_fv51_npu_encode_nf4_slices(void* ctx, const void* pay, const void* sc_f16,
                                   int in_cols, int out_cols, int col_start, int n_slices,
                                   int32_t* out_b_ids, void* stream);

int tki_fv51_npu_submit_f16(void* ctx, int op_slot, const void* x_f16,
                            int T, int pad_M, int K,
                            const int32_t* b_ids, int n_slices,
                            void* ready_stream);

int tki_fv51_npu_finish_f32(void* ctx, int op_slot,
                            int T, int pad_M, int n_slices, int col_start, int out_cols,
                            float* out_f32, const void* eora_a_f16, const float* eora_t,
                            void* consumer_stream);

int tki_fv51_npu_moe_stream_launch(void* ctx, int is_gu,
                                   const void* pay, const void* al_f16, const void* meta_u4,
                                   const int32_t* exp_offsets_host, const int32_t* exp_tok_idx_dev,
                                   const float* exp_weights_dev,
                                   const void* x_rot_f16, const void* exp_cb128k_f16,
                                   float* y_out_f32,
                                   const int32_t* npu_experts_host, int n_npu_experts,
                                   void* main_stream);

int tki_fv51_npu_moe_stream_join(void* ctx, void* main_stream);

/* ---- 14. Experimental gated INT8 dp4a Trellis MoE (TALUS_FV51_MOE_DP4A=1|2) ---- */

/* Quantize rotated FP16 activations [n_rows, n_chunks*576] into packed int8x4 u32 words
 * with dynamic symmetric scales (per_g64=0 -> 1 scale per 576-element chunk, per_g64=1 ->
 * 1 scale per 64-element group, pre-divided by 32*127). */
int tki_fv51_quant_x_i8(const void* x_rot_f16,
                        uint32_t* x_i8_u32,
                        float* x_sc_f32,
                        int n_rows, int n_chunks, int per_g64,
                        void* stream);

int tki_fv51_moe_gu_dp4a(const void* gu_pay, const void* gu_al_f16, const void* meta_u4,
                         const int32_t* route_ids,
                         const uint32_t* x_i8_u32, const float* x_sc_f32,
                         const void* exp_lut_i8,
                         float* gu_out,
                         int n_tok, int top_k, int per_g64, void* stream);

int tki_fv51_moe_dn_dp4a(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                         const int32_t* route_ids,
                         const uint32_t* x_i8_u32, const float* x_sc_f32,
                         const void* exp_lut_i8,
                         float* dn_out,
                         int n_routes, int per_g64, void* stream);

int tki_fv51_moe_gu_grouped_dp4a(const void* gu_pay, const void* gu_al_f16, const void* meta_u4,
                                 const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                                 const uint32_t* x_i8_u32, const float* x_sc_f32,
                                 const void* exp_lut_i8,
                                 float* gu_out,
                                 int n_experts, int per_g64, void* stream);

int tki_fv51_moe_dn_grouped_dp4a(const void* dn_pay, const void* dn_al_f16, const void* meta_u4,
                                 const int32_t* exp_offsets, const int32_t* exp_tok_idx,
                                 const float* exp_weights,
                                 const uint32_t* x_i8_u32, const float* x_sc_f32,
                                 const void* exp_lut_i8,
                                 float* moe_out,
                                 int n_experts, int per_g64, void* stream);

#ifdef __cplusplus
}
#endif

#endif /* TALUS_INKLING2_KERNELS_H */
