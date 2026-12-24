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
#define TKI_KV_F16  0
#define TKI_KV_INT8 1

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

#ifdef __cplusplus
}
#endif

#endif /* TALUS_INKLING2_KERNELS_H */
