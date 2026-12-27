/*
 * talus_nemochonk_kernels.h - Mistral 5 Nano / Flash ("nemochonk") kernels for the Talus Rust host.
 *
 * Separate shared library: build-nemochonk/libtalus_kernels_nemochonk.so (C ABI, dlopen'd by talus-model::nemochonk).
 * Plain device pointers + hipStream_t (passed as void*), return 0 on success or a hipError_t code.
 * Activations are row-major [T][dim] (T = tokens in the window).
 *
 * Mathematical semantics follow Mistral 5 Nano (params.json) and the llama.cpp nemochonk implementation
 * (PRs #35025, #35028, #35052, MIT). Block formats (Q8_0, MXFP4) follow ggml (MIT). See THIRD_PARTY_NOTICES.md.
 */
#ifndef TALUS_NEMOCHONK_KERNELS_H
#define TALUS_NEMOCHONK_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TKN_ABI_VERSION 20

#define TKN_MAX_GDP_LAYERS 64
#define TKN_MAX_MQA_LAYERS 16

/* MQA K/V cache storage formats (`--kv`), mirroring qwen4exp's set. The DSA
 * lightning-indexer key cache stays F16 in every format (top-k selection is
 * driven by it, exactly as qwen4 keeps its indexer out of `--kv`).
 * Row layouts are self-describing per row (scales interleaved ahead of codes)
 * so a single buffer pointer per tensor suffices and tkn_slot_view_t is unchanged:
 *   TKN_KV_F16  : [head_dim __half]                                  (2 B/elem)
 *   TKN_KV_INT8 : [(head_dim/64) __half scale | head_dim int8 code]  (symmetric, scale = absmax/127 per 64)
 *   TKN_KV_Q4_0 : [(head_dim/32) block_q4_0]                         (ggml block: __half d + 16 nibble bytes,
 *                 elements j / j+16 in low / high nibble; Hadamard-rotated before quantizing)
 *   TKN_KV_K8V4 : K as TKN_KV_INT8 + V as rotated TKN_KV_Q4_0        (qwen4's hybrid: exact int8 scores, 4-bit V)
 * Rotated formats store Ĥ·x (normalized 256-point Hadamard); attention rotates Q on the fly and
 * un-rotates the output once, so scores and values are exact up to quantization noise. */
#define TKN_KV_F16      0
#define TKN_KV_INT8     1
#define TKN_KV_Q4_0     2
#define TKN_KV_K8V4     3
#define TKN_KV_RHT_K4V4 4
#define TKN_KV_RHT_K4V2 5
#define TKN_KV_RHT_K2V2 6

/* Device-resident slot pointer view updated via one <1.5 KiB async H2D copy before B=1
 * hipGraphLaunch so a single set of captured B=1 graphs serves every slot and KV capacity. */
typedef struct tkn_slot_view {
    float* gdp_conv[TKN_MAX_GDP_LAYERS];
    float* gdp_ssm[TKN_MAX_GDP_LAYERS];
    void*  mqa_k[TKN_MAX_MQA_LAYERS];
    void*  mqa_v[TKN_MAX_MQA_LAYERS];
    void*  mqa_k_idx[TKN_MAX_MQA_LAYERS];
    int32_t pos;
    int32_t ld_scores;
} tkn_slot_view_t;

/* GGML tensor type IDs supported by libtalus_kernels_nemochonk.so */
#define TKN_QTYPE_F32          0
#define TKN_QTYPE_F16          1
#define TKN_QTYPE_Q4_0         2
#define TKN_QTYPE_Q5_0         6
#define TKN_QTYPE_Q8_0         8
#define TKN_QTYPE_BF16         30
#define TKN_QTYPE_MXFP4        39
/* 32-element 6-bit symmetric block (26 bytes/32 elems = 6.50 bpw, full FP16 scale per 32 elems) */
#define TKN_QTYPE_Q6_0         106
/* Lossless in-place packed Q8_0 layout: [qs_plane (n_out * n_in int8) | d_plane (n_out * (n_in/32) __half)] */
#define TKN_QTYPE_Q8_0_PACKED  108

int tkn_abi_version(void);

/* ---- hipBLAS lifecycle (owned by host, used for batched prompt GEMMs) ---- */
int tkn_blas_create(void** out_handle);
int tkn_blas_destroy(void* handle);

/* ---- Wide-Residual hyper-connections (3 static streams: [T][3][n_embd]) ---- */

/* streams[t][s][i] = x[t][i] for s in 0..n_stream-1 */
int tkn_hc_repeat(const float* x, float* streams, int T, int n_stream, int n_embd, void* stream);

/* sum[t][i] = sum_s w_read[s] * streams[t][s][i]; out[t][i] = rmsnorm(sum[t], eps) * norm_w[i] */
int tkn_hc_read_norm(const float* streams, const float* w_read, const float* norm_w,
                     float* out, int T, int n_stream, int n_embd, float eps, void* stream);

/* streams_new[t][d][i] = (sum_s mix[d * n_stream + s] * streams[t][s][i]) + w_write[d] * update[t][i]
 * mix is stored in GGML row-major [dst][src] (ne0 = src, ne1 = dst). Operates safely in-place on streams. */
int tkn_hc_write(float* streams, const float* mix, const float* w_write, const float* update,
                 int T, int n_stream, int n_embd, void* stream);

/* ---- Generic elementwise / norms / embeddings / sampling ---- */

/* y[r][i] = x[r][i] * rsqrt(mean(x[r]^2) + eps) * (w ? w[i] : 1) */
int tkn_rms_norm(const float* x, const float* w, float* y, int rows, int cols, float eps, void* stream);

/* y[r][i] = ((x[r][i] - mean) * rsqrt(var + eps)) * (w ? w[i] : 1) + (b ? b[i] : 0) */
int tkn_layer_norm(const float* x, const float* w, const float* b, float* y,
                   int rows, int cols, float eps, void* stream);

/* y[i] = relu(limit * tanh(x[i] / limit))^2  (if limit <= 0: relu(x[i])^2); may alias y == x */
int tkn_relu_clamp_sqr(const float* x, float* y, int n, float limit, void* stream);

/* y[i] += x[i] */
int tkn_add(float* y, const float* x, int n, void* stream);

/* Fused MTP input prep: out[t][0..cols] = rmsnorm(e[t], enorm, eps),
 *                       out[t][cols..2*cols] = rmsnorm(h[t], hnorm, eps). */
int tkn_concat_norm2(const float* e, const float* enorm, const float* h, const float* hnorm,
                     float* out, int T, int cols, float eps, void* stream);

/* Gather token embeddings: out[t][0..n_embd-1] = dequant(table[tok[t]]), tok is device int32[T].
 * Supports qtype = TKN_QTYPE_Q8_0, TKN_QTYPE_BF16, TKN_QTYPE_F32, TKN_QTYPE_F16. */
int tkn_embed(int qtype, const void* table, const int32_t* tok, float* out,
              int T, int n_embd, void* stream);

/* Greedy argmax per row: x is [rows][n] with row stride ld >= n. out_idx is device int32[rows]. */
int tkn_argmax_rows(const float* x, int n, int rows, int ld, int32_t* out_idx, void* stream);

/* Greedy argmax + top-1 softmax probability per row (for --spec-min-p early-stop without D2H logits).
 * Writes out_idx[r] and out_prob[r] = exp(max_v - max_v) / sum_j exp(x[r][j] - max_v). */
int tkn_argmax_prob_rows(const float* x, int n, int rows, int ld,
                         int32_t* out_idx, float* out_prob, void* stream);

/* Exact GPU top-K (1 <= k <= 128) + full-vocab (max_v, sum_exp) per row for fast temperature/top-p/min-p
 * sampling and speculative rejection without transferring full vocab logits D2H.
 * Outputs are descending by logit (ties broken by ascending token id).
 * out_max[r] = max_j x[r][j], out_sum_exp[r] = sum_j exp((x[r][j] - out_max[r]) * inv_temp). */
int tkn_topk_logits_rows(const float* x, int n, int rows, int ld,
                         int k, float inv_temp,
                         int32_t* out_ids, float* out_vals,
                         float* out_max, float* out_sum_exp, void* stream);

/* ---- Pre-quantized Q8_1 (36 bytes / 32 elements) + Fused HC/Norm/Act (STRATA_QFUSE) ---- */

/* Quantize F32 [T][n_in] -> block_q8_1 [T][n_in / 32]. */
int tkn_quantize_q8_1(const float* x, void* out_q8, int T, int n_in, void* stream);

/* Unnormalized wide-residual stream readout: out[t][i] = sum_s w_read[s] * streams[t][s][i]
 * (or mean across streams when w_read == NULL). Used for DFlash2 block_readout feature taps. */
int tkn_hc_read(const float* streams, const float* w_read, float* out,
                int T, int n_stream, int n_embd, void* stream);

/* Fused hc_read_norm + optional F32 write + Q8_1 quantize (out_f32 may be NULL). */
int tkn_hc_read_norm_q8(const float* streams, const float* w_read, const float* norm_w,
                        float* out_f32, void* out_q8,
                        int T, int n_stream, int n_embd, float eps, void* stream);

/* Fused hc_write(streams, mix, w_write, update) + next hc_read_norm_q8(streams, next_w_read, next_norm_w).
 * Updates streams in-place and produces next_out_f32 (may be NULL) + next_out_q8 in one kernel! */
int tkn_hc_write_read_norm_q8(float* streams, const float* mix, const float* w_write, const float* update,
                              const float* next_w_read, const float* next_norm_w,
                              float* next_out_f32, void* next_out_q8,
                              int T, int n_stream, int n_embd, float eps, void* stream);

/* Fused optional hc_write(streams, mix, w_write, update) [skipped if mix == NULL] +
 * 1 or 2 hc_read_norm_q8 outputs from streams in a single VRAM pass!
 * Eliminates inter-layer streams re-reads and MoE dual-read streams traffic. */
int tkn_hc_write_read2_norm_q8(float* streams, const float* mix, const float* w_write, const float* update,
                               const float* w_read1, const float* norm_w1,
                               float* out_f32_1, void* out_q8_1,
                               const float* w_read2, const float* norm_w2,
                               float* out_f32_2, void* out_q8_2,
                               int T, int n_stream, int n_embd, float eps, void* stream);

/* Fused rms_norm + optional F32 write + Q8_1 quantize (out_f32 may be NULL). */
int tkn_rms_norm_q8(const float* x, const float* w, float* out_f32, void* out_q8,
                    int rows, int cols, float eps, void* stream);

/* Fused relu_clamp_sqr + Q8_1 quantize (writes directly to block_q8_1 [T][cols/32]). */
int tkn_relu_clamp_sqr_q8(const float* x, void* out_q8, int T, int cols, float limit, void* stream);

/* Fused MTP concat_norm2 + Q8_1 quantize: writes block_q8_1 [T][(2*cols)/32] directly. */
int tkn_concat_norm2_q8(const float* e, const float* enorm, const float* h, const float* hnorm,
                        void* out_q8, int T, int cols, float eps, void* stream);

/* ---- Dense linear projections (F32 / Q8_0 / Q8_0_PACKED / BF16) ---- */

/* y[t][r] = dot(W[r], x[t]), W is F32 [n_out][n_in], x is F32 [T][n_in], y is F32 [T][n_out]. */
int tkn_f32_matvec(const float* W, const float* x, float* y, int n_in, int n_out, int T, void* stream);

/* y[t][r] = dot(W[r], x[t]), W is Q8_0/Q8_0_PACKED/BF16/F32 [n_out][n_in], x is F32 [T][n_in], y is F32 [T][n_out]. */
int tkn_linear(void* blas_handle, int qtype, const void* W, const float* x, float* y,
               int n_in, int n_out, int T, void* scratch_f16, void* stream);

/* Pre-quantized Q8_0 / Q8_0_PACKED x Q8_1 linear (zero re-quantization of x!).
 * For Q8_0_PACKED: n_out_total is the full matrix row count (locates d_plane = W + n_out_total * n_in);
 * n_out <= n_out_total computes only rows [0 .. n_out - 1] (zero-VRAM prefix slice for MTP draft vocab!). */
int tkn_linear_q8(int qtype, const void* W, int n_out_total, const void* x_q8, float* y,
                  int n_in, int n_out, int T, void* stream);

/* Dequantize Q8_1 [T][n_in/32] -> BF16 [T][n_in] once so sibling prefill projections share x_bf16. */
int tkn_dequant_q8_1_to_bf16(const void* x_q8, void* x_bf16, int T, int n_in, void* stream);

/* Prefill linear taking pre-dequantized BF16 activations x_bf16 [T][n_in] directly (T >= 64).
 * Falls back to error if qtype/shape is unsupported on BF16 hipBLASLt path. */
int tkn_linear_bf16_x(int qtype, const void* W, int n_out_total, const void* x_bf16, float* y,
                      int n_in, int n_out, int T, void* stream);

/* Enable/disable zero-extra-VRAM W8A8 (iu8 WMMA) dense trunk prefill in tkn_linear_q8 (T >= 64).
 * Defaults to TALUS_NEMOCHONK_PF_I8 env var (0 = off, 1 = on); runtime setter overrides it. */
void tkn_set_prefill_i8(int enable);
int tkn_get_prefill_i8(void);

/* Enable/disable opt-in Hadamard-rotated W4A4 (iu4 WMMA) dense trunk prefill in tkn_linear_q8 (T >= 64).
 * Defaults to TALUS_NEMOCHONK_PF_I4 env var (0 = off, 1 = on); runtime setter overrides it. */
void tkn_set_prefill_i4(int enable);
int tkn_get_prefill_i4(void);

/* Explicit per-call Hadamard-rotated W4A4 (iu4 WMMA) prefill linear (T >= 64, n_out >= 128, n_in % 256 == 0).
 * Used by selective per-role / per-layer W4A4 gating; returns non-zero if shape/qtype is unsupported. */
int tkn_linear_q8_i4(int qtype, const void* W, int n_out_total, const void* x_q8, float* y,
                     int n_in, int n_out, int T, void* stream);

/* Gather n_rows arbitrary rows of row_bytes each from src -> dst on GPU (for compact MTP draft vocab head). */
int tkn_gather_rows(const void* src, const int32_t* row_ids, void* dst,
                    int n_rows, size_t row_bytes, void* stream);

/* On-the-fly GPU requantization from Q8_0 [n_rows][n_in] -> Q4_0 / Q5_0 / Q6_0 (n_in % 32 == 0). */
int tkn_requant_q8_0(const void* src_q8_0, void* dst, int dst_qtype,
                     int n_rows, int n_in, void* stream);

/* Enable/disable exact iu8 WMMA for grouped MXFP4 routed MoE prefill (T >= 32).
 * Defaults to TALUS_NEMOCHONK_MXFP4_I8 env var (0 = off, 1 = on); runtime setter overrides it. */
void tkn_set_mxfp4_i8(int enable);
int tkn_get_mxfp4_i8(void);

/* ---- MXFP4 kernels (routed experts) ---- */

/* Dequantize n_rows x n_cols MXFP4 matrix to FP32 or FP16 (n_cols % 32 == 0). */
int tkn_dequant_mxfp4_f32(const void* src, float* dst, int n_rows, int n_cols, void* stream);
int tkn_dequant_mxfp4_f16(const void* src, void* dst_f16, int n_rows, int n_cols, void* stream);

/* Routed expert matvec over MXFP4 3D expert tensor W[n_expert][n_out][n_in]:
 * For each routing entry idx in 0..T*k-1:
 *   e = ids[idx]
 *   x_row = x_per_id ? x[idx] : x[idx / k]
 *   y[idx][r] = dot(dequant(W[e][r]), x_row)
 * expert_bytes = byte stride of one expert slab W[e] (= (size_t)n_out * (n_in / 32) * 17). */
int tkn_mxfp4_ids_matvec(const void* W, size_t expert_bytes, const int32_t* ids,
                         int T, int k, const float* x, int x_per_id,
                         float* y, int n_in, int n_out, void* stream);

/* Fused MXFP4 up-projection + relu_clamp_sqr + direct Q8_1 output (zero F32 exp_up round-trip!).
 * Input x_q8 is block_q8_1 [T][n_in / 32] (when x_per_id == 0) or [T*k][n_in / 32].
 * Output out_q8 is block_q8_1 [T*k][n_out / 32] (n_out % 32 == 0). */
int tkn_mxfp4_up_relu2_q8(const void* W, size_t expert_bytes, const int32_t* ids,
                          int T, int k, const void* x_q8, int x_per_id,
                          void* out_q8, int n_in, int n_out, float relu_limit, void* stream);

/* MXFP4 routed expert matvec taking pre-quantized block_q8_1 activations directly. */
int tkn_mxfp4_ids_matvec_q8(const void* W, size_t expert_bytes, const int32_t* ids,
                            int T, int k, const void* x_q8, int x_per_id,
                            float* y, int n_in, int n_out, void* stream);

/* ---- MoE routing and combine ---- */

/* Sigmoid routing with bias (score space when bias_on_logits == 0, logit space when != 0):
 *   probs = sigmoid(logits)
 *   sel = (bias_on_logits ? logits : probs) + bias
 *   ids[t][0..k-1] = top_k(sel[t])
 *   w[t][j] = probs[ids[t][j]] / (norm_w ? max(sum, 6.103515625e-5f) : 1.0f) * scale */
int tkn_router(const float* logits, const float* bias, int32_t* ids, float* weights,
               int T, int n_exp, int k, float scale, int norm_w, int bias_on_logits, void* stream);

/* out[t][i] = sum_{j=0..k-1} weights[t][j] * expert_out[t*k + j][i] */
int tkn_moe_combine(const float* expert_out, const float* weights, float* out,
                    int T, int k, int dim, void* stream);

/* Fused moe_combine + rms_norm(norm_w, eps) + Q8_1 quantize (out_f32 may be NULL). */
int tkn_moe_combine_norm_q8(const float* expert_out, const float* weights, const float* norm_w,
                            float* out_f32, void* out_q8,
                            int T, int k, int dim, float eps, void* stream);

/* ---- GDP (Gated Delta Product, r = 3 Householder updates per token) ---- */

/* Causal depthwise conv1d (kernel size 4) + SiLU over concatenated [q_raw | k_raw | v_raw]:
 *   q_raw: [T][c_q]     (c_q = H * d_k = 3072)
 *   k_raw: [T][c_k]     (c_k = r * H * d_k = 9216)
 *   v_raw: [T][c_v]     (c_v = r * H * d_v = 4608)
 *   conv_state: [C][3]  (C = c_q + c_k + c_v = 16896; col 0 oldest .. col 2 newest; updated in-place)
 *   conv_w:     [C][4]  (F32 weights; w[c*4 + 0..3] multiplies [t-3, t-2, t-1, t])
 *   q_out: [T][c_q], k_out: [T][c_k], v_out: [T][c_v] (SiLU-activated) */
int tkn_gdp_conv_silu(const float* q_raw, const float* k_raw, const float* v_raw,
                      float* conv_state, const float* conv_w,
                      float* q_out, float* k_out, float* v_out,
                      int T, int c_q, int c_k, int c_v, void* stream);

/* GDP rectangular recurrence (H=24, d_k=128, d_v=64, r=3):
 *   q_mixed:   [T][H][d_k]          (L2-normed inside kernel with l2_eps = 1e-6)
 *   k_mixed:   [T][r][H][d_k]       (L2-normed inside kernel with l2_eps = 1e-6)
 *   v_mixed:   [T][r][H][d_v]
 *   alpha_raw: [T][H]               (decay g = softplus(alpha + dt_b) * ssm_a; clamped to [decay_min, 0] if decay_min < 0)
 *   beta_raw:  [T][r][H]            (sigmoid applied inside kernel)
 *   ssm_a:     [H]                  (already -exp(A_log) from GGUF)
 *   dt_b:      [H]
 *   state:     [H][d_v][d_k]        (F32 transposed state S[h][j][i], updated in-place)
 *   out:       [T][H][d_v]          (scaled by 1/sqrt(d_k)) */
int tkn_gdp_step(const float* q_mixed, const float* k_mixed, const float* v_mixed,
                 const float* alpha_raw, const float* beta_raw,
                 const float* ssm_a, const float* dt_b,
                 float* state, float* out,
                 int T, int H, int d_k, int d_v, int r,
                 float l2_eps, float decay_min, void* stream);

/* Mamba2 output gate + per-head RMSNorm + channel weight:
 *   y[t][h][j] = rmsnorm_dv(out[t][h] * silu(gate_raw[t][h]), eps)[j] * ssm_norm[h*d_v + j] */
int tkn_gdp_gate_norm(const float* out, const float* gate_raw, const float* ssm_norm,
                      float* y, int T, int H, int d_v, float eps, void* stream);

/* Fused Mamba2 output gate + per-head RMSNorm + direct Q8_1 quantization (d_v % 32 == 0). */
int tkn_gdp_gate_norm_q8(const float* out, const float* gate_raw, const float* ssm_norm,
                         void* out_q8, int T, int H, int d_v, float eps, void* stream);

/* Multi-slot batched GDP decode (1 token per slot across B independent slots in one launch):
 *   conv_states_ptrs: device array of B pointers, each pointing to slot b's [C][3] F32 conv state.
 *   ssm_states_ptrs:  device array of B pointers, each pointing to slot b's [H][d_v][d_k] F32 state. */
int tkn_gdp_conv_silu_batch(const float* q_raw, const float* k_raw, const float* v_raw,
                            float* const* conv_states_ptrs, const float* conv_w,
                            float* q_out, float* k_out, float* v_out,
                            int B, int c_q, int c_k, int c_v, void* stream);

int tkn_gdp_step_batch(const float* q_mixed, const float* k_mixed, const float* v_mixed,
                       const float* alpha_raw, const float* beta_raw,
                       const float* ssm_a, const float* dt_b,
                       float* const* ssm_states_ptrs, float* out,
                       int B, int H, int d_k, int d_v, int r,
                       float l2_eps, float decay_min, void* stream);

/* Verify-window GDP kernels (T tokens of one slot, saving post-token state after every token t):
 *   conv_snaps: [T][C][3] F32; conv_state is updated to post-(T-1) state.
 *   ssm_snaps:  [T][H][d_v][d_k] F32; state is updated to post-(T-1) state. */
int tkn_gdp_conv_silu_snaps(const float* q_raw, const float* k_raw, const float* v_raw,
                            float* conv_state, float* conv_snaps, const float* conv_w,
                            float* q_out, float* k_out, float* v_out,
                            int T, int c_q, int c_k, int c_v, void* stream);

int tkn_gdp_step_snaps(const float* q_mixed, const float* k_mixed, const float* v_mixed,
                       const float* alpha_raw, const float* beta_raw,
                       const float* ssm_a, const float* dt_b,
                       float* state, float* ssm_snaps, float* out,
                       int T, int H, int d_k, int d_v, int r,
                       float l2_eps, float decay_min, void* stream);

/* ---- NoPE MQA (16Q : 1KV, head_dim = 256) + DSA Lightning Indexer (4H x 128, top_k = 2048) ---- */

/* Append K and V (F32 [T][head_dim]) into F16 KV caches at rows [pos0 .. pos0 + T - 1]. */
int tkn_kv_store_f16(const float* k, const float* v, void* k_cache_f16, void* v_cache_f16,
                     int pos0, int T, int n_kv_heads, int head_dim, void* stream);

/* LayerNorm(ik, ln_w, ln_b, eps) -> store as F16 into k_idx_cache[pos0 .. pos0 + T - 1][idx_dim]. */
int tkn_idx_store_f16(const float* ik, const float* ln_w, const float* ln_b, float ln_eps,
                      void* k_idx_cache_f16, int pos0, int T, int idx_dim, void* stream);

/* DSA Lightning Indexer scoring:
 *   q_idx: [T][idx_heads][idx_dim] (F32)
 *   k_idx_cache_f16: [>= pos0 + T][idx_dim] (F16)
 *   w_idx: [T][idx_heads] (F32, pre-scaled by 1/sqrt(idx_heads * idx_dim) or scaled inside via w_scale)
 *   scores: [T][n_kv] (F32, n_kv = pos0 + T; ik > pos0 + t gets -INFINITY) */
int tkn_idx_scores(const float* q_idx, const void* k_idx_cache_f16, const float* w_idx,
                   float* scores, int pos0, int T, int idx_heads, int idx_dim,
                   float w_scale, void* stream);

/* Select top-K key indices per token from scores[T][n_kv] -> topk_idx[T][top_k] (int32).
 * Only positions <= pos0 + t can be selected (others are -INFINITY). */
int tkn_idx_topk(const float* scores, int32_t* topk_idx,
                 int pos0, int T, int n_kv, int top_k, void* stream);

/* NoPE MQA attention:
 *   q: [T][n_heads][head_dim] (F32)
 *   k_cache_f16, v_cache_f16: [>= pos0 + T][n_kv_heads][head_dim] (F16)
 *   topk_idx: NULL for dense causal attention (over 0..pos0+t), or device int32[T][top_k] for sparse DSA.
 *   out: [T][n_heads][head_dim] (F32), scale = 1/sqrt(head_dim). */
int tkn_mqa_attn(const float* q, const void* k_cache_f16, const void* v_cache_f16,
                 const int32_t* topk_idx, int top_k,
                 float* out, int pos0, int T, int n_heads, int n_kv_heads, int head_dim,
                 float scale, void* stream);

/* HIP-graph-capturable dense MQA/KV variants taking a device-resident int32_t* pos_d. */
int tkn_graph_prepare(int max_pairs, int max_mqa_rows);

int tkn_kv_store_f16_posd(const float* k, const float* v, void* k_cache_f16, void* v_cache_f16,
                          const int32_t* pos_d, int T, int n_kv_heads, int head_dim, void* stream);

int tkn_idx_store_f16_posd(const float* ik, const float* ln_w, const float* ln_b, float ln_eps,
                           void* k_idx_cache_f16, const int32_t* pos_d, int T, int idx_dim, void* stream);

int tkn_mqa_attn_posd(const float* q, const void* k_cache_f16, const void* v_cache_f16,
                      float* out, const int32_t* pos_d, int T, int n_heads, int n_kv_heads,
                      int head_dim, float scale, void* stream);

/* HIP-graph-capturable sparse DSA MQA/indexer variants taking a device-resident int32_t* pos_d. */
int tkn_idx_scores_posd(const float* q_idx, const void* k_idx_cache_f16, const float* w_idx,
                        float* scores, const int32_t* pos_d, int T, int ld_scores,
                        int idx_heads, int idx_dim, float w_scale, void* stream);

int tkn_idx_topk_posd(const float* scores, int32_t* topk_idx,
                      const int32_t* pos_d, int T, int ld_scores, int top_k, void* stream);

int tkn_mqa_attn_sparse_posd(const float* q, const void* k_cache_f16, const void* v_cache_f16,
                             const int32_t* topk_idx, int top_k,
                             float* out, const int32_t* pos_d, int T, int n_heads, int n_kv_heads,
                             int head_dim, float scale, void* stream);

/* Slot-independent B=1 HIP graph variants reading session state pointers + (pos, ld_scores)
 * from a device-resident tkn_slot_view_t (zero recapture across slots 0..7 or KV growth!). */
int tkn_gdp_conv_silu_snaps_view(const float* q_raw, const float* k_raw, const float* v_raw,
                                 const tkn_slot_view_t* view, int layer_idx,
                                 float* conv_snaps, const float* conv_w,
                                 float* q_out, float* k_out, float* v_out,
                                 int T, int c_q, int c_k, int c_v, void* stream);

int tkn_gdp_step_snaps_view(const float* q_mixed, const float* k_mixed, const float* v_mixed,
                            const float* alpha_raw, const float* beta_raw,
                            const float* ssm_a, const float* dt_b,
                            const tkn_slot_view_t* view, int layer_idx,
                            float* ssm_snaps, float* out,
                            int T, int H, int d_k, int d_v, int r,
                            float l2_eps, float decay_min, void* stream);

int tkn_kv_store_f16_view(const float* k, const float* v,
                          const tkn_slot_view_t* view, int layer_idx,
                          int T, int n_kv_heads, int head_dim, void* stream);

int tkn_idx_store_f16_view(const float* ik, const float* ln_w, const float* ln_b, float ln_eps,
                           const tkn_slot_view_t* view, int layer_idx,
                           int T, int idx_dim, void* stream);

int tkn_mqa_attn_view(const float* q, const tkn_slot_view_t* view, int layer_idx,
                      float* out, int T, int n_heads, int n_kv_heads,
                      int head_dim, float scale, void* stream);

int tkn_idx_scores_view(const float* q_idx, const tkn_slot_view_t* view, int layer_idx,
                        const float* w_idx, float* scores, int T,
                        int idx_heads, int idx_dim, float w_scale, void* stream);

int tkn_idx_topk_view(const float* scores, int32_t* topk_idx,
                      const tkn_slot_view_t* view, int T, int top_k, void* stream);

int tkn_mqa_attn_sparse_view(const float* q, const tkn_slot_view_t* view, int layer_idx,
                             const int32_t* topk_idx, int top_k,
                             float* out, int T, int n_heads, int n_kv_heads,
                             int head_dim, float scale, void* stream);

/* ---- Quantized-KV variants of kv_store / mqa_attn (TKN_KV_* above) ----
 * kv_fmt == TKN_KV_F16 delegates to the plain F16 entry points above (identical behavior).
 * Quantized formats require head_dim == 256 and n_kv_heads == 1. Row byte counts per
 * (token, KV head), which the host uses for allocation / grow / copy / park sizing:
 *   K row: F16 2*hd | INT8 hd + 2*(hd/64) | Q4_0 18*(hd/32) | K8V4 = INT8
 *   V row: F16 2*hd | INT8 hd + 2*(hd/64) | Q4_0 18*(hd/32) | K8V4 = Q4_0
 * (head_dim = 256: F16 512, INT8 264, Q4_0/K8V4-V 144.) */

int tkn_kv_store_fmt(const float* k, const float* v, void* k_cache, void* v_cache,
                     int pos0, int T, int n_kv_heads, int head_dim, int kv_fmt, void* stream);

int tkn_kv_store_fmt_posd(const float* k, const float* v, void* k_cache, void* v_cache,
                          const int32_t* pos_d, int T, int n_kv_heads, int head_dim,
                          int kv_fmt, void* stream);

int tkn_kv_store_fmt_view(const float* k, const float* v,
                          const tkn_slot_view_t* view, int layer_idx,
                          int T, int n_kv_heads, int head_dim, int kv_fmt, void* stream);

int tkn_mqa_attn_fmt(const float* q, const void* k_cache, const void* v_cache,
                     const int32_t* topk_idx, int top_k,
                     float* out, int pos0, int T, int n_heads, int n_kv_heads,
                     int head_dim, float scale, int kv_fmt, void* stream);

int tkn_mqa_attn_fmt_posd(const float* q, const void* k_cache, const void* v_cache,
                          float* out, const int32_t* pos_d, int T, int n_heads, int n_kv_heads,
                          int head_dim, float scale, int kv_fmt, void* stream);

int tkn_mqa_attn_sparse_fmt_posd(const float* q, const void* k_cache, const void* v_cache,
                                 const int32_t* topk_idx, int top_k,
                                 float* out, const int32_t* pos_d, int T, int n_heads,
                                 int n_kv_heads, int head_dim, float scale, int kv_fmt,
                                 void* stream);

int tkn_mqa_attn_fmt_view(const float* q, const tkn_slot_view_t* view, int layer_idx,
                          float* out, int T, int n_heads, int n_kv_heads,
                          int head_dim, float scale, int kv_fmt, void* stream);

int tkn_mqa_attn_sparse_fmt_view(const float* q, const tkn_slot_view_t* view, int layer_idx,
                                 const int32_t* topk_idx, int top_k,
                                 float* out, int T, int n_heads, int n_kv_heads,
                                 int head_dim, float scale, int kv_fmt, void* stream);

/* ---- Tree-DFlash2 verification (GDP tree snapshots + MQA tree mask + KV compaction) ---- */

int tkn_gdp_conv_silu_tree_snaps(const float* q_raw, const float* k_raw, const float* v_raw,
                                 const float* conv_state, float* conv_snaps, const float* conv_w,
                                 const int32_t* parent_d,
                                 float* q_out, float* k_out, float* v_out,
                                 int T, int c_q, int c_k, int c_v, void* stream);

int tkn_gdp_step_tree_snaps(const float* q_mixed, const float* k_mixed, const float* v_mixed,
                            const float* alpha_raw, const float* beta_raw,
                            const float* ssm_a, const float* dt_b,
                            const float* state, float* ssm_snaps, const int32_t* parent_d,
                            float* out, int T, int H, int d_k, int d_v, int r,
                            float l2_eps, float decay_min, void* stream);

int tkn_idx_scores_tree_mask(float* scores, int pos0, int T, int n_kv,
                             const uint32_t* tree_mask_d, void* stream);

int tkn_mqa_attn_tree_fmt(const float* q, const void* k_cache, const void* v_cache,
                          const int32_t* topk_idx, int top_k,
                          const uint32_t* tree_mask_d,
                          float* out, int pos0, int T, int n_heads, int n_kv_heads,
                          int head_dim, float scale, int kv_fmt, void* stream);

int tkn_mqa_compact_kv(void* k_cache, void* v_cache, void* k_idx_cache,
                       int pos0, const int32_t* path_nodes_d, int k_len,
                       int n_kv_heads, int head_dim, int idx_dim, int kv_fmt, void* stream);

int tkn_gather_f32_rows(float* buf, const int32_t* path_nodes_d, int k_len, int cols, void* stream);

int tkn_gdp_conv_silu_tree_snaps_view(const float* q_raw, const float* k_raw, const float* v_raw,
                                      const tkn_slot_view_t* view, int layer_idx,
                                      float* conv_snaps, const float* conv_w,
                                      const int32_t* parent_d,
                                      float* q_out, float* k_out, float* v_out,
                                      int T, int c_q, int c_k, int c_v, void* stream);

int tkn_gdp_step_tree_snaps_view(const float* q_mixed, const float* k_mixed, const float* v_mixed,
                                 const float* alpha_raw, const float* beta_raw,
                                 const float* ssm_a, const float* dt_b,
                                 const tkn_slot_view_t* view, int layer_idx,
                                 float* ssm_snaps, const int32_t* parent_d,
                                 float* out, int T, int H, int d_k, int d_v, int r,
                                 float l2_eps, float decay_min, void* stream);

int tkn_idx_scores_tree_mask_view(float* scores, const tkn_slot_view_t* view, int T,
                                  const uint32_t* tree_mask_d, void* stream);

int tkn_mqa_attn_tree_fmt_view(const float* q, const tkn_slot_view_t* view, int layer_idx,
                               const int32_t* topk_idx, int top_k,
                               const uint32_t* tree_mask_d,
                               float* out, int T, int n_heads, int n_kv_heads,
                               int head_dim, float scale, int kv_fmt, void* stream);

/* ---- Pixtral native vision tower (mmproj-NemoChonk-*-BF16.gguf) ---- */

int tkn_vision_load(const char* mmproj_path, void** out_ctx, char* err_buf, size_t err_cap);
void tkn_vision_destroy(void* ctx);
size_t tkn_vision_mem_bytes(const void* ctx);
void tkn_vision_geom(const void* ctx, int* align, int* longest_edge, int* max_tokens, int* proj_dim);
int tkn_vision_predict_rows(const void* ctx, int w, int h, int* out_w, int* out_h, int* out_rows);
int tkn_vision_encode(void* ctx, const uint8_t* img_bytes, size_t img_len,
                      float* out_rows_host, int max_rows, int* out_n_rows,
                      double* out_prep_ms, double* out_tower_ms,
                      char* err_buf, size_t err_cap);

/* ---- XDNA2 NPU hybrid GPU+NPU prefill (opt-in; zero build-time XRT dependency) ---- */

typedef struct tkn_npu_stats {
    uint64_t submits;
    uint64_t waits;
    uint64_t slices_run;
    double encode_us_total;
    double npu_wait_us_total;
    double host_wait_us_total;
} tkn_npu_stats_t;

int tkn_npu_create(const char* npu_dir, void** out_ctx, char* err_buf, size_t err_cap);
void tkn_npu_destroy(void* ctx);
int tkn_npu_healthy(const void* ctx);
int tkn_npu_has_shape(const void* ctx, int M, int K, int N);
void tkn_npu_get_stats(const void* ctx, tkn_npu_stats_t* out);

/* Pre-encode a quantized GPU weight W [n_out, n_in] (Q8_0/Q4_0/Q5_0/Q6_0) into ceil(n_out / 1024)
 * NPU v8bfp16ebs8 B-buffers (1024 cols/slice, zero-padded on tail). */
int tkn_npu_encode_weight_slices(
    void* ctx, int qtype, const void* W_dev,
    int n_in, int n_out, int k_offset, int k_slice,
    int32_t* out_b_ids, int max_slices, int* out_n_slices, void* stream);

int tkn_npu_alloc_a(void* ctx, int max_M, int K, int32_t* out_a_id);
int tkn_npu_alloc_c(void* ctx, int max_M, int N, int32_t* out_c_id);

/* Encode FP32 x [T, K] (padded to pad_M in {256,512,1024,2048}) on ctx's non-blocking stage_stream
 * synced via event from ready_stream, then asynchronously submit n_slices NPU GEMMs. */
int tkn_npu_submit_f32(
    void* ctx, const float* x_f32, int T, int pad_M, int K, int N_slice,
    int32_t a_id, const int32_t* b_ids, const int32_t* c_ids, int n_slices,
    void* ready_stream);

/* Submit n_slices NPU GEMMs reusing an already-encoded A buffer a_id (zero re-encode!). */
int tkn_npu_submit_reuse_a(
    void* ctx, int pad_M, int K, int N_slice,
    int32_t a_id, const int32_t* b_ids, const int32_t* c_ids, int n_slices,
    void* ready_stream);

/* Order consumer_stream to wait until all previously submitted NPU slices finish. */
int tkn_npu_wait(void* ctx, void* consumer_stream);

/* Decode n_slices C buffers (each pad_M x N_slice) into FP32 out_f32 [T, n_out].
 * accumulate=0 overwrites out_f32, accumulate=1 adds into out_f32. */
int tkn_npu_decode_slices_f32(
    void* ctx, const int32_t* c_ids, int n_slices,
    int pad_M, int T, int N_slice, int n_out,
    float* out_f32, int accumulate, void* stream);

/* Decode prev_c_ids[0..n_prev_slices) (each pad_M x 1024) -> apply relu_clamp_sqr(limit) ->
 * encode into A buffer a_id (pad_M x K) -> submit b_ids[0..n_slices) -> c_ids[0..n_slices).
 * Requires prior tkn_npu_wait on ready_stream. */
int tkn_npu_chain_relu2_submit(
    void* ctx, const int32_t* prev_c_ids, int n_prev_slices, float relu_limit,
    int T, int pad_M, int K, int N_slice,
    int32_t a_id, const int32_t* b_ids, const int32_t* c_ids, int n_slices,
    void* ready_stream);

/* Begin/end chunk-scoped async NPU execution (GPU-side hipStreamWaitValue32 + single end-of-chunk
 * corruption/health check after hipStreamSynchronize, eliminating per-op stream drains). */
int tkn_npu_begin_chunk_check(void* ctx);
int tkn_npu_end_chunk_check(void* ctx);

/* Check F32 array [0..n) for nonfinite values (NaN/Inf).
 * On first nonfinite element, atomically sets out_tag_elem[0] = tag (if 0) and out_tag_elem[1] = i. */
int tkn_check_finite_f32(const float* x, int n, int32_t* out_tag_elem, int tag, void* stream);

/* Speculative GPU-side MoE expert residency guard (HIP-graph capturable).
 * Checks route_ids[0..n_ids) against resident_a (and optional resident_b); on miss, records
 * (layer_id, eid) in miss_pairs and rewrites route_ids[i] = *fallback_ptr. */
int tkn_expert_residency_guard(int32_t* route_ids, int n_ids, const uint8_t* resident_a,
                               const uint8_t* resident_b, int n_experts,
                               const int32_t* fallback_ptr, int layer_id, uint32_t* miss_count,
                               int32_t* miss_pairs, int max_misses, void* stream);

#ifdef __cplusplus
}
#endif

#endif /* TALUS_NEMOCHONK_KERNELS_H */
