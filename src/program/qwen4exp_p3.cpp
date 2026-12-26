// src/program/qwen4exp_p3.cpp - qwen4exp Piece 3: launch-only wrappers for the Rust decode window recorder.
//
// The Rust side (rust/crates/talus-model/src/qwen4exp/decode.rs) owns the ORDER of a decode window: which layer,
// which group of rows, which variant of each step, and every buffer offset. Each function here enqueues exactly the
// kernel(s) Verifier::record_window enqueues at the same point - no control flow beyond picking the one kernel the
// Rust caller named - so a window recorded from Rust is the same graph as the C++ one, node for node.
#include "talus_qwen4exp_kernels.h"

#include "strata/core/layer.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/session.hpp"
#include "strata/core/verify.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

namespace {
using namespace strata::core;
using namespace strata::kernels;

thread_local std::string g_err;

#define P3_TRY(...)                                                     \
    try {                                                               \
        __VA_ARGS__;                                                    \
        return 0;                                                       \
    } catch (const std::exception& e) {                                 \
        g_err = e.what();                                               \
        return -1;                                                      \
    }

const ModelGeometry& G(const void* g) { return *(const ModelGeometry*) g; }
SessionState& SS(void* ss) { return *(SessionState*) ss; }
const QsaState& QST(void* ss, int64_t qi) { return SS(ss).qsa_states[qi]; }

tk_qwen4exp_p3_recorder_fn g_rust_fn = nullptr;
void* g_rust_user = nullptr;

bool gfx12_device() {
#if defined(STRATA_USE_HIP)
    int dev = 0;
    cudaDeviceProp p;
    return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
           gfx_arch_is_gfx12(p.gcnArchName);
#else
    return false;
#endif
}

// Rank 7: the Strix Halo (gfx1151) joins gfx12 on the window launch-fusion defaults (STRATA_FUSE_HITS,
// STRATA_ONE_TOKEN_COMMIT, STRATA_HEAD_MIX_MULTI); the Rust recorder asks for it as runtime-flag bit 13.
bool gfx1151_device() {
#if defined(STRATA_USE_HIP)
    int dev = 0;
    cudaDeviceProp p;
    return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
           gfx_arch_is_gfx1151(p.gcnArchName);
#else
    return false;
#endif
}
}  // namespace

extern "C" {

void tk_qwen4exp_p3_set_window_recorder(tk_qwen4exp_p3_recorder_fn fn, void* user) {
    g_rust_fn = fn;
    g_rust_user = user;
}

int tk_qwen4exp_p3_last_error(char* buf, size_t cap) {
    if (buf == nullptr || cap == 0) return (int) g_err.size();
    std::snprintf(buf, cap, "%s", g_err.c_str());
    return (int) g_err.size();
}

uint64_t tk_qwen4exp_p3_runtime_flags(void) {
    uint64_t f = 0;
    if (native_router_enabled()) f |= 1ull << 0;
    if (native_moe_combine_enabled()) f |= 1ull << 1;
    if (shared_expert_native_bf16_enabled()) f |= 1ull << 2;
    if (native_qsa_enabled()) f |= 1ull << 3;
    if (native_rope_enabled()) f |= 1ull << 4;
    if (ple_native_bf16_enabled()) f |= 1ull << 5;
    if (ple_native_postops_enabled()) f |= 1ull << 6;
    if (gr_native_mmvf_enabled()) f |= 1ull << 7;
    if (argmax_rows_wanted()) f |= 1ull << 8;
    if (pdl_supported()) f |= 1ull << 10;
    if (gfx12_device()) f |= 1ull << 11;
#if defined(STRATA_USE_HIP)
    f |= 1ull << 12;
    if (gfx1151_device()) f |= 1ull << 13;
#endif
#if defined(STRATA_HIP_GFX906)
    f |= 1ull << 14;
#endif
    return f;
}

int tk_qwen4exp_p3_window_view(void*, tk_qwen4exp_p3_window_view_t* out) {
    if (out) std::memset(out, 0, sizeof *out);
    g_err = "p3_window_view removed (Rust StandaloneRuntime builds TkP3WindowView directly)";
    return -1;
}

int tk_qwen4exp_p3_set_groups(void*, int, int) { return 0; }

int tk_qwen4exp_p3_qsa_view(void*, int64_t, tk_qwen4exp_p3_qsa_view_t* o) {
    if (o) std::memset(o, 0, sizeof *o);
    g_err = "p3_qsa_view removed (Rust StandaloneRuntime builds TkP3QsaView directly)";
    return -1;
}

int tk_qwen4exp_p3_layer_weights(const void*, int32_t, int32_t, tk_qwen4exp_p3_layer_weights_t* o) {
    if (o) std::memset(o, 0, sizeof *o);
    g_err = "p3_layer_weights removed (Rust StandaloneRuntime builds layer weights directly)";
    return -1;
}

int tk_qwen4exp_p3_head_weights(const void*, tk_qwen4exp_p3_head_weights_t* o) {
    if (o) std::memset(o, 0, sizeof *o);
    g_err = "p3_head_weights removed (Rust StandaloneRuntime builds head weights directly)";
    return -1;
}

int tk_qwen4exp_p3_pdl_scope(int on) {
    const bool prev = pdl_scope();
    pdl_scope() = on != 0;
    return prev ? 1 : 0;
}

int tk_qwen4exp_p3_cvec_covers(int64_t layer) { return cvec().covers(layer) ? 1 : 0; }
int tk_qwen4exp_p3_norm_rope_usable(int head_dim, int n_rot) { return native_norm_rope_usable(head_dim, n_rot) ? 1 : 0; }
int tk_qwen4exp_p3_mmvq_il_supported(int type, int ncols, int n_out) {
    return native_mmvq_il_supported(type, ncols, n_out) ? 1 : 0;
}
int tk_qwen4exp_p3_combine_hits_supported(const float* parts, const float* shared, const float* out, int64_t n_embd,
                                          int64_t k, int n) {
    return native_moe_combine_hits_supported(parts, shared, out, n_embd, k, n) ? 1 : 0;
}
int tk_qwen4exp_p3_expert_blob_bytes(int64_t layer, int64_t* out) {
    *out = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(layer);
    return 0;
}

int tk_qwen4exp_p3_event_fork(void* ev, void* from, void* to) {
    if ((from != nullptr && cudaEventRecord((cudaEvent_t) ev, (cudaStream_t) from) != cudaSuccess) ||
        (to != nullptr && cudaStreamWaitEvent((cudaStream_t) to, (cudaEvent_t) ev, 0) != cudaSuccess)) {
        g_err = "event fork/join failed";
        return -1;
    }
    return 0;
}
int tk_qwen4exp_p3_is_qsa_layer(const void* g, int64_t layer) { return is_qsa_layer(G(g), layer) ? 1 : 0; }

int tk_qwen4exp_p3_copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* s) {
    P3_TRY(copy_i32_from_mapped(dst, src, n, s))
}
int tk_qwen4exp_p3_copy_from_mapped(float* dst, const float* src, int64_t n, void* s) {
    P3_TRY(copy_from_mapped(dst, src, n, s))
}

int tk_qwen4exp_p3_embed_rows(const void*, const int32_t*, int, float*, void*) {
    g_err = "p3_embed_rows removed (use stateless tk_q36_embed_rows)";
    return -1;
}

int tk_qwen4exp_p3_broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int t, void* s) {
    P3_TRY(broadcast_streams(x, R, n_embd, hc, t, s))
}
int tk_qwen4exp_p3_wait_flag_ge(const uint32_t* flag, uint32_t v, void* s) { P3_TRY(wait_flag_ge(flag, v, s)) }
int tk_qwen4exp_p3_wait_flag_ge_or(const uint32_t* flag, uint32_t v, const uint32_t* skip, void* s) {
    P3_TRY(wait_flag_ge_or(flag, v, skip, s))
}
int tk_qwen4exp_p3_bf16_gemv(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* s) {
    P3_TRY(bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, s))
}
int tk_qwen4exp_p3_bf16_gemv_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in,
                                   int64_t n_out, int n, void* s) {
    P3_TRY(bf16_gemv_fp32_mmvf_multi(x, ldx, w, y, ldy, n_in, n_out, n, s))
}
int tk_qwen4exp_p3_bf16_gemv_multi_aux(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                       int64_t n_in, int64_t n_out, int n, const uint16_t* w_aux, float* y_aux,
                                       int64_t ldy_aux, void* s) {
    try {
        return bf16_gemv_fp32_mmvf_multi_aux(x, ldx, w, y, ldy, n_in, n_out, n, w_aux, y_aux, ldy_aux, s) ? 1 : 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}
int tk_qwen4exp_p3_quantize_q8_1(const float* x, void* xq, int n_in, int ncols, void* s) {
    P3_TRY(native_quantize_q8_1(x, xq, n_in, ncols, s))
}
int tk_qwen4exp_p3_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* s) {
    P3_TRY(native_mmvq(type, w, xq, y, n_in, n_out, ncols, s))
}
int tk_qwen4exp_p3_mmvq_il(int type, const void* w, const void* xq, const void* xil, float* y, int n_in, int n_out,
                           int ncols, void* s) {
    P3_TRY(native_mmvq_il(type, w, xq, xil, y, n_in, n_out, ncols, s))
}
int tk_qwen4exp_p3_q8_1_interleave(const void* xq, void* xil, int n_in, int ncols, void* s) {
    P3_TRY(native_q8_1_interleave(xq, xil, n_in, ncols, s))
}
int tk_qwen4exp_p3_gr_write(const float* R, const float* bo, const float* inj, int64_t n_embd, int64_t hc, int64_t hc_lr,
                            float* R_out, int n, int multi, void* s) {
    const GrShapes gs{n_embd, hc, hc_lr};
    P3_TRY(if (multi) gr_write_multi(R, bo, inj, gs, R_out, n, s); else gr_write(R, bo, inj, gs, R_out, s))
}
int tk_qwen4exp_p3_gr_post_multi(const float* R, const float* bo, const float* inj, float* out, int n_embd, int hc, int n,
                                 long long r_stride, long long b_stride, long long i_stride, void* s) {
    P3_TRY(native_gr_post_multi(R, bo, inj, out, n_embd, hc, n, r_stride, b_stride, i_stride, s))
}
int tk_qwen4exp_p3_fused_gr_read_multi(const tk_qwen4exp_p3_gr_args_t* a, int n, float* xn, void* s) {
    if (n < 1 || n > 16) { g_err = "fused_gr_read_multi: bad row count"; return -1; }
    FusedGrArgs fa[16];
    for (int i = 0; i < n; ++i) {
        const tk_qwen4exp_p3_gr_args_t& r = a[i];
        FusedGrArgs& f = fa[i];
        f.R = r.R; f.R_out = r.R_out; f.apply = r.apply != 0; f.bo_prev = r.bo_prev; f.inj_prev = r.inj_prev;
        f.w_norm = r.w_norm; f.w_down = r.w_down; f.w_up = r.w_up; f.w_inject = r.w_inject; f.eps = r.eps;
        f.lo = r.lo; f.rs = r.rs; f.inject_out = r.inject_out; f.mixed = r.mixed;
        f.q8_down = r.q8_down; f.q8_up = r.q8_up; f.q8_inject = r.q8_inject; f.q8_mixed = r.q8_mixed; f.q8_cnt = r.q8_cnt;
    }
    try {
        return fused_gr_read_multi(fa, n, xn, s) ? 1 : 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

int tk_qwen4exp_p3_ple_postops_batch_snap(void* ss, float* xn, float* R, const float* z, float* qn, float* gated,
                                          float* pgate, int n, float* snap, void* s) {
    SessionState& S = SS(ss);
    P3_TRY(native_ple_postops_batch_snap(xn, R, z, S.ple.hist, S.ple.w, qn, gated, pgate, n, snap, s))
}
int tk_qwen4exp_p3_ple_block(void* ss, const float* emb, float* R, float* hist, float* normalized, const float* pre_key,
                             const float* pre_value, int use_pre, void* s) {
    SessionState& S = SS(ss);
    PleWeights pw = S.ple.w;
    if (use_pre) { pw.pre_key = pre_key; pw.pre_value = pre_value; }
    PleOut po;
    po.normalized = normalized;
    po.result = R;
    P3_TRY(ple_block(emb, R, hist, pw, po, S.ple.scratch, s))
}
int tk_qwen4exp_p3_ple_block_projected(void* ss, const float* key, const float* value, float* R, float* hist,
                                       float* normalized, void* s) {
    SessionState& S = SS(ss);
    PleOut po;
    po.normalized = normalized;
    po.result = R;
    P3_TRY(ple_block_projected(key, value, R, hist, S.ple.w, po, S.ple.scratch, s))
}
int tk_qwen4exp_p3_ple_history_advance(float* hist, const float* normalized, void* s) {
    P3_TRY(ple_history_advance(hist, normalized, s))
}

int tk_qwen4exp_p3_gdn_ab_multi(const float* x, const uint16_t* wa, const uint16_t* wb, const float* dt, const float* sa,
                                float* gate, float* beta, int n_embd, int h_v, int n, void* s) {
    P3_TRY(gdn_ab_multi(x, wa, wb, dt, sa, gate, beta, n_embd, h_v, n, s))
}
int tk_qwen4exp_p3_gdn_conv_ab_multi(const float* hist, const float* qkv, const float* conv_w, float* h, int ch,
                                     int qk_heads, float eps, int n, int tb, int commit, const float* x,
                                     const uint16_t* wa, const uint16_t* wb, const float* dt, const float* sa,
                                     float* gate, float* beta, int n_embd, int h_v, void* s) {
    P3_TRY(gdn_conv_ab_multi(hist, qkv, conv_w, h, ch, qk_heads, eps, n, tb, commit != 0, x, wa, wb, dt, sa, gate, beta,
                             n_embd, h_v, s))
}
int tk_qwen4exp_p3_gdn_conv_l2_multi(const float* hist, const float* qkv, const float* conv_w, float* h, int ch,
                                     int qk_heads, float eps, int n, int tb, int commit, void* s) {
    P3_TRY(gdn_conv_l2_multi(hist, qkv, conv_w, h, ch, qk_heads, eps, n, s, tb, commit != 0))
}
int tk_qwen4exp_p3_gdn_step_norm_multi(float* state, const float* h, int ch, const float* gate, const float* beta,
                                       const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n,
                                       const int32_t* n_keep, int tb, void* xq_out, void* s) {
    P3_TRY(gdn_step_norm_multi(state, h, ch, gate, beta, z, gamma, eps, y, h_k, h_v, n, n_keep, s, tb, xq_out))
}
int tk_qwen4exp_p3_slot_info(void* ss, int64_t gi, int64_t gdn_floats, float** out_ple_hist, float** out_gdn_state) {
    if (ss == nullptr) return -1;
    const SessionState& S = SS(ss);
    if (out_ple_hist != nullptr) *out_ple_hist = S.ple.hist;
    if (out_gdn_state != nullptr) {
        *out_gdn_state = (S.gdn_state != nullptr && gi >= S.gdn_ord0)
                             ? (S.gdn_state + (size_t) (gi - S.gdn_ord0) * (size_t) gdn_floats)
                             : nullptr;
    }
    return 0;
}
int tk_qwen4exp_p3_gdn_conv_l2_batch_slots(const float* const* hists, const uint8_t* local_t, int n_tok,
                                           const float* qkv, const float* conv_w, float* h, int ch, int qk_heads,
                                           float eps, void* s) {
    if (n_tok < 1 || n_tok > GdnConvBatchSlots::kMax || hists == nullptr || local_t == nullptr) {
        g_err = "gdn_conv_l2_batch_slots: invalid arguments";
        return -1;
    }
    GdnConvBatchSlots slots;
    for (int i = 0; i < n_tok; ++i) {
        slots.hist[i] = hists[i];
        slots.local_t[i] = local_t[i];
    }
    P3_TRY(gdn_conv_l2_batch_slots(slots, qkv, conv_w, h, ch, qk_heads, eps, n_tok, s, false))
}
int tk_qwen4exp_p3_gdn_conv_l2_batch_slots_commit(const float* const* hists, const uint8_t* local_t, int n_tok,
                                                  const float* qkv, const float* conv_w, float* h, int ch,
                                                  int qk_heads, float eps, void* s) {
    if (n_tok < 1 || n_tok > GdnConvBatchSlots::kMax || hists == nullptr || local_t == nullptr) {
        g_err = "gdn_conv_l2_batch_slots_commit: invalid arguments";
        return -1;
    }
    GdnConvBatchSlots slots;
    for (int i = 0; i < n_tok; ++i) {
        slots.hist[i] = hists[i];
        slots.local_t[i] = local_t[i];
    }
    P3_TRY(gdn_conv_l2_batch_slots(slots, qkv, conv_w, h, ch, qk_heads, eps, n_tok, s, true))
}
int tk_qwen4exp_p3_gdn_step_norm_batch_slots(float* const* states, const uint8_t* first, const uint8_t* len, int n_grp,
                                             const float* h, int ch, const float* gate, const float* beta,
                                             const float* z, const float* gamma, float eps, float* y, int h_k,
                                             int h_v, void* xq_out, void* s) {
    if (n_grp < 1 || n_grp > GdnStepBatchSlots::kMax || states == nullptr || first == nullptr || len == nullptr) {
        g_err = "gdn_step_norm_batch_slots: invalid arguments";
        return -1;
    }
    GdnStepBatchSlots slots;
    for (int i = 0; i < n_grp; ++i) {
        slots.state[i] = states[i];
        slots.first[i] = first[i];
        slots.len[i] = len[i];
    }
    P3_TRY(gdn_step_norm_batch_slots(slots, n_grp, h, ch, gate, beta, z, gamma, eps, y, h_k, h_v, s, xq_out, false))
}
int tk_qwen4exp_p3_gdn_step_norm_batch_slots_commit(float* const* states, const uint8_t* first, const uint8_t* len,
                                                    int n_grp, const float* h, int ch, const float* gate,
                                                    const float* beta, const float* z, const float* gamma, float eps,
                                                    float* y, int h_k, int h_v, void* xq_out, void* s) {
    if (n_grp < 1 || n_grp > GdnStepBatchSlots::kMax || states == nullptr || first == nullptr || len == nullptr) {
        g_err = "gdn_step_norm_batch_slots_commit: invalid arguments";
        return -1;
    }
    GdnStepBatchSlots slots;
    for (int i = 0; i < n_grp; ++i) {
        slots.state[i] = states[i];
        slots.first[i] = first[i];
        slots.len[i] = len[i];
    }
    P3_TRY(gdn_step_norm_batch_slots(slots, n_grp, h, ch, gate, beta, z, gamma, eps, y, h_k, h_v, s, xq_out, true))
}
int tk_qwen4exp_p3_kv_append_batch_slots(const void* g, void* const* slot_ss, int n_tok, int64_t qi,
                                         const int32_t* step, int step_stride, const float* kcur, const float* vcur,
                                         int cur_stride, void* s) {
    if (n_tok < 1 || n_tok > KvQ8BatchSlots::kMax || slot_ss == nullptr) return 0;
    bool all_vram_q8 = true, all_vram_k8v4 = true;
    KvQ8BatchSlots kslots;
    KvQ4BatchSlots vslots;
    for (int i = 0; i < n_tok; ++i) {
        if (slot_ss[i] == nullptr) return 0;
        const QsaState& sx = QST(slot_ss[i], qi);
        if (!sx.kv_int8 || sx.kv_hybrid || sx.kv_q4 || sx.host.present()) {
            all_vram_q8 = false;
        } else {
            kslots.k_q[i] = sx.k_q;
            kslots.v_q[i] = sx.v_q;
            kslots.k_scale[i] = sx.k_scale;
            kslots.v_scale[i] = sx.v_scale;
            kslots.page_table[i] = sx.page_table;
        }
        if (!sx.kv_hybrid || sx.kv_q4 || sx.kv_int8 || sx.host.present()) {
            all_vram_k8v4 = false;
        } else {
            kslots.k_q[i] = sx.k_q;
            kslots.k_scale[i] = sx.k_scale;
            kslots.page_table[i] = sx.page_table;
            vslots.v_q4[i] = sx.v_q4;
            vslots.page_table[i] = sx.page_table;
        }
    }
    if (!all_vram_q8 && !all_vram_k8v4) return 0;
    try {
        const QsaShapes sh = qsa_shapes(G(g));
        if (all_vram_q8) {
            kv_append_q8_batch_slots(kslots, step, step_stride, kcur, vcur, cur_stride, n_tok, sh, s);
        } else {
            kv_append_q8_k_batch_slots(kslots, step, step_stride, kcur, cur_stride, n_tok, sh, s);
            kv_append_q4_v_batch_slots(vslots, step, step_stride, vcur, cur_stride, n_tok, sh, s);
        }
        return 1;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}
int tk_qwen4exp_p3_indexer_append_mrope(const void* g, void* ss, int64_t qi, const float* raw, const int32_t* step,
                                        const float* gamma, float eps, int32_t mrope_base, void* s) {
    const QsaState& st = QST(ss, qi);
    const QsaShapes sh = qsa_shapes(G(g));
    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
    P3_TRY(native_qsa_indexer_append(raw, step, 0, gamma, eps, ib, sh, st.max_cells, rope_scaling(), s, mrope_base))
}

int tk_qwen4exp_p3_rms_norm(float* x, const float* w, int rows, int cols, float eps, int native, void* s) {
    P3_TRY(if (native) native_qsa_rms_norm_weighted(x, w, x, cols, rows, eps, s);
           else rms_norm_weighted(x, w, rows, cols, eps, s))
}
int tk_qwen4exp_p3_rope(float* x, int rows, int cols, int n_rot, const int32_t* pos, const float* cos_tab,
                        const float* sin_tab, int native, void* s) {
    P3_TRY(if (native) native_rope_apply(x, x, rows, cols, n_rot, rope_scaling(), pos, s);
           else rope_neox_apply(x, x, rows, cols, n_rot, cos_tab, sin_tab, pos, s))
}
int tk_qwen4exp_p3_rms_norm_rope(const float* x, int in_stride, const float* gamma, float* out, int rows, int head_dim,
                                 int n_rot, float eps, const int32_t* pos, void* s) {
    P3_TRY(native_qsa_rms_norm_rope(x, in_stride, gamma, out, rows, head_dim, n_rot, eps, rope_scaling(), pos, s))
}
int tk_qwen4exp_p3_copy_rows_strided(float* dst, const float* src, int64_t rows, int64_t w, int64_t src_w, void* s) {
    P3_TRY(copy_rows_strided(dst, src, rows, w, src_w, s))
}
int tk_qwen4exp_p3_copy_2d(float* dst, const float* src, int64_t head_dim, int64_t n_head, void* s) {
    if (cudaMemcpy2DAsync(dst, (size_t) head_dim * 4, src, (size_t) head_dim * 2 * 4, (size_t) head_dim * 4,
                          (size_t) n_head, cudaMemcpyDeviceToDevice, (cudaStream_t) s) != cudaSuccess) {
        g_err = "verify: the q/gate split failed";
        return -1;
    }
    return 0;
}
int tk_qwen4exp_p3_fwht256(float* x, int64_t rows, void* s) { P3_TRY(fwht256_inplace_cuda(x, rows, s)) }

int tk_qwen4exp_p3_kv_append(const void* g, void* ss, int64_t qi, const int32_t* step, int step_stride,
                             const float* kcur, const float* vcur, int cur_stride, int n, int batched, void* s) {
    const QsaState& st = QST(ss, qi);
    const QsaShapes sh = qsa_shapes(G(g));
    try {
        if (batched) {   // #783 PR-d: the window's cells in one launch per pool (verify.cpp)
            if (st.kv_hybrid) {
                const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                const bool mirror = st.host.present();
                kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step, step_stride, kcur, kcur,
                                   cur_stride, n, sh, s, mirror ? &hk : nullptr);
                kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step, step_stride, n, vcur, vcur, sh, s,
                                   mirror ? &hv : nullptr);
            } else if (st.kv_q4) {
                kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step, step_stride, n, kcur, vcur, sh, s, &st.host);
            } else if (st.kv_int8) {
                kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step, step_stride, kcur, vcur,
                                   cur_stride, n, sh, s, &st.host);
            } else {
                for (int t = 0; t < n; ++t)
                    kv_append_step(st.k_pool, st.v_pool, st.page_table, step + (size_t) t * step_stride,
                                   kcur + (size_t) t * cur_stride, vcur + (size_t) t * cur_stride, sh, s, &st.host);
            }
            return 0;
        }
        for (int t = 0; t < n; ++t) {
            const int32_t* step_t = step + (size_t) t * step_stride;
            const float* kc = kcur + (size_t) t * cur_stride;
            const float* vc = vcur + (size_t) t * cur_stride;
            if (st.kv_hybrid) {
                const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                const bool mirror = st.host.present();
                kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t, kc, kc, sh, s,
                                  mirror ? &hk : nullptr);
                kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vc, vc, sh, s, mirror ? &hv : nullptr);
            } else if (st.kv_q4) {
                kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kc, vc, sh, s, &st.host);
            } else if (st.kv_int8) {
                kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t, kc, vc, sh, s, &st.host);
            } else {
                kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kc, vc, sh, s, &st.host);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

int tk_qwen4exp_p3_indexer_append(const void* g, void* ss, int64_t qi, const float* raw, int64_t raw_stride,
                                  const int32_t* step, int step_stride, int n, int batched, const float* gamma, float eps,
                                  void* s) {
    const QsaState& st = QST(ss, qi);
    const QsaShapes sh = qsa_shapes(G(g));
    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
    P3_TRY(if (batched) native_qsa_indexer_append_steps(raw, step, step_stride, n, 0, gamma, eps, ib, sh, st.max_cells,
                                                         rope_scaling(), s);
           else for (int t = 0; t < n; ++t)
               native_qsa_indexer_append(raw + (size_t) t * raw_stride, step + (size_t) t * step_stride, 0, gamma, eps, ib,
                                         sh, st.max_cells, rope_scaling(), s))
}
int tk_qwen4exp_p3_qsa_block_scores(const void* g, void* ss, int64_t qi, const float* qidx, const int32_t* steps,
                                    int64_t n, int64_t max_blocks, float* scores, void* s) {
    const QsaState& st = QST(ss, qi);
    P3_TRY(qsa_block_scores(st.idx_pooled, st.idx_dead, qidx, steps, n, max_blocks, qsa_shapes(G(g)), scores, s))
}
int tk_qwen4exp_p3_qsa_block_topk(const void* g, const float* scores, const int32_t* steps, int64_t n, int64_t max_blocks,
                                  int64_t cap, int32_t* sel, void* s) {
    P3_TRY(qsa_block_topk(scores, steps, n, max_blocks, cap, qsa_shapes(G(g)), sel, s))
}
static inline QsaAttnPools inline_qsa_attn_pools(const QsaState& st) {
    QsaAttnPools pools{};
    pools.page_table = st.page_table;
    if (st.kv_hybrid) { pools.k_q = st.k_q; pools.k_scale = st.k_scale; pools.v_q4 = st.v_q4; }
    else if (st.kv_q4) { pools.k_q4 = st.k_q4; pools.v_q4 = st.v_q4; }
    else if (st.kv_int8) { pools.k_q = st.k_q; pools.v_q = st.v_q; pools.k_scale = st.k_scale; pools.v_scale = st.v_scale; }
    else { pools.k_pool = st.k_pool; pools.v_pool = st.v_pool; }
    return pools;
}
int tk_qwen4exp_p3_qsa_kv_resolve(const void*, void*, int64_t, const int32_t*, const int32_t*, int64_t, int64_t, void*) {
    g_err = "qwen4exp_r2 removed (use StandaloneRuntime)";
    return -1;
}
int tk_qwen4exp_p3_qsa_attn(const void* g, void* ss, int64_t qi, const float* q, const int32_t* sel, const int32_t* steps,
                            int64_t cap, float* scratch, float* attn, int64_t n, void* s) {
    const QsaAttnPools pools = inline_qsa_attn_pools(QST(ss, qi));
    P3_TRY(qsa_decode_attn_batch(q, pools, sel, steps, cap, qsa_shapes(G(g)), scratch, attn, n, s))
}
int tk_qwen4exp_p3_qsa_attn_shared(const void* g, void* ss, int64_t qi, const float* q, const int32_t* sel,
                                   const int32_t* steps, int64_t cap, float* scratch, float* attn, int64_t n, void* s) {
    const QsaAttnPools pools = inline_qsa_attn_pools(QST(ss, qi));
    P3_TRY(qsa_decode_attn_shared(q, pools, sel, steps, cap, qsa_shapes(G(g)), scratch, attn, n, s))
}
int tk_qwen4exp_p3_qsa_gate(const float* attn, const float* qfull, float* out, int rows, int head_dim, int native,
                            const void* g, void* s) {
    P3_TRY(if (native) native_qsa_gate_apply(attn, qfull, out, rows, head_dim, s);
           else qsa_gate_apply_f32(attn, qfull, qsa_shapes(G(g)), out, s))
}

int tk_qwen4exp_p3_router_top10_multi(const float* logits, int32_t* ids, float* w, int n, void* s) {
    P3_TRY(native_router_top10_multi(logits, ids, w, n, s))
}
int tk_qwen4exp_p3_router_topk_multi(const float* logits, int32_t* ids, float* w, int n_expert, int k, int n, void* s) {
    P3_TRY(native_router_topk(logits, ids, w, n_expert, k, n, s))
}
int tk_qwen4exp_p3_moe_route_row(const void*, const void*, void*, int64_t, int64_t, const float*,
                                 float*, int32_t*, float*, void*) {
    g_err = "qwen4exp_r2 removed (use StandaloneRuntime)";
    return -1;
}
int tk_qwen4exp_p3_resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res, int n_expert,
                                 const uint8_t* base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                                 long long capx, uint32_t* skip, uint32_t ring, uint32_t* plan_err, void* s) {
    P3_TRY(resident_plan(ids, n_entries, k, res, n_expert, base, slot_off, blob, plan, capx, skip, ring, s, plan_err))
}
int tk_qwen4exp_p3_router_topk_plan_256k8(const float* logits, int32_t* ids, float* w, int n_tok, const int32_t* res,
                                          const uint8_t* base, const unsigned long long* slot_off, long long blob,
                                          int32_t* plan, long long capx, uint32_t* skip, uint32_t ring,
                                          uint32_t* plan_err, void* s) {
    P3_TRY(router_topk_plan_256k8(logits, ids, w, n_tok, res, base, slot_off, blob, plan, capx, skip, ring, s, plan_err))
}
int tk_qwen4exp_p3_doorbell_publish(int variant, const float* x, const int32_t* ids, const float* w, const int32_t* res,
                                    int n_expert, int64_t n, int64_t k, float* x_out, int32_t* ids_out, float* w_out,
                                    uint32_t* seq, uint32_t value, void* s) {
    try {
        if (variant == 2) {
#if defined(STRATA_USE_HIP)
            doorbell_publish_value(x, ids, w, n, k, x_out, ids_out, w_out, seq, value, s);
#else
            g_err = "doorbell_publish_value is HIP only";
            return -1;
#endif
        } else if (variant == 1) {
            doorbell_publish_res(x, ids, res, n_expert, n, k, x_out, ids_out, seq, s);
        } else {
            doorbell_publish(x, ids, w, n, k, x_out, ids_out, w_out, seq, s);
        }
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}
int tk_qwen4exp_p3_f32_to_bf16(const float* x, uint16_t* y, int64_t n, void* s) { P3_TRY(f32_to_bf16_bulk(x, y, n, s)) }
int tk_qwen4exp_p3_shared_expert_multi(int n, const float* x, const uint16_t* x_bf16, int32_t gt, const void* gd,
                                       int32_t ut, const void* ud, int32_t dt_, const void* dd, void* q8_1,
                                       const uint16_t* gate_inp, float* gate, float* up, float* g_out, float* out,
                                       int64_t n_embd, int64_t n_ff, const void* xq_ready, int lfuse, void* s) {
    NativeSharedWeights nsw;
    nsw.gate_type = gt; nsw.gate_data = gd;
    nsw.up_type = ut; nsw.up_data = ud;
    nsw.down_type = dt_; nsw.down_data = dd;
    nsw.q8_1 = q8_1;
    P3_TRY(shared_expert_multi(n, x, x_bf16, nsw, gate_inp, gate, up, g_out, out, n_embd, n_ff, s, xq_ready, lfuse))
}
int tk_qwen4exp_p3_quantize_q8_1_rows(const float* x, int64_t rows, int64_t cols, void* y, void* s) {
    P3_TRY(quantize_q8_1_rows(x, rows, cols, y, s))
}
int tk_qwen4exp_p3_quantize_q8_0_scaled(const float* x, uint8_t* blocks, float* scales, int64_t n, void* s) {
    P3_TRY(quantize_q8_0_scaled(x, blocks, scales, n, s))
}
int tk_qwen4exp_p3_expert_grouped(int64_t layer, int native, const unsigned long long* gp, const int32_t* gs,
                                  const int32_t* gn, const int32_t* dst, const int32_t* tok, int64_t cap,
                                  const void* x_nat, const uint8_t* x_s2, const float* xs_s2, void* scratch, float* out,
                                  int64_t gy, void* s) {
    try {
        if (native) {
            const auto& f = strata::kernels::cpu::expert_layout().fmt[(size_t) layer];
            const NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
            native_expert_grouped(L, gp, gs, gn, dst, tok, cap, cap, x_nat, scratch, out, s, gy);
        } else {
            moe_grouped_s2(gp, gs, gn, dst, tok, cap, cap, x_s2, xs_s2, scratch, out, s);
        }
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}
int tk_qwen4exp_p3_copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip,
                                               uint32_t v, void* s) {
    P3_TRY(copy_i32_from_mapped_unless(dst, src, n, skip, v, s))
}
int tk_qwen4exp_p3_wait_copy_i32_from_mapped(const uint32_t* flag, uint32_t v, int32_t* dst, const int32_t* src, int64_t n,
                                             void* s) {
    P3_TRY(wait_copy_i32_from_mapped(flag, v, dst, src, n, s))
}
int tk_qwen4exp_p3_fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap,
                               void* s) {
    P3_TRY(fetch_blobs(src, n, dst, blob_bytes, cap, s))
}
int tk_qwen4exp_p3_rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* s) {
    P3_TRY(rebase_ptrs(ptr, n, base, blob_bytes, s))
}
int tk_qwen4exp_p3_copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t v,
                                            void* s) {
    P3_TRY(copy_or_zero_from_mapped(dst, src, n, skip, v, s))
}
int tk_qwen4exp_p3_copy_rows_from_mapped(const uint32_t* flag_after, uint32_t v, float* dst, const float* src,
                                         int64_t rows, int64_t width, const int32_t* hit_rows, const int32_t* count,
                                         void* s) {
    P3_TRY(if (flag_after != nullptr) copy_rows_from_mapped_after(flag_after, v, dst, src, rows, width, hit_rows, count, s);
           else copy_rows_from_mapped(dst, src, rows, width, hit_rows, count, s))
}
int tk_qwen4exp_p3_moe_hit_add(float* parts, const float* hit_out, const int32_t* dst, const int32_t* count, int64_t cap,
                               int64_t n_embd, void* s) {
    P3_TRY(moe_hit_add(parts, hit_out, dst, count, cap, n_embd, s))
}
int tk_qwen4exp_p3_moe_combine(int variant, const float* parts, const float* hits, const int32_t* dst,
                               const int32_t* count, const float* w, const float* shared, const float* shared_gate,
                               float* out, int64_t n_embd, int64_t k, int n, void* s) {
    P3_TRY(if (variant == 2) native_moe_combine_multi_hits_gated(parts, w, shared, shared_gate, out, n_embd, k, n, s);
           else if (variant == 1)
               native_moe_combine_multi_hits_added(parts, hits, dst, count, w, shared, out, n_embd, k, n, s);
           else native_moe_combine_multi(parts, w, shared, out, n_embd, k, n, s))
}
int tk_qwen4exp_p3_moe_combine_row(const void*, void*, int64_t, int64_t, const float*, const float*,
                                   const float*, float*, void*) {
    g_err = "qwen4exp_r2 removed (use StandaloneRuntime)";
    return -1;
}
int tk_qwen4exp_p3_cvec_apply(float* R, int64_t layer, int64_t t, int64_t r_ld, const float* bo, int64_t bo_ld,
                              const float* inj, int64_t inj_ld, int write, void* s) {
    P3_TRY(cvec_apply(R, layer, t, r_ld, bo, bo_ld, inj, inj_ld, write != 0, s))
}
int tk_qwen4exp_p3_head_mix_row(const void*, const void*, void*, float*, float*, float*,
                                int, void*) {
    g_err = "qwen4exp_r2 removed (use StandaloneRuntime)";
    return -1;
}
int tk_qwen4exp_p3_argmax_rows(const float* logits, int rows, int n, void* scratch, int32_t* out, void* s) {
    P3_TRY(argmax_rows(logits, rows, n, scratch, out, s))
}
int tk_qwen4exp_p3_sample_greedy(const float* logits, int rows, int n, int32_t* out, void* s) {
    SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    P3_TRY(sample_tokens(logits, rows, n, nullptr, 0, sp, out, s))
}
int tk_qwen4exp_p3_sample_tokens(const float* logits, int n_tokens, int n_vocab, const int32_t* history,
                                 int history_len, const void* params, int32_t* out, void* s) {
    if (!params) return -1;
    P3_TRY(sample_tokens(logits, n_tokens, n_vocab, history, history_len,
                         *static_cast<const SamplerParams*>(params), out, s))
}
int tk_qwen4exp_p3_sample_tokens_spec(const float* logits, int n_tokens, int n_vocab, const int32_t* history,
                                      int history_len, const void* params, const int32_t* dtok, const int32_t* qbuf,
                                      int n_q, int32_t* out, void* s) {
    if (!params) return 0;
    try {
        return sample_tokens_spec(logits, n_tokens, n_vocab, history, history_len,
                                  *static_cast<const SamplerParams*>(params), dtok, qbuf, n_q, out, s)
                   ? 1
                   : 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}
void tk_qwen4exp_p3_mrope_table_set(const int32_t* device_table) {
    mrope_table_set(device_table);
}
int tk_qwen4exp_p3_logits_nonfinite_rows(const float* logits, int rows, int n, uint32_t* flags, void* s) {
    P3_TRY(logits_nonfinite_rows(logits, rows, n, flags, s))
}
int tk_qwen4exp_p3_gpu_noop(void* s) { P3_TRY(gpu_noop(s)) }

// ---- stateless pointer-only QSA launchers for pure-Rust StandaloneRuntime (zero ModelGeometry/SessionState) ----
typedef struct tk_qwen4exp_p3_qsa_raw {
    int64_t n_head, n_head_kv, head_dim, n_rot, idx_q_heads, idx_key_dim, idx_block, idx_top_k;
    int64_t max_cells, n_pages;
    int32_t page_size, kv_int8, kv_q4, kv_hybrid, kv_rot, pad0;
    uint16_t* k_pool;
    uint16_t* v_pool;
    int8_t* k_q;
    int8_t* v_q;
    uint16_t* k_scale;
    uint16_t* v_scale;
    uint8_t* k_q4;
    uint8_t* v_q4;
    int32_t* page_table;
    float* idx_tail;
    float* idx_dead;
    float* idx_pooled;
    int32_t* idx_block_pos;
} tk_qwen4exp_p3_qsa_raw_t;

static inline QsaShapes raw_qsa_shapes(const tk_qwen4exp_p3_qsa_raw_t* q) {
    QsaShapes sh{};
    sh.n_head = q->n_head;
    sh.n_head_kv = q->n_head_kv;
    sh.head_dim = q->head_dim;
    sh.n_rot = q->n_rot;
    sh.idx_n_head = q->idx_q_heads;
    sh.idx_dim = q->idx_key_dim;
    sh.idx_block = q->idx_block;
    sh.idx_top_k = q->idx_top_k;
    sh.page_size = q->page_size > 0 ? q->page_size : 1;
    return sh;
}

int tk_qwen4exp_p3_kv_append_raw(const tk_qwen4exp_p3_qsa_raw_t* q, const int32_t* step, int step_stride,
                                 const float* kcur, const float* vcur, int cur_stride, int n, void* s) {
    if (!q) return -1;
    const QsaShapes sh = raw_qsa_shapes(q);
    try {
        if (q->kv_q4 >= 4) {
            uint8_t* kb = (q->kv_q4 == 6) ? reinterpret_cast<uint8_t*>(q->k_q) : q->k_q4;
            uint8_t* vb = (q->kv_q4 == 4) ? q->v_q4 : reinterpret_cast<uint8_t*>(q->v_q);
            kv_append_rht_steps(kb, vb, q->k_scale, q->v_scale, q->page_table, step, step_stride, n, kcur, vcur,
                                cur_stride, sh, q->kv_q4, s);
        } else if (q->kv_hybrid) {
            kv_append_q8_steps(q->k_q, q->k_q, q->k_scale, q->k_scale, q->page_table, step, step_stride, kcur, kcur,
                               cur_stride, n, sh, s, nullptr);
            kv_append_q4_steps(q->v_q4, q->v_q4, q->page_table, step, step_stride, n, vcur, vcur, sh, s, nullptr);
        } else if (q->kv_q4) {
            kv_append_q4_steps(q->k_q4, q->v_q4, q->page_table, step, step_stride, n, kcur, vcur, sh, s, nullptr);
        } else if (q->kv_int8) {
            kv_append_q8_steps(q->k_q, q->v_q, q->k_scale, q->v_scale, q->page_table, step, step_stride, kcur, vcur,
                               cur_stride, n, sh, s, nullptr);
        } else {
            for (int t = 0; t < n; ++t)
                kv_append_step(q->k_pool, q->v_pool, q->page_table, step + (size_t) t * step_stride,
                               kcur + (size_t) t * cur_stride, vcur + (size_t) t * cur_stride, sh, s, nullptr);
        }
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

int tk_qwen4exp_p3_kv_append_batch_raw(const tk_qwen4exp_p3_qsa_raw_t* const* qs, int n_tok,
                                       const int32_t* step, int step_stride, const float* kcur,
                                       const float* vcur, int cur_stride, void* s) {
    if (n_tok < 1 || n_tok > KvQ8BatchSlots::kMax || qs == nullptr || qs[0] == nullptr) return 0;
    bool all_vram_q8 = true, all_vram_k8v4 = true;
    KvQ8BatchSlots kslots;
    KvQ4BatchSlots vslots;
    for (int i = 0; i < n_tok; ++i) {
        const auto* q = qs[i];
        if (!q) return 0;
        if (!q->kv_int8 || q->kv_hybrid || q->kv_q4) {
            all_vram_q8 = false;
        } else {
            kslots.k_q[i] = q->k_q;
            kslots.v_q[i] = q->v_q;
            kslots.k_scale[i] = q->k_scale;
            kslots.v_scale[i] = q->v_scale;
            kslots.page_table[i] = q->page_table;
        }
        if (!q->kv_hybrid || q->kv_q4 || q->kv_int8) {
            all_vram_k8v4 = false;
        } else {
            kslots.k_q[i] = q->k_q;
            kslots.k_scale[i] = q->k_scale;
            kslots.page_table[i] = q->page_table;
            vslots.v_q4[i] = q->v_q4;
            vslots.page_table[i] = q->page_table;
        }
    }
    if (!all_vram_q8 && !all_vram_k8v4) return 0;
    try {
        const QsaShapes sh = raw_qsa_shapes(qs[0]);
        if (all_vram_q8) {
            kv_append_q8_batch_slots(kslots, step, step_stride, kcur, vcur, cur_stride, n_tok, sh, s);
        } else {
            kv_append_q8_k_batch_slots(kslots, step, step_stride, kcur, cur_stride, n_tok, sh, s);
            kv_append_q4_v_batch_slots(vslots, step, step_stride, vcur, cur_stride, n_tok, sh, s);
        }
        return 1;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

int tk_qwen4exp_p3_indexer_append_raw(const tk_qwen4exp_p3_qsa_raw_t* q, const float* raw, int64_t raw_stride,
                                      const int32_t* step, int step_stride, int n, const float* gamma, float eps,
                                      void* s) {
    (void) raw_stride;
    if (!q) return -1;
    const QsaShapes sh = raw_qsa_shapes(q);
    const QsaIndexerBuffers ib{q->idx_tail, q->idx_dead, q->idx_pooled, q->idx_block_pos};
    P3_TRY(native_qsa_indexer_append_steps(raw, step, step_stride, n, 0, gamma, eps, ib, sh, q->max_cells,
                                           rope_scaling(), s))
}

int tk_qwen4exp_p3_qsa_block_scores_raw(const tk_qwen4exp_p3_qsa_raw_t* q, const float* qidx, const int32_t* steps,
                                        int64_t n, int64_t max_blocks, float* scores, void* s) {
    if (!q) return -1;
    P3_TRY(qsa_block_scores(q->idx_pooled, q->idx_dead, qidx, steps, n, max_blocks, raw_qsa_shapes(q), scores, s))
}

int tk_qwen4exp_p3_qsa_block_topk_raw(const tk_qwen4exp_p3_qsa_raw_t* q, const float* scores, const int32_t* steps,
                                      int64_t n, int64_t max_blocks, int64_t cap, int32_t* sel, void* s) {
    if (!q) return -1;
    P3_TRY(qsa_block_topk(scores, steps, n, max_blocks, cap, raw_qsa_shapes(q), sel, s))
}

int tk_qwen4exp_p3_qsa_attn_raw(const tk_qwen4exp_p3_qsa_raw_t* q, const float* qbuf, const int32_t* sel,
                                const int32_t* steps, int64_t cap, float* scratch, float* attn, int64_t n, void* s) {
    if (!q) return -1;
    QsaAttnPools pools{};
    pools.k_pool = q->k_pool;
    pools.v_pool = q->v_pool;
    pools.k_q = q->k_q;
    pools.v_q = q->v_q;
    pools.k_scale = q->k_scale;
    pools.v_scale = q->v_scale;
    pools.k_q4 = q->k_q4;
    pools.v_q4 = q->v_q4;
    pools.page_table = q->page_table;
    P3_TRY(qsa_decode_attn_batch(qbuf, pools, sel, steps, cap, raw_qsa_shapes(q), scratch, attn, n, s))
}

int tk_qwen4exp_p3_qsa_attn_shared_raw(const tk_qwen4exp_p3_qsa_raw_t* q, const float* qbuf, const int32_t* sel,
                                       const int32_t* steps, int64_t cap, float* scratch, float* attn, int64_t n,
                                       void* s) {
    if (!q) return -1;
    QsaAttnPools pools{};
    pools.k_pool = q->k_pool;
    pools.v_pool = q->v_pool;
    pools.k_q = q->k_q;
    pools.v_q = q->v_q;
    pools.k_scale = q->k_scale;
    pools.v_scale = q->v_scale;
    pools.k_q4 = q->k_q4;
    pools.v_q4 = q->v_q4;
    pools.page_table = q->page_table;
    P3_TRY(qsa_decode_attn_shared(qbuf, pools, sel, steps, cap, raw_qsa_shapes(q), scratch, attn, n, s))
}

int tk_qwen4exp_p3_expert_grouped_raw(int32_t gu_type, int32_t d_type, int64_t n_embd, int64_t n_ff,
                                      const unsigned long long* gp, const int32_t* gs, const int32_t* gn,
                                      const int32_t* dst, const int32_t* tok, int64_t cap,
                                      const void* x_nat, void* scratch, float* out, int64_t gy, void* s) {
    try {
        const NativeExpertLayout L = native_expert_layout(gu_type, d_type, n_embd, n_ff);
        native_expert_grouped(L, gp, gs, gn, dst, tok, cap, cap, x_nat, scratch, out, s, gy);
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

typedef struct tk_qwen4exp_p3_ple_weights_raw {
    const uint8_t* key_codes;
    const float* key_scales;
    const uint16_t* value_bf16;
    const float* norm_key;
    const float* norm_query;
    const float* norm_conv;
    const uint16_t* conv1d_f16;
    const void* key_native_data;
    int32_t key_native_type;
    void* key_native_q8_1;
    const uint16_t* key_bf16;
} tk_qwen4exp_p3_ple_weights_raw_t;

int64_t tk_qwen4exp_p3_ple_scratch_bytes_raw(void) {
    return (int64_t) ple_block_scratch_bytes();
}

int tk_qwen4exp_p3_ple_block_raw(const tk_qwen4exp_p3_ple_weights_raw_t* w, const float* emb, float* R, float* hist,
                                 float* normalized, void* scratch, void* s) {
    if (!w) return -1;
    PleWeights pw{};
    pw.key_codes = w->key_codes;
    pw.key_scales = w->key_scales;
    pw.value_bf16 = w->value_bf16;
    pw.norm_key = w->norm_key;
    pw.norm_query = w->norm_query;
    pw.norm_conv = w->norm_conv;
    pw.conv1d_f16 = w->conv1d_f16;
    pw.key_native_data = w->key_native_data;
    pw.key_native_type = w->key_native_type;
    pw.key_native_q8_1 = w->key_native_q8_1;
    pw.key_bf16 = w->key_bf16;
    PleOut po{};
    po.normalized = normalized;
    po.result = R;
    P3_TRY(ple_block(emb, R, hist, pw, po, scratch, s))
}

int tk_qwen4exp_p3_ple_postops_batch_raw(const tk_qwen4exp_p3_ple_weights_raw_t* w, float* key, float* R,
                                         const float* value, float* hist, float* qn, float* gated, float* gate,
                                         int32_t n, void* s) {
    if (!w) return -1;
    PleWeights pw{};
    pw.key_codes = w->key_codes;
    pw.key_scales = w->key_scales;
    pw.value_bf16 = w->value_bf16;
    pw.norm_key = w->norm_key;
    pw.norm_query = w->norm_query;
    pw.norm_conv = w->norm_conv;
    pw.conv1d_f16 = w->conv1d_f16;
    pw.key_native_data = w->key_native_data;
    pw.key_native_type = w->key_native_type;
    pw.key_native_q8_1 = w->key_native_q8_1;
    pw.key_bf16 = w->key_bf16;
    P3_TRY(native_ple_postops_batch(key, R, value, hist, pw, qn, gated, gate, n, s))
}

int tk_qwen4exp_p3_ple_postops_batch_snap_raw(const tk_qwen4exp_p3_ple_weights_raw_t* w, float* key, float* R,
                                              const float* value, float* hist, float* qn, float* gated, float* gate,
                                              int32_t n, float* snap, void* s) {
    if (!w) return -1;
    PleWeights pw{};
    pw.key_codes = w->key_codes;
    pw.key_scales = w->key_scales;
    pw.value_bf16 = w->value_bf16;
    pw.norm_key = w->norm_key;
    pw.norm_query = w->norm_query;
    pw.norm_conv = w->norm_conv;
    pw.conv1d_f16 = w->conv1d_f16;
    pw.key_native_data = w->key_native_data;
    pw.key_native_type = w->key_native_type;
    pw.key_native_q8_1 = w->key_native_q8_1;
    pw.key_bf16 = w->key_bf16;
    P3_TRY(native_ple_postops_batch_snap(key, R, value, hist, pw, qn, gated, gate, n, snap, s))
}

int tk_qwen4exp_p3_ple_block_projected_raw(const tk_qwen4exp_p3_ple_weights_raw_t* w, const float* key,
                                           const float* value, float* R, float* hist, float* normalized, void* scratch,
                                           void* s) {
    if (!w) return -1;
    PleWeights pw{};
    pw.key_codes = w->key_codes;
    pw.key_scales = w->key_scales;
    pw.value_bf16 = w->value_bf16;
    pw.norm_key = w->norm_key;
    pw.norm_query = w->norm_query;
    pw.norm_conv = w->norm_conv;
    pw.conv1d_f16 = w->conv1d_f16;
    pw.key_native_data = w->key_native_data;
    pw.key_native_type = w->key_native_type;
    pw.key_native_q8_1 = w->key_native_q8_1;
    pw.key_bf16 = w->key_bf16;
    PleOut po{};
    po.normalized = normalized;
    po.result = R;
    P3_TRY(ple_block_projected(key, value, R, hist, pw, po, scratch, s))
}

int tk_qwen4exp_p3_gdn_commit_layers_raw(
    float* gdn_state, int64_t gdn_floats, int64_t state_floats,
    const float* qkv_l, int64_t qkv_stride, const float* h_l, int64_t h_stride,
    const float* gate_l, const float* beta_l, int64_t gb_stride,
    int conv_channels, int h_k, int h_v, int max_t, int n_layers,
    const int32_t* n_keep, void* s) {
    try {
        const bool ok = gdn_commit_layers(
            gdn_state, gdn_floats, state_floats, qkv_l, qkv_stride, h_l, h_stride,
            gate_l, beta_l, gb_stride, conv_channels, h_k, h_v, max_t, n_layers, n_keep, s);
        return ok ? 0 : -1;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

int tk_qwen4exp_p3_gdn_commit_layers_batch_slots_raw(
    float* const* gdn_states, int64_t gdn_floats, int64_t state_floats,
    const float* const* qkv_ls, int64_t qkv_stride, const float* const* h_ls, int64_t h_stride,
    const float* const* gate_ls, const float* const* beta_ls, int64_t gb_stride,
    const int32_t* n_keeps, int n_slots, int conv_channels, int h_k, int h_v, int n_layers, void* s) {
    try {
        const bool ok = gdn_commit_layers_batch_slots(
            gdn_states, gdn_floats, state_floats, qkv_ls, qkv_stride, h_ls, h_stride,
            gate_ls, beta_ls, gb_stride, n_keeps, n_slots, conv_channels, h_k, h_v, n_layers, s);
        return ok ? 0 : -1;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

void tk_qwen4exp_p3_enable_native_defaults_raw(void) {
    gr_set_fp32_activations(true);
    gr_set_native_mmvf(true);
    ple_set_native_bf16(true);
    shared_expert_set_native_bf16(true);
    native_moe_combine_set_enabled(true);
    native_router_set_enabled(true);
    native_qsa_set_enabled(true);
    native_qsa_indexer_set_enabled(true);
    native_rope_set_enabled(true);
    ple_set_native_postops(true);
    fused_gr_check();
}

}  // extern "C"

#include "talus_qwen4exp_kernels.h"
#include "strata/kernels/iq_kernels.hpp"

namespace {
int tk_p1_mmvq_supported(int t) { return strata::kernels::native_mmvq_supported(t) ? 1 : 0; }
uint64_t tk_p1_mmvq_weight_bytes(int t, int n_in, int n_out) {
    try { return (uint64_t) strata::kernels::native_mmvq_weight_bytes(t, n_in, n_out); } catch (...) { return 0; }
}
uint64_t tk_p1_q8_1_bytes(int n_in, int ncols) { return (uint64_t) strata::kernels::native_q8_1_bytes(n_in, ncols); }
int tk_p1_noop_check_model(const char* const*, size_t, int, char*, size_t) { return 0; }
int tk_p1_noop_check_shard(const char*, char*, size_t) { return 0; }
int tk_p1_q8_packed_enabled() { return strata::kernels::native_q8_0_packed_enabled() ? 1 : 0; }
int tk_p1_q8_packed_eligible(int n_in, int n_out) { return strata::kernels::native_q8_0_packed_eligible(n_in, n_out) ? 1 : 0; }
void tk_p1_q8_pack_host(const void* src, void* dst, int n_in, int n_out) {
    strata::kernels::native_q8_0_pack_host(src, dst, n_in, n_out);
}
void tk_p1_q8_packed_register(const void* w, const void* packed, int n_in, int n_out) {
    strata::kernels::native_q8_0_packed_register(w, packed, n_in, n_out);
}
int tk_p1_noop_hc_q8_requested() { return 0; }
void tk_p1_fused_gr_quantize_q8_0(const uint16_t* bf16, uint8_t* out, int64_t nb, void* stream) {
    strata::kernels::fused_gr_quantize_q8_0(bf16, out, nb, stream);
}
int tk_p1_noop_hc_scratch_install(uint64_t, void**, char*, size_t) { return 1; }
int tk_p1_embed_type_supported(int t) { return strata::kernels::embed_type_supported(t) ? 1 : 0; }
uint64_t tk_p1_iq_row_bytes(int t, int64_t n) { return (uint64_t) strata::kernels::iq_row_bytes(t, n); }
int tk_p1_q6_packed_enabled() { return strata::kernels::native_q6_k_packed_enabled() ? 1 : 0; }
int tk_p1_q6_pack(const void* w, int n_in, int n_out, const char* what) {
    return strata::kernels::native_q6_k_pack(w, n_in, n_out, what) ? 1 : 0;
}
void tk_p1_note_packed_bytes(uint64_t bytes) {
    strata::kernels::g_packed_overhead_bytes.fetch_add(bytes, std::memory_order_relaxed);
}
void tk_p1_note_hc_q8_bytes(uint64_t bytes) {
    strata::kernels::g_hc_q8_overhead_bytes.fetch_add(bytes, std::memory_order_relaxed);
}
const tk_qwen4exp_p1_services_t g_tk_p1_services = {
    tk_p1_mmvq_supported, tk_p1_mmvq_weight_bytes, tk_p1_q8_1_bytes, tk_p1_noop_check_model, tk_p1_noop_check_shard,
    tk_p1_q8_packed_enabled, tk_p1_q8_packed_eligible, tk_p1_q8_pack_host, tk_p1_q8_packed_register,
    tk_p1_noop_hc_q8_requested, tk_p1_fused_gr_quantize_q8_0, tk_p1_noop_hc_scratch_install,
    tk_p1_embed_type_supported, tk_p1_iq_row_bytes, tk_p1_q6_packed_enabled, tk_p1_q6_pack,
    tk_p1_note_packed_bytes, tk_p1_note_hc_q8_bytes,
};
}  // namespace

extern "C" const tk_qwen4exp_p1_services_t* tk_qwen4exp_p1_services(void) { return &g_tk_p1_services; }
