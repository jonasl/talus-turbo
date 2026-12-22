//! DFlash2 block-diffusion drafter for `qwen4exp` (Qwen4-35B-A3B).
//!
//! Activated when `TALUS_Q4_DFLASH` points to a DFlash2 GGUF (e.g. `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`).
//! Taps the target model's `hc_mixed` feature (`[T, 2048]` FP32) entering `dflash.target_layers`
//! (`[20, 24, 28, 32, 36]`) during both prefill (`prefill.rs`) and verify (`decode.rs`), injects
//! committed rows into per-session 5-layer K/V rings (using FP16 WMMA GEMM for wide prefill
//! chunks and Q8_1 MMVQ for small decode steps), and drafts up to 7 tokens per session (batched
//! across up to 4 slots per weight pass in multi-user mode, and via captured HIP graphs in solo).

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use hip_sys::{
    hipError_t, hipFree, hipFreeHost, hipGetLastError, hipGraphDestroy, hipGraphExecDestroy,
    hipGraphExec_t, hipGraphInstantiate, hipGraphLaunch, hipGraph_t, hipHostMalloc, hipMalloc,
    hipMemcpy, hipMemcpyAsync, hipMemcpyDeviceToDevice, hipMemcpyDeviceToHost,
    hipMemcpyHostToDevice, hipMemcpyKind, hipMemset, hipStreamBeginCapture, hipStreamCaptureMode,
    hipStreamCreateWithFlags, hipStreamDestroy, hipStreamEndCapture, hipStreamNonBlocking,
    hipStreamSynchronize, hipStream_t, hipSuccess,
};
use talus_gguf::{GgufFile, GgufValue};

use crate::qwen35::ffi::{GgufFileExt, TensorInfoExt};
use crate::qwen35::weights::qtype_row_bytes;
use crate::qwen4exp::ffi::load_sym_from;
use crate::qwen4exp::verify_mtp::{P4Ffi, TkP4SlotDraftReq};

const K_TAPS: usize = 5;
const K_LAYERS: usize = 5;
const K_PF_TAP_CAP: usize = 2112;
const K_VER_TAP_CAP: usize = 32;
const K_MAX_BATCH: usize = 4; // 4 slots * 8 rows = 32 rows (native_mmvq max ncols = 32)
const K_SPEC_Q_STRIDE: usize = 128; // 64 ids + 64 float bits (spec_prob.hpp)

// Raw FFI bindings to `tk_q36_dflash_*` loaded dynamically from the active kernel library.
type FnRmsRows = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
type FnRmsRowsQ8 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *mut f32,
    *mut c_void,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
type FnSum5RmsQ8 = unsafe extern "C" fn(
    *mut c_void,
    *const *const f32,
    *const f32,
    *mut f32,
    *mut c_void,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
type FnDynConvQ8 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnQkNormRope = unsafe extern "C" fn(
    *mut c_void,
    *mut f32,
    *const f32,
    i32,
    i32,
    i32,
    *const i32,
    f32,
    f32,
    *mut c_void,
) -> i32;
type FnAttnScratchRows = unsafe extern "C" fn(i32, i32, i32, i32) -> usize;
type FnSwigluQ8 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *mut f32,
    *mut c_void,
    i64,
    *mut c_void,
) -> i32;
type FnBlockTokens =
    unsafe extern "C" fn(*mut c_void, *const i32, *mut i32, i32, i32, *mut c_void) -> i32;
type FnSetI32 = unsafe extern "C" fn(*mut c_void, *mut i32, i32, *mut c_void) -> i32;
type FnSelectChain = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const f32,
    *const f32,
    *const c_void,
    *const c_void,
    *const i32,
    *mut i32,
    *mut f32,
    i32,
    *mut c_void,
) -> i32;
type FnSelectChainQ = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const f32,
    *const f32,
    *const c_void,
    *const c_void,
    *const i32,
    *mut i32,
    *mut f32,
    *mut f32,
    *const f32,
    *const u32,
    *const u32,
    i32,
    *mut c_void,
) -> i32;
type FnDequantQ4kF16 =
    unsafe extern "C" fn(*mut c_void, *const c_void, *mut u16, i32, i32, *mut c_void) -> i32;
type FnDequantQ6kF16 =
    unsafe extern "C" fn(*mut c_void, *const c_void, *mut u16, i32, i32, *mut c_void) -> i32;
type FnConvAddNormQ8 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    *const f32,
    *mut f32,
    *mut c_void,
    i32,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
type FnKvStoreF16 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    *const i32,
    i32,
    *mut c_void,
) -> i32;
type FnBlockAttnF16Q8 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const c_void,
    *const c_void,
    *const i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    i32,
    *mut f32,
    *mut f32,
    *mut c_void,
    *mut c_void,
) -> i32;
type FnGemmF16 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *mut u16,
    *const u16,
    *mut f32,
    i32,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
type FnMtpHeadInfo = unsafe extern "C" fn(
    *mut c_void,
    *mut *const c_void,
    *mut c_int,
    *mut i64,
    *mut *const i32,
) -> c_int;
type FnMtpFullHeadInfo =
    unsafe extern "C" fn(*mut c_void, *mut *const c_void, *mut c_int, *mut i64) -> c_int;
type FnMtpEmbedBuf =
    unsafe extern "C" fn(*mut c_void, *const i32, c_int, *mut f32, *mut c_void) -> c_int;
type FnQuantHeadQ2 = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    i32,
    *mut c_void,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnGemvKqMulti = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *const c_void,
    *const c_void,
    *mut f32,
    i32,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnGemvQ2HeadSub = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnTop16BatchedSub = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    i32,
    i32,
    i32,
    *const i32,
    *const c_void,
    i32,
    *const c_void,
    i32,
    *mut i32,
    *mut f32,
    *mut f32,
    *mut i32,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnPackTile16 =
    unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void, i32, i32, *mut c_void) -> i32;
type FnGemvTiledMulti = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    *const *const c_void,
    *const *mut f32,
    *const i32,
    *const c_void,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnQuantTaps5Q8 =
    unsafe extern "C" fn(*mut c_void, *const *const f32, *mut c_void, i32, i32, *mut c_void) -> i32;
type FnInjectKvScatterF16 = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *const *mut f32,
    *const *const f32,
    *const *const f32,
    *const *mut c_void,
    *const *mut c_void,
    i32,
    i32,
    i32,
    *const i32,
    i32,
    f32,
    f32,
    *mut c_void,
) -> i32;
type FnDflashTap = unsafe extern "C" fn(i64, *const f32, c_int, c_int, *mut c_void);
type FnDflashVerRun = unsafe extern "C" fn(*const f32);
type FnDflashCopySession = unsafe extern "C" fn(*mut c_void, *mut c_void);
type FnDflashInstall = unsafe extern "C" fn(FnDflashTap, FnDflashVerRun, FnDflashCopySession);
type FnDflashKvWrite = unsafe extern "C" fn(*mut c_void, *const u8, usize);
type FnDflashKvBytes = unsafe extern "C" fn(i64) -> usize;
type FnDflashKvSave = unsafe extern "C" fn(i64, *mut c_void, FnDflashKvWrite) -> c_int;
type FnDflashKvRestore = unsafe extern "C" fn(*const u8, usize, i64, *mut c_void) -> c_int;
type FnDflashKvInstall = unsafe extern "C" fn(FnDflashKvBytes, FnDflashKvSave, FnDflashKvRestore);

#[derive(Clone, Copy)]
struct DfFfi {
    rms_rows: FnRmsRows,
    rms_rows_q8: FnRmsRowsQ8,
    sum5_rms_q8: FnSum5RmsQ8,
    dyn_conv_q8: FnDynConvQ8,
    conv_add_norm_q8: FnConvAddNormQ8,
    qk_norm_rope: FnQkNormRope,
    kv_store_f16: FnKvStoreF16,
    block_attn_f16_q8: FnBlockAttnF16Q8,
    attn_scratch_rows: FnAttnScratchRows,
    swiglu_q8: FnSwigluQ8,
    block_tokens: FnBlockTokens,
    set_i32: FnSetI32,
    top16_batched_sub: FnTop16BatchedSub,
    quant_head_q2: FnQuantHeadQ2,
    gemv_q2_head_sub: FnGemvQ2HeadSub,
    gemv_kq_multi: FnGemvKqMulti,
    pack_q4k_tile16: FnPackTile16,
    pack_q6k_tile16: FnPackTile16,
    gemv_tiled_multi: FnGemvTiledMulti,
    quant_taps5_q8: FnQuantTaps5Q8,
    inject_kv_scatter_f16: FnInjectKvScatterF16,
    select_chain: FnSelectChain,
    select_chain_q: FnSelectChainQ,
    dequant_q4k_f16: FnDequantQ4kF16,
    dequant_q6k_f16: FnDequantQ6kF16,
    gemm_f16: FnGemmF16,
    mtp_head_info: FnMtpHeadInfo,
    mtp_full_head_info: FnMtpFullHeadInfo,
    mtp_embed_buf: FnMtpEmbedBuf,
}

#[derive(Clone, Copy)]
pub struct DfStandaloneModel {
    pub head_w: *const c_void,
    pub head_ty: c_int,
    pub n_vocab: i64,
    pub emb_ty: i32,
    pub emb_table: *const c_void,
    pub emb_row_bytes: usize,
    pub emb_n_embd: i64,
    pub embed_rows_fn: unsafe extern "C" fn(
        *mut c_void,
        i32,
        *const c_void,
        usize,
        *const i32,
        i64,
        i64,
        *mut f32,
        *mut c_void,
    ) -> i32,
}

unsafe impl Send for DfStandaloneModel {}
unsafe impl Sync for DfStandaloneModel {}

static STANDALONE_MODEL: OnceLock<DfStandaloneModel> = OnceLock::new();

unsafe extern "C" fn standalone_mtp_head_info(
    _: *mut c_void,
    out_w: *mut *const c_void,
    out_ty: *mut c_int,
    out_n_vocab: *mut i64,
    out_dv: *mut *const i32,
) -> c_int {
    let Some(m) = STANDALONE_MODEL.get() else {
        return -1;
    };
    if m.head_w.is_null() {
        return -1;
    }
    if !out_w.is_null() {
        *out_w = m.head_w;
    }
    if !out_ty.is_null() {
        *out_ty = m.head_ty;
    }
    if !out_n_vocab.is_null() {
        *out_n_vocab = m.n_vocab;
    }
    if !out_dv.is_null() {
        *out_dv = ptr::null();
    }
    0
}

unsafe extern "C" fn standalone_mtp_full_head_info(
    _: *mut c_void,
    out_w: *mut *const c_void,
    out_ty: *mut c_int,
    out_n_vocab: *mut i64,
) -> c_int {
    let Some(m) = STANDALONE_MODEL.get() else {
        return -1;
    };
    if m.head_w.is_null() {
        return -1;
    }
    if !out_w.is_null() {
        *out_w = m.head_w;
    }
    if !out_ty.is_null() {
        *out_ty = m.head_ty;
    }
    if !out_n_vocab.is_null() {
        *out_n_vocab = m.n_vocab;
    }
    0
}

unsafe extern "C" fn standalone_mtp_embed_buf(
    _: *mut c_void,
    tok_dev: *const i32,
    n: c_int,
    out_f32: *mut f32,
    stream: *mut c_void,
) -> c_int {
    let Some(m) = STANDALONE_MODEL.get() else {
        return -1;
    };
    (m.embed_rows_fn)(
        ptr::null_mut(),
        m.emb_ty,
        m.emb_table,
        m.emb_row_bytes,
        tok_dev,
        i64::from(n),
        m.emb_n_embd,
        out_f32,
        stream,
    )
}

impl DfFfi {
    unsafe fn load(h: *mut c_void) -> Result<Self, String> {
        let mtp_head_info =
            load_sym_from(h, "tk_qwen4exp_p4_mtp_head_info").unwrap_or(standalone_mtp_head_info);
        let mtp_full_head_info = load_sym_from(h, "tk_qwen4exp_p4_mtp_full_head_info")
            .unwrap_or(standalone_mtp_full_head_info);
        let mtp_embed_buf =
            load_sym_from(h, "tk_qwen4exp_p4_mtp_embed_buf").unwrap_or(standalone_mtp_embed_buf);
        // In the hybrid kernel .so layout, `tk_q36_dflash_*` lives in `libtalus_kernels_common.so`
        // (shared by qwen4, qwen35, and mimo) so qwen4 never depends on `libtalus_kernels_qwen35.so`.
        let df_h = if load_sym_from::<FnRmsRows>(h, "tk_q36_dflash_rms_rows").is_ok() {
            h
        } else {
            let explicit_common = std::env::var_os("TALUS_KERNELS_LIB")
                .map(std::path::PathBuf::from)
                .and_then(|p| p.parent().map(|d| d.join("libtalus_kernels_common.so")));
            super::ffi::Qwen4ExpKernels::dlopen_global(
                explicit_common.as_deref(),
                "libtalus_kernels_common.so",
            )?
        };
        Ok(Self {
            rms_rows: load_sym_from(df_h, "tk_q36_dflash_rms_rows")?,
            rms_rows_q8: load_sym_from(df_h, "tk_q36_dflash_rms_rows_q8")?,
            sum5_rms_q8: load_sym_from(df_h, "tk_q36_dflash_sum5_rms_q8")?,
            dyn_conv_q8: load_sym_from(df_h, "tk_q36_dflash_dyn_conv_q8")?,
            conv_add_norm_q8: load_sym_from(df_h, "tk_q36_dflash_conv_add_norm_q8")?,
            qk_norm_rope: load_sym_from(df_h, "tk_q36_dflash_qk_norm_rope")?,
            kv_store_f16: load_sym_from(df_h, "tk_q36_dflash_kv_store_f16")?,
            block_attn_f16_q8: load_sym_from(df_h, "tk_q36_dflash_block_attn_f16_q8")?,
            attn_scratch_rows: load_sym_from(df_h, "tk_q36_dflash_attn_scratch_floats_rows")?,
            swiglu_q8: load_sym_from(df_h, "tk_q36_dflash_swiglu_q8")?,
            block_tokens: load_sym_from(df_h, "tk_q36_dflash_block_tokens")?,
            set_i32: load_sym_from(df_h, "tk_q36_dflash_set_i32")?,
            top16_batched_sub: load_sym_from(df_h, "tk_q36_dflash_top16_batched_sub")?,
            quant_head_q2: load_sym_from(df_h, "tk_q36_dflash_quant_head_q2")?,
            gemv_q2_head_sub: load_sym_from(df_h, "tk_q36_dflash_gemv_q2_head_sub")?,
            gemv_kq_multi: load_sym_from(df_h, "tk_q36_dflash_gemv_kq_multi")?,
            pack_q4k_tile16: load_sym_from(df_h, "tk_q36_dflash_pack_q4k_tile16")?,
            pack_q6k_tile16: load_sym_from(df_h, "tk_q36_dflash_pack_q6k_tile16")?,
            gemv_tiled_multi: load_sym_from(df_h, "tk_q36_dflash_gemv_tiled_multi")?,
            quant_taps5_q8: load_sym_from(df_h, "tk_q36_dflash_quant_taps5_q8")?,
            inject_kv_scatter_f16: load_sym_from(df_h, "tk_q36_dflash_inject_kv_scatter_f16")?,
            select_chain: load_sym_from(df_h, "tk_q36_dflash_select_chain")?,
            select_chain_q: load_sym_from(df_h, "tk_q36_dflash_select_chain_q")?,
            dequant_q4k_f16: load_sym_from(df_h, "tk_q36_dflash_dequant_q4k_f16")?,
            dequant_q6k_f16: load_sym_from(df_h, "tk_q36_dflash_dequant_q6k_f16")?,
            gemm_f16: load_sym_from(df_h, "tk_q36_dflash_gemm_f16")?,
            mtp_head_info,
            mtp_full_head_info,
            mtp_embed_buf,
        })
    }
}

/// 14-bin online acceptance calibration + long-run rate width selector for Qwen4-35B-A3B DFlash2.
/// Follows gufo's DFlash2 draft-width rule, bin boundaries, and greedy/sampled priors
/// (github.com/gufo-org/gufo, MIT; see `THIRD_PARTY_NOTICES.md` §6), with Talus-recalibrated
/// verify/draft cost constants for Strix Halo.
/// Sampled requests use a strict stopping rule (no lookahead past a rejected width) so the target
/// output distribution remains exact.
#[derive(Clone)]
struct Dflash2Policy {
    seen: [f64; 14],
    hit: [f64; 14],
    sampled: bool,
    rate_tok_per_ms: f64,
    last_scores: [f32; 16],
    last_n: usize,
    last_b16: bool,
}

impl Dflash2Policy {
    const GREEDY_PRIOR: [f64; 14] = [
        0.05, 0.08, 0.08, 0.21, 0.26, 0.35, 0.46, 0.55, 0.66, 0.80, 0.84, 0.92, 0.97, 0.994,
    ];
    const SAMPLED_PRIOR: [f64; 14] = [
        0.03, 0.03, 0.03, 0.08, 0.18, 0.27, 0.30, 0.34, 0.34, 0.34, 0.45, 0.55, 0.65, 0.79,
    ];
    // Solo verify window ms for 1..=16 rows on gfx1151 UD-Q4_K_XL (1..=8 calibrated without trace
    // overhead; 9..=16 reflect the measured step at T=8->9 where verify_wide splits row-wise
    // kernels across two <=8-row launches, plus ~2.1 ms/row slope).
    const VERIFY_ONE_MS: [f64; 17] = [
        0.0, 18.8, 21.5, 23.3, 25.1, 27.1, 28.7, 30.5, 32.5, 35.0, 36.9, 39.0, 41.2, 43.3, 45.6,
        47.8, 49.8,
    ];
    const DRAFT_SOLO_MS: f64 = 1.9;
    const DRAFT_SOLO_B16_MS: f64 = 2.1;
    const DRAFT_PER_SESSION_MS: f64 = 0.55;
    // Multi-session base verify ms (sessions 1..=8, 1 row/session) and per-extra-row slope.
    const VERIFY_BASE_MS: [f64; 9] = [0.0, 18.0, 26.5, 30.2, 36.8, 43.4, 48.5, 53.5, 54.1];
    const VERIFY_SLOPE_MS: [f64; 3] = [2.72, 2.55, 2.35];

    fn new(sampled: bool) -> Self {
        let prior = if sampled {
            Self::SAMPLED_PRIOR
        } else {
            Self::GREEDY_PRIOR
        };
        let mut seen = [16.0; 14];
        let mut hit = [0.0; 14];
        for i in 0..14 {
            hit[i] = 16.0 * prior[i];
            seen[i] = 16.0;
        }
        Self {
            seen,
            hit,
            sampled,
            rate_tok_per_ms: 2.0 / (Self::DRAFT_SOLO_MS + Self::VERIFY_ONE_MS[2]),
            last_scores: [0.0; 16],
            last_n: 0,
            last_b16: false,
        }
    }

    fn reset_mode(&mut self, sampled: bool) {
        if self.sampled != sampled {
            *self = Self::new(sampled);
        } else {
            self.last_n = 0;
            self.last_b16 = false;
        }
    }

    fn bin(p: f32) -> usize {
        if !p.is_finite() || p <= 0.0 {
            return 0;
        }
        if p < 0.9 {
            return ((p * 10.0).clamp(0.0, 8.0)) as usize;
        }
        let mut b = 9usize;
        for edge in [0.95f32, 0.98, 0.99, 0.998] {
            if p >= edge {
                b += 1;
            }
        }
        b
    }

    fn estimate(&self, p: f32) -> f64 {
        let b = Self::bin(p);
        self.hit[b] / self.seen[b]
    }

    fn observe_round(&mut self, accepted: usize, depth: i64) {
        let n = self.last_n;
        if n == 0 {
            return;
        }
        let acc = accepted.min(n);
        for i in 0..acc {
            self.observe_one(self.last_scores[i], true);
        }
        if acc < n {
            self.observe_one(self.last_scores[acc], false);
        }
        let draft_ms = if self.last_b16 {
            Self::DRAFT_SOLO_B16_MS
        } else {
            Self::DRAFT_SOLO_MS
        };
        let step_ms = Self::verify_cost_solo(n + 1, depth) + draft_ms;
        let obs_rate = ((acc + 1) as f64) / step_ms;
        self.rate_tok_per_ms = 0.85 * self.rate_tok_per_ms + 0.15 * obs_rate;
        self.last_n = 0;
    }

    fn observe_one(&mut self, p: f32, accepted: bool) {
        let b = Self::bin(p);
        self.seen[b] += 1.0;
        if accepted {
            self.hit[b] += 1.0;
        }
        if self.seen[b] > 1024.0 {
            self.seen[b] *= 0.5;
            self.hit[b] *= 0.5;
        }
    }

    fn verify_cost_solo(rows: usize, depth: i64) -> f64 {
        let r = rows.clamp(1, 16);
        let k = (depth.clamp(0, 262_144) as f64) / 4096.0;
        Self::VERIFY_ONE_MS[r] + k * (0.1 + 0.02 * (r - 1) as f64)
    }

    /// Choose verification width `w in 0..=cap` using long-run rate maximization.
    /// When `self.sampled`, uses a strict stopping rule (no lookahead) for distribution exactness.
    fn choose_solo(&mut self, scores: &[f32], cap: usize, depth: i64, is_b16: bool) -> usize {
        let cap = cap.min(scores.len()).min(15);
        if cap == 0 {
            self.last_n = 0;
            self.last_b16 = is_b16;
            return 0;
        }
        let draft_ms = if is_b16 {
            Self::DRAFT_SOLO_B16_MS
        } else {
            Self::DRAFT_SOLO_MS
        };
        let rate = self.rate_tok_per_ms.max(0.04);
        let base_c = draft_ms + Self::verify_cost_solo(1, depth);
        let mut best_w = 0usize;
        let mut best_obj = 1.0 - rate * base_c;
        let mut surv = 1.0f64;
        let mut exp_tok = 1.0f64;
        for w in 1..=cap {
            surv *= self.estimate(scores[w - 1]);
            exp_tok += surv;
            let c = draft_ms + Self::verify_cost_solo(w + 1, depth);
            let obj = exp_tok - rate * c;
            if obj >= best_obj {
                best_obj = obj;
                best_w = w;
            } else if self.sampled {
                break;
            }
        }
        for i in 0..best_w {
            self.last_scores[i] = scores[i];
        }
        self.last_n = best_w;
        self.last_b16 = is_b16;
        best_w
    }

    fn verify_cost_batch(rows: usize, sessions: usize, depth: i64) -> f64 {
        let s = sessions.clamp(1, 8);
        let r = rows.max(s);
        let base = if s == 1 && r <= 8 {
            Self::VERIFY_ONE_MS[r]
        } else {
            let slope = if s <= 3 {
                Self::VERIFY_SLOPE_MS[0]
            } else if s == 4 {
                Self::VERIFY_SLOPE_MS[1]
            } else {
                Self::VERIFY_SLOPE_MS[2]
            };
            Self::VERIFY_BASE_MS[s] + slope * ((r - s) as f64)
        };
        let k = (depth.clamp(0, 262_144) as f64) / 4096.0;
        base + k * (0.1 * (s as f64) + 0.02 * ((r - s) as f64))
    }

    /// Optimal greedy marginal-rate batch width allocator: assigns verification rows one at a time
    /// to whichever session has the highest marginal survival probability, keeping the total row
    /// count that maximizes `E[emitted] / (draft_ms + Verify(rows))`.
    fn choose_batch_multi(
        policies: &[&Dflash2Policy],
        scores: &[[f32; 8]],
        caps: &[usize],
        total_sessions: usize,
        max_depth: i64,
        out_w: &mut [usize],
    ) {
        let ns = policies.len();
        if ns == 0 {
            return;
        }
        let mut surv = [1.0f64; 8];
        let mut at = [0usize; 8];
        let mut order = [0usize; 65];
        for w in out_w.iter_mut().take(ns) {
            *w = 0;
        }
        let s_all = total_sessions.max(ns).clamp(1, 8);
        let draft_ms = Self::DRAFT_SOLO_MS + Self::DRAFT_PER_SESSION_MS * ((s_all - 1) as f64);
        let mut rows = ns;
        let mut expect = ns as f64;
        let mut best_rate = expect / (draft_ms + Self::verify_cost_batch(rows, s_all, max_depth));
        let mut best_rows = rows;
        let row_cap = 32usize;
        while rows < row_cap {
            let mut pick: Option<usize> = None;
            let mut best_gain = 0.0f64;
            for i in 0..ns {
                if at[i] >= caps[i].min(7) {
                    continue;
                }
                let g = surv[i] * policies[i].estimate(scores[i][at[i]]);
                if pick.is_none() || g > best_gain {
                    pick = Some(i);
                    best_gain = g;
                }
            }
            let Some(i) = pick else {
                break;
            };
            surv[i] *= policies[i].estimate(scores[i][at[i]]);
            at[i] += 1;
            order[rows] = i;
            rows += 1;
            expect += best_gain;
            let rate = expect / (draft_ms + Self::verify_cost_batch(rows, s_all, max_depth));
            if rate > best_rate {
                best_rate = rate;
                best_rows = rows;
            }
        }
        for &slot in &order[ns..best_rows] {
            out_w[slot] += 1;
        }
    }
}

type BatchGraphKey = (usize, [usize; K_MAX_BATCH], usize, usize);

#[derive(Clone, Copy)]
struct Mat {
    d: *mut u8,
    d_tiled: *mut u8,
    qtype: i32,
    n_in: i32,
    n_out: i32,
}

#[derive(Clone, Copy)]
struct DfLayer {
    norm_q: *mut f32,
    w_dyn: Mat,
    conv_base: *mut f32,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wk_f16: *mut u16,
    wv_f16: *mut u16,
    q_norm: *mut f32,
    k_norm: *mut f32,
    wo: Mat,
    norm_ffn: *mut f32,
    w_ffn_dyn: Mat,
    ffn_conv_base: *mut f32,
    w_gate: Mat,
    w_up: Mat,
    w_down: Mat,
}

const K_PREFIX_ROWS: i32 = 98_304;
const K_TAIL_START: i32 = 248_032;
const K_QWEN4_VOCAB: i64 = 248_320;

struct ExactRingSnap {
    n_prompt: i64,
    start_pos: i64,
    rows: usize,
    k: [Vec<u16>; K_LAYERS],
    v: [Vec<u16>; K_LAYERS],
}

struct SessionState {
    k_ring: [*mut u16; K_LAYERS],
    v_ring: [*mut u16; K_LAYERS],
    draft_graph_greedy: hipGraphExec_t,
    draft_graph_greedy_sub: hipGraphExec_t,
    draft_graph_samp: hipGraphExec_t,
    draft_graph_samp_sub: hipGraphExec_t,
    draft_graph_greedy_b16: hipGraphExec_t,
    draft_graph_greedy_sub_b16: hipGraphExec_t,
    draft_graph_samp_b16: hipGraphExec_t,
    draft_graph_samp_sub_b16: hipGraphExec_t,
    inj_graphs: [hipGraphExec_t; 17], // solo ver_tap inject graphs for keep = 1..=16
    graph_head: *const c_void,
    graph_stream: *mut c_void,
    recent_misses: u32,
    tau: f32,
    seed: u32,
    ctr: u32,
    policy: Dflash2Policy,
    burst_b8_rounds: u64,
    burst_b16_rounds: u64,
    burst_pos_offered: [u64; 15],
    burst_pos_accepted: [u64; 15],
    burst_last_n: usize,
    ring_valid_start: i64,
    ring_valid_end: i64,
    last_stream: *mut c_void,
    allocs: AllocLedger,
}

impl SessionState {
    fn note_written(&mut self, pos0: i64, n: i64, ring_len: i64, stream: *mut c_void) {
        if n <= 0 {
            return;
        }
        self.last_stream = stream;
        if pos0 == 0 {
            self.ring_valid_start = 0;
            self.ring_valid_end = n;
        } else if pos0 >= self.ring_valid_start && pos0 <= self.ring_valid_end {
            self.ring_valid_end = pos0 + n;
            self.ring_valid_start = self.ring_valid_start.max(self.ring_valid_end - ring_len);
        } else {
            self.ring_valid_start = pos0;
            self.ring_valid_end = pos0 + n;
        }
    }
}

#[derive(Clone, Copy)]
pub struct DfP3Ops {
    pub g_mmvq: unsafe extern "C" fn(
        c_int,
        *const c_void,
        *const c_void,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub g_quantize_q8_1:
        unsafe extern "C" fn(*const f32, *mut c_void, c_int, c_int, *mut c_void) -> c_int,
}

struct Q4DFlash {
    df: DfFfi,
    p4: DfP3Ops,
    // Hyperparameters
    d_model: i32,
    d_ff: i32,
    n_heads: i32,
    n_kv: i32,
    head_dim: i32,
    block_size: i32,
    conv_group: i32,
    window: i32,
    ring_len: i32,
    rope_theta: f32,
    rms_eps: f32,
    causal: bool,
    mask_token_id: i32,
    target_layers: [i64; K_TAPS],
    batch_min_p: f32,
    use_q2_head: bool,
    use_prefix: bool,
    use_policy: bool,
    /// Burst-gated B=8 -> B=16 dynamic draft width: 0 = off, 1 = expand when prev_accepted >= thresh, 2 = force B=16.
    burst_b16_mode: i32,
    burst_b16_thresh: usize,
    burst_stats: bool,
    // Draft-only Q2 shortlist copy of the full 248K target output head + exact target head pointer for top-32 rescore.
    q2_head: *mut u8,
    q2_src_head: *const c_void,
    q2_src_type: i32,
    q2_n_vocab: i64,
    // Model weights
    fc_full: Mat,
    tap_proj: [Mat; K_TAPS],
    tap_proj_f16: [*mut u16; K_TAPS],
    tap_norm: *mut f32,
    out_norm: *mut f32,
    sel_hidden: Mat,
    trans_pred: *mut u8,
    trans_succ: *mut u8,
    layers: [DfLayer; K_LAYERS],
    // Feature tap buffers (fixed device pointers so verify HIP graphs capture them directly)
    ver_tap: [*mut f32; K_TAPS],
    pf_tap: [*mut f32; K_TAPS],
    inj_tap: [*mut f32; K_TAPS], // packed batch inject scratch (K_VER_TAP_CAP * d_model)
    pf_tap_rows: usize,
    // Prefill FP16 WMMA injection scratch
    pf_x_f16: *mut u16,
    pf_ctx_f32: *mut f32,
    pf_k_f32: *mut f32,
    pf_v_f32: *mut f32,
    // Small-row injection & batched draft scratch (up to K_MAX_BATCH slots = 32 rows)
    max_inj_rows: i32,
    q8_row_bytes_e: usize,
    ctx_part: [*mut f32; K_TAPS],
    ctx_vec: *mut f32,
    k_inj: [*mut f32; K_LAYERS],
    v_inj: [*mut f32; K_LAYERS],
    x: *mut f32,
    h_q: *mut f32,
    x_q8: *mut u8,
    h_x_q8: *mut u8, // compacted (B-1)*ng Q8_1 rows for sel_hidden & head
    dyn_w: *mut f32,
    dyn_f: *mut f32,
    conv_out: *mut f32,
    q: *mut f32,
    k: *mut f32,
    v: *mut f32,
    att_part: *mut f32,
    att: *mut f32,
    ffn_out: *mut f32,
    g_buf: *mut f32,
    u_buf: *mut f32,
    s_buf: *mut f32,
    trans_gate: *mut f32, // K_MAX_BATCH * B * 256 (row 0 unused per slot, rows 1..B-1 filled)
    logits: *mut f32,
    logits_cap: usize,
    top16_part_v: *mut f32, // K_MAX_BATCH * (B-1) * 64 * 32
    top16_part_i: *mut i32, // resized in ensure_logits to hold radix group-max gk
    top16_gk_cap: usize,
    cand_id: *mut i32,  // K_MAX_BATCH * B * 16
    cand_u: *mut f32,   // K_MAX_BATCH * B * 16
    q_prop: *mut f32,   // B * 16 (probabilistic acceptance for solo sampled)
    chain_sc: *mut f32, // K_MAX_BATCH * B
    block_tok: *mut i32,
    anchor_d: *mut i32,  // K_MAX_BATCH
    pos_d: *mut i32,     // K_MAX_BATCH
    inj_pos_d: *mut i32, // 8 (per-slot inject base pos for batched inject + solo inject)
    out_d: *mut i32,     // K_MAX_BATCH * B
    tau_d: *mut f32,
    seed_d: *mut u32,
    ctr_d: *mut u32,
    // Pinned host staging
    h_out: *mut i32,     // K_MAX_BATCH * B
    h_sc: *mut f32,      // K_MAX_BATCH * B
    h_cand: *mut i32,    // B * 16
    h_qprop: *mut f32,   // B * 16
    h_anchor: *mut i32,  // K_MAX_BATCH
    h_pos: *mut i32,     // K_MAX_BATCH
    h_inj_pos: *mut i32, // 8
    h_tau: *mut f32,
    h_seed: *mut u32,
    h_ctr: *mut u32,
    // Per-slot sessions keyed by MtpDrafter* address
    sessions: HashMap<usize, SessionState>,
    // Solo exact-prompt resend KV ring snapshot (<= window rows per layer)
    exact_ring: Option<ExactRingSnap>,
    // Captured batched draft graphs for ng = 2..=K_MAX_BATCH
    batch_graphs: HashMap<BatchGraphKey, hipGraphExec_t>,
    // Dedicated non-blocking stream for D2D/D2H/H2D ring copies & snapshots without global capture invalidation.
    copy_stream: hipStream_t,
    allocs: AllocLedger,
    host_allocs: AllocLedger,
}

unsafe impl Send for Q4DFlash {}

/// Active drafter operating mode for `qwen4exp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrafterMode {
    /// Only `--mtp <path>` (or `--drafter mtp` override).
    MtpOnly,
    /// Only `--dflash <path>` (or `--drafter dflash` override).
    DFlashOnly,
    /// Both `--mtp <path>` and `--dflash <path>` with `--drafter auto` (default when both are set).
    /// Routes solo greedy (`temp == 0`, depth < `hybrid_max_depth`) to DFlash2 and routes solo
    /// sampled (`temp > 0`), deep context (`depth >= hybrid_max_depth`), and multi-slot batch to MTP.
    Hybrid,
}

#[derive(Debug, Clone)]
struct CliDrafterConfig {
    dflash_path: Option<String>,
    mode: DrafterMode,
    hybrid_max_depth: i64,
    hybrid_batch_dflash_max_c: usize,
}

static CLI_CFG: OnceLock<CliDrafterConfig> = OnceLock::new();
static GLOBAL_DF: OnceLock<Option<Mutex<Q4DFlash>>> = OnceLock::new();

/// What DFlash2 holds in unified memory, in bytes: `(device, host)` summed over the global
/// ledgers and every live session's ring ledger. For the server's `MEM` footprint line;
/// `(0, 0)` when no drafter is loaded.
pub fn dflash_footprint_bytes() -> (u64, u64) {
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return (0, 0);
    };
    let Ok(df) = mu.lock() else {
        return (0, 0);
    };
    let mut dev = df.allocs.dev_bytes;
    let host = df.host_allocs.host_bytes;
    for ss in df.sessions.values() {
        dev = dev.saturating_add(ss.allocs.dev_bytes);
    }
    (dev, host)
}
static ACTIVE: AtomicBool = AtomicBool::new(false);
static LAST_TAP_IS_VERIFY: AtomicBool = AtomicBool::new(false);
static LAST_ROUND_DFLASH: AtomicBool = AtomicBool::new(false);
static VER_R_BASE: AtomicUsize = AtomicUsize::new(0);
static SOLO_MTP_PTR: AtomicUsize = AtomicUsize::new(0);
static IN_SOLO_PREFILL: AtomicBool = AtomicBool::new(false);
static TARGET_LAYERS_CACHE: OnceLock<[i64; K_TAPS]> = OnceLock::new();

fn parse_drafter_cli<S: AsRef<str>>(
    argv: &[S],
    env_dflash: Option<String>,
    env_drafter: Option<String>,
    env_max_depth: Option<i64>,
    env_batch_dflash_max_c: usize,
) -> Result<CliDrafterConfig, String> {
    let mut has_mtp = false;
    let mut dflash_path: Option<String> = None;
    let mut drafter_override: Option<String> = None;
    let mut i = 1usize;
    while i < argv.len() {
        let a = argv[i].as_ref();
        match a {
            "--mtp" if i + 1 < argv.len() => {
                if !argv[i + 1].as_ref().trim().is_empty() {
                    has_mtp = true;
                }
                i += 2;
            }
            "--dflash" | "--dflash-gguf" if i + 1 < argv.len() => {
                let p = argv[i + 1].as_ref().trim();
                if !p.is_empty() {
                    dflash_path = Some(p.to_string());
                }
                i += 2;
            }
            "--drafter" if i + 1 < argv.len() => {
                let v = argv[i + 1].as_ref().trim().to_ascii_lowercase();
                if !matches!(v.as_str(), "auto" | "mtp" | "dflash") {
                    return Err(format!(
                        "--drafter must be one of auto, mtp, dflash (got {:?})",
                        argv[i + 1].as_ref()
                    ));
                }
                drafter_override = Some(v);
                i += 2;
            }
            _ => i += 1,
        }
    }
    if dflash_path.is_none() {
        dflash_path = env_dflash.filter(|s| !s.trim().is_empty());
    }
    if drafter_override.is_none() {
        if let Some(v) = env_drafter {
            let low = v.trim().to_ascii_lowercase();
            if matches!(low.as_str(), "auto" | "mtp" | "dflash") {
                drafter_override = Some(low);
            }
        }
    }
    let has_dflash = dflash_path.is_some();
    let mode = match drafter_override.as_deref() {
        Some("mtp") => DrafterMode::MtpOnly,
        Some("dflash") if has_dflash => DrafterMode::DFlashOnly,
        Some("dflash") => {
            return Err("--drafter dflash requires --dflash <path> (or TALUS_Q4_DFLASH)".into());
        }
        _ => match (has_mtp, has_dflash) {
            (true, true) => DrafterMode::Hybrid,
            (false, true) => DrafterMode::DFlashOnly,
            _ => DrafterMode::MtpOnly,
        },
    };
    Ok(CliDrafterConfig {
        dflash_path: if mode == DrafterMode::MtpOnly {
            None
        } else {
            dflash_path
        },
        mode,
        hybrid_max_depth: env_max_depth.unwrap_or(262_144).max(0),
        hybrid_batch_dflash_max_c: env_batch_dflash_max_c,
    })
}

/// Configure Qwen4 DFlash2 / Hybrid routing from CLI arguments before engine init.
pub fn configure_from_cli<S: AsRef<str>>(argv: &[S]) -> Result<DrafterMode, String> {
    let env_dflash = std::env::var("TALUS_Q4_DFLASH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let env_drafter = std::env::var("STRATA_DRAFTER").ok();
    let env_max_depth = std::env::var("TALUS_HYBRID_DFLASH_MAX_DEPTH")
        .ok()
        .and_then(|s| s.trim().parse::<i64>().ok());
    // Concurrency-aware Hybrid batch routing: default 0 keeps multi-slot batch
    // (C >= 2) cleanly on batched MTP (avoiding mid-wave drafter switches as slots
    // admit/finish while solo C == 1 uses DFlash2 B=8/16).
    // TALUS_HYBRID_BATCH_DFLASH_MAX_C overrides the threshold; legacy
    // TALUS_HYBRID_BATCH_DFLASH=0/1 remains honored as fallback.
    let env_batch_dflash_max_c = if let Ok(v) = std::env::var("TALUS_HYBRID_BATCH_DFLASH_MAX_C") {
        v.trim().parse::<usize>().unwrap_or(0)
    } else if let Ok(v) = std::env::var("TALUS_HYBRID_BATCH_DFLASH") {
        if v.trim() == "1" {
            usize::MAX
        } else {
            0
        }
    } else {
        0
    };
    let cfg = parse_drafter_cli(
        argv,
        env_dflash,
        env_drafter,
        env_max_depth,
        env_batch_dflash_max_c,
    )?;
    let m = cfg.mode;
    let _ = CLI_CFG.set(cfg);
    Ok(m)
}

pub fn mode() -> DrafterMode {
    if !is_active() {
        return DrafterMode::MtpOnly;
    }
    CLI_CFG
        .get()
        .map(|c| c.mode)
        .unwrap_or(DrafterMode::DFlashOnly)
}

pub fn is_dflash_only() -> bool {
    is_active() && mode() == DrafterMode::DFlashOnly
}

/// True when DFlash2 handles all solo drafting (both greedy and sampled) up to `prompt_len`.
pub fn solo_handles_prompt(prompt_len: i64) -> bool {
    if !is_active() {
        return false;
    }
    match mode() {
        DrafterMode::DFlashOnly => true,
        DrafterMode::MtpOnly => false,
        DrafterMode::Hybrid => {
            let max_depth = CLI_CFG.get().map(|c| c.hybrid_max_depth).unwrap_or(262_144);
            let sampled_df = std::env::var("TALUS_HYBRID_SAMPLED_DFLASH")
                .map(|s| s.trim() != "0")
                .unwrap_or(true);
            sampled_df && prompt_len < max_depth
        }
    }
}

pub fn use_for_batch_n(n_slots: usize) -> bool {
    if !is_active() || n_slots == 0 {
        return false;
    }
    match mode() {
        DrafterMode::MtpOnly => false,
        DrafterMode::DFlashOnly => true,
        DrafterMode::Hybrid => {
            let max_c = CLI_CFG
                .get()
                .map(|c| c.hybrid_batch_dflash_max_c)
                .unwrap_or(2);
            n_slots <= max_c
        }
    }
}

pub fn use_for_batch() -> bool {
    use_for_batch_n(1)
}

pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

pub fn is_tap_layer(layer: i64) -> bool {
    is_active()
        && TARGET_LAYERS_CACHE
            .get()
            .is_some_and(|taps| taps.contains(&layer))
}

pub fn last_round_was_dflash() -> bool {
    LAST_ROUND_DFLASH.load(Ordering::Relaxed)
}

pub fn set_last_round_dflash(on: bool) {
    LAST_ROUND_DFLASH.store(on, Ordering::Relaxed);
}

/// Maximum parallel draft tokens solo DFlash2 may emit (`block_size - 1`, default 7 for B=8),
/// independent of MTP's `--spec` cap so Hybrid `--spec 7` does not discard DFlash2's 7th draft.
/// Set `TALUS_DFLASH_MAX_DRAFTS=0` to fall back to the MTP `--spec` cap.
pub fn solo_max_drafts() -> i32 {
    if !is_active() {
        return 0;
    }
    static CAP: OnceLock<i32> = OnceLock::new();
    *CAP.get_or_init(|| {
        if let Ok(v) = std::env::var("TALUS_DFLASH_MAX_DRAFTS") {
            return v.trim().parse::<i32>().unwrap_or(0).max(0);
        }
        GLOBAL_DF
            .get()
            .and_then(|o| o.as_ref())
            .and_then(|mu| mu.lock().ok())
            .map(|df| {
                let eff_b = if df.burst_b16_mode > 0 {
                    df.block_size.max(16)
                } else {
                    df.block_size
                };
                (eff_b - 1).max(0)
            })
            .unwrap_or(7)
    })
}

pub fn log_burst_stats() {
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return;
    };
    let Ok(df) = mu.lock() else {
        return;
    };
    if !df.burst_stats {
        return;
    }
    for ss in df.sessions.values() {
        if ss.burst_b8_rounds + ss.burst_b16_rounds == 0 {
            continue;
        }
        let mut pos_s = String::new();
        for i in 0..15 {
            if ss.burst_pos_offered[i] > 0 {
                let pct =
                    100.0 * (ss.burst_pos_accepted[i] as f64) / (ss.burst_pos_offered[i] as f64);
                pos_s.push_str(&format!(
                    " p{}:{}/{}({:.0}%)",
                    i, ss.burst_pos_accepted[i], ss.burst_pos_offered[i], pct
                ));
            }
        }
        eprintln!(
            "talus dflash burst: b8={} b16={}{pos_s}",
            ss.burst_b8_rounds, ss.burst_b16_rounds
        );
    }
}

pub fn note_solo_mtp(mtp_ptr: *mut c_void) {
    if !mtp_ptr.is_null() {
        SOLO_MTP_PTR.store(mtp_ptr as usize, Ordering::Relaxed);
    }
}

pub fn is_solo_mtp(mtp_ptr: *mut c_void) -> bool {
    let s = SOLO_MTP_PTR.load(Ordering::Relaxed);
    s != 0 && s == (mtp_ptr as usize)
}

pub fn set_solo_prefill(on: bool) {
    IN_SOLO_PREFILL.store(on, Ordering::Relaxed);
}

pub fn in_solo_prefill() -> bool {
    IN_SOLO_PREFILL.load(Ordering::Relaxed)
}

pub fn note_ver_run(r_base: *const f32) {
    if !r_base.is_null() {
        VER_R_BASE.store(r_base as usize, Ordering::Relaxed);
    }
    LAST_TAP_IS_VERIFY.store(true, Ordering::Relaxed);
}

pub fn note_prefill_start() {
    LAST_TAP_IS_VERIFY.store(false, Ordering::Relaxed);
}

fn dflash_configured_path() -> Option<String> {
    if let Some(cfg) = CLI_CFG.get() {
        return cfg.dflash_path.clone();
    }
    std::env::var("TALUS_Q4_DFLASH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn meta_i64(f: &GgufFile, k: &str, def: i64) -> i64 {
    match f.metadata().get(k) {
        Some(GgufValue::I64(v)) => *v,
        Some(GgufValue::U64(v)) => *v as i64,
        Some(GgufValue::I32(v)) => *v as i64,
        Some(GgufValue::U32(v)) => *v as i64,
        Some(GgufValue::I16(v)) => *v as i64,
        Some(GgufValue::U16(v)) => *v as i64,
        Some(GgufValue::I8(v)) => *v as i64,
        Some(GgufValue::U8(v)) => *v as i64,
        _ => def,
    }
}

fn meta_f32(f: &GgufFile, k: &str, def: f32) -> f32 {
    match f.metadata().get(k) {
        Some(GgufValue::F32(v)) => *v,
        Some(GgufValue::F64(v)) => *v as f32,
        _ => def,
    }
}

fn meta_bool(f: &GgufFile, k: &str, def: bool) -> bool {
    match f.metadata().get(k) {
        Some(GgufValue::Bool(v)) => *v,
        _ => def,
    }
}

fn row_bytes_for(qtype: u32, cols: usize) -> Result<usize, String> {
    qtype_row_bytes(qtype, cols as i64)
        .ok_or_else(|| format!("dflash: unsupported qtype {qtype} or unaligned cols {cols}"))
}

/// The allocation ledger the drafter's `hip_alloc`/`hip_alloc_host` push into: the pointers
/// (drained on free) plus running byte totals per domain, so a footprint report can price what
/// DFlash2 holds without walking the GPU heap.
#[derive(Default)]
struct AllocLedger {
    ptrs: Vec<*mut c_void>,
    dev_bytes: u64,
    host_bytes: u64,
}

impl AllocLedger {
    fn add_dev(&mut self, p: *mut c_void, bytes: u64) {
        self.ptrs.push(p);
        self.dev_bytes += bytes;
    }

    fn add_host(&mut self, p: *mut c_void, bytes: u64) {
        self.ptrs.push(p);
        self.host_bytes += bytes;
    }
}

unsafe fn hip_alloc<T>(count: usize, allocs: &mut AllocLedger) -> Result<*mut T, String> {
    let bytes = count.max(1) * std::mem::size_of::<T>();
    let mut p: *mut c_void = ptr::null_mut();
    let rc = hipMalloc(&mut p, bytes);
    if rc != hipSuccess || p.is_null() {
        return Err(format!("dflash: hipMalloc({bytes}) failed ({rc:?})"));
    }
    let _ = hipMemset(p, 0, bytes);
    allocs.add_dev(p, bytes as u64);
    Ok(p.cast::<T>())
}

unsafe fn hip_alloc_host<T>(count: usize, allocs: &mut AllocLedger) -> Result<*mut T, String> {
    let bytes = count.max(1) * std::mem::size_of::<T>();
    let mut p: *mut c_void = ptr::null_mut();
    let rc = hipHostMalloc(&mut p, bytes, 0);
    if rc != hipSuccess || p.is_null() {
        return Err(format!("dflash: hipHostMalloc({bytes}) failed ({rc:?})"));
    }
    ptr::write_bytes(p.cast::<u8>(), 0, bytes);
    allocs.add_host(p, bytes as u64);
    Ok(p.cast::<T>())
}

unsafe fn upload_bytes(src: &[u8], allocs: &mut AllocLedger) -> Result<*mut u8, String> {
    let d = hip_alloc::<u8>(src.len(), allocs)?;
    let rc = hipMemcpy(
        d.cast::<c_void>(),
        src.as_ptr().cast::<c_void>(),
        src.len(),
        hipMemcpyHostToDevice,
    );
    if rc != hipSuccess {
        return Err(format!("dflash: hipMemcpy H2D failed ({rc:?})"));
    }
    Ok(d)
}

/// Initialize the global Qwen4 DFlash2 drafter if `--dflash` / `--dflash-gguf` or `TALUS_Q4_DFLASH` is set.
pub(crate) unsafe fn maybe_init(lib_handle: *mut c_void, p4: P4Ffi) {
    let ops = DfP3Ops {
        g_mmvq: p4.g_mmvq,
        g_quantize_q8_1: p4.g_quantize_q8_1,
    };
    maybe_init_with_ops(lib_handle, ops);
}

/// Initialize the global Qwen4 DFlash2 drafter directly from Rust `Fnp3Fns` stateless launchers
/// (`RTLD_DEFAULT`) and Rust-owned head/embed pointers, requiring zero C++ `P4Ffi` or `strata_engine`.
pub unsafe fn maybe_init_standalone(ops: DfP3Ops, model: Option<DfStandaloneModel>) {
    if let Some(m) = model {
        let _ = STANDALONE_MODEL.set(m);
    }
    maybe_init_with_ops(ptr::null_mut(), ops);
}

unsafe fn maybe_init_with_ops(lib_handle: *mut c_void, p4: DfP3Ops) {
    let Some(path) = dflash_configured_path() else {
        return;
    };
    let _ = GLOBAL_DF.get_or_init(|| match init_inner(&path, lib_handle, p4) {
        Ok(df) => {
            let _ = TARGET_LAYERS_CACHE.set(df.target_layers);
            if let Ok(install) = load_sym_from::<FnDflashInstall>(lib_handle, "tk_qwen4exp_dflash_install") {
                install(cb_dflash_tap_verify, cb_dflash_note_ver_run, cb_dflash_copy_session);
            }
            if let Ok(kv_install) =
                load_sym_from::<FnDflashKvInstall>(lib_handle, "tk_qwen4exp_dflash_kv_install")
            {
                kv_install(cb_dflash_kv_bytes, cb_dflash_kv_save, cb_dflash_kv_restore);
            }
            ACTIVE.store(true, Ordering::Release);
            let mode_desc = match CLI_CFG.get().map(|c| c.mode).unwrap_or(DrafterMode::DFlashOnly) {
                DrafterMode::Hybrid => {
                    let max_d = CLI_CFG.get().map(|c| c.hybrid_max_depth).unwrap_or(262_144);
                    let max_c = CLI_CFG
                        .get()
                        .map(|c| c.hybrid_batch_dflash_max_c)
                        .unwrap_or(2);
                    let batch_desc = if max_c == 0 {
                        "MTP".to_string()
                    } else if max_c >= 8 {
                        "DFlash2".to_string()
                    } else {
                        format!("C<={max_c} -> DFlash2, C>{max_c} -> MTP")
                    };
                    format!("hybrid (solo <{max_d} -> DFlash2; batch {batch_desc})")
                }
                DrafterMode::DFlashOnly => "dflash-only".to_string(),
                DrafterMode::MtpOnly => "mtp-only".to_string(),
            };
            let burst_desc = match df.burst_b16_mode {
                0 => String::new(),
                1 => format!(" burst_b16=gated(thresh={})", df.burst_b16_thresh),
                _ => " burst_b16=always".to_string(),
            };
            eprintln!(
                "talus-qwen4exp: DFlash2 loaded ({path}): mode={mode_desc} {}L d={} ff={} H={}:{} B={}{burst_desc} causal={} mask={} taps={:?}",
                K_LAYERS,
                df.d_model,
                df.d_ff,
                df.n_heads,
                df.n_kv,
                df.block_size,
                df.causal,
                df.mask_token_id,
                df.target_layers,
            );
            Some(Mutex::new(df))
        }
        Err(e) => {
            eprintln!("talus-qwen4exp: DFlash2 init failed ({e}); keeping MTP");
            None
        }
    });
}

unsafe fn init_inner(path: &str, lib_handle: *mut c_void, p4: DfP3Ops) -> Result<Q4DFlash, String> {
    let df_ffi = DfFfi::load(lib_handle)?;
    let f = GgufFile::open(path).map_err(|e| format!("open {path}: {e}"))?;
    if f.arch() != Some("dflash") {
        return Err(format!(
            "unexpected GGUF arch {:?}, want \"dflash\"",
            f.arch()
        ));
    }
    let nl = meta_i64(&f, "dflash.block_count", 0) as usize;
    if nl != K_LAYERS {
        return Err(format!("dflash.block_count={nl}, expected {K_LAYERS}"));
    }
    let d_model = meta_i64(&f, "dflash.embedding_length", 0) as i32;
    let d_ff = meta_i64(&f, "dflash.feed_forward_length", 0) as i32;
    let n_heads = meta_i64(&f, "dflash.attention.head_count", 0) as i32;
    let n_kv = meta_i64(&f, "dflash.attention.head_count_kv", 0) as i32;
    let head_dim = meta_i64(&f, "dflash.attention.key_length", 128) as i32;
    let block_size = meta_i64(&f, "dflash.block_size", 8) as i32;
    let conv_group = meta_i64(&f, "dflash.conv_group_size", 16) as i32;
    let window = meta_i64(&f, "dflash.attention.sliding_window", 2048) as i32;
    let rope_theta = meta_f32(&f, "dflash.rope.freq_base", 1e7);
    let rms_eps = meta_f32(&f, "dflash.attention.layer_norm_rms_epsilon", 1e-6);
    let causal = meta_bool(&f, "dflash.attention.causal", true);
    let mask_token_id = meta_i64(&f, "tokenizer.ggml.mask_token_id", 248077) as i32;
    let batch_min_p = std::env::var("TALUS_DFLASH_BATCH_MIN_P")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .unwrap_or(0.40);
    let use_q2_head = std::env::var("TALUS_DFLASH_Q2_HEAD")
        .map(|s| s.trim() != "0")
        .unwrap_or(true);
    let use_prefix = std::env::var("TALUS_DFLASH_PREFIX")
        .map(|s| s.trim() != "0")
        .unwrap_or(true);
    let use_policy = std::env::var("TALUS_DFLASH_POLICY")
        .map(|s| s.trim() != "0")
        .unwrap_or(true);
    let burst_b16_mode = std::env::var("TALUS_DFLASH_BURST_B16")
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(1);
    let burst_b16_thresh = std::env::var("TALUS_DFLASH_BURST_THRESH")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(6);
    let burst_stats = std::env::var("TALUS_DFLASH_BURST_STATS")
        .map(|s| s.trim() != "0")
        .unwrap_or(false);

    let mut target_layers = [0i64; K_TAPS];
    match f.metadata().get("dflash.target_layers") {
        Some(GgufValue::Array(arr)) if arr.len() == K_TAPS => {
            for (i, v) in arr.iter().enumerate() {
                target_layers[i] = match v {
                    GgufValue::I64(x) => *x,
                    GgufValue::U64(x) => *x as i64,
                    GgufValue::I32(x) => *x as i64,
                    GgufValue::U32(x) => *x as i64,
                    _ => return Err("dflash.target_layers element not integer".into()),
                };
            }
        }
        _ => return Err("dflash.target_layers missing or wrong length".into()),
    }

    let mut allocs = AllocLedger::default();
    let mut host_allocs = AllocLedger::default();

    let load_f32 =
        |name: &str, want: usize, allocs: &mut AllocLedger| -> Result<*mut f32, String> {
            let ti = f.tensor(name).ok_or_else(|| format!("missing {name}"))?;
            if ti.ggml_type_u32() != 0 || ti.n_elements() as usize != want {
                return Err(format!("{name}: want F32 x {want}"));
            }
            let raw = f.tensor_data(ti).map_err(|e| format!("{name}: {e}"))?;
            Ok(upload_bytes(raw, allocs)?.cast::<f32>())
        };

    let pack_tiled = |d: *mut u8,
                      qtype: i32,
                      n_in: i32,
                      n_out: i32,
                      allocs: &mut AllocLedger|
     -> Result<*mut u8, String> {
        if (n_in & 255) != 0 || (qtype != 12 && qtype != 14) {
            return Ok(ptr::null_mut());
        }
        let nblk = (n_in as usize) >> 8;
        let nb16 = ((n_out as usize) + 15) >> 4;
        let tile_bytes = if qtype == 12 { 2304usize } else { 3584usize };
        let dst = hip_alloc::<u8>(nb16 * nblk * tile_bytes, allocs)?;
        if qtype == 12 {
            let _ = (df_ffi.pack_q4k_tile16)(
                ptr::null_mut(),
                d.cast(),
                dst.cast(),
                n_in,
                n_out,
                ptr::null_mut(),
            );
        } else {
            let _ = (df_ffi.pack_q6k_tile16)(
                ptr::null_mut(),
                d.cast(),
                dst.cast(),
                n_in,
                n_out,
                ptr::null_mut(),
            );
        }
        Ok(dst)
    };

    let load_mat =
        |name: &str, n_in: i32, n_out: i32, allocs: &mut AllocLedger| -> Result<Mat, String> {
            let ti = f.tensor(name).ok_or_else(|| format!("missing {name}"))?;
            let dims = ti.dimensions();
            if dims.len() < 2 || dims[0] as i32 != n_in || dims[1] as i32 != n_out {
                return Err(format!("{name}: shape {dims:?} != [{n_in}, {n_out}]"));
            }
            let raw = f.tensor_data(ti).map_err(|e| format!("{name}: {e}"))?;
            let d = upload_bytes(raw, allocs)?;
            let qtype = ti.ggml_type_u32() as i32;
            let d_tiled = pack_tiled(d, qtype, n_in, n_out, allocs)?;
            Ok(Mat {
                d,
                d_tiled,
                qtype,
                n_in,
                n_out,
            })
        };

    // Load full fc.weight [5 * d_model, d_model] (tiled for 1-launch verify inject) + 5 FP16 slices for prefill inject.
    let fc_full;
    let mut tap_proj = [Mat {
        d: ptr::null_mut(),
        d_tiled: ptr::null_mut(),
        qtype: 0,
        n_in: 0,
        n_out: 0,
    }; K_TAPS];
    let mut tap_proj_f16 = [ptr::null_mut(); K_TAPS];
    {
        let ti = f.tensor("fc.weight").ok_or("missing fc.weight")?;
        let dims = ti.dimensions();
        let n = d_model as usize;
        if dims.len() < 2 || dims[0] as usize != K_TAPS * n || dims[1] as usize != n {
            return Err(format!("fc.weight shape {dims:?} mismatch"));
        }
        let qtype = ti.ggml_type_u32();
        let rb = row_bytes_for(qtype, K_TAPS * n)?;
        let sb = row_bytes_for(qtype, n)?;
        let src = f.tensor_data(ti).map_err(|e| format!("fc.weight: {e}"))?;
        let fc_d = upload_bytes(src, &mut allocs)?;
        let fc_tiled = pack_tiled(
            fc_d,
            qtype as i32,
            (K_TAPS as i32) * d_model,
            d_model,
            &mut allocs,
        )?;
        fc_full = Mat {
            d: fc_d,
            d_tiled: fc_tiled,
            qtype: qtype as i32,
            n_in: (K_TAPS as i32) * d_model,
            n_out: d_model,
        };
        let mut sl = vec![0u8; sb * n];
        for j in 0..K_TAPS {
            for r in 0..n {
                let off = r * rb + j * sb;
                sl[r * sb..(r + 1) * sb].copy_from_slice(&src[off..off + sb]);
            }
            let d = upload_bytes(&sl, &mut allocs)?;
            tap_proj[j] = Mat {
                d,
                d_tiled: ptr::null_mut(),
                qtype: qtype as i32,
                n_in: d_model,
                n_out: d_model,
            };
            if qtype == 12 || qtype == 14 {
                let wf16 = hip_alloc::<u16>(n * n, &mut allocs)?;
                if qtype == 12 {
                    let _ = (df_ffi.dequant_q4k_f16)(
                        ptr::null_mut(),
                        d.cast(),
                        wf16,
                        d_model,
                        d_model,
                        ptr::null_mut(),
                    );
                } else {
                    let _ = (df_ffi.dequant_q6k_f16)(
                        ptr::null_mut(),
                        d.cast(),
                        wf16,
                        d_model,
                        d_model,
                        ptr::null_mut(),
                    );
                }
                tap_proj_f16[j] = wf16;
            }
        }
    }

    let tap_norm = load_f32("enc.output_norm.weight", d_model as usize, &mut allocs)?;
    let out_norm = load_f32("output_norm.weight", d_model as usize, &mut allocs)?;
    let sel_hidden = load_mat("selector_hidden.weight", d_model, 256, &mut allocs)?;

    let load_selector = |name: &str, allocs: &mut AllocLedger| -> Result<*mut u8, String> {
        let ti = f.tensor(name).ok_or_else(|| format!("missing {name}"))?;
        if ti.ggml_type_u32() != 12 || ti.dimensions().first().copied() != Some(256) {
            return Err(format!("{name}: want Q4_K [256 x vocab]"));
        }
        let raw = f.tensor_data(ti).map_err(|e| format!("{name}: {e}"))?;
        upload_bytes(raw, allocs)
    };
    let trans_pred = load_selector("selector_predecessor.weight", &mut allocs)?;
    let trans_succ = load_selector("selector_successor.weight", &mut allocs)?;

    let dyn_out = (d_model / conv_group) * 4;
    let q_out = n_heads * head_dim;
    let kv_out = n_kv * head_dim;
    let empty_mat = Mat {
        d: ptr::null_mut(),
        d_tiled: ptr::null_mut(),
        qtype: 0,
        n_in: 0,
        n_out: 0,
    };
    let mut layers = [DfLayer {
        norm_q: ptr::null_mut(),
        w_dyn: empty_mat,
        conv_base: ptr::null_mut(),
        wq: empty_mat,
        wk: empty_mat,
        wv: empty_mat,
        wk_f16: ptr::null_mut(),
        wv_f16: ptr::null_mut(),
        q_norm: ptr::null_mut(),
        k_norm: ptr::null_mut(),
        wo: empty_mat,
        norm_ffn: ptr::null_mut(),
        w_ffn_dyn: empty_mat,
        ffn_conv_base: ptr::null_mut(),
        w_gate: empty_mat,
        w_up: empty_mat,
        w_down: empty_mat,
    }; K_LAYERS];

    for (l, slot) in layers.iter_mut().enumerate() {
        let p = format!("blk.{l}.");
        let wk = load_mat(&format!("{p}attn_k.weight"), d_model, kv_out, &mut allocs)?;
        let wv = load_mat(&format!("{p}attn_v.weight"), d_model, kv_out, &mut allocs)?;
        let mut wk_f16 = ptr::null_mut();
        let mut wv_f16 = ptr::null_mut();
        if wk.qtype == 12 || wk.qtype == 14 {
            wk_f16 = hip_alloc::<u16>((d_model * kv_out) as usize, &mut allocs)?;
            if wk.qtype == 12 {
                let _ = (df_ffi.dequant_q4k_f16)(
                    ptr::null_mut(),
                    wk.d.cast(),
                    wk_f16,
                    d_model,
                    kv_out,
                    ptr::null_mut(),
                );
            } else {
                let _ = (df_ffi.dequant_q6k_f16)(
                    ptr::null_mut(),
                    wk.d.cast(),
                    wk_f16,
                    d_model,
                    kv_out,
                    ptr::null_mut(),
                );
            }
        }
        if wv.qtype == 12 || wv.qtype == 14 {
            wv_f16 = hip_alloc::<u16>((d_model * kv_out) as usize, &mut allocs)?;
            if wv.qtype == 12 {
                let _ = (df_ffi.dequant_q4k_f16)(
                    ptr::null_mut(),
                    wv.d.cast(),
                    wv_f16,
                    d_model,
                    kv_out,
                    ptr::null_mut(),
                );
            } else {
                let _ = (df_ffi.dequant_q6k_f16)(
                    ptr::null_mut(),
                    wv.d.cast(),
                    wv_f16,
                    d_model,
                    kv_out,
                    ptr::null_mut(),
                );
            }
        }
        *slot = DfLayer {
            norm_q: load_f32(
                &format!("{p}attn_norm.weight"),
                d_model as usize,
                &mut allocs,
            )?,
            w_dyn: load_mat(
                &format!("{p}attn_conv_proj.weight"),
                d_model,
                dyn_out,
                &mut allocs,
            )?,
            conv_base: load_f32(
                &format!("{p}attn_conv_base"),
                (d_model * 4) as usize,
                &mut allocs,
            )?,
            wq: load_mat(&format!("{p}attn_q.weight"), d_model, q_out, &mut allocs)?,
            wk,
            wv,
            wk_f16,
            wv_f16,
            q_norm: load_f32(
                &format!("{p}attn_q_norm.weight"),
                head_dim as usize,
                &mut allocs,
            )?,
            k_norm: load_f32(
                &format!("{p}attn_k_norm.weight"),
                head_dim as usize,
                &mut allocs,
            )?,
            wo: load_mat(
                &format!("{p}attn_output.weight"),
                q_out,
                d_model,
                &mut allocs,
            )?,
            norm_ffn: load_f32(
                &format!("{p}ffn_norm.weight"),
                d_model as usize,
                &mut allocs,
            )?,
            w_ffn_dyn: load_mat(
                &format!("{p}ffn_conv_proj.weight"),
                d_model,
                dyn_out,
                &mut allocs,
            )?,
            ffn_conv_base: load_f32(
                &format!("{p}ffn_conv_base"),
                (d_model * 4) as usize,
                &mut allocs,
            )?,
            w_gate: load_mat(&format!("{p}ffn_gate.weight"), d_model, d_ff, &mut allocs)?,
            w_up: load_mat(&format!("{p}ffn_up.weight"), d_model, d_ff, &mut allocs)?,
            w_down: load_mat(&format!("{p}ffn_down.weight"), d_ff, d_model, &mut allocs)?,
        };
    }
    let _ = hipStreamSynchronize(ptr::null_mut());

    // Ring length: power of 2 >= window + 2 * block_size + 64
    let mut ring_len = 1i32;
    while ring_len < window + 2 * block_size + 64 {
        ring_len <<= 1;
    }

    let mut ver_tap = [ptr::null_mut(); K_TAPS];
    let mut pf_tap = [ptr::null_mut(); K_TAPS];
    let mut inj_tap = [ptr::null_mut(); K_TAPS];
    let mut ctx_part = [ptr::null_mut(); K_TAPS];
    let max_inj_rows: i32 = K_VER_TAP_CAP as i32;
    for j in 0..K_TAPS {
        ver_tap[j] = hip_alloc::<f32>(K_VER_TAP_CAP * d_model as usize, &mut allocs)?;
        pf_tap[j] = hip_alloc::<f32>(K_PF_TAP_CAP * d_model as usize, &mut allocs)?;
        inj_tap[j] = hip_alloc::<f32>(K_VER_TAP_CAP * d_model as usize, &mut allocs)?;
        ctx_part[j] = hip_alloc::<f32>((max_inj_rows * d_model) as usize, &mut allocs)?;
    }
    let ctx_vec = hip_alloc::<f32>((max_inj_rows * d_model) as usize, &mut allocs)?;
    let mut k_inj = [ptr::null_mut(); K_LAYERS];
    let mut v_inj = [ptr::null_mut(); K_LAYERS];
    for l in 0..K_LAYERS {
        k_inj[l] = hip_alloc::<f32>((max_inj_rows * kv_out) as usize, &mut allocs)?;
        v_inj[l] = hip_alloc::<f32>((max_inj_rows * kv_out) as usize, &mut allocs)?;
    }

    // Prefill FP16 WMMA injection scratch
    let pf_x_f16 = hip_alloc::<u16>(K_PF_TAP_CAP * d_model as usize, &mut allocs)?;
    let pf_ctx_f32 = hip_alloc::<f32>(K_PF_TAP_CAP * d_model as usize, &mut allocs)?;
    let pf_k_f32 = hip_alloc::<f32>(K_PF_TAP_CAP * kv_out as usize, &mut allocs)?;
    let pf_v_f32 = hip_alloc::<f32>(K_PF_TAP_CAP * kv_out as usize, &mut allocs)?;

    let b = block_size as usize;
    let max_solo_b = if burst_b16_mode > 0 {
        block_size.max(16)
    } else {
        block_size
    };
    let max_solo_bu = max_solo_b as usize;
    let mb = (K_MAX_BATCH * b).max(max_solo_bu); // 32 rows max per batched pass
    let max_r = (max_inj_rows as usize).max(mb);
    let max_k = (K_TAPS * d_model as usize).max(d_ff as usize);
    let q8_row = (max_k / 32) * 36;
    let q8_row_bytes_e = (d_model as usize / 32) * 36;

    let x = hip_alloc::<f32>(mb * d_model as usize, &mut allocs)?;
    let h_q = hip_alloc::<f32>(mb * d_model as usize, &mut allocs)?;
    let x_q8 = hip_alloc::<u8>(max_r * q8_row, &mut allocs)?;
    let h_x_q8 = hip_alloc::<u8>(
        (K_MAX_BATCH * (b - 1)).max(max_solo_bu - 1) * q8_row_bytes_e,
        &mut allocs,
    )?;
    let dyn_w = hip_alloc::<f32>(mb * dyn_out as usize, &mut allocs)?;
    let dyn_f = hip_alloc::<f32>(mb * dyn_out as usize, &mut allocs)?;
    let conv_out = hip_alloc::<f32>(mb * d_model as usize, &mut allocs)?;
    let q = hip_alloc::<f32>(mb * q_out as usize, &mut allocs)?;
    let k = hip_alloc::<f32>(max_r * kv_out as usize, &mut allocs)?;
    let v = hip_alloc::<f32>(max_r * kv_out as usize, &mut allocs)?;
    let att_part_n = (df_ffi.attn_scratch_rows)(n_heads, head_dim, window, max_solo_b);
    let att_part = hip_alloc::<f32>(att_part_n, &mut allocs)?;
    let att = hip_alloc::<f32>(mb * q_out as usize, &mut allocs)?;
    let ffn_out = hip_alloc::<f32>(mb * d_model as usize, &mut allocs)?;
    let g_buf = hip_alloc::<f32>(mb * d_ff as usize, &mut allocs)?;
    let u_buf = hip_alloc::<f32>(mb * d_ff as usize, &mut allocs)?;
    let s_buf = hip_alloc::<f32>(mb * d_ff as usize, &mut allocs)?;
    let trans_gate = hip_alloc::<f32>(mb * 256, &mut allocs)?;
    let top16_part_v = hip_alloc::<f32>(
        (K_MAX_BATCH * (b - 1)).max(max_solo_bu - 1) * 64 * 32,
        &mut allocs,
    )?;
    let top16_part_i = hip_alloc::<i32>(
        (K_MAX_BATCH * (b - 1)).max(max_solo_bu - 1) * 64 * 32,
        &mut allocs,
    )?;
    let cand_id = hip_alloc::<i32>(mb * 16, &mut allocs)?;
    let cand_u = hip_alloc::<f32>(mb * 16, &mut allocs)?;
    let q_prop = hip_alloc::<f32>(max_solo_bu * 16, &mut allocs)?;
    let chain_sc = hip_alloc::<f32>(mb, &mut allocs)?;
    let block_tok = hip_alloc::<i32>(mb, &mut allocs)?;
    let anchor_d = hip_alloc::<i32>(K_MAX_BATCH, &mut allocs)?;
    let pos_d = hip_alloc::<i32>(K_MAX_BATCH, &mut allocs)?;
    let inj_pos_d = hip_alloc::<i32>(8, &mut allocs)?;
    let out_d = hip_alloc::<i32>(mb, &mut allocs)?;
    let tau_d = hip_alloc::<f32>(1, &mut allocs)?;
    let seed_d = hip_alloc::<u32>(1, &mut allocs)?;
    let ctr_d = hip_alloc::<u32>(1, &mut allocs)?;

    let h_out = hip_alloc_host::<i32>(mb, &mut host_allocs)?;
    let h_sc = hip_alloc_host::<f32>(mb, &mut host_allocs)?;
    let h_cand = hip_alloc_host::<i32>(max_solo_bu * 16, &mut host_allocs)?;
    let h_qprop = hip_alloc_host::<f32>(max_solo_bu * 16, &mut host_allocs)?;
    let h_anchor = hip_alloc_host::<i32>(K_MAX_BATCH, &mut host_allocs)?;
    let h_pos = hip_alloc_host::<i32>(K_MAX_BATCH, &mut host_allocs)?;
    let h_inj_pos = hip_alloc_host::<i32>(8, &mut host_allocs)?;
    let h_tau = hip_alloc_host::<f32>(1, &mut host_allocs)?;
    let h_seed = hip_alloc_host::<u32>(1, &mut host_allocs)?;
    let h_ctr = hip_alloc_host::<u32>(1, &mut host_allocs)?;

    let mut copy_stream: hipStream_t = ptr::null_mut();
    let _ = hipStreamCreateWithFlags(&mut copy_stream, hipStreamNonBlocking);

    Ok(Q4DFlash {
        df: df_ffi,
        p4,
        d_model,
        d_ff,
        n_heads,
        n_kv,
        head_dim,
        block_size,
        conv_group,
        window,
        ring_len,
        rope_theta,
        rms_eps,
        causal,
        mask_token_id,
        target_layers,
        batch_min_p,
        use_q2_head,
        use_prefix,
        use_policy,
        burst_b16_mode,
        burst_b16_thresh,
        burst_stats,
        q2_head: ptr::null_mut(),
        q2_src_head: ptr::null(),
        q2_src_type: 0,
        q2_n_vocab: 0,
        fc_full,
        tap_proj,
        tap_proj_f16,
        tap_norm,
        out_norm,
        sel_hidden,
        trans_pred,
        trans_succ,
        layers,
        ver_tap,
        pf_tap,
        inj_tap,
        pf_tap_rows: 0,
        pf_x_f16,
        pf_ctx_f32,
        pf_k_f32,
        pf_v_f32,
        max_inj_rows,
        q8_row_bytes_e,
        ctx_part,
        ctx_vec,
        k_inj,
        v_inj,
        x,
        h_q,
        x_q8,
        h_x_q8,
        dyn_w,
        dyn_f,
        conv_out,
        q,
        k,
        v,
        att_part,
        att,
        ffn_out,
        g_buf,
        u_buf,
        s_buf,
        trans_gate,
        logits: ptr::null_mut(),
        logits_cap: 0,
        top16_part_v,
        top16_part_i,
        top16_gk_cap: K_MAX_BATCH * (b - 1) * 64 * 32,
        cand_id,
        cand_u,
        q_prop,
        chain_sc,
        block_tok,
        anchor_d,
        pos_d,
        inj_pos_d,
        out_d,
        tau_d,
        seed_d,
        ctr_d,
        h_out,
        h_sc,
        h_cand,
        h_qprop,
        h_anchor,
        h_pos,
        h_inj_pos,
        h_tau,
        h_seed,
        h_ctr,
        sessions: HashMap::new(),
        exact_ring: None,
        batch_graphs: HashMap::new(),
        copy_stream,
        allocs,
        host_allocs,
    })
}

impl Q4DFlash {
    unsafe fn copy_sync(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: hipMemcpyKind,
        stream: *mut c_void,
    ) -> hipError_t {
        if bytes == 0 {
            return hipSuccess;
        }
        let s = if !stream.is_null() {
            stream as hipStream_t
        } else {
            self.copy_stream
        };
        if !s.is_null() {
            let rc = hipMemcpyAsync(dst, src, bytes, kind, s);
            if rc != hipSuccess {
                return rc;
            }
            return hipStreamSynchronize(s);
        }
        hipMemcpy(dst, src, bytes, kind)
    }
    unsafe fn ensure_logits(&mut self, rows: usize, nv: usize) -> Result<(), String> {
        let cap_rows = (K_MAX_BATCH * (self.block_size as usize - 1)).max(rows);
        let need_gk = cap_rows * nv.div_ceil(32);
        if self.top16_gk_cap < need_gk {
            self.top16_part_i = hip_alloc::<i32>(need_gk, &mut self.allocs)?;
            self.top16_gk_cap = need_gk;
        }
        let need = rows * nv;
        if self.logits_cap >= need && !self.logits.is_null() {
            return Ok(());
        }
        // Allocate enough for K_MAX_BATCH * (block_size - 1) rows once to avoid re-allocating.
        let cap = cap_rows * nv;
        self.logits = hip_alloc::<f32>(cap, &mut self.allocs)?;
        self.logits_cap = cap;
        Ok(())
    }

    unsafe fn ensure_session(&mut self, key: usize) -> Result<(), String> {
        if self.sessions.contains_key(&key) {
            return Ok(());
        }
        let kv_width = (self.n_kv * self.head_dim) as usize;
        let ring_elems = (self.ring_len as usize) * kv_width;
        let mut allocs = AllocLedger::default();
        let mut k_ring = [ptr::null_mut(); K_LAYERS];
        let mut v_ring = [ptr::null_mut(); K_LAYERS];
        for l in 0..K_LAYERS {
            k_ring[l] = hip_alloc::<u16>(ring_elems, &mut allocs)?;
            v_ring[l] = hip_alloc::<u16>(ring_elems, &mut allocs)?;
        }
        self.sessions.insert(
            key,
            SessionState {
                k_ring,
                v_ring,
                draft_graph_greedy: ptr::null_mut(),
                draft_graph_greedy_sub: ptr::null_mut(),
                draft_graph_samp: ptr::null_mut(),
                draft_graph_samp_sub: ptr::null_mut(),
                draft_graph_greedy_b16: ptr::null_mut(),
                draft_graph_greedy_sub_b16: ptr::null_mut(),
                draft_graph_samp_b16: ptr::null_mut(),
                draft_graph_samp_sub_b16: ptr::null_mut(),
                inj_graphs: [ptr::null_mut(); 17],
                graph_head: ptr::null(),
                graph_stream: ptr::null_mut(),
                recent_misses: 0,
                tau: 0.0,
                seed: 0,
                ctr: 0,
                policy: Dflash2Policy::new(false),
                burst_b8_rounds: 0,
                burst_b16_rounds: 0,
                burst_pos_offered: [0; 15],
                burst_pos_accepted: [0; 15],
                burst_last_n: 0,
                ring_valid_start: 0,
                ring_valid_end: 0,
                last_stream: ptr::null_mut(),
                allocs,
            },
        );
        Ok(())
    }

    /// Resolve the full target output head and build the draft-only 2-bit shortlist copy once
    /// (166.9 MiB for 248320 x 2048). Returns `(head_ptr, head_type, n_vocab, dvocab, exact_head, exact_type)`.
    unsafe fn resolve_head(
        &mut self,
        mtp_ptr: *mut c_void,
        stream: *mut c_void,
    ) -> Result<(*const c_void, i32, i64, *const i32, *const c_void, i32), String> {
        if self.use_q2_head {
            let mut full_ptr: *const c_void = ptr::null();
            let mut full_type: c_int = 0;
            let mut full_nv: i64 = 0;
            if (self.df.mtp_full_head_info)(mtp_ptr, &mut full_ptr, &mut full_type, &mut full_nv)
                == 0
                && !full_ptr.is_null()
                && full_nv > 0
                && matches!(full_type, 14 | 8 | 12 | 2)
                && (self.d_model & 255) == 0
            {
                if self.q2_head.is_null()
                    || self.q2_src_head != full_ptr
                    || self.q2_n_vocab != full_nv
                {
                    let nblk = (self.d_model as usize) >> 8;
                    let padded_nv = ((full_nv as usize) + 15) & !15;
                    let bytes = padded_nv * nblk * 84;
                    let dst = hip_alloc::<u8>(bytes, &mut self.allocs)?;
                    let _ = hip_sys::hipMemsetAsync(
                        dst.cast::<c_void>(),
                        0,
                        bytes,
                        stream as hipStream_t,
                    );
                    let _ = (self.df.quant_head_q2)(
                        ptr::null_mut(),
                        full_ptr,
                        full_type,
                        dst.cast::<c_void>(),
                        self.d_model,
                        full_nv as i32,
                        stream,
                    );
                    let _ = hipStreamSynchronize(stream as hipStream_t);
                    self.q2_head = dst;
                    self.q2_src_head = full_ptr;
                    self.q2_src_type = full_type;
                    self.q2_n_vocab = full_nv;
                    eprintln!(
                        "talus-qwen4exp: DFlash2 built {full_nv}-token Q2 shortlist head ({:.1} MiB) + exact type-{full_type} top-32 rescore",
                        bytes as f64 / (1024.0 * 1024.0),
                    );
                }
                return Ok((
                    self.q2_head.cast::<c_void>(),
                    -2, // sentinel: use gemv_q2_head
                    self.q2_n_vocab,
                    ptr::null(),
                    self.q2_src_head,
                    self.q2_src_type,
                ));
            }
        }
        let mut head_ptr: *const c_void = ptr::null();
        let mut head_type: c_int = 0;
        let mut n_vocab: i64 = 0;
        let mut dvocab: *const i32 = ptr::null();
        if (self.df.mtp_head_info)(
            mtp_ptr,
            &mut head_ptr,
            &mut head_type,
            &mut n_vocab,
            &mut dvocab,
        ) != 0
            || head_ptr.is_null()
            || n_vocab <= 0
        {
            return Err("dflash: mtp_head_info failed".into());
        }
        Ok((head_ptr, head_type, n_vocab, dvocab, ptr::null(), 0))
    }

    unsafe fn mm_preq8(&self, w: &Mat, out: *mut f32, ncols: i32, stream: *mut c_void) {
        self.mm_preq8_buf(w, self.x_q8, out, ncols, stream);
    }

    unsafe fn mm_preq8_buf(
        &self,
        w: &Mat,
        xq: *const u8,
        out: *mut f32,
        ncols: i32,
        stream: *mut c_void,
    ) {
        if !w.d_tiled.is_null()
            && (1..=32).contains(&ncols)
            && (w.qtype == 12 || w.qtype == 14)
            && (w.n_in & 255) == 0
        {
            let wp = [w.d_tiled as *const c_void];
            let yp = [out];
            let ms = [w.n_out];
            if (self.df.gemv_tiled_multi)(
                ptr::null_mut(),
                w.qtype,
                1,
                wp.as_ptr(),
                yp.as_ptr(),
                ms.as_ptr(),
                xq.cast::<c_void>(),
                w.n_in,
                ncols,
                stream,
            ) != 0
            {
                return;
            }
        }
        if (4..=32).contains(&ncols)
            && (w.qtype == 12 || w.qtype == 14)
            && (w.n_in & 255) == 0
            && (self.df.gemv_kq_multi)(
                ptr::null_mut(),
                w.qtype,
                w.d.cast::<c_void>(),
                xq.cast::<c_void>(),
                out,
                w.n_in,
                w.n_out,
                ncols,
                stream,
            ) != 0
        {
            return;
        }
        let _ = (self.p4.g_mmvq)(
            w.qtype,
            w.d.cast::<c_void>(),
            xq.cast::<c_void>(),
            out,
            w.n_in,
            w.n_out,
            ncols,
            stream,
        );
    }

    /// Launch up to 8 tiled matrices of the same qtype & n_in sharing `self.x_q8` in one kernel launch.
    unsafe fn mm_tiled_set(
        &self,
        mats: &[&Mat],
        outs: &[*mut f32],
        ncols: i32,
        stream: *mut c_void,
    ) {
        debug_assert_eq!(mats.len(), outs.len());
        if mats.is_empty() {
            return;
        }
        let qt = mats[0].qtype;
        let n_in = mats[0].n_in;
        let all_tiled = mats.len() <= 8
            && (1..=32).contains(&ncols)
            && (qt == 12 || qt == 14)
            && (n_in & 255) == 0
            && mats
                .iter()
                .all(|m| !m.d_tiled.is_null() && m.qtype == qt && m.n_in == n_in);
        if all_tiled {
            let mut wp = [ptr::null::<c_void>(); 8];
            let mut yp = [ptr::null_mut::<f32>(); 8];
            let mut ms = [0i32; 8];
            for (i, (&m, &y)) in mats.iter().zip(outs.iter()).enumerate() {
                wp[i] = m.d_tiled.cast::<c_void>();
                yp[i] = y;
                ms[i] = m.n_out;
            }
            if (self.df.gemv_tiled_multi)(
                ptr::null_mut(),
                qt,
                mats.len() as i32,
                wp.as_ptr(),
                yp.as_ptr(),
                ms.as_ptr(),
                self.x_q8.cast::<c_void>(),
                n_in,
                ncols,
                stream,
            ) != 0
            {
                return;
            }
        }
        for (&m, &y) in mats.iter().zip(outs.iter()) {
            self.mm_preq8(m, y, ncols, stream);
        }
    }

    unsafe fn mm(&self, w: &Mat, x: *const f32, out: *mut f32, ncols: i32, stream: *mut c_void) {
        let _ = (self.p4.g_quantize_q8_1)(x, self.x_q8.cast::<c_void>(), w.n_in, ncols, stream);
        self.mm_preq8(w, out, ncols, stream);
    }

    /// Inject `count` tapped rows starting at `tap_row0` into session `key`'s KV ring
    /// at positions `pos0 .. pos0 + count - 1`. Uses fast FP16 WMMA GEMM for wide prefill chunks.
    unsafe fn inject_from(
        &mut self,
        key: usize,
        use_pf_tap: bool,
        tap_row0: usize,
        count: i32,
        pos0: i64,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if count <= 0 {
            return Ok(());
        }
        self.inject_from_inner(key, use_pf_tap, tap_row0, count, pos0, stream)?;
        let ring_len = self.ring_len as i64;
        if let Some(ss) = self.sessions.get_mut(&key) {
            ss.note_written(pos0, count as i64, ring_len, stream);
        }
        Ok(())
    }

    unsafe fn inject_from_inner(
        &mut self,
        key: usize,
        use_pf_tap: bool,
        tap_row0: usize,
        count: i32,
        pos0: i64,
        stream: *mut c_void,
    ) -> Result<(), String> {
        self.ensure_session(key)?;
        let k_ring = self.sessions[&key].k_ring;
        let v_ring = self.sessions[&key].v_ring;
        let e = self.d_model;
        let kv = self.n_kv * self.head_dim;

        // Fast FP16 WMMA path for wide prefill injections (> 32 rows); 1..32 rows use 1-pass Q4_K/Q6_K WMMA.
        let all_f16_ready = self.tap_proj_f16.iter().all(|p| !p.is_null())
            && self
                .layers
                .iter()
                .all(|l| !l.wk_f16.is_null() && !l.wv_f16.is_null());
        if count > 32 && (count as usize) <= K_PF_TAP_CAP && all_f16_ready {
            let _ = (self.df.set_i32)(ptr::null_mut(), self.pos_d, pos0 as i32, stream);
            for j in 0..K_TAPS {
                let base = if use_pf_tap {
                    self.pf_tap[j]
                } else {
                    self.ver_tap[j]
                };
                let src = base.add(tap_row0 * e as usize);
                let beta = if j == 0 { 0.0f32 } else { 1.0f32 };
                let _ = (self.df.gemm_f16)(
                    ptr::null_mut(),
                    src,
                    self.pf_x_f16,
                    self.tap_proj_f16[j],
                    self.pf_ctx_f32,
                    count,
                    e,
                    e,
                    beta,
                    stream,
                );
            }
            let _ = (self.df.rms_rows)(
                ptr::null_mut(),
                self.pf_ctx_f32,
                self.tap_norm,
                self.pf_ctx_f32,
                e,
                count,
                self.rms_eps,
                stream,
            );
            for l in 0..K_LAYERS {
                let lay = &self.layers[l];
                let x_in = if l == 0 { self.pf_ctx_f32 } else { ptr::null() };
                let _ = (self.df.gemm_f16)(
                    ptr::null_mut(),
                    x_in,
                    self.pf_x_f16,
                    lay.wk_f16,
                    self.pf_k_f32,
                    count,
                    kv,
                    e,
                    0.0,
                    stream,
                );
                let _ = (self.df.gemm_f16)(
                    ptr::null_mut(),
                    ptr::null(),
                    self.pf_x_f16,
                    lay.wv_f16,
                    self.pf_v_f32,
                    count,
                    kv,
                    e,
                    0.0,
                    stream,
                );
                let _ = (self.df.qk_norm_rope)(
                    ptr::null_mut(),
                    self.pf_k_f32,
                    lay.k_norm,
                    self.n_kv,
                    self.head_dim,
                    count,
                    self.pos_d,
                    self.rope_theta,
                    self.rms_eps,
                    stream,
                );
                let _ = (self.df.kv_store_f16)(
                    ptr::null_mut(),
                    self.pf_k_f32,
                    self.pf_v_f32,
                    k_ring[l].cast::<c_void>(),
                    v_ring[l].cast::<c_void>(),
                    kv,
                    kv,
                    count,
                    self.pos_d,
                    self.ring_len,
                    stream,
                );
            }
            return Ok(());
        }

        // Small-row Q8_1 MMVQ path (1..32 rows during decode steps).
        // For solo verify-tap injections (tap_row0 == 0, count in 1..=16), capture and replay a HIP graph.
        if !use_pf_tap && tap_row0 == 0 && (1..=16).contains(&count) {
            let cs = stream as hipStream_t;
            *self.h_inj_pos = pos0 as i32;
            let _ = hipMemcpyAsync(
                self.inj_pos_d.cast::<c_void>(),
                self.h_inj_pos.cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                cs,
            );
            let idx = count as usize;
            let existing = {
                let ss = &self.sessions[&key];
                if ss.graph_stream == stream {
                    ss.inj_graphs[idx]
                } else {
                    ptr::null_mut()
                }
            };
            if !existing.is_null() {
                let rc = hipGraphLaunch(existing, cs);
                if rc != hipSuccess {
                    return Err(format!("dflash inject: hipGraphLaunch failed ({rc:?})"));
                }
                return Ok(());
            }
            let record_inj = |this: &Q4DFlash| {
                if !this.fc_full.d_tiled.is_null() {
                    let taps: [*const f32; K_TAPS] = [
                        this.ver_tap[0],
                        this.ver_tap[1],
                        this.ver_tap[2],
                        this.ver_tap[3],
                        this.ver_tap[4],
                    ];
                    let _ = (this.df.quant_taps5_q8)(
                        ptr::null_mut(),
                        taps.as_ptr(),
                        this.x_q8.cast::<c_void>(),
                        e,
                        count,
                        stream,
                    );
                    this.mm_preq8(&this.fc_full, this.ctx_vec, count, stream);
                    let _ = (this.df.rms_rows_q8)(
                        ptr::null_mut(),
                        this.ctx_vec,
                        this.tap_norm,
                        this.ctx_vec,
                        this.x_q8.cast::<c_void>(),
                        e,
                        count,
                        this.rms_eps,
                        stream,
                    );
                    let mut q4_m: Vec<&Mat> = Vec::with_capacity(2 * K_LAYERS);
                    let mut q4_y: Vec<*mut f32> = Vec::with_capacity(2 * K_LAYERS);
                    let mut q6_m: Vec<&Mat> = Vec::with_capacity(2 * K_LAYERS);
                    let mut q6_y: Vec<*mut f32> = Vec::with_capacity(2 * K_LAYERS);
                    for l in 0..K_LAYERS {
                        let lay = &this.layers[l];
                        if lay.wk.qtype == 12 {
                            q4_m.push(&lay.wk);
                            q4_y.push(this.k_inj[l]);
                        } else if lay.wk.qtype == 14 {
                            q6_m.push(&lay.wk);
                            q6_y.push(this.k_inj[l]);
                        } else {
                            this.mm_preq8(&lay.wk, this.k_inj[l], count, stream);
                        }
                        if lay.wv.qtype == 12 {
                            q4_m.push(&lay.wv);
                            q4_y.push(this.v_inj[l]);
                        } else if lay.wv.qtype == 14 {
                            q6_m.push(&lay.wv);
                            q6_y.push(this.v_inj[l]);
                        } else {
                            this.mm_preq8(&lay.wv, this.v_inj[l], count, stream);
                        }
                    }
                    let mut i = 0;
                    while i < q4_m.len() {
                        let end = (i + 8).min(q4_m.len());
                        this.mm_tiled_set(&q4_m[i..end], &q4_y[i..end], count, stream);
                        i = end;
                    }
                    let mut i = 0;
                    while i < q6_m.len() {
                        let end = (i + 8).min(q6_m.len());
                        this.mm_tiled_set(&q6_m[i..end], &q6_y[i..end], count, stream);
                        i = end;
                    }
                    let mut v_ptrs = [ptr::null::<f32>(); K_LAYERS];
                    let mut kn_ptrs = [ptr::null::<f32>(); K_LAYERS];
                    let mut kr_ptrs = [ptr::null_mut::<c_void>(); K_LAYERS];
                    let mut vr_ptrs = [ptr::null_mut::<c_void>(); K_LAYERS];
                    for l in 0..K_LAYERS {
                        v_ptrs[l] = this.v_inj[l] as *const f32;
                        kn_ptrs[l] = this.layers[l].k_norm as *const f32;
                        kr_ptrs[l] = k_ring[l].cast::<c_void>();
                        vr_ptrs[l] = v_ring[l].cast::<c_void>();
                    }
                    let _ = (this.df.inject_kv_scatter_f16)(
                        ptr::null_mut(),
                        K_LAYERS as i32,
                        this.k_inj.as_ptr(),
                        v_ptrs.as_ptr(),
                        kn_ptrs.as_ptr(),
                        kr_ptrs.as_ptr(),
                        vr_ptrs.as_ptr(),
                        this.n_kv,
                        this.head_dim,
                        count,
                        this.inj_pos_d,
                        this.ring_len,
                        this.rope_theta,
                        this.rms_eps,
                        stream,
                    );
                    return;
                }
                for j in 0..K_TAPS {
                    this.mm(
                        &this.tap_proj[j],
                        this.ver_tap[j],
                        this.ctx_part[j],
                        count,
                        stream,
                    );
                }
                let ys: [*const f32; K_TAPS] = [
                    this.ctx_part[0],
                    this.ctx_part[1],
                    this.ctx_part[2],
                    this.ctx_part[3],
                    this.ctx_part[4],
                ];
                let _ = (this.df.sum5_rms_q8)(
                    ptr::null_mut(),
                    ys.as_ptr(),
                    this.tap_norm,
                    this.ctx_vec,
                    this.x_q8.cast::<c_void>(),
                    e,
                    count,
                    this.rms_eps,
                    stream,
                );
                for l in 0..K_LAYERS {
                    let lay = &this.layers[l];
                    this.mm_preq8(&lay.wk, this.k, count, stream);
                    this.mm_preq8(&lay.wv, this.v, count, stream);
                    let _ = (this.df.qk_norm_rope)(
                        ptr::null_mut(),
                        this.k,
                        lay.k_norm,
                        this.n_kv,
                        this.head_dim,
                        count,
                        this.inj_pos_d,
                        this.rope_theta,
                        this.rms_eps,
                        stream,
                    );
                    let _ = (this.df.kv_store_f16)(
                        ptr::null_mut(),
                        this.k,
                        this.v,
                        k_ring[l].cast::<c_void>(),
                        v_ring[l].cast::<c_void>(),
                        kv,
                        kv,
                        count,
                        this.inj_pos_d,
                        this.ring_len,
                        stream,
                    );
                }
            };
            // Warm up eagerly once, then capture into inj_graphs[idx].
            record_inj(self);
            if hipStreamBeginCapture(cs, hipStreamCaptureMode::hipStreamCaptureModeThreadLocal)
                == hipSuccess
            {
                record_inj(self);
                let mut g: hipGraph_t = ptr::null_mut();
                let ce = hipStreamEndCapture(cs, &mut g);
                if ce == hipSuccess && !g.is_null() {
                    let mut exec: hipGraphExec_t = ptr::null_mut();
                    let ie = hipGraphInstantiate(&mut exec, g, ptr::null_mut(), ptr::null_mut(), 0);
                    let _ = hipGraphDestroy(g);
                    if ie == hipSuccess && !exec.is_null() {
                        let ss = self.sessions.get_mut(&key).unwrap();
                        if ss.graph_stream == stream {
                            if !ss.inj_graphs[idx].is_null() {
                                let _ = hipGraphExecDestroy(ss.inj_graphs[idx]);
                            }
                            ss.inj_graphs[idx] = exec;
                        } else {
                            let _ = hipGraphExecDestroy(exec);
                        }
                    }
                } else if !g.is_null() {
                    let _ = hipGraphDestroy(g);
                }
            }
            return Ok(());
        }

        let step = self
            .max_inj_rows
            .min(self.ring_len - 2 * self.block_size)
            .max(1);
        let mut done = 0i32;
        while done < count {
            let n = (count - done).min(step);
            let r0 = tap_row0 + done as usize;
            let _ = (self.df.set_i32)(
                ptr::null_mut(),
                self.pos_d,
                (pos0 + done as i64) as i32,
                stream,
            );

            for j in 0..K_TAPS {
                let base = if use_pf_tap {
                    self.pf_tap[j]
                } else {
                    self.ver_tap[j]
                };
                let src = base.add(r0 * e as usize);
                self.mm(&self.tap_proj[j], src, self.ctx_part[j], n, stream);
            }
            let ys: [*const f32; K_TAPS] = [
                self.ctx_part[0],
                self.ctx_part[1],
                self.ctx_part[2],
                self.ctx_part[3],
                self.ctx_part[4],
            ];
            let _ = (self.df.sum5_rms_q8)(
                ptr::null_mut(),
                ys.as_ptr(),
                self.tap_norm,
                self.ctx_vec,
                self.x_q8.cast::<c_void>(),
                e,
                n,
                self.rms_eps,
                stream,
            );
            for l in 0..K_LAYERS {
                let lay = &self.layers[l];
                self.mm_preq8(&lay.wk, self.k, n, stream);
                self.mm_preq8(&lay.wv, self.v, n, stream);
                let _ = (self.df.qk_norm_rope)(
                    ptr::null_mut(),
                    self.k,
                    lay.k_norm,
                    self.n_kv,
                    self.head_dim,
                    n,
                    self.pos_d,
                    self.rope_theta,
                    self.rms_eps,
                    stream,
                );
                let _ = (self.df.kv_store_f16)(
                    ptr::null_mut(),
                    self.k,
                    self.v,
                    k_ring[l].cast::<c_void>(),
                    v_ring[l].cast::<c_void>(),
                    kv,
                    kv,
                    n,
                    self.pos_d,
                    self.ring_len,
                    stream,
                );
            }
            done += n;
        }
        Ok(())
    }

    /// Batched verify-tap injection across multiple slots: packs all slots' accepted rows into
    /// contiguous `inj_tap[0..5]`, runs ONE pass over `tap_proj[0..5]` + `sum5_rms_q8` + `wk`/`wv`
    /// per layer (1 weight read instead of `reqs.len()` weight reads), then scatters `qk_norm_rope`
    /// + `kv_store` per slot.
    unsafe fn inject_from_batch(
        &mut self,
        items: &[(usize, usize, i32, i64)], // (session_key, tap_row0, keep, pos0)
        stream: *mut c_void,
    ) -> Result<(), String> {
        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 {
            let (key, row0, keep, pos0) = items[0];
            return self.inject_from(key, false, row0, keep, pos0, stream);
        }
        let total_keep: i32 = items.iter().map(|x| x.2).sum();
        if total_keep <= 0 || total_keep > self.max_inj_rows || items.len() > 8 {
            for &(key, row0, keep, pos0) in items {
                self.inject_from(key, false, row0, keep, pos0, stream)?;
            }
            return Ok(());
        }
        let cs = stream as hipStream_t;
        let e = self.d_model as usize;
        let kv = self.n_kv * self.head_dim;
        let kvu = kv as usize;

        let mut k_rings = [[ptr::null_mut(); K_LAYERS]; 8];
        let mut v_rings = [[ptr::null_mut(); K_LAYERS]; 8];
        let mut offsets = [0usize; 8];
        let mut off = 0usize;
        for (i, &(key, row0, keep, pos0)) in items.iter().enumerate() {
            self.ensure_session(key)?;
            k_rings[i] = self.sessions[&key].k_ring;
            v_rings[i] = self.sessions[&key].v_ring;
            offsets[i] = off;
            *self.h_inj_pos.add(i) = pos0 as i32;
            let bytes = (keep as usize) * e * 4;
            for j in 0..K_TAPS {
                let _ = hipMemcpyAsync(
                    self.inj_tap[j].add(off * e).cast::<c_void>(),
                    self.ver_tap[j].add(row0 * e).cast::<c_void>(),
                    bytes,
                    hipMemcpyDeviceToDevice,
                    cs,
                );
            }
            off += keep as usize;
        }
        let _ = hipMemcpyAsync(
            self.inj_pos_d.cast::<c_void>(),
            self.h_inj_pos.cast::<c_void>(),
            items.len() * 4,
            hipMemcpyHostToDevice,
            cs,
        );

        for j in 0..K_TAPS {
            self.mm(
                &self.tap_proj[j],
                self.inj_tap[j],
                self.ctx_part[j],
                total_keep,
                stream,
            );
        }
        let ys: [*const f32; K_TAPS] = [
            self.ctx_part[0],
            self.ctx_part[1],
            self.ctx_part[2],
            self.ctx_part[3],
            self.ctx_part[4],
        ];
        let _ = (self.df.sum5_rms_q8)(
            ptr::null_mut(),
            ys.as_ptr(),
            self.tap_norm,
            self.ctx_vec,
            self.x_q8.cast::<c_void>(),
            self.d_model,
            total_keep,
            self.rms_eps,
            stream,
        );
        for l in 0..K_LAYERS {
            let lay = &self.layers[l];
            self.mm_preq8(&lay.wk, self.k, total_keep, stream);
            self.mm_preq8(&lay.wv, self.v, total_keep, stream);
            for (i, &(_, _, keep, _)) in items.iter().enumerate() {
                let ki = self.k.add(offsets[i] * kvu);
                let vi = self.v.add(offsets[i] * kvu);
                let pos_i = self.inj_pos_d.add(i);
                let _ = (self.df.qk_norm_rope)(
                    ptr::null_mut(),
                    ki,
                    lay.k_norm,
                    self.n_kv,
                    self.head_dim,
                    keep,
                    pos_i,
                    self.rope_theta,
                    self.rms_eps,
                    stream,
                );
                let _ = (self.df.kv_store_f16)(
                    ptr::null_mut(),
                    ki,
                    vi,
                    k_rings[i][l].cast::<c_void>(),
                    v_rings[i][l].cast::<c_void>(),
                    kv,
                    kv,
                    keep,
                    pos_i,
                    self.ring_len,
                    stream,
                );
            }
        }
        let ring_len = self.ring_len as i64;
        for &(key, _, keep, pos0) in items {
            if let Some(ss) = self.sessions.get_mut(&key) {
                ss.note_written(pos0, keep as i64, ring_len, stream);
            }
        }
        Ok(())
    }

    /// Record the 5-layer DFlash2 body + head + selector for `ng` batched sessions (`1..=K_MAX_BATCH`).
    /// Capturable inside a HIP graph for any `ng` (`1..=K_MAX_BATCH`) — fixed pointers, no host sync.
    #[allow(clippy::too_many_arguments)]
    unsafe fn record_draft_batch(
        &self,
        mtp_ptrs: &[*mut c_void],
        k_rings: &[[*mut u16; K_LAYERS]],
        v_rings: &[[*mut u16; K_LAYERS]],
        head_ptr: *const c_void,
        head_type: i32,
        n_vocab: i64,
        dvocab: *const i32,
        exact_head: *const c_void,
        exact_type: i32,
        sampled: bool,
        use_sub: bool,
        b_override: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let ng = mtp_ptrs.len();
        let b = b_override;
        let bu = b as usize;
        let b1 = b - 1;
        let b1u = b1 as usize;
        let rows = (ng as i32) * b;
        let hrows = (ng as i32) * b1;
        let e = self.d_model;
        let eu = e as usize;
        let h = self.n_heads;
        let hkv = self.n_kv;
        let hd = self.head_dim;
        let q_w = (h * hd) as usize;
        let kv_w = (hkv * hd) as usize;
        let ff = self.d_ff;
        let eps = self.rms_eps;
        let sc = 1.0f32 / (hd as f32).sqrt();
        let attn_rows = if self.causal { -b } else { b };
        let conv_rows = if b == 16 { -rows } else { rows };
        let q8_r = self.q8_row_bytes_e;
        let fuse_wo_q8 = q_w == eu;

        for g in 0..ng {
            if (self.df.block_tokens)(
                ptr::null_mut(),
                self.anchor_d.add(g),
                self.block_tok.add(g * bu),
                b,
                self.mask_token_id,
                stream,
            ) != 0
            {
                return Err("dflash: block_tokens failed".into());
            }
        }
        if (self.df.mtp_embed_buf)(mtp_ptrs[0], self.block_tok, rows, self.x, stream) != 0 {
            return Err("dflash: mtp_embed_buf failed".into());
        }

        // Initial RMSNorm for layer 0; subsequent sublayers fuse dyn_conv(side=1) + residual add + RMSNorm + Q8_1.
        let _ = (self.df.rms_rows_q8)(
            ptr::null_mut(),
            self.x,
            self.layers[0].norm_q,
            self.h_q,
            self.x_q8.cast::<c_void>(),
            e,
            rows,
            eps,
            stream,
        );

        for l in 0..K_LAYERS {
            let lay = &self.layers[l];
            self.mm_preq8(&lay.w_dyn, self.dyn_w, rows, stream);
            let _ = (self.df.dyn_conv_q8)(
                ptr::null_mut(),
                self.h_q,
                self.dyn_w,
                lay.conv_base,
                self.conv_out,
                self.x_q8.cast::<c_void>(),
                e,
                conv_rows,
                self.conv_group,
                0,
                stream,
            );
            if lay.wq.qtype == lay.wk.qtype && lay.wk.qtype == lay.wv.qtype {
                self.mm_tiled_set(
                    &[&lay.wq, &lay.wk, &lay.wv],
                    &[self.q, self.k, self.v],
                    rows,
                    stream,
                );
            } else if lay.wq.qtype == lay.wk.qtype {
                self.mm_tiled_set(&[&lay.wq, &lay.wk], &[self.q, self.k], rows, stream);
                self.mm_preq8(&lay.wv, self.v, rows, stream);
            } else {
                self.mm_preq8(&lay.wq, self.q, rows, stream);
                self.mm_preq8(&lay.wk, self.k, rows, stream);
                self.mm_preq8(&lay.wv, self.v, rows, stream);
            }

            for g in 0..ng {
                let qg = self.q.add(g * bu * q_w);
                let kg = self.k.add(g * bu * kv_w);
                let vg = self.v.add(g * bu * kv_w);
                let attg = self.att.add(g * bu * q_w);
                let posg = self.pos_d.add(g);
                let _ = (self.df.qk_norm_rope)(
                    ptr::null_mut(),
                    qg,
                    lay.q_norm,
                    h,
                    hd,
                    b,
                    posg,
                    self.rope_theta,
                    eps,
                    stream,
                );
                let _ = (self.df.qk_norm_rope)(
                    ptr::null_mut(),
                    kg,
                    lay.k_norm,
                    hkv,
                    hd,
                    b,
                    posg,
                    self.rope_theta,
                    eps,
                    stream,
                );
                let _ = (self.df.kv_store_f16)(
                    ptr::null_mut(),
                    kg,
                    vg,
                    k_rings[g][l].cast::<c_void>(),
                    v_rings[g][l].cast::<c_void>(),
                    kv_w as i32,
                    kv_w as i32,
                    b,
                    posg,
                    self.ring_len,
                    stream,
                );
                let wo_q8 = if fuse_wo_q8 {
                    self.x_q8.add(g * bu * q8_r).cast::<c_void>()
                } else {
                    ptr::null_mut()
                };
                let rc = (self.df.block_attn_f16_q8)(
                    ptr::null_mut(),
                    qg,
                    k_rings[g][l].cast::<c_void>(),
                    v_rings[g][l].cast::<c_void>(),
                    posg,
                    h,
                    hkv,
                    hd,
                    self.ring_len,
                    self.window,
                    sc,
                    attn_rows,
                    self.att_part,
                    attg,
                    wo_q8,
                    stream,
                );
                if rc != 0 {
                    return Err(format!("dflash: block_attn_f16_q8 failed ({rc})"));
                }
            }

            if fuse_wo_q8 {
                self.mm_preq8(&lay.wo, self.ffn_out, rows, stream);
            } else {
                self.mm(&lay.wo, self.att, self.ffn_out, rows, stream);
            }
            let _ = (self.df.conv_add_norm_q8)(
                ptr::null_mut(),
                self.ffn_out,
                self.dyn_w,
                lay.conv_base,
                self.x,
                lay.norm_ffn,
                self.h_q,
                self.x_q8.cast::<c_void>(),
                e,
                conv_rows,
                self.conv_group,
                eps,
                stream,
            );
            self.mm_preq8(&lay.w_ffn_dyn, self.dyn_f, rows, stream);
            let _ = (self.df.dyn_conv_q8)(
                ptr::null_mut(),
                self.h_q,
                self.dyn_f,
                lay.ffn_conv_base,
                self.conv_out,
                self.x_q8.cast::<c_void>(),
                e,
                conv_rows,
                self.conv_group,
                0,
                stream,
            );
            if lay.w_gate.qtype == lay.w_up.qtype {
                self.mm_tiled_set(
                    &[&lay.w_gate, &lay.w_up],
                    &[self.g_buf, self.u_buf],
                    rows,
                    stream,
                );
            } else {
                self.mm_preq8(&lay.w_gate, self.g_buf, rows, stream);
                self.mm_preq8(&lay.w_up, self.u_buf, rows, stream);
            }
            let _ = (self.df.swiglu_q8)(
                ptr::null_mut(),
                self.g_buf,
                self.u_buf,
                self.s_buf,
                self.x_q8.cast::<c_void>(),
                (rows * ff) as i64,
                stream,
            );
            self.mm_preq8(&lay.w_down, self.ffn_out, rows, stream);
            let next_norm = if l + 1 < K_LAYERS {
                self.layers[l + 1].norm_q
            } else {
                self.out_norm
            };
            let _ = (self.df.conv_add_norm_q8)(
                ptr::null_mut(),
                self.ffn_out,
                self.dyn_f,
                lay.ffn_conv_base,
                self.x,
                next_norm,
                self.h_q,
                self.x_q8.cast::<c_void>(),
                e,
                conv_rows,
                self.conv_group,
                eps,
                stream,
            );
        }

        // Skip row 0 per slot for sel_hidden & head (7 rows/slot instead of 8 = -12.5% head work).
        // `self.x_q8` already holds `rms(x) * out_norm` for all `rows` from the final conv_add_norm_q8.
        let cs = stream as hipStream_t;
        let head_xq: *const u8 = if ng == 1 {
            self.x_q8.add(q8_r)
        } else {
            for g in 0..ng {
                let _ = hipMemcpyAsync(
                    self.h_x_q8.add(g * b1u * q8_r).cast::<c_void>(),
                    self.x_q8.add((g * bu + 1) * q8_r).cast::<c_void>(),
                    b1u * q8_r,
                    hipMemcpyDeviceToDevice,
                    cs,
                );
            }
            self.h_x_q8
        };

        // sel_hidden: write starting at trans_gate + 256 so slot g's gate base `trans_gate + g * b1u * 256`
        // aligns row 1..b1 at offset +256..+b1*256 as k_select_chain expects (total <= 1 + 4*7 = 29 <= 32 rows).
        self.mm_preq8_buf(
            &self.sel_hidden,
            head_xq,
            self.trans_gate.add(256),
            hrows,
            stream,
        );

        let sub_active = use_sub && head_type == -2 && n_vocab == K_QWEN4_VOCAB;
        let (eff_nv, prefix_rows, tail_delta) = if sub_active {
            (
                K_PREFIX_ROWS + (K_QWEN4_VOCAB as i32 - K_TAIL_START),
                K_PREFIX_ROWS,
                K_TAIL_START - K_PREFIX_ROWS,
            )
        } else {
            (n_vocab as i32, 0, 0)
        };

        if head_type == -2 {
            let _ = (self.df.gemv_q2_head_sub)(
                ptr::null_mut(),
                head_ptr,
                head_xq.cast::<c_void>(),
                self.logits,
                e,
                eff_nv,
                hrows,
                prefix_rows,
                tail_delta,
                stream,
            );
        } else {
            let _ = (self.p4.g_mmvq)(
                head_type,
                head_ptr,
                head_xq.cast::<c_void>(),
                self.logits,
                e,
                n_vocab as i32,
                hrows,
                stream,
            );
        }

        // Single 2-stage parallel top-16 across all ng * b1 rows (+ optional exact Q6_K/Q8_0 rescore of top-32).
        let _ = (self.df.top16_batched_sub)(
            ptr::null_mut(),
            self.logits,
            eff_nv,
            ng as i32,
            b1,
            dvocab,
            exact_head,
            exact_type,
            head_xq.cast::<c_void>(),
            e,
            self.cand_id,
            self.cand_u,
            self.top16_part_v,
            self.top16_part_i,
            prefix_rows,
            tail_delta,
            stream,
        );

        for g in 0..ng {
            let cg = self.cand_id.add(g * bu * 16);
            let ug = self.cand_u.add(g * bu * 16);
            if ng == 1 && sampled {
                let _ = (self.df.select_chain_q)(
                    ptr::null_mut(),
                    cg,
                    ug,
                    self.trans_gate,
                    self.trans_pred.cast::<c_void>(),
                    self.trans_succ.cast::<c_void>(),
                    self.anchor_d,
                    self.out_d,
                    self.chain_sc,
                    self.q_prop,
                    self.tau_d,
                    self.seed_d,
                    self.ctr_d,
                    b1,
                    stream,
                );
            } else {
                let _ = (self.df.select_chain)(
                    ptr::null_mut(),
                    cg,
                    ug,
                    self.trans_gate.add(g * b1u * 256),
                    self.trans_pred.cast::<c_void>(),
                    self.trans_succ.cast::<c_void>(),
                    self.anchor_d.add(g),
                    self.out_d.add(g * bu),
                    self.chain_sc.add(g * bu),
                    b1,
                    stream,
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_draft_one(
        &mut self,
        mtp_ptr: *mut c_void,
        anchor: i32,
        pos: i64,
        prev_accepted: Option<usize>,
        max_want: i32,
        min_p: f32,
        out_drafts: &mut [i32],
        mut out_probs: Option<&mut [f32]>,
        out_hq: *mut i32,
        stream: *mut c_void,
    ) -> Result<i32, String> {
        let key = mtp_ptr as usize;
        self.ensure_session(key)?;

        let (head_ptr, head_type, n_vocab, dvocab, exact_head, exact_type) =
            self.resolve_head(mtp_ptr, stream)?;
        // Burst-gated dynamic draft width: expand B=8 -> B=16 only when the previous block accepted
        // at least `burst_b16_thresh` drafts (default 4), or forced via TALUS_DFLASH_BURST_B16=2.
        let use_b16 = self.burst_b16_mode > 0
            && max_want >= 8
            && out_drafts.len() >= 8
            && (self.burst_b16_mode >= 2
                || prev_accepted.is_some_and(|acc| acc >= self.burst_b16_thresh));
        let eff_b = if use_b16 { 16 } else { self.block_size };
        let b1 = (eff_b - 1) as usize;
        self.ensure_logits(b1, n_vocab as usize)?;

        let (tau, seed, ctr) = {
            let ss = self.sessions.get_mut(&key).unwrap();
            if self.burst_stats {
                if let Some(acc) = prev_accepted {
                    let prev_n = ss.burst_last_n;
                    for i in 0..prev_n.min(15) {
                        ss.burst_pos_offered[i] += 1;
                        if i < acc {
                            ss.burst_pos_accepted[i] += 1;
                        }
                    }
                }
                if use_b16 {
                    ss.burst_b16_rounds += 1;
                } else {
                    ss.burst_b8_rounds += 1;
                }
            }
            ss.ctr = ss.ctr.wrapping_add(1);
            (ss.tau, ss.seed, ss.ctr)
        };
        let sampled = !out_hq.is_null() && tau > 0.0;
        if self.use_policy {
            let ss = self.sessions.get_mut(&key).unwrap();
            if ss.policy.sampled != sampled {
                ss.policy.reset_mode(sampled);
            } else if let Some(acc) = prev_accepted {
                ss.policy.observe_round(acc, pos);
            }
        }

        let cs = stream as hipStream_t;
        *self.h_anchor = anchor;
        *self.h_pos = pos as i32;
        let _ = hipMemcpyAsync(
            self.anchor_d.cast::<c_void>(),
            self.h_anchor.cast::<c_void>(),
            4,
            hipMemcpyHostToDevice,
            cs,
        );
        let _ = hipMemcpyAsync(
            self.pos_d.cast::<c_void>(),
            self.h_pos.cast::<c_void>(),
            4,
            hipMemcpyHostToDevice,
            cs,
        );
        if sampled {
            *self.h_tau = tau;
            *self.h_seed = seed;
            *self.h_ctr = ctr;
            let _ = hipMemcpyAsync(
                self.tau_d.cast::<c_void>(),
                self.h_tau.cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                cs,
            );
            let _ = hipMemcpyAsync(
                self.seed_d.cast::<c_void>(),
                self.h_seed.cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                cs,
            );
            let _ = hipMemcpyAsync(
                self.ctr_d.cast::<c_void>(),
                self.h_ctr.cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                cs,
            );
        }

        let anchor_in_sub = anchor < K_PREFIX_ROWS || anchor >= K_TAIL_START;
        let use_sub = {
            let ss = self.sessions.get_mut(&key).unwrap();
            ss.recent_misses = (ss.recent_misses << 1) | u32::from(!anchor_in_sub);
            self.use_prefix
                && head_type == -2
                && n_vocab == K_QWEN4_VOCAB
                && anchor_in_sub
                && ss.recent_misses.count_ones() <= 1
        };

        let need_capture = {
            let ss = &self.sessions[&key];
            let g = match (use_b16, sampled, use_sub) {
                (false, true, true) => ss.draft_graph_samp_sub,
                (false, true, false) => ss.draft_graph_samp,
                (false, false, true) => ss.draft_graph_greedy_sub,
                (false, false, false) => ss.draft_graph_greedy,
                (true, true, true) => ss.draft_graph_samp_sub_b16,
                (true, true, false) => ss.draft_graph_samp_b16,
                (true, false, true) => ss.draft_graph_greedy_sub_b16,
                (true, false, false) => ss.draft_graph_greedy_b16,
            };
            g.is_null() || ss.graph_head != head_ptr || ss.graph_stream != stream
        };
        if need_capture {
            let k_ring = self.sessions[&key].k_ring;
            let v_ring = self.sessions[&key].v_ring;
            self.record_draft_batch(
                &[mtp_ptr],
                &[k_ring],
                &[v_ring],
                head_ptr,
                head_type,
                n_vocab,
                dvocab,
                exact_head,
                exact_type,
                sampled,
                use_sub,
                eff_b,
                stream,
            )?;
            let _ = hipStreamSynchronize(cs);
            {
                let ss = self.sessions.get_mut(&key).unwrap();
                if ss.graph_head != head_ptr || ss.graph_stream != stream {
                    for g in [
                        &mut ss.draft_graph_greedy,
                        &mut ss.draft_graph_greedy_sub,
                        &mut ss.draft_graph_samp,
                        &mut ss.draft_graph_samp_sub,
                        &mut ss.draft_graph_greedy_b16,
                        &mut ss.draft_graph_greedy_sub_b16,
                        &mut ss.draft_graph_samp_b16,
                        &mut ss.draft_graph_samp_sub_b16,
                    ] {
                        if !g.is_null() {
                            let _ = hipGraphExecDestroy(*g);
                            *g = ptr::null_mut();
                        }
                    }
                    if ss.graph_stream != stream {
                        for g in &mut ss.inj_graphs {
                            if !g.is_null() {
                                let _ = hipGraphExecDestroy(*g);
                                *g = ptr::null_mut();
                            }
                        }
                    }
                    ss.graph_head = head_ptr;
                    ss.graph_stream = stream;
                }
            }
            if hipStreamBeginCapture(cs, hipStreamCaptureMode::hipStreamCaptureModeThreadLocal)
                == hipSuccess
            {
                let ok = self.record_draft_batch(
                    &[mtp_ptr],
                    &[k_ring],
                    &[v_ring],
                    head_ptr,
                    head_type,
                    n_vocab,
                    dvocab,
                    exact_head,
                    exact_type,
                    sampled,
                    use_sub,
                    eff_b,
                    stream,
                );
                let mut g: hipGraph_t = ptr::null_mut();
                let ce = hipStreamEndCapture(cs, &mut g);
                if ok.is_ok() && ce == hipSuccess && !g.is_null() {
                    let mut exec: hipGraphExec_t = ptr::null_mut();
                    let ie = hipGraphInstantiate(&mut exec, g, ptr::null_mut(), ptr::null_mut(), 0);
                    let _ = hipGraphDestroy(g);
                    if ie == hipSuccess && !exec.is_null() {
                        let ss = self.sessions.get_mut(&key).unwrap();
                        match (use_b16, sampled, use_sub) {
                            (false, true, true) => ss.draft_graph_samp_sub = exec,
                            (false, true, false) => ss.draft_graph_samp = exec,
                            (false, false, true) => ss.draft_graph_greedy_sub = exec,
                            (false, false, false) => ss.draft_graph_greedy = exec,
                            (true, true, true) => ss.draft_graph_samp_sub_b16 = exec,
                            (true, true, false) => ss.draft_graph_samp_b16 = exec,
                            (true, false, true) => ss.draft_graph_greedy_sub_b16 = exec,
                            (true, false, false) => ss.draft_graph_greedy_b16 = exec,
                        }
                    }
                } else if !g.is_null() {
                    let _ = hipGraphDestroy(g);
                }
            }
        } else {
            let ss = &self.sessions[&key];
            let exec = match (use_b16, sampled, use_sub) {
                (false, true, true) => ss.draft_graph_samp_sub,
                (false, true, false) => ss.draft_graph_samp,
                (false, false, true) => ss.draft_graph_greedy_sub,
                (false, false, false) => ss.draft_graph_greedy,
                (true, true, true) => ss.draft_graph_samp_sub_b16,
                (true, true, false) => ss.draft_graph_samp_b16,
                (true, false, true) => ss.draft_graph_greedy_sub_b16,
                (true, false, false) => ss.draft_graph_greedy_b16,
            };
            let rc = hipGraphLaunch(exec, cs);
            if rc != hipSuccess {
                return Err(format!("dflash: hipGraphLaunch failed ({rc:?})"));
            }
        }

        let _ = hipMemcpyAsync(
            self.h_out.cast::<c_void>(),
            self.out_d.cast::<c_void>(),
            b1 * 4,
            hipMemcpyDeviceToHost,
            cs,
        );
        let _ = hipMemcpyAsync(
            self.h_sc.cast::<c_void>(),
            self.chain_sc.cast::<c_void>(),
            b1 * 4,
            hipMemcpyDeviceToHost,
            cs,
        );
        if sampled {
            let _ = hipMemcpyAsync(
                self.h_cand.cast::<c_void>(),
                self.cand_id.cast::<c_void>(),
                (eff_b as usize) * 16 * 4,
                hipMemcpyDeviceToHost,
                cs,
            );
            let _ = hipMemcpyAsync(
                self.h_qprop.cast::<c_void>(),
                self.q_prop.cast::<c_void>(),
                b1 * 16 * 4,
                hipMemcpyDeviceToHost,
                cs,
            );
        }
        let sync_rc = hipStreamSynchronize(cs);
        if sync_rc != hipSuccess {
            return Err(format!(
                "dflash: sync failed ({sync_rc:?}, last={:?})",
                hipGetLastError()
            ));
        }

        let cap = (max_want.max(0) as usize)
            .min(b1)
            .min(out_drafts.len())
            .min(15);
        let mut scores = [0.0f32; 16];
        for (i, s) in scores.iter_mut().enumerate().take(cap) {
            *s = *self.h_sc.add(i);
        }
        let n = if self.use_policy && prev_accepted.is_some() {
            let ss = self.sessions.get_mut(&key).unwrap();
            ss.policy.choose_solo(&scores[..cap], cap, pos, use_b16)
        } else {
            let mut cnt = 0usize;
            for i in 0..cap {
                if i > 0 && min_p > 0.0 && scores[i] < min_p {
                    break;
                }
                cnt += 1;
            }
            cnt
        };
        if self.burst_stats {
            if let Some(ss) = self.sessions.get_mut(&key) {
                ss.burst_last_n = n;
            }
        }
        for i in 0..n {
            out_drafts[i] = *self.h_out.add(i);
            if let Some(ref mut pr) = out_probs {
                if i < pr.len() {
                    pr[i] = scores[i];
                }
            }
            if sampled {
                let row = out_hq.add(i * K_SPEC_Q_STRIDE);
                for j in 0..16 {
                    *row.add(j) = *self.h_cand.add((i + 1) * 16 + j);
                    *row.add(64 + j) = (*self.h_qprop.add(i * 16 + j)).to_bits() as i32;
                }
                *row.add(16) = -1;
            }
        }
        if let Some(ref mut pr) = out_probs {
            for item in pr.iter_mut().skip(n) {
                *item = 0.0;
            }
        }
        Ok(n as i32)
    }

    unsafe fn run_draft_batch_chunk(
        &mut self,
        reqs: &[TkP4SlotDraftReq],
        total_sessions: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let ng = reqs.len();
        if ng == 0 {
            return Ok(());
        }
        if ng == 1 {
            let req = &reqs[0];
            let max_want = req.max_drafts.max(0);
            if max_want == 0 {
                if !req.n_drafts.is_null() {
                    *req.n_drafts = 0;
                }
                return Ok(());
            }
            let anchor = *req.tokens.add((req.keep - 1) as usize);
            let eff_min_p = if req.min_p > 0.0 {
                req.min_p
            } else {
                self.batch_min_p
            };
            let dst = std::slice::from_raw_parts_mut(req.drafts, max_want as usize);
            let accept_idx = if req.r_rows.is_null() {
                None
            } else {
                Some((req.keep - 1).max(0) as usize)
            };
            let n = self.run_draft_one(
                req.slot_mtp,
                anchor,
                req.p + req.keep as i64,
                accept_idx,
                max_want,
                eff_min_p,
                dst,
                None,
                ptr::null_mut(),
                stream,
            )?;
            if !req.n_drafts.is_null() {
                *req.n_drafts = n;
            }
            return Ok(());
        }

        let (head_ptr, head_type, n_vocab, dvocab, exact_head, exact_type) =
            self.resolve_head(reqs[0].slot_mtp, stream)?;
        let bu = self.block_size as usize;
        let b1u = bu - 1;
        self.ensure_logits(ng * b1u, n_vocab as usize)?;

        let mut mtp_ptrs = [ptr::null_mut(); K_MAX_BATCH];
        let mut slot_keys = [0usize; K_MAX_BATCH];
        let mut k_rings = [[ptr::null_mut(); K_LAYERS]; K_MAX_BATCH];
        let mut v_rings = [[ptr::null_mut(); K_LAYERS]; K_MAX_BATCH];
        let mut all_sub = self.use_prefix && head_type == -2 && n_vocab == K_QWEN4_VOCAB;
        for (g, req) in reqs.iter().enumerate() {
            let key = req.slot_mtp as usize;
            self.ensure_session(key)?;
            slot_keys[g] = key;
            mtp_ptrs[g] = req.slot_mtp;
            k_rings[g] = self.sessions[&key].k_ring;
            v_rings[g] = self.sessions[&key].v_ring;
            let anc = *req.tokens.add((req.keep - 1) as usize);
            let in_sub = anc < K_PREFIX_ROWS || anc >= K_TAIL_START;
            let ss = self.sessions.get_mut(&key).unwrap();
            ss.recent_misses = (ss.recent_misses << 1) | u32::from(!in_sub);
            all_sub = all_sub && in_sub && ss.recent_misses.count_ones() <= 1;
            *self.h_anchor.add(g) = anc;
            *self.h_pos.add(g) = (req.p + req.keep as i64) as i32;
        }

        let cs = stream as hipStream_t;
        let _ = hipMemcpyAsync(
            self.anchor_d.cast::<c_void>(),
            self.h_anchor.cast::<c_void>(),
            ng * 4,
            hipMemcpyHostToDevice,
            cs,
        );
        let _ = hipMemcpyAsync(
            self.pos_d.cast::<c_void>(),
            self.h_pos.cast::<c_void>(),
            ng * 4,
            hipMemcpyHostToDevice,
            cs,
        );

        let gkey: BatchGraphKey = (
            ng,
            slot_keys,
            (head_ptr as usize) ^ usize::from(all_sub),
            stream as usize,
        );
        if let Some(&exec) = self.batch_graphs.get(&gkey) {
            let rc = hipGraphLaunch(exec, cs);
            if rc != hipSuccess {
                return Err(format!("dflash batch: hipGraphLaunch failed ({rc:?})"));
            }
        } else {
            self.record_draft_batch(
                &mtp_ptrs[..ng],
                &k_rings[..ng],
                &v_rings[..ng],
                head_ptr,
                head_type,
                n_vocab,
                dvocab,
                exact_head,
                exact_type,
                false,
                all_sub,
                self.block_size,
                stream,
            )?;
            let _ = hipStreamSynchronize(cs);
            if self.batch_graphs.len() < 64
                && hipStreamBeginCapture(cs, hipStreamCaptureMode::hipStreamCaptureModeThreadLocal)
                    == hipSuccess
            {
                let ok = self.record_draft_batch(
                    &mtp_ptrs[..ng],
                    &k_rings[..ng],
                    &v_rings[..ng],
                    head_ptr,
                    head_type,
                    n_vocab,
                    dvocab,
                    exact_head,
                    exact_type,
                    false,
                    all_sub,
                    self.block_size,
                    stream,
                );
                let mut g: hipGraph_t = ptr::null_mut();
                let ce = hipStreamEndCapture(cs, &mut g);
                if ok.is_ok() && ce == hipSuccess && !g.is_null() {
                    let mut exec: hipGraphExec_t = ptr::null_mut();
                    let ie = hipGraphInstantiate(&mut exec, g, ptr::null_mut(), ptr::null_mut(), 0);
                    let _ = hipGraphDestroy(g);
                    if ie == hipSuccess && !exec.is_null() {
                        self.batch_graphs.insert(gkey, exec);
                    }
                } else if !g.is_null() {
                    let _ = hipGraphDestroy(g);
                }
            }
        }

        let _ = hipMemcpyAsync(
            self.h_out.cast::<c_void>(),
            self.out_d.cast::<c_void>(),
            ng * bu * 4,
            hipMemcpyDeviceToHost,
            cs,
        );
        let _ = hipMemcpyAsync(
            self.h_sc.cast::<c_void>(),
            self.chain_sc.cast::<c_void>(),
            ng * bu * 4,
            hipMemcpyDeviceToHost,
            cs,
        );
        let sync_rc = hipStreamSynchronize(cs);
        if sync_rc != hipSuccess {
            return Err(format!(
                "dflash batch: sync failed ({sync_rc:?}, last={:?})",
                hipGetLastError()
            ));
        }

        let mut all_scores = [[0.0f32; 8]; K_MAX_BATCH];
        let mut caps = [0usize; K_MAX_BATCH];
        let mut max_depth = 0i64;
        for (g, req) in reqs.iter().enumerate() {
            let max_want = req.max_drafts.max(0) as usize;
            let cap = max_want.min(b1u);
            caps[g] = cap;
            for (i, s) in all_scores[g].iter_mut().enumerate().take(cap) {
                *s = *self.h_sc.add(g * bu + i);
            }
            let d = req.p + req.keep as i64;
            if d > max_depth {
                max_depth = d;
            }
        }
        let mut widths = [0usize; K_MAX_BATCH];
        if self.use_policy {
            for req in reqs {
                let key = req.slot_mtp as usize;
                let ss = self.sessions.get_mut(&key).unwrap();
                ss.policy
                    .observe_round((req.keep - 1).max(0) as usize, req.p + req.keep as i64);
            }
            let mut pols: Vec<&Dflash2Policy> = Vec::with_capacity(ng);
            for req in reqs {
                pols.push(&self.sessions[&(req.slot_mtp as usize)].policy);
            }
            Dflash2Policy::choose_batch_multi(
                &pols,
                &all_scores[..ng],
                &caps[..ng],
                total_sessions,
                max_depth,
                &mut widths[..ng],
            );
            for (g, req) in reqs.iter().enumerate() {
                let key = req.slot_mtp as usize;
                let ss = self.sessions.get_mut(&key).unwrap();
                let w = widths[g];
                for (i, &sc) in all_scores[g].iter().enumerate().take(w) {
                    ss.policy.last_scores[i] = sc;
                }
                ss.policy.last_n = w;
            }
        } else {
            for (g, req) in reqs.iter().enumerate() {
                let eff_min_p = if self.batch_min_p > 0.0 {
                    self.batch_min_p
                } else {
                    req.min_p
                };
                let mut cnt = 0usize;
                for (i, &sc) in all_scores[g].iter().enumerate().take(caps[g]) {
                    if i > 0 && eff_min_p > 0.0 && sc < eff_min_p {
                        break;
                    }
                    cnt += 1;
                }
                widths[g] = cnt;
            }
        }
        for (g, req) in reqs.iter().enumerate() {
            let n = widths[g];
            for i in 0..n {
                *req.drafts.add(i) = *self.h_out.add(g * bu + i);
            }
            if !req.n_drafts.is_null() {
                *req.n_drafts = n as i32;
            }
        }
        Ok(())
    }
}

impl Drop for Q4DFlash {
    fn drop(&mut self) {
        unsafe {
            for (_, exec) in self.batch_graphs.drain() {
                if !exec.is_null() {
                    let _ = hipGraphExecDestroy(exec);
                }
            }
            for (_, ss) in self.sessions.drain() {
                if self.burst_stats && (ss.burst_b8_rounds + ss.burst_b16_rounds) > 0 {
                    let mut pos_s = String::new();
                    for i in 0..15 {
                        if ss.burst_pos_offered[i] > 0 {
                            let pct = 100.0 * (ss.burst_pos_accepted[i] as f64)
                                / (ss.burst_pos_offered[i] as f64);
                            pos_s.push_str(&format!(
                                " p{}:{}/{}({:.0}%)",
                                i, ss.burst_pos_accepted[i], ss.burst_pos_offered[i], pct
                            ));
                        }
                    }
                    eprintln!(
                        "talus dflash burst: b8={} b16={}{pos_s}",
                        ss.burst_b8_rounds, ss.burst_b16_rounds
                    );
                }
                for g in [
                    ss.draft_graph_greedy,
                    ss.draft_graph_greedy_sub,
                    ss.draft_graph_samp,
                    ss.draft_graph_samp_sub,
                    ss.draft_graph_greedy_b16,
                    ss.draft_graph_greedy_sub_b16,
                    ss.draft_graph_samp_b16,
                    ss.draft_graph_samp_sub_b16,
                ] {
                    if !g.is_null() {
                        let _ = hipGraphExecDestroy(g);
                    }
                }
                for g in ss.inj_graphs {
                    if !g.is_null() {
                        let _ = hipGraphExecDestroy(g);
                    }
                }
                for p in ss.allocs.ptrs.iter().copied() {
                    let _ = hipFree(p);
                }
            }
            for p in self.allocs.ptrs.drain(..) {
                let _ = hipFree(p);
            }
            self.allocs.dev_bytes = 0;
            for p in self.host_allocs.ptrs.drain(..) {
                let _ = hipFreeHost(p);
            }
            self.host_allocs.host_bytes = 0;
            if !self.copy_stream.is_null() {
                let _ = hipStreamDestroy(self.copy_stream);
            }
        }
    }
}

/// Whether `tap_prefill` (and FP32 `mixed` materialization on `half == 0`) is needed for a chunk
/// with `rem_after` tokens remaining in the same prefill segment. `prefill_from_pf` skips any
/// chunk ending at or before `prompt_len - (window + 64)`, and `pos0 + n <= prompt_len`, so
/// non-tail chunks with `rem_after >= max(window + 64, K_PF_TAP_CAP)` are never consumed.
pub fn tap_needed_for_chunk(layer: i64, rem_after: i64) -> bool {
    if !is_active() || !is_tap_layer(layer) {
        return false;
    }
    if rem_after <= 0 {
        return true;
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return true;
    };
    if let Ok(df) = mu.lock() {
        let cap = (df.window as i64 + 64).max(K_PF_TAP_CAP as i64);
        return rem_after < cap;
    }
    true
}

/// Record a prefill layer's `hc_mixed` feature (`[t_n, 2048]` FP32) if `layer` is a DFlash tap.
pub unsafe fn tap_prefill(layer: i64, mixed: *const f32, t_n: i64, stream: *mut c_void) {
    if !is_active() || mixed.is_null() || t_n <= 0 {
        return;
    }
    let Some(taps) = TARGET_LAYERS_CACHE.get() else {
        return;
    };
    let Some(slot) = taps.iter().position(|&l| l == layer) else {
        return;
    };
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return;
    };
    if let Ok(mut df) = mu.lock() {
        let keep = (t_n as usize).min(K_PF_TAP_CAP);
        let skip = (t_n as usize) - keep;
        let e = df.d_model as usize;
        let _ = hipMemcpyAsync(
            df.pf_tap[slot].cast::<c_void>(),
            mixed.add(skip * e).cast::<c_void>(),
            keep * e * 4,
            hipMemcpyDeviceToDevice,
            stream as hipStream_t,
        );
        if slot == 0 {
            df.pf_tap_rows = keep;
        }
    }
}

/// Record a verify window's `hc_mixed` feature (`[n, 2048]` FP32 at offset `tb`) into `ver_tap`.
/// Capturable inside HIP graphs (fixed device pointers).
pub unsafe fn tap_verify(layer: i64, mixed_tb: *const f32, tb: i32, n: i32, stream: *mut c_void) {
    if !is_active() || mixed_tb.is_null() || n <= 0 || tb < 0 || (tb + n) as usize > K_VER_TAP_CAP {
        return;
    }
    let Some(taps) = TARGET_LAYERS_CACHE.get() else {
        return;
    };
    let Some(slot) = taps.iter().position(|&l| l == layer) else {
        return;
    };
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return;
    };
    if let Ok(df) = mu.lock() {
        let e = df.d_model as usize;
        let dst = df.ver_tap[slot].add((tb as usize) * e);
        let _ = hipMemcpyAsync(
            dst.cast::<c_void>(),
            mixed_tb.cast::<c_void>(),
            (n as usize) * e * 4,
            hipMemcpyDeviceToDevice,
            stream as hipStream_t,
        );
    }
}

pub unsafe fn set_sampling(mtp_ptr: *mut c_void, tau: f32, seed: u32) {
    if !is_active() || mtp_ptr.is_null() {
        return;
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return;
    };
    if let Ok(mut df) = mu.lock() {
        let key = mtp_ptr as usize;
        if df.ensure_session(key).is_ok() {
            let ss = df.sessions.get_mut(&key).unwrap();
            ss.tau = tau;
            ss.seed = seed;
            ss.policy.reset_mode(tau > 0.0);
        }
    }
}

pub unsafe fn copy_session(src_mtp: *mut c_void, dst_mtp: *mut c_void) {
    if !is_active()
        || !use_for_batch()
        || src_mtp.is_null()
        || dst_mtp.is_null()
        || src_mtp == dst_mtp
    {
        return;
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return;
    };
    if let Ok(mut df) = mu.lock() {
        let sk = src_mtp as usize;
        let dk = dst_mtp as usize;
        if df.ensure_session(sk).is_err() || df.ensure_session(dk).is_err() {
            return;
        }
        let kv_width = (df.n_kv * df.head_dim) as usize;
        let bytes = (df.ring_len as usize) * kv_width * 2;
        let sk_ring = df.sessions[&sk].k_ring;
        let sv_ring = df.sessions[&sk].v_ring;
        let dk_ring = df.sessions[&dk].k_ring;
        let dv_ring = df.sessions[&dk].v_ring;
        let (vs, ve, ls) = {
            let s = &df.sessions[&sk];
            (s.ring_valid_start, s.ring_valid_end, s.last_stream)
        };
        let cs = if !df.copy_stream.is_null() {
            df.copy_stream
        } else {
            ls as hipStream_t
        };
        for l in 0..K_LAYERS {
            if !cs.is_null() {
                let _ = hipMemcpyAsync(
                    dk_ring[l].cast::<c_void>(),
                    sk_ring[l].cast::<c_void>(),
                    bytes,
                    hipMemcpyDeviceToDevice,
                    cs,
                );
                let _ = hipMemcpyAsync(
                    dv_ring[l].cast::<c_void>(),
                    sv_ring[l].cast::<c_void>(),
                    bytes,
                    hipMemcpyDeviceToDevice,
                    cs,
                );
            } else {
                let _ = hipMemcpy(
                    dk_ring[l].cast::<c_void>(),
                    sk_ring[l].cast::<c_void>(),
                    bytes,
                    hipMemcpyDeviceToDevice,
                );
                let _ = hipMemcpy(
                    dv_ring[l].cast::<c_void>(),
                    sv_ring[l].cast::<c_void>(),
                    bytes,
                    hipMemcpyDeviceToDevice,
                );
            }
        }
        if !cs.is_null() {
            let _ = hipStreamSynchronize(cs);
        }
        if let Some(d) = df.sessions.get_mut(&dk) {
            d.ring_valid_start = vs;
            d.ring_valid_end = ve;
            d.last_stream = ls;
        }
    }
}

unsafe extern "C" fn cb_dflash_tap_verify(
    layer: i64,
    mixed_tb: *const f32,
    tb: c_int,
    n: c_int,
    stream: *mut c_void,
) {
    tap_verify(layer, mixed_tb, tb, n, stream);
}

unsafe extern "C" fn cb_dflash_note_ver_run(r_base: *const f32) {
    note_ver_run(r_base);
}

unsafe extern "C" fn cb_dflash_copy_session(src_mtp: *mut c_void, dst_mtp: *mut c_void) {
    copy_session(src_mtp, dst_mtp);
}

const DFKV_MAGIC: [u8; 4] = *b"DFKV";
const DFKV_VERSION: u32 = 1;
const DFKV_HEADER_BYTES: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RingBlobHeader {
    n_layers: usize,
    kv_width: usize,
    start_pos: i64,
    rows: usize,
}

fn encode_ring_header(hdr: RingBlobHeader) -> [u8; DFKV_HEADER_BYTES] {
    let mut b = [0u8; DFKV_HEADER_BYTES];
    b[0..4].copy_from_slice(&DFKV_MAGIC);
    b[4..8].copy_from_slice(&DFKV_VERSION.to_le_bytes());
    b[8..12].copy_from_slice(&(hdr.n_layers as u32).to_le_bytes());
    b[12..16].copy_from_slice(&(hdr.kv_width as u32).to_le_bytes());
    b[16..24].copy_from_slice(&hdr.start_pos.to_le_bytes());
    b[24..32].copy_from_slice(&(hdr.rows as u64).to_le_bytes());
    b
}

fn parse_ring_header(data: &[u8]) -> Option<RingBlobHeader> {
    if data.len() < DFKV_HEADER_BYTES || data[0..4] != DFKV_MAGIC {
        return None;
    }
    let ver = u32::from_le_bytes(data[4..8].try_into().ok()?);
    if ver != DFKV_VERSION {
        return None;
    }
    let n_layers = u32::from_le_bytes(data[8..12].try_into().ok()?) as usize;
    let kv_width = u32::from_le_bytes(data[12..16].try_into().ok()?) as usize;
    let start_pos = i64::from_le_bytes(data[16..24].try_into().ok()?);
    let rows = u64::from_le_bytes(data[24..32].try_into().ok()?) as usize;
    if n_layers == 0 || kv_width == 0 || start_pos < 0 || rows == 0 {
        return None;
    }
    let plane_bytes = rows.checked_mul(kv_width)?.checked_mul(2)?;
    let total_bytes = DFKV_HEADER_BYTES.checked_add(plane_bytes.checked_mul(2 * n_layers)?)?;
    if data.len() != total_bytes {
        return None;
    }
    Some(RingBlobHeader {
        n_layers,
        kv_width,
        start_pos,
        rows,
    })
}

/// Estimated byte size of the solo DFlash2 sliding-window KV snapshot for `upto` tokens.
pub fn snapshot_ring_bytes(upto: i64) -> usize {
    if !is_active() || upto <= 0 {
        return 0;
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return 0;
    };
    let Ok(df) = mu.lock() else {
        return 0;
    };
    let kv_width = (df.n_kv * df.head_dim) as usize;
    let max_rows = (df.window as i64).min(df.ring_len as i64);
    let rows = upto.min(max_rows).max(0) as usize;
    if rows == 0 || kv_width == 0 {
        return 0;
    }
    DFKV_HEADER_BYTES + 2 * K_LAYERS * rows * kv_width * 2
}

/// Capture the solo session's DFlash2 FP16 KV window `[max(0, upto - window) .. upto)` into an
/// opaque byte blob for conversation-cache parking or checkpoint storage. Returns `None` if
/// DFlash2 is inactive or the ring does not hold that contiguous range.
pub unsafe fn snapshot_ring_save(upto: i64) -> Option<Vec<u8>> {
    if !is_active() || upto <= 0 {
        return None;
    }
    let mtp_key = SOLO_MTP_PTR.load(Ordering::Relaxed);
    if mtp_key == 0 {
        return None;
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return None;
    };
    let Ok(df) = mu.lock() else {
        return None;
    };
    let ss = df.sessions.get(&mtp_key)?;
    let kv_width = (df.n_kv * df.head_dim) as usize;
    let ring_len = df.ring_len as i64;
    let max_rows = (df.window as i64).min(ring_len);
    let rows = upto.min(max_rows) as usize;
    if rows == 0 || kv_width == 0 {
        return None;
    }
    let start_pos = upto - rows as i64;
    if start_pos < ss.ring_valid_start || upto > ss.ring_valid_end {
        return None;
    }
    if !ss.last_stream.is_null() {
        let _ = hipStreamSynchronize(ss.last_stream as hipStream_t);
    }
    let ring_mask = ring_len - 1;
    let first_idx = (start_pos & ring_mask) as usize;
    let tail_rows = (df.ring_len as usize - first_idx).min(rows);
    let head_rows = rows - tail_rows;
    let plane_bytes = rows * kv_width * 2;
    let total_bytes = DFKV_HEADER_BYTES + 2 * K_LAYERS * plane_bytes;
    let mut out = vec![0u8; total_bytes];
    let hdr = encode_ring_header(RingBlobHeader {
        n_layers: K_LAYERS,
        kv_width,
        start_pos,
        rows,
    });
    out[..DFKV_HEADER_BYTES].copy_from_slice(&hdr);
    let k_base = DFKV_HEADER_BYTES;
    let v_base = DFKV_HEADER_BYTES + K_LAYERS * plane_bytes;
    let tail_bytes = tail_rows * kv_width * 2;
    let head_bytes = head_rows * kv_width * 2;
    let cp_stream = if !df.copy_stream.is_null() {
        df.copy_stream as *mut c_void
    } else {
        ss.last_stream
    };
    for l in 0..K_LAYERS {
        let k_dst = out.as_mut_ptr().add(k_base + l * plane_bytes);
        let v_dst = out.as_mut_ptr().add(v_base + l * plane_bytes);
        let rc1 = df.copy_sync(
            k_dst.cast::<c_void>(),
            ss.k_ring[l].add(first_idx * kv_width).cast::<c_void>(),
            tail_bytes,
            hipMemcpyDeviceToHost,
            cp_stream,
        );
        let rc2 = df.copy_sync(
            v_dst.cast::<c_void>(),
            ss.v_ring[l].add(first_idx * kv_width).cast::<c_void>(),
            tail_bytes,
            hipMemcpyDeviceToHost,
            cp_stream,
        );
        if rc1 != hipSuccess || rc2 != hipSuccess {
            return None;
        }
        if head_bytes > 0 {
            let rc3 = df.copy_sync(
                k_dst.add(tail_bytes).cast::<c_void>(),
                ss.k_ring[l].cast::<c_void>(),
                head_bytes,
                hipMemcpyDeviceToHost,
                cp_stream,
            );
            let rc4 = df.copy_sync(
                v_dst.add(tail_bytes).cast::<c_void>(),
                ss.v_ring[l].cast::<c_void>(),
                head_bytes,
                hipMemcpyDeviceToHost,
                cp_stream,
            );
            if rc3 != hipSuccess || rc4 != hipSuccess {
                return None;
            }
        }
    }
    Some(out)
}

/// Restore a previously captured DFlash2 KV window into the solo session's device ring.
/// Uses synchronous H2D copies so callers may free `data` immediately upon return.
pub unsafe fn snapshot_ring_restore(
    data: &[u8],
    upto: i64,
    stream: *mut c_void,
) -> Result<bool, String> {
    if !is_active() || data.is_empty() || upto <= 0 {
        return Ok(false);
    }
    let mtp_key = SOLO_MTP_PTR.load(Ordering::Relaxed);
    if mtp_key == 0 {
        return Ok(false);
    }
    let Some(hdr) = parse_ring_header(data) else {
        return Ok(false);
    };
    if hdr.n_layers != K_LAYERS || hdr.start_pos + hdr.rows as i64 != upto {
        return Ok(false);
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return Ok(false);
    };
    let mut df = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let kv_width = (df.n_kv * df.head_dim) as usize;
    if hdr.kv_width != kv_width || hdr.rows > df.ring_len as usize {
        return Ok(false);
    }
    df.ensure_session(mtp_key)?;
    let ring_mask = (df.ring_len as i64) - 1;
    let first_idx = (hdr.start_pos & ring_mask) as usize;
    let tail_rows = (df.ring_len as usize - first_idx).min(hdr.rows);
    let head_rows = hdr.rows - tail_rows;
    let plane_bytes = hdr.rows * kv_width * 2;
    let k_base = DFKV_HEADER_BYTES;
    let v_base = DFKV_HEADER_BYTES + K_LAYERS * plane_bytes;
    let tail_bytes = tail_rows * kv_width * 2;
    let head_bytes = head_rows * kv_width * 2;
    let k_ring = df.sessions[&mtp_key].k_ring;
    let v_ring = df.sessions[&mtp_key].v_ring;
    if !stream.is_null() {
        let _ = hipStreamSynchronize(stream as hipStream_t);
    }
    for l in 0..K_LAYERS {
        let k_src = data.as_ptr().add(k_base + l * plane_bytes);
        let v_src = data.as_ptr().add(v_base + l * plane_bytes);
        let rc1 = df.copy_sync(
            k_ring[l].add(first_idx * kv_width).cast::<c_void>(),
            k_src.cast::<c_void>(),
            tail_bytes,
            hipMemcpyHostToDevice,
            stream,
        );
        let rc2 = df.copy_sync(
            v_ring[l].add(first_idx * kv_width).cast::<c_void>(),
            v_src.cast::<c_void>(),
            tail_bytes,
            hipMemcpyHostToDevice,
            stream,
        );
        if rc1 != hipSuccess || rc2 != hipSuccess {
            return Err("dflash: snapshot_ring H2D restore failed".into());
        }
        if head_bytes > 0 {
            let rc3 = df.copy_sync(
                k_ring[l].cast::<c_void>(),
                k_src.add(tail_bytes).cast::<c_void>(),
                head_bytes,
                hipMemcpyHostToDevice,
                stream,
            );
            let rc4 = df.copy_sync(
                v_ring[l].cast::<c_void>(),
                v_src.add(tail_bytes).cast::<c_void>(),
                head_bytes,
                hipMemcpyHostToDevice,
                stream,
            );
            if rc3 != hipSuccess || rc4 != hipSuccess {
                return Err("dflash: snapshot_ring H2D wrap restore failed".into());
            }
        }
    }
    if let Some(ss) = df.sessions.get_mut(&mtp_key) {
        ss.ring_valid_start = hdr.start_pos;
        ss.ring_valid_end = upto;
        ss.last_stream = stream;
    }
    Ok(true)
}

unsafe extern "C" fn cb_dflash_kv_bytes(upto: i64) -> usize {
    snapshot_ring_bytes(upto)
}

unsafe extern "C" fn cb_dflash_kv_save(
    upto: i64,
    write_ctx: *mut c_void,
    write_fn: FnDflashKvWrite,
) -> c_int {
    let Some(buf) = snapshot_ring_save(upto) else {
        return 0;
    };
    write_fn(write_ctx, buf.as_ptr(), buf.len());
    1
}

unsafe extern "C" fn cb_dflash_kv_restore(
    data: *const u8,
    len: usize,
    upto: i64,
    stream: *mut c_void,
) -> c_int {
    if data.is_null() || len == 0 {
        return 0;
    }
    let slice = std::slice::from_raw_parts(data, len);
    match snapshot_ring_restore(slice, upto, stream) {
        Ok(true) => 1,
        Ok(false) => 0,
        Err(e) => {
            eprintln!("talus-qwen4exp: {e}");
            -1
        }
    }
}

/// Inject tapped features directly from the prefill buffer `pf_tap` (immune to concurrent
/// `OverlapWorker` verify runs flipping `LAST_TAP_IS_VERIFY` during `BPREFILL`).
pub unsafe fn prefill_from_pf(
    mtp_ptr: *mut c_void,
    n: i64,
    cell0: i64,
    prompt_len: i64,
    stream: *mut c_void,
) -> Result<bool, String> {
    if !is_active() {
        return Ok(false);
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return Ok(false);
    };
    let mut df = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let first_needed = if prompt_len > 0 {
        prompt_len - (df.window as i64) - 64
    } else {
        0
    };
    if cell0 + n <= first_needed {
        return Ok(true);
    }
    let keep = (n as usize).min(df.pf_tap_rows).min(K_PF_TAP_CAP);
    let skip = (n as usize).saturating_sub(keep);
    if keep > 0 {
        df.inject_from(
            mtp_ptr as usize,
            true,
            0,
            keep as i32,
            cell0 + skip as i64,
            stream,
        )?;
    }
    Ok(true)
}

/// Handle `RustMtp::prefill`: inject tapped features from the preceding prefill chunk or verify window.
pub unsafe fn prefill(
    mtp_ptr: *mut c_void,
    n: i64,
    cell0: i64,
    prompt_len: i64,
    stream: *mut c_void,
) -> Result<bool, String> {
    if !is_active() {
        return Ok(false);
    }
    let from_ver = LAST_TAP_IS_VERIFY.load(Ordering::Relaxed) && n <= K_VER_TAP_CAP as i64;
    if !from_ver {
        return prefill_from_pf(mtp_ptr, n, cell0, prompt_len, stream);
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return Ok(false);
    };
    let mut df = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let cnt = (n as i32).min(K_VER_TAP_CAP as i32);
    if cnt > 0 {
        df.inject_from(mtp_ptr as usize, false, 0, cnt, cell0, stream)?;
    }
    Ok(true)
}

/// Handle `RustMtp::draft` (solo greedy / sampled / draft_first).
#[allow(clippy::too_many_arguments)]
pub unsafe fn draft_solo(
    mtp_ptr: *mut c_void,
    toks: &[i32],
    pos0: i64,
    a: i32,
    max_want: i32,
    min_p: f32,
    out_drafts: &mut [i32],
    out_probs: Option<&mut [f32]>,
    out_hq: *mut i32,
    stream: *mut c_void,
) -> Result<Option<i32>, String> {
    if !is_active() {
        set_last_round_dflash(false);
        return Ok(None);
    }
    if mode() == DrafterMode::Hybrid {
        let max_depth = CLI_CFG.get().map(|c| c.hybrid_max_depth).unwrap_or(262_144);
        let sampled_df = std::env::var("TALUS_HYBRID_SAMPLED_DFLASH")
            .map(|s| s.trim() != "0")
            .unwrap_or(true);
        // Route deep context (`pos0 >= max_depth`), optionally sampled requests, and non-solo
        // batch slots (which route through `draft_slots_batch` gated by `use_for_batch_n`) to MTP.
        if !is_solo_mtp(mtp_ptr) || (!sampled_df && !out_hq.is_null()) || pos0 >= max_depth {
            set_last_round_dflash(false);
            return Ok(None);
        }
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        set_last_round_dflash(false);
        return Ok(None);
    };
    let mut df = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let keep = (a + 1).max(1);
    df.inject_from(mtp_ptr as usize, false, 0, keep, pos0, stream)?;
    let anchor = toks[a as usize];
    let n = df.run_draft_one(
        mtp_ptr,
        anchor,
        pos0 + keep as i64,
        Some(a.max(0) as usize),
        max_want,
        min_p,
        out_drafts,
        out_probs,
        out_hq,
        stream,
    )?;
    set_last_round_dflash(true);
    Ok(Some(n))
}

/// Snapshot the solo session's active DFlash2 KV ring window `[max(0, n_prompt - window)..n_prompt)`
/// to host memory after the first decode round injects row `n_prompt - 1`. Used only by exact-prompt resends.
pub unsafe fn exact_ring_save(n_prompt: i64) {
    if !is_active() || n_prompt <= 0 {
        return;
    }
    let mtp_key = SOLO_MTP_PTR.load(Ordering::Relaxed);
    if mtp_key == 0 {
        return;
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return;
    };
    let Ok(mut df) = mu.lock() else {
        return;
    };
    let Some(ss) = df.sessions.get(&mtp_key) else {
        return;
    };
    let kv_width = (df.n_kv * df.head_dim) as usize;
    let ring_len = df.ring_len as i64;
    let max_rows = (df.window as i64).min(ring_len);
    let rows = n_prompt.min(max_rows) as usize;
    if rows == 0 || kv_width == 0 {
        return;
    }
    let start_pos = n_prompt - rows as i64;
    let ring_mask = ring_len - 1;
    let first_idx = (start_pos & ring_mask) as usize;
    let tail_rows = (df.ring_len as usize - first_idx).min(rows);
    let head_rows = rows - tail_rows;
    let mut k_bufs: [Vec<u16>; K_LAYERS] = std::array::from_fn(|_| vec![0u16; rows * kv_width]);
    let mut v_bufs: [Vec<u16>; K_LAYERS] = std::array::from_fn(|_| vec![0u16; rows * kv_width]);
    let cp_stream = if !df.copy_stream.is_null() {
        df.copy_stream as *mut c_void
    } else {
        ss.last_stream
    };
    for l in 0..K_LAYERS {
        let rc1 = df.copy_sync(
            k_bufs[l].as_mut_ptr().cast::<c_void>(),
            ss.k_ring[l].add(first_idx * kv_width).cast::<c_void>(),
            tail_rows * kv_width * 2,
            hipMemcpyDeviceToHost,
            cp_stream,
        );
        let rc2 = df.copy_sync(
            v_bufs[l].as_mut_ptr().cast::<c_void>(),
            ss.v_ring[l].add(first_idx * kv_width).cast::<c_void>(),
            tail_rows * kv_width * 2,
            hipMemcpyDeviceToHost,
            cp_stream,
        );
        if rc1 != hipSuccess || rc2 != hipSuccess {
            return;
        }
        if head_rows > 0 {
            let rc3 = df.copy_sync(
                k_bufs[l]
                    .as_mut_ptr()
                    .add(tail_rows * kv_width)
                    .cast::<c_void>(),
                ss.k_ring[l].cast::<c_void>(),
                head_rows * kv_width * 2,
                hipMemcpyDeviceToHost,
                cp_stream,
            );
            let rc4 = df.copy_sync(
                v_bufs[l]
                    .as_mut_ptr()
                    .add(tail_rows * kv_width)
                    .cast::<c_void>(),
                ss.v_ring[l].cast::<c_void>(),
                head_rows * kv_width * 2,
                hipMemcpyDeviceToHost,
                cp_stream,
            );
            if rc3 != hipSuccess || rc4 != hipSuccess {
                return;
            }
        }
    }
    df.exact_ring = Some(ExactRingSnap {
        n_prompt,
        start_pos,
        rows,
        k: k_bufs,
        v: v_bufs,
    });
}

/// Restore the saved solo exact-prompt KV ring and draft directly from `anchor` at `n_prompt`
/// without re-injecting `ver_tap` (since rows `[0..n_prompt)` are already in the snapshot).
#[allow(clippy::too_many_arguments)]
pub unsafe fn draft_solo_exact(
    mtp_ptr: *mut c_void,
    n_prompt: i64,
    anchor: i32,
    max_want: i32,
    min_p: f32,
    out_drafts: &mut [i32],
    out_probs: Option<&mut [f32]>,
    out_hq: *mut i32,
    stream: *mut c_void,
) -> Result<Option<i32>, String> {
    if !is_active() || !solo_handles_prompt(n_prompt) {
        set_last_round_dflash(false);
        return Ok(None);
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        set_last_round_dflash(false);
        return Ok(None);
    };
    let mut df = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let Some(snap) = df.exact_ring.as_ref() else {
        set_last_round_dflash(false);
        return Ok(None);
    };
    if snap.n_prompt != n_prompt || snap.rows == 0 {
        set_last_round_dflash(false);
        return Ok(None);
    }
    let key = mtp_ptr as usize;
    df.ensure_session(key)?;
    let kv_width = (df.n_kv * df.head_dim) as usize;
    let ring_mask = (df.ring_len as i64) - 1;
    let first_idx = (df.exact_ring.as_ref().unwrap().start_pos & ring_mask) as usize;
    let rows = df.exact_ring.as_ref().unwrap().rows;
    let tail_rows = (df.ring_len as usize - first_idx).min(rows);
    let head_rows = rows - tail_rows;
    let k_ring = df.sessions[&key].k_ring;
    let v_ring = df.sessions[&key].v_ring;
    let snap = df.exact_ring.as_ref().unwrap();
    for l in 0..K_LAYERS {
        let rc1 = hipMemcpyAsync(
            k_ring[l].add(first_idx * kv_width).cast::<c_void>(),
            snap.k[l].as_ptr().cast::<c_void>(),
            tail_rows * kv_width * 2,
            hipMemcpyHostToDevice,
            stream as hipStream_t,
        );
        let rc2 = hipMemcpyAsync(
            v_ring[l].add(first_idx * kv_width).cast::<c_void>(),
            snap.v[l].as_ptr().cast::<c_void>(),
            tail_rows * kv_width * 2,
            hipMemcpyHostToDevice,
            stream as hipStream_t,
        );
        if rc1 != hipSuccess || rc2 != hipSuccess {
            return Err("dflash: exact_ring H2D restore failed".into());
        }
        if head_rows > 0 {
            let rc3 = hipMemcpyAsync(
                k_ring[l].cast::<c_void>(),
                snap.k[l]
                    .as_ptr()
                    .add(tail_rows * kv_width)
                    .cast::<c_void>(),
                head_rows * kv_width * 2,
                hipMemcpyHostToDevice,
                stream as hipStream_t,
            );
            let rc4 = hipMemcpyAsync(
                v_ring[l].cast::<c_void>(),
                snap.v[l]
                    .as_ptr()
                    .add(tail_rows * kv_width)
                    .cast::<c_void>(),
                head_rows * kv_width * 2,
                hipMemcpyHostToDevice,
                stream as hipStream_t,
            );
            if rc3 != hipSuccess || rc4 != hipSuccess {
                return Err("dflash: exact_ring H2D wrap restore failed".into());
            }
        }
    }
    let start_pos = snap.start_pos;
    if let Some(ss) = df.sessions.get_mut(&key) {
        ss.ring_valid_start = start_pos;
        ss.ring_valid_end = n_prompt;
        ss.last_stream = stream;
    }
    let n = df.run_draft_one(
        mtp_ptr, anchor, n_prompt, None, max_want, min_p, out_drafts, out_probs, out_hq, stream,
    )?;
    set_last_round_dflash(true);
    Ok(Some(n))
}

/// Draft the first speculative block after single-pass prefill + final-row LM head,
/// where prefill already tapped and injected all `[0..n_prompt)` rows into the DFlash2 KV ring.
#[allow(clippy::too_many_arguments)]
pub unsafe fn draft_solo_after_prefill(
    mtp_ptr: *mut c_void,
    n_prompt: i64,
    anchor: i32,
    max_want: i32,
    min_p: f32,
    out_drafts: &mut [i32],
    out_probs: Option<&mut [f32]>,
    out_hq: *mut i32,
    stream: *mut c_void,
) -> Result<Option<i32>, String> {
    if !is_active() || !solo_handles_prompt(n_prompt) {
        set_last_round_dflash(false);
        return Ok(None);
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        set_last_round_dflash(false);
        return Ok(None);
    };
    let mut df = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let n = df.run_draft_one(
        mtp_ptr, anchor, n_prompt, None, max_want, min_p, out_drafts, out_probs, out_hq, stream,
    )?;
    set_last_round_dflash(true);
    Ok(Some(n))
}

/// Handle `RustMtp::draft_slots_batch` (batched multi-slot drafting, up to 4 slots per weight pass).
pub unsafe fn draft_slots_batch(
    reqs: &[TkP4SlotDraftReq],
    hcn: i64,
    stream: *mut c_void,
) -> Result<bool, String> {
    if !use_for_batch_n(reqs.len()) {
        return Ok(false);
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return Ok(false);
    };
    let mut df = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let r_base = VER_R_BASE.load(Ordering::Relaxed);
    let row_bytes = (hcn as usize) * 4;
    // Step 1: batch-inject all slots' accepted verified rows into their KV rings in one weight pass.
    // Requests with `r_rows == null` are exact-end admissions whose KV rings already hold [0..p+keep).
    let mut inj_items: Vec<(usize, usize, i32, i64)> = Vec::with_capacity(reqs.len());
    for req in reqs {
        if req.slot_mtp.is_null() || req.keep < 1 {
            return Err("dflash batch: invalid slot request".into());
        }
        if req.r_rows.is_null() {
            df.ensure_session(req.slot_mtp as usize)?;
            continue;
        }
        let r_addr = req.r_rows as usize;
        let row0 = if r_base > 0 && r_addr >= r_base && row_bytes > 0 {
            (r_addr - r_base) / row_bytes
        } else {
            0
        };
        if row0 + (req.keep as usize) > K_VER_TAP_CAP {
            return Err(format!(
                "dflash batch: row0={row0} keep={} exceeds ver_tap cap",
                req.keep
            ));
        }
        inj_items.push((req.slot_mtp as usize, row0, req.keep, req.p));
    }
    if !inj_items.is_empty() {
        df.inject_from_batch(&inj_items, stream)?;
    }
    // Step 2: run batched DFlash2 forward passes in chunks of up to K_MAX_BATCH (4) slots.
    let total_sessions = reqs.len();
    let mut idx = 0usize;
    while idx < reqs.len() {
        let end = (idx + K_MAX_BATCH).min(reqs.len());
        df.run_draft_batch_chunk(&reqs[idx..end], total_sessions, stream)?;
        idx = end;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_drafter_cli_modes_and_overrides() {
        let mtp_only =
            parse_drafter_cli(&["talus-cli", "--mtp", "/path/mtp"], None, None, None, 2).unwrap();
        assert_eq!(mtp_only.mode, DrafterMode::MtpOnly);
        assert!(mtp_only.dflash_path.is_none());

        let df_only = parse_drafter_cli(
            &["talus-cli", "--dflash", "/path/df.gguf"],
            None,
            None,
            None,
            2,
        )
        .unwrap();
        assert_eq!(df_only.mode, DrafterMode::DFlashOnly);
        assert_eq!(df_only.dflash_path.as_deref(), Some("/path/df.gguf"));

        let hybrid = parse_drafter_cli(
            &[
                "talus-cli",
                "--mtp",
                "/path/mtp",
                "--dflash",
                "/path/df.gguf",
            ],
            None,
            None,
            Some(12_288),
            2,
        )
        .unwrap();
        assert_eq!(hybrid.mode, DrafterMode::Hybrid);
        assert_eq!(hybrid.dflash_path.as_deref(), Some("/path/df.gguf"));
        assert_eq!(hybrid.hybrid_max_depth, 12_288);
        assert_eq!(hybrid.hybrid_batch_dflash_max_c, 2);

        let force_mtp = parse_drafter_cli(
            &[
                "talus-cli",
                "--mtp",
                "/path/mtp",
                "--dflash",
                "/path/df.gguf",
                "--drafter",
                "mtp",
            ],
            None,
            None,
            None,
            2,
        )
        .unwrap();
        assert_eq!(force_mtp.mode, DrafterMode::MtpOnly);
        assert!(force_mtp.dflash_path.is_none());

        let force_df = parse_drafter_cli(
            &[
                "talus-cli",
                "--mtp",
                "/path/mtp",
                "--dflash-gguf",
                "/path/df.gguf",
                "--drafter",
                "dflash",
            ],
            None,
            None,
            None,
            2,
        )
        .unwrap();
        assert_eq!(force_df.mode, DrafterMode::DFlashOnly);

        assert!(parse_drafter_cli(
            &["talus-cli", "--mtp", "/path/mtp", "--drafter", "dflash"],
            None,
            None,
            None,
            2,
        )
        .is_err());

        assert!(
            parse_drafter_cli(&["talus-cli", "--drafter", "bogus"], None, None, None, 2,).is_err()
        );
    }

    #[test]
    fn dflash2_policy_greedy_vs_sampled_stopping_rule() {
        let mut greedy = Dflash2Policy::new(false);
        let high = [0.999f32; 7];
        assert_eq!(greedy.choose_solo(&high, 7, 1024, false), 7);

        let high15 = [0.999f32; 15];
        assert_eq!(greedy.choose_solo(&high15, 15, 1024, true), 15);

        let mut sampled = Dflash2Policy::new(true);
        // Low score at position 0 must stop immediately under the strict stopping rule.
        let low_first = [0.05f32, 0.999, 0.999, 0.999, 0.999, 0.999, 0.999];
        assert_eq!(sampled.choose_solo(&low_first, 7, 1024, false), 0);
        assert_eq!(sampled.choose_solo(&low_first, 7, 1024, true), 0);
    }

    #[test]
    fn dflash_ring_blob_header_roundtrip_and_validation() {
        let hdr = RingBlobHeader {
            n_layers: K_LAYERS,
            kv_width: 256,
            start_pos: 805,
            rows: 2048,
        };
        let raw_hdr = encode_ring_header(hdr);
        let plane = hdr.rows * hdr.kv_width * 2;
        let mut blob = vec![0u8; DFKV_HEADER_BYTES + 2 * hdr.n_layers * plane];
        blob[..DFKV_HEADER_BYTES].copy_from_slice(&raw_hdr);
        assert_eq!(parse_ring_header(&blob), Some(hdr));

        // Truncated blob and bad magic/version must be rejected cleanly.
        assert_eq!(parse_ring_header(&blob[..blob.len() - 1]), None);
        let mut bad_magic = blob.clone();
        bad_magic[0] = b'X';
        assert_eq!(parse_ring_header(&bad_magic), None);
        let mut bad_ver = blob;
        bad_ver[4] = 99;
        assert_eq!(parse_ring_header(&bad_ver), None);
    }

    #[test]
    fn dflash_ring_validity_tracks_wrap_rewind_and_jump() {
        let mut ss = SessionState {
            k_ring: [ptr::null_mut(); K_LAYERS],
            v_ring: [ptr::null_mut(); K_LAYERS],
            draft_graph_greedy: ptr::null_mut(),
            draft_graph_greedy_sub: ptr::null_mut(),
            draft_graph_samp: ptr::null_mut(),
            draft_graph_samp_sub: ptr::null_mut(),
            draft_graph_greedy_b16: ptr::null_mut(),
            draft_graph_greedy_sub_b16: ptr::null_mut(),
            draft_graph_samp_b16: ptr::null_mut(),
            draft_graph_samp_sub_b16: ptr::null_mut(),
            inj_graphs: [ptr::null_mut(); 17],
            graph_head: ptr::null(),
            graph_stream: ptr::null_mut(),
            recent_misses: 0,
            tau: 0.0,
            seed: 0,
            ctr: 0,
            policy: Dflash2Policy::new(false),
            burst_b8_rounds: 0,
            burst_b16_rounds: 0,
            burst_pos_offered: [0; 15],
            burst_pos_accepted: [0; 15],
            burst_last_n: 0,
            ring_valid_start: 0,
            ring_valid_end: 0,
            last_stream: ptr::null_mut(),
            allocs: AllocLedger::default(),
        };
        // Cold prefill [0..2858) then 1500 generated tokens -> [262..4358) in a 4096 ring.
        ss.note_written(0, 2858, 4096, ptr::null_mut());
        assert_eq!((ss.ring_valid_start, ss.ring_valid_end), (0, 2858));
        ss.note_written(2858, 1500, 4096, ptr::null_mut());
        assert_eq!((ss.ring_valid_start, ss.ring_valid_end), (262, 4358));
        // Checkpoint 2853 needs [805..2853), still inside [262..4358).
        assert!(ss.ring_valid_start <= 805 && 2853 <= ss.ring_valid_end);
        // Discontinuous jump resets the valid interval cleanly.
        ss.note_written(9000, 5, 4096, ptr::null_mut());
        assert_eq!((ss.ring_valid_start, ss.ring_valid_end), (9000, 9005));
    }
}
