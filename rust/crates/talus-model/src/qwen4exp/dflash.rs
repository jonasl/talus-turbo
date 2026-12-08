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
    hipFree, hipFreeHost, hipGetLastError, hipGraphDestroy, hipGraphExecDestroy, hipGraphExec_t,
    hipGraphInstantiate, hipGraphLaunch, hipGraph_t, hipHostMalloc, hipMalloc, hipMemcpy,
    hipMemcpyAsync, hipMemcpyDeviceToDevice, hipMemcpyDeviceToHost, hipMemcpyHostToDevice,
    hipMemset, hipStreamBeginCapture, hipStreamCaptureMode, hipStreamEndCapture,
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
type FnDynConv = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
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
type FnKvStore = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *mut f32,
    *mut f32,
    i32,
    i32,
    *const i32,
    i32,
    *mut c_void,
) -> i32;
type FnBlockAttnRows = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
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
type FnAddInplace =
    unsafe extern "C" fn(*mut c_void, *mut f32, *const f32, i64, *mut c_void) -> i32;
type FnBlockTokens =
    unsafe extern "C" fn(*mut c_void, *const i32, *mut i32, i32, i32, *mut c_void) -> i32;
type FnSetI32 = unsafe extern "C" fn(*mut c_void, *mut i32, i32, *mut c_void) -> i32;
type FnTop16 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    i32,
    i32,
    *const i32,
    *mut i32,
    *mut f32,
    *mut c_void,
) -> i32;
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
type FnMtpEmbedBuf =
    unsafe extern "C" fn(*mut c_void, *const i32, c_int, *mut f32, *mut c_void) -> c_int;
type FnDflashTap = unsafe extern "C" fn(i64, *const f32, c_int, c_int, *mut c_void);
type FnDflashVerRun = unsafe extern "C" fn(*const f32);
type FnDflashCopySession = unsafe extern "C" fn(*mut c_void, *mut c_void);
type FnDflashInstall = unsafe extern "C" fn(FnDflashTap, FnDflashVerRun, FnDflashCopySession);

#[derive(Clone, Copy)]
struct DfFfi {
    rms_rows: FnRmsRows,
    rms_rows_q8: FnRmsRowsQ8,
    sum5_rms_q8: FnSum5RmsQ8,
    dyn_conv: FnDynConv,
    dyn_conv_q8: FnDynConvQ8,
    qk_norm_rope: FnQkNormRope,
    kv_store: FnKvStore,
    block_attn_rows: FnBlockAttnRows,
    attn_scratch_rows: FnAttnScratchRows,
    swiglu_q8: FnSwigluQ8,
    add_inplace: FnAddInplace,
    block_tokens: FnBlockTokens,
    set_i32: FnSetI32,
    top16: FnTop16,
    select_chain: FnSelectChain,
    select_chain_q: FnSelectChainQ,
    dequant_q4k_f16: FnDequantQ4kF16,
    gemm_f16: FnGemmF16,
    mtp_head_info: FnMtpHeadInfo,
    mtp_embed_buf: FnMtpEmbedBuf,
}

impl DfFfi {
    unsafe fn load(h: *mut c_void) -> Result<Self, String> {
        Ok(Self {
            rms_rows: load_sym_from(h, "tk_q36_dflash_rms_rows")?,
            rms_rows_q8: load_sym_from(h, "tk_q36_dflash_rms_rows_q8")?,
            sum5_rms_q8: load_sym_from(h, "tk_q36_dflash_sum5_rms_q8")?,
            dyn_conv: load_sym_from(h, "tk_q36_dflash_dyn_conv")?,
            dyn_conv_q8: load_sym_from(h, "tk_q36_dflash_dyn_conv_q8")?,
            qk_norm_rope: load_sym_from(h, "tk_q36_dflash_qk_norm_rope")?,
            kv_store: load_sym_from(h, "tk_q36_dflash_kv_store")?,
            block_attn_rows: load_sym_from(h, "tk_q36_dflash_block_attn_rows")?,
            attn_scratch_rows: load_sym_from(h, "tk_q36_dflash_attn_scratch_floats_rows")?,
            swiglu_q8: load_sym_from(h, "tk_q36_dflash_swiglu_q8")?,
            add_inplace: load_sym_from(h, "tk_q36_dflash_add_inplace")?,
            block_tokens: load_sym_from(h, "tk_q36_dflash_block_tokens")?,
            set_i32: load_sym_from(h, "tk_q36_dflash_set_i32")?,
            top16: load_sym_from(h, "tk_q36_dflash_top16")?,
            select_chain: load_sym_from(h, "tk_q36_dflash_select_chain")?,
            select_chain_q: load_sym_from(h, "tk_q36_dflash_select_chain_q")?,
            dequant_q4k_f16: load_sym_from(h, "tk_q36_dflash_dequant_q4k_f16")?,
            gemm_f16: load_sym_from(h, "tk_q36_dflash_gemm_f16")?,
            mtp_head_info: load_sym_from(h, "tk_qwen4exp_p4_mtp_head_info")?,
            mtp_embed_buf: load_sym_from(h, "tk_qwen4exp_p4_mtp_embed_buf")?,
        })
    }
}

#[derive(Clone, Copy)]
struct Mat {
    d: *mut u8,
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

struct SessionState {
    k_ring: [*mut f32; K_LAYERS],
    v_ring: [*mut f32; K_LAYERS],
    draft_graph_greedy: hipGraphExec_t,
    draft_graph_samp: hipGraphExec_t,
    graph_head: *const c_void,
    graph_stream: *mut c_void,
    tau: f32,
    seed: u32,
    ctr: u32,
    allocs: Vec<*mut c_void>,
}

struct Q4DFlash {
    df: DfFfi,
    p4: P4Ffi,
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
    // Model weights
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
    cand_id: *mut i32,  // K_MAX_BATCH * B * 16
    cand_u: *mut f32,   // K_MAX_BATCH * B * 16
    q_prop: *mut f32,   // B * 16 (probabilistic acceptance for solo sampled)
    chain_sc: *mut f32, // K_MAX_BATCH * B
    block_tok: *mut i32,
    anchor_d: *mut i32, // K_MAX_BATCH
    pos_d: *mut i32,    // K_MAX_BATCH
    out_d: *mut i32,    // K_MAX_BATCH * B
    tau_d: *mut f32,
    seed_d: *mut u32,
    ctr_d: *mut u32,
    // Pinned host staging
    h_out: *mut i32,    // K_MAX_BATCH * B
    h_sc: *mut f32,     // K_MAX_BATCH * B
    h_cand: *mut i32,   // B * 16
    h_qprop: *mut f32,  // B * 16
    h_anchor: *mut i32, // K_MAX_BATCH
    h_pos: *mut i32,    // K_MAX_BATCH
    h_tau: *mut f32,
    h_seed: *mut u32,
    h_ctr: *mut u32,
    // Per-slot sessions keyed by MtpDrafter* address
    sessions: HashMap<usize, SessionState>,
    allocs: Vec<*mut c_void>,
    host_allocs: Vec<*mut c_void>,
}

unsafe impl Send for Q4DFlash {}

static GLOBAL_DF: OnceLock<Option<Mutex<Q4DFlash>>> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
static LAST_TAP_IS_VERIFY: AtomicBool = AtomicBool::new(false);
static VER_R_BASE: AtomicUsize = AtomicUsize::new(0);
static TARGET_LAYERS_CACHE: OnceLock<[i64; K_TAPS]> = OnceLock::new();

pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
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

fn dflash_env_path() -> Option<String> {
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

unsafe fn hip_alloc<T>(count: usize, allocs: &mut Vec<*mut c_void>) -> Result<*mut T, String> {
    let bytes = count.max(1) * std::mem::size_of::<T>();
    let mut p: *mut c_void = ptr::null_mut();
    let rc = hipMalloc(&mut p, bytes);
    if rc != hipSuccess || p.is_null() {
        return Err(format!("dflash: hipMalloc({bytes}) failed ({rc:?})"));
    }
    let _ = hipMemset(p, 0, bytes);
    allocs.push(p);
    Ok(p.cast::<T>())
}

unsafe fn hip_alloc_host<T>(count: usize, allocs: &mut Vec<*mut c_void>) -> Result<*mut T, String> {
    let bytes = count.max(1) * std::mem::size_of::<T>();
    let mut p: *mut c_void = ptr::null_mut();
    let rc = hipHostMalloc(&mut p, bytes, 0);
    if rc != hipSuccess || p.is_null() {
        return Err(format!("dflash: hipHostMalloc({bytes}) failed ({rc:?})"));
    }
    ptr::write_bytes(p.cast::<u8>(), 0, bytes);
    allocs.push(p);
    Ok(p.cast::<T>())
}

unsafe fn upload_bytes(src: &[u8], allocs: &mut Vec<*mut c_void>) -> Result<*mut u8, String> {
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

/// Initialize the global Qwen4 DFlash2 drafter if `TALUS_Q4_DFLASH` is set.
pub(crate) unsafe fn maybe_init(lib_handle: *mut c_void, p4: P4Ffi) {
    let Some(path) = dflash_env_path() else {
        return;
    };
    let _ = GLOBAL_DF.get_or_init(|| match init_inner(&path, lib_handle, p4) {
        Ok(df) => {
            let _ = TARGET_LAYERS_CACHE.set(df.target_layers);
            if let Ok(install) = load_sym_from::<FnDflashInstall>(lib_handle, "tk_qwen4exp_dflash_install") {
                install(cb_dflash_tap_verify, cb_dflash_note_ver_run, cb_dflash_copy_session);
            }
            ACTIVE.store(true, Ordering::Release);
            eprintln!(
                "talus-qwen4exp: DFlash2 loaded ({path}): {}L d={} ff={} H={}:{} B={} causal={} mask={} taps={:?} batch_min_p={:.2}",
                K_LAYERS,
                df.d_model,
                df.d_ff,
                df.n_heads,
                df.n_kv,
                df.block_size,
                df.causal,
                df.mask_token_id,
                df.target_layers,
                df.batch_min_p,
            );
            Some(Mutex::new(df))
        }
        Err(e) => {
            eprintln!("talus-qwen4exp: DFlash2 init failed ({e}); keeping MTP");
            None
        }
    });
}

unsafe fn init_inner(path: &str, lib_handle: *mut c_void, p4: P4Ffi) -> Result<Q4DFlash, String> {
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

    let mut allocs: Vec<*mut c_void> = Vec::new();
    let mut host_allocs: Vec<*mut c_void> = Vec::new();

    let load_f32 =
        |name: &str, want: usize, allocs: &mut Vec<*mut c_void>| -> Result<*mut f32, String> {
            let ti = f.tensor(name).ok_or_else(|| format!("missing {name}"))?;
            if ti.ggml_type_u32() != 0 || ti.n_elements() as usize != want {
                return Err(format!("{name}: want F32 x {want}"));
            }
            let raw = f.tensor_data(ti).map_err(|e| format!("{name}: {e}"))?;
            Ok(upload_bytes(raw, allocs)?.cast::<f32>())
        };

    let load_mat =
        |name: &str, n_in: i32, n_out: i32, allocs: &mut Vec<*mut c_void>| -> Result<Mat, String> {
            let ti = f.tensor(name).ok_or_else(|| format!("missing {name}"))?;
            let dims = ti.dimensions();
            if dims.len() < 2 || dims[0] as i32 != n_in || dims[1] as i32 != n_out {
                return Err(format!("{name}: shape {dims:?} != [{n_in}, {n_out}]"));
            }
            let raw = f.tensor_data(ti).map_err(|e| format!("{name}: {e}"))?;
            let d = upload_bytes(raw, allocs)?;
            Ok(Mat {
                d,
                qtype: ti.ggml_type_u32() as i32,
                n_in,
                n_out,
            })
        };

    // Slice fc.weight [5 * d_model, d_model] into 5 [d_model, d_model] matrices + FP16 copies for fast prefill inject.
    let mut tap_proj = [Mat {
        d: ptr::null_mut(),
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
        let mut sl = vec![0u8; sb * n];
        for j in 0..K_TAPS {
            for r in 0..n {
                let off = r * rb + j * sb;
                sl[r * sb..(r + 1) * sb].copy_from_slice(&src[off..off + sb]);
            }
            let d = upload_bytes(&sl, &mut allocs)?;
            tap_proj[j] = Mat {
                d,
                qtype: qtype as i32,
                n_in: d_model,
                n_out: d_model,
            };
            if qtype == 12 {
                let wf16 = hip_alloc::<u16>(n * n, &mut allocs)?;
                let _ = (df_ffi.dequant_q4k_f16)(
                    ptr::null_mut(),
                    d.cast(),
                    wf16,
                    d_model,
                    d_model,
                    ptr::null_mut(),
                );
                tap_proj_f16[j] = wf16;
            }
        }
    }

    let tap_norm = load_f32("enc.output_norm.weight", d_model as usize, &mut allocs)?;
    let out_norm = load_f32("output_norm.weight", d_model as usize, &mut allocs)?;
    let sel_hidden = load_mat("selector_hidden.weight", d_model, 256, &mut allocs)?;

    let load_selector = |name: &str, allocs: &mut Vec<*mut c_void>| -> Result<*mut u8, String> {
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
    let mut layers = [DfLayer {
        norm_q: ptr::null_mut(),
        w_dyn: Mat {
            d: ptr::null_mut(),
            qtype: 0,
            n_in: 0,
            n_out: 0,
        },
        conv_base: ptr::null_mut(),
        wq: Mat {
            d: ptr::null_mut(),
            qtype: 0,
            n_in: 0,
            n_out: 0,
        },
        wk: Mat {
            d: ptr::null_mut(),
            qtype: 0,
            n_in: 0,
            n_out: 0,
        },
        wv: Mat {
            d: ptr::null_mut(),
            qtype: 0,
            n_in: 0,
            n_out: 0,
        },
        wk_f16: ptr::null_mut(),
        wv_f16: ptr::null_mut(),
        q_norm: ptr::null_mut(),
        k_norm: ptr::null_mut(),
        wo: Mat {
            d: ptr::null_mut(),
            qtype: 0,
            n_in: 0,
            n_out: 0,
        },
        norm_ffn: ptr::null_mut(),
        w_ffn_dyn: Mat {
            d: ptr::null_mut(),
            qtype: 0,
            n_in: 0,
            n_out: 0,
        },
        ffn_conv_base: ptr::null_mut(),
        w_gate: Mat {
            d: ptr::null_mut(),
            qtype: 0,
            n_in: 0,
            n_out: 0,
        },
        w_up: Mat {
            d: ptr::null_mut(),
            qtype: 0,
            n_in: 0,
            n_out: 0,
        },
        w_down: Mat {
            d: ptr::null_mut(),
            qtype: 0,
            n_in: 0,
            n_out: 0,
        },
    }; K_LAYERS];

    for (l, slot) in layers.iter_mut().enumerate() {
        let p = format!("blk.{l}.");
        let wk = load_mat(&format!("{p}attn_k.weight"), d_model, kv_out, &mut allocs)?;
        let wv = load_mat(&format!("{p}attn_v.weight"), d_model, kv_out, &mut allocs)?;
        let mut wk_f16 = ptr::null_mut();
        let mut wv_f16 = ptr::null_mut();
        if wk.qtype == 12 {
            wk_f16 = hip_alloc::<u16>((d_model * kv_out) as usize, &mut allocs)?;
            let _ = (df_ffi.dequant_q4k_f16)(
                ptr::null_mut(),
                wk.d.cast(),
                wk_f16,
                d_model,
                kv_out,
                ptr::null_mut(),
            );
        }
        if wv.qtype == 12 {
            wv_f16 = hip_alloc::<u16>((d_model * kv_out) as usize, &mut allocs)?;
            let _ = (df_ffi.dequant_q4k_f16)(
                ptr::null_mut(),
                wv.d.cast(),
                wv_f16,
                d_model,
                kv_out,
                ptr::null_mut(),
            );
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
    let mut ctx_part = [ptr::null_mut(); K_TAPS];
    let max_inj_rows: i32 = 16;
    for j in 0..K_TAPS {
        ver_tap[j] = hip_alloc::<f32>(K_VER_TAP_CAP * d_model as usize, &mut allocs)?;
        pf_tap[j] = hip_alloc::<f32>(K_PF_TAP_CAP * d_model as usize, &mut allocs)?;
        ctx_part[j] = hip_alloc::<f32>((max_inj_rows * d_model) as usize, &mut allocs)?;
    }
    let ctx_vec = hip_alloc::<f32>((max_inj_rows * d_model) as usize, &mut allocs)?;

    // Prefill FP16 WMMA injection scratch
    let pf_x_f16 = hip_alloc::<u16>(K_PF_TAP_CAP * d_model as usize, &mut allocs)?;
    let pf_ctx_f32 = hip_alloc::<f32>(K_PF_TAP_CAP * d_model as usize, &mut allocs)?;
    let pf_k_f32 = hip_alloc::<f32>(K_PF_TAP_CAP * kv_out as usize, &mut allocs)?;
    let pf_v_f32 = hip_alloc::<f32>(K_PF_TAP_CAP * kv_out as usize, &mut allocs)?;

    let b = block_size as usize;
    let mb = K_MAX_BATCH * b; // 32 rows max per batched pass
    let max_r = (max_inj_rows as usize).max(mb);
    let max_k = (d_model as usize).max(d_ff as usize);
    let q8_row = (max_k / 32) * 36;
    let q8_row_bytes_e = (d_model as usize / 32) * 36;

    let x = hip_alloc::<f32>(mb * d_model as usize, &mut allocs)?;
    let h_q = hip_alloc::<f32>(mb * d_model as usize, &mut allocs)?;
    let x_q8 = hip_alloc::<u8>(max_r * q8_row, &mut allocs)?;
    let h_x_q8 = hip_alloc::<u8>(K_MAX_BATCH * (b - 1) * q8_row_bytes_e, &mut allocs)?;
    let dyn_w = hip_alloc::<f32>(mb * dyn_out as usize, &mut allocs)?;
    let dyn_f = hip_alloc::<f32>(mb * dyn_out as usize, &mut allocs)?;
    let conv_out = hip_alloc::<f32>(mb * d_model as usize, &mut allocs)?;
    let q = hip_alloc::<f32>(mb * q_out as usize, &mut allocs)?;
    let k = hip_alloc::<f32>(max_r * kv_out as usize, &mut allocs)?;
    let v = hip_alloc::<f32>(max_r * kv_out as usize, &mut allocs)?;
    let att_part_n = (df_ffi.attn_scratch_rows)(n_heads, head_dim, window, block_size);
    let att_part = hip_alloc::<f32>(att_part_n, &mut allocs)?;
    let att = hip_alloc::<f32>(mb * q_out as usize, &mut allocs)?;
    let ffn_out = hip_alloc::<f32>(mb * d_model as usize, &mut allocs)?;
    let g_buf = hip_alloc::<f32>(mb * d_ff as usize, &mut allocs)?;
    let u_buf = hip_alloc::<f32>(mb * d_ff as usize, &mut allocs)?;
    let s_buf = hip_alloc::<f32>(mb * d_ff as usize, &mut allocs)?;
    let trans_gate = hip_alloc::<f32>(K_MAX_BATCH * b * 256, &mut allocs)?;
    let cand_id = hip_alloc::<i32>(K_MAX_BATCH * b * 16, &mut allocs)?;
    let cand_u = hip_alloc::<f32>(K_MAX_BATCH * b * 16, &mut allocs)?;
    let q_prop = hip_alloc::<f32>(b * 16, &mut allocs)?;
    let chain_sc = hip_alloc::<f32>(K_MAX_BATCH * b, &mut allocs)?;
    let block_tok = hip_alloc::<i32>(mb, &mut allocs)?;
    let anchor_d = hip_alloc::<i32>(K_MAX_BATCH, &mut allocs)?;
    let pos_d = hip_alloc::<i32>(K_MAX_BATCH, &mut allocs)?;
    let out_d = hip_alloc::<i32>(K_MAX_BATCH * b, &mut allocs)?;
    let tau_d = hip_alloc::<f32>(1, &mut allocs)?;
    let seed_d = hip_alloc::<u32>(1, &mut allocs)?;
    let ctr_d = hip_alloc::<u32>(1, &mut allocs)?;

    let h_out = hip_alloc_host::<i32>(K_MAX_BATCH * b, &mut host_allocs)?;
    let h_sc = hip_alloc_host::<f32>(K_MAX_BATCH * b, &mut host_allocs)?;
    let h_cand = hip_alloc_host::<i32>(b * 16, &mut host_allocs)?;
    let h_qprop = hip_alloc_host::<f32>(b * 16, &mut host_allocs)?;
    let h_anchor = hip_alloc_host::<i32>(K_MAX_BATCH, &mut host_allocs)?;
    let h_pos = hip_alloc_host::<i32>(K_MAX_BATCH, &mut host_allocs)?;
    let h_tau = hip_alloc_host::<f32>(1, &mut host_allocs)?;
    let h_seed = hip_alloc_host::<u32>(1, &mut host_allocs)?;
    let h_ctr = hip_alloc_host::<u32>(1, &mut host_allocs)?;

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
        pf_tap_rows: 0,
        pf_x_f16,
        pf_ctx_f32,
        pf_k_f32,
        pf_v_f32,
        max_inj_rows,
        q8_row_bytes_e,
        ctx_part,
        ctx_vec,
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
        cand_id,
        cand_u,
        q_prop,
        chain_sc,
        block_tok,
        anchor_d,
        pos_d,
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
        h_tau,
        h_seed,
        h_ctr,
        sessions: HashMap::new(),
        allocs,
        host_allocs,
    })
}

impl Q4DFlash {
    unsafe fn ensure_logits(&mut self, rows: usize, nv: usize) -> Result<(), String> {
        let need = rows * nv;
        if self.logits_cap >= need && !self.logits.is_null() {
            return Ok(());
        }
        // Allocate enough for K_MAX_BATCH * (block_size - 1) rows once to avoid re-allocating.
        let cap = (K_MAX_BATCH * (self.block_size as usize - 1)).max(rows) * nv;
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
        let mut allocs = Vec::with_capacity(2 * K_LAYERS);
        let mut k_ring = [ptr::null_mut(); K_LAYERS];
        let mut v_ring = [ptr::null_mut(); K_LAYERS];
        for l in 0..K_LAYERS {
            k_ring[l] = hip_alloc::<f32>(ring_elems, &mut allocs)?;
            v_ring[l] = hip_alloc::<f32>(ring_elems, &mut allocs)?;
        }
        self.sessions.insert(
            key,
            SessionState {
                k_ring,
                v_ring,
                draft_graph_greedy: ptr::null_mut(),
                draft_graph_samp: ptr::null_mut(),
                graph_head: ptr::null(),
                graph_stream: ptr::null_mut(),
                tau: 0.0,
                seed: 0,
                ctr: 0,
                allocs,
            },
        );
        Ok(())
    }

    unsafe fn mm_preq8(&self, w: &Mat, out: *mut f32, ncols: i32, stream: *mut c_void) {
        let _ = (self.p4.g_mmvq)(
            w.qtype,
            w.d.cast::<c_void>(),
            self.x_q8.cast::<c_void>(),
            out,
            w.n_in,
            w.n_out,
            ncols,
            stream,
        );
    }

    unsafe fn mm_preq8_buf(
        &self,
        w: &Mat,
        xq: *const u8,
        out: *mut f32,
        ncols: i32,
        stream: *mut c_void,
    ) {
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
        self.ensure_session(key)?;
        let k_ring = self.sessions[&key].k_ring;
        let v_ring = self.sessions[&key].v_ring;
        let e = self.d_model;
        let kv = self.n_kv * self.head_dim;

        // Fast FP16 WMMA path for wide prefill injections (> 16 rows): ~3 ms for 2048 rows vs ~500 ms via MMVQ.
        if count > 16
            && (count as usize) <= K_PF_TAP_CAP
            && !self.tap_proj_f16[0].is_null()
            && !self.layers[0].wk_f16.is_null()
        {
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
                let _ = (self.df.kv_store)(
                    ptr::null_mut(),
                    self.pf_k_f32,
                    self.pf_v_f32,
                    k_ring[l],
                    v_ring[l],
                    kv,
                    count,
                    self.pos_d,
                    self.ring_len,
                    stream,
                );
            }
            return Ok(());
        }

        // Small-row Q8_1 MMVQ path (1..16 rows during decode steps).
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
                let _ = (self.df.kv_store)(
                    ptr::null_mut(),
                    self.k,
                    self.v,
                    k_ring[l],
                    v_ring[l],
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

    /// Record the 5-layer DFlash2 body + head + selector for `ng` batched sessions (`1..=K_MAX_BATCH`).
    /// For `ng == 1`, this is capturable inside a HIP graph (fixed pointers, no host sync).
    #[allow(clippy::too_many_arguments)]
    unsafe fn record_draft_batch(
        &self,
        mtp_ptrs: &[*mut c_void],
        k_rings: &[[*mut f32; K_LAYERS]],
        v_rings: &[[*mut f32; K_LAYERS]],
        head_ptr: *const c_void,
        head_type: i32,
        n_vocab: i64,
        dvocab: *const i32,
        sampled: bool,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let ng = mtp_ptrs.len();
        let b = self.block_size;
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

        for g in 0..ng {
            let _ = (self.df.block_tokens)(
                ptr::null_mut(),
                self.anchor_d.add(g),
                self.block_tok.add(g * bu),
                b,
                self.mask_token_id,
                stream,
            );
        }
        if (self.df.mtp_embed_buf)(mtp_ptrs[0], self.block_tok, rows, self.x, stream) != 0 {
            return Err("dflash: mtp_embed_buf failed".into());
        }

        for l in 0..K_LAYERS {
            let lay = &self.layers[l];
            let _ = (self.df.rms_rows_q8)(
                ptr::null_mut(),
                self.x,
                lay.norm_q,
                self.h_q,
                self.x_q8.cast::<c_void>(),
                e,
                rows,
                eps,
                stream,
            );
            self.mm_preq8(&lay.w_dyn, self.dyn_w, rows, stream);
            let _ = (self.df.dyn_conv_q8)(
                ptr::null_mut(),
                self.h_q,
                self.dyn_w,
                lay.conv_base,
                self.conv_out,
                self.x_q8.cast::<c_void>(),
                e,
                rows,
                self.conv_group,
                0,
                stream,
            );
            self.mm_preq8(&lay.wq, self.q, rows, stream);
            self.mm_preq8(&lay.wk, self.k, rows, stream);
            self.mm_preq8(&lay.wv, self.v, rows, stream);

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
                let _ = (self.df.kv_store)(
                    ptr::null_mut(),
                    kg,
                    vg,
                    k_rings[g][l],
                    v_rings[g][l],
                    kv_w as i32,
                    b,
                    posg,
                    self.ring_len,
                    stream,
                );
                let rc = (self.df.block_attn_rows)(
                    ptr::null_mut(),
                    qg,
                    k_rings[g][l],
                    v_rings[g][l],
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
                    stream,
                );
                if rc != 0 {
                    return Err(format!("dflash: block_attn_rows failed ({rc})"));
                }
            }

            self.mm(&lay.wo, self.att, self.ffn_out, rows, stream);
            let _ = (self.df.dyn_conv)(
                ptr::null_mut(),
                self.ffn_out,
                self.dyn_w,
                lay.conv_base,
                self.conv_out,
                e,
                rows,
                self.conv_group,
                1,
                stream,
            );
            let _ = (self.df.add_inplace)(
                ptr::null_mut(),
                self.x,
                self.conv_out,
                (rows * e) as i64,
                stream,
            );

            let _ = (self.df.rms_rows_q8)(
                ptr::null_mut(),
                self.x,
                lay.norm_ffn,
                self.h_q,
                self.x_q8.cast::<c_void>(),
                e,
                rows,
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
                rows,
                self.conv_group,
                0,
                stream,
            );
            self.mm_preq8(&lay.w_gate, self.g_buf, rows, stream);
            self.mm_preq8(&lay.w_up, self.u_buf, rows, stream);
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
            let _ = (self.df.dyn_conv)(
                ptr::null_mut(),
                self.ffn_out,
                self.dyn_f,
                lay.ffn_conv_base,
                self.conv_out,
                e,
                rows,
                self.conv_group,
                1,
                stream,
            );
            let _ = (self.df.add_inplace)(
                ptr::null_mut(),
                self.x,
                self.conv_out,
                (rows * e) as i64,
                stream,
            );
        }

        // Final norm + skip row 0 per slot for sel_hidden & head (7 rows/slot instead of 8 = -12.5% head work).
        let cs = stream as hipStream_t;
        let q8_r = self.q8_row_bytes_e;
        let head_xq: *const u8 = if ng == 1 {
            let _ = (self.df.rms_rows_q8)(
                ptr::null_mut(),
                self.x.add(eu),
                self.out_norm,
                self.h_q.add(eu),
                self.h_x_q8.cast::<c_void>(),
                e,
                b1,
                eps,
                stream,
            );
            self.h_x_q8
        } else {
            let _ = (self.df.rms_rows_q8)(
                ptr::null_mut(),
                self.x,
                self.out_norm,
                self.h_q,
                self.x_q8.cast::<c_void>(),
                e,
                rows,
                eps,
                stream,
            );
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

        // sel_hidden: for ng == 1, write directly to trans_gate + 256 so k_select_chain reads gate[1..7].
        // For ng > 1, write compactly to trans_gate then pass slot slice with row 1..7.
        if ng == 1 {
            self.mm_preq8_buf(
                &self.sel_hidden,
                head_xq,
                self.trans_gate.add(256),
                b1,
                stream,
            );
        } else {
            self.mm_preq8_buf(&self.sel_hidden, head_xq, self.trans_gate, hrows, stream);
        }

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

        let nv = n_vocab as usize;
        for g in 0..ng {
            let lg = self.logits.add(g * b1u * nv);
            let cg = self.cand_id.add(g * bu * 16);
            let ug = self.cand_u.add(g * bu * 16);
            let _ = (self.df.top16)(
                ptr::null_mut(),
                lg,
                n_vocab as i32,
                -b1,
                dvocab,
                cg,
                ug,
                stream,
            );

            // k_select_chain reads gate[1..b1]. For ng==1 gate is at trans_gate (rows 1..7 filled at +256).
            // For ng>1, copy slot g's 7 rows into trans_gate + (K_MAX_BATCH - 1) * ... or offset gate ptr by -256?
            // Avoid underflow on g == 0 by staging via trans_gate + (ng * b1u) * 256? Even cleaner: for ng > 1,
            // put sel_hidden output at trans_gate + 256 so (trans_gate + g * b1u * 256) ALWAYS has a valid -256 base!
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
                // For ng > 1, write sel_hidden starting at +256 below so gate_g = trans_gate + g * b1u * 256 is valid!
                let gate_g = if ng == 1 {
                    self.trans_gate
                } else {
                    self.trans_gate.add(g * b1u * 256)
                };
                let _ = (self.df.select_chain)(
                    ptr::null_mut(),
                    cg,
                    ug,
                    gate_g,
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
        max_want: i32,
        min_p: f32,
        out_drafts: &mut [i32],
        mut out_probs: Option<&mut [f32]>,
        out_hq: *mut i32,
        stream: *mut c_void,
    ) -> Result<i32, String> {
        let key = mtp_ptr as usize;
        self.ensure_session(key)?;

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
        let b1 = (self.block_size - 1) as usize;
        self.ensure_logits(b1, n_vocab as usize)?;

        let (tau, seed, ctr) = {
            let ss = self.sessions.get_mut(&key).unwrap();
            ss.ctr = ss.ctr.wrapping_add(1);
            (ss.tau, ss.seed, ss.ctr)
        };
        let sampled = !out_hq.is_null() && tau > 0.0;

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

        let need_capture = {
            let ss = &self.sessions[&key];
            let g = if sampled {
                ss.draft_graph_samp
            } else {
                ss.draft_graph_greedy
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
                sampled,
                stream,
            )?;
            let _ = hipStreamSynchronize(cs);
            {
                let ss = self.sessions.get_mut(&key).unwrap();
                if ss.graph_head != head_ptr || ss.graph_stream != stream {
                    if !ss.draft_graph_greedy.is_null() {
                        let _ = hipGraphExecDestroy(ss.draft_graph_greedy);
                        ss.draft_graph_greedy = ptr::null_mut();
                    }
                    if !ss.draft_graph_samp.is_null() {
                        let _ = hipGraphExecDestroy(ss.draft_graph_samp);
                        ss.draft_graph_samp = ptr::null_mut();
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
                    sampled,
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
                        if sampled {
                            ss.draft_graph_samp = exec;
                        } else {
                            ss.draft_graph_greedy = exec;
                        }
                    }
                } else if !g.is_null() {
                    let _ = hipGraphDestroy(g);
                }
            }
        } else {
            let ss = &self.sessions[&key];
            let exec = if sampled {
                ss.draft_graph_samp
            } else {
                ss.draft_graph_greedy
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
                (self.block_size as usize) * 16 * 4,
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

        let cap = (max_want.max(0) as usize).min(b1).min(out_drafts.len());
        let mut n = 0usize;
        for i in 0..cap {
            let tok = *self.h_out.add(i);
            let sc = *self.h_sc.add(i);
            if i > 0 && min_p > 0.0 && sc < min_p {
                break;
            }
            out_drafts[i] = tok;
            if let Some(ref mut pr) = out_probs {
                if i < pr.len() {
                    pr[i] = sc;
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
            n += 1;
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
            let n = self.run_draft_one(
                req.slot_mtp,
                anchor,
                req.p + req.keep as i64,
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

        let mut head_ptr: *const c_void = ptr::null();
        let mut head_type: c_int = 0;
        let mut n_vocab: i64 = 0;
        let mut dvocab: *const i32 = ptr::null();
        if (self.df.mtp_head_info)(
            reqs[0].slot_mtp,
            &mut head_ptr,
            &mut head_type,
            &mut n_vocab,
            &mut dvocab,
        ) != 0
            || head_ptr.is_null()
            || n_vocab <= 0
        {
            return Err("dflash batch: mtp_head_info failed".into());
        }
        let bu = self.block_size as usize;
        let b1u = bu - 1;
        self.ensure_logits(ng * b1u, n_vocab as usize)?;

        let mut mtp_ptrs = [ptr::null_mut(); K_MAX_BATCH];
        let mut k_rings = [[ptr::null_mut(); K_LAYERS]; K_MAX_BATCH];
        let mut v_rings = [[ptr::null_mut(); K_LAYERS]; K_MAX_BATCH];
        for (g, req) in reqs.iter().enumerate() {
            let key = req.slot_mtp as usize;
            self.ensure_session(key)?;
            mtp_ptrs[g] = req.slot_mtp;
            k_rings[g] = self.sessions[&key].k_ring;
            v_rings[g] = self.sessions[&key].v_ring;
            *self.h_anchor.add(g) = *req.tokens.add((req.keep - 1) as usize);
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

        // Record batched body (note: for ng > 1, sel_hidden writes at trans_gate + 256 so each slot's
        // gate pointer `trans_gate + g * b1u * 256` places row 1..b1 at indices 1..b1 for k_select_chain!).
        self.record_draft_batch_multi(
            &mtp_ptrs[..ng],
            &k_rings[..ng],
            &v_rings[..ng],
            head_ptr,
            head_type,
            n_vocab,
            dvocab,
            stream,
        )?;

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

        for (g, req) in reqs.iter().enumerate() {
            let max_want = req.max_drafts.max(0) as usize;
            let eff_min_p = if req.min_p > 0.0 {
                req.min_p
            } else {
                self.batch_min_p
            };
            let cap = max_want.min(b1u);
            let mut n = 0usize;
            for i in 0..cap {
                let tok = *self.h_out.add(g * bu + i);
                let sc = *self.h_sc.add(g * bu + i);
                if i > 0 && eff_min_p > 0.0 && sc < eff_min_p {
                    break;
                }
                *req.drafts.add(i) = tok;
                n += 1;
            }
            if !req.n_drafts.is_null() {
                *req.n_drafts = n as i32;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn record_draft_batch_multi(
        &self,
        mtp_ptrs: &[*mut c_void],
        k_rings: &[[*mut f32; K_LAYERS]],
        v_rings: &[[*mut f32; K_LAYERS]],
        head_ptr: *const c_void,
        head_type: i32,
        n_vocab: i64,
        dvocab: *const i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let ng = mtp_ptrs.len();
        let b = self.block_size;
        let bu = b as usize;
        let b1 = b - 1;
        let b1u = b1 as usize;
        let rows = (ng as i32) * b;
        let hrows = (ng as i32) * b1;
        let e = self.d_model;
        let h = self.n_heads;
        let hkv = self.n_kv;
        let hd = self.head_dim;
        let q_w = (h * hd) as usize;
        let kv_w = (hkv * hd) as usize;
        let ff = self.d_ff;
        let eps = self.rms_eps;
        let sc = 1.0f32 / (hd as f32).sqrt();
        let attn_rows = if self.causal { -b } else { b };

        for g in 0..ng {
            let _ = (self.df.block_tokens)(
                ptr::null_mut(),
                self.anchor_d.add(g),
                self.block_tok.add(g * bu),
                b,
                self.mask_token_id,
                stream,
            );
        }
        if (self.df.mtp_embed_buf)(mtp_ptrs[0], self.block_tok, rows, self.x, stream) != 0 {
            return Err("dflash batch: mtp_embed_buf failed".into());
        }

        for l in 0..K_LAYERS {
            let lay = &self.layers[l];
            let _ = (self.df.rms_rows_q8)(
                ptr::null_mut(),
                self.x,
                lay.norm_q,
                self.h_q,
                self.x_q8.cast::<c_void>(),
                e,
                rows,
                eps,
                stream,
            );
            self.mm_preq8(&lay.w_dyn, self.dyn_w, rows, stream);
            let _ = (self.df.dyn_conv_q8)(
                ptr::null_mut(),
                self.h_q,
                self.dyn_w,
                lay.conv_base,
                self.conv_out,
                self.x_q8.cast::<c_void>(),
                e,
                rows,
                self.conv_group,
                0,
                stream,
            );
            self.mm_preq8(&lay.wq, self.q, rows, stream);
            self.mm_preq8(&lay.wk, self.k, rows, stream);
            self.mm_preq8(&lay.wv, self.v, rows, stream);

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
                let _ = (self.df.kv_store)(
                    ptr::null_mut(),
                    kg,
                    vg,
                    k_rings[g][l],
                    v_rings[g][l],
                    kv_w as i32,
                    b,
                    posg,
                    self.ring_len,
                    stream,
                );
                let rc = (self.df.block_attn_rows)(
                    ptr::null_mut(),
                    qg,
                    k_rings[g][l],
                    v_rings[g][l],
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
                    stream,
                );
                if rc != 0 {
                    return Err(format!("dflash batch: block_attn_rows failed ({rc})"));
                }
            }

            self.mm(&lay.wo, self.att, self.ffn_out, rows, stream);
            let _ = (self.df.dyn_conv)(
                ptr::null_mut(),
                self.ffn_out,
                self.dyn_w,
                lay.conv_base,
                self.conv_out,
                e,
                rows,
                self.conv_group,
                1,
                stream,
            );
            let _ = (self.df.add_inplace)(
                ptr::null_mut(),
                self.x,
                self.conv_out,
                (rows * e) as i64,
                stream,
            );

            let _ = (self.df.rms_rows_q8)(
                ptr::null_mut(),
                self.x,
                lay.norm_ffn,
                self.h_q,
                self.x_q8.cast::<c_void>(),
                e,
                rows,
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
                rows,
                self.conv_group,
                0,
                stream,
            );
            self.mm_preq8(&lay.w_gate, self.g_buf, rows, stream);
            self.mm_preq8(&lay.w_up, self.u_buf, rows, stream);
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
            let _ = (self.df.dyn_conv)(
                ptr::null_mut(),
                self.ffn_out,
                self.dyn_f,
                lay.ffn_conv_base,
                self.conv_out,
                e,
                rows,
                self.conv_group,
                1,
                stream,
            );
            let _ = (self.df.add_inplace)(
                ptr::null_mut(),
                self.x,
                self.conv_out,
                (rows * e) as i64,
                stream,
            );
        }

        let cs = stream as hipStream_t;
        let q8_r = self.q8_row_bytes_e;
        let _ = (self.df.rms_rows_q8)(
            ptr::null_mut(),
            self.x,
            self.out_norm,
            self.h_q,
            self.x_q8.cast::<c_void>(),
            e,
            rows,
            eps,
            stream,
        );
        for g in 0..ng {
            let _ = hipMemcpyAsync(
                self.h_x_q8.add(g * b1u * q8_r).cast::<c_void>(),
                self.x_q8.add((g * bu + 1) * q8_r).cast::<c_void>(),
                b1u * q8_r,
                hipMemcpyDeviceToDevice,
                cs,
            );
        }
        // Write sel_hidden starting at trans_gate + 256 so slot g's gate base `trans_gate + g * b1u * 256`
        // aligns row 1..b1 at offset +256 .. +b1*256 as k_select_chain expects (total <= 1 + 4*7 = 29 <= 32 rows).
        self.mm_preq8_buf(
            &self.sel_hidden,
            self.h_x_q8,
            self.trans_gate.add(256),
            hrows,
            stream,
        );
        let _ = (self.p4.g_mmvq)(
            head_type,
            head_ptr,
            self.h_x_q8.cast::<c_void>(),
            self.logits,
            e,
            n_vocab as i32,
            hrows,
            stream,
        );

        let nv = n_vocab as usize;
        for g in 0..ng {
            let lg = self.logits.add(g * b1u * nv);
            let cg = self.cand_id.add(g * bu * 16);
            let ug = self.cand_u.add(g * bu * 16);
            let _ = (self.df.top16)(
                ptr::null_mut(),
                lg,
                n_vocab as i32,
                -b1,
                dvocab,
                cg,
                ug,
                stream,
            );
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
        Ok(())
    }
}

impl Drop for Q4DFlash {
    fn drop(&mut self) {
        unsafe {
            for (_, ss) in self.sessions.drain() {
                if !ss.draft_graph_greedy.is_null() {
                    let _ = hipGraphExecDestroy(ss.draft_graph_greedy);
                }
                if !ss.draft_graph_samp.is_null() {
                    let _ = hipGraphExecDestroy(ss.draft_graph_samp);
                }
                for p in ss.allocs {
                    let _ = hipFree(p);
                }
            }
            for p in self.allocs.drain(..) {
                let _ = hipFree(p);
            }
            for p in self.host_allocs.drain(..) {
                let _ = hipFreeHost(p);
            }
        }
    }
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
        }
    }
}

pub unsafe fn copy_session(src_mtp: *mut c_void, dst_mtp: *mut c_void) {
    if !is_active() || src_mtp.is_null() || dst_mtp.is_null() || src_mtp == dst_mtp {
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
        let bytes = (df.ring_len as usize) * kv_width * 4;
        let sk_ring = df.sessions[&sk].k_ring;
        let sv_ring = df.sessions[&sk].v_ring;
        let dk_ring = df.sessions[&dk].k_ring;
        let dv_ring = df.sessions[&dk].v_ring;
        for l in 0..K_LAYERS {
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
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return Ok(false);
    };
    let mut df = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let from_ver = LAST_TAP_IS_VERIFY.load(Ordering::Relaxed);
    if from_ver {
        let cnt = (n as i32).min(K_VER_TAP_CAP as i32);
        if cnt > 0 {
            df.inject_from(mtp_ptr as usize, false, 0, cnt, cell0, stream)?;
        }
    } else {
        // Skip chunks completely before DFlash2's sliding window (e.g. early 8K chunks of a 32K prompt).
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
        return Ok(None);
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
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
        max_want,
        min_p,
        out_drafts,
        out_probs,
        out_hq,
        stream,
    )?;
    Ok(Some(n))
}

/// Handle `RustMtp::draft_slots_batch` (batched multi-slot drafting, up to 4 slots per weight pass).
pub unsafe fn draft_slots_batch(
    reqs: &[TkP4SlotDraftReq],
    hcn: i64,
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
    let r_base = VER_R_BASE.load(Ordering::Relaxed);
    let row_bytes = (hcn as usize) * 4;
    // Step 1: inject each slot's accepted verified rows into its KV ring.
    for req in reqs {
        if req.slot_mtp.is_null() || req.keep < 1 {
            return Err("dflash batch: invalid slot request".into());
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
        df.inject_from(req.slot_mtp as usize, false, row0, req.keep, req.p, stream)?;
    }
    // Step 2: run batched DFlash2 forward passes in chunks of up to K_MAX_BATCH (4) slots.
    let mut idx = 0usize;
    while idx < reqs.len() {
        let end = (idx + K_MAX_BATCH).min(reqs.len());
        df.run_draft_batch_chunk(&reqs[idx..end], stream)?;
        idx = end;
    }
    Ok(true)
}
