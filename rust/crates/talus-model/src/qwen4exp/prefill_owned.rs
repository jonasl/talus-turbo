//! Pure-Rust batched WMMA/hipBLASLt prefill engine (`OwnedPrefill`, Phase 2 / Cut 3B-3C).
//!
//! Drives the stateless `tk_qwen4exp_p2_*` GPU kernel launchers directly against Rust-owned
//! [`super::builder::Q4EngineObjects`] (`WeightTable`, `OwnedSession`, `ExpertCacheArena`,
//! `PleTable`) with zero C++ `strata::prefill::Prefill` or `prefill.cpp` dependency.

use core::ffi::{c_char, c_int, c_void};
use std::ptr;

use talus_core_api::DeviceId;
use talus_hip::{DeviceBuf, HostMapped};

use super::ffi::{
    TkP2AttnPools, TkP2ExpertFmt, TkP2IdxBufs, TkP2KvPools, TkP2QsaShapes, TkP3LayerWeights,
};
use super::runtime::StandaloneRuntime;
use super::session::{qsa_selection_width, K_STEP_COUNT, K_TOPK_MAX_CELLS};
/// `TALUS_FN_HC_BF16` = "2" (FP16, default), "1" (BF16), "0" (FP32 kill-switch).
#[inline]
fn hc16_fmt() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("TALUS_FN_HC_BF16").ok().as_deref() {
        Some("0") => 0,
        Some("1") => 1,
        _ => 2,
    })
}

/// Returns `true` when `STRATA_PREFILL_EQUAL=1` enables equal-chunk splitting.
pub fn equal_chunks_enabled(env: Option<&str>) -> bool {
    matches!(env, Some(v) if !v.is_empty() && v != "0")
}

/// Equal-chunk divider matching `weights::serve_equal_chunk`.
pub fn equal_chunk(tokens: i64, max_chunk: i64) -> i64 {
    let equal_chunks = equal_chunks_enabled(std::env::var("STRATA_PREFILL_EQUAL").ok().as_deref());
    let stream_all_min = std::env::var("STRATA_PREFILL_STREAM_MIN")
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(1024);
    super::weights::serve_equal_chunk(tokens, max_chunk, equal_chunks, stream_all_min)
}

use super::skeleton::Qwen4ExpModelConfig;

/// Maximum tokens per batched GEMM prefill chunk (matches `--prefill 8192`).
pub const OWNED_PREFILL_MAX_CHUNK: usize = 8192;
/// Minimum remaining prompt tokens to route through batched GEMM prefill instead of decode windows.
pub const OWNED_PREFILL_MIN_CHUNK: usize = 16;

type Vp = *mut c_void;
type Cvp = *const c_void;

#[derive(Clone, Copy)]
struct OwnedP2Fns {
    gemm_create: unsafe extern "C" fn(Vp, i64) -> Vp,
    gemm_destroy: unsafe extern "C" fn(Vp),
    hc_dequant_q8_0: unsafe extern "C" fn(*const u8, *mut u16, i64, Vp),
    gemm_bf16:
        unsafe extern "C" fn(Vp, *const u16, *const u16, *mut f32, i64, i64, i64, i64, f32, i64),
    gemm_native:
        unsafe extern "C" fn(Vp, *const u16, i32, Cvp, *mut f32, i64, i64, i64, i64, f32, i64),
    gr_broadcast: unsafe extern "C" fn(*const f32, *mut f32, i64, Vp),
    gr_norm_rs: unsafe extern "C" fn(
        *const f32,
        *const f32,
        f32,
        *mut f32,
        *mut u16,
        i64,
        Vp,
        *mut u16,
        i64,
    ),
    gr_silu: unsafe extern "C" fn(*const f32, *mut u16, i64, Vp, *mut u16),
    gr_mix_r: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut u16,
        i64,
        Vp,
        *mut u16,
        *mut u16,
    ),
    gr_upmix: unsafe extern "C" fn(
        *const u16,
        *const u16,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut u16,
        *mut u16,
        i64,
        Vp,
        i64,
        i64,
    ) -> i32,
    gr_write: unsafe extern "C" fn(*mut f32, *const f32, *const f32, i64, i64, Vp),
    gr_write_norm_rs: unsafe extern "C" fn(
        *mut f32,
        *const f32,
        *const f32,
        i64,
        *const f32,
        f32,
        *mut f32,
        *mut u16,
        i64,
        Vp,
        *mut u16,
        i64,
    ),
    gdn_gates:
        unsafe extern "C" fn(*const f32, *const f32, *const f32, *mut f32, *mut f32, i64, Vp),
    gdn_conv: unsafe extern "C" fn(*mut f32, *const f32, *const f32, *mut f32, i64, f32, Vp),
    gdn_recurrence: unsafe extern "C" fn(
        *mut f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        f32,
        *mut f32,
        *mut u16,
        i64,
        Vp,
        i64,
    ),
    rms_rope_rows: unsafe extern "C" fn(
        *const f32,
        i64,
        i64,
        *mut f32,
        i64,
        *const f32,
        i64,
        i64,
        i64,
        f32,
        i64,
        Vp,
    ),
    fwht256: unsafe extern "C" fn(*mut f32, i64, Vp),
    kv_append: unsafe extern "C" fn(
        *const f32,
        *const f32,
        i64,
        i64,
        *const i32,
        i64,
        *mut u16,
        *mut u16,
        *mut i8,
        *mut i8,
        *mut u16,
        *mut u16,
        Vp,
        *const TkP2KvPools,
        *const TkP2KvPools,
    ),
    kv_append_q4: unsafe extern "C" fn(
        *mut u8,
        *mut u8,
        *const i32,
        i64,
        i64,
        *const f32,
        *const f32,
        *const TkP2QsaShapes,
        Vp,
        *const TkP2KvPools,
        *const TkP2KvPools,
    ),
    kv_append_rht: Option<
        unsafe extern "C" fn(
            *mut u8,
            *mut u8,
            *mut u16,
            *mut u16,
            *const i32,
            i64,
            i64,
            *const f32,
            *const f32,
            *const TkP2QsaShapes,
            i32,
            Vp,
        ),
    >,
    indexer_append_batch: unsafe extern "C" fn(
        *const f32,
        i64,
        i64,
        *const f32,
        f32,
        *const TkP2IdxBufs,
        *const TkP2QsaShapes,
        i64,
        Vp,
        *mut c_char,
        usize,
    ) -> c_int,
    block_scores_tc: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const i32,
        i64,
        i64,
        *const TkP2QsaShapes,
        *mut f32,
        Vp,
        i64,
    ) -> c_int,
    block_scores: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const i32,
        i64,
        i64,
        *const TkP2QsaShapes,
        *mut f32,
        Vp,
        i64,
    ),
    block_topk: unsafe extern "C" fn(
        *const f32,
        *const i32,
        i64,
        i64,
        i64,
        *const TkP2QsaShapes,
        *mut i32,
        Vp,
        i64,
    ),
    fnp_tile_attn: unsafe extern "C" fn(
        *const f32,
        *const TkP2AttnPools,
        *const i32,
        *const i32,
        i64,
        *const TkP2QsaShapes,
        *mut f32,
        i64,
        Vp,
    ) -> c_int,
    prompt_attn_batch: unsafe extern "C" fn(
        *const f32,
        *const TkP2AttnPools,
        *const i32,
        *const i32,
        i64,
        *const TkP2QsaShapes,
        *mut f32,
        i64,
        Vp,
    ) -> c_int,
    prompt_attn_gated: unsafe extern "C" fn(
        *const f32,
        *const TkP2AttnPools,
        *const i32,
        *const i32,
        i64,
        *const TkP2QsaShapes,
        *const f32,
        *mut u16,
        i64,
        i64,
        Vp,
    ) -> c_int,
    gate_attn: unsafe extern "C" fn(*const f32, *const f32, *mut u16, i64, Vp, i64),
    route: unsafe extern "C" fn(*const f32, *mut i32, *mut f32, i64, i64, Vp),
    swiglu_pair: unsafe extern "C" fn(*const f32, *const f32, *mut u16, i64, Vp),
    moe_combine: unsafe extern "C" fn(
        *const f32,
        *const i32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i64,
        Vp,
        *const f32,
    ),
    moe_combine16: unsafe extern "C" fn(
        *const u16,
        *const i32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i64,
        Vp,
    ),
    fused_dm_f16_used: unsafe extern "C" fn() -> i32,
    fused_quantize_act: unsafe extern "C" fn(*const f32, i64, i64, Vp, Vp, i32),
    fused_group: unsafe extern "C" fn(*const i32, i64, i32, i32, Vp, *mut i32, *mut i32, Vp),
    fused_experts: unsafe extern "C" fn(
        i32,
        *const TkP2ExpertFmt,
        i32,
        i32,
        *const *const u8,
        i32,
        i64,
        Cvp,
        Cvp,
        *const i32,
        Vp,
        *mut f32,
        i32,
        Vp,
    ),
    fused_max_batch: unsafe extern "C" fn() -> i32,
    ple_history_advance: unsafe extern "C" fn(*mut f32, *const f32, Vp),
    to_f16: unsafe extern "C" fn(*const f32, *mut u16, i64, Vp),
    to_bf16: unsafe extern "C" fn(*const f32, *mut u16, i64, Vp, *mut u16),
    pf_hcdown_bf16: unsafe extern "C" fn(
        *const u16,
        i64,
        *const u16,
        *const u16,
        i64,
        i64,
        *mut f32,
        *mut f32,
        i64,
        i64,
        Vp,
    ) -> i32,
    gr16_broadcast: unsafe extern "C" fn(*const f32, *mut u16, i64, i32, Vp),
    gr16_norm_rs: unsafe extern "C" fn(
        *const u16,
        *const f32,
        f32,
        *mut f32,
        *mut u16,
        i64,
        i32,
        Vp,
        *mut u16,
        i64,
    ),
    gr16_upmix_ld2: unsafe extern "C" fn(
        *const u16,
        *const u16,
        *const u16,
        *const f32,
        *const f32,
        *mut f32,
        *mut u16,
        *mut u16,
        i64,
        i32,
        i64,
        i64,
        Vp,
    ) -> i32,
    gr16_upmix_qact: unsafe extern "C" fn(
        *const u16,
        *const u16,
        *const u16,
        *const f32,
        *const f32,
        *mut f32,
        *mut u16,
        *mut u16,
        *mut u8,
        i64,
        i32,
        i64,
        i64,
        Vp,
    ) -> i32,
    gr16_write_norm_rs: unsafe extern "C" fn(
        *mut u16,
        *const f32,
        *const f32,
        i64,
        *const f32,
        f32,
        *mut f32,
        *mut u16,
        i64,
        i32,
        Vp,
        *mut u16,
        i64,
    ),
    gr16_write: unsafe extern "C" fn(*mut u16, *const f32, *const f32, i64, i64, i32, Vp),
    gr16_widen: unsafe extern "C" fn(*const u16, *mut f32, i64, i32, Vp),
    gr16_narrow: unsafe extern "C" fn(*const f32, *mut u16, i64, i32, Vp),
    moe16_write_norm_rs: unsafe extern "C" fn(
        *const u16,
        *const i32,
        *const f32,
        *const f32,
        *const f32,
        *mut u16,
        *const f32,
        i64,
        *const f32,
        f32,
        *mut f32,
        *mut u16,
        i64,
        i32,
        Vp,
        *mut u16,
        i64,
    ),
}

unsafe impl Send for OwnedP2Fns {}
unsafe impl Sync for OwnedP2Fns {}

unsafe fn load_p2_sym<T>(name: &str) -> Result<T, String> {
    extern "C" {
        fn dlsym(handle: Vp, symbol: *const c_char) -> Vp;
    }
    let cname = std::ffi::CString::new(name).map_err(|_| format!("bad sym {name}"))?;
    let p = dlsym(ptr::null_mut(), cname.as_ptr());
    if p.is_null() {
        return Err(format!("owned prefill: missing symbol {name}"));
    }
    Ok(std::mem::transmute_copy(&p))
}

impl OwnedP2Fns {
    unsafe fn load() -> Result<Self, String> {
        Ok(Self {
            gemm_create: load_p2_sym("tk_qwen4exp_p2_gemm_create")?,
            gemm_destroy: load_p2_sym("tk_qwen4exp_p2_gemm_destroy")?,
            hc_dequant_q8_0: load_p2_sym("tk_qwen4exp_p2_hc_dequant_q8_0")?,
            gemm_bf16: load_p2_sym("tk_qwen4exp_p2_gemm_bf16")?,
            gemm_native: load_p2_sym("tk_qwen4exp_p2_gemm_native")?,
            gr_broadcast: load_p2_sym("tk_qwen4exp_p2_gr_broadcast")?,
            gr_norm_rs: load_p2_sym("tk_qwen4exp_p2_gr_norm_rs")?,
            gr_silu: load_p2_sym("tk_qwen4exp_p2_gr_silu")?,
            gr_mix_r: load_p2_sym("tk_qwen4exp_p2_gr_mix_r")?,
            gr_upmix: load_p2_sym("tk_qwen4exp_p2_gr_upmix_ld2")?,
            gr_write: load_p2_sym("tk_qwen4exp_p2_gr_write")?,
            gr_write_norm_rs: load_p2_sym("tk_qwen4exp_p2_gr_write_norm_rs")?,
            gdn_gates: load_p2_sym("tk_qwen4exp_p2_gdn_gates")?,
            gdn_conv: load_p2_sym("tk_qwen4exp_p2_gdn_conv")?,
            gdn_recurrence: load_p2_sym("tk_qwen4exp_p2_gdn_recurrence")?,
            rms_rope_rows: load_p2_sym("tk_qwen4exp_p2_rms_rope_rows")?,
            fwht256: load_p2_sym("tk_qwen4exp_p2_fwht256")?,
            kv_append: load_p2_sym("tk_qwen4exp_p2_kv_append")?,
            kv_append_q4: load_p2_sym("tk_qwen4exp_p2_kv_append_q4")?,
            kv_append_rht: load_p2_sym("tk_qwen4exp_p2_kv_append_rht").ok(),
            indexer_append_batch: load_p2_sym("tk_qwen4exp_p2_indexer_append_batch")?,
            block_scores_tc: load_p2_sym("tk_qwen4exp_p2_block_scores_tc")?,
            block_scores: load_p2_sym("tk_qwen4exp_p2_block_scores")?,
            block_topk: load_p2_sym("tk_qwen4exp_p2_block_topk")?,
            fnp_tile_attn: load_p2_sym("tk_qwen4exp_p2_fnp_tile_attn")?,
            prompt_attn_batch: load_p2_sym("tk_qwen4exp_p2_prompt_attn_batch")?,
            prompt_attn_gated: load_p2_sym("tk_qwen4exp_p2_prompt_attn_gated")?,
            gate_attn: load_p2_sym("tk_qwen4exp_p2_gate_attn")?,
            route: load_p2_sym("tk_qwen4exp_p2_route")?,
            swiglu_pair: load_p2_sym("tk_qwen4exp_p2_swiglu_pair")?,
            moe_combine: load_p2_sym("tk_qwen4exp_p2_moe_combine")?,
            moe_combine16: load_p2_sym("tk_qwen4exp_p2_moe_combine16")?,
            fused_dm_f16_used: load_p2_sym("tk_qwen4exp_p2_fused_dm_f16_used")?,
            fused_quantize_act: load_p2_sym("tk_qwen4exp_p2_fused_quantize_act")?,
            fused_group: load_p2_sym("tk_qwen4exp_p2_fused_group")?,
            fused_experts: load_p2_sym("tk_qwen4exp_p2_fused_experts")?,
            fused_max_batch: load_p2_sym("tk_qwen4exp_p2_fused_max_batch")?,
            ple_history_advance: load_p2_sym("tk_qwen4exp_p2_ple_history_advance")?,
            to_f16: load_p2_sym("tk_qwen4exp_p2_to_f16")?,
            to_bf16: load_p2_sym("tk_qwen4exp_p2_to_bf16")?,
            pf_hcdown_bf16: load_p2_sym("tk_qwen4exp_p2_pf_hcdown_bf16")?,
            gr16_broadcast: load_p2_sym("tk_qwen4exp_p2_gr16_broadcast")?,
            gr16_norm_rs: load_p2_sym("tk_qwen4exp_p2_gr16_norm_rs")?,
            gr16_upmix_ld2: load_p2_sym("tk_qwen4exp_p2_gr16_upmix_ld2")?,
            gr16_upmix_qact: load_p2_sym("tk_qwen4exp_p2_gr16_upmix_qact")?,
            gr16_write_norm_rs: load_p2_sym("tk_qwen4exp_p2_gr16_write_norm_rs")?,
            gr16_write: load_p2_sym("tk_qwen4exp_p2_gr16_write")?,
            gr16_widen: load_p2_sym("tk_qwen4exp_p2_gr16_widen")?,
            gr16_narrow: load_p2_sym("tk_qwen4exp_p2_gr16_narrow")?,
            moe16_write_norm_rs: load_p2_sym("tk_qwen4exp_p2_moe16_write_norm_rs")?,
        })
    }
}

/// Rust-owned batched WMMA/hipBLASLt prefill workspace and `pf::Gemm` handle.
/// Lightweight non-blocking HIP event timer (mirrors `main`'s `PfTimer` in `prefill.cpp`).
struct PfEvTimer {
    on: bool,
    evs: Vec<(usize, hip_sys::hipEvent_t)>,
    ms: [f64; 10],
}

impl PfEvTimer {
    fn new(on: bool) -> Self {
        Self {
            on,
            evs: Vec::new(),
            ms: [0.0; 10],
        }
    }
    fn mark(&mut self, phase: usize, cs: Vp) {
        if !self.on {
            return;
        }
        let mut ev: hip_sys::hipEvent_t = ptr::null_mut();
        if unsafe { hip_sys::hipEventCreate(&mut ev) } == hip_sys::hipSuccess {
            let _ = unsafe { hip_sys::hipEventRecord(ev, cs.cast()) };
            self.evs.push((phase, ev));
        }
    }
    fn fold(&mut self) {
        if !self.on || self.evs.len() < 2 {
            return;
        }
        for i in 0..self.evs.len() - 1 {
            let (ph, e0) = self.evs[i];
            let (_, e1) = self.evs[i + 1];
            let mut dt = 0.0f32;
            if unsafe { hip_sys::hipEventElapsedTime(&mut dt, e0, e1) } == hip_sys::hipSuccess
                && ph < self.ms.len()
            {
                self.ms[ph] += dt as f64;
            }
        }
        for &(_, e) in &self.evs {
            let _ = unsafe { hip_sys::hipEventDestroy(e) };
        }
        self.evs.clear();
    }
}

impl Drop for PfEvTimer {
    fn drop(&mut self) {
        for &(_, e) in &self.evs {
            let _ = unsafe { hip_sys::hipEventDestroy(e) };
        }
    }
}

pub struct OwnedPrefill {
    fns: OwnedP2Fns,
    gemm: Vp,
    pub max_chunk: usize,
    // Device buffers (allocated once for `max_chunk`).
    tok_dev: DeviceBuf<i32>,
    steps_dev: DeviceBuf<i32>,
    emb: DeviceBuf<f32>,
    ple_emb: DeviceBuf<f32>,
    r_buf: DeviceBuf<f32>,
    rs_buf: DeviceBuf<f32>,
    r16_buf: DeviceBuf<u16>,
    xn16: DeviceBuf<u16>,
    lo_buf: DeviceBuf<f32>,
    lo16: DeviceBuf<u16>,
    gated: DeviceBuf<f32>,
    inj: DeviceBuf<f32>,
    mixed: DeviceBuf<f32>,
    mixed16: DeviceBuf<u16>,
    mixed_h: DeviceBuf<u16>,
    bo: DeviceBuf<f32>,
    hc_bf16_tmp: DeviceBuf<u16>,
    // GDN buffers
    qkv: DeviceBuf<f32>,
    h_buf: DeviceBuf<f32>,
    z_buf: DeviceBuf<f32>,
    ab_buf: DeviceBuf<f32>,
    gate_buf: DeviceBuf<f32>,
    beta_buf: DeviceBuf<f32>,
    y_buf: DeviceBuf<f32>,
    y16: DeviceBuf<u16>,
    // QSA buffers
    q_full: DeviceBuf<f32>,
    q_buf: DeviceBuf<f32>,
    k_buf: DeviceBuf<f32>,
    v_buf: DeviceBuf<f32>,
    idx_raw: DeviceBuf<f32>,
    q_idx: DeviceBuf<f32>,
    scores: DeviceBuf<f32>,
    sel_ids: DeviceBuf<i32>,
    attn: DeviceBuf<f32>,
    attn16: DeviceBuf<u16>,
    // MoE buffers
    logits: DeviceBuf<f32>,
    ids_dev: DeviceBuf<i32>,
    route_w: DeviceBuf<f32>,
    sh_g: DeviceBuf<f32>,
    sh_u: DeviceBuf<f32>,
    sh_h16: DeviceBuf<u16>,
    shared: DeviceBuf<f32>,
    sg_out: DeviceBuf<f32>,
    xa_buf: DeviceBuf<u8>,
    ha_buf: DeviceBuf<u8>,
    f_scratch: DeviceBuf<u8>,
    slot_dev: DeviceBuf<i32>,
    src_dev: DeviceBuf<i32>,
    dm_buf: DeviceBuf<f32>,
    // Reusable pinned host staging buffers + async completion events (avoids per-chunk
    // 83.9 MiB pageable alloc/page-fault + synchronous H2D copy and inter-chunk stream syncs).
    tok_host: HostMapped<i32>,
    steps_host: HostMapped<i32>,
    ple_host: HostMapped<f32>,
    ple_rows: Vec<u32>,
    hdr_copied: hip_sys::hipEvent_t,
    ple_copied: hip_sys::hipEvent_t,
    yield_ev_start: hip_sys::hipEvent_t,
    yield_ev_end: hip_sys::hipEvent_t,
    yield_ev_dec: hip_sys::hipEvent_t,
    hdr_pending: bool,
    ple_pending: bool,
    mrope_dev: Option<DeviceBuf<i32>>,
}

/// Result of [`OwnedPrefill::run_chunk_with_pic_yield`].
#[derive(Debug, Clone, Copy)]
pub struct PrefillChunkOutcome {
    /// Greedy argmax prediction of the final token (valid when `run_head == true`).
    pub pred: i32,
    /// Number of intra-chunk layer yields executed during this chunk.
    pub yields: usize,
    /// Estimated GPU ms for the un-yielded tail layers after the final yield (`None` when no
    /// intra-chunk yields occurred, so the caller accounts the full chunk wall time).
    pub unyielded_tail_ms: Option<f64>,
}

/// GPU-event timing handle handed to the intra-chunk layer-yield callback.
pub struct LayerYieldGpuTimer {
    ev_start: hip_sys::hipEvent_t,
    ev_end: hip_sys::hipEvent_t,
    ev_dec: hip_sys::hipEvent_t,
    stream: Vp,
}

impl LayerYieldGpuTimer {
    /// Measures `(prefill_slice_ms, first_decode_step_ms)` using HIP events after the caller has
    /// executed and synchronized the first decode step on the shared stream.
    ///
    /// Because the decode step runs right behind `ev_end` on the same FIFO stream with no
    /// intermediate CPU sync, both `ev_start` and `ev_end` are already complete when decode step 0
    /// returns; recording `ev_dec` right after step 0 isolates step 0's true latency without
    /// charging the prefill slice's wait time to decode.
    pub fn finish_first_decode_step(&self) -> (f64, f64) {
        let mut pf_ms = 0.0f32;
        let mut dec_ms = 0.0f32;
        unsafe {
            let _ = hip_sys::hipEventRecord(self.ev_dec, self.stream.cast());
            let _ = hip_sys::hipEventSynchronize(self.ev_dec);
            let rc1 = hip_sys::hipEventElapsedTime(&mut pf_ms, self.ev_start, self.ev_end);
            let rc2 = hip_sys::hipEventElapsedTime(&mut dec_ms, self.ev_end, self.ev_dec);
            let pf = if rc1 == hip_sys::hipSuccess && pf_ms.is_finite() && pf_ms > 0.0 {
                f64::from(pf_ms)
            } else {
                0.0
            };
            let dec = if rc2 == hip_sys::hipSuccess && dec_ms.is_finite() && dec_ms > 0.0 {
                f64::from(dec_ms)
            } else {
                0.0
            };
            (pf, dec)
        }
    }
}

#[inline]
fn sync_t_if_prof(rt: &StandaloneRuntime, prof: bool) -> std::time::Instant {
    if prof {
        let _ = rt.sync_stream();
    }
    std::time::Instant::now()
}

unsafe impl Send for OwnedPrefill {}

impl Drop for OwnedPrefill {
    fn drop(&mut self) {
        for ev in [
            &mut self.hdr_copied,
            &mut self.ple_copied,
            &mut self.yield_ev_start,
            &mut self.yield_ev_end,
            &mut self.yield_ev_dec,
        ] {
            if !ev.is_null() {
                unsafe {
                    let _ = hip_sys::hipEventDestroy(*ev);
                }
                *ev = ptr::null_mut();
            }
        }
        if !self.gemm.is_null() {
            unsafe { (self.fns.gemm_destroy)(self.gemm) };
            self.gemm = ptr::null_mut();
        }
    }
}

impl OwnedPrefill {
    /// Allocate the Rust-owned batched prefill workspace and initialize `pf::Gemm` on `stream`.
    pub fn new(
        device: DeviceId,
        cfg: &Qwen4ExpModelConfig,
        max_cells: i64,
        max_chunk: usize,
        stream: Vp,
    ) -> Result<Self, String> {
        let fns = unsafe { OwnedP2Fns::load()? };
        let t = max_chunk.max(16);
        let n = cfg.n_embd.max(1) as usize;
        let hc = cfg.hc.max(1) as usize;
        let hc_lr = cfg.hc_lr.max(1) as usize;
        let ch = cfg.ssm_conv_channels.max(1) as usize;
        let zv = cfg.ssm_value_dim.max(1) as usize;
        let hv = cfg.ssm_v_heads.max(1) as usize;
        let nh = cfg.n_head.max(1) as usize;
        let nkv = cfg.n_head_kv.max(1) as usize;
        let hd = cfg.head_dim.max(1) as usize;
        let iq = cfg.idx_q_heads.max(1) as usize;
        let id = cfg.idx_key_dim.max(1) as usize;
        let ne = cfg.n_expert.max(1) as usize;
        let k = cfg.n_expert_used.max(1) as usize;
        let nff = cfg.n_ff.max(1) as usize;
        let max_blocks = (max_cells.max(1024) / cfg.idx_block.max(1) + 4) as usize;
        let cap =
            qsa_selection_width(K_TOPK_MAX_CELLS, cfg.idx_top_k, cfg.idx_block).max(64) as usize;

        // Gemm scratch needs largest native weight matrix in bf16 (e.g., max(ch, nh*2*hd, zv) * n).
        let max_w_elems = (ch.max(nh * 2 * hd).max(zv).max(nff * 2) * n.max(zv)) as i64;
        let gemm = unsafe { (fns.gemm_create)(stream, max_w_elems) };
        if gemm.is_null() {
            return Err("owned prefill: tk_qwen4exp_p2_gemm_create failed".into());
        }

        let mk = |tag: &str, e: talus_hip::HipError| format!("owned prefill alloc {tag}: {e}");
        let hc_tmp_elems = (hc * n * hc_lr).max(hc * n);
        // Fused MoE scratch: `xa` (t * n * 4 bytes safe upper bound), `ha` (t * k * nff * 4), `f_scratch` (4 MiB).
        let xa_bytes = t * n * 4;
        let ha_bytes = t * k * nff * 4;
        let f_scratch_bytes = (4usize << 20).max(t * k * 16 + ne * 64);

        let mut hdr_copied: hip_sys::hipEvent_t = ptr::null_mut();
        let mut ple_copied: hip_sys::hipEvent_t = ptr::null_mut();
        let mut yield_ev_start: hip_sys::hipEvent_t = ptr::null_mut();
        let mut yield_ev_end: hip_sys::hipEvent_t = ptr::null_mut();
        let mut yield_ev_dec: hip_sys::hipEvent_t = ptr::null_mut();
        unsafe {
            let rc1 =
                hip_sys::hipEventCreateWithFlags(&mut hdr_copied, hip_sys::hipEventDisableTiming);
            let rc2 =
                hip_sys::hipEventCreateWithFlags(&mut ple_copied, hip_sys::hipEventDisableTiming);
            let rc3 = hip_sys::hipEventCreate(&mut yield_ev_start);
            let rc4 = hip_sys::hipEventCreate(&mut yield_ev_end);
            let rc5 = hip_sys::hipEventCreate(&mut yield_ev_dec);
            if rc1 != hip_sys::hipSuccess
                || rc2 != hip_sys::hipSuccess
                || rc3 != hip_sys::hipSuccess
                || rc4 != hip_sys::hipSuccess
                || rc5 != hip_sys::hipSuccess
            {
                for ev in [
                    hdr_copied,
                    ple_copied,
                    yield_ev_start,
                    yield_ev_end,
                    yield_ev_dec,
                ] {
                    if !ev.is_null() {
                        let _ = hip_sys::hipEventDestroy(ev);
                    }
                }
                (fns.gemm_destroy)(gemm);
                return Err(format!(
                    "owned prefill: hipEventCreate failed ({rc1:?}, {rc2:?}, {rc3:?}, {rc4:?}, {rc5:?})"
                ));
            }
        }
        let n_ple_heads = super::weights::ple_reader::PLE_N_HEADS;

        Ok(Self {
            fns,
            gemm,
            max_chunk: t,
            tok_dev: DeviceBuf::alloc(device, t).map_err(|e| mk("tok_dev", e))?,
            steps_dev: DeviceBuf::alloc(device, t * K_STEP_COUNT)
                .map_err(|e| mk("steps_dev", e))?,
            emb: DeviceBuf::alloc(device, t * n).map_err(|e| mk("emb", e))?,
            ple_emb: DeviceBuf::alloc(device, t * n).map_err(|e| mk("ple_emb", e))?,
            r_buf: DeviceBuf::alloc(device, t * hc * n).map_err(|e| mk("r_buf", e))?,
            rs_buf: DeviceBuf::alloc(device, t * hc).map_err(|e| mk("rs_buf", e))?,
            r16_buf: DeviceBuf::alloc(device, t * hc * n).map_err(|e| mk("r16_buf", e))?,
            xn16: DeviceBuf::alloc(device, t * (hc * n + 64)).map_err(|e| mk("xn16", e))?,
            lo_buf: DeviceBuf::alloc(device, t * hc_lr).map_err(|e| mk("lo_buf", e))?,
            lo16: DeviceBuf::alloc(device, t * hc_lr).map_err(|e| mk("lo16", e))?,
            gated: DeviceBuf::alloc(device, t * hc * n).map_err(|e| mk("gated", e))?,
            inj: DeviceBuf::alloc(device, t * hc).map_err(|e| mk("inj", e))?,
            mixed: DeviceBuf::alloc(device, t * n).map_err(|e| mk("mixed", e))?,
            mixed16: DeviceBuf::alloc(device, t * (n + 64)).map_err(|e| mk("mixed16", e))?,
            mixed_h: DeviceBuf::alloc(device, t * (n + 64)).map_err(|e| mk("mixed_h", e))?,
            bo: DeviceBuf::alloc(device, t * n).map_err(|e| mk("bo", e))?,
            hc_bf16_tmp: DeviceBuf::alloc(device, hc_tmp_elems)
                .map_err(|e| mk("hc_bf16_tmp", e))?,
            qkv: DeviceBuf::alloc(device, t * ch).map_err(|e| mk("qkv", e))?,
            h_buf: DeviceBuf::alloc(device, t * ch).map_err(|e| mk("h_buf", e))?,
            z_buf: DeviceBuf::alloc(device, t * zv).map_err(|e| mk("z_buf", e))?,
            ab_buf: DeviceBuf::alloc(device, t * 2 * hv).map_err(|e| mk("ab_buf", e))?,
            gate_buf: DeviceBuf::alloc(device, t * hv).map_err(|e| mk("gate_buf", e))?,
            beta_buf: DeviceBuf::alloc(device, t * hv).map_err(|e| mk("beta_buf", e))?,
            y_buf: DeviceBuf::alloc(device, t * zv).map_err(|e| mk("y_buf", e))?,
            y16: DeviceBuf::alloc(device, t * (zv + 64)).map_err(|e| mk("y16", e))?,
            q_full: DeviceBuf::alloc(device, t * nh * 2 * hd).map_err(|e| mk("q_full", e))?,
            q_buf: DeviceBuf::alloc(device, t * nh * hd).map_err(|e| mk("q_buf", e))?,
            k_buf: DeviceBuf::alloc(device, t * nkv * hd).map_err(|e| mk("k_buf", e))?,
            v_buf: DeviceBuf::alloc(device, t * nkv * hd).map_err(|e| mk("v_buf", e))?,
            idx_raw: DeviceBuf::alloc(device, t * id).map_err(|e| mk("idx_raw", e))?,
            q_idx: DeviceBuf::alloc(device, t * iq * id).map_err(|e| mk("q_idx", e))?,
            scores: DeviceBuf::alloc(device, t * max_blocks).map_err(|e| mk("scores", e))?,
            sel_ids: DeviceBuf::alloc(device, t * cap).map_err(|e| mk("sel_ids", e))?,
            attn: DeviceBuf::alloc(device, t * nh * hd).map_err(|e| mk("attn", e))?,
            attn16: DeviceBuf::alloc(device, t * (nh * hd + 64)).map_err(|e| mk("attn16", e))?,
            logits: DeviceBuf::alloc(device, t * ne).map_err(|e| mk("logits", e))?,
            ids_dev: DeviceBuf::alloc(device, t * k).map_err(|e| mk("ids_dev", e))?,
            route_w: DeviceBuf::alloc(device, t * k).map_err(|e| mk("route_w", e))?,
            sh_g: DeviceBuf::alloc(device, t * nff).map_err(|e| mk("sh_g", e))?,
            sh_u: DeviceBuf::alloc(device, t * nff).map_err(|e| mk("sh_u", e))?,
            sh_h16: DeviceBuf::alloc(device, t * nff).map_err(|e| mk("sh_h16", e))?,
            shared: DeviceBuf::alloc(device, t * n).map_err(|e| mk("shared", e))?,
            sg_out: DeviceBuf::alloc(device, t).map_err(|e| mk("sg_out", e))?,
            xa_buf: DeviceBuf::alloc(device, xa_bytes).map_err(|e| mk("xa_buf", e))?,
            ha_buf: DeviceBuf::alloc(device, ha_bytes).map_err(|e| mk("ha_buf", e))?,
            f_scratch: DeviceBuf::alloc(device, f_scratch_bytes).map_err(|e| mk("f_scratch", e))?,
            slot_dev: DeviceBuf::alloc(device, t * k).map_err(|e| mk("slot_dev", e))?,
            src_dev: DeviceBuf::alloc(device, t * k).map_err(|e| mk("src_dev", e))?,
            dm_buf: DeviceBuf::alloc(device, t * k * n).map_err(|e| mk("dm_buf", e))?,
            tok_host: HostMapped::alloc(device, t).map_err(|e| mk("tok_host", e))?,
            steps_host: HostMapped::alloc(device, t * K_STEP_COUNT)
                .map_err(|e| mk("steps_host", e))?,
            ple_host: HostMapped::alloc(device, t * n).map_err(|e| mk("ple_host", e))?,
            ple_rows: vec![0u32; t * n_ple_heads],
            hdr_copied,
            ple_copied,
            yield_ev_start,
            yield_ev_end,
            yield_ev_dec,
            hdr_pending: false,
            ple_pending: false,
            mrope_dev: None,
        })
    }

    #[inline]
    unsafe fn hc_bf16_ptr(
        &self,
        bf16: *const u16,
        q8: *const u8,
        elems: i64,
        cs: Vp,
    ) -> *const u16 {
        if !bf16.is_null() {
            bf16
        } else {
            (self.fns.hc_dequant_q8_0)(q8, self.hc_bf16_tmp.as_mut_ptr(), elems / 32, cs);
            self.hc_bf16_tmp.as_ptr()
        }
    }

    /// Execute one batched WMMA/hipBLASLt prefill chunk (`1..=self.max_chunk` tokens) on `slot`
    /// starting at `pos0`. If `run_head` is true, runs the final output head on the last token
    /// (`t - 1`) and returns its greedy argmax token ID (and populates `verifier_arena` `head_logits`).
    pub fn run_chunk(
        &mut self,
        rt: &mut StandaloneRuntime,
        slot: Option<usize>,
        tokens: &[i32],
        pos0: i32,
        prompt_len: i64,
        max_t: i32,
        run_head: bool,
    ) -> Result<i32, String> {
        self.run_chunk_with_pic(rt, slot, tokens, pos0, prompt_len, max_t, run_head, None)
    }

    /// Like [`Self::run_chunk`], optionally splicing vision embedding rows `(rows, row_of, mrope)`
    /// into `self.emb` before broadcasting to `R` and activating 3D M-RoPE when `mrope` is non-empty.
    #[allow(clippy::too_many_arguments)]
    pub fn run_chunk_with_pic(
        &mut self,
        rt: &mut StandaloneRuntime,
        slot: Option<usize>,
        tokens: &[i32],
        pos0: i32,
        prompt_len: i64,
        max_t: i32,
        run_head: bool,
        pic: Option<(&[f32], &[i64], &[i32])>,
    ) -> Result<i32, String> {
        let mut disabled = talus_sched::LayerYieldPlanner::new(0.0);
        let outcome = self.run_chunk_with_pic_yield(
            rt,
            slot,
            tokens,
            pos0,
            prompt_len,
            max_t,
            run_head,
            pic,
            &mut disabled,
            false,
            0.0,
            &mut |_, _| Ok((0.0, false)),
        )?;
        Ok(outcome.pred)
    }

    /// Like [`Self::run_chunk_with_pic`], with time-adaptive intra-chunk layer yielding driven by
    /// [`talus_sched::LayerYieldPlanner`]. When `has_active_decoders` is true and `decode_share > 0`,
    /// keeps the prefill chunk at full GEMM width and pauses cleanly between transformer layers
    /// every ~`target_slice_ms` to invoke `on_yield(rt, &timer)` for interleaved decode steps.
    #[allow(clippy::too_many_arguments)]
    pub fn run_chunk_with_pic_yield(
        &mut self,
        rt: &mut StandaloneRuntime,
        slot: Option<usize>,
        tokens: &[i32],
        pos0: i32,
        prompt_len: i64,
        max_t: i32,
        run_head: bool,
        pic: Option<(&[f32], &[i64], &[i32])>,
        yield_planner: &mut talus_sched::LayerYieldPlanner,
        has_active_decoders: bool,
        decode_share: f64,
        on_yield: &mut dyn FnMut(
            &mut StandaloneRuntime,
            &LayerYieldGpuTimer,
        ) -> Result<(f64, bool), String>,
    ) -> Result<PrefillChunkOutcome, String> {
        struct MropeGuard(Option<unsafe extern "C" fn(*const i32)>);
        impl Drop for MropeGuard {
            fn drop(&mut self) {
                if let Some(f) = self.0 {
                    unsafe {
                        f(ptr::null());
                    }
                }
            }
        }
        let t = tokens.len();
        if t == 0 || t > self.max_chunk {
            return Err(format!(
                "owned prefill: chunk len {t} out of 1..={}",
                self.max_chunk
            ));
        }
        if !rt.all_experts_resident() {
            return Err("owned prefill: requires all experts resident".into());
        }
        let cfg = rt.plan.model_cfg;
        let t64 = t as i64;
        let n = cfg.n_embd;
        let hc = cfg.hc;
        let hc_lr = cfg.hc_lr;
        let ch = cfg.ssm_conv_channels;
        let zv = cfg.ssm_value_dim;
        let hv = cfg.ssm_v_heads;
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let iq = cfg.idx_q_heads;
        let id = cfg.idx_key_dim;
        let ne = cfg.n_expert;
        let k = cfg.n_expert_used;
        let nff = cfg.n_ff;
        let eps = cfg.rms_eps as f32;
        let cs: Vp = rt.stream.raw().cast();
        let f = self.fns;
        let mut _mrope_guard = MropeGuard(None);
        if let Some((_, _, mrope)) = pic {
            if !mrope.is_empty() {
                let need = mrope.len();
                let need_alloc = self.mrope_dev.as_ref().is_none_or(|b| b.len() < need);
                if need_alloc {
                    let _ = rt.sync_stream();
                    self.mrope_dev = Some(
                        DeviceBuf::<i32>::alloc(rt.device, need)
                            .map_err(|e| format!("owned prefill: mrope_dev alloc failed: {e}"))?,
                    );
                }
                if let Some(ref mut mbuf) = self.mrope_dev {
                    let rc = unsafe {
                        hip_sys::hipMemcpyAsync(
                            mbuf.as_mut_ptr().cast(),
                            mrope.as_ptr().cast(),
                            need * 4,
                            hip_sys::hipMemcpyHostToDevice,
                            cs.cast(),
                        )
                    };
                    if rc != hip_sys::hipSuccess {
                        return Err(format!("owned prefill: mrope H2D failed ({rc:?})"));
                    }
                    if let Some(p3) = rt.p3 {
                        let mset = p3.mrope_table_set;
                        unsafe {
                            mset(mbuf.as_ptr());
                        }
                        _mrope_guard.0 = Some(mset);
                    }
                }
            }
        }

        // Match `main`'s `prefill/setup.rs` default: `TALUS_FN_HC_BF16` defaults to `2` (FP16 `R`),
        // `1` = BF16, `0` = FP32 kill-switch. Explicit `TALUS_PF_R16` overrides if set.
        let r16_fmt: i32 = match std::env::var("TALUS_PF_R16").ok().as_deref() {
            Some("0") => 0,
            Some("1") => 1,
            Some("2") => 2,
            _ => hc16_fmt(),
        };

        // 1. Upload tokens and QSA step records `[pos, n_kv, n_bid, width]` via reusable pinned host buffers.
        if self.hdr_pending {
            let rc = unsafe { hip_sys::hipEventSynchronize(self.hdr_copied) };
            if rc != hip_sys::hipSuccess {
                return Err(format!("owned prefill: hdr event sync failed ({rc:?})"));
            }
            self.hdr_pending = false;
        }
        self.tok_host.as_mut_slice()[..t].copy_from_slice(tokens);
        {
            let host_steps = self.steps_host.as_mut_slice();
            for i in 0..t {
                let pos = i64::from(pos0) + i as i64;
                let n_kv = pos + 1;
                let n_bid = n_kv / cfg.idx_block.max(1);
                let width = qsa_selection_width(n_kv, cfg.idx_top_k, cfg.idx_block);
                host_steps[i * 4] = pos as i32;
                host_steps[i * 4 + 1] = n_kv as i32;
                host_steps[i * 4 + 2] = n_bid as i32;
                host_steps[i * 4 + 3] = width as i32;
            }
        }
        unsafe {
            let rc1 = hip_sys::hipMemcpyAsync(
                self.tok_dev.as_mut_ptr().cast(),
                self.tok_host.as_ptr().cast(),
                t * 4,
                hip_sys::hipMemcpyHostToDevice,
                cs.cast(),
            );
            let rc2 = hip_sys::hipMemcpyAsync(
                self.steps_dev.as_mut_ptr().cast(),
                self.steps_host.as_ptr().cast(),
                t * K_STEP_COUNT * 4,
                hip_sys::hipMemcpyHostToDevice,
                cs.cast(),
            );
            let rc3 = hip_sys::hipEventRecord(self.hdr_copied, cs.cast());
            if rc1 != hip_sys::hipSuccess
                || rc2 != hip_sys::hipSuccess
                || rc3 != hip_sys::hipSuccess
            {
                return Err(format!(
                    "owned prefill: H2D upload failed ({rc1:?}, {rc2:?}, {rc3:?})"
                ));
            }
            self.hdr_pending = true;
        }

        // 2. Capture lane PLE prev state and advance it deterministically; actual multi-threaded PLE
        //    gather + pinned H2D runs at entry to layer 1, overlapped behind layer 0 GPU execution.
        let ple_on = rt.objects.ple_table.is_some() && rt.ple_scratch.is_some();
        let ple_prev0 = if ple_on {
            let prev0 = match slot {
                None => rt.objects.main_session.ple_prev,
                Some(idx) => rt.objects.batch_sessions[idx].ple_prev,
            };
            let prev_end = if t >= 2 {
                [tokens[t - 2], tokens[t - 1]]
            } else {
                [prev0[1], tokens[0]]
            };
            let last_tok = *tokens.last().unwrap_or(&-1);
            match slot {
                None => {
                    rt.objects.main_session.ple_prev = prev_end;
                    rt.objects.main_session.ple_token = last_tok;
                    rt.main_lane.ple_prev = prev_end;
                    rt.main_lane.ple_token = last_tok;
                }
                Some(idx) => {
                    rt.objects.batch_sessions[idx].ple_prev = prev_end;
                    rt.objects.batch_sessions[idx].ple_token = last_tok;
                    rt.batch_lanes[idx].ple_prev = prev_end;
                    rt.batch_lanes[idx].ple_token = last_tok;
                }
            }
            prev0
        } else {
            [-1, -1]
        };

        // 3. Embed `tokens` -> `emb` (splicing vision rows if present) -> broadcast to `R[t, hc, n]`.
        unsafe {
            rt.launch_embed_rows(self.tok_dev.as_ptr(), t64, self.emb.as_mut_ptr())?;
            if let Some((pic_rows, pic_row_of, _)) = pic {
                let n_us = n as usize;
                let mut i = 0usize;
                while i < t {
                    let gpos = (pos0 as usize) + i;
                    let off = pic_row_of.get(gpos).copied().unwrap_or(-1);
                    if off < 0 {
                        i += 1;
                        continue;
                    }
                    let mut run = 1usize;
                    while i + run < t {
                        let next_off = pic_row_of
                            .get((pos0 as usize) + i + run)
                            .copied()
                            .unwrap_or(-1);
                        if next_off == off + (run * n_us) as i64 {
                            run += 1;
                        } else {
                            break;
                        }
                    }
                    let src_start = off as usize;
                    let elems = run * n_us;
                    if src_start + elems <= pic_rows.len() {
                        let rc = hip_sys::hipMemcpyAsync(
                            self.emb.as_mut_ptr().add(i * n_us).cast(),
                            pic_rows.as_ptr().add(src_start).cast(),
                            elems * 4,
                            hip_sys::hipMemcpyHostToDevice,
                            cs.cast(),
                        );
                        if rc != hip_sys::hipSuccess {
                            return Err(format!(
                                "owned prefill: vision row splice failed ({rc:?})"
                            ));
                        }
                    }
                    i += run;
                }
            }
            if r16_fmt > 0 {
                (f.gr16_broadcast)(
                    self.emb.as_ptr(),
                    self.r16_buf.as_mut_ptr(),
                    t64,
                    r16_fmt,
                    cs,
                );
            } else {
                (f.gr_broadcast)(self.emb.as_ptr(), self.r_buf.as_mut_ptr(), t64, cs);
            }
        }

        // 4. Build layer weights, PLE weights, and expert cache pointers once.
        let layers: Vec<TkP3LayerWeights> = rt.build_all_layer_weights()?;
        let standalone_ple = rt.standalone_ple()?;
        let ple_scratch_ptr = rt
            .ple_scratch
            .as_ref()
            .map(|b| b.as_mut_ptr().cast::<c_void>())
            .unwrap_or(ptr::null_mut());
        let (gdn_idx, qsa_idx) = rt.layer_ordinals();
        let gdn_floats = super::session::gdn_state_floats(&cfg) as usize;
        let state_floats = (cfg.ssm_state_size * cfg.ssm_v_heads * cfg.ssm_state_size) as usize;
        let page_size = rt.plan.session_alloc_options().page_size.max(1);
        let qsa_shapes = TkP2QsaShapes {
            n_head: nh,
            n_head_kv: nkv,
            head_dim: hd,
            n_rot: cfg.n_rot,
            idx_n_head: iq,
            idx_dim: id,
            idx_block: cfg.idx_block,
            idx_top_k: cfg.idx_top_k,
            page_size,
        };
        let cap = qsa_selection_width(K_TOPK_MAX_CELLS, cfg.idx_top_k, cfg.idx_block);
        let max_batch = unsafe { (f.fused_max_batch)() }.max(1);
        if rt.objects.expert_cache.is_none() {
            return Err("owned prefill: expert_cache not allocated".to_string());
        }
        if rt.plan.native_experts.is_none() {
            return Err("owned prefill: native_experts layout missing".to_string());
        }
        let ss = match slot {
            None => &rt.objects.main_session,
            Some(idx) => &rt.objects.batch_sessions[idx],
        };
        let ss_gdn_state = ss.gdn_state;
        let ss_ple_hist = ss.ple_hist;
        let ss_qsa = ss.qsa_states.clone();
        let dflash_active = super::dflash::is_active();

        let pf_pad = std::env::var("STRATA_PF_PAD").ok().as_deref() == Some("1");
        let ldx_hc = if pf_pad { hc * n + 64 } else { hc * n };
        let ldx_zv = if pf_pad { zv + 64 } else { 0 };
        let ldx_n = if pf_pad { n + 64 } else { 0 };
        let ld_n_upmix = if pf_pad { n + 64 } else { n };
        let rem_after = (prompt_len - (i64::from(pos0) + t64)).max(0);
        let mut blob_ptrs: Vec<*const u8> = vec![ptr::null(); max_batch as usize];
        let prof = std::env::var("TALUS_PF_PROF").ok().as_deref() == Some("1");
        let ev_prof = std::env::var("TALUS_PF_EVPROF").ok().as_deref() == Some("1");
        let mut ev_t = PfEvTimer::new(ev_prof);
        let mut t_ple = 0.0f64;
        let mut t_hc = 0.0f64;
        let mut t_hcd = 0.0f64;
        let mut t_upm = 0.0f64;
        let mut t_wr = 0.0f64;
        let mut n_hcd_ok = 0u32;
        let mut n_upm_ok = 0u32;
        let mut n_dm16_ok = 0u32;
        let mut t_gdn = 0.0f64;
        let mut t_qsa = 0.0f64;
        let mut t_moe = 0.0f64;
        let mut t_sh = 0.0f64;
        let mut t_exp = 0.0f64;
        let mut t_comb = 0.0f64;
        let mut t_df = 0.0f64;
        let t_all = sync_t_if_prof(rt, prof);

        let n_layers = cfg.n_layers as usize;
        let mut yield_sess =
            yield_planner.begin_chunk(t, n_layers, has_active_decoders, decode_share);
        if yield_sess.is_enabled() {
            unsafe {
                let _ = hip_sys::hipEventRecord(self.yield_ev_start, cs.cast());
            }
        }

        // 5. Execute all `n_layers` batched layers.
        for l in 0..n_layers {
            let w = &layers[l];
            unsafe {
                // --- PLE block (at entry to layer 1, BEFORE layer 1 Attention HC read, matching `prefill.rs:2621`) ---
                // Gather PLE rows across multiple CPU threads into reusable pinned `self.ple_host`
                // while layer 0 executes asynchronously on the GPU, then issue pinned async H2D.
                if l == 1 && ple_on {
                    if self.ple_pending {
                        let rc = hip_sys::hipEventSynchronize(self.ple_copied);
                        if rc != hip_sys::hipSuccess {
                            return Err(format!("owned prefill: ple event sync failed ({rc:?})"));
                        }
                        self.ple_pending = false;
                    }
                    let ple_table = rt.objects.ple_table.as_ref().unwrap();
                    let n_heads = super::weights::ple_reader::PLE_N_HEADS;
                    let n_us = n as usize;
                    let nth = if ple_table.mmap_mode() && t >= 128 {
                        (t / 64).min(8)
                    } else {
                        1
                    };
                    let rows_all = &mut self.ple_rows[..t * n_heads];
                    let emb_all = &mut self.ple_host.as_mut_slice()[..t * n_us];
                    if nth > 1 {
                        let mut first_err: Option<String> = None;
                        std::thread::scope(|sc| {
                            let mut handles = Vec::with_capacity(nth);
                            let mut rem_rows = rows_all;
                            let mut rem_emb = emb_all;
                            for k in 0..nth {
                                let a = t * k / nth;
                                let b = t * (k + 1) / nth;
                                let cnt = b - a;
                                let (r_cur, r_rest) = rem_rows.split_at_mut(cnt * n_heads);
                                let (e_cur, e_rest) = rem_emb.split_at_mut(cnt * n_us);
                                rem_rows = r_rest;
                                rem_emb = e_rest;
                                handles.push(sc.spawn(move || -> Result<(), String> {
                                    let at = |idx: usize| -> i32 {
                                        if idx < 2 {
                                            ple_prev0[idx]
                                        } else {
                                            tokens[idx - 2]
                                        }
                                    };
                                    let mut pv = [at(a), at(a + 1)];
                                    for i in 0..cnt {
                                        let tok = tokens[a + i];
                                        super::weights::ple::ngram_rows_one(
                                            tok,
                                            pv,
                                            &mut r_cur[i * n_heads..(i + 1) * n_heads],
                                        );
                                        pv = [pv[1], tok];
                                    }
                                    ple_table.gather_batch(r_cur, cnt, e_cur)
                                }));
                            }
                            for h in handles {
                                match h.join() {
                                    Ok(Ok(())) => {}
                                    Ok(Err(e)) => {
                                        if first_err.is_none() {
                                            first_err = Some(e);
                                        }
                                    }
                                    Err(_) => {
                                        if first_err.is_none() {
                                            first_err =
                                                Some("owned prefill: PLE worker panicked".into());
                                        }
                                    }
                                }
                            }
                        });
                        if let Some(e) = first_err {
                            return Err(e);
                        }
                    } else {
                        let mut pv = ple_prev0;
                        for (i, &tok) in tokens.iter().enumerate() {
                            super::weights::ple::ngram_rows_one(
                                tok,
                                pv,
                                &mut rows_all[i * n_heads..(i + 1) * n_heads],
                            );
                            pv = [pv[1], tok];
                        }
                        ple_table.gather_batch(rows_all, t, emb_all)?;
                    }
                    let rc1 = hip_sys::hipMemcpyAsync(
                        self.ple_emb.as_mut_ptr().cast(),
                        self.ple_host.as_ptr().cast(),
                        t * n_us * 4,
                        hip_sys::hipMemcpyHostToDevice,
                        cs.cast(),
                    );
                    let rc2 = hip_sys::hipEventRecord(self.ple_copied, cs.cast());
                    if rc1 != hip_sys::hipSuccess || rc2 != hip_sys::hipSuccess {
                        return Err(format!("owned prefill: PLE H2D failed ({rc1:?}, {rc2:?})"));
                    }
                    self.ple_pending = true;
                    ev_t.mark(0, cs);
                    let tp = sync_t_if_prof(rt, prof);
                    if let Some(ref sp) = standalone_ple {
                        let hdim = hc * n;
                        let use_batch_ple = sp.ple_postops_batch_raw.is_some()
                            && !sp.weights.value_bf16.is_null()
                            && (!sp.weights.key_bf16.is_null()
                                || (!sp.weights.key_native_data.is_null()
                                    && sp.weights.key_native_type >= 0))
                            && t >= 2;
                        if use_batch_ple {
                            let postops = sp.ple_postops_batch_raw.unwrap();
                            let key = self.dm_buf.as_mut_ptr();
                            let qn = self.dm_buf.as_mut_ptr().add(t * (hdim as usize));
                            let val = self.mixed.as_mut_ptr();
                            let gated = self.gated.as_mut_ptr();
                            let gate = self.lo_buf.as_mut_ptr();
                            let e16 = self.mixed16.as_mut_ptr();
                            let emb = self.ple_emb.as_ptr();
                            if !sp.weights.key_bf16.is_null() {
                                (f.to_bf16)(emb, e16, t64 * n, cs, ptr::null_mut());
                                (f.gemm_bf16)(
                                    self.gemm,
                                    e16,
                                    sp.weights.key_bf16,
                                    key,
                                    t64,
                                    hdim,
                                    n,
                                    0,
                                    0.0,
                                    0,
                                );
                            } else {
                                (f.to_f16)(emb, e16, t64 * n, cs);
                                (f.gemm_native)(
                                    self.gemm,
                                    e16,
                                    sp.weights.key_native_type,
                                    sp.weights.key_native_data,
                                    key,
                                    t64,
                                    hdim,
                                    n,
                                    0,
                                    0.0,
                                    0,
                                );
                                (f.to_bf16)(emb, e16, t64 * n, cs, ptr::null_mut());
                            }
                            (f.gemm_bf16)(
                                self.gemm,
                                e16,
                                sp.weights.value_bf16,
                                val,
                                t64,
                                n,
                                n,
                                0,
                                0.0,
                                0,
                            );
                            if r16_fmt > 0 {
                                (f.gr16_widen)(
                                    self.r16_buf.as_ptr(),
                                    self.r_buf.as_mut_ptr(),
                                    t64,
                                    r16_fmt,
                                    cs,
                                );
                            }
                            let rc = postops(
                                &sp.weights,
                                key,
                                self.r_buf.as_mut_ptr(),
                                val,
                                ss_ple_hist,
                                qn,
                                gated,
                                gate,
                                t64 as i32,
                                cs,
                            );
                            if rc < 0 {
                                return Err("owned prefill: ple_postops_batch_raw failed".into());
                            }
                            if r16_fmt > 0 {
                                (f.gr16_narrow)(
                                    self.r_buf.as_ptr(),
                                    self.r16_buf.as_mut_ptr(),
                                    t64,
                                    r16_fmt,
                                    cs,
                                );
                            }
                        } else {
                            if r16_fmt > 0 {
                                (f.gr16_widen)(
                                    self.r16_buf.as_ptr(),
                                    self.r_buf.as_mut_ptr(),
                                    t64,
                                    r16_fmt,
                                    cs,
                                );
                            }
                            for ti in 0..t {
                                let emb_i = self.ple_emb.as_ptr().add(ti * (n as usize));
                                let r_i = self.r_buf.as_mut_ptr().add(ti * (hc * n) as usize);
                                let norm_out = self.gated.as_mut_ptr();
                                let rc = (sp.ple_block_raw)(
                                    &sp.weights,
                                    emb_i,
                                    r_i,
                                    ss_ple_hist,
                                    norm_out,
                                    ple_scratch_ptr,
                                    cs,
                                );
                                if rc < 0 {
                                    return Err("owned prefill: ple_block_raw failed".into());
                                }
                                (f.ple_history_advance)(ss_ple_hist, norm_out, cs);
                            }
                            if r16_fmt > 0 {
                                (f.gr16_narrow)(
                                    self.r_buf.as_ptr(),
                                    self.r16_buf.as_mut_ptr(),
                                    t64,
                                    r16_fmt,
                                    cs,
                                );
                            }
                        }
                    }
                    if prof {
                        t_ple += sync_t_if_prof(rt, prof).duration_since(tp).as_secs_f64() * 1000.0;
                    }
                }

                let th0 = sync_t_if_prof(rt, prof);
                ev_t.mark(1, cs);
                // --- Attention/Mixer HC Read --- (fused into previous layer's MoE HC write except at l=0 or after PLE at l=1)
                if l == 0 || (l == 1 && ple_on) {
                    if r16_fmt > 0 {
                        (f.gr16_norm_rs)(
                            self.r16_buf.as_ptr(),
                            w.hc_norm[0],
                            eps,
                            self.rs_buf.as_mut_ptr(),
                            self.xn16.as_mut_ptr(),
                            t64,
                            r16_fmt,
                            cs,
                            ptr::null_mut(),
                            ldx_hc,
                        );
                    } else {
                        (f.gr_norm_rs)(
                            self.r_buf.as_ptr(),
                            w.hc_norm[0],
                            eps,
                            self.rs_buf.as_mut_ptr(),
                            self.xn16.as_mut_ptr(),
                            t64,
                            cs,
                            ptr::null_mut(),
                            ldx_hc,
                        );
                    }
                }
                let thcd0 = sync_t_if_prof(rt, prof);
                let fused0 = t64 >= 16
                    && !w.hc_down[0].is_null()
                    && !w.hc_inject[0].is_null()
                    && (f.pf_hcdown_bf16)(
                        self.xn16.as_ptr(),
                        ldx_hc,
                        w.hc_down[0],
                        w.hc_inject[0],
                        hc_lr,
                        hc,
                        self.lo_buf.as_mut_ptr(),
                        self.inj.as_mut_ptr(),
                        t64,
                        hc * n,
                        cs,
                    ) != 0;
                if prof {
                    if fused0 {
                        n_hcd_ok += 1;
                    }
                    t_hcd += sync_t_if_prof(rt, prof).duration_since(thcd0).as_secs_f64() * 1000.0;
                }
                if !fused0 {
                    let wd0 = self.hc_bf16_ptr(w.hc_down[0], w.hc_q8_down[0], hc_lr * hc * n, cs);
                    (f.gemm_bf16)(
                        self.gemm,
                        self.xn16.as_ptr(),
                        wd0,
                        self.lo_buf.as_mut_ptr(),
                        t64,
                        hc_lr,
                        hc * n,
                        0,
                        0.0,
                        ldx_hc,
                    );
                    let wi0 = self.hc_bf16_ptr(w.hc_inject[0], w.hc_q8_inject[0], hc * hc * n, cs);
                    (f.gemm_bf16)(
                        self.gemm,
                        self.xn16.as_ptr(),
                        wi0,
                        self.inj.as_mut_ptr(),
                        t64,
                        hc,
                        hc * n,
                        0,
                        0.0,
                        ldx_hc,
                    );
                }
                (f.gr_silu)(
                    self.lo_buf.as_ptr(),
                    self.lo16.as_mut_ptr(),
                    t64,
                    cs,
                    ptr::null_mut(),
                );
                let tupm0 = sync_t_if_prof(rt, prof);
                ev_t.mark(2, cs);
                let need_tap =
                    dflash_active && super::dflash::tap_needed_for_chunk(l as i64, rem_after);
                let upmix0_mixed = if need_tap {
                    self.mixed.as_mut_ptr()
                } else {
                    ptr::null_mut()
                };
                let upmixed0 = !w.hc_up[0].is_null()
                    && if r16_fmt > 0 {
                        (f.gr16_upmix_ld2)(
                            self.lo16.as_ptr(),
                            w.hc_up[0],
                            self.r16_buf.as_ptr(),
                            self.rs_buf.as_ptr(),
                            w.hc_norm[0],
                            upmix0_mixed,
                            self.mixed16.as_mut_ptr(),
                            self.mixed_h.as_mut_ptr(),
                            t64,
                            r16_fmt,
                            ld_n_upmix,
                            ld_n_upmix,
                            cs,
                        ) != 0
                    } else {
                        (f.gr_upmix)(
                            self.lo16.as_ptr(),
                            w.hc_up[0],
                            self.r_buf.as_ptr(),
                            self.rs_buf.as_ptr(),
                            w.hc_norm[0],
                            upmix0_mixed,
                            self.mixed16.as_mut_ptr(),
                            self.mixed_h.as_mut_ptr(),
                            t64,
                            cs,
                            ld_n_upmix,
                            ld_n_upmix,
                        ) != 0
                    };
                if prof {
                    if upmixed0 {
                        n_upm_ok += 1;
                    }
                    t_upm += sync_t_if_prof(rt, prof).duration_since(tupm0).as_secs_f64() * 1000.0;
                }
                let ldx_m0 = if upmixed0 { ldx_n } else { 0 };
                if !upmixed0 {
                    let wu0 = self.hc_bf16_ptr(w.hc_up[0], w.hc_q8_up[0], hc * n * hc_lr, cs);
                    (f.gemm_bf16)(
                        self.gemm,
                        self.lo16.as_ptr(),
                        wu0,
                        self.gated.as_mut_ptr(),
                        t64,
                        hc * n,
                        hc_lr,
                        0,
                        0.0,
                        0,
                    );
                    (f.gr_mix_r)(
                        self.r_buf.as_ptr(),
                        self.rs_buf.as_ptr(),
                        w.hc_norm[0],
                        self.gated.as_ptr(),
                        self.mixed.as_mut_ptr(),
                        self.mixed16.as_mut_ptr(),
                        t64,
                        cs,
                        self.mixed_h.as_mut_ptr(),
                        ptr::null_mut(),
                    );
                }

                // DFlash2 target-layer feature tap during prefill (tail chunks only).
                if need_tap {
                    super::dflash::tap_prefill(l as i64, self.mixed.as_ptr(), t64, cs);
                }
                if prof {
                    t_hc += sync_t_if_prof(rt, prof).duration_since(th0).as_secs_f64() * 1000.0;
                }
                let tm0 = sync_t_if_prof(rt, prof);
                ev_t.mark(if qsa_idx[l] < 0 { 3 } else { 4 }, cs);

                // --- Mixer: GDN or QSA ---
                if qsa_idx[l] < 0 {
                    let gi = gdn_idx[l] as usize;
                    let state = ss_gdn_state.add(gi * gdn_floats);
                    let hist = state.add(state_floats);
                    (f.gemm_native)(
                        self.gemm,
                        self.mixed_h.as_ptr(),
                        w.qkv_type,
                        w.qkv,
                        self.qkv.as_mut_ptr(),
                        t64,
                        ch,
                        n,
                        0,
                        0.0,
                        ldx_m0,
                    );
                    (f.gemm_native)(
                        self.gemm,
                        self.mixed_h.as_ptr(),
                        w.gate_type,
                        w.gate,
                        self.z_buf.as_mut_ptr(),
                        t64,
                        zv,
                        n,
                        0,
                        0.0,
                        ldx_m0,
                    );
                    (f.gemm_bf16)(
                        self.gemm,
                        self.mixed16.as_ptr(),
                        w.alpha,
                        self.ab_buf.as_mut_ptr(),
                        t64,
                        hv,
                        n,
                        2 * hv,
                        0.0,
                        ldx_m0,
                    );
                    (f.gemm_bf16)(
                        self.gemm,
                        self.mixed16.as_ptr(),
                        w.beta,
                        self.ab_buf.as_mut_ptr().add(hv as usize),
                        t64,
                        hv,
                        n,
                        2 * hv,
                        0.0,
                        ldx_m0,
                    );
                    (f.gdn_gates)(
                        self.ab_buf.as_ptr(),
                        w.dt,
                        w.ssm_a,
                        self.gate_buf.as_mut_ptr(),
                        self.beta_buf.as_mut_ptr(),
                        t64,
                        cs,
                    );
                    (f.gdn_conv)(
                        hist,
                        self.qkv.as_ptr(),
                        w.conv1d,
                        self.h_buf.as_mut_ptr(),
                        t64,
                        eps,
                        cs,
                    );
                    (f.gdn_recurrence)(
                        state,
                        self.h_buf.as_ptr(),
                        self.gate_buf.as_ptr(),
                        self.beta_buf.as_ptr(),
                        self.z_buf.as_ptr(),
                        w.ssm_norm,
                        eps,
                        self.y_buf.as_mut_ptr(),
                        self.y16.as_mut_ptr(),
                        t64,
                        cs,
                        ldx_zv,
                    );
                    (f.gemm_native)(
                        self.gemm,
                        self.y16.as_ptr(),
                        w.out_type,
                        w.out,
                        self.bo.as_mut_ptr(),
                        t64,
                        n,
                        zv,
                        0,
                        0.0,
                        ldx_zv,
                    );
                } else {
                    let qi = qsa_idx[l] as usize;
                    let st = &ss_qsa[qi];
                    (f.gemm_native)(
                        self.gemm,
                        self.mixed_h.as_ptr(),
                        w.q_type,
                        w.q,
                        self.q_full.as_mut_ptr(),
                        t64,
                        nh * 2 * hd,
                        n,
                        0,
                        0.0,
                        ldx_m0,
                    );
                    (f.gemm_native)(
                        self.gemm,
                        self.mixed_h.as_ptr(),
                        w.k_type,
                        w.k,
                        self.k_buf.as_mut_ptr(),
                        t64,
                        nkv * hd,
                        n,
                        0,
                        0.0,
                        ldx_m0,
                    );
                    (f.gemm_native)(
                        self.gemm,
                        self.mixed_h.as_ptr(),
                        w.v_type,
                        w.v,
                        self.v_buf.as_mut_ptr(),
                        t64,
                        nkv * hd,
                        n,
                        0,
                        0.0,
                        ldx_m0,
                    );
                    (f.gemm_bf16)(
                        self.gemm,
                        self.mixed16.as_ptr(),
                        w.idx_k,
                        self.idx_raw.as_mut_ptr(),
                        t64,
                        id,
                        n,
                        0,
                        0.0,
                        ldx_m0,
                    );
                    (f.gemm_bf16)(
                        self.gemm,
                        self.mixed16.as_ptr(),
                        w.idx_q,
                        self.q_idx.as_mut_ptr(),
                        t64,
                        iq * id,
                        n,
                        0,
                        0.0,
                        ldx_m0,
                    );
                    (f.rms_rope_rows)(
                        self.q_full.as_ptr(),
                        nh * 2 * hd,
                        2 * hd,
                        self.q_buf.as_mut_ptr(),
                        nh * hd,
                        w.q_norm,
                        t64,
                        nh,
                        hd,
                        eps,
                        i64::from(pos0),
                        cs,
                    );
                    (f.rms_rope_rows)(
                        self.k_buf.as_ptr(),
                        nkv * hd,
                        hd,
                        self.k_buf.as_mut_ptr(),
                        nkv * hd,
                        w.k_norm,
                        t64,
                        nkv,
                        hd,
                        eps,
                        i64::from(pos0),
                        cs,
                    );
                    (f.rms_rope_rows)(
                        self.q_idx.as_ptr(),
                        iq * id,
                        id,
                        self.q_idx.as_mut_ptr(),
                        iq * id,
                        w.iq_norm,
                        t64,
                        iq,
                        id,
                        eps,
                        i64::from(pos0),
                        cs,
                    );
                    if st.kv_rot {
                        (f.fwht256)(self.k_buf.as_mut_ptr(), t64 * nkv, cs);
                        (f.fwht256)(self.v_buf.as_mut_ptr(), t64 * nkv, cs);
                    }
                    if st.kv_rht_fmt != 0 {
                        let kb = if st.kv_rht_fmt == 6 {
                            st.k_q as *mut u8
                        } else {
                            st.k_q4
                        };
                        let vb = if st.kv_rht_fmt == 4 {
                            st.v_q4
                        } else {
                            st.v_q as *mut u8
                        };
                        let append_rht = f.kv_append_rht.ok_or_else(|| {
                            "owned prefill: tk_qwen4exp_p2_kv_append_rht missing (rebuild libtalus_kernels_qwen4)".to_string()
                        })?;
                        append_rht(
                            kb,
                            vb,
                            st.k_scale,
                            st.v_scale,
                            st.page_table,
                            i64::from(pos0),
                            t64,
                            self.k_buf.as_ptr(),
                            self.v_buf.as_ptr(),
                            &qsa_shapes,
                            st.kv_rht_fmt,
                            cs,
                        );
                    } else if st.kv_q4 {
                        (f.kv_append_q4)(
                            st.k_q4,
                            st.v_q4,
                            st.page_table,
                            i64::from(pos0),
                            t64,
                            self.k_buf.as_ptr(),
                            self.v_buf.as_ptr(),
                            &qsa_shapes,
                            cs,
                            ptr::null(),
                            ptr::null(),
                        );
                    } else {
                        (f.kv_append)(
                            self.k_buf.as_ptr(),
                            self.v_buf.as_ptr(),
                            t64,
                            i64::from(pos0),
                            st.page_table,
                            page_size,
                            st.k_pool,
                            st.v_pool,
                            st.k_q,
                            st.v_q,
                            st.k_scale,
                            st.v_scale,
                            cs,
                            ptr::null(),
                            ptr::null(),
                        );
                    }
                    let idx_bufs = TkP2IdxBufs {
                        tail: st.idx_tail,
                        dead: st.idx_dead,
                        pooled: st.idx_pooled,
                        block_pos: st.idx_block_pos,
                    };
                    let mut ebuf = [0 as c_char; 256];
                    if (f.indexer_append_batch)(
                        self.idx_raw.as_ptr(),
                        t64,
                        i64::from(pos0),
                        w.ik_norm,
                        eps,
                        &idx_bufs,
                        &qsa_shapes,
                        st.max_cells,
                        cs,
                        ebuf.as_mut_ptr(),
                        ebuf.len(),
                    ) == 0
                    {
                        return Err(format!(
                            "owned prefill: indexer_append_batch layer {l} failed"
                        ));
                    }
                    let max_blocks = st.max_cells / cfg.idx_block.max(1) + 2;
                    let active_blocks = (i64::from(pos0) + t64) / cfg.idx_block.max(1) + 1;
                    if (f.block_scores_tc)(
                        st.idx_pooled,
                        st.idx_dead,
                        self.q_idx.as_ptr(),
                        self.steps_dev.as_ptr(),
                        t64,
                        max_blocks,
                        &qsa_shapes,
                        self.scores.as_mut_ptr(),
                        cs,
                        active_blocks,
                    ) == 0
                    {
                        (f.block_scores)(
                            st.idx_pooled,
                            st.idx_dead,
                            self.q_idx.as_ptr(),
                            self.steps_dev.as_ptr(),
                            t64,
                            max_blocks,
                            &qsa_shapes,
                            self.scores.as_mut_ptr(),
                            cs,
                            active_blocks,
                        );
                    }
                    (f.block_topk)(
                        self.scores.as_ptr(),
                        self.steps_dev.as_ptr(),
                        t64,
                        max_blocks,
                        cap,
                        &qsa_shapes,
                        self.sel_ids.as_mut_ptr(),
                        cs,
                        active_blocks,
                    );
                    if st.kv_rot {
                        (f.fwht256)(self.q_buf.as_mut_ptr(), t64 * nh, cs);
                    }
                    let pools = if st.kv_rht_fmt != 0 {
                        TkP2AttnPools {
                            k_pool: ptr::null(),
                            v_pool: ptr::null(),
                            k_q: if st.kv_rht_fmt == 6 {
                                st.k_q
                            } else {
                                ptr::null()
                            },
                            v_q: if st.kv_rht_fmt == 5 || st.kv_rht_fmt == 6 {
                                st.v_q
                            } else {
                                ptr::null()
                            },
                            k_scale: st.k_scale,
                            v_scale: st.v_scale,
                            k_q4: if st.kv_rht_fmt == 6 {
                                st.k_q as *const u8
                            } else {
                                st.k_q4
                            },
                            v_q4: if st.kv_rht_fmt == 4 {
                                st.v_q4
                            } else {
                                ptr::null()
                            },
                            page_table: st.page_table,
                        }
                    } else {
                        TkP2AttnPools {
                            k_pool: if !st.kv_int8 && !st.kv_q4 && !st.kv_hybrid {
                                st.k_pool
                            } else {
                                ptr::null()
                            },
                            v_pool: if !st.kv_int8 && !st.kv_q4 && !st.kv_hybrid {
                                st.v_pool
                            } else {
                                ptr::null()
                            },
                            k_q: if st.kv_int8 || st.kv_hybrid {
                                st.k_q
                            } else {
                                ptr::null()
                            },
                            v_q: if st.kv_int8 && !st.kv_hybrid {
                                st.v_q
                            } else {
                                ptr::null()
                            },
                            k_scale: if st.kv_int8 || st.kv_hybrid {
                                st.k_scale
                            } else {
                                ptr::null()
                            },
                            v_scale: if st.kv_int8 && !st.kv_hybrid {
                                st.v_scale
                            } else {
                                ptr::null()
                            },
                            k_q4: if st.kv_q4 { st.k_q4 } else { ptr::null() },
                            v_q4: if st.kv_q4 || st.kv_hybrid {
                                st.v_q4
                            } else {
                                ptr::null()
                            },
                            page_table: st.page_table,
                        }
                    };
                    let ld_a = nh * hd + 64;
                    let gated_ok = !st.kv_rot
                        && !st.kv_hybrid
                        && (f.prompt_attn_gated)(
                            self.q_buf.as_ptr(),
                            &pools,
                            self.sel_ids.as_ptr(),
                            self.steps_dev.as_ptr(),
                            cap,
                            &qsa_shapes,
                            self.q_full.as_ptr(),
                            self.attn16.as_mut_ptr(),
                            ld_a,
                            t64,
                            cs,
                        ) != 0;
                    if !gated_ok {
                        if (f.fnp_tile_attn)(
                            self.q_buf.as_ptr(),
                            &pools,
                            self.sel_ids.as_ptr(),
                            self.steps_dev.as_ptr(),
                            cap,
                            &qsa_shapes,
                            self.attn.as_mut_ptr(),
                            t64,
                            cs,
                        ) == 0
                            && (f.prompt_attn_batch)(
                                self.q_buf.as_ptr(),
                                &pools,
                                self.sel_ids.as_ptr(),
                                self.steps_dev.as_ptr(),
                                cap,
                                &qsa_shapes,
                                self.attn.as_mut_ptr(),
                                t64,
                                cs,
                            ) == 0
                        {
                            return Err(format!(
                                "owned prefill: prompt attention layer {l} failed"
                            ));
                        }
                        if st.kv_rot {
                            (f.fwht256)(self.attn.as_mut_ptr(), t64 * nh, cs);
                        }
                        (f.gate_attn)(
                            self.attn.as_ptr(),
                            self.q_full.as_ptr(),
                            self.attn16.as_mut_ptr(),
                            t64,
                            cs,
                            ld_a,
                        );
                    }
                    (f.gemm_native)(
                        self.gemm,
                        self.attn16.as_ptr(),
                        w.o_type,
                        w.o,
                        self.bo.as_mut_ptr(),
                        t64,
                        n,
                        nh * hd,
                        0,
                        0.0,
                        ld_a,
                    );
                }

                // --- Fused Attention HC Write + MoE HC Read Norm ---
                if prof {
                    let dt = sync_t_if_prof(rt, prof).duration_since(tm0).as_secs_f64() * 1000.0;
                    if qsa_idx[l] < 0 {
                        t_gdn += dt;
                    } else {
                        t_qsa += dt;
                    }
                }
                let tmhc0 = sync_t_if_prof(rt, prof);
                let twr0 = sync_t_if_prof(rt, prof);
                ev_t.mark(5, cs);
                if r16_fmt > 0 {
                    (f.gr16_write_norm_rs)(
                        self.r16_buf.as_mut_ptr(),
                        self.bo.as_ptr(),
                        self.inj.as_ptr(),
                        hc,
                        w.hc_norm[1],
                        eps,
                        self.rs_buf.as_mut_ptr(),
                        self.xn16.as_mut_ptr(),
                        t64,
                        r16_fmt,
                        cs,
                        ptr::null_mut(),
                        ldx_hc,
                    );
                } else {
                    (f.gr_write_norm_rs)(
                        self.r_buf.as_mut_ptr(),
                        self.bo.as_ptr(),
                        self.inj.as_ptr(),
                        hc,
                        w.hc_norm[1],
                        eps,
                        self.rs_buf.as_mut_ptr(),
                        self.xn16.as_mut_ptr(),
                        t64,
                        cs,
                        ptr::null_mut(),
                        ldx_hc,
                    );
                }
                if prof {
                    t_wr += sync_t_if_prof(rt, prof).duration_since(twr0).as_secs_f64() * 1000.0;
                }
                ev_t.mark(6, cs);
                let fused1 = t64 >= 16
                    && !w.hc_down[1].is_null()
                    && !w.hc_inject[1].is_null()
                    && (f.pf_hcdown_bf16)(
                        self.xn16.as_ptr(),
                        ldx_hc,
                        w.hc_down[1],
                        w.hc_inject[1],
                        hc_lr,
                        hc,
                        self.lo_buf.as_mut_ptr(),
                        self.inj.as_mut_ptr(),
                        t64,
                        hc * n,
                        cs,
                    ) != 0;
                if !fused1 {
                    let wd1 = self.hc_bf16_ptr(w.hc_down[1], w.hc_q8_down[1], hc_lr * hc * n, cs);
                    (f.gemm_bf16)(
                        self.gemm,
                        self.xn16.as_ptr(),
                        wd1,
                        self.lo_buf.as_mut_ptr(),
                        t64,
                        hc_lr,
                        hc * n,
                        0,
                        0.0,
                        ldx_hc,
                    );
                    let wi1 = self.hc_bf16_ptr(w.hc_inject[1], w.hc_q8_inject[1], hc * hc * n, cs);
                    (f.gemm_bf16)(
                        self.gemm,
                        self.xn16.as_ptr(),
                        wi1,
                        self.inj.as_mut_ptr(),
                        t64,
                        hc,
                        hc * n,
                        0,
                        0.0,
                        ldx_hc,
                    );
                }
                (f.gr_silu)(
                    self.lo_buf.as_ptr(),
                    self.lo16.as_mut_ptr(),
                    t64,
                    cs,
                    ptr::null_mut(),
                );
                let mut upmix1_qact_done = false;
                let mut upmixed1 = false;
                if !w.hc_up[1].is_null() {
                    if r16_fmt > 0 {
                        if (f.gr16_upmix_qact)(
                            self.lo16.as_ptr(),
                            w.hc_up[1],
                            self.r16_buf.as_ptr(),
                            self.rs_buf.as_ptr(),
                            w.hc_norm[1],
                            ptr::null_mut(),
                            self.mixed16.as_mut_ptr(),
                            self.mixed_h.as_mut_ptr(),
                            self.xa_buf.as_mut_ptr(),
                            t64,
                            r16_fmt,
                            ld_n_upmix,
                            ld_n_upmix,
                            cs,
                        ) != 0
                        {
                            upmixed1 = true;
                            upmix1_qact_done = true;
                        }
                    }
                    if !upmixed1 {
                        upmixed1 = if r16_fmt > 0 {
                            (f.gr16_upmix_ld2)(
                                self.lo16.as_ptr(),
                                w.hc_up[1],
                                self.r16_buf.as_ptr(),
                                self.rs_buf.as_ptr(),
                                w.hc_norm[1],
                                self.mixed.as_mut_ptr(),
                                self.mixed16.as_mut_ptr(),
                                self.mixed_h.as_mut_ptr(),
                                t64,
                                r16_fmt,
                                ld_n_upmix,
                                ld_n_upmix,
                                cs,
                            ) != 0
                        } else {
                            (f.gr_upmix)(
                                self.lo16.as_ptr(),
                                w.hc_up[1],
                                self.r_buf.as_ptr(),
                                self.rs_buf.as_ptr(),
                                w.hc_norm[1],
                                self.mixed.as_mut_ptr(),
                                self.mixed16.as_mut_ptr(),
                                self.mixed_h.as_mut_ptr(),
                                t64,
                                cs,
                                ld_n_upmix,
                                ld_n_upmix,
                            ) != 0
                        };
                    }
                }
                let ldx_m1 = if upmixed1 { ldx_n } else { 0 };
                if !upmixed1 {
                    let wu1 = self.hc_bf16_ptr(w.hc_up[1], w.hc_q8_up[1], hc * n * hc_lr, cs);
                    (f.gemm_bf16)(
                        self.gemm,
                        self.lo16.as_ptr(),
                        wu1,
                        self.gated.as_mut_ptr(),
                        t64,
                        hc * n,
                        hc_lr,
                        0,
                        0.0,
                        0,
                    );
                    (f.gr_mix_r)(
                        self.r_buf.as_ptr(),
                        self.rs_buf.as_ptr(),
                        w.hc_norm[1],
                        self.gated.as_ptr(),
                        self.mixed.as_mut_ptr(),
                        self.mixed16.as_mut_ptr(),
                        t64,
                        cs,
                        self.mixed_h.as_mut_ptr(),
                        ptr::null_mut(),
                    );
                }

                // --- MoE Router + Shared Expert + Fused Routed Experts ---
                if prof {
                    t_hc += sync_t_if_prof(rt, prof).duration_since(tmhc0).as_secs_f64() * 1000.0;
                }
                let tmfe0 = sync_t_if_prof(rt, prof);
                ev_t.mark(7, cs);
                (f.gemm_bf16)(
                    self.gemm,
                    self.mixed16.as_ptr(),
                    w.router,
                    self.logits.as_mut_ptr(),
                    t64,
                    ne,
                    n,
                    0,
                    0.0,
                    ldx_m1,
                );
                (f.route)(
                    self.logits.as_ptr(),
                    self.ids_dev.as_mut_ptr(),
                    self.route_w.as_mut_ptr(),
                    t64,
                    ne,
                    cs,
                );
                // Shared expert
                (f.gemm_native)(
                    self.gemm,
                    self.mixed_h.as_ptr(),
                    w.sg_type,
                    w.sg,
                    self.sh_g.as_mut_ptr(),
                    t64,
                    nff,
                    n,
                    0,
                    0.0,
                    ldx_m1,
                );
                (f.gemm_native)(
                    self.gemm,
                    self.mixed_h.as_ptr(),
                    w.su_type,
                    w.su,
                    self.sh_u.as_mut_ptr(),
                    t64,
                    nff,
                    n,
                    0,
                    0.0,
                    ldx_m1,
                );
                (f.swiglu_pair)(
                    self.sh_g.as_ptr(),
                    self.sh_u.as_ptr(),
                    self.sh_h16.as_mut_ptr(),
                    t64,
                    cs,
                );
                (f.gemm_native)(
                    self.gemm,
                    self.sh_h16.as_ptr(),
                    w.sd_type,
                    w.sd,
                    self.shared.as_mut_ptr(),
                    t64,
                    n,
                    nff,
                    0,
                    0.0,
                    0,
                );
                (f.gemm_bf16)(
                    self.gemm,
                    self.mixed16.as_ptr(),
                    w.shexp_gate_inp,
                    self.sg_out.as_mut_ptr(),
                    t64,
                    1,
                    n,
                    0,
                    0.0,
                    ldx_m1,
                );

                // Fused routed experts (all resident in `cache.base`)
                let texp0 = sync_t_if_prof(rt, prof);
                ev_t.mark(8, cs);
                if prof {
                    t_sh += texp0.duration_since(tmfe0).as_secs_f64() * 1000.0;
                }
                let row = &rt.plan.native_experts.as_ref().unwrap().rows[l];
                let row_bytes = |ty: i32, cols: i64| -> u64 {
                    if let Some((eb, bb)) = super::weights::native::block_geometry(ty as u32) {
                        ((cols.max(0) as u64) / eb.max(1)) * bb
                    } else {
                        0
                    }
                };
                let gu_row = row_bytes(row.gu_type, n);
                let d_row = row_bytes(row.d_type, nff);
                let up_off = (nff as u64) * gu_row;
                let down_off = 2 * up_off;
                let fmt = TkP2ExpertFmt {
                    native: 1,
                    gu_type: row.gu_type,
                    d_type: row.d_type,
                    mmq_layer: 0,
                    mmq_fo: 0,
                    native_supported: 1,
                    pad0: 0,
                    pad1: 0,
                    n_embd: n,
                    n_ff: nff,
                    gu_row,
                    d_row,
                    up_off,
                    down_off,
                    tail_off: row.blob_bytes,
                    blob_bytes: row.blob_bytes,
                };
                if !upmix1_qact_done {
                    (f.fused_quantize_act)(
                        self.mixed.as_ptr(),
                        t64,
                        n,
                        self.xa_buf.as_mut_ptr().cast(),
                        cs,
                        1,
                    );
                }
                (f.fused_group)(
                    self.ids_dev.as_ptr(),
                    t64 * k,
                    k as i32,
                    ne as i32,
                    self.f_scratch.as_mut_ptr().cast(),
                    self.slot_dev.as_mut_ptr(),
                    self.src_dev.as_mut_ptr(),
                    cs,
                );
                let mut sparse_pinned = false;
                if let (Some(ec), Some(es)) = (
                    rt.objects.expert_cache.as_mut(),
                    rt.objects.expert_source.as_mut(),
                ) {
                    if !ec.layer_all_resident(l) {
                        let n_ids = (t64 * k) as usize;
                        let mut h_ids = vec![0i32; n_ids];
                        let rc_cp = hip_sys::hipMemcpyAsync(
                            h_ids.as_mut_ptr().cast(),
                            self.ids_dev.as_ptr().cast(),
                            n_ids * 4,
                            hip_sys::hipMemcpyDeviceToHost,
                            cs as hip_sys::hipStream_t,
                        );
                        if rc_cp != hip_sys::hipSuccess {
                            return Err(format!("owned prefill: route ids D2H failed ({rc_cp:?})"));
                        }
                        let rc_sy = hip_sys::hipStreamSynchronize(cs as hip_sys::hipStream_t);
                        if rc_sy != hip_sys::hipSuccess {
                            return Err(format!(
                                "owned prefill: route ids sync failed ({rc_sy:?})"
                            ));
                        }
                        h_ids.sort_unstable();
                        h_ids.dedup();
                        ec.pin_layer(l);
                        sparse_pinned = true;
                        if let Err(err) = ec.ensure_experts(l, &h_ids, es) {
                            ec.unpin_layer(l);
                            return Err(err);
                        }
                    }
                }
                {
                    let cache = rt.objects.expert_cache.as_ref().unwrap();
                    let l_base = cache.layer_base(l);
                    let l_stride = cache.layer_stride(l);
                    let mut e0 = 0i32;
                    while e0 < ne as i32 {
                        let e1 = (e0 + max_batch).min(ne as i32);
                        for e in e0..e1 {
                            blob_ptrs[(e - e0) as usize] = l_base.add((e as usize) * l_stride);
                        }
                        (f.fused_experts)(
                            1,
                            &fmt,
                            e0,
                            e1,
                            blob_ptrs.as_ptr(),
                            ne as i32,
                            t64 * k,
                            self.f_scratch.as_ptr().cast(),
                            self.xa_buf.as_ptr().cast(),
                            self.src_dev.as_ptr(),
                            self.ha_buf.as_mut_ptr().cast(),
                            self.dm_buf.as_mut_ptr(),
                            1,
                            cs,
                        );
                        e0 = e1;
                    }
                }
                if sparse_pinned {
                    if let Some(ec) = rt.objects.expert_cache.as_mut() {
                        ec.unpin_layer(l);
                    }
                }
                let tcomb0 = sync_t_if_prof(rt, prof);
                ev_t.mark(9, cs);
                if prof {
                    t_exp += tcomb0.duration_since(texp0).as_secs_f64() * 1000.0;
                }
                // --- MoE combine + HC Write (fused `moe16_write_norm_rs` when R16 + dm16 active!) ---
                let dm16_on = (f.fused_dm_f16_used)() != 0;
                let fuse_next = l + 1 < layers.len() && !(l == 0 && ple_on);
                if dm16_on && r16_fmt > 0 && fuse_next {
                    if prof {
                        n_dm16_ok += 1;
                    }
                    (f.moe16_write_norm_rs)(
                        self.dm_buf.as_ptr().cast(),
                        self.slot_dev.as_ptr(),
                        self.route_w.as_ptr(),
                        self.shared.as_ptr(),
                        self.sg_out.as_ptr(),
                        self.r16_buf.as_mut_ptr(),
                        self.inj.as_ptr(),
                        hc,
                        layers[l + 1].hc_norm[0],
                        eps,
                        self.rs_buf.as_mut_ptr(),
                        self.xn16.as_mut_ptr(),
                        t64,
                        r16_fmt,
                        cs,
                        ptr::null_mut(),
                        ldx_hc,
                    );
                } else {
                    if dm16_on {
                        if prof {
                            n_dm16_ok += 1;
                        }
                        (f.moe_combine16)(
                            self.dm_buf.as_ptr().cast(),
                            self.slot_dev.as_ptr(),
                            self.route_w.as_ptr(),
                            self.shared.as_ptr(),
                            self.sg_out.as_ptr(),
                            self.bo.as_mut_ptr(),
                            t64,
                            cs,
                        );
                    } else {
                        (f.moe_combine)(
                            self.dm_buf.as_ptr(),
                            self.slot_dev.as_ptr(),
                            self.route_w.as_ptr(),
                            self.shared.as_ptr(),
                            self.sg_out.as_ptr(),
                            self.bo.as_mut_ptr(),
                            t64,
                            cs,
                            ptr::null(),
                        );
                    }
                    if fuse_next {
                        if r16_fmt > 0 {
                            (f.gr16_write_norm_rs)(
                                self.r16_buf.as_mut_ptr(),
                                self.bo.as_ptr(),
                                self.inj.as_ptr(),
                                hc,
                                layers[l + 1].hc_norm[0],
                                eps,
                                self.rs_buf.as_mut_ptr(),
                                self.xn16.as_mut_ptr(),
                                t64,
                                r16_fmt,
                                cs,
                                ptr::null_mut(),
                                ldx_hc,
                            );
                        } else {
                            (f.gr_write_norm_rs)(
                                self.r_buf.as_mut_ptr(),
                                self.bo.as_ptr(),
                                self.inj.as_ptr(),
                                hc,
                                layers[l + 1].hc_norm[0],
                                eps,
                                self.rs_buf.as_mut_ptr(),
                                self.xn16.as_mut_ptr(),
                                t64,
                                cs,
                                ptr::null_mut(),
                                ldx_hc,
                            );
                        }
                    } else if r16_fmt > 0 {
                        (f.gr16_write)(
                            self.r16_buf.as_mut_ptr(),
                            self.bo.as_ptr(),
                            self.inj.as_ptr(),
                            hc,
                            t64,
                            r16_fmt,
                            cs,
                        );
                    } else {
                        (f.gr_write)(
                            self.r_buf.as_mut_ptr(),
                            self.bo.as_ptr(),
                            self.inj.as_ptr(),
                            hc,
                            t64,
                            cs,
                        );
                    }
                }
                if prof {
                    let tn = sync_t_if_prof(rt, prof);
                    t_comb += tn.duration_since(tcomb0).as_secs_f64() * 1000.0;
                    t_moe += tn.duration_since(tmfe0).as_secs_f64() * 1000.0;
                }
            }
            if yield_sess.should_yield_after(l, n_layers) {
                unsafe {
                    let _ = hip_sys::hipEventRecord(self.yield_ev_end, cs.cast());
                    if let Some(mset) = _mrope_guard.0 {
                        mset(ptr::null());
                    }
                }
                let timer = LayerYieldGpuTimer {
                    ev_start: self.yield_ev_start,
                    ev_end: self.yield_ev_end,
                    ev_dec: self.yield_ev_dec,
                    stream: cs,
                };
                let yres = on_yield(rt, &timer);
                if let Some(mset) = _mrope_guard.0 {
                    if let Some(ref mbuf) = self.mrope_dev {
                        unsafe {
                            mset(mbuf.as_ptr());
                        }
                    }
                }
                let (pf_ms, keep_yielding) = yres?;
                yield_sess.record_yield(yield_planner, l, n_layers, pf_ms);
                if !keep_yielding {
                    yield_sess = talus_sched::ChunkYieldSession::disabled();
                } else {
                    unsafe {
                        let _ = hip_sys::hipEventRecord(self.yield_ev_start, cs.cast());
                    }
                }
            }
        }

        let yields_done = yield_sess.yields_done();
        let unyielded_tail_ms = if yields_done > 0 {
            let rem_layers = yield_sess.remaining_layers_after_last_yield(n_layers);
            let ema = yield_planner.ema_ms_per_layer();
            Some(if ema > 0.0 {
                (rem_layers as f64) * ema
            } else {
                0.0
            })
        } else {
            None
        };

        // 6. DFlash2 prefill KV inject for this chunk.
        ev_t.mark(0, cs);
        let tdf0 = sync_t_if_prof(rt, prof);
        if dflash_active {
            let df_key = match slot {
                None => ptr::dangling_mut::<c_void>(),
                Some(idx) => (idx + 2) as *mut c_void,
            };
            if let Err(e) = unsafe {
                super::dflash::prefill_from_pf(df_key, t64, i64::from(pos0), prompt_len, cs)
            } {
                eprintln!("talus-qwen4exp: dflash::prefill_from_pf warn: {e}");
            }
        }
        if prof {
            t_df += sync_t_if_prof(rt, prof).duration_since(tdf0).as_secs_f64() * 1000.0;
        }

        // 7. If this is the final chunk, copy row `t - 1` of `R` into `verifier_arena.r` and run `record_head`.
        let thd0 = sync_t_if_prof(rt, prof);
        if run_head {
            if r16_fmt > 0 {
                unsafe {
                    (f.gr16_widen)(
                        self.r16_buf.as_ptr().add((t - 1) * (hc * n) as usize),
                        self.r_buf.as_mut_ptr().add((t - 1) * (hc * n) as usize),
                        1,
                        r16_fmt,
                        cs,
                    );
                }
            }
            let va = rt
                .objects
                .verifier_arena
                .as_ref()
                .ok_or_else(|| "owned prefill: verifier_arena not allocated".to_string())?;
            let r_last = unsafe { self.r_buf.as_ptr().add((t - 1) * (hc * n) as usize) };
            let rc = unsafe {
                hip_sys::hipMemcpyAsync(
                    va.slot(6).cast(),
                    r_last.cast(),
                    (hc * n) as usize * 4,
                    hip_sys::hipMemcpyDeviceToDevice,
                    cs.cast(),
                )
            };
            if rc != hip_sys::hipSuccess {
                return Err(format!("owned prefill: final R copy failed ({rc:?})"));
            }
            let p3 = rt
                .p3
                .ok_or_else(|| "owned prefill: p3 launchers not bound".to_string())?;
            let mut rec = rt.bind_window_recorder_with_p3(&p3, slot, max_t)?;
            rec.begin(1, cs)?;
            rec.record_head()?;
            rt.sync_stream()?;
            if ev_prof {
                ev_t.fold();
                let m = &ev_t.ms;
                let tot: f64 = m.iter().sum();
                eprintln!(
                    "[pf_ev] t={t} pos0={pos0} gpu={tot:.1}ms ({:.0} tok/s) hcd0={:.1} upm0={:.1} gdn={:.1} qsa={:.1} wr0={:.1} hc1={:.1} sh={:.1} exp={:.1} comb+wr1={:.1} ple={:.1}",
                    (t as f64) * 1000.0 / tot.max(0.001),
                    m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[0]
                );
            }
            if prof {
                let t_head = sync_t_if_prof(rt, prof).duration_since(thd0).as_secs_f64() * 1000.0;
                let tot = sync_t_if_prof(rt, prof).duration_since(t_all).as_secs_f64() * 1000.0;
                eprintln!("[pf_prof] t={t} pos0={pos0} total={tot:.1}ms ({:.0} tok/s) ple={t_ple:.1}ms hc={t_hc:.1}ms (hcd={t_hcd:.1}/{n_hcd_ok} upm={t_upm:.1}/{n_upm_ok} wr={t_wr:.1}) gdn={t_gdn:.1}ms qsa={t_qsa:.1}ms moe={t_moe:.1}ms (sh={t_sh:.1} exp={t_exp:.1} comb={t_comb:.1} dm16={n_dm16_ok}) df={t_df:.1}ms head={t_head:.1}ms", (t as f64) * 1000.0 / tot.max(0.001));
            }
            return Ok(PrefillChunkOutcome {
                pred: rt.window_io.m_out.as_slice()[0],
                yields: yields_done,
                unyielded_tail_ms,
            });
        }

        // Synchronize at chunk boundary so `BPP` progress/tok/s reflects actual GPU completion
        // and Fair round-robin switching between prefill slots never misattributes GPU time.
        rt.sync_stream()?;
        if ev_prof {
            ev_t.fold();
            let m = &ev_t.ms;
            let tot: f64 = m.iter().sum();
            eprintln!(
                "[pf_ev] t={t} pos0={pos0} gpu={tot:.1}ms ({:.0} tok/s) hcd0={:.1} upm0={:.1} gdn={:.1} qsa={:.1} wr0={:.1} hc1={:.1} sh={:.1} exp={:.1} comb+wr1={:.1} ple={:.1}",
                (t as f64) * 1000.0 / tot.max(0.001),
                m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[0]
            );
        }
        if prof {
            let tot = sync_t_if_prof(rt, prof).duration_since(t_all).as_secs_f64() * 1000.0;
            eprintln!("[pf_prof] t={t} pos0={pos0} total={tot:.1}ms ({:.0} tok/s) ple={t_ple:.1}ms hc={t_hc:.1}ms (hcd={t_hcd:.1}/{n_hcd_ok} upm={t_upm:.1}/{n_upm_ok} wr={t_wr:.1}) gdn={t_gdn:.1}ms qsa={t_qsa:.1}ms moe={t_moe:.1}ms (sh={t_sh:.1} exp={t_exp:.1} comb={t_comb:.1} dm16={n_dm16_ok}) df={t_df:.1}ms", (t as f64) * 1000.0 / tot.max(0.001));
        }
        Ok(PrefillChunkOutcome {
            pred: 0,
            yields: yields_done,
            unyielded_tail_ms,
        })
    }
}
