//! Thin `qwen4exp` adapter over the shared [`crate::dflash::DFlashEngine`] runtime.
//!
//! All GPU weight loading, Q2 shortlist quantization, FP16 WMMA prefill KV injection, fused verify
//! injection, 5-layer transformer body, per-slot/batched HIP graph capture, `DFKV` ring snapshots,
//! and online `Dflash2Policy` calibration live once in [`crate::dflash`].

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use hip_sys::{hipMemcpyAsync, hipMemcpyDeviceToDevice, hipStream_t};

use crate::dflash::{
    DFlashBatchReq, DFlashEngine, DFlashShortlist, DFlashTargetHead, Dflash2Policy, DrafterMode,
    DFLASH_LAYERS, DFLASH_SPEC_Q_STRIDE, DFLASH_TAPS,
};
use crate::qwen4exp::verify_mtp::TkP4SlotDraftReq;

const K_QWEN4_VOCAB: i32 = 248_320;
const K_QWEN4_PREFIX_ROWS: i32 = 49_152;
const K_QWEN4_TAIL_ROWS: i32 = 276;
const K_VER_TAP_CAP: usize = 32;

/// Target-model device pointers passed from `StandaloneRuntime` to bind [`DFlashEngine`].
#[derive(Clone, Copy)]
pub struct DfStandaloneModel {
    pub head_w: *const c_void,
    pub head_ty: i32,
    pub n_vocab: i64,
    pub emb_ty: i32,
    pub emb_table: *const c_void,
    pub emb_row_bytes: usize,
    pub emb_n_embd: i64,
    pub max_slots: usize,
    pub stream: hipStream_t,
}

unsafe impl Send for DfStandaloneModel {}
unsafe impl Sync for DfStandaloneModel {}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DrafterCliConfig {
    mode: DrafterMode,
    dflash_path: Option<String>,
    hybrid_max_depth: i64,
    hybrid_batch_dflash_max_c: usize,
}

fn parse_drafter_cli<S: AsRef<str>>(
    argv: &[S],
    env_dflash: Option<&str>,
    env_drafter: Option<&str>,
    env_max_depth: Option<i64>,
    env_batch_max_c: usize,
) -> Result<DrafterCliConfig, String> {
    let mut cli_dflash: Option<String> = None;
    let mut cli_drafter: Option<String> = None;
    let mut has_mtp = false;
    let mut i = 1usize;
    while i < argv.len() {
        let a = argv[i].as_ref();
        match a {
            "--dflash" | "--dflash-gguf" => {
                if i + 1 >= argv.len() {
                    return Err(format!("{a} requires a GGUF path"));
                }
                cli_dflash = Some(argv[i + 1].as_ref().to_string());
                i += 2;
            }
            "--drafter" => {
                if i + 1 >= argv.len() {
                    return Err("--drafter requires one of: auto, mtp, dflash".into());
                }
                cli_drafter = Some(argv[i + 1].as_ref().to_string());
                i += 2;
            }
            "--mtp" => {
                has_mtp = true;
                i += 2;
            }
            _ => i += 1,
        }
    }
    let path = cli_dflash.or_else(|| {
        env_dflash
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    });
    let pick = cli_drafter
        .as_deref()
        .or(env_drafter)
        .unwrap_or("auto")
        .trim()
        .to_ascii_lowercase();
    let mode = match pick.as_str() {
        "mtp" => DrafterMode::MtpOnly,
        "dflash" | "dflash2" => {
            if path.is_none() {
                return Err(
                    "--drafter dflash requires --dflash <path.gguf> or TALUS_Q4_DFLASH".into(),
                );
            }
            DrafterMode::DFlashOnly
        }
        "auto" | "" => match (&path, has_mtp) {
            (Some(_), true) => DrafterMode::Hybrid,
            (Some(_), false) => DrafterMode::DFlashOnly,
            (None, _) => DrafterMode::MtpOnly,
        },
        other => {
            return Err(format!(
                "invalid --drafter '{other}' (expected auto, mtp, or dflash)"
            ));
        }
    };
    let dflash_path = if mode == DrafterMode::MtpOnly {
        None
    } else {
        path
    };
    Ok(DrafterCliConfig {
        mode,
        dflash_path,
        hybrid_max_depth: env_max_depth.unwrap_or(262_144).max(0),
        hybrid_batch_dflash_max_c: env_batch_max_c.clamp(1, 8),
    })
}

struct SlotRuntime {
    policy: Dflash2Policy,
    tau: f32,
    seed: u32,
    ctr: u32,
}

impl SlotRuntime {
    fn new() -> Self {
        Self {
            policy: Dflash2Policy::new(false),
            tau: 0.0,
            seed: 0,
            ctr: 0,
        }
    }
}

struct Q4DFlashHost {
    engine: DFlashEngine,
    slots: Vec<SlotRuntime>,
    key_to_slot: HashMap<usize, usize>,
    pf_tap_rows: usize,
    use_policy: bool,
    burst_b16_mode: i32,
    burst_b16_thresh: usize,
    batch_min_p: f32,
    exact_ring: Option<(i64, Vec<u8>)>,
    last_stream: hipStream_t,
}

unsafe impl Send for Q4DFlashHost {}

impl Q4DFlashHost {
    fn slot_for_key(&mut self, key: usize) -> usize {
        if let Some(&s) = self.key_to_slot.get(&key) {
            return s;
        }
        let n = self.engine.slot_count().max(1);
        let solo_key = ptr::dangling_mut::<c_void>() as usize;
        let idx = if key == solo_key {
            0
        } else if key >= 2 && key - 1 < n {
            key - 1
        } else {
            self.key_to_slot.len() % n
        };
        self.key_to_slot.insert(key, idx);
        idx
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_one(
        &mut self,
        key: usize,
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
        let slot = self.slot_for_key(key);
        let cs = stream as hipStream_t;
        self.last_stream = cs;
        let use_b16 = self.burst_b16_mode > 0
            && max_want >= 8
            && out_drafts.len() >= 8
            && (self.burst_b16_mode >= 2
                || prev_accepted.is_some_and(|acc| acc >= self.burst_b16_thresh));
        let cap_b = if use_b16 { 15usize } else { 7usize };
        let req_max = (max_want.max(0) as usize).min(cap_b).min(out_drafts.len());
        if req_max == 0 {
            return Ok(0);
        }

        let (tau, seed, ctr, sampled) = {
            let sr = &mut self.slots[slot];
            sr.ctr = sr.ctr.wrapping_add(1);
            let sampled = !out_hq.is_null() && sr.tau > 0.0;
            if self.use_policy {
                if sr.policy.sampled != sampled {
                    sr.policy.reset_mode(sampled);
                } else if let Some(acc) = prev_accepted {
                    sr.policy.observe_round(acc, pos);
                }
            }
            (if sampled { sr.tau } else { 0.0 }, sr.seed, sr.ctr, sampled)
        };

        let out = self
            .engine
            .draft_solo(
                slot,
                anchor,
                pos.max(0) as usize,
                req_max,
                tau,
                seed,
                ctr,
                cs,
            )
            .map_err(|e| format!("{e}"))?;
        let cap = out.tokens.len().min(req_max);
        let n = if self.use_policy && prev_accepted.is_some() {
            self.slots[slot]
                .policy
                .choose_solo(&out.scores[..cap], cap, pos, use_b16)
        } else {
            let mut cnt = 0usize;
            for i in 0..cap {
                if i > 0 && min_p > 0.0 && out.scores[i] < min_p {
                    break;
                }
                cnt += 1;
            }
            cnt
        };

        for i in 0..n {
            out_drafts[i] = out.tokens[i];
            if let Some(ref mut pr) = out_probs {
                if i < pr.len() {
                    pr[i] = out.scores[i];
                }
            }
        }
        if let Some(ref mut pr) = out_probs {
            for item in pr.iter_mut().skip(n) {
                *item = 0.0;
            }
        }
        if sampled && n > 0 {
            let dst = unsafe { std::slice::from_raw_parts_mut(out_hq, n * DFLASH_SPEC_Q_STRIDE) };
            let _ = out.write_q_stride_rows(dst);
        }
        Ok(n as i32)
    }
}

static CLI_CFG: OnceLock<DrafterCliConfig> = OnceLock::new();
static GLOBAL_DF: OnceLock<Option<Mutex<Q4DFlashHost>>> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
static VER_TAP_CACHE: OnceLock<([i64; DFLASH_TAPS], [usize; DFLASH_TAPS], usize)> = OnceLock::new();
static SOLO_MTP_PTR: AtomicUsize = AtomicUsize::new(0);
static VER_R_BASE: AtomicUsize = AtomicUsize::new(0);
static LAST_TAP_IS_VERIFY: AtomicBool = AtomicBool::new(false);

/// Parse `--dflash` / `--dflash-gguf` / `--drafter` and `TALUS_Q4_DFLASH` once at CLI startup.
pub fn configure_from_cli(argv: &[String]) -> Result<(), String> {
    let env_df = std::env::var("TALUS_Q4_DFLASH").ok();
    let env_dr = std::env::var("TALUS_DRAFTER").ok();
    let env_depth = std::env::var("TALUS_DFLASH_HYBRID_MAX_DEPTH")
        .ok()
        .and_then(|s| s.trim().parse::<i64>().ok());
    let env_batch_c = std::env::var("TALUS_DFLASH_BATCH_MAX_C")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(2);
    let cfg = parse_drafter_cli(
        argv,
        env_df.as_deref(),
        env_dr.as_deref(),
        env_depth,
        env_batch_c,
    )?;
    let _ = CLI_CFG.set(cfg);
    Ok(())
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

fn mode() -> DrafterMode {
    CLI_CFG
        .get()
        .map(|c| c.mode)
        .unwrap_or(DrafterMode::DFlashOnly)
}

#[inline]
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

pub fn note_solo_mtp(mtp_ptr: *mut c_void) {
    if !mtp_ptr.is_null() {
        SOLO_MTP_PTR.store(mtp_ptr as usize, Ordering::Relaxed);
    }
}

pub fn note_ver_run(r_base: *const f32) {
    if !r_base.is_null() {
        VER_R_BASE.store(r_base as usize, Ordering::Relaxed);
    }
}

fn is_solo_mtp(mtp_ptr: *mut c_void) -> bool {
    let solo = SOLO_MTP_PTR.load(Ordering::Relaxed);
    solo == 0 || mtp_ptr as usize == solo
}

fn solo_handles_prompt(n_prompt: i64) -> bool {
    if mode() != DrafterMode::Hybrid {
        return true;
    }
    let max_depth = CLI_CFG.get().map(|c| c.hybrid_max_depth).unwrap_or(262_144);
    n_prompt < max_depth
}

pub fn use_for_batch_n(n_active: usize) -> bool {
    if !is_active() {
        return false;
    }
    if std::env::var("TALUS_DFLASH_BATCH").as_deref() == Ok("0") {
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
            n_active <= max_c
        }
    }
}

pub fn solo_max_drafts() -> i32 {
    let burst = std::env::var("TALUS_DFLASH_BURST_B16")
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(1);
    if burst > 0 {
        15
    } else {
        7
    }
}

pub fn dflash_footprint_bytes() -> (u64, u64) {
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return (0, 0);
    };
    let Ok(host) = mu.lock() else {
        return (0, 0);
    };
    let (w, kv) = host.engine.footprint_bytes();
    (w + kv, 0)
}

/// Initialize the shared [`DFlashEngine`] for `qwen4exp` from Rust-owned head/embed pointers.
pub unsafe fn maybe_init_standalone(model: Option<DfStandaloneModel>) {
    let Some(path) = dflash_configured_path() else {
        return;
    };
    let Some(m) = model else {
        eprintln!("talus-qwen4exp: DFlash2 disabled (missing standalone head/embed pointers)");
        return;
    };
    let _ = GLOBAL_DF.get_or_init(|| {
        let nv = m.n_vocab as i32;
        let shortlist = if nv == K_QWEN4_VOCAB {
            DFlashShortlist::from_env(K_QWEN4_PREFIX_ROWS, K_QWEN4_TAIL_ROWS, nv)
        } else {
            DFlashShortlist::default()
        };
        let target = DFlashTargetHead {
            embed_ptr: m.emb_table,
            embed_qtype: m.emb_ty,
            embed_row_bytes: m.emb_row_bytes,
            lm_head_ptr: m.head_w,
            lm_head_qtype: m.head_ty,
            n_vocab: nv,
            shortlist,
            shortlist_map: None,
        };
        let max_slots = m.max_slots.max(2);
        match DFlashEngine::load(Path::new(&path), target, max_slots, m.stream) {
            Ok(engine) => {
                let (layers, ptrs) = engine.ver_tap_ptrs();
                let mut raw_ptrs = [0usize; DFLASH_TAPS];
                for i in 0..DFLASH_TAPS {
                    raw_ptrs[i] = ptrs[i] as usize;
                }
                let _ = VER_TAP_CACHE.set((layers, raw_ptrs, engine.meta().d_model as usize));
                let use_policy = std::env::var("TALUS_DFLASH_POLICY").as_deref() != Ok("0");
                let burst_b16_mode = std::env::var("TALUS_DFLASH_BURST_B16")
                    .ok()
                    .and_then(|s| s.trim().parse::<i32>().ok())
                    .unwrap_or(1);
                let burst_b16_thresh = std::env::var("TALUS_DFLASH_BURST_B16_THRESH")
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .unwrap_or(4);
                let batch_min_p = std::env::var("TALUS_DFLASH_BATCH_MIN_P")
                    .ok()
                    .and_then(|s| s.trim().parse::<f32>().ok())
                    .unwrap_or(0.0);
                let slots = (0..engine.slot_count())
                    .map(|_| SlotRuntime::new())
                    .collect();
                ACTIVE.store(true, Ordering::Release);
                eprintln!(
                    "talus-qwen4exp: DFlash2 unified runtime active (mode={}, slots={}, policy={}, burst_b16={})",
                    mode().describe(),
                    engine.slot_count(),
                    use_policy,
                    burst_b16_mode,
                );
                Some(Mutex::new(Q4DFlashHost {
                    engine,
                    slots,
                    key_to_slot: HashMap::new(),
                    pf_tap_rows: 0,
                    use_policy,
                    burst_b16_mode,
                    burst_b16_thresh,
                    batch_min_p,
                    exact_ring: None,
                    last_stream: m.stream,
                }))
            }
            Err(e) => {
                eprintln!("talus-qwen4exp: DFlash2 load failed ({path}): {e}");
                None
            }
        }
    });
}

pub fn tap_needed_for_chunk(layer: i64, rem_after: i64) -> bool {
    if !is_active() {
        return false;
    }
    let Some((layers, _, _)) = VER_TAP_CACHE.get() else {
        return false;
    };
    if !layers.contains(&layer) {
        return false;
    }
    if let Some(Some(mu)) = GLOBAL_DF.get() {
        if let Ok(host) = mu.lock() {
            return host.engine.tap_needed_for_chunk(rem_after.max(0) as usize);
        }
    }
    true
}

/// Copy tail rows of a prefill layer's `hc_mixed` feature into `DFlashEngine::pf_tap_buf`.
pub unsafe fn tap_prefill(layer: i64, mixed: *const f32, t_n: i64, stream: *mut c_void) {
    if !is_active() || mixed.is_null() || t_n <= 0 {
        return;
    }
    let Some((layers, _, e)) = VER_TAP_CACHE.get() else {
        return;
    };
    let Some(tap_idx) = layers.iter().position(|&l| l == layer) else {
        return;
    };
    LAST_TAP_IS_VERIFY.store(false, Ordering::Relaxed);
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return;
    };
    if let Ok(mut host) = mu.lock() {
        let keep = (t_n as usize).min(host.engine.window());
        if host.engine.ensure_pf_tap_cap(keep).is_err() {
            return;
        }
        let skip = (t_n as usize) - keep;
        let dst = host.engine.pf_tap_buf(tap_idx);
        let _ = hipMemcpyAsync(
            dst.cast::<c_void>(),
            mixed.add(skip * *e).cast::<c_void>(),
            keep * *e * 4,
            hipMemcpyDeviceToDevice,
            stream as hipStream_t,
        );
        if tap_idx == 0 {
            host.pf_tap_rows = keep;
        }
    }
}

/// Copy a verify window's `hc_mixed` feature (`[n, d_model]` FP32 at offset `tb`) into `ver_tap`.
/// Lock-free and HIP-graph-safe (fixed device pointers).
pub unsafe fn tap_verify(layer: i64, mixed_tb: *const f32, tb: i32, n: i32, stream: *mut c_void) {
    if !is_active() || mixed_tb.is_null() || n <= 0 || tb < 0 || (tb + n) as usize > K_VER_TAP_CAP {
        return;
    }
    let Some((layers, ptrs, e)) = VER_TAP_CACHE.get() else {
        return;
    };
    let Some(tap_idx) = layers.iter().position(|&l| l == layer) else {
        return;
    };
    LAST_TAP_IS_VERIFY.store(true, Ordering::Relaxed);
    let dst = (ptrs[tap_idx] as *mut f32).add((tb as usize) * *e);
    let _ = hipMemcpyAsync(
        dst.cast::<c_void>(),
        mixed_tb.cast::<c_void>(),
        (n as usize) * *e * 4,
        hipMemcpyDeviceToDevice,
        stream as hipStream_t,
    );
}

pub unsafe fn set_sampling(mtp_ptr: *mut c_void, tau: f32, seed: u32) {
    if !is_active() || mtp_ptr.is_null() {
        return;
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return;
    };
    if let Ok(mut host) = mu.lock() {
        let slot = host.slot_for_key(mtp_ptr as usize);
        let sr = &mut host.slots[slot];
        sr.tau = tau;
        sr.seed = seed;
        sr.policy.reset_mode(tau > 0.0);
    }
}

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
    let mut host = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let win = host.engine.window() as i64;
    let first_needed = if prompt_len > 0 {
        prompt_len - win - 64
    } else {
        0
    };
    if cell0 + n <= first_needed {
        return Ok(true);
    }
    let keep = (n.max(0) as usize)
        .min(host.pf_tap_rows)
        .min(host.engine.window());
    let skip = (n.max(0) as usize).saturating_sub(keep);
    if keep > 0 {
        let slot = host.slot_for_key(mtp_ptr as usize);
        host.last_stream = stream as hipStream_t;
        host.engine
            .inject_prefill(
                slot,
                (cell0 + skip as i64).max(0) as usize,
                keep,
                stream as hipStream_t,
            )
            .map_err(|e| format!("{e}"))?;
    }
    Ok(true)
}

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
    let mut host = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let cnt = (n.max(0) as usize).min(K_VER_TAP_CAP);
    if cnt > 0 {
        let slot = host.slot_for_key(mtp_ptr as usize);
        host.last_stream = stream as hipStream_t;
        host.engine
            .inject_verify(slot, cell0.max(0) as usize, cnt, stream as hipStream_t)
            .map_err(|e| format!("{e}"))?;
    }
    Ok(true)
}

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
    if mode() == DrafterMode::Hybrid {
        let max_depth = CLI_CFG.get().map(|c| c.hybrid_max_depth).unwrap_or(262_144);
        let sampled_df = std::env::var("TALUS_HYBRID_SAMPLED_DFLASH")
            .map(|s| s.trim() != "0")
            .unwrap_or(true);
        if !is_solo_mtp(mtp_ptr) || (!sampled_df && !out_hq.is_null()) || pos0 >= max_depth {
            return Ok(None);
        }
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return Ok(None);
    };
    let mut host = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let keep = (a + 1).max(1) as usize;
    let slot = host.slot_for_key(mtp_ptr as usize);
    host.engine
        .inject_verify(slot, pos0.max(0) as usize, keep, stream as hipStream_t)
        .map_err(|e| format!("{e}"))?;
    let anchor = toks[a as usize];
    let n = host.draft_one(
        mtp_ptr as usize,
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
    Ok(Some(n))
}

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
        return Ok(None);
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return Ok(None);
    };
    let mut host = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let n = host.draft_one(
        mtp_ptr as usize,
        anchor,
        n_prompt,
        None,
        max_want,
        min_p,
        out_drafts,
        out_probs,
        out_hq,
        stream,
    )?;
    Ok(Some(n))
}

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
    let Ok(mut host) = mu.lock() else {
        return;
    };
    let slot = host.slot_for_key(mtp_key);
    let stream = host.last_stream;
    if let Some(blob) = host.engine.save_slot_ring(slot, n_prompt as usize, stream) {
        host.exact_ring = Some((n_prompt, blob));
    }
}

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
        return Ok(None);
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return Ok(None);
    };
    let mut host = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let blob = match host.exact_ring.as_ref() {
        Some((p, b)) if *p == n_prompt => b.clone(),
        _ => return Ok(None),
    };
    let slot = host.slot_for_key(mtp_ptr as usize);
    let ok = host
        .engine
        .restore_slot_ring(slot, &blob, n_prompt as usize, stream as hipStream_t)
        .map_err(|e| format!("{e}"))?;
    if !ok {
        return Ok(None);
    }
    let n = host.draft_one(
        mtp_ptr as usize,
        anchor,
        n_prompt,
        None,
        max_want,
        min_p,
        out_drafts,
        out_probs,
        out_hq,
        stream,
    )?;
    Ok(Some(n))
}

/// Batched multi-slot verify injection + drafting via [`DFlashEngine::inject_verify_batch`] and
/// [`DFlashEngine::draft_batch`].
pub unsafe fn draft_slots_batch(
    reqs: &[TkP4SlotDraftReq],
    hcn: i64,
    stream: *mut c_void,
) -> Result<bool, String> {
    if !use_for_batch_n(reqs.len()) || reqs.is_empty() {
        return Ok(false);
    }
    let Some(Some(mu)) = GLOBAL_DF.get() else {
        return Ok(false);
    };
    let mut host = mu
        .lock()
        .map_err(|_| "dflash: mutex poisoned".to_string())?;
    let cs = stream as hipStream_t;
    host.last_stream = cs;
    let r_base = VER_R_BASE.load(Ordering::Relaxed);
    let row_bytes = (hcn as usize) * 4;

    let mut inj_items: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(reqs.len());
    let mut slot_ids: Vec<usize> = Vec::with_capacity(reqs.len());
    for req in reqs {
        if req.slot_mtp.is_null() || req.keep < 1 {
            return Err("dflash batch: invalid slot request".into());
        }
        let slot = host.slot_for_key(req.slot_mtp as usize);
        slot_ids.push(slot);
        if req.r_rows.is_null() {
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
        inj_items.push((slot, row0, req.keep as usize, req.p.max(0) as usize));
    }
    if !inj_items.is_empty() {
        host.engine
            .inject_verify_batch(&inj_items, cs)
            .map_err(|e| format!("{e}"))?;
    }

    if reqs.len() == 1 {
        let req = &reqs[0];
        let max_want = req.max_drafts.max(0);
        if max_want == 0 {
            if !req.n_drafts.is_null() {
                *req.n_drafts = 0;
            }
            return Ok(true);
        }
        let anchor = *req.tokens.add((req.keep - 1) as usize);
        let eff_min_p = if req.min_p > 0.0 {
            req.min_p
        } else {
            host.batch_min_p
        };
        let dst = std::slice::from_raw_parts_mut(req.drafts, max_want as usize);
        let accept_idx = if req.r_rows.is_null() {
            None
        } else {
            Some((req.keep - 1).max(0) as usize)
        };
        let n = host.draft_one(
            req.slot_mtp as usize,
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
        return Ok(true);
    }

    let mut batch_reqs = Vec::with_capacity(reqs.len());
    for (k, req) in reqs.iter().enumerate() {
        let slot = slot_ids[k];
        if host.use_policy && !req.r_rows.is_null() {
            let acc = (req.keep - 1).max(0) as usize;
            host.slots[slot]
                .policy
                .observe_round(acc, req.p + req.keep as i64);
        }
        let anchor = *req.tokens.add((req.keep - 1) as usize);
        batch_reqs.push(DFlashBatchReq {
            slot,
            anchor,
            pos: (req.p + req.keep as i64).max(0) as usize,
            max_drafts: req.max_drafts.max(0) as usize,
        });
    }
    let outs = host
        .engine
        .draft_batch(&batch_reqs, cs)
        .map_err(|e| format!("{e}"))?;

    let ns = reqs.len();
    let mut chosen = vec![0usize; ns];
    if host.use_policy && ns <= 8 {
        let mut score_mat = [[0.0f32; 8]; 8];
        let mut caps = [0usize; 8];
        let mut max_depth = 0i64;
        for (i, (req, out)) in reqs.iter().zip(outs.iter()).enumerate() {
            let cap = (req.max_drafts.max(0) as usize)
                .min(out.tokens.len())
                .min(7);
            caps[i] = cap;
            for j in 0..cap {
                score_mat[i][j] = out.scores[j];
            }
            max_depth = max_depth.max(req.p + req.keep as i64);
        }
        let policies: Vec<&Dflash2Policy> =
            slot_ids.iter().map(|&s| &host.slots[s].policy).collect();
        Dflash2Policy::choose_batch_multi(
            &policies,
            &score_mat[..ns],
            &caps[..ns],
            ns,
            max_depth,
            &mut chosen,
        );
    } else {
        for (i, (req, out)) in reqs.iter().zip(outs.iter()).enumerate() {
            let eff_min_p = if req.min_p > 0.0 {
                req.min_p
            } else {
                host.batch_min_p
            };
            let cap = (req.max_drafts.max(0) as usize).min(out.tokens.len());
            let mut cnt = 0usize;
            for j in 0..cap {
                if j > 0 && eff_min_p > 0.0 && out.scores[j] < eff_min_p {
                    break;
                }
                cnt += 1;
            }
            chosen[i] = cnt;
        }
    }

    for (i, (req, out)) in reqs.iter().zip(outs.iter()).enumerate() {
        let n = chosen[i].min(out.tokens.len());
        if host.use_policy {
            host.slots[slot_ids[i]]
                .policy
                .record_batch_draft(&out.scores, n);
        }
        for j in 0..n {
            *req.drafts.add(j) = out.tokens[j];
        }
        if !req.n_drafts.is_null() {
            *req.n_drafts = n as i32;
        }
    }
    let _ = DFLASH_LAYERS;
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

        assert!(
            parse_drafter_cli(&["talus-cli", "--drafter", "dflash"], None, None, None, 2).is_err()
        );
        assert!(
            parse_drafter_cli(&["talus-cli", "--drafter", "bogus"], None, None, None, 2).is_err()
        );
    }
}
