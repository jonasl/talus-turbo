//! The `--serve` conversation state in Rust: the hooks the C++ serve lambdas call (`tk_qwen4exp_p5_hooks_t`) and
//! the logic they replace (`generate.cpp`: the conversation part of a request's begin, `checkpoint_at`,
//! `pin_checkpoint`, `park_current`, the live update at a request's end, `SAVE` / `RESTORE`).
//!
//! Messages and protocol lines are the C++ engine's, byte for byte.

use std::ffi::{CStr, CString};
use std::io::Write;
use std::os::raw::{c_char, c_int};
use std::time::Instant;

use super::file::{
    self, SessionConfig, SessionError, SessionFileIdentity, SessionModelFile, SessionRope,
    SessionSaveLive, SessionStatus, SessionWriteOptions,
};
use super::memory::{ram_note, sample_host_memory};
use super::{
    checkpoint_restore, checkpoint_save, eviction_victim, memory_admit, parked_draft,
    session_read_limits, session_save_reclaim, session_sizes, snapshot_bytes,
    snapshot_capture_bytes, snapshot_restore, snapshot_save, snapshot_sources, snapshot_validate,
    CacheMatch, Checkpoint, ConvView, ConversationCache, FnP5Copy, FnP5KvResidency,
    FnP5KvResidencySlot, FnP5Layout, FnP5LayoutSlot, FnP5SetPlePrev, FnP5SetPlePrevSlot, FnP5Sync,
    ImageKey, KvReuse, P5Device, P5Layout, RestoreOutcome, SavedConversation,
};
use crate::qwen4exp::ffi::TkQwen4ExpServeCtx;

// ---------------------------------------------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------------------------------------------

/// `tk_qwen4exp_p5_options_t`: the engine settings the conversation code reads.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct P5Options {
    pub prompt_cache: i32,
    pub prompt_cache_tail: i32,
    pub prompt_cache_every: i64,
    pub conversation_cache_mib: i64,
    pub conversation_cache_slots: i64,
    pub conversation_cache_min_tokens: i64,
    pub conversation_cache_min_free_mib: i64,
    pub session_min_free_mib: i64,
    pub session_save_reclaim: i32,
    pub trace: i32,
    pub max_context: i64,
    pub use_mtp: i32,
    pub reserved: i32,
    /// `--batch`: the decode slots (lanes 1..=batch; lane 0 is the main session).
    pub batch: i32,
}

/// `tk_qwen4exp_p5_hooks_t`: where the C++ serve lambdas hand the conversation state to Rust.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct P5Hooks {
    pub user: *mut std::ffi::c_void,
    pub begin: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        ids: *const i64,
        n: usize,
        req_cache: c_int,
        req_ckpt: c_int,
        req_pin: i64,
        want_cvec: c_int,
        out_resume: *mut i64,
        out_read_from: *mut i64,
        out_reread_to: *mut i64,
        out_resumed_checkpoint: *mut i64,
    ) -> c_int,
    pub pin: unsafe extern "C" fn(user: *mut std::ffi::c_void, len: i64) -> c_int,
    pub checkpoint: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        ids: *const i64,
        n_ids: usize,
        len: i64,
        as_tail: c_int,
        why: *mut c_char,
        why_cap: usize,
    ) -> c_int,
    pub finish: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        consumed: *const i32,
        n_consumed: usize,
        cur: *const i64,
        n_cur: usize,
        cancelled: c_int,
        nf_hit: c_int,
        req_ckpt: c_int,
        pp_exact: c_int,
        pp_reached: i64,
    ),
    pub session: unsafe extern "C" fn(user: *mut std::ffi::c_void, line: *const c_char) -> c_int,
    pub check_count: unsafe extern "C" fn(user: *mut std::ffi::c_void) -> usize,
    pub evict_idle: unsafe extern "C" fn(user: *mut std::ffi::c_void),
    // ---- qwen4exp-p5 batch slots (CPP_REMOVAL_PLAN Cut 2A); field order mirrors the C header ----
    pub slot_checkpoint: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        lane: c_int,
        pf_ids: *const i64,
        n_pf: usize,
        imgs: *const P5ImgKey,
        n_imgs: usize,
        len: i64,
        as_tail: c_int,
        is_pin: c_int,
    ) -> c_int,
    pub slot_park: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        lane: c_int,
        ids: *const i32,
        n_ids: usize,
        imgs: *const P5ImgKey,
        n_imgs: usize,
        cvec: c_int,
        held: usize,
    ) -> c_int,
    pub slot_best: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        ids: *const i64,
        n: usize,
        imgs: *const P5ImgKey,
        n_imgs: usize,
        want_cvec: c_int,
        out_tokens: *mut i64,
        out_index: *mut usize,
        out_live: *mut c_int,
    ) -> c_int,
    pub slot_take:
        unsafe extern "C" fn(user: *mut std::ffi::c_void, index: usize) -> *mut std::ffi::c_void,
    pub slot_handle_tokens:
        unsafe extern "C" fn(user: *mut std::ffi::c_void, h: *mut std::ffi::c_void) -> i64,
    pub slot_handle_bytes:
        unsafe extern "C" fn(user: *mut std::ffi::c_void, h: *mut std::ffi::c_void) -> usize,
    pub slot_restore: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        h: *mut std::ffi::c_void,
        lane: c_int,
    ) -> c_int,
    pub slot_putback: unsafe extern "C" fn(user: *mut std::ffi::c_void, h: *mut std::ffi::c_void),
    pub slot_restore_ckpt: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        src_lane: c_int,
        len: i64,
        dst_lane: c_int,
    ) -> c_int,
    pub slot_lane_reset: unsafe extern "C" fn(user: *mut std::ffi::c_void, lane: c_int),
    pub slot_state_drop: unsafe extern "C" fn(user: *mut std::ffi::c_void) -> usize,
    pub slot_parked_bytes: unsafe extern "C" fn(user: *mut std::ffi::c_void) -> u64,
    pub slot_longest_tokens: unsafe extern "C" fn(user: *mut std::ffi::c_void) -> i64,
    // ---- Cut 2A commit 2: the begin_request cascade and the slot admission paths (field order mirrors C) ----
    #[allow(clippy::too_many_arguments)]
    pub begin_slot: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        ids: *const i64,
        n: usize,
        req_cache: c_int,
        req_ckpt: c_int,
        req_pin: i64,
        want_cvec: c_int,
        slot_tokens: i64,
        out_resume: *mut i64,
        out_from_live: *mut c_int,
        out_winner: *mut c_int,
        out_parked_tokens: *mut i64,
        out_parked_index: *mut usize,
        out_parked_live: *mut c_int,
        out_pin_sibling: *mut c_int,
        out_cache_enabled: *mut c_int,
    ) -> c_int,
    pub slot_begin_restore: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        h: *mut std::ffi::c_void,
        from_live: c_int,
    ) -> c_int,
    #[allow(clippy::too_many_arguments)]
    pub slot_begin_pre: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        ids: *const i64,
        n: usize,
        resume: i64,
        want_cvec: c_int,
    ),
    pub slot_begin_post: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        resume: i64,
        from_live: c_int,
        out_reread_to: *mut i64,
    ) -> c_int,
    pub slot_park_main: unsafe extern "C" fn(user: *mut std::ffi::c_void, held: usize) -> c_int,
    pub slot_main_drop: unsafe extern "C" fn(user: *mut std::ffi::c_void),
    pub slot_handle_meta: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        h: *mut std::ffi::c_void,
        buf: *mut i64,
        cap: usize,
    ) -> i64,
    #[allow(clippy::too_many_arguments)]
    pub slot_chain_select: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        lane: c_int,
        src_lane: c_int,
        mode: c_int,
        len: i64,
        ref_ids: *const i64,
        n_ref: usize,
        ref_imgs: *const P5ImgKey,
        n_ref_imgs: usize,
        stamp_len: i64,
    ) -> c_int,
    #[allow(clippy::too_many_arguments)]
    pub slot_chain_trim: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        lane: c_int,
        resume: i64,
        ids: *const i64,
        n_ids: usize,
        imgs: *const P5ImgKey,
        n_imgs: usize,
    ) -> c_int,
    #[allow(clippy::too_many_arguments)]
    pub slot_store_prebuilt: unsafe extern "C" fn(
        user: *mut std::ffi::c_void,
        lane: c_int,
        pf_ids: *const i64,
        n_pf: usize,
        imgs: *const P5ImgKey,
        n_imgs: usize,
        pos: i64,
        as_tail: c_int,
        gdn: *const u8,
        gdn_n: usize,
        ple: *const u8,
        ple_n: usize,
        tails: *const u8,
        tails_n: usize,
        dead: *const u8,
        dead_n: usize,
        bpos: *const u8,
        bpos_n: usize,
    ) -> c_int,
}

type Ctx = *mut TkQwen4ExpServeCtx;

/// `tk_qwen4exp_p5_img_key_t`: a picture key (`ConversationImageKey`) for the slot hooks.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct P5ImgKey {
    pub start: i64,
    pub hash: u64,
}

/// The `qwen4exp-p5` C primitives, resolved from the loaded kernels library.
#[derive(Clone, Copy)]
pub struct P5Api {
    pub layout: FnP5Layout,
    pub copy: FnP5Copy,
    pub sync: FnP5Sync,
    pub kv_residency: FnP5KvResidency,
    pub set_ple_prev: FnP5SetPlePrev,
    /// ---- qwen4exp-p5 batch slots (Cut 2A): the same three primitives for one slot's sessions ----
    pub layout_slot: FnP5LayoutSlot,
    pub kv_residency_slot: FnP5KvResidencySlot,
    pub set_ple_prev_slot: FnP5SetPlePrevSlot,
    pub options: unsafe extern "C" fn(ctx: Ctx, out: *mut P5Options) -> c_int,
    pub register: unsafe extern "C" fn(ctx: Ctx, hooks: *const P5Hooks) -> c_int,
    pub kvg_ensure: unsafe extern "C" fn(ctx: Ctx, cells: i64) -> c_int,
    pub kvg_trim: unsafe extern "C" fn(ctx: Ctx, cells: i64, hold: i64) -> c_int,
    pub session_zero: unsafe extern "C" fn(ctx: Ctx),
    pub mtp_kv_restore: unsafe extern "C" fn(ctx: Ctx, resume: i64),
    pub take_nan_flush: unsafe extern "C" fn(ctx: Ctx) -> c_int,
    pub wait_commit: unsafe extern "C" fn(ctx: Ctx, err: *mut c_char, cap: usize) -> c_int,
    pub session_inputs: unsafe extern "C" fn(ctx: Ctx, buf: *mut c_char, cap: usize) -> usize,
    pub set_busy_full: unsafe extern "C" fn(busy: c_int),
    pub progress_at: unsafe extern "C" fn(text: *const c_char, detail: i64),
    pub progress_allow: unsafe extern "C" fn(seconds: i64),
    pub progress_beat: unsafe extern "C" fn(),
}

extern "C" {
    fn dlsym(handle: *mut std::ffi::c_void, symbol: *const c_char) -> *mut std::ffi::c_void;
}

unsafe fn sym<T>(name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = dlsym(std::ptr::null_mut(), c.as_ptr());
    if p.is_null() {
        return Err(format!("missing symbol {name}"));
    }
    Ok(std::mem::transmute_copy(&p))
}

impl P5Api {
    pub fn resolve() -> Result<Self, String> {
        let api = unsafe {
            Ok::<Self, String>(Self {
                layout: sym("tk_qwen4exp_p5_layout")?,
                // Cut 2A step 4: the pinned copy helper is Rust now (`talus-hip::p5`), not a kernels-lib symbol.
                copy: talus_hip::p5::p5_copy,
                sync: talus_hip::p5::p5_sync,
                kv_residency: sym("tk_qwen4exp_p5_kv_residency")?,
                set_ple_prev: sym("tk_qwen4exp_p5_set_ple_prev")?,
                layout_slot: sym("tk_qwen4exp_p5_layout_slot")?,
                kv_residency_slot: sym("tk_qwen4exp_p5_kv_residency_slot")?,
                set_ple_prev_slot: sym("tk_qwen4exp_p5_set_ple_prev_slot")?,
                options: sym("tk_qwen4exp_p5_options")?,
                register: sym("tk_qwen4exp_p5_register_hooks")?,
                kvg_ensure: sym("tk_qwen4exp_p5_kvg_ensure")?,
                kvg_trim: sym("tk_qwen4exp_p5_kvg_trim")?,
                session_zero: sym("tk_qwen4exp_p5_session_zero")?,
                mtp_kv_restore: sym("tk_qwen4exp_p5_mtp_kv_restore")?,
                take_nan_flush: sym("tk_qwen4exp_p5_take_nan_flush")?,
                wait_commit: sym("tk_qwen4exp_p5_wait_commit")?,
                session_inputs: sym("tk_qwen4exp_p5_session_inputs")?,
                set_busy_full: sym("tk_qwen4exp_batch_set_busy_full")?,
                progress_at: sym("tk_core_progress_at")?,
                progress_allow: sym("tk_core_progress_allow")?,
                progress_beat: sym("tk_core_progress_beat")?,
            })
        }?;
        // Cut 2A step 4: the pinned copy helper beats the watchdog from Rust now.
        talus_hip::p5::install_progress_beat(Some(api.progress_beat));
        Ok(api)
    }
}

/// The watchdog keeps the stage text's pointer: each distinct text is interned for the process lifetime.
fn intern(text: &str) -> *const c_char {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static TEXTS: Mutex<Option<HashMap<String, &'static CStr>>> = Mutex::new(None);
    let mut g = TEXTS.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(HashMap::new);
    if let Some(c) = m.get(text) {
        return c.as_ptr();
    }
    let c: &'static CStr = Box::leak(CString::new(text).unwrap_or_default().into_boxed_c_str());
    m.insert(text.to_string(), c);
    c.as_ptr()
}

fn progress_at(api: &P5Api, text: &str, detail: i64) {
    unsafe { (api.progress_at)(intern(text), detail) }
}

fn out_line(s: &str) {
    let mut o = std::io::stdout().lock();
    let _ = writeln!(o, "{s}");
    let _ = o.flush();
}

// ---------------------------------------------------------------------------------------------------------------
// state
// ---------------------------------------------------------------------------------------------------------------

/// One session's checkpoint chain (the Rust home of a batch slot's `BSlot::checks`; CPP_REMOVAL_PLAN Cut 2A).
#[derive(Default)]
pub struct LaneChain {
    /// Every checkpoint is a prefix of the lane's live log (a chain), as for the main session's `checks`.
    pub checkpoints: Vec<Checkpoint>,
    /// The lane's token log and picture keys (the C++ side keeps its own scheduling copy; this mirrors it
    /// so parking / `best()` see one state).
    pub ids: Vec<i32>,
    pub imgs: Vec<ImageKey>,
    pub cvec: bool,
    /// Per-lane LRU stamps (`used`); eviction compares stamps within one chain only.
    pub clock: u64,
    /// `--prompt-cache-tail`: the length of the lane's one tail checkpoint alive (-1 = none).
    pub tail_ckpt_len: i64,
}

impl LaneChain {
    fn new() -> Self {
        Self {
            tail_ckpt_len: -1,
            ..Default::default()
        }
    }
}

/// The serve-side conversation state (`live`, `checks`, `conversations`, ...), Rust-owned.
pub struct ConvServe {
    pub ctx: Ctx,
    pub api: P5Api,
    pub dev: P5Device,
    pub opts: P5Options,
    /// What the session holds right now: the tokens it has consumed.
    pub live: Vec<i32>,
    pub live_imgs: Vec<ImageKey>,
    /// S12-v: this request's picture keys (generate.cpp `req_imgs`), set by the GENI path before `begin`, cleared
    /// for a text request
    pub req_imgs: Vec<ImageKey>,
    pub live_ok: bool,
    /// The saved points; every one is a prefix of `live` (a chain).
    pub checks: Vec<Checkpoint>,
    pub check_clock: u64,
    /// `--prompt-cache-tail`: the length of the one tail checkpoint alive (-1 = none).
    pub tail_ckpt_len: i64,
    pub cvec_cached: bool,
    pub conversations: ConversationCache,
    /// ---- qwen4exp-p5 batch slots (Cut 2A): per-lane checkpoint chains (lane 1..=opts.batch; the main
    /// session's chain is `checks`). Metadata mirrors what the C++ selection cascade reads; blobs are Rust-only.
    pub lanes: Vec<LaneChain>,
    /// The post-emit worker (#879) asked for a lane reset; applied at the next serve-thread admission.
    pending_reset: std::sync::atomic::AtomicBool,
    /// The parked bytes last reported on stdout (`report_parked`), usize::MAX before the first.
    parked_reported: std::sync::atomic::AtomicUsize,
    model_fp: Option<u64>,
    config_fp: Option<u64>,
}

impl std::fmt::Debug for ConvServe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConvServe")
            .field("live", &self.live.len())
            .field("live_ok", &self.live_ok)
            .field(
                "checks",
                &self.checks.iter().map(|c| c.ids.len()).collect::<Vec<_>>(),
            )
            .field("parked", &self.conversations.size())
            .finish()
    }
}

impl ConvServe {
    /// The parked cache's live figure for the server's footprint: `MEM conv_cache=N` on stdout
    /// when it changed since the last command - POOL-style, routes no queue. The server merges
    /// partial MEM lines into the setup report instead of replacing it.
    pub fn report_parked(&self) {
        use std::sync::atomic::Ordering;
        let b = self.conversations.bytes();
        if self.parked_reported.swap(b, Ordering::Relaxed) != b {
            println!("MEM conv_cache={b}");
            let _ = std::io::stdout().flush();
        }
    }

    pub unsafe fn resolve(ctx: Ctx) -> Result<Box<Self>, String> {
        let api = P5Api::resolve()?;
        Self::with_api(ctx, api)
    }

    pub unsafe fn with_api(ctx: Ctx, api: P5Api) -> Result<Box<Self>, String> {
        let mut opts = P5Options::default();
        if (api.options)(ctx, &mut opts) < 0 {
            return Err("tk_qwen4exp_p5_options failed".to_string());
        }
        let dev = P5Device {
            ctx,
            layout: api.layout,
            copy: api.copy,
            sync: api.sync,
            kv_residency: api.kv_residency,
            set_ple_prev: api.set_ple_prev,
            lane: -1,
            layout_slot: api.layout_slot,
            kv_residency_slot: api.kv_residency_slot,
            set_ple_prev_slot: api.set_ple_prev_slot,
        };
        let budget = if opts.prompt_cache > 0 {
            (opts.conversation_cache_mib.max(0) as usize) * 1024 * 1024
        } else {
            0
        };
        Ok(Box::new(Self {
            ctx,
            api,
            dev,
            opts,
            live: Vec::new(),
            live_imgs: Vec::new(),
            req_imgs: Vec::new(),
            live_ok: false,
            checks: Vec::new(),
            check_clock: 0,
            tail_ckpt_len: -1,
            cvec_cached: true,
            conversations: ConversationCache::new(
                budget,
                opts.conversation_cache_slots.max(0) as usize,
                opts.conversation_cache_min_tokens,
            ),
            lanes: (0..=opts.batch.max(0)).map(|_| LaneChain::new()).collect(),
            pending_reset: std::sync::atomic::AtomicBool::new(false),
            parked_reported: std::sync::atomic::AtomicUsize::new(usize::MAX),
            model_fp: None,
            config_fp: None,
        }))
    }

    fn layout(&self) -> Result<P5Layout, String> {
        self.dev.query_layout()
    }

    // ---- qwen4exp-p5 batch slots (CPP_REMOVAL_PLAN Cut 2A) ------------------------------------------------------
    // The parked conversation cache and the per-slot checkpoint chains are Rust-owned; the C++ side keeps only
    // BSlot scheduling fields, its token log, and metadata mirrors. All methods run on the serve thread.

    fn lane_dev(&self, lane: i32) -> P5Device {
        self.dev.for_lane(lane)
    }

    /// One session's layout: lane 0 (or a negative lane) is the main session, 1..=batch a decode slot.
    fn lane_layout(&self, lane: i32) -> Result<P5Layout, String> {
        if lane <= 0 {
            self.layout()
        } else {
            self.lane_dev(lane).query_layout_lane(lane)
        }
    }

    /// `slot_checkpoint` (checkpoint_slot_at): capture the slot's running state after pf_ids[0, len) into its
    /// chain. The caller holds the engine's batch lock across this call (it serializes the sync + copy against
    /// the overlap worker's graph capture), as checkpoint_save does for the main session. is_pin: the
    /// checkpoint at len becomes the lane's pinned shared prefix (and only it).
    pub unsafe fn slot_checkpoint(
        &mut self,
        lane: i32,
        pf_ids: *const i64,
        n_pf: usize,
        imgs: *const P5ImgKey,
        n_imgs: usize,
        len: i64,
        as_tail: bool,
        is_pin: bool,
    ) -> Result<(), String> {
        if self.opts.prompt_cache <= 0 || len < 1 {
            return Ok(());
        }
        if lane < 1 || lane as usize >= self.lanes.len() {
            return Err(format!("slot_checkpoint: bad lane {lane}"));
        }
        let l = len as usize;
        let ids: Vec<i32> = slice(pf_ids, n_pf)
            .iter()
            .take(l)
            .map(|&t| t as i32)
            .collect();
        let images = img_keys(imgs, n_imgs);
        {
            let chain = &mut self.lanes[lane as usize];
            if let Some(i) = chain.checkpoints.iter().position(|c| c.ids.len() == l) {
                chain.clock += 1;
                chain.checkpoints[i].used = chain.clock;
                if !as_tail && len == chain.tail_ckpt_len {
                    chain.tail_ckpt_len = -1;
                }
                if is_pin {
                    for k in chain.checkpoints.iter_mut() {
                        k.pinned = k.ids.len() == l;
                    }
                }
                return Ok(());
            }
        }
        let dev = self.lane_dev(lane);
        if let Err(e) = dev.sync() {
            return Err(format!("the GPU stopped responding before it ({e})"));
        }
        let lay = self.lane_layout(lane)?;
        let mut c = Checkpoint {
            ids,
            imgs: images,
            ..Default::default()
        };
        if let Err(e) = checkpoint_save(&mut c, &dev, &lay) {
            return Err(format!("checkpoint save: {e}"));
        }
        let chain = &mut self.lanes[lane as usize];
        chain.clock += 1;
        c.used = chain.clock;
        if as_tail {
            let old = chain.tail_ckpt_len;
            chain
                .checkpoints
                .retain(|k| !(old >= 0 && k.ids.len() as i64 == old));
            chain.tail_ckpt_len = len;
        } else if len == chain.tail_ckpt_len {
            chain.tail_ckpt_len = -1;
        }
        chain.checkpoints.push(c);
        while chain.checkpoints.len() as i64 > self.opts.prompt_cache as i64 {
            let stamps: Vec<u64> = chain.checkpoints.iter().map(|k| k.used).collect();
            let tail: Vec<bool> = chain
                .checkpoints
                .iter()
                .map(|k| chain.tail_ckpt_len >= 0 && k.ids.len() as i64 == chain.tail_ckpt_len)
                .collect();
            let victim = eviction_victim(&stamps, self.opts.prompt_cache as i64, Some(&tail), None);
            super::recycle_gdn(chain.checkpoints.remove(victim).gdn);
        }
        if is_pin {
            let chain = &mut self.lanes[lane as usize];
            for k in chain.checkpoints.iter_mut() {
                k.pinned = k.ids.len() == l;
            }
        }
        Ok(())
    }

    /// `slot_park` (park_slot_cached): the slot's conversation (its live log + chain) into the parked cache.
    /// 1 = parked, 0 = skipped (a logged, non-fatal refusal), mirroring the main session's parking policy minus
    /// the K/V-reuse and physical-RAM admission gates, which only the single-session path runs.
    pub unsafe fn slot_park(
        &mut self,
        lane: i32,
        ids: *const i32,
        n_ids: usize,
        imgs: *const P5ImgKey,
        n_imgs: usize,
        cvec: bool,
        held: usize,
    ) -> Result<bool, String> {
        if lane < 1 || lane as usize >= self.lanes.len() {
            return Err(format!("slot_park: bad lane {lane}"));
        }
        if !self.conversations.enabled() || n_ids == 0 || !self.conversations.wants(n_ids as i64) {
            return Ok(false);
        }
        let ids = slice(ids, n_ids).to_vec();
        let images = img_keys(imgs, n_imgs);
        let lay = self.lane_layout(lane)?;
        let draft = parked_draft(&lay);
        let chain = &self.lanes[lane as usize];
        let view = ConvView {
            ids: &ids,
            images: &images,
            checkpoints: &chain.checkpoints,
            cvec,
        };
        let estimate = match snapshot_bytes(&view, &lay, draft) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("talus serve: conversation cache: skip parking slot {lane} ({e})");
                return Ok(false);
            }
        };
        if !self.conversations.make_room(estimate, held) {
            eprintln!(
                "talus serve: conversation cache: skip parking slot {lane} (snapshot {} MiB exceeds available budget)",
                estimate >> 20
            );
            return Ok(false);
        }
        let mut reused = 0usize;
        let image = snapshot_save(
            &view,
            &lay,
            &self.lane_dev(lane),
            draft,
            KvReuse::default(),
            &mut reused,
        )?;
        let stored = self.conversations.put(image, held);
        self.report_parked();
        Ok(stored)
    }

    /// `slot_best`: the parked cache's best prefix match for a prompt (tokens 0 = nothing matched).
    pub unsafe fn slot_best(
        &self,
        ids: *const i64,
        n: usize,
        imgs: *const P5ImgKey,
        n_imgs: usize,
        want_cvec: bool,
    ) -> CacheMatch {
        let images = img_keys(imgs, n_imgs);
        self.conversations.best(slice(ids, n), &images, want_cvec)
    }

    /// `slot_take`: pull a parked conversation out of the cache (None = no such index). The handle is consumed
    /// by [`ConvServe::slot_restore`] / [`ConvServe::slot_putback`]; callers reserve the KV pool first so a
    /// refused restore never needs to put it back.
    pub fn slot_take(&mut self, index: usize) -> Option<*mut SavedConversation> {
        if index >= self.conversations.size() {
            return None;
        }
        Some(Box::into_raw(Box::new(self.conversations.take(index))))
    }

    /// `slot_handle_tokens` / `slot_handle_bytes`.
    pub unsafe fn slot_handle_tokens(&self, h: *mut SavedConversation) -> i64 {
        if h.is_null() {
            0
        } else {
            (*h).live.ids.len() as i64
        }
    }
    pub unsafe fn slot_handle_bytes(&self, h: *mut SavedConversation) -> usize {
        if h.is_null() {
            0
        } else {
            (*h).bytes()
        }
    }

    /// `slot_restore`: validate a taken conversation and restore it into the lane's sessions.
    /// 1 = restored, 0 = invalid (discarded), -1 = the transfer failed after device state changed.
    pub unsafe fn slot_restore(&mut self, h: *mut SavedConversation, lane: i32) -> i32 {
        if h.is_null() || (lane != 0 && (lane as usize >= self.lanes.len())) {
            return 0;
        }
        let saved = Box::from_raw(h);
        let dev = self.lane_dev(lane);
        let lay = match self.lane_layout(lane) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("talus serve: slot restore: {e}");
                return 0;
            }
        };
        let draft = parked_draft(&lay);
        match snapshot_restore(&saved, &lay, &dev, draft) {
            (RestoreOutcome::Restored, _) => {
                // the lane now holds the conversation: mirror its log for the C++ selection cascade
                if lane == 0 {
                    self.live = saved.live.ids.clone();
                    self.live_imgs = saved.live.imgs.clone();
                    self.checks = saved.checkpoints.clone();
                    self.cvec_cached = saved.cvec;
                    self.tail_ckpt_len = -1;
                } else {
                    let chain = &mut self.lanes[lane as usize];
                    *chain = LaneChain::new();
                    chain.ids = saved.live.ids.clone();
                    chain.imgs = saved.live.imgs.clone();
                    chain.checkpoints = saved.checkpoints.clone();
                    chain.cvec = saved.cvec;
                }
                1
            }
            (RestoreOutcome::Invalid, e) => {
                eprintln!("talus serve: slot restore: dropping an invalid snapshot ({e})");
                0
            }
            (RestoreOutcome::TransferFailed, e) => {
                eprintln!("talus serve: slot restore: {e}");
                -1
            }
        }
    }

    /// `slot_putback`: re-insert a taken conversation (the caller's reservation fell through after all).
    pub unsafe fn slot_putback(&mut self, h: *mut SavedConversation) {
        if !h.is_null() {
            let _ = self.conversations.put(*Box::from_raw(h), 0);
        }
    }

    /// `slot_restore_ckpt`: restore a chain checkpoint of length `len` from `src_lane` (<= 0: the main
    /// session's chain) into the lane's sessions (lane <= 0: main). The running-state blobs only: with
    /// --kv-pool-tokens the caller moves the K/V cells first and copies them beside it, as the C++ slot-restore
    /// path does. 1 = ok, 0 = no such checkpoint / failed.
    pub unsafe fn slot_restore_ckpt(&mut self, src_lane: i32, len: i64, dst_lane: i32) -> i32 {
        let ck = if src_lane <= 0 {
            match self.checks.iter().find(|c| c.ids.len() as i64 == len) {
                Some(c) => c.clone(),
                None => return 0,
            }
        } else {
            if src_lane as usize >= self.lanes.len() {
                return 0;
            }
            match self.lanes[src_lane as usize]
                .checkpoints
                .iter()
                .find(|c| c.ids.len() as i64 == len)
            {
                Some(c) => c.clone(),
                None => return 0,
            }
        };
        let dev = self.lane_dev(dst_lane);
        let lay = match self.lane_layout(dst_lane) {
            Ok(l) => l,
            Err(_) => return 0,
        };
        if checkpoint_restore(&ck, &dev, &lay).is_err() {
            return 0;
        }
        if dst_lane <= 0 {
            self.live = ck.ids.clone();
            self.live_imgs = ck.imgs.clone();
        } else if (dst_lane as usize) < self.lanes.len() {
            let chain = &mut self.lanes[dst_lane as usize];
            chain.ids = ck.ids;
            chain.imgs = ck.imgs;
        }
        1
    }

    /// `slot_lane_reset`: drop a lane's chain (mirrors the C++ side clearing its slot checks).
    pub fn slot_lane_reset(&mut self, lane: i32) {
        if (lane as usize) < self.lanes.len() {
            self.lanes[lane as usize] = LaneChain::new();
        }
    }

    /// `slot_state_drop` (#879): the parked cache + every chain (any of them may carry non-finite poison);
    /// returns how many were parked.
    pub fn slot_state_drop(&mut self) -> usize {
        let n = self.conversations.clear();
        for lane in self.lanes.iter_mut() {
            for c in std::mem::take(&mut lane.checkpoints) {
                super::recycle_gdn(c.gdn);
            }
            *lane = LaneChain::new();
        }
        for c in self.checks.drain(..) {
            super::recycle_gdn(c.gdn);
        }
        self.live.clear();
        self.live_imgs.clear();
        self.tail_ckpt_len = -1;
        n
    }

    /// `slot_parked_bytes`.
    pub fn slot_parked_bytes(&self) -> u64 {
        self.conversations.bytes() as u64
    }

    /// `slot_longest_tokens`: the longest parked conversation, in tokens (--kv-grow keeps that much K/V while
    /// a parked conversation could still be restored; ConversationCache::longest_tokens' twin).
    pub fn slot_longest_tokens(&self) -> i64 {
        self.conversations.longest_tokens()
    }

    /// The post-emit worker (#879, batch_mtp) flags a lane whose state must drop; the serve thread applies
    /// it at the next admission ([`ConvServe::apply_pending_resets`] + [`ConvServe::slot_lane_reset`]).
    pub fn post_emit_reset(&self) {
        self.pending_reset
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// True when the post-emit worker asked for a reset since the last [`ConvServe::apply_pending_resets`].
    pub fn take_pending_reset(&self) -> bool {
        self.pending_reset
            .swap(false, std::sync::atomic::Ordering::Relaxed)
    }

    // ---- Cut 2A commit 2: the begin_request cascade and the slot admission paths -------------------------------
    // C++ keeps the BSlot scheduling and the metadata mirrors (ids/imgs/used/pinned); these hooks carry the
    // decisions and every blob transfer. All on the serve thread.

    /// `begin_slot`: the conversation decision of a batch request's begin, without side effects - the main
    /// live/checks prefix scan plus the parked cache against the C++-scanned best slot source length. Returns
    /// (resume, from_live, winner, parked_tokens, parked_index, parked_live, pin_sibling, cache_enabled).
    pub fn begin_scan(
        &mut self,
        cur: &[i64],
        req_cache: bool,
        req_ckpt: bool,
        req_pin: i64,
        want_cvec: bool,
        slot_tokens: i64,
    ) -> (i64, bool, i8, i64, usize, bool, bool, bool) {
        let n = cur.len() as i64;
        let req_imgs = self.req_imgs.clone();
        let starts_with = |pre: &[i32], pre_imgs: &[ImageKey]| -> bool {
            let len = pre.len() as i64;
            if len < 1 || len > n - 1 {
                return false;
            }
            pre.iter().zip(cur).all(|(&a, &b)| a as i64 == b)
                && req_imgs
                    .iter()
                    .filter(|k| k.start < len)
                    .copied()
                    .eq(pre_imgs.iter().copied())
        };
        let mut resume = 0i64;
        let mut from_live = false;
        if self.opts.prompt_cache > 0 && req_cache && want_cvec == self.cvec_cached {
            if self.live_ok && starts_with(&self.live, &self.live_imgs) {
                resume = self.live.len() as i64;
                from_live = true;
            }
            for c in &self.checks {
                if c.ids.len() as i64 > resume && starts_with(&c.ids, &c.imgs) {
                    resume = c.ids.len() as i64;
                    from_live = false;
                }
            }
        }
        // generate.cpp 13711-13720: the cache's best match suppresses the slot source even when parking is off;
        // it only wins (and is taken) with --req-cache on.
        let parked = self.conversations.best(cur, &self.req_imgs, want_cvec);
        let suppressed = parked.tokens > resume.max(slot_tokens);
        let cache_enabled = self.conversations.enabled();
        let mut pin_sibling = false;
        let winner: i8 = if req_cache && suppressed {
            2
        } else if !suppressed && slot_tokens > resume {
            3
        } else if resume > 0 {
            1
        } else {
            0
        };
        if winner == 1
            && req_pin > 0
            && req_ckpt
            && self.opts.prompt_cache >= 3
            && !from_live
            && resume == req_pin
            && self.live_ok
        {
            pin_sibling = self
                .checks
                .iter()
                .any(|c| c.ids.len() as i64 == resume && c.pinned);
        }
        (
            resume,
            from_live,
            winner,
            parked.tokens,
            parked.index,
            parked.live,
            pin_sibling,
            cache_enabled,
        )
    }

    /// `slot_begin_restore` (begin_slot's winner 2): validate a taken conversation against the main session and
    /// restore it there. 1 = restored, 0 = invalid (discarded), -1 = the transfer failed.
    pub unsafe fn begin_restore_main(&mut self, h: *mut SavedConversation, from_live: bool) -> i32 {
        if h.is_null() {
            return 0;
        }
        let inc = Box::from_raw(h);
        let lay = match self.layout() {
            Ok(l) => l,
            Err(e) => {
                eprintln!("talus serve: ERR restoring parked conversation: {e}");
                return -1;
            }
        };
        let (o, e) = snapshot_restore(&inc, &lay, &self.dev, parked_draft(&lay));
        if o != RestoreOutcome::Restored {
            if o == RestoreOutcome::Invalid {
                eprintln!("talus serve: conversation cache: discard invalid snapshot ({e})");
                return 0;
            }
            eprintln!("talus serve: ERR restoring parked conversation: {e}");
            return -1;
        }
        let super::SavedConversation {
            live,
            checkpoints,
            kv,
            cvec,
            ..
        } = *inc;
        self.live = live.ids;
        self.live_imgs = live.imgs;
        self.checks = checkpoints;
        self.cvec_cached = cvec;
        self.tail_ckpt_len = -1;
        if from_live && !live.dflash_kv.is_empty() {
            let _ = crate::qwen4exp::dflash::snapshot_ring_restore(
                &live.dflash_kv,
                self.live.len() as i64,
                std::ptr::null_mut(),
            );
        }
        if std::env::var_os("STRATA_SNAPSHOT_FULL_CAPTURE").is_none() {
            self.conversations.retain(kv, self.live.len() as i64);
        }
        1
    }

    /// `slot_begin_pre`: a cvec switch drops the chains, the chains trim to the request's prompt prefix at
    /// `resume`, and the session stops being reusable until its next finish.
    pub fn begin_pre(&mut self, cur: &[i64], resume: i64, want_cvec: bool) {
        let n = cur.len() as i64;
        let req_imgs = self.req_imgs.clone();
        if want_cvec != self.cvec_cached {
            self.live_ok = false;
            for c in self.checks.drain(..) {
                super::recycle_gdn(c.gdn);
            }
            self.cvec_cached = want_cvec;
        }
        for c in std::mem::take(&mut self.checks) {
            let len = c.ids.len() as i64;
            let keep = len >= 1
                && len < n
                && len <= resume
                && c.ids.iter().zip(cur).all(|(&a, &b)| a as i64 == b)
                && req_imgs
                    .iter()
                    .filter(|k| k.start < len)
                    .copied()
                    .eq(c.imgs.iter().copied());
            if keep {
                self.checks.push(c);
            } else {
                super::recycle_gdn(c.gdn);
            }
        }
        self.live_ok = false;
    }

    /// `slot_begin_post`: from token 0 the session is zeroed; otherwise the main checkpoint at `resume` is
    /// restored (not `from_live`; STRATA_CKPT_REREAD re-reads instead), then the draft K/V and the reuse limit
    /// follow. Some(reread_to) = ok (-1 = none); None = an `ERR` line was printed and the engine stops.
    pub fn begin_post(&mut self, resume: i64, from_live: bool) -> Option<i64> {
        let mut reread_to = -1i64;
        if resume == 0 {
            unsafe { (self.api.session_zero)(self.ctx) };
            for c in self.checks.drain(..) {
                super::recycle_gdn(c.gdn);
            }
        } else if !from_live {
            let ci = self
                .checks
                .iter()
                .rposition(|k| k.ids.len() as i64 == resume);
            if let Some(i) = ci {
                self.check_clock += 1;
                self.checks[i].used = self.check_clock;
            }
            let reread = std::env::var_os("STRATA_CKPT_REREAD").is_some();
            if reread && ci.is_some() {
                unsafe { (self.api.session_zero)(self.ctx) };
                reread_to = resume;
                eprintln!("talus serve: STRATA_CKPT_REREAD: reading {resume} tokens again instead of restoring");
            } else {
                let ok = match (ci, self.layout()) {
                    (Some(i), Ok(lay)) => {
                        match checkpoint_restore(&self.checks[i], &self.dev, &lay) {
                            Ok(()) => true,
                            Err(e) => {
                                eprintln!("talus serve: checkpoint restore: {e}");
                                false
                            }
                        }
                    }
                    (Some(_), Err(e)) => {
                        eprintln!("talus serve: checkpoint restore: {e}");
                        false
                    }
                    (None, _) => false,
                };
                if !ok {
                    out_line("ERR restoring a conversation checkpoint failed");
                    return None;
                }
                if let Some(i) = ci {
                    if !self.checks[i].dflash_kv.is_empty() {
                        let _ = unsafe {
                            crate::qwen4exp::dflash::snapshot_ring_restore(
                                &self.checks[i].dflash_kv,
                                resume,
                                std::ptr::null_mut(),
                            )
                        };
                    }
                }
            }
        }
        if resume > 0 && reread_to <= 0 {
            unsafe { (self.api.mtp_kv_restore)(self.ctx, resume) };
        }
        let read_from = if reread_to > 0 { 0 } else { resume };
        self.conversations.limit_reuse(read_from);
        Some(reread_to)
    }

    /// `slot_park_main`: the main session's outgoing conversation into the parked cache (synchronous, the
    /// single-session policy). Err only when the capture itself failed.
    pub fn park_outgoing(&mut self, held: usize) -> Result<(), String> {
        self.park_current(held)
    }

    /// `slot_main_drop`: the main session gives its conversation up - clear it and the retained K/V reuse.
    pub fn main_drop(&mut self) {
        self.live_ok = false;
        self.live.clear();
        self.live_imgs.clear();
        for c in self.checks.drain(..) {
            super::recycle_gdn(c.gdn);
        }
        self.tail_ckpt_len = -1;
        self.conversations.take_reuse();
    }

    /// The chain a `slot_chain_select` reads from or writes to: the main session's (lane <= 0) or one lane's.
    fn chain_mut(
        &mut self,
        lane: i32,
    ) -> Option<(
        &mut Vec<Checkpoint>,
        &mut Vec<i32>,
        &mut Vec<ImageKey>,
        &mut u64,
    )> {
        if lane <= 0 {
            Some((
                &mut self.checks,
                &mut self.live,
                &mut self.live_imgs,
                &mut self.check_clock,
            ))
        } else if (lane as usize) < self.lanes.len() {
            let ch = &mut self.lanes[lane as usize];
            Some((
                &mut ch.checkpoints,
                &mut ch.ids,
                &mut ch.imgs,
                &mut ch.clock,
            ))
        } else {
            None
        }
    }

    /// `slot_chain_select`: a lane's (or the main) chain takes what the caller's mirror now holds, from
    /// `src_lane` (<= 0: the main chain). Mode 0 = every source checkpoint, 1 = the one at length `len`,
    /// 2 = the carry (prefixes of ref_ids/ref_imgs), 3 = clear. The target's log follows the ref when given
    /// (n_ref > 0; mode 1: the checkpoint's, mode 3 with no ref: the source's); the C++ side owns the mirrors.
    /// stamp_len >= 0 re-stamps that length as most recently used.
    #[allow(clippy::too_many_arguments)]
    pub fn chain_select(
        &mut self,
        lane: i32,
        src_lane: i32,
        mode: i32,
        len: i64,
        ref_ids: &[i64],
        ref_imgs: &[ImageKey],
        stamp_len: i64,
    ) -> i32 {
        // the source's chain + log (cloned: blobs are heavy but the selection is a handful of entries)
        let (src_cks, src_ids, src_imgs): (Vec<Checkpoint>, Vec<i32>, Vec<ImageKey>) =
            if src_lane <= 0 {
                (
                    self.checks.clone(),
                    self.live.clone(),
                    self.live_imgs.clone(),
                )
            } else if (src_lane as usize) < self.lanes.len() {
                let ch = &self.lanes[src_lane as usize];
                (ch.checkpoints.clone(), ch.ids.clone(), ch.imgs.clone())
            } else {
                return 0;
            };
        let picked: Vec<Checkpoint> = if mode == 3 {
            Vec::new()
        } else {
            match mode {
                0 => src_cks,
                1 => match src_cks.iter().find(|c| c.ids.len() as i64 == len) {
                    Some(c) => vec![c.clone()],
                    None => return -1,
                },
                _ => {
                    // conversation_checkpoints_carry: prefixes of (ref_ids, ref_imgs), image keys included
                    let n_ref = ref_ids.len() as i64;
                    src_cks
                        .into_iter()
                        .filter(|c| {
                            let l = c.ids.len() as i64;
                            !c.ids.is_empty()
                                && l <= n_ref
                                && c.ids
                                    .iter()
                                    .enumerate()
                                    .all(|(i, &t)| t == ref_ids[i] as i32)
                                && ref_imgs
                                    .iter()
                                    .filter(|k| k.start < l)
                                    .copied()
                                    .eq(c.imgs.iter().copied())
                        })
                        .collect()
                }
            }
        };
        let has_ref = !ref_ids.is_empty();
        let (new_ids, new_imgs): (Vec<i32>, Vec<ImageKey>) = if mode == 1 {
            (picked[0].ids.clone(), picked[0].imgs.clone())
        } else if has_ref {
            (
                ref_ids.iter().map(|&t| t as i32).collect(),
                ref_imgs.to_vec(),
            )
        } else {
            (src_ids, src_imgs)
        };
        let (cks, ids, imgs, clock) = match self.chain_mut(lane) {
            Some(x) => x,
            None => return 0,
        };
        for c in std::mem::take(cks) {
            super::recycle_gdn(c.gdn);
        }
        *ids = new_ids;
        *imgs = new_imgs;
        *cks = picked;
        if stamp_len >= 0 {
            if let Some(c) = cks.iter_mut().find(|c| c.ids.len() as i64 == stamp_len) {
                *clock += 1;
                c.used = *clock;
            }
        }
        1
    }

    /// `slot_handle_meta`: a parked handle's metadata for the caller's mirrors (the layout in the header).
    pub unsafe fn handle_meta(&self, h: *mut SavedConversation, buf: *mut i64, cap: usize) -> i64 {
        if h.is_null() {
            return -1;
        }
        let s = &*h;
        let ck_need: usize = s
            .checkpoints
            .iter()
            .map(|c| 3 + 1 + c.ids.len() + 1 + 2 * c.imgs.len())
            .sum();
        let need = 1 + 1 + s.live.ids.len() + 1 + 2 * s.live.imgs.len() + 1 + ck_need;
        if buf.is_null() || cap < need {
            return -(need as i64);
        }
        let mut w = 0usize;
        let mut push = |v: i64| {
            *buf.add(w) = v;
            w += 1;
        };
        push(s.cvec as i64);
        push(s.live.ids.len() as i64);
        for &t in &s.live.ids {
            push(t as i64);
        }
        push(s.live.imgs.len() as i64);
        for k in &s.live.imgs {
            push(k.start);
            push(k.hash as i64);
        }
        push(s.checkpoints.len() as i64);
        for c in &s.checkpoints {
            push(c.ids.len() as i64);
            push(c.used as i64);
            push(c.pinned as i64);
            push(c.ids.len() as i64);
            for &t in &c.ids {
                push(t as i64);
            }
            push(c.imgs.len() as i64);
            for k in &c.imgs {
                push(k.start);
                push(k.hash as i64);
            }
        }
        need as i64
    }

    /// `slot_chain_trim`: keep only the checkpoints that are prefixes of the request's prompt at `resume` with
    /// their image keys matching (the begin / BPREFILL tail rule; target lane <= 0: the main chain).
    pub fn chain_trim(&mut self, lane: i32, resume: i64, ids: &[i64], imgs: &[ImageKey]) -> i32 {
        let n = ids.len() as i64;
        let (cks, _, _, _) = match self.chain_mut(lane) {
            Some(x) => x,
            None => return 0,
        };
        let mut kept = Vec::new();
        for c in std::mem::take(cks) {
            let len = c.ids.len() as i64;
            let keep = len >= 1
                && len < n
                && len <= resume
                && c.ids.iter().zip(ids).all(|(&a, &b)| a as i64 == b)
                && imgs
                    .iter()
                    .filter(|k| k.start < len)
                    .copied()
                    .eq(c.imgs.iter().copied());
            if keep {
                kept.push(c);
            } else {
                super::recycle_gdn(c.gdn);
            }
        }
        *cks = kept;
        1
    }

    /// `slot_store_prebuilt`: an in-pass checkpoint of a slot (blobs captured by the kernels during prefill;
    /// ids/imgs are the slot's prefill log prefix): same tail/LRU/pin policy as [`ConvServe::slot_checkpoint`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn store_prebuilt_lane(
        &mut self,
        lane: i32,
        pf_ids: *const i64,
        n_pf: usize,
        imgs: *const P5ImgKey,
        n_imgs: usize,
        pos: i64,
        as_tail: bool,
        gdn: *const u8,
        gdn_n: usize,
        ple: *const u8,
        ple_n: usize,
        tails: *const u8,
        tails_n: usize,
        dead: *const u8,
        dead_n: usize,
        bpos: *const u8,
        bpos_n: usize,
    ) -> bool {
        if self.opts.prompt_cache <= 0 || pos < 1 || lane < 1 || lane as usize >= self.lanes.len() {
            return true;
        }
        let p = pos as usize;
        let ids: Vec<i32> = slice(pf_ids, n_pf)
            .iter()
            .take(p)
            .map(|&t| t as i32)
            .collect();
        // imgs_below(pos): the C++ mirror stores only the keys starting below pos
        let images: Vec<ImageKey> = img_keys(imgs, n_imgs)
            .into_iter()
            .filter(|k| (k.start as usize) < p)
            .collect();
        let chain = &mut self.lanes[lane as usize];
        if let Some(c) = chain.checkpoints.iter_mut().find(|c| c.ids.len() == p) {
            chain.clock += 1;
            c.used = chain.clock;
            if !as_tail && pos == chain.tail_ckpt_len {
                chain.tail_ckpt_len = -1;
            }
            return true;
        }
        let mut c = Checkpoint {
            ids,
            imgs: images,
            gdn: if gdn.is_null() {
                Vec::new()
            } else {
                slice(gdn, gdn_n).to_vec()
            },
            ple: if ple.is_null() {
                Vec::new()
            } else {
                slice(ple, ple_n).to_vec()
            },
            tails: if tails.is_null() {
                Vec::new()
            } else {
                slice(tails, tails_n).to_vec()
            },
            dead: if dead.is_null() {
                Vec::new()
            } else {
                slice(dead, dead_n).to_vec()
            },
            block_pos: if bpos.is_null() {
                Vec::new()
            } else {
                slice(bpos, bpos_n).to_vec()
            },
            ..Default::default()
        };
        chain.clock += 1;
        c.used = chain.clock;
        if as_tail {
            let old = chain.tail_ckpt_len;
            chain
                .checkpoints
                .retain(|k| !(old >= 0 && k.ids.len() as i64 == old));
            chain.tail_ckpt_len = pos;
        } else if pos == chain.tail_ckpt_len {
            chain.tail_ckpt_len = -1;
        }
        chain.checkpoints.push(c);
        while chain.checkpoints.len() as i64 > self.opts.prompt_cache as i64 {
            let stamps: Vec<u64> = chain.checkpoints.iter().map(|k| k.used).collect();
            let tail: Vec<bool> = chain
                .checkpoints
                .iter()
                .map(|k| chain.tail_ckpt_len >= 0 && k.ids.len() as i64 == chain.tail_ckpt_len)
                .collect();
            let pins: Option<Vec<bool>> = chain
                .checkpoints
                .iter()
                .any(|k| k.pinned)
                .then(|| chain.checkpoints.iter().map(|k| k.pinned).collect());
            let victim = eviction_victim(
                &stamps,
                self.opts.prompt_cache as i64,
                Some(&tail),
                pins.as_deref(),
            );
            super::recycle_gdn(chain.checkpoints.remove(victim).gdn);
        }
        true
    }

    fn memory_limit(&self) -> u64 {
        self.layout().map(|l| l.memory_limit_bytes).unwrap_or(0)
    }

    // ---- checkpoints ------------------------------------------------------------------------------------------

    /// `checkpoint_at(L, nullptr, as_tail)`: a checkpoint of the state after `cur[0, L)`. Err = the reason suffix
    /// for "saving a conversation checkpoint failed".
    /// Query the byte sizes needed to pre-allocate an in-pass checkpoint captured during prefill.
    pub fn in_pass_ckpt_sizes(&self) -> Result<(usize, usize, usize, usize, usize, usize), String> {
        let lay = self.layout()?;
        let z = super::session_sizes(&lay)?;
        let layers = (lay.qsa_alloc.max(0) as usize).min(lay.qsa.len());
        let ple = if lay.ple_hist.is_null() { 0 } else { z.ple };
        Ok((z.gdn, ple, layers, z.tail, z.dead, z.block_pos))
    }

    /// Store a checkpoint whose device running state was already captured in-pass during prefill
    /// (same eviction/LRU rules as `checkpoint_at`, without a second device sync or copy).
    pub fn store_prebuilt_checkpoint(
        &mut self,
        cur: &[i64],
        len: i64,
        as_tail: bool,
        mut c: Checkpoint,
    ) -> Result<(), String> {
        if self.opts.prompt_cache <= 0 || len < 1 {
            super::recycle_gdn(c.gdn);
            return Ok(());
        }
        let l = len as usize;
        for existing in &mut self.checks {
            if existing.ids.len() == l {
                self.check_clock += 1;
                existing.used = self.check_clock;
                if !as_tail && len == self.tail_ckpt_len {
                    self.tail_ckpt_len = -1;
                }
                super::recycle_gdn(c.gdn);
                return Ok(());
            }
        }
        c.ids = cur[..l.min(cur.len())].iter().map(|&t| t as i32).collect();
        c.imgs = self.req_imgs_below(len);
        if c.dflash_kv.is_empty() {
            if let Some(blob) = unsafe { crate::qwen4exp::dflash::snapshot_ring_save(len) } {
                c.dflash_kv = blob;
            }
        }
        self.check_clock += 1;
        c.used = self.check_clock;
        if as_tail {
            let old = self.tail_ckpt_len;
            self.checks
                .retain(|k| !(old >= 0 && k.ids.len() as i64 == old));
            self.tail_ckpt_len = len;
        } else if len == self.tail_ckpt_len {
            self.tail_ckpt_len = -1;
        }
        self.checks.push(c);
        while self.checks.len() as i64 > self.opts.prompt_cache as i64 {
            let stamps: Vec<u64> = self.checks.iter().map(|k| k.used).collect();
            let tail: Vec<bool> = self
                .checks
                .iter()
                .map(|k| self.tail_ckpt_len >= 0 && k.ids.len() as i64 == self.tail_ckpt_len)
                .collect();
            let pins: Option<Vec<bool>> = self
                .checks
                .iter()
                .any(|k| k.pinned)
                .then(|| self.checks.iter().map(|k| k.pinned).collect());
            let victim = eviction_victim(
                &stamps,
                self.opts.prompt_cache as i64,
                Some(&tail),
                pins.as_deref(),
            );
            super::recycle_gdn(self.checks.remove(victim).gdn);
        }
        Ok(())
    }

    pub fn checkpoint_at(&mut self, cur: &[i64], len: i64, as_tail: bool) -> Result<(), String> {
        if self.opts.prompt_cache <= 0 || len < 1 {
            return Ok(());
        }
        let l = len as usize;
        for c in &mut self.checks {
            if c.ids.len() == l {
                self.check_clock += 1;
                c.used = self.check_clock;
                if !as_tail && len == self.tail_ckpt_len {
                    self.tail_ckpt_len = -1;
                }
                return Ok(());
            }
        }
        let mut c = Checkpoint {
            ids: cur[..l.min(cur.len())].iter().map(|&t| t as i32).collect(),
            imgs: self.req_imgs_below(len),
            ..Default::default()
        };
        if let Err(e) = self.dev.sync() {
            return Err(format!(
                ": the GPU stopped responding before it ({e}) - a GPU hang; on Windows the driver is then reset"
            ));
        }
        let lay = self.layout().map_err(|e| {
            eprintln!("talus serve: checkpoint save: {e}");
            String::new()
        })?;
        if let Err(e) = checkpoint_save(&mut c, &self.dev, &lay) {
            eprintln!("talus serve: checkpoint save: {e}");
            return Err(String::new());
        }
        if let Some(blob) = unsafe { crate::qwen4exp::dflash::snapshot_ring_save(len) } {
            c.dflash_kv = blob;
        }
        self.check_clock += 1;
        c.used = self.check_clock;
        if as_tail {
            let old = self.tail_ckpt_len;
            self.checks
                .retain(|k| !(old >= 0 && k.ids.len() as i64 == old));
            self.tail_ckpt_len = len;
        } else if len == self.tail_ckpt_len {
            self.tail_ckpt_len = -1;
        }
        self.checks.push(c);
        while self.checks.len() as i64 > self.opts.prompt_cache as i64 {
            let stamps: Vec<u64> = self.checks.iter().map(|k| k.used).collect();
            let tail: Vec<bool> = self
                .checks
                .iter()
                .map(|k| self.tail_ckpt_len >= 0 && k.ids.len() as i64 == self.tail_ckpt_len)
                .collect();
            let pins: Option<Vec<bool>> = self
                .checks
                .iter()
                .any(|k| k.pinned)
                .then(|| self.checks.iter().map(|k| k.pinned).collect());
            let victim = eviction_victim(
                &stamps,
                self.opts.prompt_cache as i64,
                Some(&tail),
                pins.as_deref(),
            );
            super::recycle_gdn(self.checks.remove(victim).gdn);
        }
        Ok(())
    }

    /// `pin_checkpoint(L)`: marks the checkpoint of length L as the shared prefix (and only it).
    pub fn pin(&mut self, len: i64) -> bool {
        let mut found = false;
        for c in &mut self.checks {
            c.pinned = c.ids.len() as i64 == len;
            found = found || c.pinned;
        }
        found
    }

    // ---- parking ----------------------------------------------------------------------------------------------

    /// `park_current(held)`: the outgoing conversation into the parked cache. Err only when the capture itself
    /// failed (every refusal is a logged, non-fatal skip).
    fn park_current(&mut self, held: usize) -> Result<(), String> {
        if !self.conversations.enabled() || !self.live_ok || self.live.is_empty() {
            return Ok(());
        }
        progress_at(&self.api, "request: parking the previous conversation", -1);
        let r = self.park_body(held);
        progress_at(&self.api, "request", -1);
        unsafe { (self.api.progress_beat)() };
        r
    }

    fn park_body(&mut self, held: usize) -> Result<(), String> {
        if !self.conversations.wants(self.live.len() as i64) {
            eprintln!(
                "talus serve: conversation cache: skip parking ({} tokens, below the {} minimum; parked={})",
                self.live.len(),
                self.opts.conversation_cache_min_tokens,
                self.conversations.size()
            );
            return Ok(());
        }
        let dropped = self.conversations.drop_superseded(
            &self.live,
            &self.live_imgs,
            &self.checks,
            self.cvec_cached,
        );
        if dropped > 0 {
            eprintln!(
                "talus serve: conversation cache: dropped {dropped} superseded cop{} of this conversation; parked={}",
                if dropped == 1 { "y" } else { "ies" },
                self.conversations.size()
            );
        }
        let lay = self.layout()?;
        let draft = parked_draft(&lay);
        let view = ConvView {
            ids: &self.live,
            images: &self.live_imgs,
            checkpoints: &self.checks,
            cvec: self.cvec_cached,
        };
        let mut reuse = self.conversations.take_reuse();
        let mut estimate = match snapshot_bytes(&view, &lay, draft) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("talus serve: conversation cache: skip parking ({e})");
                return Ok(());
            }
        };
        let fresh = estimate;
        if !reuse.kv.is_empty() {
            match snapshot_capture_bytes(&reuse, &view, &lay, draft) {
                Ok(b) => estimate = b,
                Err(_) => {
                    reuse = KvReuse::default();
                    estimate = fresh;
                }
            }
        }
        estimate += crate::qwen4exp::dflash::snapshot_ring_bytes(self.live.len() as i64);
        for ck in &self.checks {
            if ck.dflash_kv.is_empty() {
                estimate += crate::qwen4exp::dflash::snapshot_ring_bytes(ck.ids.len() as i64);
            }
        }
        if !self.conversations.make_room(estimate, held) {
            eprintln!(
                "talus serve: conversation cache: skip parking (snapshot {} MiB exceeds available budget)",
                estimate >> 20
            );
            return Ok(());
        }
        let t0 = Instant::now();
        let floor = (self.opts.conversation_cache_min_free_mib.max(0) as u64) << 20;
        let retained = reuse.bytes();
        let additional = estimate.saturating_sub(retained) as u64;
        let limit = lay.memory_limit_bytes;
        let mut mem = None;
        let admit = |mem: &mut Option<_>| {
            *mem = sample_host_memory(limit);
            memory_admit(
                mem.map(|m: super::memory::HostMemoryReading| m.available),
                additional,
                floor,
            )
        };
        let mut evicted = 0usize;
        while !admit(&mut mem)
            && self.conversations.size() > 0
            && evicted < self.conversations.slots()
            && self.conversations.evict_oldest()
        {
            evicted += 1;
        }
        if !admit(&mut mem) {
            eprintln!(
                "talus serve: conversation cache: skip parking (physical RAM admission; need {} MiB plus {} MiB floor, {}; evicted {}, {} still parked)",
                additional >> 20,
                self.opts.conversation_cache_min_free_mib,
                ram_note(&mem),
                evicted,
                self.conversations.size()
            );
            return Ok(());
        }
        if evicted > 0 {
            eprintln!(
                "talus serve: conversation cache: evicted {evicted} parked conversation{} to admit this snapshot ({} MiB plus {} MiB floor)",
                if evicted == 1 { "" } else { "s" },
                additional >> 20,
                self.opts.conversation_cache_min_free_mib
            );
        }
        let mut reused_bytes = 0usize;
        let view = ConvView {
            ids: &self.live,
            images: &self.live_imgs,
            checkpoints: &self.checks,
            cvec: self.cvec_cached,
        };
        let mut image = snapshot_save(&view, &lay, &self.dev, draft, reuse, &mut reused_bytes)?;
        if let Some(blob) =
            unsafe { crate::qwen4exp::dflash::snapshot_ring_save(self.live.len() as i64) }
        {
            image.live.dflash_kv = blob;
        }
        for ck in &mut image.checkpoints {
            if ck.dflash_kv.is_empty() {
                if let Some(blob) =
                    unsafe { crate::qwen4exp::dflash::snapshot_ring_save(ck.ids.len() as i64) }
                {
                    ck.dflash_kv = blob;
                }
            }
        }
        let mem_after = sample_host_memory(limit);
        if !memory_admit(mem_after.map(|m| m.available), 0, floor) {
            eprintln!(
                "talus serve: conversation cache: skip parking (RAM floor after capture: {} MiB needed, {})",
                self.opts.conversation_cache_min_free_mib,
                ram_note(&mem_after)
            );
            return Ok(());
        }
        let snapshot_bytes_n = image.bytes();
        let stored = self.conversations.put(image, held);
        eprintln!(
            "talus serve: conversation cache: {} {} tokens in {:.1} ms; parked={} bytes={} evictions={} snapshot_bytes={} reused_kv_bytes={}",
            if stored { "parked" } else { "skipped" },
            self.live.len(),
            t0.elapsed().as_secs_f64() * 1000.0,
            self.conversations.size(),
            self.conversations.bytes(),
            self.conversations.evictions(),
            snapshot_bytes_n,
            reused_bytes
        );
        Ok(())
    }

    // ---- a request's begin ------------------------------------------------------------------------------------

    /// The conversation part of a request's begin: picks the resume point (live session, a checkpoint, a parked
    /// conversation), parks the outgoing conversation, restores what the request continues from.
    /// Returns (resume, read_from, reread_to, resumed_checkpoint; the last is 0 for no checkpoint or the live state);
    /// Err = an `ERR` line was printed and the engine stops.
    /// generate.cpp `imgs_below(req_imgs, L)`: the request's pictures that start before cell `l`
    fn req_imgs_below(&self, l: i64) -> Vec<ImageKey> {
        self.req_imgs
            .iter()
            .copied()
            .filter(|k| k.start < l)
            .collect()
    }

    #[allow(clippy::too_many_arguments, clippy::result_unit_err)]
    pub fn begin(
        &mut self,
        cur: &[i64],
        req_cache: bool,
        req_ckpt: bool,
        req_pin: i64,
        want_cvec: bool,
    ) -> Result<(i64, i64, i64, i64), ()> {
        let n = cur.len() as i64;
        // generate.cpp: tokens match and imgs_below(req_imgs, L) == pre_imgs (a text request: req_imgs empty -> pre_imgs empty)
        let req_imgs = self.req_imgs.clone();
        let starts_with = |pre: &[i32], pre_imgs: &[ImageKey]| -> bool {
            let len = pre.len() as i64;
            if len < 1 || len > n - 1 {
                return false;
            }
            pre.iter().zip(cur).all(|(&a, &b)| a as i64 == b)
                && req_imgs
                    .iter()
                    .filter(|k| k.start < len)
                    .copied()
                    .eq(pre_imgs.iter().copied())
        };
        if unsafe { (self.api.take_nan_flush)(self.ctx) } != 0 {
            let n_checks = self.checks.len();
            self.live_ok = false;
            for c in self.checks.drain(..) {
                super::recycle_gdn(c.gdn);
            }
            self.tail_ckpt_len = -1;
            let n_parked = self.conversations.clear();
            eprintln!(
                "talus serve: after non-finite logits (#879): dropped the live session, {n_checks} checkpoint{}, {n_parked} parked conversation{} and 0 idle slots (0 running slots not kept after their reply); reading this prompt from token 0",
                if n_checks == 1 { "" } else { "s" },
                if n_parked == 1 { "" } else { "s" }
            );
        }
        if std::env::var_os("TALUS_FN_WARM_TRACE").is_some() {
            let same = self
                .live
                .iter()
                .zip(cur)
                .take_while(|(&a, &b)| a as i64 == b)
                .count();
            eprintln!(
                "talus fnwarm: begin cur {n} live {} live_ok {} common prefix {same} checkpoints {:?}",
                self.live.len(),
                self.live_ok,
                self.checks.iter().map(|c| c.ids.len()).collect::<Vec<_>>()
            );
        }
        let mut resume = 0i64;
        let mut from_live = false;
        if self.opts.prompt_cache > 0 && req_cache && want_cvec == self.cvec_cached {
            if self.live_ok && starts_with(&self.live, &self.live_imgs) {
                resume = self.live.len() as i64;
                from_live = true;
            }
            for c in &self.checks {
                if c.ids.len() as i64 > resume && starts_with(&c.ids, &c.imgs) {
                    resume = c.ids.len() as i64;
                    from_live = false;
                }
            }
        }
        // #2228 (generate.cpp 13049-13077): a state whose TOKENS this prompt starts with, deeper than what is reused, but whose
        // pictures differ cannot be reused: said once per request
        if self.opts.prompt_cache > 0 && !self.req_imgs.is_empty() {
            let tokens_match = |pre: &[i32]| -> bool {
                let l = pre.len() as i64;
                l >= 1 && l < n && pre.iter().zip(cur).all(|(&a, &b)| a as i64 == b)
            };
            let mut deep = 0i64;
            let mut deep_imgs: Option<Vec<ImageKey>> = None;
            let mut consider = |pre: &[i32], pre_imgs: &[ImageKey]| {
                let l = pre.len() as i64;
                if l > deep.max(resume) && tokens_match(pre) && self.req_imgs_below(l) != pre_imgs {
                    deep = l;
                    deep_imgs = Some(pre_imgs.to_vec());
                }
            };
            if self.live_ok {
                consider(&self.live, &self.live_imgs);
            }
            for c in &self.checks {
                consider(&c.ids, &c.imgs);
            }
            if let Some(d) = deep_imgs {
                let now = self.req_imgs_below(deep);
                let mut k = 0usize;
                while k < now.len() && k < d.len() && now[k] == d[k] {
                    k += 1;
                }
                eprintln!(
                    "talus serve: conversation cache: the state at {deep} tokens has this prompt's tokens but picture {} (at token {}) is not the same as when it was saved (its embeddings changed): it cannot be reused (#2228)",
                    k + 1,
                    if k < now.len() { now[k].start } else { -1 }
                );
            }
        }
        let parked = self.conversations.best(cur, &self.req_imgs, want_cvec);
        let mut incoming = None;
        if req_cache && parked.tokens > resume {
            incoming = Some(self.conversations.take(parked.index));
        }
        if let Some(inc) = &incoming {
            let v = self
                .layout()
                .and_then(|l| snapshot_validate(inc, &l, parked_draft(&l)));
            if let Err(e) = v {
                eprintln!("talus serve: conversation cache: discard invalid snapshot ({e})");
                incoming = None;
            }
        }
        let mut pin_sibling = false;
        if req_pin > 0
            && req_ckpt
            && self.opts.prompt_cache >= 3
            && !from_live
            && incoming.is_none()
            && resume == req_pin
            && self.live_ok
        {
            pin_sibling = self
                .checks
                .iter()
                .any(|c| c.ids.len() as i64 == resume && c.pinned);
        }
        if (!from_live || incoming.is_some()) && !pin_sibling {
            let held = incoming.as_ref().map_or(0, |i| i.bytes());
            if let Err(e) = self.park_current(held) {
                out_line(&format!("ERR {e}"));
                return Err(());
            }
        }
        if let Some(inc) = &incoming {
            if unsafe { (self.api.kvg_ensure)(self.ctx, inc.live.ids.len() as i64 + 256) } == 0 {
                out_line("ERR the K/V cannot grow to the parked conversation: no VRAM is left");
                return Err(());
            }
        }
        if let Some(inc) = incoming.take() {
            let t0 = Instant::now();
            let lay = match self.layout() {
                Ok(l) => l,
                Err(e) => {
                    out_line(&format!("ERR restoring parked conversation: {e}"));
                    return Err(());
                }
            };
            let (o, e) = snapshot_restore(&inc, &lay, &self.dev, parked_draft(&lay));
            if o != RestoreOutcome::Restored {
                out_line(&format!("ERR restoring parked conversation: {e}"));
                return Err(());
            }
            let super::SavedConversation {
                live,
                checkpoints,
                kv,
                cvec,
                ..
            } = inc;
            self.live = live.ids;
            self.live_imgs = live.imgs;
            self.checks = checkpoints;
            self.cvec_cached = cvec;
            resume = parked.tokens;
            from_live = parked.live;
            if from_live && !live.dflash_kv.is_empty() {
                let _ = unsafe {
                    crate::qwen4exp::dflash::snapshot_ring_restore(
                        &live.dflash_kv,
                        resume,
                        std::ptr::null_mut(),
                    )
                };
            }
            if std::env::var_os("STRATA_SNAPSHOT_FULL_CAPTURE").is_none() {
                self.conversations.retain(kv, self.live.len() as i64);
            }
            eprintln!(
                "talus serve: conversation cache: restored {} tokens ({}) in {:.1} ms; parked={} bytes={}",
                resume,
                if from_live { "live" } else { "checkpoint" },
                t0.elapsed().as_secs_f64() * 1000.0,
                self.conversations.size(),
                self.conversations.bytes()
            );
        }
        if want_cvec != self.cvec_cached {
            self.live_ok = false;
            for c in self.checks.drain(..) {
                super::recycle_gdn(c.gdn);
            }
            self.cvec_cached = want_cvec;
        }
        for c in std::mem::take(&mut self.checks) {
            if c.ids.len() as i64 <= resume && starts_with(&c.ids, &c.imgs) {
                self.checks.push(c);
            } else {
                super::recycle_gdn(c.gdn);
            }
        }
        self.live_ok = false;
        let hold_on = std::env::var("STRATA_KV_GROW_HOLD")
            .map(|v| atoi(&v) != 0)
            .unwrap_or(false);
        let hold = if hold_on {
            self.conversations.longest_tokens() + 256
        } else {
            0
        };
        if unsafe { (self.api.kvg_trim)(self.ctx, n + 256, hold) } == 0 {
            out_line("ERR the K/V could not give its VRAM back to the expert cache");
            return Err(());
        }
        let mut reread_to = -1i64;
        if resume == 0 {
            unsafe { (self.api.session_zero)(self.ctx) };
            for c in self.checks.drain(..) {
                super::recycle_gdn(c.gdn);
            }
        } else if !from_live {
            let ci = self
                .checks
                .iter()
                .rposition(|k| k.ids.len() as i64 == resume);
            if let Some(i) = ci {
                self.check_clock += 1;
                self.checks[i].used = self.check_clock;
            }
            let reread = std::env::var_os("STRATA_CKPT_REREAD").is_some();
            if reread && ci.is_some() {
                unsafe { (self.api.session_zero)(self.ctx) };
                reread_to = resume;
                eprintln!(
                    "talus serve: STRATA_CKPT_REREAD: reading {resume} tokens again instead of restoring"
                );
            } else {
                let ok = match (ci, self.layout()) {
                    (Some(i), Ok(lay)) => {
                        match checkpoint_restore(&self.checks[i], &self.dev, &lay) {
                            Ok(()) => true,
                            Err(e) => {
                                eprintln!("talus serve: checkpoint restore: {e}");
                                false
                            }
                        }
                    }
                    (Some(_), Err(e)) => {
                        eprintln!("talus serve: checkpoint restore: {e}");
                        false
                    }
                    (None, _) => false,
                };
                if !ok {
                    out_line("ERR restoring a conversation checkpoint failed");
                    return Err(());
                }
                if let Some(i) = ci {
                    if !self.checks[i].dflash_kv.is_empty() {
                        let _ = unsafe {
                            crate::qwen4exp::dflash::snapshot_ring_restore(
                                &self.checks[i].dflash_kv,
                                resume,
                                std::ptr::null_mut(),
                            )
                        };
                    }
                }
            }
        }
        if resume > 0 && reread_to <= 0 {
            unsafe { (self.api.mtp_kv_restore)(self.ctx, resume) };
        }
        let read_from = if reread_to > 0 { 0 } else { resume };
        self.conversations.limit_reuse(read_from);
        Ok((
            resume,
            read_from,
            reread_to,
            if from_live { 0 } else { resume },
        ))
    }

    /// The live update at a request's end.
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &mut self,
        consumed: &[i32],
        cur: &[i64],
        cancelled: bool,
        nf_hit: bool,
        req_ckpt: bool,
        pp_exact: bool,
        pp_reached: i64,
    ) {
        if !cancelled {
            self.live = consumed.to_vec();
            self.live_imgs = self.req_imgs_below(self.live.len() as i64);
            self.live_ok = self.opts.prompt_cache > 0 && req_ckpt;
            if nf_hit {
                self.live_ok = false;
            }
        } else if !nf_hit
            && pp_exact
            && pp_reached > 0
            && self.opts.prompt_cache > 0
            && req_ckpt
            && pp_reached <= cur.len() as i64
        {
            self.live = cur[..pp_reached as usize]
                .iter()
                .map(|&t| t as i32)
                .collect();
            self.live_imgs = self.req_imgs_below(pp_reached);
            self.live_ok = true;
            eprintln!(
                "talus serve: cancelled request keeps its conversation: {pp_reached} tokens live"
            );
        }
    }

    // ---- SAVE / RESTORE ---------------------------------------------------------------------------------------

    fn identity(&mut self, beat: &mut dyn FnMut()) -> Result<SessionFileIdentity, String> {
        if self.model_fp.is_none() || self.config_fp.is_none() {
            let text = unsafe {
                let need = (self.api.session_inputs)(self.ctx, std::ptr::null_mut(), 0);
                let mut buf = vec![0u8; need + 1];
                (self.api.session_inputs)(self.ctx, buf.as_mut_ptr().cast(), buf.len());
                buf.truncate(need);
                String::from_utf8_lossy(&buf).into_owned()
            };
            let (files, cfg) = parse_session_inputs(&text)?;
            if self.model_fp.is_none() {
                beat();
                self.model_fp = Some(file::session_model_fingerprint(&files, &mut *beat)?);
            }
            if self.config_fp.is_none() {
                self.config_fp = Some(file::session_config_fingerprint(&cfg));
            }
        }
        Ok(SessionFileIdentity {
            model: self.model_fp.unwrap(),
            config: self.config_fp.unwrap(),
        })
    }

    /// The `p5_hooks.evict_idle` body as a method (the idle-evict path's main-session clear): drop the live
    /// session + checkpoint chain + parked cache and trim the K/V group back to zero. generate.cpp:13954.
    pub fn evict_idle(&mut self) {
        self.live_ok = false;
        self.live.clear();
        self.live_imgs.clear();
        for c in self.checks.drain(..) {
            super::recycle_gdn(c.gdn);
        }
        self.tail_ckpt_len = -1;
        self.conversations.clear();
        unsafe {
            let _ = (self.api.kvg_trim)(self.ctx, 0, 0);
        }
    }

    /// A `SAVE <path>` / `RESTORE <path>` line. 0 = answered (SAVED / RESTORED / SERR), -1 = the engine stops.
    pub fn session_command(&mut self, line: &str) -> i32 {
        unsafe { (self.api.set_busy_full)(1) };
        let r = self.session_body(line);
        unsafe { (self.api.set_busy_full)(0) };
        let _ = std::io::stdout().flush();
        r
    }

    fn session_body(&mut self, line: &str) -> i32 {
        let save = line.starts_with('S');
        let path = line
            .get(if save { 5 } else { 8 }..)
            .unwrap_or("")
            .to_string();
        let t0 = Instant::now();
        let ms = || t0.elapsed().as_secs_f64() * 1000.0;
        let refuse = |why: &str, kind: SessionError, published: bool| {
            eprintln!(
                "talus serve: session {} {}: {}",
                if save { "save" } else { "restore" },
                path,
                why
            );
            out_line(&talus_state::format_serr_line(kind, published, why));
        };
        let api = self.api;
        let mut moving = |done: u64, total: u64| {
            progress_at(
                &api,
                if save {
                    "writing a session file, MiB"
                } else {
                    "reading a session file, MiB"
                },
                (done >> 20) as i64,
            );
            unsafe { (api.progress_allow)(0) };
            out_line(&format!("SESSION {done} {total}"));
        };
        let blocking = |phase: &str, bytes: u64| {
            let s = file::session_phase_limit_s(bytes);
            progress_at(&api, phase, -1);
            unsafe { (api.progress_allow)(s) };
            out_line(&format!("SWAIT {phase} {s}"));
        };
        progress_at(
            &api,
            if save {
                "saving a session"
            } else {
                "restoring a session"
            },
            -1,
        );
        if path.is_empty() {
            refuse("missing path", SessionError::Invalid, false);
            return 0;
        }
        if self.opts.prompt_cache <= 0 {
            refuse(
                "session files need --prompt-cache > 0",
                SessionError::Invalid,
                false,
            );
            return 0;
        }
        let mut e = [0u8; 512];
        if unsafe { (api.wait_commit)(self.ctx, e.as_mut_ptr().cast(), e.len()) } == 0 {
            out_line(&format!("ERR {}", super::err_text(&e)));
            return -1;
        }
        let id = match self.identity(&mut || blocking("fingerprint", 2u64 << 20)) {
            Ok(id) => id,
            Err(e) => {
                refuse(&e, SessionError::Io, false);
                return 0;
            }
        };
        let limit = self.memory_limit();
        let floor = (self.opts.conversation_cache_min_free_mib.max(0) as u64) << 20;
        let floor_mib = self.opts.conversation_cache_min_free_mib;
        if save {
            if !self.live_ok || self.live.is_empty() {
                refuse("no complete session to save", SessionError::Invalid, false);
                return 0;
            }
            let lay = match self.layout() {
                Ok(l) => l,
                Err(e) => {
                    refuse(&e, SessionError::Io, false);
                    return 0;
                }
            };
            let mut sl = SessionSaveLive::default();
            let mut state = u64::MAX;
            if let Ok(z) = session_sizes(&lay) {
                let q = lay.qsa_alloc.max(0) as u64;
                let per = (z.tail + z.dead + z.block_pos) as u64;
                let (g, p) = (z.gdn as u64, z.ple as u64);
                if q == 0 || per <= (u64::MAX - g - p) / q {
                    state = g + p + q * per;
                }
            }
            sl.state_bytes = state;
            sl.tokens = self.live.len() as u64;
            sl.images = self.live_imgs.len() as u64;
            sl.kv_layers = lay.qsa_alloc.max(0) as u64 + 1;
            if self.opts.session_save_reclaim != 0 {
                let freed = session_save_reclaim(
                    &mut self.checks,
                    &mut self.conversations,
                    &sl,
                    floor,
                    || sample_host_memory(limit).map(|m| m.available),
                );
                if freed.bytes > 0 || freed.checkpoints > 0 || freed.parked > 0 {
                    if self.tail_ckpt_len >= 0
                        && !self
                            .checks
                            .iter()
                            .any(|c| c.ids.len() as i64 == self.tail_ckpt_len)
                    {
                        self.tail_ckpt_len = -1;
                    }
                    eprintln!(
                        "talus serve: save reclaimed {} checkpoints, {} parked, {} host bytes; checking RAM again",
                        freed.checkpoints, freed.parked, freed.bytes
                    );
                }
            }
            let admit =
                |need: u64| -> Result<(), String> {
                    let mem = sample_host_memory(limit);
                    if memory_admit(mem.map(|m| m.available), need, floor) {
                        return Ok(());
                    }
                    Err(format!(
                    "not enough RAM to save the session ({} MiB plus a floor of {} MiB needed, {})",
                    if need == u64::MAX { "unknown".to_string() } else { (need >> 20).to_string() },
                    floor_mib,
                    ram_note(&mem)
                ))
                };
            let deepest = file::session_deepest_checkpoint(&self.checks);
            if let Err(why) = admit(file::session_save_peak_bytes(deepest, &sl)) {
                refuse(&why, SessionError::Memory, false);
                return 0;
            }
            let disk_checks: Vec<Checkpoint> = deepest.cloned().into_iter().collect();
            let kept = disk_checks.len();
            let view = ConvView {
                ids: &self.live,
                images: &self.live_imgs,
                checkpoints: &disk_checks,
                cvec: self.cvec_cached,
            };
            blocking(
                "capture",
                if sl.state_bytes == u64::MAX {
                    0
                } else {
                    sl.state_bytes
                },
            );
            let (meta, mut sources) = match snapshot_sources(&view, &lay, &self.dev) {
                Ok(v) => v,
                Err(e) => {
                    refuse(&e, SessionError::Io, false);
                    return 0;
                }
            };
            let capture_ms = ms();
            let mut st = SessionStatus::default();
            let mut phase = |p: &str, b: u64| blocking(p, b);
            let opt = SessionWriteOptions {
                min_free_bytes: (self.opts.session_min_free_mib.max(0) as u64) << 20,
                durable: true,
                progress: Some(&mut moving),
                phase: Some(&mut phase),
            };
            let bytes =
                match file::session_file_write(&path, &meta, Some(&mut sources), &id, opt, &mut st)
                {
                    Ok(b) => b,
                    Err(e) => {
                        refuse(&e, st.error, st.published);
                        return 0;
                    }
                };
            if st.dir_flush_unsupported {
                eprintln!(
                    "talus serve: session saved to {path}; this filesystem cannot flush a folder, so the new name is not flushed"
                );
            }
            eprintln!(
                "talus serve: session saved {} tokens, {} of {} checkpoints, {} bytes to {} in {:.1} ms (state {:.1} ms)",
                self.live.len(),
                kept,
                self.checks.len(),
                bytes,
                path,
                ms(),
                capture_ms
            );
            out_line(&format!("SAVED {} {} {:.1}", self.live.len(), bytes, ms()));
        } else {
            let lay = match self.layout() {
                Ok(l) => l,
                Err(e) => {
                    refuse(&e, SessionError::Io, false);
                    return 0;
                }
            };
            let mut limits = match session_read_limits(
                &lay,
                self.opts.max_context.max(0) as u64,
                self.opts.prompt_cache.max(1) as u64,
            ) {
                Ok(l) => l,
                Err(e) => {
                    refuse(&e, SessionError::Io, false);
                    return 0;
                }
            };
            let mut admit_read = |need: u64| -> Result<(), String> {
                let mem = sample_host_memory(limit);
                if memory_admit(mem.map(|m| m.available), need, floor) {
                    return Ok(());
                }
                Err(format!(
                    "not enough RAM to read it ({} MiB plus a floor of {} MiB needed, {})",
                    need >> 20,
                    floor_mib,
                    ram_note(&mem)
                ))
            };
            limits.progress = Some(&mut moving);
            limits.admit = Some(&mut admit_read);
            let mut st = SessionStatus::default();
            let (image, bytes) = match file::session_file_read(&path, &id, &mut limits, &mut st) {
                Ok(v) => v,
                Err(e) => {
                    refuse(&e, st.error, false);
                    return 0;
                }
            };
            drop(limits);
            let read_ms = ms();
            blocking("validate", bytes);
            if let Err(e) = snapshot_validate(&image, &lay, Some(&lay.draft)) {
                refuse(&e, SessionError::Invalid, false);
                return 0;
            }
            if unsafe { (api.kvg_ensure)(self.ctx, image.live.ids.len() as i64 + 256) } == 0 {
                refuse(
                    "the K/V cannot grow to the saved conversation: no VRAM is left",
                    SessionError::Memory,
                    false,
                );
                return 0;
            }
            drop(self.conversations.take_reuse());
            self.live_ok = false;
            blocking("transfer", bytes);
            let lay = self.layout().unwrap_or(lay);
            let (o, e) = snapshot_restore(&image, &lay, &self.dev, Some(&lay.draft));
            if o != RestoreOutcome::Restored {
                eprintln!("talus serve: session restore {path}: transfer failed: {e}");
                out_line(&format!(
                    "FATAL restoring the session file failed after the device state was changed: {e}"
                ));
                return -1;
            }
            let super::SavedConversation {
                live,
                checkpoints,
                cvec,
                ..
            } = image;
            self.live = live.ids;
            self.live_imgs = live.imgs;
            self.checks = checkpoints;
            for c in &self.checks {
                self.check_clock = self.check_clock.max(c.used);
            }
            self.cvec_cached = cvec;
            self.live_ok = true;
            if unsafe { (api.take_nan_flush)(self.ctx) } != 0 {
                let n_parked = self.conversations.clear();
                eprintln!(
                    "talus serve: after non-finite logits (#879): the restored session replaces the live one; dropped {n_parked} parked conversation{}",
                    if n_parked == 1 { "" } else { "s" }
                );
            }
            eprintln!(
                "talus serve: session restored {} tokens, {} checkpoints, {} bytes from {} in {:.1} ms (read+check {:.1} ms)",
                self.live.len(),
                self.checks.len(),
                bytes,
                path,
                ms(),
                read_ms
            );
            out_line(&format!(
                "RESTORED {} {} {:.1}",
                self.live.len(),
                bytes,
                ms()
            ));
        }
        0
    }
}

fn atoi(s: &str) -> i64 {
    let t = s.trim_start();
    let (neg, d) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let digits: String = d.chars().take_while(|c| c.is_ascii_digit()).collect();
    let v: i64 = digits.parse().unwrap_or(0);
    if neg {
        -v
    } else {
        v
    }
}

/// Parses the `tk_qwen4exp_p5_session_inputs` text: `F\t<optional>\t<role>\t<path>` lines (the model inputs in
/// order), then the config: `S|I|D|U\t<key>\t<value>` (D: a double's bits in hex) and `W\t<name>\t<value>`
/// (the arithmetic switches in order).
pub fn parse_session_inputs(text: &str) -> Result<(Vec<SessionModelFile>, SessionConfig), String> {
    let mut files = Vec::new();
    let mut c = SessionConfig::default();
    let bad = |l: &str| format!("session identity: malformed input line '{l}'");
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.splitn(4, '\t').collect();
        match f[0] {
            "F" if f.len() == 4 => files.push(SessionModelFile {
                role: f[2].to_string(),
                path: f[3].to_string(),
                optional: f[1] == "1",
            }),
            "S" if f.len() >= 3 => {
                let v = line.splitn(3, '\t').nth(2).unwrap_or("").to_string();
                match f[1] {
                    "engine" => c.engine_version = v,
                    "backend" => c.backend = v,
                    "kv" => c.kv = v,
                    _ => return Err(bad(line)),
                }
            }
            "I" if f.len() >= 3 => {
                let v: i64 = f[2].parse().map_err(|_| bad(line))?;
                match f[1] {
                    "max_context" => c.max_context = v,
                    "kv_resident" => c.kv_resident = v,
                    "mtp_window" => c.mtp_window = v,
                    "kv_rot" => c.kv_rot = v != 0,
                    "rope.type" => c.rope.ty = v,
                    _ => return Err(bad(line)),
                }
            }
            "D" if f.len() >= 3 => {
                let v = f64::from_bits(u64::from_str_radix(f[2], 16).map_err(|_| bad(line))?);
                let r: &mut SessionRope = &mut c.rope;
                match f[1] {
                    "rope.freq_base" => r.freq_base = v,
                    "rope.factor" => r.factor = v,
                    "rope.freq_scale" => r.freq_scale = v,
                    "rope.orig_ctx" => r.orig_ctx = v,
                    "rope.ext_factor" => r.ext_factor = v,
                    "rope.attn_factor" => r.attn_factor = v,
                    "rope.beta_fast" => r.beta_fast = v,
                    "rope.beta_slow" => r.beta_slow = v,
                    _ => return Err(bad(line)),
                }
            }
            "U" if f.len() >= 3 && f[1] == "cvec" => {
                c.cvec = f[2].parse().map_err(|_| bad(line))?
            }
            "W" if f.len() >= 3 => c
                .switches
                .push((f[1].to_string(), f[2].parse().map_err(|_| bad(line))?)),
            _ => return Err(bad(line)),
        }
    }
    Ok((files, c))
}

// ---------------------------------------------------------------------------------------------------------------
// hooks
// ---------------------------------------------------------------------------------------------------------------

unsafe fn me<'a>(user: *mut std::ffi::c_void) -> &'a mut ConvServe {
    &mut *user.cast::<ConvServe>()
}

unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(p, n)
    }
}

/// A `tk_qwen4exp_p5_img_key_t` array as [`ImageKey`]s (null / empty: no pictures).
unsafe fn img_keys(imgs: *const P5ImgKey, n: usize) -> Vec<ImageKey> {
    slice(imgs, n)
        .iter()
        .map(|k| ImageKey {
            start: k.start,
            hash: k.hash,
        })
        .collect()
}

unsafe extern "C" fn hook_begin(
    user: *mut std::ffi::c_void,
    ids: *const i64,
    n: usize,
    req_cache: c_int,
    req_ckpt: c_int,
    req_pin: i64,
    want_cvec: c_int,
    out_resume: *mut i64,
    out_read_from: *mut i64,
    out_reread_to: *mut i64,
    out_resumed_checkpoint: *mut i64,
) -> c_int {
    let s = me(user);
    match s.begin(
        slice(ids, n),
        req_cache != 0,
        req_ckpt != 0,
        req_pin,
        want_cvec != 0,
    ) {
        Ok((resume, read_from, reread_to, resumed_checkpoint)) => {
            *out_resume = resume;
            *out_read_from = read_from;
            *out_reread_to = reread_to;
            *out_resumed_checkpoint = resumed_checkpoint;
            1
        }
        Err(()) => -1,
    }
}

unsafe extern "C" fn hook_pin(user: *mut std::ffi::c_void, len: i64) -> c_int {
    me(user).pin(len) as c_int
}

unsafe extern "C" fn hook_checkpoint(
    user: *mut std::ffi::c_void,
    ids: *const i64,
    n_ids: usize,
    len: i64,
    as_tail: c_int,
    why: *mut c_char,
    why_cap: usize,
) -> c_int {
    match me(user).checkpoint_at(slice(ids, n_ids), len, as_tail != 0) {
        Ok(()) => {
            if !why.is_null() && why_cap > 0 {
                *why = 0;
            }
            1
        }
        Err(w) => {
            if !why.is_null() && why_cap > 0 {
                let b = w.as_bytes();
                let n = b.len().min(why_cap - 1);
                std::ptr::copy_nonoverlapping(b.as_ptr(), why.cast::<u8>(), n);
                *why.add(n) = 0;
            }
            0
        }
    }
}

unsafe extern "C" fn hook_finish(
    user: *mut std::ffi::c_void,
    consumed: *const i32,
    n_consumed: usize,
    cur: *const i64,
    n_cur: usize,
    cancelled: c_int,
    nf_hit: c_int,
    req_ckpt: c_int,
    pp_exact: c_int,
    pp_reached: i64,
) {
    me(user).finish(
        slice(consumed, n_consumed),
        slice(cur, n_cur),
        cancelled != 0,
        nf_hit != 0,
        req_ckpt != 0,
        pp_exact != 0,
        pp_reached,
    );
}

unsafe extern "C" fn hook_session(user: *mut std::ffi::c_void, line: *const c_char) -> c_int {
    let l = if line.is_null() {
        String::new()
    } else {
        CStr::from_ptr(line).to_string_lossy().into_owned()
    };
    me(user).session_command(&l)
}

unsafe extern "C" fn hook_check_count(user: *mut std::ffi::c_void) -> usize {
    me(user).checks.len()
}

unsafe extern "C" fn hook_evict_idle(user: *mut std::ffi::c_void) {
    me(user).evict_idle();
}

// ---- qwen4exp-p5 batch slots (CPP_REMOVAL_PLAN Cut 2A) ----

unsafe extern "C" fn hook_slot_checkpoint(
    user: *mut std::ffi::c_void,
    lane: c_int,
    pf_ids: *const i64,
    n_pf: usize,
    imgs: *const P5ImgKey,
    n_imgs: usize,
    len: i64,
    as_tail: c_int,
    is_pin: c_int,
) -> c_int {
    match me(user).slot_checkpoint(
        lane,
        pf_ids,
        n_pf,
        imgs,
        n_imgs,
        len,
        as_tail != 0,
        is_pin != 0,
    ) {
        Ok(()) => 1,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("talus serve: slot checkpoint: {e}");
            }
            0
        }
    }
}

unsafe extern "C" fn hook_slot_park(
    user: *mut std::ffi::c_void,
    lane: c_int,
    ids: *const i32,
    n_ids: usize,
    imgs: *const P5ImgKey,
    n_imgs: usize,
    cvec: c_int,
    held: usize,
) -> c_int {
    match me(user).slot_park(lane, ids, n_ids, imgs, n_imgs, cvec != 0, held) {
        Ok(stored) => c_int::from(stored),
        Err(e) => {
            eprintln!("talus serve: slot park: {e}");
            0
        }
    }
}

unsafe extern "C" fn hook_slot_best(
    user: *mut std::ffi::c_void,
    ids: *const i64,
    n: usize,
    imgs: *const P5ImgKey,
    n_imgs: usize,
    want_cvec: c_int,
    out_tokens: *mut i64,
    out_index: *mut usize,
    out_live: *mut c_int,
) -> c_int {
    let m = me(user).slot_best(ids, n, imgs, n_imgs, want_cvec != 0);
    if !out_tokens.is_null() {
        *out_tokens = m.tokens;
    }
    if !out_index.is_null() {
        *out_index = m.index;
    }
    if !out_live.is_null() {
        *out_live = c_int::from(m.live);
    }
    c_int::from(m.tokens > 0)
}

unsafe extern "C" fn hook_slot_take(
    user: *mut std::ffi::c_void,
    index: usize,
) -> *mut std::ffi::c_void {
    me(user)
        .slot_take(index)
        .map_or(std::ptr::null_mut(), |p| p.cast())
}

unsafe extern "C" fn hook_slot_handle_tokens(
    user: *mut std::ffi::c_void,
    h: *mut std::ffi::c_void,
) -> i64 {
    me(user).slot_handle_tokens(h.cast())
}

unsafe extern "C" fn hook_slot_handle_bytes(
    user: *mut std::ffi::c_void,
    h: *mut std::ffi::c_void,
) -> usize {
    me(user).slot_handle_bytes(h.cast())
}

unsafe extern "C" fn hook_slot_restore(
    user: *mut std::ffi::c_void,
    h: *mut std::ffi::c_void,
    lane: c_int,
) -> c_int {
    me(user).slot_restore(h.cast(), lane)
}

unsafe extern "C" fn hook_slot_putback(user: *mut std::ffi::c_void, h: *mut std::ffi::c_void) {
    me(user).slot_putback(h.cast());
}

unsafe extern "C" fn hook_slot_restore_ckpt(
    user: *mut std::ffi::c_void,
    src_lane: c_int,
    len: i64,
    dst_lane: c_int,
) -> c_int {
    me(user).slot_restore_ckpt(src_lane, len, dst_lane)
}

unsafe extern "C" fn hook_slot_lane_reset(user: *mut std::ffi::c_void, lane: c_int) {
    me(user).slot_lane_reset(lane);
}

unsafe extern "C" fn hook_slot_state_drop(user: *mut std::ffi::c_void) -> usize {
    me(user).slot_state_drop()
}

unsafe extern "C" fn hook_slot_parked_bytes(user: *mut std::ffi::c_void) -> u64 {
    me(user).slot_parked_bytes()
}

unsafe extern "C" fn hook_slot_longest_tokens(user: *mut std::ffi::c_void) -> i64 {
    me(user).slot_longest_tokens()
}

// ---- Cut 2A commit 2: the begin_request cascade and the slot admission paths ----

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn hook_begin_slot(
    user: *mut std::ffi::c_void,
    ids: *const i64,
    n: usize,
    req_cache: c_int,
    req_ckpt: c_int,
    req_pin: i64,
    want_cvec: c_int,
    slot_tokens: i64,
    out_resume: *mut i64,
    out_from_live: *mut c_int,
    out_winner: *mut c_int,
    out_parked_tokens: *mut i64,
    out_parked_index: *mut usize,
    out_parked_live: *mut c_int,
    out_pin_sibling: *mut c_int,
    out_cache_enabled: *mut c_int,
) -> c_int {
    let (resume, from_live, winner, p_tokens, p_index, p_live, pin_sibling, cache_enabled) =
        me(user).begin_scan(
            slice(ids, n),
            req_cache != 0,
            req_ckpt != 0,
            req_pin,
            want_cvec != 0,
            slot_tokens,
        );
    if !out_resume.is_null() {
        *out_resume = resume;
    }
    if !out_from_live.is_null() {
        *out_from_live = c_int::from(from_live);
    }
    if !out_winner.is_null() {
        *out_winner = c_int::from(winner);
    }
    if !out_parked_tokens.is_null() {
        *out_parked_tokens = p_tokens;
    }
    if !out_parked_index.is_null() {
        *out_parked_index = p_index;
    }
    if !out_parked_live.is_null() {
        *out_parked_live = c_int::from(p_live);
    }
    if !out_pin_sibling.is_null() {
        *out_pin_sibling = c_int::from(pin_sibling);
    }
    if !out_cache_enabled.is_null() {
        *out_cache_enabled = c_int::from(cache_enabled);
    }
    1
}

unsafe extern "C" fn hook_slot_begin_restore(
    user: *mut std::ffi::c_void,
    h: *mut std::ffi::c_void,
    from_live: c_int,
) -> c_int {
    me(user).begin_restore_main(h.cast(), from_live != 0)
}

unsafe extern "C" fn hook_slot_begin_pre(
    user: *mut std::ffi::c_void,
    ids: *const i64,
    n: usize,
    resume: i64,
    want_cvec: c_int,
) {
    me(user).begin_pre(slice(ids, n), resume, want_cvec != 0);
}

unsafe extern "C" fn hook_slot_begin_post(
    user: *mut std::ffi::c_void,
    resume: i64,
    from_live: c_int,
    out_reread_to: *mut i64,
) -> c_int {
    match me(user).begin_post(resume, from_live != 0) {
        Some(reread_to) => {
            if !out_reread_to.is_null() {
                *out_reread_to = reread_to;
            }
            1
        }
        None => -1,
    }
}

unsafe extern "C" fn hook_slot_park_main(user: *mut std::ffi::c_void, held: usize) -> c_int {
    match me(user).park_outgoing(held) {
        Ok(()) => 1,
        Err(e) => {
            out_line(&format!("ERR {e}"));
            -1
        }
    }
}

unsafe extern "C" fn hook_slot_main_drop(user: *mut std::ffi::c_void) {
    me(user).main_drop();
}

unsafe extern "C" fn hook_slot_handle_meta(
    user: *mut std::ffi::c_void,
    h: *mut std::ffi::c_void,
    buf: *mut i64,
    cap: usize,
) -> i64 {
    me(user).handle_meta(h.cast(), buf, cap)
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn hook_slot_chain_select(
    user: *mut std::ffi::c_void,
    lane: c_int,
    src_lane: c_int,
    mode: c_int,
    len: i64,
    ref_ids: *const i64,
    n_ref: usize,
    ref_imgs: *const P5ImgKey,
    n_ref_imgs: usize,
    stamp_len: i64,
) -> c_int {
    me(user).chain_select(
        lane,
        src_lane,
        mode,
        len,
        slice(ref_ids, n_ref),
        &img_keys(ref_imgs, n_ref_imgs),
        stamp_len,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn hook_slot_chain_trim(
    user: *mut std::ffi::c_void,
    lane: c_int,
    resume: i64,
    ids: *const i64,
    n_ids: usize,
    imgs: *const P5ImgKey,
    n_imgs: usize,
) -> c_int {
    me(user).chain_trim(lane, resume, slice(ids, n_ids), &img_keys(imgs, n_imgs))
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn hook_slot_store_prebuilt(
    user: *mut std::ffi::c_void,
    lane: c_int,
    pf_ids: *const i64,
    n_pf: usize,
    imgs: *const P5ImgKey,
    n_imgs: usize,
    pos: i64,
    as_tail: c_int,
    gdn: *const u8,
    gdn_n: usize,
    ple: *const u8,
    ple_n: usize,
    tails: *const u8,
    tails_n: usize,
    dead: *const u8,
    dead_n: usize,
    bpos: *const u8,
    bpos_n: usize,
) -> c_int {
    c_int::from(me(user).store_prebuilt_lane(
        lane,
        pf_ids,
        n_pf,
        imgs,
        n_imgs,
        pos,
        as_tail != 0,
        gdn,
        gdn_n,
        ple,
        ple_n,
        tails,
        tails_n,
        dead,
        dead_n,
        bpos,
        bpos_n,
    ))
}

/// The hook table (its `user` is set by the caller to the boxed [`ConvServe`]).
pub fn hooks_for(_s: &mut ConvServe) -> P5Hooks {
    P5Hooks {
        user: std::ptr::null_mut(),
        begin: hook_begin,
        pin: hook_pin,
        checkpoint: hook_checkpoint,
        finish: hook_finish,
        session: hook_session,
        check_count: hook_check_count,
        evict_idle: hook_evict_idle,
        slot_checkpoint: hook_slot_checkpoint,
        slot_park: hook_slot_park,
        slot_best: hook_slot_best,
        slot_take: hook_slot_take,
        slot_handle_tokens: hook_slot_handle_tokens,
        slot_handle_bytes: hook_slot_handle_bytes,
        slot_restore: hook_slot_restore,
        slot_putback: hook_slot_putback,
        slot_restore_ckpt: hook_slot_restore_ckpt,
        slot_lane_reset: hook_slot_lane_reset,
        slot_state_drop: hook_slot_state_drop,
        slot_parked_bytes: hook_slot_parked_bytes,
        slot_longest_tokens: hook_slot_longest_tokens,
        begin_slot: hook_begin_slot,
        slot_begin_restore: hook_slot_begin_restore,
        slot_begin_pre: hook_slot_begin_pre,
        slot_begin_post: hook_slot_begin_post,
        slot_park_main: hook_slot_park_main,
        slot_main_drop: hook_slot_main_drop,
        slot_handle_meta: hook_slot_handle_meta,
        slot_chain_select: hook_slot_chain_select,
        slot_chain_trim: hook_slot_chain_trim,
        slot_store_prebuilt: hook_slot_store_prebuilt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_inputs_parse() {
        let t = "F\t0\tnative shard 0\t/m/a.gguf\nF\t1\tpack native_experts.txt\t/p/native_experts.txt\n\
                 S\tengine\t0.1.50\nS\tbackend\thip\nS\tkv\tint8\nI\tmax_context\t40000\nI\tkv_resident\t0\n\
                 I\tmtp_window\t8192\nI\tkv_rot\t0\nI\trope.type\t2\nD\trope.freq_base\t40c3880000000000\n\
                 U\tcvec\t0\nW\tno_ple\t0\nW\tvision\t0\n";
        let (f, c) = parse_session_inputs(t).unwrap();
        assert_eq!(f.len(), 2);
        assert!(f[1].optional);
        assert_eq!(c.backend, "hip");
        assert_eq!(c.rope.freq_base, 10000.0);
        assert_eq!(
            c.switches,
            vec![("no_ple".to_string(), 0), ("vision".to_string(), 0)]
        );
        assert!(parse_session_inputs("X\tfoo\n").is_err());
    }

    #[test]
    fn atoi_matches_c() {
        assert_eq!(atoi("1"), 1);
        assert_eq!(atoi(" 12x"), 12);
        assert_eq!(atoi("x"), 0);
        assert_eq!(atoi("-3"), -3);
    }
}
