//! `qwen4exp::batch` - Rust's view of the C++ batch machinery (CPP_REMOVAL_PLAN Cut 3C step 1b).
//!
//! Today the batch decode windows run in C++ (`generate.cpp`'s `batch_step`, over `BatchState::bs[]`); this module
//! is the first Rust piece of their port. It reads the live slot table through two entry points the engine exports
//! (`tk_qwen4exp_batch_state`, `tk_qwen4exp_bslot_facts`) and every field access goes through an offset the RUNNING
//! build supplied, so a layout change on either side cannot silently desync - the view simply reports what C++ says
//! `BSlot` looks like. When `batch.rs` later takes ownership (step 1's end state), these readers are replaced by the
//! owned tables; until then they are the parity oracle for the port.
//!
//! The vector reads assume libstdc++'s `std::vector` layout ({_M_start, _M_finish, _M_end_of_storage}) - the same
//! assumption every Rust reader of C++ containers in this workspace already lives under.

use std::ffi::{c_char, c_double, c_int, c_void};
use std::sync::OnceLock;

use crate::qwen4exp::ffi::load_sym_from;
use crate::qwen4exp::verify_mtp::{SamplerParams, TkP4SlotDraftReq};

/// Mirrors the C++ `tk_qwen4exp_bslot_facts_t` (generate.cpp): one `sizeof`, the draft array's length, and every
/// offset the typed readers below use. 54 x i64 = 432 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BslotFacts {
    pub sizeof_bslot: i64,
    pub k_verify_max_t: i64,
    pub off_active: i64,
    pub off_stop: i64,
    pub off_x: i64,
    pub off_draft: i64,
    pub off_n_drafts: i64,
    pub off_draft_ready: i64,
    pub off_p: i64,
    pub off_produced: i64,
    pub off_max_new: i64,
    pub off_drafts_offered: i64,
    pub off_drafts_accepted: i64,
    pub off_ids: i64,
    pub off_cached: i64,
    pub off_cvec: i64,
    pub off_used: i64,
    pub off_bs: i64,
    pub off_next_slot: i64, // BatchState::next_slot: the batch window's rotation cursor
    pub off_tainted: i64,   // BSlot::tainted
    pub off_pf_ignore_eos: i64, // BSlot::pf_ignore_eos
    pub off_in_prompt_read: i64, // BatchState::in_prompt_read
    // step 2f: the BSlot prefill-state family (the finish-pair port's read/write surface)
    pub off_prefilling: i64,
    pub off_pf_exact_end: i64,
    pub off_pf_head_from_r: i64, // C++ BSlot::pf_head_from_R
    pub off_pf_tail_saved: i64,
    pub off_partial: i64,
    pub off_partial_from0: i64,
    pub off_pf_req_pin: i64,
    pub off_pf_req_short_read: i64,
    pub off_pf_max_new: i64,
    pub off_pf_n: i64,
    pub off_pf_resume: i64,
    pub off_pf_read_from: i64,
    pub off_pf_read_at: i64,
    pub off_pf_reached: i64,
    pub off_pf_turn_at: i64,
    pub off_pf_root_at: i64,
    pub off_pf_message_at: i64,
    pub off_pf_pin_at: i64,
    pub off_pf_next_check: i64,
    pub off_pf_tail_ckpt_len: i64,
    pub off_pf_ms: i64,
    pub off_pf_vms: i64,
    pub off_pf_vprep: i64,
    // step 2f-B2: the finish transcription's vector objects + req_ckpt bool
    pub off_pf_req_ckpt: i64,
    pub off_imgs: i64,
    pub off_pf_final_r: i64, // C++ BSlot::pf_final_R
    pub off_pf_ids: i64,
    pub off_pf_live: i64,
    pub off_pf_cuts: i64,
    pub off_pf_imgs: i64,
    pub off_pf_img_rows: i64,
    pub off_pf_row_ptr: i64,
    // step 2f-B5a: the checks-chain surface the slot_prefill_begin port reads/writes
    pub off_checks: i64, // C++ BSlot::checks: a std::vector<ConvCheckpoint> object
    pub ckpt_stride: i64, // sizeof(ConvCheckpoint)
    pub off_ckpt_imgs: i64, // offsetof(ConversationCheckpoint, imgs); ids sits at 0
    // step 2f-B5b: the two remaining begin-write fields
    pub off_pf_want_cvec: i64,
    pub off_pf_req_cache: i64,
}

const _: () = {
    assert!(std::mem::size_of::<BslotFacts>() == 472);
};

type BatchStateFn = unsafe extern "C" fn() -> *mut c_void;
type FactsFn = unsafe extern "C" fn(*mut BslotFacts) -> c_int;

/// A read-only typed view of the engine's `BatchState`. Not `Send`/`Sync`: it borrows the engine's frame and is
/// meant to be opened, read and dropped on one thread while the loop is running.
pub struct BatchView {
    facts: BslotFacts,
    state: *const u8,
}

// SAFETY: see the module docs - the view borrows C++ memory that outlives every reader call here.
unsafe impl Send for BatchView {}
unsafe impl Sync for BatchView {}

/// One slot's `std::vector<int32_t>` as libstdc++ lays it out: three pointers.
#[repr(C)]
struct VecI32 {
    start: *const i32,
    finish: *const i32,
    _end_of_storage: *const i32,
}

impl BatchView {
    /// Resolve both entry points from the kernels library and snapshot the facts. `Ok(None)`: the symbols are
    /// present but the engine has not reached its batch region yet (zeroed facts / null handle) - normal before
    /// `qwen4exp_engine_main` runs. `Err`: a symbol is missing (an older library build).
    pub unsafe fn open(handle: *mut c_void) -> Result<Option<BatchView>, String> {
        let f_state: BatchStateFn = load_sym_from(handle, "tk_qwen4exp_batch_state")?;
        let f_facts: FactsFn = load_sym_from(handle, "tk_qwen4exp_bslot_facts")?;
        let mut facts = BslotFacts::default();
        if f_facts(&mut facts) == 0 || facts.sizeof_bslot <= 0 {
            return Ok(None);
        }
        let state = f_state();
        if state.is_null() {
            return Ok(None);
        }
        Ok(Some(BatchView {
            facts,
            state: state as *const u8,
        }))
    }

    fn read_i32(&self, slot: *const u8, off: i64) -> i32 {
        unsafe { (slot.add(off as usize) as *const i32).read_unaligned() }
    }
    fn read_i64(&self, slot: *const u8, off: i64) -> i64 {
        unsafe { (slot.add(off as usize) as *const i64).read_unaligned() }
    }
    fn read_bool(&self, slot: *const u8, off: i64) -> bool {
        unsafe { slot.add(off as usize).read_unaligned() != 0 }
    }

    /// `bs`'s data pointer and slot count (the vector's start/finish over `sizeof_bslot`).
    pub fn n_slots(&self) -> usize {
        let v = unsafe { &*(self.state.add(self.facts.off_bs as usize) as *const VecI32_slot) };
        self.count_of(v.start, v.finish)
    }

    fn count_of<T>(&self, start: *const T, finish: *const T) -> usize {
        if start.is_null() || finish.is_null() || (finish as *const u8) < (start as *const u8) {
            return 0;
        }
        let bytes = unsafe { (finish as *const u8).offset_from(start as *const u8) } as usize;
        bytes / self.facts.sizeof_bslot.max(1) as usize
    }

    fn slot_ptr(&self, i: usize) -> Option<*const u8> {
        let v = unsafe { &*(self.state.add(self.facts.off_bs as usize) as *const VecI32_slot) };
        if v.start.is_null() || i >= self.count_of(v.start, v.finish) {
            return None;
        }
        Some(unsafe { (v.start as *const u8).add(i * self.facts.sizeof_bslot as usize) })
    }

    pub fn slot_active(&self, i: usize) -> bool {
        self.slot_ptr(i)
            .is_some_and(|s| self.read_bool(s, self.facts.off_active))
    }
    pub fn slot_x(&self, i: usize) -> i32 {
        self.slot_ptr(i)
            .map_or(0, |s| self.read_i32(s, self.facts.off_x))
    }
    pub fn slot_p(&self, i: usize) -> i64 {
        self.slot_ptr(i)
            .map_or(0, |s| self.read_i64(s, self.facts.off_p))
    }
    pub fn slot_produced(&self, i: usize) -> i64 {
        self.slot_ptr(i)
            .map_or(0, |s| self.read_i64(s, self.facts.off_produced))
    }
    pub fn slot_max_new(&self, i: usize) -> i64 {
        self.slot_ptr(i)
            .map_or(0, |s| self.read_i64(s, self.facts.off_max_new))
    }
    pub fn slot_n_drafts(&self, i: usize) -> i32 {
        self.slot_ptr(i)
            .map_or(0, |s| self.read_i32(s, self.facts.off_n_drafts))
    }
    pub fn slot_draft_ready(&self, i: usize) -> bool {
        self.slot_ptr(i)
            .is_some_and(|s| self.read_bool(s, self.facts.off_draft_ready))
    }
    /// The slot's token log, copied out (the engine keeps appending while a window runs).
    pub fn slot_ids(&self, i: usize) -> Vec<i32> {
        let Some(s) = self.slot_ptr(i) else {
            return Vec::new();
        };
        let v = unsafe { &*(s.add(self.facts.off_ids as usize) as *const VecI32) };
        if v.start.is_null() || v.finish.is_null() {
            return Vec::new();
        }
        let n = unsafe { v.finish.offset_from(v.start) } as usize;
        unsafe { std::slice::from_raw_parts(v.start, n) }.to_vec()
    }

    // ---- step 2f: raw offset access over a slot row - the finish-pair port names its fields through the facts
    // table, so one accessor per width serves the whole pf_* family without per-field boilerplate.

    pub fn slot_read_bool_at(&self, i: usize, off: i64) -> bool {
        self.slot_ptr(i).is_some_and(|s| self.read_bool(s, off))
    }
    pub fn slot_write_bool_at(&self, i: usize, off: i64, v: bool) {
        self.w_bool(i, off, v);
    }
    pub fn slot_read_i64_at(&self, i: usize, off: i64) -> i64 {
        self.slot_ptr(i).map_or(0, |s| self.read_i64(s, off))
    }
    pub fn slot_write_i64_at(&self, i: usize, off: i64, v: i64) {
        if let Some(s) = self.slot_mut(i) {
            // SAFETY: offsets come from the running build's offsetof table; the engine owns the memory.
            unsafe { s.add(off as usize).cast::<i64>().write_unaligned(v) };
        }
    }
    fn read_f64(&self, slot: *const u8, off: i64) -> f64 {
        unsafe { (slot.add(off as usize) as *const f64).read_unaligned() }
    }
    pub fn slot_read_f64_at(&self, i: usize, off: i64) -> f64 {
        self.slot_ptr(i).map_or(0.0, |s| self.read_f64(s, off))
    }
    pub fn slot_write_f64_at(&self, i: usize, off: i64, v: f64) {
        if let Some(s) = self.slot_mut(i) {
            // SAFETY: as above.
            unsafe { s.add(off as usize).cast::<f64>().write_unaligned(v) };
        }
    }

    /// Empties a slot's `std::vector<T>` in place (finish := start; capacity kept). Only for element types with
    /// trivial destructors - no destructor runs, so nothing the engine owns is freed twice. Non-trivial members
    /// (`checks`, `end_ckpt`) go through the clear_slot forwarder instead.
    pub unsafe fn slot_vec_clear(&self, i: usize, off: i64) {
        if let Some(s) = self.slot_mut(i) {
            // SAFETY: the caller passes an offset to a live std::vector object inside the row; start/finish are
            // plain pointers, and finish := start is exactly what clear() does for trivial elements.
            let v = &mut *(s.add(off as usize) as *mut VecI32);
            v.finish = v.start;
        }
    }

    /// The facts table behind the view (the offset names the transcription reads).
    pub fn facts(&self) -> &BslotFacts {
        &self.facts
    }

    /// A slot row's mutable base (the draft array / n_drafts out pointers live inside it). None when OOB.
    pub fn slot_row_mut(&self, i: usize) -> Option<*mut u8> {
        self.slot_ptr(i).map(|p| p as *mut u8)
    }

    fn w_i32_at(&self, i: usize, off: i64, v: i32) {
        if let Some(s) = self.slot_mut(i) {
            // SAFETY: offsets come from the running build's offsetof table; the engine owns the memory.
            unsafe { s.add(off as usize).cast::<i32>().write_unaligned(v) };
        }
    }
    pub fn slot_write_i32_at(&self, i: usize, off: i64, v: i32) {
        self.w_i32_at(i, off, v);
    }

    /// A slot vector object's live byte span (finish - start; 0 when empty or null). Element counts follow by
    /// dividing by the element width the caller knows.
    pub fn slot_vec_bytes_at(&self, i: usize, off: i64) -> i64 {
        let Some(s) = self.slot_ptr(i) else { return 0 };
        // SAFETY: the offset names a live std::vector object inside the row (three pointers, libstdc++ layout).
        let v = unsafe { &*(s.add(off as usize) as *const VecI32) };
        if v.start.is_null()
            || v.finish.is_null()
            || (v.finish as *const u8) < (v.start as *const u8)
        {
            return 0;
        }
        (unsafe { (v.finish as *const u8).offset_from(v.start as *const u8) }) as i64
    }

    /// Element `idx` of a slot's `std::vector<int64_t>` (pf_ids). Out-of-range reads zero - the engine only asks
    /// for indices it wrote.
    pub fn slot_vec_i64_at(&self, i: usize, off: i64, idx: i64) -> i64 {
        let Some(s) = self.slot_ptr(i) else { return 0 };
        // SAFETY: the offset names a live std::vector<int64_t> object; idx is the caller's own index.
        unsafe {
            let v = &*(s.add(off as usize) as *const VecI32);
            if v.start.is_null()
                || idx < 0
                || (idx as usize) * 8 >= self.slot_vec_bytes_at(i, off) as usize
            {
                return 0;
            }
            (v.start as *const i64).add(idx as usize).read_unaligned()
        }
    }

    /// A slot's `std::vector<int32_t>` as (ptr, len) - the pointer stays valid while the engine holds the vector.
    /// A slot's `std::vector<int64_t>` (or an ImgKey-pair view of `std::vector<ImgKey>`) as (ptr, len-in-i64s) -
    /// the pointer stays valid while the engine holds the vector.
    pub fn slot_vec_i64(&self, i: usize, off: i64) -> (*const i64, i64) {
        let Some(s) = self.slot_ptr(i) else {
            return (std::ptr::null(), 0);
        };
        // SAFETY: as slot_vec_i32; the caller sizes any slice from len.
        unsafe {
            let v = &*(s.add(off as usize) as *const VecI32);
            if v.start.is_null() || v.finish.is_null() {
                return (std::ptr::null(), 0);
            }
            let bytes = (v.finish as *const u8).offset_from(v.start as *const u8) as i64;
            (v.start as *const i64, bytes / 8)
        }
    }

    pub fn slot_vec_i32(&self, i: usize, off: i64) -> (*const i32, i64) {
        let Some(s) = self.slot_ptr(i) else {
            return (std::ptr::null(), 0);
        };
        // SAFETY: as slot_vec_f32; the caller sizes any slice from len.
        unsafe {
            let v = &*(s.add(off as usize) as *const VecI32);
            if v.start.is_null() || v.finish.is_null() {
                return (std::ptr::null(), 0);
            }
            let bytes = (v.finish as *const u8).offset_from(v.start as *const u8) as i64;
            (v.start as *const i32, bytes / 4)
        }
    }

    /// A slot's `std::vector<float>` as (ptr, len) - the pointer stays valid while the engine holds the vector
    /// (the finish path uploads within the same call).
    pub fn slot_vec_f32(&self, i: usize, off: i64) -> (*const f32, i64) {
        let Some(s) = self.slot_ptr(i) else {
            return (std::ptr::null(), 0);
        };
        // SAFETY: as slot_vec_i64_at; the caller sizes any slice from len.
        unsafe {
            let v = &*(s.add(off as usize) as *const VecI32);
            if v.start.is_null() || v.finish.is_null() {
                return (std::ptr::null(), 0);
            }
            let bytes = (v.finish as *const u8).offset_from(v.start as *const u8) as i64;
            (v.start as *const f32, bytes / 4)
        }
    }

    // ---- step 1e: the writes the ported orchestrator makes through the same offsets ----------------

    fn slot_mut(&self, i: usize) -> Option<*mut u8> {
        self.slot_ptr(i).map(|p| p as *mut u8)
    }
    fn w_bool(&self, i: usize, off: i64, v: bool) {
        if let Some(s) = self.slot_mut(i) {
            // SAFETY: offsets come from the running build's offsetof table; the engine owns the memory.
            unsafe { s.add(off as usize).write_unaligned(v as u8) };
        }
    }
    fn w_i32(&self, i: usize, off: i64, v: i32) {
        if let Some(s) = self.slot_mut(i) {
            // SAFETY: as above.
            unsafe { s.add(off as usize).cast::<i32>().write_unaligned(v) };
        }
    }
    fn w_i64(&self, i: usize, off: i64, v: i64) {
        if let Some(s) = self.slot_mut(i) {
            // SAFETY: as above.
            unsafe { s.add(off as usize).cast::<i64>().write_unaligned(v) };
        }
    }

    pub fn set_active(&self, i: usize, v: bool) {
        self.w_bool(i, self.facts.off_active, v);
    }
    pub fn set_cached(&self, i: usize, v: bool) {
        self.w_bool(i, self.facts.off_cached, v);
    }
    pub fn set_draft_ready(&self, i: usize, v: bool) {
        self.w_bool(i, self.facts.off_draft_ready, v);
    }
    pub fn set_x(&self, i: usize, v: i32) {
        self.w_i32(i, self.facts.off_x, v);
    }
    pub fn add_p(&self, i: usize, d: i64) {
        let cur = self.slot_p(i);
        self.w_i64(i, self.facts.off_p, cur + d);
    }
    pub fn inc_produced(&self, i: usize) {
        let cur = self.slot_produced(i);
        self.w_i64(i, self.facts.off_produced, cur + 1);
    }
    pub fn add_drafts_offered(&self, i: usize, d: i64) {
        let cur = self
            .slot_ptr(i)
            .map_or(0, |s| self.read_i64(s, self.facts.off_drafts_offered));
        self.w_i64(i, self.facts.off_drafts_offered, cur + d);
    }
    pub fn add_drafts_accepted(&self, i: usize, d: i64) {
        let cur = self
            .slot_ptr(i)
            .map_or(0, |s| self.read_i64(s, self.facts.off_drafts_accepted));
        self.w_i64(i, self.facts.off_drafts_accepted, cur + d);
    }
    pub fn set_used(&self, i: usize, v: i64) {
        self.w_i64(i, self.facts.off_used, v);
    }
    pub fn slot_drafts_accepted(&self, i: usize) -> i64 {
        self.slot_ptr(i)
            .map_or(0, |s| self.read_i64(s, self.facts.off_drafts_accepted))
    }
    pub fn slot_drafts_offered(&self, i: usize) -> i64 {
        self.slot_ptr(i)
            .map_or(0, |s| self.read_i64(s, self.facts.off_drafts_offered))
    }
    pub fn slot_tainted(&self, i: usize) -> bool {
        self.slot_ptr(i)
            .is_some_and(|s| self.read_bool(s, self.facts.off_tainted))
    }
    pub fn slot_pf_ignore_eos(&self, i: usize) -> bool {
        self.slot_ptr(i)
            .is_some_and(|s| self.read_bool(s, self.facts.off_pf_ignore_eos))
    }

    pub fn slot_stop(&self, i: usize) -> bool {
        self.slot_ptr(i)
            .is_some_and(|s| self.read_bool(s, self.facts.off_stop))
    }

    /// The slot's draft array (`k_verify_max_t` entries) and its `n_drafts` field, as raw pointers for the
    /// MTP forwarders (the engine owns the memory; the orchestrator writes through them inside one window).
    pub fn slot_draft_ptr(&self, i: usize) -> Option<*mut i32> {
        // SAFETY: the offset comes from the running build; the engine owns the memory.
        unsafe {
            self.slot_mut(i)
                .map(|s| s.add(self.facts.off_draft as usize).cast::<i32>())
        }
    }
    pub fn slot_n_drafts_ptr(&self, i: usize) -> Option<*mut i32> {
        // SAFETY: as above.
        unsafe {
            self.slot_mut(i)
                .map(|s| s.add(self.facts.off_n_drafts as usize).cast::<i32>())
        }
    }

    // BatchState-level scalars (the rotation cursor and the prompt-read flag), through their facts offsets.
    pub fn next_slot(&self) -> usize {
        // SAFETY: the offset comes from the running build; the state pointer is live for the loop.
        unsafe {
            (self
                .state
                .add(self.facts.off_next_slot as usize)
                .cast::<u64>())
            .read_unaligned() as usize
        }
    }
    pub fn set_next_slot(&self, v: usize) {
        // SAFETY: as above.
        unsafe {
            ((self.state.add(self.facts.off_next_slot as usize)) as *mut u64)
                .write_unaligned(v as u64)
        };
    }
    pub fn in_prompt_read(&self) -> bool {
        // SAFETY: as above.
        unsafe {
            self.state
                .add(self.facts.off_in_prompt_read as usize)
                .read_unaligned()
                != 0
        }
    }

    /// One-line status for the startup banner.
    pub fn describe(&self) -> String {
        format!(
            "BSlot view live ({} slots, sizeof {}, draft depth {})",
            self.n_slots(),
            self.facts.sizeof_bslot,
            self.facts.k_verify_max_t
        )
    }
}

/// The `bs` member is a `std::vector<BSlot>`; its pointers are read as opaque addresses.
#[repr(C)]
struct VecI32_slot {
    start: *const u8,
    finish: *const u8,
    _end_of_storage: *const u8,
}

/// Startup check for `engine.rs`: resolves the symbols and reports what the view will see. Never fails the engine
/// on a pending (pre-`qwen4exp_engine_main`) state - only a missing symbol is an error.
pub fn view_status(handle: *mut c_void) -> Result<String, String> {
    // SAFETY: read-only dlsym + snapshot; the engine's frame outlives the call.
    match unsafe { BatchView::open(handle) }? {
        Some(v) => Ok(v.describe()),
        None => Ok("symbols present; the batch region is not live yet".to_string()),
    }
}

/// Mirrors the C++ `tk_qwen4exp_batch_dev_t`: the batch window's device context (Cut 3C step 1c/1d).
/// 6 x 8 = 48 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchDev {
    pub ver: *mut c_void,           // strata::core::Verifier*
    pub slot_mtp: *mut *mut c_void, // one MtpDrafter* per slot
    pub slot_mtp_rows: *mut *mut c_void,
    pub r_stride: i64,       // an R row's width in floats (g.hc * g.n_embd)
    pub d_hist: *mut c_void, // the penalty-history device buffer (null when MTP is off)
    pub slot_sessions: *mut *mut c_void, // bslot_ss[0][b] as an opaque SessionState* per slot
    pub win_pool_fn: *mut c_void, // strata::core::PoolMultiFn the windows run with
    pub win_pool_user: *mut c_void, // its user pointer
    pub main_session: *mut c_void, // step 2g-a: the MAIN SessionState* (begin_request's pool ops)
}

const _: () = {
    assert!(std::mem::size_of::<BatchDev>() == 72);
};

/// Mirrors `tk_qwen4exp_batch_drive_stats_t`: the expert-drive + adaptive-tier counters the timing line reads.
/// 7 x i64, 3 x i32 (+4 pad), ptr = 80 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchDriveStats {
    pub multi_misses: i64,
    pub cache_hits: i64,
    pub pcie_experts: i64,
    pub multi_entries: i64,
    pub offload_entries: i64,
    pub a_rounds: i64,
    pub a_swapped: i64,
    pub usage_empty: i32,
    pub failed: i32,
    pub ajob_on: i32,
    pub fail: *const std::ffi::c_char,
}

const _: () = {
    assert!(std::mem::size_of::<BatchDriveStats>() == 80);
};

/// Mirrors `tk_qwen4exp_batch_stage_stat_t`: one stage's device + host wait/pool ms. 24 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchStageStat {
    pub dev: i32,
    pub ms_wait: f64,
    pub ms_pool: f64,
}

const _: () = {
    assert!(std::mem::size_of::<BatchStageStat>() == 24);
};

/// Mirrors `tk_qwen4exp_batch_rreq_stats_t`: per-request baseline & timing counters for `finish_request` (step 2m-a).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchRreqStats {
    pub ds0_wait: f64,
    pub ds0_pool: f64,
    pub ds0_host: f64,
    pub ds0_plan: f64,
    pub ds0_actq: f64,
    pub ds0_jobs: f64,
    pub ds0_run: f64,
    pub dt_run: f64,
    pub dt_commit: f64,
    pub dt_draft: f64,
    pub dt_adapt_wait: f64,
    pub dt_adapt_join: f64,
    pub ver_ms_host: f64,
    pub ds0_misses: i64,
    pub ds0_entries: i64,
    pub ds0_hits: i64,
    pub ds0_pcie: i64,
    pub dt_sw0: i64,
    pub decode_hits0: i64,
    pub ram0: i64,
    pub files0: i64,
    pub decode_look0: i64,
    pub offload0: i64,
    pub dec_t: i64,
    pub admit_max_new: i64,
    pub adapt_nswaps: i64,
    pub file_bytes0: u64,
    pub last_out_tok: i32,
    pub req_ignore_eos: i32,
    pub cvec_cached: i32,
    pub kv_mode_ram: i32,
    pub qsa_miss: u64,
    pub qsa_look: u64,
    pub qsa_over: i32,
    pub pad_: i32,
}

const _: () = {
    assert!(std::mem::size_of::<BatchRreqStats>() == 256);
};

/// Mirrors `tk_qwen4exp_batch_src_stats_t`: expert-source counters & I/O stats for `finish_request` (step 2m-a).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchSrcStats {
    pub ram_reads: i64,
    pub file_reads: i64,
    pub exchanges: i64,
    pub file_read_bytes: u64,
    pub resident_bytes: u64,
    pub ic_cached_bytes: u64,
    pub ic_uncached_bytes: u64,
    pub ic_pf_read_blobs: u64,
    pub ic_pread_bytes: u64,
    pub ic_pf_used: u64,
    pub ic_pf_unused: u64,
    pub ic_pf_resident_skips: u64,
    pub ic_pf_dropped: u64,
    pub ic_crit_us: u64,
    pub ic_crit_n: u64,
    pub complement_ready: i32,
    pub gguf_mode: i32,
    pub io_stats: i32,
    pub io_prefetch: i32,
    pub src_is_local: i32,
    pub pad_: i32,
}

const _: () = {
    assert!(std::mem::size_of::<BatchSrcStats>() == 144);
};

/// Mirrors `tk_qwen4exp_batch_config_t`: the run's fixed batch config (step 1e). Field order is load-bearing:
/// i64, ptr, i64, f64, i64, i32 (+4 pad), i64, i64, 6 x i32 = 88 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchConfig {
    pub max_context: i64,
    pub eos_ptr: *const i64,
    pub eos_n: i64,
    pub spec_min_p: f64,
    pub mtp_max_t: i64,
    pub spec: i32,
    pub prompt_cache: i64,
    pub adapt_every: i64,
    pub batch_mtp: i32,
    pub dflash_batch_max_c: i32,
    pub k_verify_max_t_base: i32,
    pub k_penalty_window_cap: i32, // the penalty-history clamp (serve's kPenaltyWindowCap)
    pub n_layers: i32,             // g.n_layers, for the per-layer-window timing line
    pub k_verify_max_t: i32,       // sizes the process-lifetime penalty-history staging buffer
}

const _: () = {
    assert!(std::mem::size_of::<BatchConfig>() == 88);
};

/// `strata::core::PoolMultiFn` (verify.hpp): the pool-admission callback a window calls per layer. Rust supplies
/// its own trampoline; C++ just passes it through to `Verifier::run_slot_rows`.
pub type PoolMultiFn = Option<
    unsafe extern "C" fn(
        user: *mut c_void,
        x_f: *const f32,
        ids: *const i32,
        n_tok: i64,
        k: i64,
        out: *mut f32,
        layer: i64,
    ),
>;

type DevFn = unsafe extern "C" fn(*mut BatchDev);
type RunSlotRowsFn = unsafe extern "C" fn(
    rows: *const i32,
    s_len: c_int,
    tokens: *const i32,
    pos: *const i64,
    pool_fn: PoolMultiFn,
    user: *mut c_void,
    out: *mut i32,
    err: *mut c_char,
    cap: usize,
) -> c_int;
type CommitSlotsFn = unsafe extern "C" fn(err: *mut c_char, cap: usize) -> c_int;
type CommitPrefixesFn =
    unsafe extern "C" fn(keep: *const i32, err: *mut c_char, cap: usize) -> c_int;
type NonfiniteFn = unsafe extern "C" fn(t: c_int) -> c_int;
type FinalRFn = unsafe extern "C" fn() -> *const f32;
type CopyRFn = unsafe extern "C" fn(slot: c_int, src_row_off: i64, n_rows: c_int) -> c_int;
type SetMaxDraftsFn = unsafe extern "C" fn(slot: c_int, k: c_int) -> c_int;
type DraftFn = unsafe extern "C" fn(
    slot: c_int,
    t_len: c_int,
    tokens: *const i32,
    p: i64,
    a: c_int,
    drafts: *mut i32,
    min_p: f32,
    n_drafts_out: *mut i32,
    err: *mut c_char,
    cap: usize,
) -> c_int;

type WaitCommitFn = unsafe extern "C" fn(err: *mut c_char, cap: usize) -> c_int;
type SetHistoryFn = unsafe extern "C" fn(dev_hist: *const i32, n: c_int) -> c_int;
type SlotSamplingFn = unsafe extern "C" fn(slot: c_int, out: *mut c_void, cap: usize) -> c_int;
type VerMsFn = unsafe extern "C" fn(out_wait: *mut f64, out_pool: *mut f64);
type SlotCoupledFn = unsafe extern "C" fn(slot: c_int) -> c_int;
type ProgressBusyFn = unsafe extern "C" fn(set: c_int) -> c_int;
type SetNanFlushFn = unsafe extern "C" fn();
type UploadHistFn = unsafe extern "C" fn(host: *const i32, count: usize) -> c_int;
type TakePreEventFn = unsafe extern "C" fn() -> *mut c_void;
type SetWaitEventFn = unsafe extern "C" fn(ev: *mut c_void);
type SyncDecEventFn = unsafe extern "C" fn() -> c_int;
type DraftSlotsFn = unsafe extern "C" fn(
    reqs: *const TkP4SlotDraftReq,
    n: c_int,
    err: *mut c_char,
    cap: usize,
) -> c_int;
type ApplyPendingFn = unsafe extern "C" fn(sync: c_int);
type AdaptTickFn = unsafe extern "C" fn() -> c_int;
type AdaptStartFn = unsafe extern "C" fn();
type AdaptJoinFn = unsafe extern "C" fn() -> c_int;
type PendingCountFn = unsafe extern "C" fn() -> i64;
type DriveStatsFn = unsafe extern "C" fn(out: *mut BatchDriveStats);
type PoolReserveFn = unsafe extern "C" fn(session: *const c_void, cells: i64, keep: c_int) -> c_int;
type PoolReleaseFn = unsafe extern "C" fn(session: *const c_void);
type SessionMaxCellsFn = unsafe extern "C" fn(session: *const c_void) -> i64;
type PostSubmitFn =
    unsafe extern "C" fn(fn_ptr: Option<unsafe extern "C" fn(*mut c_void)>, user: *mut c_void);
type PostWaitFn = unsafe extern "C" fn();
type PoolReportFn = unsafe extern "C" fn();
type StageStatsFn = unsafe extern "C" fn(out: *mut BatchStageStat, cap: c_int) -> c_int;
type StageProfileFn = unsafe extern "C" fn(k: c_int, buf: *mut c_char, cap: usize) -> c_int;

type ConfigFn = unsafe extern "C" fn(out: *mut BatchConfig);
type MaxTFn = unsafe extern "C" fn() -> c_int;
type DriveResetFn = unsafe extern "C" fn();
type ClearSlotFn = unsafe extern "C" fn(slot: c_int, mode: c_int) -> c_int;
type UsedBumpFn = unsafe extern "C" fn() -> i64;
type PushIdFn = unsafe extern "C" fn(slot: c_int, tok: i32);
type SlotMsFn = unsafe extern "C" fn(slot: c_int) -> f64;
// step 2c: the serve window glue's primitives (verify_mtp.rs dispatches the p4 hook codes natively over these)
type AovFn = unsafe extern "C" fn() -> c_int;
type AovStateFn = unsafe extern "C" fn(out: *mut c_int);
type AovFlipFn = unsafe extern "C" fn();
type PendingAgeFn = unsafe extern "C" fn() -> i64;
type KvgStateFn = unsafe extern "C" fn(out: *mut i64);
type KvgGrowFn = unsafe extern "C" fn(cells: i64) -> c_int;
type KvReserveServeFn = unsafe extern "C" fn(upto: i64) -> c_int;
type KvTotalFn = unsafe extern "C" fn() -> i64;
type TwMarkFn = unsafe extern "C" fn(which: c_int);
type AdaptSpawnFn = unsafe extern "C" fn();
type RreqAddFn = unsafe extern "C" fn(which: c_int, ms: f64);
type DraftDoneAccFn = unsafe extern "C" fn(t: c_int, last_tok: i32);
type CommitDoneAccFn = unsafe extern "C" fn();
type NfMarkFn = unsafe extern "C" fn();
type TraceWhatFn = unsafe extern "C" fn(what: *const c_char, a: i64, b: i64);
// step 2d: the trivial serve mutators
type SetBusyFullFn = unsafe extern "C" fn(busy: c_int);
type SetDecodeShareFn = unsafe extern "C" fn(share: f64);
type GetDecodeShareFn = unsafe extern "C" fn() -> f64;
type SetAdmitFullFn = unsafe extern "C" fn(slot: c_int, max_new: i64) -> c_int;
// step 2f-B: the finish-pair surface
type PenaltyHistoryFn = unsafe extern "C" fn(slot: c_int, x: c_int, hist_n: c_int) -> c_int;
type SampleHostFn = unsafe extern "C" fn(
    logits: *const f32,
    sp: *const c_void,
    pos: i64,
    out_tok: *mut c_int,
    err: *mut c_char,
    cap: usize,
) -> c_int;
type UploadFinalRFn = unsafe extern "C" fn(row: c_int, data: *const f32) -> c_int;
type RunHeadFn = unsafe extern "C" fn(
    sp: *const c_void,
    pos: i64,
    out_tok: *mut c_int,
    nf: *mut c_int,
    err: *mut c_char,
    cap: usize,
) -> c_int;
type VocabFn = unsafe extern "C" fn() -> i64;
type EndCkptViewFn = unsafe extern "C" fn(slot: c_int, out: *mut i64) -> c_int;
type EndCkptBuildFn =
    unsafe extern "C" fn(slot: c_int, out_tok: c_int, greedy: c_int, row: i64) -> c_int;
type IdsTakePfLiveFn = unsafe extern "C" fn(slot: c_int);
type T0ResetFn = unsafe extern "C" fn(slot: c_int);
type ImgsSetFn = unsafe extern "C" fn(slot: c_int, l: i64);
// step 2f-B2: the finish transcription's last three pieces
type SetSlotSamplingFn = unsafe extern "C" fn(slot: c_int, sp: *const c_void) -> c_int;
type PfLivePushFn = unsafe extern "C" fn(slot: c_int, x: c_int);
// step 2f-B4: batch_mu exposure for the transcribed cancel
type MuLockFn = unsafe extern "C" fn();
type MuUnlockFn = unsafe extern "C" fn();
type MtpPrefillFn = unsafe extern "C" fn(
    slot: c_int,
    r_rows: *const f32,
    nxt: *const c_int,
    n: i64,
    cell: i64,
    err: *mut c_char,
    cap: usize,
) -> c_int;
// ---- step 2f-B5a: the slot_prefill_begin port's op surface.
type ChecksLenFn = unsafe extern "C" fn(slot: c_int) -> i64;
type ChecksViewFn = unsafe extern "C" fn(slot: c_int, idx: c_int, out: *mut i64) -> c_int;
type ChecksTransferFn = unsafe extern "C" fn(dst: c_int, src: c_int, mode: c_int) -> c_int;
type ChecksPushFn =
    unsafe extern "C" fn(dst: c_int, src: c_int, idx: c_int, from_main: c_int) -> c_int;
type ChecksSetKeepFn = unsafe extern "C" fn(slot: c_int, idxs: *const i64, n: c_int) -> c_int;
type ChecksTakeMetaFn = unsafe extern "C" fn(slot: c_int, meta: *const i64, len: i64) -> c_int;
type MainScanFn = unsafe extern "C" fn(
    ids: *const i64,
    n: i64,
    keys: *const i64,
    n_keys: c_int,
    want_cvec: c_int,
    out: *mut i64,
) -> c_int;
type MropeUploadFn = unsafe extern "C" fn(slot: c_int, mrope: *const i32, cells: i64) -> c_int;
type MropeIdentityResetFn = unsafe extern "C" fn(slot: c_int) -> c_int;
type NanSweepFn = unsafe extern "C" fn();
type PoolShrinkFn = unsafe extern "C" fn(slot: c_int, cells: i64);
type ZeroSlotFn = unsafe extern "C" fn(slot: c_int);
type CopyIdsToSlotFn =
    unsafe extern "C" fn(src: c_int, dst: c_int, ids: *const i32, n: i64) -> c_int;
type CopyLiveToSlotFn = unsafe extern "C" fn(dst: c_int, cells: i64) -> c_int;
type QsaCopyFn = unsafe extern "C" fn(src: c_int, dst: c_int, n: i64, from_main: c_int) -> c_int;
type MtpAdoptFn = unsafe extern "C" fn(
    src: c_int,
    dst: c_int,
    rows: i64,
    from_main: c_int,
    stub_guard: c_int,
) -> c_int;
type MtpKvRestoreFn = unsafe extern "C" fn(slot: c_int, n: i64);
type MtpSetPromptLenFn = unsafe extern "C" fn(slot: c_int, n: i64);
// step 2f-B5b
type BgFlushFn = unsafe extern "C" fn(sync: c_int);
type ParkCachedFn = unsafe extern "C" fn(slot: c_int, held: i64);
type CvecLoadedFn = unsafe extern "C" fn() -> c_int;
type PoolActiveFn = unsafe extern "C" fn() -> c_int;
type RestoreEcFn = unsafe extern "C" fn(dst: c_int, src: c_int) -> c_int;
type EndCkptMoveFn = unsafe extern "C" fn(dst: c_int, src: c_int);
#[allow(clippy::too_many_arguments)]
type BeginFinalizeFn = unsafe extern "C" fn(
    slot: c_int,
    mn: i64,
    n: i64,
    resume: i64,
    pin_at: i64,
    want_cvec: c_int,
    req_ignore_eos: c_int,
    req_cache: c_int,
    req_ckpt: c_int,
    req_pin: i64,
    req_short_read: i64,
    preserve_checks: c_int,
    preserve_ec: c_int,
    preserve_tail: c_int,
    ids: *const i64,
    imgs_pairs: *const i64,
    n_imgs: i64,
) -> c_int;
// step 2g-a: the begin_request op surface (main-session side).
type CvecSetFn = unsafe extern "C" fn(on: c_int);
type MtpSetDraftSamplingFn = unsafe extern "C" fn(sp: *const c_void);
type VerSetLogitBiasFn =
    unsafe extern "C" fn(b: *const f32, n: i64, err: *mut c_char, cap: usize) -> c_int;
type VerSetSamplingFn = unsafe extern "C" fn(sp: *const c_void) -> c_int;
type HistApplyFn = unsafe extern "C" fn(hist_n: i64);
type SoloCkptViewFn = unsafe extern "C" fn(out: *mut i64) -> c_int;
type SoloCkptRestoreFn = unsafe extern "C" fn() -> c_int;
type SoloCkptResetFn = unsafe extern "C" fn();
type ChecksClearMainFn = unsafe extern "C" fn();
type ChecksPushSlotFn = unsafe extern "C" fn(src: c_int, idx: c_int) -> c_int;
type ChecksBumpUsedFn = unsafe extern "C" fn(match_len: i64) -> i64;
#[allow(clippy::too_many_arguments)]
type ChecksTrimMainFn = unsafe extern "C" fn(
    resume: i64,
    ids: *const i32,
    n_ids: i64,
    imgs_pairs: *const i64,
    n_imgs: i64,
);
#[allow(clippy::too_many_arguments)]
type MainLiveSetFn = unsafe extern "C" fn(
    ids: *const i32,
    n_ids: i64,
    imgs_pairs: *const i64,
    n_imgs: i64,
    live_ok: c_int,
    cvec_cached: c_int,
);
type MainStateGetFn = unsafe extern "C" fn(out: *mut i64) -> c_int;
type CopyFromSlotFn =
    unsafe extern "C" fn(src: c_int, ck_idx: c_int, err: *mut c_char, cap: usize) -> c_int;
type CheckpointsCarryMainFn = unsafe extern "C" fn(src: c_int);
type SlotSupersedesFn = unsafe extern "C" fn(src: c_int, ck_idx: c_int) -> c_int;
type ReportLiveFn = unsafe extern "C" fn();
type PinCheckpointFn = unsafe extern "C" fn(l: i64) -> c_int;
type SetRequestStateFn =
    unsafe extern "C" fn(n: i64, from: i64, reached: i64, next_check: i64, tail_saved: c_int);
type ResumeLineFn = unsafe extern "C" fn(resume: i64, read_from: i64);
type AuxCpusApplyFn = unsafe extern "C" fn(aux_raw: c_int);
type PcieSetFn = unsafe extern "C" fn(frac: f64) -> i64;
type KvgTrimFn = unsafe extern "C" fn(need: i64, hold: i64) -> c_int;
type KvQuiesceFn = unsafe extern "C" fn();
type PoolShrinkMainFn = unsafe extern "C" fn(cells: i64);
// step 2g-a remainder: the begin_request head/mirror folds.
type BeginHeadFn = unsafe extern "C" fn(out: *mut i64) -> c_int;
type HeadAliasRebuildFn = unsafe extern "C" fn() -> c_int;
type NanSweepBeginRequestFn = unsafe extern "C" fn();
type ChecksTakeMetaMainFn =
    unsafe extern "C" fn(meta: *const i64, len: i64, out_cvec: *mut i64) -> c_int;
type CvecMirrorSwitchFn = unsafe extern "C" fn(want: c_int);
type MainLiveOkClearFn = unsafe extern "C" fn();
type MainCvecSetFn = unsafe extern "C" fn(v: c_int);
type AdmitSlotGetFn = unsafe extern "C" fn() -> i64;
type ChecksLenMainFn = unsafe extern "C" fn() -> i64;
type CurAssignFn = unsafe extern "C" fn(*const i64, usize) -> c_int;
// step 2i-a: the slot_prefill_step gap surface.
type SlotChunkTrampFn =
    unsafe extern "C" fn(*mut c_void, *const f32, i64, i64, c_double, *mut c_char, usize) -> c_int;
type SlotRunBatchFn = unsafe extern "C" fn(
    c_int,
    i64,
    i64,
    c_int,
    f64,
    Option<SlotChunkTrampFn>,
    *mut c_void,
    *mut c_char,
    usize,
    *mut c_int,
) -> c_int;
type SlotDraftKvFn = unsafe extern "C" fn(
    c_int,
    *const f32,
    *const i32,
    i64,
    i64,
    *mut c_char,
    usize,
    *mut *const c_char,
) -> c_int;
type SlotFinalRCaptureFn = unsafe extern "C" fn(c_int, *const f32, i64, i64) -> c_int;
type SlotPlePrevFn = unsafe extern "C" fn(c_int, i32, i32);
type SlotProgressFn = unsafe extern "C" fn(c_int, i64, i64);
// step 2i-b surface.
type SlotMropePrepareFn = unsafe extern "C" fn(c_int) -> c_int;
type SlotPicScanFn = unsafe extern "C" fn(c_int, i64, i64) -> c_int;
type SlotMarkFailedFn = unsafe extern "C" fn(c_int);
type VerHeadSamplingFn = unsafe extern "C" fn(c_int);
type SlotWinResetFn = unsafe extern "C" fn();
type SlotWinFailedFn = unsafe extern "C" fn(*mut c_char, usize) -> c_int;
// step 2m-a: serve_finish_request surface.
type RreqStatsFn = unsafe extern "C" fn(*mut BatchRreqStats);
type SrcStatsFn = unsafe extern "C" fn(*mut BatchSrcStats);
type MoveLiveToSlotFn = unsafe extern "C" fn(c_int, c_int, *mut c_char, usize) -> c_int;
type AdmitSlotInitFn = unsafe extern "C" fn(c_int, i64, i32, i64, c_int, c_int, *const i32, usize);
type AdmitSlotClearFn = unsafe extern "C" fn();
// step 2n: solo prefill_finish, take_prefill_head, and on_exit save_profile.
type PrefillFinishNowFn = unsafe extern "C" fn(*mut c_char, usize) -> c_int;
type TakePrefillHeadFn = unsafe extern "C" fn(*mut i32, *mut c_int) -> c_int;
type SaveProfileFn = unsafe extern "C" fn(*const c_char);
// step 2o: solo prefill_segment routed through BatchOps.
type PrefillSegmentFn = unsafe extern "C" fn(i64, i64, c_int, *mut c_int, *mut c_int) -> c_int;
// step 2h-a: the pre_command preamble surface.
type PreAdaptTickDrainFn = unsafe extern "C" fn() -> c_int;
type EvictAllIdleNowFn = unsafe extern "C" fn();
type VramCommandRunFn =
    unsafe extern "C" fn(cmd: *const c_char, err_out: *mut c_char, cap: usize) -> c_int;
type ProfileSavePeriodicFn = unsafe extern "C" fn();
type LowVramWarningFn = unsafe extern "C" fn();
type PreResetStateFn = unsafe extern "C" fn();
type DraftFirstFn = unsafe extern "C" fn(
    slot: c_int,
    r_rows: *const f32,
    token: c_int,
    cell: i64,
    drafts: *mut c_int,
    min_p: f32,
    n_drafts_out: *mut c_int,
    err: *mut c_char,
    cap: usize,
) -> c_int;

/// The batch window's call surface: the eight `tk_qwen4exp_batch_*` forwarders generate.cpp exports for the
/// ported orchestrator. Like `BatchView`, opened/resolved on one thread while the loop runs; `Err` only on a
/// missing symbol - a zeroed `dev.ver` just means the engine has not reached its batch region yet.
pub struct BatchOps {
    f_dev: DevFn,
    f_run_slot_rows: RunSlotRowsFn,
    f_commit_slots: CommitSlotsFn,
    f_commit_prefixes: CommitPrefixesFn,
    f_nonfinite: NonfiniteFn,
    f_final_r: FinalRFn,
    f_copy_r: CopyRFn,
    f_set_max_drafts: SetMaxDraftsFn,
    f_draft: DraftFn,
    // step 1d: the rest of the orchestrator's surface
    f_wait_commit: WaitCommitFn,
    f_set_history: SetHistoryFn,
    f_slot_sampling: SlotSamplingFn,
    f_ver_ms: VerMsFn,
    f_slot_coupled: SlotCoupledFn,
    f_progress_busy: ProgressBusyFn,
    f_set_nan_flush: SetNanFlushFn,
    f_upload_hist: UploadHistFn,
    f_take_pre_event: TakePreEventFn,
    f_set_wait_event: SetWaitEventFn,
    f_sync_dec_event: SyncDecEventFn,
    f_draft_slots: DraftSlotsFn,
    f_apply_pending: ApplyPendingFn,
    f_adapt_tick: AdaptTickFn,
    f_adapt_start: AdaptStartFn,
    f_adapt_join: AdaptJoinFn,
    f_pending_count: PendingCountFn,
    f_drive_stats: DriveStatsFn,
    f_pool_reserve: PoolReserveFn,
    f_pool_release: PoolReleaseFn,
    f_session_max_cells: SessionMaxCellsFn,
    f_post_submit: PostSubmitFn,
    f_post_wait: PostWaitFn,
    f_pool_report: PoolReportFn,
    f_stage_stats: StageStatsFn,
    f_stage_profile: StageProfileFn,
    // step 1e
    f_config: ConfigFn,
    f_max_t: MaxTFn,
    f_drive_reset: DriveResetFn,
    f_clear_slot: ClearSlotFn,
    f_used_bump: UsedBumpFn,
    f_push_id: PushIdFn,
    f_slot_ms: SlotMsFn,
    // step 2c: the serve window glue's primitives
    f_aov: AovFn,
    f_aov_state: AovStateFn,
    f_aov_flip: AovFlipFn,
    f_aflipped: AovFn,
    f_pending_age: PendingAgeFn,
    f_kvg_state: KvgStateFn,
    f_kvg_grow: KvgGrowFn,
    f_kv_reserve_serve: KvReserveServeFn,
    f_kv_total: KvTotalFn,
    f_tw_mark: TwMarkFn,
    f_adapt_spawn: AdaptSpawnFn,
    f_rreq_add: RreqAddFn,
    f_draft_done_acc: DraftDoneAccFn,
    f_commit_done_acc: CommitDoneAccFn,
    f_nf_mark: NfMarkFn,
    f_trace_what: TraceWhatFn,
    // step 2d: the trivial serve mutators
    f_set_busy_full: SetBusyFullFn,
    f_set_decode_share: SetDecodeShareFn,
    f_get_decode_share: GetDecodeShareFn,
    f_set_admit_full: SetAdmitFullFn,
    // step 2f-B: the finish-pair surface
    f_penalty_history: PenaltyHistoryFn,
    f_sample_host: SampleHostFn,
    f_upload_final_r: UploadFinalRFn,
    f_run_head: RunHeadFn,
    f_vocab: VocabFn,
    f_end_ckpt_view: EndCkptViewFn,
    f_end_ckpt_build: EndCkptBuildFn,
    f_ids_take_pf_live: IdsTakePfLiveFn,
    f_t0_reset: T0ResetFn,
    f_imgs_set: ImgsSetFn,
    // step 2f-B2
    f_set_slot_sampling: SetSlotSamplingFn,
    f_pf_live_push: PfLivePushFn,
    f_mu_lock: MuLockFn,
    f_mu_unlock: MuUnlockFn,
    f_draft_first: DraftFirstFn,
    // step 2f-B3
    f_mtp_prefill: MtpPrefillFn,
    // step 2f-B5a
    f_checks_len: ChecksLenFn,
    f_checks_view: ChecksViewFn,
    f_checks_transfer: ChecksTransferFn,
    f_checks_push: ChecksPushFn,
    f_checks_set_keep: ChecksSetKeepFn,
    f_checks_take_meta: ChecksTakeMetaFn,
    f_main_scan: MainScanFn,
    f_mrope_upload: MropeUploadFn,
    f_mrope_identity_reset: MropeIdentityResetFn,
    f_nan_sweep: NanSweepFn,
    f_pool_shrink: PoolShrinkFn,
    f_zero_slot: ZeroSlotFn,
    f_copy_ids_to_slot: CopyIdsToSlotFn,
    f_copy_live_to_slot: CopyLiveToSlotFn,
    f_qsa_copy: QsaCopyFn,
    f_mtp_adopt: MtpAdoptFn,
    f_mtp_kv_restore: MtpKvRestoreFn,
    f_mtp_set_prompt_len: MtpSetPromptLenFn,
    // step 2g-a: the begin_request op surface.
    f_cvec_set: CvecSetFn,
    f_mtp_set_draft_sampling: MtpSetDraftSamplingFn,
    f_ver_set_logit_bias: VerSetLogitBiasFn,
    f_ver_set_sampling: VerSetSamplingFn,
    f_hist_apply: HistApplyFn,
    f_solo_ckpt_view: SoloCkptViewFn,
    f_solo_ckpt_restore: SoloCkptRestoreFn,
    f_solo_ckpt_reset: SoloCkptResetFn,
    f_checks_clear_main: ChecksClearMainFn,
    f_checks_push_slot: ChecksPushSlotFn,
    f_checks_bump_used: ChecksBumpUsedFn,
    f_checks_trim_main: ChecksTrimMainFn,
    f_main_live_set: MainLiveSetFn,
    f_main_state_get: MainStateGetFn,
    f_copy_from_slot: CopyFromSlotFn,
    f_checkpoints_carry_main: CheckpointsCarryMainFn,
    f_slot_supersedes: SlotSupersedesFn,
    f_report_live: ReportLiveFn,
    f_pin_checkpoint: PinCheckpointFn,
    f_set_request_state: SetRequestStateFn,
    f_resume_line: ResumeLineFn,
    f_aux_cpus_apply: AuxCpusApplyFn,
    f_pcie_set: PcieSetFn,
    f_kvg_trim: KvgTrimFn,
    f_kv_quiesce: KvQuiesceFn,
    f_pool_shrink_main: PoolShrinkMainFn,
    // step 2g-a remainder.
    f_begin_head: BeginHeadFn,
    f_head_alias_rebuild: HeadAliasRebuildFn,
    f_nan_sweep_begin_request: NanSweepBeginRequestFn,
    f_checks_take_meta_main: ChecksTakeMetaMainFn,
    f_cvec_mirror_switch: CvecMirrorSwitchFn,
    f_main_live_ok_clear: MainLiveOkClearFn,
    f_main_cvec_set: MainCvecSetFn,
    f_admit_slot_get: AdmitSlotGetFn,
    f_checks_len_main: ChecksLenMainFn,
    f_cur_assign: CurAssignFn,
    // step 2i-a.
    f_slot_run_batch: SlotRunBatchFn,
    f_slot_draft_kv: SlotDraftKvFn,
    f_slot_final_r_capture: SlotFinalRCaptureFn,
    f_slot_ple_prev: SlotPlePrevFn,
    f_slot_progress: SlotProgressFn,
    // step 2i-b.
    f_slot_mrope_prepare: SlotMropePrepareFn,
    f_slot_pic_scan: SlotPicScanFn,
    f_slot_mark_failed: SlotMarkFailedFn,
    f_ver_head_sampling: VerHeadSamplingFn,
    f_slot_win_reset: SlotWinResetFn,
    f_slot_win_failed: SlotWinFailedFn,
    // step 2m-a.
    f_rreq_stats: RreqStatsFn,
    f_src_stats: SrcStatsFn,
    f_move_live_to_slot: MoveLiveToSlotFn,
    f_admit_slot_init: AdmitSlotInitFn,
    f_admit_slot_clear: AdmitSlotClearFn,
    // step 2n.
    f_prefill_finish_now: PrefillFinishNowFn,
    f_take_prefill_head: TakePrefillHeadFn,
    f_save_profile: SaveProfileFn,
    // step 2o.
    f_prefill_segment: PrefillSegmentFn,
    // step 2h-a.
    f_pre_adapt_tick_drain: PreAdaptTickDrainFn,
    f_evict_all_idle_now: EvictAllIdleNowFn,
    f_vram_command_run: VramCommandRunFn,
    f_profile_save_periodic: ProfileSavePeriodicFn,
    f_low_vram_warning: LowVramWarningFn,
    f_pre_reset_state: PreResetStateFn,
    // step 2f-B5b
    f_bg_flush: BgFlushFn,
    f_park_cached: ParkCachedFn,
    f_cvec_loaded: CvecLoadedFn,
    f_pool_active: PoolActiveFn,
    f_restore_ec: RestoreEcFn,
    f_end_ckpt_move: EndCkptMoveFn,
    f_begin_finalize: BeginFinalizeFn,
}

// SAFETY: the ops borrow C++ function pointers and a context snapshot valid for the serve loop's life.
unsafe impl Send for BatchOps {}
unsafe impl Sync for BatchOps {}

fn q3c_err(buf: &[u8]) -> String {
    let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..n as usize]).into_owned()
}

impl BatchOps {
    pub unsafe fn open(handle: *mut c_void) -> Result<Option<BatchOps>, String> {
        let f_dev: DevFn = load_sym_from(handle, "tk_qwen4exp_batch_dev")?;
        let ops = BatchOps {
            f_dev,
            f_run_slot_rows: load_sym_from(handle, "tk_qwen4exp_batch_run_slot_rows")?,
            f_commit_slots: load_sym_from(handle, "tk_qwen4exp_batch_commit_slots")?,
            f_commit_prefixes: load_sym_from(handle, "tk_qwen4exp_batch_commit_prefixes")?,
            f_nonfinite: load_sym_from(handle, "tk_qwen4exp_batch_nonfinite")?,
            f_final_r: load_sym_from(handle, "tk_qwen4exp_batch_final_r")?,
            f_copy_r: load_sym_from(handle, "tk_qwen4exp_batch_copy_r")?,
            f_set_max_drafts: load_sym_from(handle, "tk_qwen4exp_batch_set_max_drafts")?,
            f_draft: load_sym_from(handle, "tk_qwen4exp_batch_draft")?,
            f_wait_commit: load_sym_from(handle, "tk_qwen4exp_batch_wait_commit")?,
            f_set_history: load_sym_from(handle, "tk_qwen4exp_batch_set_history")?,
            f_slot_sampling: load_sym_from(handle, "tk_qwen4exp_batch_slot_sampling")?,
            f_ver_ms: load_sym_from(handle, "tk_qwen4exp_batch_ver_ms")?,
            f_slot_coupled: load_sym_from(handle, "tk_qwen4exp_batch_slot_coupled")?,
            f_progress_busy: load_sym_from(handle, "tk_qwen4exp_batch_progress_busy")?,
            f_set_nan_flush: load_sym_from(handle, "tk_qwen4exp_batch_set_nan_flush")?,
            f_upload_hist: load_sym_from(handle, "tk_qwen4exp_batch_upload_hist")?,
            f_take_pre_event: load_sym_from(handle, "tk_qwen4exp_batch_take_pre_event")?,
            f_set_wait_event: load_sym_from(handle, "tk_qwen4exp_batch_set_wait_event")?,
            f_sync_dec_event: load_sym_from(handle, "tk_qwen4exp_batch_sync_dec_event")?,
            f_draft_slots: load_sym_from(handle, "tk_qwen4exp_batch_draft_slots")?,
            f_apply_pending: load_sym_from(handle, "tk_qwen4exp_batch_apply_pending")?,
            f_adapt_tick: load_sym_from(handle, "tk_qwen4exp_batch_adapt_tick")?,
            f_adapt_start: load_sym_from(handle, "tk_qwen4exp_batch_adapt_start")?,
            f_adapt_join: load_sym_from(handle, "tk_qwen4exp_batch_adapt_join")?,
            f_pending_count: load_sym_from(handle, "tk_qwen4exp_batch_pending_count")?,
            f_drive_stats: load_sym_from(handle, "tk_qwen4exp_batch_drive_stats")?,
            f_pool_reserve: load_sym_from(handle, "tk_qwen4exp_batch_pool_reserve")?,
            f_pool_release: load_sym_from(handle, "tk_qwen4exp_batch_pool_release")?,
            f_session_max_cells: load_sym_from(handle, "tk_qwen4exp_batch_session_max_cells")?,
            f_post_submit: load_sym_from(handle, "tk_qwen4exp_batch_post_submit")?,
            f_post_wait: load_sym_from(handle, "tk_qwen4exp_batch_post_wait")?,
            f_pool_report: load_sym_from(handle, "tk_qwen4exp_batch_pool_report")?,
            f_stage_stats: load_sym_from(handle, "tk_qwen4exp_batch_stage_stats")?,
            f_stage_profile: load_sym_from(handle, "tk_qwen4exp_batch_stage_profile")?,
            f_config: load_sym_from(handle, "tk_qwen4exp_batch_config")?,
            f_max_t: load_sym_from(handle, "tk_qwen4exp_batch_max_t")?,
            f_drive_reset: load_sym_from(handle, "tk_qwen4exp_batch_drive_reset")?,
            f_clear_slot: load_sym_from(handle, "tk_qwen4exp_batch_clear_slot")?,
            f_used_bump: load_sym_from(handle, "tk_qwen4exp_batch_used_bump")?,
            f_push_id: load_sym_from(handle, "tk_qwen4exp_batch_push_id")?,
            f_slot_ms: load_sym_from(handle, "tk_qwen4exp_batch_slot_ms")?,
            f_aov: load_sym_from(handle, "tk_qwen4exp_batch_aov")?,
            f_aov_state: load_sym_from(handle, "tk_qwen4exp_batch_aov_state")?,
            f_aov_flip: load_sym_from(handle, "tk_qwen4exp_batch_aov_flip")?,
            f_aflipped: load_sym_from(handle, "tk_qwen4exp_batch_aflipped")?,
            f_pending_age: load_sym_from(handle, "tk_qwen4exp_batch_pending_age")?,
            f_kvg_state: load_sym_from(handle, "tk_qwen4exp_batch_kvg_state")?,
            f_kvg_grow: load_sym_from(handle, "tk_qwen4exp_batch_kvg_grow")?,
            f_kv_reserve_serve: load_sym_from(handle, "tk_qwen4exp_batch_kv_reserve_serve")?,
            f_kv_total: load_sym_from(handle, "tk_qwen4exp_batch_kv_total")?,
            f_tw_mark: load_sym_from(handle, "tk_qwen4exp_batch_tw_mark")?,
            f_adapt_spawn: load_sym_from(handle, "tk_qwen4exp_batch_adapt_spawn")?,
            f_rreq_add: load_sym_from(handle, "tk_qwen4exp_batch_rreq_add")?,
            f_draft_done_acc: load_sym_from(handle, "tk_qwen4exp_batch_draft_done_acc")?,
            f_commit_done_acc: load_sym_from(handle, "tk_qwen4exp_batch_commit_done_acc")?,
            f_nf_mark: load_sym_from(handle, "tk_qwen4exp_batch_nf_mark")?,
            f_trace_what: load_sym_from(handle, "tk_qwen4exp_batch_trace_what")?,
            f_set_busy_full: load_sym_from(handle, "tk_qwen4exp_batch_set_busy_full")?,
            f_set_decode_share: load_sym_from(handle, "tk_qwen4exp_batch_set_decode_share")?,
            f_get_decode_share: load_sym_from(handle, "tk_qwen4exp_batch_get_decode_share")?,
            f_set_admit_full: load_sym_from(handle, "tk_qwen4exp_batch_set_admit_full")?,
            f_penalty_history: load_sym_from(handle, "tk_qwen4exp_batch_penalty_history")?,
            f_sample_host: load_sym_from(handle, "tk_qwen4exp_batch_sample_host")?,
            f_upload_final_r: load_sym_from(handle, "tk_qwen4exp_batch_upload_final_r")?,
            f_run_head: load_sym_from(handle, "tk_qwen4exp_batch_run_head")?,
            f_vocab: load_sym_from(handle, "tk_qwen4exp_batch_vocab")?,
            f_end_ckpt_view: load_sym_from(handle, "tk_qwen4exp_batch_end_ckpt_view")?,
            f_end_ckpt_build: load_sym_from(handle, "tk_qwen4exp_batch_end_ckpt_build")?,
            f_ids_take_pf_live: load_sym_from(handle, "tk_qwen4exp_batch_ids_take_pf_live")?,
            f_t0_reset: load_sym_from(handle, "tk_qwen4exp_batch_t0_reset")?,
            f_imgs_set: load_sym_from(handle, "tk_qwen4exp_batch_imgs_set")?,
            f_set_slot_sampling: load_sym_from(handle, "tk_qwen4exp_batch_set_slot_sampling")?,
            f_pf_live_push: load_sym_from(handle, "tk_qwen4exp_batch_pf_live_push")?,
            f_mu_lock: load_sym_from(handle, "tk_qwen4exp_batch_mu_lock")?,
            f_mu_unlock: load_sym_from(handle, "tk_qwen4exp_batch_mu_unlock")?,
            f_draft_first: load_sym_from(handle, "tk_qwen4exp_batch_draft_first")?,
            f_mtp_prefill: load_sym_from(handle, "tk_qwen4exp_batch_mtp_prefill")?,
            f_checks_len: load_sym_from(handle, "tk_qwen4exp_batch_checks_len")?,
            f_checks_view: load_sym_from(handle, "tk_qwen4exp_batch_checks_view")?,
            f_checks_transfer: load_sym_from(handle, "tk_qwen4exp_batch_checks_transfer")?,
            f_checks_push: load_sym_from(handle, "tk_qwen4exp_batch_checks_push")?,
            f_checks_set_keep: load_sym_from(handle, "tk_qwen4exp_batch_checks_set_keep")?,
            f_checks_take_meta: load_sym_from(handle, "tk_qwen4exp_batch_checks_take_meta")?,
            f_main_scan: load_sym_from(handle, "tk_qwen4exp_batch_main_scan")?,
            f_mrope_upload: load_sym_from(handle, "tk_qwen4exp_batch_mrope_upload")?,
            f_mrope_identity_reset: load_sym_from(
                handle,
                "tk_qwen4exp_batch_mrope_identity_reset",
            )?,
            f_nan_sweep: load_sym_from(handle, "tk_qwen4exp_batch_nan_sweep")?,
            f_pool_shrink: load_sym_from(handle, "tk_qwen4exp_batch_pool_shrink")?,
            f_zero_slot: load_sym_from(handle, "tk_qwen4exp_batch_zero_slot")?,
            f_copy_ids_to_slot: load_sym_from(handle, "tk_qwen4exp_batch_copy_ids_to_slot")?,
            f_copy_live_to_slot: load_sym_from(handle, "tk_qwen4exp_batch_copy_live_to_slot")?,
            f_qsa_copy: load_sym_from(handle, "tk_qwen4exp_batch_qsa_copy")?,
            f_mtp_adopt: load_sym_from(handle, "tk_qwen4exp_batch_mtp_adopt")?,
            f_mtp_kv_restore: load_sym_from(handle, "tk_qwen4exp_batch_mtp_kv_restore")?,
            f_mtp_set_prompt_len: load_sym_from(handle, "tk_qwen4exp_batch_mtp_set_prompt_len")?,
            f_cvec_set: load_sym_from(handle, "tk_qwen4exp_batch_cvec_set")?,
            f_mtp_set_draft_sampling: load_sym_from(
                handle,
                "tk_qwen4exp_batch_mtp_set_draft_sampling",
            )?,
            f_ver_set_logit_bias: load_sym_from(handle, "tk_qwen4exp_batch_ver_set_logit_bias")?,
            f_ver_set_sampling: load_sym_from(handle, "tk_qwen4exp_batch_ver_set_sampling")?,
            f_hist_apply: load_sym_from(handle, "tk_qwen4exp_batch_hist_apply")?,
            f_solo_ckpt_view: load_sym_from(handle, "tk_qwen4exp_batch_solo_ckpt_view")?,
            f_solo_ckpt_restore: load_sym_from(handle, "tk_qwen4exp_batch_solo_ckpt_restore")?,
            f_solo_ckpt_reset: load_sym_from(handle, "tk_qwen4exp_batch_solo_ckpt_reset")?,
            f_checks_clear_main: load_sym_from(handle, "tk_qwen4exp_batch_checks_clear_main")?,
            f_checks_push_slot: load_sym_from(handle, "tk_qwen4exp_batch_checks_push_slot")?,
            f_checks_bump_used: load_sym_from(handle, "tk_qwen4exp_batch_checks_bump_used")?,
            f_checks_trim_main: load_sym_from(handle, "tk_qwen4exp_batch_checks_trim_main")?,
            f_main_live_set: load_sym_from(handle, "tk_qwen4exp_batch_main_live_set")?,
            f_main_state_get: load_sym_from(handle, "tk_qwen4exp_batch_main_state_get")?,
            f_copy_from_slot: load_sym_from(handle, "tk_qwen4exp_batch_copy_from_slot")?,
            f_checkpoints_carry_main: load_sym_from(
                handle,
                "tk_qwen4exp_batch_checkpoints_carry_main",
            )?,
            f_slot_supersedes: load_sym_from(handle, "tk_qwen4exp_batch_slot_supersedes")?,
            f_report_live: load_sym_from(handle, "tk_qwen4exp_batch_report_live")?,
            f_pin_checkpoint: load_sym_from(handle, "tk_qwen4exp_batch_pin_checkpoint")?,
            f_set_request_state: load_sym_from(handle, "tk_qwen4exp_batch_set_request_state")?,
            f_resume_line: load_sym_from(handle, "tk_qwen4exp_batch_resume_line")?,
            f_aux_cpus_apply: load_sym_from(handle, "tk_qwen4exp_batch_aux_cpus_apply")?,
            f_pcie_set: load_sym_from(handle, "tk_qwen4exp_batch_pcie_set")?,
            f_kvg_trim: load_sym_from(handle, "tk_qwen4exp_batch_kvg_trim")?,
            f_kv_quiesce: load_sym_from(handle, "tk_qwen4exp_batch_kv_quiesce")?,
            f_pool_shrink_main: load_sym_from(handle, "tk_qwen4exp_batch_pool_shrink_main")?,
            f_begin_head: load_sym_from(handle, "tk_qwen4exp_batch_begin_head")?,
            f_head_alias_rebuild: load_sym_from(handle, "tk_qwen4exp_batch_head_alias_rebuild")?,
            f_nan_sweep_begin_request: load_sym_from(
                handle,
                "tk_qwen4exp_batch_nan_sweep_begin_request",
            )?,
            f_checks_take_meta_main: load_sym_from(
                handle,
                "tk_qwen4exp_batch_checks_take_meta_main",
            )?,
            f_cvec_mirror_switch: load_sym_from(handle, "tk_qwen4exp_batch_cvec_mirror_switch")?,
            f_main_live_ok_clear: load_sym_from(handle, "tk_qwen4exp_batch_main_live_ok_clear")?,
            f_main_cvec_set: load_sym_from(handle, "tk_qwen4exp_batch_main_cvec_set")?,
            f_admit_slot_get: load_sym_from(handle, "tk_qwen4exp_batch_admit_slot_get")?,
            f_checks_len_main: load_sym_from(handle, "tk_qwen4exp_batch_checks_len_main")?,
            f_cur_assign: load_sym_from(handle, "tk_qwen4exp_batch_cur_assign")?,
            f_slot_run_batch: load_sym_from(handle, "tk_qwen4exp_batch_slot_run_batch")?,
            f_slot_draft_kv: load_sym_from(handle, "tk_qwen4exp_batch_slot_draft_kv")?,
            f_slot_final_r_capture: load_sym_from(
                handle,
                "tk_qwen4exp_batch_slot_final_r_capture",
            )?,
            f_slot_ple_prev: load_sym_from(handle, "tk_qwen4exp_batch_slot_ple_prev")?,
            f_slot_progress: load_sym_from(handle, "tk_qwen4exp_batch_slot_progress")?,
            f_slot_mrope_prepare: load_sym_from(handle, "tk_qwen4exp_batch_slot_mrope_prepare")?,
            f_slot_pic_scan: load_sym_from(handle, "tk_qwen4exp_batch_slot_pic_scan")?,
            f_slot_mark_failed: load_sym_from(handle, "tk_qwen4exp_batch_slot_mark_failed")?,
            f_ver_head_sampling: load_sym_from(handle, "tk_qwen4exp_batch_ver_head_sampling")?,
            f_slot_win_reset: load_sym_from(handle, "tk_qwen4exp_batch_slot_win_reset")?,
            f_slot_win_failed: load_sym_from(handle, "tk_qwen4exp_batch_slot_win_failed")?,
            f_rreq_stats: load_sym_from(handle, "tk_qwen4exp_batch_rreq_stats")?,
            f_src_stats: load_sym_from(handle, "tk_qwen4exp_batch_src_stats")?,
            f_move_live_to_slot: load_sym_from(handle, "tk_qwen4exp_batch_move_live_to_slot")?,
            f_admit_slot_init: load_sym_from(handle, "tk_qwen4exp_batch_admit_slot_init")?,
            f_admit_slot_clear: load_sym_from(handle, "tk_qwen4exp_batch_admit_slot_clear")?,
            f_prefill_finish_now: load_sym_from(handle, "tk_qwen4exp_batch_prefill_finish_now")?,
            f_take_prefill_head: load_sym_from(handle, "tk_qwen4exp_batch_take_prefill_head")?,
            f_save_profile: load_sym_from(handle, "tk_qwen4exp_batch_save_profile")?,
            f_prefill_segment: load_sym_from(handle, "tk_qwen4exp_batch_prefill_segment")?,
            f_pre_adapt_tick_drain: load_sym_from(
                handle,
                "tk_qwen4exp_batch_pre_adapt_tick_drain",
            )?,
            f_evict_all_idle_now: load_sym_from(handle, "tk_qwen4exp_batch_evict_all_idle_now")?,
            f_vram_command_run: load_sym_from(handle, "tk_qwen4exp_batch_vram_command_run")?,
            f_profile_save_periodic: load_sym_from(
                handle,
                "tk_qwen4exp_batch_profile_save_periodic",
            )?,
            f_low_vram_warning: load_sym_from(handle, "tk_qwen4exp_batch_low_vram_warning")?,
            f_pre_reset_state: load_sym_from(handle, "tk_qwen4exp_batch_pre_reset_state")?,
            f_bg_flush: load_sym_from(handle, "tk_qwen4exp_batch_bg_flush")?,
            f_park_cached: load_sym_from(handle, "tk_qwen4exp_batch_park_cached")?,
            f_cvec_loaded: load_sym_from(handle, "tk_qwen4exp_batch_cvec_loaded")?,
            f_pool_active: load_sym_from(handle, "tk_qwen4exp_batch_pool_active")?,
            f_restore_ec: load_sym_from(handle, "tk_qwen4exp_batch_restore_ec")?,
            f_end_ckpt_move: load_sym_from(handle, "tk_qwen4exp_batch_end_ckpt_move")?,
            f_begin_finalize: load_sym_from(handle, "tk_qwen4exp_batch_begin_finalize")?,
        };
        Ok(Some(ops))
    }

    /// The engine's batch-device pointers, read live: C++ fills `g_batch_dev` when it reaches its batch
    /// region, after the symbols resolve, so an open-time snapshot would be stale.
    pub unsafe fn dev(&self) -> BatchDev {
        let mut d = BatchDev::default();
        // SAFETY: the export copies the whole struct into the caller's storage.
        (self.f_dev)(std::ptr::addr_of_mut!(d));
        d
    }

    /// One batch window over the S slots `rows` (row t is slot rows[t]); greedy, no drafts. Mirrors
    /// `Verifier::run_slot_rows`. The pool callback fires per layer for expert admission.
    pub unsafe fn run_slot_rows(
        &self,
        rows: &[i32],
        tokens: &[i32],
        pos: &[i64],
        pool: PoolMultiFn,
        user: *mut c_void,
        out: &mut [i32],
    ) -> Result<(), String> {
        let mut err = [0u8; 512];
        let rc = (self.f_run_slot_rows)(
            rows.as_ptr(),
            rows.len() as c_int,
            tokens.as_ptr(),
            pos.as_ptr(),
            pool,
            user,
            out.as_mut_ptr(),
            err.as_mut_ptr().cast(),
            err.len(),
        );
        if rc != 0 {
            return Err(q3c_err(&err));
        }
        Ok(())
    }

    pub unsafe fn commit_slots(&self) -> Result<(), String> {
        let mut err = [0u8; 512];
        if (self.f_commit_slots)(err.as_mut_ptr().cast(), err.len()) != 0 {
            return Err(q3c_err(&err));
        }
        Ok(())
    }

    pub unsafe fn commit_prefixes(&self, keep: &[i32]) -> Result<(), String> {
        let mut err = [0u8; 512];
        if (self.f_commit_prefixes)(keep.as_ptr(), err.as_mut_ptr().cast(), err.len()) != 0 {
            return Err(q3c_err(&err));
        }
        Ok(())
    }

    pub fn nonfinite(&self, t: i32) -> bool {
        // SAFETY: pure query over the live Verifier.
        unsafe { (self.f_nonfinite)(t) != 0 }
    }

    /// The last window's R rows (device pointer; row width = `dev().r_stride`). Null pre-batch-region.
    pub fn final_r(&self) -> *const f32 {
        // SAFETY: pure query over the live Verifier.
        unsafe { (self.f_final_r)() }
    }

    /// One slot's accepted-prefix R rows -> its draft staging buffer (device-to-device on the drafter's stream).
    pub fn copy_r(&self, slot: i32, src_row_off: i64, n_rows: i32) -> Result<(), String> {
        // SAFETY: forwarder validates slot/buffer; failure carries no message (a device-copy error is fatal-ish).
        if unsafe { (self.f_copy_r)(slot, src_row_off, n_rows) } != 0 {
            return Err("batch: the R-row copy failed".into());
        }
        Ok(())
    }

    pub fn set_max_drafts(&self, slot: i32, k: i32) -> Result<(), String> {
        // SAFETY: forwarder validates the slot index.
        if unsafe { (self.f_set_max_drafts)(slot, k) } != 0 {
            return Err("batch: set_max_drafts got a bad slot".into());
        }
        Ok(())
    }

    /// One slot's MTP draft over `t` tokens at position `p` (accepted prefix length `a`). The count lands at
    /// `n_drafts_out` - a raw pointer because the orchestrator aims it into the slot's own BSlot field.
    pub unsafe fn draft(
        &self,
        slot: i32,
        t: i32,
        tokens: &[i32],
        p: i64,
        a: i32,
        drafts: &mut [i32],
        min_p: f32,
        n_drafts_out: *mut i32,
    ) -> Result<(), String> {
        let mut err = [0u8; 512];
        let rc = (self.f_draft)(
            slot,
            t,
            tokens.as_ptr(),
            p,
            a,
            drafts.as_mut_ptr(),
            min_p,
            n_drafts_out,
            err.as_mut_ptr().cast(),
            err.len(),
        );
        if rc != 0 {
            return Err(q3c_err(&err));
        }
        Ok(())
    }

    // ---- step 1d wrappers ----------------------------------------------------

    pub unsafe fn wait_commit(&self) -> Result<(), String> {
        let mut err = [0u8; 512];
        if (self.f_wait_commit)(err.as_mut_ptr().cast(), err.len()) != 0 {
            return Err(q3c_err(&err));
        }
        Ok(())
    }

    pub fn set_history(&self, dev_hist: *const i32, n: i32) -> Result<(), String> {
        // SAFETY: forwarder validates the verifier's presence.
        if unsafe { (self.f_set_history)(dev_hist, n) } != 0 {
            return Err("batch: set_history failed".into());
        }
        Ok(())
    }

    /// One slot's sampling parameters (the penalty fields drive the history rows).
    pub fn slot_sampling(&self, slot: i32) -> Result<SamplerParams, String> {
        // SAFETY: SamplerParams is a repr(C) POD; the forwarder fills all of it when cap matches.
        let mut sp = std::mem::MaybeUninit::<SamplerParams>::zeroed();
        if unsafe {
            (self.f_slot_sampling)(
                slot,
                sp.as_mut_ptr().cast(),
                std::mem::size_of::<SamplerParams>(),
            )
        } != 0
        {
            return Err("batch: slot_sampling failed".into());
        }
        // SAFETY: the export memcpy'd a full SamplerParams on success.
        Ok(unsafe { sp.assume_init() })
    }

    pub fn ver_ms(&self) -> (f64, f64) {
        let mut w = 0.0f64;
        let mut p = 0.0f64;
        // SAFETY: pure query.
        unsafe { (self.f_ver_ms)(&mut w, &mut p) };
        (w, p)
    }

    pub fn slot_coupled(&self, slot: i32) -> Result<bool, String> {
        // SAFETY: forwarder validates the slot index.
        match unsafe { (self.f_slot_coupled)(slot) } {
            1 => Ok(true),
            0 => Ok(false),
            _ => Err("batch: slot_coupled got a bad slot".into()),
        }
    }

    pub fn progress_busy(&self, set: i32) -> bool {
        // SAFETY: pure atomic query/store.
        unsafe { (self.f_progress_busy)(set) != 0 }
    }

    pub fn set_nan_flush(&self) {
        // SAFETY: forwarder null-checks the pointer.
        unsafe { (self.f_set_nan_flush)() };
    }

    pub unsafe fn upload_hist(&self, host: &[i32]) -> Result<(), String> {
        if (self.f_upload_hist)(host.as_ptr(), host.len()) != 0 {
            return Err("batch: the penalty history H2D failed".into());
        }
        Ok(())
    }

    // ---- step 2f-B5a: the slot_prefill_begin port's op surface.

    /// bs[slot].checks.len().
    pub fn checks_len(&self, slot: i32) -> i64 {
        // SAFETY: forwarder null-checks; a null member answers -1 (treated as "no chain").
        unsafe { (self.f_checks_len)(slot) }
    }

    /// checks[idx] of bs[slot] as [ids_ptr, ids_len, imgs_ptr, imgs_n]. None = bad slot/idx.
    pub fn checks_view(&self, slot: i32, idx: i32) -> Option<[i64; 4]> {
        let mut out = [0i64; 4];
        // SAFETY: the export bounds-checks both indices before writing.
        if unsafe { (self.f_checks_view)(slot, idx, out.as_mut_ptr()) } == 0 {
            Some(out)
        } else {
            None
        }
    }

    /// dst's chain <- src's (or the main session's when from_main): mode bit0 = move, bit1 = from_main.
    pub fn checks_transfer(&self, dst: i32, src: i32, move_: bool, from_main: bool) -> bool {
        let mode = c_int::from(move_) | (c_int::from(from_main) << 1);
        // SAFETY: forwarder validates the slot.
        unsafe { (self.f_checks_transfer)(dst, src, mode) == 0 }
    }

    /// dst's chain gains a COPY of src's checks[idx] (the main session's when from_main; src then ignored).
    pub fn checks_push(&self, dst: i32, src: i32, idx: i32, from_main: bool) -> bool {
        // SAFETY: forwarder bounds-checks the source chain.
        unsafe { (self.f_checks_push)(dst, src, idx, c_int::from(from_main)) == 0 }
    }

    /// Rebuild bs[slot]'s chain keeping `idxs` (ascending order preserved; elements MOVED out in place).
    pub fn checks_set_keep(&self, slot: i32, idxs: &[i64]) -> bool {
        // SAFETY: the export bounds-checks every index before moving.
        unsafe { (self.f_checks_set_keep)(slot, idxs.as_ptr(), idxs.len() as c_int) == 0 }
    }

    /// Kind-6 mirror: parse the i64 metadata stream into bs[slot]'s chain.
    pub fn checks_take_meta(&self, slot: i32, meta: &[i64]) -> bool {
        // SAFETY: the export null-checks and bounds-reads within len.
        unsafe { (self.f_checks_take_meta)(slot, meta.as_ptr(), meta.len() as i64) == 0 }
    }

    /// The main session's live/checks scan for kinds 4/5: Some([resume, source(4|5), ck_idx]) on a match
    /// (source -1 = nothing matched), None on a bad argument. The cvec gate is inside C++.
    pub fn main_scan(&self, ids: &[i64], keys: &[i64], want_cvec: bool) -> Option<[i64; 3]> {
        let mut out = [0i64; 3];
        // SAFETY: the export validates ids/keys before reading.
        let rc = unsafe {
            (self.f_main_scan)(
                ids.as_ptr(),
                ids.len() as i64,
                keys.as_ptr(),
                keys.len() as c_int / 2,
                c_int::from(want_cvec),
                out.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Some(out)
        } else {
            None
        }
    }

    /// Copy the request's mrope table into the slot's bank + upload it (the BPERR lines print inside).
    pub fn mrope_upload(&self, slot: i32, mrope: &[i32], cells: i64) -> bool {
        // SAFETY: the export null-checks and size-checks against the host bank.
        unsafe { (self.f_mrope_upload)(slot, mrope.as_ptr(), cells) == 0 }
    }

    /// The vision identity-reset branch (no-op when vision is off or the slot already carries identity).
    pub fn mrope_identity_reset(&self, slot: i32) -> bool {
        // SAFETY: forwarder null-checks; the export bounds-checks the slot.
        unsafe { (self.f_mrope_identity_reset)(slot) == 0 }
    }

    /// The nan_flush recovery sweep (mutates the C++ flag inside).
    pub fn nan_sweep(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_nan_sweep)() };
    }

    /// kv_pool.shrink(ss[slot], cells) when the pool is active.
    pub fn pool_shrink(&self, slot: i32, cells: i64) {
        // SAFETY: forwarder null-checks; the export validates the slot.
        unsafe { (self.f_pool_shrink)(slot, cells) };
    }

    /// session_zero(ss[slot]) + main-stream sync - the source_kind==0 fallback's wipe.
    pub fn zero_slot(&self, slot: i32) {
        // SAFETY: forwarder null-checks; the export validates the slot.
        unsafe { (self.f_zero_slot)(slot) };
    }

    /// copy_slot_to_slot(src, dst, ids[0..n)) - kind 3's no-checkpoint lane copy.
    pub fn copy_ids_to_slot(&self, src: i32, dst: i32, ids: &[i32]) -> bool {
        // SAFETY: the export validates both slots.
        unsafe { (self.f_copy_ids_to_slot)(src, dst, ids.as_ptr(), ids.len() as i64) == 0 }
    }

    /// copy_to_slot(dst, live, move=false, cells) - kind 4's main-session lane copy.
    pub fn copy_live_to_slot(&self, dst: i32, cells: i64) -> bool {
        // SAFETY: the export validates the slot.
        unsafe { (self.f_copy_live_to_slot)(dst, cells) == 0 }
    }

    /// The QSA indexer-tail copy src(-1 = main session)->dst over n tokens + sync. Kinds 3/5/11.
    pub fn qsa_copy(&self, src: i32, dst: i32, n: i64, from_main: bool) -> bool {
        // SAFETY: the export validates both sessions.
        unsafe { (self.f_qsa_copy)(src, dst, n, c_int::from(from_main)) == 0 }
    }

    /// MTP adoption src(-1 = main)->dst: idle both, copy rows of draft KV (rows<=0 skips; stub_guard skips the copy
    /// when the main MTP is a dflash stub - kind 5), sync, dflash-copy the session. Kinds 3/5/11.
    pub fn mtp_adopt(
        &self,
        src: i32,
        dst: i32,
        rows: i64,
        from_main: bool,
        stub_guard: bool,
    ) -> bool {
        // SAFETY: the export validates both drafters.
        unsafe {
            (self.f_mtp_adopt)(
                src,
                dst,
                rows,
                c_int::from(from_main),
                c_int::from(stub_guard),
            ) == 0
        }
    }

    // ---- step 2f-B5b: the remaining begin-side ops.

    /// bg_park.flush(sync).
    pub fn bg_flush(&self, sync: bool) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_bg_flush)(c_int::from(sync)) };
    }

    /// park_slot_cached(slot, held bytes) - the flush + Rust slot_park hook inside C++.
    pub fn park_cached(&self, slot: i32, held: i64) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_park_cached)(slot, held) };
    }

    /// strata::kernels::cvec().loaded(): the control-vector bank is resident.
    pub fn cvec_loaded(&self) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_cvec_loaded)() == 1 }
    }

    /// kv_pool.active().
    pub fn pool_active(&self) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_pool_active)() == 1 }
    }

    /// checkpoint_restore(bs[src].end_ckpt's checkpoint into ss[dst]) with the device sync first. Kinds 10/11.
    pub fn restore_ec(&self, dst: i32, src: i32) -> bool {
        // SAFETY: the export validates both slots and the cache's presence.
        unsafe { (self.f_restore_ec)(dst, src) == 0 }
    }

    /// bs[dst].end_ckpt = move(bs[src].end_ckpt). Kind 11.
    pub fn end_ckpt_move(&self, dst: i32, src: i32) {
        // SAFETY: forwarder null-checks; the export validates both slots.
        unsafe { (self.f_end_ckpt_move)(dst, src) };
    }

    /// The begin's full slot replacement: survivors preserved per flag, a fresh BSlot, then every field of
    /// generate.cpp:16550-16584 written verbatim (pf_live built from ids[0..n), pf_next_check from o.prompt_cache_every).
    #[allow(clippy::too_many_arguments)]
    pub fn begin_finalize(
        &self,
        slot: i32,
        mn: i64,
        n: i64,
        resume: i64,
        pin_at: i64,
        want_cvec: bool,
        req_ignore_eos: bool,
        req_cache: bool,
        req_ckpt: bool,
        req_pin: i64,
        req_short_read: i64,
        preserve_checks: bool,
        preserve_ec: bool,
        preserve_tail: bool,
        ids: &[i64],
        imgs_pairs: &[i64],
    ) -> bool {
        // SAFETY: the export validates the slot; imgs_pairs spans 2 i64s per key.
        unsafe {
            (self.f_begin_finalize)(
                slot,
                mn,
                n,
                resume,
                pin_at,
                c_int::from(want_cvec),
                c_int::from(req_ignore_eos),
                c_int::from(req_cache),
                c_int::from(req_ckpt),
                req_pin,
                req_short_read,
                c_int::from(preserve_checks),
                c_int::from(preserve_ec),
                c_int::from(preserve_tail),
                ids.as_ptr(),
                imgs_pairs.as_ptr(),
                imgs_pairs.len() as i64 / 2,
            ) == 0
        }
    }

    /// slot_mtp[slot]->kv_restore(n).
    pub fn mtp_kv_restore(&self, slot: i32, n: i64) {
        // SAFETY: forwarder null-checks; the export validates the slot.
        unsafe { (self.f_mtp_kv_restore)(slot, n) };
    }

    /// slot_mtp[slot]->set_prompt_len(n).
    pub fn mtp_set_prompt_len(&self, slot: i32, n: i64) {
        // SAFETY: forwarder null-checks; the export validates the slot.
        unsafe { (self.f_mtp_set_prompt_len)(slot, n) };
    }

    pub fn take_pre_event(&self) -> *mut c_void {
        // SAFETY: forwarder null-checks; a null result means no event was pending.
        unsafe { (self.f_take_pre_event)() }
    }

    pub fn set_wait_event(&self, ev: *mut c_void) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_set_wait_event)(ev) };
    }

    pub fn sync_dec_event(&self) -> Result<(), String> {
        // SAFETY: forwarder null-checks the event and stream.
        if unsafe { (self.f_sync_dec_event)() } != 0 {
            return Err("batch: the dec-event sync failed".into());
        }
        Ok(())
    }

    /// Batched multi-slot MTP drafting (the `reqs` ABI is static_assert'd against SlotDraftReq in C++).
    pub unsafe fn draft_slots(&self, reqs: &[TkP4SlotDraftReq]) -> Result<(), String> {
        let mut err = [0u8; 512];
        if (self.f_draft_slots)(
            reqs.as_ptr(),
            reqs.len() as c_int,
            err.as_mut_ptr().cast(),
            err.len(),
        ) != 0
        {
            return Err(q3c_err(&err));
        }
        Ok(())
    }

    pub fn apply_pending(&self, sync: bool) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_apply_pending)(i32::from(sync)) };
    }

    pub fn adapt_tick(&self) -> Result<(), String> {
        // SAFETY: forwarder null-checks; -1 means the tick failed.
        if unsafe { (self.f_adapt_tick)() } != 0 {
            return Err("an adaptive refill failed".into());
        }
        Ok(())
    }

    pub fn adapt_start(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_adapt_start)() };
    }

    pub fn adapt_join(&self) -> Result<(), String> {
        // SAFETY: forwarder null-checks; -1 means the round failed.
        if unsafe { (self.f_adapt_join)() } != 0 {
            return Err("an adaptive refill failed".into());
        }
        Ok(())
    }

    pub fn pending_count(&self) -> i64 {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_pending_count)() }
    }

    pub fn drive_stats(&self) -> BatchDriveStats {
        let mut o = BatchDriveStats::default();
        // SAFETY: the export fills every field.
        unsafe { (self.f_drive_stats)(&mut o) };
        o
    }

    /// True when the reservation fits (the caller ends the slot and releases otherwise).
    pub fn pool_reserve(&self, session: *const c_void, cells: i64, keep: i32) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_pool_reserve)(session, cells, keep) == 0 }
    }

    pub fn pool_release(&self, session: *const c_void) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_pool_release)(session) };
    }

    pub fn session_max_cells(&self, session: *const c_void) -> i64 {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_session_max_cells)(session) }
    }

    /// Hand a closure to the PostEmitWorker thread (the emit path's async leg).
    pub fn post_submit(&self, fn_ptr: unsafe extern "C" fn(*mut c_void), user: *mut c_void) {
        // SAFETY: forwarder null-checks; the trampoline must not panic across the C boundary.
        unsafe { (self.f_post_submit)(Some(fn_ptr), user) };
    }

    pub fn post_wait(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_post_wait)() };
    }

    pub fn pool_report(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_pool_report)() };
    }

    /// Per-stage timing stats; fills as much of `out` as the engine has stages, returns the stage count.
    pub fn stage_stats(&self, out: &mut [BatchStageStat]) -> i32 {
        // SAFETY: cap bounds the write to out's length.
        unsafe { (self.f_stage_stats)(out.as_mut_ptr(), out.len() as c_int) }
    }

    /// Stage k's profile_report into buf (NUL-terminated); returns its length, 0 when empty.
    pub fn stage_profile(&self, k: i32, buf: &mut [u8]) -> i32 {
        // SAFETY: cap bounds the write to buf's length.
        unsafe { (self.f_stage_profile)(k, buf.as_mut_ptr().cast(), buf.len()) }
    }

    // ---- step 1e wrappers ----------------------------------------------------

    /// The run's fixed config; `eos()` reads the eos id list through it.
    pub fn config(&self) -> BatchConfig {
        let mut c = BatchConfig::default();
        // SAFETY: the export fills every field.
        unsafe { (self.f_config)(&mut c) };
        c
    }

    /// batch_max_t(): the window's row budget; the resident tier can move it at runtime.
    pub fn max_t(&self) -> i32 {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_max_t)() }
    }

    pub fn drive_reset(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_drive_reset)() };
    }

    /// mode 0: the pool-full end (ids/imgs/checks); mode 1: a done slot that holds nothing worth keeping
    /// (imgs/checks/end_ckpt). Forwarder validates the slot.
    pub fn clear_slot(&self, slot: i32, mode: i32) -> Result<(), String> {
        // SAFETY: forwarder validates the slot.
        if unsafe { (self.f_clear_slot)(slot, mode) } != 0 {
            return Err("batch: clear_slot got a bad slot".into());
        }
        Ok(())
    }

    pub fn used_bump(&self) -> i64 {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_used_bump)() }
    }

    pub fn push_id(&self, slot: i32, tok: i32) {
        // SAFETY: forwarder validates the slot.
        unsafe { (self.f_push_id)(slot, tok) };
    }

    /// (now - bs[slot].t0) in ms; the clock epoch stays inside C++.
    pub fn slot_ms(&self, slot: i32) -> f64 {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_slot_ms)(slot) }
    }

    /// adapt_nowait(): the env-gated pump shortcut (`STRATA_ADAPT_NOWAIT=1`), owned in Rust.
    pub fn adapt_nowait(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("STRATA_ADAPT_NOWAIT")
                .ok()
                .is_some_and(|v| v.starts_with('1'))
        })
    }

    /// The adaptive-overlap-verify flag (o.adapt_async branch and friends excluded it).
    pub fn aov(&self) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_aov)() != 0 }
    }

    /// (complement_ready, soft_commit_exchanges): the overlap-verify apply decision's inputs.
    pub fn aov_state(&self) -> (bool, bool) {
        let mut out = [0i32; 2];
        // SAFETY: out is a two-element stack array.
        unsafe { (self.f_aov_state)(out.as_mut_ptr()) };
        (out[0] != 0, out[1] != 0)
    }

    /// The overlap flip: pending swaps into the tables, their copies uploaded, the gate opened.
    pub fn aov_flip(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_aov_flip)() };
    }

    /// aflipped: the pending swaps are in the tables and their copies may still be landing.
    pub fn aflipped(&self) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_aflipped)() != 0 }
    }

    /// ++pending_age; the new value (the #463 stall-avoidance window counter).
    pub fn pending_age_bump(&self) -> i64 {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_pending_age)() }
    }

    /// adapt_lag(): how many windows pending swaps wait before synchronous apply (`STRATA_ADAPT_LAG`), owned in Rust.
    pub fn adapt_lag(&self) -> i64 {
        static LAG: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
        *LAG.get_or_init(|| {
            std::env::var("STRATA_ADAPT_LAG")
                .ok()
                .and_then(|v| v.trim().parse::<i64>().ok())
                .map(|n| n.max(1))
                .unwrap_or(1)
        })
    }

    /// (kvg.on, kvg.cells): the K/V growth state.
    pub fn kvg_state(&self) -> (bool, i64) {
        let mut out = [0i64; 2];
        // SAFETY: out is a two-element stack array.
        unsafe { (self.f_kvg_state)(out.as_mut_ptr()) };
        (out[0] != 0, out[1])
    }

    /// kvg_ensure(cells, adapt_quiesce): grow the K/V to at least `cells`.
    pub fn kvg_grow(&self, cells: i64) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_kvg_grow)(cells) == 0 }
    }

    /// The serve path's reservation !(kv_pool.active() && !kv_pool.reserve(ss, upto)): true = ok.
    pub fn kv_reserve_serve(&self, upto: i64) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_kv_reserve_serve)(upto) == 0 }
    }

    /// kv_pool.total_cells(): the pool-full message's figure.
    pub fn kv_total(&self) -> i64 {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_kv_total)() }
    }

    /// rreq.tw0/1/2 = now (which 0..2): the window's timing marks stay on C++'s steady clock.
    pub fn tw_mark(&self, which: i32) {
        // SAFETY: forwarder null-checks; which is range-checked inside.
        unsafe { (self.f_tw_mark)(which) };
    }

    /// Spawn the pinned adaptive refill into g_adapt_thr (g_adapt_ok = true first); join via adapt_join.
    pub fn adapt_spawn(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_adapt_spawn)() };
    }

    /// The rreq dt accumulators: which 0 = dt_adapt_wait, 1 = dt_adapt_join.
    pub fn rreq_add(&self, which: i32, ms: f64) {
        // SAFETY: forwarder null-checks; which is range-checked inside.
        unsafe { (self.f_rreq_add)(which, ms) };
    }

    /// The draft hook's bookkeeping: last_out_tok + dt_run/commit/draft + dec_T + pcie_auto_step.
    pub fn draft_done_acc(&self, t: i32, last_tok: i32) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_draft_done_acc)(t, last_tok) };
    }

    /// The commit hook's bookkeeping: progress_beat + drive.d.fs->completed++ + tw2 = now.
    pub fn commit_done_acc(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_commit_done_acc)() };
    }

    /// nf_hit = nan_flush = true (the non-finite window's two flags).
    pub fn nf_mark(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_nf_mark)() };
    }

    /// tr(what, a, b): the --trace window mark (a no-op unless tracing is on).
    pub fn trace_what(&self, what: &std::ffi::CStr, a: i64, b: i64) {
        // SAFETY: forwarder null-checks; what is NUL-terminated.
        unsafe { (self.f_trace_what)(what.as_ptr(), a, b) };
    }

    /// progress().busy + allow_until_ms + progress_at(request/idle): the busy guard's setter.
    pub fn set_busy_full(&self, busy: i32) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_set_busy_full)(busy) };
    }

    /// session_decode_share.store(max(0, share)).
    pub fn set_decode_share(&self, share: f64) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_set_decode_share)(share) };
    }

    /// session_decode_share.load().
    pub fn get_decode_share(&self) -> f64 {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_get_decode_share)() }
    }

    /// The admit setter under batch_mu: 1 = admitted, 0 = refused/cleared.
    pub fn set_admit_full(&self, slot: i32, max_new: i64) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_set_admit_full)(slot, max_new) != 0 }
    }

    // ---- step 2f-B: the finish-pair surface wrappers -----------------------------------------------

    /// The pf_pen branch's rows+H2D+set_history in one call (C++ indexes sl.pf_live internally). true = staged.
    pub fn penalty_history(&self, slot: i32, x: i32, hist_n: i32) -> bool {
        // SAFETY: forwarder null-checks; hist_stage is sized kPenaltyWindowCap*kVerifyMaxT on the C++ side.
        unsafe { (self.f_penalty_history)(slot, x, hist_n) == 0 }
    }

    /// `ver.sample_host_logits` on a saved logit row (the exact-hit branch's sampler). sp is the repr(C) mirror.
    pub fn sample_host(
        &self,
        logits: *const f32,
        sp: &SamplerParams,
        pos: i64,
    ) -> Result<i32, String> {
        let mut out = 0i32;
        let mut err = [0u8; 512];
        // SAFETY: the export memcpy-checks sp's size implicitly via SamplerParams' fixed layout; err is 512 bytes.
        let rc = unsafe {
            (self.f_sample_host)(
                logits,
                (sp as *const SamplerParams).cast(),
                pos,
                &mut out,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(q3c_err(&err));
        }
        Ok(out)
    }

    /// `ver.upload_final_R_row` (the exact-hit MTP seeding path). true = uploaded.
    pub fn upload_final_r(&self, row: i32, data: &[f32]) -> bool {
        // SAFETY: forwarder null-checks; the slice's length must match the row's (hc*n_embd) - the caller sizes it.
        unsafe { (self.f_upload_final_r)(row, data.as_ptr()) == 0 }
    }

    /// `ver.run_head_from_R` on ver's own final_R_all() (the head-from-R branch). Ok((token, nonfinite)).
    pub fn run_head(&self, sp: &SamplerParams, pos: i64) -> Result<(i32, bool), String> {
        let mut out = 0i32;
        let mut nf = 0i32;
        let mut err = [0u8; 512];
        // SAFETY: as sample_host.
        let rc = unsafe {
            (self.f_run_head)(
                (sp as *const SamplerParams).cast(),
                pos,
                &mut out,
                &mut nf,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(q3c_err(&err));
        }
        Ok((out, nf != 0))
    }

    /// `ver.vocab()` - sizes the exact-end cache's logit row.
    pub fn vocab(&self) -> i64 {
        // SAFETY: pure query.
        unsafe { (self.f_vocab)() }
    }

    /// The slot's ExactEndCache snapshot: [present, ckpt_ids_n, greedy_tok, final_R ptr, logits ptr, logits_n].
    /// Pointers stay valid while the engine holds the cache (the finish path uses them immediately).
    pub fn end_ckpt_view(&self, slot: i32) -> [i64; 10] {
        // fields: present, ids_len, greedy_tok, final_R_ptr, logits_ptr, logits_len, cvec, imgs_empty, mtp_ready,
        // ckpt_ids_ptr (exact_match's element-wise compare reads it as a slice of out[1])
        let mut out = [0i64; 10];
        // SAFETY: forwarder null-checks; out is 6 i64s.
        unsafe { (self.f_end_ckpt_view)(slot, out.as_mut_ptr()) };
        out
    }

    /// Build + store the slot's exact-end cache at window `row` (copy_logits + copy_final_R_row + checkpoint_save
    /// inside C++). true = stored; false = a copy failed and the old cache stands.
    pub fn end_ckpt_build(&self, slot: i32, out_tok: i32, greedy: bool, row: i64) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_end_ckpt_build)(slot, out_tok, c_int::from(greedy), row) == 1 }
    }

    /// sl.ids = std::move(sl.pf_live) - the token-log handover both finish branches end with.
    pub fn ids_take_pf_live(&self, slot: i32) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_ids_take_pf_live)(slot) };
    }

    /// sl.t0 = Clock::now() - the active-slot clock restart (the window path's t0 stays inside C++).
    pub fn t0_reset(&self, slot: i32) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_t0_reset)(slot) };
    }

    /// sl.imgs = imgs_below(sl.pf_imgs, L) - keep the picture keys whose start is below the new log length.
    pub fn imgs_set(&self, slot: i32, l: i64) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_imgs_set)(slot, l) };
    }

    /// ver.set_slot_sampling(slot, sp) - the repr(C) mirror crosses as an opaque pointer (the export casts it).
    pub fn set_slot_sampling(&self, slot: i32, sp: &SamplerParams) -> bool {
        // SAFETY: SamplerParams is a fixed-layout POD; the export dereferences exactly that shape.
        unsafe { (self.f_set_slot_sampling)(slot, (sp as *const SamplerParams).cast()) == 0 }
    }

    // ---- step 2g-a: the begin_request op surface (main-session side).

    /// cvec_set_enabled when the bank is loaded (generate.cpp guards every call on it).
    pub fn cvec_set(&self, on: bool) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_cvec_set)(c_int::from(on)) };
    }

    /// The main drafter's set_draft_sampling (use_mtp-guarded inside).
    pub fn mtp_set_draft_sampling(&self, sp: &SamplerParams) {
        // SAFETY: SamplerParams is a fixed-layout POD; the export dereferences exactly that shape.
        unsafe { (self.f_mtp_set_draft_sampling)((sp as *const SamplerParams).cast()) };
    }

    /// Verifier::set_logit_bias with the request's bias vector (empty when null).
    pub fn ver_set_logit_bias(&self, bias: &[f32]) -> Result<(), String> {
        let mut err = [0u8; 512];
        // SAFETY: the export copies at most bias.len() floats.
        let rc = unsafe {
            (self.f_ver_set_logit_bias)(
                bias.as_ptr(),
                bias.len() as i64,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(q3c_err(&err));
        }
        Ok(())
    }

    /// Verifier::set_sampling for the main session.
    pub fn ver_set_sampling(&self, sp: &SamplerParams) -> bool {
        // SAFETY: fixed-layout POD.
        unsafe { (self.f_ver_set_sampling)((sp as *const SamplerParams).cast()) == 0 }
    }

    /// rreq.hist_n = min(hist_n, cap); ver.set_history(d_hist or null, hist_n) - the penalty window wiring.
    pub fn hist_apply(&self, hist_n: i64) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_hist_apply)(hist_n) };
    }

    /// solo_end_ckpt's view: [present, ids_ptr, ids_len, imgs_empty, cvec, mtp_ready].
    pub fn solo_ckpt_view(&self) -> Option<[i64; 6]> {
        let mut out = [0i64; 6];
        // SAFETY: the export writes exactly six i64s.
        if unsafe { (self.f_solo_ckpt_view)(out.as_mut_ptr()) } == 0 {
            Some(out)
        } else {
            None
        }
    }

    /// sync + checkpoint_restore(solo_end_ckpt->ckpt -> main ss). true = restored.
    pub fn solo_ckpt_restore(&self) -> bool {
        // SAFETY: the export guards the cache's presence.
        unsafe { (self.f_solo_ckpt_restore)() == 0 }
    }

    /// solo_end_ckpt.reset().
    pub fn solo_ckpt_reset(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_solo_ckpt_reset)() };
    }

    /// The main chain clears.
    pub fn checks_clear_main(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_checks_clear_main)() };
    }

    /// bs[src].checks[idx]'s copy pushes onto the main chain. true = pushed.
    pub fn checks_push_slot(&self, src: i32, idx: i32) -> bool {
        // SAFETY: the export validates both indices.
        unsafe { (self.f_checks_push_slot)(src, idx) == 0 }
    }

    /// used = ++check_clock on back() (match_len < 0) or every checkpoint whose ids span match_len; returns the clock.
    pub fn checks_bump_used(&self, match_len: i64) -> i64 {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_checks_bump_used)(match_len) }
    }

    /// The main chain's begin-request trim: drop c where ids > resume or !starts_with(c, request).
    pub fn checks_trim_main(&self, resume: i64, ids: &[i32], imgs_pairs: &[i64]) {
        // SAFETY: the export copies from both slices.
        unsafe {
            (self.f_checks_trim_main)(
                resume,
                ids.as_ptr(),
                ids.len() as i64,
                imgs_pairs.as_ptr(),
                imgs_pairs.len() as i64 / 2,
            )
        };
    }

    /// live/live_imgs = the given vectors; live_ok/cvec_cached = the flags (generate.cpp:14402-14437's writers).
    pub fn main_live_set(&self, ids: &[i32], imgs_pairs: &[i64], live_ok: bool, cvec_cached: bool) {
        // SAFETY: the export copies from both slices; imgs_pairs spans 2 i64s per key.
        unsafe {
            (self.f_main_live_set)(
                ids.as_ptr(),
                ids.len() as i64,
                imgs_pairs.as_ptr(),
                imgs_pairs.len() as i64 / 2,
                c_int::from(live_ok),
                c_int::from(cvec_cached),
            )
        };
    }

    /// [live_len, live_ok, cvec_cached] - the main mirror's readable state.
    pub fn main_state_get(&self) -> Option<[i64; 3]> {
        let mut out = [0i64; 3];
        // SAFETY: the export writes exactly three i64s.
        if unsafe { (self.f_main_state_get)(out.as_mut_ptr()) } == 0 {
            Some(out)
        } else {
            None
        }
    }

    /// copy_from_slot(src, checkpoint-or-null, blobs_in_rust=true): the session/QSA move into the main lanes.
    pub fn copy_from_slot(&self, src: i32, ck_idx: i32) -> Result<(), String> {
        let mut err = [0u8; 512];
        // SAFETY: the export validates both indices.
        let rc =
            unsafe { (self.f_copy_from_slot)(src, ck_idx, err.as_mut_ptr().cast(), err.len()) };
        if rc != 0 {
            return Err(q3c_err(&err));
        }
        Ok(())
    }

    /// conversation_checkpoints_carry(bs[src].checks -> live/checks/live_imgs).
    pub fn checkpoints_carry_main(&self, src: i32) {
        // SAFETY: the export validates the slot.
        unsafe { (self.f_checkpoints_carry_main)(src) };
    }

    /// slot_supersedes_live(src, checkpoint-or-null).
    pub fn slot_supersedes(&self, src: i32, ck_idx: i32) -> bool {
        // SAFETY: the export validates the slot.
        unsafe { (self.f_slot_supersedes)(src, ck_idx) == 1 }
    }

    /// report_live()'s stderr line.
    pub fn report_live(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_report_live)() };
    }

    /// pin_checkpoint(L): pin the chain's checkpoint at L. true = pinned.
    pub fn pin_checkpoint(&self, l: i64) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_pin_checkpoint)(l) == 1 }
    }

    /// The pp_*/part_* request-state writer (generate.cpp:14803-14814; pp_t0 stamped from the engine's clock).
    pub fn set_request_state(
        &self,
        n: i64,
        from: i64,
        reached: i64,
        next_check: i64,
        tail_saved: bool,
    ) {
        // SAFETY: forwarder null-checks.
        unsafe {
            (self.f_set_request_state)(n, from, reached, next_check, c_int::from(tail_saved))
        };
    }

    /// "RESUME %lld" + progress_at("reading the prompt, from token", read_from) + fflush (wire-visible).
    pub fn resume_line(&self, resume: i64, read_from: i64) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_resume_line)(resume, read_from) };
    }

    /// The aux-cpus toggle block verbatim (aux_raw < 0 keeps the start-up state).
    pub fn aux_cpus_apply(&self, aux_raw: i32) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_aux_cpus_apply)(aux_raw) };
    }

    /// rreq.req_pcie_frac + drive/split_drive pcie_num; returns the applied pcie_num.
    pub fn pcie_set(&self, frac: f64) -> i64 {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_pcie_set)(frac) }
    }

    /// kvg_trim(need, hold) - hold is the STRATA_KV_GROW_HOLD floor in cells (0 when off). true = trimmed.
    pub fn kvg_trim(&self, need: i64, hold: i64) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_kvg_trim)(need, hold) == 0 }
    }

    /// adapt_quiesce() - the standalone KV quiesce (kvg_grow folds it internally).
    pub fn kv_quiesce(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_kv_quiesce)() };
    }

    /// kv_pool.shrink(main ss, cells) when the pool is active.
    pub fn pool_shrink_main(&self, cells: i64) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_pool_shrink_main)(cells) };
    }

    // ---- step 2g-a remainder: the begin_request head/mirror folds.

    /// The begin_request head mutations (generate.cpp:14208-14232): keep_imgs/nan_flush/req_imgs_empty out; -1 = the
    /// mrope identity upload failed (ERR printed inside).
    pub fn begin_head(&self) -> Option<[i64; 3]> {
        let mut out = [0i64; 3];
        // SAFETY: the export writes exactly three i64s.
        if unsafe { (self.f_begin_head)(out.as_mut_ptr()) } == 0 {
            Some(out)
        } else {
            None
        }
    }

    /// The --prefill-head-alias prompt-workspace rebuild when armed (no-op otherwise). true = ok.
    pub fn head_alias_rebuild(&self) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_head_alias_rebuild)() == 0 }
    }

    /// Branch B's #879 recovery with its own wording (generate.cpp:14292-14318).
    pub fn nan_sweep_begin_request(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_nan_sweep_begin_request)() };
    }

    /// The parked-conversation meta stream onto the main chain; out_cvec receives the snapshot's cvec flag.
    pub fn checks_take_meta_main(&self, meta: &[i64]) -> Option<bool> {
        let mut cvec = 0i64;
        // SAFETY: the export reads exactly meta.len() i64s.
        if unsafe { (self.f_checks_take_meta_main)(meta.as_ptr(), meta.len() as i64, &mut cvec) }
            == 0
        {
            Some(cvec != 0)
        } else {
            None
        }
    }

    /// want_cvec != cvec_cached: live_ok = false + checks.clear() + the flag follows (generate.cpp:14517-14522).
    pub fn cvec_mirror_switch(&self, want: bool) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_cvec_mirror_switch)(c_int::from(want)) };
    }

    /// live_ok = false (generate.cpp:14527).
    pub fn main_live_ok_clear(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_main_live_ok_clear)() };
    }

    /// cvec_cached = v (winner-3 follows the source slot's cvec; generate.cpp:14437).
    pub fn main_cvec_set(&self, v: bool) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_main_cvec_set)(c_int::from(v)) };
    }

    /// The current admit_slot (-1 when none).
    pub fn admit_slot_get(&self) -> i64 {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_admit_slot_get)() }
    }

    /// The main chain's length (the winner-3 parity line counts it).
    pub fn checks_len_main(&self) -> i64 {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_checks_len_main)() }
    }

    /// Mirror begin_request's first line into the C++ `cur` the GEN prefill reads (read_part/read_windows). true = ok.
    pub fn cur_assign(&self, ids: *const i64, n: usize) -> bool {
        // SAFETY: forwarder null-checks; the slice lives for the call.
        unsafe { (self.f_cur_assign)(ids, n) == 1 }
    }

    // ---- step 2i-a: the slot_prefill_step gap surface.

    /// sp.run with the slot's session switch + chunk-hook trampoline + overlap worker + yield guard. Returns
    /// 1 = done (stopped/preempted per *out_stop: 0 no, 1 stopped, 2 preempted), 0 = failed (err filled),
    /// -1 = overlap-worker error or bad slot.
    #[allow(clippy::too_many_arguments)]
    pub fn slot_run_batch(
        &self,
        slot: c_int,
        at: i64,
        to: i64,
        overlap_active: c_int,
        pcie_frac: f64,
        tramp: Option<SlotChunkTrampFn>,
        user: *mut c_void,
        err: *mut c_char,
        cap: usize,
        out_stop: *mut c_int,
    ) -> c_int {
        // SAFETY: forwarder null-checks; the trampoline and buffers live for the call.
        unsafe {
            (self.f_slot_run_batch)(
                slot,
                at,
                to,
                overlap_active,
                pcie_frac,
                tramp,
                user,
                err,
                cap,
                out_stop,
            )
        }
    }

    /// sp.draft_kv against the slot's drafter. 1 = batched, 0 = not batched (the caller falls back to mtp_prefill),
    /// -1 = error (err filled) or bad slot; *out_why receives the C++ rejection reason when non-null.
    pub fn slot_draft_kv(
        &self,
        slot: c_int,
        r_rows: *const f32,
        nxt: *const i32,
        n: i64,
        cell: i64,
        err: *mut c_char,
        cap: usize,
        out_why: *mut *const c_char,
    ) -> c_int {
        // SAFETY: forwarder null-checks; the pointers live for the call.
        unsafe { (self.f_slot_draft_kv)(slot, r_rows, nxt, n, cell, err, cap, out_why) }
    }

    /// D2D copy of one mrope bank to another (+ per-stage sync). true = ok.
    /// Last-row D2H of a chunk's R rows into sl.pf_final_R (+ pf_head_from_R = true). true = ok.
    pub fn slot_final_r_capture(
        &self,
        slot: c_int,
        r_rows: *const f32,
        stride: i64,
        last_row: i64,
    ) -> bool {
        // SAFETY: forwarder null-checks; r_rows points at live device memory for the call.
        unsafe { (self.f_slot_final_r_capture)(slot, r_rows, stride, last_row) == 1 }
    }

    /// ple_prev[0/1] of the slot's session state.
    pub fn slot_ple_prev(&self, slot: c_int, prev0: i32, prev1: i32) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_slot_ple_prev)(slot, prev0, prev1) }
    }

    /// sl.pf_reached / sl.pf_read_at.
    pub fn slot_progress(&self, slot: c_int, reached: i64, read_at: i64) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_slot_progress)(slot, reached, read_at) }
    }

    // ---- step 2i-b surface.

    /// The vision mrope bank0 preamble (generate.cpp:17299-17329): copies the slot's bank to bank 0 or resets the
    /// identity table. 1 = ok, -1 = failed (the caller prints the BPERR and fails the request).
    pub fn slot_mrope_prepare(&self, slot: c_int) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_slot_mrope_prepare)(slot) == 1 }
    }

    /// has_pic_in_seg: an image-pad token sits in pf_ids[at..to] (C++-authoritative; 0 when the slot has no pictures).
    pub fn slot_pic_scan(&self, slot: c_int, at: i64, to: i64) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_slot_pic_scan)(slot, at, to) == 1 }
    }

    /// The error exit's state clear: prefilling = false + cached = false.
    pub fn slot_mark_failed(&self, slot: c_int) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_slot_mark_failed)(slot) }
    }

    /// Verifier::set_head_sampling - the NoHeadSampling guard around the slot-window loop.
    pub fn ver_head_sampling(&self, on: bool) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_ver_head_sampling)(c_int::from(on)) }
    }

    /// drive.d.layers/experts/failed reset before one run_slot_rows window.
    pub fn slot_win_reset(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_slot_win_reset)() }
    }

    /// 1 when the last window recorded drive.d.failed; the failure message (if any) lands in err.
    pub fn slot_win_failed(&self, err: &mut [u8; 512]) -> bool {
        // SAFETY: forwarder null-checks; err is 512 bytes.
        unsafe { (self.f_slot_win_failed)(err.as_mut_ptr().cast(), err.len()) == 1 }
    }

    // ---- step 2m-a: serve_finish_request surface.

    pub fn rreq_stats(&self) -> BatchRreqStats {
        let mut out = BatchRreqStats::default();
        // SAFETY: pure query into stack-owned struct.
        unsafe { (self.f_rreq_stats)(&mut out) };
        out
    }

    pub fn src_stats(&self) -> BatchSrcStats {
        let mut out = BatchSrcStats::default();
        // SAFETY: pure query into stack-owned struct.
        unsafe { (self.f_src_stats)(&mut out) };
        out
    }

    /// Vision mrope copy + copy_to_slot(dst, live, move=true) for BADM admission. 1 = ok, 0 = failed (err filled).
    pub fn move_live_to_slot(&self, dst: i32, has_img: bool, err: &mut [u8; 512]) -> i32 {
        // SAFETY: forwarder null-checks; err is 512 bytes.
        unsafe {
            (self.f_move_live_to_slot)(
                dst,
                c_int::from(has_img),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        }
    }

    /// Initialize admitted batch slot from main request + clear admit_slot.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_slot_init(
        &self,
        slot: i32,
        p_end: i64,
        last_tok: i32,
        max_new: i64,
        ignore_eos: bool,
        cvec: bool,
        live_ids: &[i32],
    ) {
        // SAFETY: forwarder validates slot; live_ids slice lives for the call.
        unsafe {
            (self.f_admit_slot_init)(
                slot,
                p_end,
                last_tok,
                max_new,
                c_int::from(ignore_eos),
                c_int::from(cvec),
                live_ids.as_ptr(),
                live_ids.len(),
            );
        }
    }

    pub fn admit_slot_clear(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_admit_slot_clear)() };
    }

    // ---- step 2n: solo prefill_finish, take_prefill_head, and on_exit save_profile.

    /// Refill lent slots, restore prefill_head_alias if active, snapshot rreq.ds0_*, and mark pcie_auto.
    /// Returns 1 = ok, -1 = error (err filled).
    pub fn prefill_finish_now(&self, err: &mut [u8; 512]) -> c_int {
        // SAFETY: forwarder null-checks; err is 512 bytes.
        unsafe { (self.f_prefill_finish_now)(err.as_mut_ptr().cast(), err.len()) }
    }

    /// Consume the fused prefill final-row head prediction (1 = ready, 0 = absent).
    pub fn take_prefill_head(&self, out_tok: &mut i32, out_nf_hit: &mut c_int) -> c_int {
        // SAFETY: forwarder null-checks both out pointers.
        unsafe { (self.f_take_prefill_head)(out_tok, out_nf_hit) }
    }

    /// Save the learned expert profile (`save_profile(why)`).
    pub fn save_profile(&self, why: &std::ffi::CStr) {
        // SAFETY: forwarder null-checks; CStr is NUL-terminated.
        unsafe { (self.f_save_profile)(why.as_ptr()) };
    }

    // ---- step 2o: solo prefill_segment routed through BatchOps.

    /// Execute one solo prefill segment `[at, to)` via `read_windows` or `sp.run` (`read_part`).
    pub fn prefill_segment(
        &self,
        at: i64,
        to: i64,
        use_windows: c_int,
        out_nf_hit: &mut c_int,
        out_cancelled: &mut c_int,
    ) -> c_int {
        // SAFETY: forwarder null-checks both out pointers.
        unsafe { (self.f_prefill_segment)(at, to, use_windows, out_nf_hit, out_cancelled) }
    }

    // ---- step 2h-a: the pre_command preamble surface.

    /// `adapt_tick(true)` - the drain variant pre_command runs before every command. true = ok.
    pub fn pre_adapt_tick_drain(&self) -> bool {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_pre_adapt_tick_drain)() == 0 }
    }

    /// The whole `evict_all_idle()` lambda (idle eviction + main-session clear + report).
    pub fn evict_all_idle_now(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_evict_all_idle_now)() };
    }

    /// `vram_command(cmd, verr)` - returns the error text (empty = ok; pre_command prints "ERR %s" when non-empty).
    pub fn vram_command_run(&self, cmd: &str) -> String {
        let mut buf = [0u8; 256];
        // SAFETY: the export writes at most cap-1 bytes + a NUL into buf.
        let n = unsafe {
            (self.f_vram_command_run)(cmd.as_ptr().cast(), buf.as_mut_ptr().cast(), buf.len())
        };
        let n = (n.max(0) as usize).min(buf.len() - 1);
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }

    /// The periodic expert-profile save gate (heat non-empty + cadence elapsed -> save_profile("periodic")).
    pub fn profile_save_periodic(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_profile_save_periodic)() };
    }

    /// The per-request low-VRAM warning (meminfo + g_req_vram_free_mib store + one-shot stderr line).
    pub fn low_vram_warning(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_low_vram_warning)() };
    }

    /// stop_req=false + the Rust driver's clear_stop + err.clear() (generate.cpp:13992-13996).
    pub fn pre_reset_state(&self) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_pre_reset_state)() };
    }

    /// sl.pf_live.push_back(x) - the three sampling branches' log append.
    pub fn pf_live_push(&self, slot: i32, x: i32) {
        // SAFETY: forwarder null-checks.
        unsafe { (self.f_pf_live_push)(slot, x) };
    }

    /// MtpDrafter::prefill(r_rows, nxt, n, cell) - the multi-row window's MTP seeding (the batched finish's
    /// non-DFlash2 path). true = seeded.
    pub fn mtp_prefill(
        &self,
        slot: i32,
        r_rows: *const f32,
        nxt: &[i32],
        n: i64,
        cell: i64,
    ) -> Result<(), String> {
        let mut err = [0u8; 512];
        // SAFETY: the export null-checks slot/nxt; err is 512 bytes.
        let rc = unsafe {
            (self.f_mtp_prefill)(
                slot,
                r_rows,
                nxt.as_ptr(),
                n,
                cell,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(q3c_err(&err));
        }
        Ok(())
    }

    /// MtpDrafter::draft_first(1, r_rows, token, cell, ...) - the non-DFlash2 admission's seeding draft. n_drafts_out
    /// points into the row (off_n_drafts); drafts spans the slot's draft array.
    pub fn draft_first(
        &self,
        slot: i32,
        r_rows: *const f32,
        token: i32,
        cell: i64,
        drafts: &mut [i32],
        min_p: f32,
        n_drafts_out: *mut c_int,
    ) -> Result<(), String> {
        let mut err = [0u8; 512];
        // SAFETY: the export null-checks slot/drafts; err is 512 bytes.
        let rc = unsafe {
            (self.f_draft_first)(
                slot,
                r_rows,
                token,
                cell,
                drafts.as_mut_ptr(),
                min_p,
                n_drafts_out,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(q3c_err(&err));
        }
        Ok(())
    }

    /// The eos id list behind a config snapshot (fixed after parsing; the pointer outlives the run).
    pub fn eos(&self, c: &BatchConfig) -> &[i64] {
        if c.eos_ptr.is_null() || c.eos_n <= 0 {
            return &[];
        }
        // SAFETY: eos_ptr/eos_n come from the engine's own o.eos_ids vector, fixed for the process.
        unsafe { std::slice::from_raw_parts(c.eos_ptr, c.eos_n as usize) }
    }
}

static SHARED_OPS: OnceLock<Option<BatchOps>> = OnceLock::new();

/// batch_mu held for the duration of a transcribed transition (the C++ cancel closure locks it per call; the
/// overlap worker takes the same mutex around decode slices, so these serialize against it). Non-recursive: never
/// construct one while the calling thread already holds the mutex (no Rust path does - cancels run between steps).
pub struct MuGuard<'a>(&'a BatchOps);

impl<'a> MuGuard<'a> {
    /// Locks batch_mu; unlocks on drop. SAFETY: the calling thread must not already hold it (see the type docs).
    pub unsafe fn new(ops: &'a BatchOps) -> Self {
        // SAFETY: forwarder null-checks; the lock is a plain std::mutex acquisition.
        unsafe { (ops.f_mu_lock)() };
        Self(ops)
    }
}

impl Drop for MuGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: pairs with new()'s lock on the same thread.
        unsafe { (self.0.f_mu_unlock)() };
    }
}

/// The process-wide ops handle, opened once on first use: every call-site rewire (step 2d onward) reaches the
/// forwarders through it instead of threading an ops reference. Absence means the symbols are missing - which
/// install_driver would already have refused - so callers fall back to the raw exports.
pub fn shared_ops(handle: *mut c_void) -> Option<&'static BatchOps> {
    SHARED_OPS
        .get_or_init(|| unsafe { BatchOps::open(handle).ok().flatten() })
        .as_ref()
}

/// Startup check for `engine.rs`: the forwarders' presence (the region may still be pending). Never fails the
/// engine on a pending state - only missing symbols are errors.
pub fn ops_status(handle: *mut c_void) -> Result<String, String> {
    match unsafe { BatchOps::open(handle) }? {
        // SAFETY: dev() re-reads the engine's live struct; ver null means the region is pending.
        Some(o) if !unsafe { o.dev() }.ver.is_null() => {
            // SAFETY: as above.
            Ok(format!(
                "batch ops live (r_stride {})",
                unsafe { o.dev() }.r_stride
            ))
        }
        Some(_) => Ok("batch ops present; the batch region is not live yet".to_string()),
        None => Ok("absent".to_string()),
    }
}

/// Port of `strata::core::batch_window_canonicalize` (batch_rows.hpp:47): sorts one window's contiguous slot
/// groups into ascending ID order, keeping rows/tokens/pos parallel. Precondition: every slot's rows form one
/// contiguous run. Idempotent - an already-canonical window is left untouched.
pub fn batch_window_canonicalize(rows: &mut [i32], tokens: &mut [i32], pos: &mut [i64]) {
    let s = rows.len();
    if s < 2 {
        return;
    }
    // The group starts: a new group is any row whose ID differs from its predecessor.
    let mut start: Vec<usize> = vec![0];
    for t in 1..s {
        if rows[t] != rows[t - 1] {
            start.push(t);
        }
    }
    let n = start.len();
    let mut g = 1;
    while g < n {
        if g > 0 && rows[start[g]] < rows[start[g - 1]] {
            let base = start[g - 1];
            let len_hi = start[g] - base;
            let len_lo = (if g + 1 < n { start[g + 1] } else { s }) - start[g];
            // The two groups trade places as blocks in all three arrays (slice::rotate(pivot) is std::rotate).
            rows[base..base + len_hi + len_lo].rotate_left(len_hi);
            tokens[base..base + len_hi + len_lo].rotate_left(len_hi);
            pos[base..base + len_hi + len_lo].rotate_left(len_hi);
            start[g - 1] = base;
            start[g] = base + len_lo;
            g -= 1; // the moved-up group keeps bubbling against its new neighbours
        } else {
            g += 1;
        }
    }
}

// ---- qwen4exp-3c step 1f: the orchestrator. Rust drives one batch window through BatchView + BatchOps, a
// faithful transcription of generate.cpp's batch_step (the C++ lambda stays for the legacy stdin loop only).
// Timing counters live here - the C++ BatchState's bt_* fields belong to that legacy path now.

#[derive(Clone, Copy)]
struct EmitBt {
    slot: i32,
    tok: i32,
    out: i32,
}

struct EmitDone {
    slot: i32,
    produced: i64,
    reason: &'static str,
    ms: f64,
    clear_cache: bool,
    da: i64,
    doff: i64,
}

/// The async emit leg's boxed state; post_trampoline takes ownership back and drops it.
struct PostEmitBox {
    bts: Vec<EmitBt>,
    dones: Vec<EmitDone>,
    release_slots: Vec<i32>,
    sessions: *const *mut c_void,
    ops: *const BatchOps,
}

/// The emit leg (shared by the inline and PostEmitWorker paths): BT/BDONE protocol lines, cache clears,
/// pool releases, the POOL report. Runs on the worker thread when a window has live slots left to draft.
unsafe fn run_post_emit(b: &PostEmitBox) {
    for eb in &b.bts {
        (*b.ops).push_id(eb.slot, eb.tok);
        println!("BT {} {}", eb.slot, eb.out);
    }
    for ed in &b.dones {
        if ed.doff > 0 {
            println!(
                "BDONE {} {} {} {:.1} {} {}",
                ed.slot, ed.produced, ed.reason, ed.ms, ed.da, ed.doff
            );
        } else {
            println!(
                "BDONE {} {} {} {:.1}",
                ed.slot, ed.produced, ed.reason, ed.ms
            );
        }
        if ed.clear_cache {
            let _ = (*b.ops).clear_slot(ed.slot, 1);
        }
    }
    for i in 0..b.release_slots.len() {
        let sess = unsafe { *b.sessions.add(b.release_slots[i] as usize) };
        (*b.ops).pool_release(sess);
    }
    (*b.ops).pool_report();
}

unsafe extern "C" fn post_trampoline(user: *mut c_void) {
    // SAFETY: install_driver leaked one box per submission and the worker runs it exactly once.
    let b = unsafe { Box::from_raw(user as *mut PostEmitBox) };
    run_post_emit(&b);
}

/// The timing line's baselines, taken when the windows counter is zero (C++ :12287-region).
struct BatchBase {
    stage_wait: Vec<f64>,
    stage_pool: Vec<f64>,
    wait0: f64,
    pool0: f64,
    miss0: i64,
    hits0: i64,
    pcie0: i64,
    cpu_ent0: i64,
    off_ent0: i64,
    a_rounds0: i64,
    a_swapped0: i64,
}

pub struct BatchDriver {
    handle: *mut c_void,
    view: Option<BatchView>,
    ops: BatchOps,
    cfg: BatchConfig,
    hist_stage: Vec<i32>,
    // the timing mirrors (Rust-owned; see the module note above)
    bt_run: f64,
    bt_commit: f64,
    bt_emit: f64,
    bt_adapt_wait: f64,
    bt_windows: i64,
    bt_rows: i64,
    bt_tokens: i64,
    bt_accepted: i64,
    ba_window: i64,
    bt_adapt_rounds: i64,
    bt_adapt_swaps: i64,
    bt_start: Option<std::time::Instant>,
    base: Option<BatchBase>,
}

impl BatchDriver {
    fn new(handle: *mut c_void, ops: BatchOps) -> Self {
        BatchDriver {
            handle,
            view: None,
            ops,
            cfg: BatchConfig::default(),
            hist_stage: Vec::new(),
            bt_run: 0.0,
            bt_commit: 0.0,
            bt_emit: 0.0,
            bt_adapt_wait: 0.0,
            bt_windows: 0,
            bt_rows: 0,
            bt_tokens: 0,
            bt_accepted: 0,
            ba_window: 0,
            bt_adapt_rounds: 0,
            bt_adapt_swaps: 0,
            bt_start: None,
            base: None,
        }
    }

    /// The view's facts fill when the engine reaches its batch region; open lazily on the first window.
    fn ensure_open(&mut self) -> Result<(), String> {
        if self.view.is_some() {
            return Ok(());
        }
        // SAFETY: read-only symbol resolution + snapshot; the engine frame outlives every reader call.
        let v =
            unsafe { BatchView::open(self.handle) }?.ok_or("the batch region is not live yet")?;
        self.cfg = self.ops.config();
        self.view = Some(v);
        Ok(())
    }

    /// One window: true = ran (or nothing to run), false = failed (the ERR line already went to stdout).
    pub fn step(&mut self) -> bool {
        if let Err(e) = self.ensure_open() {
            eprintln!("talus-qwen4exp: batch driver: {e}");
            return false;
        }
        // SAFETY: the view borrows the engine's frame, live for the whole loop.
        unsafe { self.step_inner() }
    }

    #[allow(clippy::too_many_lines)]
    unsafe fn step_inner(&mut self) -> bool {
        let view = self.view.as_ref().unwrap();
        let ops = &self.ops;
        let cfg = self.cfg;
        let dev = ops.dev();
        let n_slots = view.n_slots();
        if n_slots == 0 {
            return true;
        }
        if dev.slot_sessions.is_null() {
            eprintln!("talus batch: the session table is not live (slot_sessions null)");
            println!("ERR batch window: the session table is not live");
            return false;
        }
        let kvt_base = cfg.k_verify_max_t_base as usize;
        let bmax = ops.max_t();
        let batch_mtp = cfg.batch_mtp != 0;

        // ---- the pool-full end: every cell a lane's rows may write must be backed (C++ :12263-region)
        for b in 0..n_slots {
            if !view.slot_active(b) {
                continue;
            }
            let sess = *dev.slot_sessions.add(b);
            if ops.pool_reserve(sess, view.slot_p(b) + cfg.k_verify_max_t_base as i64, -1) {
                continue;
            }
            eprintln!(
                "talus batch: KV pool full: slot {b} ends at {} tokens",
                view.slot_p(b)
            );
            println!(
                "BDONE {} {} pool {:.1}",
                b,
                view.slot_produced(b),
                ops.slot_ms(b as i32)
            );
            view.set_active(b, false);
            view.set_cached(b, false);
            let _ = ops.clear_slot(b as i32, 0);
            view.set_used(b, ops.used_bump());
            ops.pool_release(sess);
        }

        // ---- row packing: rotation, per-slot draft rows, pad-bucket quantization (C++ :12290-region)
        let mut first = vec![0i32; kvt_base];
        let mut active = vec![0i32; kvt_base];
        let mut packed_rows = vec![0i32; kvt_base];
        let mut real_rows_by_slot = vec![1i32; n_slots];
        let pad_bucket = match std::env::var("TALUS_BATCH_PAD_BUCKET") {
            Err(_) => true,
            Ok(v) => !v.starts_with('0'),
        };
        let active_total = (0..n_slots).filter(|&b| view.slot_active(b)).count() as i32;
        let slot_mtp_t = if batch_mtp {
            std::cmp::min(
                if cfg.mtp_max_t > 0 {
                    cfg.mtp_max_t
                } else {
                    cfg.spec as i64
                },
                cfg.k_verify_max_t_base as i64,
            ) as i32
        } else {
            1
        };
        let slot_row_cap = |n_act: i32, idx: i32| -> i32 {
            if !batch_mtp || n_act <= 0 {
                return 1;
            }
            if n_act == 1 {
                return slot_mtp_t;
            }
            let base = bmax / n_act;
            let rem = bmax % n_act;
            if n_act <= cfg.dflash_batch_max_c {
                return (base + i32::from(idx < rem)).clamp(2, slot_mtp_t);
            }
            if n_act == 2 {
                return std::cmp::min(4, slot_mtp_t);
            }
            if n_act <= 4 {
                return std::cmp::min(3, slot_mtp_t);
            }
            (base + i32::from(idx < rem)).clamp(2, slot_mtp_t)
        };

        // kVerifyMaxT-sized like C++: bmax can exceed kVerifyMaxTBase when the resident tier lifts it.
        let kvmt = cfg.k_verify_max_t as usize;
        let mut rows = vec![0i32; kvmt];
        let mut tok = vec![0i32; kvmt];
        let mut pos = vec![0i64; kvmt];
        let mut outb = vec![0i32; kvmt];
        let mut s = 0usize;
        let mut a_count = 0usize;
        let mut next_slot = view.next_slot();
        for offset in 0..n_slots {
            if a_count >= kvt_base || s + if batch_mtp { 2 } else { 1 } > bmax as usize {
                break;
            }
            let b = (next_slot + offset) % n_slots;
            if !view.slot_active(b) {
                continue;
            }
            first[a_count] = s as i32;
            active[a_count] = b as i32;
            rows[s] = b as i32;
            tok[s] = view.slot_x(b);
            pos[s] = view.slot_p(b);
            s += 1;
            let mut nr = 1i32;
            if batch_mtp {
                if !view.slot_draft_ready(b) {
                    println!("ERR batch MTP: a live slot has no draft");
                    return false;
                }
                // Rank by slot ID among the active slots, not scan position (C++ :12328-region).
                let rank = (0..b).filter(|&r| view.slot_active(r)).count() as i32;
                let cap = slot_row_cap(active_total, rank);
                let avail = std::cmp::max(0, bmax - s as i32);
                let max_d = std::cmp::min(view.slot_n_drafts(b), cap - 1).min(avail);
                for j in 0..max_d {
                    if view.slot_p(b) + 1 + j as i64 >= cfg.max_context
                        || view.slot_produced(b) + 1 + j as i64 >= view.slot_max_new(b)
                    {
                        break;
                    }
                    // The draft array lives in the slot; read it through its facts offset.
                    let d = view.slot_draft_ptr(b).map(|dp| {
                        // SAFETY: k_verify_max_t entries, the engine's own array.
                        unsafe { *dp.add(j as usize) }
                    });
                    rows[s] = b as i32;
                    tok[s] = d.unwrap_or(0);
                    pos[s] = view.slot_p(b) + 1 + j as i64;
                    s += 1;
                    nr += 1;
                }
                real_rows_by_slot[b] = nr;
                // Quantize packed row counts when >= 2 slots are active (graph-capture explosion guard).
                if pad_bucket && active_total >= 2 {
                    let max_room = std::cmp::min(cap, 1 + avail);
                    let target_nr = if cap <= 4 {
                        max_room
                    } else if active_total == 2 {
                        if nr <= 3 {
                            std::cmp::min(3, max_room)
                        } else if nr <= 4 {
                            std::cmp::min(4, max_room)
                        } else if nr <= 5 {
                            std::cmp::min(5, max_room)
                        } else {
                            max_room
                        }
                    } else if nr <= 3 {
                        std::cmp::min(3, max_room)
                    } else {
                        max_room
                    };
                    let sess = *dev.slot_sessions.add(b);
                    let max_cell = std::cmp::min(cfg.max_context, ops.session_max_cells(sess));
                    while nr < target_nr
                        && s < bmax as usize
                        && (view.slot_p(b) + nr as i64) < max_cell
                    {
                        rows[s] = b as i32;
                        tok[s] = 0;
                        pos[s] = view.slot_p(b) + nr as i64;
                        s += 1;
                        nr += 1;
                    }
                }
            } else {
                real_rows_by_slot[b] = nr;
            }
            let nr_real = real_rows_by_slot[b];
            self.bt_tokens += nr_real as i64 - 1; // a slot-window proposes every drafted token
            view.add_drafts_offered(b, nr_real as i64 - 1);
            packed_rows[a_count] = nr;
            a_count += 1;
        }
        if batch_mtp && a_count > 0 {
            next_slot = if active_total > a_count as i32 {
                ((active[a_count - 1] as usize) + 1) % n_slots
            } else {
                ((active[0] as usize) + 1) % n_slots
            };
            view.set_next_slot(next_slot);
        }
        if s == 0 {
            return true;
        }

        // ---- canonical form: one layout per active set, whatever the rotation packed (C++ :12385-region)
        batch_window_canonicalize(&mut rows[..s], &mut tok[..s], &mut pos[..s]);
        let mut a2 = 0usize;
        let mut t = 0usize;
        while t < s {
            active[a2] = rows[t];
            first[a2] = t as i32;
            let t0 = t;
            while t < s && rows[t] == rows[t0] {
                t += 1;
            }
            packed_rows[a2] = (t - t0) as i32;
            a2 += 1;
        }

        // ---- progress heartbeat + the adaptive tier's pre-window tick (C++ :12403-region)
        let was_busy = ops.progress_busy(-1);
        ops.progress_busy(1);
        ops.drive_reset();
        ops.apply_pending(false);
        let ds_pre = ops.drive_stats();
        if ds_pre.ajob_on != 0 && !view.in_prompt_read() {
            let ta = std::time::Instant::now();
            if let Err(e) = ops.adapt_tick() {
                println!("ERR {e}");
                return false;
            }
            self.bt_adapt_wait += ta.elapsed().as_secs_f64() * 1000.0;
        }
        if self.bt_windows == 0 {
            let mut stats = vec![BatchStageStat::default(); 8];
            let n_st = ops.stage_stats(&mut stats) as usize;
            let ds = ops.drive_stats();
            let (wait0, pool0) = ops.ver_ms();
            self.base = Some(BatchBase {
                stage_wait: stats[..n_st].iter().map(|x| x.ms_wait).collect(),
                stage_pool: stats[..n_st].iter().map(|x| x.ms_pool).collect(),
                wait0,
                pool0,
                miss0: ds.multi_misses,
                hits0: ds.cache_hits,
                pcie0: ds.pcie_experts,
                cpu_ent0: ds.multi_entries,
                off_ent0: ds.offload_entries,
                a_rounds0: ds.a_rounds,
                a_swapped0: ds.a_swapped,
            });
            self.bt_start = Some(std::time::Instant::now());
        }

        // ---- penalty history rows (C++ :12435-region); w0 predates them: bt_run covers upload + event + window
        let w0 = std::time::Instant::now();
        let mut batch_hist_n = 0i32;
        for ai in 0..a_count {
            let sp = ops.slot_sampling(active[ai]);
            if let Ok(sp) = sp {
                if sp.penalty_last_n > 0
                    && (sp.penalty_repeat != 1.0
                        || sp.penalty_freq != 0.0
                        || sp.penalty_present != 0.0)
                {
                    batch_hist_n = std::cmp::max(
                        batch_hist_n,
                        std::cmp::min(sp.penalty_last_n, cfg.k_penalty_window_cap),
                    );
                }
            }
        }
        if batch_hist_n > 0 {
            let h = batch_hist_n as usize;
            if self.hist_stage.is_empty() {
                // SAFETY-free: cap*kvt entries, the C++ twin is kHistSlots at :8928.
                self.hist_stage =
                    vec![-1; (cfg.k_penalty_window_cap as usize) * (cfg.k_verify_max_t as usize)];
            }
            for ai in 0..a_count {
                let b = active[ai] as usize;
                let sp = ops.slot_sampling(active[ai]).unwrap_or_default();
                if sp.penalty_last_n > 0
                    && (sp.penalty_repeat != 1.0
                        || sp.penalty_freq != 0.0
                        || sp.penalty_present != 0.0)
                {
                    let ids = view.slot_ids(b);
                    let f = first[ai] as usize;
                    crate::qwen4exp::verify_mtp::penalty_rows(
                        &ids,
                        &tok[f..f + packed_rows[ai] as usize],
                        packed_rows[ai] as usize,
                        h,
                        &mut self.hist_stage[f * h..(f + packed_rows[ai] as usize) * h],
                    );
                }
            }
            if let Err(e) = ops.upload_hist(&self.hist_stage[..s * h]) {
                println!("ERR batch penalty history H2D failed");
                let _ = e;
                return false;
            }
            let _ = ops.set_history(dev.d_hist.cast(), batch_hist_n);
        } else {
            let _ = ops.set_history(std::ptr::null(), 0);
        }

        // ---- overlap: the pre-consumed event gates this window (C++ :12466-region)
        let consumed_pre = ops.take_pre_event();
        if !consumed_pre.is_null() {
            ops.set_wait_event(consumed_pre);
        }

        // ---- the window itself (greedy over the S rows)
        let pool_fn: PoolMultiFn = Some(std::mem::transmute::<
            *mut c_void,
            unsafe extern "C" fn(*mut c_void, *const f32, *const i32, i64, i64, *mut f32, i64),
        >(dev.win_pool_fn));
        let run_rc = ops.run_slot_rows(
            &rows[..s],
            &tok[..s],
            &pos[..s],
            pool_fn,
            dev.win_pool_user,
            &mut outb[..s],
        );
        let ds_after = ops.drive_stats();
        if run_rc.is_err() || ds_after.failed != 0 {
            // C++: `!run_slot_rows(...) || drive.d.failed`, and the latch's message wins when present.
            let msg = match (run_rc, ds_after.failed != 0 && !ds_after.fail.is_null()) {
                (_, true) => {
                    // SAFETY: the engine's latched failure message.
                    std::ffi::CStr::from_ptr(ds_after.fail)
                        .to_string_lossy()
                        .into_owned()
                }
                (Err(e), false) => e,
                (Ok(()), false) => "batch window failed".to_string(),
            };
            println!("ERR {msg}");
            return false;
        }
        let w1 = std::time::Instant::now();

        // ---- the adaptive VRAM tier on its own thread beside the commit (C++ :12488-region)
        let mut adapt_started = false;
        if ds_after.usage_empty == 0
            && ds_after.ajob_on == 0
            && !view.in_prompt_read()
            && {
                self.ba_window += 1;
                self.ba_window % cfg.adapt_every.max(1) == 0
            }
            && ops.pending_count() == 0
        {
            ops.adapt_start();
            adapt_started = true;
        }

        // ---- keep acceptance: drafts that match the target picks and fit bounds (C++ :12491-region)
        let mut keep = vec![0i32; n_slots];
        for ai in 0..a_count {
            let b = active[ai] as usize;
            let i = first[ai] as usize;
            let nr = real_rows_by_slot[b];
            let eos_ids = ops.eos(&cfg);
            let mut k_acc = 1i32;
            if batch_mtp {
                for j in 0..nr - 1 {
                    let y = outb[i + j as usize];
                    let eos = !view.slot_pf_ignore_eos(b) && eos_ids.contains(&(y as i64));
                    if eos
                        || view.slot_stop(b)
                        || view.slot_produced(b) + k_acc as i64 + 1 > view.slot_max_new(b)
                        || view.slot_p(b) + k_acc as i64 + 1 > cfg.max_context
                    {
                        break;
                    }
                    if y != tok[i + j as usize + 1] {
                        break;
                    }
                    k_acc += 1;
                }
            }
            keep[b] = k_acc;
        }
        let commit_r = if batch_mtp {
            ops.commit_prefixes(&keep)
        } else {
            ops.commit_slots()
        };
        if let Err(e) = commit_r {
            println!("ERR {e}");
            return false;
        }
        let w2 = std::time::Instant::now();
        self.bt_run += w1.duration_since(w0).as_secs_f64() * 1000.0;
        self.bt_commit += w2.duration_since(w1).as_secs_f64() * 1000.0;
        self.bt_windows += 1;
        for ai in 0..a_count {
            let b = active[ai] as usize;
            self.bt_rows += keep[b] as i64;
            self.bt_accepted += keep[b] as i64 - 1;
            view.add_drafts_accepted(b, keep[b] as i64 - 1);
        }

        // ---- emit construction: BT records + done reasons (C++ :12528-region)
        let mut release_slots: Vec<i32> = Vec::new();
        let mut bts: Vec<EmitBt> = Vec::with_capacity(s);
        let mut dones: Vec<EmitDone> = Vec::new();
        for ai in 0..a_count {
            let b = active[ai] as usize;
            let nr_real = real_rows_by_slot[b];
            let f = first[ai] as usize;
            let mut nf = false; // #879: a row held non-finite logits: the slot ends, nothing emitted
            for r in f..f + nr_real as usize {
                nf |= ops.nonfinite(r as i32);
            }
            if nf {
                eprintln!(
                    "talus batch: non-finite logits (#879) in slot {b} at position {}: it ends \
                     (BDONE nonfinite) and the next request reads its prompt from token 0",
                    pos[f]
                );
                dones.push(EmitDone {
                    slot: b as i32,
                    produced: view.slot_produced(b),
                    reason: "nonfinite",
                    ms: ops.slot_ms(b as i32),
                    clear_cache: true,
                    da: 0, // filled below from the slot's counters
                    doff: 0,
                });
                let da = view.slot_drafts_accepted(b);
                let doff = view.slot_drafts_offered(b);
                dones.last_mut().unwrap().da = da;
                dones.last_mut().unwrap().doff = doff;
                view.set_active(b, false);
                view.set_cached(b, false);
                release_slots.push(b as i32);
                ops.set_nan_flush();
                continue;
            }
            for j in 0..keep[b] {
                let y = outb[f + j as usize];
                bts.push(EmitBt {
                    slot: b as i32,
                    tok: tok[f + j as usize],
                    out: y,
                });
                view.inc_produced(b);
                let eos_ids = ops.eos(&cfg);
                let eos = !view.slot_pf_ignore_eos(b) && eos_ids.contains(&(y as i64));
                let fin: Option<&'static str> = if eos {
                    Some("stop")
                } else if view.slot_stop(b) {
                    Some("cancel")
                } else if view.slot_produced(b) >= view.slot_max_new(b)
                    || view.slot_p(b) + 2 > cfg.max_context
                {
                    Some("length")
                } else {
                    None
                };
                if let Some(reason) = fin {
                    let clear = !(cfg.prompt_cache > 0 && !view.slot_tainted(b));
                    view.set_active(b, false);
                    view.set_cached(b, !clear);
                    view.set_used(b, ops.used_bump());
                    dones.push(EmitDone {
                        slot: b as i32,
                        produced: view.slot_produced(b),
                        reason,
                        ms: ops.slot_ms(b as i32),
                        clear_cache: clear,
                        da: 0,
                        doff: 0,
                    });
                    if clear {
                        release_slots.push(b as i32);
                    }
                    break;
                }
                view.set_x(b, y);
                view.add_p(b, 1);
            }
        }

        // ---- post-emit dispatch + drafts (C++ :12569-region)
        let mut submitted = false;
        if batch_mtp {
            let still: Vec<usize> = (0..a_count)
                .filter(|&ai| view.slot_active(active[ai] as usize))
                .collect();
            if !still.is_empty() {
                let boxed = Box::new(PostEmitBox {
                    bts,
                    dones,
                    release_slots,
                    sessions: dev.slot_sessions,
                    ops: ops as *const BatchOps,
                });
                ops.post_submit(post_trampoline, Box::into_raw(boxed).cast());
                submitted = true;
            } else {
                run_post_emit(&PostEmitBox {
                    bts,
                    dones,
                    release_slots,
                    sessions: dev.slot_sessions,
                    ops,
                });
            }
            // Match slot_row_cap so drafts only cover what the next window will verify (C++ :12612-region).
            let active_after = (0..n_slots).filter(|&b| view.slot_active(b)).count() as i32;
            let draft_cap = if active_after <= 1 {
                slot_mtp_t
            } else if active_after <= cfg.dflash_batch_max_c {
                ((bmax + active_after - 1) / active_after).clamp(2, slot_mtp_t)
            } else if active_after == 2 {
                std::cmp::min(4, slot_mtp_t)
            } else if active_after <= 4 {
                std::cmp::min(3, slot_mtp_t)
            } else {
                ((bmax + active_after - 1) / active_after).clamp(2, slot_mtp_t)
            };
            let want_d = std::cmp::max(1, draft_cap - 1);
            let any_coupled = still
                .iter()
                .any(|&ai| ops.slot_coupled(active[ai]).unwrap_or(false));
            let stride = dev.r_stride as usize;
            let dflash_batch_now =
                !still.is_empty() && still.len() as i32 <= cfg.dflash_batch_max_c;
            if (still.len() as i32 >= 2 || dflash_batch_now) && !any_coupled {
                let final_r = ops.final_r();
                let mut reqs: Vec<TkP4SlotDraftReq> = Vec::with_capacity(still.len());
                for &ai in &still {
                    let b = active[ai] as usize;
                    let f = first[ai] as usize;
                    reqs.push(TkP4SlotDraftReq {
                        slot: b as i32,
                        slot_mtp: *dev.slot_mtp.add(b),
                        r_rows: if final_r.is_null() {
                            std::ptr::null()
                        } else {
                            final_r.add(f * stride)
                        },
                        tokens: outb.as_ptr().add(f),
                        p: pos[f],
                        keep: keep[b],
                        max_drafts: want_d,
                        min_p: cfg.spec_min_p as f32,
                        drafts: view.slot_draft_ptr(b).unwrap_or(std::ptr::null_mut()),
                        n_drafts: view.slot_n_drafts_ptr(b).unwrap_or(std::ptr::null_mut()),
                    });
                }
                if let Err(e) = ops.draft_slots(&reqs) {
                    let _ = ops.wait_commit();
                    eprintln!("ERR batch MTP: {e}");
                    println!("ERR batch MTP: {e}");
                    return false;
                }
                for &ai in &still {
                    view.set_draft_ready(active[ai] as usize, true);
                }
            } else {
                for &ai in &still {
                    let b = active[ai] as usize;
                    let f = first[ai] as usize;
                    if let Err(e) = ops
                        .set_max_drafts(b as i32, want_d)
                        .and_then(|_| ops.copy_r(b as i32, first[ai] as i64, keep[b]))
                    {
                        let _ = ops.wait_commit();
                        eprintln!("ERR batch MTP slot {b}: {e}");
                        println!("ERR batch MTP slot {b}: {e}");
                        return false;
                    }
                    if let Err(e) = ops.draft(
                        b as i32,
                        keep[b],
                        &outb[f..f + keep[b] as usize],
                        pos[f],
                        keep[b] - 1,
                        // SAFETY: the slot's own draft array (k_verify_max_t entries).
                        unsafe {
                            std::slice::from_raw_parts_mut(
                                view.slot_draft_ptr(b).unwrap(),
                                cfg.k_verify_max_t_base as usize,
                            )
                        },
                        cfg.spec_min_p as f32,
                        view.slot_n_drafts_ptr(b).unwrap(),
                    ) {
                        let _ = ops.wait_commit();
                        eprintln!("ERR batch MTP slot {b}: {e}");
                        println!("ERR batch MTP slot {b}: {e}");
                        return false;
                    }
                    view.set_draft_ready(b, true);
                }
            }
        } else {
            run_post_emit(&PostEmitBox {
                bts,
                dones,
                release_slots,
                sessions: dev.slot_sessions,
                ops,
            });
        }

        // ---- the commit's wait + the emit leg's join (C++ :12678-region)
        let wc0 = std::time::Instant::now();
        if let Err(e) = ops.wait_commit() {
            println!("ERR {e}");
            return false;
        }
        self.bt_commit += wc0.elapsed().as_secs_f64() * 1000.0;
        if submitted {
            ops.post_wait();
        }
        if !consumed_pre.is_null() {
            let _ = ops.sync_dec_event();
        }
        self.bt_emit += w2.elapsed().as_secs_f64() * 1000.0;

        // ---- the adaptive round joins (C++ :12695-region)
        if adapt_started {
            let wa = std::time::Instant::now();
            if let Err(e) = ops.adapt_join() {
                println!("ERR {e}");
                return false;
            }
            self.bt_adapt_rounds += 1;
            self.bt_adapt_swaps += ops.pending_count();
            ops.apply_pending(true);
            self.bt_adapt_wait += wa.elapsed().as_secs_f64() * 1000.0;
        }
        ops.progress_busy(i32::from(was_busy));

        // ---- the timing line once the slots go idle (C++ :12708-region)
        let still_on = (0..n_slots).any(|b| view.slot_active(b));
        if !still_on && self.bt_windows > 0 {
            self.timing_line(&ds_after);
        }
        true
    }

    #[allow(clippy::too_many_lines)]
    unsafe fn timing_line(&mut self, ds: &BatchDriveStats) {
        let w = self.bt_windows as f64;
        let wall = self
            .bt_start
            .map(|t0| t0.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let l = self.cfg.n_layers as f64;
        let base = self.base.take();
        let (stage_wait, stage_pool) = match &base {
            Some(b) => (b.stage_wait.clone(), b.stage_pool.clone()),
            None => (vec![0.0; 8], vec![0.0; 8]),
        };
        let e_vram = (ds.cache_hits - base.as_ref().map(|b| b.hits0).unwrap_or(0)) as f64;
        let e_pcie = (ds.offload_entries - base.as_ref().map(|b| b.off_ent0).unwrap_or(0)) as f64;
        let e_cpu = (ds.multi_entries - base.as_ref().map(|b| b.cpu_ent0).unwrap_or(0)) as f64;
        let e_all = (e_vram + e_pcie + e_cpu).max(1.0);
        let mut stats = vec![BatchStageStat::default(); 8];
        let n_st = self.ops.stage_stats(&mut stats) as usize;
        let mut per_stage = String::new();
        for k in 0..n_st {
            if k > 0 {
                per_stage.push_str(", ");
            }
            let dev_id = if k == 0 { 0 } else { stats[k].dev };
            per_stage.push_str(&format!(
                "CUDA{dev_id} wait {:.2} + pool {:.2}",
                (stats[k].ms_wait - stage_wait.get(k).copied().unwrap_or(0.0)) / w,
                (stats[k].ms_pool - stage_pool.get(k).copied().unwrap_or(0.0)) / w
            ));
        }
        let adapt_txt = if ds.usage_empty == 0 && ds.ajob_on != 0 {
            format!(
                "; adaptive tier (async): {} rounds started, {} experts swapped in",
                ds.a_rounds - base.as_ref().map(|b| b.a_rounds0).unwrap_or(0),
                ds.a_swapped - base.as_ref().map(|b| b.a_swapped0).unwrap_or(0)
            )
        } else if ds.usage_empty == 0 {
            format!(
                "; adaptive tier: {} rounds, {} experts swapped in",
                self.bt_adapt_rounds, self.bt_adapt_swaps
            )
        } else {
            String::new()
        };
        let (vw, vp) = self.ops.ver_ms();
        let (wait0, pool0) = (
            base.as_ref().map(|b| b.wait0).unwrap_or(0.0),
            base.as_ref().map(|b| b.pool0).unwrap_or(0.0),
        );
        eprintln!(
            "talus batch: {} windows, avg {:.2} rows, {:.2} ms/window = run {:.2} (CUDA0 GPU-reach wait {:.2} + CPU experts {:.2}) + commit {:.2} + emit {:.2} + adapt wait {:.2}; per stage (ms/window): {per_stage}; per layer-window: CPU experts {:.2}, VRAM hits {:.2}, PCIe {:.2}; routed entries per window: VRAM {:.1} ({:.1}%), PCIe {:.1} ({:.1}%), CPU {:.1} ({:.1}%){adapt_txt}; {:.1} rows/s over {wall:.0} ms of wall time (admissions included)",
            self.bt_windows,
            self.bt_rows as f64 / w,
            (self.bt_run + self.bt_commit + self.bt_emit + self.bt_adapt_wait) / w,
            self.bt_run / w,
            (vw - wait0) / w,
            (vp - pool0) / w,
            self.bt_commit / w,
            self.bt_emit / w,
            self.bt_adapt_wait / w,
            (ds.multi_misses - base.as_ref().map(|b| b.miss0).unwrap_or(0)) as f64 / (w * l),
            (ds.cache_hits - base.as_ref().map(|b| b.hits0).unwrap_or(0)) as f64 / (w * l),
            (ds.pcie_experts - base.as_ref().map(|b| b.pcie0).unwrap_or(0)) as f64 / (w * l),
            e_vram / w,
            100.0 * e_vram / e_all,
            e_pcie / w,
            100.0 * e_pcie / e_all,
            e_cpu / w,
            100.0 * e_cpu / e_all,
            1000.0 * self.bt_rows as f64 / wall.max(1e-9),
        );
        for k in 0..n_st {
            let mut buf = [0u8; 4096];
            let n = self.ops.stage_profile(k as i32, &mut buf);
            if n > 0 {
                eprintln!(
                    "strata batch GPU stages, stage {} (ms/window):{}",
                    k + 1,
                    String::from_utf8_lossy(&buf[..n as usize])
                );
            }
        }
        if self.cfg.batch_mtp != 0 {
            eprintln!(
                "talus batch: MTP proposals accepted {} of {} ({:.1}%)",
                self.bt_accepted,
                self.bt_tokens,
                100.0 * self.bt_accepted as f64 / (self.bt_tokens).max(1) as f64
            );
        }
        self.bt_run = 0.0;
        self.bt_commit = 0.0;
        self.bt_emit = 0.0;
        self.bt_adapt_wait = 0.0;
        self.bt_windows = 0;
        self.bt_rows = 0;
        self.bt_tokens = 0;
        self.bt_accepted = 0;
        self.bt_adapt_rounds = 0;
        self.bt_adapt_swaps = 0;
    }
}

#[repr(C)]
pub struct TkBatchDriverHooks {
    pub step: Option<unsafe extern "C" fn(user: *mut c_void) -> c_int>,
    pub user: *mut c_void,
}

unsafe extern "C" fn batch_driver_step(user: *mut c_void) -> c_int {
    // SAFETY: install_driver leaked the driver; C++ calls this under batch_mu, single-threaded per window.
    let d = &mut *(user as *mut BatchDriver);
    if d.step() {
        1
    } else {
        -1
    }
}

static INSTALLED_DRIVER: std::sync::atomic::AtomicPtr<BatchDriver> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// Drive one batch window directly in Rust under `batch_mu` without bouncing through C++ `serve_ctx.batch_step_fn`.
/// Returns `1` on success, `-1` on error or if uninstalled.
pub unsafe fn drive_step(handle: *mut c_void) -> c_int {
    let ptr = INSTALLED_DRIVER.load(std::sync::atomic::Ordering::Acquire);
    if ptr.is_null() {
        return -1;
    }
    let Some(ops) = shared_ops(handle) else {
        return -1;
    };
    let _g = MuGuard::new(ops);
    if (*ptr).step() {
        1
    } else {
        -1
    }
}

/// Install the Rust orchestrator as serve_ctx.batch_step_fn's driver (generate.cpp routes through it under
/// batch_mu, falling back to the C++ lambda when uninstalled). The view opens lazily on the first window.
pub unsafe fn install_driver(handle: *mut c_void) -> Result<String, String> {
    let ops = BatchOps::open(handle)?.ok_or("the batch forwarders are absent")?;
    type InstallFn = unsafe extern "C" fn(*const TkBatchDriverHooks);
    let f_install: InstallFn = load_sym_from(handle, "tk_qwen4exp_batch_driver_install")?;
    let driver = Box::leak(Box::new(BatchDriver::new(handle, ops)));
    INSTALLED_DRIVER.store(driver, std::sync::atomic::Ordering::Release);
    let hooks = Box::leak(Box::new(TkBatchDriverHooks {
        step: Some(batch_driver_step),
        user: std::ptr::from_mut(driver).cast(),
    }));
    f_install(hooks);
    Ok("the Rust orchestrator drives batch windows from the first window on".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fabricated engine frame: one BatchState-shaped buffer whose `bs` vector points at two fake BSlot rows.
    /// Exercises the offset arithmetic without a GPU or the real library. The vector's start/finish are absolute
    /// addresses into the same buffer (a C++ `std::vector<BSlot>` stores pointers, not offsets).
    #[test]
    fn view_reads_through_facts_offsets() {
        let sizeof_bslot: i64 = 128; // step 2f: room for the pf_* fake fields below inside row0
        let mut state = vec![0u8; 4096];
        // the bs vector object lives at off_bs=512 inside the fake frame; scalars sit at the offsets below
        const OFF_BS: i64 = 512;
        const OFF_ACTIVE: i64 = 0;
        const OFF_X: i64 = 8;
        const OFF_P: i64 = 16;
        const OFF_PRODUCED: i64 = 24;
        const OFF_MAX_NEW: i64 = 32;
        const OFF_N_DRAFTS: i64 = 40;
        const OFF_DRAFT_READY: i64 = 44;
        const OFF_IDS: i64 = 48; // a std::vector<int32_t> object inside the row
        const OFF_PFILLING: i64 = 64; // step 2f: bool / i64 / f64 / vector-object fake fields
        const OFF_PF_N: i64 = 72;
        const OFF_PF_MS: i64 = 80;
        const OFF_LIVE_VEC: i64 = 88;
        let facts = BslotFacts {
            sizeof_bslot,
            k_verify_max_t: 16,
            off_active: OFF_ACTIVE,
            off_x: OFF_X,
            off_p: OFF_P,
            off_produced: OFF_PRODUCED,
            off_max_new: OFF_MAX_NEW,
            off_n_drafts: OFF_N_DRAFTS,
            off_draft_ready: OFF_DRAFT_READY,
            off_ids: OFF_IDS,
            off_bs: OFF_BS,
            off_prefilling: OFF_PFILLING,
            off_pf_n: OFF_PF_N,
            off_pf_ms: OFF_PF_MS,
            ..Default::default()
        };

        let ids = vec![11i32, 22, 33];
        let live = vec![9i32, 9, 9]; // step 2f: a fake trivially-destructible vector to clear
                                     // SAFETY (test): `base` is valid for the buffer's whole life; every address below stays inside it. The
                                     // writes fabricate exactly what C++ would have laid out: two BSlot rows and a vector object over them.
        let base = state.as_mut_ptr();
        unsafe {
            let row0 = base.add(1024);
            let row1 = row0.add(sizeof_bslot as usize);
            row0.write(1u8); // active
            row0.add(OFF_X as usize).cast::<i32>().write(7);
            row0.add(OFF_P as usize).cast::<i64>().write(100);
            row0.add(OFF_PRODUCED as usize).cast::<i64>().write(3);
            row0.add(OFF_MAX_NEW as usize).cast::<i64>().write(96);
            row0.add(OFF_N_DRAFTS as usize).cast::<i32>().write(2);
            row0.add(OFF_DRAFT_READY as usize).write(1u8);
            row0.add(OFF_IDS as usize)
                .cast::<*const i32>()
                .write(ids.as_ptr());
            row0.add(OFF_IDS as usize + 8)
                .cast::<*const i32>()
                .write(ids.as_ptr().add(ids.len()));
            row0.add(OFF_PFILLING as usize).write(1u8);
            row0.add(OFF_LIVE_VEC as usize)
                .cast::<*const i32>()
                .write(live.as_ptr());
            row0.add(OFF_LIVE_VEC as usize + 8)
                .cast::<*const i32>()
                .write(live.as_ptr().add(live.len()));
            row1.write(0u8); // idle slot
            let bs = base.add(OFF_BS as usize).cast::<VecI32_slot>();
            (*bs).start = row0;
            (*bs).finish = row1.add(sizeof_bslot as usize);
        }

        let view = BatchView { facts, state: base };
        assert_eq!(view.n_slots(), 2);
        assert!(view.slot_active(0));
        assert!(!view.slot_active(1));
        assert_eq!(view.slot_x(0), 7);
        assert_eq!(view.slot_p(0), 100);
        assert_eq!(view.slot_produced(0), 3);
        assert_eq!(view.slot_max_new(0), 96);
        assert_eq!(view.slot_n_drafts(0), 2);
        assert!(view.slot_draft_ready(0));
        assert_eq!(view.slot_ids(0), ids);
        assert!(view.slot_ids(1).is_empty());
        assert!(!view.slot_active(9));
        // step 2f: the raw offset accessors + the trivial-vector clear
        assert!(view.slot_read_bool_at(0, OFF_PFILLING));
        view.slot_write_i64_at(0, OFF_PF_N, 42);
        assert_eq!(view.slot_read_i64_at(0, OFF_PF_N), 42);
        view.slot_write_f64_at(0, OFF_PF_MS, 1.25);
        assert_eq!(view.slot_read_f64_at(0, OFF_PF_MS), 1.25);
        unsafe { view.slot_vec_clear(0, OFF_LIVE_VEC) };
        // the fake row starts at base+1024 (the test's layout), so the vector object is row0 + OFF_LIVE_VEC
        let lv = unsafe { &*(base.add(1024 + OFF_LIVE_VEC as usize) as *const VecI32) };
        assert_eq!(lv.start, lv.finish); // emptied in place, contents untouched
        assert_eq!(
            unsafe { std::slice::from_raw_parts(lv.start, live.len()) },
            live
        );
    }

    /// Groups [2:(t,p)], [0:(t,p)], [1:(t,p)] canonicalize to 0,1,2 with the arrays staying parallel.
    #[test]
    fn canonicalize_sorts_groups_and_keeps_arrays_parallel() {
        let mut rows = vec![2i32, 2, 0, 0, 1, 1];
        let mut tok = vec![20i32, 21, 0, 1, 10, 11];
        let mut pos = vec![200i64, 201, 0, 1, 100, 101];
        batch_window_canonicalize(&mut rows, &mut tok, &mut pos);
        assert_eq!(rows, [0, 0, 1, 1, 2, 2]);
        assert_eq!(tok, [0, 1, 10, 11, 20, 21]);
        assert_eq!(pos, [0, 1, 100, 101, 200, 201]);
        // idempotent
        batch_window_canonicalize(&mut rows, &mut tok, &mut pos);
        assert_eq!(rows, [0, 0, 1, 1, 2, 2]);
    }

    /// Single-group and empty windows are untouched; a descending pair swaps.
    #[test]
    fn canonicalize_small_cases() {
        let mut rows = vec![5i32];
        let mut tok = vec![7i32];
        let mut pos = vec![9i64];
        batch_window_canonicalize(&mut rows, &mut tok, &mut pos);
        assert_eq!(rows, [5]);
        let mut rows2: Vec<i32> = vec![];
        batch_window_canonicalize(&mut rows2, &mut tok, &mut pos);
        let (mut r, mut t, mut p) = (vec![1i32, 1, 0], vec![5i32, 6, 4], vec![50i64, 51, 40]);
        batch_window_canonicalize(&mut r, &mut t, &mut p);
        assert_eq!(r, [0, 1, 1]);
        assert_eq!(t, [4, 5, 6]);
        assert_eq!(p, [40, 50, 51]);
    }
}
