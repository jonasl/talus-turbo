//! Shared multi-slot serving driver (`BatchedEngineDriver<E: EngineCore>`).
//!
//! Owns the slot phase state machine (`PendingVision` -> `Prefilling` ->
//! `Decoding`), `InputQueue`/`BSTOP`/`STOP` cancellation draining,
//! `PrefillScheduler`/`DecodeInterleaver`/`LayerYieldPlanner` choreography,
//! optional `main_slot` (solo lane), optional exact-hit batch coalescing, and
//! every canonical stdio wire line (`BPRESUME`, `BPP`, `BPT`, `BPDONE`,
//! `BPADMIT`, `BPERR`, `BT`, `BDONE`, `BADM`, `BEVICT`, `EVICTED`, `SHRUNK`,
//! `RESUME`, `PP`, `T`, `DONE`, `ERR`, `BERR`).
//!
//! Engines implement [`EngineCore`] with only GPU compute, prefix/cache
//! lookup, sampling, and session persistence — zero bespoke scheduling or
//! telemetry formatting.

use std::io::{self, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::batch::{BatchedEngineBackend, PrefillCand, SlotCommand};
use crate::input_queue::InputQueue;
use crate::interleave::{DecodeInterleaver, LayerYieldPlanner, PrefillScheduler};
use crate::request::{parse_slot_request, SlotRequest, SlotRequestError};
use crate::telemetry::{
    write_badm_line, write_bdone_line, write_bevict_line, write_bp_err_line, write_bpadmit_line,
    write_bpdone_line, write_bpp_line, write_bpresume_line, write_bpt_line, write_bt_line,
    write_evict_reply, write_mem_line, write_shrunk_line, write_slot_err_line, write_vms_line,
    BatchDraftStats, BatchPrefillDoneStats, FinishReason,
};
use crate::{write_done_line, write_pp_line, write_resume_line, write_token_line, DoneStats};

/// Identifies either the dedicated solo lane (`Main`, optional) or a batch slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotId {
    Main,
    Batch(usize),
}

impl SlotId {
    #[inline]
    pub const fn batch_index(self) -> Option<usize> {
        match self {
            Self::Main => None,
            Self::Batch(i) => Some(i),
        }
    }
}

/// Lifecycle phase owned by [`BatchedEngineDriver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverSlotPhase {
    PendingVision,
    Prefilling,
    Decoding,
}

/// Driver-owned per-slot record carrying protocol phase, clocks, and counters.
pub struct DriverSlot<S> {
    pub id: SlotId,
    pub is_batch: bool,
    pub is_bprefill: bool,
    pub phase: DriverSlotPhase,
    pub prompt: Vec<i32>,
    pub reuse: usize,
    pub prefill_pos: usize,
    pub prefill_ms: f64,
    pub admit_t0: Instant,
    pub decode_t0: Option<Instant>,
    pub max_new: usize,
    pub emitted: usize,
    pub accepted: usize,
    pub offered: usize,
    pub exact_tok: Option<i32>,
    pub cancelled: bool,
    pub state: S,
}

impl<S> DriverSlot<S> {
    pub fn remaining(&self) -> usize {
        self.prompt.len().saturating_sub(self.prefill_pos)
    }

    pub fn tail_off(&self) -> usize {
        self.prefill_pos.saturating_sub(self.reuse)
    }

    pub fn fresh_total(&self) -> usize {
        self.prompt.len().saturating_sub(self.reuse)
    }
}

/// Result of admitting a [`SlotRequest`] into [`EngineCore`].
pub enum AdmitOutcome<S> {
    /// Request starts prefilling immediately (with `reuse` prefix tokens).
    Prefill {
        reuse: usize,
        exact_tok: Option<i32>,
        state: S,
    },
    /// Request submitted to an async vision encoder; slot enters `PendingVision`.
    PendingVision { state: S },
    /// Prompt cannot be prefilled (empty or over cap); settle with `BPDONE`/`DONE` + `0`.
    RejectWithDone { reuse: usize, finish: FinishReason },
}

/// Result of a completed async vision job polled from [`EngineCore`].
pub enum VisionPollOutcome<S> {
    Ready {
        slot: usize,
        vrow_line: Option<String>,
        vision_total_ms: f64,
        vision_prep_ms: f64,
        reuse: usize,
        exact_tok: Option<i32>,
        state: S,
    },
    Failed {
        slot: usize,
        error: String,
    },
    Cancelled {
        slot: usize,
    },
}

/// First-token sampling outcome produced when the last prefill chunk finishes.
pub struct FirstTokenOutcome {
    pub token: Option<i32>,
    pub hit_eos: bool,
    /// Optional non-fatal/nonfinite finish override (e.g. `FinishReason::NonFinite`).
    pub finish_override: Option<FinishReason>,
}

/// Result of advancing one prefill chunk on `slot`.
pub struct PrefillChunkOutcome {
    /// Number of tokens consumed by this chunk.
    pub consumed: usize,
    /// Elapsed prefill compute time in ms (excluding any yielded decode time).
    pub compute_ms: f64,
    /// Optional override for `DecodeInterleaver::on_prefill_work` (e.g. unyielded tail ms).
    pub credit_ms: Option<f64>,
    /// True if prefill reached the end of the prompt and produced logits/exact token.
    pub done: bool,
    /// Sampled first token when `done == true`.
    pub first: Option<FirstTokenOutcome>,
    /// Optional updated reuse count (e.g. lazy cross-slot prefix reuse before chunk 0).
    pub lazy_reuse: Option<usize>,
    /// True if the engine already flushed its `MEM`/`POOL` report during the chunk.
    pub dirty_mem: bool,
}

/// Failure from a prefill chunk (routes `NonFinite` to `BPDONE ... nonfinite`).
pub struct PrefillError {
    pub finish: Option<FinishReason>,
    pub message: String,
}

impl PrefillError {
    pub fn err(message: impl Into<String>) -> Self {
        Self {
            finish: None,
            message: message.into(),
        }
    }

    pub fn nonfinite(message: impl Into<String>) -> Self {
        Self {
            finish: Some(FinishReason::NonFinite),
            message: message.into(),
        }
    }
}

/// Per-slot output emitted by [`EngineCore::decode_step`].
pub struct DecodeStepEvent {
    pub id: SlotId,
    pub tokens: Vec<i32>,
    pub accepted_delta: usize,
    pub offered_delta: usize,
    pub finish: Option<FinishReason>,
}

/// Outcome of a `SAVE` or `RESTORE` command.
pub enum SessionCommandOutcome {
    Saved {
        n_tokens: usize,
        bytes: u64,
        ms: f64,
    },
    Restored {
        n_tokens: usize,
        bytes: u64,
        ms: f64,
    },
    Error {
        wire_line: String,
    },
}

/// Outcome of a `CLEAR`/`RESET` command.
pub struct ClearOutcome {
    pub cleared_tokens: usize,
    pub reply_line: Option<String>,
}

/// Minimal GPU/model execution trait driven by [`BatchedEngineDriver`].
///
/// All scheduling policy, admission/cancel handshakes, `InputQueue` polling,
/// and canonical wire telemetry live once in [`BatchedEngineDriver`].
pub trait EngineCore {
    /// Engine-private per-slot state (sampling cfg, RNG, grammar matcher, vision rows, etc.).
    type SlotState;

    /// Maximum context length in tokens.
    fn max_context(&self) -> usize;
    /// Number of concurrent batch slots (`>= 1`).
    fn n_slots(&self) -> usize;
    /// Returns `true` if solo `GEN`/`GENI` uses a separate [`SlotId::Main`] lane.
    fn has_separate_main_slot(&self) -> bool {
        false
    }
    /// Returns `true` if this engine supports `--vision` requests.
    fn vision_enabled(&self) -> bool {
        false
    }
    /// Returns `true` if `max_new == 0` should be rejected at parse time.
    fn require_positive_max_new(&self) -> bool {
        false
    }
    /// Optional exact-hit coalescing window when concurrent exact hits arrive together.
    fn exact_coalesce_window(&self) -> Option<(Duration, Duration)> {
        None
    }
    /// Returns `true` if `tok` is an EOS/stop token for `slot` (respecting per-request
    /// `ignore_eos`), used during exact-hit coalescing flush.
    fn is_slot_eos(&self, _slot: &DriverSlot<Self::SlotState>, _tok: i32) -> bool {
        false
    }
    /// Informs cores with a separate [`SlotId::Main`] lane whether it is currently active
    /// before eviction or shrink callbacks run.
    fn sync_main_active(&mut self, _active: bool) {}
    /// Returns `(cells, free, main, slots, kv_mib)` for the `POOL` wire gauge.
    fn pool_report(&self) -> (u64, u64, u64, Vec<u64>, u64);
    /// Total live KV token count across sessions.
    fn total_tokens(&self) -> usize;
    /// Total KV pool token capacity (0 disables KV-growth guard).
    fn kv_pool_tokens(&self) -> usize {
        0
    }
    /// Active KV tokens held by `id` (used for KV-growth guard).
    fn slot_kv_tokens(&self, _id: SlotId) -> usize {
        0
    }
    /// Extra KV rows needed beyond `id`'s already-allocated capacity for `prompt_len`.
    fn slot_kv_growth(&self, id: SlotId, prompt_len: usize) -> usize {
        prompt_len.saturating_sub(self.slot_kv_tokens(id))
    }
    /// Consumes the engine's memory-dirty flag.
    fn take_mem_dirty(&mut self) -> bool {
        false
    }
    /// Whether idle-eviction sweeps run.
    fn idle_evict_enabled(&self) -> bool {
        true
    }
    /// Emits this engine's `MEM` line.
    fn emit_mem(&self, out: &mut dyn Write) -> io::Result<()> {
        write_mem_line(out, &[("tokens", self.total_tokens() as u64)])
    }
    /// Optional extra command handler for engine-specific verbs (`PING`, `WARMUP`, `SCORE`, etc.).
    /// Return `Ok(Some(keep_running))` if handled, or `Ok(None)` to fall through.
    fn handle_extra_command(
        &mut self,
        _cmd: &SlotCommand<'_>,
        _frame: Option<&[u8]>,
        _out: &mut dyn Write,
    ) -> io::Result<Option<bool>> {
        Ok(None)
    }

    /// Validates and admits a parsed [`SlotRequest`] into `id` (without emitting wire lines).
    fn admit_request(
        &mut self,
        id: SlotId,
        req: SlotRequest,
        frame: Option<Vec<u8>>,
        busy_slots: &[bool],
    ) -> Result<AdmitOutcome<Self::SlotState>, SlotRequestError>;

    /// Optional lazy cross-slot prefix check immediately before a slot's first prefill chunk.
    fn refresh_lazy_prefix(
        &mut self,
        _slot: &mut DriverSlot<Self::SlotState>,
        _busy_slots: &[bool],
    ) -> Option<usize> {
        None
    }

    /// Advances one cooperative prefill chunk on `slot`.
    ///
    /// Engines that support intra-chunk layer yielding receive `interleaver`,
    /// `yield_planner`, `has_decoders`, `is_fast_admit`, and a mutable slice of
    /// sibling slots to drive `drain_layer_yield_decode` cleanly without
    /// duplicating credit accounting.
    #[allow(clippy::too_many_arguments)]
    fn prefill_chunk(
        &mut self,
        slot: &mut DriverSlot<Self::SlotState>,
        siblings: &mut [Option<DriverSlot<Self::SlotState>>],
        is_fast_admit: bool,
        has_decoders: bool,
        interleaver: &mut DecodeInterleaver,
        yield_planner: &mut LayerYieldPlanner,
        out: &mut dyn Write,
    ) -> Result<PrefillChunkOutcome, PrefillError>;

    /// Called immediately after `BPT`/`BPADMIT` or `T`/`DONE`/`BADM` is emitted for `slot`
    /// (e.g. post-TTFT checkpoint/snapshot save, KV reservation already checked).
    fn after_first_token(
        &mut self,
        _slot: &mut DriverSlot<Self::SlotState>,
        _cont: bool,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Called right before `BPT`/`BPADMIT` when `cont == true` to ensure decode KV capacity.
    fn before_decode_admit(
        &mut self,
        _slot: &mut DriverSlot<Self::SlotState>,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Called when a slot finishes (stop/length/cancel/error/nonfinite) so the engine can
    /// stash tokens, reset poisoned state, or save GDP snapshots.
    fn on_slot_finished(&mut self, _slot: DriverSlot<Self::SlotState>, _reason: FinishReason) {}

    /// Runs one decode step over the currently decoding slots.
    ///
    /// `active` contains references to every slot in `DriverSlotPhase::Decoding`
    /// that is ready to step; returns `(events, elapsed_ms)`.
    fn decode_step(
        &mut self,
        main_slot: Option<&mut DriverSlot<Self::SlotState>>,
        batch_slots: &mut [Option<DriverSlot<Self::SlotState>>],
    ) -> (Vec<DecodeStepEvent>, f64);

    /// Polls any completed async vision jobs (none by default).
    fn poll_vision(&mut self) -> Vec<VisionPollOutcome<Self::SlotState>> {
        Vec::new()
    }

    /// Optional pressure-eviction draining returning evicted batch slot indices.
    fn drain_pressure_evictions(&mut self) -> Vec<usize> {
        Vec::new()
    }

    /// Evicts idle sessions older than the TTL; returns evicted batch slot indices.
    fn evict_idle(&mut self, _now: Instant, _busy: &[bool]) -> Vec<usize> {
        Vec::new()
    }

    /// On-demand `EVICT` command; returns `(busy, evicted_slots, optional_vrow_line)`.
    fn evict_now(&mut self, _busy: &[bool]) -> (bool, Vec<usize>, Option<String>) {
        (false, Vec::new(), None)
    }

    /// Cooperative `SHRINK` command; returns `(freed_bytes, avail_bytes, evicted_slots, optional_vrow_line)`.
    fn shrink(
        &mut self,
        _target_bytes: u64,
        _classes: &str,
        _busy: &[bool],
    ) -> (u64, u64, Vec<usize>, Option<String>) {
        (0, 0, Vec::new(), None)
    }

    /// `CLEAR` / `RESET` command after active slots have been cancelled.
    fn clear_all(&mut self) -> ClearOutcome {
        ClearOutcome {
            cleared_tokens: 0,
            reply_line: None,
        }
    }

    /// `PIN` command; returns optional reply line (e.g. `"PINNED 1"`).
    fn pin(&mut self) -> Option<String> {
        None
    }

    /// `UNPIN` command; returns optional reply line (e.g. `"UNPINNED"`).
    fn unpin(&mut self) -> Option<String> {
        None
    }

    /// `VGEOM` command reply line.
    fn vgeom_line(&self) -> Option<String> {
        None
    }

    /// `SAVE <path>` command.
    fn save_slot(&mut self, _path: &str) -> SessionCommandOutcome {
        SessionCommandOutcome::Error {
            wire_line: "SERR invalid 0 SAVE unsupported".to_string(),
        }
    }

    /// `RESTORE <path>` command.
    fn restore_slot(&mut self, _path: &str) -> SessionCommandOutcome {
        SessionCommandOutcome::Error {
            wire_line: "SERR invalid 0 RESTORE unsupported".to_string(),
        }
    }

    /// Called after `BPREFILL`/`BGEN` completes or cancels when `evict_s > 0` wants LRU touch.
    fn touch_slot(&mut self, _id: SlotId) {}
}

/// Unified multi-slot driver implementing [`BatchedEngineBackend`] over any [`EngineCore`].
pub struct BatchedEngineDriver<E: EngineCore> {
    pub core: E,
    pub input: Arc<InputQueue>,
    pub main_slot: Option<DriverSlot<E::SlotState>>,
    pub slots: Vec<Option<DriverSlot<E::SlotState>>>,
    pub pf_sched: PrefillScheduler,
    pub interleaver: DecodeInterleaver,
    pub yield_planner: LayerYieldPlanner,
    mem_dirty: bool,
    coalesce_until: Option<Instant>,
    coalesce_cap: Option<Instant>,
}

/// Emits `BT`/`BDONE` lines for decode events produced inside an intra-chunk
/// layer-yield callback and retires finished slots from `siblings`.
pub fn apply_yield_decode_events<S>(
    events: Vec<DecodeStepEvent>,
    siblings: &mut [Option<DriverSlot<S>>],
    out: &mut dyn Write,
    mut on_finish: impl FnMut(DriverSlot<S>, FinishReason),
) -> io::Result<()> {
    for ev in events {
        let Some(batch_idx) = ev.id.batch_index() else {
            continue;
        };
        let Some(slot) = siblings.get_mut(batch_idx).and_then(Option::as_mut) else {
            continue;
        };
        for &tok in &ev.tokens {
            write_bt_line(out, batch_idx, tok)?;
        }
        slot.emitted += ev.tokens.len();
        slot.accepted += ev.accepted_delta;
        slot.offered += ev.offered_delta;
        if let Some(reason) = ev.finish {
            let decode_ms = slot
                .decode_t0
                .map_or(0.0, |t0| t0.elapsed().as_secs_f64() * 1000.0);
            let draft = (slot.offered > 0).then_some(BatchDraftStats {
                accepted: slot.accepted,
                offered: slot.offered,
            });
            write_bdone_line(out, batch_idx, slot.emitted, reason, decode_ms, draft)?;
            if let Some(done_slot) = siblings[batch_idx].take() {
                on_finish(done_slot, reason);
            }
        }
    }
    Ok(())
}

impl<E: EngineCore> BatchedEngineDriver<E> {
    pub fn new(core: E, input: Arc<InputQueue>) -> Self {
        let n = core.n_slots();
        let slots = (0..n).map(|_| None).collect();
        Self {
            core,
            input,
            main_slot: None,
            slots,
            pf_sched: PrefillScheduler::from_env(),
            interleaver: DecodeInterleaver::from_env(),
            yield_planner: LayerYieldPlanner::from_env(),
            mem_dirty: false,
            coalesce_until: None,
            coalesce_cap: None,
        }
    }

    fn busy_mask(&self) -> Vec<bool> {
        self.slots.iter().map(Option::is_some).collect()
    }

    fn emit_bprefill_close(
        out: &mut dyn Write,
        slot: usize,
        prompt_tokens: usize,
        prefill_ms: f64,
        finish: FinishReason,
        reuse: usize,
        cont: bool,
    ) -> io::Result<()> {
        write_bpdone_line(
            out,
            slot,
            &BatchPrefillDoneStats {
                prompt_tokens,
                prefill_ms,
                decode_ms: 0.0,
                finish,
                reuse,
                fresh: prompt_tokens.saturating_sub(reuse),
            },
        )?;
        write_bpadmit_line(out, slot, cont)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_bgen_close(
        out: &mut dyn Write,
        slot: usize,
        produced: i64,
        prompt_tokens: usize,
        prompt_ms: f64,
        finish: FinishReason,
        reuse: usize,
        cont: bool,
    ) -> io::Result<()> {
        write_done_line(
            out,
            &DoneStats {
                produced,
                prompt_tokens,
                prompt_ms,
                decode_ms: 0.0,
                finish: finish.as_str(),
                accepted: 0,
                offered: 0,
                reuse,
                fresh: prompt_tokens.saturating_sub(reuse) as i64,
            },
        )?;
        write_badm_line(out, slot, cont)
    }

    fn finish_record(
        &mut self,
        slot: DriverSlot<E::SlotState>,
        reason: FinishReason,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let prompt_tokens = slot.prompt.len();
        let decode_ms = slot
            .decode_t0
            .map_or(0.0, |t0| t0.elapsed().as_secs_f64() * 1000.0);
        let id = slot.id;
        match slot.phase {
            DriverSlotPhase::PendingVision | DriverSlotPhase::Prefilling => {
                if let Some(s) = id.batch_index() {
                    if slot.is_bprefill {
                        let ms = if slot.prefill_ms > 0.0 {
                            slot.prefill_ms
                        } else {
                            slot.admit_t0.elapsed().as_secs_f64() * 1000.0
                        };
                        Self::emit_bprefill_close(
                            out,
                            s,
                            prompt_tokens,
                            ms,
                            reason,
                            slot.reuse,
                            false,
                        )?;
                    } else if slot.is_batch {
                        Self::emit_bgen_close(
                            out,
                            s,
                            slot.emitted as i64,
                            prompt_tokens,
                            slot.prefill_ms,
                            reason,
                            slot.reuse,
                            false,
                        )?;
                    } else {
                        write_done_line(
                            out,
                            &DoneStats {
                                produced: slot.emitted as i64,
                                prompt_tokens,
                                prompt_ms: slot.prefill_ms,
                                decode_ms,
                                finish: reason.as_str(),
                                accepted: slot.accepted as i64,
                                offered: slot.offered as i64,
                                reuse: slot.reuse,
                                fresh: prompt_tokens.saturating_sub(slot.reuse) as i64,
                            },
                        )?;
                    }
                } else {
                    write_done_line(
                        out,
                        &DoneStats {
                            produced: slot.emitted as i64,
                            prompt_tokens,
                            prompt_ms: slot.prefill_ms,
                            decode_ms,
                            finish: reason.as_str(),
                            accepted: slot.accepted as i64,
                            offered: slot.offered as i64,
                            reuse: slot.reuse,
                            fresh: prompt_tokens.saturating_sub(slot.reuse) as i64,
                        },
                    )?;
                }
            }
            DriverSlotPhase::Decoding => {
                if let Some(s) = id.batch_index() {
                    if slot.is_batch {
                        let draft = (slot.offered > 0).then_some(BatchDraftStats {
                            accepted: slot.accepted,
                            offered: slot.offered,
                        });
                        write_bdone_line(out, s, slot.emitted, reason, decode_ms, draft)?;
                    } else {
                        write_done_line(
                            out,
                            &DoneStats {
                                produced: slot.emitted as i64,
                                prompt_tokens,
                                prompt_ms: slot.prefill_ms,
                                decode_ms,
                                finish: reason.as_str(),
                                accepted: slot.accepted as i64,
                                offered: slot.offered as i64,
                                reuse: slot.reuse,
                                fresh: prompt_tokens.saturating_sub(slot.reuse) as i64,
                            },
                        )?;
                    }
                } else {
                    write_done_line(
                        out,
                        &DoneStats {
                            produced: slot.emitted as i64,
                            prompt_tokens,
                            prompt_ms: slot.prefill_ms,
                            decode_ms,
                            finish: reason.as_str(),
                            accepted: slot.accepted as i64,
                            offered: slot.offered as i64,
                            reuse: slot.reuse,
                            fresh: prompt_tokens.saturating_sub(slot.reuse) as i64,
                        },
                    )?;
                }
            }
        }
        self.core.on_slot_finished(slot, reason);
        self.core.touch_slot(id);
        self.mem_dirty = true;
        Ok(())
    }

    fn take_slot(&mut self, id: SlotId) -> Option<DriverSlot<E::SlotState>> {
        match id {
            SlotId::Main => self.main_slot.take(),
            SlotId::Batch(s) => self.slots.get_mut(s).and_then(Option::take),
        }
    }

    fn put_slot(&mut self, slot: DriverSlot<E::SlotState>) {
        match slot.id {
            SlotId::Main => self.main_slot = Some(slot),
            SlotId::Batch(s) => self.slots[s] = Some(slot),
        }
    }

    fn slot_mut(&mut self, id: SlotId) -> Option<&mut DriverSlot<E::SlotState>> {
        match id {
            SlotId::Main => self.main_slot.as_mut(),
            SlotId::Batch(s) => self.slots.get_mut(s).and_then(Option::as_mut),
        }
    }

    fn drain_cancels(&mut self, out: &mut dyn Write) -> io::Result<()> {
        if self.main_slot.as_ref().is_some_and(|s| s.cancelled) {
            if let Some(s) = self.main_slot.take() {
                self.finish_record(s, FinishReason::Cancel, out)?;
            }
        }
        for idx in 0..self.slots.len() {
            if self.slots[idx].as_ref().is_some_and(|s| s.cancelled) {
                if let Some(s) = self.slots[idx].take() {
                    self.finish_record(s, FinishReason::Cancel, out)?;
                }
            }
        }
        Ok(())
    }

    fn emit_admission_resume(
        out: &mut dyn Write,
        is_bprefill: bool,
        slot_idx: Option<usize>,
        reuse: usize,
        prompt_len: usize,
    ) -> io::Result<()> {
        if is_bprefill {
            let s = slot_idx.unwrap_or(0);
            write_bpresume_line(out, s, reuse)?;
            if reuse > 0 {
                write_bpp_line(out, s, reuse, prompt_len, 0.0, reuse)?;
            }
        } else if reuse > 0 {
            write_resume_line(out, reuse)?;
        }
        Ok(())
    }

    fn settle_first_token(
        &mut self,
        mut slot: DriverSlot<E::SlotState>,
        first: FirstTokenOutcome,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let prompt_len = slot.prompt.len();
        let ms = slot.prefill_ms;
        if let Some(override_fin) = first.finish_override {
            return self.finish_record(slot, override_fin, out);
        }
        if slot.max_new == 0 {
            return self.finish_record(slot, FinishReason::Length, out);
        }
        let Some(tok) = first.token else {
            return self.finish_record(slot, FinishReason::Stop, out);
        };
        let hit_eos = first.hit_eos;
        let cont = !hit_eos && slot.max_new > 1;
        if cont {
            if let Err(e) = self.core.before_decode_admit(&mut slot) {
                if slot.is_bprefill {
                    write_bp_err_line(out, slot.id.batch_index().unwrap_or(0), &e)?;
                } else {
                    write_slot_err_line(out, slot.id.batch_index().unwrap_or(0), false, &e)?;
                }
                self.core.on_slot_finished(slot, FinishReason::Error);
                self.mem_dirty = true;
                return Ok(());
            }
        }
        slot.emitted = 1;
        slot.decode_t0 = Some(Instant::now());
        if slot.is_bprefill {
            let s = slot.id.batch_index().unwrap_or(0);
            write_bpt_line(out, s, tok)?;
            let fin = if hit_eos {
                FinishReason::Stop
            } else {
                FinishReason::Length
            };
            Self::emit_bprefill_close(out, s, prompt_len, ms, fin, slot.reuse, cont)?;
        } else if slot.is_batch {
            let s = slot.id.batch_index().unwrap_or(0);
            write_token_line(out, tok)?;
            let fin = if hit_eos {
                FinishReason::Stop
            } else {
                FinishReason::Length
            };
            Self::emit_bgen_close(out, s, 1, prompt_len, ms, fin, slot.reuse, cont)?;
        } else {
            write_token_line(out, tok)?;
        }
        let _ = self.core.after_first_token(&mut slot, cont);
        if cont {
            slot.phase = DriverSlotPhase::Decoding;
            self.put_slot(slot);
        } else {
            let fin = if hit_eos {
                FinishReason::Stop
            } else {
                FinishReason::Length
            };
            let slot_id = slot.id;
            self.core.on_slot_finished(slot, fin);
            self.core.touch_slot(slot_id);
            self.mem_dirty = true;
        }
        Ok(())
    }

    fn apply_decode_events(
        &mut self,
        events: Vec<DecodeStepEvent>,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        for ev in events {
            let Some(slot) = self.slot_mut(ev.id) else {
                continue;
            };
            let is_batch = slot.is_batch;
            let batch_idx = ev.id.batch_index().unwrap_or(0);
            for &tok in &ev.tokens {
                if is_batch {
                    write_bt_line(out, batch_idx, tok)?;
                } else {
                    write_token_line(out, tok)?;
                }
            }
            slot.emitted += ev.tokens.len();
            slot.accepted += ev.accepted_delta;
            slot.offered += ev.offered_delta;
            if let Some(reason) = ev.finish {
                if let Some(done_slot) = self.take_slot(ev.id) {
                    self.finish_record(done_slot, reason, out)?;
                }
            }
        }
        Ok(())
    }

    fn handle_request(
        &mut self,
        cmd: &SlotCommand<'_>,
        frame: Option<Vec<u8>>,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let req = match parse_slot_request(cmd) {
            Ok(r) => r,
            Err(e) => return e.emit(out),
        };
        if let Some(ds) = req.decode_share {
            self.interleaver.set_decode_share(ds);
        }
        if let Some(slot_idx) = req.slot {
            if slot_idx >= self.slots.len() {
                let err = SlotRequestError::new(
                    Some(slot_idx),
                    req.is_bprefill(),
                    format!("slot {slot_idx} out of range"),
                );
                return err.emit(out);
            }
        }
        if self.core.require_positive_max_new() && req.gen.max_new < 1 {
            let err = SlotRequestError::new(
                req.slot,
                req.is_bprefill(),
                format!("{}: invalid max_new", req.kind.verb()),
            );
            return err.emit(out);
        }
        if req.is_vision() && !self.core.vision_enabled() {
            let err = SlotRequestError::new(
                req.slot,
                req.is_bprefill(),
                "this engine was started without --vision",
            );
            return err.emit(out);
        }

        let id = match req.slot {
            Some(s) => SlotId::Batch(s),
            None if self.core.has_separate_main_slot() => SlotId::Main,
            None => SlotId::Batch(0),
        };
        let is_batch = req.is_batch();
        let is_bprefill = req.is_bprefill();
        let busy = match id {
            SlotId::Main => self.main_slot.is_some(),
            SlotId::Batch(s) => self.slots[s].is_some(),
        };
        if busy {
            let err = SlotRequestError::new(req.slot, is_bprefill, "slot is busy");
            return err.emit(out);
        }

        let prompt = req.gen.prompt_ids.clone();
        let max_new = req.gen.max_new.max(0) as usize;
        if let Some(s) = id.batch_index() {
            self.input.clear_slot_cancel(s);
        } else {
            self.input.clear_stop();
        }
        let busy_slots = self.busy_mask();
        self.core.touch_slot(id);
        match self.core.admit_request(id, req, frame, &busy_slots) {
            Err(err) => err.emit(out),
            Ok(AdmitOutcome::RejectWithDone { reuse, finish }) => {
                Self::emit_admission_resume(
                    out,
                    is_bprefill,
                    id.batch_index(),
                    reuse,
                    prompt.len(),
                )?;
                if is_bprefill {
                    Self::emit_bprefill_close(
                        out,
                        id.batch_index().unwrap_or(0),
                        prompt.len(),
                        0.0,
                        finish,
                        reuse,
                        false,
                    )?;
                } else if is_batch {
                    Self::emit_bgen_close(
                        out,
                        id.batch_index().unwrap_or(0),
                        0,
                        prompt.len(),
                        0.0,
                        finish,
                        reuse,
                        false,
                    )?;
                } else {
                    write_done_line(
                        out,
                        &DoneStats {
                            produced: 0,
                            prompt_tokens: prompt.len(),
                            prompt_ms: 0.0,
                            decode_ms: 0.0,
                            finish: finish.as_str(),
                            accepted: 0,
                            offered: 0,
                            reuse,
                            fresh: prompt.len().saturating_sub(reuse) as i64,
                        },
                    )?;
                }
                Ok(())
            }
            Ok(AdmitOutcome::PendingVision { state }) => {
                self.put_slot(DriverSlot {
                    id,
                    is_batch,
                    is_bprefill,
                    phase: DriverSlotPhase::PendingVision,
                    prompt,
                    reuse: 0,
                    prefill_pos: 0,
                    prefill_ms: 0.0,
                    admit_t0: Instant::now(),
                    decode_t0: None,
                    max_new,
                    emitted: 0,
                    accepted: 0,
                    offered: 0,
                    exact_tok: None,
                    cancelled: false,
                    state,
                });
                Ok(())
            }
            Ok(AdmitOutcome::Prefill {
                reuse,
                exact_tok,
                state,
            }) => {
                Self::emit_admission_resume(
                    out,
                    is_bprefill,
                    id.batch_index(),
                    reuse,
                    prompt.len(),
                )?;
                self.put_slot(DriverSlot {
                    id,
                    is_batch,
                    is_bprefill,
                    phase: DriverSlotPhase::Prefilling,
                    prompt,
                    reuse,
                    prefill_pos: reuse,
                    prefill_ms: 0.0,
                    admit_t0: Instant::now(),
                    decode_t0: None,
                    max_new,
                    emitted: 0,
                    accepted: 0,
                    offered: 0,
                    exact_tok,
                    cancelled: false,
                    state,
                });
                Ok(())
            }
        }
    }
}

impl<E: EngineCore> BatchedEngineBackend for BatchedEngineDriver<E> {
    fn max_context(&self) -> usize {
        self.core.max_context()
    }

    fn n_slots(&self) -> usize {
        self.slots.len()
    }

    fn pool_report(&self) -> (u64, u64, u64, Vec<u64>, u64) {
        self.core.pool_report()
    }

    fn has_active_work(&self) -> bool {
        self.main_slot
            .as_ref()
            .is_some_and(|s| s.phase != DriverSlotPhase::PendingVision)
            || self.slots.iter().any(|o| {
                o.as_ref()
                    .is_some_and(|s| s.phase != DriverSlotPhase::PendingVision)
            })
    }

    fn async_poll_wait(&self) -> Option<Duration> {
        self.slots
            .iter()
            .any(|o| {
                o.as_ref()
                    .is_some_and(|s| s.phase == DriverSlotPhase::PendingVision)
            })
            .then_some(Duration::from_millis(2))
    }

    fn take_mem_dirty(&mut self) -> bool {
        let d = self.mem_dirty || self.core.take_mem_dirty();
        self.mem_dirty = false;
        d
    }

    fn total_tokens(&self) -> usize {
        self.core.total_tokens()
    }

    fn idle_evict_enabled(&self) -> bool {
        self.core.idle_evict_enabled()
    }

    fn emit_mem(&self, out: &mut dyn Write) -> io::Result<()> {
        self.core.emit_mem(out)
    }

    fn batch_coalesce_wait(&self) -> Duration {
        let Some(until) = self.coalesce_until else {
            return Duration::ZERO;
        };
        if self.main_slot.is_some() {
            return Duration::ZERO;
        }
        let any_pending = self.slots.iter().any(|o| {
            o.as_ref()
                .is_some_and(|s| s.phase == DriverSlotPhase::Prefilling)
        });
        if any_pending {
            return Duration::ZERO;
        }
        until.saturating_duration_since(Instant::now())
    }

    fn note_cancel(&mut self, slot: usize, _out: &mut dyn Write) -> io::Result<()> {
        if let Some(st) = self.slots.get_mut(slot).and_then(Option::as_mut) {
            st.cancelled = true;
        }
        Ok(())
    }

    fn note_stop(&mut self, _out: &mut dyn Write) -> io::Result<()> {
        if let Some(st) = self.main_slot.as_mut() {
            st.cancelled = true;
        } else if !self.core.has_separate_main_slot() {
            if let Some(st) = self.slots.first_mut().and_then(Option::as_mut) {
                st.cancelled = true;
            }
        }
        Ok(())
    }

    fn poll_async(&mut self, out: &mut dyn Write) -> io::Result<()> {
        for s in self.core.drain_pressure_evictions() {
            write_bevict_line(out, s)?;
        }
        for outcome in self.core.poll_vision() {
            match outcome {
                VisionPollOutcome::Cancelled { slot } => {
                    if let Some(st) = self.slots.get_mut(slot).and_then(Option::take) {
                        self.finish_record(st, FinishReason::Cancel, out)?;
                    }
                }
                VisionPollOutcome::Failed { slot, error } => {
                    if let Some(st) = self.slots.get_mut(slot).and_then(Option::take) {
                        if st.is_bprefill {
                            write_bp_err_line(out, slot, &error)?;
                        } else {
                            write_slot_err_line(out, slot, false, &error)?;
                        }
                        self.core.on_slot_finished(st, FinishReason::Error);
                        self.mem_dirty = true;
                    }
                }
                VisionPollOutcome::Ready {
                    slot,
                    vrow_line,
                    vision_total_ms,
                    vision_prep_ms,
                    reuse,
                    exact_tok,
                    state,
                } => {
                    let Some(mut st) = self.slots.get_mut(slot).and_then(Option::take) else {
                        continue;
                    };
                    if st.cancelled || self.input.take_slot_cancel(slot) {
                        self.finish_record(st, FinishReason::Cancel, out)?;
                        continue;
                    }
                    if let Some(vrow) = vrow_line {
                        writeln!(out, "{vrow}")?;
                        out.flush()?;
                    }
                    write_vms_line(out, slot as i32, vision_total_ms, vision_prep_ms)?;
                    Self::emit_admission_resume(
                        out,
                        st.is_bprefill,
                        Some(slot),
                        reuse,
                        st.prompt.len(),
                    )?;
                    st.phase = DriverSlotPhase::Prefilling;
                    st.reuse = reuse;
                    st.prefill_pos = reuse;
                    st.exact_tok = exact_tok;
                    st.state = state;
                    self.put_slot(st);
                }
            }
        }
        Ok(())
    }

    fn evict_idle(&mut self, now: Instant, out: &mut dyn Write) -> io::Result<()> {
        self.core.sync_main_active(self.main_slot.is_some());
        let busy = self.busy_mask();
        for s in self.core.evict_idle(now, &busy) {
            write_bevict_line(out, s)?;
        }
        Ok(())
    }

    fn handle_command(
        &mut self,
        cmd: SlotCommand<'_>,
        frame: Option<Vec<u8>>,
        out: &mut dyn Write,
    ) -> io::Result<bool> {
        if let Some(keep) = self
            .core
            .handle_extra_command(&cmd, frame.as_deref(), out)?
        {
            return Ok(keep);
        }
        match cmd {
            SlotCommand::Quit => return Ok(false),
            SlotCommand::Stop => self.note_stop(out)?,
            SlotCommand::BStop(Some(s)) => self.note_cancel(s, out)?,
            SlotCommand::BStop(None) => {
                for s in 0..self.slots.len() {
                    self.note_cancel(s, out)?;
                }
            }
            SlotCommand::BShare(share) => self.interleaver.set_decode_share(share),
            SlotCommand::BYield => {
                if let Some(last) = self.pf_sched.last_rr_slot {
                    self.pf_sched.yield_from(last);
                }
            }
            SlotCommand::Clear | SlotCommand::Reset => {
                for idx in 0..self.slots.len() {
                    if let Some(st) = self.slots[idx].take() {
                        self.finish_record(st, FinishReason::Cancel, out)?;
                    }
                }
                if let Some(st) = self.main_slot.take() {
                    self.finish_record(st, FinishReason::Cancel, out)?;
                }
                let cleared = self.core.clear_all();
                self.core.emit_mem(out)?;
                self.mem_dirty = false;
                if let Some(reply) = cleared.reply_line {
                    writeln!(out, "{reply}")?;
                    out.flush()?;
                }
            }
            SlotCommand::Evict => {
                self.core.sync_main_active(self.main_slot.is_some());
                let busy = self.busy_mask();
                let (is_busy, evicted, vrow) = self.core.evict_now(&busy);
                for s in evicted {
                    write_bevict_line(out, s)?;
                }
                if let Some(v) = vrow {
                    writeln!(out, "{v}")?;
                    out.flush()?;
                }
                self.core.emit_mem(out)?;
                self.mem_dirty = false;
                write_evict_reply(out, is_busy)?;
            }
            SlotCommand::Shrink {
                target_bytes,
                classes,
            } => {
                self.core.sync_main_active(self.main_slot.is_some());
                let busy = self.busy_mask();
                let (freed, avail, evicted, vrow) = self.core.shrink(target_bytes, classes, &busy);
                if let Some(v) = vrow {
                    writeln!(out, "{v}")?;
                    out.flush()?;
                }
                for s in evicted {
                    write_bevict_line(out, s)?;
                }
                self.mem_dirty = true;
                write_shrunk_line(out, freed, avail)?;
            }
            SlotCommand::Pin => {
                if let Some(reply) = self.core.pin() {
                    writeln!(out, "{reply}")?;
                    out.flush()?;
                }
            }
            SlotCommand::Unpin => {
                if let Some(reply) = self.core.unpin() {
                    writeln!(out, "{reply}")?;
                    out.flush()?;
                }
            }
            SlotCommand::VGeom => match self.core.vgeom_line() {
                Some(line) => {
                    writeln!(out, "{line}")?;
                    out.flush()?;
                }
                None => write_slot_err_line(out, 0, false, "VGEOM: vision tower not loaded")?,
            },
            SlotCommand::Save(path) => match self.core.save_slot(path) {
                SessionCommandOutcome::Saved {
                    n_tokens,
                    bytes,
                    ms,
                } => {
                    writeln!(out, "SAVED {n_tokens} {bytes} {ms:.1}")?;
                    out.flush()?;
                }
                SessionCommandOutcome::Error { wire_line } => {
                    writeln!(out, "{wire_line}")?;
                    out.flush()?;
                }
                SessionCommandOutcome::Restored { .. } => {}
            },
            SlotCommand::Restore(path) => match self.core.restore_slot(path) {
                SessionCommandOutcome::Restored {
                    n_tokens,
                    bytes,
                    ms,
                } => {
                    writeln!(out, "RESTORED {n_tokens} {bytes} {ms:.1}")?;
                    out.flush()?;
                    self.mem_dirty = true;
                }
                SessionCommandOutcome::Error { wire_line } => {
                    writeln!(out, "{wire_line}")?;
                    out.flush()?;
                }
                SessionCommandOutcome::Saved { .. } => {}
            },
            SlotCommand::Gen { .. } | SlotCommand::BGen { .. } | SlotCommand::BPrefill(_) => {
                self.handle_request(&cmd, frame, out)?;
            }
            SlotCommand::Score(_) | SlotCommand::Unknown(_) => {}
        }
        Ok(true)
    }

    fn step_quantum(&mut self, out: &mut dyn Write) -> io::Result<()> {
        self.drain_cancels(out)?;

        // Fast-flush ready exact-hit batch slots together when enabled (e.g. qwen4exp).
        if let Some((step_wait, cap_wait)) = self.core.exact_coalesce_window() {
            if self.main_slot.is_none() {
                let mut flushed = false;
                for idx in 0..self.slots.len() {
                    let is_exact = self.slots[idx].as_ref().is_some_and(|s| {
                        s.phase == DriverSlotPhase::Prefilling
                            && s.exact_tok.is_some()
                            && s.remaining() == 0
                    });
                    if !is_exact {
                        continue;
                    }
                    let mut st = self.slots[idx].take().unwrap();
                    let tok = st.exact_tok.take();
                    flushed = true;
                    let hit_eos = tok.is_some_and(|t| self.core.is_slot_eos(&st, t));
                    self.settle_first_token(
                        st,
                        FirstTokenOutcome {
                            token: tok,
                            hit_eos,
                            finish_override: None,
                        },
                        out,
                    )?;
                }
                if flushed {
                    let now = Instant::now();
                    let cap = *self.coalesce_cap.get_or_insert(now + cap_wait);
                    self.coalesce_until = Some((now + step_wait).min(cap));
                    return Ok(());
                }
            }
        }
        self.coalesce_until = None;
        self.coalesce_cap = None;

        let now = Instant::now();
        let has_batch_dec = self.slots.iter().any(|o| {
            o.as_ref()
                .is_some_and(|s| s.phase == DriverSlotPhase::Decoding)
        });
        let has_main_dec = self
            .main_slot
            .as_ref()
            .is_some_and(|s| s.phase == DriverSlotPhase::Decoding);
        let has_dec = has_batch_dec || has_main_dec;

        let pf_cands: Vec<PrefillCand> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(idx, o)| {
                let s = o.as_ref()?;
                if s.phase == DriverSlotPhase::Prefilling {
                    Some(PrefillCand {
                        slot: idx,
                        rem: s.remaining(),
                        done: s.prefill_pos,
                        reuse: s.reuse,
                        tail_off: s.tail_off(),
                        kv_growth: self.core.slot_kv_growth(SlotId::Batch(idx), s.prompt.len()),
                        wait_secs: now.duration_since(s.admit_t0).as_secs_f64(),
                    })
                } else {
                    None
                }
            })
            .collect();

        let kv_pool_tokens = self.core.kv_pool_tokens();
        let active_kv: usize = (0..self.slots.len())
            .filter(|&i| self.slots[i].is_some())
            .map(|i| self.core.slot_kv_tokens(SlotId::Batch(i)))
            .sum();

        let main_prefilling = self
            .main_slot
            .as_ref()
            .is_some_and(|s| s.phase == DriverSlotPhase::Prefilling);

        let next_pf = if main_prefilling {
            None
        } else {
            self.pf_sched.peek(&pf_cands, kv_pool_tokens, active_kv)
        };
        let has_fast_pf = next_pf.is_some_and(|(_, is_fast)| is_fast);
        let has_pf = main_prefilling || !pf_cands.is_empty();

        let run_prefill = has_pf
            && !self
                .interleaver
                .should_run_decode(has_dec, has_pf, has_fast_pf);
        if run_prefill {
            let (pick_id, is_fast) = if main_prefilling {
                (SlotId::Main, false)
            } else {
                let (s, fast) = next_pf.unwrap();
                self.pf_sched.note_dispatched(s, fast);
                (SlotId::Batch(s), fast)
            };
            let Some(mut st) = self.take_slot(pick_id) else {
                return Ok(());
            };
            if st.cancelled
                || pick_id
                    .batch_index()
                    .is_some_and(|s| self.input.take_slot_cancel(s))
            {
                return self.finish_record(st, FinishReason::Cancel, out);
            }
            if st.tail_off() == 0 {
                let busy_slots = self.busy_mask();
                if let Some(new_reuse) = self.core.refresh_lazy_prefix(&mut st, &busy_slots) {
                    if new_reuse > st.reuse {
                        st.reuse = new_reuse;
                        st.prefill_pos = new_reuse;
                        Self::emit_admission_resume(
                            out,
                            st.is_bprefill,
                            pick_id.batch_index(),
                            new_reuse,
                            st.prompt.len(),
                        )?;
                    }
                }
            }
            let total_prompt = st.prompt.len();
            let res = self.core.prefill_chunk(
                &mut st,
                &mut self.slots,
                is_fast,
                has_dec,
                &mut self.interleaver,
                &mut self.yield_planner,
                out,
            );
            self.core.touch_slot(pick_id);
            if st.cancelled
                || pick_id
                    .batch_index()
                    .is_some_and(|s| self.input.take_slot_cancel(s))
            {
                return self.finish_record(st, FinishReason::Cancel, out);
            }
            match res {
                Err(err) => {
                    if let Some(fin) = err.finish {
                        return self.finish_record(st, fin, out);
                    }
                    if st.is_bprefill {
                        write_bp_err_line(out, pick_id.batch_index().unwrap_or(0), &err.message)?;
                    } else {
                        write_slot_err_line(
                            out,
                            pick_id.batch_index().unwrap_or(0),
                            false,
                            &err.message,
                        )?;
                    }
                    self.core.on_slot_finished(st, FinishReason::Error);
                    self.mem_dirty = true;
                }
                Ok(chunk) => {
                    if let Some(new_reuse) = chunk.lazy_reuse {
                        if new_reuse > st.reuse {
                            st.reuse = new_reuse;
                            st.prefill_pos = new_reuse;
                        }
                    }
                    st.prefill_pos = (st.prefill_pos + chunk.consumed).min(total_prompt);
                    st.prefill_ms += chunk.compute_ms;
                    if chunk.dirty_mem {
                        self.mem_dirty = true;
                    }
                    if chunk.consumed > 0 {
                        if st.is_bprefill {
                            write_bpp_line(
                                out,
                                pick_id.batch_index().unwrap_or(0),
                                st.prefill_pos,
                                total_prompt,
                                st.prefill_ms,
                                st.reuse,
                            )?;
                        } else {
                            let fresh = st.prefill_pos.saturating_sub(st.reuse);
                            write_pp_line(out, fresh as i64, total_prompt as i64, st.prefill_ms)?;
                        }
                    }
                    let still_dec = self
                        .main_slot
                        .as_ref()
                        .is_some_and(|s| s.phase == DriverSlotPhase::Decoding)
                        || self.slots.iter().any(|o| {
                            o.as_ref()
                                .is_some_and(|s| s.phase == DriverSlotPhase::Decoding)
                        });
                    let credit_ms = chunk.credit_ms.unwrap_or(chunk.compute_ms);
                    self.interleaver
                        .on_prefill_work(credit_ms, is_fast, still_dec);
                    if chunk.done {
                        let first = chunk.first.unwrap_or(FirstTokenOutcome {
                            token: None,
                            hit_eos: false,
                            finish_override: None,
                        });
                        self.settle_first_token(st, first, out)?;
                    } else {
                        self.put_slot(st);
                    }
                }
            }
            return Ok(());
        }

        if has_dec {
            let (events, dec_ms) = self
                .core
                .decode_step(self.main_slot.as_mut(), &mut self.slots);
            self.apply_decode_events(events, out)?;
            self.interleaver.on_decode_work(dec_ms);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::SlotCommand;

    struct MockCore {
        n_slots: usize,
        vision: bool,
        separate_main: bool,
        coalesce: Option<(Duration, Duration)>,
        chunk_size: usize,
        reuse_next: usize,
        exact_next: Option<i32>,
        eos_tok: Option<i32>,
        pending_vis: Vec<VisionPollOutcome<Vec<i32>>>,
    }

    impl MockCore {
        fn new(n_slots: usize) -> Self {
            Self {
                n_slots,
                vision: false,
                separate_main: false,
                coalesce: None,
                chunk_size: 4,
                reuse_next: 0,
                exact_next: None,
                eos_tok: None,
                pending_vis: Vec::new(),
            }
        }
    }

    impl EngineCore for MockCore {
        type SlotState = Vec<i32>;

        fn max_context(&self) -> usize {
            1024
        }

        fn n_slots(&self) -> usize {
            self.n_slots
        }

        fn has_separate_main_slot(&self) -> bool {
            self.separate_main
        }

        fn vision_enabled(&self) -> bool {
            self.vision
        }

        fn exact_coalesce_window(&self) -> Option<(Duration, Duration)> {
            self.coalesce
        }

        fn is_slot_eos(&self, _slot: &DriverSlot<Self::SlotState>, tok: i32) -> bool {
            self.eos_tok == Some(tok)
        }

        fn pool_report(&self) -> (u64, u64, u64, Vec<u64>, u64) {
            (1024, 1024, 0, vec![0; self.n_slots], 0)
        }

        fn total_tokens(&self) -> usize {
            0
        }

        fn admit_request(
            &mut self,
            _id: SlotId,
            req: SlotRequest,
            _frame: Option<Vec<u8>>,
            _busy_slots: &[bool],
        ) -> Result<AdmitOutcome<Self::SlotState>, SlotRequestError> {
            if req.is_vision() {
                return Ok(AdmitOutcome::PendingVision {
                    state: req.gen.prompt_ids,
                });
            }
            let reuse = self.reuse_next.min(req.gen.prompt_ids.len());
            self.reuse_next = 0;
            let exact_tok = self.exact_next.take();
            Ok(AdmitOutcome::Prefill {
                reuse,
                exact_tok,
                state: req.gen.prompt_ids,
            })
        }

        fn prefill_chunk(
            &mut self,
            slot: &mut DriverSlot<Self::SlotState>,
            _siblings: &mut [Option<DriverSlot<Self::SlotState>>],
            _is_fast_admit: bool,
            _has_decoders: bool,
            _interleaver: &mut DecodeInterleaver,
            _yield_planner: &mut LayerYieldPlanner,
            _out: &mut dyn Write,
        ) -> Result<PrefillChunkOutcome, PrefillError> {
            let rem = slot.remaining();
            let take = rem.min(self.chunk_size);
            let done = take == rem;
            Ok(PrefillChunkOutcome {
                consumed: take,
                compute_ms: 10.0,
                credit_ms: None,
                done,
                first: done.then_some(FirstTokenOutcome {
                    token: Some(77),
                    hit_eos: false,
                    finish_override: None,
                }),
                lazy_reuse: None,
                dirty_mem: false,
            })
        }

        fn decode_step(
            &mut self,
            main_slot: Option<&mut DriverSlot<Self::SlotState>>,
            batch_slots: &mut [Option<DriverSlot<Self::SlotState>>],
        ) -> (Vec<DecodeStepEvent>, f64) {
            let mut events = Vec::new();
            if let Some(m) = main_slot {
                if m.phase == DriverSlotPhase::Decoding {
                    let finish = (m.emitted + 1 >= m.max_new).then_some(FinishReason::Length);
                    events.push(DecodeStepEvent {
                        id: SlotId::Main,
                        tokens: vec![88],
                        accepted_delta: 0,
                        offered_delta: 0,
                        finish,
                    });
                }
            }
            for (i, o) in batch_slots.iter_mut().enumerate() {
                if let Some(s) = o.as_ref() {
                    if s.phase == DriverSlotPhase::Decoding {
                        let finish = (s.emitted + 1 >= s.max_new).then_some(FinishReason::Length);
                        events.push(DecodeStepEvent {
                            id: SlotId::Batch(i),
                            tokens: vec![99],
                            accepted_delta: 1,
                            offered_delta: 2,
                            finish,
                        });
                    }
                }
            }
            (events, 5.0)
        }

        fn poll_vision(&mut self) -> Vec<VisionPollOutcome<Self::SlotState>> {
            std::mem::take(&mut self.pending_vis)
        }
    }

    fn run_script(core: MockCore, lines: &[&str]) -> String {
        let input = Arc::new(InputQueue::new());
        let mut driver = BatchedEngineDriver::new(core, Arc::clone(&input));
        let mut out = Vec::new();
        for l in lines {
            let cmd = crate::batch::parse_slot_command(l);
            if !driver.handle_command(cmd, None, &mut out).unwrap() {
                break;
            }
            if *l != "QUIT" {
                while driver.has_active_work() {
                    driver.step_quantum(&mut out).unwrap();
                }
            }
        }
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn bprefill_cold_and_warm_conformance() {
        let mut core = MockCore::new(2);
        core.reuse_next = 2;
        let out = run_script(core, &["BPREFILL 1 2 10,11,12,13,14,15", "QUIT"]);
        let lines: Vec<&str> = out.lines().collect();
        assert!(lines.contains(&"BPRESUME 1 2"), "{out}");
        assert!(lines.contains(&"BPP 1 2 6 0.0 0.0"), "{out}");
        assert!(lines.contains(&"BPP 1 6 6 10.0 400.0"), "{out}");
        assert!(lines.contains(&"BPT 1 77"), "{out}");
        assert!(lines.contains(&"BPDONE 1 6 10.0 0.0 length 2 4"), "{out}");
        assert!(lines.contains(&"BPADMIT 1 1"), "{out}");
        assert!(lines.contains(&"BT 1 99"), "{out}");
        assert!(
            lines.contains(&"BDONE 1 2 length 0.0 1 2")
                || lines
                    .iter()
                    .any(|l| l.starts_with("BDONE 1 2 length ") && l.ends_with(" 1 2")),
            "{out}"
        );
    }

    #[test]
    fn bgen_control_line_admission_and_decode() {
        let core = MockCore::new(2);
        let out = run_script(core, &["BGEN 0 2 1,2,3", "QUIT"]);
        let lines: Vec<&str> = out.lines().collect();
        assert!(lines.contains(&"PP 3 3 10 300.0"), "{out}");
        assert!(lines.contains(&"T 77"), "{out}");
        assert!(
            lines.contains(&"DONE 1 3 10.0 0.0 length 0 0 0 0 0 0 0 0.0 3 0"),
            "{out}"
        );
        assert!(lines.contains(&"BADM 0 1"), "{out}");
        assert!(lines.contains(&"BT 0 99"), "{out}");
    }

    #[test]
    fn exact_hit_coalesce_and_cancel_mid_prefill() {
        let mut core = MockCore::new(2);
        core.reuse_next = 3;
        core.exact_next = Some(42);
        core.coalesce = Some((Duration::from_millis(1), Duration::from_millis(2)));
        let out = run_script(core, &["BPREFILL 0 1 1,2,3", "QUIT"]);
        assert!(out.contains("BPT 0 42\n"), "{out}");
        assert!(out.contains("BPDONE 0 3 0.0 0.0 length 3 0\n"), "{out}");
        assert!(out.contains("BPADMIT 0 0\n"), "{out}");

        // Exact hit matching EOS closes with stop + BPADMIT 0 even when max_new > 1.
        let mut eos_core = MockCore::new(2);
        eos_core.reuse_next = 3;
        eos_core.exact_next = Some(99);
        eos_core.eos_tok = Some(99);
        eos_core.coalesce = Some((Duration::from_millis(1), Duration::from_millis(2)));
        let eos_out = run_script(eos_core, &["BPREFILL 0 8 1,2,3", "QUIT"]);
        assert!(eos_out.contains("BPT 0 99\n"), "{eos_out}");
        assert!(
            eos_out.contains("BPDONE 0 3 0.0 0.0 stop 3 0\n"),
            "{eos_out}"
        );
        assert!(eos_out.contains("BPADMIT 0 0\n"), "{eos_out}");
    }

    #[test]
    fn bstop_mid_prefill_emits_cancel_bpdone_and_bpadmit_zero() {
        let mut core = MockCore::new(2);
        core.chunk_size = 2;
        let input = Arc::new(InputQueue::new());
        let mut driver = BatchedEngineDriver::new(core, Arc::clone(&input));
        let mut out = Vec::new();
        driver
            .handle_command(SlotCommand::BPrefill("0 4 1,2,3,4,5,6"), None, &mut out)
            .unwrap();
        driver.step_quantum(&mut out).unwrap();
        driver.note_cancel(0, &mut out).unwrap();
        driver.step_quantum(&mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("BPDONE 0 6 10.0 0.0 cancel 0 6\n"), "{text}");
        assert!(text.contains("BPADMIT 0 0\n"), "{text}");
        assert!(!driver.has_active_work());
    }

    #[test]
    fn vision_pending_and_error_conformance() {
        let mut core = MockCore::new(2);
        core.vision = true;
        core.pending_vis.push(VisionPollOutcome::Failed {
            slot: 0,
            error: "vision: bad frame".to_string(),
        });
        let input = Arc::new(InputQueue::new());
        let mut driver = BatchedEngineDriver::new(core, Arc::clone(&input));
        let mut out = Vec::new();
        driver
            .handle_command(
                SlotCommand::BPrefill("0 4 img_keys=a @raw 1,2"),
                None,
                &mut out,
            )
            .unwrap();
        driver.poll_async(&mut out).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "BPERR 0 vision: bad frame\n"
        );
    }
}
