//! Reusable multi-slot prefill/decode interleaving and time-adaptive layer-yield scheduling.
//!
//! Shared across pure-Rust engines (`qwen4exp`, `nemochonk`, `gemma4`, ...) so multi-prefill
//! cohort selection, proportional `decode_share` credit accounting, and intra-chunk layer
//! yielding live in one place instead of per-engine ad-hoc chunk caps or credit clamps.

use crate::batch::{prefill_sched_from_env, select_prefill_slot, PrefillCand, PrefillSchedMode};

/// Default target wall-time slice (ms) between intra-chunk layer yields when another slot is
/// actively decoding alongside a long prefill chunk.
pub const DEFAULT_PREFILL_YIELD_MS: f64 = 120.0;

/// Default decode duty-cycle fraction (`decode_time / (decode_time + prefill_time)`) when
/// prefill and decode overlap and no env override / `BSHARE` has arrived yet.
pub const DEFAULT_DECODE_SHARE: f64 = 0.5;

/// Upper bound on accumulated chunk-level decode credit (ms) so a single giant non-yielded
/// prefill chunk cannot starve pending prefills indefinitely, while still being large enough
/// that normal `decode_share` ratios (`0.2..=0.8`) are never distorted on 1–2 s chunks.
pub const DEFAULT_MAX_CREDIT_MS: f64 = 2500.0;

/// Minimum chunk token count eligible for intra-chunk layer yielding (shorter chunks finish
/// well within one decode step anyway).
pub const MIN_LAYER_YIELD_TOKENS: usize = 128;

/// Reads the initial decode share from `TALUS_BATCH_DECODE_SHARE` or `STRATA_BATCH_DECODE_SHARE`
/// (default [`DEFAULT_DECODE_SHARE`] = `0.5`, clamped to `0.0..=1.0`).
pub fn decode_share_from_env() -> f64 {
    std::env::var("TALUS_BATCH_DECODE_SHARE")
        .or_else(|_| std::env::var("STRATA_BATCH_DECODE_SHARE"))
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0))
        .unwrap_or(DEFAULT_DECODE_SHARE)
}

/// Stateful wrapper around [`select_prefill_slot`] holding the active policy (`Fair`/`Sjf`/`Rr`),
/// concurrency cap, and cyclic round-robin cursor.
#[derive(Debug, Clone)]
pub struct PrefillScheduler {
    pub mode: PrefillSchedMode,
    pub max_conc: usize,
    pub last_rr_slot: Option<usize>,
}

impl PrefillScheduler {
    /// Initializes from `TALUS_PREFILL_SCHED` (`fair` default | `sjf` | `rr`) and
    /// `TALUS_PREFILL_CONCURRENCY` (`2` for `Fair`, `1` for `Sjf`, `8` for `Rr`).
    pub fn from_env() -> Self {
        let (mode, max_conc) = prefill_sched_from_env();
        Self::new(mode, max_conc)
    }

    pub fn new(mode: PrefillSchedMode, max_conc: usize) -> Self {
        Self {
            mode,
            max_conc: max_conc.max(1),
            last_rr_slot: None,
        }
    }

    /// Selects the next prefilling slot `(slot_idx, is_fast_admit)` without advancing the RR cursor.
    pub fn peek(
        &self,
        cands: &[PrefillCand],
        kv_pool_tokens: usize,
        active_used_kv_tokens: usize,
    ) -> Option<(usize, bool)> {
        select_prefill_slot(
            cands,
            self.mode,
            self.max_conc,
            self.last_rr_slot,
            kv_pool_tokens,
            active_used_kv_tokens,
        )
    }

    /// Selects the next prefilling slot `(slot_idx, is_fast_admit)` and advances the RR cursor
    /// when a regular (non-fast-admit) slot is chosen.
    pub fn select(
        &mut self,
        cands: &[PrefillCand],
        kv_pool_tokens: usize,
        active_used_kv_tokens: usize,
    ) -> Option<(usize, bool)> {
        let picked = self.peek(cands, kv_pool_tokens, active_used_kv_tokens)?;
        if !picked.1 {
            self.last_rr_slot = Some(picked.0);
        }
        Some(picked)
    }

    /// Records that `slot` just ran a non-fast prefill quantum (for callers that use [`Self::peek`]
    /// before deciding whether to run decode or prefill).
    pub fn note_dispatched(&mut self, slot: usize, is_fast_admit: bool) {
        if !is_fast_admit {
            self.last_rr_slot = Some(slot);
        }
    }

    /// Advances the RR cursor past `slot` (e.g. on `BYIELD`).
    pub fn yield_from(&mut self, slot: usize) {
        self.last_rr_slot = Some(slot);
    }
}

/// Proportional GPU-time credit controller for cooperative prefill/decode interleaving.
///
/// Given a target `decode_share` in `[0.0, 1.0]`, each `dt_pf` ms of prefill work earns
/// `dt_pf * share / (1 - share)` ms of decode credit so steady-state decode receives exactly
/// `share` of GPU wall time (and prefill receives `1 - share`).
#[derive(Debug, Clone)]
pub struct DecodeInterleaver {
    decode_share: f64,
    credit_ms: f64,
    max_credit_ms: f64,
}

impl DecodeInterleaver {
    pub fn from_env() -> Self {
        Self::new(decode_share_from_env(), DEFAULT_MAX_CREDIT_MS)
    }

    pub fn new(decode_share: f64, max_credit_ms: f64) -> Self {
        Self {
            decode_share: decode_share.clamp(0.0, 1.0),
            credit_ms: 0.0,
            max_credit_ms: max_credit_ms.max(100.0),
        }
    }

    #[inline]
    pub fn decode_share(&self) -> f64 {
        self.decode_share
    }

    #[inline]
    pub fn credit_ms(&self) -> f64 {
        self.credit_ms
    }

    /// Updates `decode_share` (from `BSHARE` or `BPREFILL decode_share=`).
    /// Setting `share <= 0.0` immediately clears any accumulated decode credit.
    pub fn set_decode_share(&mut self, share: f64) {
        if !share.is_finite() {
            return;
        }
        self.decode_share = share.clamp(0.0, 1.0);
        if self.decode_share <= 0.0 {
            self.credit_ms = 0.0;
        }
    }

    #[inline]
    pub fn clear_credit(&mut self) {
        self.credit_ms = 0.0;
    }

    /// Computes the decode budget (ms) earned by `prefill_ms` of prefill work under the current
    /// `decode_share`.
    #[inline]
    pub fn budget_for_prefill(&self, prefill_ms: f64) -> f64 {
        if self.decode_share <= 0.0 || prefill_ms <= 0.0 {
            return 0.0;
        }
        let ratio = if self.decode_share >= 0.99 {
            10.0
        } else {
            (self.decode_share / (1.0 - self.decode_share)).min(10.0)
        };
        (prefill_ms * ratio).clamp(1.0, self.max_credit_ms)
    }

    /// Credits decode time after a prefill slice (`prefill_ms` GPU/wall time).
    /// Returns the resulting available decode credit in ms.
    pub fn on_prefill_work(
        &mut self,
        prefill_ms: f64,
        is_fast_admit: bool,
        has_decoders: bool,
    ) -> f64 {
        if !has_decoders || self.decode_share <= 0.0 || is_fast_admit {
            self.credit_ms = 0.0;
            return 0.0;
        }
        let earned = self.budget_for_prefill(prefill_ms);
        self.credit_ms = (self.credit_ms + earned).min(self.max_credit_ms);
        self.credit_ms
    }

    /// Debits decode time after a decode step (`decode_ms` GPU/wall time).
    pub fn on_decode_work(&mut self, decode_ms: f64) {
        self.credit_ms = (self.credit_ms - decode_ms.max(0.0)).max(0.0);
    }

    /// Returns `true` when active decoders should be stepped before the next prefill chunk.
    ///
    /// - If no slot is prefilling: always `true` (when `has_decoders`).
    /// - If a fast-admit (`rem <= 32`) or exact-hit prefill is ready: `false` (let it join decode
    ///   immediately in ~1 ms).
    /// - Otherwise: `true` whenever `decode_share > 0` and accrued `credit_ms > 0` (or
    ///   `decode_share >= 0.99`).
    #[inline]
    pub fn should_run_decode(
        &self,
        has_decoders: bool,
        has_prefillers: bool,
        has_fast_prefill: bool,
    ) -> bool {
        if !has_decoders {
            return false;
        }
        if !has_prefillers {
            return true;
        }
        if has_fast_prefill {
            return false;
        }
        self.decode_share > 0.0 && (self.decode_share >= 0.99 || self.credit_ms > 0.0)
    }
}

/// Time-adaptive intra-chunk layer-yield planner.
///
/// Replaces static chunk-shrinking caps (like `DEFAULT_PREFILL_INTERLEAVE_CHUNK`) by keeping
/// prefill chunks at full hardware-optimal width (`T = 2048..8192`) and yielding cleanly
/// between transformer layers every `target_slice_ms` (~120 ms) whenever another slot is
/// actively decoding.
///
/// The layer stride `K` adapts online via an EMA of measured GPU `ms_per_layer`, automatically
/// tightening `K` at long KV context lengths (where attention dominates) and widening `K` on
/// short prompts so decode ITL stays smooth without hurting GEMM efficiency.
#[derive(Debug, Clone)]
pub struct LayerYieldPlanner {
    target_slice_ms: f64,
    fixed_k: Option<usize>,
    disabled: bool,
    ema_ms_per_layer: f64,
    last_chunk_bucket: usize,
}

impl LayerYieldPlanner {
    /// Initializes from `TALUS_PREFILL_YIELD_MS` (default `120.0`, `<= 0` disables) and
    /// `TALUS_PREFILL_YIELD_LAYERS` (optional fixed-K override; `< 0` disables).
    pub fn from_env() -> Self {
        let mut disabled = false;
        let mut fixed_k = None;
        if let Ok(v) = std::env::var("TALUS_PREFILL_YIELD_LAYERS") {
            if let Ok(k) = v.trim().parse::<isize>() {
                if k < 0 {
                    disabled = true;
                } else if k > 0 {
                    fixed_k = Some(k as usize);
                }
            }
        }
        let target_slice_ms = std::env::var("TALUS_PREFILL_YIELD_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(DEFAULT_PREFILL_YIELD_MS);
        if target_slice_ms <= 0.0 && fixed_k.is_none() {
            disabled = true;
        }
        Self {
            target_slice_ms: target_slice_ms.max(10.0),
            fixed_k,
            disabled,
            ema_ms_per_layer: 0.0,
            last_chunk_bucket: 0,
        }
    }

    pub fn new(target_slice_ms: f64) -> Self {
        Self {
            target_slice_ms: target_slice_ms.max(10.0),
            fixed_k: None,
            disabled: target_slice_ms <= 0.0,
            ema_ms_per_layer: 0.0,
            last_chunk_bucket: 0,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        !self.disabled
    }

    #[inline]
    pub fn ema_ms_per_layer(&self) -> f64 {
        self.ema_ms_per_layer
    }

    fn compute_stride(&self, n_layers: usize) -> usize {
        if let Some(k) = self.fixed_k {
            return k.clamp(1, n_layers.max(1));
        }
        if self.ema_ms_per_layer > 0.05 {
            let k = (self.target_slice_ms / self.ema_ms_per_layer).round() as usize;
            k.clamp(1, n_layers.max(1))
        } else {
            // Cold-start probe: ~1/8 of model depth (clamped to 2..=4 layers) so the first slice
            // measures actual GPU ms/layer quickly without freezing decode for >200 ms.
            (n_layers / 8).clamp(2, 4).min(n_layers.max(1))
        }
    }

    /// Starts a yield schedule for one prefill chunk of `chunk_tokens` across `n_layers`.
    pub fn begin_chunk(
        &mut self,
        chunk_tokens: usize,
        n_layers: usize,
        has_active_decoders: bool,
        decode_share: f64,
    ) -> ChunkYieldSession {
        if self.disabled
            || !has_active_decoders
            || decode_share <= 0.0
            || chunk_tokens < MIN_LAYER_YIELD_TOKENS
            || n_layers < 2
        {
            return ChunkYieldSession::disabled();
        }
        let bucket = (chunk_tokens / 512).max(1);
        if bucket != self.last_chunk_bucket {
            // Chunk width changed materially (e.g. tail chunk vs full chunk): re-probe quickly.
            self.ema_ms_per_layer = 0.0;
            self.last_chunk_bucket = bucket;
        }
        let stride = self.compute_stride(n_layers);
        ChunkYieldSession {
            enabled: true,
            slice_start_layer: 0,
            next_yield_layer: stride,
            yields_done: 0,
        }
    }

    /// Incorporates a newly measured `ms_per_layer` sample into the smoothed EMA.
    pub fn observe_layer_ms(&mut self, ms_per_layer: f64) {
        if !ms_per_layer.is_finite() || ms_per_layer <= 0.0 {
            return;
        }
        if self.ema_ms_per_layer <= 0.0 {
            self.ema_ms_per_layer = ms_per_layer;
        } else {
            const ALPHA: f64 = 0.35;
            self.ema_ms_per_layer = ALPHA * ms_per_layer + (1.0 - ALPHA) * self.ema_ms_per_layer;
        }
    }
}

/// Per-chunk cursor produced by [`LayerYieldPlanner::begin_chunk`].
#[derive(Debug, Clone, Copy)]
pub struct ChunkYieldSession {
    enabled: bool,
    slice_start_layer: usize,
    next_yield_layer: usize,
    yields_done: usize,
}

impl ChunkYieldSession {
    #[inline]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            slice_start_layer: 0,
            next_yield_layer: usize::MAX,
            yields_done: 0,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub fn yields_done(&self) -> usize {
        self.yields_done
    }

    /// Returns `true` if the engine should yield to active decoders right after finishing `layer`
    /// (`0`-based) and before starting `layer + 1`. Never yields on the final layer.
    #[inline]
    pub fn should_yield_after(&self, layer: usize, n_layers: usize) -> bool {
        self.enabled && layer + 1 < n_layers && (layer + 1) >= self.next_yield_layer
    }

    /// Updates the planner's `ms_per_layer` EMA with `prefill_slice_ms` (measured GPU time for
    /// `slice_start_layer..=layer`) and advances to the next adaptive yield boundary.
    pub fn record_yield(
        &mut self,
        planner: &mut LayerYieldPlanner,
        layer: usize,
        n_layers: usize,
        prefill_slice_ms: f64,
    ) {
        let layers_run = (layer + 1).saturating_sub(self.slice_start_layer).max(1);
        if prefill_slice_ms > 0.0 {
            planner.observe_layer_ms(prefill_slice_ms / (layers_run as f64));
        }
        self.yields_done += 1;
        self.slice_start_layer = layer + 1;
        let next_stride = planner.compute_stride(n_layers);
        self.next_yield_layer = self.slice_start_layer.saturating_add(next_stride);
    }

    /// Number of layers remaining in the final un-yielded tail after the last yield point.
    #[inline]
    pub fn remaining_layers_after_last_yield(&self, n_layers: usize) -> usize {
        n_layers.saturating_sub(self.slice_start_layer)
    }
}

/// Shared intra-chunk layer-yield decode drain used by every engine's `on_yield` callback.
///
/// Credits `prefill_slice_ms`, debits `first_decode_ms` (when `ran_first` is true), accumulates
/// total decode wall time into `decode_in_chunk_ms`, and drains any remaining earned decode
/// credit across additional decode rounds. Returns `(prefill_slice_ms, keep_yielding)`.
pub fn drain_layer_yield_decode(
    interleaver: &mut DecodeInterleaver,
    prefill_slice_ms: f64,
    first_decode_ms: f64,
    ran_first: bool,
    decode_in_chunk_ms: &mut f64,
    mut has_decoders: impl FnMut() -> bool,
    mut step_decode: impl FnMut() -> (bool, f64),
) -> (f64, bool) {
    if !ran_first {
        return (prefill_slice_ms, false);
    }
    *decode_in_chunk_ms += first_decode_ms;
    let still_dec = has_decoders();
    interleaver.on_prefill_work(prefill_slice_ms, false, still_dec);
    interleaver.on_decode_work(first_decode_ms);
    while has_decoders() && interleaver.credit_ms() > 0.0 {
        let (ran, dms) = step_decode();
        *decode_in_chunk_ms += dms;
        if !ran {
            break;
        }
        interleaver.on_decode_work(dms);
    }
    let keep = has_decoders() && interleaver.decode_share() > 0.0;
    (prefill_slice_ms, keep)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_interleaver_preserves_exact_duty_cycle_on_large_chunks() {
        let mut il = DecodeInterleaver::new(0.5, DEFAULT_MAX_CREDIT_MS);
        // Previously qwen4exp clamped credit at 500ms, collapsing a 1274ms chunk to 28% decode.
        // Now a 1274ms chunk at share=0.5 earns the full 1274ms credit (50% duty cycle).
        let c = il.on_prefill_work(1274.0, false, true);
        assert!((c - 1274.0).abs() < 1e-6);
        assert!(il.should_run_decode(true, true, false));

        il.on_decode_work(600.0);
        assert!(il.should_run_decode(true, true, false));
        il.on_decode_work(700.0);
        assert!(!il.should_run_decode(true, true, false));

        // Fast-admit prefill overrides decode credit so <=32-tok prompts join decode immediately.
        il.on_prefill_work(200.0, false, true);
        assert!(il.should_run_decode(true, true, false));
        assert!(!il.should_run_decode(true, true, true));

        // share = 0.0 disables interleaving and clears credit.
        il.set_decode_share(0.0);
        assert_eq!(il.credit_ms(), 0.0);
        assert!(!il.should_run_decode(true, true, false));
    }

    #[test]
    fn decode_interleaver_at_0_30_gives_exact_30_percent() {
        let mut il = DecodeInterleaver::new(0.3, DEFAULT_MAX_CREDIT_MS);
        // 140 ms prefill slice at 30% decode share earns 140 * (0.3 / 0.7) = 60 ms decode credit
        // => 60 / (140 + 60) = 30.0% duty cycle.
        let c = il.on_prefill_work(140.0, false, true);
        assert!((c - 60.0).abs() < 1e-6);
    }

    #[test]
    fn layer_yield_planner_adapts_stride_to_measured_gpu_speed() {
        let mut planner = LayerYieldPlanner::new(120.0);
        let n_layers = 40usize;
        let mut sess = planner.begin_chunk(8192, n_layers, true, 0.5);
        assert!(sess.is_enabled());

        // Cold probe on 40-layer model: stride = (40/8).clamp(2, 4) = 4 -> yields after layer 3.
        assert!(!sess.should_yield_after(0, n_layers));
        assert!(!sess.should_yield_after(2, n_layers));
        assert!(sess.should_yield_after(3, n_layers));

        // Suppose 4 layers took 240 ms (60 ms/layer) -> optimal stride for 120 ms is 2 layers!
        sess.record_yield(&mut planner, 3, n_layers, 240.0);
        assert!((planner.ema_ms_per_layer() - 60.0).abs() < 1e-6);
        assert!(!sess.should_yield_after(4, n_layers));
        assert!(sess.should_yield_after(5, n_layers));

        // Never yields on final layer (layer 39 of 40).
        let mut s2 = planner.begin_chunk(8192, n_layers, true, 0.5);
        for l in 0..n_layers {
            if s2.should_yield_after(l, n_layers) {
                assert!(l + 1 < n_layers);
                s2.record_yield(&mut planner, l, n_layers, 120.0);
            }
        }
        assert!(!s2.should_yield_after(n_layers - 1, n_layers));
        assert!(s2.yields_done() >= 15);
    }

    #[test]
    fn drain_layer_yield_decode_credits_and_drains_budget() {
        let mut il = DecodeInterleaver::new(0.5, DEFAULT_MAX_CREDIT_MS);
        let mut dec_ms = 0.0;
        let steps = std::cell::Cell::new(0usize);
        let (pf, keep) = drain_layer_yield_decode(
            &mut il,
            100.0,
            25.0,
            true,
            &mut dec_ms,
            || steps.get() < 5,
            || {
                steps.set(steps.get() + 1);
                (true, 30.0)
            },
        );
        assert!((pf - 100.0).abs() < 1e-6);
        assert!(keep);
        // Earned 100ms credit, debited 25ms first step, then 3 steps x 30ms (90ms >= 75ms remaining).
        assert_eq!(steps.get(), 3);
        assert!((dec_ms - 115.0).abs() < 1e-6);
        assert_eq!(il.credit_ms(), 0.0);

        let mut dec_ms2 = 0.0;
        let (pf2, keep2) = drain_layer_yield_decode(
            &mut il,
            50.0,
            0.0,
            false,
            &mut dec_ms2,
            || true,
            || (true, 10.0),
        );
        assert!((pf2 - 50.0).abs() < 1e-6);
        assert!(!keep2);
        assert_eq!(dec_ms2, 0.0);
    }

    #[test]
    fn layer_yield_planner_skips_short_chunks_or_no_decoders() {
        let mut planner = LayerYieldPlanner::new(120.0);
        assert!(!planner.begin_chunk(64, 40, true, 0.5).is_enabled());
        assert!(!planner.begin_chunk(8192, 40, false, 0.5).is_enabled());
        assert!(!planner.begin_chunk(8192, 40, true, 0.0).is_enabled());
    }

    #[test]
    fn prefill_scheduler_fair_mode_runs_two_long_prefills_concurrently() {
        let mut sched = PrefillScheduler::new(PrefillSchedMode::Fair, 2);
        // Slot 0 (192K) bootstrapped past 4096 tokens, Slot 1 (96K) waiting at 0:
        // Fair mode immediately admits Slot 1 into the 2-slot cohort instead of starving it!
        let cands = [
            PrefillCand {
                slot: 0,
                rem: 188_000,
                done: 4096,
                reuse: 0,
                tail_off: 4096,
                kv_growth: 0,
                wait_secs: 2.0,
            },
            PrefillCand {
                slot: 1,
                rem: 96_000,
                done: 0,
                reuse: 0,
                tail_off: 0,
                kv_growth: 0,
                wait_secs: 0.5,
            },
        ];
        assert_eq!(sched.select(&cands, 786_432, 200_000), Some((1, false)));

        // Once both are started, cyclic RR alternates 0 -> 1 -> 0 -> 1.
        let both_started = [
            PrefillCand {
                slot: 0,
                rem: 180_000,
                done: 12_000,
                reuse: 0,
                tail_off: 12_000,
                kv_growth: 0,
                wait_secs: 4.0,
            },
            PrefillCand {
                slot: 1,
                rem: 88_000,
                done: 8_000,
                reuse: 0,
                tail_off: 8_000,
                kv_growth: 0,
                wait_secs: 2.5,
            },
        ];
        assert_eq!(
            sched.select(&both_started, 786_432, 200_000),
            Some((0, false))
        );
        assert_eq!(
            sched.select(&both_started, 786_432, 200_000),
            Some((1, false))
        );
        assert_eq!(
            sched.select(&both_started, 786_432, 200_000),
            Some((0, false))
        );
    }
}
