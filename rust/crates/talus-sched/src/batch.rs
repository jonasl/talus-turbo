//! Shared multi-slot scheduler policy, command grammar, and backend trait (`talus-sched`).
//!
//! Lifted from `nemochonk_serve.rs` so `nemochonk`, `gemma4`, and `qwen4exp` share one
//! prefill scheduling policy (`Fair` / `Sjf` / `Rr` with warm-continuation fast-track,
//! wait-time aging, and KV-growth guard) and one multi-slot stdio command parser.

use std::io::Write;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::input_queue::{InputQueue, WaitLine};
use crate::telemetry::{write_mem_line, write_pool_line};

/// Throttles live `MEM`/`POOL` wire gauge refreshes (default 200 ms, immediate when `mem_dirty`).
#[derive(Debug, Clone)]
pub struct PoolReportTimer {
    last_tokens: usize,
    last_emit: Instant,
    interval: Duration,
}

impl PoolReportTimer {
    /// Creates a timer primed to emit on the first check (`force_first = true`).
    pub fn new(interval: Duration) -> Self {
        Self {
            last_tokens: usize::MAX,
            last_emit: Instant::now() - interval,
            interval,
        }
    }

    /// Standard 200 ms serve-loop telemetry cadence.
    pub fn default_200ms() -> Self {
        Self::new(Duration::from_millis(200))
    }

    /// Creates a timer seeded to the current token count (no immediate emit until state moves).
    pub fn seeded(current_tokens: usize, interval: Duration) -> Self {
        Self {
            last_tokens: current_tokens,
            last_emit: Instant::now(),
            interval,
        }
    }

    /// True if `dirty` is set or tokens moved and `interval` elapsed.
    #[inline]
    pub fn should_emit(&self, dirty: bool, current_tokens: usize) -> bool {
        dirty || (current_tokens != self.last_tokens && self.last_emit.elapsed() >= self.interval)
    }

    /// True if `dirty` is set or `interval` elapsed (even if token count did not move).
    #[inline]
    pub fn should_emit_interval(&self, dirty: bool) -> bool {
        dirty || self.last_emit.elapsed() >= self.interval
    }

    /// Records that a report was just emitted at `current_tokens`.
    #[inline]
    pub fn mark_emitted(&mut self, current_tokens: usize) {
        self.last_tokens = current_tokens;
        self.last_emit = Instant::now();
    }
}

/// Cadence gate for per-session idle KV eviction sweeps (default 1 s).
#[derive(Debug, Clone)]
pub struct IdleEvictTimer {
    last_check: Instant,
    interval: Duration,
}

impl IdleEvictTimer {
    pub fn new(interval: Duration) -> Self {
        Self {
            last_check: Instant::now(),
            interval,
        }
    }

    /// Standard 1 s idle-eviction check interval.
    pub fn default_1s() -> Self {
        Self::new(Duration::from_secs(1))
    }

    /// Returns `Some(now)` and resets the timer if `enabled` and `interval` has elapsed.
    #[inline]
    pub fn poll(&mut self, enabled: bool) -> Option<Instant> {
        if !enabled || self.last_check.elapsed() < self.interval {
            return None;
        }
        let now = Instant::now();
        self.last_check = now;
        Some(now)
    }

    #[inline]
    pub fn reset(&mut self, now: Instant) {
        self.last_check = now;
    }
}

// ============================================================================
// Prefill Scheduling Policy (`Fair` / `Sjf` / `Rr`)
// ============================================================================

/// Scheduling policy for interleaved `BPREFILL` slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillSchedMode {
    Fair,
    Sjf,
    Rr,
}

/// Reads `TALUS_PREFILL_SCHED` (`fair` | `sjf` | `rr`) and `TALUS_PREFILL_CONCURRENCY`.
pub fn prefill_sched_from_env() -> (PrefillSchedMode, usize) {
    let mode = match std::env::var("TALUS_PREFILL_SCHED")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "sjf" => PrefillSchedMode::Sjf,
        "rr" | "round_robin" | "round-robin" => PrefillSchedMode::Rr,
        _ => PrefillSchedMode::Fair,
    };
    let default_conc = match mode {
        PrefillSchedMode::Fair => 2,
        PrefillSchedMode::Sjf => 1,
        PrefillSchedMode::Rr => 8,
    };
    let conc = std::env::var("TALUS_PREFILL_CONCURRENCY")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default_conc)
        .max(1);
    (mode, conc)
}

/// Scheduling metadata for one pending `BPREFILL` slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefillCand {
    pub slot: usize,
    pub rem: usize,
    pub done: usize,
    pub reuse: usize,
    pub tail_off: usize,
    /// Additional KV rows needed beyond the slot's already-allocated capacity (`0` if it already fits).
    pub kv_growth: usize,
    pub wait_secs: f64,
}

/// Picks the next `BPREFILL` slot under `mode` (`Fair` default, `Sjf`, or `Rr`), returning
/// `Some((slot, is_fast_admit))`.
///
/// Guarantees:
/// 1. Instant admission for `rem <= 32` tokens (`is_fast_admit = true`),
/// 2. Interactive / warm-continuation fast-track (`rem <= 8192`, or `reuse >= 4096 && rem <= 16384`,
///    shortest-remaining-first) in `Fair` and `Sjf` modes,
/// 3. For long prefills in `Fair`/`Rr`: bounded concurrent cohort (`<= max_conc`) with cyclic
///    round-robin progress, shared-prefix bootstrap (`>= 4096` tok before admitting slot 2 in `Fair`),
///    wait-time aging (`1024 tok/s` credit), and a KV-growth guard requiring active headroom
///    (`free_kv >= cohort_rem + cand_rem + 65536`) before growing brand-new cold KV buffers.
pub fn select_prefill_slot(
    cands: &[PrefillCand],
    mode: PrefillSchedMode,
    max_conc: usize,
    last_rr_slot: Option<usize>,
    kv_pool_tokens: usize,
    active_used_kv_tokens: usize,
) -> Option<(usize, bool)> {
    if cands.is_empty() {
        return None;
    }
    // Tier 1: instant admission (<= 32 tok remaining)
    if let Some(c) = cands.iter().find(|c| c.rem <= 32) {
        return Some((c.slot, true));
    }
    // Tier 2: interactive / warm-continuation fast-track in Fair and Sjf modes
    if mode != PrefillSchedMode::Rr {
        if let Some(c) = cands
            .iter()
            .filter(|c| c.rem <= 8192 || (c.reuse >= 4096 && c.rem <= 16384))
            .min_by(|a, b| {
                a.rem
                    .cmp(&b.rem)
                    .then_with(|| b.wait_secs.total_cmp(&a.wait_secs))
                    .then_with(|| a.slot.cmp(&b.slot))
            })
        {
            return Some((c.slot, false));
        }
    }
    // Tier 3: pure SJF mode
    if mode == PrefillSchedMode::Sjf {
        let best = cands.iter().min_by(|a, b| {
            a.rem
                .cmp(&b.rem)
                .then_with(|| b.wait_secs.total_cmp(&a.wait_secs))
                .then_with(|| a.slot.cmp(&b.slot))
        })?;
        return Some((best.slot, false));
    }

    // Tier 3 (Fair / Rr): bounded active cohort + KV-growth guard + aged admission + cyclic RR
    let mut started: Vec<&PrefillCand> = cands.iter().filter(|c| c.tail_off > 0).collect();
    started.sort_by_key(|c| c.slot);
    let waiting: Vec<&PrefillCand> = cands.iter().filter(|c| c.tail_off == 0).collect();

    let pick_waiting = |w: &[&PrefillCand]| -> Option<usize> {
        w.iter()
            .min_by(|a, b| {
                let aged_a = a
                    .rem
                    .saturating_sub((a.wait_secs.max(0.0) * 1024.0) as usize);
                let aged_b = b
                    .rem
                    .saturating_sub((b.wait_secs.max(0.0) * 1024.0) as usize);
                aged_a
                    .cmp(&aged_b)
                    .then_with(|| b.wait_secs.total_cmp(&a.wait_secs))
                    .then_with(|| a.slot.cmp(&b.slot))
            })
            .map(|c| c.slot)
    };

    if started.is_empty() {
        return pick_waiting(&waiting).map(|s| (s, false));
    }

    let cap = max_conc.max(1);
    let prefix_bootstrapped = started.iter().any(|c| c.done >= 4096);
    if started.len() < cap
        && !waiting.is_empty()
        && (mode == PrefillSchedMode::Rr || prefix_bootstrapped)
    {
        let cohort_rem: usize = started.iter().map(|c| c.rem).sum();
        let free_kv = kv_pool_tokens.saturating_sub(active_used_kv_tokens);
        // Slots whose KV buffer already fits (`kv_growth == 0`) allocate zero extra VRAM and stay
        // eligible; cold buffers require headroom so concurrent prefills never exhaust the pool.
        let mut eligible: Vec<&PrefillCand> = waiting
            .into_iter()
            .filter(|c| {
                c.kv_growth == 0
                    || kv_pool_tokens == 0
                    || free_kv >= cohort_rem.saturating_add(c.rem).saturating_add(65536)
            })
            .collect();
        if !eligible.is_empty() {
            eligible.sort_by_key(|c| c.slot);
            if let Some(s) = pick_waiting(&eligible) {
                return Some((s, false));
            }
        }
    }

    // Cyclic round-robin across started cohort so every active prefill progresses fairly.
    let next = if let Some(last) = last_rr_slot {
        started
            .iter()
            .find(|c| c.slot > last)
            .copied()
            .unwrap_or(started[0])
    } else {
        started[0]
    };
    Some((next.slot, false))
}

// ============================================================================
// Unified Multi-Slot Command Grammar
// ============================================================================

/// Parsed command word from the multi-slot stdio engine protocol.
#[derive(Debug, Clone, PartialEq)]
pub enum SlotCommand<'a> {
    Quit,
    Stop,
    BStop(Option<usize>),
    BShare(f64),
    BYield,
    Clear,
    Reset,
    /// On-demand, idle-only cache eviction. Engines that do not implement it answer
    /// `EVICT_UNSUPPORTED`; it is deliberately separate from the destructive CLEAR/RESET commands.
    Evict,
    /// Cooperative memory reclaim: `SHRINK <target_bytes> [class,class,...]` asks the engine to
    /// free up to `target_bytes` across the requested shed classes (empty = every class in
    /// `SHED_ORDER`) and answer `SHRUNK <freed_bytes> <avail_bytes>`.
    Shrink {
        target_bytes: u64,
        classes: &'a str,
    },
    Pin,
    Unpin,
    Save(&'a str),
    Restore(&'a str),
    VGeom,
    BPrefill(&'a str),
    BGen {
        is_img: bool,
        rest: &'a str,
    },
    Gen {
        is_img: bool,
        rest: &'a str,
    },
    Score(&'a str),
    Unknown(&'a str),
}

/// Parses the leading protocol verb and trailing arguments of one trimmed stdin line.
pub fn parse_slot_command(line: &str) -> SlotCommand<'_> {
    let trimmed = line.trim();
    let (cmd, rest) = match trimmed.split_once(char::is_whitespace) {
        Some((c, r)) => (c, r.trim_start()),
        None => (trimmed, ""),
    };
    match cmd {
        "QUIT" => SlotCommand::Quit,
        "STOP" => SlotCommand::Stop,
        "BSTOP" => SlotCommand::BStop(rest.split_whitespace().next().and_then(|s| s.parse().ok())),
        "BSHARE" => SlotCommand::BShare(
            rest.split_whitespace()
                .next()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(0.0)
                .max(0.0),
        ),
        "BYIELD" => SlotCommand::BYield,
        "CLEAR" => SlotCommand::Clear,
        "RESET" => SlotCommand::Reset,
        "EVICT" => SlotCommand::Evict,
        "SHRINK" => {
            let mut it = rest.split_whitespace();
            let target_bytes = it.next().and_then(|s| s.parse().ok()).unwrap_or(0u64);
            let classes = it.next().unwrap_or("");
            SlotCommand::Shrink {
                target_bytes,
                classes,
            }
        }
        "PIN" => SlotCommand::Pin,
        "UNPIN" => SlotCommand::Unpin,
        "SAVE" => SlotCommand::Save(rest.trim()),
        "RESTORE" => SlotCommand::Restore(rest.trim()),
        "VGEOM" => SlotCommand::VGeom,
        "BPREFILL" => SlotCommand::BPrefill(rest),
        "BGEN" => SlotCommand::BGen {
            is_img: false,
            rest,
        },
        "BGENI" => SlotCommand::BGen { is_img: true, rest },
        "GEN" => SlotCommand::Gen {
            is_img: false,
            rest,
        },
        "GENI" => SlotCommand::Gen { is_img: true, rest },
        "SCORE" => SlotCommand::Score(rest),
        other => SlotCommand::Unknown(other),
    }
}

// ============================================================================
// Batched Engine Backend Contract & Shared Eviction Helper
// ============================================================================

/// Standardized backend contract for the unified Rust multi-slot serve loop.
///
/// Pure-Rust engines (`nemochonk`, `gemma4`) and the ported `qwen4exp` `batch > 0` plane
/// implement this trait so scheduling, protocol parsing, telemetry, and idle eviction live once.
pub trait BatchedEngineBackend {
    /// Maximum context length in tokens.
    fn max_context(&self) -> usize;
    /// Number of concurrent batch slots (`>= 1`).
    fn n_slots(&self) -> usize;
    /// Returns `(cells, free, main, slots, kv_mib)` for the `POOL` wire gauge.
    fn pool_report(&self) -> (u64, u64, u64, Vec<u64>, u64);
    /// Returns `true` if any slot is currently running a decode or prefill step.
    fn has_active_work(&self) -> bool;
    /// Handles a parsed [`SlotCommand`] with optional raw binary frame bytes.
    ///
    /// Returns `Ok(true)` to keep serving or `Ok(false)` on `QUIT`.
    fn handle_command(
        &mut self,
        cmd: SlotCommand<'_>,
        frame: Option<Vec<u8>>,
        out: &mut dyn Write,
    ) -> std::io::Result<bool>;
    /// Advances one cooperative decode/prefill quantum when no command is pending.
    fn step_quantum(&mut self, out: &mut dyn Write) -> std::io::Result<()>;
    /// Runs an idle-eviction sweep (emitting `BEVICT <slot>` for evicted batch slots).
    fn evict_idle(&mut self, now: Instant, out: &mut dyn Write) -> std::io::Result<()>;
    /// Drains completed background work (e.g. vision jobs) before the loop schedules anything.
    fn poll_async(&mut self, _out: &mut dyn Write) -> std::io::Result<()> {
        Ok(())
    }
    /// Consumes the backend's "memory report changed" flag; gates the `MEM` refresh inside the cadence.
    fn take_mem_dirty(&mut self) -> bool {
        false
    }
    /// Total live KV token count, for [`PoolReportTimer`]'s movement detection.
    fn total_tokens(&self) -> usize {
        0
    }
    /// Whether idle-eviction sweeps run (gates both the sweep and the timed command wait).
    fn idle_evict_enabled(&self) -> bool {
        true
    }
    /// The loop consumed a `STOP` cancel for slot `s` from the [`InputQueue`]; pass it to the backend.
    fn note_cancel(&mut self, _slot: usize, _out: &mut dyn Write) -> std::io::Result<()> {
        Ok(())
    }
    /// The loop consumed a solo `STOP` signal from the [`InputQueue`]; pass it to the backend.
    fn note_stop(&mut self, _out: &mut dyn Write) -> std::io::Result<()> {
        Ok(())
    }
    /// Optional brief coalescing window when a newly admitted batch slot has emitted its initial
    /// token and is waiting for sibling `BGEN`/`BPREFILL` arrivals before starting its first GPU
    /// decode step (`Duration::ZERO` by default).
    fn batch_coalesce_wait(&self) -> Duration {
        Duration::ZERO
    }
    /// Optional short poll timeout when no sync decode/prefill work is active but background async
    /// work (such as an async vision encoder) is in flight (`None` by default).
    fn async_poll_wait(&self) -> Option<Duration> {
        None
    }
    /// Emits this engine's `MEM` line; the default carries just the token count.
    fn emit_mem(&self, out: &mut dyn Write) -> std::io::Result<()> {
        write_mem_line(out, &[("tokens", self.total_tokens() as u64)])
    }
    /// Emits a `POOL` gauge line using the standardized wire format.
    fn emit_pool(&self, out: &mut dyn Write) -> std::io::Result<()> {
        let (cells, free, main, slots, kv_mib) = self.pool_report();
        write_pool_line(out, cells, free, main, &slots, kv_mib)
    }
}

/// The startup banner lines [`serve_batched_stdio`] emits before it starts serving: the full `INFO` line, an
/// optional `VROW`, and the `READY` body (the loop writes `"READY {ready}"`). Each engine owns its text; the
/// emission order matches the hand-rolled loops this replaces (`INFO`, `VROW`, `MEM`, `READY`, `POOL`).
pub struct ServeStartup<'a> {
    pub info: &'a str,
    pub vrow: Option<&'a str>,
    pub ready: &'a str,
}

/// Cadence overrides for [`serve_batched_stdio`] (defaults: the 200 ms / 1 s serve-loop standards; tests shrink
/// them to zero so a deterministic drive exercises the timers).
#[derive(Debug, Clone, Copy)]
pub struct LoopTimers {
    pub pool_interval: Duration,
    pub evict_interval: Duration,
}

impl Default for LoopTimers {
    fn default() -> Self {
        LoopTimers {
            pool_interval: Duration::from_millis(200),
            evict_interval: Duration::from_secs(1),
        }
    }
}

/// The unified multi-slot stdio serve loop (Workstream R1): one driver for every [`BatchedEngineBackend`],
/// preserving the exact wire protocol the hand-rolled `nemochonk`/`gemma4`/`qwen4exp` loops established.
///
/// Each iteration drains async work, refreshes `MEM`/`POOL` on their cadences (the eviction sweep runs even while
/// sibling slots stay active), forwards consumed `STOP` cancels, waits for the next command under the activity
/// discipline (poll when busy, 1 s timed wait when idle-evicting, block otherwise), dispatches it, and advances
/// one decode quantum when no command was pending. Returns on `QUIT` or stdin EOF.
pub fn serve_batched_stdio<B: BatchedEngineBackend>(
    backend: &mut B,
    input: &Arc<InputQueue>,
    out: &mut dyn Write,
    startup: &ServeStartup<'_>,
    timers: LoopTimers,
) -> std::io::Result<()> {
    writeln!(out, "{}", startup.info)?;
    if let Some(v) = startup.vrow {
        writeln!(out, "{v}")?;
    }
    backend.emit_mem(out)?;
    writeln!(out, "READY {}", startup.ready)?;
    out.flush()?;
    backend.emit_pool(out)?;

    let mut pool_timer = PoolReportTimer::new(timers.pool_interval);
    let mut evict_timer = IdleEvictTimer::new(timers.evict_interval);
    // Prime like the hand-rolled loops: the startup reports above consumed the boot dirty flag.
    let _ = backend.take_mem_dirty();
    pool_timer.mark_emitted(backend.total_tokens());

    loop {
        backend.poll_async(out)?;

        let dirty = backend.take_mem_dirty();
        if pool_timer.should_emit(dirty, backend.total_tokens()) {
            if dirty {
                backend.emit_mem(out)?;
            }
            backend.emit_pool(out)?;
            pool_timer.mark_emitted(backend.total_tokens());
        }
        if let Some(now) = evict_timer.poll(backend.idle_evict_enabled()) {
            backend.evict_idle(now, out)?;
        }

        if input.is_stopped() {
            input.clear_stop();
            backend.note_stop(out)?;
        }
        for slot in 0..backend.n_slots() {
            if input.take_slot_cancel(slot) {
                backend.note_cancel(slot, out)?;
            }
        }

        let line = if backend.has_active_work() {
            if let Some(l) = input.try_next_line() {
                Some(l)
            } else {
                let wait = backend.batch_coalesce_wait();
                if !wait.is_zero() {
                    match input.next_line_timed(wait) {
                        WaitLine::Line(l) => Some(l),
                        WaitLine::Timeout => None,
                        WaitLine::Eof => return Ok(()),
                    }
                } else {
                    None
                }
            }
        } else if let Some(wait) = backend.async_poll_wait() {
            match input.next_line_timed(wait) {
                WaitLine::Line(l) => Some(l),
                WaitLine::Timeout => None,
                WaitLine::Eof => return Ok(()),
            }
        } else if backend.idle_evict_enabled() {
            match input.next_line_timed(Duration::from_secs(1)) {
                WaitLine::Line(l) => Some(l),
                WaitLine::Timeout => None,
                WaitLine::Eof => return Ok(()),
            }
        } else {
            match input.next_line() {
                Some(l) => Some(l),
                None => return Ok(()),
            }
        };
        if let Some((text, frame)) = line {
            let cmd = parse_slot_command(&text);
            if matches!(cmd, SlotCommand::Gen { .. }) {
                // Clear any stale trailing `STOP` from a previously finished solo request
                // that arrived while the engine was idle before this new `GEN`.
                input.clear_stop();
            }
            if !backend.handle_command(cmd, frame, out)? {
                return Ok(());
            }
            continue;
        }
        if backend.has_active_work() {
            backend.step_quantum(out)?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_slot_command_covers_all_verbs() {
        assert_eq!(parse_slot_command("QUIT"), SlotCommand::Quit);
        assert_eq!(parse_slot_command("BSTOP 3"), SlotCommand::BStop(Some(3)));
        assert_eq!(parse_slot_command("BSTOP bad"), SlotCommand::BStop(None));
        assert_eq!(parse_slot_command("BSHARE 0.25"), SlotCommand::BShare(0.25));
        assert_eq!(parse_slot_command("BSHARE -1.0"), SlotCommand::BShare(0.0));
        assert_eq!(parse_slot_command("BYIELD 0"), SlotCommand::BYield);
        assert_eq!(parse_slot_command("EVICT"), SlotCommand::Evict);
        assert_eq!(
            parse_slot_command("SAVE /tmp/a.sess"),
            SlotCommand::Save("/tmp/a.sess")
        );
        assert_eq!(
            parse_slot_command("RESTORE  /tmp/b.sess"),
            SlotCommand::Restore("/tmp/b.sess")
        );
        assert_eq!(
            parse_slot_command("BGENI 1 64 @raw 10,11"),
            SlotCommand::BGen {
                is_img: true,
                rest: "1 64 @raw 10,11"
            }
        );
        assert_eq!(
            parse_slot_command("BPREFILL 0 32 1,2"),
            SlotCommand::BPrefill("0 32 1,2")
        );
        assert_eq!(parse_slot_command("FOO bar"), SlotCommand::Unknown("FOO"));
    }

    #[test]
    fn pool_and_evict_timers_throttle_and_dirty_override() {
        let mut pt = PoolReportTimer::default_200ms();
        assert!(pt.should_emit(false, 0));
        pt.mark_emitted(10);
        assert!(!pt.should_emit(false, 10));
        assert!(!pt.should_emit(false, 11)); // within 200 ms
        assert!(pt.should_emit(true, 10)); // dirty overrides throttle

        let mut et = IdleEvictTimer::new(Duration::from_millis(20));
        assert!(et.poll(false).is_none());
        assert!(et.poll(true).is_none());
        std::thread::sleep(Duration::from_millis(25));
        assert!(et.poll(true).is_some());
        assert!(et.poll(true).is_none());
    }

    #[test]
    fn select_prefill_slot_fair_sjf_rr_and_kv_guard() {
        // Tier 1 instant admit
        let cands = [
            PrefillCand {
                slot: 0,
                rem: 100_000,
                done: 1000,
                reuse: 0,
                tail_off: 1000,
                kv_growth: 0,
                wait_secs: 5.0,
            },
            PrefillCand {
                slot: 1,
                rem: 16,
                done: 0,
                reuse: 0,
                tail_off: 0,
                kv_growth: 0,
                wait_secs: 0.0,
            },
        ];
        assert_eq!(
            select_prefill_slot(&cands, PrefillSchedMode::Fair, 2, None, 200_000, 0),
            Some((1, true))
        );

        // Tier 2 warm continuation fast-track
        let warm = [
            PrefillCand {
                slot: 0,
                rem: 120_000,
                done: 4096,
                reuse: 0,
                tail_off: 4096,
                kv_growth: 0,
                wait_secs: 2.0,
            },
            PrefillCand {
                slot: 2,
                rem: 12_000,
                done: 8192,
                reuse: 8192,
                tail_off: 0,
                kv_growth: 0,
                wait_secs: 0.1,
            },
        ];
        assert_eq!(
            select_prefill_slot(&warm, PrefillSchedMode::Fair, 2, Some(0), 200_000, 0),
            Some((2, false))
        );

        // KV-growth guard blocks brand-new cold slot when headroom is insufficient,
        // while keeping already-allocated slot eligible.
        let guarded = [
            PrefillCand {
                slot: 0,
                rem: 80_000,
                done: 8192,
                reuse: 0,
                tail_off: 8192,
                kv_growth: 0,
                wait_secs: 1.0,
            },
            PrefillCand {
                slot: 1,
                rem: 80_000,
                done: 0,
                reuse: 0,
                tail_off: 0,
                kv_growth: 80_000,
                wait_secs: 1.0,
            },
        ];
        assert_eq!(
            select_prefill_slot(
                &guarded,
                PrefillSchedMode::Fair,
                2,
                Some(0),
                100_000,
                20_000
            ),
            Some((0, false))
        );
    }

    #[test]
    fn bench_select_prefill_slot() {
        let cands: Vec<PrefillCand> = (0..8)
            .map(|i| PrefillCand {
                slot: i,
                rem: 40_000 + i * 10_000,
                done: if i < 2 { 8192 } else { 0 },
                reuse: 0,
                tail_off: if i < 2 { 4096 } else { 0 },
                kv_growth: if i < 2 { 0 } else { 40_000 },
                wait_secs: i as f64 * 0.5,
            })
            .collect();
        let iters = 100_000usize;
        let t0 = Instant::now();
        let mut last: Option<(usize, bool)> = None;
        for _ in 0..iters {
            last = select_prefill_slot(
                &cands,
                PrefillSchedMode::Fair,
                2,
                last.map(|x| x.0),
                300_000,
                80_000,
            );
        }
        let elapsed = t0.elapsed();
        assert!(last.is_some());
        eprintln!(
            "microbench select_prefill_slot (8 slots): {iters} picks in {:.2} ms ({:.0} picks/s)",
            elapsed.as_secs_f64() * 1000.0,
            iters as f64 / elapsed.as_secs_f64().max(1e-9)
        );
    }
    // ---- Workstream R1: serve_batched_stdio driven by a mock backend -------------------------------

    /// A two-slot backend with chunked prefill (2 quanta per prefill), auto-finish at 3 produced tokens,
    /// once-per-slot idle eviction, and a mem-dirty flag set by BSHARE. Enough surface to exercise every
    /// branch of the unified loop without a GPU.
    struct MockBackend {
        active: [bool; 2],
        prefill_ticks: [u32; 2],
        produced: [u64; 2],
        evicted: [bool; 2],
        mem_dirty: bool,
        decode_share: f64,
    }

    impl MockBackend {
        fn new() -> Self {
            MockBackend {
                active: [false; 2],
                prefill_ticks: [0; 2],
                produced: [0; 2],
                evicted: [false; 2],
                mem_dirty: false,
                decode_share: 0.5,
            }
        }

        fn stop_slot(&mut self, s: usize, out: &mut dyn Write) -> std::io::Result<bool> {
            if self.prefill_ticks[s] > 0 && !self.active[s] {
                return Ok(true);
            }
            let cancelling = self.prefill_ticks[s] > 0;
            self.active[s] = false;
            self.prefill_ticks[s] = 0;
            if cancelling {
                writeln!(out, "BPDONE {s} {} cancel 0", self.produced[s])?;
            } else if self.produced[s] > 0 {
                writeln!(out, "BDONE {s} {} stop", self.produced[s])?;
            }
            Ok(true)
        }
    }

    impl BatchedEngineBackend for MockBackend {
        fn max_context(&self) -> usize {
            1024
        }
        fn n_slots(&self) -> usize {
            2
        }
        fn pool_report(&self) -> (u64, u64, u64, Vec<u64>, u64) {
            (
                4096,
                4096 - self.produced[0] - self.produced[1],
                0,
                vec![0; 2],
                0,
            )
        }
        fn has_active_work(&self) -> bool {
            self.active[0] || self.active[1]
        }
        fn handle_command(
            &mut self,
            cmd: SlotCommand<'_>,
            _frame: Option<Vec<u8>>,
            out: &mut dyn Write,
        ) -> std::io::Result<bool> {
            match cmd {
                SlotCommand::Quit => Ok(false),
                SlotCommand::BPrefill(rest) => {
                    let s: usize = rest.trim().parse().unwrap_or(9);
                    if s < 2 && !self.active[s] {
                        self.active[s] = true;
                        writeln!(out, "BPP {s} 0")?;
                    }
                    Ok(true)
                }
                SlotCommand::BStop(Some(s)) if s < 2 => self.stop_slot(s, out),
                SlotCommand::BShare(x) => {
                    self.decode_share = x;
                    self.mem_dirty = true;
                    Ok(true)
                }
                _ => Ok(true),
            }
        }
        fn step_quantum(&mut self, out: &mut dyn Write) -> std::io::Result<()> {
            for s in 0..2 {
                if !self.active[s] {
                    continue;
                }
                if self.prefill_ticks[s] > 0 && self.prefill_ticks[s] < 2 {
                    self.prefill_ticks[s] += 1;
                    if self.prefill_ticks[s] == 2 {
                        writeln!(out, "BPT {s}")?;
                    } else {
                        writeln!(out, "BPP {s} 1")?;
                    }
                    continue;
                }
                if self.prefill_ticks[s] == 0 {
                    // just admitted: the first quantum starts the chunked prefill
                    self.prefill_ticks[s] = 1;
                    writeln!(out, "BPP {s} 0")?;
                    continue;
                }
                self.produced[s] += 1;
                if self.produced[s] >= 3 {
                    self.active[s] = false;
                    self.prefill_ticks[s] = 0;
                    writeln!(out, "BDONE {s} 3 length")?;
                }
            }
            Ok(())
        }
        fn evict_idle(&mut self, _now: Instant, out: &mut dyn Write) -> std::io::Result<()> {
            for s in 0..2 {
                if !self.active[s] && !self.evicted[s] {
                    self.evicted[s] = true;
                    writeln!(out, "BEVICT {s}")?;
                }
            }
            Ok(())
        }
        fn take_mem_dirty(&mut self) -> bool {
            std::mem::take(&mut self.mem_dirty)
        }
        fn total_tokens(&self) -> usize {
            (self.produced[0] + self.produced[1]) as usize
        }
        fn note_cancel(&mut self, slot: usize, out: &mut dyn Write) -> std::io::Result<()> {
            self.stop_slot(slot, out).map(|_| ())
        }
    }

    fn mock_startup() -> ServeStartup<'static> {
        ServeStartup {
            info: "INFO engine=talus model=mock",
            vrow: Some("VROW rows=0"),
            ready: "1024 stop",
        }
    }

    /// Startup banner order (INFO, VROW, MEM, READY, POOL), BPREFILL admission, BSHARE's mem-dirty refresh,
    /// and QUIT exiting the loop.
    #[test]
    fn serve_batched_stdio_drives_startup_and_commands() {
        let mut eng = MockBackend::new();
        let input = Arc::new(InputQueue::new());
        input.push_line("BPREFILL 1".into(), None);
        input.push_line("BSHARE 0.25".into(), None);
        input.push_line("QUIT".into(), None);
        let mut out: Vec<u8> = Vec::new();
        serve_batched_stdio(
            &mut eng,
            &input,
            &mut out,
            &mock_startup(),
            LoopTimers {
                pool_interval: Duration::ZERO,
                evict_interval: Duration::from_secs(3600), // off for this test
            },
        )
        .unwrap();
        let txt = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = txt.lines().collect();
        assert_eq!(lines[0], "INFO engine=talus model=mock");
        assert_eq!(lines[1], "VROW rows=0");
        assert_eq!(lines[2], "MEM tokens=0");
        assert_eq!(lines[3], "READY 1024 stop");
        assert!(lines[4].starts_with("POOL "));
        assert!(txt.contains("BPP 1"), "prefill admitted: {txt}");
        assert!((eng.decode_share - 0.25).abs() < 1e-9);
        // BSHARE set mem_dirty: the cadence refreshed MEM (zero interval) before QUIT ended the loop.
        assert!(
            txt.matches("MEM ").count() >= 2,
            "mem refresh after BSHARE: {txt}"
        );
    }

    /// The idle-eviction sweep runs while a sibling slot stays active: BPREFILL admits slot 0, the zero-interval
    /// sweep evicts the idle slot 1 exactly once, and the admitted slot keeps working.
    #[test]
    fn serve_batched_stdio_evicts_idle_sibling_while_active() {
        let mut eng = MockBackend::new();
        let input = Arc::new(InputQueue::new());
        input.push_line("BPREFILL 0".into(), None);
        input.push_line("QUIT".into(), None);
        let mut out: Vec<u8> = Vec::new();
        serve_batched_stdio(
            &mut eng,
            &input,
            &mut out,
            &mock_startup(),
            LoopTimers {
                pool_interval: Duration::ZERO,
                evict_interval: Duration::ZERO, // sweep every iteration
            },
        )
        .unwrap();
        let txt = String::from_utf8(out).unwrap();
        assert!(txt.contains("BPP 0"), "sibling admitted: {txt}");
        assert_eq!(
            txt.matches("BEVICT 1").count(),
            1,
            "idle sibling evicted once: {txt}"
        );
    }

    /// A STOP cancel mid-prefill ends the slot with `BDONE ... cancel` (the loop's cancel check runs before each
    /// line read, so a pre-queued BSTOP always precedes its request; this drives the backend directly, the way
    /// the live loop meets a cancel that lands while the slot is mid-prefill).
    #[test]
    fn mock_backend_cancel_mid_prefill_reports_bpdone() {
        let mut eng = MockBackend::new();
        let mut out: Vec<u8> = Vec::new();
        eng.handle_command(parse_slot_command("BPREFILL 0"), None, &mut out)
            .unwrap();
        eng.step_quantum(&mut out).unwrap(); // first quantum starts the chunked prefill
        assert!(eng.active[0] && eng.prefill_ticks[0] == 1);
        eng.note_cancel(0, &mut out).unwrap();
        let txt = String::from_utf8(out).unwrap();
        assert!(
            txt.contains("BPDONE 0"),
            "mid-prefill cancel reported: {txt}"
        );
        assert!(!eng.active[0] && eng.prefill_ticks[0] == 0, "slot stopped");
    }

    /// stdin EOF with nothing queued ends the loop cleanly (the timed-wait branch's Eof outcome).
    #[test]
    fn serve_batched_stdio_eof_exits() {
        let mut eng = MockBackend::new();
        let input = Arc::new(InputQueue::new());
        input.mark_eof();
        let mut out: Vec<u8> = Vec::new();
        serve_batched_stdio(
            &mut eng,
            &input,
            &mut out,
            &mock_startup(),
            LoopTimers::default(),
        )
        .unwrap();
        let txt = String::from_utf8(out).unwrap();
        assert!(txt.starts_with("INFO engine=talus model=mock\n"));
        assert!(
            txt.contains("READY 1024 stop"),
            "banner emitted before EOF: {txt}"
        );
    }

    #[test]
    fn shrink_command_parses_target_and_classes() {
        assert_eq!(
            parse_slot_command("SHRINK 268435456 vision_cache,expert_cache"),
            SlotCommand::Shrink {
                target_bytes: 268435456,
                classes: "vision_cache,expert_cache",
            }
        );
        assert_eq!(
            parse_slot_command("SHRINK 1024"),
            SlotCommand::Shrink {
                target_bytes: 1024,
                classes: "",
            }
        );
        assert_eq!(
            parse_slot_command("SHRINK bad"),
            SlotCommand::Shrink {
                target_bytes: 0,
                classes: "",
            }
        );
    }
}
