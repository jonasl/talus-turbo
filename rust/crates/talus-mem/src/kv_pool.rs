//! Pure-Rust KV pool chunk bookkeeping (`KvChunkMap`) and unified session-pool lifecycle controller.
//!
//! `KvChunkMap` is an exact Rust port of `src/core/kv_chunks.cpp` (lowest-chunk-first free stack,
//! trash-chunk sentinel, atomic `reserve`, `shrink`, `swap`, `steal`, `give_back`, and monotonic
//! `version`) with zero GPU calls.
//!
//! `SessionPoolController` unifies the duplicated per-session KV sizing, lazy allocation state,
//! idle-eviction sweep, and `POOL` gauge reporting previously scattered across
//! `nemochonk/engine.rs`, `gemma4/engine.rs`, and `talus-cli/src/lib.rs`.

use std::time::Instant;

use talus_core_api::CoreError;

// ============================================================================
// KvChunkMap (port of src/core/kv_chunks.cpp)
// ============================================================================

/// Logical lane identifier within a [`KvChunkMap`].
pub type LaneId = usize;

#[derive(Debug, Clone)]
struct LaneData {
    table: Vec<i32>,
    held: usize,
}

/// Shared KV pool bookkeeping with no GPU dependencies.
///
/// The pool exposes `n_chunks` usable chunks (`0..n_chunks`) plus one sentinel `trash()` chunk at
/// index `n_chunks`. Each lane owns a fixed-size mapping table `logical_chunk -> pool_chunk` where
/// `[0..held)` are allocated pool chunks and `[held..)` point at `trash()` so writes past a lane's
/// reservation cannot corrupt another lane's cells.
#[derive(Debug, Clone, Default)]
pub struct KvChunkMap {
    n_chunks: usize,
    version: u64,
    /// LIFO stack of free chunk indices (lowest chunk popped first on a fresh pool).
    free: Vec<i32>,
    /// Optional retained-free pool for VMM hysteresis (`--kv-grow` warm reuse).
    retained: Vec<i32>,
    retain_limit: usize,
    lanes: Vec<LaneData>,
}

impl KvChunkMap {
    /// Creates an empty, inactive chunk map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Initializes the map with `n_chunks` usable chunks (all free; `trash() == n_chunks`).
    /// Forgets all existing lanes and resets `version` to 0.
    pub fn init(&mut self, n_chunks: usize) {
        self.n_chunks = n_chunks;
        self.version = 0;
        self.lanes.clear();
        self.retained.clear();
        self.free.clear();
        self.free.reserve(n_chunks);
        // Push highest-to-lowest so `pop()` hands out chunk 0, 1, 2, ... first.
        for c in (0..n_chunks).rev() {
            self.free.push(c as i32);
        }
    }

    /// Configures warm-reuse retention cap (chunks kept in `retained` before unmapping).
    pub fn set_retain_limit(&mut self, retain_chunks: usize) {
        self.retain_limit = retain_chunks;
    }

    /// True if at least one usable chunk is configured.
    #[inline]
    pub fn active(&self) -> bool {
        self.n_chunks > 0
    }

    /// Registers a lane whose table holds `logical_chunks` entries, all mapped to `trash()`.
    pub fn add_lane(&mut self, logical_chunks: usize) -> LaneId {
        let trash = self.trash();
        self.lanes.push(LaneData {
            table: vec![trash; logical_chunks],
            held: 0,
        });
        self.lanes.len() - 1
    }

    /// Number of registered lanes.
    #[inline]
    pub fn lane_count(&self) -> usize {
        self.lanes.len()
    }

    /// Backs `lane`'s logical chunks `[0..need)` (`need` clamped to `logical(lane)`).
    ///
    /// Returns `Ok(changed)` when `lane` holds `[0..need)` (preferring `retained` warm chunks
    /// before `free`), or `Err(())` with **nothing modified** if insufficient free chunks exist.
    #[allow(clippy::result_unit_err)]
    pub fn reserve(&mut self, lane: LaneId, need: usize) -> Result<bool, ()> {
        let l = &mut self.lanes[lane];
        let need = need.min(l.table.len());
        if need <= l.held {
            return Ok(false);
        }
        let missing = need - l.held;
        if missing > self.free.len() + self.retained.len() {
            return Err(());
        }
        for slot in &mut l.table[l.held..need] {
            let chunk = self
                .retained
                .pop()
                .or_else(|| self.free.pop())
                .expect("checked capacity");
            *slot = chunk;
        }
        l.held = need;
        self.version += 1;
        Ok(true)
    }

    /// Returns `lane`'s tail chunks `[keep..held)` back to the pool.
    ///
    /// Tail order is reversed on push so the lowest freed chunk is handed out next (matching
    /// `src/core/kv_chunks.cpp`). Returns `true` if the lane table changed.
    pub fn shrink(&mut self, lane: LaneId, keep: usize) -> bool {
        let trash = self.trash();
        let l = &mut self.lanes[lane];
        if l.held <= keep {
            return false;
        }
        for c in (keep..l.held).rev() {
            let chunk = l.table[c];
            l.table[c] = trash;
            if self.retained.len() < self.retain_limit {
                self.retained.push(chunk);
            } else {
                self.free.push(chunk);
            }
        }
        l.held = keep;
        self.version += 1;
        true
    }

    /// Returns all held chunks of `lane` to the pool.
    #[inline]
    pub fn release(&mut self, lane: LaneId) -> bool {
        self.shrink(lane, 0)
    }

    /// Moves all retained warm chunks back into `free`, returning the flushed chunks so a VMM
    /// backend can unmap their physical pages.
    pub fn flush_retained(&mut self) -> Vec<i32> {
        if self.retained.is_empty() {
            return Vec::new();
        }
        let flushed = std::mem::take(&mut self.retained);
        for &chunk in flushed.iter().rev() {
            self.free.push(chunk);
        }
        self.version += 1;
        flushed
    }

    /// Exchanges two lanes' chunk tables in place (must have identical logical length).
    pub fn swap(&mut self, a: LaneId, b: LaneId) -> bool {
        if a == b || a >= self.lanes.len() || b >= self.lanes.len() {
            return false;
        }
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let (left, right) = self.lanes.split_at_mut(hi);
        let la = &mut left[lo];
        let lb = &mut right[0];
        if la.table.len() != lb.table.len() {
            return false;
        }
        la.table.swap_with_slice(&mut lb.table);
        std::mem::swap(&mut la.held, &mut lb.held);
        self.version += 1;
        true
    }

    /// Detaches all held chunks of `lane` without returning them to `free` (caller owns them until
    /// [`Self::give_back`]). Resets the lane table to `trash()` and `held` to 0.
    pub fn steal(&mut self, lane: LaneId) -> Vec<i32> {
        let trash = self.trash();
        let l = &mut self.lanes[lane];
        if l.held == 0 {
            return Vec::new();
        }
        let out = l.table[..l.held].to_vec();
        l.table[..l.held].fill(trash);
        l.held = 0;
        self.version += 1;
        out
    }

    /// Returns chunks previously detached via [`Self::steal`] back to the pool.
    pub fn give_back(&mut self, chunks: &[i32]) {
        if chunks.is_empty() {
            return;
        }
        for &chunk in chunks.iter().rev() {
            if self.retained.len() < self.retain_limit {
                self.retained.push(chunk);
            } else {
                self.free.push(chunk);
            }
        }
        self.version += 1;
    }

    /// Number of chunks currently held by `lane`.
    #[inline]
    pub fn held(&self, lane: LaneId) -> usize {
        self.lanes[lane].held
    }

    /// Logical chunk table length of `lane`.
    #[inline]
    pub fn logical(&self, lane: LaneId) -> usize {
        self.lanes[lane].table.len()
    }

    /// Read-only view of `lane`'s logical-to-physical chunk table.
    #[inline]
    pub fn table(&self, lane: LaneId) -> &[i32] {
        &self.lanes[lane].table
    }

    /// Number of unallocated chunks (both `free` and `retained`).
    #[inline]
    pub fn free_chunks(&self) -> usize {
        self.free.len() + self.retained.len()
    }

    /// Number of chunks currently sitting in the warm `retained` cache.
    #[inline]
    pub fn retained_chunks(&self) -> usize {
        self.retained.len()
    }

    /// Total usable chunks configured.
    #[inline]
    pub fn n_chunks(&self) -> usize {
        self.n_chunks
    }

    /// Sentinel chunk index representing unreserved entries (`== n_chunks`).
    #[inline]
    pub fn trash(&self) -> i32 {
        self.n_chunks as i32
    }

    /// Monotonic counter bumped on every table mutation.
    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }
}

// ============================================================================
// SessionPoolController (shared budget / lazy / idle-evict / POOL telemetry)
// ============================================================================

/// Minimum per-session KV floor when dividing `--kv-pool-tokens` across sessions.
pub const MIN_SESSION_KV_FLOOR: usize = 1024;

/// Computes each session's KV row ceiling from `max_ctx`, `kv_pool_tokens`, and `n_sessions`.
///
/// Matches the shared rule across `nemochonk` and `gemma4`: `kv_pool_tokens == 0` disables the
/// cap and returns `max_ctx`; otherwise divides evenly across `n_sessions.max(1)` and clamps to
/// `[min(1024, max_ctx), max_ctx]`.
pub fn per_session_kv_cap(max_ctx: usize, kv_pool_tokens: usize, n_sessions: usize) -> usize {
    if kv_pool_tokens == 0 {
        return max_ctx;
    }
    let n = n_sessions.max(1);
    (kv_pool_tokens / n).clamp(MIN_SESSION_KV_FLOOR.min(max_ctx), max_ctx)
}

/// Computes eager session capacities whose sum fits a shared KV budget.
///
/// The usual per-session ceiling is retained when it already fits.  If the minimum-session
/// floor makes the sum too large (or rounding does), the budget is divided across sessions with
/// remainder assigned to the earliest sessions.  Growable engines use a different policy: each
/// session may have the whole pool as its ceiling, while the allocation check below limits the
/// sum of resident capacities.
pub fn shared_session_kv_caps(
    max_ctx: usize,
    kv_pool_tokens: usize,
    n_sessions: usize,
    kv_grow: bool,
) -> Vec<usize> {
    let n = n_sessions.max(1);
    if kv_pool_tokens == 0 {
        return vec![max_ctx; n];
    }
    if kv_grow {
        return vec![max_ctx.min(kv_pool_tokens); n];
    }
    let mut caps = vec![per_session_kv_cap(max_ctx, kv_pool_tokens, n); n];
    let total = caps
        .iter()
        .fold(0usize, |sum, cap| sum.saturating_add(*cap));
    if total <= kv_pool_tokens {
        return caps;
    }
    let share = kv_pool_tokens / n;
    let remainder = kv_pool_tokens % n;
    for (idx, cap) in caps.iter_mut().enumerate() {
        *cap = (*cap).min(share + usize::from(idx < remainder));
    }
    caps
}

/// Checks a replacement session allocation against the engine-wide KV row budget.
///
/// `allocated_rows` is the sum of all currently resident session capacities, including the
/// session being replaced; `current_rows` is that session's old capacity and `new_rows` is its
/// proposed capacity.  The check is deliberately failure-atomic: callers must run it before
/// allocating or committing replacement buffers.  A zero budget means uncapped, matching
/// `--kv-pool-tokens 0`.
pub fn check_shared_kv_pool_fit(
    session: usize,
    allocated_rows: usize,
    current_rows: usize,
    new_rows: usize,
    kv_pool_tokens: usize,
) -> std::result::Result<(), CoreError> {
    if kv_pool_tokens == 0 {
        return Ok(());
    }
    let other_rows = allocated_rows.saturating_sub(current_rows);
    let proposed_total = other_rows.saturating_add(new_rows);
    if proposed_total > kv_pool_tokens {
        return Err(CoreError::InvalidArgument {
            reason: format!(
                "KV pool full: session {session} needs {new_rows} rows ({allocated_rows} rows allocated across the pool, budget {kv_pool_tokens}); increase --kv-pool-tokens or finish/evict idle sessions"
            ),
        });
    }
    Ok(())
}

/// Selects idle sessions to release when a shared KV allocation would exceed its budget.
///
/// `projected_rows` is the total after the requested allocation, before any victims are released.
/// `candidates` is `(session, resident_rows)` in eviction-priority order; protected sessions are
/// never returned.  The caller rechecks the budget after releasing the returned sessions, so an
/// insufficient candidate set still produces the original pool-full error rather than a partial
/// allocation.  Keeping this arithmetic pure makes the pressure policy testable without a GPU.
pub fn kv_pool_pressure_victims(
    projected_rows: usize,
    kv_pool_tokens: usize,
    candidates: &[(usize, usize)],
    protected: &[usize],
) -> Vec<usize> {
    if kv_pool_tokens == 0 || projected_rows <= kv_pool_tokens {
        return Vec::new();
    }
    let mut projected = projected_rows;
    let mut victims = Vec::new();
    for &(session, resident_rows) in candidates {
        if resident_rows == 0 || protected.contains(&session) {
            continue;
        }
        victims.push(session);
        projected = projected.saturating_sub(resident_rows);
        if projected <= kv_pool_tokens {
            break;
        }
    }
    victims
}

/// Optional warning when `--kv-pool-tokens` clamps or shrinks per-session context below `max_ctx`.
pub fn kv_pool_cap_warning(
    engine_tag: &str,
    max_ctx: usize,
    kv_pool_tokens: usize,
    n_sessions: usize,
) -> Option<String> {
    if kv_pool_tokens == 0 {
        return None;
    }
    let n = n_sessions.max(1);
    let raw = kv_pool_tokens / n;
    if raw < MIN_SESSION_KV_FLOOR.min(max_ctx) {
        Some(format!(
            "{engine_tag}: WARN: --kv-pool-tokens {kv_pool_tokens} across {n} session(s) gives {raw} rows/session (< {MIN_SESSION_KV_FLOOR} floor); clamping to {}",
            MIN_SESSION_KV_FLOOR.min(max_ctx)
        ))
    } else if raw < max_ctx {
        Some(format!(
            "{engine_tag}: WARN: --kv-pool-tokens {kv_pool_tokens} across {n} session(s) caps each session at {raw} rows (< --max-context {max_ctx}); longer prompts will return KV pool full"
        ))
    } else {
        None
    }
}

/// Standardized `POOL` gauge figures returned by any engine session pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolFigures {
    pub cells: u64,
    pub free: u64,
    pub main: u64,
    pub slots: Vec<u64>,
}

/// Per-session lifecycle record tracked by [`SessionPoolController`].
#[derive(Debug, Clone)]
pub struct SessionPoolSlot {
    pub lazy: bool,
    pub cap_limit: usize,
    pub allocated_rows: usize,
    pub used_rows: usize,
    pub last_active: Instant,
}

/// Unified controller for lazy session allocation, idle eviction timing, and `POOL` reporting.
///
/// Engines keep their own GPU buffer storage (`MqaLayerState`, `KvPools`, or paged VRAM) and
/// delegate lifecycle policy and wire-gauge math to this controller.
#[derive(Debug, Clone)]
pub struct SessionPoolController {
    kv_pool_tokens: usize,
    idle_evict_s: u64,
    slots: Vec<SessionPoolSlot>,
    mem_dirty: bool,
}

impl SessionPoolController {
    /// Creates a controller for `n_sessions` sharing a logical budget of `kv_pool_tokens`
    /// (`0` = sum of per-session `cap_limit`s) with idle eviction after `idle_evict_s` seconds.
    pub fn new(kv_pool_tokens: usize, idle_evict_s: u64, cap_limits: &[usize]) -> Self {
        let now = Instant::now();
        let slots = cap_limits
            .iter()
            .map(|&cap_limit| SessionPoolSlot {
                lazy: false,
                cap_limit,
                allocated_rows: 0,
                used_rows: 0,
                last_active: now,
            })
            .collect();
        Self {
            kv_pool_tokens,
            idle_evict_s,
            slots,
            mem_dirty: true,
        }
    }

    /// Marks slot `idx` active and resident right now (prevents idle eviction and clears `lazy`
    /// after re-admission).
    pub fn touch(&mut self, idx: usize) {
        if let Some(s) = self.slots.get_mut(idx) {
            s.lazy = false;
            s.last_active = Instant::now();
        }
    }

    /// Marks slot `idx` as allocated with `allocated_rows`.
    pub fn mark_allocated(&mut self, idx: usize, allocated_rows: usize) {
        if let Some(s) = self.slots.get_mut(idx) {
            if s.lazy || s.allocated_rows != allocated_rows {
                self.mem_dirty = true;
            }
            s.lazy = false;
            s.allocated_rows = allocated_rows;
            s.last_active = Instant::now();
        }
    }

    /// Updates slot `idx`'s live used row count (`used_rows`).
    pub fn set_used(&mut self, idx: usize, used_rows: usize) {
        if let Some(s) = self.slots.get_mut(idx) {
            s.used_rows = used_rows;
        }
    }

    /// Marks slot `idx` as lazy/freed (0 allocated and 0 used rows).
    pub fn mark_freed(&mut self, idx: usize) {
        if let Some(s) = self.slots.get_mut(idx) {
            if !s.lazy {
                self.mem_dirty = true;
            }
            s.lazy = true;
            s.allocated_rows = 0;
            s.used_rows = 0;
        }
    }

    /// Returns whether slot `idx` is currently due for idle eviction (`!lazy && elapsed >= idle_evict_s`).
    pub fn is_due_for_evict(&self, idx: usize, now: Instant) -> bool {
        if self.idle_evict_s == 0 {
            return false;
        }
        self.slots.get(idx).is_some_and(|s| {
            !s.lazy && now.saturating_duration_since(s.last_active).as_secs() >= self.idle_evict_s
        })
    }

    /// Returns all slot indices in `range` that are currently due for idle eviction.
    pub fn evictable_in(
        &self,
        indices: impl IntoIterator<Item = usize>,
        now: Instant,
    ) -> Vec<usize> {
        indices
            .into_iter()
            .filter(|&idx| self.is_due_for_evict(idx, now))
            .collect()
    }

    /// Returns `true` and clears the dirty flag if pool residency changed since last report.
    pub fn take_mem_dirty(&mut self) -> bool {
        std::mem::take(&mut self.mem_dirty)
    }

    /// Computes standardized `(cells, free, main, slots)` figures for the `POOL` wire line.
    pub fn pool_figures(&self, n_batch_slots: usize, solo_session: usize) -> PoolFigures {
        let cells: u64 = if self.kv_pool_tokens > 0 {
            self.kv_pool_tokens as u64
        } else {
            self.slots.iter().map(|s| s.cap_limit as u64).sum()
        };
        // POOL's per-session ledger describes resident capacity, not merely the number of
        // tokens written so far.  Keeping allocated rows here is what lets clients distinguish
        // a full pool from an oversubscribed one; `free` remains a saturating compatibility
        // figure for older clients.
        let main = self
            .slots
            .get(solo_session)
            .filter(|s| !s.lazy)
            .map(|s| s.allocated_rows as u64)
            .unwrap_or(0);
        let slots: Vec<u64> = if n_batch_slots > 1 {
            (0..n_batch_slots)
                .map(|idx| {
                    self.slots
                        .get(idx)
                        .filter(|s| !s.lazy)
                        .map(|s| s.allocated_rows as u64)
                        .unwrap_or(0)
                })
                .collect()
        } else {
            Vec::new()
        };
        // `free` describes the whole engine pool, not just the subset exposed in `main` and
        // `slots`.  The latter are a fixed-slot view for clients; all resident sessions still
        // consume the shared budget.
        let allocated_total = self.slots.iter().fold(0u64, |sum, s| {
            sum.saturating_add(if s.lazy { 0 } else { s.allocated_rows as u64 })
        });
        PoolFigures {
            cells,
            free: cells.saturating_sub(allocated_total),
            main,
            slots,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn kv_chunk_map_contract_matches_cpp() {
        let mut m = KvChunkMap::new();
        assert!(!m.active());
        m.init(6);
        assert!(m.active());
        assert_eq!(m.n_chunks(), 6);
        assert_eq!(m.trash(), 6);
        assert_eq!(m.free_chunks(), 6);
        assert_eq!(m.version(), 0);

        let a = m.add_lane(4);
        let b = m.add_lane(4);
        assert_eq!(m.table(a), &[6, 6, 6, 6]);

        // Lowest chunk handed out first: 0, 1, 2
        assert_eq!(m.reserve(a, 3), Ok(true));
        assert_eq!(m.held(a), 3);
        assert_eq!(m.table(a), &[0, 1, 2, 6]);
        assert_eq!(m.free_chunks(), 3);
        assert_eq!(m.version(), 1);

        // No-op reserve does not bump version.
        assert_eq!(m.reserve(a, 2), Ok(false));
        assert_eq!(m.version(), 1);

        // Atomic failure: asking for 4 when only 3 are free leaves lane b unchanged.
        assert_eq!(m.reserve(b, 4), Err(()));
        assert_eq!(m.held(b), 0);
        assert_eq!(m.table(b), &[6, 6, 6, 6]);
        assert_eq!(m.version(), 1);

        // Shrink tail: returns chunks 2 then 1, so next reserve pops 1 then 2.
        assert!(m.shrink(a, 1));
        assert_eq!(m.table(a), &[0, 6, 6, 6]);
        assert_eq!(m.reserve(b, 2), Ok(true));
        assert_eq!(m.table(b), &[1, 2, 6, 6]);

        // Swap exchanges tables in place.
        assert!(m.swap(a, b));
        assert_eq!(m.table(a), &[1, 2, 6, 6]);
        assert_eq!(m.table(b), &[0, 6, 6, 6]);

        // Steal & give_back.
        let stolen = m.steal(a);
        assert_eq!(stolen, vec![1, 2]);
        assert_eq!(m.held(a), 0);
        assert_eq!(m.table(a), &[6, 6, 6, 6]);
        m.give_back(&stolen);
        assert_eq!(m.reserve(a, 2), Ok(true));
        assert_eq!(m.table(a), &[1, 2, 6, 6]);
    }

    #[test]
    fn kv_chunk_map_retain_hysteresis_and_flush() {
        let mut m = KvChunkMap::new();
        m.init(4);
        m.set_retain_limit(2);
        let lane = m.add_lane(4);
        assert_eq!(m.reserve(lane, 3), Ok(true));
        assert!(m.release(lane));
        assert_eq!(m.retained_chunks(), 2);
        assert_eq!(m.free_chunks(), 4);

        let flushed = m.flush_retained();
        assert_eq!(flushed.len(), 2);
        assert_eq!(m.retained_chunks(), 0);
        assert_eq!(m.free_chunks(), 4);
    }

    #[test]
    fn session_pool_controller_caps_and_eviction() {
        assert_eq!(per_session_kv_cap(32768, 0, 4), 32768);
        assert_eq!(per_session_kv_cap(32768, 16384, 4), 4096);
        assert_eq!(per_session_kv_cap(32768, 1000, 4), 1024);
        assert!(kv_pool_cap_warning("test", 32768, 1000, 4).is_some());
        assert!(kv_pool_cap_warning("test", 32768, 0, 4).is_none());

        let mut ctl = SessionPoolController::new(16384, 5, &[4096, 4096, 8192]);
        assert!(ctl.take_mem_dirty());
        assert!(!ctl.take_mem_dirty());

        ctl.mark_allocated(0, 2048);
        ctl.set_used(0, 1500);
        ctl.mark_freed(1);
        ctl.mark_allocated(2, 4096);
        ctl.set_used(2, 500);
        assert!(ctl.take_mem_dirty());

        let pf = ctl.pool_figures(2, 2);
        assert_eq!(pf.cells, 16384);
        assert_eq!(pf.main, 4096);
        assert_eq!(pf.slots, vec![2048, 0]);
        assert_eq!(pf.free, 16384 - 6144);

        let future = Instant::now() + Duration::from_secs(6);
        assert_eq!(ctl.evictable_in(0..3, future), vec![0, 2]);
    }

    #[test]
    fn shared_budget_fit_is_exact_and_failure_atomic() {
        assert!(shared_session_kv_caps(32768, 0, 4, false)
            .iter()
            .all(|&cap| cap == 32768));
        assert_eq!(
            shared_session_kv_caps(32768, 16384, 4, false),
            vec![4096; 4]
        );
        // The 1024-row floor must not turn a small shared budget into an oversized eager pool.
        assert_eq!(shared_session_kv_caps(32768, 1000, 4, false), vec![250; 4]);
        assert_eq!(
            shared_session_kv_caps(32768, 4095, 4, false),
            vec![1024, 1024, 1024, 1023]
        );
        assert_eq!(shared_session_kv_caps(32768, 1000, 4, true), vec![1000; 4]);

        // Replacing 100 rows with 128 rows is exact when the other sessions use 28 rows.
        assert!(check_shared_kv_pool_fit(0, 128, 100, 128, 156).is_ok());
        let err = check_shared_kv_pool_fit(2, 136, 120, 136, 128).unwrap_err();
        match err {
            CoreError::InvalidArgument { reason } => {
                assert!(reason.starts_with("KV pool full"), "{reason}");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert!(check_shared_kv_pool_fit(2, 1000, 120, 136, 0).is_ok());
    }

    #[test]
    fn pressure_victims_release_only_needed_unprotected_rows() {
        let candidates = [(0, 100), (1, 80), (2, 60)];
        assert!(kv_pool_pressure_victims(200, 200, &candidates, &[]).is_empty());
        assert!(kv_pool_pressure_victims(300, 0, &candidates, &[]).is_empty());
        // Session 0 is protected; sessions 1 and 2 are needed to get below the budget.
        assert_eq!(
            kv_pool_pressure_victims(300, 200, &candidates, &[0]),
            vec![1, 2]
        );
        // The first candidate is sufficient when it is eligible.
        assert_eq!(
            kv_pool_pressure_victims(250, 200, &candidates, &[1, 2]),
            vec![0]
        );
        // If the candidates cannot cover the request, return all eligible victims; the caller's
        // post-eviction budget check will still refuse the allocation.
        assert_eq!(
            kv_pool_pressure_victims(1000, 200, &candidates, &[0]),
            vec![1, 2]
        );
    }

    #[test]
    fn pool_figures_expose_oversubscription_in_the_session_ledger() {
        let mut ctl = SessionPoolController::new(100, 0, &[80, 60, 60]);
        ctl.mark_allocated(0, 80);
        ctl.mark_allocated(1, 60);
        ctl.mark_allocated(2, 60);
        let pf = ctl.pool_figures(2, 2);
        assert_eq!(pf.cells, 100);
        assert_eq!(pf.free, 0);
        assert_eq!(pf.main, 60);
        assert_eq!(pf.slots, vec![80, 60]);
        assert!(pf.main + pf.slots.iter().sum::<u64>() > pf.cells);

        // The fixed-slot view can omit resident sessions.  `free` must still account for all
        // of them rather than only the `main` + `slots` figures exposed to older clients.
        let hidden = ctl.pool_figures(1, 0);
        assert_eq!(hidden.main, 80);
        assert!(hidden.slots.is_empty());
        assert_eq!(hidden.free, 0);
    }

    #[test]
    fn bench_kv_chunk_map_ops() {
        let mut m = KvChunkMap::new();
        m.init(1024);
        let a = m.add_lane(256);
        let b = m.add_lane(256);
        let iters = 5_000usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            assert_eq!(m.reserve(a, 64), Ok(true));
            assert!(m.swap(a, b));
            let stolen = m.steal(b);
            m.give_back(&stolen);
        }
        let elapsed = t0.elapsed();
        eprintln!(
            "microbench KvChunkMap (reserve64+swap+steal+give_back): {iters} iters in {:.2} ms ({:.0} iters/s)",
            elapsed.as_secs_f64() * 1000.0,
            iters as f64 / elapsed.as_secs_f64().max(1e-9)
        );
    }
}
