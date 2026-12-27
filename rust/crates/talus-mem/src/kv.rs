//! Unified KV-cache configuration, CLI flag parser, growth/shrink policy, eviction/co-residency
//! ledger, and storage-backend trait shared across all Talus engines.
//!
//! Every engine plugs its GPU memory layout behind [`KvStorageBackend`] while [`KvPoolLedger`] /
//! [`KvPoolManager`] owns:
//! - upfront allocation (`--kv-pool-tokens 0`) vs pooled mode (`--kv-pool-tokens > 0`)
//! - one growth rule ([`KvGrowthPolicy`] / [`plan_kv_growth`]) across all engines
//! - hard shared-budget enforcement with atomic LRU pressure eviction
//! - unified TTL idle eviction (`evict_idle`), explicit eviction (`evict_now`), and
//!   byte-targeted co-residency reclamation (`shrink`)
//! - canonical `POOL` gauge reporting in allocated capacity rows

use std::time::{Duration, Instant};

use talus_core_api::{CoreError, KvFormat};

use crate::kv_pool::PoolFigures;

/// Default initial row count and step size when pooling is enabled.
pub const DEFAULT_KV_GROW_STEP: usize = 2048;

/// Default initial rows allocated for a slot on first admission in pooled mode.
pub const DEFAULT_KV_INITIAL_ROWS: usize = 2048;

/// Shared growth rule applied uniformly across all KV backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvGrowthMode {
    /// Engine-selected default ([`KvStorageBackend::default_growth_mode`]):
    /// `Exact` for zero-copy paged VMM pools, `Geometric` for contiguous `DevBuf` pools.
    #[default]
    Auto,
    /// Round `needed_rows.max(initial_rows)` up to a multiple of `step_rows.max(backend_align)`.
    Step,
    /// Grow to `needed_rows` rounded up to `backend_align.max(1)` (minimal VRAM).
    Exact,
    /// Start at `initial_rows` and double until `>= needed_rows`, rounded up to `backend_align`.
    Geometric,
}

impl KvGrowthMode {
    /// Parses `--kv-grow-policy <auto|step|exact|geometric>`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "step" => Ok(Self::Step),
            "exact" => Ok(Self::Exact),
            "geometric" | "double" => Ok(Self::Geometric),
            other => Err(format!(
                "invalid --kv-grow-policy '{other}' (expected auto|step|exact|geometric)"
            )),
        }
    }

    /// Canonical string name for logging and flag serialization.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Step => "step",
            Self::Exact => "exact",
            Self::Geometric => "geometric",
        }
    }

    /// Resolves `Auto` using the backend's preferred mode; explicit modes always win.
    #[inline]
    pub const fn resolve(self, backend_default: Self) -> Self {
        match self {
            Self::Auto => match backend_default {
                Self::Auto => Self::Step,
                other => other,
            },
            explicit => explicit,
        }
    }
}

/// Tunable growth/shrink parameters shared by every engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvGrowthPolicy {
    pub mode: KvGrowthMode,
    /// Minimum initial capacity on first allocation in pooled mode.
    pub initial_rows: usize,
    /// Growth step granularity for [`KvGrowthMode::Step`].
    pub step_rows: usize,
    /// Optional warm-reuse retention cap (rows kept before unmapping/freeing on shrink).
    pub retain_rows: usize,
}

impl Default for KvGrowthPolicy {
    fn default() -> Self {
        Self {
            mode: KvGrowthMode::Auto,
            initial_rows: DEFAULT_KV_INITIAL_ROWS,
            step_rows: DEFAULT_KV_GROW_STEP,
            retain_rows: 0,
        }
    }
}

/// Computes `val` rounded up to a positive multiple of `align`.
#[inline]
pub const fn align_up_rows(val: usize, align: usize) -> usize {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

/// Computes the exact replacement capacity for a slot under the single shared growth policy.
///
/// - Never shrinks an already-sufficient slot (`current_cap >= needed_rows`).
/// - Always clamps to `max_cap`.
/// - Returns `current_cap` unchanged if already at `max_cap` (caller enforces fit).
pub fn plan_kv_growth(
    policy: KvGrowthPolicy,
    current_cap: usize,
    needed_rows: usize,
    max_cap: usize,
    backend_align: usize,
) -> usize {
    if needed_rows <= current_cap {
        return current_cap;
    }
    let align = backend_align.max(1);
    let init = policy.initial_rows.max(1);
    let target = match policy.mode.resolve(KvGrowthMode::Step) {
        KvGrowthMode::Auto => unreachable!("resolve eliminates Auto"),
        KvGrowthMode::Exact => align_up_rows(needed_rows, align),
        KvGrowthMode::Step => {
            let step = align_up_rows(policy.step_rows.max(1), align);
            align_up_rows(needed_rows.max(init), step)
        }
        KvGrowthMode::Geometric => {
            let mut cap = if current_cap == 0 { init } else { current_cap };
            while cap < needed_rows {
                let next = cap.saturating_mul(2);
                if next == cap {
                    break;
                }
                cap = next;
            }
            align_up_rows(cap, align)
        }
    };
    target.min(max_cap)
}

/// Unified KV configuration parsed once from CLI flags (matching `talus-server`'s `UnifiedKv`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KvConfig {
    /// Storage format when explicitly requested (`None` = engine default, e.g. `fp16` or `fp32`).
    pub format: Option<KvFormat>,
    /// True if `--kv` was explicitly passed on the CLI.
    pub format_explicit: bool,
    /// Shared engine-wide KV token budget (`0` = no pooling: allocate `max_ctx` up front per slot).
    pub pool_tokens: usize,
    /// Elastic on-demand growth within `pool_tokens` (`None` = auto: `true` iff `pool_tokens > 0`).
    pub grow: Option<bool>,
    /// Shared growth/shrink policy knobs.
    pub growth: KvGrowthPolicy,
    /// Idle session eviction TTL in seconds (`0` = disabled).
    pub idle_evict_s: u64,
    /// Optional host-RAM resident KV streaming budget (`qwen4exp --kv-resident`).
    pub resident_tokens: i64,
}

impl KvConfig {
    /// Whether this configuration uses a shared dynamic KV pool (`pool_tokens > 0`).
    #[inline]
    pub const fn is_pooled(&self) -> bool {
        self.pool_tokens > 0
    }

    /// Effective elastic-growth flag.
    ///
    /// When `--kv-pool-tokens` is `0`, pooling is off and KV is allocated up front (`false`).
    /// When `--kv-pool-tokens > 0`, elastic growth defaults to `true` unless `--no-kv-grow` was
    /// passed explicitly.
    #[inline]
    pub const fn elastic_grow(&self) -> bool {
        if self.pool_tokens == 0 {
            return false;
        }
        match self.grow {
            Some(v) => v,
            None => true,
        }
    }

    /// Effective format, falling back to `default_fmt`.
    #[inline]
    pub const fn format_or(&self, default_fmt: KvFormat) -> KvFormat {
        match self.format {
            Some(f) => f,
            None => default_fmt,
        }
    }

    /// Validates `self.format` against an engine's supported formats.
    ///
    /// `allow_fp32_none` permits `--kv fp32` / `f32` (stored as `format == None`, `format_explicit == true`).
    pub fn validate_format(
        &self,
        engine_tag: &str,
        supported: &[KvFormat],
        allow_fp32_none: bool,
    ) -> Result<(), String> {
        match self.format {
            None => {
                if self.format_explicit && !allow_fp32_none {
                    let list = supported_list(supported);
                    return Err(format!(
                        "{engine_tag}: unsupported --kv format 'fp32' (expected {list})"
                    ));
                }
                Ok(())
            }
            Some(f) => {
                if supported.contains(&f) {
                    Ok(())
                } else {
                    let list = supported_list(supported);
                    Err(format!(
                        "{engine_tag}: unsupported --kv format '{}' (expected {list})",
                        f.as_str()
                    ))
                }
            }
        }
    }

    /// Serializes canonical CLI flags matching the shared parser.
    pub fn to_cli_args(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.format_explicit {
            out.push("--kv".to_string());
            out.push(self.format.map_or("fp32", KvFormat::as_str).to_string());
        }
        if self.pool_tokens > 0 {
            out.push("--kv-pool-tokens".to_string());
            out.push(self.pool_tokens.to_string());
        }
        if let Some(grow) = self.grow {
            out.push(if grow { "--kv-grow" } else { "--no-kv-grow" }.to_string());
        }
        if self.growth.mode != KvGrowthMode::Auto {
            out.push("--kv-grow-policy".to_string());
            out.push(self.growth.mode.as_str().to_string());
        }
        if self.growth.step_rows != DEFAULT_KV_GROW_STEP {
            out.push("--kv-grow-step".to_string());
            out.push(self.growth.step_rows.to_string());
        }
        if self.growth.initial_rows != DEFAULT_KV_INITIAL_ROWS {
            out.push("--kv-grow-initial".to_string());
            out.push(self.growth.initial_rows.to_string());
        }
        if self.growth.retain_rows > 0 {
            out.push("--kv-retain-rows".to_string());
            out.push(self.growth.retain_rows.to_string());
        }
        if self.idle_evict_s > 0 {
            out.push("--kv-idle-evict".to_string());
            out.push(self.idle_evict_s.to_string());
        }
        if self.resident_tokens > 0 {
            out.push("--kv-resident".to_string());
            out.push(self.resident_tokens.to_string());
        }
        out
    }
}

fn supported_list(supported: &[KvFormat]) -> String {
    supported
        .iter()
        .map(|f| f.as_str())
        .collect::<Vec<_>>()
        .join("|")
}

/// Attempts to parse one KV CLI flag starting at `args[*idx]`.
///
/// Returns `Ok(true)` if the flag was recognized and consumed (advancing `*idx` past any value),
/// `Ok(false)` if `args[*idx]` is not a KV flag (leaving `*idx` untouched), or `Err(msg)` on an
/// invalid/missing value.
pub fn parse_kv_arg(
    engine_tag: &str,
    args: &[String],
    idx: &mut usize,
    cfg: &mut KvConfig,
) -> Result<bool, String> {
    let flag = args[*idx].as_str();
    let take_val = |i: &mut usize| -> Result<String, String> {
        let next = *i + 1;
        if next >= args.len() {
            return Err(format!("{engine_tag}: missing value for {flag}"));
        }
        *i = next;
        Ok(args[next].clone())
    };
    let parse_usize = |v: &str| -> Result<usize, String> {
        v.trim()
            .parse::<usize>()
            .map_err(|_| format!("{engine_tag}: invalid {flag} value '{v}'"))
    };

    match flag {
        "--kv" => {
            let v = take_val(idx)?;
            cfg.format_explicit = true;
            if matches!(v.trim().to_ascii_lowercase().as_str(), "fp32" | "f32") {
                cfg.format = None;
            } else {
                cfg.format = Some(KvFormat::parse(&v).map_err(|e| format!("{engine_tag}: {e}"))?);
            }
            Ok(true)
        }
        "--kv-pool-tokens" => {
            let v = take_val(idx)?;
            cfg.pool_tokens = parse_usize(&v)?;
            Ok(true)
        }
        "--kv-grow" => {
            cfg.grow = Some(true);
            Ok(true)
        }
        "--no-kv-grow" => {
            cfg.grow = Some(false);
            Ok(true)
        }
        "--kv-grow-policy" => {
            let v = take_val(idx)?;
            cfg.growth.mode = KvGrowthMode::parse(&v).map_err(|e| format!("{engine_tag}: {e}"))?;
            Ok(true)
        }
        "--kv-grow-step" => {
            let v = take_val(idx)?;
            let step = parse_usize(&v)?;
            if step == 0 {
                return Err(format!("{engine_tag}: --kv-grow-step must be > 0"));
            }
            cfg.growth.step_rows = step;
            Ok(true)
        }
        "--kv-grow-initial" => {
            let v = take_val(idx)?;
            let init = parse_usize(&v)?;
            if init == 0 {
                return Err(format!("{engine_tag}: --kv-grow-initial must be > 0"));
            }
            cfg.growth.initial_rows = init;
            Ok(true)
        }
        "--kv-retain-rows" => {
            let v = take_val(idx)?;
            cfg.growth.retain_rows = parse_usize(&v)?;
            Ok(true)
        }
        "--kv-idle-evict" => {
            let v = take_val(idx)?;
            cfg.idle_evict_s = v
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("{engine_tag}: invalid {flag} value '{v}'"))?;
            Ok(true)
        }
        "--kv-resident" => {
            let v = take_val(idx)?;
            cfg.resident_tokens = v
                .trim()
                .parse::<i64>()
                .map_err(|_| format!("{engine_tag}: invalid {flag} value '{v}'"))?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Parses all KV flags from a slice of arguments, returning `(KvConfig, remaining_args)`.
pub fn extract_kv_args(
    engine_tag: &str,
    args: &[String],
) -> Result<(KvConfig, Vec<String>), String> {
    let mut cfg = KvConfig::default();
    let mut rest = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        if parse_kv_arg(engine_tag, args, &mut i, &mut cfg)? {
            i += 1;
            continue;
        }
        rest.push(args[i].clone());
        i += 1;
    }
    Ok((cfg, rest))
}

/// Minimal engine-specific storage backend plugged into [`KvPoolLedger`] / [`KvPoolManager`].
pub trait KvStorageBackend {
    /// Hardware/layout alignment granularity in logical token rows (e.g., 256 for contiguous
    /// buffers, or `chunk_cells` for VMM paged pools).
    fn align_rows(&self) -> usize;

    /// Preferred growth mode when `--kv-grow-policy auto` (the default) is active.
    /// Any explicit `--kv-grow-policy <step|exact|geometric>` overrides this.
    fn default_growth_mode(&self) -> KvGrowthMode {
        KvGrowthMode::Geometric
    }

    /// Total number of managed slots/lanes.
    fn slot_count(&self) -> usize;

    /// Current allocated capacity in rows for `slot`.
    fn slot_cap_rows(&self, slot: usize) -> usize;

    /// Allocates or resizes `slot` to hold exactly `new_cap` rows, preserving `0..copy_rows`.
    ///
    /// **Must be failure-atomic**: on error, `slot` remains unchanged with its previous capacity.
    fn resize_slot(
        &mut self,
        slot: usize,
        new_cap: usize,
        copy_rows: usize,
    ) -> Result<(), CoreError>;

    /// Shrinks `slot` down to `keep_rows` (`0` = fully release/unmap). Returns exact freed bytes.
    fn shrink_slot(&mut self, slot: usize, keep_rows: usize) -> Result<u64, CoreError>;

    /// Flushes any warm-retained free memory (e.g. VMM retained chunks). Returns freed bytes.
    fn flush_retained(&mut self) -> u64 {
        0
    }

    /// Optional O(1) swap of two idle slots' backing storage for sibling prefix hits.
    fn swap_slots(&mut self, _a: usize, _b: usize) -> bool {
        false
    }

    /// Total currently resident KV bytes across all slots (for `MEM`/`SHRINK` accounting).
    fn resident_bytes(&self) -> u64 {
        0
    }
}

/// Per-slot metadata tracked by [`KvPoolLedger`].
#[derive(Debug, Clone)]
pub struct KvSlotMeta {
    pub cap_limit: usize,
    pub allocated_rows: usize,
    pub used_rows: usize,
    pub last_active: Instant,
    pub pinned: bool,
}

/// Canonical wire prefix for KV-pool exhaustion errors mapped by `talus-server` to HTTP 503
/// (`code: "kv_pool_full"`).
pub const KV_POOL_FULL_PREFIX: &str = "KV pool full";

/// Builds a [`CoreError::InvalidArgument`] carrying the canonical [`KV_POOL_FULL_PREFIX`].
pub fn kv_pool_full_err(detail: impl std::fmt::Display) -> CoreError {
    CoreError::InvalidArgument {
        reason: format!("{KV_POOL_FULL_PREFIX}: {detail}"),
    }
}

/// True when `reason` begins with [`KV_POOL_FULL_PREFIX`].
pub fn is_kv_pool_full_reason(reason: &str) -> bool {
    reason.starts_with(KV_POOL_FULL_PREFIX)
}

/// Formats a [`CoreError`] for engine-to-server wire output, stripping
/// `CoreError::InvalidArgument`'s `"invalid argument: "` Display prefix for pool-full errors so
/// `talus-server` matches `POOL_FULL_PREFIX` and returns HTTP 503 / `kv_pool_full`.
pub fn kv_pool_error_text(err: &CoreError) -> String {
    match err {
        CoreError::InvalidArgument { reason } if is_kv_pool_full_reason(reason) => reason.clone(),
        _ => err.to_string(),
    }
}

/// Outcome of [`KvPoolLedger::ensure_capacity`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrowOutcome {
    /// True if the backend was resized/allocated (callers should invalidate captured graphs).
    pub resized: bool,
    /// Slot indices evicted under pool pressure to make room.
    pub evicted: Vec<usize>,
    /// Final allocated capacity of the target slot.
    pub new_cap: usize,
}

/// Pure, single-owner lifecycle/budget/eviction/telemetry controller over any [`KvStorageBackend`].
///
/// Separate from `backend` so engines whose GPU buffers live inside a larger struct can pass
/// `&mut backend` without fighting the borrow checker. For standalone ownership, use
/// [`KvPoolManager`].
#[derive(Debug, Clone)]
pub struct KvPoolLedger {
    config: KvConfig,
    max_ctx: usize,
    slots: Vec<KvSlotMeta>,
    mem_dirty: bool,
}

impl KvPoolLedger {
    /// Creates a new ledger for `n_slots` sessions.
    ///
    /// - When `config.pool_tokens == 0` (upfront mode), each slot's ceiling is `max_ctx` and
    ///   [`Self::init_alloc`] allocates all slots eagerly up front.
    /// - When `config.pool_tokens > 0` and `config.elastic_grow()` is true, each slot may grow
    ///   up to `min(max_ctx, pool_tokens)` while the **sum** of resident capacities stays
    ///   `<= pool_tokens`.
    /// - When `config.pool_tokens > 0` and `!config.elastic_grow()` (fixed partition), the budget
    ///   is divided evenly across slots (with remainder to earliest slots) and allocated up front.
    pub fn new(config: KvConfig, max_ctx: usize, n_slots: usize) -> Self {
        let n = n_slots.max(1);
        let now = Instant::now();
        let cap_limits = if config.pool_tokens == 0 {
            vec![max_ctx; n]
        } else if config.elastic_grow() {
            vec![max_ctx.min(config.pool_tokens); n]
        } else {
            let share = config.pool_tokens / n;
            let rem = config.pool_tokens % n;
            (0..n)
                .map(|i| (share + usize::from(i < rem)).min(max_ctx))
                .collect()
        };
        let slots = cap_limits
            .into_iter()
            .map(|cap_limit| KvSlotMeta {
                cap_limit,
                allocated_rows: 0,
                used_rows: 0,
                last_active: now,
                pinned: false,
            })
            .collect();
        Self {
            config,
            max_ctx,
            slots,
            mem_dirty: true,
        }
    }

    #[inline]
    pub fn config(&self) -> &KvConfig {
        &self.config
    }

    #[inline]
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn is_pooled(&self) -> bool {
        self.config.is_pooled()
    }

    #[inline]
    pub fn elastic_grow(&self) -> bool {
        self.config.elastic_grow()
    }

    /// Logical token budget reported on `POOL` lines.
    #[inline]
    pub fn pool_tokens(&self) -> usize {
        if self.config.pool_tokens > 0 {
            self.config.pool_tokens
        } else {
            self.slots
                .iter()
                .fold(0usize, |acc, s| acc.saturating_add(s.cap_limit))
        }
    }

    #[inline]
    pub fn slot_cap_limit(&self, slot: usize) -> usize {
        self.slots.get(slot).map_or(0, |s| s.cap_limit)
    }

    #[inline]
    pub fn slot_allocated_rows(&self, slot: usize) -> usize {
        self.slots.get(slot).map_or(0, |s| s.allocated_rows)
    }

    #[inline]
    pub fn slot_used_rows(&self, slot: usize) -> usize {
        self.slots.get(slot).map_or(0, |s| s.used_rows)
    }

    #[inline]
    pub fn total_allocated_rows(&self) -> usize {
        self.slots
            .iter()
            .fold(0usize, |acc, s| acc.saturating_add(s.allocated_rows))
    }

    /// Performs boot-time allocation for upfront mode (`!elastic_grow()`).
    ///
    /// In elastic pooled mode, leaves slots unallocated (0 rows) until first use.
    pub fn init_alloc<B: KvStorageBackend>(&mut self, backend: &mut B) -> Result<(), CoreError> {
        if self.config.elastic_grow() {
            for s in 0..self.slots.len() {
                self.slots[s].allocated_rows = backend.slot_cap_rows(s);
            }
            return Ok(());
        }
        for s in 0..self.slots.len() {
            let target = self.slots[s].cap_limit;
            if target > 0 && backend.slot_cap_rows(s) < target {
                backend.resize_slot(s, target, 0)?;
                self.slots[s].allocated_rows = backend.slot_cap_rows(s);
                self.slots[s].last_active = Instant::now();
                self.mem_dirty = true;
            }
        }
        Ok(())
    }

    /// Syncs ledger capacities from `backend` (e.g. after restoring a snapshot or external reset).
    pub fn sync_from_backend<B: KvStorageBackend>(&mut self, backend: &B) {
        for s in 0..self.slots.len().min(backend.slot_count()) {
            let cap = backend.slot_cap_rows(s);
            if self.slots[s].allocated_rows != cap {
                self.slots[s].allocated_rows = cap;
                self.mem_dirty = true;
            }
        }
    }

    /// Updates `last_active` for `slot` to `Instant::now()`.
    pub fn touch(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.last_active = Instant::now();
        }
    }

    /// Updates `used_rows` for `slot`.
    pub fn set_used(&mut self, slot: usize, used_rows: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.used_rows = used_rows;
        }
    }

    /// Pins or unpins `slot` to protect it from idle/pressure/shrink eviction.
    pub fn set_pinned(&mut self, slot: usize, pinned: bool) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.pinned = pinned;
        }
    }

    /// Ensures `slot` has capacity for at least `needed_rows` under the single shared growth and
    /// eviction policy.
    ///
    /// When `pool_tokens > 0` and the growth would exceed the shared budget, idle, unpinned,
    /// non-busy slots are evicted in **LRU (`last_active`) order** (tie-broken by slot index).
    /// `on_before_evict(backend, slot)` lets an engine snapshot a victim (e.g. into `conv_cache`)
    /// before its GPU buffers are released.
    pub fn ensure_capacity<B: KvStorageBackend>(
        &mut self,
        backend: &mut B,
        slot: usize,
        needed_rows: usize,
        copy_rows: usize,
        busy: &[bool],
        mut on_before_evict: impl FnMut(&mut B, usize),
    ) -> Result<GrowOutcome, CoreError> {
        let cap_limit = self.slots[slot].cap_limit;
        let current_cap = backend.slot_cap_rows(slot);
        self.slots[slot].allocated_rows = current_cap;

        if needed_rows > cap_limit {
            return Err(kv_pool_full_err(format_args!(
                "session {slot} needs {needed_rows} rows (cap {cap_limit}); increase --kv-pool-tokens or --max-context"
            )));
        }
        if needed_rows <= current_cap {
            self.slots[slot].last_active = Instant::now();
            return Ok(GrowOutcome {
                resized: false,
                evicted: Vec::new(),
                new_cap: current_cap,
            });
        }

        let effective_policy = KvGrowthPolicy {
            mode: self
                .config
                .growth
                .mode
                .resolve(backend.default_growth_mode()),
            ..self.config.growth
        };
        let new_cap = plan_kv_growth(
            effective_policy,
            current_cap,
            needed_rows,
            cap_limit,
            backend.align_rows(),
        );

        let mut evicted = Vec::new();
        if self.config.pool_tokens > 0 {
            let budget = self.config.pool_tokens;
            let other_alloc = self
                .slots
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != slot)
                .fold(0usize, |acc, (i, _)| {
                    acc.saturating_add(backend.slot_cap_rows(i))
                });
            let mut projected = other_alloc.saturating_add(new_cap);
            if projected > budget {
                let mut cands: Vec<(Instant, usize, usize)> = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|&(i, m)| {
                        i != slot
                            && !m.pinned
                            && !busy.get(i).copied().unwrap_or(false)
                            && backend.slot_cap_rows(i) > 0
                    })
                    .map(|(i, m)| (m.last_active, i, backend.slot_cap_rows(i)))
                    .collect();
                cands.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                for (_, victim, v_rows) in cands {
                    if projected <= budget {
                        break;
                    }
                    on_before_evict(backend, victim);
                    let _ = backend.shrink_slot(victim, 0)?;
                    self.slots[victim].allocated_rows = 0;
                    self.slots[victim].used_rows = 0;
                    self.mem_dirty = true;
                    evicted.push(victim);
                    projected = projected.saturating_sub(v_rows);
                }
                if projected > budget {
                    let _ = backend.flush_retained();
                    return Err(kv_pool_full_err(format_args!(
                        "session {slot} needs {new_cap} rows ({other_alloc} rows held by other sessions, budget {budget}); increase --kv-pool-tokens or finish/evict idle sessions"
                    )));
                }
            }
        }

        // Flush retained free chunks if backend uses VMM hysteresis so physical pages are ready.
        let _ = backend.flush_retained();
        backend.resize_slot(slot, new_cap, copy_rows.min(current_cap))?;
        let actual = backend.slot_cap_rows(slot);
        self.slots[slot].allocated_rows = actual;
        self.slots[slot].last_active = Instant::now();
        self.mem_dirty = true;
        Ok(GrowOutcome {
            resized: true,
            evicted,
            new_cap: actual,
        })
    }

    /// Returns true if `slot` is unpinned, allocated, and has been idle for `>= idle_evict_s`.
    pub fn is_due_for_evict(&self, slot: usize, now: Instant) -> bool {
        if self.config.idle_evict_s == 0 || !self.config.elastic_grow() {
            return false;
        }
        let ttl = Duration::from_secs(self.config.idle_evict_s);
        self.slots.get(slot).is_some_and(|s| {
            !s.pinned && s.allocated_rows > 0 && now.saturating_duration_since(s.last_active) >= ttl
        })
    }

    /// Unified TTL idle eviction sweep (`--kv-idle-evict`).
    ///
    /// Never touches `busy` or `pinned` slots. Returns evicted slot indices.
    pub fn evict_idle<B: KvStorageBackend>(
        &mut self,
        backend: &mut B,
        now: Instant,
        busy: &[bool],
        mut on_before_evict: impl FnMut(&mut B, usize),
    ) -> Vec<usize> {
        if self.config.idle_evict_s == 0 || !self.config.elastic_grow() {
            return Vec::new();
        }
        let ttl = Duration::from_secs(self.config.idle_evict_s);
        let mut evicted = Vec::new();
        for s in 0..self.slots.len() {
            if self.slots[s].pinned || busy.get(s).copied().unwrap_or(false) {
                continue;
            }
            if backend.slot_cap_rows(s) == 0 {
                continue;
            }
            if now.saturating_duration_since(self.slots[s].last_active) >= ttl {
                on_before_evict(backend, s);
                if backend.shrink_slot(s, 0).is_ok() {
                    self.slots[s].allocated_rows = 0;
                    self.slots[s].used_rows = 0;
                    self.mem_dirty = true;
                    evicted.push(s);
                }
            }
        }
        if !evicted.is_empty() {
            let _ = backend.flush_retained();
        }
        evicted
    }

    /// Explicit eviction (`EVICT` / `BEVICT`): evicts all idle, unpinned, non-busy slots even when
    /// sibling slots are busy. Returns `(any_busy, evicted_slots)`.
    pub fn evict_now<B: KvStorageBackend>(
        &mut self,
        backend: &mut B,
        busy: &[bool],
        mut on_before_evict: impl FnMut(&mut B, usize),
    ) -> (bool, Vec<usize>) {
        let any_busy = busy.iter().any(|&b| b);
        let mut evicted = Vec::new();
        for s in 0..self.slots.len() {
            if self.slots[s].pinned || busy.get(s).copied().unwrap_or(false) {
                continue;
            }
            let had = backend.slot_cap_rows(s) > 0 || self.slots[s].used_rows > 0;
            if !had {
                continue;
            }
            on_before_evict(backend, s);
            if backend.shrink_slot(s, 0).is_ok() {
                self.slots[s].allocated_rows = 0;
                self.slots[s].used_rows = 0;
                self.mem_dirty = true;
                evicted.push(s);
            }
        }
        if !evicted.is_empty() {
            let _ = backend.flush_retained();
        }
        (any_busy, evicted)
    }

    /// Byte-targeted co-residency reclamation (`SHRINK` / `ShedClass::KvPoolIdle`).
    ///
    /// 1. Flushes warm-retained free memory first without touching any slot.
    /// 2. If `target_bytes == 0` or `freed < target_bytes`, releases idle, unpinned, non-busy
    ///    slots in **LRU (`last_active`) order** (tie-broken by slot index) until
    ///    `freed >= target_bytes`.
    ///
    /// Returns `(evicted_slots, exact_freed_bytes)`.
    pub fn shrink<B: KvStorageBackend>(
        &mut self,
        backend: &mut B,
        target_bytes: u64,
        busy: &[bool],
        mut on_before_evict: impl FnMut(&mut B, usize),
    ) -> (Vec<usize>, u64) {
        let mut freed = backend.flush_retained();
        let mut evicted = Vec::new();
        if target_bytes > 0 && freed >= target_bytes {
            self.mem_dirty = true;
            return (evicted, freed);
        }
        let mut cands: Vec<(Instant, usize)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|&(i, m)| {
                !m.pinned && !busy.get(i).copied().unwrap_or(false) && backend.slot_cap_rows(i) > 0
            })
            .map(|(i, m)| (m.last_active, i))
            .collect();
        cands.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, s) in cands {
            if target_bytes > 0 && freed >= target_bytes {
                break;
            }
            on_before_evict(backend, s);
            if let Ok(delta) = backend.shrink_slot(s, 0) {
                let extra = backend.flush_retained();
                freed = freed.saturating_add(delta).saturating_add(extra);
                self.slots[s].allocated_rows = 0;
                self.slots[s].used_rows = 0;
                self.mem_dirty = true;
                evicted.push(s);
            }
        }
        (evicted, freed)
    }

    /// Exchanges two idle slots' backing storage and ledger state (O(1) prefix-hit swap).
    pub fn swap<B: KvStorageBackend>(&mut self, backend: &mut B, a: usize, b: usize) -> bool {
        if a == b || a >= self.slots.len() || b >= self.slots.len() {
            return false;
        }
        if !backend.swap_slots(a, b) {
            return false;
        }
        self.slots.swap(a, b);
        self.mem_dirty = true;
        true
    }

    /// Marks `slot` as cleared/reset without deallocating (e.g. `CLEAR`).
    pub fn mark_reset(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.used_rows = 0;
            s.last_active = Instant::now();
        }
    }

    fn build_pool_figures(
        &self,
        caps: impl Iterator<Item = u64>,
        main_slot: Option<usize>,
    ) -> PoolFigures {
        let cells = self.pool_tokens() as u64;
        let mut main = 0u64;
        let mut slots = Vec::with_capacity(self.slots.len());
        let mut used_total = 0u64;
        for (i, cap) in caps.enumerate() {
            used_total = used_total.saturating_add(cap);
            if main_slot == Some(i) {
                main = cap;
            } else {
                slots.push(cap);
            }
        }
        let free = cells.saturating_sub(used_total);
        PoolFigures {
            cells,
            free,
            main,
            slots,
        }
    }

    /// Returns canonical `POOL` gauge figures in **allocated capacity rows** read live from `backend`.
    ///
    /// Pass `main_slot: Some(idx)` when the engine keeps a dedicated main/solo session separate
    /// from its batch slots; that session is reported in `main` and excluded from `slots` so
    /// `main + sum(slots)` never double-counts. Pass `None` when every session is a batch slot
    /// (`main = 0`).
    pub fn pool_figures_with_main<B: KvStorageBackend>(
        &self,
        backend: &B,
        main_slot: Option<usize>,
    ) -> PoolFigures {
        self.build_pool_figures(
            (0..self.slots.len()).map(|i| backend.slot_cap_rows(i) as u64),
            main_slot,
        )
    }

    /// Returns canonical `POOL` gauge figures in **allocated capacity rows** read live from `backend`,
    /// with all sessions placed in `slots` (`main = 0`).
    pub fn pool_figures<B: KvStorageBackend>(&self, backend: &B) -> PoolFigures {
        self.pool_figures_with_main(backend, None)
    }

    /// Returns canonical `POOL` gauge figures from the ledger's tracked `allocated_rows`.
    ///
    /// Use this in `&self` telemetry paths where constructing a mutable backend wrapper is not
    /// possible. `main_slot` has the same disjointness semantics as [`Self::pool_figures_with_main`].
    pub fn pool_figures_from_ledger(&self, main_slot: Option<usize>) -> PoolFigures {
        self.build_pool_figures(
            self.slots.iter().map(|s| s.allocated_rows as u64),
            main_slot,
        )
    }

    /// Returns `true` once after any allocation/eviction/shrink/swap mutated pool state.
    pub fn take_dirty(&mut self) -> bool {
        std::mem::replace(&mut self.mem_dirty, false)
    }
}

/// Standalone owner combining [`KvPoolLedger`] with a [`KvStorageBackend`].
pub struct KvPoolManager<B: KvStorageBackend> {
    pub ledger: KvPoolLedger,
    pub backend: B,
}

impl<B: KvStorageBackend> KvPoolManager<B> {
    pub fn new(config: KvConfig, max_ctx: usize, backend: B) -> Result<Self, CoreError> {
        let ledger = KvPoolLedger::new(config, max_ctx, backend.slot_count());
        let mut mgr = Self { ledger, backend };
        mgr.ledger.init_alloc(&mut mgr.backend)?;
        Ok(mgr)
    }

    pub fn ensure_capacity(
        &mut self,
        slot: usize,
        needed_rows: usize,
        copy_rows: usize,
        busy: &[bool],
    ) -> Result<GrowOutcome, CoreError> {
        self.ledger.ensure_capacity(
            &mut self.backend,
            slot,
            needed_rows,
            copy_rows,
            busy,
            |_, _| {},
        )
    }

    pub fn evict_idle(&mut self, now: Instant, busy: &[bool]) -> Vec<usize> {
        self.ledger
            .evict_idle(&mut self.backend, now, busy, |_, _| {})
    }

    pub fn evict_now(&mut self, busy: &[bool]) -> (bool, Vec<usize>) {
        self.ledger.evict_now(&mut self.backend, busy, |_, _| {})
    }

    pub fn shrink(&mut self, target_bytes: u64, busy: &[bool]) -> (Vec<usize>, u64) {
        self.ledger
            .shrink(&mut self.backend, target_bytes, busy, |_, _| {})
    }

    pub fn pool_figures(&self) -> PoolFigures {
        self.ledger.pool_figures(&self.backend)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend {
        caps: Vec<usize>,
        align: usize,
        bytes_per_row: u64,
        retained_bytes: u64,
        fail_next_resize: bool,
    }

    impl MockBackend {
        fn new(n: usize, align: usize, bytes_per_row: u64) -> Self {
            Self {
                caps: vec![0; n],
                align,
                bytes_per_row,
                retained_bytes: 0,
                fail_next_resize: false,
            }
        }
    }

    impl KvStorageBackend for MockBackend {
        fn align_rows(&self) -> usize {
            self.align
        }
        fn slot_count(&self) -> usize {
            self.caps.len()
        }
        fn slot_cap_rows(&self, slot: usize) -> usize {
            self.caps[slot]
        }
        fn resize_slot(
            &mut self,
            slot: usize,
            new_cap: usize,
            _copy_rows: usize,
        ) -> Result<(), CoreError> {
            if self.fail_next_resize {
                self.fail_next_resize = false;
                return Err(CoreError::InvalidArgument {
                    reason: "mock oom".into(),
                });
            }
            self.caps[slot] = new_cap;
            Ok(())
        }
        fn shrink_slot(&mut self, slot: usize, keep_rows: usize) -> Result<u64, CoreError> {
            let old = self.caps[slot];
            if old <= keep_rows {
                return Ok(0);
            }
            self.caps[slot] = keep_rows;
            Ok((old - keep_rows) as u64 * self.bytes_per_row)
        }
        fn flush_retained(&mut self) -> u64 {
            std::mem::take(&mut self.retained_bytes)
        }
        fn swap_slots(&mut self, a: usize, b: usize) -> bool {
            self.caps.swap(a, b);
            true
        }
        fn resident_bytes(&self) -> u64 {
            self.caps
                .iter()
                .map(|&c| c as u64 * self.bytes_per_row)
                .sum::<u64>()
                + self.retained_bytes
        }
    }

    #[test]
    fn shared_growth_policy_step_exact_geometric() {
        let step_p = KvGrowthPolicy {
            mode: KvGrowthMode::Step,
            initial_rows: 2048,
            step_rows: 2048,
            retain_rows: 0,
        };
        assert_eq!(plan_kv_growth(step_p, 0, 500, 16384, 256), 2048);
        assert_eq!(plan_kv_growth(step_p, 2048, 2500, 16384, 256), 4096);
        assert_eq!(plan_kv_growth(step_p, 4096, 15000, 16384, 256), 16384);
        // Backend align larger than step_rows (e.g. paged VMM chunk).
        assert_eq!(plan_kv_growth(step_p, 0, 100, 65536, 4096), 4096);

        let exact_p = KvGrowthPolicy {
            mode: KvGrowthMode::Exact,
            ..step_p
        };
        assert_eq!(plan_kv_growth(exact_p, 0, 500, 16384, 256), 512);
        assert_eq!(plan_kv_growth(exact_p, 512, 600, 16384, 256), 768);

        let geo_p = KvGrowthPolicy {
            mode: KvGrowthMode::Geometric,
            initial_rows: 2048,
            step_rows: 2048,
            retain_rows: 0,
        };
        assert_eq!(plan_kv_growth(geo_p, 0, 500, 16384, 256), 2048);
        assert_eq!(plan_kv_growth(geo_p, 2048, 2500, 16384, 256), 4096);
        assert_eq!(plan_kv_growth(geo_p, 4096, 4500, 16384, 256), 8192);
    }

    #[test]
    fn upfront_mode_allocates_all_slots_immediately() {
        let cfg = KvConfig::default();
        assert!(!cfg.is_pooled());
        assert!(!cfg.elastic_grow());
        let mgr = KvPoolManager::new(cfg, 8192, MockBackend::new(3, 256, 1024)).unwrap();
        assert_eq!(mgr.backend.caps, vec![8192, 8192, 8192]);
        let f = mgr.pool_figures();
        assert_eq!(f.cells, 24576);
        assert_eq!(f.free, 0);
        assert_eq!(f.main, 0);
        assert_eq!(f.slots, vec![8192, 8192, 8192]);
        assert_eq!(
            f.main + f.slots.iter().sum::<u64>(),
            f.cells - f.free,
            "main and slots must be disjoint"
        );

        let f_main0 = mgr.ledger.pool_figures_with_main(&mgr.backend, Some(0));
        assert_eq!(f_main0.cells, 24576);
        assert_eq!(f_main0.free, 0);
        assert_eq!(f_main0.main, 8192);
        assert_eq!(f_main0.slots, vec![8192, 8192]);
        assert_eq!(f_main0.main + f_main0.slots.iter().sum::<u64>(), 24576);

        let f_ledger_none = mgr.ledger.pool_figures_from_ledger(None);
        assert_eq!(f_ledger_none, f);
        let f_ledger_main2 = mgr.ledger.pool_figures_from_ledger(Some(2));
        assert_eq!(f_ledger_main2.main, 8192);
        assert_eq!(f_ledger_main2.slots, vec![8192, 8192]);
        assert_eq!(
            f_ledger_main2.main + f_ledger_main2.slots.iter().sum::<u64>(),
            24576
        );
    }

    #[test]
    fn pooled_pressure_eviction_is_lru_and_respects_pinned_and_busy() {
        let cfg = KvConfig {
            pool_tokens: 6144,
            ..KvConfig::default()
        };
        let mut mgr = KvPoolManager::new(cfg, 6144, MockBackend::new(4, 256, 100)).unwrap();
        assert_eq!(mgr.backend.caps, vec![0, 0, 0, 0]);

        let busy_none = [false; 4];
        mgr.ensure_capacity(0, 2048, 0, &busy_none).unwrap();
        mgr.ensure_capacity(1, 2048, 0, &busy_none).unwrap();
        mgr.ensure_capacity(2, 2048, 0, &busy_none).unwrap();

        let t0 = Instant::now();
        mgr.ledger.slots[0].last_active = t0; // oldest but pinned
        mgr.ledger.set_pinned(0, true);
        mgr.ledger.slots[1].last_active = t0 + Duration::from_secs(1); // oldest evictable
        mgr.ledger.slots[2].last_active = t0 + Duration::from_secs(2);

        let g = mgr.ensure_capacity(3, 2048, 0, &busy_none).unwrap();
        assert!(g.resized);
        assert_eq!(g.evicted, vec![1]);
        assert_eq!(mgr.backend.caps, vec![2048, 0, 2048, 2048]);
    }

    #[test]
    fn shrink_flushes_retained_then_evicts_lru_until_target_met() {
        let cfg = KvConfig {
            pool_tokens: 8192,
            ..KvConfig::default()
        };
        let mut mgr = KvPoolManager::new(cfg, 8192, MockBackend::new(3, 256, 1)).unwrap();
        let busy = [false; 3];
        mgr.ensure_capacity(0, 2048, 0, &busy).unwrap();
        mgr.ensure_capacity(1, 2048, 0, &busy).unwrap();
        mgr.ensure_capacity(2, 2048, 0, &busy).unwrap();

        let t0 = Instant::now();
        mgr.ledger.slots[0].last_active = t0 + Duration::from_secs(10);
        mgr.ledger.slots[1].last_active = t0 + Duration::from_secs(1); // oldest
        mgr.ledger.slots[2].last_active = t0 + Duration::from_secs(5);
        mgr.backend.retained_bytes = 500;

        // Target 2000 bytes: 500 retained + slot 1 (2048) = 2548 >= 2000 -> stops without evicting slot 2.
        let (evicted, freed) = mgr.shrink(2000, &busy);
        assert_eq!(evicted, vec![1]);
        assert_eq!(freed, 2548);
        assert_eq!(mgr.backend.caps, vec![2048, 0, 2048]);
    }

    #[test]
    fn evict_now_evicts_idle_even_when_sibling_is_busy() {
        let cfg = KvConfig {
            pool_tokens: 8192,
            ..KvConfig::default()
        };
        let mut mgr = KvPoolManager::new(cfg, 8192, MockBackend::new(3, 256, 1)).unwrap();
        mgr.ensure_capacity(0, 2048, 0, &[false; 3]).unwrap();
        mgr.ensure_capacity(1, 2048, 0, &[false; 3]).unwrap();
        mgr.ensure_capacity(2, 2048, 0, &[false; 3]).unwrap();
        mgr.ledger.set_pinned(2, true);

        let (any_busy, evicted) = mgr.evict_now(&[true, false, false]);
        assert!(any_busy);
        assert_eq!(evicted, vec![1]);
        assert_eq!(mgr.backend.caps, vec![2048, 0, 2048]);
    }

    #[test]
    fn parse_kv_args_round_trips_and_validates() {
        let raw: Vec<String> = [
            "--model",
            "m.gguf",
            "--kv",
            "rht_k4v2",
            "--kv-pool-tokens",
            "65536",
            "--kv-grow-policy",
            "exact",
            "--kv-grow-step",
            "4096",
            "--kv-grow-initial",
            "1024",
            "--kv-retain-rows",
            "512",
            "--kv-idle-evict",
            "30",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let (cfg, rest) = extract_kv_args("test", &raw).unwrap();
        assert_eq!(rest, vec!["--model", "m.gguf"]);
        assert_eq!(cfg.format, Some(KvFormat::RhtK4V2));
        assert_eq!(cfg.pool_tokens, 65536);
        assert_eq!(cfg.growth.mode, KvGrowthMode::Exact);
        assert_eq!(cfg.growth.step_rows, 4096);
        assert_eq!(cfg.growth.initial_rows, 1024);
        assert_eq!(cfg.growth.retain_rows, 512);
        assert_eq!(cfg.idle_evict_s, 30);
        assert!(cfg
            .validate_format("test", &[KvFormat::RhtK4V2], false)
            .is_ok());
        assert!(cfg
            .validate_format("test", &[KvFormat::F16], false)
            .is_err());

        let (cfg2, rest2) = extract_kv_args("test", &cfg.to_cli_args()).unwrap();
        assert!(rest2.is_empty());
        assert_eq!(cfg, cfg2);
    }

    #[test]
    fn auto_growth_policy_resolves_per_backend_and_explicit_overrides() {
        assert_eq!(
            KvGrowthMode::Auto.resolve(KvGrowthMode::Exact),
            KvGrowthMode::Exact
        );
        assert_eq!(
            KvGrowthMode::Auto.resolve(KvGrowthMode::Geometric),
            KvGrowthMode::Geometric
        );
        assert_eq!(
            KvGrowthMode::Step.resolve(KvGrowthMode::Exact),
            KvGrowthMode::Step
        );
        assert_eq!(
            KvGrowthMode::Exact.resolve(KvGrowthMode::Geometric),
            KvGrowthMode::Exact
        );
        assert_eq!(
            KvGrowthMode::Geometric.resolve(KvGrowthMode::Exact),
            KvGrowthMode::Geometric
        );

        // Contiguous mock backend defaults to Geometric under Auto: 2048 -> 4096 -> 8192
        let cfg = KvConfig {
            pool_tokens: 16384,
            ..KvConfig::default()
        };
        assert_eq!(cfg.growth.mode, KvGrowthMode::Auto);
        let mut mgr = KvPoolManager::new(cfg, 16384, MockBackend::new(1, 256, 1)).unwrap();
        let o1 = mgr.ensure_capacity(0, 500, 0, &[true]).unwrap();
        assert_eq!(o1.new_cap, 2048);
        let o2 = mgr.ensure_capacity(0, 2100, 500, &[true]).unwrap();
        assert_eq!(o2.new_cap, 4096);
        let o3 = mgr.ensure_capacity(0, 4200, 2100, &[true]).unwrap();
        assert_eq!(o3.new_cap, 8192);
    }
}
