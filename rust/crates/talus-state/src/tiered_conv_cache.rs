//! Unified tiered conversation cache (`TieredConvCache`) combining:
//! - RAM LRU tier ([`ConversationCache`]) with byte/slot budgets, `min_free_bytes`, and pinning
//! - Content-addressed disk tier ([`DiskCache`]) storing serialized engine payloads (`STRSESS\x01`
//!   or engine-native codec bytes)
//! - Background FIFO parking/spilling worker ([`AsyncParkWorker`])
//! - One canonical CLI/env config ([`ConvCacheCliConfig`] + [`parse_conv_cache_arg`])
//!
//! Used uniformly by `inkling2`, `nemochonk`, `gemma4`, and `qwen4exp` and wired into
//! `ShedClass::PromptCacheRam` co-residency shedding.

use std::sync::Arc;
use std::time::Duration;

use crate::async_park::AsyncParkWorker;
use crate::conv_cache::{
    AdmitOutcome, ConvCacheConfig, ConversationCache, ParkedEntry, PrefixMatch,
};
use crate::disk::{
    mem_available_effective, tag, DiskCache, DiskCacheConfig, DiskIdentity, WriteJob,
};

/// Section tag inside [`DiskCache`] entries written by [`TieredConvCache`].
pub const TAG_CONV_PAYLOAD: u64 = tag(b"CONVPAYL");

/// Default RAM conversation-cache cap in MiB when neither CLI nor env specifies one (`0` = off, opt-in).
pub const DEFAULT_CONV_CACHE_MIB: usize = 0;
/// Default max parked conversations in RAM.
pub const DEFAULT_CONV_CACHE_SLOTS: usize = 4;
/// Default minimum prompt length eligible for RAM parking.
pub const DEFAULT_CONV_CACHE_MIN_TOKENS: usize = 256;
/// Default free physical RAM floor (MiB) preserved when admitting to RAM.
pub const DEFAULT_CONV_CACHE_MIN_FREE_MIB: u64 = 2560;
/// Default disk budget in GiB when disk parking is enabled without an explicit budget.
pub const DEFAULT_CONV_CACHE_DISK_GIB: f64 = 32.0;
/// Default minimum prompt length eligible for disk parking.
pub const DEFAULT_CONV_CACHE_DISK_MIN_TOKENS: usize = 1024;

/// Unified CLI + env configuration for RAM conversation cache, disk parking, and async parking.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvCacheCliConfig {
    /// Host RAM budget in MiB (`0` disables the RAM tier).
    pub ram_mib: usize,
    /// Max parked conversations in RAM (`0` = unlimited by slot count).
    pub max_slots: usize,
    /// Minimum prompt tokens eligible for RAM parking.
    pub min_tokens: usize,
    /// Physical RAM floor (MiB) preserved after RAM admission.
    pub min_free_mib: u64,
    /// Raw disk-dir setting (`None` = use env `TALUS_PCACHE_DISK`; `Some("off")` = disabled;
    /// `Some("auto")` = default cache dir; `Some(path)` = explicit dir).
    pub disk_dir: Option<String>,
    /// Disk budget in GiB (`0.0` disables disk tier).
    pub disk_gib: f64,
    /// Minimum prompt tokens eligible for disk parking.
    pub disk_min_tokens: usize,
    /// Whether disk spills/parks run on [`AsyncParkWorker`] off the serve loop.
    pub async_park: bool,
}

impl Default for ConvCacheCliConfig {
    fn default() -> Self {
        Self {
            ram_mib: DEFAULT_CONV_CACHE_MIB,
            max_slots: DEFAULT_CONV_CACHE_SLOTS,
            min_tokens: DEFAULT_CONV_CACHE_MIN_TOKENS,
            min_free_mib: DEFAULT_CONV_CACHE_MIN_FREE_MIB,
            disk_dir: None,
            disk_gib: DEFAULT_CONV_CACHE_DISK_GIB,
            disk_min_tokens: DEFAULT_CONV_CACHE_DISK_MIN_TOKENS,
            async_park: true,
        }
    }
}

impl ConvCacheCliConfig {
    /// Reads unified defaults from environment variables:
    /// - `TALUS_CONV_CACHE_MIB` (default 0 = off, opt-in)
    /// - `TALUS_CONV_CACHE_SLOTS` (default 4)
    /// - `TALUS_CONV_CACHE_MIN_TOKENS` (default 256)
    /// - `TALUS_CONV_CACHE_MIN_FREE_MIB` (default 2560)
    /// - `TALUS_PCACHE_DISK`, `TALUS_PCACHE_DISK_GIB`, `TALUS_PCACHE_DISK_MIN`
    /// - `TALUS_PCACHE_ASYNC` (`0`/`off`/`false` disables async worker)
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Some(v) = std::env::var("TALUS_CONV_CACHE_MIB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            cfg.ram_mib = v;
        }
        if let Some(v) = std::env::var("TALUS_CONV_CACHE_SLOTS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            cfg.max_slots = v;
        }
        if let Some(v) = std::env::var("TALUS_CONV_CACHE_MIN_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            cfg.min_tokens = v;
        }
        if let Some(v) = std::env::var("TALUS_CONV_CACHE_MIN_FREE_MIB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
        {
            cfg.min_free_mib = v;
        }
        if let Ok(v) = std::env::var("TALUS_PCACHE_DISK") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.disk_dir = Some(trimmed.to_string());
            }
        }
        if let Some(v) = std::env::var("TALUS_PCACHE_DISK_GIB")
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
        {
            cfg.disk_gib = v;
        }
        if let Some(v) = std::env::var("TALUS_PCACHE_DISK_MIN")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            cfg.disk_min_tokens = v;
        }
        if let Ok(v) = std::env::var("TALUS_PCACHE_ASYNC") {
            let low = v.trim().to_ascii_lowercase();
            cfg.async_park = !matches!(low.as_str(), "0" | "off" | "false" | "no");
        }
        cfg
    }

    /// Converts RAM settings to [`ConvCacheConfig`].
    pub fn to_conv_cache_config(&self) -> ConvCacheConfig {
        ConvCacheConfig {
            max_bytes: self.ram_mib.saturating_mul(1024 * 1024),
            max_slots: self.max_slots,
            min_tokens: self.min_tokens,
            min_free_bytes: self.min_free_mib.saturating_mul(1024 * 1024),
        }
    }

    /// Converts disk settings to [`DiskCacheConfig`] (`None` when disabled or zero budget).
    pub fn to_disk_cache_config(&self) -> Option<DiskCacheConfig> {
        let gib_s = self.disk_gib.to_string();
        let min_s = self.disk_min_tokens.to_string();
        DiskCacheConfig::from_values(self.disk_dir.as_deref(), Some(&gib_s), Some(&min_s))
    }

    /// Serializes canonical CLI flags matching [`parse_conv_cache_arg`].
    pub fn to_cli_args(&self) -> Vec<String> {
        let mut out = vec![
            "--conversation-cache-mib".to_string(),
            self.ram_mib.to_string(),
            "--conversation-cache-slots".to_string(),
            self.max_slots.to_string(),
        ];
        if self.min_tokens != DEFAULT_CONV_CACHE_MIN_TOKENS {
            out.push("--conversation-cache-min-tokens".to_string());
            out.push(self.min_tokens.to_string());
        }
        if self.min_free_mib != DEFAULT_CONV_CACHE_MIN_FREE_MIB {
            out.push("--conversation-cache-min-free-mib".to_string());
            out.push(self.min_free_mib.to_string());
        }
        if let Some(ref d) = self.disk_dir {
            out.push("--conversation-cache-disk".to_string());
            out.push(d.clone());
        }
        if (self.disk_gib - DEFAULT_CONV_CACHE_DISK_GIB).abs() > f64::EPSILON {
            out.push("--conversation-cache-disk-gib".to_string());
            out.push(self.disk_gib.to_string());
        }
        if self.disk_min_tokens != DEFAULT_CONV_CACHE_DISK_MIN_TOKENS {
            out.push("--conversation-cache-disk-min-tokens".to_string());
            out.push(self.disk_min_tokens.to_string());
        }
        if !self.async_park {
            out.push("--no-conversation-cache-async".to_string());
        }
        out
    }
}

/// Attempts to parse one conversation-cache CLI flag at `args[*idx]`.
///
/// Returns `Ok(true)` if recognized and consumed (advancing `*idx` past any value),
/// `Ok(false)` if not a conversation-cache flag, or `Err(msg)` on invalid/missing value.
pub fn parse_conv_cache_arg(
    engine_tag: &str,
    args: &[String],
    idx: &mut usize,
    cfg: &mut ConvCacheCliConfig,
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
        "--conversation-cache-mib" => {
            let v = take_val(idx)?;
            cfg.ram_mib = parse_usize(&v)?;
            Ok(true)
        }
        "--conversation-cache-slots" => {
            let v = take_val(idx)?;
            cfg.max_slots = parse_usize(&v)?;
            Ok(true)
        }
        "--conversation-cache-min-tokens" => {
            let v = take_val(idx)?;
            cfg.min_tokens = parse_usize(&v)?;
            Ok(true)
        }
        "--conversation-cache-min-free-mib" => {
            let v = take_val(idx)?;
            cfg.min_free_mib = v
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("{engine_tag}: invalid {flag} value '{v}'"))?;
            Ok(true)
        }
        "--conversation-cache-disk" => {
            let v = take_val(idx)?;
            cfg.disk_dir = Some(v);
            Ok(true)
        }
        "--conversation-cache-disk-gib" => {
            let v = take_val(idx)?;
            let gib = v
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|g| g.is_finite() && *g >= 0.0)
                .ok_or_else(|| format!("{engine_tag}: invalid {flag} value '{v}'"))?;
            cfg.disk_gib = gib;
            Ok(true)
        }
        "--conversation-cache-disk-min-tokens" => {
            let v = take_val(idx)?;
            cfg.disk_min_tokens = parse_usize(&v)?;
            Ok(true)
        }
        "--conversation-cache-async" => {
            cfg.async_park = true;
            Ok(true)
        }
        "--no-conversation-cache-async" => {
            cfg.async_park = false;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Engine-specific payload serialization codec for [`TieredConvCache`].
pub type EncodePayloadFn<P> = Arc<dyn Fn(&P) -> Result<Vec<u8>, String> + Send + Sync>;
/// Engine-specific payload deserialization codec for [`TieredConvCache`].
pub type DecodePayloadFn<P> = Arc<dyn Fn(&[u8]) -> Result<P, String> + Send + Sync>;

/// Encodes `img_keys` into compact length-prefixed UTF-8 metadata stored alongside disk entries.
fn encode_img_keys(keys: &[String]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + keys.iter().map(|k| 4 + k.len()).sum::<usize>());
    out.extend_from_slice(&(keys.len() as u32).to_le_bytes());
    for k in keys {
        out.extend_from_slice(&(k.len() as u32).to_le_bytes());
        out.extend_from_slice(k.as_bytes());
    }
    out
}

/// Decodes length-prefixed `img_keys` metadata; returns empty vector on missing/legacy metadata.
fn decode_img_keys(meta: &[u8]) -> Option<Vec<String>> {
    if meta.is_empty() {
        return Some(Vec::new());
    }
    if meta.len() < 4 {
        return None;
    }
    let count = u32::from_le_bytes([meta[0], meta[1], meta[2], meta[3]]) as usize;
    let mut pos = 4usize;
    let mut keys = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        if pos + 4 > meta.len() {
            return None;
        }
        let len =
            u32::from_le_bytes([meta[pos], meta[pos + 1], meta[pos + 2], meta[pos + 3]]) as usize;
        pos += 4;
        if pos + len > meta.len() {
            return None;
        }
        let s = std::str::from_utf8(&meta[pos..pos + len]).ok()?.to_string();
        pos += len;
        keys.push(s);
    }
    Some(keys)
}

/// Unified RAM + Disk + Async conversation parking cache shared across engines.
pub struct TieredConvCache<P: Clone + Send + 'static> {
    ram: ConversationCache<P>,
    disk: Option<Arc<DiskCache>>,
    disk_min_tokens: usize,
    disk_mem_floor_bytes: u64,
    async_park: bool,
    worker: AsyncParkWorker,
    encode: Option<EncodePayloadFn<P>>,
    decode: Option<DecodePayloadFn<P>>,
    spilled_to_disk: u64,
    restored_from_disk: u64,
}

impl<P: Clone + Send + 'static> TieredConvCache<P> {
    /// Creates a RAM-only tiered cache (no disk spilling).
    pub fn ram_only(ram_cfg: ConvCacheConfig) -> Self {
        Self {
            ram: ConversationCache::new(ram_cfg),
            disk: None,
            disk_min_tokens: DEFAULT_CONV_CACHE_DISK_MIN_TOKENS,
            disk_mem_floor_bytes: DEFAULT_CONV_CACHE_MIN_FREE_MIB << 20,
            async_park: false,
            worker: AsyncParkWorker::new(),
            encode: None,
            decode: None,
            spilled_to_disk: 0,
            restored_from_disk: 0,
        }
    }

    /// Creates a tiered cache from unified [`ConvCacheCliConfig`].
    ///
    /// Disk opening failures are logged and gracefully degrade to RAM-only so an unwritable
    /// cache path never prevents an engine from serving.
    pub fn from_cli_config(
        cfg: &ConvCacheCliConfig,
        ident: DiskIdentity,
        encode: EncodePayloadFn<P>,
        decode: DecodePayloadFn<P>,
    ) -> Self {
        let (disk, disk_min_tokens, disk_mem_floor_bytes) = match cfg.to_disk_cache_config() {
            Some(dc) => {
                let min_t = dc.min_tokens;
                let floor = dc.mem_floor_bytes;
                match DiskCache::open(dc, ident) {
                    Ok(c) => (Some(Arc::new(c)), min_t, floor),
                    Err(e) => {
                        eprintln!("talus-conv-cache: WARN: disk tier disabled ({e})");
                        (None, min_t, floor)
                    }
                }
            }
            None => (
                None,
                cfg.disk_min_tokens,
                DEFAULT_CONV_CACHE_MIN_FREE_MIB << 20,
            ),
        };
        Self {
            ram: ConversationCache::new(cfg.to_conv_cache_config()),
            disk,
            disk_min_tokens,
            disk_mem_floor_bytes,
            async_park: cfg.async_park,
            worker: AsyncParkWorker::new(),
            encode: Some(encode),
            decode: Some(decode),
            spilled_to_disk: 0,
            restored_from_disk: 0,
        }
    }

    /// Attaches an already-opened [`DiskCache`] (primarily for unit tests).
    pub fn with_disk(
        mut self,
        disk: DiskCache,
        disk_min_tokens: usize,
        disk_mem_floor_bytes: u64,
        async_park: bool,
        encode: EncodePayloadFn<P>,
        decode: DecodePayloadFn<P>,
    ) -> Self {
        self.disk = Some(Arc::new(disk));
        self.disk_min_tokens = disk_min_tokens;
        self.disk_mem_floor_bytes = disk_mem_floor_bytes;
        self.async_park = async_park;
        self.encode = Some(encode);
        self.decode = Some(decode);
        self
    }

    #[inline]
    pub fn ram(&self) -> &ConversationCache<P> {
        &self.ram
    }

    #[inline]
    pub fn ram_mut(&mut self) -> &mut ConversationCache<P> {
        &mut self.ram
    }

    #[inline]
    pub fn config(&self) -> &ConvCacheConfig {
        self.ram.config()
    }

    #[inline]
    pub fn enabled(&self) -> bool {
        self.ram.enabled()
    }

    #[inline]
    pub fn disk_enabled(&self) -> bool {
        self.disk.is_some()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.ram.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ram.is_empty()
    }

    #[inline]
    pub fn entries(&self) -> &[ParkedEntry<P>] {
        self.ram.entries()
    }

    #[inline]
    pub fn eligible(&self, n_tokens: usize, entry_bytes: usize) -> bool {
        self.ram.eligible(n_tokens, entry_bytes)
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.ram.bytes()
    }

    #[inline]
    pub fn disk_bytes(&self) -> u64 {
        self.disk.as_ref().map_or(0, |d| d.used_bytes())
    }

    #[inline]
    pub fn spilled_to_disk(&self) -> u64 {
        self.spilled_to_disk
    }

    #[inline]
    pub fn restored_from_disk(&self) -> u64 {
        self.restored_from_disk
    }

    #[inline]
    pub fn take_dirty(&mut self) -> bool {
        self.ram.take_dirty()
    }

    #[inline]
    pub fn set_pinned(&mut self, tokens: &[i32], img_keys: &[String], pinned: bool) -> usize {
        self.ram.set_pinned(tokens, img_keys, pinned)
    }

    #[inline]
    pub fn touch(&mut self, index: usize) -> Option<&ParkedEntry<P>> {
        self.ram.touch(index)
    }

    #[inline]
    pub fn take(&mut self, index: usize) -> Option<ParkedEntry<P>> {
        self.ram.take(index)
    }

    #[inline]
    pub fn find_best_prefix<F>(
        &self,
        prompt: &[i32],
        img_keys: Option<&[String]>,
        boundary_ok: F,
    ) -> Option<PrefixMatch>
    where
        F: Fn(usize) -> bool,
    {
        self.ram.find_best_prefix(prompt, img_keys, boundary_ok)
    }

    fn can_spill_now(&self, entry_tokens: usize, entry_bytes: usize) -> bool {
        if self.disk.is_none() || self.encode.is_none() || entry_tokens < self.disk_min_tokens {
            return false;
        }
        let Some(avail) = mem_available_effective() else {
            return false;
        };
        avail.saturating_sub(entry_bytes as u64) >= self.disk_mem_floor_bytes
    }

    fn spill_entry(&mut self, entry: ParkedEntry<P>) -> bool {
        if !self.can_spill_now(entry.tokens.len(), entry.payload_bytes) {
            return false;
        }
        let (Some(disk), Some(encode)) = (
            self.disk.as_ref().map(Arc::clone),
            self.encode.as_ref().map(Arc::clone),
        ) else {
            return false;
        };
        let tokens = entry.tokens;
        let meta = encode_img_keys(&entry.img_keys);
        let payload = entry.payload;
        let run = move || -> Result<(), String> {
            let bytes = encode(&payload)?;
            let job = WriteJob {
                depth: tokens.len() as u64,
                tokens,
                meta,
                sections: vec![(TAG_CONV_PAYLOAD, bytes)],
                external: None,
                supersede: false,
            };
            disk.write_now(job).map(|_| ()).map_err(|e| e.to_string())
        };
        if self.async_park {
            self.worker.submit(run);
            self.spilled_to_disk += 1;
            true
        } else if run().is_ok() {
            self.spilled_to_disk += 1;
            true
        } else {
            false
        }
    }

    /// Inserts `entry` into RAM, spilling any LRU victims evicted for byte/slot pressure to disk
    /// when `DiskCache` is enabled and physical RAM headroom stays above `mem_floor_bytes`.
    pub fn insert_with_admission(
        &mut self,
        entry: ParkedEntry<P>,
        avail_bytes: Option<u64>,
        bypass_ram_check: bool,
    ) -> AdmitOutcome {
        let cfg = *self.ram.config();
        if !self.ram.eligible(entry.tokens.len(), entry.total_bytes()) {
            return AdmitOutcome::SkippedPolicy;
        }
        // Pre-evict oldest unpinned entries with optional disk spilling until the new entry fits.
        let incoming = entry.total_bytes();
        while self.ram.bytes().saturating_add(incoming) > cfg.max_bytes
            || (cfg.max_slots > 0 && self.ram.len() >= cfg.max_slots)
        {
            let Some(idx) = self
                .ram
                .entries()
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
            else {
                break;
            };
            if let Some(victim) = self.ram.take(idx) {
                let _ = self.spill_entry(victim);
            } else {
                break;
            }
        }
        self.ram
            .insert_with_admission(entry, avail_bytes, bypass_ram_check)
    }

    /// Searches RAM first, then `DiskCache` (if enabled) for the longest usable prefix match.
    ///
    /// On a disk hit, verifies `img_keys` compatibility, decodes the payload, admits it back into
    /// RAM if headroom allows, and returns `(tokens, img_keys, payload, /*from_disk=*/true)`.
    pub fn find_and_restore_tiered<F>(
        &mut self,
        prompt: &[i32],
        img_keys: Option<&[String]>,
        boundary_ok: F,
    ) -> Option<(Vec<i32>, Vec<String>, P, bool)>
    where
        F: Fn(usize) -> bool,
    {
        if let Some(hit) = self.ram.find_best_prefix(prompt, img_keys, &boundary_ok) {
            if let Some(entry) = self.ram.touch(hit.index).cloned() {
                return Some((entry.tokens, entry.img_keys, entry.payload, false));
            }
        }
        let disk = self.disk.as_ref().map(Arc::clone)?;
        let decode = self.decode.as_ref().map(Arc::clone)?;
        let (de, matched) = disk.best(|e| {
            let n = e.tokens.len();
            if n == 0 || n >= prompt.len() {
                return 0;
            }
            if !boundary_ok(n) {
                return 0;
            }
            if prompt[..n] == e.tokens[..] {
                n
            } else {
                0
            }
        })?;
        if matched == 0 {
            return None;
        }
        let mut loaded = disk.load(&de).ok()?;
        let keys = decode_img_keys(&loaded.meta)?;
        if let Some(want_keys) = img_keys {
            if !want_keys.starts_with(&keys) {
                return None;
            }
        }
        let raw = loaded.take_section(TAG_CONV_PAYLOAD)?;
        let payload = decode(&raw).ok()?;
        let tokens = (*loaded.tokens).clone();
        self.restored_from_disk += 1;
        // Best-effort warm promotion back into RAM.
        let avail = mem_available_effective();
        let entry = ParkedEntry {
            tokens: tokens.clone(),
            img_keys: keys.clone(),
            payload: payload.clone(),
            payload_bytes: raw.len(),
            pinned: false,
            last_used: 0,
        };
        let _ = self.ram.insert_with_admission(entry, avail, false);
        Some((tokens, keys, payload, true))
    }

    /// Co-residency shedding entry point (`ShedClass::PromptCacheRam` and `EVICT`).
    ///
    /// Evicts oldest unpinned RAM entries until at least `target_bytes` are freed (`0` = all
    /// unpinned). **Never touches pinned entries.** When `spill_to_disk` is true and RAM is above
    /// `disk_mem_floor_bytes`, evicted entries are queued to `DiskCache` off the serve loop
    /// instead of being destroyed; otherwise they are dropped immediately so pressure shedding
    /// never stalls.
    pub fn evict_unpinned_bytes(&mut self, target_bytes: usize, spill_to_disk: bool) -> usize {
        let mut freed = 0usize;
        while target_bytes == 0 || freed < target_bytes {
            let Some(idx) = self
                .ram
                .entries()
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
            else {
                break;
            };
            let Some(victim) = self.ram.take(idx) else {
                break;
            };
            freed = freed.saturating_add(victim.total_bytes());
            if spill_to_disk {
                let _ = self.spill_entry(victim);
            }
        }
        freed
    }

    /// Explicit `CLEAR`: empties RAM tier completely (including pinned entries).
    pub fn clear(&mut self) -> usize {
        self.ram.clear()
    }

    /// Waits for any queued async disk spills to finish (for graceful shutdown / tests).
    pub fn flush_async(&mut self, timeout: Duration) {
        self.worker.flush();
        if let Some(ref d) = self.disk {
            let _ = d.flush(timeout);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/test-scratch"
        ))
        .join("tiered-conv-cache")
        .join(format!("{name}_{}_{}", std::process::id(), id));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn codec() -> (EncodePayloadFn<Vec<u8>>, DecodePayloadFn<Vec<u8>>) {
        (Arc::new(|p| Ok(p.clone())), Arc::new(|b| Ok(b.to_vec())))
    }

    #[test]
    fn cli_args_parse_and_round_trip() {
        let raw: Vec<String> = [
            "--model",
            "m.gguf",
            "--conversation-cache-mib",
            "512",
            "--conversation-cache-slots",
            "6",
            "--conversation-cache-min-tokens",
            "128",
            "--conversation-cache-min-free-mib",
            "1024",
            "--conversation-cache-disk",
            "/tmp/pcache",
            "--conversation-cache-disk-gib",
            "16",
            "--conversation-cache-disk-min-tokens",
            "512",
            "--no-conversation-cache-async",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let mut cfg = ConvCacheCliConfig::default();
        let mut rest = Vec::new();
        let mut i = 0;
        while i < raw.len() {
            if parse_conv_cache_arg("test", &raw, &mut i, &mut cfg).unwrap() {
                i += 1;
                continue;
            }
            rest.push(raw[i].clone());
            i += 1;
        }
        assert_eq!(rest, vec!["--model", "m.gguf"]);
        assert_eq!(cfg.ram_mib, 512);
        assert_eq!(cfg.max_slots, 6);
        assert_eq!(cfg.min_tokens, 128);
        assert_eq!(cfg.min_free_mib, 1024);
        assert_eq!(cfg.disk_dir.as_deref(), Some("/tmp/pcache"));
        assert_eq!(cfg.disk_gib, 16.0);
        assert_eq!(cfg.disk_min_tokens, 512);
        assert!(!cfg.async_park);

        let mut cfg2 = ConvCacheCliConfig::default();
        let serialized = cfg.to_cli_args();
        let mut j = 0;
        while j < serialized.len() {
            assert!(parse_conv_cache_arg("test", &serialized, &mut j, &mut cfg2).unwrap());
            j += 1;
        }
        assert_eq!(cfg, cfg2);
    }

    #[test]
    fn evict_unpinned_spills_to_disk_preserves_pinned_and_restores_on_miss() {
        let dir = temp_dir("spill_restore");
        let dc = DiskCacheConfig {
            dir: dir.clone(),
            budget_bytes: 64 << 20,
            min_tokens: 4,
            mem_floor_bytes: 0,
            fs_floor: false,
        };
        let ident = DiskIdentity {
            hash: 0xDEAD_BEEF_1234_5678,
            desc: "test-engine".into(),
        };
        let disk = DiskCache::open(dc, ident).unwrap();
        let (enc, dec) = codec();
        let mut cache = TieredConvCache::ram_only(ConvCacheConfig {
            max_bytes: 1024 * 1024,
            max_slots: 4,
            min_tokens: 4,
            min_free_bytes: 0,
        })
        .with_disk(disk, 4, 0, true, enc, dec);

        let t1: Vec<i32> = (1..=16).collect();
        let t2: Vec<i32> = (101..=116).collect();
        let p1 = vec![0xA1u8; 64];
        let p2 = vec![0xB2u8; 64];

        assert!(matches!(
            cache.insert_with_admission(
                ParkedEntry {
                    tokens: t1.clone(),
                    img_keys: vec!["img1".into()],
                    payload: p1.clone(),
                    payload_bytes: p1.len(),
                    pinned: false,
                    last_used: 0,
                },
                None,
                true,
            ),
            AdmitOutcome::Inserted { .. }
        ));
        assert!(matches!(
            cache.insert_with_admission(
                ParkedEntry {
                    tokens: t2.clone(),
                    img_keys: Vec::new(),
                    payload: p2.clone(),
                    payload_bytes: p2.len(),
                    pinned: true,
                    last_used: 0,
                },
                None,
                true,
            ),
            AdmitOutcome::Inserted { .. }
        ));

        // Co-residency shed evicts unpinned t1 (spilling to disk) and keeps pinned t2.
        let freed = cache.evict_unpinned_bytes(0, true);
        assert!(freed > 0);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.entries()[0].tokens, t2);
        cache.flush_async(Duration::from_secs(5));
        assert_eq!(cache.spilled_to_disk(), 1);
        assert!(cache.disk_bytes() > 0);

        // Prompt extending t1 restores from disk with matching img_keys!
        let mut prompt = t1.clone();
        prompt.extend_from_slice(&[999, 1000]);
        let (rt, rk, rp, from_disk) = cache
            .find_and_restore_tiered(&prompt, Some(&["img1".into()]), |_| true)
            .expect("disk hit");
        assert!(from_disk);
        assert_eq!(rt, t1);
        assert_eq!(rk, vec!["img1".to_string()]);
        assert_eq!(rp, p1);
        assert_eq!(cache.restored_from_disk(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn evict_drops_without_spilling_when_ram_below_disk_floor() {
        let dir = temp_dir("floor_skip");
        let dc = DiskCacheConfig {
            dir: dir.clone(),
            budget_bytes: 64 << 20,
            min_tokens: 4,
            mem_floor_bytes: u64::MAX,
            fs_floor: false,
        };
        let ident = DiskIdentity {
            hash: 0x1111_2222_3333_4444,
            desc: "floor-test".into(),
        };
        let disk = DiskCache::open(dc, ident).unwrap();
        let (enc, dec) = codec();
        let mut cache = TieredConvCache::ram_only(ConvCacheConfig {
            max_bytes: 1024 * 1024,
            max_slots: 4,
            min_tokens: 4,
            min_free_bytes: 0,
        })
        .with_disk(disk, 4, u64::MAX, false, enc, dec);

        let _ = cache.insert_with_admission(
            ParkedEntry {
                tokens: (1..=16).collect(),
                img_keys: Vec::new(),
                payload: vec![7u8; 32],
                payload_bytes: 32,
                pinned: false,
                last_used: 0,
            },
            None,
            true,
        );
        let freed = cache.evict_unpinned_bytes(0, true);
        assert!(freed > 0);
        assert_eq!(cache.spilled_to_disk(), 0);
        assert_eq!(cache.disk_bytes(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
