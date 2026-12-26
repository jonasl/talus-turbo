//! Shared single-threaded FIFO background vision worker (`AsyncVisionWorker`) and generic
//! engine-side vision row cache (`LruRowCache`).
//!
//! Replaces the duplicated thread/condvar/channel worker plumbing and per-engine LRU row caches
//! across `qwen4exp`, `nemochonk`, and `gemma4`, providing a uniform `trim_to(target_bytes)` hook
//! for `ShedClass::VisionCache`.

use std::borrow::Borrow;
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

struct QueueState<J, R> {
    jobs: VecDeque<J>,
    done: VecDeque<R>,
    shutdown: bool,
}

/// Dedicated background worker thread executing vision-encode jobs in FIFO order.
pub struct AsyncVisionWorker<J, R> {
    state: Arc<(Mutex<QueueState<J, R>>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl<J: Send + 'static, R: Send + 'static> AsyncVisionWorker<J, R> {
    /// Spawns a named background worker thread.
    ///
    /// - `on_init` runs once on the worker thread before the job loop (e.g. `hipSetDevice(0)`).
    /// - `handle` executes each job; returning `Some(result)` enqueues it for [`Self::try_recv`]
    ///   or [`Self::recv`], while `None` lets jobs handle their own reply channel (sync calls).
    pub fn spawn<I, F>(name: &str, on_init: I, mut handle: F) -> Self
    where
        I: FnOnce() + Send + 'static,
        F: FnMut(J) -> Option<R> + Send + 'static,
    {
        let state = Arc::new((
            Mutex::new(QueueState {
                jobs: VecDeque::new(),
                done: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let st_bg = Arc::clone(&state);
        let thread = thread::Builder::new()
            .name(name.to_string())
            .spawn(move || {
                on_init();
                let (mu, cv) = &*st_bg;
                loop {
                    let job = {
                        let mut g = mu.lock().unwrap();
                        while g.jobs.is_empty() && !g.shutdown {
                            g = cv.wait(g).unwrap();
                        }
                        if g.shutdown && g.jobs.is_empty() {
                            break;
                        }
                        g.jobs.pop_front()
                    };
                    let Some(job) = job else { continue };
                    if let Some(res) = handle(job) {
                        let mut g = mu.lock().unwrap();
                        g.done.push_back(res);
                        cv.notify_all();
                    }
                }
            })
            .expect("spawn AsyncVisionWorker thread");
        Self {
            state,
            thread: Some(thread),
        }
    }

    /// Enqueues a job for asynchronous execution on the worker thread.
    pub fn submit(&self, job: J) {
        let (mu, cv) = &*self.state;
        mu.lock().unwrap().jobs.push_back(job);
        cv.notify_one();
    }

    /// Non-blocking pop of the oldest completed result, if any.
    pub fn try_recv(&self) -> Option<R> {
        self.state.0.lock().unwrap().done.pop_front()
    }

    /// Blocks until a completed result arrives or the worker shuts down.
    pub fn recv(&self) -> Option<R> {
        let (mu, cv) = &*self.state;
        let mut g = mu.lock().unwrap();
        while g.done.is_empty() && !g.shutdown {
            g = cv.wait(g).unwrap();
        }
        g.done.pop_front()
    }
}

impl<J, R> Drop for AsyncVisionWorker<J, R> {
    fn drop(&mut self) {
        {
            let (mu, cv) = &*self.state;
            mu.lock().unwrap().shutdown = true;
            cv.notify_all();
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

/// Default engine-side vision row cache budget (MiB) shared across Tier-1 VLM engines.
pub const DEFAULT_VISION_ROWS_MIB: usize = 256;

/// Unified CLI/config struct for engine-side vision row caching (`--vision-rows-mib`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionCacheConfig {
    /// Host LRU row-cache cap in MiB (`0` disables caching completely).
    pub row_cache_mib: usize,
}

impl Default for VisionCacheConfig {
    fn default() -> Self {
        Self {
            row_cache_mib: DEFAULT_VISION_ROWS_MIB,
        }
    }
}

impl VisionCacheConfig {
    /// Reads optional `TALUS_VISION_ROWS_MIB` over the default budget (`256 MiB`).
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Some(v) = std::env::var("TALUS_VISION_ROWS_MIB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            cfg.row_cache_mib = v;
        }
        cfg
    }

    #[inline]
    pub fn row_cache_bytes(&self) -> usize {
        self.row_cache_mib.saturating_mul(1 << 20)
    }

    /// Serializes canonical CLI flags matching [`parse_vision_cache_arg`].
    pub fn to_cli_args(&self) -> Vec<String> {
        vec![
            "--vision-rows-mib".to_string(),
            self.row_cache_mib.to_string(),
        ]
    }
}

/// Attempts to parse `--vision-rows-mib <MiB>` at `args[*idx]`.
pub fn parse_vision_cache_arg(
    engine_tag: &str,
    args: &[String],
    idx: &mut usize,
    cfg: &mut VisionCacheConfig,
) -> Result<bool, String> {
    if args[*idx] != "--vision-rows-mib" {
        return Ok(false);
    }
    let next = *idx + 1;
    if next >= args.len() {
        return Err(format!("{engine_tag}: missing value for --vision-rows-mib"));
    }
    *idx = next;
    cfg.row_cache_mib = args[next]
        .trim()
        .parse::<usize>()
        .map_err(|_| format!("{engine_tag}: invalid --vision-rows-mib '{}'", args[next]))?;
    Ok(true)
}

/// A cached vision-tower row buffer whose resident byte size the cache accounts for.
pub trait RowBuf {
    /// Resident bytes this row buffer contributes to the cache's `bytes` total.
    fn byte_len(&self) -> usize;
}

impl RowBuf for Vec<f32> {
    #[inline]
    fn byte_len(&self) -> usize {
        self.len() * std::mem::size_of::<f32>()
    }
}

impl<T: RowBuf> RowBuf for Arc<T> {
    #[inline]
    fn byte_len(&self) -> usize {
        (**self).byte_len()
    }
}

struct LruEntry<V> {
    seq: u64,
    value: V,
}

/// Byte-accounted host LRU cache of vision-tower embedding rows, keyed by picture key.
///
/// Tracks resident `bytes` against a fixed `cap`, cumulative `hits`, and optional pressure
/// `floor_bytes`, and exposes [`Self::trim_to`] for `ShedClass::VisionCache` / `SHRINK`.
///
/// Eviction is LRU by access sequence; [`Self::put`] keeps at least the newest inserted entry
/// (unless `cap == 0`, which disables caching completely). [`Self::trim_to`] may empty the cache
/// down to `0` bytes under memory pressure.
pub struct LruRowCache<K, V> {
    held: HashMap<K, LruEntry<V>>,
    cap: usize,
    bytes: usize,
    seq: u64,
    hits: u64,
    floor_bytes: u64,
}

impl<K, V> LruRowCache<K, V>
where
    K: Hash + Eq + Clone,
    V: RowBuf,
{
    /// Creates an empty cache retaining up to `cap_bytes` of row data (`0` disables caching).
    pub fn new(cap_bytes: usize) -> Self {
        Self {
            held: HashMap::new(),
            cap: cap_bytes,
            bytes: 0,
            seq: 0,
            hits: 0,
            floor_bytes: 0,
        }
    }

    /// Records the pressure-floor claim (bytes) the loaded tower causes, for `VROW` reporting.
    pub fn set_floor_bytes(&mut self, floor_bytes: u64) {
        self.floor_bytes = floor_bytes;
    }

    #[inline]
    pub fn cap(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn entries(&self) -> usize {
        self.held.len()
    }

    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub fn floor_bytes(&self) -> u64 {
        self.floor_bytes
    }

    /// Whether this cache is wired for `VROW` reporting (nonzero cap or nonzero floor claim).
    #[inline]
    pub fn wired(&self) -> bool {
        self.cap > 0 || self.floor_bytes > 0
    }

    /// Returns the row buffer for `key`, marking it most-recently-used and counting a hit.
    pub fn get<Q>(&mut self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.cap == 0 {
            return None;
        }
        let e = self.held.get_mut(key)?;
        self.seq = self.seq.wrapping_add(1);
        e.seq = self.seq;
        self.hits = self.hits.wrapping_add(1);
        Some(&e.value)
    }

    /// Returns the row buffer for `key` without touching recency or the hit counter.
    pub fn peek<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.cap == 0 {
            return None;
        }
        self.held.get(key).map(|e| &e.value)
    }

    /// Inserts `value` under `key`, evicting least-recently-used entries until `bytes <= cap`.
    /// Zero-byte values and `cap == 0` are ignored. Replacing an existing key updates byte count.
    pub fn put(&mut self, key: K, value: V) {
        if self.cap == 0 {
            return;
        }
        let add = value.byte_len();
        if add == 0 {
            return;
        }
        if let Some(old) = self.held.remove(&key) {
            self.bytes = self.bytes.saturating_sub(old.value.byte_len());
        }
        self.bytes = self.bytes.saturating_add(add);
        self.seq = self.seq.wrapping_add(1);
        self.held.insert(
            key,
            LruEntry {
                seq: self.seq,
                value,
            },
        );
        while self.bytes > self.cap && self.held.len() > 1 {
            let Some(victim) = self
                .held
                .iter()
                .min_by_key(|(_, e)| e.seq)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(old) = self.held.remove(&victim) {
                self.bytes = self.bytes.saturating_sub(old.value.byte_len());
            }
        }
    }

    /// Removes and returns the entry for `key`, releasing its bytes.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if let Some(old) = self.held.remove(key) {
            self.bytes = self.bytes.saturating_sub(old.value.byte_len());
            return Some(old.value);
        }
        None
    }

    /// Drops every cached row and returns the bytes released. Cumulative `hits` are retained.
    pub fn clear(&mut self) -> usize {
        let freed = self.bytes;
        self.held.clear();
        self.bytes = 0;
        freed
    }

    /// Evicts least-recently-used entries until resident `bytes <= target_bytes`, returning bytes freed.
    /// Unlike [`Self::put`], `trim_to(0)` empties the cache completely under memory pressure.
    pub fn trim_to(&mut self, target_bytes: usize) -> usize {
        let before = self.bytes;
        while self.bytes > target_bytes && !self.held.is_empty() {
            let Some(victim) = self
                .held
                .iter()
                .min_by_key(|(_, e)| e.seq)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(old) = self.held.remove(&victim) {
                self.bytes = self.bytes.saturating_sub(old.value.byte_len());
            }
        }
        before.saturating_sub(self.bytes)
    }

    /// Reclaims at least `target_bytes` by evicting least-recently-used entries, returning bytes
    /// freed. Passing `0` empties the cache completely (matching `SHRINK 0 vision_cache`).
    pub fn reclaim_bytes(&mut self, target_bytes: usize) -> usize {
        if target_bytes == 0 {
            return self.clear();
        }
        let keep = self.bytes.saturating_sub(target_bytes);
        self.trim_to(keep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_worker_fifo_async_and_inline_reply() {
        let w: AsyncVisionWorker<i32, i32> = AsyncVisionWorker::spawn(
            "test-vw",
            || {},
            |x| if x >= 0 { Some(x * 2) } else { None },
        );
        w.submit(3);
        w.submit(-1);
        w.submit(5);
        assert_eq!(w.recv(), Some(6));
        assert_eq!(w.recv(), Some(10));
        assert_eq!(w.try_recv(), None);
    }

    fn rows(n: usize) -> Vec<f32> {
        vec![1.0f32; n]
    }

    #[test]
    fn lru_row_cache_zero_cap_disables_storage() {
        let mut c: LruRowCache<u64, Vec<f32>> = LruRowCache::new(0);
        c.put(1, rows(64));
        assert_eq!(c.entries(), 0);
        assert_eq!(c.bytes(), 0);
        assert_eq!(c.get(&1), None);
        assert_eq!(c.peek(&1), None);
    }

    #[test]
    fn lru_row_cache_evicts_least_recently_used_over_cap() {
        let mut c: LruRowCache<u64, Vec<f32>> = LruRowCache::new(2 * 64 * 4);
        c.put(1, rows(64));
        c.put(2, rows(64));
        assert!(c.get(&1).is_some());
        c.put(3, rows(64));
        assert_eq!(c.entries(), 2);
        assert_eq!(c.bytes(), 2 * 64 * 4);
        assert!(c.peek(&2).is_none());
        assert!(c.peek(&1).is_some());
        assert!(c.peek(&3).is_some());
        assert_eq!(c.hits(), 1);
    }

    #[test]
    fn lru_row_cache_keeps_last_entry_even_over_cap() {
        let mut c: LruRowCache<u64, Vec<f32>> = LruRowCache::new(4);
        c.put(1, rows(64));
        assert_eq!(c.entries(), 1);
        assert_eq!(c.bytes(), 64 * 4);
    }

    #[test]
    fn lru_row_cache_replace_releases_old_bytes() {
        let mut c: LruRowCache<u64, Vec<f32>> = LruRowCache::new(1024);
        c.put(7, rows(64));
        assert_eq!(c.bytes(), 64 * 4);
        c.put(7, rows(32));
        assert_eq!(c.entries(), 1);
        assert_eq!(c.bytes(), 32 * 4);
    }

    #[test]
    fn lru_row_cache_zero_byte_value_is_ignored() {
        let mut c: LruRowCache<u64, Vec<f32>> = LruRowCache::new(1024);
        c.put(1, rows(0));
        assert_eq!(c.entries(), 0);
        assert_eq!(c.bytes(), 0);
    }

    #[test]
    fn lru_row_cache_clear_and_trim_to_preserve_hits() {
        let mut c: LruRowCache<u64, Vec<f32>> = LruRowCache::new(1024);
        for k in 0..4u64 {
            c.put(k, rows(64));
        }
        assert!(c.get(&0).is_some()); // 0 is now MRU, 1 is LRU
        let freed = c.trim_to(2 * 64 * 4);
        assert_eq!(freed, 2 * 64 * 4);
        assert!(c.peek(&1).is_none());
        assert!(c.peek(&2).is_none());
        assert!(c.peek(&0).is_some());
        assert!(c.peek(&3).is_some());
        assert_eq!(c.trim_to(0), 2 * 64 * 4);
        assert_eq!(c.entries(), 0);
        assert_eq!(c.bytes(), 0);
        assert_eq!(c.hits(), 1);
    }

    #[test]
    fn vision_cache_config_parses_and_round_trips() {
        let mut cfg = VisionCacheConfig::default();
        assert_eq!(cfg.row_cache_mib, DEFAULT_VISION_ROWS_MIB);
        let raw = vec![
            "--model".to_string(),
            "--vision-rows-mib".to_string(),
            "128".to_string(),
        ];
        let mut i = 0;
        assert!(!parse_vision_cache_arg("t", &raw, &mut i, &mut cfg).unwrap());
        i = 1;
        assert!(parse_vision_cache_arg("t", &raw, &mut i, &mut cfg).unwrap());
        assert_eq!(i, 2);
        assert_eq!(cfg.row_cache_mib, 128);
        assert_eq!(cfg.row_cache_bytes(), 128 << 20);
        let mut cfg2 = VisionCacheConfig::default();
        let ser = cfg.to_cli_args();
        let mut j = 0;
        assert!(parse_vision_cache_arg("t", &ser, &mut j, &mut cfg2).unwrap());
        assert_eq!(cfg, cfg2);
        assert!(
            parse_vision_cache_arg("t", &["--vision-rows-mib".to_string()], &mut 0, &mut cfg2)
                .is_err()
        );
    }

    #[test]
    fn lru_row_cache_reclaim_bytes_zero_clears_all() {
        let mut c: LruRowCache<u64, Vec<f32>> = LruRowCache::new(1024);
        c.put(1, rows(64)); // 256 B
        c.put(2, rows(64)); // 256 B
        c.put(3, rows(64)); // 256 B
        assert_eq!(c.reclaim_bytes(256), 256);
        assert!(c.peek(&1).is_none());
        assert_eq!(c.bytes(), 512);
        // 0 means "reclaim everything", matching SHRINK 0 vision_cache.
        assert_eq!(c.reclaim_bytes(0), 512);
        assert_eq!(c.entries(), 0);
        assert_eq!(c.bytes(), 0);
    }

    #[test]
    fn lru_row_cache_borrowed_str_lookup_and_arc_row_buf() {
        let mut c: LruRowCache<String, Arc<Vec<f32>>> = LruRowCache::new(1024);
        c.put("pic".to_string(), Arc::new(rows(64)));
        assert_eq!(c.bytes(), 64 * 4);
        // Zero-allocation &str lookup via Borrow<str>.
        assert!(c.get("pic").is_some());
        assert!(c.peek("pic").is_some());
        assert!(c.remove("pic").is_some());
        assert_eq!(c.bytes(), 0);
    }

    #[test]
    fn lru_row_cache_floor_and_wired_reporting() {
        let mut c: LruRowCache<u64, Vec<f32>> = LruRowCache::new(0);
        assert!(!c.wired());
        c.set_floor_bytes(1_700_000_000);
        assert_eq!(c.floor_bytes(), 1_700_000_000);
        assert!(c.wired());
    }
}
