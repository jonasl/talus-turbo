//! Shared LRU conversation parking cache with byte/slot budgets, pinning, and RAM-floor admission.
//!
//! Consolidates the parking policy previously split between `qwen4exp/conv_state.rs`,
//! `src/core/conversation_state.cpp`, and `nemochonk/engine.rs` (`Vec<ParkedConversation>`),
//! and provides real conversation parking for `gemma4` as well.

use talus_mem::probe::conversation_memory_admit;

/// Configuration governing a [`ConversationCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvCacheConfig {
    /// Maximum aggregate payload bytes held in host RAM (`0` disables parking).
    pub max_bytes: usize,
    /// Maximum number of parked conversations (`0` = unlimited by slot count).
    pub max_slots: usize,
    /// Minimum token length worth parking.
    pub min_tokens: usize,
    /// Physical RAM floor (bytes) that must remain free after admitting a parked snapshot.
    pub min_free_bytes: u64,
}

impl Default for ConvCacheConfig {
    fn default() -> Self {
        Self {
            max_bytes: 0,
            max_slots: 4,
            min_tokens: 256,
            min_free_bytes: 2560 << 20, // 2.5 GiB floor matching qwen4exp default
        }
    }
}

/// One parked conversation entry storing token prefix, optional image keys, and an opaque payload `P`.
#[derive(Debug, Clone)]
pub struct ParkedEntry<P> {
    pub tokens: Vec<i32>,
    pub img_keys: Vec<String>,
    pub payload: P,
    pub payload_bytes: usize,
    pub pinned: bool,
    pub last_used: u64,
}

impl<P> ParkedEntry<P> {
    /// Approximate host-RAM footprint (tokens + image keys + opaque payload).
    pub fn total_bytes(&self) -> usize {
        self.tokens
            .len()
            .saturating_mul(std::mem::size_of::<i32>())
            .saturating_add(self.img_keys.iter().map(String::len).sum::<usize>())
            .saturating_add(self.payload_bytes)
    }
}

/// Longest-prefix match returned by [`ConversationCache::find_best_prefix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixMatch {
    /// Index inside the cache vector.
    pub index: usize,
    /// Number of matching leading tokens.
    pub matched_tokens: usize,
}

/// Outcome of [`ConversationCache::insert_with_admission`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmitOutcome {
    /// Entry inserted (or replaced duplicate), reporting how many older entries were evicted.
    Inserted { evicted: usize },
    /// Skipped because parking is disabled, prompt is shorter than `min_tokens`, or entry exceeds `max_bytes`.
    SkippedPolicy,
    /// Refused because physical RAM headroom would fall below `min_free_bytes` even after evicting unpinned entries.
    SkippedMemory { evicted: usize },
}

/// Generic LRU parked-conversation store enforcing byte cap, slot cap, pinning, and physical RAM admission.
#[derive(Debug, Clone)]
pub struct ConversationCache<P> {
    cfg: ConvCacheConfig,
    entries: Vec<ParkedEntry<P>>,
    bytes: usize,
    clock: u64,
    evictions: u64,
    dirty: bool,
}

impl<P> ConversationCache<P> {
    /// Creates a new cache governed by `cfg`.
    pub fn new(cfg: ConvCacheConfig) -> Self {
        Self {
            cfg,
            entries: Vec::new(),
            bytes: 0,
            clock: 0,
            evictions: 0,
            dirty: false,
        }
    }

    /// Returns the active cache configuration.
    #[inline]
    pub fn config(&self) -> &ConvCacheConfig {
        &self.cfg
    }

    /// True if parking is enabled (`max_bytes > 0`).
    #[inline]
    pub fn enabled(&self) -> bool {
        self.cfg.max_bytes > 0
    }

    /// Number of currently parked conversations.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if no conversations are parked.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total host-RAM bytes accounted across all parked entries.
    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Total number of LRU evictions performed since creation.
    #[inline]
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Returns `true` and clears the dirty flag if cache bytes changed since the last query.
    #[inline]
    pub fn take_dirty(&mut self) -> bool {
        std::mem::take(&mut self.dirty)
    }

    /// Read-only view of all parked entries.
    #[inline]
    pub fn entries(&self) -> &[ParkedEntry<P>] {
        &self.entries
    }

    /// Checks whether a conversation of `n_tokens` and `bytes` is eligible for parking (ignoring live RAM probe).
    pub fn eligible(&self, n_tokens: usize, bytes: usize) -> bool {
        self.enabled() && n_tokens >= self.cfg.min_tokens && bytes <= self.cfg.max_bytes
    }

    /// Finds the parked entry with the longest matching prefix of `prompt` (matching `img_keys` if provided).
    ///
    /// `boundary_ok(prefix_len)` lets callers prevent splitting inside multi-token spans (e.g. `[IMG]` runs).
    pub fn find_best_prefix(
        &self,
        prompt: &[i32],
        img_keys: Option<&[String]>,
        mut boundary_ok: impl FnMut(usize) -> bool,
    ) -> Option<PrefixMatch> {
        let mut best: Option<PrefixMatch> = None;
        for (index, entry) in self.entries.iter().enumerate() {
            let max_cmp = entry.tokens.len().min(prompt.len());
            if max_cmp == 0 {
                continue;
            }
            if entry.tokens.len() > prompt.len() {
                continue;
            }
            let mut lcp = entry
                .tokens
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count();
            // For exact parked state restore, the full parked sequence must match the prompt prefix.
            if lcp != entry.tokens.len() {
                continue;
            }
            if let Some(keys) = img_keys {
                if !keys.starts_with(&entry.img_keys) {
                    continue;
                }
            }
            while lcp > 0 && !boundary_ok(lcp) {
                lcp -= 1;
            }
            if lcp == 0 || lcp != entry.tokens.len() {
                continue;
            }
            if best.is_none_or(|b| lcp > b.matched_tokens) {
                best = Some(PrefixMatch {
                    index,
                    matched_tokens: lcp,
                });
            }
        }
        best
    }

    /// Marks `index` as most recently used and returns a reference to its entry.
    pub fn touch(&mut self, index: usize) -> Option<&ParkedEntry<P>> {
        let e = self.entries.get_mut(index)?;
        self.clock = self.clock.wrapping_add(1);
        e.last_used = self.clock;
        Some(e)
    }

    /// Removes and returns the parked entry at `index` (e.g. when restoring it into an active slot).
    pub fn take(&mut self, index: usize) -> Option<ParkedEntry<P>> {
        if index >= self.entries.len() {
            return None;
        }
        let e = self.entries.remove(index);
        self.bytes = self.bytes.saturating_sub(e.total_bytes());
        self.dirty = true;
        Some(e)
    }

    /// Sets `pinned` on any parked entry matching `tokens` + `img_keys`; returns count updated.
    pub fn set_pinned(&mut self, tokens: &[i32], img_keys: &[String], pinned: bool) -> usize {
        let mut n = 0usize;
        for e in &mut self.entries {
            if e.tokens == tokens && e.img_keys == img_keys {
                e.pinned = pinned;
                n += 1;
            }
        }
        n
    }

    /// Evicts the least recently used unpinned entry, returning `true` if one was removed.
    pub fn evict_oldest(&mut self) -> bool {
        let victim = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.pinned)
            .min_by_key(|(_, e)| e.last_used)
            .map(|(i, _)| i);
        let Some(i) = victim else {
            return false;
        };
        let removed = self.entries.remove(i);
        self.bytes = self.bytes.saturating_sub(removed.total_bytes());
        self.evictions += 1;
        self.dirty = true;
        true
    }

    /// Evicts oldest unpinned entries until at least `target_bytes` have been freed
    /// (`target_bytes == 0` evicts every unpinned entry). Pinned entries are never touched.
    /// Returns the exact bytes freed.
    pub fn evict_unpinned_bytes(&mut self, target_bytes: usize) -> usize {
        let before = self.bytes;
        while target_bytes == 0 || before.saturating_sub(self.bytes) < target_bytes {
            if !self.evict_oldest() {
                break;
            }
        }
        before.saturating_sub(self.bytes)
    }

    /// Drops all parked entries (pinned and unpinned) and returns the bytes freed.
    pub fn clear(&mut self) -> usize {
        let freed = self.bytes;
        if !self.entries.is_empty() {
            self.entries.clear();
            self.bytes = 0;
            self.dirty = true;
        }
        freed
    }

    /// Inserts `entry`, deduplicating exact `(tokens, img_keys)` matches, enforcing `max_bytes`,
    /// `max_slots`, and physical RAM admission (`mem_available_bytes` + `cfg.min_free_bytes`).
    ///
    /// Pass `mem_available_bytes = Some(bytes)` from `talus_mem::probe::conversation_mem_available`
    /// (or `None` to fail closed). Pass `bypass_ram_check = true` only in deterministic unit tests.
    pub fn insert_with_admission(
        &mut self,
        mut entry: ParkedEntry<P>,
        mut mem_available_bytes: Option<u64>,
        bypass_ram_check: bool,
    ) -> AdmitOutcome {
        let incoming = entry.total_bytes();
        if !self.eligible(entry.tokens.len(), incoming) {
            return AdmitOutcome::SkippedPolicy;
        }

        // Replace duplicate `(tokens, img_keys)` entries first and reclaim their bytes.
        let mut reclaimed_dup = 0usize;
        self.entries.retain(|e| {
            if e.tokens == entry.tokens && e.img_keys == entry.img_keys {
                reclaimed_dup = reclaimed_dup.saturating_add(e.total_bytes());
                false
            } else {
                true
            }
        });
        if reclaimed_dup > 0 {
            self.bytes = self.bytes.saturating_sub(reclaimed_dup);
            if let Some(avail) = mem_available_bytes.as_mut() {
                *avail = avail.saturating_add(reclaimed_dup as u64);
            }
            self.dirty = true;
        }

        let mut evicted = 0usize;

        // Enforce byte and slot caps by evicting LRU unpinned entries.
        while self.bytes.saturating_add(incoming) > self.cfg.max_bytes
            || (self.cfg.max_slots > 0 && self.entries.len() >= self.cfg.max_slots)
        {
            let before = self.bytes;
            if !self.evict_oldest() {
                return AdmitOutcome::SkippedMemory { evicted };
            }
            evicted += 1;
            let freed = before.saturating_sub(self.bytes) as u64;
            if let Some(avail) = mem_available_bytes.as_mut() {
                *avail = avail.saturating_add(freed);
            }
        }

        // Enforce physical RAM floor via talus-mem's shared admission check.
        if !bypass_ram_check {
            while !conversation_memory_admit(
                mem_available_bytes.map(|v| v as usize),
                incoming,
                self.cfg.min_free_bytes as usize,
            ) {
                let before = self.bytes;
                if !self.evict_oldest() {
                    return AdmitOutcome::SkippedMemory { evicted };
                }
                evicted += 1;
                let freed = before.saturating_sub(self.bytes) as u64;
                if let Some(avail) = mem_available_bytes.as_mut() {
                    *avail = avail.saturating_add(freed);
                }
            }
        }

        self.clock = self.clock.wrapping_add(1);
        entry.last_used = self.clock;
        self.bytes = self.bytes.saturating_add(incoming);
        self.entries.push(entry);
        self.dirty = true;
        AdmitOutcome::Inserted { evicted }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn mk_entry(tokens: Vec<i32>, payload_bytes: usize, pinned: bool) -> ParkedEntry<Vec<u8>> {
        ParkedEntry {
            tokens,
            img_keys: Vec::new(),
            payload: vec![0u8; payload_bytes],
            payload_bytes,
            pinned,
            last_used: 0,
        }
    }

    #[test]
    fn lru_byte_slot_caps_pinning_and_ram_admission() {
        let mut cache = ConversationCache::new(ConvCacheConfig {
            max_bytes: 2048,
            max_slots: 2,
            min_tokens: 2,
            min_free_bytes: 4096,
        });

        // Below min_tokens: skipped
        assert_eq!(
            cache.insert_with_admission(mk_entry(vec![1], 64, false), Some(10_000), false),
            AdmitOutcome::SkippedPolicy
        );

        // Insert pinned entry A and unpinned entry B
        assert_eq!(
            cache.insert_with_admission(mk_entry(vec![1, 2], 512, true), Some(10_000), false),
            AdmitOutcome::Inserted { evicted: 0 }
        );
        assert_eq!(
            cache.insert_with_admission(mk_entry(vec![3, 4], 512, false), Some(10_000), false),
            AdmitOutcome::Inserted { evicted: 0 }
        );
        assert_eq!(cache.len(), 2);

        // Inserting C triggers slot-cap eviction; pinned A must survive, unpinned B leaves.
        assert_eq!(
            cache.insert_with_admission(mk_entry(vec![5, 6], 512, false), Some(10_000), false),
            AdmitOutcome::Inserted { evicted: 1 }
        );
        assert_eq!(cache.evictions(), 1);
        assert!(cache
            .find_best_prefix(&[1, 2, 99], None, |_| true)
            .is_some());
        assert!(cache
            .find_best_prefix(&[3, 4, 99], None, |_| true)
            .is_none());

        // Tight physical RAM: evicts C (unpinned, +520 B), leaving 4520 B which is still short of
        // incoming (520 B) + floor (4096 B) = 4616 B, and pinned A cannot be evicted.
        let out = cache.insert_with_admission(mk_entry(vec![7, 8], 512, false), Some(4000), false);
        assert_eq!(out, AdmitOutcome::SkippedMemory { evicted: 1 });
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.entries()[0].tokens, vec![1, 2]);
    }

    #[test]
    fn dedup_and_prefix_matching() {
        let mut cache = ConversationCache::new(ConvCacheConfig {
            max_bytes: 4096,
            max_slots: 8,
            min_tokens: 2,
            min_free_bytes: 0,
        });
        cache.insert_with_admission(mk_entry(vec![10, 20], 100, false), Some(1 << 20), true);
        cache.insert_with_admission(mk_entry(vec![10, 20], 120, false), Some(1 << 20), true);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.entries()[0].payload_bytes, 120);

        cache.insert_with_admission(
            mk_entry(vec![10, 20, 30, 40], 100, false),
            Some(1 << 20),
            true,
        );
        let m = cache
            .find_best_prefix(&[10, 20, 30, 40, 50], None, |_| true)
            .expect("match");
        assert_eq!(m.matched_tokens, 4);
        let taken = cache.take(m.index).expect("take");
        assert_eq!(taken.tokens, vec![10, 20, 30, 40]);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn bench_conv_cache_lru_churn() {
        let mut cache = ConversationCache::new(ConvCacheConfig {
            max_bytes: 64 * 1024,
            max_slots: 32,
            min_tokens: 4,
            min_free_bytes: 0,
        });
        let iters = 5_000usize;
        let t0 = Instant::now();
        for i in 0..iters {
            let entry = ParkedEntry {
                tokens: vec![1, 2, 3, i as i32],
                img_keys: Vec::new(),
                payload: (),
                payload_bytes: 1024,
                pinned: false,
                last_used: 0,
            };
            let _ = cache.insert_with_admission(entry, None, true);
        }
        let elapsed = t0.elapsed();
        eprintln!(
            "microbench ConversationCache LRU churn: {iters} inserts in {:.2} ms ({:.0} ops/s, evictions={})",
            elapsed.as_secs_f64() * 1000.0,
            iters as f64 / elapsed.as_secs_f64().max(1e-9),
            cache.evictions()
        );
    }

    #[test]
    fn evict_unpinned_bytes_respects_pins_and_target() {
        let mut cache = ConversationCache::new(ConvCacheConfig {
            max_bytes: 1 << 20,
            max_slots: 8,
            min_tokens: 1,
            min_free_bytes: 0,
        });
        cache.insert_with_admission(mk_entry(vec![1], 100, true), None, true);
        cache.insert_with_admission(mk_entry(vec![2], 100, false), None, true);
        cache.insert_with_admission(mk_entry(vec![3], 100, false), None, true);
        // Free at least 100 bytes: drops only oldest unpinned ([2]), keeps [3] and pinned [1].
        let f1 = cache.evict_unpinned_bytes(100);
        assert!(f1 >= 100);
        assert_eq!(cache.len(), 2);
        // target=0 drops all remaining unpinned ([3]), keeps pinned [1].
        let f2 = cache.evict_unpinned_bytes(0);
        assert!(f2 >= 100);
        assert_eq!(cache.len(), 1);
        assert!(cache.entries()[0].pinned);
    }
}
