//! Shared MoE expert-cache arena (`ExpertCacheArena`), lifted from `qwen4exp/weights/cache.rs`
//! and extended with true `VmmRange`-backed physical eviction on Strix Halo unified memory.
//!
//! - **Default (`open` / `open_sized`)**: monolithic `hipMalloc` arena preserving exact baseline
//!   behavior (`evict_coldest` is a truthful no-op returning 0 bytes because a monolithic allocation
//!   cannot return physical pages to the OS).
//! - **VMM-backed (`open_vmm`)**: reserves one contiguous virtual address range via
//!   [`talus_hip::vmm::VmmRange`] (2 MiB granularity chunks on `gfx1151`) so `self.base` never
//!   moves and captured HIP graphs stay valid. Chunks map on demand in [`Self::ensure_slot_mapped`]
//!   and [`Self::evict_coldest`] genuinely unmaps cold, unpinned 2 MiB VMM chunks via
//!   `hipMemUnmap` + `hipMemRelease`, returning exact freed physical bytes for `ShedClass::ExpertCache`.

#![allow(clippy::missing_safety_doc)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::CStr;
use std::fs::File;
use std::io::Read;
use std::os::raw::{c_int, c_void};
use std::sync::Mutex;

use talus_hip::vmm::{VmmChunk, VmmRange};

/// `strata::core::kNotResident`.
pub const NOT_RESIDENT: i32 = -1;

/// `strata::core::read_expert_profile`: `STRP`, `version n_layers n_expert slots n_ranked` (u32),
/// then `n_ranked` `(layer, expert)` u16 pairs ranked hottest first. Returns `(ranked, slots)`.
pub fn read_expert_profile(
    path: &str,
    n_layers: i64,
    n_expert: i64,
) -> Result<(Vec<(i32, i32)>, i64), String> {
    let mut f = File::open(path).map_err(|_| format!("read_expert_profile: cannot open {path}"))?;
    let mut head = [0u8; 24];
    if f.read_exact(&mut head).is_err() {
        return Err(format!(
            "read_expert_profile: {path} is too short to hold a header"
        ));
    }
    if &head[0..4] != b"STRP" {
        return Err(format!(
            "read_expert_profile: {path} does not start with STRP"
        ));
    }
    let u = |i: usize| {
        u32::from_le_bytes([
            head[4 + i * 4],
            head[5 + i * 4],
            head[6 + i * 4],
            head[7 + i * 4],
        ])
    };
    let (version, nl, ne, want, n_ranked) = (u(0), u(1), u(2), u(3), u(4));
    if version != 1 {
        return Err(format!(
            "read_expert_profile: {path} is a version {version} profile but this engine reads version 1 - it was \
             written by a different release's tools/make_profile.py or --expert-profile-save"
        ));
    }
    if nl as i64 != n_layers || ne as i64 != n_expert {
        return Err(format!(
            "read_expert_profile: {path} is {nl}x{ne} but this model is {n_layers}x{n_expert} - it is a profile for a \
             different artifact"
        ));
    }
    if n_ranked > want {
        return Err("read_expert_profile: the header claims more ranked pairs than slots".into());
    }
    let mut raw = vec![0u8; n_ranked as usize * 4];
    if n_ranked > 0 && f.read_exact(&mut raw).is_err() {
        return Err("read_expert_profile: the ranked list is truncated".into());
    }
    let mut ranked = Vec::with_capacity(n_ranked as usize);
    for i in 0..n_ranked as usize {
        let l = u16::from_le_bytes([raw[i * 4], raw[i * 4 + 1]]) as i32;
        let e = u16::from_le_bytes([raw[i * 4 + 2], raw[i * 4 + 3]]) as i32;
        if l as i64 >= n_layers || e as i64 >= n_expert {
            return Err(format!(
                "read_expert_profile: pair {i} is (layer {l}, expert {e}), out of range"
            ));
        }
        ranked.push((l, e));
    }
    Ok((ranked, want as i64))
}

pub fn meminfo_kb(key: &str) -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let mut t = rest.split_ascii_whitespace();
            let v: u64 = t.next()?.parse().ok()?;
            if t.next()? == "kB" {
                return Some(v);
            }
        }
    }
    None
}

/// `STRATA_UMA_HEADROOM_GIB` (0..1024, default 6), read once.
pub fn uma_headroom_gib() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("STRATA_UMA_HEADROOM_GIB") {
        Err(_) => 6,
        Ok(h) => match h.parse::<i64>() {
            Ok(v) if (0..=1024).contains(&v) => v as u64,
            _ => {
                eprintln!(
                    "talus: STRATA_UMA_HEADROOM_GIB={h} is not a whole number of GiB (0-1024): using 6"
                );
                6
            }
        },
    })
}

/// Whether the current device is an APU (unified memory), cached per device.
pub fn device_integrated() -> bool {
    static CACHE: Mutex<[u8; 64]> = Mutex::new([0u8; 64]);
    let mut dev: c_int = 0;
    if unsafe { hip_sys::hipGetDevice(&mut dev) } != hip_sys::hipSuccess || !(0..64).contains(&dev)
    {
        return false;
    }
    let mut c = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if c[dev as usize] == 0 {
        let mut v: c_int = 0;
        let ok = unsafe {
            hip_sys::hipDeviceGetAttribute(
                &mut v,
                hip_sys::hipDeviceAttribute_t::hipDeviceAttributeIntegrated,
                dev,
            )
        } == hip_sys::hipSuccess;
        c[dev as usize] = if ok && v != 0 { 1 } else { 2 };
    }
    c[dev as usize] == 1
}

/// `strata::core::device_free_bytes`: `hipMemGetInfo`'s free figure, or on an APU MemAvailable less
/// the UMA headroom when that is larger.
pub fn device_free_bytes() -> u64 {
    let (mut free_b, mut total_b) = (0usize, 0usize);
    unsafe {
        let _ = hip_sys::hipMemGetInfo(&mut free_b, &mut total_b);
    }
    let mut free_b = free_b as u64;
    if device_integrated() {
        if let Some(kb) = meminfo_kb("MemAvailable:") {
            let head = uma_headroom_gib() << 30;
            let avail = kb << 10;
            if avail > head && avail - head > free_b {
                free_b = avail - head;
            }
        }
    }
    free_b
}

#[inline]
pub fn round256(b: u64) -> u64 {
    b.div_ceil(256) * 256
}

/// Physical reclamation summary returned by [`ExpertCacheArena::evict_coldest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvictReport {
    /// Expert slots transitioned back to [`NOT_RESIDENT`].
    pub slots: usize,
    /// Exact physical VMM bytes unmapped and returned to the OS (`0` on non-VMM arenas).
    pub bytes: u64,
    /// Number of 2 MiB VMM granularity chunks physically released.
    pub chunks_unmapped: usize,
}

/// MoE expert-cache arena supporting both eager monolithic `hipMalloc` and elastic `VmmRange`
/// physical chunk mapping/unmapping at a fixed virtual base address.
pub struct ExpertCacheArena {
    pub base: *mut u8,
    pub slots: i64,
    pub n_layers: i64,
    pub n_expert: i64,
    pub blob: i64,
    /// Sized slots: the `slots + 1` byte offsets (empty = uniform `blob` slots).
    pub off: Vec<u64>,
    pub residency: Vec<i32>,
    pub next_free: i64,
    pub fills: i64,
    pub admitted: i64,
    pub per_layer: bool,
    pub layer_next: Vec<i32>,
    staging: *mut u8,
    staging_bytes: usize,
    /// False once handed off externally.
    pub owned: bool,

    // --- VMM elastic backing & LRU eviction state ---
    vmm: Option<VmmRange>,
    chunk_gran: usize,
    /// Reference count per VMM granularity chunk: how many currently mapped slots overlap it.
    chunk_refs: Vec<i32>,
    /// Per physical slot index: whether its overlapping VMM chunks are currently refcounted/mapped.
    slot_mapped: Vec<bool>,
    /// Monotonic LRU touch stamps per `(layer, expert)` cell (0 = admitted, not yet refreshed).
    stamps: Vec<u64>,
    stamp_clock: u64,
    /// Per-layer active pin counts (pinned layers are never evicted).
    pins: Vec<i32>,
    /// Recycled uniform slots (only used for uniform, non-per-layer arenas).
    free_list: Vec<i32>,
    evict_enabled: bool,
}

unsafe impl Send for ExpertCacheArena {}

impl Drop for ExpertCacheArena {
    fn drop(&mut self) {
        self.close();
    }
}

impl ExpertCacheArena {
    pub fn empty() -> Self {
        Self {
            base: std::ptr::null_mut(),
            slots: 0,
            n_layers: 0,
            n_expert: 0,
            blob: 0,
            off: Vec::new(),
            residency: Vec::new(),
            next_free: 0,
            fills: 0,
            admitted: 0,
            per_layer: false,
            layer_next: Vec::new(),
            staging: std::ptr::null_mut(),
            staging_bytes: 0,
            owned: true,
            vmm: None,
            chunk_gran: 0,
            chunk_refs: Vec::new(),
            slot_mapped: Vec::new(),
            stamps: Vec::new(),
            stamp_clock: 0,
            pins: Vec::new(),
            free_list: Vec::new(),
            evict_enabled: false,
        }
    }

    pub fn close(&mut self) {
        unsafe {
            if !self.staging.is_null() {
                let _ = hip_sys::hipHostFree(self.staging.cast());
            }
            if self.vmm.is_none() && self.owned && !self.base.is_null() {
                let _ = hip_sys::hipFree(self.base.cast());
            }
        }
        // Dropping `vmm` unmaps and frees every mapped physical VMM chunk and releases VA space.
        self.vmm = None;
        self.chunk_gran = 0;
        self.chunk_refs.clear();
        self.slot_mapped.clear();
        self.staging = std::ptr::null_mut();
        self.staging_bytes = 0;
        self.base = std::ptr::null_mut();
        self.off.clear();
        self.residency.clear();
        self.slots = 0;
        self.blob = 0;
        self.next_free = 0;
        self.fills = 0;
        self.admitted = 0;
        self.layer_next.clear();
        self.stamps.clear();
        self.stamp_clock = 0;
        self.pins.clear();
        self.free_list.clear();
        self.evict_enabled = false;
    }

    fn ensure_staging(&mut self, bytes: usize) -> Result<(), String> {
        if bytes <= self.staging_bytes {
            return Ok(());
        }
        let mut p: *mut c_void = std::ptr::null_mut();
        let e = unsafe { hip_sys::hipHostMalloc(&mut p, bytes, hip_sys::hipHostMallocDefault) };
        if e != hip_sys::hipSuccess || p.is_null() {
            return Err("ExpertCache: HIP blocking staging allocation failed".into());
        }
        if !self.staging.is_null() {
            unsafe {
                let _ = hip_sys::hipHostFree(self.staging.cast());
            }
        }
        self.staging = p.cast();
        self.staging_bytes = bytes;
        Ok(())
    }

    /// Eager monolithic `hipMalloc` arena (`n_slots * blob_bytes`). Default non-evicting baseline.
    pub fn open(
        n_slots: i64,
        n_layers: i64,
        n_expert: i64,
        blob_bytes: i64,
    ) -> Result<Self, String> {
        if n_slots <= 0 {
            return Err("ExpertCache: n_slots must be positive".into());
        }
        if n_layers <= 0 || n_expert <= 0 || blob_bytes <= 0 {
            return Err(
                "ExpertCache: n_layers, n_expert and blob_bytes must all be positive".into(),
            );
        }
        let want = n_slots as u64 * blob_bytes as u64;
        let (mut fb, mut tb) = (0usize, 0usize);
        if unsafe { hip_sys::hipMemGetInfo(&mut fb, &mut tb) } == hip_sys::hipSuccess {
            let free_b = device_free_bytes();
            if free_b < want {
                return Err(format!(
                    "ExpertCache: {} slots x {} B = {:.2} GiB, but only {:.2} GiB of VRAM is free ({:.2} GiB of {:.2} GiB \
                     total). Lower --expert-cache.",
                    n_slots,
                    blob_bytes,
                    want as f64 / 1073741824.0,
                    free_b as f64 / 1073741824.0,
                    (tb as f64 - free_b as f64) / 1073741824.0,
                    tb as f64 / 1073741824.0
                ));
            }
        }
        let mut c = Self::empty();
        let mut p: *mut c_void = std::ptr::null_mut();
        if unsafe { hip_sys::hipMalloc(&mut p, want as usize) } != hip_sys::hipSuccess
            || p.is_null()
        {
            let msg = unsafe {
                let e = hip_sys::hipGetLastError();
                let s = hip_sys::hipGetErrorString(e);
                if s.is_null() {
                    "unknown".to_string()
                } else {
                    CStr::from_ptr(s).to_string_lossy().into_owned()
                }
            };
            return Err(format!(
                "ExpertCache: hipMalloc({:.2} GiB) failed: {msg}",
                want as f64 / 1073741824.0
            ));
        }
        c.base = p.cast();
        if unsafe { hip_sys::hipMemset(p, 0, want as usize) } != hip_sys::hipSuccess {
            return Err("ExpertCache: hipMemset of the slot arena failed".into());
        }
        c.residency = vec![NOT_RESIDENT; (n_layers * n_expert) as usize];
        c.stamps = vec![0; (n_layers * n_expert) as usize];
        c.pins = vec![0; n_layers.max(0) as usize];
        c.slots = n_slots;
        c.n_layers = n_layers;
        c.n_expert = n_expert;
        c.blob = blob_bytes;
        c.ensure_staging(c.blob as usize)?;
        c.reset_layer_next();
        Ok(c)
    }

    /// Elastic VMM-backed uniform arena: reserves a fixed virtual range via [`VmmRange`] whose
    /// physical 2 MiB chunks map on demand and genuinely unmap on [`Self::evict_coldest`].
    /// Falls back cleanly to [`Self::open`] if VMM is unavailable on the device.
    pub fn open_vmm(
        n_slots: i64,
        n_layers: i64,
        n_expert: i64,
        blob_bytes: i64,
    ) -> Result<Self, String> {
        let gran = talus_hip::vmm::granularity();
        if gran == 0 {
            return Self::open(n_slots, n_layers, n_expert, blob_bytes);
        }
        if n_slots <= 0 || n_layers <= 0 || n_expert <= 0 || blob_bytes <= 0 {
            return Err(
                "ExpertCache: n_slots, n_layers, n_expert and blob_bytes must all be positive"
                    .into(),
            );
        }
        let want = (n_slots as u64)
            .checked_mul(blob_bytes as u64)
            .ok_or("ExpertCache: VMM size overflow")?;
        let mut vmm = VmmRange::default();
        if !vmm.reserve(want as usize) {
            return Err(format!(
                "ExpertCache: VMM reserve({:.2} GiB) failed",
                want as f64 / 1073741824.0
            ));
        }
        let n_vmm_chunks = vmm.chunks() as usize;
        let mut c = Self::empty();
        c.base = vmm.base().cast();
        c.vmm = Some(vmm);
        c.chunk_gran = gran;
        c.chunk_refs = vec![0; n_vmm_chunks];
        c.slot_mapped = vec![false; n_slots as usize];
        c.residency = vec![NOT_RESIDENT; (n_layers * n_expert) as usize];
        c.stamps = vec![0; (n_layers * n_expert) as usize];
        c.pins = vec![0; n_layers as usize];
        c.slots = n_slots;
        c.n_layers = n_layers;
        c.n_expert = n_expert;
        c.blob = blob_bytes;
        c.evict_enabled = true;
        c.ensure_staging(c.blob as usize)?;
        c.reset_layer_next();
        Ok(c)
    }

    /// `ExpertCache::open_sized`: slots of the given sizes back to back, each rounded up to 256 B.
    pub fn open_sized(slot_bytes: &[i64], n_layers: i64, n_expert: i64) -> Result<Self, String> {
        if slot_bytes.is_empty() {
            return Err("ExpertCache: no slots".into());
        }
        let mut off = vec![0u64; slot_bytes.len() + 1];
        let mut mx = 0i64;
        for (i, &b) in slot_bytes.iter().enumerate() {
            off[i + 1] = off[i] + round256(b as u64);
            mx = mx.max(b);
        }
        let mut c = Self::open(*off.last().unwrap() as i64, n_layers, n_expert, 1)?;
        c.slots = slot_bytes.len() as i64;
        c.blob = mx;
        c.off = off;
        c.ensure_staging(c.blob as usize)?;
        c.reset_layer_next();
        Ok(c)
    }

    #[inline]
    pub fn is_vmm(&self) -> bool {
        self.vmm.is_some()
    }

    /// Currently resident physical device bytes (`mapped_count * gran` for VMM, else `self.bytes()`).
    pub fn mapped_bytes(&self) -> u64 {
        if let Some(ref vmm) = self.vmm {
            (vmm.mapped_count().max(0) as u64).saturating_mul(self.chunk_gran as u64)
        } else {
            self.bytes().max(0) as u64
        }
    }

    /// Byte span `[start, end)` of physical `slot` inside `self.base`.
    fn slot_byte_span(&self, slot: i32) -> Option<(u64, u64)> {
        if slot < 0 || slot as i64 >= self.slots {
            return None;
        }
        let s = slot as usize;
        if self.off.is_empty() {
            let b = self.blob as u64;
            Some((s as u64 * b, (s as u64 + 1) * b))
        } else {
            Some((self.off[s], self.off[s + 1]))
        }
    }

    /// Ensures every VMM granularity chunk overlapping `slot` is physically mapped (no-op on eager).
    pub fn ensure_slot_mapped(&mut self, slot: i32) -> Result<(), String> {
        if self.vmm.is_none() {
            return Ok(());
        }
        let s = slot as usize;
        if slot < 0 || s >= self.slot_mapped.len() {
            return Err("ExpertCache::ensure_slot_mapped: slot outside arena".into());
        }
        if self.slot_mapped[s] {
            return Ok(());
        }
        let (byte0, byte1) = self
            .slot_byte_span(slot)
            .ok_or("ExpertCache::ensure_slot_mapped: invalid slot span")?;
        let g = self.chunk_gran as u64;
        let vc0 = (byte0 / g) as i64;
        let vc1 = byte1.div_ceil(g) as i64;
        let vmm = self.vmm.as_mut().unwrap();
        let mut newly_mapped: Vec<i64> = Vec::new();
        for vc in vc0..vc1 {
            let idx = vc as usize;
            if self.chunk_refs[idx] == 0 {
                if !vmm.map_range(vc, vc + 1, VmmChunk::default) {
                    for undo in newly_mapped.into_iter().rev() {
                        self.chunk_refs[undo as usize] -= 1;
                        let h = vmm.unmap(undo);
                        unsafe { talus_hip::vmm::free_chunk(h) };
                    }
                    return Err(format!(
                        "ExpertCache: VMM map_range chunk {vc} failed for slot {slot}"
                    ));
                }
                newly_mapped.push(vc);
            }
            self.chunk_refs[idx] += 1;
        }
        self.slot_mapped[s] = true;
        Ok(())
    }

    fn release_slot_mapping(&mut self, slot: i32) -> usize {
        if self.vmm.is_none() {
            return 0;
        }
        let s = slot as usize;
        if slot < 0 || s >= self.slot_mapped.len() || !self.slot_mapped[s] {
            return 0;
        }
        let Some((byte0, byte1)) = self.slot_byte_span(slot) else {
            return 0;
        };
        let g = self.chunk_gran as u64;
        let vc0 = (byte0 / g) as i64;
        let vc1 = byte1.div_ceil(g) as i64;
        let vmm = self.vmm.as_mut().unwrap();
        let mut unmapped = 0usize;
        for vc in vc0..vc1 {
            let idx = vc as usize;
            if self.chunk_refs[idx] > 0 {
                self.chunk_refs[idx] -= 1;
                if self.chunk_refs[idx] == 0 {
                    let h = vmm.unmap(vc);
                    unsafe { talus_hip::vmm::free_chunk(h) };
                    unmapped += 1;
                }
            }
        }
        self.slot_mapped[s] = false;
        unmapped
    }

    pub fn reset_layer_next(&mut self) {
        self.layer_next = vec![0; self.n_layers.max(0) as usize];
        for l in 0..self.n_layers {
            let (lo, _) = self.layer_slot_range(l);
            self.layer_next[l as usize] = lo as i32;
        }
    }

    pub fn layer_slot_range(&self, layer: i64) -> (i64, i64) {
        if self.n_layers <= 0 || self.slots <= 0 || layer < 0 || layer >= self.n_layers {
            return (0, 0);
        }
        let q = self.slots / self.n_layers;
        let lo = layer * q;
        let hi = if layer == self.n_layers - 1 {
            self.slots
        } else {
            (layer + 1) * q
        };
        (lo, hi)
    }

    /// Virtual/reserved bytes across all slots (`ExpertCache::bytes`).
    pub fn bytes(&self) -> i64 {
        if self.off.is_empty() {
            self.slots * self.blob
        } else {
            self.off[self.slots as usize] as i64
        }
    }

    pub fn slot_of(&self, layer: i64, expert: i64) -> i32 {
        if layer < 0 || layer >= self.n_layers || expert < 0 || expert >= self.n_expert {
            return NOT_RESIDENT;
        }
        self.residency[(layer * self.n_expert + expert) as usize]
    }

    /// Admits `(layer, expert)` into the next free slot (recycling evicted slots safely only for
    /// uniform, non-per-layer arenas). Never evicts.
    pub fn admit(&mut self, layer: i64, expert: i64) -> i32 {
        if layer < 0 || layer >= self.n_layers || expert < 0 || expert >= self.n_expert {
            return NOT_RESIDENT;
        }
        let at = (layer * self.n_expert + expert) as usize;
        if self.residency[at] != NOT_RESIDENT {
            self.touch_at(at);
            return self.residency[at];
        }
        if self.per_layer {
            if self.layer_next.is_empty() {
                return NOT_RESIDENT;
            }
            let (_, hi) = self.layer_slot_range(layer);
            if self.layer_next[layer as usize] as i64 >= hi {
                return NOT_RESIDENT;
            }
            self.residency[at] = self.layer_next[layer as usize];
            self.layer_next[layer as usize] += 1;
            self.admitted += 1;
            self.touch_at(at);
            return self.residency[at];
        }
        if self.off.is_empty() {
            if let Some(slot) = self.free_list.pop() {
                self.residency[at] = slot;
                self.touch_at(at);
                self.admitted += 1;
                return slot;
            }
        }
        if self.next_free >= self.slots {
            return NOT_RESIDENT;
        }
        self.residency[at] = self.next_free as i32;
        self.next_free += 1;
        self.touch_at(at);
        (self.next_free - 1) as i32
    }

    pub fn device_slot(&self, slot: i32) -> *mut u8 {
        if slot < 0 || slot as i64 >= self.slots {
            return std::ptr::null_mut();
        }
        let o = if self.off.is_empty() {
            slot as u64 * self.blob as u64
        } else {
            self.off[slot as usize]
        };
        unsafe { self.base.add(o as usize) }
    }

    fn slot_len(&self, bytes: i64) -> usize {
        (if bytes > 0 && bytes <= self.blob {
            bytes
        } else {
            self.blob
        }) as usize
    }

    /// Blocking H2D fill through pinned staging (automatically maps VMM chunks if VMM-backed).
    pub fn fill_slot_blocking(
        &mut self,
        slot: i32,
        host_blob: *const u8,
        bytes: i64,
    ) -> Result<(), String> {
        self.ensure_slot_mapped(slot)?;
        let n = self.slot_len(bytes);
        let dst = self.device_slot(slot);
        if dst.is_null() {
            return Err("ExpertCache::fill_slot_blocking: slot outside the arena".into());
        }
        if host_blob.is_null() {
            return Err("ExpertCache::fill_slot_blocking: the host blob is null".into());
        }
        if self.staging.is_null() || n > self.staging_bytes {
            return Err("ExpertCache::fill_slot_blocking: HIP staging buffer is too small".into());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(host_blob, self.staging, n);
            if hip_sys::hipMemcpy(
                dst.cast(),
                self.staging.cast(),
                n,
                hip_sys::hipMemcpyHostToDevice,
            ) != hip_sys::hipSuccess
            {
                return Err("ExpertCache::fill_slot_blocking: hipMemcpy failed".into());
            }
        }
        self.fills += 1;
        Ok(())
    }

    fn read_back(&self, slot: i32, n: usize) -> Result<Vec<u8>, String> {
        let src = self.device_slot(slot);
        if src.is_null() {
            return Err("ExpertCache::verify_slot: slot outside the arena".into());
        }
        let mut got = vec![0u8; n];
        if unsafe {
            hip_sys::hipMemcpy(
                got.as_mut_ptr().cast(),
                src.cast(),
                n,
                hip_sys::hipMemcpyDeviceToHost,
            )
        } != hip_sys::hipSuccess
        {
            return Err("ExpertCache::verify_slot: hipMemcpy failed".into());
        }
        Ok(got)
    }

    pub fn verify_slot(&self, slot: i32, host_blob: *const u8, bytes: i64) -> Result<(), String> {
        let nb = self.slot_len(bytes);
        let got = self.read_back(slot, nb)?;
        let want = unsafe { std::slice::from_raw_parts(host_blob, nb) };
        if got != want {
            let first = got.iter().zip(want).take_while(|(a, b)| a == b).count();
            return Err(format!(
                "ExpertCache::verify_slot: slot {slot} differs from the arena at byte {first} (of {})",
                self.blob
            ));
        }
        Ok(())
    }

    pub fn set_evict_enabled(&mut self, on: bool) {
        self.evict_enabled = on;
    }

    pub fn evict_enabled(&self) -> bool {
        self.evict_enabled
    }

    #[inline]
    fn touch_at(&mut self, at: usize) {
        if at < self.stamps.len() {
            self.stamp_clock = self.stamp_clock.wrapping_add(1);
            self.stamps[at] = self.stamp_clock;
        }
    }

    pub fn touch(&mut self, layer: i64, expert: i64) {
        if layer < 0 || layer >= self.n_layers || expert < 0 || expert >= self.n_expert {
            return;
        }
        let at = (layer * self.n_expert + expert) as usize;
        if self.residency[at] != NOT_RESIDENT {
            self.touch_at(at);
        }
    }

    pub fn pin_layer(&mut self, layer: i64) {
        if layer >= 0 && (layer as usize) < self.pins.len() {
            self.pins[layer as usize] = self.pins[layer as usize].saturating_add(1);
        }
    }

    pub fn unpin_layer(&mut self, layer: i64) {
        if layer >= 0 && (layer as usize) < self.pins.len() {
            self.pins[layer as usize] = (self.pins[layer as usize] - 1).max(0);
        }
    }

    /// Number of currently resident `(layer, expert)` entries.
    pub fn resident_count(&self) -> usize {
        self.residency
            .iter()
            .filter(|&&s| s != NOT_RESIDENT)
            .count()
    }

    /// Physical VMM bytes safely reclaimable right now (excludes pinned layers and `min_slots`).
    /// Returns `0` honestly on monolithic non-VMM arenas.
    pub fn reclaimable_bytes(&self, min_slots: usize) -> u64 {
        if !self.evict_enabled || !self.is_vmm() {
            return 0;
        }
        let resident = self.resident_count();
        if resident <= min_slots {
            return 0;
        }
        let ne = self.n_expert.max(1) as usize;
        let g = self.chunk_gran as u64;
        if g == 0 {
            return 0;
        }
        // Track how many pinned resident slots overlap each VMM chunk.
        let mut pinned_refs = vec![0i32; self.chunk_refs.len()];
        for (at, &slot) in self.residency.iter().enumerate() {
            if slot == NOT_RESIDENT {
                continue;
            }
            let layer = at / ne;
            if layer < self.pins.len() && self.pins[layer] > 0 {
                if let Some((b0, b1)) = self.slot_byte_span(slot) {
                    let vc0 = (b0 / g) as usize;
                    let vc1 = (b1.div_ceil(g) as usize).min(pinned_refs.len());
                    for r in &mut pinned_refs[vc0..vc1] {
                        *r += 1;
                    }
                }
            }
        }
        let evictable_chunks = self
            .chunk_refs
            .iter()
            .zip(pinned_refs.iter())
            .filter(|&(&refs, &prefs)| refs > 0 && prefs == 0)
            .count() as u64;
        evictable_chunks.saturating_mul(g)
    }

    /// Selects and evicts the single coldest unpinned resident expert not present in
    /// `(protected_layer, protected_experts)`, returning its freed slot index (if any).
    ///
    /// Shares the exact same LRU `stamps`, `pins`, `release_slot_mapping()`, and `free_list`
    /// invariants as [`Self::evict_coldest`] so full-cache misses cannot corrupt VMM accounting.
    pub fn evict_one_for_miss(
        &mut self,
        protected_layer: i64,
        protected_experts: &[i32],
    ) -> Option<i32> {
        let ne = self.n_expert.max(1) as usize;
        let victim_at = (0..self.residency.len())
            .filter_map(|at| {
                let slot = self.residency[at];
                if slot == NOT_RESIDENT {
                    return None;
                }
                let layer = (at / ne) as i64;
                let expert = (at % ne) as i32;
                if (layer as usize) < self.pins.len() && self.pins[layer as usize] > 0 {
                    return None;
                }
                if layer == protected_layer && protected_experts.contains(&expert) {
                    return None;
                }
                let stamp = self.stamps.get(at).copied().unwrap_or(0);
                Some((stamp, slot, at))
            })
            .min_by_key(|&(stamp, slot, _)| (stamp, slot))
            .map(|(_, _, at)| at)?;

        let slot = self.residency[victim_at];
        self.residency[victim_at] = NOT_RESIDENT;
        if victim_at < self.stamps.len() {
            self.stamps[victim_at] = 0;
        }
        let _ = self.release_slot_mapping(slot);
        Some(slot)
    }

    /// Evicts coldest unpinned resident experts until at least `target_bytes` of **real physical
    /// VMM memory** have been unmapped and returned to the OS (`target_bytes == 0` = no-op).
    ///
    /// On monolithic `hipMalloc` arenas (`!self.is_vmm()`), returns an empty report honestly
    /// because no physical memory can be released without freeing the entire arena.
    ///
    /// Note: callers MUST re-synchronize `residency` to GPU (`sync_expert_residency`) after
    /// calling `evict_coldest` so GPU kernels fault evicted experts back on demand.
    pub fn evict_coldest(&mut self, target_bytes: u64) -> EvictReport {
        if !self.evict_enabled || !self.is_vmm() || target_bytes == 0 {
            return EvictReport::default();
        }
        let ne = self.n_expert.max(1) as usize;
        let before = self.mapped_bytes();
        // Group eviction candidates by VMM chunk alignment (evicting experts that share a chunk
        // together minimizes the number of evicted experts needed to drop chunk_refs to 0).
        let mut order: Vec<(u64, usize)> = (0..self.residency.len())
            .filter_map(|at| {
                if self.residency[at] == NOT_RESIDENT {
                    return None;
                }
                let layer = at / ne;
                if layer < self.pins.len() && self.pins[layer] > 0 {
                    return None;
                }
                let stamp = self.stamps.get(at).copied().unwrap_or(0);
                Some((stamp, at))
            })
            .collect();
        // Coldest (smallest stamp) first; tie-break by slot index so adjacent slots sharing a 2 MiB
        // VMM granularity chunk are evicted together, releasing whole physical chunks quickly.
        order.sort_by_key(|&(stamp, at)| (stamp, self.residency[at]));

        let mut report = EvictReport::default();
        for (_, at) in order {
            let freed_now = before.saturating_sub(self.mapped_bytes());
            if freed_now >= target_bytes {
                break;
            }
            let slot = self.residency[at];
            self.residency[at] = NOT_RESIDENT;
            if at < self.stamps.len() {
                self.stamps[at] = 0;
            }
            let unmapped = self.release_slot_mapping(slot);
            if self.off.is_empty() && !self.per_layer {
                self.free_list.push(slot);
            }
            report.slots += 1;
            report.chunks_unmapped += unmapped;
        }
        report.bytes = before.saturating_sub(self.mapped_bytes());
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake(n_layers: i64, n_expert: i64, slots: i64) -> ExpertCacheArena {
        let mut c = ExpertCacheArena::empty();
        c.n_layers = n_layers;
        c.n_expert = n_expert;
        c.slots = slots;
        c.blob = 256;
        c.residency = vec![NOT_RESIDENT; (n_layers * n_expert) as usize];
        c.stamps = vec![0; (n_layers * n_expert) as usize];
        c.pins = vec![0; n_layers as usize];
        c
    }

    #[test]
    fn admit_never_evicts_by_default_and_non_vmm_evict_reports_zero_bytes() {
        let mut c = fake(2, 4, 4);
        for l in 0..2 {
            for e in 0..2 {
                assert_ne!(c.admit(l, e), NOT_RESIDENT);
            }
        }
        assert_eq!(c.admit(0, 3), NOT_RESIDENT);
        c.set_evict_enabled(true);
        // Non-VMM monolithic arena cannot release physical pages -> must honestly report 0 bytes!
        assert_eq!(c.evict_coldest(1024), EvictReport::default());
        assert_ne!(c.slot_of(0, 0), NOT_RESIDENT);
    }

    #[test]
    fn evict_one_for_miss_uses_lru_and_honors_pins_and_protected() {
        let mut c = fake(2, 4, 4);
        let s0 = c.admit(0, 0); // oldest, will be pinned
        let s1 = c.admit(0, 1); // protected in current call
        let s2 = c.admit(1, 0); // oldest evictable!
        let _s3 = c.admit(1, 1);
        c.touch(1, 1); // fresher than (1, 0)
        c.pin_layer(0);

        let victim = c.evict_one_for_miss(0, &[1]).expect("should evict (1, 0)");
        assert_eq!(victim, s2);
        assert_eq!(c.slot_of(1, 0), NOT_RESIDENT);
        assert_eq!(c.slot_of(0, 0), s0);
        assert_eq!(c.slot_of(0, 1), s1);
        c.unpin_layer(0);
    }

    #[test]
    fn read_expert_profile_roundtrip_and_rejects_foreign_magic() {
        let dir = std::env::temp_dir().join(format!(
            "talus-mem-expert-cache-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bad = dir.join("bad.strp");
        std::fs::write(&bad, b"XXXX....").unwrap();
        assert!(read_expert_profile(bad.to_str().unwrap(), 1, 1).is_err());

        let good = dir.join("good.strp");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"STRP");
        for v in [1u32, 2, 4, 8, 1] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&(0u16).to_le_bytes());
        buf.extend_from_slice(&(3u16).to_le_bytes());
        std::fs::write(&good, &buf).unwrap();
        let (ranked, slots) = read_expert_profile(good.to_str().unwrap(), 2, 4).unwrap();
        assert_eq!(slots, 8);
        assert_eq!(ranked, vec![(0, 3)]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
