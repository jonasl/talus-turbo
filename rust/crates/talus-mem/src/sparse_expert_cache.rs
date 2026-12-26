//! Unified MoE expert-cache configuration, CLI parser, [`ExpertSource`] trait, and
//! [`SparseVmmExpertCache`] (sparse-VA direct-indexed VMM expert pool).
//!
//! Each MoE layer reserves one contiguous virtual address range `[0..n_experts) * stride` via
//! [`talus_hip::vmm::VmmRange`]. Cold experts stay physically unmapped (0 LPDDR5X bytes); hot
//! experts map their overlapping 2 MiB VMM granularity chunks on demand and stay directly
//! addressable at `base(layer) + expert_id * stride` — **zero kernel ABI changes** for
//! monolithic-slab MoE kernels (`nemochonk`, `gemma4`, `inkling2`).

use std::ffi::c_void;
use std::time::Instant;

use hip_sys::{hipMemcpy, hipMemcpyHostToDevice, hipSuccess};
use talus_hip::vmm::{free_chunk, granularity, VmmRange};

use crate::expert_cache::EvictReport;

/// Default physical headroom floor (MiB) preserved while mapping new expert VMM chunks.
pub const DEFAULT_EXPERT_MIN_FREE_MIB: u64 = 4096;

/// File-to-VMM expert loading strategy (controls Linux page-cache double-buffering on Strix Halo).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpertIoMode {
    /// Default: `pread` + `posix_fadvise(POSIX_FADV_DONTNEED)` (tries `O_DIRECT` when aligned),
    /// keeping experts solely in VMM without double-buffering in the OS page cache.
    #[default]
    Auto,
    /// `O_DIRECT` sector-aligned `pread` into a reusable staging buffer -> H2D copy.
    Direct,
    /// Regular `pread` followed by `posix_fadvise(POSIX_FADV_DONTNEED)`.
    Pread,
    /// `mmap` read followed by `madvise(MADV_DONTNEED)` after filling the VMM slot.
    MmapDrop,
    /// Plain `mmap` (keeps OS page cache warm; legacy compatibility only).
    Mmap,
}

impl ExpertIoMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "direct" => Ok(Self::Direct),
            "pread" => Ok(Self::Pread),
            "mmap_drop" | "mmap-drop" => Ok(Self::MmapDrop),
            "mmap" => Ok(Self::Mmap),
            other => Err(format!(
                "invalid --expert-io '{other}' (expected auto|direct|pread|mmap_drop|mmap)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Direct => "direct",
            Self::Pread => "pread",
            Self::MmapDrop => "mmap_drop",
            Self::Mmap => "mmap",
        }
    }
}

/// Target residency mode for `--expert-cache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpertCacheMode {
    /// Default: reserve VA for experts and dynamically map physical 2 MiB VMM chunks up to
    /// `MemAvailable - min_free_mib` (near-full residency when unloaded; cold eviction under pressure).
    #[default]
    Auto,
    /// Disable dynamic expert caching (eager full-weight load).
    Off,
    /// Explicit maximum resident expert slot cap.
    Slots(usize),
}

impl ExpertCacheMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        let low = s.trim().to_ascii_lowercase();
        match low.as_str() {
            "auto" | "-1" => Ok(Self::Auto),
            "off" | "0" | "none" | "false" => Ok(Self::Off),
            _ => {
                let n = low.parse::<usize>().map_err(|_| {
                    format!("invalid --expert-cache '{s}' (expected auto|off|SLOTS)")
                })?;
                if n == 0 {
                    Ok(Self::Off)
                } else {
                    Ok(Self::Slots(n))
                }
            }
        }
    }

    pub fn as_cli_value(self) -> String {
        match self {
            Self::Auto => "auto".to_string(),
            Self::Off => "off".to_string(),
            Self::Slots(n) => n.to_string(),
        }
    }
}

/// Unified expert-cache CLI/config struct shared across all four Tier-1 MoE engines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertCacheConfig {
    pub mode: ExpertCacheMode,
    /// Allow physical VMM chunk eviction on pressure / `SHRINK ExpertCache`.
    pub evict: bool,
    /// File-to-VMM backing IO strategy.
    pub io: ExpertIoMode,
    /// Physical RAM floor (MiB) preserved while mapping new expert chunks.
    pub min_free_mib: u64,
    /// Minimum resident experts preserved during peer `SHRINK` requests.
    pub min_slots: usize,
    /// Optional hotness profile path for boot-time seeding.
    pub profile: Option<String>,
}

impl Default for ExpertCacheConfig {
    fn default() -> Self {
        Self {
            mode: ExpertCacheMode::Auto,
            evict: true,
            io: ExpertIoMode::Auto,
            min_free_mib: DEFAULT_EXPERT_MIN_FREE_MIB,
            min_slots: 0,
            profile: None,
        }
    }
}

impl ExpertCacheConfig {
    /// Reads optional environment overrides over unified defaults (`--expert-cache auto`,
    /// `--expert-evict`, `--expert-io auto`, `--expert-min-free-mib 4096`).
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var("TALUS_EXPERT_CACHE") {
            if let Ok(m) = ExpertCacheMode::parse(&v) {
                cfg.mode = m;
            }
        }
        if let Ok(v) = std::env::var("TALUS_EXPERT_EVICT") {
            let low = v.trim().to_ascii_lowercase();
            cfg.evict = !matches!(low.as_str(), "0" | "off" | "false" | "no");
        }
        if let Ok(v) = std::env::var("TALUS_EXPERT_IO") {
            if let Ok(io) = ExpertIoMode::parse(&v) {
                cfg.io = io;
            }
        }
        if let Some(v) = std::env::var("TALUS_EXPERT_MIN_FREE_MIB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
        {
            cfg.min_free_mib = v;
        }
        if let Some(v) = std::env::var("TALUS_EXPERT_MIN_SLOTS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            cfg.min_slots = v;
        }
        cfg
    }

    /// Serializes canonical CLI flags matching [`parse_expert_cache_arg`].
    pub fn to_cli_args(&self) -> Vec<String> {
        let mut out = vec![
            "--expert-cache".to_string(),
            self.mode.as_cli_value(),
            if self.evict {
                "--expert-evict"
            } else {
                "--no-expert-evict"
            }
            .to_string(),
        ];
        if self.io != ExpertIoMode::Auto {
            out.push("--expert-io".to_string());
            out.push(self.io.as_str().to_string());
        }
        if self.min_free_mib != DEFAULT_EXPERT_MIN_FREE_MIB {
            out.push("--expert-min-free-mib".to_string());
            out.push(self.min_free_mib.to_string());
        }
        if self.min_slots > 0 {
            out.push("--expert-min-slots".to_string());
            out.push(self.min_slots.to_string());
        }
        if let Some(ref p) = self.profile {
            out.push("--expert-profile".to_string());
            out.push(p.clone());
        }
        out
    }
}

/// Attempts to parse one expert-cache CLI flag at `args[*idx]`.
pub fn parse_expert_cache_arg(
    engine_tag: &str,
    args: &[String],
    idx: &mut usize,
    cfg: &mut ExpertCacheConfig,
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
    match flag {
        "--expert-cache" => {
            let v = take_val(idx)?;
            cfg.mode = ExpertCacheMode::parse(&v).map_err(|e| format!("{engine_tag}: {e}"))?;
            Ok(true)
        }
        "--expert-evict" => {
            cfg.evict = true;
            Ok(true)
        }
        "--no-expert-evict" => {
            cfg.evict = false;
            Ok(true)
        }
        "--expert-io" => {
            let v = take_val(idx)?;
            cfg.io = ExpertIoMode::parse(&v).map_err(|e| format!("{engine_tag}: {e}"))?;
            Ok(true)
        }
        "--expert-min-free-mib" => {
            let v = take_val(idx)?;
            cfg.min_free_mib = v
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("{engine_tag}: invalid {flag} value '{v}'"))?;
            Ok(true)
        }
        "--expert-min-slots" => {
            let v = take_val(idx)?;
            cfg.min_slots = v
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("{engine_tag}: invalid {flag} value '{v}'"))?;
            Ok(true)
        }
        "--expert-profile" => {
            let v = take_val(idx)?;
            cfg.profile = Some(v);
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Live telemetry snapshot reported by any expert cache (`MEM` + coresidency mesh).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExpertCacheStats {
    pub slots_total: usize,
    pub slots_resident: usize,
    pub mapped_bytes: u64,
    /// Physically reclaimable VMM bytes excluding pinned layers and `min_slots` floor.
    pub reclaimable_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub vmm_active: bool,
}

/// Backing byte source supplying raw expert blobs on cache miss.
pub trait ExpertSource: Send {
    fn n_layers(&self) -> usize;
    fn n_experts(&self) -> usize;
    /// Exact serialized byte length of `(layer, expert)` (including any sidecar scales / padding).
    fn blob_bytes(&self, layer: usize, expert: usize) -> usize;
    /// Reads `(layer, expert)` directly into `dst[..blob_bytes]`.
    fn read_into(&mut self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<(), String>;
}

struct SparseLayer {
    n_experts: usize,
    /// Per-expert `(byte_offset, byte_len)` inside `vmm` (supports both fixed-stride and
    /// variable-bitrate payloads such as Neutrino-2 `FV51MAC1` Trellis MoE).
    spans: Vec<(u64, u64)>,
    stride: usize,
    vmm: VmmRange,
    gran: usize,
    chunk_refs: Vec<i32>,
    resident: Vec<bool>,
    stamps: Vec<u64>,
    last_used: Instant,
    pins: i32,
}

impl SparseLayer {
    #[inline]
    fn expert_byte_span(&self, expert: usize) -> (u64, u64) {
        let (off, len) = self.spans[expert];
        (off, off + len)
    }

    fn mapped_bytes(&self) -> u64 {
        let g = self.gran as u64;
        self.chunk_refs.iter().filter(|&&r| r > 0).count() as u64 * g
    }

    fn map_expert(&mut self, expert: usize) -> Result<(), String> {
        if self.resident[expert] {
            return Ok(());
        }
        let g = self.gran as u64;
        let (b0, b1) = self.expert_byte_span(expert);
        let vc0 = (b0 / g) as i64;
        let vc1 = b1.div_ceil(g) as i64;
        let mut mapped_new = Vec::new();
        for vc in vc0..vc1 {
            let idx = vc as usize;
            if self.chunk_refs[idx] == 0 {
                if !self.vmm.map_range(vc, vc + 1, std::ptr::null_mut) {
                    // Roll back chunks mapped during this call so state stays consistent.
                    for m in mapped_new {
                        let h = self.vmm.unmap(m);
                        unsafe { free_chunk(h) };
                        self.chunk_refs[m as usize] = 0;
                    }
                    return Err(format!(
                        "SparseVmmExpertCache: VMM map failed for expert {expert} chunk {vc}"
                    ));
                }
                mapped_new.push(vc);
            }
            self.chunk_refs[idx] += 1;
        }
        self.resident[expert] = true;
        Ok(())
    }

    fn unmap_expert(&mut self, expert: usize) -> usize {
        if !self.resident[expert] {
            return 0;
        }
        let g = self.gran as u64;
        let (b0, b1) = self.expert_byte_span(expert);
        let vc0 = (b0 / g) as i64;
        let vc1 = b1.div_ceil(g) as i64;
        let mut unmapped = 0usize;
        for vc in vc0..vc1 {
            let idx = vc as usize;
            if self.chunk_refs[idx] > 0 {
                self.chunk_refs[idx] -= 1;
                if self.chunk_refs[idx] == 0 {
                    let h = self.vmm.unmap(vc);
                    unsafe { free_chunk(h) };
                    unmapped += 1;
                }
            }
        }
        self.resident[expert] = false;
        self.stamps[expert] = 0;
        unmapped
    }
}

/// Sparse-VA direct-indexed VMM expert cache shared across monolithic-slab MoE engines
/// (`nemochonk`, `gemma4`, `inkling2`).
///
/// Reserves one fixed virtual range per layer covering `[0..n_experts) * stride` (rounded up to
/// 256 B alignment) so existing MoE kernels can read `base_ptr(layer) + expert_id * stride` with
/// **zero ABI changes**. Only accessed experts have physical 2 MiB VMM chunks mapped.
pub struct SparseVmmExpertCache {
    layers: Vec<SparseLayer>,
    config: ExpertCacheConfig,
    stamp_clock: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    staging: Vec<u8>,
}

unsafe impl Send for SparseVmmExpertCache {}

impl SparseVmmExpertCache {
    /// Reserves sparse virtual ranges for fixed-stride layers `[(n_experts, expert_bytes), ...]`.
    /// Returns `Err` if HIP VMM is unavailable on the device.
    pub fn open(config: ExpertCacheConfig, layer_specs: &[(usize, usize)]) -> Result<Self, String> {
        let var_specs: Vec<(u64, Vec<(u64, u64)>)> = layer_specs
            .iter()
            .map(|&(n_exp, eb)| {
                let spans: Vec<(u64, u64)> =
                    (0..n_exp).map(|e| ((e * eb) as u64, eb as u64)).collect();
                ((n_exp * eb) as u64, spans)
            })
            .collect();
        Self::open_variable(config, &var_specs)
    }

    /// Reserves sparse virtual ranges for variable-span layers (e.g., Neutrino-2 `FV51MAC1`
    /// variable-bitrate Trellis experts whose offsets/lengths come from `moe.meta`).
    /// Each entry is `(total_layer_bytes, Vec<(offset, len)>)`.
    pub fn open_variable(
        config: ExpertCacheConfig,
        layer_specs: &[(u64, Vec<(u64, u64)>)],
    ) -> Result<Self, String> {
        let gran = granularity();
        if gran == 0 {
            return Err("SparseVmmExpertCache: HIP VMM unavailable on this device".into());
        }
        let now = Instant::now();
        let mut layers = Vec::with_capacity(layer_specs.len());
        let mut max_blob = 0usize;
        for (total_bytes, spans) in layer_specs {
            let n_experts = spans.len();
            let stride = spans.first().map_or(0, |&(_, len)| len as usize);
            for &(_, len) in spans {
                max_blob = max_blob.max(len as usize);
            }
            let mut vmm = VmmRange::default();
            if *total_bytes > 0 && !vmm.reserve(*total_bytes as usize) {
                return Err(format!(
                    "SparseVmmExpertCache: VMM reserve({:.2} GiB) failed",
                    *total_bytes as f64 / (1u64 << 30) as f64
                ));
            }
            let n_chunks = vmm.chunks() as usize;
            layers.push(SparseLayer {
                n_experts,
                spans: spans.clone(),
                stride,
                vmm,
                gran,
                chunk_refs: vec![0; n_chunks],
                resident: vec![false; n_experts],
                stamps: vec![0; n_experts],
                last_used: now,
                pins: 0,
            });
        }
        Ok(Self {
            layers,
            config,
            stamp_clock: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            staging: vec![0u8; max_blob],
        })
    }

    #[inline]
    pub fn config(&self) -> &ExpertCacheConfig {
        &self.config
    }

    #[inline]
    pub fn layer_base(&self, layer: usize) -> *mut u8 {
        self.layers
            .get(layer)
            .map_or(std::ptr::null_mut(), |l| l.vmm.base().cast())
    }

    #[inline]
    pub fn layer_stride(&self, layer: usize) -> usize {
        self.layers.get(layer).map_or(0, |l| l.stride)
    }

    #[inline]
    pub fn pin_layer(&mut self, layer: usize) {
        if let Some(l) = self.layers.get_mut(layer) {
            l.pins = l.pins.saturating_add(1);
        }
    }

    #[inline]
    pub fn unpin_layer(&mut self, layer: usize) {
        if let Some(l) = self.layers.get_mut(layer) {
            l.pins = (l.pins - 1).max(0);
        }
    }

    #[inline]
    fn next_stamp(&mut self) -> u64 {
        self.stamp_clock = self.stamp_clock.wrapping_add(1);
        self.stamp_clock
    }

    /// Ensures every expert in `ids` is physically mapped and populated for `layer`.
    pub fn ensure_experts<S: ExpertSource + ?Sized>(
        &mut self,
        layer: usize,
        ids: &[i32],
        source: &mut S,
    ) -> Result<usize, String> {
        let mut loaded = 0usize;
        for &eid in ids {
            if eid < 0 || (eid as usize) >= self.layers[layer].n_experts {
                continue;
            }
            let e = eid as usize;
            if self.layers[layer].resident[e] {
                let st = self.next_stamp();
                let l = &mut self.layers[layer];
                l.stamps[e] = st;
                l.last_used = Instant::now();
                self.hits += 1;
                continue;
            }
            self.misses += 1;
            let blob_len = source.blob_bytes(layer, e);
            if blob_len > self.staging.len() {
                self.staging.resize(blob_len, 0);
            }
            source.read_into(layer, e, &mut self.staging[..blob_len])?;
            self.layers[layer].map_expert(e)?;
            let (exp_off, exp_len) = self.layers[layer].expert_byte_span(e);
            let copy_len = blob_len.min(exp_len as usize);
            let dst = unsafe {
                self.layers[layer]
                    .vmm
                    .base()
                    .cast::<u8>()
                    .add(exp_off as usize)
            };
            let rc = unsafe {
                hipMemcpy(
                    dst.cast::<c_void>(),
                    self.staging.as_ptr().cast::<c_void>(),
                    copy_len,
                    hipMemcpyHostToDevice,
                )
            };
            if rc != hipSuccess {
                let _ = self.layers[layer].unmap_expert(e);
                return Err(format!(
                    "SparseVmmExpertCache: hipMemcpy failed for ({layer}, {e})"
                ));
            }
            let st = self.next_stamp();
            let l = &mut self.layers[layer];
            l.stamps[e] = st;
            l.last_used = Instant::now();
            loaded += 1;
        }
        Ok(loaded)
    }

    /// Evicts coldest unpinned experts across all layers in LRU + chunk-grouped order until
    /// `freed >= target_bytes`, never dropping total resident experts below `config.min_slots`.
    pub fn evict_coldest(&mut self, target_bytes: u64) -> EvictReport {
        if !self.config.evict {
            return EvictReport::default();
        }
        let before: u64 = self.layers.iter().map(SparseLayer::mapped_bytes).sum();
        let mut resident_total: usize = self
            .layers
            .iter()
            .map(|l| l.resident.iter().filter(|&&r| r).count())
            .sum();
        let mut cands: Vec<(u64, usize, usize)> = Vec::new();
        for (li, l) in self.layers.iter().enumerate() {
            if l.pins > 0 {
                continue;
            }
            for (ei, &res) in l.resident.iter().enumerate() {
                if res {
                    cands.push((l.stamps[ei], li, ei));
                }
            }
        }
        // Coldest first; tie-break by (layer, expert) so adjacent experts sharing a 2 MiB VMM
        // chunk unmap together.
        cands.sort_unstable();

        let mut report = EvictReport::default();
        for (_, li, ei) in cands {
            if resident_total <= self.config.min_slots {
                break;
            }
            if target_bytes > 0 {
                let cur: u64 = self.layers.iter().map(SparseLayer::mapped_bytes).sum();
                if before.saturating_sub(cur) >= target_bytes {
                    break;
                }
            }
            let unmapped = self.layers[li].unmap_expert(ei);
            resident_total -= 1;
            self.evictions += 1;
            report.slots += 1;
            report.chunks_unmapped += unmapped;
        }
        let after: u64 = self.layers.iter().map(SparseLayer::mapped_bytes).sum();
        report.bytes = before.saturating_sub(after);
        report
    }

    /// Live telemetry snapshot (with honest `reclaimable_bytes` excluding pins and `min_slots`).
    pub fn stats(&self) -> ExpertCacheStats {
        let slots_total: usize = self.layers.iter().map(|l| l.n_experts).sum();
        let slots_resident: usize = self
            .layers
            .iter()
            .map(|l| l.resident.iter().filter(|&&r| r).count())
            .sum();
        let mapped_bytes: u64 = self.layers.iter().map(SparseLayer::mapped_bytes).sum();
        let reclaimable_bytes = if !self.config.evict || slots_resident <= self.config.min_slots {
            0
        } else {
            self.layers
                .iter()
                .filter(|l| l.pins == 0)
                .map(SparseLayer::mapped_bytes)
                .sum()
        };
        ExpertCacheStats {
            slots_total,
            slots_resident,
            mapped_bytes,
            reclaimable_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            vmm_active: true,
        }
    }
}

/// Multi-shard file-backed [`ExpertSource`] reading `(layer, expert)` blobs via `pread` +
/// optional `POSIX_FADV_DONTNEED` (for single- or multi-shard GGUF files).
pub struct ShardedExpertSource {
    files: Vec<std::fs::File>,
    /// Per-layer `(shard_idx, base_file_offset, n_experts, expert_bytes)`.
    layout: Vec<(usize, u64, usize, usize)>,
    drop_page_cache: bool,
}

impl ShardedExpertSource {
    pub fn open(
        shard_paths: &[std::path::PathBuf],
        layout: Vec<(usize, u64, usize, usize)>,
        io: ExpertIoMode,
    ) -> Result<Self, String> {
        let mut files = Vec::with_capacity(shard_paths.len());
        for p in shard_paths {
            let f = std::fs::File::open(p)
                .map_err(|e| format!("ShardedExpertSource: open {}: {e}", p.display()))?;
            files.push(f);
        }
        let drop_page_cache = !matches!(io, ExpertIoMode::Mmap);
        Ok(Self {
            files,
            layout,
            drop_page_cache,
        })
    }
}

impl ExpertSource for ShardedExpertSource {
    fn n_layers(&self) -> usize {
        self.layout.len()
    }

    fn n_experts(&self) -> usize {
        self.layout.first().map_or(0, |&(_, _, n, _)| n)
    }

    fn blob_bytes(&self, layer: usize, _expert: usize) -> usize {
        self.layout.get(layer).map_or(0, |&(_, _, _, b)| b)
    }

    #[cfg(unix)]
    fn read_into(&mut self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<(), String> {
        use std::os::unix::fs::FileExt;
        let &(shard_idx, base_off, n_exp, blob_b) = self
            .layout
            .get(layer)
            .ok_or_else(|| format!("ShardedExpertSource: layer {layer} out of range"))?;
        if expert >= n_exp {
            return Err(format!("ShardedExpertSource: expert {expert} >= {n_exp}"));
        }
        if dst.len() < blob_b {
            return Err(format!(
                "ShardedExpertSource: buffer {} < blob {blob_b}",
                dst.len()
            ));
        }
        let file = self
            .files
            .get(shard_idx)
            .ok_or_else(|| format!("ShardedExpertSource: shard {shard_idx} out of range"))?;
        let off = base_off.saturating_add((expert as u64) * (blob_b as u64));
        file.read_exact_at(&mut dst[..blob_b], off)
            .map_err(|e| format!("ShardedExpertSource: pread ({layer}, {expert}): {e}"))?;
        if self.drop_page_cache {
            fadvise_dontneed(file, off, blob_b);
        }
        Ok(())
    }

    #[cfg(not(unix))]
    fn read_into(&mut self, _layer: usize, _expert: usize, _dst: &mut [u8]) -> Result<(), String> {
        Err("ShardedExpertSource requires unix pread".into())
    }
}

/// Unified enum wrapping either single-file or multi-shard file-backed expert sources.
pub enum AnyExpertSource {
    Single(FileExpertSource),
    Sharded(ShardedExpertSource),
}

impl ExpertSource for AnyExpertSource {
    fn n_layers(&self) -> usize {
        match self {
            Self::Single(s) => s.n_layers(),
            Self::Sharded(s) => s.n_layers(),
        }
    }
    fn n_experts(&self) -> usize {
        match self {
            Self::Single(s) => s.n_experts(),
            Self::Sharded(s) => s.n_experts(),
        }
    }
    fn blob_bytes(&self, layer: usize, expert: usize) -> usize {
        match self {
            Self::Single(s) => s.blob_bytes(layer, expert),
            Self::Sharded(s) => s.blob_bytes(layer, expert),
        }
    }
    fn read_into(&mut self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<(), String> {
        match self {
            Self::Single(s) => s.read_into(layer, expert, dst),
            Self::Sharded(s) => s.read_into(layer, expert, dst),
        }
    }
}

/// Hint the kernel to drop page-cache pages for `[offset, offset + len)` after copying an expert
/// into VMM so unified LPDDR5X systems do not double-buffer cold experts in the OS page cache.
#[cfg(unix)]
pub fn fadvise_dontneed(file: &std::fs::File, offset: u64, len: usize) {
    use std::os::unix::io::AsRawFd;
    const POSIX_FADV_DONTNEED: i32 = 4;
    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    if len == 0 {
        return;
    }
    // SAFETY: `file` owns a valid open fd; `posix_fadvise` is advisory and cannot corrupt memory.
    unsafe {
        let _ = posix_fadvise(
            file.as_raw_fd(),
            offset as i64,
            len as i64,
            POSIX_FADV_DONTNEED,
        );
    }
}

#[cfg(not(unix))]
pub fn fadvise_dontneed(_file: &std::fs::File, _offset: u64, _len: usize) {}

/// Simple file-backed [`ExpertSource`] reading `(layer, expert)` blobs via `pread` +
/// optional `POSIX_FADV_DONTNEED` (`ExpertIoMode::Auto` / `Pread` / `Direct`).
/// Supports both fixed-stride and variable-bitrate per-expert spans.
pub struct FileExpertSource {
    file: std::fs::File,
    /// Per-layer list of `(absolute_file_offset, byte_len)` for each expert.
    spans: Vec<Vec<(u64, usize)>>,
    drop_page_cache: bool,
}

impl FileExpertSource {
    /// Opens a fixed-stride source: `layout = [(base_file_offset, n_experts, expert_bytes), ...]`.
    pub fn open(
        path: &std::path::Path,
        layout: Vec<(u64, usize, usize)>,
        io: ExpertIoMode,
    ) -> Result<Self, String> {
        let spans = layout
            .into_iter()
            .map(|(base_off, n_exp, blob_b)| {
                (0..n_exp)
                    .map(|e| {
                        (
                            base_off.saturating_add((e as u64) * (blob_b as u64)),
                            blob_b,
                        )
                    })
                    .collect()
            })
            .collect();
        Self::open_variable(path, spans, io)
    }

    /// Opens a variable-span source where each layer specifies `(abs_file_offset, byte_len)` per expert.
    pub fn open_variable(
        path: &std::path::Path,
        spans: Vec<Vec<(u64, usize)>>,
        io: ExpertIoMode,
    ) -> Result<Self, String> {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("FileExpertSource: open {}: {e}", path.display()))?;
        let drop_page_cache = !matches!(io, ExpertIoMode::Mmap);
        Ok(Self {
            file,
            spans,
            drop_page_cache,
        })
    }
}

impl ExpertSource for FileExpertSource {
    fn n_layers(&self) -> usize {
        self.spans.len()
    }

    fn n_experts(&self) -> usize {
        self.spans.first().map_or(0, Vec::len)
    }

    fn blob_bytes(&self, layer: usize, expert: usize) -> usize {
        self.spans
            .get(layer)
            .and_then(|v| v.get(expert))
            .map_or(0, |&(_, b)| b)
    }

    #[cfg(unix)]
    fn read_into(&mut self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<(), String> {
        use std::os::unix::fs::FileExt;
        let &(off, blob_b) = self
            .spans
            .get(layer)
            .and_then(|v| v.get(expert))
            .ok_or_else(|| format!("FileExpertSource: ({layer}, {expert}) out of range"))?;
        if dst.len() < blob_b {
            return Err(format!(
                "FileExpertSource: buffer {} < blob {blob_b}",
                dst.len()
            ));
        }
        self.file
            .read_exact_at(&mut dst[..blob_b], off)
            .map_err(|e| format!("FileExpertSource: pread ({layer}, {expert}): {e}"))?;
        if self.drop_page_cache {
            fadvise_dontneed(&self.file, off, blob_b);
        }
        Ok(())
    }

    #[cfg(not(unix))]
    fn read_into(&mut self, _layer: usize, _expert: usize, _dst: &mut [u8]) -> Result<(), String> {
        Err("FileExpertSource requires unix pread".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_expert_cache_args_defaults_and_round_trips() {
        let def = ExpertCacheConfig::default();
        assert_eq!(def.mode, ExpertCacheMode::Auto);
        assert!(def.evict);
        assert_eq!(def.io, ExpertIoMode::Auto);
        assert_eq!(def.min_free_mib, DEFAULT_EXPERT_MIN_FREE_MIB);
        assert_eq!(def.min_slots, 0);

        let raw: Vec<String> = [
            "--model",
            "m.gguf",
            "--expert-cache",
            "256",
            "--no-expert-evict",
            "--expert-io",
            "direct",
            "--expert-min-free-mib",
            "8192",
            "--expert-min-slots",
            "64",
            "--expert-profile",
            "/tmp/p.bin",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let mut cfg = ExpertCacheConfig::default();
        let mut rest = Vec::new();
        let mut i = 0;
        while i < raw.len() {
            if parse_expert_cache_arg("test", &raw, &mut i, &mut cfg).unwrap() {
                i += 1;
                continue;
            }
            rest.push(raw[i].clone());
            i += 1;
        }
        assert_eq!(rest, vec!["--model", "m.gguf"]);
        assert_eq!(cfg.mode, ExpertCacheMode::Slots(256));
        assert!(!cfg.evict);
        assert_eq!(cfg.io, ExpertIoMode::Direct);
        assert_eq!(cfg.min_free_mib, 8192);
        assert_eq!(cfg.min_slots, 64);
        assert_eq!(cfg.profile.as_deref(), Some("/tmp/p.bin"));

        let mut cfg2 = ExpertCacheConfig::default();
        let ser = cfg.to_cli_args();
        let mut j = 0;
        while j < ser.len() {
            assert!(parse_expert_cache_arg("test", &ser, &mut j, &mut cfg2).unwrap());
            j += 1;
        }
        assert_eq!(cfg, cfg2);
    }

    #[test]
    fn sparse_layer_chunk_refcount_math() {
        // Two 1 MiB experts share one 2 MiB VMM chunk; unmapping only one keeps refcount=1.
        let mut l = SparseLayer {
            n_experts: 2,
            spans: vec![(0, 1 << 20), (1 << 20, 1 << 20)],
            stride: 1 << 20,
            vmm: VmmRange::default(),
            gran: 2 << 20,
            chunk_refs: vec![2],
            resident: vec![true, true],
            stamps: vec![1, 2],
            last_used: Instant::now(),
            pins: 0,
        };
        assert_eq!(l.mapped_bytes(), 2 << 20);
        assert_eq!(l.unmap_expert(0), 0); // chunk still held by expert 1
        assert_eq!(l.chunk_refs, vec![1]);
        assert!(!l.resident[0] && l.resident[1]);
    }
}
