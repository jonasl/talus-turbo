//! Unified MoE expert-cache configuration, CLI parser, [`ExpertSource`] trait, and
//! [`SparseVmmExpertCache`] (sparse-VA direct-indexed VMM expert pool).
//!
//! Each MoE layer reserves one contiguous virtual address range `[0..n_experts) * stride` via
//! [`talus_hip::vmm::VmmRange`]. Cold experts stay physically unmapped (0 LPDDR5X bytes); hot
//! experts map their overlapping 2 MiB VMM granularity chunks on demand and stay directly
//! addressable at `base(layer) + expert_id * stride` — **zero kernel ABI changes** for
//! monolithic-slab MoE kernels (`nemochonk`, `gemma4`, `inkling2`).

use std::ffi::c_void;

use hip_sys::{hipDeviceSynchronize, hipMemcpy, hipMemcpyHostToDevice, hipSuccess};
use talus_core_api::DeviceId;
use talus_hip::vmm::{free_chunk, granularity, VmmRange};
use talus_hip::HostMapped;

use crate::expert_cache::EvictReport;

/// Capacity of the GPU-side speculative miss log in `(layer_id, expert_id)` pairs.
pub const GUARD_MAX_MISSES: usize = 2048;

/// Device pointers passed to `tk_expert_residency_guard` / `tkn_expert_residency_guard` for a
/// paired `(gate_up, down)` MoE layer during HIP-graphed speculative execution.
#[derive(Debug, Clone, Copy)]
pub struct GuardLayerPtrs {
    pub resident_a: *const u8,
    pub resident_b: *const u8,
    pub n_experts: i32,
    pub fallback_ptr: *const i32,
    pub layer_id: i32,
    pub miss_count: *mut u32,
    pub miss_pairs: *mut i32,
    pub max_misses: i32,
}

struct GpuResidencyGuard {
    resident: HostMapped<u8>,
    fallback: HostMapped<i32>,
    miss_count: HostMapped<u32>,
    miss_pairs: HostMapped<i32>,
    max_n_experts: usize,
    pairs: Vec<(usize, usize)>,
}

/// Default physical headroom floor (MiB) preserved while mapping new expert VMM chunks.
pub const DEFAULT_EXPERT_MIN_FREE_MIB: u64 = 4096;

/// File-to-VMM expert loading strategy (controls Linux page-cache double-buffering on Strix Halo).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpertIoMode {
    /// Default: `pread` + `posix_fadvise(POSIX_FADV_DONTNEED)`, keeping experts solely in VMM
    /// without double-buffering in the OS page cache across any filesystem.
    #[default]
    Auto,
    /// `O_DIRECT` 4 KiB-aligned `pread` into a reusable staging buffer (with automatic fallback
    /// to buffered `pread` + `POSIX_FADV_DONTNEED` when the filesystem rejects `O_DIRECT`).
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
    /// Default: disable dynamic expert caching (eager full-weight load) so decode graphs,
    /// grouped MMQ prefill, and pipelined MoE execution have zero overhead unless opted in.
    #[default]
    Off,
    /// Reserve VA for experts and dynamically map physical 2 MiB VMM chunks up to
    /// `MemAvailable - min_free_mib` (near-full residency when unloaded; cold eviction under pressure).
    Auto,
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
            mode: ExpertCacheMode::Off,
            evict: true,
            io: ExpertIoMode::Auto,
            min_free_mib: DEFAULT_EXPERT_MIN_FREE_MIB,
            min_slots: 0,
            profile: None,
        }
    }
}

impl ExpertCacheConfig {
    /// Reads optional environment overrides over unified defaults (`--expert-cache off`,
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
    resident_count: usize,
    stamps: Vec<u64>,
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

    fn unmapped_bytes_for_expert(&self, expert: usize) -> u64 {
        if self.resident[expert] {
            return 0;
        }
        let g = self.gran as u64;
        let (b0, b1) = self.expert_byte_span(expert);
        let vc0 = (b0 / g) as usize;
        let vc1 = b1.div_ceil(g) as usize;
        let mut new_chunks = 0u64;
        for vc in vc0..vc1 {
            if self.chunk_refs[vc] == 0 {
                new_chunks += 1;
            }
        }
        new_chunks * g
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
        self.resident_count += 1;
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
        self.resident_count = self.resident_count.saturating_sub(1);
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
    mem_probe: Box<dyn crate::probe::HostMemProbe>,
    stamp_clock: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    staging: Vec<u8>,
    guard: Option<GpuResidencyGuard>,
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
                resident_count: 0,
                stamps: vec![0; n_experts],
                pins: 0,
            });
        }
        Ok(Self {
            layers,
            config,
            mem_probe: Box::new(crate::probe::LinuxProcMemProbe::new()),
            stamp_clock: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            staging: vec![0u8; max_blob],
            guard: None,
        })
    }

    /// Initializes host-mapped GPU residency guard buffers for single-blob-per-layer MoE engines
    /// (e.g. `qwen4exp`, where gate/up/down are packed into one blob per `(layer, expert)`).
    pub fn init_gpu_guard_single(&mut self, device: DeviceId) -> bool {
        let pairs: Vec<(usize, usize)> = (0..self.layers.len()).map(|l| (l, l)).collect();
        self.init_gpu_guard(device, pairs)
    }

    /// Initializes host-mapped GPU residency guard buffers for speculative zero-sync MoE dispatch
    /// and HIP graph capture under partial expert residency.
    ///
    /// `pairs` lists every `(layer_a, layer_b)` sparse layer pair (e.g. `(gate_up, down)` or
    /// `(up, down)`) that shares one router `route_ids` tensor.
    pub fn init_gpu_guard(&mut self, device: DeviceId, pairs: Vec<(usize, usize)>) -> bool {
        let n_layers = self.layers.len();
        let max_n_experts = self.layers.iter().map(|l| l.n_experts).max().unwrap_or(0);
        if n_layers == 0 || max_n_experts == 0 || pairs.is_empty() {
            return false;
        }
        let Ok(resident) = HostMapped::<u8>::new(device, n_layers * max_n_experts) else {
            return false;
        };
        let Ok(mut fallback) = HostMapped::<i32>::new(device, n_layers) else {
            return false;
        };
        fallback.fill(-1);
        let Ok(miss_count) = HostMapped::<u32>::new(device, 1) else {
            return false;
        };
        let Ok(miss_pairs) = HostMapped::<i32>::new(device, GUARD_MAX_MISSES * 2) else {
            return false;
        };
        self.guard = Some(GpuResidencyGuard {
            resident,
            fallback,
            miss_count,
            miss_pairs,
            max_n_experts,
            pairs,
        });
        self.sync_guard_state();
        true
    }

    /// Synchronizes host-mapped GPU residency bitmaps and per-pair fallback expert IDs from
    /// `self.layers`. Only called when experts are mapped or evicted (never on hit).
    fn sync_guard_state(&mut self) {
        let Some(ref mut g) = self.guard else {
            return;
        };
        let stride = g.max_n_experts;
        for (li, l) in self.layers.iter().enumerate() {
            let base = li * stride;
            for (ei, &res) in l.resident.iter().enumerate() {
                g.resident[base + ei] = u8::from(res);
            }
        }
        for &(a, b) in &g.pairs {
            let fb = self
                .layers
                .get(a)
                .zip(self.layers.get(b))
                .and_then(|(la, lb)| {
                    la.resident
                        .iter()
                        .zip(lb.resident.iter())
                        .position(|(&ra, &rb)| ra && rb)
                })
                .map_or(-1i32, |e| e as i32);
            if a < g.fallback.len() {
                g.fallback[a] = fb;
            }
        }
    }

    /// True when the GPU residency guard is initialized and every registered `(a, b)` pair has at
    /// least one resident fallback expert (so full-model HIP graphs can safely execute even under
    /// partial residency).
    #[inline]
    pub fn guard_ready(&self) -> bool {
        self.guard.as_ref().is_some_and(|g| {
            !g.pairs.is_empty()
                && g.pairs
                    .iter()
                    .all(|&(a, _)| a < g.fallback.len() && g.fallback[a] >= 0)
        })
    }

    /// Resets the GPU-side speculative miss counter before launching a guarded step/graph.
    #[inline]
    pub fn reset_guard_misses(&mut self) {
        if let Some(ref mut g) = self.guard {
            g.miss_count[0] = 0;
        }
    }

    /// Returns GPU device pointers for launching `tk_expert_residency_guard` on a single layer
    /// (`resident_b = null`, for engines packing gate/up/down into one blob per `(layer, expert)`).
    pub fn guard_layer_ptrs(&self, layer: usize) -> Option<GuardLayerPtrs> {
        let g = self.guard.as_ref()?;
        let la = self.layers.get(layer)?;
        if layer >= g.fallback.len() {
            return None;
        }
        let res_base = g.resident.device_ptr() as *const u8;
        let fb_base = g.fallback.device_ptr() as *const i32;
        Some(GuardLayerPtrs {
            resident_a: unsafe { res_base.add(layer * g.max_n_experts) },
            resident_b: std::ptr::null(),
            n_experts: la.n_experts as i32,
            fallback_ptr: unsafe { fb_base.add(layer) },
            layer_id: layer as i32,
            miss_count: g.miss_count.device_ptr() as *mut u32,
            miss_pairs: g.miss_pairs.device_ptr() as *mut i32,
            max_misses: GUARD_MAX_MISSES as i32,
        })
    }

    /// Returns GPU device pointers for launching `tk_expert_residency_guard` /
    /// `tkn_expert_residency_guard` on the registered pair `(layer_a, layer_b)`.
    pub fn guard_pair_ptrs(&self, layer_a: usize, layer_b: usize) -> Option<GuardLayerPtrs> {
        let g = self.guard.as_ref()?;
        let la = self.layers.get(layer_a)?;
        if layer_b >= self.layers.len() || layer_a >= g.fallback.len() {
            return None;
        }
        let res_base = g.resident.device_ptr() as *const u8;
        let fb_base = g.fallback.device_ptr() as *const i32;
        Some(GuardLayerPtrs {
            resident_a: unsafe { res_base.add(layer_a * g.max_n_experts) },
            resident_b: unsafe { res_base.add(layer_b * g.max_n_experts) },
            n_experts: la.n_experts as i32,
            fallback_ptr: unsafe { fb_base.add(layer_a) },
            layer_id: layer_a as i32,
            miss_count: g.miss_count.device_ptr() as *mut u32,
            miss_pairs: g.miss_pairs.device_ptr() as *mut i32,
            max_misses: GUARD_MAX_MISSES as i32,
        })
    }

    /// Reads and resets any `(layer_a, expert_id)` misses recorded by the GPU guard during the
    /// just-completed step. Returns an empty `Vec` with zero allocation on the common hit path.
    pub fn take_guard_misses(&mut self) -> Vec<(usize, i32)> {
        let Some(ref mut g) = self.guard else {
            return Vec::new();
        };
        let raw_cnt = g.miss_count[0] as usize;
        if raw_cnt == 0 {
            return Vec::new();
        }
        let n = raw_cnt.min(GUARD_MAX_MISSES);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let lid = g.miss_pairs[i * 2];
            let eid = g.miss_pairs[i * 2 + 1];
            if lid >= 0 && eid >= 0 {
                out.push((lid as usize, eid));
            }
        }
        g.miss_count[0] = 0;
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Faults in all `(layer_a, expert_id)` misses (along with each `layer_a`'s registered partner
    /// `layer_b`) and updates the GPU residency guard bitmaps.
    pub fn fault_guard_misses<S: ExpertSource + ?Sized>(
        &mut self,
        misses: &[(usize, i32)],
        source: &mut S,
    ) -> Result<usize, String> {
        if misses.is_empty() {
            return Ok(0);
        }
        let pairs_map: Vec<(usize, usize)> = self
            .guard
            .as_ref()
            .map(|g| g.pairs.clone())
            .unwrap_or_default();
        let mut by_layer: std::collections::BTreeMap<usize, Vec<i32>> =
            std::collections::BTreeMap::new();
        for &(la, eid) in misses {
            by_layer.entry(la).or_default().push(eid);
        }
        let mut total_loaded = 0usize;
        for (la, mut ids) in by_layer {
            ids.sort_unstable();
            ids.dedup();
            let lb = pairs_map
                .iter()
                .find_map(|&(a, b)| (a == la && b != la).then_some(b));
            self.pin_layer(la);
            if let Some(b) = lb {
                self.pin_layer(b);
            }
            let r = self.ensure_experts(la, &ids, source).and_then(|n1| {
                if let Some(b) = lb {
                    self.ensure_experts(b, &ids, source).map(|n2| n1 + n2)
                } else {
                    Ok(n1)
                }
            });
            self.unpin_layer(la);
            if let Some(b) = lb {
                self.unpin_layer(b);
            }
            total_loaded += r?;
        }
        Ok(total_loaded)
    }

    /// Replaces the host memory probe used for `config.min_free_mib` enforcement.
    pub fn set_mem_probe(&mut self, probe: Box<dyn crate::probe::HostMemProbe>) {
        self.mem_probe = probe;
    }

    /// Evicts coldest unpinned experts when mapping `need_bytes` would push host `MemAvailable`
    /// below `config.min_free_mib`. Returns the eviction report (zero when headroom suffices).
    pub fn enforce_min_free(&mut self, need_bytes: u64) -> EvictReport {
        if !self.config.evict || self.config.min_free_mib == 0 || need_bytes == 0 {
            return EvictReport::default();
        }
        let Ok(avail) = self.mem_probe.mem_available_bytes() else {
            return EvictReport::default();
        };
        let floor = self.config.min_free_mib.saturating_mul(1 << 20);
        let deficit = floor
            .saturating_add(need_bytes)
            .saturating_sub(avail as u64);
        if deficit == 0 {
            return EvictReport::default();
        }
        self.evict_coldest(deficit)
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
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    #[inline]
    pub fn is_resident(&self, layer: usize, expert: usize) -> bool {
        self.layers
            .get(layer)
            .and_then(|l| l.resident.get(expert))
            .copied()
            .unwrap_or(false)
    }

    /// Lowest non-null virtual base address across all layers (used by kernels that address all
    /// layers as `base + slot_off_d[slot]` with `u64` byte offsets).
    pub fn min_base_ptr(&self) -> *mut u8 {
        self.layers
            .iter()
            .map(|l| l.vmm.base() as usize)
            .filter(|&a| a != 0)
            .min()
            .unwrap_or(0) as *mut u8
    }

    /// Builds static identity `(d_res, slot_off_d)` tables relative to [`Self::min_base_ptr`] so
    /// indirection-table MoE kernels (`qwen4exp`) can address sparse VMM directly with zero
    /// kernel ABI changes and zero runtime `d_res` re-uploads.
    pub fn build_identity_slot_offsets(&self) -> (Vec<i32>, Vec<u64>) {
        let base = self.min_base_ptr() as u64;
        let total: usize = self.layers.iter().map(|l| l.n_experts).sum();
        let mut d_res = Vec::with_capacity(total);
        let mut slot_off = Vec::with_capacity(total);
        let mut slot = 0i32;
        for l in &self.layers {
            let l_base = l.vmm.base() as u64;
            let rel_layer = l_base.saturating_sub(base);
            for &(off, _) in &l.spans {
                d_res.push(slot);
                slot_off.push(rel_layer.saturating_add(off));
                slot += 1;
            }
        }
        (d_res, slot_off)
    }

    /// Faults every expert across all layers into VMM (used for eager/full-slot warmup).
    pub fn warm_all<S: ExpertSource + ?Sized>(&mut self, source: &mut S) -> Result<usize, String> {
        let mut total = 0usize;
        for l in 0..self.layers.len() {
            let ids: Vec<i32> = (0..self.layers[l].n_experts as i32).collect();
            self.pin_layer(l);
            let r = self.ensure_experts(l, &ids, source);
            self.unpin_layer(l);
            total += r?;
        }
        Ok(total)
    }

    /// Seeds hot experts from a `STRP` v1 profile file (hottest first) up to `Slots(cap)` or
    /// `min_free_mib` headroom.
    pub fn warm_from_profile<S: ExpertSource + ?Sized>(
        &mut self,
        path: &str,
        source: &mut S,
    ) -> Result<usize, String> {
        let n_layers = self.layers.len() as i64;
        let n_expert = self.layers.first().map_or(0, |l| l.n_experts) as i64;
        let (ranked, _) = crate::expert_cache::read_expert_profile(path, n_layers, n_expert)?;
        let cap = match self.config.mode {
            ExpertCacheMode::Slots(n) => n,
            ExpertCacheMode::Auto | ExpertCacheMode::Off => ranked.len(),
        };
        let mut loaded = 0usize;
        for (l, e) in ranked.into_iter().take(cap) {
            if l < 0 || e < 0 {
                continue;
            }
            loaded += self.ensure_experts(l as usize, &[e], source)?;
        }
        Ok(loaded)
    }

    /// True when every expert in `layer` is currently mapped in VMM (zero host sync needed).
    #[inline]
    pub fn layer_all_resident(&self, layer: usize) -> bool {
        self.layers
            .get(layer)
            .is_some_and(|l| l.n_experts > 0 && l.resident_count == l.n_experts)
    }

    /// True when every expert in every layer is currently mapped in VMM (full-model HIP graphs
    /// and zero-sync MoE dispatch are safe until a subsequent `evict_coldest` / `SHRINK`).
    #[inline]
    pub fn all_resident(&self) -> bool {
        !self.layers.is_empty()
            && self
                .layers
                .iter()
                .all(|l| l.n_experts > 0 && l.resident_count == l.n_experts)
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
                self.hits += 1;
                continue;
            }
            self.misses += 1;
            let blob_len = source.blob_bytes(layer, e);
            if blob_len > self.staging.len() {
                self.staging.resize(blob_len, 0);
            }
            source.read_into(layer, e, &mut self.staging[..blob_len])?;
            if let ExpertCacheMode::Slots(cap) = self.config.mode {
                self.enforce_slot_cap(cap.saturating_sub(1));
            }
            let need_bytes = self.layers[layer].unmapped_bytes_for_expert(e);
            if need_bytes > 0 {
                self.enforce_min_free(need_bytes);
            }
            self.layers[layer].map_expert(e)?;
            let (exp_off, exp_end) = self.layers[layer].expert_byte_span(e);
            let copy_len = blob_len.min((exp_end.saturating_sub(exp_off)) as usize);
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
            loaded += 1;
        }
        if loaded > 0 {
            self.sync_guard_state();
        }
        Ok(loaded)
    }

    /// Evicts coldest unpinned experts until total resident experts `<= max_resident`
    /// (still honoring `config.min_slots`). Used to enforce [`ExpertCacheMode::Slots`].
    fn enforce_slot_cap(&mut self, max_resident: usize) -> EvictReport {
        let floor_slots = max_resident.max(self.config.min_slots);
        let mut resident_total: usize = self
            .layers
            .iter()
            .map(|l| l.resident.iter().filter(|&&r| r).count())
            .sum();
        if resident_total <= floor_slots {
            return EvictReport::default();
        }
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
        if cands.is_empty() {
            return EvictReport::default();
        }
        cands.sort_unstable();
        if self.layers.iter().any(|l| !l.vmm.base().is_null()) {
            unsafe {
                let _ = hipDeviceSynchronize();
            }
        }
        let mut report = EvictReport::default();
        for (_, li, ei) in cands {
            if resident_total <= floor_slots {
                break;
            }
            let unmapped = self.layers[li].unmap_expert(ei);
            let bytes = (unmapped as u64).saturating_mul(self.layers[li].gran as u64);
            resident_total -= 1;
            self.evictions += 1;
            report.slots += 1;
            report.chunks_unmapped += unmapped;
            report.bytes = report.bytes.saturating_add(bytes);
        }
        if report.slots > 0 {
            self.sync_guard_state();
        }
        report
    }

    /// Evicts coldest unpinned experts across all layers in LRU + chunk-grouped order until
    /// `freed >= target_bytes`, never dropping total resident experts below `config.min_slots`.
    pub fn evict_coldest(&mut self, target_bytes: u64) -> EvictReport {
        if !self.config.evict {
            return EvictReport::default();
        }
        let mut resident_total: usize = self
            .layers
            .iter()
            .map(|l| l.resident.iter().filter(|&&r| r).count())
            .sum();
        if resident_total <= self.config.min_slots {
            return EvictReport::default();
        }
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
        if cands.is_empty() {
            return EvictReport::default();
        }
        // Coldest first; tie-break by (layer, expert) so adjacent experts sharing a 2 MiB VMM
        // chunk unmap together.
        cands.sort_unstable();

        // Drain in-flight GPU work before unmapping real VMM chunks so no prior layer's async
        // MoE kernel can touch a chunk freed during eviction.
        if self.layers.iter().any(|l| !l.vmm.base().is_null()) {
            unsafe {
                let _ = hipDeviceSynchronize();
            }
        }

        let mut report = EvictReport::default();
        for (_, li, ei) in cands {
            if resident_total <= self.config.min_slots {
                break;
            }
            if target_bytes > 0 && report.bytes >= target_bytes {
                break;
            }
            let unmapped = self.layers[li].unmap_expert(ei);
            let bytes = (unmapped as u64).saturating_mul(self.layers[li].gran as u64);
            resident_total -= 1;
            self.evictions += 1;
            report.slots += 1;
            report.chunks_unmapped += unmapped;
            report.bytes = report.bytes.saturating_add(bytes);
        }
        if report.slots > 0 {
            self.sync_guard_state();
        }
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

#[cfg(unix)]
const DIRECT_ALIGN: usize = 4096;

#[cfg(unix)]
struct AlignedBuf {
    ptr: *mut u8,
    cap: usize,
}

#[cfg(unix)]
// SAFETY: owns its heap allocation exclusively; never aliased across threads without `&mut`.
unsafe impl Send for AlignedBuf {}

#[cfg(unix)]
impl AlignedBuf {
    fn new() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            cap: 0,
        }
    }

    fn ensure(&mut self, len: usize) -> Result<&mut [u8], std::io::Error> {
        extern "C" {
            fn posix_memalign(out: *mut *mut c_void, align: usize, size: usize) -> i32;
            fn free(ptr: *mut c_void);
        }
        if len == 0 {
            return Ok(&mut []);
        }
        let aligned = len.next_multiple_of(DIRECT_ALIGN);
        if aligned > self.cap {
            let mut p: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { posix_memalign(&mut p, DIRECT_ALIGN, aligned) };
            if rc != 0 || p.is_null() {
                return Err(std::io::Error::from_raw_os_error(rc));
            }
            if !self.ptr.is_null() {
                unsafe { free(self.ptr.cast()) };
            }
            self.ptr = p.cast::<u8>();
            self.cap = aligned;
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, aligned) })
    }
}

#[cfg(unix)]
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        extern "C" {
            fn free(ptr: *mut c_void);
        }
        if !self.ptr.is_null() {
            unsafe { free(self.ptr.cast()) };
        }
    }
}

#[cfg(unix)]
struct DirectFd(i32);

#[cfg(unix)]
impl Drop for DirectFd {
    fn drop(&mut self) {
        extern "C" {
            fn close(fd: i32) -> i32;
        }
        if self.0 >= 0 {
            unsafe {
                let _ = close(self.0);
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn open_direct_fd(path: &std::path::Path) -> Option<DirectFd> {
    use std::os::unix::ffi::OsStrExt;
    const O_RDONLY: i32 = 0;
    const O_DIRECT: i32 = 0o40000;
    const O_CLOEXEC: i32 = 0o2000000;
    extern "C" {
        fn open(pathname: *const std::os::raw::c_char, flags: i32, ...) -> i32;
    }
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let fd = unsafe { open(c_path.as_ptr(), O_RDONLY | O_DIRECT | O_CLOEXEC) };
    if fd >= 0 {
        return Some(DirectFd(fd));
    }
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        let err = std::io::Error::last_os_error();
        eprintln!(
            "expert-io: O_DIRECT open failed for {} ({err}); falling back to pread + POSIX_FADV_DONTNEED",
            path.display()
        );
    }
    None
}

#[cfg(all(unix, not(target_os = "linux")))]
fn open_direct_fd(_path: &std::path::Path) -> Option<DirectFd> {
    None
}

#[cfg(unix)]
fn pread_direct_exact(
    fd: i32,
    aligned_buf: &mut AlignedBuf,
    off: u64,
    blob_b: usize,
    dst: &mut [u8],
) -> Result<(), std::io::Error> {
    extern "C" {
        fn pread(fd: i32, buf: *mut c_void, count: usize, offset: i64) -> isize;
    }
    const EINTR: i32 = 4;
    if blob_b == 0 {
        return Ok(());
    }
    let align = DIRECT_ALIGN as u64;
    let aligned_off = off & !(align - 1);
    let lead = (off - aligned_off) as usize;
    let need_end = lead + blob_b;
    let aligned_len = need_end.next_multiple_of(DIRECT_ALIGN);
    let buf = aligned_buf.ensure(aligned_len)?;
    let mut got = 0usize;
    while got < aligned_len {
        let n = unsafe {
            pread(
                fd,
                buf.as_mut_ptr().add(got).cast(),
                aligned_len - got,
                (aligned_off + got as u64) as i64,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            break;
        }
        got += n as usize;
    }
    if got < need_end {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "short O_DIRECT pread",
        ));
    }
    dst[..blob_b].copy_from_slice(&buf[lead..need_end]);
    Ok(())
}

struct ReaderSlot {
    file: std::fs::File,
    #[cfg(unix)]
    direct_fd: Option<DirectFd>,
    #[cfg(unix)]
    aligned_buf: AlignedBuf,
    drop_page_cache: bool,
}

impl ReaderSlot {
    fn open(path: &std::path::Path, io: ExpertIoMode, tag: &str) -> Result<Self, String> {
        let file = std::fs::File::open(path)
            .map_err(|e| format!("{tag}: open {}: {e}", path.display()))?;
        #[cfg(unix)]
        let direct_fd = if matches!(io, ExpertIoMode::Direct) {
            open_direct_fd(path)
        } else {
            None
        };
        #[cfg(unix)]
        let drop_page_cache = direct_fd.is_none() && !matches!(io, ExpertIoMode::Mmap);
        #[cfg(not(unix))]
        let drop_page_cache = !matches!(io, ExpertIoMode::Mmap);
        Ok(Self {
            file,
            #[cfg(unix)]
            direct_fd,
            #[cfg(unix)]
            aligned_buf: AlignedBuf::new(),
            drop_page_cache,
        })
    }

    #[cfg(unix)]
    fn read_exact_at(
        &mut self,
        off: u64,
        blob_b: usize,
        dst: &mut [u8],
        ctx: &str,
    ) -> Result<(), String> {
        use std::os::unix::fs::FileExt;
        const EINVAL: i32 = 22;
        if let Some(ref dfd) = self.direct_fd {
            match pread_direct_exact(dfd.0, &mut self.aligned_buf, off, blob_b, dst) {
                Ok(()) => return Ok(()),
                Err(e) if e.raw_os_error() == Some(EINVAL) => {
                    // Filesystem rejected O_DIRECT alignment at read time; downgrade permanently
                    // to buffered pread + POSIX_FADV_DONTNEED so subsequent reads succeed cleanly.
                    eprintln!(
                        "expert-io: O_DIRECT pread returned EINVAL ({ctx}); falling back to pread + POSIX_FADV_DONTNEED"
                    );
                    self.direct_fd = None;
                    self.drop_page_cache = true;
                }
                Err(e) => return Err(format!("{ctx}: O_DIRECT pread: {e}")),
            }
        }
        self.file
            .read_exact_at(&mut dst[..blob_b], off)
            .map_err(|e| format!("{ctx}: pread: {e}"))?;
        if self.drop_page_cache {
            fadvise_dontneed(&self.file, off, blob_b);
        }
        Ok(())
    }
}

/// Multi-shard file-backed [`ExpertSource`] reading `(layer, expert)` blobs via `pread` +
/// optional `POSIX_FADV_DONTNEED`, or `O_DIRECT` (with aligned staging buffer and fallback)
/// when `io == ExpertIoMode::Direct`.
pub struct ShardedExpertSource {
    readers: Vec<ReaderSlot>,
    /// Per-layer `(shard_idx, base_file_offset, n_experts, expert_bytes)`.
    layout: Vec<(usize, u64, usize, usize)>,
}

impl ShardedExpertSource {
    pub fn open(
        shard_paths: &[std::path::PathBuf],
        layout: Vec<(usize, u64, usize, usize)>,
        io: ExpertIoMode,
    ) -> Result<Self, String> {
        let mut readers = Vec::with_capacity(shard_paths.len());
        for p in shard_paths {
            readers.push(ReaderSlot::open(p, io, "ShardedExpertSource")?);
        }
        Ok(Self { readers, layout })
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
        let reader = self
            .readers
            .get_mut(shard_idx)
            .ok_or_else(|| format!("ShardedExpertSource: shard {shard_idx} out of range"))?;
        let off = base_off.saturating_add((expert as u64) * (blob_b as u64));
        reader.read_exact_at(
            off,
            blob_b,
            dst,
            &format!("ShardedExpertSource ({layer}, {expert})"),
        )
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
/// optional `POSIX_FADV_DONTNEED`, or `O_DIRECT` (with aligned staging buffer and fallback)
/// when `io == ExpertIoMode::Direct`.
/// Supports both fixed-stride and variable-bitrate per-expert spans.
pub struct FileExpertSource {
    reader: ReaderSlot,
    /// Per-layer list of `(absolute_file_offset, byte_len)` for each expert.
    spans: Vec<Vec<(u64, usize)>>,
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
        let reader = ReaderSlot::open(path, io, "FileExpertSource")?;
        Ok(Self { reader, spans })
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
        self.reader.read_exact_at(
            off,
            blob_b,
            dst,
            &format!("FileExpertSource ({layer}, {expert})"),
        )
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
        assert_eq!(def.mode, ExpertCacheMode::Off);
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
            resident_count: 2,
            stamps: vec![1, 2],
            pins: 0,
        };
        assert_eq!(l.mapped_bytes(), 2 << 20);
        assert_eq!(l.unmap_expert(0), 0); // chunk still held by expert 1
        assert_eq!(l.chunk_refs, vec![1]);
        assert_eq!(l.resident_count, 1);
        assert!(!l.resident[0] && l.resident[1]);
    }

    #[test]
    fn enforce_min_free_evicts_coldest_unpinned_experts() {
        let gran = 2usize << 20;
        let mk_layer = |stamp0: u64, stamp1: u64, pins: i32| SparseLayer {
            n_experts: 2,
            spans: vec![(0, gran as u64), (gran as u64, gran as u64)],
            stride: gran,
            vmm: VmmRange::default(),
            gran,
            chunk_refs: vec![1, 1],
            resident: vec![true, true],
            resident_count: 2,
            stamps: vec![stamp0, stamp1],
            pins,
        };
        let cfg = ExpertCacheConfig {
            min_free_mib: 100,
            min_slots: 1,
            evict: true,
            ..ExpertCacheConfig::default()
        };
        let probe = crate::probe::MockMemProbe::new(105 << 20);
        let mut cache = SparseVmmExpertCache {
            layers: vec![
                mk_layer(10, 40, 0), // layer 0: unpinned, expert 0 coldest
                mk_layer(1, 2, 1),   // layer 1: pinned (must survive even though older)
            ],
            config: cfg,
            mem_probe: Box::new(probe.clone()),
            stamp_clock: 50,
            hits: 0,
            misses: 0,
            evictions: 0,
            staging: Vec::new(),
            guard: None,
        };

        // Headroom 105 MiB vs floor 100 MiB + 2 MiB need = 102 MiB -> no eviction.
        assert_eq!(cache.enforce_min_free(2 << 20).bytes, 0);

        // Drop available to 99 MiB: need 2 MiB -> deficit = 100 + 2 - 99 = 3 MiB -> 2 chunks (4 MiB).
        probe.set_available_bytes(99 << 20);
        let rep = cache.enforce_min_free(2 << 20);
        assert_eq!(rep.slots, 2);
        assert_eq!(rep.bytes, 4 << 20);
        // Layer 0 evicted; pinned layer 1 untouched.
        assert!(!cache.layers[0].resident[0] && !cache.layers[0].resident[1]);
        assert!(cache.layers[1].resident[0] && cache.layers[1].resident[1]);
    }

    #[test]
    fn enforce_slot_cap_evicts_coldest_unpinned_to_target() {
        let gran = 2usize << 20;
        let mk_layer = |stamp0: u64, stamp1: u64, pins: i32| SparseLayer {
            n_experts: 2,
            spans: vec![(0, gran as u64), (gran as u64, gran as u64)],
            stride: gran,
            vmm: VmmRange::default(),
            gran,
            chunk_refs: vec![1, 1],
            resident: vec![true, true],
            resident_count: 2,
            stamps: vec![stamp0, stamp1],
            pins,
        };
        let cfg = ExpertCacheConfig {
            mode: ExpertCacheMode::Slots(3),
            min_slots: 1,
            evict: true,
            ..ExpertCacheConfig::default()
        };
        let mut cache = SparseVmmExpertCache {
            layers: vec![mk_layer(5, 30, 0), mk_layer(1, 2, 1)],
            config: cfg,
            mem_probe: Box::new(crate::probe::MockMemProbe::new(1 << 30)),
            stamp_clock: 50,
            hits: 0,
            misses: 0,
            evictions: 0,
            staging: Vec::new(),
            guard: None,
        };
        assert!(cache.all_resident());
        assert!(cache.layer_all_resident(0));
        // 4 resident -> enforce_slot_cap(3) evicts only coldest unpinned (layer 0, expert 0).
        let rep = cache.enforce_slot_cap(3);
        assert_eq!(rep.slots, 1);
        assert_eq!(rep.bytes, gran as u64);
        assert!(!cache.all_resident());
        assert!(!cache.layer_all_resident(0));
        assert!(cache.layer_all_resident(1));
        assert!(!cache.layers[0].resident[0] && cache.layers[0].resident[1]);
        assert!(cache.layers[1].resident[0] && cache.layers[1].resident[1]);
    }

    #[test]
    fn gpu_residency_guard_tracks_fallback_and_misses() {
        let gran = 2usize << 20;
        let mk_layer = |res: [bool; 2]| SparseLayer {
            n_experts: 2,
            spans: vec![(0, gran as u64), (gran as u64, gran as u64)],
            stride: gran,
            vmm: VmmRange::default(),
            gran,
            chunk_refs: vec![i32::from(res[0]), i32::from(res[1])],
            resident: res.to_vec(),
            resident_count: usize::from(res[0]) + usize::from(res[1]),
            stamps: vec![1, 2],
            pins: 0,
        };
        let mut cache = SparseVmmExpertCache {
            layers: vec![mk_layer([false, true]), mk_layer([false, true])],
            config: ExpertCacheConfig::default(),
            mem_probe: Box::new(crate::probe::MockMemProbe::new(1 << 30)),
            stamp_clock: 10,
            hits: 0,
            misses: 0,
            evictions: 0,
            staging: Vec::new(),
            guard: None,
        };
        assert!(!cache.guard_ready());
        assert!(cache.init_gpu_guard(DeviceId(0), vec![(0, 1)]));
        // Expert 1 is resident in both layer 0 and layer 1 -> fallback = 1 -> guard ready!
        assert!(cache.guard_ready());
        let ptrs = cache.guard_pair_ptrs(0, 1).expect("guard ptrs");
        assert_eq!(ptrs.layer_id, 0);
        assert_eq!(ptrs.n_experts, 2);
        // Simulate GPU guard recording a miss on (layer 0, expert 0).
        if let Some(ref mut g) = cache.guard {
            g.miss_pairs[0] = 0;
            g.miss_pairs[1] = 0;
            g.miss_pairs[2] = 0;
            g.miss_pairs[3] = 0; // duplicate
            g.miss_count[0] = 2;
        }
        let misses = cache.take_guard_misses();
        assert_eq!(misses, vec![(0, 0)]);
        assert!(cache.take_guard_misses().is_empty());
        // Evicting expert 1 leaves no resident fallback -> guard_ready flips to false.
        let _ = cache.evict_coldest(0);
        assert!(!cache.guard_ready());
    }

    #[test]
    fn direct_and_sharded_expert_source_round_trip_unaligned() {
        let dir = std::path::PathBuf::from("/tmp/opencode")
            .join(format!("talus_direct_io_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("experts.bin");
        let data: Vec<u8> = (0..(16384 + 333)).map(|i| (i * 37 % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();

        // Variable unaligned spans tested under both Auto (pread+fadvise) and Direct (O_DIRECT/fallback).
        let spans = vec![vec![(123u64, 517usize), (4090u64, 5000usize)]];
        for mode in [ExpertIoMode::Auto, ExpertIoMode::Direct] {
            let mut src = FileExpertSource::open_variable(&path, spans.clone(), mode).unwrap();
            let mut out = vec![0u8; 5000];
            src.read_into(0, 0, &mut out[..517]).unwrap();
            assert_eq!(&out[..517], &data[123..123 + 517]);
            src.read_into(0, 1, &mut out[..5000]).unwrap();
            assert_eq!(&out[..5000], &data[4090..4090 + 5000]);
        }

        // ShardedExpertSource reading fixed-stride unaligned offset with Direct mode.
        let mut sh = ShardedExpertSource::open(
            std::slice::from_ref(&path),
            vec![(0, 777u64, 3, 1500)],
            ExpertIoMode::Direct,
        )
        .unwrap();
        let mut out = vec![0u8; 1500];
        sh.read_into(0, 2, &mut out).unwrap();
        let s = 777 + 2 * 1500;
        assert_eq!(&out, &data[s..s + 1500]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
