//! The elastic VRAM K/V pool (`--kv-pool-tokens` without `--kv-resident`), ported from
//! `src/core/kv_pool.cpp` (CPP_REMOVAL_PLAN Cut 2B step 2): one shared pool for every session/lane,
//! backed either by an eager `hipMalloc` arena or - under `--kv-grow` - by a reserved address range
//! ([`talus_hip::vmm::VmmRange`]) whose physical chunks map on demand as lanes reserve capacity.
//!
//! The chunk-table bookkeeping is [`KvChunkMap`] (already this crate); what lives here is the part
//! `kv_pool.cpp` kept for itself: per-layer array offsets, the VMM-chunk reference counts shared by
//! arrays that overlap a granularity chunk, the zero-on-map memsets, and the `retain_chunks`
//! warm-reuse hysteresis (`TALUS_KV_GROW_RETAIN_CHUNKS`, default 16 chunks ~ 640 MiB). The host-RAM
//! streaming backend (`--kv-resident`) stays in C++ for now: it binds kernel-side `KvHostPools`.
//!
//! Lane tables changed here are NOT uploaded to device memory by this module - the serve bridge
//! re-uploads after every `version()` bump (the C++ `uploaded_or_die` step).

use std::ffi::c_void;

use hip_sys::{
    hipFree, hipMalloc, hipMemset, hipMemsetAsync, hipSetDevice, hipStreamCreateWithFlags,
    hipStreamDestroy, hipStreamNonBlocking, hipStreamSynchronize, hipStream_t, hipSuccess,
};
use talus_hip::vmm::{VmmChunk, VmmRange};

use crate::kv_pool::{KvChunkMap, LaneId};

/// 1024 blocks per chunk (`KvPool::kChunkShift`).
pub const CHUNK_SHIFT: u32 = 10;

pub use talus_core_api::KvFormat;

/// The pool's sizing inputs (the C++ `qsa_shapes(g)` slice this code reads).
#[derive(Debug, Clone, Copy)]
pub struct Shapes {
    pub n_head_kv: usize,
    pub page_size: usize,
    pub head_dim: usize,
}

/// Bytes per head for one Q4 row: `(head_dim / 32) * 18` (`kv_q4.hpp`'s `block_q4_0`).
fn q4_bytes_per_head(head_dim: usize) -> u64 {
    (head_dim as u64 / 32) * 18
}

/// Bytes per KV chunk (1024 pages) of each array a layer owns, in `assign_vram_ptrs` order.
pub fn per_chunk_bytes(s: Shapes, fmt: KvFormat) -> Vec<u64> {
    let rows = ((s.n_head_kv * s.page_size) as u64) << CHUNK_SHIFT;
    let q4_row = q4_bytes_per_head(s.head_dim);
    let scale_row = (s.head_dim / 64) as u64 * 2;
    match fmt {
        KvFormat::None => Vec::new(),
        KvFormat::Hybrid => vec![rows * s.head_dim as u64, rows * scale_row, rows * q4_row],
        KvFormat::Q4 => vec![rows * q4_row, rows * q4_row],
        KvFormat::Int8 => vec![
            rows * s.head_dim as u64,
            rows * s.head_dim as u64,
            rows * scale_row,
            rows * scale_row,
        ],
        KvFormat::RhtK4V4 => vec![
            rows * (s.head_dim as u64 / 2),
            rows * (s.head_dim as u64 / 2),
            rows * scale_row,
            rows * scale_row,
        ],
        KvFormat::RhtK4V2 => vec![
            rows * (s.head_dim as u64 / 2),
            rows * (s.head_dim as u64 / 4),
            rows * scale_row,
            rows * scale_row,
        ],
        KvFormat::RhtK2V2 => vec![
            rows * (s.head_dim as u64 / 4),
            rows * (s.head_dim as u64 / 4),
            rows * scale_row,
            rows * scale_row,
        ],
        KvFormat::F16 => vec![rows * s.head_dim as u64 * 2, rows * s.head_dim as u64 * 2],
    }
}

/// One QSA layer's share of the pool: an eager arena or a reserved VMM range, with the byte layout.
struct LayerPool {
    /// Eager mode (`--kv-pool-tokens` without `--kv-grow`): one zeroed `hipMalloc` arena.
    arena: *mut c_void,
    /// Grow mode: the reserved range; chunks map on demand.
    vmm: Option<VmmRange>,
    /// This layer's K/V format (the pointer-assignment arm and `present`).
    fmt: KvFormat,
    /// Per-array byte offset in the arena/range (VMM-granularity aligned under grow).
    off: Vec<u64>,
    /// Bytes per KV chunk of each array.
    per_chunk: Vec<u64>,
    /// Per VMM granularity chunk: how many mapped KV chunks overlap it (grow mode only).
    refs: Vec<i32>,
    total_bytes: u64,
}

impl LayerPool {
    /// The C++ `VramLayer::present`: the layer owns at least one pool array.
    fn present(&self) -> bool {
        !self.off.is_empty()
    }

    /// The eight QSA pointers this layer's arrays sit at (the C++ `assign_vram_ptrs` arms); nulls where
    /// the format has no such array. `base` is the arena or VMM-range base.
    fn assign(&self, base: usize) -> ([usize; 8], bool) {
        // order: k_pool, v_pool, k_q, v_q, k_scale, v_scale, k_q4, v_q4 (0 = null)
        let mut out = [0usize; 8];
        match self.fmt {
            KvFormat::Hybrid => {
                out[2] = base + self.off[0] as usize; // k_q (int8)
                out[4] = base + self.off[1] as usize; // k_scale (fp16)
                out[7] = base + self.off[2] as usize; // v_q4
            }
            KvFormat::Q4 => {
                out[6] = base + self.off[0] as usize; // k_q4
                out[7] = base + self.off[1] as usize; // v_q4
            }
            KvFormat::Int8 => {
                out[2] = base + self.off[0] as usize; // k_q
                out[3] = base + self.off[1] as usize; // v_q
                out[4] = base + self.off[2] as usize; // k_scale
                out[5] = base + self.off[3] as usize; // v_scale
            }
            KvFormat::RhtK4V4 => {
                out[6] = base + self.off[0] as usize; // k_q4 (4-bit LM4)
                out[7] = base + self.off[1] as usize; // v_q4 (4-bit LM4)
                out[4] = base + self.off[2] as usize; // k_scale (fp16 RMS/64)
                out[5] = base + self.off[3] as usize; // v_scale (fp16 RMS/64)
            }
            KvFormat::RhtK4V2 => {
                out[6] = base + self.off[0] as usize; // k_q4 (4-bit LM4)
                out[3] = base + self.off[1] as usize; // v_q  (2-bit LM2)
                out[4] = base + self.off[2] as usize; // k_scale
                out[5] = base + self.off[3] as usize; // v_scale
            }
            KvFormat::RhtK2V2 => {
                out[2] = base + self.off[0] as usize; // k_q  (2-bit LM2)
                out[6] = base + self.off[0] as usize; // k_q4 sentinel alias
                out[3] = base + self.off[1] as usize; // v_q  (2-bit LM2)
                out[4] = base + self.off[2] as usize; // k_scale
                out[5] = base + self.off[3] as usize; // v_scale
            }
            KvFormat::F16 => {
                out[0] = base + self.off[0] as usize; // k_pool (fp16)
                out[1] = base + self.off[1] as usize; // v_pool
            }
            KvFormat::None => {}
        }
        (out, self.present())
    }
}

impl Drop for LayerPool {
    fn drop(&mut self) {
        if !self.arena.is_null() {
            // SAFETY: `arena` came from `hipMalloc` and is freed exactly once here.
            let _ = unsafe { hipFree(self.arena) };
            self.arena = std::ptr::null_mut();
        }
        // `vmm: Option<VmmRange>` releases its reservation on drop.
    }
}

/// One stage of the layer split: a device, its zeroing stream and its QSA layers' pool shares.
struct Stage {
    device: i32,
    qsa_ord0: i64,
    qsa_alloc: i64,
    stream: hipStream_t,
    layers: Vec<LayerPool>,
}

impl Drop for Stage {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            // SAFETY: the stream came from `hipStreamCreateWithFlags` and is destroyed once here.
            let _ = unsafe { hipStreamDestroy(self.stream) };
            self.stream = std::ptr::null_mut();
        }
    }
}

/// One stage's init inputs: where its layers run, the reference session's QSA ordinal range, and which
/// K/V format each layer owns (`KvFormat::None`: no pool storage for it).
pub struct StageInit {
    pub device: i32,
    pub qsa_ord0: i64,
    pub formats: Vec<KvFormat>,
}

/// One session of a lane: the page tables its QSA layers map through (VRAM-pool mode; the C++ `Part`).
struct Part {
    device: i32,
    stage: usize,
    n_pages: i64,
    page_tables: Vec<*mut i32>,
}

/// A lane: its chunk-map id and the sessions attached to it, by stage.
struct LaneRec {
    /// The `SessionState*` this lane was opened for (stage 0) and every later stage's session.
    ss_ptrs: Vec<usize>,
    id: LaneId,
    parts: Vec<Part>,
}

/// One QSA layer's bind input, as the C++ shim reads it from `QsaState`.
#[derive(Clone, Copy)]
pub struct BindLayerIn {
    pub kv_mode: i32,
    pub page_table: *mut i32,
    pub n_pages: i64,
}

/// One QSA layer's bind output: the pool pointers and table metadata to write into `QsaState`
/// (the wiring values; every policy decision already happened).
#[derive(Clone, Copy, Default)]
pub struct BindOut {
    pub k_pool: *mut c_void,
    pub v_pool: *mut c_void,
    pub k_q: *mut i8,
    pub v_q: *mut i8,
    pub k_scale: *mut u16,
    pub v_scale: *mut u16,
    pub k_q4: *mut u8,
    pub v_q4: *mut u8,
    pub chunk_host: *const i32,
    pub chunk_shift: i32,
    pub kv_shared_vram: i32,
}

/// The elastic VRAM pool: [`KvChunkMap`] lanes over per-layer VMM/arena arrays with warm-reuse
/// hysteresis (the C++ `KvPool`'s VRAM half).
pub struct KvVmmPool {
    map: KvChunkMap,
    grow: bool,
    /// Usable chunks (`map.n_chunks()`); chunk ids `0..=n`, `n` being the always-mapped trash.
    n_chunks: usize,
    page_size: usize,
    gran: usize,
    retain_limit: usize,
    stages: Vec<Stage>,
    /// Per KV chunk (including trash): its VMM chunks are mapped (grow mode only).
    chunk_mapped: Vec<bool>,
    /// Free chunks kept mapped for warm reuse (FIFO; evicted past `retain_limit`).
    retained_free: Vec<i32>,
    virtual_bytes: u64,
    /// Open lanes by attach order (the C++ `lanes_`), each keyed by its sessions' pointers.
    lanes: Vec<LaneRec>,
}

// SAFETY: raw device handles owned by this pool; the serve bridge serialises access like the C++
// `KvPool::mu_` did.
unsafe impl Send for KvVmmPool {}

impl Default for KvVmmPool {
    fn default() -> Self {
        Self {
            map: KvChunkMap::new(),
            grow: false,
            n_chunks: 0,
            page_size: 0,
            gran: 0,
            retain_limit: 16,
            stages: Vec::new(),
            chunk_mapped: Vec::new(),
            retained_free: Vec::new(),
            virtual_bytes: 0,
            lanes: Vec::new(),
        }
    }
}

impl Drop for KvVmmPool {
    fn drop(&mut self) {
        self.reset();
    }
}

/// Runs `f` with the pool's stage device current (the C++ `OnDevice` guard), restoring the previous one.
fn with_device<T>(dev: i32, f: impl FnOnce() -> T) -> T {
    let mut prev: i32 = 0;
    // SAFETY: `prev` is a valid out-param.
    let _ = unsafe { hip_sys::hipGetDevice(&mut prev) };
    // SAFETY: switching the thread's current device is always safe; it is restored below.
    let _ = unsafe { hipSetDevice(dev) };
    let out = f();
    // SAFETY: as above.
    let _ = unsafe { hipSetDevice(prev) };
    out
}

impl KvVmmPool {
    /// Allocates or reserves the pool: `tokens` cells per layer, rounded up to whole chunks, plus the
    /// trash chunk. `grow` backs chunks lazily with VMM instead of one arena per layer. False-equivalent
    /// errors carry the C++ messages so the server log stays comparable.
    pub fn init(
        &mut self,
        shapes: Shapes,
        stages_in: &[StageInit],
        tokens: i64,
        grow: bool,
    ) -> Result<(), String> {
        self.reset();
        if stages_in.is_empty() {
            return Err("kv pool: no session to size the pool by".into());
        }
        if grow && talus_hip::vmm::granularity() == 0 {
            return Err("kv pool: --kv-grow requires GPU virtual memory (VMM unavailable)".into());
        }
        let chunk = (shapes.page_size as i64) << CHUNK_SHIFT;
        let n = ((tokens + chunk - 1) / chunk) as usize;
        if n == 0 {
            return Err("kv pool: no tokens".into());
        }
        self.page_size = shapes.page_size;
        self.n_chunks = n;
        self.grow = grow;
        self.gran = if grow {
            talus_hip::vmm::granularity()
        } else {
            0
        };

        for si in stages_in {
            let mut stream: hipStream_t = std::ptr::null_mut();
            // SAFETY: fresh stream handle recorded below.
            if unsafe { hipStreamCreateWithFlags(&mut stream, hipStreamNonBlocking) } != hipSuccess
            {
                self.reset();
                return Err("kv pool: cannot create copy stream".into());
            }
            let mut layers = Vec::with_capacity(si.formats.len());
            let mut ok = true;
            for &fmt in &si.formats {
                if fmt == KvFormat::None {
                    // a layer kept whole in VRAM (`kv_mode != 0`): no pool storage, never bound.
                    layers.push(LayerPool {
                        arena: std::ptr::null_mut(),
                        vmm: None,
                        fmt,
                        off: Vec::new(),
                        per_chunk: Vec::new(),
                        refs: Vec::new(),
                        total_bytes: 0,
                    });
                    continue;
                }
                let per = per_chunk_bytes(shapes, fmt);
                let lp = if grow {
                    let mut at = 0u64;
                    let mut off = Vec::with_capacity(per.len());
                    for &b in &per {
                        off.push(at);
                        at += ((n as u64 + 1) * b).div_ceil(self.gran as u64) * self.gran as u64;
                    }
                    let mut vmm = VmmRange::default();
                    if !vmm.reserve(at as usize) {
                        ok = false;
                        break;
                    }
                    let chunks = vmm.chunks() as usize;
                    LayerPool {
                        arena: std::ptr::null_mut(),
                        vmm: Some(vmm),
                        fmt,
                        off,
                        per_chunk: per,
                        refs: vec![0; chunks],
                        total_bytes: at,
                    }
                } else {
                    let mut at = 0u64;
                    let mut off = Vec::with_capacity(per.len());
                    for &b in &per {
                        off.push(at);
                        at += ((n as u64 + 1) * b + 255) & !255;
                    }
                    let mut arena: *mut c_void = std::ptr::null_mut();
                    // SAFETY: fresh allocation recorded below; zeroed like the C++ eager path.
                    if unsafe { hipMalloc(&mut arena, at as usize) } != hipSuccess
                        || unsafe { hipMemset(arena, 0, at as usize) } != hipSuccess
                    {
                        if !arena.is_null() {
                            let _ = unsafe { hipFree(arena) };
                        }
                        ok = false;
                        break;
                    }
                    LayerPool {
                        arena,
                        vmm: None,
                        fmt,
                        off,
                        per_chunk: per,
                        refs: Vec::new(),
                        total_bytes: at,
                    }
                };
                self.virtual_bytes += lp.total_bytes;
                layers.push(lp);
            }
            if !ok {
                self.reset();
                return Err(if grow {
                    "kv pool: cannot reserve virtual address space for --kv-pool-tokens --kv-grow"
                        .into()
                } else {
                    "kv pool: cannot allocate VRAM for --kv-pool-tokens".into()
                });
            }
            self.stages.push(Stage {
                device: si.device,
                qsa_ord0: si.qsa_ord0,
                qsa_alloc: si.formats.len() as i64,
                stream,
                layers,
            });
        }

        self.chunk_mapped.resize_with(n + 1, || false);
        self.retained_free.clear();
        let ev = std::env::var("TALUS_KV_GROW_RETAIN_CHUNKS").unwrap_or_default();
        self.retain_limit = if grow {
            let r: usize = ev.parse().unwrap_or(16);
            r.min(n)
        } else {
            0
        };
        if grow {
            if let Err(reason) = self.map_chunk_detailed(n as i64) {
                // the trash chunk must always be backed so writes past reservation cannot fault
                self.reset();
                return Err(format!(
                    "kv pool: cannot map initial trash chunk in VRAM ({reason})"
                ));
            }
        }
        self.map.init(n);
        Ok(())
    }

    /// Frees every arena, VMM range and stream (the C++ `reset`).
    pub fn reset(&mut self) {
        for st in &mut self.stages {
            for lp in st.layers.iter_mut() {
                lp.vmm = None;
                if !lp.arena.is_null() {
                    // SAFETY: arenas are freed exactly once; `Drop` nulls them too.
                    let _ = unsafe { with_device(st.device, || hipFree(lp.arena)) };
                    lp.arena = std::ptr::null_mut();
                }
            }
        }
        self.stages.clear();
        self.chunk_mapped.clear();
        self.retained_free.clear();
        self.lanes.clear();
        self.map.init(0);
        self.n_chunks = 0;
        self.page_size = 0;
        self.grow = false;
        self.gran = 0;
        self.retain_limit = 0;
        self.virtual_bytes = 0;
    }

    /// The lane bookkeeping (chunk tables, lanes, versions).
    #[inline]
    pub fn map(&self) -> &KvChunkMap {
        &self.map
    }

    #[inline]
    pub fn map_mut(&mut self) -> &mut KvChunkMap {
        &mut self.map
    }

    #[inline]
    pub fn grow(&self) -> bool {
        self.grow
    }

    #[inline]
    pub fn active(&self) -> bool {
        self.map.active()
    }

    /// Cells per KV chunk.
    #[inline]
    pub fn chunk_cells(&self) -> i64 {
        (self.page_size as i64) << CHUNK_SHIFT
    }

    /// Configures warm-reuse retention cap from a logical row count (matching `KvGrowthPolicy::retain_rows`).
    pub fn set_retain_rows(&mut self, retain_rows: usize) {
        let chunk = self.chunk_cells().max(1) as usize;
        let chunks = retain_rows.div_ceil(chunk);
        self.retain_limit = chunks;
        self.map.set_retain_limit(chunks);
    }

    /// Bytes the pool has reserved virtually (mapped VRAM is less under grow).
    #[inline]
    pub fn virtual_bytes(&self) -> u64 {
        self.virtual_bytes
    }

    /// Mapped physical bytes under grow (0 when eager: everything mapped is allocated).
    pub fn vram_bytes(&self) -> u64 {
        if !self.grow {
            return self
                .stages
                .iter()
                .map(|s| s.layers.iter().map(|l| l.total_bytes).sum::<u64>())
                .sum();
        }
        let g = self.gran as u64;
        self.stages
            .iter()
            .map(|s| {
                s.layers
                    .iter()
                    .map(|l| l.vmm.as_ref().map_or(0, |v| v.mapped_count() as u64 * g))
                    .sum::<u64>()
            })
            .sum()
    }

    /// Unmapped virtual bytes (grow mode's headline gauge).
    pub fn unmapped_bytes(&self) -> u64 {
        self.virtual_bytes.saturating_sub(self.vram_bytes())
    }

    /// The stage/layer base pointer the QSA states bind to (null when the layer has no pool arrays).
    pub fn base_ptr(&self, stage: usize, layer: usize) -> *mut c_void {
        self.stages
            .get(stage)
            .and_then(|s| s.layers.get(layer))
            .map_or(std::ptr::null_mut(), |l| {
                l.vmm.as_ref().map_or(l.arena, |v| v.base())
            })
    }

    /// Array `a`'s byte offset within the base, and its per-chunk bytes (the bridge's pointer math).
    pub fn array_layout(&self, stage: usize, layer: usize) -> Option<(&[u64], &[u64])> {
        let l = self.stages.get(stage)?.layers.get(layer)?;
        Some((&l.off, &l.per_chunk))
    }

    /// Returns `Ok(())` when KV chunk `c` (and the trash at `n_chunks`) is backed across every
    /// stage/layer, or a descriptive error (with everything rolled back) when the driver refuses.
    pub fn map_chunk_detailed(&mut self, c: i64) -> Result<(), String> {
        if !self.grow {
            return Ok(());
        }
        if c < 0 || c > self.n_chunks as i64 {
            return Err(format!(
                "kv pool: chunk index {c} out of range (n_chunks={})",
                self.n_chunks
            ));
        }
        if self.chunk_mapped[c as usize] {
            return Ok(());
        }
        let g = self.gran as u64;
        // (stage, layer, vmm chunk, newly mapped) of everything done so far, for the rollback.
        let mut done: Vec<(usize, usize, i64, bool)> = Vec::new();
        let mut fail_reason: Option<String> = None;
        'stages: for (si, st) in self.stages.iter_mut().enumerate() {
            let dev = st.device;
            let stream = st.stream;
            let r = with_device(dev, || -> Result<(), String> {
                for (li, lp) in st.layers.iter_mut().enumerate() {
                    let Some(vmm) = lp.vmm.as_mut() else { continue };
                    for a in 0..lp.off.len() {
                        let byte0 = lp.off[a] + c as u64 * lp.per_chunk[a];
                        let byte1 = lp.off[a] + (c as u64 + 1) * lp.per_chunk[a];
                        let vc0 = (byte0 / g) as i64;
                        let vc1 = byte1.div_ceil(g) as i64;
                        let mut any_reused = false;
                        for v in vc0..vc1 {
                            if lp.refs[v as usize] == 0 {
                                if !vmm.map_range(v, v + 1, VmmChunk::default) {
                                    return Err(format!(
                                        "kv pool: VMM map_range failed for chunk {c} (stage={si} layer={li} array={a} granule={v})"
                                    ));
                                }
                                // SAFETY: the granularity chunk `v` is mapped in this range and zeroed
                                // before any lane can read it; the stream belongs to this stage.
                                let rc = unsafe {
                                    hipMemsetAsync(
                                        (vmm.base() as usize + (v as u64 * g) as usize)
                                            as *mut c_void,
                                        0,
                                        g as usize,
                                        stream,
                                    )
                                };
                                if rc != hipSuccess {
                                    // as the C++ does: give this chunk straight back before rolling back.
                                    let h = vmm.unmap(v);
                                    unsafe { talus_hip::vmm::free_chunk(h) };
                                    return Err(format!(
                                        "kv pool: hipMemsetAsync failed for chunk {c} (stage={si} layer={li} array={a} granule={v}): {rc:?}"
                                    ));
                                }
                                done.push((si, li, v, true));
                            } else {
                                any_reused = true;
                                done.push((si, li, v, false));
                            }
                            lp.refs[v as usize] += 1;
                        }
                        if any_reused {
                            // SAFETY: the reused span belongs to this layer's mapped range.
                            let rc = unsafe {
                                hipMemsetAsync(
                                    (vmm.base() as usize + byte0 as usize) as *mut c_void,
                                    0,
                                    (byte1 - byte0) as usize,
                                    stream,
                                )
                            };
                            if rc != hipSuccess {
                                return Err(format!(
                                    "kv pool: hipMemsetAsync failed for reused span of chunk {c} (stage={si} layer={li} array={a}): {rc:?}"
                                ));
                            }
                        }
                    }
                }
                // SAFETY: draining the stage's own stream.
                let rc = unsafe { hipStreamSynchronize(stream) };
                if rc != hipSuccess {
                    return Err(format!(
                        "kv pool: hipStreamSynchronize failed for chunk {c} (stage={si}): {rc:?}"
                    ));
                }
                Ok(())
            });
            if let Err(reason) = r {
                fail_reason = Some(reason);
                break 'stages;
            }
        }
        if let Some(reason) = fail_reason {
            // rollback: drop refs and unmap+free what this call mapped, newest first.
            for (si, li, v, newly) in done.into_iter().rev() {
                let st = &mut self.stages[si];
                let lp = &mut st.layers[li];
                lp.refs[v as usize] -= 1;
                if newly {
                    if let Some(vmm) = lp.vmm.as_mut() {
                        // SAFETY: the chunk was mapped by this call and is released exactly once.
                        let h = with_device(st.device, || vmm.unmap(v));
                        // SAFETY: `h` came from this range's mapping.
                        unsafe { talus_hip::vmm::free_chunk(h) };
                    }
                }
            }
            return Err(reason);
        }
        self.chunk_mapped[c as usize] = true;
        Ok(())
    }

    /// Backs KV chunk `c` (and the trash at `n_chunks`) across every stage/layer: maps the VMM
    /// granularity chunks it overlaps (refcounted), zeroing new and reused spans on the stage's stream.
    /// False with everything rolled back when the driver refuses.
    pub fn map_chunk(&mut self, c: i64) -> bool {
        if let Err(reason) = self.map_chunk_detailed(c) {
            eprintln!("{reason}");
            return false;
        }
        true
    }

    /// Gives KV chunk `c`'s VMM chunks back as their last refcount drops.
    pub fn unmap_chunk(&mut self, c: i64) {
        if !self.grow || c < 0 || c >= self.n_chunks as i64 || !self.chunk_mapped[c as usize] {
            return;
        }
        let g = self.gran as u64;
        for si in 0..self.stages.len() {
            let dev = self.stages[si].device;
            with_device(dev, || {
                for li in 0..self.stages[si].layers.len() {
                    let lp = &mut self.stages[si].layers[li];
                    let Some(vmm) = lp.vmm.as_mut() else { continue };
                    for a in 0..lp.off.len() {
                        let byte0 = lp.off[a] + c as u64 * lp.per_chunk[a];
                        let byte1 = lp.off[a] + (c as u64 + 1) * lp.per_chunk[a];
                        let vc0 = (byte0 / g) as i64;
                        let vc1 = byte1.div_ceil(g) as i64;
                        for v in vc0..vc1 {
                            if lp.refs[v as usize] > 0 {
                                lp.refs[v as usize] -= 1;
                                if lp.refs[v as usize] == 0 {
                                    // SAFETY: the chunk's last KV reference dropped; unmap hands the
                                    // physical chunk back for release below.
                                    let h = vmm.unmap(v);
                                    // SAFETY: `h` came from this range's mapping.
                                    unsafe { talus_hip::vmm::free_chunk(h) };
                                }
                            }
                        }
                    }
                }
            });
        }
        self.chunk_mapped[c as usize] = false;
    }

    /// Under grow, unmaps any free chunks retained for warm reuse back to the OS.
    pub fn flush_retained(&mut self) {
        if !self.grow || self.retained_free.is_empty() {
            return;
        }
        let chunks = std::mem::take(&mut self.retained_free);
        for c in chunks {
            self.unmap_chunk(c as i64);
        }
    }

    /// Reclaims physical VMM memory under `--kv-grow` for `ShedClass::KvPoolIdle` / `SHRINK`:
    ///
    /// 1. Flushes warm-retained free chunks first (`self.flush_retained()`), touching no lanes.
    /// 2. If `freed < target_bytes` (or `target_bytes == 0`, meaning reclaim all idle), shrinks
    ///    each caller-verified **idle, unpinned** lane in `idle_lanes_lru` (oldest first) via
    ///    [`Self::shrink_lane`] + [`Self::flush_retained`] so physical VMM pages unmap immediately
    ///    and page tables are uploaded to GPU.
    ///
    /// Returns `(evicted_lane_indices, exact_physical_bytes_unmapped)`. Never touches lanes not
    /// listed in `idle_lanes_lru` and never fabricates freed bytes when eager (`!self.grow`).
    pub fn shrink_idle_lanes(
        &mut self,
        idle_lanes_lru: &[usize],
        target_bytes: u64,
    ) -> Result<(Vec<usize>, u64), String> {
        if !self.active() || !self.grow {
            return Ok((Vec::new(), 0));
        }
        let before = self.vram_bytes();
        self.flush_retained();
        let mut evicted = Vec::new();
        let mut freed = before.saturating_sub(self.vram_bytes());
        if target_bytes > 0 && freed >= target_bytes {
            return Ok((evicted, freed));
        }
        for &lane_idx in idle_lanes_lru {
            if self.lane_held_cells(lane_idx) == 0 {
                continue;
            }
            self.shrink_lane(lane_idx, 0)?;
            self.flush_retained();
            evicted.push(lane_idx);
            freed = before.saturating_sub(self.vram_bytes());
            if target_bytes > 0 && freed >= target_bytes {
                break;
            }
        }
        Ok((evicted, before.saturating_sub(self.vram_bytes())))
    }

    // ---- lane bookkeeping over session pointers (the C++ `find`/`Part` surface) ----

    /// The lane index owning `ss_ptr`, if any (the C++ `find`).
    fn find(&self, ss_ptr: usize) -> Option<usize> {
        self.lanes.iter().position(|l| l.ss_ptrs.contains(&ss_ptr))
    }

    fn upload(&mut self, lane_idx: usize) -> Result<(), String> {
        let lane = &self.lanes[lane_idx];
        let id = lane.id;
        let table: Vec<i32> = self.map.table(id).to_vec();
        let logical = self.map.logical(id);
        let trash = self.map.trash();
        for part in &lane.parts {
            if part.page_tables.is_empty() || part.n_pages <= 0 {
                continue;
            }
            // From pageable memory the copy may still be landing when the call returns, and the kernels run on
            // non-blocking streams that do not wait for it: sync the stage's stream before handing back.
            let mut pt = vec![0i32; part.n_pages as usize];
            for (pg, slot) in pt.iter_mut().enumerate() {
                let pg = pg as i64;
                let ch = pg >> CHUNK_SHIFT;
                let pc = if (ch as usize) < logical {
                    table[ch as usize]
                } else {
                    trash
                };
                *slot = (pc << CHUNK_SHIFT) | (pg & ((1i64 << CHUNK_SHIFT) - 1)) as i32;
            }
            let dev = part.device;
            let stream = self.stages[part.stage].stream;
            let r = with_device(dev, || {
                for &dev_pt in &part.page_tables {
                    // SAFETY: `pt` outlives the async copies (the sync below drains before return) and
                    // `dev_pt` is this part's page table on `dev`.
                    if unsafe {
                        hip_sys::hipMemcpyAsync(
                            dev_pt as *mut c_void,
                            pt.as_ptr().cast(),
                            pt.len() * std::mem::size_of::<i32>(),
                            hip_sys::hipMemcpyHostToDevice,
                            stream,
                        )
                    } != hipSuccess
                    {
                        return Err(());
                    }
                }
                // SAFETY: draining the stage's own stream.
                if unsafe { hipStreamSynchronize(stream) } != hipSuccess {
                    return Err(());
                }
                Ok(())
            });
            r.map_err(|_| "kv pool: chunk table upload failed".to_string())?;
        }
        Ok(())
    }

    /// Binds `layers` (one record per QSA layer of the stage's session) to the lane's arrays and uploads
    /// the lane's page tables (the C++ `bind`).
    fn bind(
        &mut self,
        lane_idx: usize,
        ss_ptr: usize,
        qsa_ord0: i64,
        stage: usize,
        layers_in: &[BindLayerIn],
    ) -> Result<Vec<BindOut>, String> {
        if stage >= self.stages.len() {
            return Err("kv pool: no such stage".into());
        }
        let (qsa_ord0_st, qsa_alloc, device) = {
            let st = &self.stages[stage];
            (st.qsa_ord0, st.qsa_alloc, st.device)
        };
        if qsa_ord0 != qsa_ord0_st || layers_in.len() as i64 != qsa_alloc {
            return Err("kv pool: the session's QSA layers differ from the pool's".into());
        }
        if self.lanes[lane_idx].parts.len() != stage {
            return Err("kv pool: a lane's stages attach in order".into());
        }
        let mut part = Part {
            device,
            stage,
            n_pages: 0,
            page_tables: Vec::with_capacity(layers_in.len()),
        };
        let mut outs = Vec::with_capacity(layers_in.len());
        for (j, li) in layers_in.iter().enumerate() {
            if li.kv_mode != 0 {
                return Err("kv pool: pure-VRAM pool requires non-streaming QSA layers".into());
            }
            let lp = match self.stages[stage].layers.get(j) {
                Some(lp) if lp.present() => lp,
                _ => return Err("kv pool: a QSA layer the VRAM pool has no storage for".into()),
            };
            let base = lp
                .vmm
                .as_ref()
                .map_or(lp.arena as usize, |v| v.base() as usize);
            let (a, _) = lp.assign(base);
            if part.n_pages == 0 {
                part.n_pages = li.n_pages;
            }
            part.page_tables.push(li.page_table);
            outs.push(BindOut {
                k_pool: a[0] as *mut c_void,
                v_pool: a[1] as *mut c_void,
                k_q: a[2] as *mut i8,
                v_q: a[3] as *mut i8,
                k_scale: a[4] as *mut u16,
                v_scale: a[5] as *mut u16,
                k_q4: a[6] as *mut u8,
                v_q4: a[7] as *mut u8,
                chunk_host: self.map.table(self.lanes[lane_idx].id).as_ptr(),
                chunk_shift: CHUNK_SHIFT as i32,
                kv_shared_vram: 1,
            });
        }
        self.lanes[lane_idx].parts.push(part);
        if let Err(e) = self.upload(lane_idx) {
            self.lanes[lane_idx].parts.pop();
            return Err(if stage == 0 {
                "kv pool: cannot upload initial page tables".into()
            } else {
                e
            });
        }
        self.lanes[lane_idx].ss_ptrs.push(ss_ptr);
        Ok(outs)
    }

    /// Opens a lane with `ss_ptr` as its stage-0 session and binds it (the C++ `attach`).
    pub fn attach(
        &mut self,
        ss_ptr: usize,
        qsa_ord0: i64,
        max_cells: i64,
        layers_in: &[BindLayerIn],
    ) -> Result<Vec<BindOut>, String> {
        if !self.active() || self.find(ss_ptr).is_some() {
            return Err("kv pool: not initialized, or the session is attached already".into());
        }
        let chunk = self.chunk_cells();
        let id = self
            .map
            .add_lane((max_cells.max(0) as usize).div_ceil(chunk as usize));
        let lane_idx = self.lanes.len();
        self.lanes.push(LaneRec {
            ss_ptrs: Vec::new(),
            id,
            parts: Vec::new(),
        });
        match self.bind(lane_idx, ss_ptr, qsa_ord0, 0, layers_in) {
            Ok(outs) => Ok(outs),
            Err(e) => {
                self.lanes.pop(); // the chunk-map lane stays, held = 0 (as the C++ unique_ptr drop leaves it)
                Err(e)
            }
        }
    }

    /// The same for the lane's session on stage `stage`, after its stage-0 session was attached (the C++
    /// `attach_stage`).
    pub fn attach_stage(
        &mut self,
        head_ptr: usize,
        ss_ptr: usize,
        qsa_ord0: i64,
        stage: usize,
        layers_in: &[BindLayerIn],
    ) -> Result<Vec<BindOut>, String> {
        let lane_idx = match self.find(head_ptr) {
            Some(i) => i,
            None => return Err("kv pool: no such lane, or the session is attached already".into()),
        };
        if self.find(ss_ptr).is_some() {
            return Err("kv pool: no such lane, or the session is attached already".into());
        }
        self.bind(lane_idx, ss_ptr, qsa_ord0, stage, layers_in)
    }

    /// Closes the lane `ss_ptr` belongs to, giving its chunks back (the C++ `detach`).
    pub fn detach(&mut self, ss_ptr: usize) -> Result<(), String> {
        let Some(lane_idx) = self.find(ss_ptr) else {
            return Ok(());
        };
        // give every held chunk back first (uploads the emptied tables, like shrink_locked does).
        self.shrink_locked(lane_idx, 0)?;
        self.lanes.remove(lane_idx);
        Ok(())
    }

    /// Backs cells `[0, cells)` of the lane at index `lane_idx` (stable across session moves).
    pub fn reserve_lane(&mut self, lane_idx: usize, cells: i64) -> Result<bool, String> {
        let Some(ss_ptr) = self
            .lanes
            .get(lane_idx)
            .and_then(|l| l.ss_ptrs.first().copied())
        else {
            return Ok(false);
        };
        self.reserve(ss_ptr, cells)
    }

    /// Shrinks the lane at `lane_idx` to keep at most `cells` cells, returning excess chunks to the pool.
    pub fn shrink_lane(&mut self, lane_idx: usize, cells: i64) -> Result<(), String> {
        if lane_idx >= self.lanes.len() {
            return Ok(());
        }
        self.shrink_locked(lane_idx, cells)
    }

    /// Returns the number of cells currently backed by pool chunks for `lane_idx`.
    pub fn lane_held_cells(&self, lane_idx: usize) -> u64 {
        let Some(lane) = self.lanes.get(lane_idx) else {
            return 0;
        };
        let chunk = self.chunk_cells().max(0) as u64;
        (self.map.held(lane.id) as u64).saturating_mul(chunk)
    }

    /// Returns the physical chunk table (`logical_chunk -> physical_chunk`) for `lane_idx`.
    pub fn lane_chunk_table(&self, lane_idx: usize) -> Option<&[i32]> {
        let lane = self.lanes.get(lane_idx)?;
        Some(self.map.table(lane.id))
    }

    /// Returns `(total_cells, free_cells, main_cells, slot_cells, kv_mib)` for the `POOL` wire gauge.
    pub fn pool_stats(&self, n_slots: usize) -> (u64, u64, u64, Vec<u64>, u64) {
        let mut slot_cells = vec![0u64; n_slots];
        if !self.active() {
            return (0, 0, 0, slot_cells, 0);
        }
        let chunk = self.chunk_cells().max(0) as u64;
        let total_cells = (self.map.n_chunks() as u64).saturating_mul(chunk);
        let free_cells = (self.map.free_chunks() as u64).saturating_mul(chunk);
        let main_cells = self.lane_held_cells(0);
        for (i, dst) in slot_cells.iter_mut().enumerate() {
            *dst = self.lane_held_cells(i + 1);
        }
        let kv_mib = self.vram_bytes() >> 20;
        (total_cells, free_cells, main_cells, slot_cells, kv_mib)
    }

    /// Backs cells `[0, cells)` of `ss_ptr`'s lane with pool chunks. False, with nothing changed, when free
    /// chunks (or physical VRAM under `--kv-grow`) do not cover it (the C++ `reserve`).
    pub fn reserve(&mut self, ss_ptr: usize, cells: i64) -> Result<bool, String> {
        let Some(lane_idx) = self.find(ss_ptr) else {
            return Ok(false);
        };
        let id = self.lanes[lane_idx].id;
        let chunk = self.chunk_cells();
        let need = (cells.max(0) as usize).div_ceil(chunk as usize);
        let old_held = self.map.held(id);
        let Ok(changed) = self.map.reserve(id, need) else {
            return Ok(false);
        };
        if self.grow && changed {
            let new_held = self.map.held(id);
            for idx in old_held..new_held {
                let c = self.map.table(id)[idx];
                if let Some(pos) = self.retained_free.iter().position(|&r| r == c) {
                    self.retained_free.swap_remove(pos);
                }
                let mut map_res = self.map_chunk_detailed(c as i64);
                if map_res.is_err() && !self.retained_free.is_empty() {
                    self.flush_retained();
                    map_res = self.map_chunk_detailed(c as i64);
                }
                if let Err(reason) = map_res {
                    // undo: shrink the map back and unmap what this call mapped.
                    let undo: Vec<i32> = self.map.table(id)[old_held..idx].to_vec();
                    let _ = self.map.shrink(id, old_held);
                    for uc in undo {
                        self.unmap_chunk(uc as i64);
                    }
                    eprintln!("{reason}");
                    return Err(reason);
                }
            }
        }
        if changed {
            self.upload(lane_idx)?; // uploaded_or_die: the hook turns this Err into the C++ exit
        }
        Ok(true)
    }

    /// A lane's chunks past the one holding cell `cells - 1` back to the pool (the C++ `shrink`).
    pub fn shrink(&mut self, ss_ptr: usize, cells: i64) -> Result<(), String> {
        let Some(lane_idx) = self.find(ss_ptr) else {
            return Ok(());
        };
        self.shrink_locked(lane_idx, cells)
    }

    fn shrink_locked(&mut self, lane_idx: usize, cells: i64) -> Result<(), String> {
        let id = self.lanes[lane_idx].id;
        let chunk = self.chunk_cells();
        let keep = (cells.max(0) as usize).div_ceil(chunk as usize);
        let old_held = self.map.held(id);
        if old_held <= keep {
            return Ok(());
        }
        let freed: Vec<i32> = if self.grow {
            self.map.table(id)[keep..old_held].to_vec()
        } else {
            Vec::new()
        };
        let changed = self.map.shrink(id, keep);
        for c in freed {
            if self.retain_limit > 0 && self.chunk_mapped[c as usize] {
                self.retained_free.push(c);
                while self.retained_free.len() > self.retain_limit {
                    let evict = self.retained_free.remove(0);
                    self.unmap_chunk(evict as i64);
                }
            } else {
                self.unmap_chunk(c as i64);
            }
        }
        if changed {
            self.upload(lane_idx)?; // uploaded_or_die: the hook turns this Err into the C++ exit
        }
        Ok(())
    }

    /// Exchanges the chunks of two lanes (the C++ `swap`); false when not applicable.
    pub fn swap(&mut self, a_ptr: usize, b_ptr: usize) -> Result<bool, String> {
        let (Some(la), Some(lb)) = (self.find(a_ptr), self.find(b_ptr)) else {
            return Ok(false);
        };
        if la == lb || self.lanes[la].parts.len() != self.lanes[lb].parts.len() {
            return Ok(false);
        }
        if !self.map.swap(self.lanes[la].id, self.lanes[lb].id) {
            return Ok(false);
        }
        self.upload(la)?;
        self.upload(lb)?;
        Ok(true)
    }

    /// Detaches all held chunks of `ss_ptr`'s lane without freeing or unmapping them (async background
    /// parking): the caller owns them until [`Self::return_chunks`] (the C++ `steal_chunks`).
    pub fn steal(&mut self, ss_ptr: usize) -> Result<Vec<i32>, String> {
        let Some(lane_idx) = self.find(ss_ptr) else {
            return Ok(Vec::new());
        };
        let stolen = self.map.steal(self.lanes[lane_idx].id);
        if !stolen.is_empty() {
            self.upload(lane_idx)?;
        }
        Ok(stolen)
    }

    /// Returns chunks previously detached via [`Self::steal`] back to the pool, applying the retain/unmap
    /// hysteresis (the C++ `return_chunks`; no upload - tables refresh on the next reserve).
    pub fn return_chunks(&mut self, chunks: &[i32]) {
        if chunks.is_empty() {
            return;
        }
        self.map.give_back(chunks);
        if !self.grow {
            return;
        }
        for &c in chunks {
            if self.retain_limit > 0 && self.chunk_mapped[c as usize] {
                self.retained_free.push(c);
                while self.retained_free.len() > self.retain_limit {
                    let evict = self.retained_free.remove(0);
                    self.unmap_chunk(evict as i64);
                }
            } else {
                self.unmap_chunk(c as i64);
            }
        }
    }

    /// Cells `ss_ptr`'s lane holds (the C++ `reserved_cells`).
    pub fn reserved_cells(&self, ss_ptr: usize) -> i64 {
        self.find(ss_ptr).map_or(0, |i| {
            self.map.held(self.lanes[i].id) as i64 * self.chunk_cells()
        })
    }
}

impl crate::kv::KvStorageBackend for KvVmmPool {
    fn align_rows(&self) -> usize {
        self.chunk_cells().max(1) as usize
    }

    fn default_growth_mode(&self) -> crate::kv::KvGrowthMode {
        crate::kv::KvGrowthMode::Exact
    }

    fn slot_count(&self) -> usize {
        self.lanes.len()
    }

    fn slot_cap_rows(&self, slot: usize) -> usize {
        self.lane_held_cells(slot) as usize
    }

    fn resize_slot(
        &mut self,
        slot: usize,
        new_cap: usize,
        _copy_rows: usize,
    ) -> Result<(), talus_core_api::CoreError> {
        let ok = self
            .reserve_lane(slot, new_cap as i64)
            .map_err(|reason| talus_core_api::CoreError::InvalidArgument { reason })?;
        if !ok {
            return Err(crate::kv::kv_pool_full_err(format_args!(
                "lane {slot} could not reserve {new_cap} cells (pool {})",
                self.pool_stats(0).0
            )));
        }
        Ok(())
    }

    fn shrink_slot(
        &mut self,
        slot: usize,
        keep_rows: usize,
    ) -> Result<u64, talus_core_api::CoreError> {
        let before = self.vram_bytes();
        self.shrink_lane(slot, keep_rows as i64)
            .map_err(|reason| talus_core_api::CoreError::InvalidArgument { reason })?;
        Ok(before.saturating_sub(self.vram_bytes()))
    }

    fn flush_retained(&mut self) -> u64 {
        let before = self.vram_bytes();
        KvVmmPool::flush_retained(self);
        before.saturating_sub(self.vram_bytes())
    }

    fn resident_bytes(&self) -> u64 {
        self.vram_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_chunk_bytes_matches_the_cpp_formulas() {
        // head_dim 256, 8 KV heads, page_size 32: rows = 8*32*1024 = 262144.
        let s = Shapes {
            n_head_kv: 8,
            page_size: 32,
            head_dim: 256,
        };
        let rows = 262_144u64;
        assert_eq!(
            per_chunk_bytes(s, KvFormat::F16),
            vec![rows * 256 * 2, rows * 256 * 2]
        );
        assert_eq!(
            per_chunk_bytes(s, KvFormat::Int8),
            vec![rows * 256, rows * 256, rows * 8, rows * 8]
        );
        // q4_row = (256/32)*18 = 144.
        assert_eq!(
            per_chunk_bytes(s, KvFormat::Q4),
            vec![rows * 144, rows * 144]
        );
        assert_eq!(
            per_chunk_bytes(s, KvFormat::Hybrid),
            vec![rows * 256, rows * 8, rows * 144]
        );
    }

    #[test]
    fn grow_init_needs_vmm_and_fails_gracefully_without_it() {
        let mut p = KvVmmPool::default();
        // The test runtime is simulated (no real GPU): VMM is unavailable and init must refuse cleanly.
        if talus_hip::vmm::granularity() != 0 {
            return; // a real GPU answered; the parity gate covers grow there.
        }
        let st = StageInit {
            device: 0,
            qsa_ord0: 0,
            formats: vec![KvFormat::F16],
        };
        let err = p
            .init(
                Shapes {
                    n_head_kv: 8,
                    page_size: 32,
                    head_dim: 256,
                },
                &[st],
                8192,
                true,
            )
            .unwrap_err();
        assert!(err.contains("VMM unavailable"), "{err}");
        assert!(!p.active());
    }

    #[test]
    fn map_chunk_detailed_reports_out_of_range() {
        let mut p = KvVmmPool::default();
        p.grow = true;
        p.n_chunks = 4;
        let err = p.map_chunk_detailed(5).unwrap_err();
        assert!(err.contains("chunk index 5 out of range"), "{err}");
        assert!(err.contains("n_chunks=4"), "{err}");
        assert!(!p.map_chunk(5));
    }

    #[test]
    fn empty_stages_refuse() {
        let mut p = KvVmmPool::default();
        assert!(p
            .init(
                Shapes {
                    n_head_kv: 1,
                    page_size: 1,
                    head_dim: 1
                },
                &[],
                1024,
                false
            )
            .is_err());
    }
}
