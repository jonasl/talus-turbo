//! Shared XDNA2 NPU hybrid GPU+NPU prefill helper built on `talus_kernels::npu::NpuContext`.
//!
//! Opt-in via `TALUS_NPU_DIR` (or `TALUS_NPU_XCLBIN` + `TALUS_NPU_INSTS`). When unset, `NpuPrefill::global()`
//! returns `None` and engines run purely on GPU with unchanged numerical behavior.
//!
//! Used by `qwen35` (`K=5120`, `K=2048`, `K=6144`) and `glm` (`K=2048`) prompt pipelines.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use hip_sys::{
    hipEventCreateWithFlags, hipEventDestroy, hipEventDisableTiming, hipEventRecord, hipEvent_t,
    hipFree, hipMalloc, hipStreamSynchronize, hipStreamWaitEvent, hipStream_t, hipSuccess,
};
use talus_kernels::npu::{
    default_kernel_paths, multi_kernel_insts_path, v8bfp16ebs8_bytes, NpuChunkLease, NpuConfig,
    NpuContentionGuard, NpuContext, NpuFns,
};
use talus_kernels_sys::LibTalusKernels;

pub const NPU_N: u32 = 1024;
pub const NPU_MAX_TOKENS: u32 = 4096;
const MAX_GROUPS_CAP: usize = 4;
const MAX_C_SLOTS_PER_GROUP: usize = 24;
const READY_EV_POOL_SIZE: usize = 256;
const TAIL_THRESHOLD_TINY: i64 = 48;
const TAIL_THRESHOLD_SMALL: i64 = 128;
const TAIL_THRESHOLD_LARGE: i64 = 384;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelEntry {
    pub m: u32,
    pub k: u32,
    pub id: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupPlan {
    pub row_offset: usize,
    pub valid_rows: u32,
    pub kernel_rows: u32,
    pub kernel_id: i32,
}

#[derive(Debug, Clone)]
pub struct PendingNpuOp {
    pub plan: Vec<GroupPlan>,
    pub c_slot_base: usize,
    pub slice_cols: Vec<(u32, u32)>,
    pub npu_rows: usize,
    pub n_out: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct WeightKey {
    ptr: usize,
    ggml_type: i32,
    row0: u32,
    valid_cols: u32,
    k_dim: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CachedActKey {
    ptr: usize,
    t_n: usize,
    k_dim: u32,
    is_f16: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct NpuSliceTunables {
    pub qkv_slices: i32,
    pub z_slices: i32,
    pub q_slices: i32,
    pub ffn_slices: i32,
    pub out_slices: i32,
    pub shexp_on: bool,
    pub act_f16: bool,
}

impl NpuSliceTunables {
    fn from_env() -> Self {
        Self {
            qkv_slices: env_i32("TALUS_NPU_QKV_SLICES").unwrap_or(-1),
            z_slices: env_i32("TALUS_NPU_Z_SLICES").unwrap_or(-1),
            q_slices: env_i32("TALUS_NPU_Q_SLICES").unwrap_or(-1),
            ffn_slices: env_i32("TALUS_NPU_FFN_SLICES").unwrap_or(-1),
            out_slices: env_i32("TALUS_NPU_OUT_SLICES").unwrap_or(0),
            shexp_on: env_i32("TALUS_NPU_SHEXP").unwrap_or(1) != 0,
            act_f16: env_i32("TALUS_NPU_ACT_F16").unwrap_or(0) != 0,
        }
    }

    pub fn slices_for_qkv(&self, max_slices: usize, default_slices: usize) -> usize {
        resolve_slice_count(self.qkv_slices, max_slices, default_slices)
    }

    pub fn slices_for_z(&self, max_slices: usize, default_slices: usize) -> usize {
        resolve_slice_count(self.z_slices, max_slices, default_slices)
    }

    pub fn slices_for_q(&self, max_slices: usize, default_slices: usize) -> usize {
        resolve_slice_count(self.q_slices, max_slices, default_slices)
    }

    pub fn slices_for_ffn(&self, max_slices: usize, default_slices: usize) -> usize {
        resolve_slice_count(self.ffn_slices, max_slices, default_slices)
    }

    pub fn slices_for_out(&self, max_slices: usize) -> usize {
        resolve_slice_count(self.out_slices, max_slices, 0)
    }
}

#[inline]
fn resolve_slice_count(cfg: i32, max_slices: usize, default_slices: usize) -> usize {
    if cfg < 0 {
        default_slices.min(max_slices)
    } else {
        (cfg as usize).min(max_slices)
    }
}

fn env_str(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|s| !s.is_empty())
}

fn env_i32(name: &str) -> Option<i32> {
    env_str(name).and_then(|s| s.parse::<i32>().ok())
}

fn resolve_npu_dir() -> Option<String> {
    env_str("TALUS_NPU_DIR").or_else(|| env_str("GUFO_NPU_DIR"))
}

pub fn npu_enabled_in_env() -> bool {
    resolve_npu_dir().is_some()
        || (env_str("TALUS_NPU_XCLBIN").is_some() && env_str("TALUS_NPU_INSTS").is_some())
}

/// Whether `ggml_type` is supported by `talus_npu_encode_weights_ggml`.
#[inline]
pub fn npu_weight_type_supported(ggml_type: i32) -> bool {
    matches!(
        ggml_type,
        1 | 2
            | 3
            | 6
            | 7
            | 8
            | 10
            | 11
            | 12
            | 13
            | 14
            | 16
            | 17
            | 18
            | 20
            | 21
            | 22
            | 23
            | 29
            | 30
            | 42
    )
}

/// Plan NPU tile groups for `t_n` rows using `kernels` (sorted descending by `m`).
/// Returns `(plan, npu_rows)`; remaining `t_n - npu_rows` trailing rows stay on GPU.
pub fn plan_groups_from_kernels(
    t_n: usize,
    kernels: &[KernelEntry],
    max_groups: usize,
    allow_tail: bool,
) -> Option<(Vec<GroupPlan>, usize)> {
    if t_n == 0 || kernels.is_empty() || max_groups == 0 {
        return None;
    }
    let min_m = kernels.last()?.m as usize;
    let tail_thresh = if min_m <= 64 {
        TAIL_THRESHOLD_TINY as usize
    } else if min_m <= 256 {
        TAIL_THRESHOLD_SMALL as usize
    } else {
        TAIL_THRESHOLD_LARGE as usize
    };
    let mut plan = Vec::with_capacity(max_groups);
    let mut rem = t_n;
    let mut off = 0usize;

    // Emit full 4096-row groups first if present.
    let largest = kernels[0];
    while rem >= largest.m as usize && plan.len() < max_groups {
        plan.push(GroupPlan {
            row_offset: off,
            valid_rows: largest.m,
            kernel_rows: largest.m,
            kernel_id: largest.id,
        });
        off += largest.m as usize;
        rem -= largest.m as usize;
    }

    if rem > 0 && plan.len() < max_groups && (allow_tail || rem >= tail_thresh) {
        if let Some(best) = kernels
            .iter()
            .rev()
            .find(|ke| (ke.m as usize) >= rem)
            .copied()
        {
            let floor = if min_m <= 64 {
                32
            } else {
                (min_m / 2).max(128)
            };
            if rem >= tail_thresh || (plan.is_empty() && rem >= floor) {
                plan.push(GroupPlan {
                    row_offset: off,
                    valid_rows: rem as u32,
                    kernel_rows: best.m,
                    kernel_id: best.id,
                });
                off += rem;
            }
        } else if rem >= largest.m as usize {
            // Covered by loop above unless max_groups reached.
        }
    }

    if plan.is_empty() || off == 0 {
        None
    } else {
        Some((plan, off))
    }
}

struct NpuRuntimeState {
    ctx: NpuContext,
    kernels_by_k: HashMap<u32, Vec<KernelEntry>>,
    max_k: u32,
    min_t: usize,
    max_groups: usize,
    tunables: NpuSliceTunables,
    a_bufs: Vec<i32>,
    c_pool: Vec<Option<i32>>,
    c_cursor: usize,
    op_inflight: bool,
    cached_act: Option<CachedActKey>,
    weight_cache: HashMap<WeightKey, i32>,
    ready_evs: Vec<hipEvent_t>,
    ev_cursor: usize,
    x_u16_scratch: *mut u16,
    x_u16_elems: usize,
    w_f16_scratch: *mut u16,
    w_f16_elems: usize,
    contention: NpuContentionGuard,
    active_lease: Option<NpuChunkLease>,
}

unsafe impl Send for NpuRuntimeState {}

impl Drop for NpuRuntimeState {
    fn drop(&mut self) {
        for &ev in &self.ready_evs {
            if !ev.is_null() {
                unsafe {
                    let _ = hipEventDestroy(ev);
                }
            }
        }
        if !self.x_u16_scratch.is_null() {
            unsafe {
                let _ = hipFree(self.x_u16_scratch.cast::<c_void>());
            }
            self.x_u16_scratch = std::ptr::null_mut();
        }
        if !self.w_f16_scratch.is_null() {
            unsafe {
                let _ = hipFree(self.w_f16_scratch.cast::<c_void>());
            }
            self.w_f16_scratch = std::ptr::null_mut();
        }
    }
}

impl NpuRuntimeState {
    fn create() -> std::result::Result<Self, String> {
        let dir = resolve_npu_dir();
        let x_env = env_str("TALUS_NPU_XCLBIN");
        let i_env = env_str("TALUS_NPU_INSTS");
        let explicit = x_env.is_some() || i_env.is_some();

        let (xclbin, insts, kname, use_multi) = if !explicit {
            let Some(d) = dir.as_deref() else {
                return Err("TALUS_NPU_DIR is not set".into());
            };
            let multi_x = Path::new(d).join("talus_npu_aie2p.xclbin");
            let multi_i = Path::new(d).join("insts_4096x2560x1024.bin");
            if multi_x.exists() && multi_i.exists() {
                (
                    multi_x.to_string_lossy().into_owned(),
                    multi_i.to_string_lossy().into_owned(),
                    Some("GEMM_4096_2560_1024".to_string()),
                    true,
                )
            } else {
                let (x, i) = default_kernel_paths(d);
                (x, i, env_str("TALUS_NPU_KERNEL_NAME"), false)
            }
        } else {
            let d_fallback = dir.as_deref().unwrap_or(".");
            let (def_x, def_i) = default_kernel_paths(d_fallback);
            (
                x_env.unwrap_or(def_x),
                i_env.unwrap_or(def_i),
                env_str("TALUS_NPU_KERNEL_NAME"),
                false,
            )
        };

        let lib = LibTalusKernels::load_default()
            .map_err(|e| format!("failed to load libtalus_kernels.so: {e}"))?;
        let fns = NpuFns::resolve(&lib)
            .map_err(|e| format!("failed to resolve talus_npu_* symbols: {e}"))?;

        let mut cfg = NpuConfig::new(xclbin, insts);
        cfg.kernel_name = kname;
        if let Some(t) = env_i32("TALUS_NPU_TIMEOUT_MS").or_else(|| env_i32("GUFO_NPU_TIMEOUT_MS"))
        {
            cfg.timeout_ms = t.max(1) as u32;
        }
        if let Some(iso) = env_i32("TALUS_NPU_ISOLATE").or_else(|| env_i32("GUFO_NPU_ISOLATE")) {
            cfg.isolate = iso != 0;
        }
        if let Some(ka) = env_i32("TALUS_NPU_KEEPALIVE").or_else(|| env_i32("GUFO_NPU_KEEPALIVE")) {
            cfg.keepalive = ka != 0;
        }
        if env_i32("TALUS_NPU_REQUIRE_HELD_FCLK").unwrap_or(0) != 0 {
            cfg.allow_unheld_fclk = false;
        } else if let Some(uh) = env_i32("TALUS_NPU_ALLOW_UNHELD_FCLK") {
            cfg.allow_unheld_fclk = uh != 0;
        }

        let ctx = NpuContext::create(fns, &cfg).map_err(|e| e.to_string())?;
        let mut kernels_by_k: HashMap<u32, Vec<KernelEntry>> = HashMap::new();
        kernels_by_k.insert(
            2560,
            vec![KernelEntry {
                m: NPU_MAX_TOKENS,
                k: 2560,
                id: 0,
            }],
        );
        let mut max_k = 2560u32;

        if use_multi {
            if let Some(d) = dir.as_deref() {
                for &mm in &[2048u32, 1024, 512, 256, 128, 64] {
                    let ip = multi_kernel_insts_path(d, mm, 2560, NPU_N);
                    if Path::new(&ip).exists() {
                        let kn = format!("GEMM_{mm}_2560_{NPU_N}");
                        if let Ok(kid) = ctx.register_kernel(&kn, &ip, mm, 2560, NPU_N) {
                            kernels_by_k.entry(2560).or_default().push(KernelEntry {
                                m: mm,
                                k: 2560,
                                id: kid,
                            });
                        }
                    }
                }
                for &(kk, ms) in &[
                    (6144u32, &[4096u32, 2048, 1024, 512][..]),
                    (5120u32, &[4096u32, 2048, 1024, 512, 64][..]),
                    (2048u32, &[4096u32, 2048, 1024, 512, 64][..]),
                ] {
                    for &mm in ms {
                        let ip = multi_kernel_insts_path(d, mm, kk, NPU_N);
                        if Path::new(&ip).exists() {
                            let kn = format!("GEMM_{mm}_{kk}_{NPU_N}");
                            if let Ok(kid) = ctx.register_kernel(&kn, &ip, mm, kk, NPU_N) {
                                kernels_by_k.entry(kk).or_default().push(KernelEntry {
                                    m: mm,
                                    k: kk,
                                    id: kid,
                                });
                                max_k = max_k.max(kk);
                            }
                        }
                    }
                }
            }
        }
        for v in kernels_by_k.values_mut() {
            v.sort_by_key(|a| std::cmp::Reverse(a.m));
        }

        let mut ready_evs = Vec::with_capacity(READY_EV_POOL_SIZE);
        for _ in 0..READY_EV_POOL_SIZE {
            let mut ev: hipEvent_t = std::ptr::null_mut();
            let rc = unsafe { hipEventCreateWithFlags(&mut ev, hipEventDisableTiming) };
            if rc != hipSuccess {
                for &e in &ready_evs {
                    unsafe {
                        let _ = hipEventDestroy(e);
                    }
                }
                return Err("hipEventCreateWithFlags failed for NpuPrefill".into());
            }
            ready_evs.push(ev);
        }

        let default_min_t = 512;
        let min_t = env_i32("TALUS_NPU_MIN_T").unwrap_or(default_min_t).max(64) as usize;
        let max_groups = env_i32("TALUS_NPU_MAX_GROUPS")
            .unwrap_or(MAX_GROUPS_CAP as i32)
            .clamp(1, MAX_GROUPS_CAP as i32) as usize;

        let (_, safety) = NpuContext::check_env_safety(ctx.fns());
        let n2560 = kernels_by_k.get(&2560).map_or(0, Vec::len);
        let n6144 = kernels_by_k.get(&6144).map_or(0, Vec::len);
        let n5120 = kernels_by_k.get(&5120).map_or(0, Vec::len);
        let n2048 = kernels_by_k.get(&2048).map_or(0, Vec::len);
        eprintln!(
            "talus npu (rust): enabled (kernels={n2560}+{n6144}+{n5120}+{n2048}, min_T={min_t}, max_groups={max_groups}, {safety})"
        );

        Ok(Self {
            ctx,
            kernels_by_k,
            max_k,
            min_t,
            max_groups,
            tunables: NpuSliceTunables::from_env(),
            a_bufs: Vec::new(),
            c_pool: vec![None; MAX_GROUPS_CAP * MAX_C_SLOTS_PER_GROUP],
            c_cursor: 0,
            op_inflight: false,
            cached_act: None,
            weight_cache: HashMap::new(),
            ready_evs,
            ev_cursor: 0,
            x_u16_scratch: std::ptr::null_mut(),
            x_u16_elems: 0,
            w_f16_scratch: std::ptr::null_mut(),
            w_f16_elems: 0,
            contention: NpuContentionGuard::from_env("talus-npu", 6000, 16),
            active_lease: None,
        })
    }

    fn next_ready_ev(&mut self) -> hipEvent_t {
        let ev = self.ready_evs[self.ev_cursor];
        self.ev_cursor = (self.ev_cursor + 1) % self.ready_evs.len();
        ev
    }

    fn ensure_a_buf(&mut self, g: usize) -> Option<i32> {
        let a_bytes = v8bfp16ebs8_bytes(NPU_MAX_TOKENS as usize, self.max_k as usize);
        while self.a_bufs.len() <= g {
            let id = self.ctx.alloc_buffer(a_bytes).ok()?;
            self.a_bufs.push(id);
        }
        Some(self.a_bufs[g])
    }

    fn ensure_c_buf(&mut self, g: usize, slot: usize) -> Option<i32> {
        let idx = g * MAX_C_SLOTS_PER_GROUP + slot;
        if let Some(id) = self.c_pool[idx] {
            return Some(id);
        }
        let c_bytes = v8bfp16ebs8_bytes(NPU_MAX_TOKENS as usize, NPU_N as usize);
        let id = self.ctx.alloc_buffer(c_bytes).ok()?;
        self.c_pool[idx] = Some(id);
        Some(id)
    }

    fn ensure_x_u16(&mut self, elems: usize) -> Option<*mut u16> {
        if self.x_u16_elems >= elems && !self.x_u16_scratch.is_null() {
            return Some(self.x_u16_scratch);
        }
        if !self.x_u16_scratch.is_null() {
            unsafe {
                let _ = hipFree(self.x_u16_scratch.cast::<c_void>());
            }
            self.x_u16_scratch = std::ptr::null_mut();
            self.x_u16_elems = 0;
        }
        let mut p: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { hipMalloc(&mut p, elems * 2) };
        if rc != hipSuccess || p.is_null() {
            return None;
        }
        self.x_u16_scratch = p.cast::<u16>();
        self.x_u16_elems = elems;
        Some(self.x_u16_scratch)
    }

    fn ensure_w_f16(&mut self, elems: usize) -> Option<*mut u16> {
        if self.w_f16_elems >= elems && !self.w_f16_scratch.is_null() {
            return Some(self.w_f16_scratch);
        }
        if !self.w_f16_scratch.is_null() {
            unsafe {
                let _ = hipFree(self.w_f16_scratch.cast::<c_void>());
            }
            self.w_f16_scratch = std::ptr::null_mut();
            self.w_f16_elems = 0;
        }
        let mut p: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { hipMalloc(&mut p, elems * 2) };
        if rc != hipSuccess || p.is_null() {
            return None;
        }
        self.w_f16_scratch = p.cast::<u16>();
        self.w_f16_elems = elems;
        Some(self.w_f16_scratch)
    }

    fn ensure_weight_slice(
        &mut self,
        w_ptr: *const c_void,
        ggml_type: i32,
        row0: u32,
        valid_cols: u32,
        k_dim: u32,
    ) -> Option<i32> {
        let key = WeightKey {
            ptr: w_ptr as usize,
            ggml_type,
            row0,
            valid_cols,
            k_dim,
        };
        if let Some(&bid) = self.weight_cache.get(&key) {
            return Some(bid);
        }
        let w_bytes = v8bfp16ebs8_bytes(k_dim as usize, NPU_N as usize);
        let bid = self.ctx.alloc_buffer(w_bytes).ok()?;
        let dst_dev = self.ctx.device_ptr(bid);
        if dst_dev.is_null() {
            return None;
        }
        let need_scratch = !matches!(ggml_type, 1 | 8 | 30);
        let w_scr = if need_scratch {
            self.ensure_w_f16(valid_cols as usize * k_dim as usize)?
        } else {
            std::ptr::null_mut()
        };
        let stage = self.ctx.stage_stream();
        unsafe {
            if self
                .ctx
                .encode_weights_ggml(
                    ggml_type, w_ptr, k_dim, row0, NPU_N, valid_cols, k_dim, 0, k_dim, dst_dev,
                    w_scr, stage,
                )
                .is_err()
            {
                return None;
            }
            if hipStreamSynchronize(stage as hipStream_t) != hipSuccess {
                return None;
            }
        }
        self.ctx.finalize_weights(bid);
        self.weight_cache.insert(key, bid);
        Some(bid)
    }

    fn wait_inflight(&mut self, consumer_stream: *mut c_void) {
        if self.op_inflight {
            unsafe {
                let _ = self.ctx.wait(consumer_stream);
            }
            self.op_inflight = false;
            self.active_lease = None;
            self.contention.mark_chunk_done();
            if !self.ctx.healthy() {
                self.contention.trip_cooldown("npu unhealthy after wait");
            }
        }
        self.c_cursor = 0;
    }
}

/// Process-wide thread-safe XDNA2 NPU prefill offload engine.
pub struct NpuPrefill {
    inner: Mutex<NpuRuntimeState>,
    kernels_by_k: HashMap<u32, Vec<KernelEntry>>,
    min_t: usize,
    max_groups: usize,
    tunables: NpuSliceTunables,
}

impl std::fmt::Debug for NpuPrefill {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NpuPrefill")
            .field("min_t", &self.min_t)
            .field("max_groups", &self.max_groups)
            .finish()
    }
}

static NPU_SINGLETON: OnceLock<std::result::Result<Option<NpuPrefill>, String>> = OnceLock::new();

impl NpuPrefill {
    /// Returns the global NPU prefill handle if `TALUS_NPU_DIR` (or explicit xclbin/insts) is configured and ready.
    /// Returns `Err` only when `TALUS_NPU_REQUIRED=1` and NPU initialization failed.
    pub fn global_checked() -> std::result::Result<Option<&'static Self>, String> {
        let res = NPU_SINGLETON.get_or_init(|| {
            if !npu_enabled_in_env() {
                return Ok(None);
            }
            match NpuRuntimeState::create() {
                Ok(state) => {
                    let kernels_by_k = state.kernels_by_k.clone();
                    let min_t = state.min_t;
                    let max_groups = state.max_groups;
                    let tunables = state.tunables;
                    Ok(Some(NpuPrefill {
                        inner: Mutex::new(state),
                        kernels_by_k,
                        min_t,
                        max_groups,
                        tunables,
                    }))
                }
                Err(msg) => {
                    if env_i32("TALUS_NPU_REQUIRED").unwrap_or(0) != 0 {
                        Err(format!(
                            "NPU required (TALUS_NPU_REQUIRED=1) but unavailable: {msg}"
                        ))
                    } else {
                        eprintln!("talus npu (rust): disabled ({msg})");
                        Ok(None)
                    }
                }
            }
        });
        match res {
            Ok(opt) => Ok(opt.as_ref()),
            Err(e) => Err(e.clone()),
        }
    }

    /// Convenience accessor returning `None` when NPU is disabled or unavailable.
    pub fn global() -> Option<&'static Self> {
        Self::global_checked().ok().flatten()
    }

    pub fn tunables(&self) -> NpuSliceTunables {
        self.tunables
    }

    pub fn min_t(&self) -> usize {
        self.min_t
    }

    pub fn has_k(&self, k_dim: u32) -> bool {
        self.kernels_by_k.contains_key(&k_dim)
    }

    pub fn has_kernel(&self, m: u32, k_dim: u32) -> bool {
        self.kernels_by_k
            .get(&k_dim)
            .is_some_and(|ks| ks.iter().any(|ke| ke.m == m))
    }

    pub fn eligible(&self, t_n: usize, k_dim: u32) -> bool {
        t_n >= self.min_t && t_n <= self.max_groups * (NPU_MAX_TOKENS as usize) && self.has_k(k_dim)
    }

    /// Invalidate cached activation buffer key (call at chunk/layer input transitions).
    pub fn reset_act_cache(&self) {
        if let Ok(mut st) = self.inner.lock() {
            st.cached_act = None;
        }
    }

    /// Start async NPU GEMM for `n_slices` column tiles `[row0_start .. row0_start + n_slices*1024)`
    /// (clamped at `n_out`). When `x_f16` is non-null, encodes directly via `encode_activations_f16`;
    /// otherwise converts `x_f32` to BF16 (or F16 if `TALUS_NPU_ACT_F16=1`) and encodes on `stage_stream`.
    /// Set `reuse_act = true` only when the exact same activation tensor was already encoded without intervening writes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn start_proj(
        &self,
        stream: *mut c_void,
        w_ptr: *const c_void,
        ggml_type: i32,
        n_in: usize,
        n_out: usize,
        row0_start: usize,
        n_slices: usize,
        x_f32: *const f32,
        x_f16: *const u16,
        t_n: usize,
        allow_tail: bool,
        reuse_act: bool,
    ) -> Option<PendingNpuOp> {
        if t_n < self.min_t || t_n > self.max_groups * (NPU_MAX_TOKENS as usize) {
            return None;
        }
        let k_dim = u32::try_from(n_in).ok()?;
        let kernels = self.kernels_by_k.get(&k_dim)?;
        let (plan, npu_rows) = plan_groups_from_kernels(t_n, kernels, self.max_groups, allow_tail)?;
        self.start_proj_with_plan(
            stream, w_ptr, ggml_type, n_in, n_out, row0_start, n_slices, x_f32, x_f16, t_n, plan,
            npu_rows, reuse_act,
        )
    }

    /// Explicit small-batch NPU offload (`1 <= t_n <= 512`, e.g. `M=64` speculative / DFlash2 blocks),
    /// bypassing `TALUS_NPU_MIN_T` by selecting the smallest registered tile `>= t_n`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn start_small_proj(
        &self,
        stream: *mut c_void,
        w_ptr: *const c_void,
        ggml_type: i32,
        n_in: usize,
        n_out: usize,
        row0_start: usize,
        n_slices: usize,
        x_f32: *const f32,
        x_f16: *const u16,
        t_n: usize,
        reuse_act: bool,
    ) -> Option<PendingNpuOp> {
        if t_n == 0 || t_n > 512 {
            return None;
        }
        let k_dim = u32::try_from(n_in).ok()?;
        let kernels = self.kernels_by_k.get(&k_dim)?;
        let best = kernels
            .iter()
            .rev()
            .find(|ke| (ke.m as usize) >= t_n)
            .copied()?;
        if best.m > 512 {
            return None;
        }
        let plan = vec![GroupPlan {
            row_offset: 0,
            valid_rows: t_n as u32,
            kernel_rows: best.m,
            kernel_id: best.id,
        }];
        self.start_proj_with_plan(
            stream, w_ptr, ggml_type, n_in, n_out, row0_start, n_slices, x_f32, x_f16, t_n, plan,
            t_n, reuse_act,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn start_proj_with_plan(
        &self,
        stream: *mut c_void,
        w_ptr: *const c_void,
        ggml_type: i32,
        n_in: usize,
        n_out: usize,
        row0_start: usize,
        n_slices: usize,
        x_f32: *const f32,
        x_f16: *const u16,
        _t_n: usize,
        plan: Vec<GroupPlan>,
        npu_rows: usize,
        reuse_act: bool,
    ) -> Option<PendingNpuOp> {
        if n_slices == 0
            || w_ptr.is_null()
            || !npu_weight_type_supported(ggml_type)
            || row0_start >= n_out
            || plan.is_empty()
            || npu_rows == 0
        {
            return None;
        }
        let k_dim = u32::try_from(n_in).ok()?;
        if n_slices > MAX_C_SLOTS_PER_GROUP {
            return None;
        }

        let mut st = self.inner.lock().ok()?;
        if !st.contention.allow() {
            return None;
        }
        if !st.ctx.healthy() && (st.op_inflight || !st.ctx.try_recover()) {
            return None;
        }

        let is_f16_in = !x_f16.is_null();
        let use_f16_act = is_f16_in || st.tunables.act_f16;
        let act_ptr = if is_f16_in {
            x_f16 as usize
        } else if !x_f32.is_null() {
            x_f32 as usize
        } else {
            return None;
        };
        let act_key = CachedActKey {
            ptr: act_ptr,
            t_n: npu_rows,
            k_dim,
            is_f16: use_f16_act,
        };
        let mut reuse_a =
            reuse_act && st.cached_act == Some(act_key) && st.a_bufs.len() >= plan.len();

        // Wait if we would overwrite in-flight A buffers or exhaust C pool slots.
        if st.op_inflight && (!reuse_a || st.c_cursor + n_slices > MAX_C_SLOTS_PER_GROUP) {
            st.wait_inflight(stream);
            st.cached_act = None;
            reuse_a = false;
        }
        let pending_lease = if st.active_lease.is_none() {
            Some(st.contention.try_acquire_chunk_lease()?)
        } else {
            None
        };
        let c_slot_base = st.c_cursor;

        let mut slice_cols = Vec::with_capacity(n_slices);
        let mut b_ids = Vec::with_capacity(n_slices);
        for s in 0..n_slices {
            let r0 = row0_start + s * (NPU_N as usize);
            if r0 >= n_out {
                break;
            }
            let vc = (n_out - r0).min(NPU_N as usize) as u32;
            let bid = st.ensure_weight_slice(w_ptr, ggml_type, r0 as u32, vc, k_dim)?;
            slice_cols.push((r0 as u32, vc));
            b_ids.push(bid);
        }
        if b_ids.is_empty() {
            return None;
        }
        let actual_slices = b_ids.len();

        for g in 0..plan.len() {
            st.ensure_a_buf(g)?;
            for s in 0..actual_slices {
                st.ensure_c_buf(g, c_slot_base + s)?;
            }
        }

        let stage = st.ctx.stage_stream();
        if !reuse_a {
            let ev = st.next_ready_ev();
            if hipEventRecord(ev, stream as hipStream_t) != hipSuccess {
                return None;
            }
            if hipStreamWaitEvent(stage as hipStream_t, ev, 0) != hipSuccess {
                return None;
            }
            if !is_f16_in {
                let elems = npu_rows * n_in;
                let scr = st.ensure_x_u16(elems)?;
                if use_f16_act {
                    st.ctx.f32_to_f16(x_f32, scr, elems as i64, stage);
                } else {
                    st.ctx.f32_to_bf16(x_f32, scr, elems as i64, stage);
                }
            }
            let x_src_u16 = if is_f16_in { x_f16 } else { st.x_u16_scratch };
            for (g, gp) in plan.iter().enumerate() {
                let a_id = st.a_bufs[g];
                let a_dev = st.ctx.device_ptr(a_id);
                let xg = x_src_u16.add(gp.row_offset * n_in);
                if use_f16_act {
                    st.ctx.encode_activations_f16(
                        xg,
                        n_in,
                        gp.kernel_rows,
                        gp.valid_rows,
                        k_dim,
                        0,
                        k_dim,
                        a_dev,
                        stage,
                    );
                } else {
                    st.ctx.encode_activations_bf16(
                        xg,
                        n_in,
                        gp.kernel_rows,
                        gp.valid_rows,
                        k_dim,
                        0,
                        k_dim,
                        a_dev,
                        stage,
                    );
                }
            }
            st.cached_act = Some(act_key);
        }

        let ready_stream = if reuse_a { std::ptr::null_mut() } else { stage };
        let mut c_ids = Vec::with_capacity(actual_slices);
        for (g, gp) in plan.iter().enumerate() {
            let a_id = st.a_bufs[g];
            c_ids.clear();
            for s in 0..actual_slices {
                c_ids.push(st.c_pool[g * MAX_C_SLOTS_PER_GROUP + c_slot_base + s]?);
            }
            if st
                .ctx
                .submit_kernel(gp.kernel_id, ready_stream, a_id, &b_ids, &c_ids)
                .is_err()
            {
                st.cached_act = None;
                st.active_lease = None;
                st.contention.trip_cooldown("submit_kernel failed");
                return None;
            }
        }
        if let Some(lease) = pending_lease {
            st.active_lease = Some(lease);
        }
        st.c_cursor = c_slot_base + actual_slices;
        st.op_inflight = true;

        Some(PendingNpuOp {
            plan,
            c_slot_base,
            slice_cols,
            npu_rows,
            n_out,
        })
    }

    /// Wait for pending NPU work on `stream` and decode `op` outputs into `y_dev` (`pitch = ldy`).
    pub unsafe fn finish_proj(
        &self,
        stream: *mut c_void,
        op: &PendingNpuOp,
        y_dev: *mut f32,
        ldy: usize,
    ) {
        let Ok(mut st) = self.inner.lock() else {
            return;
        };
        st.wait_inflight(stream);
        let stats = st.ctx.stats();
        st.contention
            .observe(stats.slices_run, stats.npu_wait_us_total as u64);
        for (g, gp) in op.plan.iter().enumerate() {
            let yg = y_dev.add(gp.row_offset * ldy);
            for (s, &(col0, valid_cols)) in op.slice_cols.iter().enumerate() {
                if let Some(cid) = st.c_pool[g * MAX_C_SLOTS_PER_GROUP + op.c_slot_base + s] {
                    let c_dev = st.ctx.device_ptr(cid);
                    st.ctx.decode_output(
                        c_dev,
                        yg,
                        gp.kernel_rows,
                        gp.valid_rows,
                        NPU_N,
                        ldy,
                        col0,
                        false,
                        valid_cols,
                        stream,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_kernels_2048() -> Vec<KernelEntry> {
        vec![
            KernelEntry {
                m: 4096,
                k: 2048,
                id: 10,
            },
            KernelEntry {
                m: 2048,
                k: 2048,
                id: 11,
            },
            KernelEntry {
                m: 1024,
                k: 2048,
                id: 12,
            },
            KernelEntry {
                m: 512,
                k: 2048,
                id: 13,
            },
        ]
    }

    fn sample_kernels_2560() -> Vec<KernelEntry> {
        vec![
            KernelEntry {
                m: 4096,
                k: 2560,
                id: 0,
            },
            KernelEntry {
                m: 2048,
                k: 2560,
                id: 1,
            },
            KernelEntry {
                m: 1024,
                k: 2560,
                id: 2,
            },
            KernelEntry {
                m: 512,
                k: 2560,
                id: 3,
            },
            KernelEntry {
                m: 256,
                k: 2560,
                id: 4,
            },
            KernelEntry {
                m: 128,
                k: 2560,
                id: 5,
            },
        ]
    }

    #[test]
    fn group_planning_exact_and_padded_tails() {
        let k2048 = sample_kernels_2048();
        let (p1, r1) = plan_groups_from_kernels(2048, &k2048, 4, true).unwrap();
        assert_eq!(r1, 2048);
        assert_eq!(p1.len(), 1);
        assert_eq!((p1[0].kernel_rows, p1[0].valid_rows), (2048, 2048));

        // 4096 + 1536 -> 4096 + 2048(valid=1536)
        let (p2, r2) = plan_groups_from_kernels(5632, &k2048, 4, true).unwrap();
        assert_eq!(r2, 5632);
        assert_eq!(p2.len(), 2);
        assert_eq!(
            (p2[0].kernel_rows, p2[0].valid_rows, p2[0].row_offset),
            (4096, 4096, 0)
        );
        assert_eq!(
            (p2[1].kernel_rows, p2[1].valid_rows, p2[1].row_offset),
            (2048, 1536, 4096)
        );

        // Small remainder < 384 when allow_tail=false leaves tail for GPU.
        let (p3, r3) = plan_groups_from_kernels(4224, &k2048, 4, false).unwrap();
        assert_eq!(r3, 4096);
        assert_eq!(p3.len(), 1);

        let k2560 = sample_kernels_2560();
        let (p4, r4) = plan_groups_from_kernels(1536, &k2560, 4, true).unwrap();
        assert_eq!(r4, 1536);
        assert_eq!(p4.len(), 1);
        assert_eq!((p4[0].kernel_rows, p4[0].valid_rows), (2048, 1536));

        let mut k2560_64 = k2560;
        k2560_64.push(KernelEntry {
            m: 64,
            k: 2560,
            id: 6,
        });
        let (p5, r5) = plan_groups_from_kernels(48, &k2560_64, 4, true).unwrap();
        assert_eq!(r5, 48);
        assert_eq!(p5.len(), 1);
        assert_eq!((p5[0].kernel_rows, p5[0].valid_rows), (64, 48));
        assert!(plan_groups_from_kernels(24, &k2560_64, 4, true).is_none());
    }

    #[test]
    fn slice_tunables_clamp_and_defaults() {
        let mut t = NpuSliceTunables {
            qkv_slices: -1,
            z_slices: 99,
            q_slices: 0,
            ffn_slices: -1,
            out_slices: 0,
            shexp_on: true,
            act_f16: false,
        };
        assert_eq!(t.slices_for_qkv(10, 2), 2);
        assert_eq!(t.slices_for_z(6, 2), 6);
        assert_eq!(t.slices_for_q(12, 3), 0);
        assert_eq!(t.slices_for_ffn(1, 2), 1);
        assert_eq!(t.slices_for_out(5), 0);
        t.out_slices = 2;
        assert_eq!(t.slices_for_out(5), 2);
    }

    #[test]
    #[ignore = "requires Strix Halo gfx1151 GPU + XDNA2 NPU + TALUS_NPU_DIR"]
    fn live_npu_prefill_k5120_and_k2048_parity() {
        use hip_sys::{
            hipFree, hipMalloc, hipMemcpy, hipMemcpyDeviceToHost, hipMemcpyHostToDevice,
            hipStreamCreate, hipStreamDestroy, hipStreamSynchronize,
        };
        if !npu_enabled_in_env() {
            return;
        }
        let npu = NpuPrefill::global_checked()
            .expect("NpuPrefill init")
            .expect("NpuPrefill enabled");

        for &(m_rows, k_in, n_out) in &[(4096usize, 5120usize, 1024usize), (4096, 2048, 1024)] {
            assert!(npu.has_k(k_in as u32), "missing K={k_in} kernel");
            // Construct deterministic FP32 activations [m_rows, k_in] and BF16 weights [n_out, k_in].
            let mut x_host = vec![0.0f32; m_rows * k_in];
            for r in 0..m_rows {
                for c in 0..k_in {
                    let v = (((r * 131 + c * 17) % 97) as f32 - 48.0) * 0.015625;
                    x_host[r * k_in + c] = v;
                }
            }
            let mut w_bf16 = vec![0u16; n_out * k_in];
            let mut w_f32 = vec![0.0f32; n_out * k_in];
            for r in 0..n_out {
                for c in 0..k_in {
                    let v = (((r * 73 + c * 29) % 89) as f32 - 44.0) * 0.015625;
                    let bits = (v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16;
                    w_bf16[r * k_in + c] = bits as u16;
                    w_f32[r * k_in + c] = f32::from_bits((bits as u32) << 16);
                }
            }

            let mut x_dev: *mut c_void = std::ptr::null_mut();
            let mut w_dev: *mut c_void = std::ptr::null_mut();
            let mut y_dev: *mut c_void = std::ptr::null_mut();
            let mut stream: hipStream_t = std::ptr::null_mut();
            unsafe {
                assert_eq!(hipMalloc(&mut x_dev, x_host.len() * 4), hipSuccess);
                assert_eq!(hipMalloc(&mut w_dev, w_bf16.len() * 2), hipSuccess);
                assert_eq!(hipMalloc(&mut y_dev, m_rows * n_out * 4), hipSuccess);
                assert_eq!(
                    hipMemcpy(
                        x_dev,
                        x_host.as_ptr().cast(),
                        x_host.len() * 4,
                        hipMemcpyHostToDevice,
                    ),
                    hipSuccess
                );
                assert_eq!(
                    hipMemcpy(
                        w_dev,
                        w_bf16.as_ptr().cast(),
                        w_bf16.len() * 2,
                        hipMemcpyHostToDevice,
                    ),
                    hipSuccess
                );
                assert_eq!(hipStreamCreate(&mut stream), hipSuccess);

                let op = npu
                    .start_proj(
                        stream.cast(),
                        w_dev,
                        30, // GGML_TYPE_BF16
                        k_in,
                        n_out,
                        0,
                        1,
                        x_dev.cast::<f32>(),
                        std::ptr::null(),
                        m_rows,
                        true,
                        false,
                    )
                    .expect("start_proj");
                npu.finish_proj(stream.cast(), &op, y_dev.cast::<f32>(), n_out);
                assert_eq!(hipStreamSynchronize(stream), hipSuccess);

                let mut y_host = vec![0.0f32; m_rows * n_out];
                assert_eq!(
                    hipMemcpy(
                        y_host.as_mut_ptr().cast(),
                        y_dev,
                        y_host.len() * 4,
                        hipMemcpyDeviceToHost,
                    ),
                    hipSuccess
                );

                // Compare a deterministic sample of output elements against exact FP32 dot product.
                let mut sum_sq_err = 0.0f64;
                let mut sum_sq_ref = 0.0f64;
                for r in (0..m_rows).step_by(64) {
                    for c in (0..n_out).step_by(64) {
                        let mut acc = 0.0f64;
                        for k in 0..k_in {
                            acc += (x_host[r * k_in + k] as f64) * (w_f32[c * k_in + k] as f64);
                        }
                        let got = y_host[r * n_out + c] as f64;
                        let diff = got - acc;
                        sum_sq_err += diff * diff;
                        sum_sq_ref += acc * acc;
                    }
                }
                let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
                eprintln!("npu_prefill live parity {m_rows}x{k_in}x{n_out}: rel_l2={rel_l2:.5}");
                assert!(rel_l2 < 0.03, "rel_l2 too high: {rel_l2}");

                let _ = hipStreamDestroy(stream);
                let _ = hipFree(x_dev);
                let _ = hipFree(w_dev);
                let _ = hipFree(y_dev);
            }
        }
    }
}
