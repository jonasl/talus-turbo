//! Rust-owned `SessionState` buffer sizing, arena carving, and allocation for `qwen4exp`
//! (CPP_REMOVAL_PLAN Cut 3B step 2 / Cut 3C step 2).
//!
//! Mirrors the exact byte arithmetic and carve order of `src/core/session.cpp`, `src/core/layer.cpp`,
//! `src/kernels/cuda/gr.cu`, `src/kernels/cuda/shared_expert.cu`, and
//! `src/kernels/cuda/qsa_decode_attn.cu` so a Rust-allocated session arena is layout-identical to
//! the C++ `SessionState` carve without touching `session.cpp`.

use std::ffi::c_void;

use hip_sys::{
    hipFreeHost, hipHostMalloc, hipHostMallocMapped, hipHostMallocPortable, hipMemcpyAsync,
    hipMemcpyDeviceToDevice, hipMemsetAsync, hipStream_t, hipSuccess,
};
use talus_core_api::DeviceId;
use talus_hip::DeviceBuf;
use talus_mem::kv_vmm::KvFormat;

use super::skeleton::Qwen4ExpModelConfig;

/// `SESSION_STATE_ALIGN` from `src/core/session.cpp`.
pub const SESSION_STATE_ALIGN: u64 = 256;
/// `Q8K_BYTES_PER_BLOCK` / `Q8K_ELEMS_PER_BLOCK` from `src/core/layer.cpp`.
pub const Q8K_BYTES_PER_BLOCK: u64 = 292;
pub const Q8K_ELEMS_PER_BLOCK: u64 = 256;
/// `kTopkMaxCells` from `include/strata/kernels/qsa.hpp`.
pub const K_TOPK_MAX_CELLS: i64 = 32_768;
/// `kStepCount` from `include/strata/kernels/qsa.hpp`.
pub const K_STEP_COUNT: usize = 4;
/// `KV_Q8_GROUP` from `include/strata/kernels/kv_q8.hpp`.
pub const KV_Q8_GROUP: u64 = 64;
/// `QK4_0` / `sizeof(block_q4_0)` from `include/strata/kernels/kv_q4.hpp`.
pub const QK4_0: u64 = 32;
pub const BLOCK_Q4_0_BYTES: u64 = 18;
/// `NG_HIST` and `NG_HC_DIM` from `include/strata/kernels/ngram.hpp`.
pub const NG_HIST: u64 = 9;
pub const NG_HC_DIM: u64 = 4 * 2560;
/// `CHUNK` and `HD` from `src/kernels/cuda/qsa_decode_attn.cu`.
const ATTN_CHUNK: i64 = 64;
const ATTN_HD: u64 = 256;

#[inline]
pub const fn align_up(n: u64, a: u64) -> u64 {
    (n + a - 1) / a * a
}

#[inline]
pub const fn align_up16(n: u64) -> u64 {
    (n + 15) & !15u64
}

#[inline]
pub const fn q8k_bytes(n: i64) -> u64 {
    (n as u64 / Q8K_ELEMS_PER_BLOCK) * Q8K_BYTES_PER_BLOCK
}

#[inline]
pub const fn kv_q4_bytes_per_head(head_dim: i64) -> u64 {
    (head_dim as u64 / QK4_0) * BLOCK_Q4_0_BYTES
}

#[inline]
pub const fn kv_q4_bytes_per_cell(n_head_kv: i64, head_dim: i64) -> u64 {
    n_head_kv as u64 * kv_q4_bytes_per_head(head_dim) * 2
}

#[inline]
pub const fn kv_q8_bytes_per_cell(n_head_kv: i64, head_dim: i64) -> u64 {
    n_head_kv as u64 * head_dim as u64 * 2
        + n_head_kv as u64 * (head_dim as u64 / KV_Q8_GROUP) * 2 * 2
}

#[inline]
pub const fn qsa_selection_width(n_kv: i64, idx_top_k: i64, idx_block: i64) -> i64 {
    let w = idx_top_k + idx_block - 1;
    if n_kv < w {
        n_kv
    } else {
        w
    }
}

#[inline]
pub const fn qsa_step_bytes() -> u64 {
    (K_STEP_COUNT as u64) * 4
}

#[inline]
pub const fn qsa_decode_attn_scratch_floats(cap: i64, n_head: i64) -> u64 {
    let chunks = (cap + ATTN_CHUNK - 1) / ATTN_CHUNK;
    (chunks as u64) * (n_head as u64) * (ATTN_HD + 2) + 64
}

#[inline]
pub const fn shared_expert_scratch_bytes(n_ff: i64) -> u64 {
    let a = align_up16(n_ff as u64 * 4);
    let q0 = align_up16((n_ff as u64 / 32) * 34);
    let qk = align_up16((n_ff as u64 / 256) * 292);
    a * 2 + q0 + qk + 32
}

#[inline]
pub const fn gr_workspace_bytes(cfg: &Qwen4ExpModelConfig) -> u64 {
    let hc_dim = (cfg.hc * cfg.n_embd) as u64;
    let hc_lr = cfg.hc_lr as u64;
    align_up16(hc_dim * 4)
        + align_up16(hc_dim * 2)
        + align_up16(hc_lr * 2)
        + align_up16(hc_dim * 4)
        + align_up16(hc_lr * 4)
}

#[inline]
pub const fn ple_hist_bytes() -> u64 {
    NG_HIST * NG_HC_DIM * 4
}

/// Floats per GDN layer's recurrent state + conv history (`src/core/session.cpp`).
#[inline]
pub const fn gdn_state_floats(cfg: &Qwen4ExpModelConfig) -> u64 {
    (cfg.ssm_state_size * cfg.ssm_v_heads * cfg.ssm_state_size) as u64
        + (cfg.ssm_conv_channels * (cfg.ssm_d_conv - 1)) as u64
}

/// Session-sizing options matching the C++ globals read by `qsa_state_bytes`.
#[derive(Clone, Copy, Debug)]
pub struct SessionAllocOptions {
    pub kv_format: KvFormat,
    pub kv_shared_vram: bool,
    pub kv_elastic: bool,
    pub kv_resident: i64,
    pub kv_int8_rotate: bool,
    pub borrow_rope: bool,
    pub page_size: i64,
}

impl Default for SessionAllocOptions {
    fn default() -> Self {
        Self {
            kv_format: KvFormat::F16,
            kv_shared_vram: false,
            kv_elastic: false,
            kv_resident: 0,
            kv_int8_rotate: false,
            borrow_rope: false,
            page_size: 4,
        }
    }
}

/// Per-layer KV storage plan (`kv_plan` in `src/core/layer.cpp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPlan {
    pub mode: i32,
    pub pages: i64,
    pub slots: i64,
    pub pooled_rows: i64,
}

pub const KV_RESIDENT_MIN: i64 = 20_480;

pub fn kv_plan(
    cfg: &Qwen4ExpModelConfig,
    opts: &SessionAllocOptions,
    max_cells: i64,
    ring_cells: i64,
) -> KvPlan {
    let page_size = opts.page_size.max(1);
    let pages = (max_cells + page_size - 1) / page_size;
    let mut p = KvPlan {
        mode: 0,
        pages,
        slots: pages,
        pooled_rows: max_cells / cfg.idx_block.max(1) + 2,
    };
    if opts.kv_resident <= 0 || ring_cells < 0 {
        return p;
    }
    if ring_cells > 0 {
        let r = (ring_cells + page_size - 1) / page_size;
        if r < p.pages {
            p.mode = 2;
            p.slots = r;
            p.pooled_rows = 2;
        }
    } else {
        let r = (opts.kv_resident.max(KV_RESIDENT_MIN) + page_size - 1) / page_size;
        if r < p.pages {
            p.mode = 1;
            p.slots = r;
        }
    }
    p
}

/// `kv_pool_bytes` in `src/core/layer.cpp`.
pub fn kv_pool_bytes(
    cfg: &Qwen4ExpModelConfig,
    opts: &SessionAllocOptions,
    pages: i64,
    hybrid: bool,
) -> u64 {
    let ps = opts.page_size.max(1) as u64;
    let p = pages as u64;
    let n_kv = cfg.n_head_kv as u64;
    let hd = cfg.head_dim as u64;
    if hybrid {
        let rows = p * ps * n_kv;
        return rows * hd
            + rows * (hd / KV_Q8_GROUP) * 2
            + rows * kv_q4_bytes_per_head(cfg.head_dim)
            + 64;
    }
    match opts.kv_format {
        KvFormat::Q4 => p * ps * kv_q4_bytes_per_cell(cfg.n_head_kv, cfg.head_dim) + 64,
        KvFormat::Int8 | KvFormat::Hybrid => {
            p * ps * kv_q8_bytes_per_cell(cfg.n_head_kv, cfg.head_dim) + 64
        }
        KvFormat::RhtK4V4 | KvFormat::RhtK4V2 | KvFormat::RhtK2V2 => {
            let rows = p * ps * n_kv;
            let k_b = opts.kv_format.split_row_bytes(hd as usize, false) as u64;
            let v_b = opts.kv_format.split_row_bytes(hd as usize, true) as u64;
            let sc_b = (hd / KV_Q8_GROUP) * 2 * 2;
            rows * (k_b + v_b + sc_b) + 64
        }
        KvFormat::F16 | KvFormat::None => p * n_kv * ps * hd * 2 * 2,
    }
}

/// `kv_stream_map_bytes` (`src/kernels/cuda/kv_stream.cu`: 5 * slots + kKvCtlInts ints).
#[inline]
pub const fn kv_stream_map_bytes(slots: i64) -> u64 {
    (5 * slots as u64 + 16) * 4
}

/// `gdn_buffers_bytes` in `src/core/layer.cpp`.
pub fn gdn_buffers_bytes(cfg: &Qwen4ExpModelConfig) -> u64 {
    let c = cfg.ssm_conv_channels as u64;
    let v = cfg.ssm_value_dim as u64;
    let hv = cfg.ssm_v_heads as u64;
    let s = cfg.ssm_state_size as u64;
    let parts = [
        q8k_bytes(cfg.n_embd),
        (cfg.n_embd as u64 / 32) * 34,
        cfg.n_embd as u64 * 2,
        c * 4,
        c * 4,
        c * 4,
        hv * 4,
        hv * 4,
        hv * 4,
        hv * s * 4,
        v * 4,
        v * 4,
        q8k_bytes(cfg.ssm_value_dim),
        (v / 32) * 34,
        s * hv * s * 4,
        c * (cfg.ssm_d_conv - 1) as u64 * 4,
    ];
    parts.iter().map(|&x| align_up16(x)).sum()
}

/// `moe_buffers_bytes` in `src/core/layer.cpp`.
pub fn moe_buffers_bytes(cfg: &Qwen4ExpModelConfig, k: i64) -> u64 {
    let parts = [
        cfg.n_embd as u64 * 2,
        cfg.n_embd as u64 * 2,
        cfg.n_expert as u64 * 4,
        k as u64 * 4,
        k as u64 * 4,
        cfg.n_embd as u64 * 4,
        shared_expert_scratch_bytes(cfg.n_ff),
        (cfg.n_embd as u64 / 32) * 34,
        q8k_bytes(cfg.n_embd),
    ];
    parts.iter().map(|&x| align_up16(x)).sum()
}

/// `block_buffers_bytes` in `src/core/layer.cpp`.
pub fn block_buffers_bytes(cfg: &Qwen4ExpModelConfig) -> u64 {
    let mut n = 0u64;
    n += (cfg.hc * cfg.n_embd) as u64 * 4;
    n += cfg.n_embd as u64 * 4;
    n += cfg.n_embd as u64 * 4;
    n += cfg.hc as u64 * 4;
    n += cfg.hc as u64 * 4 * 2 + 32;
    n += q8k_bytes(cfg.n_embd);
    n += gr_workspace_bytes(cfg);
    align_up16(n) + 256
}

/// `qsa_buffers_bytes` in `src/core/layer.cpp`.
pub fn qsa_buffers_bytes(cfg: &Qwen4ExpModelConfig, max_cells: i64) -> u64 {
    let cap = qsa_selection_width(K_TOPK_MAX_CELLS, cfg.idx_top_k, cfg.idx_block);
    let mut n = 0u64;
    n += q8k_bytes(cfg.n_embd);
    n += (cfg.n_embd as u64 / 32) * 34;
    n += cfg.n_embd as u64 * 2;
    n += (cfg.n_head * 2 * cfg.head_dim) as u64 * 4;
    n += (cfg.n_head * cfg.head_dim) as u64 * 4;
    n += (cfg.n_head_kv * cfg.head_dim) as u64 * 4 * 2;
    n += cfg.idx_key_dim as u64 * 4;
    n += (cfg.idx_q_heads * cfg.idx_key_dim) as u64 * 4;
    n += max_cells as u64 * 4;
    n += cap as u64 * 4;
    n += (cap * cfg.n_head_kv * cfg.head_dim) as u64 * 2 * 2;
    n += (cfg.n_head * cfg.head_dim) as u64 * 4;
    n += (cfg.n_head * cfg.head_dim) as u64 * 2;
    n += (cfg.n_head * cfg.head_dim) as u64 * 4;
    n += q8k_bytes(cfg.n_head * cfg.head_dim);
    n += qsa_decode_attn_scratch_floats(cap, cfg.n_head) * 4 + 16;
    align_up16(n) + 256
}

/// `qsa_state_bytes` in `src/core/layer.cpp`.
pub fn qsa_state_bytes(
    cfg: &Qwen4ExpModelConfig,
    opts: &SessionAllocOptions,
    max_cells: i64,
    with_rope: bool,
    ring_cells: i64,
) -> u64 {
    let p = kv_plan(cfg, opts, max_cells, ring_cells);
    let mut n = 0u64;
    let shared_vram = opts.kv_shared_vram && p.mode == 0 && ring_cells == 0;
    if !(opts.kv_elastic && p.mode == 0) && !shared_vram {
        let hybrid = opts.kv_format == KvFormat::Hybrid && ring_cells <= 0;
        n += kv_pool_bytes(cfg, opts, p.slots, hybrid) + 4 * 16;
    }
    n += p.pages as u64 * 4;
    if p.mode == 1 {
        n += kv_stream_map_bytes(p.slots) + 6 * 16;
    }
    n += (cfg.idx_block - 1) as u64 * cfg.idx_key_dim as u64 * 4;
    n += cfg.idx_key_dim as u64 * 4;
    n += p.pooled_rows as u64 * cfg.idx_key_dim as u64 * 4;
    n += 16;
    if with_rope {
        n += max_cells as u64 * (cfg.n_rot as u64 / 2) * 4 * 2;
    }
    n += qsa_step_bytes() + 16;
    n += cfg.n_head as u64 * 4;
    align_up16(n) + 256
}

/// Count QSA layers with index `< bound`.
pub fn qsa_layers_below(cfg: &Qwen4ExpModelConfig, bound: i64) -> i64 {
    let b = bound.clamp(0, cfg.n_layers);
    (0..b).filter(|&l| cfg.is_qsa_layer(l)).count() as i64
}

/// Count GDN layers with index `< bound`.
pub fn gdn_layers_below(cfg: &Qwen4ExpModelConfig, bound: i64) -> i64 {
    let b = bound.clamp(0, cfg.n_layers);
    b - qsa_layers_below(cfg, b)
}

/// `session_bytes` in `src/core/session.cpp`.
pub fn session_bytes(
    cfg: &Qwen4ExpModelConfig,
    opts: &SessionAllocOptions,
    max_cells: i64,
    k: i64,
    layer_lo: i64,
    layer_hi: i64,
) -> u64 {
    let hi = if layer_hi < 0 || layer_hi > cfg.n_layers {
        cfg.n_layers
    } else {
        layer_hi
    };
    let lo = layer_lo.max(0);
    let q_lo = qsa_layers_below(cfg, lo);
    let q_hi = qsa_layers_below(cfg, hi);
    let q_n = (q_hi - q_lo).max(if cfg.n_qsa_layers() > 0 { 1 } else { 0 });
    let gdn_n = ((hi - lo) - (q_hi - q_lo).max(0)).max(0);
    let mut n = 0u64;
    n += gdn_buffers_bytes(cfg);
    n += (gdn_n as u64) * gdn_state_floats(cfg) * 4;
    if cfg.n_qsa_layers() > 0 {
        n += qsa_state_bytes(cfg, opts, max_cells, !opts.borrow_rope, 0)
            + (q_n - 1) as u64 * qsa_state_bytes(cfg, opts, max_cells, false, 0);
    }
    n += qsa_buffers_bytes(cfg, max_cells);
    n += moe_buffers_bytes(cfg, k);
    n += block_buffers_bytes(cfg);
    n += ple_hist_bytes();
    align_up(n, SESSION_STATE_ALIGN) + 4096
}

/// Simple 16-byte-aligned bump cursor matching `Cursor` in `src/core/layer.cpp`.
struct Cursor {
    base: *mut u8,
    used: u64,
}

impl Cursor {
    fn take_bytes(&mut self, bytes: u64) -> *mut u8 {
        let p = if self.base.is_null() {
            std::ptr::null_mut()
        } else {
            unsafe { self.base.add(self.used as usize) }
        };
        self.used += align_up16(bytes);
        p
    }

    fn take<T>(&mut self, count: u64) -> *mut T {
        self.take_bytes(count * std::mem::size_of::<T>() as u64)
            .cast::<T>()
    }
}

/// Carved device pointers for one QSA layer's persistent state (`strata::core::QsaState`).
#[derive(Clone, Copy, Debug)]
pub struct CarvedQsaState {
    pub k_pool: *mut u16,
    pub v_pool: *mut u16,
    pub kv_int8: bool,
    pub k_q: *mut i8,
    pub v_q: *mut i8,
    pub k_scale: *mut u16,
    pub v_scale: *mut u16,
    pub kv_q4: bool,
    /// Non-zero when using shared RHT+Lloyd-Max KV (`4 = rht_k4v4`, `5 = rht_k4v2`, `6 = rht_k2v2`).
    pub kv_rht_fmt: i32,
    pub k_q4: *mut u8,
    pub v_q4: *mut u8,
    pub kv_hybrid: bool,
    pub kv_rot: bool,
    pub kv_shared_vram: bool,
    pub page_table: *mut i32,
    pub n_pages: i64,
    pub max_cells: i64,
    pub kv_mode: i32,
    pub n_slots: i64,
    pub idx_pooled_rows: i64,
    pub idx_tail: *mut f32,
    pub idx_dead: *mut f32,
    pub idx_pooled: *mut f32,
    pub idx_block_pos: *mut i32,
    pub cos_tab: *mut f32,
    pub sin_tab: *mut f32,
    pub owns_rope: bool,
    pub step: *mut i32,
    pub attention_status: *mut i32,
    pub pos_dev: *mut i32,
    pub host_step: *mut i32,
    pub host_pos: *mut i32,
}

impl CarvedQsaState {
    /// Encodes `kv_q4` / `kv_rht_fmt` into the C ABI `int32_t kv_q4` field:
    /// `0` = non-Q4/RHT, `1` = `q4_0`, `4` = `rht_k4v4`, `5` = `rht_k4v2`, `6` = `rht_k2v2`.
    #[inline]
    pub const fn kv_q4_code(&self) -> i32 {
        if self.kv_rht_fmt != 0 {
            self.kv_rht_fmt
        } else if self.kv_q4 {
            1
        } else {
            0
        }
    }
}

impl Default for CarvedQsaState {
    fn default() -> Self {
        Self {
            k_pool: std::ptr::null_mut(),
            v_pool: std::ptr::null_mut(),
            kv_int8: false,
            k_q: std::ptr::null_mut(),
            v_q: std::ptr::null_mut(),
            k_scale: std::ptr::null_mut(),
            v_scale: std::ptr::null_mut(),
            kv_q4: false,
            kv_rht_fmt: 0,
            k_q4: std::ptr::null_mut(),
            v_q4: std::ptr::null_mut(),
            kv_hybrid: false,
            kv_rot: false,
            kv_shared_vram: false,
            page_table: std::ptr::null_mut(),
            n_pages: 0,
            max_cells: 0,
            kv_mode: 0,
            n_slots: 0,
            idx_pooled_rows: 0,
            idx_tail: std::ptr::null_mut(),
            idx_dead: std::ptr::null_mut(),
            idx_pooled: std::ptr::null_mut(),
            idx_block_pos: std::ptr::null_mut(),
            cos_tab: std::ptr::null_mut(),
            sin_tab: std::ptr::null_mut(),
            owns_rope: false,
            step: std::ptr::null_mut(),
            attention_status: std::ptr::null_mut(),
            pos_dev: std::ptr::null_mut(),
            host_step: std::ptr::null_mut(),
            host_pos: std::ptr::null_mut(),
        }
    }
}

/// Rust-owned device arena and carved pointers for one `qwen4exp` session.
pub struct OwnedSession {
    pub arena: DeviceBuf<u8>,
    pub cfg: Qwen4ExpModelConfig,
    pub opts: SessionAllocOptions,
    pub max_cells: i64,
    pub k: i64,
    pub layer_lo: i64,
    pub layer_hi: i64,
    pub qsa_ord0: i64,
    pub qsa_alloc: i64,
    pub gdn_ord0: i64,
    pub gdn_alloc: i64,
    pub gdn_state: *mut f32,
    pub block_r: *mut f32,
    pub ple_hist: *mut f32,
    pub ple_prev: [i32; 2],
    pub ple_token: i32,
    pub qsa_states: Vec<CarvedQsaState>,
    pub used_bytes: u64,
}

// SAFETY: device pointers point into `self.arena` and pinned host memory freed in `Drop`.
unsafe impl Send for OwnedSession {}
unsafe impl Sync for OwnedSession {}

impl OwnedSession {
    /// Allocate a device arena sized by [`session_bytes`] and carve all regions, including
    /// pinned mapped `host_step` / `host_pos` staging for every owned QSA layer.
    pub fn alloc(
        device: DeviceId,
        cfg: Qwen4ExpModelConfig,
        opts: SessionAllocOptions,
        max_cells: i64,
        k: i64,
        layer_lo: i64,
        layer_hi: i64,
        share_rope: Option<(*mut f32, *mut f32)>,
    ) -> Result<Self, String> {
        let hi = if layer_hi < 0 || layer_hi > cfg.n_layers {
            cfg.n_layers
        } else {
            layer_hi
        };
        let lo = layer_lo.max(0);
        let mut alloc_opts = opts;
        if share_rope.is_some() {
            alloc_opts.borrow_rope = true;
        }
        let total = session_bytes(&cfg, &alloc_opts, max_cells, k, lo, hi);
        let arena = DeviceBuf::<u8>::alloc(device, total as usize)
            .map_err(|e| format!("session arena hipMalloc({total}): {e}"))?;
        let base = arena.as_mut_ptr();
        let mut used = 0u64;
        let mut take = |bytes: u64| -> *mut u8 {
            let r = unsafe { base.add(used as usize) };
            used = align_up(used + bytes, SESSION_STATE_ALIGN);
            r
        };

        let q_lo = qsa_layers_below(&cfg, lo);
        let q_hi = qsa_layers_below(&cfg, hi);
        let q_n_range = q_hi - q_lo;
        let qsa_ord0 = q_lo;
        let qsa_alloc = q_n_range.max(if cfg.n_qsa_layers() > 0 { 1 } else { 0 });
        let gdn_ord0 = gdn_layers_below(&cfg, lo);
        let gdn_alloc = ((hi - lo) - q_n_range).max(0);

        let _gdn_buf_base = take(gdn_buffers_bytes(&cfg));
        let gdn_state = take(gdn_alloc as u64 * gdn_state_floats(&cfg) * 4).cast::<f32>();

        let first = qsa_state_bytes(&cfg, &alloc_opts, max_cells, share_rope.is_none(), 0);
        let rest = qsa_state_bytes(&cfg, &alloc_opts, max_cells, false, 0);
        let qsa_arena_bytes = if cfg.n_qsa_layers() > 0 {
            first + (qsa_alloc - 1).max(0) as u64 * rest
        } else {
            0
        };
        let qsa_state_arena = take(qsa_arena_bytes);
        let _qsa_buf_arena = take(qsa_buffers_bytes(&cfg, max_cells));
        let _moe_arena = take(moe_buffers_bytes(&cfg, k));
        let block_arena = take(block_buffers_bytes(&cfg));
        let ple_hist = take(ple_hist_bytes()).cast::<f32>();
        let block_r = block_arena.cast::<f32>();

        if used > total {
            return Err(format!(
                "session carve overflow: used={used} > total={total}"
            ));
        }

        let mut qsa_states = vec![CarvedQsaState::default(); cfg.n_qsa_layers()];
        let mut primary_rope = share_rope;
        for j in 0..qsa_alloc {
            let slot_base = unsafe {
                qsa_state_arena.add(if j == 0 {
                    0
                } else {
                    (first + (j - 1) as u64 * rest) as usize
                })
            };
            let p = kv_plan(&cfg, &alloc_opts, max_cells, 0);
            let mut c = Cursor {
                base: slot_base,
                used: 0,
            };
            let kv_rht_fmt = match alloc_opts.kv_format {
                KvFormat::RhtK4V4 => 4,
                KvFormat::RhtK4V2 => 5,
                KvFormat::RhtK2V2 => 6,
                _ => 0,
            };
            let mut st = CarvedQsaState {
                kv_int8: alloc_opts.kv_format == KvFormat::Int8,
                kv_q4: alloc_opts.kv_format == KvFormat::Q4,
                kv_rht_fmt,
                kv_hybrid: alloc_opts.kv_format == KvFormat::Hybrid,
                kv_mode: p.mode,
                n_slots: p.slots,
                n_pages: p.pages,
                max_cells,
                idx_pooled_rows: p.pooled_rows,
                kv_shared_vram: p.mode == 0 && alloc_opts.kv_shared_vram,
                ..Default::default()
            };
            st.kv_rot = st.kv_q4 || st.kv_rht_fmt != 0 || (st.kv_int8 && alloc_opts.kv_int8_rotate);
            let rows = p.slots as u64 * cfg.n_head_kv as u64 * alloc_opts.page_size.max(1) as u64;
            let q4_row = kv_q4_bytes_per_head(cfg.head_dim);
            if !st.kv_shared_vram && !(alloc_opts.kv_elastic && p.mode == 0) {
                if st.kv_rht_fmt == 4 {
                    st.k_q4 = c.take::<u8>(rows * (cfg.head_dim as u64 / 2));
                    st.v_q4 = c.take::<u8>(rows * (cfg.head_dim as u64 / 2));
                    st.k_scale = c.take::<u16>(rows * (cfg.head_dim as u64 / KV_Q8_GROUP));
                    st.v_scale = c.take::<u16>(rows * (cfg.head_dim as u64 / KV_Q8_GROUP));
                } else if st.kv_rht_fmt == 5 {
                    st.k_q4 = c.take::<u8>(rows * (cfg.head_dim as u64 / 2));
                    st.v_q = c.take::<i8>(rows * (cfg.head_dim as u64 / 4));
                    st.k_scale = c.take::<u16>(rows * (cfg.head_dim as u64 / KV_Q8_GROUP));
                    st.v_scale = c.take::<u16>(rows * (cfg.head_dim as u64 / KV_Q8_GROUP));
                } else if st.kv_rht_fmt == 6 {
                    st.k_q = c.take::<i8>(rows * (cfg.head_dim as u64 / 4));
                    st.k_q4 = st.k_q as *mut u8;
                    st.v_q = c.take::<i8>(rows * (cfg.head_dim as u64 / 4));
                    st.k_scale = c.take::<u16>(rows * (cfg.head_dim as u64 / KV_Q8_GROUP));
                    st.v_scale = c.take::<u16>(rows * (cfg.head_dim as u64 / KV_Q8_GROUP));
                } else if st.kv_hybrid {
                    st.k_q = c.take::<i8>(rows * cfg.head_dim as u64);
                    st.k_scale = c.take::<u16>(rows * (cfg.head_dim as u64 / KV_Q8_GROUP));
                    st.v_q4 = c.take::<u8>(rows * q4_row);
                } else if st.kv_q4 {
                    st.k_q4 = c.take::<u8>(rows * q4_row);
                    st.v_q4 = c.take::<u8>(rows * q4_row);
                } else if st.kv_int8 {
                    st.k_q = c.take::<i8>(rows * cfg.head_dim as u64);
                    st.v_q = c.take::<i8>(rows * cfg.head_dim as u64);
                    st.k_scale = c.take::<u16>(rows * (cfg.head_dim as u64 / KV_Q8_GROUP));
                    st.v_scale = c.take::<u16>(rows * (cfg.head_dim as u64 / KV_Q8_GROUP));
                } else {
                    st.k_pool = c.take::<u16>(rows * cfg.head_dim as u64);
                    st.v_pool = c.take::<u16>(rows * cfg.head_dim as u64);
                }
            }
            st.page_table = c.take::<i32>(p.pages as u64);
            if p.mode == 1 {
                let _ = c.take_bytes(kv_stream_map_bytes(p.slots));
            }
            st.idx_tail = c.take::<f32>((cfg.idx_block - 1) as u64 * cfg.idx_key_dim as u64);
            st.idx_dead = c.take::<f32>(cfg.idx_key_dim as u64);
            st.idx_pooled = c.take::<f32>(p.pooled_rows as u64 * cfg.idx_key_dim as u64);
            st.idx_block_pos = c.take::<i32>(1);
            if let Some((cos_p, sin_p)) = primary_rope {
                st.cos_tab = cos_p;
                st.sin_tab = sin_p;
            } else {
                let elems = max_cells as u64 * (cfg.n_rot as u64 / 2);
                st.cos_tab = c.take::<f32>(elems);
                st.sin_tab = c.take::<f32>(elems);
                st.owns_rope = true;
                primary_rope = Some((st.cos_tab, st.sin_tab));
            }
            st.step = c.take::<i32>(K_STEP_COUNT as u64);
            st.attention_status = c.take::<i32>(1);
            st.pos_dev = c.take::<i32>(cfg.n_head as u64);

            let mut hs: *mut c_void = std::ptr::null_mut();
            let mut hp: *mut c_void = std::ptr::null_mut();
            let flags = hipHostMallocMapped | hipHostMallocPortable;
            let step_bytes = qsa_step_bytes() as usize + std::mem::size_of::<i32>();
            let pos_bytes = cfg.n_head as usize * std::mem::size_of::<i32>();
            if unsafe { hipHostMalloc(&mut hs, step_bytes, flags) } != hipSuccess
                || unsafe { hipHostMalloc(&mut hp, pos_bytes, flags) } != hipSuccess
            {
                if !hs.is_null() {
                    let _ = unsafe { hipFreeHost(hs) };
                }
                if !hp.is_null() {
                    let _ = unsafe { hipFreeHost(hp) };
                }
                return Err("session qsa host_step/host_pos hipHostMalloc failed".into());
            }
            st.host_step = hs.cast::<i32>();
            st.host_pos = hp.cast::<i32>();
            unsafe { *st.host_step.add(K_STEP_COUNT) = 0 };
            qsa_states[(qsa_ord0 + j) as usize] = st;
        }

        Ok(Self {
            arena,
            cfg,
            opts: alloc_opts,
            max_cells,
            k,
            layer_lo: lo,
            layer_hi: hi,
            qsa_ord0,
            qsa_alloc,
            gdn_ord0,
            gdn_alloc,
            gdn_state,
            block_r,
            ple_hist,
            ple_prev: [-1, -1],
            ple_token: -1,
            qsa_states,
            used_bytes: used,
        })
    }

    /// Equivalent of `strata::core::session_zero`: resets residual `R`, GDN state, PLE history,
    /// and QSA indexer state asynchronously on `stream`.
    pub unsafe fn zero_async(&mut self, r_init: *const f32, stream: hipStream_t) {
        if !r_init.is_null() {
            for c in 0..self.cfg.hc {
                let dst = self.block_r.add((c * self.cfg.n_embd) as usize).cast();
                let _ = hipMemcpyAsync(
                    dst,
                    r_init.cast(),
                    self.cfg.n_embd as usize * 4,
                    hipMemcpyDeviceToDevice,
                    stream,
                );
            }
        } else {
            let _ = hipMemsetAsync(
                self.block_r.cast(),
                0,
                (self.cfg.hc * self.cfg.n_embd) as usize * 4,
                stream,
            );
        }
        let gdn_bytes = self.gdn_alloc as usize * gdn_state_floats(&self.cfg) as usize * 4;
        if gdn_bytes > 0 {
            let _ = hipMemsetAsync(self.gdn_state.cast(), 0, gdn_bytes, stream);
        }
        for j in 0..self.qsa_alloc {
            let st = &self.qsa_states[(self.qsa_ord0 + j) as usize];
            let _ = hipMemsetAsync(
                st.idx_tail.cast(),
                0,
                (self.cfg.idx_block - 1) as usize * self.cfg.idx_key_dim as usize * 4,
                stream,
            );
            let _ = hipMemsetAsync(
                st.idx_dead.cast(),
                0,
                self.cfg.idx_key_dim as usize * 4,
                stream,
            );
            let _ = hipMemsetAsync(
                st.idx_pooled.cast(),
                0,
                st.idx_pooled_rows as usize * self.cfg.idx_key_dim as usize * 4,
                stream,
            );
            if !st.idx_block_pos.is_null() {
                let _ = hipMemsetAsync(st.idx_block_pos.cast(), 0, 4, stream);
            }
        }
        let _ = hipMemsetAsync(self.ple_hist.cast(), 0, ple_hist_bytes() as usize, stream);
        self.ple_prev = [-1, -1];
        self.ple_token = -1;
    }
}

impl Drop for OwnedSession {
    fn drop(&mut self) {
        for st in &mut self.qsa_states {
            if !st.host_step.is_null() {
                let _ = unsafe { hipFreeHost(st.host_step.cast()) };
                st.host_step = std::ptr::null_mut();
            }
            if !st.host_pos.is_null() {
                let _ = unsafe { hipFreeHost(st.host_pos.cast()) };
                st.host_pos = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flash_next_and_q4_lite_session_sizing_invariants() {
        let fn_cfg = Qwen4ExpModelConfig::default();
        let q4_cfg = Qwen4ExpModelConfig::q4_lite();
        let opts = SessionAllocOptions {
            kv_format: KvFormat::Hybrid,
            kv_shared_vram: true,
            ..Default::default()
        };

        assert_eq!(gdn_state_floats(&fn_cfg), 128 * 48 * 128 + 10240 * 3);
        assert_eq!(gdn_state_floats(&q4_cfg), 128 * 32 * 128 + 8192 * 3);
        assert_eq!(q8k_bytes(2560), 10 * 292);
        assert_eq!(q8k_bytes(2048), 8 * 292);
        assert_eq!(kv_q4_bytes_per_head(256), 144);
        assert_eq!(qsa_selection_width(K_TOPK_MAX_CELLS, 2048, 4), 2051);
        assert_eq!(qsa_selection_width(100, 2048, 4), 100);
        assert_eq!(ple_hist_bytes(), 9 * 10240 * 4);

        let fn_shared = session_bytes(&fn_cfg, &opts, 131_072, fn_cfg.n_expert_used, 0, -1);
        let q4_shared = session_bytes(&q4_cfg, &opts, 131_072, q4_cfg.n_expert_used, 0, -1);
        assert!(fn_shared > q4_shared);

        // Borrowed-RoPE batch slot saves max_cells * (n_rot/2) * 8 bytes (32 MiB at 131K, n_rot=64).
        let mut borrow_opts = opts;
        borrow_opts.borrow_rope = true;
        let q4_borrow = session_bytes(&q4_cfg, &borrow_opts, 131_072, q4_cfg.n_expert_used, 0, -1);
        assert_eq!(q4_shared - q4_borrow, 131_072 * 32 * 8);

        // Dedicated non-shared KV is strictly larger than shared-VRAM KV.
        let mut dedicated = opts;
        dedicated.kv_shared_vram = false;
        let q4_ded = session_bytes(&q4_cfg, &dedicated, 131_072, q4_cfg.n_expert_used, 0, -1);
        assert!(q4_ded > q4_shared);
    }

    #[test]
    fn layer_range_carve_matches_full_partition() {
        let cfg = Qwen4ExpModelConfig::default();
        assert_eq!(qsa_layers_below(&cfg, 48), 12);
        assert_eq!(gdn_layers_below(&cfg, 48), 36);
        assert_eq!(qsa_layers_below(&cfg, 4), 1);
        assert_eq!(gdn_layers_below(&cfg, 4), 3);
        let opts = SessionAllocOptions {
            kv_format: KvFormat::Int8,
            kv_shared_vram: true,
            ..Default::default()
        };
        let full = session_bytes(&cfg, &opts, 65_536, 10, 0, 48);
        let half = session_bytes(&cfg, &opts, 65_536, 10, 0, 24);
        assert!(half < full);
    }
}
