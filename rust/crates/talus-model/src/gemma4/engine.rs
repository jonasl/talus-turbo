//! Gemma 4 26B A4B executor: pure-Rust host loop over the shared HIP kernels.
//!
//! Per-layer block semantics (FP32 streams; weights quantized verbatim from
//! the GGUF, norm weights carry the `+1` offset baked):
//!
//! ```text
//! h = rmsnorm(x, attn_norm)
//! q,k[=v] = W{q,k,v}·h → per-head rmsnorm(q̂,q_norm) ⊗ rope … (NEOX tables)
//! o = attn(q, ring) → W_o·o ;  x += γ·rmsnorm(o, post_attention_norm)
//! d = W_down·silu_mul(W_gate·n, W_up·n), n = rmsnorm(x, ffn_norm)
//! r = rmsnorm0(x)·pre_ffw_norm_2 → router logits (W folded) → softmax → top8 → renorm
//! e = Σₑ wₑ·scaleₑ·W_downₑ·silu_mul(W_gateₑ·r, W_upₑ·r)
//! x += γ·rmsnorm(rmsnorm₁(d) + rmsnorm₂(e), post_ffw_norm)
//! x ×= layer_output_scale                     (folded into running γ, below)
//! ```
//!
//! Every consumer reads the stream through a *weightless* RMSNorm (scale
//! invariant), so the per-layer `layer_output_scale` multiply is deferred into
//! a running `γ = Πₗ sₗ`; contributions are added with their layer's γ and the
//! final normalized row carries the total γ once (`axpy` alias trick:
//! `y += (γ−1)·y`). The reconstruction is algebraically identical to eager.
//!
//! KV: the 25 sliding-window layers keep an exact-window ring (window = 1024;
//! default ring capacity is larger for prefill chunking — see `ring_cap` /
//! `TALUS_GEMMA4_SLOT_RING`): attention always scans all *filled* rows and the
//! kernel derives each row's logical age from the ring offset, masking entries
//! older than the window (see `tk_gemma4_attn_*`). The 5 global layers grow a
//! separate K and V pool on demand up to `min(max_ctx, kv_growth_cap)` — HF's
//! `k_eq_v` value is the *weightless-normed, un-roped* raw `k_proj` row, not
//! the norm+rope'd key, so both K and V are stored. Exceeding a global pool's
//! row cap returns a `KV pool full` error instead of wrapping.
//!
//! `TALUS_GEMMA4_HOST_ATTN=1` swaps in [`Gemma4Engine::host_attn`] — a slow
//! FP32 oracle with identical ring/window semantics used for bring-up parity.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;

use talus_core_api::{CoreError, QuantType, Result};
use talus_hip::DevBuf;
use talus_kernels::{quant_type_to_tk, FfiConfig, FfiKernelBackend};
use talus_kernels_sys::*;

use crate::gemma4::mtp::{Gemma4Mtp, MtpScratch, MTP_HIDDEN, MTP_N_HEAD};
use crate::gemma4::weights::{
    DevTensor, Gemma4Layer, Gemma4Meta, Gemma4Model, EMBD_SCALE, K_TOP_K, Q_HEADS,
};

/// Sliding-window ring capacity — exactly the window (set semantics).
pub const SWA_RING: usize = 1024;
/// Prefill chunk cap (≤ ring ⇒ at most one wrap per chunk).
pub const MAX_CHUNK: usize = 1024;
/// Ceiling for [`ring_cap`] (the runtime SWA-ring / chunk-cap knob).
const RING_MAX: usize = 4096;
/// Default runtime ring/chunk cap since P21/P21c: 4× the window.  Guarded
/// A/Bs (silent alternating, 3/3 rounds each): 1024 -> 2048 gave +7.7% pp2k /
/// +4.6% pp32k (long prompts cross half as many chunk boundaries, so expert
/// weights are re-read half as often); 2048 -> 4096 is pp2k-neutral (single
/// chunk either way) and +2.2% pp32k (2479-2491 -> 2536-2540).  The
/// MTP draft-acceptance delta measured across diverse >1-ring prompts is
/// zero-mean (the per-prompt spread is greedy ulp chaos, not a ring effect);
/// the geometry cluster {1536, 2048, 4096} shares one reduction class.
/// Numerical note: prompts longer than the previous default ring run in the
/// no-wrap reduction class (scan order differs from the old wrapping
/// default), so their greedy continuations may differ from pre-P21 builds;
/// short contexts (< 1024 committed rows) map identically and are bitwise
/// unchanged.  Set `TALUS_GEMMA4_RING=1024` to restore the old geometry.
const RING_DEFAULT: usize = 4096;

/// Runtime SWA-ring and prefill-chunk cap: `TALUS_GEMMA4_RING` tokens
/// (default [`RING_DEFAULT`]).  The window itself stays the model's 1024 —
/// only the ring capacity and the largest prefill chunk grow, so a long
/// prompt crosses fewer chunk boundaries (expert weights are re-read per
/// chunk) at the cost of pool/scratch memory.  Contexts shorter than the
/// window are unaffected: rows below `SWA_RING` map identically (`p % rows`
/// agrees for `p < 1024`), so short-prompt bits do not move.
pub fn ring_cap() -> usize {
    std::env::var("TALUS_GEMMA4_RING")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|v| (SWA_RING..=RING_MAX).contains(v))
        .unwrap_or(RING_DEFAULT)
}
/// Default global-layer KV pool rows.
pub const DEFAULT_MAX_CTX: usize = 8192;
/// P25b: the largest packed decode window (rows ≤ `K_MMVQ_MAX` keep every
/// group on the FP32 decode-attention path).
pub const WINDOW_MAX_ROWS: usize = K_MMVQ_MAX;
/// Verify windows of `n_tok <= K_MMVQ_MAX` run through `tk_mmvq` (ncols>1);
/// larger token counts go to `tk_prefill_mmq`.
const K_MMVQ_MAX: usize = 8;
/// `tk_mmvq` serves at most 64 columns per call (the kernel rejects more
/// with "invalid dimensions"); larger token counts go to `tk_prefill_mmq`,
/// which rounds rows up internally and accepts any count.
pub const K_MMQ_MIN_TOK: usize = 65;
/// Grouped MoE prefill (P2) kicks in from this chunk size up; below it the
/// per-token `tk_mmvq_ids` chain is cheaper (and decode, t=1, always stays
/// there so its bits never move).
/// P25b: the batched decode/MTP windows measured fastest with grouping from 8
/// rows up (x2 agg 30→76, x8 67→125 in quiet-window A/Bs); `TALUS_GEMMA4_
/// GROUP_MIN_TOK` overrides.
/// P26b: the floor drops to 1 — with device routing below the grouped gate
/// (P26a) the grouped f16 path is shape-agnostic, and the quiet A/B shows it
/// beats the per-token chain at every t: solo decode +14-26% (x1 46.6 →
/// 53.1/58.7 tok/s), x2/x8 neutral (their rounds already grouped at t=8).
/// The +4.7 ms/row verify-forward tax (P11) was the per-token chain's
/// multi-row expert loads; grouped MMQ/WMMA reads each expert slab once per
/// round regardless of row count.  Numerics: the documented P6/P25b class
/// (grouped tile order, binary16 activations vs the q8_1 `tk_mmvq_ids`
/// chain) — not bitwise; battery + parity verified 2026-12-16.
fn group_min_tok() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("TALUS_GEMMA4_GROUP_MIN_TOK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    })
}
/// P7 dense WMMA prefill (vendored gufo Q8_0 F16 GEMM) kicks in from this
/// chunk size up — the kernel's wide-tile cutoff, and gufo's fused-GeGLU
/// minimum batch.  Below it the column-chunked `tk_mmvq` path stays (and
/// decode never moves).
const PF_DENSE_MIN_TOK: usize = 96;

#[inline]
fn invalid(reason: impl Into<std::string::String>) -> CoreError {
    CoreError::InvalidArgument {
        reason: reason.into(),
    }
}

/// Returns `true` when rewinding an SWA ring (`rows` capacity, `swa_window` attention span) from
/// logical count `stored` back to `target` keeps every row `[target - swa_window, target)` resident.
fn is_swa_truncate_safe(stored: usize, rows: usize, swa_window: usize, target: usize) -> bool {
    if stored <= rows {
        return true;
    }
    let oldest_resident = stored - rows;
    let oldest_needed = target.saturating_sub(swa_window);
    oldest_needed >= oldest_resident
}

/// Checks whether a global-layer KV pool can hold `add` additional rows
/// without exceeding `grow_max`.  Returns a `KV pool full`-prefixed error so
/// `talus-server` maps it directly to `EngineError::PoolFull` (HTTP 503).
fn check_global_pool_fit(sess: usize, stored: usize, add: usize, grow_max: usize) -> Result<()> {
    if stored.saturating_add(add) > grow_max {
        return Err(invalid(format!(
            "KV pool full: session {sess} needs {} rows (has {stored}/{grow_max}); increase --kv-pool-tokens / --max-context",
            stored.saturating_add(add)
        )));
    }
    Ok(())
}

#[inline]
fn ck(tk: &LibTalusKernels, ctx: *mut tk_ctx, st: tk_status) -> Result<()> {
    if st != TK_OK {
        let msg = unsafe {
            let p = (tk.tk_last_error)(ctx);
            if p.is_null() {
                std::string::String::new()
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        return Err(CoreError::KernelError {
            code: st,
            message: msg,
        });
    }
    Ok(())
}

#[inline]
fn by_f32(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

#[inline]
fn by_f32_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

#[inline]
fn by_i32(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

#[inline]
fn by_i32_mut(v: &mut [i32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

fn hip_h2d(dst: *mut c_void, src: &[u8]) -> Result<()> {
    let e = unsafe {
        hip_sys::hipMemcpy(
            dst,
            src.as_ptr() as *const c_void,
            src.len(),
            hip_sys::hipMemcpyHostToDevice,
        )
    };
    if e != hip_sys::hipSuccess {
        return Err(CoreError::HipError {
            code: e.0,
            message: "hipMemcpy H2D".into(),
        });
    }
    Ok(())
}
fn hip_d2d(dst: *mut c_void, src: *const c_void, nbytes: usize) -> Result<()> {
    if nbytes == 0 {
        return Ok(());
    }
    let e = unsafe { hip_sys::hipMemcpy(dst, src, nbytes, hip_sys::hipMemcpyDeviceToDevice) };
    if e != hip_sys::hipSuccess {
        return Err(CoreError::HipError {
            code: e.0,
            message: "hipMemcpy D2D".into(),
        });
    }
    Ok(())
}
/// P19: device-to-device copy enqueued on the engine stream instead of the
/// blocking `hipMemcpy`.  Same bytes and stream order (all producers and
/// consumers of KV rows run on this stream), but a prefill chunk's four
/// store_kv copies no longer stall the host pipeline — the synchronous form
/// measured 14.5% of instrumented pp32k time in the phase probe.
fn hip_d2d_on(
    stream: *mut c_void,
    dst: *mut c_void,
    src: *const c_void,
    nbytes: usize,
) -> Result<()> {
    if nbytes == 0 {
        return Ok(());
    }
    let e = unsafe {
        hip_sys::hipMemcpyAsync(
            dst,
            src,
            nbytes,
            hip_sys::hipMemcpyDeviceToDevice,
            stream as hip_sys::hipStream_t,
        )
    };
    if e != hip_sys::hipSuccess {
        return Err(CoreError::HipError {
            code: e.0,
            message: "hipMemcpyAsync D2D".into(),
        });
    }
    Ok(())
}
fn hip_d2h(dst: &mut [u8], src: *const c_void) -> Result<()> {
    let e = unsafe {
        hip_sys::hipMemcpy(
            dst.as_mut_ptr() as *mut c_void,
            src,
            dst.len(),
            hip_sys::hipMemcpyDeviceToHost,
        )
    };
    if e != hip_sys::hipSuccess {
        return Err(CoreError::HipError {
            code: e.0,
            message: "hipMemcpy D2H".into(),
        });
    }
    Ok(())
}

#[inline]
fn f32s<'a>(dev: *const c_void, len: usize) -> &'a [f32] {
    unsafe { std::slice::from_raw_parts(dev as *const f32, len) }
}

/// FNV-1a 64 over the raw bytes a device slice maps to — a bitwise-sensitive
/// debug fingerprint (the maxabs/head16 dumps miss non-maximal moves).
#[inline]
fn dbg_hash(dev: *const c_void, nbytes: usize) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let bytes = unsafe { std::slice::from_raw_parts(dev as *const u8, nbytes) };
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Bytes for `ncols` column-major Q8_1 blocks of `n_in` elements — exactly
/// the kernel's `native_q8_1_bytes` (36-byte block, NO 16-byte rounding: a
/// padded per-column stride desyncs from the quantize/mmvq kernels at widths
/// where `n/32·36` is not already 16-aligned — K=2112 and K=704 both hit it).
#[inline]
pub(crate) fn q8_1_bytes(n_in: usize, ncols: usize) -> usize {
    n_in.div_ceil(32) * 36 * ncols.max(1)
}

/// Per-layer KV pools (FP32 rows `[rows, n_kv * head_dim]`).
struct KvPools {
    k: DevBuf,
    /// Real V buffer on all layers (on global layers, HF's `k_eq_v` value is
    /// the weightless-normed, un-roped raw `k_proj` row, not the rope'd key).
    v: Option<DevBuf>,
    /// Binary16 mirrors of `k`/`v` keeping the same physical layout — the WMMA
    /// prefill attention (P8) reads these; decode stays on the FP32 pools.
    /// Synced lazily for rows `[mirror_upto, stored)` before each prefill
    /// attention call (`TALUS_GEMMA4_PF_ATTN=0` leaves them stale-but-unused).
    k16: DevBuf,
    v16: DevBuf,
    /// Logical rows already mirrored (≥ `stored` after an MTP rewind: the
    /// mirror holds pre-speculation values for every committed row).
    mirror_upto: usize,
    rows: usize,
    /// Largest `rows` this pool may grow to.  Global layers start at
    /// `opts.kv_pool_rows` and double on demand up to their context window;
    /// SWA rings are fixed (`grow_max == rows`) because their wrap arithmetic
    /// keys off the capacity.
    grow_max: usize,
    /// Next physical row (write cursor, mod `rows`).
    next: usize,
    /// Logical tokens ever stored (uncapped; ring-valid count = `min(rows, .)`).
    stored: usize,
}

/// Opaque host-RAM parked KV snapshot for one Gemma 4 session (all layers' K/V pools + ring cursors).
#[derive(Clone, Debug)]
struct Gemma4ParkedLayer {
    rows: usize,
    next: usize,
    stored: usize,
    k_bytes: Vec<u8>,
    v_bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
struct Gemma4ParkedPayload {
    n_seen: usize,
    layers: Vec<Gemma4ParkedLayer>,
}

impl Gemma4ParkedPayload {
    fn payload_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.k_bytes.len().saturating_add(l.v_bytes.len()))
            .sum()
    }
}

fn encode_gemma4_parked_payload(p: &Gemma4ParkedPayload) -> std::result::Result<Vec<u8>, String> {
    let mut raw = Vec::with_capacity(p.payload_bytes() + 16 + p.layers.len() * 40);
    let push_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
    push_u64(&mut raw, p.n_seen as u64);
    push_u64(&mut raw, p.layers.len() as u64);
    for l in &p.layers {
        push_u64(&mut raw, l.rows as u64);
        push_u64(&mut raw, l.next as u64);
        push_u64(&mut raw, l.stored as u64);
        push_u64(&mut raw, l.k_bytes.len() as u64);
        raw.extend_from_slice(&l.k_bytes);
        push_u64(&mut raw, l.v_bytes.len() as u64);
        raw.extend_from_slice(&l.v_bytes);
    }
    Ok(raw)
}

fn decode_gemma4_parked_payload(raw: &[u8]) -> std::result::Result<Gemma4ParkedPayload, String> {
    let mut cur = 0usize;
    let take = |cur: &mut usize, n: usize| -> std::result::Result<&[u8], String> {
        if *cur + n > raw.len() {
            return Err("truncated gemma4 parked payload".into());
        }
        let s = &raw[*cur..*cur + n];
        *cur += n;
        Ok(s)
    };
    let take_u64 = |cur: &mut usize| -> std::result::Result<u64, String> {
        let b = take(cur, 8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    };
    let n_seen = take_u64(&mut cur)? as usize;
    let n_layers = take_u64(&mut cur)? as usize;
    let mut layers = Vec::with_capacity(n_layers.min(256));
    for _ in 0..n_layers {
        let rows = take_u64(&mut cur)? as usize;
        let next = take_u64(&mut cur)? as usize;
        let stored = take_u64(&mut cur)? as usize;
        let k_len = take_u64(&mut cur)? as usize;
        let k_bytes = take(&mut cur, k_len)?.to_vec();
        let v_len = take_u64(&mut cur)? as usize;
        let v_bytes = take(&mut cur, v_len)?.to_vec();
        layers.push(Gemma4ParkedLayer {
            rows,
            next,
            stored,
            k_bytes,
            v_bytes,
        });
    }
    if cur != raw.len() {
        return Err("trailing bytes in gemma4 parked payload".into());
    }
    Ok(Gemma4ParkedPayload { n_seen, layers })
}

/// P25: one conversation's KV state.  The engine keeps N of these (slot 0 =
/// the single-session serve path, bit-identical to the pre-P25 fields); the
/// batched serve scheduler activates a slot per step and packs multi-slot
/// decode windows over their pools with pointer-offset attention calls.
struct SessionKV {
    pools: Vec<KvPools>,
    /// Logical tokens committed in this session.
    n_seen: usize,
    /// P38 (`--kv-grow`): the pool buffers are stubs until [`Gemma4Engine::ensure_session`]
    /// allocates them on first admission/activation; `--kv-idle-evict` hands
    /// them back via `free_session`.  Geometry fields stay valid while lazy.
    lazy: bool,
    /// Allocation geometry for the stubs: (max_ctx, ring, init rows).
    params: (usize, usize, usize),
    /// Last time this session was activated/grown (for unified LRU eviction).
    last_active: std::time::Instant,
    /// When true, idle/pressure/shrink eviction never frees this session.
    pinned: bool,
}

/// Engine construction options (chunk size, context window).
/// Per-category device bytes (see `Gemma4Engine::mem_figures`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Gemma4MemFigures {
    pub weights: usize,
    pub mtp: usize,
    pub packed: usize,
    pub scratch: usize,
    pub kv: usize,
}

#[derive(Debug, Clone)]
pub struct Gemma4Options {
    /// Target-model GGUF (`general.architecture == "gemma4"`).
    pub model_path: PathBuf,
    /// Optional MTP drafter GGUF (`gemma4-assistant`).
    pub mtp_path: Option<PathBuf>,
    /// Draft tokens per speculative round (P1); 0 disables the spec loop even
    /// when a drafter is loaded.  Clamped by remaining context at run time.
    pub mtp_drafts: usize,
    /// Optional vision mmproj GGUF.
    pub mmproj_path: Option<PathBuf>,
    /// Global-layer KV context window (the growth ceiling of the pools).
    pub max_ctx: usize,
    /// Initial global-layer KV pool rows (engine default; the pools start here
    /// and double on demand up to their growth ceiling, so an idle engine does
    /// not reserve the full window's KV bytes upfront).
    pub kv_pool_rows: usize,
    /// Per-session global-layer growth ceiling (rows), derived from the CLI's
    /// `--kv-pool-tokens` budget split; 0 = grow to the session's context
    /// window (the pre-P38 behaviour).
    pub kv_growth_cap: usize,
    /// P38 (`--kv-grow`, on by default): batched serve keeps slot 0's pools
    /// eager (the primary lane is ready at boot) and stubs every other session;
    /// admission allocates on first use and `kv_idle_evict_s` frees idle
    /// sessions again.  `--no-kv-grow` restores the fully-eager boot.
    pub kv_grow: bool,
    /// P38 (`--kv-idle-evict <seconds>`): free a session's KV when it has been
    /// idle this long (stash cleared with it; re-admission reprefills).  0 = off.
    pub kv_idle_evict_s: u64,
    /// Optional quantized KV format (`--kv fp16|int8|q4_0|k8v4|rht_k4v4|rht_k4v2|rht_k2v2`).
    /// `None` preserves the legacy FP32 + FP16 mirror path; `Some(fmt)` stores global layers
    /// in inline-scale `fmt` and SWA rings in `fp16` with zero `k16`/`v16` mirrors.
    pub kv_format: Option<talus_core_api::KvFormat>,
    /// Optional unified KV config (`talus_mem::kv::KvConfig`); governs shared budget & growth rule.
    pub kv_config: Option<talus_mem::KvConfig>,
    /// Optional unified RAM+disk+async conversation cache config.
    pub conv_cache_config: Option<talus_state::ConvCacheCliConfig>,
    /// Optional unified MoE expert cache config (`--expert-cache auto|off|SLOTS`).
    pub expert_cache_config: Option<talus_mem::ExpertCacheConfig>,
    pub vision_rows_mib: Option<usize>,
    /// Prefill chunk size (≤ [`MAX_CHUNK`]).
    pub chunk: usize,
    /// HIP device ordinal.
    pub device: i32,
}

impl Default for Gemma4Options {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            mtp_path: None,
            mtp_drafts: 0,
            mmproj_path: None,
            max_ctx: DEFAULT_MAX_CTX,
            kv_pool_rows: 2048,
            kv_growth_cap: 0,
            kv_grow: true,
            kv_idle_evict_s: 0,
            kv_format: None,
            kv_config: None,
            conv_cache_config: None,
            expert_cache_config: None,
            vision_rows_mib: None,
            chunk: 1024,
            device: 0,
        }
    }
}

/// Step scratch (sized for one chunk of ≤ `MAX_CHUNK` tokens).
/// P25b: row-scaled drafter scratch for the packed draft window — the
/// [`MtpScratch`](super::mtp::MtpScratch) buffers multiplied by the window's
/// row count (one row per conversation), allocated on first use.
struct WDraft {
    cat: DevBuf,
    emb: DevBuf,
    cur: DevBuf,
    normed: DevBuf,
    xq: DevBuf,
    q: DevBuf,
    o: DevBuf,
    aux: DevBuf,
    aux2: DevBuf,
    g: DevBuf,
    u: DevBuf,
    h_in: DevBuf,
    tok: DevBuf,
    picks: DevBuf,
    maskpos: DevBuf,
    logits: DevBuf,
}

impl WDraft {
    fn alloc(rows: usize, meta: &Gemma4Meta, ffn_w: usize) -> Result<Self> {
        use super::mtp::{MTP_HIDDEN, MTP_N_HEAD};
        let (h, v) = (meta.n_embd, meta.n_vocab);
        let widest = (2 * h).max(MTP_N_HEAD * 512).max(ffn_w);
        Ok(Self {
            cat: DevBuf::alloc(rows * 2 * h * 4)?,
            emb: DevBuf::alloc(rows * h * 4)?,
            cur: DevBuf::alloc(rows * MTP_HIDDEN * 4)?,
            normed: DevBuf::alloc(rows * MTP_HIDDEN * 4)?,
            xq: DevBuf::alloc(q8_1_bytes(widest, rows))?,
            q: DevBuf::alloc(rows * MTP_N_HEAD * 512 * 4)?,
            o: DevBuf::alloc(rows * MTP_N_HEAD * 512 * 4)?,
            aux: DevBuf::alloc(rows * MTP_HIDDEN * 4)?,
            aux2: DevBuf::alloc(rows * MTP_HIDDEN * 4)?,
            g: DevBuf::alloc(rows * ffn_w * 4)?,
            u: DevBuf::alloc(rows * ffn_w * 4)?,
            h_in: DevBuf::alloc(rows * h * 4)?,
            tok: DevBuf::alloc(rows * 4)?,
            picks: DevBuf::alloc(rows * 4)?,
            maskpos: DevBuf::alloc(rows * 4)?,
            logits: DevBuf::alloc(rows * v * 4)?,
        })
    }
}

/// P25b: chain geometry recorded by [`Gemma4Engine::mtp_verify_window`].
struct WVerifyState {
    /// Per chain: session, flat row offset, chain length, session's `n_seen`
    /// at verify time (the chain's base position).
    chains: Vec<(usize, usize, usize, usize)>,
    /// Per chain: that session's pool write cursor as of the verify (before
    /// the forward advanced it) — the save/restore region anchor.
    next0: Vec<usize>,
}

struct Scratch {
    stream: DevBuf,
    normed: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    /// P30: strided [t][attn_qkv.n_out] output of the fused single QKV GEMM;
    /// q/k/v are segment views into it on the fused post-pass path.
    qkv: DevBuf,
    o: DevBuf,
    aux: DevBuf,
    aux2: DevBuf,
    xq: DevBuf,
    router: DevBuf,
    router_host: Vec<f32>,
    ein: DevBuf,
    /// Routed gate/up activations per expert slot: `[t][K_TOP_K][n_ffn_expert]`.
    gu: DevBuf,
    gu_up: DevBuf,
    gu_q: DevBuf,
    /// Grouped MoE prefill (P2): MMQ-layout q8_1 activation buffers for the
    /// gate/up and down products (`tk_q36_mmq_q8_bytes`-sized, expert-sorted
    /// rows), the full-width grouped gate/up output `[t*K_TOP_K][2f]`, the
    /// per-layer routing packet `[bounds ne+1 | tok_of n | slot_of n]` (i32)
    /// and the per-t static arrays `[ident n | idx_lo n | idx_hi n]` (i32).
    mq_in: DevBuf,
    mq_dn: DevBuf,
    gu_full: DevBuf,
    route_dev: DevBuf,
    static_dev: DevBuf,
    /// The `t` the static arrays were built for (0: none yet).
    static_for: usize,
    /// P6 (vendored gufo binary16 WMMA prefill): per-expert assignment counts
    /// (u32), the routing packet `[pad_bounds ne+1 | cursors ne | rows_token
    /// cap | rows_slot cap]` (i32, `cap = t*K_TOP_K + 15*ne` — the 16-padded
    /// bucket bound), two `(t*K_TOP_K + 15*ne)/112 + ne`-entry tile maps,
    /// binary16 activations, and the fused-GeGLU gate/up halves
    /// `[t*K_TOP_K][f]` in natural slot order.  `xh` carries P7's dense
    /// projections too, so it spans the widest activation the engine narrows:
    /// `[t][Q_HEADS*512]` (the global layers' o-proj input width).
    pf_counts: DevBuf,
    pf_route: DevBuf,
    pf_tiles: DevBuf,
    xh: DevBuf,
    /// P33: private f16 activation buffer for the expert branch when the
    /// shared FFN overlaps it on the side stream (geglu reads `xh` there).
    xh2: DevBuf,
    gu_half: DevBuf,
    eo: DevBuf,
    eo_host: Vec<f32>,
    /// Grouped MoE (P2): sorted-row position of each natural slot — when the
    /// grouped path ran, `eo` rows are in expert-sorted order and the host
    /// fold indexes slot `s` via `slot_pos_host[s]`; identity otherwise.
    slot_pos_host: Vec<i32>,
    /// `[MAX_CHUNK, K_TOP_K]` routing ids (device) + host mirror.
    ids: DevBuf,
    ids_host: Vec<i32>,
    /// Per-token (q, k) fused norm+rope uses logical pos (global) / physical
    /// (SWA): single i32 array, device + host.
    pos: DevBuf,
    pos_host: Vec<i32>,
    /// Device-side copy of the input token ids for `tk_embed_q8_0`'s gather
    /// (which dereferences `tok_dev` on the GPU).
    tok: DevBuf,
    weights_host: Vec<f32>,
    /// P4 device combine: `[t*K_TOP_K]` router weights pre-multiplied by each
    /// slot's expert down scale (device + host mirror), and a persistent
    /// zeroed `[t][n_embd]` block — the vectorized combine kernel wants a
    /// nonnull shared operand, and adding exact zeros is bit-neutral.
    moe_w: DevBuf,
    moe_w_host: Vec<f32>,
    moe_zero: DevBuf,
    attn_scratch: DevBuf,
    logits: DevBuf,
    logits_host: Vec<f32>,
    /// P25b: batched decode-window head output `[K_MMVQ_MAX][n_vocab]` (one
    /// row per window group) and its host mirror.
    win: DevBuf,
    win_host: Vec<f32>,
}

/// Gemma 4 26B A4B engine (single-sequence, v1).
use talus_mem::kv::{KvConfig, KvPoolLedger, KvStorageBackend};

/// [`KvStorageBackend`] adapter over `Gemma4Engine`'s `SessionKV` slice.
struct Gemma4KvBackend<'a> {
    sessions: &'a mut [SessionKV],
    meta: &'a Gemma4Meta,
    kv_format: Option<talus_core_api::KvFormat>,
}

impl Gemma4KvBackend<'_> {
    fn layer_row_spec(
        meta: &Gemma4Meta,
        kv_format: Option<talus_core_api::KvFormat>,
        il: usize,
    ) -> (usize, usize, bool) {
        let n_kv = meta.n_head_kv(il);
        let hd = meta.head_dim(il);
        match kv_format {
            Some(fmt) => {
                let lf = if meta.is_full[il] {
                    fmt
                } else {
                    talus_core_api::KvFormat::F16
                };
                (
                    n_kv * lf.inline_row_bytes(hd, false),
                    n_kv * lf.inline_row_bytes(hd, true),
                    false,
                )
            }
            None => {
                let rb = n_kv * hd * 4;
                (rb, rb, true)
            }
        }
    }

    fn session_bytes(sess: &SessionKV) -> u64 {
        sess.pools
            .iter()
            .map(|p| {
                (p.k.bytes()
                    + p.v.as_ref().map_or(0, DevBuf::bytes)
                    + p.k16.bytes()
                    + p.v16.bytes()) as u64
            })
            .sum()
    }
}

impl KvStorageBackend for Gemma4KvBackend<'_> {
    fn align_rows(&self) -> usize {
        256
    }

    fn slot_count(&self) -> usize {
        self.sessions.len()
    }

    fn slot_cap_rows(&self, slot: usize) -> usize {
        let sess = &self.sessions[slot];
        if sess.lazy {
            return 0;
        }
        self.meta
            .is_full
            .iter()
            .zip(sess.pools.iter())
            .find(|(&full, _)| full)
            .map(|(_, p)| p.rows)
            .unwrap_or(0)
    }

    fn resize_slot(&mut self, slot: usize, new_cap: usize, copy_rows: usize) -> Result<()> {
        let sess = &mut self.sessions[slot];
        if sess.lazy {
            for (il, p) in sess.pools.iter_mut().enumerate() {
                let (k_rb, v_rb, need_mirror) = Self::layer_row_spec(self.meta, self.kv_format, il);
                let rows = if self.meta.is_full[il] {
                    new_cap.min(p.grow_max).max(1)
                } else {
                    p.rows
                };
                p.k = DevBuf::alloc(rows * k_rb)?;
                p.v = Some(DevBuf::alloc(rows * v_rb)?);
                if need_mirror {
                    p.k16 = DevBuf::alloc(rows * k_rb / 2)?;
                    p.v16 = DevBuf::alloc(rows * v_rb / 2)?;
                } else {
                    p.k16 = DevBuf::empty();
                    p.v16 = DevBuf::empty();
                }
                p.rows = rows;
                p.next = 0;
                p.stored = 0;
                p.mirror_upto = 0;
            }
            sess.n_seen = 0;
            sess.lazy = false;
            return Ok(());
        }

        let alloc_and_copy =
            |buf: &DevBuf, old_rows: usize, new_rows: usize, copy: usize| -> Result<DevBuf> {
                if old_rows == 0 || buf.bytes() == 0 {
                    return DevBuf::alloc(0);
                }
                let row_bytes = buf.bytes() / old_rows;
                if row_bytes == 0 {
                    return DevBuf::alloc(0);
                }
                let fresh = DevBuf::alloc(new_rows * row_bytes)?;
                if copy > 0 {
                    hip_d2d(fresh.as_mut_ptr(), buf.as_mut_ptr(), copy * row_bytes)?;
                }
                Ok(fresh)
            };

        struct Staged {
            il: usize,
            new_rows: usize,
            k: DevBuf,
            v: Option<DevBuf>,
            k16: DevBuf,
            v16: DevBuf,
        }
        let mut staged = Vec::new();
        for (il, p) in sess.pools.iter().enumerate() {
            if !self.meta.is_full[il] || new_cap <= p.rows {
                continue;
            }
            let target = new_cap.min(p.grow_max);
            if target <= p.rows {
                continue;
            }
            let copy = copy_rows.min(p.stored).min(p.rows);
            let k = alloc_and_copy(&p.k, p.rows, target, copy)?;
            let v = match p.v.as_ref() {
                Some(vb) => Some(alloc_and_copy(vb, p.rows, target, copy)?),
                None => None,
            };
            let k16 = alloc_and_copy(&p.k16, p.rows, target, copy)?;
            let v16 = alloc_and_copy(&p.v16, p.rows, target, copy)?;
            staged.push(Staged {
                il,
                new_rows: target,
                k,
                v,
                k16,
                v16,
            });
        }
        for g in staged {
            let p = &mut sess.pools[g.il];
            p.k = g.k;
            p.v = g.v;
            p.k16 = g.k16;
            p.v16 = g.v16;
            p.rows = g.new_rows;
        }
        Ok(())
    }

    fn shrink_slot(&mut self, slot: usize, keep_rows: usize) -> Result<u64> {
        let sess = &mut self.sessions[slot];
        if sess.lazy || sess.pinned || keep_rows > 0 {
            return Ok(0);
        }
        let freed = Self::session_bytes(sess);
        for p in sess.pools.iter_mut() {
            p.k = DevBuf::empty();
            p.v = Some(DevBuf::empty());
            p.k16 = DevBuf::empty();
            p.v16 = DevBuf::empty();
            p.next = 0;
            p.stored = 0;
            p.mirror_upto = 0;
        }
        sess.n_seen = 0;
        sess.lazy = true;
        Ok(freed)
    }

    fn resident_bytes(&self) -> u64 {
        self.sessions.iter().map(Self::session_bytes).sum()
    }
}

pub struct Gemma4Engine {
    /// P25b window timing accumulators (diagnostic only).
    attn_layer_t: f64,
    mlp_layer_t: f64,
    /// P25b packed-window MTP state (all lazy): per-session seed hidden rows,
    /// row-scaled drafter scratch, verify capture buffers, and the window
    /// save area for the speculative-tail rollback.
    win_h: Option<DevBuf>,
    wdraft: Option<WDraft>,
    wv_rows: Option<DevBuf>,
    wlogits: Option<DevBuf>,
    wpicks: Option<DevBuf>,
    wsave_k: Option<DevBuf>,
    wsave_v: Option<DevBuf>,
    /// Chain geometry of the last [`Gemma4Engine::mtp_verify_window`] call,
    /// consumed by [`Gemma4Engine::mtp_commit_window`].
    wlast: Option<WVerifyState>,
    opts: Gemma4Options,
    /// The backend is retained purely for its RAII lifetime; `tk`, `ctx`
    /// and `stream` are borrowed from it.
    _kb: Arc<FfiKernelBackend>,
    tk: Arc<LibTalusKernels>,
    ctx: *mut tk_ctx,
    stream: tk_stream,
    /// P33: side stream + fork/join events for the shared-FFN/expert overlap.
    ffn_side: *mut c_void,
    ev_fork: *mut c_void,
    ev_join: *mut c_void,
    /// Device weight catalog.
    pub model: Gemma4Model,
    /// P25: per-conversation KV state; `cur` is the active slot (0 = the
    /// single-session serve path).  All pool/position access goes through it.
    sessions: Vec<SessionKV>,
    pub kv_ledger: KvPoolLedger,
    pub expert_cache: std::sync::Mutex<Option<talus_mem::SparseVmmExpertCache>>,
    pub expert_source: std::sync::Mutex<Option<super::weights::Gemma4ExpertSource>>,
    pub expert_cache_cfg: talus_mem::ExpertCacheConfig,
    /// True while running a speculative GPU-guarded decode step (emits `tk_expert_residency_guard`
    /// instead of per-layer `ids` D2H + `hipStreamSynchronize`).
    guard_active: bool,
    cur: usize,
    sc: Scratch,
    /// ω (inverse-frequency) vectors per layer type (index = is_full):
    /// `[head_dim/2]` f32, first `rope_angles` entries nonzero (p-RoPE), the
    /// identity tail zero.  RoPE itself runs with runtime sincos on device.
    rope_dev: [Option<DevBuf>; 2],
    host_attn: bool,
    /// P8: vendored gufo WMMA prefill attention over binary16 KV mirrors
    /// (`TALUS_GEMMA4_PF_ATTN=0` keeps the FP32 `tk_gemma4_attn_prefill`).
    pf_wmma_attn: bool,
    /// P19: derived keys for global (full-context) layers — prefill attention
    /// reads only the rotated NEOX dims from a shrunk f16 K cache (the
    /// unrotated key dims equal the value row; k_norm rides the query).  The
    /// f32 pools decode reads stay full-width.  Opt-in (`TALUS_GEMMA4_DERIVED_K`):
    /// the f16 rounding point moves on the unrotated score terms, so it is
    /// quality-gated like P17, not bitwise.
    derived_k: bool,
    /// Rotated NEOX pairs of the global layers (leading nonzero ω entries);
    /// 0 disables the P19 path even when gated on.
    global_pairs: usize,
    /// Grouped MoE prefill available (probe at load; `TALUS_GEMMA4_MOE_GROUPED=0` disables).
    moe_grouped: bool,
    /// P4 device-side expert combine (`TALUS_GEMMA4_MOE_COMBINE=0` disables):
    /// the routed fold Σ wₑ·scaleₑ·eoₑ runs on-device via `tk_moe_combine_multi`,
    /// so `eo` never makes the D2H→host-fold→H2D round trip per MoE layer.
    moe_combine: bool,
    /// P17 device-side MoE routing (default ON, `TALUS_GEMMA4_ROUTE_DEV=0`
    /// restores the host path): one
    /// `tk_gemma4_route_topk` launch replaces the per-layer router D2H → host
    /// top-k → H2D bubble.  Selection/weights match the host path modulo f32 vs
    /// f64 rounding and exact-tie order (gufo semantics), so the greedy stream
    /// is quality-gated, not bitwise; only the f16 grouped combine path is
    /// wired (ids/counts must stay device-resident).
    route_dev: bool,
    /// P18: router logits through the tuned BLAS SGEMM instead of the scalar
    /// tiled kernel (`TALUS_GEMMA4_ROUTER_BLAS=0` disables).  Only takes
    /// effect on the P17 device-routing path, so default bits never move.
    router_blas: bool,
    /// Environment flags sampled ONCE at construction — the forward loop must
    /// not getenv per layer/chunk (`TALUS_GEMMA4_DEBUG`, `PF_PHASE`,
    /// `PF_DENSE`, `PF_F16`, and the route-dev dump-suppression set).
    env_dbg: bool,
    env_ph_probe: bool,
    env_shape_dump: bool,
    /// P33: shared-FFN branch on a side stream overlapping the expert chain
    /// (same kernels, disjoint buffers — bitwise by construction).
    /// `TALUS_GEMMA4_FFN_OVERLAP=0` disables.
    env_ffn_overlap: bool,
    /// P34: binary16-weight dense twins for the attention projections
    /// (`TALUS_GEMMA4_F16W=1`; accumulation order differs from the Q8_0
    /// dequant path — quality-gated).
    env_f16w: bool,
    env_pf_dense: bool,
    env_pf_f16: bool,
    /// P24: fused [gate | up] GEMM + GeGLU epilogue for the shared FFN's first
    /// half (default ON; kill switch `TALUS_GEMMA4_GEGLU=0` restores the split
    /// gate/up GEMMs + gelu_mul + narrowing chain).
    env_gelu_fuse: bool,
    env_route_quiet: bool,
    /// P21b: fused MoeFinish fold epilogue for prefill chunks (kill switch
    /// `TALUS_GEMMA4_MOE_FINISH=0` restores the five-launch chain).
    env_moe_finish: bool,
    /// P29: fused QKV post-pass on the WMMA prefill path — norm+roPE + pool/
    /// mirror stores in one launch (kill switch `TALUS_GEMMA4_FUSED_KVPOST=0`
    /// restores the split rope/store/mirror chain).
    env_fused_kvpost: bool,
    /// Grouped MoE (P2): per-layer down slabs with K zero-padded to a multiple
    /// of 256 (`dn_kpad`; empty when `n_ffn_expert` is already aligned).  MMQ
    /// iterates K in 256-wide tiles and gemma4's expert width (704) is not a
    /// multiple; the padded weight blocks carry zero scales and the extra
    /// activation columns quantize to zero, so the product is unchanged.
    dn_pad: Vec<DevBuf>,
    dn_kpad: usize,
    /// MMQ grouped pair usable in this process (build + tile fit on both
    /// routed products).  The dispatcher falls back to the per-token path
    /// when a layer's formats suit neither body (e.g. `TALUS_GEMMA4_PF_F16=0`
    /// on a Q4_0 pair).
    mmq_ok: bool,
    /// MTP drafter weights (P1); `None` unless a `gemma4-assistant` GGUF loaded.
    mtp: Option<Gemma4Mtp>,
    /// Set when a KV pool grew since the last MEM/POOL report.
    mem_dirty: bool,
    /// Shared host-RAM LRU conversation parking cache (`talus-state`).
    conv_cache: talus_state::TieredConvCache<Gemma4ParkedPayload>,
    /// Drafter scratch + verify-window capture buffers.
    msc: Option<MtpScratch>,
    /// Set around the verify forward: capture per-row post-norm hidden rows,
    /// per-row logits and device argmax picks instead of the single host row.
    capture_all: bool,
    /// `n_seen` at verify entry (the seed token's logical position).
    mtp_verify_base: usize,
    /// Rows the last verify wrote (`D+1`).
    mtp_verify_rows: usize,
    /// Host staging row for sampled draft rounds ([`Gemma4Engine::mtp_start_round_sampled`]):
    /// one `[n_vocab]` f32 buffer reused across steps.
    mtp_row: Vec<f32>,
    /// P27: the gemma4v mmproj tower (`TALUS_VISION_MM` / `--mmproj`); None keeps
    /// the engine text-only and GENI refuses as before.
    vision: Option<super::vision::Gemma4Vision>,
    /// The picture spans of the request being prefilled right now (set by the
    /// serve loop after [`super::vision::spans`], consumed by `forward`'s
    /// embedding injection): each span's rows D2D-copy over the placeholder
    /// slots once `tk_embed_q8_0` has gathered the text rows.
    vision_pending: Option<Vec<super::vision::PicSpan>>,
    /// Scan state of [`Gemma4Engine::inject_vision_rows`]: which span and how
    /// many of its rows are already placed (reset by [`Gemma4Engine::set_vision`]).
    vision_pic: usize,
    vision_row: usize,
    /// Reusable HIP events & lazy stream prefix save buffer for intra-chunk layer yields.
    yield_events: Option<Gemma4YieldEvents>,
    yield_stream_save: Option<DevBuf>,
}

struct Gemma4YieldEvents {
    start: hip_sys::hipEvent_t,
    end: hip_sys::hipEvent_t,
    dec: hip_sys::hipEvent_t,
}

impl Drop for Gemma4YieldEvents {
    fn drop(&mut self) {
        for ev in [self.start, self.end, self.dec] {
            if !ev.is_null() {
                unsafe {
                    let _ = hip_sys::hipEventDestroy(ev);
                }
            }
        }
    }
}

/// Result of [`Gemma4Engine::prefill_chunk_ex_yield`].
#[derive(Debug, Clone, Copy)]
pub struct Gemma4PrefillOutcome {
    /// Number of intra-chunk layer yields executed during this chunk.
    pub yields: usize,
    /// Estimated GPU ms for the un-yielded tail layers after the final yield (`None` when no
    /// intra-chunk yields occurred, so the caller accounts the full chunk wall time).
    pub unyielded_tail_ms: Option<f64>,
}

/// GPU-event timing handle handed to `Gemma4Engine`'s intra-chunk layer-yield callback.
pub struct Gemma4YieldGpuTimer {
    ev_start: hip_sys::hipEvent_t,
    ev_end: hip_sys::hipEvent_t,
    ev_dec: hip_sys::hipEvent_t,
    stream: hip_sys::hipStream_t,
}

impl Gemma4YieldGpuTimer {
    /// Measures `(prefill_slice_ms, first_decode_step_ms)` via HIP events after decode step 0
    /// has executed and synchronized on the shared stream.
    pub fn finish_first_decode_step(&self) -> (f64, f64) {
        let mut pf_ms = 0.0f32;
        let mut dec_ms = 0.0f32;
        unsafe {
            let _ = hip_sys::hipEventRecord(self.ev_dec, self.stream);
            let _ = hip_sys::hipEventSynchronize(self.ev_dec);
            let rc1 = hip_sys::hipEventElapsedTime(&mut pf_ms, self.ev_start, self.ev_end);
            let rc2 = hip_sys::hipEventElapsedTime(&mut dec_ms, self.ev_end, self.ev_dec);
            let pf = if rc1 == hip_sys::hipSuccess && pf_ms.is_finite() && pf_ms > 0.0 {
                f64::from(pf_ms)
            } else {
                0.0
            };
            let dec = if rc2 == hip_sys::hipSuccess && dec_ms.is_finite() && dec_ms > 0.0 {
                f64::from(dec_ms)
            } else {
                0.0
            };
            (pf, dec)
        }
    }
}

// SAFETY: the serve loop drives one engine from one thread.
unsafe impl Send for Gemma4Engine {}

impl Gemma4Engine {
    /// Opens the kernel context, loads weights, allocates pools and RoPE tables.
    pub fn new(opts: Gemma4Options) -> Result<Self> {
        // P16: the SWA ring / prefill-chunk cap is runtime-tunable
        // (`TALUS_GEMMA4_RING`, default 1024).  A chunk at or above the old
        // compile-time default follows the new cap; an explicitly smaller
        // `--chunk` is honoured.
        let ring = ring_cap();
        let mut opts = opts;
        if opts.chunk >= SWA_RING {
            opts.chunk = ring;
        }
        opts.chunk = opts.chunk.clamp(1, ring);
        if ring != RING_DEFAULT {
            eprintln!("gemma4: SWA ring / chunk cap set to {ring} (TALUS_GEMMA4_RING; window stays the model's)");
        }
        let kb = Arc::new(FfiKernelBackend::open_for_engine(
            "gemma4",
            opts.device,
            Option::<&FfiConfig>::None,
            talus_core_api::StreamHandle::null(talus_core_api::DeviceId(opts.device as u32)),
        )?);
        let tk = kb.lib().clone();
        let ctx = kb.raw_ctx();
        let stream = kb.stream().raw as tk_stream;
        let expert_cache_cfg = opts
            .expert_cache_config
            .clone()
            .unwrap_or_else(talus_mem::ExpertCacheConfig::from_env);
        let (model, mut expert_cache, expert_source) =
            Gemma4Model::load_with_expert_cache(&opts.model_path, opts.device, &expert_cache_cfg)?;
        if let Some(ref mut ec) = expert_cache {
            let pairs: Vec<(usize, usize)> = model
                .layers
                .iter()
                .filter_map(|l| l.sparse_expert_pair)
                .collect();
            let _ = ec.init_gpu_guard(talus_core_api::DeviceId(opts.device.max(0) as u32), pairs);
        }
        // Grouped MoE prefill (P2) has two bodies: the MMQ pair (needs a tile
        // fit on both routed products; the library's own fit test) and the
        // vendored f16 WMMA routed GEMM (P6).  QAT smart-Q4_0 experts miss
        // the MMQ fit but the routed kernel decodes kQ4_0 natively, so the
        // gate is `mmq_fits || q4_pair` and the dispatcher picks.  Otherwise
        // the per-token `tk_mmvq_ids` chain stays.  TALUS_GEMMA4_MOE_GROUPED=0
        // forces off.
        let l0 = &model.layers[0];
        let mmq_env_on = std::env::var("TALUS_GEMMA4_MOE_GROUPED")
            .map(|v| v != "0")
            .unwrap_or(true);
        let mmq_fits = mmq_env_on
            && unsafe { (tk.tk_q36_mmq_built)() }
            && unsafe {
                (tk.tk_q36_mmq_supported_fits)(
                    l0.exp_gate_up.qtype as i32,
                    (2 * model.meta.n_ffn_expert) as i64,
                )
            }
            && unsafe {
                (tk.tk_q36_mmq_supported_fits)(l0.exp_down.qtype as i32, model.meta.n_embd as i64)
            };
        // Q4_0 expert pair: routed prefill only (glue maps ggml type 2 ->
        // ExpertFormat::kQ4_0); the MMQ pair does not take it.
        let q4_pair = l0.exp_gate_up.qtype as i32 == 2 && l0.exp_down.qtype as i32 == 2;
        let mut moe_grouped = mmq_fits || q4_pair;
        if !moe_grouped {
            eprintln!("gemma4: grouped MoE prefill unavailable (no MMQ fit, not a Q4_0 pair, or env); keeping the per-token expert path");
        } else if q4_pair && !mmq_fits {
            eprintln!("gemma4: Q4_0 expert pair -> f16 WMMA routed prefill (no MMQ fit; TALUS_GEMMA4_PF_F16=0 falls back to per-token)");
        }
        // P4: device-side expert combine; env kill switch for A/B against the
        // host fold.  Debug/dump paths that read `eo_host` force the fold.
        let moe_combine = std::env::var("TALUS_GEMMA4_MOE_COMBINE")
            .map(|v| v != "0")
            .unwrap_or(true);
        // P17: device-side routing; default ON since the 2026-12-13 quality
        // gate (idtest divergence class only, needles HIT 200-4000, multi-turn
        // PASS; alternating A/B +9.0% pp2k / +6.4% pp32k across all rounds).
        // Selection/weights move at the f32 rounding level vs the host f64
        // top-k.  TALUS_GEMMA4_ROUTE_DEV=0 restores the host path.
        let route_dev = if std::env::var("TALUS_GEMMA4_ROUTE_DEV")
            .map(|v| v != "0")
            .unwrap_or(true)
        {
            if tk.tk_gemma4_route_topk.is_none() {
                eprintln!("gemma4: device routing requested but the kernels lib lacks tk_gemma4_route_topk; host routing");
                false
            } else {
                true
            }
        } else {
            false
        };
        // P18: BLAS SGEMM for the router logits (rides the route_dev gate; its
        // own kill switch restores the scalar kernel's bits).
        let router_blas = std::env::var("TALUS_GEMMA4_ROUTER_BLAS")
            .map(|v| v != "0")
            .unwrap_or(true);
        // K-pad the grouped down slabs (see `dn_pad`): one host-side repack at
        // load, 2816×128 rows/layer of `f/32` Q5_1 blocks + zero tail.  MMQ-only
        // (the f16 WMMA body reads the raw slabs); a Q4_0 pair never fits MMQ.
        // When sparse VMM expert caching is active, `Gemma4ExpertSource` pads each
        // down-projection expert on fault into `sparse_dn_pad` (0 eager VRAM), so
        // grouped MMQ prefill stays enabled with zero weight duplication.
        let all_sparse_dn_pad =
            expert_cache.is_some() && model.layers.iter().all(|l| l.sparse_dn_pad.is_some());
        let mut dn_pad: Vec<DevBuf> = Vec::new();
        let mut dn_kpad = 0usize;
        if mmq_fits {
            let (f, h, ne) = (
                model.meta.n_ffn_expert,
                model.meta.n_embd,
                model.meta.n_experts,
            );
            dn_kpad = f.div_ceil(256) * 256;
            if dn_kpad != f {
                if f % 32 != 0 {
                    eprintln!(
                        "gemma4: expert width {f} not block-alignable; grouped MoE prefill off"
                    );
                    moe_grouped = false;
                    dn_kpad = 0;
                } else if all_sparse_dn_pad {
                    eprintln!(
                        "gemma4: grouped MoE down slabs on-fault K-padded {f} -> {dn_kpad} via sparse VMM"
                    );
                } else if expert_cache.is_none() {
                    let pad_blocks = (dn_kpad - f) / 32;
                    for layer in model.layers.iter() {
                        let expert_bytes =
                            layer.exp_down.nbytes / layer.exp_down.n_experts as usize;
                        let blk = expert_bytes / (h * (f / 32));
                        let row_orig = (f / 32) * blk;
                        let row_pad = row_orig + pad_blocks * blk;
                        let mut host = vec![0u8; ne * h * row_pad];
                        let src = layer.exp_down.dev as *const u8;
                        for e in 0..ne {
                            for r in 0..h {
                                let s = (e * h + r) * row_orig;
                                let d = (e * h + r) * row_pad;
                                host[d..d + row_orig].copy_from_slice(unsafe {
                                    std::slice::from_raw_parts(src.add(s), row_orig)
                                });
                            }
                        }
                        let buf = DevBuf::alloc(host.len())?;
                        hip_h2d(buf.as_mut_ptr(), &host)?;
                        dn_pad.push(buf);
                    }
                    eprintln!(
                        "gemma4: grouped MoE down slabs K-padded {f} -> {dn_kpad} (+{} MiB)",
                        dn_pad.iter().map(|b| b.bytes()).sum::<usize>() >> 20
                    );
                } else {
                    dn_kpad = 0;
                }
            } else {
                dn_kpad = 0;
            }
        }
        let mmq_ok = mmq_fits
            && (model.meta.n_ffn_expert % 256 == 0 || !dn_pad.is_empty() || all_sparse_dn_pad);
        let max_ctx = opts.max_ctx.max(SWA_RING * 8);
        let pool_rows = opts.kv_pool_rows;
        let growth_cap = opts.kv_growth_cap;
        let pools = Self::alloc_pools(
            &model.meta,
            max_ctx,
            ring,
            pool_rows,
            false,
            growth_cap,
            opts.kv_format,
        )?;
        let sc = Self::alloc_scratch(&model.meta, &tk, ring)?;
        let host_attn = std::env::var_os("TALUS_GEMMA4_HOST_ATTN").is_some_and(|v| v != "0");
        // P8 WMMA prefill attention: needs the vendored symbol; hd 256/512 is
        // checked per call (every gemma4 layer qualifies).
        let pf_wmma_attn = tk.tk_gufo_wmma_attn.is_some()
            && !std::env::var_os("TALUS_GEMMA4_PF_ATTN").is_some_and(|v| v == "0");
        if std::env::var_os("TALUS_GEMMA4_PF_ATTN").is_some_and(|v| v == "0") {
            eprintln!("gemma4: WMMA prefill attention disabled by TALUS_GEMMA4_PF_ATTN=0");
        }
        // Rotated pairs of the global layers (all full layers share the p-RoPE
        // pattern; the vendored launcher's kGlobal path wants exactly 64).
        let global_pairs = model
            .meta
            .is_full
            .iter()
            .zip(model.meta.rope_angles.iter())
            .find(|(&full, _)| full)
            .map(|(_, &a)| a)
            .unwrap_or(0);
        // P19 derived keys: default ON since the 2026-12-13 quality gate
        // (expected f16 rounding class only, needles HIT 200-4000, multi-turn
        // PASS; alternating A/B +15-16% pp32k consistent across rounds).  The
        // pair count must match the vendored kernel's kGlobalPairs constant.
        // TALUS_GEMMA4_DERIVED_K=0 restores the full-width K mirror.
        let derived_k = std::env::var("TALUS_GEMMA4_DERIVED_K")
            .map(|v| v != "0")
            .unwrap_or(true)
            && pf_wmma_attn
            && global_pairs == 64
            && tk.tk_gemma4_kv_mirror_kder.is_some()
            && tk.tk_gufo_wmma_attn_derived.is_some()
            && tk.tk_gemma4_head_norm_rope_post.is_some();
        eprintln!(
            "gemma4: derived keys {} (global_pairs {}, symbols {}, route_dev {}, pf_wmma {})",
            if derived_k { "on" } else { "off" },
            global_pairs,
            tk.tk_gemma4_kv_mirror_kder.is_some()
                && tk.tk_gufo_wmma_attn_derived.is_some()
                && tk.tk_gemma4_head_norm_rope_post.is_some(),
            route_dev,
            pf_wmma_attn
        );
        // P33: side stream + events for the shared-FFN/expert overlap.  Any
        // failure leaves them null and the overlap gate disables itself.
        let (ffn_side, ev_fork, ev_join) = unsafe {
            let mut st: hip_sys::hipStream_t = std::ptr::null_mut();
            let mut e1: hip_sys::hipEvent_t = std::ptr::null_mut();
            let mut e2: hip_sys::hipEvent_t = std::ptr::null_mut();
            if hip_sys::hipStreamCreateWithFlags(&mut st, hip_sys::hipStreamNonBlocking)
                != hip_sys::hipSuccess
                || hip_sys::hipEventCreateWithFlags(&mut e1, hip_sys::hipEventDisableTiming)
                    != hip_sys::hipSuccess
                || hip_sys::hipEventCreateWithFlags(&mut e2, hip_sys::hipEventDisableTiming)
                    != hip_sys::hipSuccess
            {
                (
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            } else {
                (st as *mut c_void, e1 as *mut c_void, e2 as *mut c_void)
            }
        };
        let kv_ledger = KvPoolLedger::new(
            opts.kv_config.clone().unwrap_or_else(|| KvConfig {
                format: opts.kv_format,
                format_explicit: opts.kv_format.is_some(),
                pool_tokens: opts.kv_growth_cap,
                grow: Some(opts.kv_grow),
                idle_evict_s: opts.kv_idle_evict_s,
                ..KvConfig::default()
            }),
            max_ctx,
            1,
        );
        let cc_cfg = opts
            .conv_cache_config
            .clone()
            .unwrap_or_else(talus_state::ConvCacheCliConfig::from_env);
        let disk_ident = talus_state::disk::DiskIdentity {
            hash: talus_state::fnv64(
                format!(
                    "gemma4:{}:{}:{}:kv={}",
                    model.meta.n_layer,
                    model.meta.n_embd,
                    model.meta.n_vocab,
                    opts.kv_format
                        .map_or("fp32", talus_core_api::KvFormat::as_str)
                )
                .as_bytes(),
            ),
            desc: format!("gemma4-L{}", model.meta.n_layer),
        };
        let conv_cache = talus_state::TieredConvCache::from_cli_config(
            &cc_cfg,
            disk_ident,
            std::sync::Arc::new(encode_gemma4_parked_payload),
            std::sync::Arc::new(decode_gemma4_parked_payload),
        );
        let mut eng = Self {
            attn_layer_t: 0.0,
            mlp_layer_t: 0.0,
            win_h: None,
            wdraft: None,
            wv_rows: None,
            wlogits: None,
            wpicks: None,
            wsave_k: None,
            wsave_v: None,
            wlast: None,
            opts,
            _kb: kb,
            tk,
            ctx,
            stream,
            ffn_side,
            ev_fork,
            ev_join,
            model,
            sessions: vec![SessionKV {
                pools,
                n_seen: 0,
                lazy: false,
                params: (max_ctx, ring, pool_rows),
                last_active: std::time::Instant::now(),
                pinned: false,
            }],
            kv_ledger,
            expert_cache: std::sync::Mutex::new(expert_cache),
            expert_source: std::sync::Mutex::new(expert_source),
            expert_cache_cfg,
            guard_active: false,
            cur: 0,
            sc,
            rope_dev: [None, None],
            host_attn,
            pf_wmma_attn,
            derived_k,
            global_pairs,
            moe_grouped,
            moe_combine,
            route_dev,
            router_blas,
            env_dbg: std::env::var_os("TALUS_GEMMA4_DEBUG").is_some(),
            env_ph_probe: std::env::var_os("TALUS_GEMMA4_PF_PHASE").is_some(),
            env_shape_dump: std::env::var_os("TALUS_GEMMA4_SHAPE_DUMP").is_some(),
            env_ffn_overlap: !std::env::var_os("TALUS_GEMMA4_FFN_OVERLAP")
                .is_some_and(|v| v == "0"),
            env_f16w: std::env::var_os("TALUS_GEMMA4_F16W").is_some_and(|v| v == "1"),
            env_pf_dense: !std::env::var_os("TALUS_GEMMA4_PF_DENSE").is_some_and(|v| v == "0"),
            env_pf_f16: !std::env::var("TALUS_GEMMA4_PF_F16")
                .map(|v| v == "0")
                .unwrap_or(false),
            // P24: fused [gate | up] GEMM + GeGLU epilogue — default ON since
            // the 2-cycle A/B (pp2k cold med 663.5 vs 679.4, non-overlapping)
            // and the battery; TALUS_GEMMA4_GEGLU=0 restores the split path.
            env_gelu_fuse: !std::env::var_os("TALUS_GEMMA4_GEGLU").is_some_and(|v| v == "0"),
            env_route_quiet: std::env::var_os("TALUS_GEMMA4_DEBUG").is_none()
                && std::env::var_os("TALUS_GEMMA4_ROUTE_DUMP").is_none()
                && std::env::var_os("TALUS_GEMMA4_EO_DUMP").is_none()
                && std::env::var_os("TALUS_GEMMA4_PF_XCHECK").is_none(),
            env_moe_finish: !std::env::var_os("TALUS_GEMMA4_MOE_FINISH").is_some_and(|v| v == "0"),
            env_fused_kvpost: !std::env::var_os("TALUS_GEMMA4_FUSED_KVPOST")
                .is_some_and(|v| v == "0"),
            dn_pad,
            dn_kpad,
            mmq_ok,
            mtp: None,
            mem_dirty: false,
            conv_cache,
            msc: None,
            capture_all: false,
            mtp_verify_base: 0,
            mtp_verify_rows: 0,
            mtp_row: Vec::new(),
            vision: None,
            vision_pending: None,
            vision_pic: 0,
            vision_row: 0,
            yield_events: None,
            yield_stream_save: None,
        };
        eng.build_rope_tables()?;
        // MTP drafter (P1): load when a `gemma4-assistant` GGUF is configured.
        // TALUS_GEMMA4_MTP=0 forces the plain decode loop even with weights.
        if let Some(path) = eng.opts.mtp_path.clone() {
            let forced_off = std::env::var("TALUS_GEMMA4_MTP")
                .map(|v| v == "0")
                .unwrap_or(false);
            if forced_off {
                eprintln!("gemma4: MTP disabled by TALUS_GEMMA4_MTP=0");
            } else {
                let mtp = Gemma4Mtp::load(&path, &eng.model.meta)?;
                let ffn_w = mtp.blocks.iter().map(|b| b.ffn).max().unwrap_or(0);
                let max_rows = eng.opts.mtp_drafts.max(1) + 1;
                let msc = MtpScratch::alloc(&eng.model.meta, max_rows, ffn_w)?;
                eprintln!(
                    "gemma4: MTP drafter ready ({} drafts/round)",
                    eng.opts.mtp_drafts
                );
                eng.mtp = Some(mtp);
                eng.msc = Some(msc);
            }
        }
        // P27: the vision tower.  Loaded when `--mmproj` names one or
        // `TALUS_VISION_MM` points at an mmproj GGUF; a bad path is fatal (the
        // operator asked for vision), an absent one keeps text-only serving and
        // GENI refuses as before.  The row cache caps at 256 pooled rows (~2.9
        // MiB f32 each) so two full-budget pictures stay resident.
        let mmproj = eng.opts.mmproj_path.clone().or_else(|| {
            std::env::var_os("TALUS_VISION_MM")
                .filter(|s| !s.is_empty())
                .map(std::path::PathBuf::from)
        });
        if let Some(path) = mmproj {
            let cap_bytes = eng.opts.vision_rows_mib.map_or(
                2 * 256 * eng.model.meta.n_embd * std::mem::size_of::<f32>(),
                |mib| mib.saturating_mul(1 << 20),
            );
            let vision =
                super::vision::Gemma4Vision::open(&eng.tk, &path, eng.model.meta.n_embd, cap_bytes)
                    .map_err(invalid)?;
            eprintln!(
                "gemma4: gemma4v tower ready ({} resident, {} soft tokens)",
                vision.resident_bytes(),
                vision.soft_tokens()
            );
            eng.vision = Some(vision);
        }
        Ok(eng)
    }

    /// P27: the vision tower handle (`None` text-only).  The serve loop uses it
    /// for GENI planning (`plan`) and the VGEOM handshake; `None` keeps every
    /// picture request on the refusal path.
    pub fn vision(&self) -> Option<&super::vision::Gemma4Vision> {
        self.vision.as_ref()
    }

    /// P27: mutable tower access for [`super::vision::Gemma4Vision::plan`].
    pub fn vision_mut(&mut self) -> Option<&mut super::vision::Gemma4Vision> {
        self.vision.as_mut()
    }

    /// P27: arms the picture spans of a vision request (ids already expanded by
    /// [`super::vision::expand_ids`]); `forward`'s injection places each span's
    /// rows over its `<|image|>` slots as chunks flow through.
    pub fn set_vision(&mut self, spans: Vec<super::vision::PicSpan>) {
        self.vision_pending = Some(spans);
        self.vision_pic = 0;
        self.vision_row = 0;
    }

    /// P27: clears the armed spans (call after the request's prefill completes,
    /// on success or failure — decode never sees placeholder tokens).
    pub fn clear_vision(&mut self) {
        self.vision_pending = None;
        self.vision_pic = 0;
        self.vision_row = 0;
    }

    /// P27: overwrites the placeholder rows in a freshly embedded chunk with
    /// tower rows.  The token stream itself carries the structure (every span
    /// is `IMG_START`, n x `IMG_SOFT`, `IMG_END` from [`super::vision::
    /// expand_ids`]), so a chunk boundary mid-picture just resumes on the next
    /// chunk — no offset bookkeeping.  Copies run on the engine stream after
    /// `tk_embed_q8_0` gathered the text rows, ordered before everything else
    /// in the chunk.
    fn inject_vision_rows(&mut self, tokens: &[i32]) -> Result<()> {
        let Some(spans) = self.vision_pending.as_ref() else {
            return Ok(());
        };
        if spans.is_empty() {
            return Ok(());
        }
        let h = self.model.meta.n_embd;
        let mut all_placed = false;
        for (i, &tok) in tokens.iter().enumerate() {
            if tok != super::vision::IMG_SOFT {
                continue;
            }
            while self.vision_pic < spans.len() && self.vision_row >= spans[self.vision_pic].n {
                self.vision_pic += 1;
                self.vision_row = 0;
            }
            let Some(span) = spans.get(self.vision_pic) else {
                return Err(invalid(
                    "more <|image|> placeholders than vision rows in the prompt",
                ));
            };
            let dst = unsafe {
                (self.sc.stream.as_mut_ptr() as *mut u8).add(i * h * std::mem::size_of::<f32>())
            } as *mut c_void;
            match span.pic.rows.dev_ptr() {
                Some(dev) => hip_d2d_on(
                    self.stream,
                    dst,
                    unsafe {
                        (dev as *const u8).add(self.vision_row * h * std::mem::size_of::<f32>())
                    } as *const c_void,
                    h * std::mem::size_of::<f32>(),
                )?,
                None => {
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            span.pic
                                .rows
                                .as_slice()
                                .as_ptr_range()
                                .start
                                .add(self.vision_row * h),
                            h,
                        )
                    };
                    hip_h2d(dst, by_f32(bytes))?;
                }
            }
            self.vision_row += 1;
            // The last row of the last picture: disarm so a later generated
            // <|image|> id can never pull stale rows mid-decode.
            if self.vision_pic + 1 == spans.len() && self.vision_row == span.n {
                all_placed = true;
            }
        }
        if all_placed {
            self.clear_vision();
        }
        Ok(())
    }

    /// Metadata (layer geometry, caps).
    #[inline]
    pub fn meta(&self) -> &Gemma4Meta {
        &self.model.meta
    }

    /// GGUF model path (used for lazy `GrammarCtx` tokenizer loading).
    #[inline]
    pub fn model_path(&self) -> &std::path::Path {
        &self.opts.model_path
    }

    /// Device-side sampled-path head post-pass: EMBD rescale + softcap applied
    /// on-device to verify `[t × vocab]` rows and draft head rows before their
    /// D2H, removing the host tanh passes (~8 ms/round measured; chat 40.2 →
    /// 43.5 tok/s bench27).  On by default; `TALUS_GEMMA4_DEV_CAP=0` restores
    /// the host-side sequence exactly.  Requires the kernel symbol.  Greedy
    /// never reads these rows (device argmax picks are scale/cap invariant —
    /// idtest stays bitwise), so only sampled distributions move, and only by
    /// device- vs host-`tanhf` ulps (parity probe: `TALUS_GEMMA4_DEV_CAP_PARITY=1`
    /// reports ~2-ulp max relative difference on live rows; the ssamp
    /// statistical gates are unaffected).
    pub fn dev_cap_enabled(&self) -> bool {
        !std::env::var_os("TALUS_GEMMA4_DEV_CAP").is_some_and(|v| v == "0")
            && self.tk.tk_gemma4_softcap_rows.is_some()
    }

    /// Rope-advance drafter: draft step k predicts the token at absolute
    /// position `pos0 + k`, so its query rope phase must advance with k —
    /// the pool K rows keep their true write-time positions, and a constant
    /// `pos0` under-rotates every step but 0 by k.  Default ON (greedy
    /// identity verified bitwise: idtest golden unchanged; draft quality up
    /// ~2-4pp acceptance); `TALUS_GEMMA4_ROPE_ADV=0` reverts to the flat
    /// pos0 phase.
    pub fn rope_adv_enabled(&self) -> bool {
        !std::env::var_os("TALUS_GEMMA4_ROPE_ADV").is_some_and(|v| v == "0")
    }

    /// In-place `x[i] = cap·tanhf((x[i]·inv_embd)/cap)` over `n` device floats
    /// (see [`Self::dev_cap_enabled`]).  `inv_embd` is computed with the same
    /// f32 expression as the host path so every op matches operation for op;
    /// pass `1.0` for rows that are already at sampling scale (the MTP
    /// drafter's own head — only the tied verify head carries the √h
    /// prescale).
    fn softcap_rows_dev(&self, x: *mut f32, n: i64, inv_embd: f32) -> Result<()> {
        let cap = self.model.meta.logit_softcap;
        self.call(|c, s| unsafe {
            (self
                .tk
                .tk_gemma4_softcap_rows
                .expect("gemma4 softcap kernel missing: rebuild libtalus_kernels"))(
                c, x, n, cap, inv_embd, s,
            )
        })
    }

    /// Context tokens since `reset`.
    #[inline]
    pub fn n_seen(&self) -> usize {
        self.sessions[self.cur].n_seen
    }

    /// Active session index.
    #[inline]
    pub fn cur_session(&self) -> usize {
        self.cur
    }

    /// Committed logical tokens in session `s`.
    #[inline]
    pub fn session_n_seen(&self, s: usize) -> usize {
        self.sessions[s].n_seen
    }

    /// Maximum global-layer KV rows session `s` may hold without wrapping,
    /// sourced from the session's recorded geometry (`params.0`) and clamped
    /// by `opts.kv_growth_cap` when a pool token budget is configured.
    #[inline]
    pub fn session_row_cap(&self, s: usize) -> usize {
        let ctx = self.sessions[s].params.0;
        if self.opts.kv_growth_cap > 0 {
            ctx.min(self.opts.kv_growth_cap)
        } else {
            ctx
        }
    }

    /// P38: total committed tokens across all sessions — the serve loop's
    /// freshness tripwire for the TUI's gauge ledger.
    pub fn n_seen_total(&self) -> usize {
        self.sessions.iter().map(|s| s.n_seen).sum()
    }

    /// P38: the POOL line's gauge ledger, in token-row units — qwen4's
    /// cells/free/main/slots shape translated to isolated pools: each allocated
    /// session contributes its global-layer rows as capacity and `min(n_seen,
    /// cap)` as held (lazy stubs contribute nothing — residency-faithful);
    /// slot 0's share is `main`, every other lane rides `slots` (the TUI's
    /// Fixed-slot KV pool ledger matching NemoChonk's wire convention (GEMMA_MERGE_CHONK P1 #7):
    /// - Solo serve (`sessions.len() == 1`): `main = session[0]`, `slots = []`.
    /// - Batched serve (`sessions = [0..n_slots, solo]`): `main = session[solo]`,
    ///   `slots[0..n_slots]` indexed by actual slot ID with `0` for lazy slots (no compaction).
    ///
    /// Returns `(cells, free, main, slots)`.
    pub fn kv_pool_figures(&self) -> (u64, u64, u64, Vec<u64>) {
        let mut cells = 0u64;
        let mut used_total = 0u64;
        let mut per_sess: Vec<Option<(u64, u64)>> = Vec::with_capacity(self.sessions.len());
        for sess in &self.sessions {
            if sess.lazy {
                per_sess.push(None);
                continue;
            }
            let cap = sess
                .pools
                .iter()
                .enumerate()
                .find(|(il, _)| self.model.meta.is_full[*il])
                .map(|(_, p)| p.rows as u64)
                .unwrap_or(0);
            let used = (sess.n_seen as u64).min(cap);
            cells += cap;
            used_total += used;
            per_sess.push(Some((cap, used)));
        }
        let (main, slots) = if per_sess.len() <= 1 {
            (
                per_sess.first().and_then(|x| *x).map_or(0, |x| x.1),
                Vec::new(),
            )
        } else {
            let solo_idx = per_sess.len() - 1;
            let main = per_sess[solo_idx].map_or(0, |x| x.1);
            let slots = per_sess[..solo_idx]
                .iter()
                .map(|x| x.map_or(0, |(_, u)| u))
                .collect();
            (main, slots)
        };
        (cells, cells.saturating_sub(used_total), main, slots)
    }

    /// P25: allocates another conversation session and returns its index.
    /// `ctx`/`ring` of 0 take the engine defaults (`opts.max_ctx` / the
    /// runtime ring cap); the batched serve scheduler passes smaller slot
    /// geometry per conversation so N slots fit the memory budget.
    /// Single-session serves never call this (slot 0 only).
    pub fn add_session(&mut self, ctx: usize, ring: usize) -> Result<usize> {
        let ctx = if ctx == 0 { self.opts.max_ctx } else { ctx };
        let ring = if ring == 0 { ring_cap() } else { ring };
        let pools = Self::alloc_pools(
            &self.model.meta,
            ctx,
            ring,
            self.opts.kv_pool_rows.min(ctx),
            false,
            self.opts.kv_growth_cap,
            self.opts.kv_format,
        )?;
        self.sessions.push(SessionKV {
            pools,
            n_seen: 0,
            lazy: false,
            params: (ctx, ring, self.opts.kv_pool_rows.min(ctx)),
            last_active: std::time::Instant::now(),
            pinned: false,
        });
        self.rebuild_kv_ledger();
        Ok(self.sessions.len() - 1)
    }

    /// P25: activates slot `s` — every subsequent step reads/writes its KV.
    /// P38: lazy sessions must be [`Gemma4Engine::ensure_session`]ed by their
    /// admission/handler path first (those have the Result context); every
    /// pool dereference downstream then sees real buffers.
    fn rebuild_kv_ledger(&mut self) {
        let cfg = self.opts.kv_config.clone().unwrap_or_else(|| KvConfig {
            format: self.opts.kv_format,
            format_explicit: self.opts.kv_format.is_some(),
            pool_tokens: self.opts.kv_growth_cap.saturating_mul(self.sessions.len()),
            grow: Some(self.opts.kv_grow),
            idle_evict_s: self.opts.kv_idle_evict_s,
            ..KvConfig::default()
        });
        let mut ledger = KvPoolLedger::new(cfg, self.opts.max_ctx, self.sessions.len());
        let backend = Gemma4KvBackend {
            sessions: &mut self.sessions,
            meta: &self.model.meta,
            kv_format: self.opts.kv_format,
        };
        ledger.sync_from_backend(&backend);
        self.kv_ledger = ledger;
    }

    #[inline]
    pub fn activate(&mut self, s: usize) {
        assert!(s < self.sessions.len(), "activate: no such session");
        self.cur = s;
        self.sessions[s].last_active = std::time::Instant::now();
        self.kv_ledger.touch(s);
    }

    /// P38 (`--kv-grow`, batched serve default): slot 0 keeps real buffers at
    /// slot geometry — the primary conversation lane is ready to go from boot —
    /// while every other session (slots 1..n, solo) starts as an unallocated
    /// stub.  `activate` paths allocate on first admission and `free_session`
    /// hands idle buffers back.
    pub fn make_sessions_lazy(
        &mut self,
        slot_ctx: usize,
        slot_ring: usize,
        solo: usize,
    ) -> Result<()> {
        let floor = self.opts.kv_pool_rows;
        for (s, sess) in self.sessions.iter_mut().enumerate() {
            let (ctx, ring) = if s == solo {
                (self.opts.max_ctx, ring_cap())
            } else {
                (slot_ctx, slot_ring)
            };
            let init = floor.min(ctx);
            // Session 0 backs batch slot 0: eager at slot geometry.
            let lazy = s != 0;
            sess.pools = Self::alloc_pools(
                &self.model.meta,
                ctx,
                ring,
                init,
                lazy,
                self.opts.kv_growth_cap,
                self.opts.kv_format,
            )?;
            sess.n_seen = 0;
            sess.lazy = lazy;
            sess.params = (ctx, ring, init);
        }
        self.rebuild_kv_ledger();
        self.mem_dirty = true;
        Ok(())
    }

    /// Effective KV format for layer `il`: `None` = legacy FP32 + FP16 mirror;
    /// `Some(fmt)` = inline-scale quantized global layer or FP16 SWA ring (zero mirrors).
    #[inline]
    pub fn kv_layer_format(&self, il: usize) -> Option<talus_core_api::KvFormat> {
        let fmt = self.opts.kv_format?;
        if self.model.meta.is_full[il] {
            Some(fmt)
        } else {
            Some(talus_core_api::KvFormat::F16)
        }
    }

    /// Bytes per token row for layer `il` K (`is_v = false`) or V (`is_v = true`).
    #[inline]
    fn kv_row_bytes(&self, il: usize, is_v: bool) -> usize {
        let n_kv = self.model.meta.n_head_kv(il);
        let hd = self.model.meta.head_dim(il);
        match self.kv_layer_format(il) {
            Some(fmt) => n_kv * fmt.inline_row_bytes(hd, is_v),
            None => n_kv * hd * 4,
        }
    }

    /// Explicit human/INFO name for the configured KV format (`"fp32"` when unset).
    #[inline]
    pub fn kv_format_name(&self) -> &'static str {
        self.opts
            .kv_format
            .map_or("fp32", talus_core_api::KvFormat::as_str)
    }

    /// P38: allocates a lazy session's stub buffers from its stored geometry.
    pub fn ensure_session(&mut self, s: usize) -> Result<()> {
        if !self.sessions[s].lazy {
            return Ok(());
        }
        let init_rows = self.sessions[s].params.2.max(1);
        let mut busy = vec![false; self.sessions.len()];
        busy[s] = true;
        let mut backend = Gemma4KvBackend {
            sessions: &mut self.sessions,
            meta: &self.model.meta,
            kv_format: self.opts.kv_format,
        };
        let _ = self
            .kv_ledger
            .ensure_capacity(&mut backend, s, init_rows, 0, &busy, |_, _| {})?;
        self.mem_dirty = true;
        Ok(())
    }

    /// P38 (`--kv-idle-evict`): hand a session's buffers back via [`KvPoolLedger`].
    pub fn free_session(&mut self, s: usize) -> bool {
        if self.sessions[s].lazy || self.sessions[s].pinned {
            return false;
        }
        let mut backend = Gemma4KvBackend {
            sessions: &mut self.sessions,
            meta: &self.model.meta,
            kv_format: self.opts.kv_format,
        };
        let freed = backend.shrink_slot(s, 0).unwrap_or(0);
        self.kv_ledger.mark_reset(s);
        self.mem_dirty = true;
        freed > 0 || self.sessions[s].lazy
    }

    #[inline]
    pub fn is_session_pinned(&self, s: usize) -> bool {
        self.sessions.get(s).is_some_and(|sess| sess.pinned)
    }

    #[inline]
    pub fn set_session_pinned(&mut self, s: usize, pinned: bool) {
        if let Some(sess) = self.sessions.get_mut(s) {
            sess.pinned = pinned;
        }
        self.kv_ledger.set_pinned(s, pinned);
    }

    /// Configured shared KV token budget (`0` = upfront / uncapped).
    #[inline]
    pub fn shared_pool_tokens(&self) -> usize {
        self.kv_ledger.pool_tokens()
    }

    /// Unified TTL idle eviction sweep (`--kv-idle-evict`) driven by [`KvPoolLedger`].
    pub fn evict_expired_idle(&mut self, now: std::time::Instant, busy: &[bool]) -> Vec<usize> {
        let mut backend = Gemma4KvBackend {
            sessions: &mut self.sessions,
            meta: &self.model.meta,
            kv_format: self.opts.kv_format,
        };
        let evicted = self
            .kv_ledger
            .evict_idle(&mut backend, now, busy, |_, _| {});
        if !evicted.is_empty() {
            self.mem_dirty = true;
        }
        evicted
    }

    /// Explicit `EVICT`/`BEVICT` driven by [`KvPoolLedger`].
    pub fn evict_now_idle(&mut self, busy: &[bool]) -> (bool, Vec<usize>) {
        let mut backend = Gemma4KvBackend {
            sessions: &mut self.sessions,
            meta: &self.model.meta,
            kv_format: self.opts.kv_format,
        };
        let (any_busy, evicted) = self.kv_ledger.evict_now(&mut backend, busy, |_, _| {});
        if !evicted.is_empty() {
            self.mem_dirty = true;
        }
        (any_busy, evicted)
    }

    /// Frees idle, unpinned, non-protected sessions in **LRU (`last_active`) order** until
    /// `freed >= target_bytes` via [`KvPoolLedger::shrink`].
    pub fn shrink_idle_sessions_lru(
        &mut self,
        target_bytes: u64,
        protected: &[usize],
    ) -> (Vec<usize>, u64) {
        let mut busy = vec![false; self.sessions.len()];
        for &p in protected {
            if p < busy.len() {
                busy[p] = true;
            }
        }
        let mut backend = Gemma4KvBackend {
            sessions: &mut self.sessions,
            meta: &self.model.meta,
            kv_format: self.opts.kv_format,
        };
        let (evicted, freed) = self
            .kv_ledger
            .shrink(&mut backend, target_bytes, &busy, |_, _| {});
        if !evicted.is_empty() {
            self.mem_dirty = true;
        }
        (evicted, freed)
    }

    /// P25: number of allocated conversation slots.
    #[inline]
    pub fn session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Live MoE expert-cache statistics (honest `reclaimable_bytes = 0` when eager/non-VMM).
    pub fn expert_cache_stats(&self) -> talus_mem::ExpertCacheStats {
        self.expert_cache
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(talus_mem::SparseVmmExpertCache::stats))
            .unwrap_or_default()
    }

    /// Reclaims up to `target_bytes` of cold unpinned VMM expert chunks (`ShedClass::ExpertCache`).
    pub fn shrink_expert_cache(&mut self, target_bytes: u64) -> u64 {
        let Ok(mut guard) = self.expert_cache.lock() else {
            return 0;
        };
        let Some(ref mut ec) = *guard else {
            return 0;
        };
        let rep = ec.evict_coldest(target_bytes);
        if rep.bytes > 0 {
            self.mem_dirty = true;
        }
        rep.bytes
    }

    /// Total host-RAM bytes held by parked conversations (`talus-state`).
    #[inline]
    pub fn conv_cache_bytes(&self) -> usize {
        self.conv_cache.bytes()
    }

    /// Evicts oldest unpinned parked conversations until at least `target_bytes` are freed
    /// (`0` = all unpinned). Returns exact bytes freed.
    pub fn shrink_conv_cache(&mut self, target_bytes: usize) -> usize {
        let freed = self.conv_cache.evict_unpinned_bytes(target_bytes, true);
        if freed > 0 {
            self.mem_dirty = true;
        }
        freed
    }

    /// Clears all parked conversations and returns the number dropped.
    pub fn clear_conv_cache(&mut self) -> usize {
        let n = self.conv_cache.len();
        if self.conv_cache.clear() > 0 {
            self.mem_dirty = true;
        }
        n
    }

    fn session_fingerprints(&self) -> (u64, u64) {
        let m = &self.model.meta;
        let model_tag = format!("gemma4:{}:{}:{}", m.n_layer, m.n_embd, m.n_vocab);
        let cfg_tag = format!(
            "ctx={}:ring={}:kv={}",
            self.opts.max_ctx,
            ring_cap(),
            self.kv_format_name()
        );
        (
            talus_state::fnv64(model_tag.as_bytes()),
            talus_state::fnv64(cfg_tag.as_bytes()),
        )
    }

    fn capture_parked_session(
        &self,
        s: usize,
        tokens: &[i32],
    ) -> Result<Option<talus_state::ParkedEntry<Gemma4ParkedPayload>>> {
        let sess = &self.sessions[s];
        if sess.lazy || sess.n_seen == 0 || tokens.len() != sess.n_seen {
            return Ok(None);
        }
        let mut layers = Vec::with_capacity(sess.pools.len());
        for (il, p) in sess.pools.iter().enumerate() {
            let k_rb = self.kv_row_bytes(il, false);
            let v_rb = self.kv_row_bytes(il, true);
            let live_rows = p.stored.min(p.rows);
            let kb = live_rows * k_rb;
            let vb = live_rows * v_rb;
            let mut k_bytes = vec![0u8; kb];
            let mut v_bytes = vec![0u8; vb];
            if kb > 0 {
                hip_d2h(&mut k_bytes, p.k.as_mut_ptr())?;
            }
            if vb > 0 {
                if let Some(ref v) = p.v {
                    hip_d2h(&mut v_bytes, v.as_mut_ptr())?;
                }
            }
            layers.push(Gemma4ParkedLayer {
                rows: live_rows,
                next: p.next,
                stored: p.stored,
                k_bytes,
                v_bytes,
            });
        }
        let payload = Gemma4ParkedPayload {
            n_seen: sess.n_seen,
            layers,
        };
        let payload_bytes = payload.payload_bytes();
        Ok(Some(talus_state::ParkedEntry {
            tokens: tokens.to_vec(),
            img_keys: Vec::new(),
            payload,
            payload_bytes,
            pinned: false,
            last_used: 0,
        }))
    }

    fn restore_parked_into_session(
        &mut self,
        s: usize,
        entry: &talus_state::ParkedEntry<Gemma4ParkedPayload>,
    ) -> Result<()> {
        let p = &entry.payload;
        if p.layers.len() != self.sessions[s].pools.len() {
            return Err(talus_core_api::CoreError::InvalidArgument {
                reason: "parked layer count mismatch".into(),
            });
        }
        self.ensure_session(s)?;
        let row_specs: Vec<(usize, usize, bool)> = (0..p.layers.len())
            .map(|il| {
                (
                    self.kv_row_bytes(il, false),
                    self.kv_row_bytes(il, true),
                    self.kv_layer_format(il).is_none(),
                )
            })
            .collect();
        for (il, saved) in p.layers.iter().enumerate() {
            let (k_rb, v_rb, need_mirror) = row_specs[il];
            let pool = &mut self.sessions[s].pools[il];
            if saved.rows > pool.rows {
                if saved.rows > pool.grow_max {
                    return Err(talus_core_api::CoreError::InvalidArgument {
                        reason: format!(
                            "KV pool full: parked layer {il} needs {} rows > max {}",
                            saved.rows, pool.grow_max
                        ),
                    });
                }
                let mut new_rows = pool.rows.max(1);
                while new_rows < saved.rows {
                    new_rows = (new_rows * 2).min(pool.grow_max);
                }
                pool.k = DevBuf::alloc(new_rows * k_rb)?;
                pool.v = Some(DevBuf::alloc(new_rows * v_rb)?);
                if need_mirror {
                    pool.k16 = DevBuf::alloc(new_rows * k_rb / 2)?;
                    pool.v16 = DevBuf::alloc(new_rows * v_rb / 2)?;
                } else {
                    pool.k16 = DevBuf::empty();
                    pool.v16 = DevBuf::empty();
                }
                pool.rows = new_rows;
            }
            if !saved.k_bytes.is_empty() {
                hip_h2d(pool.k.as_mut_ptr(), &saved.k_bytes)?;
            }
            if let Some(ref v) = pool.v {
                if !saved.v_bytes.is_empty() {
                    hip_h2d(v.as_mut_ptr(), &saved.v_bytes)?;
                }
            }
            pool.next = saved.next % pool.rows.max(1);
            pool.stored = saved.stored;
            pool.mirror_upto = 0;
        }
        self.sessions[s].n_seen = p.n_seen;
        self.mem_dirty = true;
        Ok(())
    }

    /// Parks session `s` into the shared host-RAM LRU cache when enabled and RAM headroom permits.
    pub fn park_session_if_worthwhile(&mut self, s: usize, tokens: &[i32]) -> Result<bool> {
        if !self.conv_cache.enabled() || tokens.len() < self.conv_cache.config().min_tokens {
            return Ok(false);
        }
        let Some(entry) = self.capture_parked_session(s, tokens)? else {
            return Ok(false);
        };
        if !self
            .conv_cache
            .eligible(entry.tokens.len(), entry.total_bytes())
        {
            return Ok(false);
        }
        let avail =
            talus_mem::probe::sample_host_memory(&talus_mem::probe::MemoryProbePaths::default(), 0)
                .map(|r| r.available as u64);
        let outcome = self.conv_cache.insert_with_admission(entry, avail, false);
        let inserted = matches!(outcome, talus_state::AdmitOutcome::Inserted { .. });
        if inserted {
            self.mem_dirty = true;
        }
        Ok(inserted)
    }

    /// Restores the longest matching parked conversation into session `s`, returning its token log.
    pub fn try_restore_parked_prefix(
        &mut self,
        s: usize,
        prompt: &[i32],
    ) -> Result<Option<Vec<i32>>> {
        let Some((tokens, keys, payload, _from_disk)) =
            self.conv_cache
                .find_and_restore_tiered(prompt, None, |n| n < prompt.len())
        else {
            return Ok(None);
        };
        let payload_bytes = payload.payload_bytes();
        let entry = talus_state::ParkedEntry {
            tokens: tokens.clone(),
            img_keys: keys,
            payload,
            payload_bytes,
            pinned: false,
            last_used: 0,
        };
        self.restore_parked_into_session(s, &entry)?;
        let _ = self.conv_cache.insert_with_admission(entry, None, true);
        Ok(Some(tokens))
    }

    /// Atomically saves session `s` to `path` in the unified `STRSESS\x01` container format.
    pub fn save_session_to_file(
        &self,
        s: usize,
        tokens: &[i32],
        path: &std::path::Path,
    ) -> Result<(usize, usize)> {
        let Some(entry) = self.capture_parked_session(s, tokens)? else {
            return Err(talus_core_api::CoreError::InvalidArgument {
                reason: "session is empty (nothing to SAVE)".into(),
            });
        };
        let p = &entry.payload;
        let mut raw = Vec::with_capacity(entry.total_bytes() + 64);
        let push_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        push_u64(&mut raw, entry.tokens.len() as u64);
        for &tok in &entry.tokens {
            raw.extend_from_slice(&tok.to_le_bytes());
        }
        push_u64(&mut raw, p.n_seen as u64);
        push_u64(&mut raw, p.layers.len() as u64);
        for l in &p.layers {
            push_u64(&mut raw, l.rows as u64);
            push_u64(&mut raw, l.next as u64);
            push_u64(&mut raw, l.stored as u64);
            push_u64(&mut raw, l.k_bytes.len() as u64);
            raw.extend_from_slice(&l.k_bytes);
            push_u64(&mut raw, l.v_bytes.len() as u64);
            raw.extend_from_slice(&l.v_bytes);
        }
        let (model_fp, cfg_fp) = self.session_fingerprints();
        let (written, _status) = talus_state::write_session_container(path, model_fp, cfg_fp, &raw)
            .map_err(|(_st, msg)| talus_core_api::CoreError::InvalidArgument {
                reason: format!("SAVE {msg}"),
            })?;
        Ok((entry.tokens.len(), written as usize))
    }

    /// Restores a unified `STRSESS\x01` session file from `path` into session `s`.
    pub fn restore_session_from_file(
        &mut self,
        s: usize,
        path: &std::path::Path,
    ) -> Result<(Vec<i32>, usize)> {
        let (model_fp, cfg_fp) = self.session_fingerprints();
        let (raw, total_bytes) = talus_state::read_session_container(path, model_fp, cfg_fp)
            .map_err(|(_e, msg)| talus_core_api::CoreError::InvalidArgument {
                reason: format!("RESTORE {msg}"),
            })?;
        let mut cur = 0usize;
        let take = |cur: &mut usize, n: usize| -> Result<&[u8]> {
            if *cur + n > raw.len() {
                return Err(talus_core_api::CoreError::InvalidArgument {
                    reason: "RESTORE truncated session payload".into(),
                });
            }
            let sl = &raw[*cur..*cur + n];
            *cur += n;
            Ok(sl)
        };
        let take_u64 = |cur: &mut usize| -> Result<u64> {
            let b = take(cur, 8)?;
            Ok(u64::from_le_bytes(b.try_into().unwrap()))
        };
        let n_tok = take_u64(&mut cur)? as usize;
        let mut tokens = Vec::with_capacity(n_tok);
        for _ in 0..n_tok {
            let b = take(&mut cur, 4)?;
            tokens.push(i32::from_le_bytes(b.try_into().unwrap()));
        }
        let n_seen = take_u64(&mut cur)? as usize;
        let n_layers = take_u64(&mut cur)? as usize;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let rows = take_u64(&mut cur)? as usize;
            let next = take_u64(&mut cur)? as usize;
            let stored = take_u64(&mut cur)? as usize;
            let k_len = take_u64(&mut cur)? as usize;
            let k_bytes = take(&mut cur, k_len)?.to_vec();
            let v_len = take_u64(&mut cur)? as usize;
            let v_bytes = take(&mut cur, v_len)?.to_vec();
            layers.push(Gemma4ParkedLayer {
                rows,
                next,
                stored,
                k_bytes,
                v_bytes,
            });
        }
        let payload = Gemma4ParkedPayload { n_seen, layers };
        let payload_bytes = payload.payload_bytes();
        let entry = talus_state::ParkedEntry {
            tokens: tokens.clone(),
            img_keys: Vec::new(),
            payload,
            payload_bytes,
            pinned: false,
            last_used: 0,
        };
        self.restore_parked_into_session(s, &entry)?;
        Ok((tokens, total_bytes as usize))
    }

    /// Invalidates all KV state.
    pub fn reset(&mut self) {
        self.sessions[self.cur].n_seen = 0;
        for p in &mut self.sessions[self.cur].pools {
            p.next = 0;
            p.stored = 0;
            p.mirror_upto = 0;
        }
    }

    /// Rolls the committed state back to `c` tokens (the MTP verify rewind,
    /// Checks whether rewinding the active session to `c` leaves every SWA ring window intact
    /// (GEMMA_MERGE_CHONK P0 #1). Returns `false` if a wrapped ring already evicted rows that
    /// attention starting from position `c` would still need.
    pub fn can_truncate_to(&self, c: usize) -> bool {
        let swa = self.model.meta.swa_window.max(0) as usize;
        self.sessions[self.cur]
            .pools
            .iter()
            .enumerate()
            .all(|(il, p)| {
                self.model.meta.is_full[il] || is_swa_truncate_safe(p.stored, p.rows, swa, c)
            })
    }

    /// Safely rewinds the active session to `c`, returning `true` if rollback kept all SWA ring
    /// windows intact. If any SWA ring wrapped past the safe window, resets the session to `0`
    /// and returns `false` so the caller performs a clean full re-prefill instead of attending to
    /// evicted ring slots.
    pub fn try_truncate_to(&mut self, c: usize) -> bool {
        assert!(
            c <= self.sessions[self.cur].n_seen,
            "truncate past committed state"
        );
        if c == self.sessions[self.cur].n_seen {
            return true;
        }
        if !self.can_truncate_to(c) {
            self.reset();
            return false;
        }
        for p in self.sessions[self.cur].pools.iter_mut() {
            let was_wrapped = p.stored > p.rows;
            p.next = c % p.rows;
            p.stored = c;
            // Invalidate mirror past `c` (and force full resync if this pool had wrapped).
            p.mirror_upto = if was_wrapped { 0 } else { p.mirror_upto.min(c) };
        }
        self.sessions[self.cur].n_seen = c;
        true
    }

    /// Backwards-compatible wrapper over [`Self::try_truncate_to`].
    pub fn truncate_to(&mut self, c: usize) {
        let _ = self.try_truncate_to(c);
    }

    /// Construction options (chunk size, context window).
    #[inline]
    pub fn opts(&self) -> &Gemma4Options {
        &self.opts
    }

    /// Whether a KV pool grew since the last `take_mem_dirty` call.
    #[inline]
    pub fn take_mem_dirty(&mut self) -> bool {
        std::mem::take(&mut self.mem_dirty)
    }

    /// Per-category device bytes for the server's footprint buckets: the
    /// weight tensors, the MTP drafter's own copies, the extra packed copies
    /// (QKV/gate-up slabs, K-padded down slabs, f16 twins) and the prefill
    /// scratch arena.  Nominal allocation sizes, same convention as `kv_bytes`.
    pub fn mem_figures(&self) -> Gemma4MemFigures {
        let mut w = 0usize;
        let mut packed = 0usize;
        for l in self.model.layers.iter() {
            w += l.attn_q.nbytes
                + l.attn_k.nbytes
                + l.attn_output.nbytes
                + l.sh_gate.nbytes
                + l.sh_up.nbytes
                + l.sh_down.nbytes
                + l.router.nbytes
                + l.exp_gate_up.nbytes
                + l.exp_down.nbytes
                + l.attn_q_norm.bytes()
                + l.attn_k_norm.bytes()
                + l.attn_norm.bytes()
                + l.post_attention_norm.bytes()
                + l.ffn_norm.bytes()
                + l.post_ffw_norm.bytes()
                + l.post_ffw_norm_1.bytes()
                + l.post_ffw_norm_2.bytes()
                + l.pre_ffw_norm_2.bytes();
            if let Some(v) = &l.attn_v {
                w += v.nbytes;
            }
            if let Some(b) = &l.sh_gate_up {
                packed += b.nbytes;
            }
            if let Some(b) = &l.attn_qkv {
                packed += b.nbytes;
            }
            for b in [&l.attn_qkv_h, &l.attn_o_h, &l.sh_gate_up_h]
                .into_iter()
                .flatten()
            {
                packed += b.bytes();
            }
        }
        w += self.model.token_embd.nbytes + self.model.output_norm.bytes();
        packed += self.dn_pad.iter().map(|b| b.bytes()).sum::<usize>();
        let mtp = self.mtp.as_ref().map_or(0, |m| {
            m.pre_proj.nbytes
                + m.post_proj.nbytes
                + m.head.nbytes
                + m.output_norm.bytes()
                + m.blocks
                    .iter()
                    .map(|b| {
                        b.q.nbytes
                            + b.o.nbytes
                            + b.gate.nbytes
                            + b.up.nbytes
                            + b.down.nbytes
                            + b.attn_norm.bytes()
                            + b.q_norm.bytes()
                            + b.post_attention_norm.bytes()
                            + b.post_ffw_norm.bytes()
                    })
                    .sum::<usize>()
        });
        macro_rules! sc {
            ($($f:ident),+ $(,)?) => { vec![$(self.sc.$f.bytes()),+].iter().sum() };
        }
        let scratch = sc!(
            stream,
            normed,
            q,
            k,
            v,
            qkv,
            o,
            aux,
            aux2,
            xq,
            router,
            ein,
            gu,
            gu_up,
            gu_q,
            mq_in,
            mq_dn,
            gu_full,
            route_dev,
            static_dev,
            pf_counts,
            pf_route,
            pf_tiles,
            xh,
            xh2,
            gu_half,
            eo,
            ids,
            pos,
            tok,
            moe_w,
            moe_zero,
            attn_scratch,
            logits,
            win
        );
        let mut scratch = scratch;
        // The MTP verify-window machinery (mtp.rs): device buffers on a par with
        // the prefill arena — price them under scratch instead of leaving them
        // unaccounted.
        if let Some(m) = &self.msc {
            for b in [
                &m.cat,
                &m.cur,
                &m.normed,
                &m.xq,
                &m.q,
                &m.o,
                &m.aux,
                &m.aux2,
                &m.g,
                &m.u,
                &m.h_in,
                &m.tok,
                &m.picks,
                &m.mask_pos,
                &m.logits,
                &m.logits_rows,
                &m.h_all,
                &m.h_row,
                &m.save_k,
                &m.save_v,
            ] {
                scratch += b.bytes();
            }
        }
        Gemma4MemFigures {
            weights: w,
            mtp,
            packed,
            scratch,
            kv: self.kv_bytes(),
        }
    }

    /// Total KV-pool bytes across all layers (reported in the INFO line),
    /// including the binary16 prefill mirrors.
    pub fn kv_bytes(&self) -> usize {
        self.sessions
            .iter()
            .map(|s| {
                s.pools
                    .iter()
                    .map(|p| {
                        p.k.bytes()
                            + p.v.as_ref().map_or(0, |b| b.bytes())
                            + p.k16.bytes()
                            + p.v16.bytes()
                    })
                    .sum::<usize>()
            })
            .sum()
    }

    /// P38: session 0's pool bytes — the primary KV (slot 0 stays eager under
    /// `--kv-grow`, so this is the always-resident share).
    pub fn kv_primary_bytes(&self) -> usize {
        self.sessions
            .first()
            .map(|s| {
                s.pools
                    .iter()
                    .map(|p| {
                        p.k.bytes()
                            + p.v.as_ref().map_or(0, |b| b.bytes())
                            + p.k16.bytes()
                            + p.v16.bytes()
                    })
                    .sum::<usize>()
            })
            .unwrap_or(0)
    }

    /// P38: every session but slot 0 — the lazy/evictable share, priced on its
    /// own wire figure so per-slot KV is visible apart (qwen4's `slots` bucket
    /// analog).
    pub fn kv_slots_bytes(&self) -> usize {
        self.sessions
            .iter()
            .skip(1)
            .map(|s| {
                s.pools
                    .iter()
                    .map(|p| {
                        p.k.bytes()
                            + p.v.as_ref().map_or(0, |b| b.bytes())
                            + p.k16.bytes()
                            + p.v16.bytes()
                    })
                    .sum::<usize>()
            })
            .sum()
    }

    /// Debug breakdown for memory accounting probes (`TALUS_GEMMA4_MEMDEBUG`):
    /// per session, the SWA ring rows / global pool rows / total pool bytes.
    pub fn kv_debug(&self) -> Vec<(usize, usize, usize)> {
        self.sessions
            .iter()
            .map(|s| {
                let (mut swa_rows, mut full_rows, mut bytes) = (0, 0, 0);
                for (il, p) in s.pools.iter().enumerate() {
                    bytes += p.k.bytes()
                        + p.v.as_ref().map_or(0, |b| b.bytes())
                        + p.k16.bytes()
                        + p.v16.bytes();
                    if self.model.meta.is_full[il] {
                        full_rows = p.rows;
                    } else {
                        swa_rows = p.rows;
                    }
                }
                (swa_rows, full_rows, bytes)
            })
            .collect()
    }

    /// Host logits of the most recent emitted step (`[n_vocab]`).
    pub fn last_logits(&self) -> Vec<f32> {
        self.sc.logits_host.clone()
    }

    // ---- MTP speculative decoding (P1) ------------------------------------

    /// Drafter loaded and a positive draft count configured.
    pub fn mtp_ready(&self) -> bool {
        self.mtp.is_some() && self.opts.mtp_drafts > 0 && self.msc.is_some()
    }

    /// P25b: draft budget for an explicit session (slot geometry caps the
    /// room below `opts.max_ctx`).
    pub fn mtp_budget_for(&self, sess: usize) -> usize {
        let cap = self
            .msc
            .as_ref()
            .map_or(0, |m| m.max_rows.saturating_sub(1));
        let n_seen = self.sessions[sess].n_seen;
        let room = self.sessions[sess]
            .pools
            .iter()
            .map(|p| p.rows.saturating_sub(n_seen + 1))
            .min()
            .unwrap_or(0);
        self.opts.mtp_drafts.min(cap).min(room)
    }

    /// Drafts for the next round, clamped by the remaining context and the
    /// scratch's row capacity.
    pub fn mtp_draft_budget(&self) -> usize {
        let cap = self
            .msc
            .as_ref()
            .map_or(0, |m| m.max_rows.saturating_sub(1));
        let room = self
            .opts
            .max_ctx
            .saturating_sub(self.sessions[self.cur].n_seen + 1);
        self.opts.mtp_drafts.min(cap).min(room)
    }

    /// Seeds the drafter with `(tok, h_row)` at rope position `n_seen` and
    /// runs `n` chained draft steps; returns the drafted token ids.  The
    /// seed token sits at logical position `n_seen` (uncommitted), so the
    /// attention mask bound is `n_seen - 1` — every committed key, no stale
    /// verify tail (the drafter writes no KV of its own).
    pub fn mtp_start_round(&mut self, tok: i32, n: usize) -> Result<Vec<i32>> {
        let msc = self
            .msc
            .as_ref()
            .ok_or_else(|| invalid("mtp scratch missing"))?;
        let h = self.model.meta.n_embd;
        // Chain hidden ← seed hidden (post-norm row of the last committed token).
        hip_d2d(
            msc.h_in.as_mut_ptr(),
            msc.h_row.as_mut_ptr() as *const c_void,
            h * 4,
        )?;
        let tok_dev = msc.tok.as_mut_ptr();
        hip_h2d(tok_dev, by_i32(&[tok]))?;
        let pos0 = self.sessions[self.cur].n_seen as i32;
        // Rope position for the draft Q (fused norm+rope reads `sc.pos`).
        self.sc.pos_host[0] = pos0;
        hip_h2d(self.sc.pos.as_mut_ptr(), by_i32(&self.sc.pos_host[..1]))?;
        // Mask bound: committed keys only.
        let mask: i32 = pos0.wrapping_sub(1);
        hip_h2d(msc.mask_pos.as_mut_ptr(), by_i32(&[mask]))?;
        let rope_adv = self.rope_adv_enabled();
        for k in 0..n {
            if rope_adv && k > 0 {
                self.sc.pos_host[0] = pos0 + k as i32;
                hip_h2d(self.sc.pos.as_mut_ptr(), by_i32(&self.sc.pos_host[..1]))?;
            }
            self.mtp_step(k)?;
            self.mtp_step_greedy(k)?;
        }
        let mut out = vec![0i32; n];
        hip_d2h(by_i32_mut(&mut out), msc.picks.as_mut_ptr())?;
        Ok(out)
    }

    /// One assistant-block pass: embed `tok` → pre_proj → 4 blocks (shared-KV
    /// attention against the target pools) → own head.  The logits row lands in
    /// `msc.logits.dev`; the token choice and chain continuation are the tail's
    /// job ([`Gemma4Engine::mtp_step_greedy`] or [`Gemma4Engine::mtp_step_token`]).
    fn mtp_step(&self, _k: usize) -> Result<()> {
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| invalid("mtp weights missing"))?;
        let msc = self
            .msc
            .as_ref()
            .ok_or_else(|| invalid("mtp scratch missing"))?;
        let meta = &self.model.meta;
        let h = meta.n_embd;

        // x = target embedding table (√h-prescaled Q8_0) → cat[0..h]; h_in → cat[h..2h].
        self.call(|c, s| unsafe {
            (self.tk.tk_embed_q8_0)(
                c,
                self.model.token_embd.dev,
                msc.tok.as_mut_ptr() as *const i32,
                msc.cat.as_mut_ptr() as *mut f32,
                h as i32,
                1,
                s,
            )
        })?;
        hip_d2d(
            unsafe { msc.cat.offset_f32(h) },
            msc.h_in.as_mut_ptr() as *const c_void,
            h * 4,
        )?;
        self.quantize(
            msc.cat.as_mut_ptr() as *const f32,
            msc.xq.as_mut_ptr(),
            2 * h,
            1,
        )?;
        self.project(
            &mtp.pre_proj,
            msc.xq.as_mut_ptr() as *const c_void,
            msc.cur.as_mut_ptr(),
            1,
        )?;

        for b in &mtp.blocks {
            let src = mtp.pool_layer(b, meta);
            let hd = b.head_dim;
            // Q: norm → project → fused per-head q-norm + rope at pos0.
            self.rms_norm_to(
                msc.normed.as_mut_ptr(),
                msc.cur.as_mut_ptr(),
                &b.attn_norm,
                1,
                MTP_HIDDEN,
            )?;
            self.quantize(
                msc.normed.as_mut_ptr() as *const f32,
                msc.xq.as_mut_ptr(),
                MTP_HIDDEN,
                1,
            )?;
            self.project(
                &b.q,
                msc.xq.as_mut_ptr() as *const c_void,
                msc.q.as_mut_ptr(),
                1,
            )?;
            self.head_norm_rope(msc.q.as_mut_ptr(), &b.q_norm, MTP_N_HEAD, hd, MTP_N_HEAD)?;

            // Attention against the shared target pool.  Geometry matches the
            // source layer exactly (16 Q heads, same n_kv/head_dim), so the
            // stock decode kernel serves it; scale 1.0 like every gemma4 layer.
            let p = &self.sessions[self.cur].pools[src];
            let n_kv = meta.n_head_kv(src);
            let window = if b.full { 0 } else { meta.swa_window };
            self.call(|c, s| unsafe {
                (self
                    .tk
                    .tk_gemma4_attn_decode
                    .expect("gemma4 attn kernels missing: rebuild libtalus_kernels"))(
                    c,
                    msc.q.as_mut_ptr() as *const f32,
                    p.k.as_mut_ptr(),
                    p.v.as_ref().expect("v pool").as_mut_ptr(),
                    msc.o.as_mut_ptr() as *mut f32,
                    self.sc.attn_scratch.as_mut_ptr() as *mut f32,
                    1,
                    MTP_N_HEAD as i32,
                    n_kv as i32,
                    hd as i32,
                    p.rows as i32,
                    window,
                    // Absolute stored count (ring-wrap-correct mask; the
                    // kernel's X/D form needs the uncapped total).
                    p.stored as i32,
                    1.0,
                    msc.mask_pos.as_mut_ptr() as *const i32,
                    s,
                )
            })?;

            // O-proj → post-attn norm → residual (alpha 1: no γ folding here).
            self.quantize(
                msc.o.as_mut_ptr() as *const f32,
                msc.xq.as_mut_ptr(),
                MTP_N_HEAD * hd,
                1,
            )?;
            self.project(
                &b.o,
                msc.xq.as_mut_ptr() as *const c_void,
                msc.aux.as_mut_ptr(),
                1,
            )?;
            self.rms_norm(
                msc.aux.as_mut_ptr(),
                Some(&b.post_attention_norm),
                1,
                MTP_HIDDEN,
            )?;
            self.axpy(msc.cur.as_mut_ptr(), msc.aux.as_mut_ptr(), 1.0, MTP_HIDDEN)?;

            // GEGLU FFN: gelu-tanh on the gate product times the up product
            // (ggml's LLM_FFN_GELU == the engine's `gelu_mul`), then down.
            self.rms_norm_to(
                msc.normed.as_mut_ptr(),
                msc.cur.as_mut_ptr(),
                &b.ffn_norm,
                1,
                MTP_HIDDEN,
            )?;
            self.quantize(
                msc.normed.as_mut_ptr() as *const f32,
                msc.xq.as_mut_ptr(),
                MTP_HIDDEN,
                1,
            )?;
            self.project(
                &b.gate,
                msc.xq.as_mut_ptr() as *const c_void,
                msc.g.as_mut_ptr(),
                1,
            )?;
            self.project(
                &b.up,
                msc.xq.as_mut_ptr() as *const c_void,
                msc.u.as_mut_ptr(),
                1,
            )?;
            self.gelu_mul(
                msc.g.as_mut_ptr(),
                msc.u.as_mut_ptr() as *const c_void,
                b.ffn,
            )?;
            self.quantize(
                msc.g.as_mut_ptr() as *const f32,
                msc.xq.as_mut_ptr(),
                b.ffn,
                1,
            )?;
            self.project(
                &b.down,
                msc.xq.as_mut_ptr() as *const c_void,
                msc.aux2.as_mut_ptr(),
                1,
            )?;
            self.rms_norm(msc.aux2.as_mut_ptr(), Some(&b.post_ffw_norm), 1, MTP_HIDDEN)?;
            self.axpy(msc.cur.as_mut_ptr(), msc.aux2.as_mut_ptr(), 1.0, MTP_HIDDEN)?;

            // layer_output_scale: cur += (s-1)·cur (the engine's alias trick).
            if b.out_scale != 1.0 {
                self.axpy(
                    msc.cur.as_mut_ptr(),
                    msc.cur.as_mut_ptr(),
                    b.out_scale - 1.0,
                    MTP_HIDDEN,
                )?;
            }
        }

        // Final norm → own head: the logits row lands in `msc.logits.dev`; the
        // token choice is the tail's job (greedy argmax or host-drawn sample).
        self.rms_norm(msc.cur.as_mut_ptr(), Some(&mtp.output_norm), 1, MTP_HIDDEN)?;
        self.quantize(
            msc.cur.as_mut_ptr() as *const f32,
            msc.xq.as_mut_ptr(),
            MTP_HIDDEN,
            1,
        )?;
        self.project(
            &mtp.head,
            msc.xq.as_mut_ptr() as *const c_void,
            msc.logits.as_mut_ptr(),
            1,
        )?;
        Ok(())
    }

    /// Greedy tail of one draft step: device argmax into `picks[k]` (ties to
    /// the lowest id, like the host sampler), chain it, post_project.
    fn mtp_step_greedy(&self, k: usize) -> Result<()> {
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| invalid("mtp weights missing"))?;
        let msc = self
            .msc
            .as_ref()
            .ok_or_else(|| invalid("mtp scratch missing"))?;
        let vocab = self.model.meta.n_vocab as i32;
        self.call(|c, s| unsafe {
            (self.tk.tk_argmax_rows)(
                c,
                msc.logits.as_mut_ptr() as *const f32,
                1,
                vocab,
                (msc.picks.as_mut_ptr() as *mut i32).add(k),
                s,
            )
        })?;
        // The next step embeds THIS step's draft (reference: `batch.add(id,
        // pos0)` with the just-drafted id) — not the round's seed token.
        unsafe {
            hip_d2d(
                msc.tok.as_mut_ptr(),
                (msc.picks.as_mut_ptr() as *const i32).add(k) as *const c_void,
                4,
            )?
        };
        self.project(
            &mtp.post_proj,
            msc.xq.as_mut_ptr() as *const c_void,
            msc.h_in.as_mut_ptr(),
            1,
        )?;
        Ok(())
    }

    /// Sampled tail of one draft step: write the host-drawn token into the
    /// chain input and post_project (the drafter's own head produced the
    /// logits; the choice came from [`Gemma4Engine::mtp_start_round_sampled`]).
    fn mtp_step_token(&self, tok_id: i32) -> Result<()> {
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| invalid("mtp weights missing"))?;
        let msc = self
            .msc
            .as_ref()
            .ok_or_else(|| invalid("mtp scratch missing"))?;
        hip_h2d(msc.tok.as_mut_ptr(), by_i32(&[tok_id]))?;
        self.project(
            &mtp.post_proj,
            msc.xq.as_mut_ptr() as *const c_void,
            msc.h_in.as_mut_ptr(),
            1,
        )?;
        Ok(())
    }

    /// Seeds the drafter like [`Gemma4Engine::mtp_start_round`] but draws each
    /// chained token on the host: after every step the raw head logits row is
    /// copied to `row_out` and `draw(k, row)` returns the token to chain (the
    /// caller builds q from the row and draws from it, so the reported q and
    /// the emitted draft agree exactly — the invariant exact speculative
    /// sampling needs).  Returns the drafted ids.
    pub fn mtp_start_round_sampled(
        &mut self,
        tok: i32,
        n: usize,
        draw: &mut dyn FnMut(usize, &mut [f32]) -> i32,
    ) -> Result<Vec<i32>> {
        let msc = self
            .msc
            .as_ref()
            .ok_or_else(|| invalid("mtp scratch missing"))?;
        let h = self.model.meta.n_embd;
        // Same seed block as the greedy round: chain hidden ← last committed
        // post-norm row, seed token at rope position `n_seen`, mask bound to
        // committed keys only.
        hip_d2d(
            msc.h_in.as_mut_ptr(),
            msc.h_row.as_mut_ptr() as *const c_void,
            h * 4,
        )?;
        let tok_dev = msc.tok.as_mut_ptr();
        hip_h2d(tok_dev, by_i32(&[tok]))?;
        let pos0 = self.sessions[self.cur].n_seen as i32;
        self.sc.pos_host[0] = pos0;
        hip_h2d(self.sc.pos.as_mut_ptr(), by_i32(&self.sc.pos_host[..1]))?;
        let mask: i32 = pos0.wrapping_sub(1);
        hip_h2d(msc.mask_pos.as_mut_ptr(), by_i32(&[mask]))?;

        let vocab = self.model.meta.n_vocab;
        if self.mtp_row.len() < vocab {
            self.mtp_row.resize(vocab, 0.0);
        }
        let logits_dev = msc.logits.as_mut_ptr() as *const c_void;
        // Device post-pass parity with `mtp_verify`: cap+rescale the head row
        // on-device before its D2H so the draw callback must NOT re-cap.
        let dev_cap = self.dev_cap_enabled();
        // TALUS_GEMMA4_SPEC_TIME: per-phase wall ms for the sampled draft chain
        // (fwd = drafter forward, d2h = head-row copy, draw = host q build +
        // draw callback, seed = h2d + post_proj tail).  Debug-only accounting.
        let spec_time = std::env::var_os("TALUS_GEMMA4_SPEC_TIME").is_some();
        let (mut ms_fwd, mut ms_d2h, mut ms_draw, mut ms_seed) = (0f64, 0f64, 0f64, 0f64);
        let mut out = Vec::with_capacity(n);
        let rope_adv = self.rope_adv_enabled();
        for k in 0..n {
            if rope_adv && k > 0 {
                self.sc.pos_host[0] = pos0 + k as i32;
                hip_h2d(self.sc.pos.as_mut_ptr(), by_i32(&self.sc.pos_host[..1]))?;
            }
            if spec_time {
                let t = std::time::Instant::now();
                self.mtp_step(k)?;
                ms_fwd += t.elapsed().as_secs_f64() * 1e3;
            } else {
                self.mtp_step(k)?;
            }
            if dev_cap {
                // Drafter head rows are already at sampling scale (no √h
                // prescale) — cap only, inv_embd = 1.0.
                self.softcap_rows_dev(logits_dev as *mut f32, vocab as i64, 1.0)?;
            }
            let row = &mut self.mtp_row[..vocab];
            if spec_time {
                let t = std::time::Instant::now();
                hip_d2h(by_f32_mut(row), logits_dev)?;
                ms_d2h += t.elapsed().as_secs_f64() * 1e3;
            } else {
                hip_d2h(by_f32_mut(row), logits_dev)?;
            }
            if spec_time {
                let t = std::time::Instant::now();
                let tok = draw(k, row);
                ms_draw += t.elapsed().as_secs_f64() * 1e3;
                let t2 = std::time::Instant::now();
                self.mtp_step_token(tok)?;
                ms_seed += t2.elapsed().as_secs_f64() * 1e3;
                out.push(tok);
            } else {
                let tok = draw(k, row);
                self.mtp_step_token(tok)?;
                out.push(tok);
            }
        }
        if spec_time {
            eprintln!(
                "gemma4-spec-time draft n {n} fwd {:.3} d2h {:.3} draw {:.3} seedtail {:.3}",
                ms_fwd, ms_d2h, ms_draw, ms_seed
            );
        }
        Ok(out)
    }

    /// Runs the target over the verify window `[seed, drafts...]`, capturing
    /// per-row hidden rows and device picks.  Returns the picks (one argmax
    /// per row) and — when `want_rows` — the raw `[t × n_vocab]` logits block
    /// copied to the host (exact speculative sampling judges each draft
    /// against the target's full distribution, not its argmax).  KV state is
    /// left as-written; [`Gemma4Engine::mtp_commit`] rolls it back to the
    /// accepted prefix.
    pub fn mtp_verify(&mut self, tokens: &[i32], want_rows: bool) -> Result<(Vec<i32>, Vec<f32>)> {
        let t = tokens.len();
        {
            let msc = self
                .msc
                .as_ref()
                .ok_or_else(|| invalid("mtp scratch missing"))?;
            if t < 2 || t > msc.max_rows {
                return Err(invalid(format!(
                    "gemma4 mtp: verify window {t} outside [2, {}]",
                    msc.max_rows
                )));
            }
        }
        // GEMMA_MERGE_CHONK P0 #2: grow global pools BEFORE saving wrap regions so
        // `mtp_save_regions` and `mtp_commit` always share identical row geometry.
        self.ensure_pool_rows_for(self.cur, t)?;
        // TALUS_GEMMA4_SPEC_TIME: verify phase split (save = KV save-area
        // d2d, fwd = the capture forward, d2h = picks + [t x vocab] rows).
        let spec_time = std::env::var_os("TALUS_GEMMA4_SPEC_TIME").is_some();
        let mut ms_fwd = 0f64;
        let mut ms_d2h = 0f64;
        if spec_time {
            let t0 = std::time::Instant::now();
            self.mtp_save_regions(t)?;
            eprintln!(
                "gemma4-spec-time verify save {:.3}",
                t0.elapsed().as_secs_f64() * 1e3
            );
        } else {
            self.mtp_save_regions(t)?;
        }
        self.mtp_verify_base = self.sessions[self.cur].n_seen;
        self.mtp_verify_rows = t;
        if spec_time {
            let t0 = std::time::Instant::now();
            self.capture_all = true;
            let r = self.forward(tokens, true);
            ms_fwd += t0.elapsed().as_secs_f64() * 1e3;
            self.capture_all = false;
            r?;
        } else {
            self.capture_all = true;
            let r = self.forward(tokens, true);
            self.capture_all = false;
            r?;
        }
        let picks_dev = self
            .msc
            .as_ref()
            .ok_or_else(|| invalid("mtp scratch gone"))?
            .picks
            .as_mut_ptr();
        let mut picks = vec![0i32; t];
        if spec_time {
            let t0 = std::time::Instant::now();
            hip_d2h(by_i32_mut(&mut picks), picks_dev)?;
            ms_d2h += t0.elapsed().as_secs_f64() * 1e3;
        } else {
            hip_d2h(by_i32_mut(&mut picks), picks_dev)?;
        }
        let mut rows = Vec::new();
        if want_rows {
            // The verify forward already produced the [t × n_vocab] block in
            // `logits_rows`; exact speculative sampling needs every row's full
            // distribution, so copy it to the host (t ≤ max_rows).
            let (v, logits_rows_dev) = {
                let msc = self
                    .msc
                    .as_ref()
                    .ok_or_else(|| invalid("mtp scratch gone"))?;
                (
                    self.model.meta.n_vocab,
                    msc.logits_rows.as_mut_ptr() as *const c_void,
                )
            };
            rows.resize(t * v, 0.0);
            // Device post-pass (opt-in): EMBD rescale + softcap on-device before
            // the copy; consumers then see sampling-scale AND softcapped logits
            // and must not re-cap (serve passes cap 0 to its decide when
            // `dev_cap_enabled()`).  Without it the host does both below.
            let dev_cap = want_rows && self.dev_cap_enabled();
            // Parity probe (debug-only): grab row 0's RAW logits BEFORE the
            // in-place kernel overwrites them, then compare the host-computed
            // sequence bitwise against the device-capped row after the D2H.
            let mut parity_raw: Option<Vec<f32>> = None;
            if dev_cap && std::env::var_os("TALUS_GEMMA4_DEV_CAP_PARITY").is_some() {
                let mut raw0 = vec![0.0f32; v];
                hip_d2h(by_f32_mut(&mut raw0), logits_rows_dev)?;
                parity_raw = Some(raw0);
            }
            if dev_cap {
                // Verify rows come from the tied head — they carry the √h
                // prescale, so undo it in the same pass.
                let inv = 1.0f32 / EMBD_SCALE;
                self.softcap_rows_dev(logits_rows_dev as *mut f32, (t * v) as i64, inv)?;
            }
            if spec_time {
                let t0 = std::time::Instant::now();
                hip_d2h(by_f32_mut(&mut rows), logits_rows_dev)?;
                ms_d2h += t0.elapsed().as_secs_f64() * 1e3;
            } else {
                hip_d2h(by_f32_mut(&mut rows), logits_rows_dev)?;
            }
            // The tied head's table is √h-prescaled (EMBD_SCALE); the plain
            // single-row path undoes that before host sampling — the capture
            // rows need the same division or softcap saturates the whole row
            // (device argmax picks are scale-invariant, so greedy never
            // noticed).  Consumers of `rows` see sampling-scale logits.
            if let Some(mut raw0) = parity_raw.take() {
                let inv = 1.0f32 / EMBD_SCALE;
                for x in raw0.iter_mut() {
                    *x *= inv;
                }
                let cap = self.model.meta.logit_softcap;
                if cap > 0.0 {
                    let invc = 1.0f32 / cap;
                    for x in raw0.iter_mut() {
                        *x = cap * (*x * invc).tanh();
                    }
                }
                let mut mism = 0usize;
                let mut max_rel = 0.0f32;
                for (i, (a, b)) in raw0.iter().zip(rows[..v].iter()).enumerate() {
                    if a.to_bits() != b.to_bits() {
                        mism += 1;
                        let d = (a - b).abs() / a.abs().max(b.abs()).max(1e-30);
                        if d > max_rel {
                            max_rel = d;
                        }
                        if mism <= 3 {
                            eprintln!("gemma4-devcap-parity i {i} host {a:?} dev {b:?}");
                        }
                    }
                }
                eprintln!(
                    "gemma4-devcap-parity row0 n {v} mismatches {mism} max_rel {max_rel:.3e}"
                );
            } else if !dev_cap {
                let inv = 1.0 / EMBD_SCALE;
                for x in rows.iter_mut() {
                    *x *= inv;
                }
            }
        }
        if spec_time {
            eprintln!(
                "gemma4-spec-time verify t {t} fwd {:.3} d2h {:.3}",
                ms_fwd, ms_d2h
            );
        }
        Ok((picks, rows))
    }

    /// Per-pool physical rows a verify of `t` rows would write past the
    /// commit point.  Only rings that actually wrap during the write can
    /// clobber committed entries (`next + t > rows`); the rest keep their
    /// stale tail masked by the kernels' causal/window filters.  Saved in
    /// region-logical order (seg1 then wrapped seg2), matching `store_kv`.
    fn mtp_save_regions(&mut self, t: usize) -> Result<()> {
        let msc = self
            .msc
            .as_ref()
            .ok_or_else(|| invalid("mtp scratch missing"))?;
        let mut off_k = 0usize;
        let mut off_v = 0usize;
        for (il, p) in self.sessions[self.cur].pools.iter().enumerate() {
            let k_rb = self.kv_row_bytes(il, false);
            let v_rb = self.kv_row_bytes(il, true);
            if p.next + t <= p.rows {
                continue; // no wrap: nothing committed can be clobbered
            }
            let seg1 = (p.rows - p.next).min(t);
            let seg2 = t - seg1;
            let kd = msc.save_k.as_mut_ptr() as *mut u8;
            let vd = msc.save_v.as_mut_ptr() as *mut u8;
            let kp = p.k.as_mut_ptr() as *const u8;
            let vp = p.v.as_ref().expect("v pool").as_mut_ptr() as *const u8;
            unsafe {
                hip_d2d(
                    kd.add(off_k) as *mut c_void,
                    kp.add(p.next * k_rb) as *const c_void,
                    seg1 * k_rb,
                )?;
                if seg2 > 0 {
                    hip_d2d(
                        kd.add(off_k + seg1 * k_rb) as *mut c_void,
                        kp as *const c_void,
                        seg2 * k_rb,
                    )?;
                }
                hip_d2d(
                    vd.add(off_v) as *mut c_void,
                    vp.add(p.next * v_rb) as *const c_void,
                    seg1 * v_rb,
                )?;
                if seg2 > 0 {
                    hip_d2d(
                        vd.add(off_v + seg1 * v_rb) as *mut c_void,
                        vp as *const c_void,
                        seg2 * v_rb,
                    )?;
                }
            }
            off_k += t * k_rb;
            off_v += t * v_rb;
        }
        Ok(())
    }

    /// Commits a verify round: `accepted` drafts (plus the seed) stay; the
    /// speculative tail is restored from the save area, every pool cursor and
    /// `n_seen` rewind to the committed count, and the seed hidden for the
    /// next round becomes row `accepted` of the captured hidden rows.
    pub fn mtp_commit(&mut self, accepted: usize) -> Result<()> {
        let meta = &self.model.meta;
        let h = meta.n_embd;
        let t_all = self.mtp_verify_rows;
        let base = self.mtp_verify_base;
        if accepted > t_all.saturating_sub(1) {
            return Err(invalid(format!(
                "gemma4 mtp: commit {accepted} > window {}",
                t_all - 1
            )));
        }
        // Raw pointers out of the scratch so the pool loops below can borrow
        // freely; the save area holds, per wrapping pool, the full region
        // [next0, next0+t_all) mod rows in logical order (seg1 then wrap).
        let (save_k, save_v, h_all, h_row) = {
            let m = self
                .msc
                .as_ref()
                .ok_or_else(|| invalid("mtp scratch missing"))?;
            (
                m.save_k.as_mut_ptr(),
                m.save_v.as_mut_ptr(),
                m.h_all.as_mut_ptr(),
                m.h_row.as_mut_ptr(),
            )
        };
        // Restore committed rows clobbered by the speculative tail.  The
        // wrap test mirrors `mtp_save_regions` exactly (`next0 = base % rows`).
        let mut off_k = 0usize;
        let mut off_v = 0usize;
        for (il, p) in self.sessions[self.cur].pools.iter().enumerate() {
            let k_rb = self.kv_row_bytes(il, false);
            let v_rb = self.kv_row_bytes(il, true);
            let next0 = base % p.rows;
            if next0 + t_all <= p.rows {
                continue; // never saved for this pool — offsets do not advance
            }
            let kp = p.k.as_mut_ptr() as *mut u8;
            let vp = p.v.as_ref().expect("v pool").as_mut_ptr() as *mut u8;
            for j in accepted + 1..t_all {
                let phys = (next0 + j) % p.rows;
                unsafe {
                    hip_d2d(
                        kp.add(phys * k_rb) as *mut c_void,
                        (save_k as *mut u8).add(off_k + j * k_rb) as *const c_void,
                        k_rb,
                    )?;
                    hip_d2d(
                        vp.add(phys * v_rb) as *mut c_void,
                        (save_v as *mut u8).add(off_v + j * v_rb) as *const c_void,
                        v_rb,
                    )?;
                }
            }
            off_k += t_all * k_rb;
            off_v += t_all * v_rb;
        }
        // Rewind cursors + logical count + FP16 mirror frontier (GEMMA_MERGE_CHONK P0 #3).
        let c = base + accepted + 1;
        for p in self.sessions[self.cur].pools.iter_mut() {
            let wrapped = (base % p.rows) + t_all > p.rows;
            p.next = c % p.rows;
            p.stored = c;
            p.mirror_upto = if wrapped { 0 } else { p.mirror_upto.min(c) };
        }
        self.sessions[self.cur].n_seen = c;
        // Next round's seed hidden: the last committed row.
        unsafe {
            hip_d2d(
                h_row,
                (h_all as *const f32).add(accepted * h) as *const c_void,
                h * 4,
            )?;
        }
        Ok(())
    }

    /// Runs one already-sized chunk and returns its last-token logits;
    /// `serve` uses it to emit per-chunk `PP` progress.
    pub fn prefill_chunk(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        self.forward(tokens, true)?;
        Ok(self.sc.logits_host.clone())
    }

    /// Runs one already-sized prefill chunk on the active session with optional `emit_logits`
    /// (`false` skips the tied lm_head GEMM and D2H copy on intermediate chunks) and time-adaptive
    /// intra-chunk layer yielding driven by [`talus_sched::LayerYieldPlanner`].
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_chunk_ex_yield(
        &mut self,
        tokens: &[i32],
        emit_logits: bool,
        yield_planner: &mut talus_sched::LayerYieldPlanner,
        has_active_decoders: bool,
        decode_share: f64,
        on_yield: &mut dyn FnMut(&mut Gemma4Engine, &Gemma4YieldGpuTimer) -> Result<(f64, bool)>,
    ) -> Result<Gemma4PrefillOutcome> {
        let outcome = self.forward_yield(
            tokens,
            emit_logits,
            yield_planner,
            has_active_decoders,
            decode_share,
            on_yield,
        )?;
        if !emit_logits {
            // Sync at chunk boundary so `BPP` progress/tok/s reflects actual GPU completion
            // and Fair RR slot switching never misattributes GPU time.
            unsafe {
                let _ = hip_sys::hipStreamSynchronize(self.stream as hip_sys::hipStream_t);
            }
        }
        Ok(outcome)
    }

    fn ensure_yield_resources(&mut self, save_bytes: usize) -> Result<()> {
        if self.yield_events.is_none() {
            let mut s: hip_sys::hipEvent_t = std::ptr::null_mut();
            let mut e: hip_sys::hipEvent_t = std::ptr::null_mut();
            let mut d: hip_sys::hipEvent_t = std::ptr::null_mut();
            let ok = unsafe {
                hip_sys::hipEventCreate(&mut s) == hip_sys::hipSuccess
                    && hip_sys::hipEventCreate(&mut e) == hip_sys::hipSuccess
                    && hip_sys::hipEventCreate(&mut d) == hip_sys::hipSuccess
            };
            if !ok {
                for ev in [s, e, d] {
                    if !ev.is_null() {
                        unsafe {
                            let _ = hip_sys::hipEventDestroy(ev);
                        }
                    }
                }
                return Err(CoreError::KernelError {
                    code: -1,
                    message: "gemma4: hipEventCreate failed for layer yield".into(),
                });
            }
            self.yield_events = Some(Gemma4YieldEvents {
                start: s,
                end: e,
                dec: d,
            });
        }
        if self
            .yield_stream_save
            .as_ref()
            .is_none_or(|b| b.bytes() < save_bytes)
        {
            self.yield_stream_save = Some(DevBuf::alloc(save_bytes)?);
        }
        Ok(())
    }

    fn alloc_pools(
        meta: &Gemma4Meta,
        max_ctx: usize,
        ring: usize,
        init_rows: usize,
        lazy: bool,
        growth_cap: usize,
        kv_format: Option<talus_core_api::KvFormat>,
    ) -> Result<Vec<KvPools>> {
        let (hd_s, kv_s) = (meta.head_dim(0), meta.n_head_kv(0));
        let (hd_f, kv_f) = (meta.head_dim(29), meta.n_head_kv(29));
        meta.is_full
            .iter()
            .map(|&full| {
                let cap = if full && growth_cap > 0 {
                    growth_cap
                } else {
                    usize::MAX
                };
                let rows = if full {
                    init_rows.min(max_ctx).min(cap)
                } else {
                    ring
                };
                let (k_rb, v_rb, need_mirror) = match kv_format {
                    Some(fmt) => {
                        let lf = if full {
                            fmt
                        } else {
                            talus_core_api::KvFormat::F16
                        };
                        let (n_kv, hd) = if full { (kv_f, hd_f) } else { (kv_s, hd_s) };
                        (
                            n_kv * lf.inline_row_bytes(hd, false),
                            n_kv * lf.inline_row_bytes(hd, true),
                            false,
                        )
                    }
                    None => {
                        let rb = if full {
                            kv_f * hd_f * 4
                        } else {
                            kv_s * hd_s * 4
                        };
                        (rb, rb, true)
                    }
                };
                let grow_max = if full { max_ctx.min(cap) } else { rows };
                // P38: lazy sessions keep the geometry and stub out the buffers.
                let (k, v, k16, v16) = if lazy {
                    (
                        DevBuf::empty(),
                        DevBuf::empty(),
                        DevBuf::empty(),
                        DevBuf::empty(),
                    )
                } else if need_mirror {
                    (
                        DevBuf::alloc(rows * k_rb)?,
                        DevBuf::alloc(rows * v_rb)?,
                        DevBuf::alloc(rows * k_rb / 2)?,
                        DevBuf::alloc(rows * v_rb / 2)?,
                    )
                } else {
                    (
                        DevBuf::alloc(rows * k_rb)?,
                        DevBuf::alloc(rows * v_rb)?,
                        DevBuf::empty(),
                        DevBuf::empty(),
                    )
                };
                let v = Some(v);
                Ok(KvPools {
                    k,
                    v,
                    k16,
                    v16,
                    mirror_upto: 0,
                    rows,
                    grow_max,
                    next: 0,
                    stored: 0,
                })
            })
            .collect()
    }

    /// Grows the active session's global-layer KV pools so `add` more rows fit
    /// without a wrap (`stored + add <= rows`).
    fn ensure_pool_rows(&mut self, add: usize) -> Result<()> {
        self.ensure_pool_rows_for(self.cur, add)
    }

    /// Grows session `sess`'s global-layer KV pools so `add` more rows fit
    /// without a wrap (`stored + add <= rows`).  Doubling keeps the amortised
    /// copy cost O(1) and the copied prefix is exactly the committed rows, so
    /// every kernel-visible byte is unchanged (bitwise by construction).  SWA
    /// rings never grow (and wrap circularly by design); exceeding a global
    /// layer's `grow_max` returns a `KV pool full` error rather than silently
    /// Grows global KV pools failure-atomically (GEMMA_MERGE_CHONK P1 #5):
    /// validates fit and allocates/copies all replacement buffers before committing
    /// any pool pointer or metadata, preserving existing state on error.
    fn ensure_pool_rows_for(&mut self, sess: usize, add: usize) -> Result<()> {
        let mut need_rows = 0usize;
        let mut copy_rows = 0usize;
        for (il, p) in self.sessions[sess].pools.iter().enumerate() {
            if !self.model.meta.is_full[il] {
                continue;
            }
            if p.stored + add > p.rows {
                check_global_pool_fit(sess, p.stored, add, p.grow_max)?;
                if p.rows < p.grow_max {
                    need_rows = need_rows.max(p.stored + add);
                    copy_rows = copy_rows.max(p.stored.min(p.rows));
                }
            }
        }
        if need_rows == 0 {
            self.kv_ledger.touch(sess);
            return Ok(());
        }
        let mut busy = vec![false; self.sessions.len()];
        busy[sess] = true;
        let out = {
            let mut backend = Gemma4KvBackend {
                sessions: &mut self.sessions,
                meta: &self.model.meta,
                kv_format: self.opts.kv_format,
            };
            self.kv_ledger.ensure_capacity(
                &mut backend,
                sess,
                need_rows,
                copy_rows,
                &busy,
                |_, _| {},
            )?
        };
        if out.resized || !out.evicted.is_empty() {
            self.mem_dirty = true;
        }
        if out.resized {
            eprintln!(
                "gemma4: session {sess} KV pool grown to {} rows ({} MiB)",
                out.new_cap,
                Self::kv_mib_for(self, sess)
            );
        }
        Ok(())
    }

    /// Nominal KV-pool MiB across session `sess`'s pools.
    fn kv_mib_for(engine: &Self, sess: usize) -> usize {
        engine.sessions[sess]
            .pools
            .iter()
            .map(|p| {
                p.k.bytes() + p.v.as_ref().map_or(0, |b| b.bytes()) + p.k16.bytes() + p.v16.bytes()
            })
            .sum::<usize>()
            >> 20
    }

    fn alloc_scratch(meta: &Gemma4Meta, lib: &LibTalusKernels, ring: usize) -> Result<Scratch> {
        let t = ring;
        let h = meta.n_embd;
        let ne = meta.n_experts;
        let e = K_TOP_K;
        let f = meta.n_ffn_expert;
        let row = |n: usize| n * 4;
        let sc = Scratch {
            stream: DevBuf::alloc(row(t * h))?,
            normed: DevBuf::alloc(row(t * h))?,
            q: DevBuf::alloc(row(t * Q_HEADS * 512))?,
            k: DevBuf::alloc(row(t * 16 * 512))?,
            v: DevBuf::alloc(row(t * 8 * 256))?,
            // P30: widest per-token QKV slab row across both layer kinds
            // (SWA q+k+v at hd_s; global q+k at hd_f — no v segment).
            qkv: DevBuf::alloc(row(t
                * (Q_HEADS * meta.head_dim(29)
                    + 2 * meta.n_head_kv(29) * meta.head_dim(29))))?,
            // Attention output is [t, n_head·head_dim] — 8192 floats/token on
            // the global layers (16×512), 4096 on SWA (16×256) — NOT n_embd.
            // Sizing this by `h` overflowed every prefill past the allocation;
            // small chunks landed the overflow in adjacent mapped scratch
            // (silent), but chunk ≥512 crossed into unmapped VA and page-
            // faulted the queue (HSA_STATUS_ERROR_MEMORY_FAULT in
            // gemma4_prefill_kernel).  Same extent as `q`.
            o: DevBuf::alloc(row(t * Q_HEADS * 512))?,
            aux: DevBuf::alloc(row(t * h))?,
            aux2: DevBuf::alloc(row(t * h))?,
            xq: DevBuf::alloc(
                q8_1_bytes(h, t) + q8_1_bytes(2112, t) + q8_1_bytes(8192, t) + row(h * t) * 2,
            )?,
            router: DevBuf::alloc(row(t * ne))?,
            router_host: vec![0f32; t * ne],
            ein: DevBuf::alloc(row(t * h))?,
            gu: DevBuf::alloc(row(t * e * f))?,
            gu_up: DevBuf::alloc(row(t * e * f))?,
            gu_q: DevBuf::alloc(q8_1_bytes(f, e) * t)?,
            mq_in: DevBuf::alloc(unsafe { (lib.tk_q36_mmq_q8_bytes)((t * e) as i64, h as i64) })?,
            mq_dn: DevBuf::alloc(unsafe { (lib.tk_q36_mmq_q8_bytes)((t * e) as i64, f as i64) })?,
            gu_full: DevBuf::alloc(row(t * e * 2 * f))?,
            route_dev: DevBuf::alloc(row(ne + 1 + 2 * t * e))?,
            static_dev: DevBuf::alloc(row(3 * t * e))?,
            static_for: 0,
            pf_counts: DevBuf::alloc(ne * 4)?,
            pf_route: DevBuf::alloc((2 * ne + 1 + 2 * (t * e + 15 * ne)) * 4)?,
            pf_tiles: DevBuf::alloc(2 * ((t * e + 15 * ne) / 112 + ne) * 4)?,
            xh: DevBuf::alloc(t * Q_HEADS * 512 * 2)?,
            xh2: DevBuf::alloc(t * h * 2)?,
            gu_half: DevBuf::alloc(t * e * f * 2)?,
            eo: DevBuf::alloc(row(t * e * h))?,
            eo_host: vec![0f32; t * e * h],
            slot_pos_host: (0..(t * e) as i32).collect(),
            ids: DevBuf::alloc(row(t * e))?,
            ids_host: vec![0i32; t * e],
            pos: DevBuf::alloc(row(t))?,
            pos_host: vec![0i32; t],
            tok: DevBuf::alloc(row(t))?,
            weights_host: vec![0f32; t * e],
            moe_w: DevBuf::alloc(row(t * e))?,
            moe_w_host: vec![0f32; t * e],
            moe_zero: DevBuf::alloc(row(t * h))?,
            attn_scratch: DevBuf::alloc(4 << 20)?,
            logits: DevBuf::alloc(row(meta.n_vocab))?,
            logits_host: vec![0f32; meta.n_vocab],
            win: DevBuf::alloc(row(meta.n_vocab) * K_MMVQ_MAX)?,
            win_host: Vec::new(),
        };
        // The combine kernel's shared operand must be a nonnull zero block for
        // the vec4 path; it is never written afterwards.
        unsafe { hip_sys::hipMemset(sc.moe_zero.as_mut_ptr(), 0, (t * h * 4) as _) };
        Ok(sc)
    }

    /// Uploads the ω (inverse-frequency) vectors — cos/sin are computed on
    /// device at runtime, so absolute positions need no host-side table.
    fn build_rope_tables(&mut self) -> Result<()> {
        let tabs = self.model.meta.rope_tables();
        for (slot, il) in [(0usize, 0usize), (1, 29)] {
            let omega = &tabs[il];
            let dev = DevBuf::alloc(omega.len() * 4)?;
            hip_h2d(dev.as_mut_ptr(), by_f32(omega))?;
            self.rope_dev[slot] = Some(dev);
        }
        Ok(())
    }

    // ---- kernel shims ----------------------------------------------------

    #[inline]
    fn call(&self, f: impl FnOnce(*mut tk_ctx, tk_stream) -> tk_status) -> Result<()> {
        ck(&self.tk, self.ctx, f(self.ctx, self.stream))
    }

    /// P33: like `call` but on an explicit stream (the FFN side stream).
    #[inline]
    fn call_on(
        &self,
        stream: *mut c_void,
        f: impl FnOnce(*mut tk_ctx, tk_stream) -> tk_status,
    ) -> Result<()> {
        ck(&self.tk, self.ctx, f(self.ctx, stream))
    }

    /// P33: `project_f16` on an explicit stream.
    fn project_f16_on(
        &self,
        stream: *mut c_void,
        w: &DevTensor,
        xh: *const c_void,
        y: *mut c_void,
        n_tok: usize,
    ) -> Result<()> {
        self.call_on(stream, |c, s| unsafe {
            (self.tk.tk_gufo_dense_gemm)(
                c,
                w.dev,
                xh,
                y as *mut f32,
                n_tok as i64,
                w.n_out as i64,
                w.n_in as i64,
                s,
            )
        })
    }

    fn rms_norm(&self, x: *mut c_void, w: Option<&DevBuf>, rows: usize, cols: usize) -> Result<()> {
        let wp = w.map_or(std::ptr::null(), |v| v.as_mut_ptr() as *const f32);
        let eps = self.model.meta.rms_eps;
        self.call(|c, s| unsafe {
            (self.tk.tk_rms_norm)(c, x as *mut f32, wp, rows as i64, cols as i64, eps, s)
        })
    }

    fn rms_norm_to(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        w: &DevBuf,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let eps = self.model.meta.rms_eps;
        self.call(|c, s| unsafe {
            (self.tk.tk_rms_norm_to)(
                c,
                dst as *mut f32,
                src as *const f32,
                w.as_mut_ptr() as *const f32,
                rows as i32,
                cols as i32,
                eps,
                s,
            )
        })
    }

    fn axpy(&self, y: *mut c_void, x: *const c_void, alpha: f32, n: usize) -> Result<()> {
        self.call(|c, s| unsafe {
            (self.tk.tk_axpy)(c, y as *mut f32, x as *const f32, alpha, n as i32, s)
        })
    }

    /// GELU-tanh variant (`gate[i] = gelu(gate[i]) * up[i]`) — the Gemma4 FFN
    /// activation. The HF oracle uses `gelu_pytorch_tanh`
    /// (`ACT2FN[config.hidden_activation]`), so both FFN paths must use this,
    /// not `silu_mul`: the host-side expert replay (2026-12-10) pinned the
    /// routed-expert divergence on exactly this SiLU-vs-GELU mismatch.
    fn gelu_mul(&self, gate: *mut c_void, up: *const c_void, n: usize) -> Result<()> {
        self.call(|c, s| unsafe {
            (self.tk.tk_gelu_mul)(c, gate as *mut f32, up as *const f32, n as i64, s)
        })
    }

    fn quantize(&self, x: *const f32, dst: *mut c_void, n_in: usize, ncols: usize) -> Result<()> {
        let r = self.call(|c, s| unsafe {
            (self.tk.tk_quantize_q8_1)(c, x, dst, n_in as i32, ncols as i32, s)
        });
        if let Err(e) = &r {
            // Fault attribution: with HIP_LAUNCH_BLOCKING=1 the failing launch
            // surfaces here — print the exact operands.
            eprintln!(
                "gemma4-quantize FAIL n_in {n_in} ncols {ncols} x {:p} dst {:p}: {e:?}",
                x as *const c_void, dst
            );
        }
        r
    }

    /// Dense projection: `tk_mmvq` for decode-scale counts, column-chunked
    /// `tk_mmvq` (≤64 columns/call) beyond — bitwise the same product either
    /// way, so the prefill chunk cap can rise without moving bits (P3).
    fn project(
        &self,
        w: &DevTensor,
        x_q8: *const c_void,
        y: *mut c_void,
        n_tok: usize,
    ) -> Result<()> {
        let q = quant_type_to_tk(w.qtype);
        // NOTE: the old `tk_prefill_mmq` large-t branch was never reachable
        // (chunks capped at 64) and would have been wrong even if it were:
        // mmq consumes MMQ-layout activations (`tk_q36_mmq_quantize` rows, as
        // P2's expert path uses) — not `tk_quantize_q8_1` packing — and
        // rejects K that is not a multiple of 256 (the shared FFN's down,
        // K=2112, hits both).  A real WMMA dense prefill path would re-
        // quantize the fp32 source per projection; revisit with a benchmark.
        if n_tok < K_MMQ_MIN_TOK && w.n_in % 256 == 0 {
            self.call(|c, s| unsafe {
                (self.tk.tk_mmvq)(
                    c,
                    q,
                    w.dev,
                    x_q8 as *mut c_void,
                    y as *mut f32,
                    w.n_in as i32,
                    w.n_out as i32,
                    n_tok as i32,
                    s,
                )
            })
        } else {
            // Column-chunked mmvq: identical tiles to the single call, just
            // paginated (the kernel internally chunks >16 columns anyway).
            let col_stride = q8_1_bytes(w.n_in, 1);
            let mut col = 0usize;
            while col < n_tok {
                let nc = 64.min(n_tok - col);
                self.call(|c, s| unsafe {
                    (self.tk.tk_mmvq)(
                        c,
                        q,
                        w.dev,
                        (x_q8 as *mut u8).add(col * col_stride) as *mut c_void,
                        (y as *mut f32).add(col * w.n_out) as *mut f32,
                        w.n_in as i32,
                        w.n_out as i32,
                        nc as i32,
                        s,
                    )
                })?;
                col += nc;
            }
            Ok(())
        }
    }

    /// P7: dense WMMA prefill gate — kill switch, chunk-size threshold, and
    /// the vendored Q8_0 F16 GEMM's eligibility (row-major GGUF Q8_0, k a
    /// multiple of its 32-value block).
    fn pf_dense_ok(&self, w: &DevTensor, t: usize) -> bool {
        self.env_pf_dense && t >= PF_DENSE_MIN_TOK && w.qtype == QuantType::Q8_0 && w.n_in % 32 == 0
    }

    /// P7: fp32 -> binary16 narrowing into the shared `xh` scratch (the same
    /// kernel P6's expert path narrows activations with).
    fn narrow_to(&self, dst: *mut c_void, src: *const f32, count: usize) -> Result<()> {
        self.call(|c, s| unsafe { (self.tk.tk_gufo_narrow)(c, src, dst, count as i64, s) })
    }

    /// P24: `rms_norm_to` with the f16 narrowing fused into the same launch
    /// (`dst_h` receives the RN-even binary16 of `dst` — identical bits to a
    /// separate `narrow_to`, one launch fewer).  `w: None` is the weightless
    /// router-norm form.  Falls back to null when the symbol is missing; call
    /// sites keep their split chain then.
    fn rms_norm_to_half(
        &self,
        dst: *mut c_void,
        dst_h: Option<*mut c_void>,
        src: *const c_void,
        w: Option<&DevBuf>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let f = self.tk.tk_rms_norm_to_half;
        match f {
            Some(f) => {
                let wp = w.map_or(std::ptr::null(), |v| v.as_mut_ptr() as *const f32);
                let eps = self.model.meta.rms_eps;
                self.call(|c, s| unsafe {
                    f(
                        c,
                        dst as *mut f32,
                        dst_h.unwrap_or(std::ptr::null_mut()),
                        src as *const f32,
                        wp,
                        rows as i32,
                        cols as i32,
                        eps,
                        s,
                    )
                })
            }
            None => Err(invalid("tk_rms_norm_to_half unavailable")),
        }
    }

    /// P7: dense projection on the vendored Q8_0 F16 WMMA GEMM — binary16
    /// activation rows (`xh`, `[n_tok][w.n_in]`) against the row-major Q8_0
    /// slab, F32 out.  Tensor-core rate at prefill chunk sizes; `project`'s
    /// column-chunked mmvq stays for decode and small chunks.
    /// P34: binary16-weight twin of `project_f16` (pre-converted slab).
    fn project_f16_h(
        &self,
        w: *const c_void,
        n_out: usize,
        n_in: usize,
        xh: *const c_void,
        y: *mut c_void,
        n_tok: usize,
    ) -> Result<()> {
        static F16W: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        if F16W.set(()).is_ok() {
            eprintln!("gemma4-f16w: binary16-weight dense gemm active (n_out {n_out} n_in {n_in})");
        }
        self.call(|c, s| unsafe {
            (self
                .tk
                .tk_gufo_dense_gemm_f16w
                .expect("f16w gated on symbol"))(
                c,
                w,
                xh,
                y as *mut f32,
                n_tok as i64,
                n_out as i64,
                n_in as i64,
                s,
            )
        })
    }

    fn project_f16(
        &self,
        w: &DevTensor,
        xh: *const c_void,
        y: *mut c_void,
        n_tok: usize,
    ) -> Result<()> {
        if self.env_shape_dump {
            eprintln!(
                "shape-dump dense_gemm m={} n_out={} n_in={}",
                n_tok, w.n_out, w.n_in
            );
        }
        self.call(|c, s| unsafe {
            (self.tk.tk_gufo_dense_gemm)(
                c,
                w.dev,
                xh,
                y as *mut f32,
                n_tok as i64,
                w.n_out as i64,
                w.n_in as i64,
                s,
            )
        })
    }

    fn head_norm_rope(
        &self,
        x: *mut c_void,
        w: &DevBuf,
        rows: usize,
        head_dim: usize,
        pos_div: usize,
    ) -> Result<()> {
        let omega = self.rope_omega_ptr(head_dim);
        let eps = self.model.meta.rms_eps;
        let pos = self.sc.pos.as_mut_ptr() as *const i32;
        self.call(|c, s| unsafe {
            (self
                .tk
                .tk_gemma4_head_norm_rope
                .expect("gemma4 rope kernel missing: rebuild libtalus_kernels"))(
                c,
                x as *mut f32,
                w.as_mut_ptr() as *const f32,
                rows as i32,
                eps,
                head_dim as i32,
                omega,
                pos,
                pos_div as i32,
                s,
            )
        })
    }

    /// P19 derived keys: `head_norm_rope` with an extra per-dim post-weight
    /// applied after rope on the unrotated dims (`d % (head_dim/2) >= pairs`).
    /// For a global layer's query this folds k_norm in, so prefill attention
    /// can take those key dims from V instead of a full K cache.
    fn head_norm_rope_post(
        &self,
        x: *mut c_void,
        w: &DevBuf,
        rows: usize,
        head_dim: usize,
        pos_div: usize,
        post_w: &DevBuf,
        pairs: usize,
    ) -> Result<()> {
        let omega = self.rope_omega_ptr(head_dim);
        let eps = self.model.meta.rms_eps;
        let pos = self.sc.pos.as_mut_ptr() as *const i32;
        self.call(|c, s| unsafe {
            (self
                .tk
                .tk_gemma4_head_norm_rope_post
                .expect("gemma4 rope_post kernel missing: rebuild libtalus_kernels"))(
                c,
                x as *mut f32,
                w.as_mut_ptr() as *const f32,
                rows as i32,
                eps,
                head_dim as i32,
                omega,
                pos,
                pos_div as i32,
                post_w.as_mut_ptr() as *const f32,
                pairs as i32,
                s,
            )
        })
    }

    /// Weightless per-head RMSNorm (HF `v_norm`, `with_scale=False`): the same
    /// kernel as `head_norm_rope` with null gain, null omega, null positions.
    pub fn head_norm_weightless(&self, x: *mut c_void, rows: usize, head_dim: usize) -> Result<()> {
        let eps = self.model.meta.rms_eps;
        self.call(|c, s| unsafe {
            (self
                .tk
                .tk_gemma4_head_norm_rope
                .expect("gemma4 rope kernel missing: rebuild libtalus_kernels"))(
                c,
                x as *mut f32,
                std::ptr::null(),
                rows as i32,
                eps,
                head_dim as i32,
                std::ptr::null(),
                std::ptr::null(),
                1,
                s,
            )
        })
    }

    /// Slot 0 = SWA (head_dim 256), slot 1 = global (512).
    fn rope_omega_ptr(&self, head_dim: usize) -> *const f32 {
        let slot = usize::from(head_dim == 512);
        self.rope_dev[slot]
            .as_ref()
            .expect("rope omega built")
            .as_mut_ptr() as *const f32
    }

    // ---- forward pass ----------------------------------------------------

    /// Prefills `tokens` then decodes nothing further; returns the last
    /// token's logits (`[n_vocab]`, softcap *not* applied).
    pub fn generate_prefill(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        let n = self.model.meta.n_vocab;
        if self.sc.logits_host.len() != n {
            self.sc.logits_host = vec![0f32; n];
        }
        let mut off = 0usize;
        while off < tokens.len() {
            // Chunks go up to `opts.chunk` (clamped ≤ the runtime ring cap in
            // `new`): ragged-K matrices (the shared FFN down, K=2112) now serve
            // large counts through column-chunked mmvq inside `project`, so the
            // old 64-token cap that protected them is gone (P3).
            let take = (tokens.len() - off).min(self.opts.chunk);
            let last = off + take == tokens.len();
            self.forward(&tokens[off..off + take], last)?;
            off += take;
        }
        Ok(self.sc.logits_host.clone())
    }

    /// Appends one token and returns its logits.
    pub fn decode(&mut self, token: i32) -> Result<Vec<f32>> {
        self.forward(&[token], true)?;
        Ok(self.sc.logits_host.clone())
    }

    /// P25b phase 1: one packed plain-decode window.  `tokens[b]` is group
    /// `b`'s single row (the session's last committed token); `groups` gives
    /// its (session, row offset) — offsets are `0..t`, one row per group.
    /// All groups share the multi-row GEMM passes; attention and KV stores
    /// run per group against their own session's pools.  Each group's logits
    /// land in [`window_logits`] (`[t][n_vocab]`, EMBD_SCALE undone like
    /// `last_logits`).  Whether a t>1 row's GEMM reduction class matches the
    /// t=1 solo decode bitwise is measured by the P25 battery, not assumed.
    pub fn decode_window(&mut self, tokens: &[i32], groups: &[(usize, usize)]) -> Result<()> {
        let t = groups.len();
        assert!(!tokens.is_empty() && tokens.len() == t && t <= K_MMVQ_MAX);
        assert!(
            !self.host_attn,
            "decode_window needs the device attention path"
        );
        for (b, &(_, off)) in groups.iter().enumerate() {
            assert_eq!(off, b, "window rows must be contiguous, one per group");
        }
        let meta = self.model.meta.clone();
        let h = meta.n_embd;
        for &(s, _) in groups {
            self.ensure_pool_rows_for(s, 1)?;
        }
        for (b, &(s, _)) in groups.iter().enumerate() {
            self.sc.pos_host[b] = self.sessions[s].n_seen as i32;
        }
        hip_h2d(self.sc.pos.as_mut_ptr(), by_i32(&self.sc.pos_host[..t]))?;
        hip_h2d(self.sc.tok.as_mut_ptr(), by_i32(tokens))?;
        self.call(|c, strm| unsafe {
            (self.tk.tk_embed_q8_0)(
                c,
                self.model.token_embd.dev,
                self.sc.tok.as_mut_ptr() as *const i32,
                self.sc.stream.as_mut_ptr() as *mut f32,
                h as i32,
                t as i32,
                strm,
            )
        })?;
        let g3: Vec<(usize, usize, usize)> = groups.iter().map(|&(s, off)| (s, off, 1)).collect();
        let win_timing = std::env::var_os("TALUS_GEMMA4_WIN_TIMING").is_some();
        let wt0 = std::time::Instant::now();
        for il in 0..meta.n_layer {
            let wa = std::time::Instant::now();
            self.attn_layer(il, t, 1.0, &g3)?;
            self.attn_layer_t += wa.elapsed().as_secs_f64();
            let wm = std::time::Instant::now();
            self.mlp_layer(il, t, 1.0)?;
            self.mlp_layer_t += wm.elapsed().as_secs_f64();
            let layer_scale = self.model.layers[il].layer_scalar;
            self.axpy(
                self.sc.stream.as_mut_ptr(),
                self.sc.stream.as_mut_ptr() as *const c_void,
                layer_scale - 1.0,
                t * h,
            )?;
        }
        let wt_layers = if win_timing {
            Some(wt0.elapsed())
        } else {
            None
        };
        let wt1 = std::time::Instant::now();
        // Head over every row in one multi-column project; stage the group
        // rows to the host mirror (same EMBD_SCALE undo as `last_logits`).
        let v = meta.n_vocab;
        self.rms_norm_to(
            self.sc.normed.as_mut_ptr(),
            self.sc.stream.as_mut_ptr(),
            &self.model.output_norm,
            t,
            h,
        )?;
        self.quantize(
            self.sc.normed.as_mut_ptr() as *const f32,
            self.sc.xq.as_mut_ptr(),
            h,
            t,
        )?;
        self.project(
            &self.model.token_embd,
            self.sc.xq.as_mut_ptr() as *const c_void,
            self.sc.win.as_mut_ptr(),
            t,
        )?;
        if self.sc.win_host.len() != t * v {
            self.sc.win_host = vec![0f32; t * v];
        }
        for b in 0..t {
            hip_d2h(
                by_f32_mut(&mut self.sc.win_host[b * v..(b + 1) * v]),
                unsafe { self.sc.win.offset_f32(b * v) },
            )?;
        }
        for x in self.sc.win_host.iter_mut() {
            *x /= EMBD_SCALE;
        }
        // Seed staging for a later MTP entry: each group's last row.
        if self.mtp.is_some() && self.opts.mtp_drafts > 0 {
            for &(sess, off, rows) in &g3 {
                self.win_capture_hidden(sess, off + rows - 1)?;
            }
        }
        for &(s, _) in groups {
            self.sessions[s].n_seen += 1;
        }
        if let Some(l) = wt_layers {
            eprintln!(
                "gemma4 win-timing: t {t} layers {:.1}ms (attn {:.1} mlp {:.1}) head {:.1}ms",
                l.as_secs_f64() * 1e3,
                self.attn_layer_t * 1e3,
                self.mlp_layer_t * 1e3,
                wt1.elapsed().as_secs_f64() * 1e3
            );
            self.attn_layer_t = 0.0;
            self.mlp_layer_t = 0.0;
        }
        Ok(())
    }

    /// P25b: the window's staged logits — `[groups][n_vocab]`, group `b` at
    /// `window_logits()[b * n_vocab ..]`.
    pub fn window_logits(&self) -> &[f32] {
        &self.sc.win_host
    }

    // ---- P25b: packed-window MTP (multi-conversation speculative rounds) --

    /// Post-norm hidden of stream row `row` for `sess` into the seed staging
    /// buffer — the drafter's chain source when a slot enters MTP after an
    /// admission prefill or a plain window step.
    pub fn win_capture_hidden(&mut self, sess: usize, row: usize) -> Result<()> {
        let h = self.model.meta.n_embd;
        if self.win_h.is_none() {
            self.win_h = Some(DevBuf::alloc(self.sessions.len() * h * 4)?);
        }
        let src = unsafe { self.sc.stream.offset_f32(row * h) };
        let dst = unsafe { self.win_h.as_ref().expect("win_h").offset_f32(sess * h) };
        self.rms_norm_to(dst, src, &self.model.output_norm, 1, h)?;
        Ok(())
    }

    /// Packed draft window: `seeds[j] = (session, seed token)`; runs `d`
    /// chained drafter steps with every row through the shared small blocks
    /// (attention per row against its own session's target pools).  Returns
    /// the drafted ids slot-major (`[j*d + k]`).  Greedy only — the batched
    /// scheduler keeps sampled conversations on plain rows.
    pub fn mtp_draft_window(&mut self, seeds: &[(usize, i32)], d: usize) -> Result<Vec<i32>> {
        let s = seeds.len();
        assert!(!seeds.is_empty() && s <= WINDOW_MAX_ROWS);
        assert!(
            d >= 1 && self.mtp.is_some(),
            "draft window needs the drafter"
        );
        let h = self.model.meta.n_embd;
        if self.wdraft.is_none() {
            let ffn_w = self
                .mtp
                .as_ref()
                .expect("mtp")
                .blocks
                .iter()
                .map(|b| b.ffn)
                .max()
                .unwrap_or(0);
            self.wdraft = Some(WDraft::alloc(WINDOW_MAX_ROWS, &self.model.meta, ffn_w)?);
        }
        if self.win_h.is_none() {
            self.win_h = Some(DevBuf::alloc(self.sessions.len() * h * 4)?);
        }
        // Seed hidden rows ← staging; seed tokens → device.
        let mut wd = self.wdraft.take().expect("wdraft");
        {
            let win_h = self.win_h.as_ref().expect("win_h").as_mut_ptr() as *const c_void;
            for j in 0..s {
                // SAFETY: `wd.h_in` and `win_h` are live device buffers and both offsets
                // stay within their allocated ranges (the old `DevBuf::off` contract).
                unsafe {
                    hip_d2d(
                        wd.h_in.offset_f32(j * h),
                        (win_h as *const u8).add(seeds[j].0 * h * 4) as *const c_void,
                        h * 4,
                    )?;
                }
            }
        }
        let seed_toks: Vec<i32> = seeds.iter().map(|&(_, t)| t).collect();
        hip_h2d(wd.tok.as_mut_ptr(), by_i32(&seed_toks))?;
        // Per-row rope positions and mask bounds (committed keys only).
        let mut pos = vec![0i32; s];
        let mut mask = vec![0i32; s];
        for j in 0..s {
            pos[j] = self.sessions[seeds[j].0].n_seen as i32;
            mask[j] = pos[j] - 1;
        }
        hip_h2d(self.sc.pos.as_mut_ptr(), by_i32(&pos))?;
        hip_h2d(wd.maskpos.as_mut_ptr(), by_i32(&mask))?;
        let out = self.mtp_draft_loop(&mut wd, seeds, d, &mut pos)?;
        self.wdraft = Some(wd);
        Ok(out)
    }

    /// Packed verify window.  `chains[j] = (session, chain tokens)` with the
    /// chain `[seed, drafts...]`; each chain's rows are contiguous and attend
    /// causally within the chain against that session's committed KV (the
    /// decode kernel's position masking gives exactly the solo verify's law).
    /// Captures post-norm hidden rows and device argmax picks; returns the
    /// flat picks in chain order.  KV state is left as-written —
    /// [`Gemma4Engine::mtp_commit_window`] rolls each session back to its
    /// accepted prefix.
    pub fn mtp_verify_window(&mut self, chains: &[(usize, Vec<i32>)]) -> Result<Vec<i32>> {
        let total: usize = chains.iter().map(|c| c.1.len()).sum();
        let cap_rows = WINDOW_MAX_ROWS * (self.opts.mtp_drafts + 1);
        assert!(!chains.is_empty() && total <= cap_rows);
        let meta = self.model.meta.clone();
        let (h, v) = (meta.n_embd, meta.n_vocab);
        for &(sess, ref chain) in chains {
            self.ensure_pool_rows_for(sess, chain.len())?;
        }
        if self.wv_rows.is_none() {
            self.wv_rows = Some(DevBuf::alloc(cap_rows * h * 4)?);
        }
        if self.wlogits.is_none() {
            self.wlogits = Some(DevBuf::alloc(cap_rows * v * 4)?);
        }
        if self.wpicks.is_none() {
            self.wpicks = Some(DevBuf::alloc(cap_rows * 4)?);
        }
        if self.win_h.is_none() {
            self.win_h = Some(DevBuf::alloc(self.sessions.len() * h * 4)?);
        }
        if self.wsave_k.is_none() {
            let save_bytes: usize = (0..meta.n_layer)
                .map(|il| meta.n_head_kv(il) * meta.head_dim(il) * 4 * cap_rows)
                .sum();
            self.wsave_k = Some(DevBuf::alloc(save_bytes)?);
            self.wsave_v = Some(DevBuf::alloc(save_bytes)?);
        }
        // Flatten chains; record bases BEFORE any store moves a cursor.
        let mut rows: Vec<i32> = Vec::with_capacity(total);
        let mut pos: Vec<i32> = Vec::with_capacity(total);
        let mut groups: Vec<(usize, usize, usize)> = Vec::with_capacity(chains.len());
        let mut wchains: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(chains.len());
        for &(sess, ref chain) in chains {
            let base = self.sessions[sess].n_seen;
            let off = rows.len();
            for (i, &tok) in chain.iter().enumerate() {
                rows.push(tok);
                pos.push(base as i32 + i as i32);
            }
            groups.push((sess, off, chain.len()));
            wchains.push((sess, off, chain.len(), base));
        }
        let mut next0 = Vec::new();
        self.win_save_regions(&wchains, &mut next0)?;
        hip_h2d(self.sc.pos.as_mut_ptr(), by_i32(&pos))?;
        hip_h2d(self.sc.tok.as_mut_ptr(), by_i32(&rows))?;
        self.call(|c, strm| unsafe {
            (self.tk.tk_embed_q8_0)(
                c,
                self.model.token_embd.dev,
                self.sc.tok.as_mut_ptr() as *const i32,
                self.sc.stream.as_mut_ptr() as *mut f32,
                h as i32,
                total as i32,
                strm,
            )
        })?;
        let wchk = std::env::var_os("TALUS_GEMMA4_WIN_VERIFY_CHK").is_some();
        let mut v_attn = 0f64;
        let mut v_mlp = 0f64;
        for il in 0..meta.n_layer {
            let va = std::time::Instant::now();
            self.attn_layer(il, total, 1.0, &groups)?;
            if wchk {
                unsafe { hip_sys::hipDeviceSynchronize() };
            }
            v_attn += va.elapsed().as_secs_f64();
            let vm = std::time::Instant::now();
            self.mlp_layer(il, total, 1.0)?;
            if wchk {
                unsafe { hip_sys::hipDeviceSynchronize() };
            }
            v_mlp += vm.elapsed().as_secs_f64();
            let layer_scale = self.model.layers[il].layer_scalar;
            self.axpy(
                self.sc.stream.as_mut_ptr(),
                self.sc.stream.as_mut_ptr() as *const c_void,
                layer_scale - 1.0,
                total * h,
            )?;
        }
        if wchk {
            eprintln!(
                "gemma4 win-chk: layers done (attn {:.1}ms mlp {:.1}ms)",
                v_attn * 1e3,
                v_mlp * 1e3
            );
            unsafe { hip_sys::hipDeviceSynchronize() };
        }
        // Head: norm every row, tied project, device argmax per row.
        let wv_rows = self.wv_rows.as_ref().expect("wv_rows");
        self.rms_norm_to(
            wv_rows.as_mut_ptr(),
            self.sc.stream.as_mut_ptr(),
            &self.model.output_norm,
            total,
            h,
        )?;
        self.quantize(
            wv_rows.as_mut_ptr() as *const f32,
            self.sc.xq.as_mut_ptr(),
            h,
            total,
        )?;
        self.project(
            &self.model.token_embd,
            self.sc.xq.as_mut_ptr() as *const c_void,
            self.wlogits.as_ref().expect("wlogits").as_mut_ptr(),
            total,
        )?;
        if wchk {
            eprintln!("gemma4 win-chk: head projected");
            unsafe { hip_sys::hipDeviceSynchronize() };
        }
        let vocab = v as i32;
        self.call(|c, strm| unsafe {
            (self.tk.tk_argmax_rows)(
                c,
                self.wlogits.as_ref().expect("wlogits").as_mut_ptr() as *const f32,
                total as i32,
                vocab,
                self.wpicks.as_ref().expect("wpicks").as_mut_ptr() as *mut i32,
                strm,
            )
        })?;
        if wchk {
            eprintln!("gemma4 win-chk: argmax done");
            unsafe { hip_sys::hipDeviceSynchronize() };
        }
        let mut picks = vec![0i32; total];
        hip_d2h(
            by_i32_mut(&mut picks),
            self.wpicks.as_ref().expect("wpicks").as_mut_ptr(),
        )?;
        self.wlast = Some(WVerifyState {
            chains: wchains,
            next0,
        });
        Ok(picks)
    }

    /// Save area layout shared by save and restore: for each chain (in order)
    /// and each of its session's pools, the wrapping region `[next0, next0 +
    /// len)` is stored seg1-then-seg2 at the running offset; non-wrapping
    /// chains consume no space.
    fn win_save_iter(
        &self,
        wchains: &[(usize, usize, usize, usize)],
        next0: &[usize],
    ) -> Vec<(usize, usize, usize, usize, usize)> {
        // (pool layer, session, save offset k, save offset v, len)
        let mut out = Vec::new();
        let mut off_k = 0usize;
        let mut off_v = 0usize;
        for &(sess, _, len, base) in wchains {
            let _ = next0;
            for (il, p) in self.sessions[sess].pools.iter().enumerate() {
                let k_rb = self.kv_row_bytes(il, false);
                let v_rb = self.kv_row_bytes(il, true);
                // Per-pool anchor: each layer's cursor is `n_seen % rows`.
                if base % p.rows + len <= p.rows {
                    continue;
                }
                out.push((il, sess, off_k, off_v, len));
                off_k += len * k_rb;
                off_v += len * v_rb;
            }
        }
        out
    }

    fn win_save_regions(
        &mut self,
        wchains: &[(usize, usize, usize, usize)],
        next0: &mut Vec<usize>,
    ) -> Result<()> {
        // Snapshot each session's write cursor first (the forward advances it).
        next0.clear();
        for &(sess, _, _, _) in wchains {
            next0.push(self.sessions[sess].pools[0].next);
        }
        let plan = self.win_save_iter(wchains, next0);
        let sk = self.wsave_k.as_ref().expect("wsave_k").as_mut_ptr() as *mut u8;
        let sv = self.wsave_v.as_ref().expect("wsave_v").as_mut_ptr() as *mut u8;
        for &(il, sess, off_k, off_v, len) in &plan {
            let k_rb = self.kv_row_bytes(il, false);
            let v_rb = self.kv_row_bytes(il, true);
            let p = &self.sessions[sess].pools[il];
            let base = wchains
                .iter()
                .find(|&&c| c.0 == sess)
                .map(|c| c.3)
                .unwrap_or(0);
            let next0 = base % p.rows;
            let seg1 = (p.rows - next0).min(len);
            let seg2 = len - seg1;
            let kp = p.k.as_mut_ptr() as *const u8;
            let vp = p.v.as_ref().expect("v pool").as_mut_ptr() as *const u8;
            unsafe {
                hip_d2d(
                    sk.add(off_k) as *mut c_void,
                    kp.add(next0 * k_rb) as *const c_void,
                    seg1 * k_rb,
                )?;
                if seg2 > 0 {
                    hip_d2d(
                        sk.add(off_k + seg1 * k_rb) as *mut c_void,
                        kp as *const c_void,
                        seg2 * k_rb,
                    )?;
                }
                hip_d2d(
                    sv.add(off_v) as *mut c_void,
                    vp.add(next0 * v_rb) as *const c_void,
                    seg1 * v_rb,
                )?;
                if seg2 > 0 {
                    hip_d2d(
                        sv.add(off_v + seg1 * v_rb) as *mut c_void,
                        vp as *const c_void,
                        seg2 * v_rb,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Commits a packed verify round: `accepted[j]` for chain `j` of the last
    /// [`Gemma4Engine::mtp_verify_window`] (the accepted draft count; the seed
    /// always stays).  Restores wrapped speculative tails, rewinds every
    /// touched session's cursors and `n_seen`, and refreshes each session's
    /// seed hidden to its last committed row.
    pub fn mtp_commit_window(&mut self, accepted: &[usize]) -> Result<()> {
        let st = self
            .wlast
            .take()
            .ok_or_else(|| invalid("gemma4: commit without a window verify"))?;
        assert_eq!(accepted.len(), st.chains.len());
        let plan = self.win_save_iter(&st.chains, &st.next0);
        let meta = &self.model.meta;
        let h = meta.n_embd;
        let sk = self.wsave_k.as_ref().expect("wsave_k").as_mut_ptr() as *mut u8;
        let sv = self.wsave_v.as_ref().expect("wsave_v").as_mut_ptr() as *mut u8;
        for (j, &(sess, off, len, base)) in st.chains.iter().enumerate() {
            let acc = accepted[j].min(len.saturating_sub(1));
            // Restore the clobbered committed rows of wrapping pools.
            for &(il, s2, ok_off, ov_off, l2) in &plan {
                if s2 != sess {
                    continue;
                }
                let k_rb = self.kv_row_bytes(il, false);
                let v_rb = self.kv_row_bytes(il, true);
                let p = &self.sessions[sess].pools[il];
                let next0 = base % p.rows;
                let kp = p.k.as_mut_ptr() as *mut u8;
                let vp = p.v.as_ref().expect("v pool").as_mut_ptr() as *mut u8;
                for jj in acc + 1..l2 {
                    let phys = (next0 + jj) % p.rows;
                    unsafe {
                        hip_d2d(
                            kp.add(phys * k_rb) as *mut c_void,
                            sk.add(ok_off + jj * k_rb) as *const c_void,
                            k_rb,
                        )?;
                        hip_d2d(
                            vp.add(phys * v_rb) as *mut c_void,
                            sv.add(ov_off + jj * v_rb) as *const c_void,
                            v_rb,
                        )?;
                    }
                }
            }
            // Rewind cursors + logical count + FP16 mirror frontier (GEMMA_MERGE_CHONK P0 #3).
            let c = base + acc + 1;
            for p in self.sessions[sess].pools.iter_mut() {
                let wrapped = (base % p.rows) + len > p.rows;
                p.next = c % p.rows;
                p.stored = c;
                p.mirror_upto = if wrapped { 0 } else { p.mirror_upto.min(c) };
            }
            self.sessions[sess].n_seen = c;
            // Next round's seed hidden: the last committed row of the chain.
            let wv = self.wv_rows.as_ref().expect("wv_rows");
            hip_d2d(
                unsafe { self.win_h.as_ref().expect("win_h").offset_f32(sess * h) },
                unsafe { wv.offset_f32((off + acc) * h) } as *const c_void,
                h * 4,
            )?;
        }
        Ok(())
    }

    /// The draft chain itself (shared scratch already seeded).  `pos` is the
    /// caller's rope-position vector, advanced in place under rope-advance.
    fn mtp_draft_loop(
        &self,
        wd: &mut WDraft,
        seeds: &[(usize, i32)],
        d: usize,
        pos: &mut [i32],
    ) -> Result<Vec<i32>> {
        use super::mtp::{MTP_HIDDEN, MTP_N_HEAD};
        let mtp = self.mtp.as_ref().expect("mtp");
        let meta = &self.model.meta;
        let s = seeds.len();
        let h = meta.n_embd;
        let v = meta.n_vocab;
        let rope_adv = self.rope_adv_enabled();
        let mut out: Vec<i32> = vec![0; s * d];
        let mut picks_host = vec![0i32; s];
        for k in 0..d {
            if rope_adv && k > 0 {
                for x in pos.iter_mut() {
                    *x += 1;
                }
                hip_h2d(self.sc.pos.as_mut_ptr(), by_i32(pos))?;
            }
            // x = target embedding of the chain token; cat = [emb | h_in].
            self.call(|c, strm| unsafe {
                (self.tk.tk_embed_q8_0)(
                    c,
                    self.model.token_embd.dev,
                    wd.tok.as_mut_ptr() as *const i32,
                    wd.emb.as_mut_ptr() as *mut f32,
                    h as i32,
                    s as i32,
                    strm,
                )
            })?;
            for j in 0..s {
                hip_d2d(
                    unsafe { wd.cat.offset_f32(j * 2 * h) },
                    unsafe { wd.emb.offset_f32(j * h) } as *const c_void,
                    h * 4,
                )?;
                hip_d2d(
                    unsafe { wd.cat.offset_f32(j * 2 * h + h) },
                    unsafe { wd.h_in.offset_f32(j * h) } as *const c_void,
                    h * 4,
                )?;
            }
            self.quantize(
                wd.cat.as_mut_ptr() as *const f32,
                wd.xq.as_mut_ptr(),
                2 * h,
                s,
            )?;
            self.project(
                &mtp.pre_proj,
                wd.xq.as_mut_ptr() as *const c_void,
                wd.cur.as_mut_ptr(),
                s,
            )?;
            for b in &mtp.blocks {
                let src = mtp.pool_layer(b, meta);
                let hd = b.head_dim;
                let full = b.full;
                self.rms_norm_to(
                    wd.normed.as_mut_ptr(),
                    wd.cur.as_mut_ptr(),
                    &b.attn_norm,
                    s,
                    MTP_HIDDEN,
                )?;
                self.quantize(
                    wd.normed.as_mut_ptr() as *const f32,
                    wd.xq.as_mut_ptr(),
                    MTP_HIDDEN,
                    s,
                )?;
                self.project(
                    &b.q,
                    wd.xq.as_mut_ptr() as *const c_void,
                    wd.q.as_mut_ptr(),
                    s,
                )?;
                self.head_norm_rope(wd.q.as_mut_ptr(), &b.q_norm, MTP_N_HEAD * s, hd, MTP_N_HEAD)?;
                // Attention: one decode call per row against its session's
                // pool (mask bound = that session's committed count).
                for j in 0..s {
                    let p = &self.sessions[seeds[j].0].pools[src];
                    let n_kv = meta.n_head_kv(src);
                    let window = if full { 0 } else { meta.swa_window };
                    let qb = unsafe { (wd.q.as_mut_ptr() as *mut u8).add(j * MTP_N_HEAD * hd * 4) }
                        as *const f32;
                    let ob = unsafe { (wd.o.as_mut_ptr() as *mut u8).add(j * MTP_N_HEAD * hd * 4) }
                        as *mut f32;
                    let maskb =
                        unsafe { (wd.maskpos.as_mut_ptr() as *mut u8).add(j * 4) } as *const i32;
                    let kp = p.k.as_mut_ptr();
                    let vp = p.v.as_ref().expect("v pool").as_mut_ptr();
                    let stride = p.rows as i32;
                    let stored = p.stored as i32;
                    let scratch = self.sc.attn_scratch.as_mut_ptr() as *mut f32;
                    self.call(|c, strm| unsafe {
                        (self
                            .tk
                            .tk_gemma4_attn_decode
                            .expect("gemma4 attn kernels missing: rebuild libtalus_kernels"))(
                            c,
                            qb,
                            kp,
                            vp,
                            ob,
                            scratch,
                            1,
                            MTP_N_HEAD as i32,
                            n_kv as i32,
                            hd as i32,
                            stride,
                            window,
                            stored,
                            1.0,
                            maskb,
                            strm,
                        )
                    })?;
                }
                self.quantize(
                    wd.o.as_mut_ptr() as *const f32,
                    wd.xq.as_mut_ptr(),
                    MTP_N_HEAD * hd,
                    s,
                )?;
                self.project(
                    &b.o,
                    wd.xq.as_mut_ptr() as *const c_void,
                    wd.aux.as_mut_ptr(),
                    s,
                )?;
                self.rms_norm(
                    wd.aux.as_mut_ptr(),
                    Some(&b.post_attention_norm),
                    s,
                    MTP_HIDDEN,
                )?;
                self.axpy(
                    wd.cur.as_mut_ptr(),
                    wd.aux.as_mut_ptr(),
                    1.0,
                    s * MTP_HIDDEN,
                )?;
                self.rms_norm_to(
                    wd.normed.as_mut_ptr(),
                    wd.cur.as_mut_ptr(),
                    &b.ffn_norm,
                    s,
                    MTP_HIDDEN,
                )?;
                self.quantize(
                    wd.normed.as_mut_ptr() as *const f32,
                    wd.xq.as_mut_ptr(),
                    MTP_HIDDEN,
                    s,
                )?;
                self.project(
                    &b.gate,
                    wd.xq.as_mut_ptr() as *const c_void,
                    wd.g.as_mut_ptr(),
                    s,
                )?;
                self.project(
                    &b.up,
                    wd.xq.as_mut_ptr() as *const c_void,
                    wd.u.as_mut_ptr(),
                    s,
                )?;
                self.gelu_mul(
                    wd.g.as_mut_ptr(),
                    wd.u.as_mut_ptr() as *const c_void,
                    s * b.ffn,
                )?;
                self.quantize(
                    wd.g.as_mut_ptr() as *const f32,
                    wd.xq.as_mut_ptr(),
                    b.ffn,
                    s,
                )?;
                self.project(
                    &b.down,
                    wd.xq.as_mut_ptr() as *const c_void,
                    wd.aux2.as_mut_ptr(),
                    s,
                )?;
                self.rms_norm(wd.aux2.as_mut_ptr(), Some(&b.post_ffw_norm), s, MTP_HIDDEN)?;
                self.axpy(
                    wd.cur.as_mut_ptr(),
                    wd.aux2.as_mut_ptr(),
                    1.0,
                    s * MTP_HIDDEN,
                )?;
                if b.out_scale != 1.0 {
                    self.axpy(
                        wd.cur.as_mut_ptr(),
                        wd.cur.as_mut_ptr(),
                        b.out_scale - 1.0,
                        s * MTP_HIDDEN,
                    )?;
                }
            }
            self.rms_norm(wd.cur.as_mut_ptr(), Some(&mtp.output_norm), s, MTP_HIDDEN)?;
            self.quantize(
                wd.cur.as_mut_ptr() as *const f32,
                wd.xq.as_mut_ptr(),
                MTP_HIDDEN,
                s,
            )?;
            self.project(
                &mtp.head,
                wd.xq.as_mut_ptr() as *const c_void,
                wd.logits.as_mut_ptr(),
                s,
            )?;
            // Greedy tail: argmax per row, chain the pick, post_project.
            let vocab = v as i32;
            self.call(|c, strm| unsafe {
                (self.tk.tk_argmax_rows)(
                    c,
                    wd.logits.as_mut_ptr() as *const f32,
                    s as i32,
                    vocab,
                    wd.picks.as_mut_ptr() as *mut i32,
                    strm,
                )
            })?;
            hip_d2h(by_i32_mut(&mut picks_host), wd.picks.as_mut_ptr())?;
            for j in 0..s {
                out[j * d + k] = picks_host[j];
                unsafe {
                    hip_d2d(
                        (wd.tok.as_mut_ptr() as *mut u8).add(j * 4) as *mut c_void,
                        (wd.picks.as_mut_ptr() as *const u8).add(j * 4) as *const c_void,
                        4,
                    )?;
                }
            }
            self.project(
                &mtp.post_proj,
                wd.xq.as_mut_ptr() as *const c_void,
                wd.h_in.as_mut_ptr(),
                s,
            )?;
        }
        Ok(out)
    }

    /// Runs one chunk (prefill when `tokens.len() > 1`). When `emit`, the
    /// final token's logits are staged to the host mirror.
    #[inline]
    fn can_speculate_guard(&self) -> bool {
        self.tk.tk_expert_residency_guard.is_some()
            && self.expert_cache.lock().ok().is_some_and(|g| {
                g.as_ref()
                    .is_some_and(talus_mem::SparseVmmExpertCache::guard_ready)
            })
    }

    fn forward(&mut self, tokens: &[i32], emit: bool) -> Result<()> {
        let mut disabled = talus_sched::LayerYieldPlanner::new(0.0);
        // For decode / small non-grouped steps, run speculative GPU-guarded dispatch so all 30
        // MoE layers execute with zero per-layer `hipStreamSynchronize` stalls even under partial
        // expert residency. On rare cold miss, rewind KV cursors, fault missed experts, and replay.
        if tokens.len() < group_min_tok() && self.can_speculate_guard() {
            let sess_idx = self.cur;
            let saved_seen = self.sessions[sess_idx].n_seen;
            let saved_pools: Vec<(usize, usize)> = self.sessions[sess_idx]
                .pools
                .iter()
                .map(|p| (p.next, p.stored))
                .collect();
            for _attempt in 0..4 {
                if let Ok(mut ec_g) = self.expert_cache.lock() {
                    if let Some(ec) = ec_g.as_mut() {
                        ec.reset_guard_misses();
                    }
                }
                self.guard_active = true;
                let res =
                    self.forward_yield(tokens, emit, &mut disabled, false, 0.0, &mut |_, _| {
                        Ok((0.0, false))
                    });
                self.guard_active = false;
                res?;
                if !emit {
                    let sy_rc = unsafe { hip_sys::hipStreamSynchronize(self.stream as _) };
                    if sy_rc != hip_sys::hipSuccess {
                        return Err(CoreError::HipError {
                            code: sy_rc.0,
                            message: "gemma4 guard miss sync".into(),
                        });
                    }
                }
                let misses = self
                    .expert_cache
                    .lock()
                    .ok()
                    .and_then(|mut g| {
                        g.as_mut()
                            .map(talus_mem::SparseVmmExpertCache::take_guard_misses)
                    })
                    .unwrap_or_default();
                if misses.is_empty() {
                    return Ok(());
                }
                // Rewind KV cursors (KV writes at the same logical positions are idempotent on replay).
                self.sessions[sess_idx].n_seen = saved_seen;
                for (p, &(nxt, st)) in self.sessions[sess_idx]
                    .pools
                    .iter_mut()
                    .zip(saved_pools.iter())
                {
                    p.next = nxt;
                    p.stored = st;
                }
                let mut ec_g = self.expert_cache.lock().unwrap();
                let mut es_g = self.expert_source.lock().unwrap();
                if let (Some(ec), Some(es)) = (ec_g.as_mut(), es_g.as_mut()) {
                    ec.fault_guard_misses(&misses, es).map_err(invalid)?;
                }
            }
        }
        let _ = self.forward_yield(tokens, emit, &mut disabled, false, 0.0, &mut |_, _| {
            Ok((0.0, false))
        })?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_yield(
        &mut self,
        tokens: &[i32],
        emit: bool,
        yield_planner: &mut talus_sched::LayerYieldPlanner,
        has_active_decoders: bool,
        decode_share: f64,
        on_yield: &mut dyn FnMut(&mut Gemma4Engine, &Gemma4YieldGpuTimer) -> Result<(f64, bool)>,
    ) -> Result<Gemma4PrefillOutcome> {
        let fwd_timing = std::env::var_os("TALUS_GEMMA4_FWD_TIMING").is_some();
        let fw0 = std::time::Instant::now();
        let t = tokens.len();
        // Grow the global KV pools before any layer writes rows (every
        // pool-writing path funnels through here).
        self.ensure_pool_rows(t)?;
        let meta = self.model.meta.clone();
        let h = meta.n_embd;
        let pf_sess = self.cur;
        let pos0 = self.sessions[pf_sess].n_seen;

        // Physical positions (ring for SWA, direct for globals; kernels
        // translate via `filled`/`rows`, so upload the *logical* position).
        for (i, ph) in self.sc.pos_host[..t].iter_mut().enumerate() {
            *ph = (pos0 + i) as i32;
        }
        hip_h2d(self.sc.pos.as_mut_ptr(), by_i32(&self.sc.pos_host[..t]))?;

        // Embedding: pre-scaled Q8_0 table (delta × sqrt(n_embd)); the raw
        // (γ-scaled) residual stream starts here.  `tok_dev` must be on-device.
        hip_h2d(self.sc.tok.as_mut_ptr(), by_i32(tokens))?;
        self.call(|c, s| unsafe {
            (self.tk.tk_embed_q8_0)(
                c,
                self.model.token_embd.dev,
                self.sc.tok.as_mut_ptr() as *const i32,
                self.sc.stream.as_mut_ptr() as *mut f32,
                h as i32,
                t as i32,
                s,
            )
        })?;
        // P27: tower rows overwrite the <|image|> placeholder slots.
        self.inject_vision_rows(tokens)?;

        if let Ok(path) = std::env::var("TALUS_GEMMA4_EMBD_DUMP") {
            unsafe { hip_sys::hipDeviceSynchronize() };
            let row0 = f32s(self.sc.stream.as_mut_ptr() as *const c_void, h);
            let row = f32s(
                unsafe { self.sc.stream.offset_f32((t - 1) * h) } as *const c_void,
                h,
            );
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = f.write_all(by_f32(row0));
                let _ = f.write_all(by_f32(row));
            }
        }

        let mut gamma = 1.0f32; // carried for the debug line only: HF applies
                                // the learned per-layer `layer_output_scale` (0.07..0.56 here) to the
                                // block output directly; the earlier "deferred gamma" scheme kept the
                                // residual mixture h_L coefficient at Gamma_{L-1} where HF needs
                                // Gamma_L / Gamma_{L-1}, so stream norms drifted ~1e3 vs ~1e2.
        let fw_embed = if fwd_timing {
            Some(fw0.elapsed())
        } else {
            None
        };
        let cap_rows = WINDOW_MAX_ROWS * (self.opts.mtp_drafts + 1);
        let save_bytes = t.min(cap_rows) * h * 4;
        let mut yield_sess =
            yield_planner.begin_chunk(t, meta.n_layer, has_active_decoders, decode_share);
        if yield_sess.is_enabled() {
            self.ensure_yield_resources(save_bytes)?;
            let ev_start = self.yield_events.as_ref().unwrap().start;
            unsafe {
                let _ = hip_sys::hipEventRecord(ev_start, self.stream as hip_sys::hipStream_t);
            }
        }
        for il in 0..meta.n_layer {
            let g0 = 1.0f32;
            self.attn_layer(il, t, g0, &[(self.cur, 0, t)])?;
            if self.env_dbg && il == 1 {
                let sn = f32s(self.sc.stream.as_mut_ptr() as *const c_void, t * h);
                let n0 = sn.iter().filter(|v| v.is_nan()).count();
                let m = sn
                    .iter()
                    .filter(|v| !v.is_nan())
                    .map(|v| v.abs())
                    .fold(0f32, |a, v| a.max(v));
                eprintln!(
                    "gemma4-dbg: il 1 PRE-MLP stream nan {n0} maxabs {m:.4?} tok0 [{}] tok1 [{}]",
                    &format!("{:?}", &sn[..4.min(sn.len())]),
                    &format!("{:?}", sn.get(h..h + 4).unwrap_or(&[]))
                );
            }
            self.mlp_layer(il, t, g0)?;
            // in-place x *= s: aliased axpy y += (s-1)*y
            let s = self.model.layers[il].layer_scalar;
            self.axpy(
                self.sc.stream.as_mut_ptr(),
                self.sc.stream.as_mut_ptr() as *const c_void,
                s - 1.0,
                t * h,
            )?;
            gamma *= s;
            if self.env_dbg {
                // f32s reads device memory directly (UMA): sync first or the
                // probe races in-flight kernels and reports stale bytes.
                unsafe { hip_sys::hipDeviceSynchronize() };
                let probe_n = (4096).min(t * h);
                let probe = f32s(self.sc.stream.as_mut_ptr() as *const c_void, probe_n);
                let nn = probe.iter().filter(|v| v.is_nan()).count();
                let am = probe
                    .iter()
                    .filter(|v| !v.is_nan())
                    .map(|v| v.abs())
                    .fold(0f32, |a, v| a.max(v));
                eprintln!(
                    "gemma4-dbg: layer {il} done gamma {gamma:.5?} nan/4096 {nn} maxabs {am:.4?}"
                );
                if t == 1 || std::env::var_os("TALUS_GEMMA4_STREAM_DUMP_BATCH").is_some() {
                    if let Ok(path) = std::env::var("TALUS_GEMMA4_STREAM_DUMP") {
                        unsafe { hip_sys::hipDeviceSynchronize() };
                        // Last *logical* row — for a batched prefill the row
                        // answering the first generated token sits at (t-1)*h,
                        // which coincides with the base exactly when t == 1.
                        // Row 0 accompanies it: block-0 parity on row 0 is
                        // position- and mask-independent, so the two rows
                        // discriminate shared-path defects from per-position
                        // ones (p-RoPE phase, window masks). On t == 1 both
                        // writes are the same row — harmless duplication.
                        let row0 = f32s(self.sc.stream.as_mut_ptr() as *const c_void, h);
                        let row = f32s(
                            unsafe { self.sc.stream.offset_f32((t - 1) * h) } as *const c_void,
                            h,
                        );
                        use std::io::Write as _;
                        if let Ok(mut f) = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(path)
                        {
                            let _ = f.write_all(by_f32(row0));
                            let _ = f.write_all(by_f32(row));
                        }
                    }
                }
            }
            if yield_sess.should_yield_after(il, meta.n_layer) {
                let (ev_start, ev_end, ev_dec) = {
                    let ev = self.yield_events.as_ref().unwrap();
                    (ev.start, ev.end, ev.dec)
                };
                let save_dev = self.yield_stream_save.as_ref().unwrap().as_mut_ptr();
                let stream_raw = self.stream as hip_sys::hipStream_t;
                unsafe {
                    let rc = hip_sys::hipMemcpyAsync(
                        save_dev,
                        self.sc.stream.as_ptr(),
                        save_bytes,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        stream_raw,
                    );
                    if rc != hip_sys::hipSuccess {
                        return Err(CoreError::KernelError {
                            code: -1,
                            message: format!("gemma4: yield save stream prefix failed ({rc:?})"),
                        });
                    }
                    let _ = hip_sys::hipEventRecord(ev_end, stream_raw);
                }
                let timer = Gemma4YieldGpuTimer {
                    ev_start,
                    ev_end,
                    ev_dec,
                    stream: stream_raw,
                };
                let (pf_ms, keep_yielding) = on_yield(self, &timer)?;
                self.cur = pf_sess;
                for (i, ph) in self.sc.pos_host[..t].iter_mut().enumerate() {
                    *ph = (pos0 + i) as i32;
                }
                hip_h2d(self.sc.pos.as_mut_ptr(), by_i32(&self.sc.pos_host[..t]))?;
                let save_dev = self.yield_stream_save.as_ref().unwrap().as_ptr();
                unsafe {
                    let rc = hip_sys::hipMemcpyAsync(
                        self.sc.stream.as_mut_ptr(),
                        save_dev,
                        save_bytes,
                        hip_sys::hipMemcpyKind::hipMemcpyDeviceToDevice,
                        stream_raw,
                    );
                    if rc != hip_sys::hipSuccess {
                        return Err(CoreError::KernelError {
                            code: -1,
                            message: format!("gemma4: yield restore stream prefix failed ({rc:?})"),
                        });
                    }
                }
                yield_sess.record_yield(yield_planner, il, meta.n_layer, pf_ms);
                if !keep_yielding {
                    yield_sess = talus_sched::ChunkYieldSession::disabled();
                } else {
                    unsafe {
                        let _ = hip_sys::hipEventRecord(ev_start, stream_raw);
                    }
                }
            }
        }
        let yields_done = yield_sess.yields_done();
        let unyielded_tail_ms = if yields_done > 0 {
            let rem_layers = yield_sess.remaining_layers_after_last_yield(meta.n_layer);
            let ema = yield_planner.ema_ms_per_layer();
            Some(if ema > 0.0 {
                (rem_layers as f64) * ema
            } else {
                0.0
            })
        } else {
            None
        };

        let fw_layers = if fwd_timing {
            Some(fw0.elapsed())
        } else {
            None
        };
        // Final row (logical last token) → output_norm → tied head.  The
        // stream is in HF units (per-layer scalars applied in place), so the
        // head is literally the reference: rmsnorm, gain, tied projection.
        let last_off = (t - 1) * h;
        let row = unsafe { self.sc.stream.offset_f32(last_off) };
        if self.capture_all {
            // MTP verify window (P1): norm every row into `h_all`, project all
            // rows through the tied head in one multi-column call, and reduce
            // the picks on device — the host never sees the [t × vocab] block.
            let msc = self
                .msc
                .as_ref()
                .ok_or_else(|| invalid("capture_all without drafter"))?;
            self.rms_norm_to(
                msc.h_all.as_mut_ptr(),
                self.sc.stream.as_mut_ptr(),
                &self.model.output_norm,
                t,
                h,
            )?;
            if emit {
                let v = self.model.meta.n_vocab;
                self.quantize(
                    msc.h_all.as_mut_ptr() as *const f32,
                    self.sc.xq.as_mut_ptr(),
                    h,
                    t,
                )?;
                self.project(
                    &self.model.token_embd,
                    self.sc.xq.as_mut_ptr() as *const c_void,
                    msc.logits_rows.as_mut_ptr(),
                    t,
                )?;
                self.call(|c, s| unsafe {
                    (self.tk.tk_argmax_rows)(
                        c,
                        msc.logits_rows.as_mut_ptr() as *const f32,
                        t as i32,
                        v as i32,
                        msc.picks.as_mut_ptr() as *mut i32,
                        s,
                    )
                })?;
            }
        } else {
            self.rms_norm(row, Some(&self.model.output_norm), 1, h)?;
            // Seed source for the next MTP round: the post-norm row of the
            // last committed token (d2d after the in-place norm — identical
            // bits, zero perturbation of the plain path).
            if let Some(msc) = self.msc.as_ref() {
                hip_d2d(msc.h_row.as_mut_ptr(), row as *const c_void, h * 4)?;
            }
            if emit {
                self.quantize(row as *const f32, self.sc.xq.as_mut_ptr(), h, 1)?;
                self.project(
                    &self.model.token_embd,
                    self.sc.xq.as_mut_ptr() as *const c_void,
                    self.sc.logits.as_mut_ptr(),
                    1,
                )?;
                hip_d2h(
                    by_f32_mut(&mut self.sc.logits_host),
                    self.sc.logits.as_mut_ptr(),
                )?;
                // Table deltas are pre-scaled by EMBD_SCALE; undo here — BEFORE the
                // debug dump below, so `TALUS_GEMMA4_LOGITS_DUMP` and the stats line
                // show exactly the sampling-scale logits (softcap is applied
                // downstream in host sampling, `serve_softcap`).  Reading the dump
                // without this order in mind reads √H-inflated, pre-softcap values.
                for v in self.sc.logits_host.iter_mut() {
                    *v /= EMBD_SCALE;
                }
                if self.env_dbg {
                    let l = &self.sc.logits_host;
                    let mx = l.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
                    let mn = l.iter().fold(f32::INFINITY, |a, &v| a.min(v));
                    let am = l
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i);
                    let mean: f64 = l.iter().map(|&v| v as f64).sum::<f64>() / l.len() as f64;
                    let nan = l.iter().any(|v| v.is_nan());
                    let mut t: Vec<(usize, f32)> = l.iter().cloned().enumerate().collect();
                    t.sort_by(|a, b| b.1.total_cmp(&a.1));
                    t.truncate(5);
                    eprintln!("gemma4-dbg: logits min {mn:+.4?} max {mx:+.4?} mean {mean:+.4?} argmax {am:?} nan {nan} top5 {t:?}");
                    if let Ok(path) = std::env::var("TALUS_GEMMA4_LOGITS_DUMP") {
                        unsafe { hip_sys::hipDeviceSynchronize() };
                        use std::io::Write as _;
                        if let Ok(mut f) = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(path)
                        {
                            let _ = f.write_all(by_f32(&self.sc.logits_host));
                        }
                    }
                }
            }
        }
        self.sessions[self.cur].n_seen += t;
        if let (Some(e), Some(l)) = (fw_embed, fw_layers) {
            eprintln!(
                "gemma4 fwd-timing: t={t} embed_us={} layers_us={} head_us={} total_us={}",
                e.as_micros(),
                l.saturating_sub(e).as_micros(),
                fw0.elapsed().as_micros().saturating_sub(l.as_micros()),
                fw0.elapsed().as_micros(),
            );
        }
        Ok(Gemma4PrefillOutcome {
            yields: yields_done,
            unyielded_tail_ms,
        })
    }

    /// Attention sub-layer for chunk `tokens[..t]` at layer `il`.
    /// P25b: `groups` lists the window's (session, first row, rows) triples —
    /// rows of one group are contiguous in the q/k/v/o scratch and belong to
    /// that session's KV.  The solo/verify paths pass a single
    /// `(cur, 0, t)` group; the batched decode window passes one single-row
    /// group per conversation (phase 1).
    fn attn_layer(
        &mut self,
        il: usize,
        t: usize,
        gamma: f32,
        groups: &[(usize, usize, usize)],
    ) -> Result<()> {
        let meta = self.model.meta.clone();
        let full = meta.is_full(il);
        let hd = meta.head_dim(il);
        let n_kv = meta.n_head_kv(il);
        let h = meta.n_embd;
        // Raw pointer: subsequent `&mut self` calls (store_kv, host_attn)
        // must not collide with a borrow of `self.model.layers[il]`.
        let layer: *const Gemma4Layer = &self.model.layers[il];
        let ph_probe = self.env_ph_probe;
        let t_proj0 = std::time::Instant::now();

        let xq = self.sc.xq.as_mut_ptr();
        // P7: at prefill chunk sizes the QKV projections run on the vendored
        // Q8_0 F16 WMMA GEMM over binary16 activations (`xh`); below the
        // threshold (or for a non-Q8_0 weight) the q8_1 + column-chunked
        // mmvq path stays.  The phase flag ANDs every weight this branch
        // uses, so the narrow/quantize choice below is always consistent.
        let wq = unsafe { &(*layer).attn_q };
        let wk = unsafe { &(*layer).attn_k };
        let wv = if full {
            None
        } else {
            Some(unsafe { (*layer).attn_v.as_ref() }.ok_or_else(|| invalid("swa w/o attn_v"))?)
        };
        let dense_head = self.pf_dense_ok(wq, t)
            && self.pf_dense_ok(wk, t)
            && wv.is_none_or(|wv| self.pf_dense_ok(wv, t));
        // P24: on the dense path the attn-norm's f16 side store replaces the
        // separate narrowing launch (identical bits — RN-even either way).
        let normed = self.sc.normed.as_mut_ptr();
        if dense_head && self.tk.tk_rms_norm_to_half.is_some() {
            self.rms_norm_to_half(
                normed,
                Some(self.sc.xh.as_mut_ptr()),
                self.sc.stream.as_mut_ptr(),
                Some(unsafe { &(*layer).attn_norm }),
                t,
                h,
            )?;
        } else {
            self.rms_norm_to(
                normed,
                self.sc.stream.as_mut_ptr(),
                unsafe { &(*layer).attn_norm },
                t,
                h,
            )?;
            if dense_head {
                self.narrow_to(self.sc.xh.as_mut_ptr(), normed as *const f32, t * h)?;
            } else {
                self.quantize(normed as *const f32, xq, h, t)?;
            }
        }
        // P29: fused post-pass eligibility — single-session WMMA prefill chunk.
        // ONE launch does q/k norm+roPE, the weightless v norm, and the FP32-
        // pool + binary16-mirror stores (bit-identical to the split chain);
        // `TALUS_GEMMA4_FUSED_KVPOST=0` restores the split path bitwise.
        let layer_kv_fmt = self.kv_layer_format(il);
        let fused_kvpost = self.env_fused_kvpost
            && layer_kv_fmt.is_none()
            && !self.host_attn
            && t > K_MMVQ_MAX
            && groups.len() == 1
            && groups[0] == (self.cur, 0, t)
            && self.pf_wmma_attn
            && (hd == 256 || hd == 512)
            && self.tk.tk_gemma4_qkv_post_store.is_some();
        // P30: on the fused path, one concatenated [q|k(|v)] Q8_0 GEMM feeds
        // strided segment views of a single scratch (DenseF16 3→1 per layer).
        let slab = if dense_head
            && fused_kvpost
            && !std::env::var_os("TALUS_GEMMA4_QKV_SLAB").is_some_and(|v| v == "0")
        {
            unsafe { (*layer).attn_qkv.as_ref() }
        } else {
            None
        };
        let (q, k, v) = match slab {
            Some(s) => {
                match (self.env_f16w, unsafe { (*layer).attn_qkv_h.as_ref() }) {
                    (true, Some(h)) => self.project_f16_h(
                        h.as_mut_ptr(),
                        s.n_out,
                        s.n_in,
                        self.sc.xh.as_mut_ptr() as *const c_void,
                        self.sc.qkv.as_mut_ptr(),
                        t,
                    )?,
                    _ => self.project_f16(
                        s,
                        self.sc.xh.as_mut_ptr() as *const c_void,
                        self.sc.qkv.as_mut_ptr(),
                        t,
                    )?,
                }
                let qo = unsafe { (*layer).attn_q.n_out };
                let ko = unsafe { (*layer).attn_k.n_out };
                // `q` stays the contiguous [t][Q_HEADS*hd] buffer the WMMA
                // prefill attention reads; the kernel pulls q from the slab
                // segment and writes it back here via `q_out`.
                (
                    self.sc.q.as_mut_ptr(),
                    unsafe { (self.sc.qkv.as_mut_ptr() as *mut u8).add(qo * 4) as *mut c_void },
                    if full {
                        self.sc.v.as_mut_ptr() // unused in vk mode; wrapper rejects null
                    } else {
                        unsafe {
                            (self.sc.qkv.as_mut_ptr() as *mut u8).add((qo + ko) * 4) as *mut c_void
                        }
                    },
                )
            }
            None => {
                if dense_head {
                    self.project_f16(
                        wq,
                        self.sc.xh.as_mut_ptr() as *const c_void,
                        self.sc.q.as_mut_ptr(),
                        t,
                    )?;
                    self.project_f16(
                        wk,
                        self.sc.xh.as_mut_ptr() as *const c_void,
                        self.sc.k.as_mut_ptr(),
                        t,
                    )?;
                    if let Some(wv) = wv {
                        self.project_f16(
                            wv,
                            self.sc.xh.as_mut_ptr() as *const c_void,
                            self.sc.v.as_mut_ptr(),
                            t,
                        )?;
                    }
                } else {
                    self.project(wq, xq as *const c_void, self.sc.q.as_mut_ptr(), t)?;
                    self.project(wk, xq as *const c_void, self.sc.k.as_mut_ptr(), t)?;
                    if let Some(wv) = wv {
                        self.project(wv, xq as *const c_void, self.sc.v.as_mut_ptr(), t)?;
                    }
                }
                (
                    self.sc.q.as_mut_ptr(),
                    self.sc.k.as_mut_ptr(),
                    self.sc.v.as_mut_ptr(),
                )
            }
        };

        if self.env_dbg && (il <= 5) && slab.is_none() {
            unsafe { hip_sys::hipDeviceSynchronize() };
            let q0 = f32s(q as *const c_void, t * 16 * hd);
            let k0 = f32s(k as *const c_void, t * n_kv * hd);
            let str0 = f32s(self.sc.stream.as_mut_ptr() as *const c_void, 4).to_vec();
            let str1 = unsafe { f32s(self.sc.stream.as_mut_ptr().add(h * 4) as *const c_void, 4) }
                .to_vec();
            eprintln!("gemma4-dbg: il {il} PRE-ATTN q nan {} maxabs {:.4?} | k nan {} | stream0 {str0:?} stream1 {str1:?} hq {:016x}",
                    q0.iter().filter(|v| v.is_nan()).count(),
                    q0.iter().filter(|v| !v.is_nan()).map(|v| v.abs()).fold(0f32, |a, v| a.max(v)),
                    k0.iter().filter(|v| v.is_nan()).count(),
                    dbg_hash(q as *const c_void, t * 16 * hd * 4));
        }
        // Fused per-head RMSNorm + NEOX RoPE (pos_dev[row / pos_div]).
        // P19: on derived-key global layers the QUERY carries k_norm on the
        // unrotated dims (post-rope multiply), so prefill attention can read
        // the shrunk rotated-dims K cache and take those key dims from V.
        let derived = self.derived_k
            && layer_kv_fmt.is_none()
            && full
            && hd == 512
            && self.global_pairs > 0
            && self.global_pairs * 2 <= hd
            // t <= K_MMVQ_MAX takes the FP32 decode-attention path, which dots
            // the FULL K pool against the query — a folded query there scores
            // wrong.  Those forwards (decode / MTP verify / ragged chunk tail)
            // must keep the unfolded q and the full-width mirror.
            && t > K_MMVQ_MAX;
        if full && slab.is_none() {
            // HF binds value_states = key_states BEFORE k_norm/rope: the value
            // row of a global layer is the raw k_proj output, weightless-
            // normed later.  Stage it now, before K is overwritten in place.
            // (P30 vk mode folds this staging into the fused kernel's k block.)
            hip_d2d_on(self.stream, self.sc.v.as_mut_ptr(), k, t * n_kv * hd * 4)?;
        }
        if il == 0 && t > 512 && std::env::var_os("TALUS_GEMMA4_KVPOST_PROBE").is_some() {
            use std::sync::OnceLock;
            static PROBE: OnceLock<()> = OnceLock::new();
            if PROBE.set(()).is_ok() {
                eprintln!(
                    "gemma4-kvpost-probe: env {} quiet {} host {} t {} groups {:?} pf_wmma {} hd {} sym {} slab {}",
                    self.env_fused_kvpost,
                    self.env_route_quiet,
                    self.host_attn,
                    t,
                    groups,
                    self.pf_wmma_attn,
                    hd,
                    self.tk.tk_gemma4_qkv_post_store.is_some(),
                    slab.is_some()
                );
            }
        }
        let (p0, _wrapped) = if fused_kvpost {
            let qn = unsafe { &(*layer).attn_q_norm }.as_mut_ptr() as *const f32;
            let kn = unsafe { &(*layer).attn_k_norm }.as_mut_ptr() as *const f32;
            let (kp, vp, k16p, v16p, cur_p0, pool_rows) = {
                let p = &self.sessions[self.cur].pools[il];
                (
                    p.k.as_mut_ptr() as *mut f32,
                    p.v.as_ref().expect("v pool").as_mut_ptr() as *mut f32,
                    p.k16.as_mut_ptr(),
                    p.v16.as_mut_ptr(),
                    p.next as i64,
                    p.rows as i32,
                )
            };
            let omega = self.rope_omega_ptr(hd);
            let pos = self.sc.pos.as_mut_ptr() as *const i32;
            let eps = self.model.meta.rms_eps;
            let (post_w, pairs) = if derived {
                (kn, self.global_pairs as i32)
            } else {
                (std::ptr::null(), 0)
            };
            self.call(|c, s| unsafe {
                (self
                    .tk
                    .tk_gemma4_qkv_post_store
                    .expect("gemma4 fused kvpost kernel missing: rebuild libtalus_kernels"))(
                    c,
                    match slab {
                        Some(_) => self.sc.qkv.as_mut_ptr() as *mut f32, // slab q segment (offset 0)
                        None => q as *mut f32,
                    },
                    k as *mut f32,
                    v as *mut f32,
                    qn,
                    kn,
                    eps,
                    hd as i32,
                    n_kv as i32,
                    Q_HEADS as i32,
                    t as i32,
                    omega,
                    pos,
                    post_w,
                    pairs,
                    kp,
                    vp,
                    k16p,
                    v16p,
                    cur_p0,
                    pool_rows,
                    i32::from(derived),
                    match slab {
                        Some(s) => s.n_out as i64,
                        None => (Q_HEADS * hd) as i64,
                    },
                    match slab {
                        Some(s) => s.n_out as i64,
                        None => (n_kv * hd) as i64,
                    },
                    match slab {
                        Some(_) => i32::from(full),
                        None => 0,
                    },
                    match slab {
                        Some(_) => q as *mut f32, // contiguous copy target for attention
                        None => std::ptr::null_mut(),
                    },
                    s,
                )
            })?;
            let p = &mut self.sessions[self.cur].pools[il];
            p.next = (cur_p0 as usize + t) % p.rows.max(1);
            p.stored += t;
            (cur_p0 as usize, false)
        } else {
            if derived {
                let kn = unsafe { &(*layer).attn_k_norm };
                self.head_norm_rope_post(
                    q,
                    unsafe { &(*layer).attn_q_norm },
                    t * Q_HEADS,
                    hd,
                    Q_HEADS,
                    kn,
                    self.global_pairs,
                )?;
            } else {
                self.head_norm_rope(
                    q,
                    unsafe { &(*layer).attn_q_norm },
                    t * Q_HEADS,
                    hd,
                    Q_HEADS,
                )?;
            }
            self.head_norm_rope(k, unsafe { &(*layer).attn_k_norm }, t * n_kv, hd, n_kv)?;
            // HF v_norm: weightless per-head RMSNorm on the value row (SWA: the
            // v_proj output; global: the staged raw K), pre-store.
            self.head_norm_weightless(self.sc.v.as_mut_ptr(), t * n_kv, hd)?;

            // Store K (global: the rope'd K row *is* V) and V (SWA only).
            if ph_probe {
                unsafe { hip_sys::hipDeviceSynchronize() }; // drain so kvst sees only the copies
            }
            let t_st0 = std::time::Instant::now();
            let last = {
                // P25b: each group's rows land in their own session's pools.
                let kv_row_bytes = n_kv * hd * 4;
                let mut last = (0usize, false);
                for &(sess, off, rows) in groups {
                    last = self.store_kv_at(
                        il,
                        sess,
                        unsafe { k.add(off * kv_row_bytes) },
                        unsafe {
                            (self.sc.v.as_mut_ptr() as *mut u8).add(off * kv_row_bytes)
                                as *mut c_void
                        },
                        rows,
                    )?;
                }
                last
            };
            if ph_probe {
                unsafe { hip_sys::hipDeviceSynchronize() };
                eprintln!(
                    "gemma4-phase il {il} t {t} kvst {:.3}",
                    t_st0.elapsed().as_secs_f64() * 1e3
                );
            }
            last
        };

        // Attention → `o`.
        let o = self.sc.o.as_mut_ptr();
        let (cos_unused, _) = (0usize, 0usize);
        let _ = (cos_unused, p0);
        // Absolute stored count: the attention kernels mask by modular row
        // age against it and stay correct across ring wraps (the old capped
        // `filled()` zeroed every SWA row past the first 1024-token fill).
        let window = if full { 0 } else { meta.swa_window };
        let pos = self.sc.pos.as_mut_ptr() as *const i32;
        if self.env_dbg && (il <= 5) {
            unsafe { hip_sys::hipDeviceSynchronize() };
            let qn = f32s(q as *const c_void, t * 16 * hd);
            let kn = f32s(k as *const c_void, t * n_kv * hd);
            eprintln!(
                "gemma4-dbg: il {il} POST-NORMROPE q nan {} maxabs {:.4?} | k nan {} maxabs {:.4?} hq {:016x} hk {:016x} hkn {:016x}",
                qn.iter().filter(|v| v.is_nan()).count(),
                qn.iter()
                    .filter(|v| !v.is_nan())
                    .map(|v| v.abs())
                    .fold(0f32, |a, v| a.max(v)),
                kn.iter().filter(|v| v.is_nan()).count(),
                kn.iter()
                    .filter(|v| !v.is_nan())
                    .map(|v| v.abs())
                    .fold(0f32, |a, v| a.max(v)),
                dbg_hash(q as *const c_void, t * 16 * hd * 4),
                dbg_hash(k as *const c_void, t * n_kv * hd * 4),
                dbg_hash(
                    unsafe { &(*layer).attn_k_norm }.as_mut_ptr() as *const c_void,
                    hd * 4
                )
            );
        }
        if ph_probe {
            unsafe { hip_sys::hipDeviceSynchronize() };
            eprintln!(
                "gemma4-phase il {il} t {t} proj {:.3}",
                t_proj0.elapsed().as_secs_f64() * 1e3
            );
        }
        let t_attnk0 = std::time::Instant::now();
        if self.host_attn {
            debug_assert!(
                groups.len() == 1 && groups[0] == (self.cur, 0, t),
                "host attention is single-session only"
            );
            self.host_attn(il, t, o)?;
        } else if t <= K_MMVQ_MAX || groups.len() > 1 {
            // P25b: one decode-attention call per group — each row batch
            // reads its own session's pools at that session's committed
            // depth, so rows of different conversations never see each
            // other.  Solo/verify pass a single (cur, 0, t) group and run
            // exactly the old call.
            let mut g_attn_ms = 0f64;
            for &(sess, off, rows) in groups {
                let (kv_stride, filled) = (
                    self.sessions[sess].pools[il].rows,
                    self.sessions[sess].pools[il].stored,
                );
                let (kp, vp) = (
                    self.sessions[sess].pools[il].k.as_mut_ptr(),
                    self.sessions[sess].pools[il]
                        .v
                        .as_ref()
                        .expect("v pool")
                        .as_mut_ptr(),
                );
                if self.env_dbg {
                    eprintln!("gemma4-dbg: attn_decode il {il} sess {sess} off {off} t {rows} n_kv {n_kv} hd {hd} stride {kv_stride} win {window} filled {filled}");
                }
                let qb = unsafe { (q as *mut u8).add(off * Q_HEADS * hd * 4) as *const f32 };
                let ob = unsafe { (o as *mut u8).add(off * Q_HEADS * hd * 4) as *mut f32 };
                let posb = unsafe { pos.add(off) };
                let ga0 = std::time::Instant::now();
                if let Some(kv_fmt) = layer_kv_fmt {
                    let abi = kv_fmt.tkn_abi_id().unwrap_or(0) as i32;
                    self.call(|c, strm| unsafe {
                        (self.tk.tk_gemma4_attn_decode_fmt.expect(
                            "gemma4 quantized attn kernels missing: rebuild libtalus_kernels",
                        ))(
                            c,
                            qb,
                            kp,
                            vp,
                            ob,
                            self.sc.attn_scratch.as_mut_ptr() as *mut f32,
                            rows as i32,
                            Q_HEADS as i32,
                            n_kv as i32,
                            hd as i32,
                            kv_stride as i32,
                            window,
                            filled as i32,
                            1.0,
                            posb,
                            abi,
                            strm,
                        )
                    })?;
                } else {
                    self.call(|c, strm| unsafe {
                        (self
                            .tk
                            .tk_gemma4_attn_decode
                            .expect("gemma4 attn kernels missing: rebuild libtalus_kernels"))(
                            c,
                            qb,
                            kp,
                            vp,
                            ob,
                            self.sc.attn_scratch.as_mut_ptr() as *mut f32,
                            rows as i32,
                            Q_HEADS as i32,
                            n_kv as i32,
                            hd as i32,
                            kv_stride as i32,
                            window,
                            filled as i32,
                            1.0,
                            posb,
                            strm,
                        )
                    })?;
                }

                g_attn_ms += ga0.elapsed().as_secs_f64() * 1e3;
            }
            if std::env::var_os("TALUS_GEMMA4_WIN_VERIFY_CHK").is_some() && groups.len() > 1 {
                eprintln!("gemma4 grp-attn il {il} t {t} kernel_ms {g_attn_ms:.2}");
            }
            if std::env::var_os("TALUS_GEMMA4_ATTN_PARITY").is_some() && t > 1 && groups.len() == 1
            {
                self.attn_row_parity(il, t)?;
            }
        } else if let Some(kv_fmt) = layer_kv_fmt {
            assert!(
                groups.len() == 1 && groups[0].1 == 0 && groups[0].2 == t,
                "the quantized prefill path is single-sequence; windows stay <= K_MMVQ_MAX"
            );
            let wmma_sess = groups[0].0;
            let (pool_rows, filled) = (
                self.sessions[wmma_sess].pools[il].rows,
                self.sessions[wmma_sess].pools[il].stored,
            );
            let (kp, vp) = (
                self.sessions[wmma_sess].pools[il].k.as_mut_ptr(),
                self.sessions[wmma_sess].pools[il]
                    .v
                    .as_ref()
                    .expect("v pool")
                    .as_mut_ptr(),
            );
            if kv_fmt == talus_core_api::KvFormat::F16
                && self.pf_wmma_attn
                && (hd == 256 || hd == 512)
                && self.tk.tk_gufo_wmma_attn.is_some()
            {
                let first_position = (filled - t) as i32;
                let ring = if full { 0 } else { pool_rows as i32 };
                self.call(|c, s| unsafe {
                    (self.tk.tk_gufo_wmma_attn.unwrap())(
                        c,
                        q as *const f32,
                        kp,
                        vp,
                        o as *mut f32,
                        t as i32,
                        Q_HEADS as i32,
                        n_kv as i32,
                        hd as i32,
                        first_position,
                        window,
                        ring,
                        s,
                    )
                })?;
            } else {
                let abi = kv_fmt.tkn_abi_id().unwrap_or(0) as i32;
                self.call(|c, s| unsafe {
                    (self.tk.tk_gemma4_attn_prefill_fmt.expect(
                        "gemma4 quantized prefill kernel missing: rebuild libtalus_kernels",
                    ))(
                        c,
                        q as *const f32,
                        kp,
                        vp,
                        o as *mut f32,
                        t as i32,
                        Q_HEADS as i32,
                        n_kv as i32,
                        hd as i32,
                        0,
                        window,
                        filled as i32,
                        pool_rows as i32,
                        1.0,
                        std::ptr::null(),
                        abi,
                        s,
                    )
                })?;
            }
        } else if self.pf_wmma_attn && (hd == 256 || hd == 512) {
            // GEMMA_MERGE_CHONK P0 #4: always read the chain's explicit session (`groups[0].0`),
            // never `self.cur`, so deep single-slot packed MTP cannot attend to stale session KV.
            assert!(
                groups.len() == 1 && groups[0].1 == 0 && groups[0].2 == t,
                "the WMMA prefill path is single-sequence; windows stay <= K_MMVQ_MAX"
            );
            let wmma_sess = groups[0].0;
            let (kv_stride, filled) = (
                self.sessions[wmma_sess].pools[il].rows,
                self.sessions[wmma_sess].pools[il].stored,
            );
            let _ = kv_stride;
            let (kp, vp) = (
                self.sessions[wmma_sess].pools[il].k.as_mut_ptr(),
                self.sessions[wmma_sess].pools[il]
                    .v
                    .as_ref()
                    .expect("v pool")
                    .as_mut_ptr(),
            );
            // P8: vendored gufo WMMA attention over binary16 KV mirrors. Sync
            // the rows [mirror_upto, stored) — normally just this chunk — then
            // run the tensor-core kernel across the same physical slots decode
            // reads in FP32. Row 0 of the chunk sits at logical position
            // `filled - t`; SWA layers keep their window over a ring pool.
            let (k16p, v16p, mir0, cnt) = {
                let p = &self.sessions[wmma_sess].pools[il];
                (
                    p.k16.as_mut_ptr(),
                    p.v16.as_mut_ptr(),
                    p.mirror_upto,
                    p.stored.saturating_sub(p.mirror_upto),
                )
            };
            // P29: the fused post-pass already wrote this chunk's mirror rows;
            // only rows behind it (lag from small tail chunks stored without
            // mirroring on the MMQ path) still need the sync chain.
            let m_cnt = if fused_kvpost {
                cnt.saturating_sub(t)
            } else {
                cnt
            };
            if m_cnt > 0 {
                let row_floats = (n_kv * hd) as i32;
                let ring_rows = if full {
                    0
                } else {
                    self.sessions[wmma_sess].pools[il].rows as i32
                };
                let t_mir0 = std::time::Instant::now();
                self.call(|c, s| unsafe {
                    (self
                        .tk
                        .tk_gemma4_kv_mirror
                        .expect("gemma4 kv mirror kernel missing: rebuild libtalus_kernels"))(
                        c,
                        kp as *const f32,
                        vp as *const f32,
                        k16p,
                        v16p,
                        mir0 as i64,
                        m_cnt as i64,
                        ring_rows,
                        row_floats,
                        s,
                    )
                })?;
                if ph_probe {
                    unsafe { hip_sys::hipDeviceSynchronize() };
                    eprintln!(
                        "gemma4-phase il {il} t {t} mirror {:.3}",
                        t_mir0.elapsed().as_secs_f64() * 1e3
                    );
                }
                if self.env_dbg && il == 5 {
                    let rb2 = (n_kv * hd) * 2;
                    unsafe {
                        hip_sys::hipDeviceSynchronize();
                        eprintln!(
                            "gemma4-dbg: il 5 MIRROR mir0 {mir0} cnt {cnt} hk16 {:016x} hv16 {:016x}",
                            dbg_hash((k16p as *const u8).add(mir0 as usize * rb2) as *const c_void, (cnt as usize) * rb2),
                            dbg_hash((v16p as *const u8).add(mir0 as usize * rb2) as *const c_void, (cnt as usize) * rb2)
                        );
                    }
                }
                if derived {
                    // rotated-dims layout ([slot][n_kv][2*pairs]); attention
                    // reads nothing outside that extent, so the full-width K
                    // halves the mirror just wrote are dead bytes.
                    let ring_rows = if full {
                        0
                    } else {
                        self.sessions[wmma_sess].pools[il].rows as i32
                    };
                    self.call(|c, s| unsafe {
                        (self
                            .tk
                            .tk_gemma4_kv_mirror_kder
                            .expect("gemma4 kder mirror missing: rebuild libtalus_kernels"))(
                            c,
                            kp as *const f32,
                            k16p,
                            mir0 as i64,
                            m_cnt as i64,
                            ring_rows,
                            n_kv as i32,
                            hd as i32,
                            self.global_pairs as i32,
                            s,
                        )
                    })?;
                }
            }
            self.sessions[wmma_sess].pools[il].mirror_upto =
                self.sessions[wmma_sess].pools[il].stored;
            let first_position = (filled - t) as i32;
            let ring = if full {
                0
            } else {
                self.sessions[wmma_sess].pools[il].rows as i32
            };
            if derived {
                // P19: prefill attention over the shrunk rotated-dims K cache;
                self.call(|c, s| unsafe {
                    (self
                        .tk
                        .tk_gufo_wmma_attn_derived
                        .expect("gemma4 derived attn missing: rebuild libtalus_kernels"))(
                        c,
                        q as *const f32,
                        k16p,
                        v16p,
                        o as *mut f32,
                        t as i32,
                        Q_HEADS as i32,
                        n_kv as i32,
                        hd as i32,
                        first_position,
                        self.global_pairs as i32,
                        s,
                    )
                })?;
            } else {
                self.call(|c, s| unsafe {
                    (self
                        .tk
                        .tk_gufo_wmma_attn
                        .expect("gemma4 wmma attn kernel missing: rebuild libtalus_kernels"))(
                        c,
                        q as *const f32,
                        k16p,
                        v16p,
                        o as *mut f32,
                        t as i32,
                        Q_HEADS as i32,
                        n_kv as i32,
                        hd as i32,
                        first_position,
                        window,
                        ring,
                        s,
                    )
                })?;
            }
        } else {
            debug_assert!(
                groups.len() == 1 && groups[0] == (self.cur, 0, t),
                "the FP32 prefill path is single-sequence; windows stay <= K_MMVQ_MAX"
            );
            let kp = self.sessions[self.cur].pools[il].k.as_mut_ptr();
            let vp = self.sessions[self.cur].pools[il]
                .v
                .as_ref()
                .expect("v pool")
                .as_mut_ptr();
            let filled = self.sessions[self.cur].pools[il].stored;
            self.call(|c, s| unsafe {
                (self
                    .tk
                    .tk_gemma4_attn_prefill
                    .expect("gemma4 attn kernels missing: rebuild libtalus_kernels"))(
                    c,
                    q as *const f32,
                    kp,
                    vp,
                    o as *mut f32,
                    t as i32,
                    Q_HEADS as i32,
                    n_kv as i32,
                    hd as i32,
                    p0 as i32,
                    window,
                    filled as i32,
                    self.sessions[self.cur].pools[il].rows as i32,
                    1.0,
                    std::ptr::null_mut(), // causal (drafter passes a mask later)
                    s,
                )
            })?;
        }
        if ph_probe {
            unsafe { hip_sys::hipDeviceSynchronize() };
            eprintln!(
                "gemma4-phase il {il} t {t} attnk {:.3}",
                t_attnk0.elapsed().as_secs_f64() * 1e3
            );
        }
        let t_oproj0 = std::time::Instant::now();

        if self.env_dbg && (il <= 5) {
            unsafe { hip_sys::hipDeviceSynchronize() };
            let on = f32s(o as *const c_void, t * 16 * hd);
            eprintln!(
                "gemma4-dbg: il {il} POST-ATTN o nan {} maxabs {:.4?} head16 {:?} ho {:016x}",
                on.iter().filter(|v| v.is_nan()).count(),
                on.iter()
                    .filter(|v| !v.is_nan())
                    .map(|v| v.abs())
                    .fold(0f32, |a, v| a.max(v)),
                &on[..on.len().min(8)],
                dbg_hash(o as *const c_void, t * 16 * hd * 4)
            );
        }
        // O-projection and γ-folded residual add.
        // The O-projection input has n_q(il) columns (up to 8192), far wider
        // than the hidden-width scratch; quantize it into the wide region
        // reserved at the tail of `xq` so rows never overrun neighbours.
        let wo = unsafe { &(*layer).attn_output };
        if self.pf_dense_ok(wo, t) {
            // P7: narrow [t][n_q] to binary16 (xh spans the widest n_q) and
            // run the F16 WMMA product instead of the chunked mmvq path.
            self.narrow_to(self.sc.xh.as_mut_ptr(), o as *const f32, t * meta.n_q(il))?;
            match (self.env_f16w, unsafe { (*layer).attn_o_h.as_ref() }) {
                (true, Some(h)) => self.project_f16_h(
                    h.as_mut_ptr(),
                    wo.n_out,
                    wo.n_in,
                    self.sc.xh.as_mut_ptr() as *const c_void,
                    self.sc.aux.as_mut_ptr(),
                    t,
                )?,
                _ => self.project_f16(
                    wo,
                    self.sc.xh.as_mut_ptr() as *const c_void,
                    self.sc.aux.as_mut_ptr(),
                    t,
                )?,
            }
        } else {
            let oq = unsafe {
                self.sc
                    .xq
                    .offset_f32((q8_1_bytes(h, t) + q8_1_bytes(2112, t)) / 4)
            };
            self.quantize(o as *const f32, oq, meta.n_q(il), t)?;
            self.project(wo, oq as *const c_void, self.sc.aux.as_mut_ptr(), t)?;
        }
        if self.env_dbg && (il <= 5) {
            unsafe { hip_sys::hipDeviceSynchronize() };
            let an = f32s(self.sc.aux.as_mut_ptr() as *const c_void, t * h);
            eprintln!(
                "gemma4-dbg: il {il} POST-O-PROJ aux nan {} maxabs {:.4?} ha {:016x} hx {:016x}",
                an.iter().filter(|v| v.is_nan()).count(),
                an.iter()
                    .filter(|v| !v.is_nan())
                    .map(|v| v.abs())
                    .fold(0f32, |a, v| a.max(v)),
                dbg_hash(self.sc.aux.as_mut_ptr() as *const c_void, t * h * 4),
                dbg_hash(
                    self.sc.xh.as_mut_ptr() as *const c_void,
                    t * meta.n_q(il) * 2 // f16 bytes exactly as narrow wrote them
                )
            );
        }
        if t == 1 {
            if let Ok(path) = std::env::var("TALUS_GEMMA4_AUX_DUMP") {
                unsafe { hip_sys::hipDeviceSynchronize() };
                let row = f32s(self.sc.aux.as_mut_ptr() as *const c_void, h);
                use std::io::Write as _;
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    let _ = f.write_all(by_f32(row));
                }
            }
        }
        // P35: fuse the post-attn norm with its residual axpy (one launch, one
        // fewer [t][h] round trip).  Bitwise tree copy; skipped whenever a
        // debug dump reads `aux` after the norm.  TALUS_GEMMA4_FUSE_POSTATTN=0
        // restores the pair.
        let fuse_pa = self.tk.tk_gemma4_post_attn_fuse.is_some()
            && !self.env_dbg
            && std::env::var_os("TALUS_GEMMA4_AUX_DUMP").is_none()
            && std::env::var_os("TALUS_GEMMA4_POSTATTN_DUMP").is_none()
            && !std::env::var_os("TALUS_GEMMA4_FUSE_POSTATTN").is_some_and(|v| v == "0");
        if fuse_pa {
            static PA: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            if PA.set(()).is_ok() {
                eprintln!("gemma4-fuse-pa: post-attn norm+residual fused");
            }
            self.call(|c, st| unsafe {
                (self.tk.tk_gemma4_post_attn_fuse.expect("gated"))(
                    c,
                    self.sc.aux.as_mut_ptr() as *mut f32,
                    (*layer).post_attention_norm.as_mut_ptr() as *const f32,
                    self.sc.stream.as_mut_ptr() as *mut f32,
                    gamma,
                    t as i64,
                    h as i64,
                    self.model.meta.rms_eps,
                    st,
                )
            })?;
        } else {
            self.rms_norm(
                self.sc.aux.as_mut_ptr(),
                Some(unsafe { &(*layer).post_attention_norm }),
                t,
                h,
            )?;
        }
        if let Ok(path) = std::env::var("TALUS_GEMMA4_POSTATTN_DUMP") {
            unsafe { hip_sys::hipDeviceSynchronize() };
            let all = f32s(self.sc.aux.as_mut_ptr() as *const c_void, t * h);
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = f.write_all(by_f32(all));
            }
        }
        if self.env_dbg && il == 1 {
            unsafe { hip_sys::hipDeviceSynchronize() };
            let an = f32s(self.sc.aux.as_mut_ptr() as *const c_void, t * h);
            let sn = f32s(self.sc.stream.as_mut_ptr() as *const c_void, t * h);
            eprintln!("gemma4-dbg: il 1 POST-RMS-POSTATTN aux nan {} tok0 [{}:{:?}] | stream-pre-axpy nan {} maxabs {:.4?}",
                an.iter().filter(|v| v.is_nan()).count(), 0, &an[..2],
                sn.iter().filter(|v| v.is_nan()).count(),
                sn.iter().filter(|v| !v.is_nan()).map(|v| v.abs()).fold(0f32, |a, v| a.max(v)));
        }
        if !fuse_pa {
            self.axpy(
                self.sc.stream.as_mut_ptr(),
                self.sc.aux.as_mut_ptr(),
                gamma,
                t * h,
            )?;
        }
        if let Ok(path) = std::env::var("TALUS_GEMMA4_ATTN_EXIT_DUMP") {
            unsafe { hip_sys::hipDeviceSynchronize() };
            let row0 = f32s(self.sc.stream.as_mut_ptr() as *const c_void, h);
            let row = f32s(
                unsafe { self.sc.stream.offset_f32((t - 1) * h) } as *const c_void,
                h,
            );
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = f.write_all(by_f32(row0));
                let _ = f.write_all(by_f32(row));
            }
        }
        if self.env_dbg && (il <= 5) {
            unsafe { hip_sys::hipDeviceSynchronize() };
            let sn = f32s(self.sc.stream.as_mut_ptr() as *const c_void, t * h);
            let row1 = f32s(self.sc.stream.as_mut_ptr() as *const c_void, t * h).to_vec();
            eprintln!(
                "gemma4-dbg: il {il} POST-RESID stream nan {} tok1-head {:?}",
                sn.iter().filter(|v| v.is_nan()).count(),
                &row1[(t - 1) * h..((t - 1) * h + 4).min(row1.len())]
            );
        }
        if ph_probe {
            unsafe { hip_sys::hipDeviceSynchronize() };
            eprintln!(
                "gemma4-phase il {il} t {t} oproj {:.3}",
                t_oproj0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(())
    }

    /// Stores `t` KV rows at the layer's write cursor of session `sess`;
    /// returns `(p0, wrapped)`. Global layers store a separate V buffer
    /// (weightless-normed raw `k_proj` rows, not the rope'd key).
    /// P25b: session-explicit — the batched decode window stores each
    /// group's rows into its own conversation's pools.
    fn store_kv_at(
        &mut self,
        il: usize,
        sess: usize,
        k: *mut c_void,
        v: *mut c_void,
        t: usize,
    ) -> Result<(usize, bool)> {
        let meta = self.model.meta.clone();
        let (p0, rows) = (
            self.sessions[sess].pools[il].next,
            self.sessions[sess].pools[il].rows,
        );
        let wrapped = p0 + t > rows;
        let kd = self.sessions[sess].pools[il].k.as_mut_ptr() as *mut u8;
        let vd = self.sessions[sess].pools[il]
            .v
            .as_ref()
            .expect("v pool")
            .as_mut_ptr() as *mut u8;
        if let Some(kv_fmt) = self.kv_layer_format(il) {
            let n_kv = meta.n_head_kv(il) as i32;
            let hd = meta.head_dim(il) as i32;
            let abi = kv_fmt.tkn_abi_id().unwrap_or(0) as i32;
            self.call(|c, s| unsafe {
                (self
                    .tk
                    .tk_gemma4_kv_store_fmt
                    .expect("gemma4 quantized kv store kernel missing: rebuild libtalus_kernels"))(
                    c,
                    k as *const f32,
                    v as *const f32,
                    kd as *mut c_void,
                    vd as *mut c_void,
                    t as i32,
                    n_kv,
                    hd,
                    p0 as i32,
                    rows as i32,
                    abi,
                    s,
                )
            })?;
        } else {
            let row_bytes = meta.n_head_kv(il) * meta.head_dim(il) * 4;
            let seg1 = (rows - p0).min(t);
            let s = self.stream;
            unsafe {
                hip_d2d_on(s, kd.add(p0 * row_bytes).cast(), k.cast(), seg1 * row_bytes)?;
                if !vd.is_null() {
                    hip_d2d_on(s, vd.add(p0 * row_bytes).cast(), v.cast(), seg1 * row_bytes)?;
                }
                if t > seg1 {
                    let seg2 = t - seg1;
                    hip_d2d_on(
                        s,
                        kd.cast(),
                        k.add(seg1 * row_bytes).cast(),
                        seg2 * row_bytes,
                    )?;
                    if !vd.is_null() {
                        hip_d2d_on(
                            s,
                            vd.cast(),
                            v.add(seg1 * row_bytes).cast(),
                            seg2 * row_bytes,
                        )?;
                    }
                }
            }
        }
        self.sessions[sess].pools[il].next = (p0 + t) % rows;
        self.sessions[sess].pools[il].stored += t;
        Ok((p0, wrapped))
    }

    // ---- MoE sub-layer ---------------------------------------------------

    /// MoE sub-layer: shared dense FFN, weight-folded router, top-8 routed
    /// experts (`tk_mmvq_ids` chains, `w2`/`y2` fusing gate *and* up into one
    /// launch), and the HF triple-norm combination
    /// `x += γ·rmsnorm(h1 + rmsnorm₂(Σₑ wₑ·scaleₑ·downₑ), post_ffw_norm)`.
    fn mlp_layer(&mut self, il: usize, t: usize, gamma: f32) -> Result<()> {
        let meta = self.model.meta.clone();
        let h = meta.n_embd;
        let layer: *const Gemma4Layer = &self.model.layers[il];
        let down_scale = unsafe { (*layer).exp_down.expert_scale.clone() };
        let xq = self.sc.xq.as_mut_ptr();
        let ph_probe = self.env_ph_probe;
        let t_sh0 = std::time::Instant::now();

        // Shared dense expert: h1 = rmsnorm₁(down(silu(gate)·up)).
        let n = self.sc.normed.as_mut_ptr();
        // P21b: fuse the fold epilogue into ONE vendored MoeFinish launch for
        // prefill chunks (combine + rms₂ + axpy + rms_postffw + axpy·γ, five
        // global-memory round trips -> one register-resident pass).  The
        // predicate must match `dev_combine` below exactly; small contexts and
        // every debug/dump mode keep the existing chain so decode bits never
        // move.  Numerics: same formulae, different reduction trees (sequential
        // slot fma + block-wide rms sums) — a prefill-class change gated like
        // the other fold flips; `TALUS_GEMMA4_MOE_FINISH=0` restores the old
        // chain bitwise.
        let use_finish = self.env_moe_finish
            && t >= group_min_tok()
            && h <= 6144
            && self.moe_combine
            && self.env_route_quiet
            && self.tk.tk_gufo_moe_finish.is_some();
        let wg = unsafe { &(*layer).sh_gate };
        let wu = unsafe { &(*layer).sh_up };
        let wd = unsafe { &(*layer).sh_down };
        // P7: same dense WMMA path as the attention projections — the GeGLU
        // product is re-narrowed for the down projection (its gate/up inputs
        // in `xh` are dead by then; stream order makes the reuse safe).
        let dense_sh =
            self.pf_dense_ok(wg, t) && self.pf_dense_ok(wu, t) && self.pf_dense_ok(wd, t);
        // P24: on the dense path the ffn-norm's f16 side store replaces the
        // separate narrowing launch (identical bits — RN-even either way).
        if dense_sh && self.tk.tk_rms_norm_to_half.is_some() {
            self.rms_norm_to_half(
                n,
                Some(self.sc.xh.as_mut_ptr()),
                self.sc.stream.as_mut_ptr(),
                Some(unsafe { &(*layer).ffn_norm }),
                t,
                h,
            )?;
        } else {
            self.rms_norm_to(
                n,
                self.sc.stream.as_mut_ptr(),
                unsafe { &(*layer).ffn_norm },
                t,
                h,
            )?;
            if dense_sh {
                self.narrow_to(self.sc.xh.as_mut_ptr(), n as *const f32, t * h)?;
            } else {
                self.quantize(n as *const f32, xq, h, t)?;
            }
        }
        // P24: the fused [gate | up] GEMM writes binary16 GeGLU rows straight
        // into `g` (aux) for the down projection — one launch replaces the two
        // projection GEMMs, gelu_mul, and the re-narrowing of their fp32 rows.
        let gu_slab = unsafe { &(*layer).sh_gate_up };
        let geglu = self.env_gelu_fuse
            && dense_sh
            && self.tk.tk_gufo_dense_ge_glu.is_some()
            && gu_slab.as_ref().is_some_and(|s| {
                s.n_in == h && s.n_out == 2 * meta.n_ffn_shared && s.n_out % 64 == 0
            });
        let g = self.sc.aux.as_mut_ptr();
        let u = self.sc.aux2.as_mut_ptr();
        if self.env_gelu_fuse && dense_sh && !geglu {
            static MISS: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            if MISS.set(()).is_ok() {
                eprintln!(
                    "gemma4-geglu: DISABLED — symbol {} slab {:?} (t {t})",
                    self.tk.tk_gufo_dense_ge_glu.is_some(),
                    gu_slab.as_ref().map(|s| (s.n_in, s.n_out))
                );
            }
        }
        // P33: run the shared-FFN branch (geglu + down) on the side stream so
        // it overlaps the expert chain (ein norm → router → grouped experts).
        // Dependencies are disjoint after `xh` is ready: geglu/sh_down write
        // aux/aux2, the expert chain writes ein/normed/ids/eo — and MoeFinish
        // joins them.  Same kernels in the same order per stream, so this is
        // bitwise by construction; the expert branch's f16 activations move to
        // `xh2` because `xh` stays live for geglu.  Kill switch
        // TALUS_GEMMA4_FFN_OVERLAP=0.
        let overlap = self.env_ffn_overlap
            && geglu
            && use_finish
            && self.moe_grouped
            && t >= group_min_tok()
            && !self.ffn_side.is_null();
        if self.env_shape_dump {
            static GATEDBG: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            if GATEDBG.set(()).is_ok() {
                eprintln!(
                    "overlap-gate env {} geglu {} finish {} grouped {} side_null {}",
                    self.env_ffn_overlap,
                    geglu,
                    use_finish,
                    self.moe_grouped,
                    self.ffn_side.is_null()
                );
            }
        }
        if overlap {
            static OVLP: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            if OVLP.set(()).is_ok() {
                eprintln!("gemma4-ffn-overlap: shared FFN on side stream active (il {il} t {t})");
            }
            let st = unsafe {
                hip_sys::hipEventRecord(
                    self.ev_fork as hip_sys::hipEvent_t,
                    self.stream as hip_sys::hipStream_t,
                )
            };
            debug_assert_eq!(st, hip_sys::hipSuccess);
            let st = unsafe {
                hip_sys::hipStreamWaitEvent(
                    self.ffn_side as hip_sys::hipStream_t,
                    self.ev_fork as hip_sys::hipEvent_t,
                    0,
                )
            };
            debug_assert_eq!(st, hip_sys::hipSuccess);
        }
        let ffn_stream = if overlap { self.ffn_side } else { self.stream };
        if geglu {
            static ONCE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            if ONCE.set(()).is_ok() {
                eprintln!("gemma4-geglu: fused [gate|up] GEMM active il {il} t {t}");
            }
            let s = gu_slab.as_ref().unwrap();
            if self.env_shape_dump {
                eprintln!("shape-dump geglu m={} n_out={} n_in={}", t, s.n_out, s.n_in);
            }
            let gu_h = if self.env_f16w {
                unsafe { (*layer).sh_gate_up_h.as_ref() }
            } else {
                None
            };
            self.call_on(ffn_stream, |c, st| unsafe {
                match (self.env_f16w, gu_h) {
                    (true, Some(h)) => (self.tk.tk_gufo_dense_ge_glu_h.expect("f16w gated"))(
                        c,
                        h.as_mut_ptr(),
                        self.sc.xh.as_mut_ptr() as *const c_void,
                        g,
                        t as i64,
                        s.n_out as i64,
                        s.n_in as i64,
                        0,
                        st,
                    ),
                    _ => (self.tk.tk_gufo_dense_ge_glu.unwrap())(
                        c,
                        s.dev,
                        self.sc.xh.as_mut_ptr() as *const c_void,
                        g,
                        t as i64,
                        s.n_out as i64,
                        s.n_in as i64,
                        0,
                        st,
                    ),
                }
            })?;
            self.project_f16_on(ffn_stream, wd, g, u, t)?;
            if overlap {
                let st = unsafe {
                    hip_sys::hipEventRecord(
                        self.ev_join as hip_sys::hipEvent_t,
                        self.ffn_side as hip_sys::hipStream_t,
                    )
                };
                debug_assert_eq!(st, hip_sys::hipSuccess);
            }
        } else if dense_sh {
            self.project_f16(wg, self.sc.xh.as_mut_ptr() as *const c_void, g, t)?;
            self.project_f16(
                wu,
                self.sc.xh.as_mut_ptr() as *const c_void,
                self.sc.eo.as_mut_ptr(),
                t,
            )?;
            self.gelu_mul(
                g,
                self.sc.eo.as_mut_ptr() as *const c_void,
                t * meta.n_ffn_shared,
            )?;
            self.narrow_to(
                self.sc.xh.as_mut_ptr(),
                g as *const f32,
                t * meta.n_ffn_shared,
            )?;
            self.project_f16(wd, self.sc.xh.as_mut_ptr() as *const c_void, u, t)?;
        } else {
            self.project(wg, xq as *const c_void, g, t)?;
            self.project(wu, xq as *const c_void, self.sc.eo.as_mut_ptr(), t)?;
            self.gelu_mul(
                g,
                self.sc.eo.as_mut_ptr() as *const c_void,
                t * meta.n_ffn_shared,
            )?;
            self.quantize(g as *const f32, xq, meta.n_ffn_shared, t)?;
            self.project(wd, xq as *const c_void, u, t)?;
        }
        // P21b: with the fused finish the raw shared-down output stays in `u`
        // — MoeFinish applies rms(·)·post_ffw_norm_1 itself.
        if !use_finish {
            self.rms_norm(u, Some(unsafe { &(*layer).post_ffw_norm_1 }), t, h)?;
            // u = h1
        }
        if ph_probe {
            unsafe { hip_sys::hipDeviceSynchronize() };
            eprintln!(
                "gemma4-phase il {il} t {t} shared {:.3}",
                t_sh0.elapsed().as_secs_f64() * 1e3
            );
        }
        let t_router0 = std::time::Instant::now();
        if let Ok(path) = std::env::var("TALUS_GEMMA4_H1_DUMP") {
            unsafe { hip_sys::hipDeviceSynchronize() };
            let row0 = f32s(u as *const c_void, h);
            let row = f32s(
                unsafe { self.sc.aux2.offset_f32((t - 1) * h) } as *const c_void,
                h,
            );
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = f.write_all(by_f32(row0));
                let _ = f.write_all(by_f32(row));
            }
        }

        // Router and experts consume `ein = rmsnorm(stream, pre_ffw_norm_2)`;
        // the router's `scale` and `hidden^-0.5` gains are folded into its
        // projection columns at load time.
        let ein = self.sc.ein.as_mut_ptr();
        self.rms_norm_to(
            ein,
            self.sc.stream.as_mut_ptr(),
            unsafe { &(*layer).pre_ffw_norm_2 },
            t,
            h,
        )?;
        // HF's router norm is WEIGHTLESS (router.norm has no gain vector); its
        // `scale` vector and the 1/sqrt(hidden) temperature ride the
        // projection columns (folded at load).  `normed` is free here: the
        // dense FFN consumed and re-quantized it above.
        let rn = self.sc.normed.as_mut_ptr();
        // NOTE: this pair is NOT fused into one out-of-place norm — the
        // in-place tk_rms_norm and rms_norm_to kernels use different
        // reduction trees, and the swap measurably moved router-logit bits
        // (pp2k generation diverged at identical config, 2026-12-15).  The
        // d2d + in-place norm stay bitwise.
        // P35: d2d + in-place norm collapse into one out-of-place launch with
        // the IN-PLACE kernel's tree (the banned rms_norm_to has a different
        // one).  TALUS_GEMMA4_FUSE_ROUTERPREP=0 restores the pair.
        if self.tk.tk_gemma4_router_prep.is_some()
            && !std::env::var_os("TALUS_GEMMA4_FUSE_ROUTERPREP").is_some_and(|v| v == "0")
        {
            static RP: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            if RP.set(()).is_ok() {
                eprintln!("gemma4-fuse-rp: router-prep norm fused");
            }
            self.call(|c, st| unsafe {
                (self.tk.tk_gemma4_router_prep.expect("gated"))(
                    c,
                    self.sc.stream.as_mut_ptr() as *const f32,
                    rn as *mut f32,
                    t as i64,
                    h as i64,
                    self.model.meta.rms_eps,
                    st,
                )
            })?;
        } else {
            hip_d2d(rn, self.sc.stream.as_mut_ptr(), t * h * 4)?;
            self.rms_norm(rn, None, t, h)?;
        }
        // Router logits via the FP32 matvec family (`tk_mmvq` has no F32
        // path); the experts quantize their own inputs from `ein` below.
        let rl = self.sc.router.as_mut_ptr();
        let rp = unsafe { (*layer).router.dev } as *const f32;
        let ne = meta.n_experts;
        let ne_i = ne as i32;
        // P17: device-side routing when the f16 grouped combine path consumes
        // ids/weights.  The kernel mirrors gufo's TopKRow (wave argmax rounds,
        // lower-id tie-break, softmax over the chosen logits) and folds each
        // expert's down scale into the combine weights, so router logits never
        // make the D2H → host top-k → H2D round trip; `counts` is atomicAdd'd
        // into pf_counts for route_compact.  Numerics differ from the host f64
        // renorm (f32 rounding, exact-tie order), so this path is opt-in behind
        // TALUS_GEMMA4_ROUTE_DEV and quality-gated; every consumer that needs
        // the HOST arrays (debug ckpts, dumps, MMQ grouped sort, host fold)
        // stays on the host branch.
        let lq = unsafe { (*layer).exp_gate_up.qtype } as i32;
        let dq = unsafe { (*layer).exp_down.qtype } as i32;
        // Q4_0 pair included: routing/combine are format-agnostic, and the
        // grouped body now covers it (P6 f16 WMMA decodes kQ4_0 natively).
        let route_qtypes = (matches!(lq, 12 | 13) && matches!(dq, 7 | 8)) || (lq == 2 && dq == 2);
        // P26a: device routing for small windows too.  Below `group_min_tok()`
        // the expert path is per-token (`tk_mmvq_ids` reads `ids.dev` directly)
        // and the dev-combine fold consumes the scale-folded `moe_w.dev` the
        // route kernel writes, so the host branch only adds the D2H → host
        // top-k → H2D round trip: a sync bubble per layer at every t<8 decode
        // and a hard blocker for whole-step graph capture.  Numerics are the
        // same P17 class as the grouped path (f32 device softmax + wave-argmax
        // tie order vs the host f64 sort), already quality-gated;
        // TALUS_GEMMA4_ROUTE_DEV=0 restores the host round trip everywhere.
        let route_dev_on = self.route_dev
            && route_qtypes
            && self.env_route_quiet
            && ((self.moe_combine && self.moe_grouped && t >= group_min_tok() && self.env_pf_f16)
                || (t < group_min_tok() && self.moe_combine));
        if t <= 8 {
            self.call(|c, s| unsafe {
                (self.tk.tk_f32_matvec_rows_n)(
                    c,
                    rp,
                    rn as *const f32,
                    rl as *mut f32,
                    h as i32,
                    ne_i,
                    t as i32,
                    s,
                )
            })?;
        } else if route_dev_on && self.router_blas && self.tk.tk_f32_sgemm.is_some() {
            // P18: the tuned BLAS SGEMM for the router logits.  The scalar tiled
            // kernel is grid-starved at this shape (N=128 → a 2×16-block grid on
            // 40 CUs, ~0.7 TFLOPS); gufo runs the same product through hipBLAS
            // SGEMM at ~3.8 TFLOPS.  Reduction order differs from the scalar
            // kernel (last-bit logits may move), so it rides the P17 opt-in gate
            // with its own kill switch TALUS_GEMMA4_ROUTER_BLAS=0.
            let sgemm = self.tk.tk_f32_sgemm.expect("checked above");
            self.call(|c, s| unsafe {
                sgemm(
                    c,
                    rp,
                    rn as *const f32,
                    rl as *mut f32,
                    h as i32,
                    ne_i,
                    t as i32,
                    s,
                )
            })?;
        } else {
            self.call(|c, s| unsafe {
                (self.tk.tk_f32_matmul)(
                    c,
                    rp,
                    rn as *const f32,
                    rl as *mut f32,
                    h as i32,
                    ne_i,
                    t as i32,
                    s,
                )
            })?;
        }
        let rt_t0 = std::time::Instant::now();
        if route_dev_on {
            // Stream-ordered zero of the count accumulator: a default-stream
            // hipMemset would act as a two-way full-device barrier against the
            // engine stream on EVERY layer (~960x per pp32k run — measured
            // 2.7x TTFT collapse), and could even land after the atomicAdds.
            let st = unsafe {
                hip_sys::hipMemsetAsync(
                    self.sc.pf_counts.as_mut_ptr(),
                    0,
                    ne * 4,
                    self.stream as hip_sys::hipStream_t,
                )
            };
            debug_assert_eq!(st, hip_sys::hipSuccess);
            let ds = unsafe { (*layer).exp_down.expert_scale_dev.as_ref() }
                .map_or(std::ptr::null::<f32>(), |b| b.as_mut_ptr() as *const f32);
            let ids_dev = self.sc.ids.as_mut_ptr();
            let mw_dev = self.sc.moe_w.as_mut_ptr();
            let cnt_dev = self.sc.pf_counts.as_mut_ptr();
            let route_fn = self
                .tk
                .tk_gemma4_route_topk
                .expect("route_dev gated on symbol");
            self.call(|c, s| unsafe {
                route_fn(
                    c,
                    rl as *const f32,
                    ds,
                    ids_dev as *mut i32,
                    mw_dev as *mut f32,
                    cnt_dev as *mut u32,
                    t as i32,
                    ne_i,
                    K_TOP_K as i32,
                    s,
                )
            })?;
        } else {
            hip_d2h(by_f32_mut(&mut self.sc.router_host[..t * ne]), rl)?;
            if let Ok(path) = std::env::var("TALUS_GEMMA4_ROUTE_DUMP") {
                use std::io::Write as _;
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    let _ = f.write_all(by_f32(&self.sc.router_host[..t * ne]));
                }
            }
            self.route_topk(t);
        }
        if std::env::var_os("TALUS_GEMMA4_PF_RTT").is_some() {
            eprintln!(
                "gemma4-rtt il {il} t {t} route_ms {:.3}",
                rt_t0.elapsed().as_secs_f64() * 1e3
            );
        }
        if ph_probe {
            unsafe { hip_sys::hipDeviceSynchronize() };
            eprintln!(
                "gemma4-phase il {il} t {t} router {:.3}",
                t_router0.elapsed().as_secs_f64() * 1e3
            );
        }
        let t_exp0 = std::time::Instant::now();
        if let Ok(path) = std::env::var("TALUS_GEMMA4_EIN_DUMP") {
            unsafe { hip_sys::hipDeviceSynchronize() };
            let all = f32s(self.sc.ein.as_mut_ptr() as *const c_void, t * h);
            use std::io::Write as _;
            if let Ok(mut fd) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = fd.write_all(by_f32(all));
            }
        }

        // Routed experts, per token: one fused gate+up `mmvq_ids` (shared
        // input column, `w2` = up rows of the same slab), flat silu-mul, then
        // the down `mmvq_ids` with per-id input columns. v1 correctness over
        // launch economy — a grouped prefill path is a follow-up.
        // P4: with the device combine enabled, `eo` is fully written by both
        // expert paths (per-token slot rows, or the grouped down product
        // scattered through `slot_of`) and the fold runs on-GPU — no memset,
        // no D2H.  Debug/dump paths read `eo_host`, so they force the host fold.
        let dev_combine = self.moe_combine
            && !self.env_dbg
            && std::env::var_os("TALUS_GEMMA4_ROUTE_DUMP").is_none()
            && std::env::var_os("TALUS_GEMMA4_EO_DUMP").is_none();
        if !dev_combine {
            unsafe { hip_sys::hipMemset(self.sc.eo.as_mut_ptr(), 0, (t * K_TOP_K * h * 4) as _) };
        }
        let sparse_pair = self.model.layers[il].sparse_expert_pair;
        let want_dn_pad =
            self.moe_grouped && t >= group_min_tok() && self.mmq_ok && self.dn_kpad > 0;
        let sparse_pad = want_dn_pad
            .then(|| self.model.layers[il].sparse_dn_pad)
            .flatten();
        let mut sparse_pinned = false;
        if let Some((gu_s, dn_s)) = sparse_pair {
            if self.guard_active && sparse_pad.is_none() {
                if let Some(guard_fn) = self.tk.tk_expert_residency_guard {
                    let gp_opt = self
                        .expert_cache
                        .lock()
                        .ok()
                        .and_then(|g| g.as_ref().and_then(|ec| ec.guard_pair_ptrs(gu_s, dn_s)));
                    if let Some(gp) = gp_opt {
                        let rc = unsafe {
                            guard_fn(
                                self.ctx,
                                self.sc.ids.as_mut_ptr() as *mut i32,
                                (t * K_TOP_K) as i32,
                                gp.resident_a,
                                gp.resident_b,
                                gp.n_experts,
                                gp.fallback_ptr,
                                gp.layer_id,
                                gp.miss_count,
                                gp.miss_pairs,
                                gp.max_misses,
                                self.stream,
                            )
                        };
                        if rc != talus_kernels_sys::TK_OK {
                            return Err(invalid(format!(
                                "gemma4 tk_expert_residency_guard failed: {rc}"
                            )));
                        }
                    }
                }
            } else {
                let mut ec_g = self.expert_cache.lock().unwrap();
                let mut es_g = self.expert_source.lock().unwrap();
                if let (Some(ec), Some(es)) = (ec_g.as_mut(), es_g.as_mut()) {
                    let need_fault = !ec.layer_all_resident(gu_s)
                        || !ec.layer_all_resident(dn_s)
                        || sparse_pad.is_some_and(|ps| !ec.layer_all_resident(ps));
                    if need_fault {
                        let n_ids = t * K_TOP_K;
                        let mut h_ids = vec![0i32; n_ids];
                        let cp_rc = unsafe {
                            hip_sys::hipMemcpyAsync(
                                h_ids.as_mut_ptr() as *mut c_void,
                                self.sc.ids.as_ptr(),
                                n_ids * 4,
                                hip_sys::hipMemcpyDeviceToHost,
                                self.stream as _,
                            )
                        };
                        if cp_rc != hip_sys::hipSuccess {
                            return Err(CoreError::HipError {
                                code: cp_rc.0,
                                message: "gemma4 sparse route ids hipMemcpyAsync D2H".into(),
                            });
                        }
                        let sy_rc = unsafe { hip_sys::hipStreamSynchronize(self.stream as _) };
                        if sy_rc != hip_sys::hipSuccess {
                            return Err(CoreError::HipError {
                                code: sy_rc.0,
                                message: "gemma4 sparse route ids hipStreamSynchronize".into(),
                            });
                        }
                        h_ids.sort_unstable();
                        h_ids.dedup();
                        ec.pin_layer(gu_s);
                        ec.pin_layer(dn_s);
                        if let Some(ps) = sparse_pad {
                            ec.pin_layer(ps);
                        }
                        sparse_pinned = true;
                        let r = ec
                            .ensure_experts(gu_s, &h_ids, es)
                            .and_then(|_| ec.ensure_experts(dn_s, &h_ids, es))
                            .and_then(|_| {
                                if let Some(ps) = sparse_pad {
                                    ec.ensure_experts(ps, &h_ids, es).map(|_| ())
                                } else {
                                    Ok(())
                                }
                            });
                        if let Err(err) = r {
                            ec.unpin_layer(gu_s);
                            ec.unpin_layer(dn_s);
                            if let Some(ps) = sparse_pad {
                                ec.unpin_layer(ps);
                            }
                            return Err(invalid(err));
                        }
                    }
                }
            }
        }
        let exp_res = if self.moe_grouped && t >= group_min_tok() {
            // P2: expert-sorted rows through two grouped MMQ products — one
            // launch per projection instead of 2t `tk_mmvq_ids` calls.
            self.experts_grouped(
                il,
                t,
                dev_combine,
                route_dev_on,
                if overlap {
                    self.sc.xh2.as_mut_ptr()
                } else {
                    self.sc.xh.as_mut_ptr()
                },
            )
        } else {
            self.experts_pertoken(il, t)
        };
        if sparse_pinned {
            if let Some((gu_s, dn_s)) = sparse_pair {
                if let Ok(mut ec_g) = self.expert_cache.lock() {
                    if let Some(ec) = ec_g.as_mut() {
                        ec.unpin_layer(gu_s);
                        ec.unpin_layer(dn_s);
                        if let Some(ps) = sparse_pad {
                            ec.unpin_layer(ps);
                        }
                    }
                }
            }
        }
        exp_res?;
        if ph_probe {
            unsafe { hip_sys::hipDeviceSynchronize() };
            eprintln!(
                "gemma4-phase il {il} t {t} experts {:.3}",
                t_exp0.elapsed().as_secs_f64() * 1e3
            );
        }
        if overlap {
            // Join: MoeFinish (below) consumes the side branch's `u`.
            let st = unsafe {
                hip_sys::hipStreamWaitEvent(
                    self.stream as hip_sys::hipStream_t,
                    self.ev_join as hip_sys::hipEvent_t,
                    0,
                )
            };
            debug_assert_eq!(st, hip_sys::hipSuccess);
        }
        let t_fold0 = std::time::Instant::now();

        // Host fold Σ wₑ·gainₑ·eoₑ → routed rows → h₂ = rmsnorm₂(routed);
        // then x += γ·rmsnorm(h1 + h₂, post_ffw_norm).
        let n_eo = t * K_TOP_K * h;
        let dbg_all = std::env::var_os("TALUS_GEMMA4_ROUTE_DUMP").is_some();
        if self.env_dbg && (dbg_all || il <= 1) {
            let rh = &self.sc.router_host[..t * ne];
            let en = self.sc.eo_host[..n_eo]
                .iter()
                .filter(|v| v.is_nan())
                .count();
            let emx = self.sc.eo_host[..n_eo]
                .iter()
                .filter(|v| !v.is_nan())
                .map(|v| v.abs())
                .fold(0f32, |a, v| a.max(v));
            let wh = &self.sc.weights_host[..t * K_TOP_K];
            let ds_nan = down_scale
                .as_ref()
                .map_or(0, |v| v.iter().filter(|x| x.is_nan()).count());
            let ds_mx = down_scale.as_ref().map_or(0f32, |v| {
                v.iter()
                    .filter(|x| !x.is_nan())
                    .map(|x| x.abs())
                    .fold(0f32, |a, b| a.max(b))
            });
            eprintln!(
                "gemma4-ckpt il {il} down_scale nan {ds_nan} maxabs {ds_mx:.4?} selected {:?}",
                down_scale
                    .as_ref()
                    .map(|v| self.sc.ids_host[..t * K_TOP_K]
                        .iter()
                        .map(|&i| v[i as usize])
                        .collect::<Vec<_>>())
                    .unwrap_or_default()
            );
            eprintln!("gemma4-ckpt il {il} router nan {}/{} maxabs {:.4?} | eo nan {n_eo} {en} maxabs {:.4?} | w nan {:?} wv {:?} ids {:?}",
                rh.iter().filter(|v| v.is_nan()).count(), rh.len(),
                rh.iter().filter(|v| !v.is_nan()).map(|v| v.abs()).fold(0f32, |a, v| a.max(v)),
                emx,
                wh.iter().filter(|v| v.is_nan()).count(),
                wh.iter().map(|v| (v * 1e4).round() / 1e4).collect::<Vec<_>>(),
                &self.sc.ids_host[..t * K_TOP_K]);
        }
        let rbuf = self.sc.ein.as_mut_ptr(); // ein dead after expert gate/up quant
        if dev_combine {
            // P4: pre-multiply the router weights by each slot's expert down
            // scale into a small `[t·K_TOP_K]` vector, then ONE device combine
            // launch (vec4 for k=8) writes the routed rows straight into the
            // reused `ein` buffer — replacing the per-MoE-layer
            // [t][8][h] D2H + host fold + H2D round trip.  The zeroed
            // `moe_zero` satisfies the vec4 path's nonnull-shared requirement;
            // adding exact zeros is bit-neutral.  With P17 device routing the
            // route kernel already folded the down scales into `moe_w.dev`, so
            // the host fold + upload is skipped entirely.
            if !route_dev_on {
                let n = t * K_TOP_K;
                let ids = &self.sc.ids_host[..n];
                let wts = &mut self.sc.moe_w_host[..n];
                for (s, &id) in ids.iter().enumerate() {
                    wts[s] = self.sc.weights_host[s]
                        * down_scale.as_ref().map_or(1.0, |d| d[id as usize]);
                }
                hip_h2d(self.sc.moe_w.as_mut_ptr(), by_f32(&self.sc.moe_w_host[..n]))?;
            }
            if use_finish {
                // P21b: one register-resident pass replaces combine + rms₂ +
                // axpy + rms_postffw + axpy·γ (see the predicate above).
                let finish = self
                    .tk
                    .tk_gufo_moe_finish
                    .expect("use_finish implies the symbol");
                let (n1p, n2p, npp) = unsafe {
                    (
                        (*layer).post_ffw_norm_1.as_mut_ptr() as *const f32,
                        (*layer).post_ffw_norm_2.as_mut_ptr() as *const f32,
                        (*layer).post_ffw_norm.as_mut_ptr() as *const f32,
                    )
                };
                let eps = self.model.meta.rms_eps;
                self.call(|c, s| unsafe {
                    finish(
                        c,
                        u as *const f32,
                        self.sc.eo.as_mut_ptr() as *const f32,
                        self.sc.moe_w.as_mut_ptr() as *const f32,
                        n1p,
                        n2p,
                        npp,
                        1.0,
                        self.sc.stream.as_mut_ptr() as *mut f32,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        t as i64,
                        h as i64,
                        K_TOP_K as i32,
                        eps,
                        s,
                    )
                })?;
            } else {
                self.call(|c, s| unsafe {
                    (self.tk.tk_moe_combine_multi)(
                        c,
                        self.sc.eo.as_mut_ptr() as *const f32,
                        self.sc.moe_w.as_mut_ptr() as *const f32,
                        self.sc.moe_zero.as_mut_ptr() as *const f32,
                        rbuf as *mut f32,
                        h as i64,
                        K_TOP_K as i32,
                        t as i32,
                        s,
                    )
                })?;
            }
        } else {
            let eo_dev = self.sc.eo.as_mut_ptr();
            let eo_slice = unsafe {
                std::slice::from_raw_parts_mut(self.sc.eo_host.as_mut_ptr() as *mut u8, n_eo * 4)
            };
            hip_d2h(eo_slice, eo_dev)?;
            if let Ok(path) = std::env::var("TALUS_GEMMA4_EO_DUMP") {
                // All slot rows for this step: [t][K_TOP_K][h].
                use std::io::Write as _;
                if let Ok(mut fd) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    let _ = fd.write_all(by_f32(&self.sc.eo_host[..n_eo]));
                }
            }
            let mut routed = vec![0f32; t * h];
            // Grouped path: `eo` rows are in expert-sorted order — map each natural
            // slot to its sorted row via `slot_pos_host` (identity otherwise).
            let grouped_ran = self.moe_grouped && t >= group_min_tok();
            for tt in 0..t {
                for j in 0..K_TOP_K {
                    let s = tt * K_TOP_K + j;
                    let id = self.sc.ids_host[s] as usize;
                    let w = self.sc.weights_host[s] * down_scale.as_ref().map_or(1.0, |s| s[id]);
                    let row = if grouped_ran {
                        self.sc.slot_pos_host[s] as usize
                    } else {
                        s
                    };
                    for d in 0..h {
                        routed[tt * h + d] += w * self.sc.eo_host[row * h + d];
                    }
                }
            }
            hip_h2d(rbuf, by_f32(&routed))?;
        }
        if !use_finish {
            self.rms_norm(rbuf, Some(unsafe { &(*layer).post_ffw_norm_2 }), t, h)?; // h2
            if let Ok(path) = std::env::var("TALUS_GEMMA4_H2_DUMP") {
                unsafe { hip_sys::hipDeviceSynchronize() };
                let row0 = f32s(rbuf as *const c_void, h);
                let row = f32s(
                    unsafe { self.sc.ein.offset_f32((t - 1) * h) } as *const c_void,
                    h,
                );
                use std::io::Write as _;
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    let _ = f.write_all(by_f32(row0));
                    let _ = f.write_all(by_f32(row));
                }
            }
            self.axpy(u, rbuf, 1.0, t * h)?; // u = h1 + h2
            self.rms_norm(u, Some(unsafe { &(*layer).post_ffw_norm }), t, h)?;
            self.axpy(self.sc.stream.as_mut_ptr(), u, gamma, t * h)?;
        }
        if ph_probe {
            unsafe { hip_sys::hipDeviceSynchronize() };
            eprintln!(
                "gemma4-phase il {il} t {t} fold {:.3}",
                t_fold0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(())
    }

    /// Grouped routed experts for prefill chunks ≥ `group_min_tok()` (P2, P25b):
    /// the `t·K_TOP_K` slots are counting-sorted by expert on the host, the
    /// activations quantized once into MMQ-layout q8_1 rows in that order
    /// (`tk_q36_mmq_quantize`), and each projection runs as ONE grouped
    /// llama.cpp MMQ product (`tk_prefill_moe_mmq` via [`crate::pf_plans`]) —
    /// two launches instead of 2t `tk_mmvq_ids` calls, and each expert's slab
    /// is read once per chunk instead of once per routed token.
    ///
    /// The gate/up product writes the full-width `[2f]` slab rows in sorted
    /// order (identity dst map); a pair of [`tk_gather_rows`] de-interleaves
    /// the gate/up halves and `tk_gelu_mul` finishes the activation.  The down
    /// product's dst map depends on [`natural_out`]: with the P4 device
    /// combine it scatters each sorted row back to its natural slot through
    /// the packet's `slot_of` array (MMQ write-back stores input row `j` at
    /// output row `ids[j]`, the exact inverse of the counting sort), so the
    /// combine reads `eo` as `[t][K_TOP_K][h]`; otherwise it runs with an
    /// identity map (sorted-order output) and the host-side Σ wₑ·scaleₑ fold
    /// re-indexes each slot's row through [`Scratch::slot_pos_host`].  Its K
    /// (`n_ffn_expert` = 704) is not a multiple of MMQ's 256-wide K tile, so
    /// the product runs on the zero-padded slab copy
    /// ([`Gemma4Engine::dn_pad`], K → 768) built at load.
    ///
    /// Numerics: same q8_1 rounding and MMQ tile math as the other engines'
    /// grouped prefill, but NOT bitwise identical to `tk_mmvq_ids` (tile
    /// order differs); gated by `group_min_tok()` (P25b lowers it for batched windows).
    fn experts_grouped(
        &mut self,
        il: usize,
        t: usize,
        natural_out: bool,
        counts_ready: bool,
        xh_in: *mut c_void,
    ) -> Result<()> {
        // P6: the vendored gufo binary16 WMMA routed prefill replaces the q8_1
        // MMQ pair when the layer's expert formats are supported and the
        // device combine consumes `eo` in natural slot order (the f16 down
        // product scatters there directly).  Kill switch
        // TALUS_GEMMA4_PF_F16=0 restores the MMQ path.  Numerics move at the
        // binary16 level (fp16 activations instead of q8_1) — quality gated,
        // see docs/ENGINE-BRINGUP.md.  TALUS_GEMMA4_PF_XCHECK=1 runs both
        // paths per layer and reports the eo deltas (port ground truth).
        let l0: *const Gemma4Layer = &self.model.layers[il];
        let gu_qt = unsafe { (*l0).exp_gate_up.qtype } as i32;
        let dn_qt = unsafe { (*l0).exp_down.qtype } as i32;
        let f16_ok = std::env::var("TALUS_GEMMA4_PF_F16")
            .map(|v| v != "0")
            .unwrap_or(true)
            && natural_out
            // QAT smart-Q4_0 pair: the routed kernel decodes kQ4_0 natively
            // (glue maps ggml type 2); expert K dims are exact 64-stages.
            && ((matches!(gu_qt, 12 | 13) && matches!(dn_qt, 7 | 8))
                || (gu_qt == 2 && dn_qt == 2));
        if f16_ok && std::env::var_os("TALUS_GEMMA4_PF_XCHECK").is_none() {
            return self.experts_grouped_f16(il, t, counts_ready, xh_in);
        }
        if f16_ok && self.mmq_ok {
            // xcheck: f16 into `eo`, snapshot, then the MMQ body recomputes it;
            // report per-layer max|Δ| and element counts.
            self.experts_grouped_f16(il, t, counts_ready, xh_in)?;
            unsafe { hip_sys::hipDeviceSynchronize() };
            let h0 = self.model.meta.n_embd;
            let n_eo_x = t * K_TOP_K * h0;
            let mut snap_a = vec![0f32; n_eo_x];
            hip_d2h(by_f32_mut(&mut snap_a), self.sc.eo.as_mut_ptr())?;
            self.experts_grouped_mmq(il, t, natural_out)?;
            unsafe { hip_sys::hipDeviceSynchronize() };
            let mut snap_b = vec![0f32; n_eo_x];
            hip_d2h(by_f32_mut(&mut snap_b), self.sc.eo.as_mut_ptr())?;
            let mut mx = 0f32;
            let (mut big, mut tiny) = (0usize, 0usize);
            for (a, b) in snap_a.iter().zip(&snap_b) {
                let d = (a - b).abs();
                if d > mx {
                    mx = d;
                }
                if d > 1e-2 {
                    big += 1;
                } else if d > 1e-4 {
                    tiny += 1;
                }
            }
            let rms_a = (snap_a.iter().map(|v| v * v).sum::<f32>() / n_eo_x as f32).sqrt();
            eprintln!(
                "gemma4-pf-xcheck il {il} t {t}: max_abs_delta {mx:.6} n>1e-2 {big} n>1e-4 {tiny} of {} rms_a {rms_a:.5}",
                n_eo_x / h0
            );
            return Ok(());
        }
        if self.mmq_ok {
            self.experts_grouped_mmq(il, t, natural_out)
        } else {
            // Neither body takes this format pair (e.g. TALUS_GEMMA4_PF_F16=0
            // on a Q4_0 checkpoint): stay correct on the per-token chain.
            self.experts_pertoken(il, t)
        }
    }

    /// P2/P4 grouped MMQ expert body: expert-sorted q8_1 activations through
    /// two grouped products; `natural_out` scatters the down product to
    /// natural slot order for the P4 device combine.
    fn experts_grouped_mmq(&mut self, il: usize, t: usize, natural_out: bool) -> Result<()> {
        let meta = self.model.meta.clone();
        let h = meta.n_embd;
        let f = meta.n_ffn_expert;
        let ne = meta.n_experts;
        let n = t * K_TOP_K;
        let layer: *const Gemma4Layer = &self.model.layers[il];
        let gu_qt = unsafe { quant_type_to_tk((*layer).exp_gate_up.qtype) };
        let dn_qt = unsafe { quant_type_to_tk((*layer).exp_down.qtype) };
        let expert_bytes_gu =
            unsafe { (*layer).exp_gate_up.nbytes / (*layer).exp_gate_up.n_experts };
        let expert_bytes_dn = unsafe { (*layer).exp_down.nbytes / (*layer).exp_down.n_experts };

        // Counting sort of the slots by expert id (stable: ties keep slot order,
        // so the routing decision bits never move — only their processing order).
        let ids = &self.sc.ids_host[..n];
        let mut counts = vec![0i32; ne];
        for &e in ids {
            debug_assert!((e as usize) < ne);
            counts[e as usize] += 1;
        }
        let mut bounds_h = vec![0i32; ne + 1];
        for e in 0..ne {
            bounds_h[e + 1] = bounds_h[e] + counts[e];
        }
        let max_rows = *counts.iter().max().unwrap_or(&0);
        let mut fill = bounds_h[..ne].to_vec();
        let mut tok_of = vec![0i32; n];
        let mut slot_of = vec![0i32; n];
        for (s, &e) in ids.iter().enumerate() {
            let p = fill[e as usize];
            fill[e as usize] += 1;
            tok_of[p as usize] = (s / K_TOP_K) as i32;
            slot_of[p as usize] = s as i32;
        }
        // Sorted-row position of each natural slot, for the host fold below.
        for p in 0..n {
            self.sc.slot_pos_host[slot_of[p] as usize] = p as i32;
        }
        // One upload: [bounds ne+1 | tok_of n | slot_of n].
        let mut pkt: Vec<i32> = Vec::with_capacity(ne + 1 + 2 * n);
        pkt.extend_from_slice(&bounds_h);
        pkt.extend_from_slice(&tok_of);
        pkt.extend_from_slice(&slot_of);
        let st = unsafe {
            hip_sys::hipMemcpy(
                self.sc.route_dev.as_mut_ptr(),
                pkt.as_ptr() as *const c_void,
                pkt.len() * 4,
                hip_sys::hipMemcpyHostToDevice,
            )
        };
        debug_assert_eq!(st, hip_sys::hipSuccess);
        let bounds_dev = self.sc.route_dev.as_mut_ptr() as *const i32;
        let tok_dev = unsafe { (bounds_dev as *mut i32).add(ne + 1) };

        // Static per-t arrays: identity dst map (sorted-order output) and the
        // de-interleave row indices (a `[2f]`-wide row is two `f`-wide halves).
        if self.sc.static_for != t {
            let mut sta: Vec<i32> = Vec::with_capacity(3 * n);
            for r in 0..n {
                sta.push(r as i32);
            }
            for r in 0..n {
                sta.push(2 * r as i32);
            }
            for r in 0..n {
                sta.push(2 * r as i32 + 1);
            }
            let st2 = unsafe {
                hip_sys::hipMemcpy(
                    self.sc.static_dev.as_mut_ptr(),
                    sta.as_ptr() as *const c_void,
                    sta.len() * 4,
                    hip_sys::hipMemcpyHostToDevice,
                )
            };
            debug_assert_eq!(st2, hip_sys::hipSuccess);
            self.sc.static_for = t;
        }
        let ident = self.sc.static_dev.as_mut_ptr() as *const i32;
        let idx_lo = unsafe { (self.sc.static_dev.as_mut_ptr() as *mut i32).add(n) } as *const i32;
        let idx_hi =
            unsafe { (self.sc.static_dev.as_mut_ptr() as *mut i32).add(2 * n) } as *const i32;

        // 1. Expert-sorted MMQ-layout q8_1 inputs: row r quantizes ein[tok_of[r]].
        let ein = self.sc.ein.as_mut_ptr() as *const f32;
        self.call(|c, s| unsafe {
            (self.tk.tk_q36_mmq_quantize)(
                c,
                ein,
                tok_dev,
                self.sc.mq_in.as_mut_ptr(),
                gu_qt as i32,
                h as i64,
                h as i64,
                n as i64,
                s,
            )
        })?;
        // 2. Grouped gate/up over the full slab (rows 0..f gate, f..2f up).
        let p_gu = tk_moe_mmq_product {
            w: unsafe { (*layer).exp_gate_up.dev },
            qtype: gu_qt,
            w_rows: (2 * f) as i64,
            w_cols: h as i64,
            expert_bytes: expert_bytes_gu,
            n_experts: ne as i32,
            x_q8_1: self.sc.mq_in.as_mut_ptr() as *const c_void,
            bounds_dev,
            ids_dev: ident,
            total_rows: n as i64,
            max_rows: max_rows as i64,
            dst: self.sc.gu_full.as_mut_ptr() as *mut f32,
            ld_dst: (2 * f) as i64,
            y_scale_dev: std::ptr::null(),
        };
        ck(&self.tk, self.ctx, unsafe {
            crate::pf_plans::moe_mmq(&self.tk, self.ctx, &p_gu, 1, self.stream)
        })?;
        // 3. De-interleave the halves (sorted order) and GELU-tanh them.
        let gu = self.sc.gu.as_mut_ptr();
        let gu_up = self.sc.gu_up.as_mut_ptr();
        self.call(|c, s| unsafe {
            (self.tk.tk_gather_rows)(
                c,
                self.sc.gu_full.as_mut_ptr(),
                gu,
                idx_lo,
                n as i32,
                (f * 4) as usize,
                s,
            )
        })?;
        self.call(|c, s| unsafe {
            (self.tk.tk_gather_rows)(
                c,
                self.sc.gu_full.as_mut_ptr(),
                gu_up,
                idx_hi,
                n as i32,
                (f * 4) as usize,
                s,
            )
        })?;
        self.gelu_mul(gu, gu_up as *const c_void, n * f)?;
        // 4. Down inputs: MMQ-layout q8_1 of the activation rows (already sorted).
        self.call(|c, s| unsafe {
            (self.tk.tk_q36_mmq_quantize)(
                c,
                gu as *const f32,
                ident,
                self.sc.mq_dn.as_mut_ptr(),
                dn_qt as i32,
                f as i64,
                f as i64,
                n as i64,
                s,
            )
        })?;
        // 5. Grouped down → eo.  With `natural_out` (P4 device combine) the
        // product scatters each sorted row back to its natural slot via the
        // packet's `slot_of` array (`route_dev` layout: `[bounds | tok_of |
        // slot_of]`), so the combine reads eo as [t][K_TOP_K][h]; otherwise an
        // identity map keeps the sorted order and the host fold re-indexes.
        // K-padded slab when `n_ffn_expert` is not a multiple of 256 (see `dn_pad`).
        let (dn_w, dn_ebytes, dn_k) = if self.dn_kpad > 0 {
            if let Some(buf) = self.dn_pad.get(il) {
                (
                    buf.as_mut_ptr(),
                    buf.bytes() / ne as usize,
                    self.dn_kpad as i64,
                )
            } else if let Some(ps) = unsafe { (*layer).sparse_dn_pad } {
                let ec_g = self.expert_cache.lock().unwrap();
                let ec = ec_g
                    .as_ref()
                    .expect("sparse_dn_pad set without expert_cache");
                (
                    ec.layer_base(ps) as *mut c_void,
                    ec.layer_stride(ps),
                    self.dn_kpad as i64,
                )
            } else {
                (unsafe { (*layer).exp_down.dev }, expert_bytes_dn, f as i64)
            }
        } else {
            (unsafe { (*layer).exp_down.dev }, expert_bytes_dn, f as i64)
        };
        let p_dn = tk_moe_mmq_product {
            w: dn_w,
            qtype: dn_qt,
            w_rows: h as i64,
            w_cols: dn_k,
            expert_bytes: dn_ebytes,
            n_experts: ne as i32,
            x_q8_1: self.sc.mq_dn.as_mut_ptr() as *const c_void,
            bounds_dev,
            ids_dev: if natural_out {
                unsafe { (self.sc.route_dev.as_mut_ptr() as *const i32).add(ne + 1 + n) }
            } else {
                ident
            },
            total_rows: n as i64,
            max_rows: max_rows as i64,
            dst: self.sc.eo.as_mut_ptr() as *mut f32,
            ld_dst: h as i64,
            y_scale_dev: std::ptr::null(),
        };
        ck(&self.tk, self.ctx, unsafe {
            crate::pf_plans::moe_mmq(&self.tk, self.ctx, &p_dn, 1, self.stream)
        })?;
        Ok(())
    }

    /// P6: routed-expert prefill on the vendored gufo binary16 WMMA GEMMs
    /// (third_party/gufo-gemma4): narrow the activations to fp16, compact the
    /// routing into device-side 16-padded expert buckets with tile maps, run
    /// the fused-GeGLU gate/up straight off the GGUF Q4_K/Q5_K super-blocks
    /// (no q8_1 round trip, no de-interleave + GELU pass), then the blockwise
    /// Q5_1/Q8_0 down — which needs no K padding at 704 — scattering each
    /// slot to its natural position in `eo`.  The device combine reads `eo`
    /// as `[t][K_TOP_K][h]`, exactly the P4 `natural_out` layout.
    fn experts_grouped_f16(
        &mut self,
        il: usize,
        t: usize,
        counts_ready: bool,
        xh_in: *mut c_void,
    ) -> Result<()> {
        let meta = self.model.meta.clone();
        let h = meta.n_embd;
        let f = meta.n_ffn_expert;
        let ne = meta.n_experts;
        let n = t * K_TOP_K;
        let layer: *const Gemma4Layer = &self.model.layers[il];
        let gu_qt = unsafe { (*layer).exp_gate_up.qtype } as i32;
        let dn_qt = unsafe { (*layer).exp_down.qtype } as i32;

        // Per-expert counts of the routing ids.  With P17 device routing the
        // route kernel already atomicAdd'd them into pf_counts and `ids` never
        // touches the host, so the host tally (and its upload) is skipped.
        if !counts_ready {
            let ids = &self.sc.ids_host[..n];
            let mut counts = vec![0u32; ne];
            for &e in ids {
                debug_assert!((e as usize) < ne);
                counts[e as usize] += 1;
            }
            let st = unsafe {
                hip_sys::hipMemcpy(
                    self.sc.pf_counts.as_mut_ptr(),
                    counts.as_ptr() as *const c_void,
                    counts.len() * 4,
                    hip_sys::hipMemcpyHostToDevice,
                )
            };
            debug_assert_eq!(st, hip_sys::hipSuccess);
        }

        // Routing packet inside pf_route: [pad_bounds ne+1 | cursors ne |
        // rows_token cap | rows_slot cap], cap = n + 15*ne (16-padded bound).
        let row_cap = n + 15 * ne;
        let cap_tiles = (n + 15 * ne) / 112 + ne;
        let base = self.sc.pf_route.as_mut_ptr() as *mut i32;
        let pad_bounds = base;
        let cursors = unsafe { base.add(ne + 1) };
        let rows_token = unsafe { cursors.add(ne) };
        let rows_slot = unsafe { base.add(2 * ne + 1 + row_cap) };
        let tiles = self.sc.pf_tiles.as_mut_ptr() as *mut i32;
        let tiles_a = tiles;

        // ids.dev holds this chunk's routing ids (uploaded by the router).
        let ids_dev = self.sc.ids.as_mut_ptr() as *const i32;
        let counts_dev = self.sc.pf_counts.as_mut_ptr() as *const u32;
        self.call(|c, s| unsafe {
            (self.tk.tk_gufo_route_compact)(
                c,
                ids_dev,
                counts_dev,
                pad_bounds,
                cursors,
                rows_token,
                rows_slot,
                t as i32,
                K_TOP_K as i32,
                ne as i32,
                s,
            )
        })?;
        self.call(|c, s| unsafe {
            (self.tk.tk_gufo_build_tiles)(
                c,
                counts_dev,
                ne as i32,
                112,
                cap_tiles as i32,
                tiles_a,
                tiles.add(cap_tiles),
                s,
            )
        })?;
        // fp16 activations [t][h] for the routed GEMMs.
        let ein = self.sc.ein.as_mut_ptr() as *const f32;
        // P33: `xh_in` is `xh2` when the shared FFN overlaps on the side
        // stream (geglu keeps `xh` live); otherwise the incumbent buffer.
        let xh = xh_in;
        self.call(|c, s| unsafe { (self.tk.tk_gufo_narrow)(c, ein, xh, (t * h) as i64, s) })?;
        // gate/up with the fused GeGLU epilogue: out_half [n][f], natural slot order.
        let gu_half = self.sc.gu_half.as_mut_ptr() as *mut c_void;
        self.call(|c, s| unsafe {
            (self.tk.tk_gufo_routed_gemm)(
                c,
                gu_qt,
                (*layer).exp_gate_up.dev as *const c_void,
                xh as *const c_void,
                tiles_a,
                cap_tiles as i32,
                pad_bounds,
                rows_token,
                rows_slot,
                std::ptr::null_mut(),
                gu_half,
                (2 * f) as i64,
                h as i64,
                1,
                s,
            )
        })?;
        // down: gather the gu halves by slot and scatter each product row to
        // its natural slot — `eo` comes out [t][K_TOP_K][h] for the combine.
        let eo = self.sc.eo.as_mut_ptr() as *mut f32;
        self.call(|c, s| unsafe {
            (self.tk.tk_gufo_routed_gemm)(
                c,
                dn_qt,
                (*layer).exp_down.dev as *const c_void,
                gu_half as *const c_void,
                tiles_a,
                cap_tiles as i32,
                pad_bounds,
                rows_slot,
                rows_slot,
                eo,
                std::ptr::null_mut(),
                h as i64,
                f as i64,
                0,
                s,
            )
        })?;
        Ok(())
    }

    /// Per-token routed experts (v1 path, and every decode step): one fused
    /// gate+up `tk_mmvq_ids` per token (shared input column, `w2` = up rows of
    /// the same slab), flat GELU-mul, then the down `mmvq_ids` with per-id
    /// input columns.
    fn experts_pertoken(&self, il: usize, t: usize) -> Result<()> {
        let meta = self.model.meta.clone();
        let h = meta.n_embd;
        let f = meta.n_ffn_expert;
        let layer: *const Gemma4Layer = &self.model.layers[il];
        let expert_bytes_gu =
            unsafe { (*layer).exp_gate_up.nbytes / (*layer).exp_gate_up.n_experts };
        let expert_bytes_dn = unsafe { (*layer).exp_down.nbytes / (*layer).exp_down.n_experts };
        let gu_q_stride = q8_1_bytes(f, K_TOP_K);
        let gu_row_bytes = unsafe { (*layer).exp_gate_up.row_bytes };
        for tt in 0..t {
            let row = unsafe { self.sc.ein.offset_f32(tt * h) };
            let gu_q: *mut c_void = unsafe {
                self.sc
                    .gu_q
                    .as_mut_ptr()
                    .cast::<c_void>()
                    .add(tt * gu_q_stride)
            };
            self.quantize(row as *const f32, gu_q, h, 1)?;
            let y1 = unsafe { self.sc.gu.offset_f32(tt * K_TOP_K * f) };
            let y2 = unsafe { self.sc.gu_up.offset_f32(tt * K_TOP_K * f) };
            // `ids.dev` is a *mut c_void: its `.add` is BYTE arithmetic, so the
            // tt-th selection needs 4 bytes per int32 — the element-wise add
            // shifted every token's slab by K_TOP_K ids (tt=1 read ids[8..16]
            // at K_TOP_K=8).
            let ids_tt =
                unsafe { self.sc.ids.as_mut_ptr().cast::<i32>().add(tt * K_TOP_K) } as *const i32;
            self.call(|c, s| unsafe {
                (self.tk.tk_mmvq_ids)(
                    c,
                    quant_type_to_tk((*layer).exp_gate_up.qtype),
                    (*layer).exp_gate_up.dev,
                    expert_bytes_gu,
                    ids_tt,
                    K_TOP_K as i32,
                    gu_q as *const c_void,
                    false,
                    y1 as *mut f32,
                    h as i32,
                    f as i32,
                    // up rows start at row f of every expert slab; the
                    // per-expert stride still spans all 2f rows.
                    ((*layer).exp_gate_up.dev as *mut u8).add(f * gu_row_bytes) as *const c_void,
                    y2 as *mut f32,
                    s,
                )
            })?;
            self.gelu_mul(y1, y2 as *const c_void, K_TOP_K * f)?;
            if let Ok(path) = std::env::var("TALUS_GEMMA4_ACT_DUMP") {
                {
                    let span = K_TOP_K * f;
                    let mut buf = vec![0f32; span];
                    unsafe { hip_sys::hipDeviceSynchronize() };
                    hip_d2h(
                        by_f32_mut(&mut buf),
                        unsafe { self.sc.gu.offset_f32(tt * K_TOP_K * f) } as *const c_void,
                    )?;
                    use std::io::Write as _;
                    if let Ok(mut fd) = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(path)
                    {
                        let _ = fd.write_all(by_f32(&buf));
                    }
                }
            }
            self.quantize(y1 as *const f32, gu_q, f, K_TOP_K)?;
            if tt == 0 || tt + 1 == t {
                if let Ok(path) = std::env::var("TALUS_GEMMA4_GUQ_DUMP") {
                    let span = q8_1_bytes(f, K_TOP_K);
                    let mut buf = vec![0u8; span];
                    unsafe { hip_sys::hipDeviceSynchronize() };
                    unsafe {
                        hip_d2h(
                            &mut buf,
                            self.sc
                                .gu_q
                                .as_mut_ptr()
                                .cast::<c_void>()
                                .cast::<u8>()
                                .add(tt * gu_q_stride) as *const c_void,
                        )?
                    };
                    use std::io::Write as _;
                    if let Ok(mut fd) = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(path)
                    {
                        let _ = fd.write_all(&buf);
                    }
                }
            }
            let eo = unsafe { self.sc.eo.offset_f32(tt * K_TOP_K * h) };
            let dbg_q: tk_qtype = quant_type_to_tk(unsafe { (*layer).exp_down.qtype });
            self.call(|c, s| unsafe {
                (self.tk.tk_mmvq_ids)(
                    c,
                    dbg_q,
                    (*layer).exp_down.dev,
                    expert_bytes_dn,
                    ids_tt,
                    K_TOP_K as i32,
                    gu_q as *const c_void,
                    true,
                    eo as *mut f32,
                    f as i32,
                    h as i32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    s,
                )
            })?;
        }
        Ok(())
    }

    /// Host softmax→top-8→renorm over the router logits; fills `ids`
    /// (device-uploaded) and `weights_host`.
    fn route_topk(&mut self, t: usize) {
        let ne = self.model.meta.n_experts;
        // Per-token routing is independent and each token writes a disjoint
        // slice of `weights_host`/`ids_host`, so splitting the token range
        // across threads is bitwise-identical to the serial loop for any
        // thread count (same per-token sort + f64 softmax, same order).
        // Host top-k measured ~1.9 ms/layer at t=1024 (~10% of prefill);
        // 8-way scoping cuts it with no spawn-pool machinery.  The workers
        // share the router-logits slice immutably; the output slices are
        // handed out as disjoint `split_at_mut` chunks.
        let nthreads = if t >= 512 {
            8
        } else if t >= 128 {
            4
        } else {
            1
        };
        if nthreads > 1 {
            let src: &[f32] = &self.sc.router_host[..t * ne];
            std::thread::scope(|s| {
                // Contiguous chunks from token 0 (lo_0 = 0, hi_i = lo_{i+1}), so a
                // walking cursor over the output vecs hands each worker its exact
                // disjoint slice.
                let mut w_rest = &mut self.sc.weights_host[..];
                let mut i_rest = &mut self.sc.ids_host[..];
                let mut handles = Vec::with_capacity(nthreads);
                for i in 0..nthreads {
                    let lo = t * i / nthreads;
                    let hi = t * (i + 1) / nthreads;
                    if lo >= hi {
                        continue;
                    }
                    let (w, w_tail) = w_rest.split_at_mut((hi - lo) * K_TOP_K);
                    let (ids, i_tail) = i_rest.split_at_mut((hi - lo) * K_TOP_K);
                    w_rest = w_tail;
                    i_rest = i_tail;
                    handles.push(s.spawn(move || Self::route_topk_rows(src, w, ids, ne, lo..hi)));
                }
                for h in handles {
                    h.join().expect("route_topk worker");
                }
            });
        } else {
            Self::route_topk_rows(
                &self.sc.router_host[..t * ne],
                &mut self.sc.weights_host,
                &mut self.sc.ids_host,
                ne,
                0..t,
            );
        }
        let n = t * K_TOP_K;
        let e = unsafe {
            hip_sys::hipMemcpy(
                self.sc.ids.as_mut_ptr(),
                self.sc.ids_host.as_ptr() as *const c_void,
                n * 4,
                hip_sys::hipMemcpyHostToDevice,
            )
        };
        debug_assert_eq!(e, hip_sys::hipSuccess);
    }

    /// Serial per-token top-8 routing for `range` (the body of the former
    /// serial loop; see [`Self::route_topk`] for the parallel wrapper).
    /// `w_out`/`ids_out` are indexed from `range.start`.
    fn route_topk_rows(
        src: &[f32],
        w_out: &mut [f32],
        ids_out: &mut [i32],
        ne: usize,
        range: std::ops::Range<usize>,
    ) {
        for tt in range.clone() {
            let mut pairs: Vec<(f32, usize)> = src[tt * ne..(tt + 1) * ne]
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, i))
                .collect();
            pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            // softmax over full row, renormalize over the top-8 survivors:
            let mx = pairs[0].0;
            let sum: f64 = src[tt * ne..(tt + 1) * ne]
                .iter()
                .map(|&v| ((v - mx) as f64).exp())
                .sum();
            let mut acc = 0f32;
            for j in 0..K_TOP_K {
                let p = ((pairs[j].0 - mx) as f64).exp() as f32 / sum as f32;
                w_out[(tt - range.start) * K_TOP_K + j] = p;
                ids_out[(tt - range.start) * K_TOP_K + j] = pairs[j].1 as i32;
                acc += p;
            }
            let inv = 1.0 / acc.max(1e-30);
            for j in 0..K_TOP_K {
                w_out[(tt - range.start) * K_TOP_K + j] *= inv;
            }
        }
    }

    // ---- host attention oracle -------------------------------------------

    /// `TALUS_GEMMA4_ATTN_PARITY=1` probe: after a multi-row decode call,
    /// re-run the same kernel one row at a time in the identical call context
    /// (same pool state, same `filled`, same per-row pos, serial path) and
    /// bitwise-compare against the multi-row output.  Diffs here are
    /// width-dependent kernel behavior; clean parity moves the hunt to inputs
    /// or pool state.
    fn attn_row_parity(&mut self, il: usize, t: usize) -> Result<()> {
        unsafe { hip_sys::hipDeviceSynchronize() };
        let meta = self.model.meta.clone();
        let full = meta.is_full(il);
        let hd = meta.head_dim(il);
        let n_kv = meta.n_head_kv(il);
        let (kv_stride, filled) = (
            self.sessions[self.cur].pools[il].rows,
            self.sessions[self.cur].pools[il].stored,
        );
        let window = if full { 0 } else { meta.swa_window };
        let q = self.sc.q.as_mut_ptr();
        let o = self.sc.o.as_mut_ptr();
        let kp = self.sessions[self.cur].pools[il].k.as_mut_ptr();
        let vp = self.sessions[self.cur].pools[il]
            .v
            .as_ref()
            .expect("v pool")
            .as_mut_ptr();
        let pos = self.sc.pos.as_mut_ptr() as *const i32;
        let n_elem = Q_HEADS * hd;
        let o_main: Vec<f32> = f32s(o as *const c_void, t * n_elem).to_vec();
        let one = DevBuf::alloc(n_elem * 4)?;
        let tk = self.tk.clone();
        // Two single-row references per row b:
        //   same  — identical call context (same `filled`), tests kernel width
        //           invariance alone;
        //   short — `filled' = pos_b + 1`, the plain-decode view where no
        //           future rows exist at all (scan bound excludes them);
        //           tests the D>0 mask against a truly causal-only pool.
        for (variant, short) in [("same", false), ("short", true)] {
            let mut ndiff_rows = 0usize;
            let posh: Vec<i32> = self.sc.pos_host[..t].to_vec();
            for b in 0..t {
                // `short` uses the row's TRUE position + 1 (plain-decode view);
                // never an assumed consecutive layout.
                let filled_b = if short {
                    posh[b].max(0) as usize + 1
                } else {
                    filled
                };
                self.call(|c, s| unsafe {
                    (tk.tk_gemma4_attn_decode
                        .expect("gemma4 attn kernels missing: rebuild libtalus_kernels"))(
                        c,
                        (q as *const f32).add(b * n_elem),
                        kp,
                        vp,
                        one.as_mut_ptr() as *mut f32,
                        std::ptr::null_mut(),
                        1,
                        Q_HEADS as i32,
                        n_kv as i32,
                        hd as i32,
                        kv_stride as i32,
                        window,
                        filled_b as i32,
                        1.0,
                        (pos as *const i32).add(b),
                        s,
                    )
                })?;
                // xnack: host reads of device memory need an explicit sync.
                unsafe { hip_sys::hipDeviceSynchronize() };
                let o_one = f32s(one.as_mut_ptr() as *const c_void, n_elem);
                let base = b * n_elem;
                let mut ndiff = 0usize;
                let mut maxd = 0f32;
                for i in 0..n_elem {
                    let (a, c) = (o_main[base + i], o_one[i]);
                    if a.to_bits() != c.to_bits() {
                        ndiff += 1;
                        maxd = maxd.max((a - c).abs());
                    }
                }
                if ndiff > 0 {
                    ndiff_rows += 1;
                    eprintln!("gemma4-parity[{variant}] il {il} t {t} row {b}: {ndiff}/{n_elem} bits differ, maxabs {maxd:.3e}, filled {filled}->{filled_b} pos {:?}", &posh[..t.min(6)]);
                }
            }
            if ndiff_rows == 0 {
                eprintln!("gemma4-parity[{variant}] il {il} t {t}: all rows bitwise equal");
            }
        }
        Ok(())
    }

    /// FP32 single-thread attention over the same ring/window semantics as
    /// `tk_gemma4_attn_*` (bring-up parity; `TALUS_GEMMA4_HOST_ATTN=1`).
    ///
    /// Device syncs bracket the operand reads and the result publish: on
    /// xnack parts host dereferences of device buffers can hit stale caches,
    /// and the h2d publish must be globally visible before the o-projection
    /// launches (observed: aux wild while `o` read back as all zeros).
    fn host_attn(&mut self, il: usize, t: usize, o: *mut c_void) -> Result<()> {
        unsafe { hip_sys::hipDeviceSynchronize() };
        let meta = self.model.meta.clone();
        let full = meta.is_full(il);
        let hd = meta.head_dim(il);
        let n_kv = meta.n_head_kv(il);
        let g = Q_HEADS / n_kv;
        let pool = &self.sessions[self.cur].pools[il];
        let cap = pool.stored.min(pool.rows); // physical scan bound (rows repeat mod `rows`)
        let total = pool.stored; // after this chunk's store
        let kpool = unsafe { pool.k.as_f32_slice() };
        let vpool: &[f32] = match &pool.v {
            Some(b) => unsafe { b.as_f32_slice() },
            None => kpool,
        };
        let nq_rows = t * Q_HEADS;
        let qs = f32s(self.sc.q.as_mut_ptr() as *const c_void, nq_rows * hd);
        let mut out = vec![0f32; t * Q_HEADS * hd];
        let window = if full {
            i64::MAX
        } else {
            meta.swa_window as i64
        };
        for tok in 0..t {
            let q_logical = (total - t + tok) as i64;
            for kvh in 0..n_kv {
                for gi in 0..g {
                    let qi = tok * Q_HEADS + kvh * g + gi;
                    let qrow = &qs[qi * hd..qi * hd + hd];
                    let mut m = f32::NEG_INFINITY;
                    let mut acc = vec![0f32; hd];
                    let mut sum = 0f32;
                    for r in 0..cap {
                        // Newest logical token parked on physical row r:
                        let l =
                            (total - 1 - ((total + pool.rows - 1 - r) % pool.rows.max(1))) as i64;
                        // Window semantics match the device kernels: back-
                        // distance ≤ window-1 (query + previous window-1
                        // keys).  ring == window made the old `> window` test
                        // unobservable via the eviction cap; a wider ring needs
                        // the same floor.
                        if l > q_logical || q_logical - l > window - 1 {
                            continue;
                        }
                        let kr = &kpool[(r * n_kv + kvh) * hd..(r * n_kv + kvh + 1) * hd];
                        let s: f32 = qrow.iter().zip(kr).map(|(&a, &b)| a * b).sum();
                        // Online softmax against the NEW running max: with
                        // `p = exp(s - m_old)` an emerging max overflows FP32
                        // (`exp(+Δ)`) long before scores reach 88.
                        let nm = m.max(s);
                        let p = (s - nm).exp();
                        let rescale = if m == f32::NEG_INFINITY {
                            1.0
                        } else {
                            (m - nm).exp()
                        };
                        for a in acc.iter_mut() {
                            *a *= rescale;
                        }
                        sum = sum * rescale + p;
                        m = nm;
                        let vr = &vpool[(r * n_kv + kvh) * hd..(r * n_kv + kvh + 1) * hd];
                        for d in 0..hd {
                            acc[d] += p * vr[d];
                        }
                    }
                    let inv = 1.0 / sum.max(1e-30);
                    let orow = &mut out[(tok * Q_HEADS + kvh * g + gi) * hd..][..hd];
                    for d in 0..hd {
                        orow[d] = acc[d] * inv;
                    }
                }
            }
        }
        hip_h2d(o, by_f32(&out))?;
        unsafe { hip_sys::hipDeviceSynchronize() };
        Ok(())
    }
}

#[cfg(test)]
mod pool_full_tests {
    use super::*;

    #[test]
    fn global_pool_fit_allows_exact_and_rejects_overflow_with_pool_full_prefix() {
        assert!(check_global_pool_fit(0, 100, 28, 128).is_ok());
        assert!(check_global_pool_fit(0, 128, 0, 128).is_ok());
        let err = check_global_pool_fit(2, 120, 16, 128).unwrap_err();
        match err {
            CoreError::InvalidArgument { reason } => {
                assert!(
                    reason.starts_with("KV pool full"),
                    "expected POOL_FULL_PREFIX, got: {reason}"
                );
                assert!(reason.contains("session 2"));
                assert!(reason.contains("136"));
                assert!(reason.contains("120/128"));
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
    }

    #[test]
    fn swa_truncate_safety_checks_ring_wrap() {
        // Before wrap (stored <= rows): every target is safe.
        assert!(is_swa_truncate_safe(512, 1024, 512, 0));
        assert!(is_swa_truncate_safe(1024, 1024, 512, 100));

        // After wrap (stored = 1200, rows = 1024 -> oldest resident = 176, swa_window = 512):
        assert!(is_swa_truncate_safe(1200, 1024, 512, 1000)); // needs 488 >= 176
        assert!(is_swa_truncate_safe(1200, 1024, 512, 688)); // needs 176 == 176 (exact edge)
        assert!(!is_swa_truncate_safe(1200, 1024, 512, 687)); // needs 175 < 176 (evicted)
        assert!(!is_swa_truncate_safe(1200, 1024, 512, 200)); // needs 0 < 176 (evicted)
        assert!(!is_swa_truncate_safe(1200, 1024, 512, 0)); // needs 0 < 176 (evicted)
    }
}
