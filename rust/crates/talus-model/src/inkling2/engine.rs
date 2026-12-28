//! Pure-Rust Inkling-2-Mini GPU executor (`talus-hip` + `talus-kernels-sys` + `libtalus_kernels_inkling2.so`).
//!
//! Executes the exact 24-physical -> 48-virtual looped MoE forward pass with:
//! - Multi-slot sessions (`solo` + `--batch 1..=8`) backed by `talus_mem::kv::KvPoolLedger`
//! - 40 fixed SWA-1024 FP16 rings + 8 lazy-growing global KV caches (`F16` or `Int8`)
//! - Per-slot 4-tap causal ShortConv-4 histories & exact prefix continuation
//! - Real physical `shrink_cache` reclamation (`ShedClass::KvPoolIdle`) for same-box co-residency
//! - Intra-chunk layer yielding hook for `talus_sched::LayerYieldPlanner`

use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use hip_sys::{
    hipError_t, hipGraphDestroy, hipGraphExecDestroy, hipGraphExec_t, hipGraphInstantiate,
    hipGraphLaunch, hipGraph_t, hipMemcpy, hipMemcpyAsync, hipMemcpyDeviceToDevice,
    hipMemcpyDeviceToHost, hipMemcpyHostToDevice, hipMemsetAsync, hipStreamBeginCapture,
    hipStreamCaptureMode, hipStreamCreateWithFlags, hipStreamDestroy, hipStreamEndCapture,
    hipStreamNonBlocking, hipStreamSynchronize, hipStream_t,
};
use talus_core_api::{CoreError, QuantType, Result, StreamHandle};
use talus_hip::DevBuf;
use talus_kernels::{quant_type_to_tk, FfiKernelBackend};
use talus_kernels_sys::*;
use talus_mem::kv::{KvConfig, KvPoolLedger, KvStorageBackend};
use talus_mem::probe::conversation_mem_available;
use talus_spec::sampling::{Mt19937_64, SampCfg};
use talus_spec::tree::SpecTree;
use talus_state::disk::DiskIdentity;
use talus_state::{AdmitOutcome, ConvCacheCliConfig, ParkedEntry, TieredConvCache};
use talus_text::json_grammar::Matcher;

use crate::dspark::{DSparkRuntime, DSparkTargetVocab};
use crate::inkling2::feag3::{is_feag3_weights, Feag3Runtime, SampledDraftBatch, SampledDraftTree};
use crate::inkling2::ffi::{
    check_tki, Tki, TkiAttnSlotDesc, TkiBlockPtrs12, TkiFPtr3, TkiMutFPtr3, TkiPtr3, TKI_KV_F16,
};
use crate::kv_cache::{GpuKvBuffers, KvGeometry, ParkedKvBuffers};
use talus_core_api::KvFormat;

#[inline]
fn kv_has_scales(kv_fmt: i32) -> bool {
    KvFormat::from_tki_abi(kv_fmt).has_split_scales()
}

#[inline]
fn inkling2_kv_geometry(meta: &Inkling2Meta, swa_ring: usize, kv_fmt: i32) -> KvGeometry {
    KvGeometry {
        n_swa: meta.n_swa_visits,
        n_global: meta.n_global_visits,
        n_kv: meta.n_kv,
        head_dim: meta.head_dim,
        swa_ring,
        format: KvFormat::from_tki_abi(kv_fmt),
    }
}
use crate::inkling2::weights::{
    DevMatrix, Inkling2LayerProj, Inkling2Meta, Inkling2VocabWeights, Inkling2Weights,
};

/// Speculative drafter backend for Inkling-2-Mini / Neutrino-2 (`DSpark` GGUF or native `FEAG3M01`).
pub enum Inkling2Drafter {
    DSpark(Box<DSparkRuntime>),
    Feag3(Box<Feag3Runtime>),
}

impl Inkling2Drafter {
    #[inline]
    pub fn is_feag3(&self) -> bool {
        matches!(self, Self::Feag3(_))
    }

    /// Device bytes owned by the selected speculative drafter.  DSpark and
    /// FEAG3 keep their weights, per-slot state, and scratch in separate
    /// runtimes from the target model.
    pub fn footprint_bytes(&self) -> usize {
        match self {
            Self::DSpark(ds) => ds.footprint_bytes(),
            Self::Feag3(fe) => fe.total_bytes,
        }
    }

    pub fn swap_slots(&mut self, a: usize, b: usize) {
        match self {
            Self::DSpark(ds) => ds.swap_slots(a, b),
            Self::Feag3(fe) => fe.swap_slots(a, b),
        }
    }

    pub fn record_outcome(&self, slot: usize, accepted: usize, offered: usize) {
        if let Self::Feag3(fe) = self {
            fe.record_outcome(slot, accepted, offered);
        }
    }

    pub fn reset_slot(&self, slot: usize) {
        if let Self::Feag3(fe) = self {
            fe.reset_slot(slot);
        }
    }

    pub fn ingest_taps(
        &self,
        slot: usize,
        taps: [*const f32; 4],
        positions: &[i32],
        tki: &Tki,
        backend: &FfiKernelBackend,
        stream: hipStream_t,
    ) -> Result<()> {
        match self {
            Self::DSpark(ds) => ds.ingest_taps(slot, taps, positions, tki, backend, stream),
            Self::Feag3(fe) => fe.ingest_taps(slot, taps, positions, tki, stream),
        }
    }
}

pub const MAX_BATCH_SLOTS: usize = 8;
pub const MAX_VERIFY_TOKENS: usize = 32;
pub const INITIAL_KV_ROWS: usize = 2048;

fn invalid(reason: impl Into<String>) -> CoreError {
    CoreError::InvalidArgument {
        reason: reason.into(),
    }
}

/// Session-file failures carry the same status and published flag as the shared STRSESS API.
pub type SessionFileResult<T> = std::result::Result<T, (talus_state::SessionStatus, String)>;

fn session_status(error: talus_state::SessionError) -> talus_state::SessionStatus {
    talus_state::SessionStatus {
        error,
        published: false,
        dir_flush_unsupported: false,
    }
}

fn core_session_error(error: CoreError) -> (talus_state::SessionStatus, String) {
    let kind = match &error {
        CoreError::OutOfMemory { .. } => talus_state::SessionError::Memory,
        CoreError::IoError { .. } => talus_state::SessionError::Io,
        _ => talus_state::SessionError::Invalid,
    };
    (session_status(kind), error.to_string())
}

fn hip_ok(code: hipError_t, op: &str) -> Result<()> {
    if code.is_success() {
        Ok(())
    } else {
        Err(CoreError::HipError {
            code: code.code(),
            message: format!("inkling2 HIP {op} failed: {}", hip_sys::error_string(code)),
        })
    }
}

#[derive(Debug, Clone)]
pub struct Inkling2Options {
    pub model_path: PathBuf,
    pub max_ctx: usize,
    pub max_chunk: usize,
    pub batch_slots: usize,
    pub kv_pool_tokens: usize,
    pub kv_grow: bool,
    pub kv_format: i32, // TKI_KV_F16 or TKI_KV_INT8
    pub kv_idle_evict_s: u64,
    /// Optional unified KV config; when `Some`, overrides the legacy scalar KV fields above.
    pub kv_config: Option<KvConfig>,
    pub conv_cache_mib: usize,
    pub conv_cache_slots: usize,
    /// Optional unified RAM+disk+async conversation cache config (overrides legacy fields above).
    pub conv_cache_config: Option<ConvCacheCliConfig>,
    /// Optional unified MoE expert cache config (`--expert-cache auto|off|SLOTS`).
    pub expert_cache_config: Option<talus_mem::ExpertCacheConfig>,
    pub dspark_path: Option<PathBuf>,
}

impl Default for Inkling2Options {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            max_ctx: 32768,
            max_chunk: 512,
            batch_slots: 1,
            kv_pool_tokens: 0,
            kv_grow: true,
            kv_format: TKI_KV_F16,
            kv_idle_evict_s: 0,
            kv_config: None,
            conv_cache_mib: talus_state::DEFAULT_CONV_CACHE_MIB,
            conv_cache_slots: talus_state::DEFAULT_CONV_CACHE_SLOTS,
            conv_cache_config: None,
            expert_cache_config: None,
            dspark_path: None,
        }
    }
}

impl Inkling2Options {
    /// Returns the unified [`ConvCacheCliConfig`] governing this engine instance.
    pub fn effective_conv_cache_config(&self) -> ConvCacheCliConfig {
        if let Some(ref cfg) = self.conv_cache_config {
            return cfg.clone();
        }
        let mut cfg = ConvCacheCliConfig::from_env();
        cfg.ram_mib = self.conv_cache_mib;
        cfg.max_slots = self.conv_cache_slots;
        cfg
    }
    /// Returns the unified [`KvConfig`] governing this engine instance.
    pub fn effective_kv_config(&self) -> KvConfig {
        if let Some(ref cfg) = self.kv_config {
            return cfg.clone();
        }
        KvConfig {
            format: Some(KvFormat::from_tki_abi(self.kv_format)),
            format_explicit: true,
            pool_tokens: self.kv_pool_tokens,
            grow: Some(self.kv_grow),
            idle_evict_s: self.kv_idle_evict_s,
            ..KvConfig::default()
        }
    }
}

/// Host-RAM parked conversation snapshot for [`talus_state::ConversationCache`] and `SAVE`/`RESTORE`.
#[derive(Debug, Clone)]
pub struct Inkling2ParkedState {
    pub n_seen: usize,
    pub kv_format: i32,
    pub kv: ParkedKvBuffers,
    pub sc_k_hist: Vec<Vec<u8>>,
    pub sc_v_hist: Vec<Vec<u8>>,
    pub sc_attn_hist: Vec<Vec<u8>>,
    pub sc_mlp_hist: Vec<Vec<u8>>,
}

impl Inkling2ParkedState {
    pub fn byte_size(&self) -> usize {
        let sum = |v: &[Vec<u8>]| v.iter().map(Vec::len).sum::<usize>();
        self.kv.bytes()
            + sum(&self.sc_k_hist)
            + sum(&self.sc_v_hist)
            + sum(&self.sc_attn_hist)
            + sum(&self.sc_mlp_hist)
    }
}

fn push_u64(buf: &mut Vec<u8>, value: u64) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn write_session_vecs(dst: &mut Vec<u8>, vectors: &[Vec<u8>]) {
    dst.extend_from_slice(&(vectors.len() as u32).to_le_bytes());
    for vector in vectors {
        push_u64(dst, vector.len() as u64);
        dst.extend_from_slice(vector);
    }
}

/// Encode the engine-specific state inside the shared STRSESS container.  The container supplies
/// the magic, version, fingerprints, checksums, atomic publish, and trailer; this payload is only
/// the inkling2 token/KV/recurrent state.
fn encode_session_payload(tokens: &[i32], state: &Inkling2ParkedState) -> Vec<u8> {
    let mut raw = Vec::with_capacity(state.byte_size() + tokens.len() * 4 + 64);
    push_u64(&mut raw, state.n_seen as u64);
    raw.extend_from_slice(&state.kv_format.to_le_bytes());
    push_u64(&mut raw, tokens.len() as u64);
    for &token in tokens {
        raw.extend_from_slice(&token.to_le_bytes());
    }
    write_session_vecs(&mut raw, &state.kv.k_swa);
    write_session_vecs(&mut raw, &state.kv.v_swa);
    write_session_vecs(&mut raw, &state.kv.k_glob);
    write_session_vecs(&mut raw, &state.kv.v_glob);
    write_session_vecs(&mut raw, &state.kv.ks_glob);
    write_session_vecs(&mut raw, &state.kv.vs_glob);
    write_session_vecs(&mut raw, &state.sc_k_hist);
    write_session_vecs(&mut raw, &state.sc_v_hist);
    write_session_vecs(&mut raw, &state.sc_attn_hist);
    write_session_vecs(&mut raw, &state.sc_mlp_hist);
    raw
}

struct SessionPayloadReader<'a> {
    raw: &'a [u8],
    pos: usize,
}

impl<'a> SessionPayloadReader<'a> {
    fn take(&mut self, len: usize) -> std::result::Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "session payload length overflow".to_string())?;
        if end > self.raw.len() {
            return Err("truncated session payload".to_string());
        }
        let out = &self.raw[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u32(&mut self) -> std::result::Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> std::result::Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn vectors(&mut self) -> std::result::Result<Vec<Vec<u8>>, String> {
        let count = self.u32()? as usize;
        // Every vector needs at least a u64 length.  Checking before allocation also keeps a
        // corrupt length from turning into an unbounded host allocation.
        if count > self.raw.len().saturating_sub(self.pos) / 8 {
            return Err("invalid session vector count".to_string());
        }
        let mut vectors = Vec::with_capacity(count);
        for _ in 0..count {
            let len = self.u64()? as usize;
            vectors.push(self.take(len)?.to_vec());
        }
        Ok(vectors)
    }
}

fn decode_session_payload(
    raw: &[u8],
) -> std::result::Result<(Vec<i32>, Inkling2ParkedState), String> {
    let mut reader = SessionPayloadReader { raw, pos: 0 };
    let n_seen = reader.u64()? as usize;
    let kv_format = reader.u32()? as i32;
    let n_tokens = reader.u64()? as usize;
    if n_tokens > (raw.len().saturating_sub(reader.pos)) / 4 {
        return Err("invalid session token count".to_string());
    }
    if n_seen != n_tokens {
        return Err("session token/state length mismatch".to_string());
    }
    let mut tokens = Vec::with_capacity(n_tokens);
    for _ in 0..n_tokens {
        tokens.push(reader.u32()? as i32);
    }
    let state = Inkling2ParkedState {
        n_seen,
        kv_format,
        kv: ParkedKvBuffers {
            k_swa: reader.vectors()?,
            v_swa: reader.vectors()?,
            k_glob: reader.vectors()?,
            v_glob: reader.vectors()?,
            ks_glob: reader.vectors()?,
            vs_glob: reader.vectors()?,
        },
        sc_k_hist: reader.vectors()?,
        sc_v_hist: reader.vectors()?,
        sc_attn_hist: reader.vectors()?,
        sc_mlp_hist: reader.vectors()?,
    };
    if reader.pos != raw.len() {
        return Err("trailing bytes in session payload".to_string());
    }
    Ok((tokens, state))
}

pub struct Inkling2MemFigures {
    /// Target-model source weights, including their native compressed slabs.
    pub weights: usize,
    /// Optional packed decode copies, which are additional to `weights`.
    pub packed: usize,
    /// DSpark or FEAG3 weights, per-slot state, and scratch.
    pub drafter: usize,
    /// Target-model activation and verification scratch.
    pub scratch: usize,
    /// Target-model KV and ShortConv session state.
    pub kv: usize,
    /// Host-RAM parked conversation snapshots.
    pub conv_cache: usize,
}

/// Per-session GPU state (lazily allocated on first prefill/decode; freed cleanly on eviction/SHRINK).
pub struct Inkling2Session {
    pub allocated: bool,
    pub n_seen: usize,
    pub seen_tokens: Vec<i32>,
    pub last_used: Instant,
    pub pinned: bool,
    /// Unified SWA FP16 rings + lazily-growing global K/V (+ split scale) buffers.
    pub kv: GpuKvBuffers,
    // 48-visit ShortConv-4 histories (F32, 3 lags per visit)
    pub sc_k_hist: Vec<DevBuf>,    // [48] of [3 * kv_dim] f32
    pub sc_v_hist: Vec<DevBuf>,    // [48] of [3 * kv_dim] f32
    pub sc_attn_hist: Vec<DevBuf>, // [48] of [3 * D] f32
    pub sc_mlp_hist: Vec<DevBuf>,  // [48] of [3 * D] f32
    sc_bytes: usize,
    pub kv_bytes: usize,
}

impl Inkling2Session {
    fn empty(swa_ring: usize) -> Self {
        Self {
            allocated: false,
            n_seen: 0,
            seen_tokens: Vec::new(),
            last_used: Instant::now(),
            pinned: false,
            kv: GpuKvBuffers::empty(swa_ring),
            sc_k_hist: Vec::new(),
            sc_v_hist: Vec::new(),
            sc_attn_hist: Vec::new(),
            sc_mlp_hist: Vec::new(),
            sc_bytes: 0,
            kv_bytes: 0,
        }
    }

    fn alloc_base_exact(
        &mut self,
        meta: &Inkling2Meta,
        init_global_cap: usize,
        kv_fmt: i32,
        stream: hipStream_t,
    ) -> Result<bool> {
        if self.allocated {
            return Ok(false);
        }
        let geom = inkling2_kv_geometry(meta, self.kv.swa_ring, kv_fmt);
        let _ = self.kv.alloc_base_exact(geom, init_global_cap, stream)?;

        let kv_dim = meta.kv_dim();
        let d = meta.hidden;
        let mut sc_b = 0usize;
        self.sc_k_hist.clear();
        self.sc_v_hist.clear();
        self.sc_attn_hist.clear();
        self.sc_mlp_hist.clear();
        for _ in 0..meta.n_visits {
            let kh = DevBuf::alloc_zeroed(3 * kv_dim * 4)?;
            let vh = DevBuf::alloc_zeroed(3 * kv_dim * 4)?;
            let ah = DevBuf::alloc_zeroed(3 * d * 4)?;
            let mh = DevBuf::alloc_zeroed(3 * d * 4)?;
            sc_b += kh.bytes() + vh.bytes() + ah.bytes() + mh.bytes();
            self.sc_k_hist.push(kh);
            self.sc_v_hist.push(vh);
            self.sc_attn_hist.push(ah);
            self.sc_mlp_hist.push(mh);
        }

        self.sc_bytes = sc_b;
        self.kv_bytes = self.kv.kv_bytes + self.sc_bytes;
        self.allocated = true;
        Ok(true)
    }

    fn resize_global_cap(
        &mut self,
        meta: &Inkling2Meta,
        new_cap: usize,
        copy_rows: usize,
        kv_fmt: i32,
        stream: hipStream_t,
    ) -> Result<bool> {
        let geom = inkling2_kv_geometry(meta, self.kv.swa_ring, kv_fmt);
        let grew = self
            .kv
            .resize_global_cap(geom, new_cap, copy_rows, stream)?;
        self.kv_bytes = self.kv.kv_bytes + self.sc_bytes;
        Ok(grew)
    }

    fn reset_state(&mut self, stream: hipStream_t) -> Result<()> {
        self.n_seen = 0;
        self.seen_tokens.clear();
        if !self.allocated {
            return Ok(());
        }
        for b in self
            .sc_k_hist
            .iter_mut()
            .chain(self.sc_v_hist.iter_mut())
            .chain(self.sc_attn_hist.iter_mut())
            .chain(self.sc_mlp_hist.iter_mut())
        {
            unsafe {
                hip_ok(
                    hipMemsetAsync(b.as_mut_ptr(), 0, b.bytes(), stream),
                    "zero sconv",
                )?;
            }
        }
        Ok(())
    }

    /// Release all GPU KV + ShortConv buffers back to the OS, returning exact freed bytes.
    pub fn release(&mut self) -> usize {
        let freed = self.kv_bytes;
        let _ = self.kv.release();
        self.sc_k_hist.clear();
        self.sc_v_hist.clear();
        self.sc_attn_hist.clear();
        self.sc_mlp_hist.clear();
        self.allocated = false;
        self.n_seen = 0;
        self.seen_tokens.clear();
        self.sc_bytes = 0;
        self.kv_bytes = 0;
        freed
    }
}

struct Inkling2Scratch {
    tok_ids: DevBuf,        // [max_T] i32
    pos_dev: DevBuf,        // [max_T] i32
    cur: DevBuf,            // [max_T, D] f32
    blocks: Vec<DevBuf>,    // 6 x [max_T, D] f32 (depth bank)
    prelude: DevBuf,        // [max_T, D] f32
    bank_b: DevBuf,         // [max_T, D] f32 (cross-pass bank block)
    bank_out: DevBuf,       // [max_T, D] f32
    msgs: DevBuf,           // [max_T, 4, D] f32
    in0: DevBuf,            // [max_T, D] f32
    in1: DevBuf,            // [max_T, D] f32
    in2: DevBuf,            // [max_T, D] f32
    in_tmp: DevBuf,         // [max_T, 3, D] f32
    lc_inv: DevBuf,         // [6 * max_T] f32
    lc_gate: DevBuf,        // [3 * max_T * rank] f32
    xq: DevBuf,             // [max_T, max(D, q_dim)] q8_1 (36 bytes per 32 elems)
    q: DevBuf,              // [max_T, q_dim] f32
    k_raw: DevBuf,          // [max_T, kv_dim] f32
    v_raw: DevBuf,          // [max_T, kv_dim] f32
    k_conv: DevBuf,         // [max_T, kv_dim] f32
    v_conv: DevBuf,         // [max_T, kv_dim] f32
    k_dyn: DevBuf,          // [max_T, n_kv * 4] f32
    v_dyn: DevBuf,          // [max_T, n_kv * 4] f32
    r_raw: DevBuf,          // [max_T, n_head * d_rel] f32
    sinks: DevBuf,          // [max_T, n_head] f32
    gate_a: DevBuf,         // [max_T, q_dim] f32
    attn_out: DevBuf,       // [max_T, q_dim] f32
    o_proj: DevBuf,         // [max_T, D] f32
    mlp_in: DevBuf,         // [max_T, D] f32
    router_logits: DevBuf,  // [max_T, n_experts] f32
    route_ids: DevBuf,      // [max_T, top_k] i32
    route_w: DevBuf,        // [max_T, top_k] f32
    moe_gu: DevBuf,         // [max_T * top_k, 2 * inter] f32
    moe_act: DevBuf,        // [max_T * top_k, inter] f32
    moe_dn: DevBuf,         // [max_T * top_k, D] f32
    moe_out: DevBuf,        // [max_T, D] f32
    logits: DevBuf,         // [MAX_BATCH_SLOTS, vocab_padded] f32
    swa_descs_all: DevBuf,  // [n_swa_visits * MAX_BATCH_SLOTS] TkiAttnSlotDesc
    glob_descs_all: DevBuf, // [n_global_visits * MAX_BATCH_SLOTS] TkiAttnSlotDesc
    sc_k_ptrs_all: DevBuf,  // [n_visits * MAX_BATCH_SLOTS] *mut f32
    sc_v_ptrs_all: DevBuf,  // [n_visits * MAX_BATCH_SLOTS] *mut f32
    sc_a_ptrs_all: DevBuf,  // [n_visits * MAX_BATCH_SLOTS] *mut f32
    sc_m_ptrs_all: DevBuf,  // [n_visits * MAX_BATCH_SLOTS] *mut f32
    // FP16 WMMA prefill scratch (Q8_0 trunk + grouped NVFP4 MoE)
    pf_w_f16: DevBuf,       // [max(3072*2304, 2304*2304)] f16 (~14 MiB)
    pf_x_f16: DevBuf,       // [max_T * 3072] f16
    pf_moe_idx: DevBuf,     // [max_T * top_k] i32 packed token indices for all active experts
    pf_moe_w: DevBuf,       // [max_T * top_k] f32 packed route weights for all active experts
    pf_moe_offsets: DevBuf, // [n_experts + 1] i32 GPU bucket prefix sums for grouped NVFP4 MoE
    attn_split_sc: DevBuf, // [max(MAX_VERIFY_TOKENS, MAX_BATCH_SLOTS) * n_head * 64 * (head_dim + 2)] f32 split-KV scratch
    taps: [DevBuf; 4],     // [4] of [max_T * D] f32 for DSpark taps [5, 23, 41, 48]
    // Per-step ShortConv-4 history trace for zero-recompute speculative verify rollback
    sc_k_trace: DevBuf, // [n_visits * MAX_VERIFY_TOKENS * 3 * kv_dim] f32
    sc_v_trace: DevBuf, // [n_visits * MAX_VERIFY_TOKENS * 3 * kv_dim] f32
    sc_a_trace: DevBuf, // [n_visits * MAX_VERIFY_TOKENS * 3 * D] f32
    sc_m_trace: DevBuf, // [n_visits * MAX_VERIFY_TOKENS * 3 * D] f32
    // Tree speculative verify metadata (HIP-graph stable device addresses!)
    tree_kv_slot_dev: DevBuf,     // [MAX_VERIFY_TOKENS] i32
    tree_kv_pos0_dev: DevBuf,     // [1] i32
    tree_lags_dev: DevBuf,        // [MAX_VERIFY_TOKENS * 3] i32
    tree_anc_mask_dev: DevBuf,    // [MAX_VERIFY_TOKENS] u32
    tree_depth_dev: DevBuf,       // [MAX_VERIFY_TOKENS] i32
    tree_compact_src_dev: DevBuf, // [MAX_VERIFY_TOKENS] i32
    tree_compact_dst_dev: DevBuf, // [MAX_VERIFY_TOKENS] i32
    // Optional Neutrino-2 (FV51MAC1) scratch buffers (allocated only for FV51 models)
    fv51_x_rot: Option<DevBuf>,      // [max_T * 3 * max(D, q_dim)] f16
    fv51_eora_t: Option<DevBuf>,     // [max_T * 32] f32
    fv51_moe_dn_rot: Option<DevBuf>, // [max_T * top_k * inter] f16
    fv51_x_i8: Option<DevBuf>,       // [min(max_T, 192) * top_k * inter] i8 (when DP4A enabled)
    fv51_x_sc: Option<DevBuf>,       // [min(max_T, 192) * top_k * 18] f32 (when DP4A enabled)
    total_bytes: usize,
}

impl Inkling2Scratch {
    fn alloc(meta: &Inkling2Meta, max_t: usize, is_fv51: bool, alloc_dp4a: bool) -> Result<Self> {
        let d = meta.hidden;
        let q_dim = meta.q_dim();
        let kv_dim = meta.kv_dim();
        let mut tot = 0usize;
        let mut mk = |bytes: usize| -> Result<DevBuf> {
            let b = DevBuf::alloc(bytes.max(64))?;
            tot += b.bytes();
            Ok(b)
        };
        let mut blocks = Vec::with_capacity(6);
        for _ in 0..6 {
            blocks.push(mk(max_t * d * 4)?);
        }
        let max_q_in = d.max(q_dim).max(meta.inter);
        let q8_1_row = (max_q_in / 32) * 36;
        Ok(Self {
            tok_ids: mk(max_t * 4)?,
            pos_dev: mk(max_t * 4)?,
            cur: mk(max_t * d * 4)?,
            blocks,
            prelude: mk(max_t * d * 4)?,
            bank_b: mk(max_t * d * 4)?,
            bank_out: mk(max_t * d * 4)?,
            msgs: mk(max_t * 4 * d * 4)?,
            in0: mk(max_t * d * 4)?,
            in1: mk(max_t * d * 4)?,
            in2: mk(max_t * d * 4)?,
            in_tmp: mk(max_t * 3 * d * 4)?,
            lc_inv: mk(6 * max_t * 4)?,
            lc_gate: mk(3 * max_t * meta.gate_rank * 4)?,
            xq: mk(max_t * meta.top_k * q8_1_row)?,
            q: mk(max_t * q_dim * 4)?,
            k_raw: mk(max_t * kv_dim * 4)?,
            v_raw: mk(max_t * kv_dim * 4)?,
            k_conv: mk(max_t * kv_dim * 4)?,
            v_conv: mk(max_t * kv_dim * 4)?,
            k_dyn: mk(max_t * meta.n_kv * 4 * 4)?,
            v_dyn: mk(max_t * meta.n_kv * 4 * 4)?,
            r_raw: mk(max_t * meta.n_head * meta.d_rel * 4)?,
            sinks: mk(max_t * meta.n_head * 4)?,
            gate_a: mk(max_t * q_dim * 4)?,
            attn_out: mk(max_t * q_dim * 4)?,
            o_proj: mk(max_t * d * 4)?,
            mlp_in: mk(max_t * d * 4)?,
            router_logits: mk(max_t * meta.n_experts * 4)?,
            route_ids: mk(max_t * meta.top_k * 4)?,
            route_w: mk(max_t * meta.top_k * 4)?,
            moe_gu: mk(max_t * meta.top_k * 2 * meta.inter * 4)?,
            moe_act: mk(max_t * meta.top_k * meta.inter * 4)?,
            moe_dn: mk(max_t * meta.top_k * d * 4)?,
            moe_out: mk(max_t * d * 4)?,
            logits: mk(MAX_VERIFY_TOKENS * meta.vocab_padded * 4)?,
            swa_descs_all: mk(meta.n_swa_visits
                * MAX_BATCH_SLOTS
                * std::mem::size_of::<TkiAttnSlotDesc>())?,
            glob_descs_all: mk(meta.n_global_visits
                * MAX_BATCH_SLOTS
                * std::mem::size_of::<TkiAttnSlotDesc>())?,
            sc_k_ptrs_all: mk(meta.n_visits * MAX_BATCH_SLOTS * std::mem::size_of::<*mut f32>())?,
            sc_v_ptrs_all: mk(meta.n_visits * MAX_BATCH_SLOTS * std::mem::size_of::<*mut f32>())?,
            sc_a_ptrs_all: mk(meta.n_visits * MAX_BATCH_SLOTS * std::mem::size_of::<*mut f32>())?,
            sc_m_ptrs_all: mk(meta.n_visits * MAX_BATCH_SLOTS * std::mem::size_of::<*mut f32>())?,
            pf_w_f16: mk(q_dim.max(2 * meta.inter) * d.max(q_dim) * 2)?,
            pf_x_f16: mk(max_t * q_dim.max(d) * 2)?,
            pf_moe_idx: mk(max_t * meta.top_k * 4)?,
            pf_moe_w: mk(max_t * meta.top_k * 4)?,
            pf_moe_offsets: mk((meta.n_experts + 1) * 4)?,
            attn_split_sc: mk(16usize.max(MAX_BATCH_SLOTS)
                * meta.n_head
                * 64
                * (meta.head_dim + 2)
                * 4)?,
            taps: [
                mk(max_t * d * 4)?,
                mk(max_t * d * 4)?,
                mk(max_t * d * 4)?,
                mk(max_t * d * 4)?,
            ],
            sc_k_trace: mk(meta.n_visits * MAX_VERIFY_TOKENS * 3 * kv_dim * 4)?,
            sc_v_trace: mk(meta.n_visits * MAX_VERIFY_TOKENS * 3 * kv_dim * 4)?,
            sc_a_trace: mk(meta.n_visits * MAX_VERIFY_TOKENS * 3 * d * 4)?,
            sc_m_trace: mk(meta.n_visits * MAX_VERIFY_TOKENS * 3 * d * 4)?,
            tree_kv_slot_dev: mk(MAX_VERIFY_TOKENS * 4)?,
            tree_kv_pos0_dev: mk(4)?,
            tree_lags_dev: mk(MAX_VERIFY_TOKENS * 3 * 4)?,
            tree_anc_mask_dev: mk(MAX_VERIFY_TOKENS * 4)?,
            tree_depth_dev: mk(MAX_VERIFY_TOKENS * 4)?,
            tree_compact_src_dev: mk(MAX_VERIFY_TOKENS * 4)?,
            tree_compact_dst_dev: mk(MAX_VERIFY_TOKENS * 4)?,
            fv51_x_rot: if is_fv51 {
                Some(mk(max_t * 3 * q_dim.max(d) * 2)?)
            } else {
                None
            },
            fv51_eora_t: if is_fv51 {
                Some(mk(max_t * 32 * 4)?)
            } else {
                None
            },
            fv51_moe_dn_rot: if is_fv51 {
                Some(mk(max_t * meta.top_k * meta.inter * 2)?)
            } else {
                None
            },
            fv51_x_i8: if is_fv51 && alloc_dp4a {
                let cap_t = max_t.min(192);
                Some(mk((cap_t * meta.top_k * meta.inter).max(cap_t * d))?)
            } else {
                None
            },
            fv51_x_sc: if is_fv51 && alloc_dp4a {
                let cap_t = max_t.min(192);
                Some(mk((cap_t * meta.top_k * 18 * 4).max(cap_t * 36 * 4))?)
            } else {
                None
            },
            total_bytes: tot,
        })
    }
}

struct Fv51NpuInner {
    og_b_ids: Vec<Option<[i32; 3]>>, // [n_phys_layers] -> 3x1024 = 3072 cols (strictly 1x RAM after FinalizeWeights)
    o_b_ids: Vec<Option<[i32; 2]>>, // [n_phys_layers] -> 2x1024 = 2048 cols (GPU runs tail 256 cols)
    skip_mask_dev: DevBuf,          // [n_experts] u8
    offsets_host: Vec<i32>,         // [n_experts + 1]
    npu_experts: Vec<i32>,          // scratch
    skip_mask_host: Vec<u8>,        // [n_experts]
    contention: talus_kernels::npu::NpuContentionGuard,
}

struct Fv51NpuState {
    ctx: *mut c_void,
    inner: Mutex<Fv51NpuInner>,
    attn_og_on: bool,
    attn_o_on: bool,
    moe_on: bool,
    moe_dn_override: Option<bool>,
    attn_min_t: usize,
    moe_min_t: usize,
    moe_min_mc_override: Option<usize>,
    moe_max_exp_override: Option<usize>,
    moe_dn_max_exp_override: Option<usize>,
    n_experts: usize,
    chunk_active: std::sync::atomic::AtomicBool,
}

unsafe impl Send for Fv51NpuState {}
unsafe impl Sync for Fv51NpuState {}

impl Fv51NpuState {
    fn open_from_env(tki: &Tki, n_phys_layers: usize, n_experts: usize) -> Option<Self> {
        let dir = std::env::var("TALUS_FV51_NPU_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("TALUS_NPU_DIR")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })?;
        let cdir = CString::new(dir.trim()).ok()?;
        let mut ctx: *mut c_void = std::ptr::null_mut();
        let mut err_buf = [0u8; 512];
        let rc = unsafe {
            (tki.tki_fv51_npu_create)(
                cdir.as_ptr(),
                &mut ctx,
                err_buf.as_mut_ptr() as *mut core::ffi::c_char,
                err_buf.len(),
            )
        };
        if rc != 0 || ctx.is_null() {
            let msg = std::ffi::CStr::from_bytes_until_nul(&err_buf)
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|_| format!("rc={rc}"));
            eprintln!("talus-fv51-npu: disabled ({msg})");
            return None;
        }
        let env_bool = |k: &str, def: bool| -> bool {
            std::env::var(k)
                .ok()
                .map(|v| {
                    !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false"))
                })
                .unwrap_or(def)
        };
        let env_usize = |k: &str, def: usize| -> usize {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(def)
        };
        let env_opt_bool = |k: &str| -> Option<bool> {
            std::env::var(k).ok().map(|v| {
                !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false"))
            })
        };
        let env_opt_usize = |k: &str| -> Option<usize> {
            std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok())
        };
        // Low-memory optimal defaults:
        //   - Streaming zero-cache Trellis MoE enabled (only ~77-103 MB total NPU RAM, +27% PP2048!)
        //   - Static Attention caches (og=143 MB, o=127 MB) opt-in via TALUS_FV51_NPU_ATTN / _O_PROJ
        //   - Auto-scales MoE DN (n_tok >= 1024), min_mc, and max_exp with chunk size!
        let attn_og_on = env_bool("TALUS_FV51_NPU_ATTN", false);
        let attn_o_on = env_bool("TALUS_FV51_NPU_O_PROJ", false);
        let moe_on = env_bool("TALUS_FV51_NPU_MOE", true);
        let moe_dn_override = env_opt_bool("TALUS_FV51_NPU_MOE_DN");
        let attn_min_t = env_usize("TALUS_FV51_NPU_ATTN_MIN_T", 256).max(64);
        let moe_min_t = env_usize("TALUS_FV51_NPU_MOE_MIN_T", 512).max(64);
        let moe_min_mc_override = env_opt_usize("TALUS_FV51_NPU_MOE_MIN_MC").map(|v| v.max(1));
        let moe_max_exp_override =
            env_opt_usize("TALUS_FV51_NPU_MOE_MAX_EXP").map(|v| v.min(n_experts));
        let moe_dn_max_exp_override =
            env_opt_usize("TALUS_FV51_NPU_MOE_DN_MAX_EXP").map(|v| v.min(n_experts));
        let skip_mask_dev = DevBuf::alloc(n_experts.max(64)).ok()?;
        eprintln!(
            "talus-fv51-npu: enabled (dir={}, og={}, o={}, moe_gu={}, moe_dn={}, moe_min_t={})",
            dir.trim(),
            attn_og_on as u8,
            attn_o_on as u8,
            moe_on as u8,
            match moe_dn_override {
                Some(true) => "1",
                Some(false) => "0",
                None => "auto(>=1024)",
            },
            moe_min_t,
        );
        Some(Self {
            ctx,
            inner: Mutex::new(Fv51NpuInner {
                og_b_ids: vec![None; n_phys_layers],
                o_b_ids: vec![None; n_phys_layers],
                skip_mask_dev,
                offsets_host: vec![0i32; n_experts + 1],
                npu_experts: Vec::with_capacity(n_experts),
                skip_mask_host: vec![0u8; n_experts],
                contention: talus_kernels::npu::NpuContentionGuard::from_env(
                    "talus-fv51-npu",
                    2500,
                    10,
                ),
            }),
            attn_og_on,
            attn_o_on,
            moe_on,
            moe_dn_override,
            attn_min_t,
            moe_min_t,
            moe_min_mc_override,
            moe_max_exp_override,
            moe_dn_max_exp_override,
            n_experts,
            chunk_active: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Returns `(min_mc, gu_max_exp, dn_max_exp)` balanced against BM=128 GPU WMMA MoE.
    /// `moe_dn` has half the K-dimension (1152 vs 2304) of `moe_gu`, so giving it a smaller
    /// independent expert budget keeps both GPU and NPU finishing simultaneously.
    fn moe_params(&self, n_tok: usize) -> (usize, usize, usize) {
        let min_mc = self
            .moe_min_mc_override
            .unwrap_or_else(|| (n_tok / 32).max(32));
        let gu_max = self
            .moe_max_exp_override
            .unwrap_or(if n_tok >= 1024 { 14 } else { 10 })
            .min(self.n_experts);
        let dn_on = self.moe_dn_override.unwrap_or(n_tok >= 1024);
        let dn_max = if !dn_on {
            0
        } else if let Some(v) = self.moe_dn_max_exp_override {
            v.min(gu_max)
        } else if let Some(v) = self.moe_max_exp_override {
            (v / 2).max(1).min(gu_max)
        } else if n_tok >= 2048 {
            8.min(gu_max)
        } else {
            6.min(gu_max)
        };
        (min_mc, gu_max, dn_max)
    }

    fn healthy(&self, tki: &Tki) -> bool {
        unsafe { (tki.tki_fv51_npu_healthy)(self.ctx) != 0 }
    }

    fn begin_chunk_lease(
        &self,
        tki: &Tki,
        t_len: usize,
    ) -> Option<talus_kernels::npu::NpuChunkLease> {
        use std::sync::atomic::Ordering;
        let min_t = self.attn_min_t.min(self.moe_min_t);
        if t_len < min_t || !self.healthy(tki) {
            self.chunk_active.store(false, Ordering::Relaxed);
            return None;
        }
        let lease = self
            .inner
            .lock()
            .ok()
            .and_then(|mut st| st.contention.try_acquire_chunk_lease())?;
        self.chunk_active.store(true, Ordering::Relaxed);
        Some(lease)
    }

    fn end_chunk_lease(
        &self,
        tki: &Tki,
        lease: Option<talus_kernels::npu::NpuChunkLease>,
        pos0: usize,
        t_len: usize,
    ) {
        use std::sync::atomic::Ordering;
        self.chunk_active.store(false, Ordering::Relaxed);
        let Some(lease) = lease else {
            return;
        };
        drop(lease);
        let still_healthy = self.healthy(tki);
        let (mut submits, mut waits, mut slices, mut npu_wait_us, mut host_wait_us) =
            (0u64, 0u64, 0u64, 0u64, 0u64);
        unsafe {
            (tki.tki_fv51_npu_get_stats)(
                self.ctx,
                &mut submits,
                &mut waits,
                &mut slices,
                &mut npu_wait_us,
                &mut host_wait_us,
            );
        }
        if let Ok(mut st) = self.inner.lock() {
            st.contention.mark_chunk_done();
            if !still_healthy {
                eprintln!(
                    "talus-fv51-npu: NPU became unhealthy during prefill chunk (pos0={pos0}, T={t_len}); affected visit(s) fell back to GPU seamlessly"
                );
                st.contention
                    .trip_cooldown("npu unhealthy during prefill chunk");
            } else {
                st.contention.observe(slices, npu_wait_us);
            }
        }
    }

    fn check_contention(&self, tki: &Tki) {
        let (mut submits, mut waits, mut slices, mut npu_wait_us, mut host_wait_us) =
            (0u64, 0u64, 0u64, 0u64, 0u64);
        unsafe {
            (tki.tki_fv51_npu_get_stats)(
                self.ctx,
                &mut submits,
                &mut waits,
                &mut slices,
                &mut npu_wait_us,
                &mut host_wait_us,
            );
        }
        if let Ok(mut st) = self.inner.lock() {
            if st.contention.observe(slices, npu_wait_us).is_some() {
                self.chunk_active
                    .store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    fn ready(&self, tki: &Tki) -> bool {
        self.chunk_active.load(std::sync::atomic::Ordering::Relaxed) && self.healthy(tki)
    }

    fn ready_for_moe(&self, tki: &Tki) -> bool {
        self.ready(tki)
    }

    fn pick_pad_m(&self, tki: &Tki, n_tok: usize, k_dim: i32) -> Option<i32> {
        [64i32, 128, 256, 512, 1024, 2048]
            .iter()
            .find(|&&m| {
                (m as usize) >= n_tok
                    && unsafe { (tki.tki_fv51_npu_has_shape)(self.ctx, m, k_dim, 1024) != 0 }
            })
            .copied()
    }
}

/// Outcome returned by [`Inkling2Engine::prefill_chunk_with_vision_yield`].
pub struct Inkling2PrefillOutcome {
    pub logits: Option<Vec<f32>>,
    /// Total wall/GPU milliseconds spent inside sibling decode callbacks yielded from this chunk.
    pub decode_ms: f64,
    /// Measured GPU time of the final un-yielded visit tail after the last yield (when yielded).
    pub unyielded_tail_ms: Option<f64>,
    pub yields_done: usize,
}

/// Device-side snapshot of live cross-visit prefill activations so sibling decode slots
/// can safely reuse `self.sc` during intra-visit yields.
struct PrefillYieldSnapshot {
    pos_dev: DevBuf,
    cur: DevBuf,
    blocks: [DevBuf; 6],
    prelude: DevBuf,
    bank_b: DevBuf,
    bank_out: DevBuf,
    taps: [DevBuf; 4],
    cap_tok: usize,
    hidden: usize,
}

impl PrefillYieldSnapshot {
    fn alloc(cap_tok: usize, hidden: usize) -> Result<Self> {
        let bytes_td = (cap_tok * hidden * 4).max(64);
        let mk = |n: usize| DevBuf::alloc(n.max(64));
        Ok(Self {
            pos_dev: mk(cap_tok * 4)?,
            cur: mk(bytes_td)?,
            blocks: [
                mk(bytes_td)?,
                mk(bytes_td)?,
                mk(bytes_td)?,
                mk(bytes_td)?,
                mk(bytes_td)?,
                mk(bytes_td)?,
            ],
            prelude: mk(bytes_td)?,
            bank_b: mk(bytes_td)?,
            bank_out: mk(bytes_td)?,
            taps: [mk(bytes_td)?, mk(bytes_td)?, mk(bytes_td)?, mk(bytes_td)?],
            cap_tok,
            hidden,
        })
    }

    #[allow(dead_code)]
    fn byte_size(&self) -> usize {
        self.cap_tok * 4 + 13 * self.cap_tok * self.hidden * 4
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_between(
        dst_is_snap: bool,
        snap: &mut Self,
        sc: &mut Inkling2Scratch,
        n_tok: usize,
        save_prelude: bool,
        save_bank: bool,
        save_taps: bool,
        active_blocks: &[usize],
        stream: hipStream_t,
    ) -> Result<()> {
        let bytes_pos = n_tok * 4;
        let bytes_td = n_tok * snap.hidden * 4;
        let copy_one = |s_buf: &mut DevBuf, c_buf: &mut DevBuf, bytes: usize, tag: &str| {
            let (dst, src) = if dst_is_snap {
                (s_buf.as_mut_ptr(), c_buf.as_ptr())
            } else {
                (c_buf.as_mut_ptr(), s_buf.as_ptr())
            };
            unsafe {
                hip_ok(
                    hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream),
                    tag,
                )
            }
        };
        copy_one(
            &mut snap.pos_dev,
            &mut sc.pos_dev,
            bytes_pos,
            "yield pos_dev",
        )?;
        copy_one(&mut snap.cur, &mut sc.cur, bytes_td, "yield cur")?;
        for &bi in active_blocks {
            if bi < 6 {
                copy_one(
                    &mut snap.blocks[bi],
                    &mut sc.blocks[bi],
                    bytes_td,
                    "yield block",
                )?;
            }
        }
        if save_prelude {
            copy_one(
                &mut snap.prelude,
                &mut sc.prelude,
                bytes_td,
                "yield prelude",
            )?;
        }
        if save_bank {
            copy_one(&mut snap.bank_b, &mut sc.bank_b, bytes_td, "yield bank_b")?;
            copy_one(
                &mut snap.bank_out,
                &mut sc.bank_out,
                bytes_td,
                "yield bank_out",
            )?;
        }
        if save_taps {
            for ti in 0..4 {
                copy_one(&mut snap.taps[ti], &mut sc.taps[ti], bytes_td, "yield tap")?;
            }
        }
        Ok(())
    }
}

/// Optional intra-visit yield controller passed into `run_48_visits`.
struct VisitYieldCtx<'a> {
    planner: &'a mut talus_sched::LayerYieldPlanner,
    sess: talus_sched::ChunkYieldSession,
    n_visits: usize,
    t_slice: Instant,
    decode_ms: f64,
    last_slice_ms: Option<f64>,
    on_yield: &'a mut dyn FnMut(&mut Inkling2Engine, f64) -> Result<(f64, bool)>,
}

/// Thin [`KvStorageBackend`] adapter over `Inkling2Session` slices.
struct Inkling2KvBackend<'a> {
    sessions: &'a mut [Inkling2Session],
    meta: &'a Inkling2Meta,
    kv_format: i32,
    stream: hipStream_t,
}

impl KvStorageBackend for Inkling2KvBackend<'_> {
    fn align_rows(&self) -> usize {
        256
    }

    fn slot_count(&self) -> usize {
        self.sessions.len()
    }

    fn slot_cap_rows(&self, slot: usize) -> usize {
        if self.sessions[slot].allocated {
            self.sessions[slot].kv.global_cap
        } else {
            0
        }
    }

    fn resize_slot(&mut self, slot: usize, new_cap: usize, copy_rows: usize) -> Result<()> {
        let sess = &mut self.sessions[slot];
        if !sess.allocated {
            let _ = sess.alloc_base_exact(self.meta, new_cap, self.kv_format, self.stream)?;
        } else {
            let _ =
                sess.resize_global_cap(self.meta, new_cap, copy_rows, self.kv_format, self.stream)?;
        }
        Ok(())
    }

    fn shrink_slot(&mut self, slot: usize, keep_rows: usize) -> Result<u64> {
        if keep_rows == 0 {
            return Ok(self.sessions[slot].release() as u64);
        }
        let before = self.sessions[slot].kv_bytes as u64;
        let _ = self.sessions[slot].resize_global_cap(
            self.meta,
            keep_rows,
            keep_rows,
            self.kv_format,
            self.stream,
        )?;
        Ok(before.saturating_sub(self.sessions[slot].kv_bytes as u64))
    }

    fn swap_slots(&mut self, a: usize, b: usize) -> bool {
        if a == b || a >= self.sessions.len() || b >= self.sessions.len() {
            return false;
        }
        self.sessions.swap(a, b);
        true
    }

    fn resident_bytes(&self) -> u64 {
        self.sessions.iter().map(|s| s.kv_bytes as u64).sum()
    }
}

pub struct Inkling2Engine {
    pub opts: Inkling2Options,
    pub weights: Inkling2Weights,
    pub tki: Tki,
    pub backend: FfiKernelBackend,
    pub stream: hipStream_t,
    blas_handle: *mut c_void,
    decode_graphs: HashMap<usize, hipGraphExec_t>,
    verify_graphs: HashMap<(usize, usize), hipGraphExec_t>,
    verify_tree_graphs: HashMap<(usize, usize), hipGraphExec_t>,
    use_graphs: bool,
    pub sessions: Vec<Inkling2Session>,
    pub kv_ledger: KvPoolLedger,
    pub expert_cache: Option<talus_mem::SparseVmmExpertCache>,
    pub expert_source: Option<talus_mem::AnyExpertSource>,
    pub expert_cache_cfg: talus_mem::ExpertCacheConfig,
    /// True while capturing/running a GPU-guarded speculative step (emits `tk_expert_residency_guard`
    /// instead of host-synced `route_ids` D2H).
    guard_active: bool,
    /// Lazily-allocated device shadow buffer for ShortConv-4 rollback on rare speculative decode misses.
    sconv_shadow: DevBuf,
    pub conv_cache: TieredConvCache<Inkling2ParkedState>,
    pub dspark: Option<Inkling2Drafter>,
    fv51_npu: Option<Fv51NpuState>,
    /// Gated experimental INT8 dp4a Trellis MoE mode (`0`=off/FP16-LUT default, `1`=per-576-chunk, `2`=per-64-group).
    fv51_moe_dp4a: u8,
    sc: Inkling2Scratch,
    yield_snap: Option<PrefillYieldSnapshot>,
}

impl Drop for Inkling2Engine {
    fn drop(&mut self) {
        self.drop_graphs();
        if let Some(npu) = self.fv51_npu.take() {
            if !npu.ctx.is_null() {
                unsafe {
                    (self.tki.tki_fv51_npu_destroy)(npu.ctx);
                }
            }
        }
        if !self.blas_handle.is_null() {
            unsafe {
                let _ = (self.tki.tki_blas_destroy)(self.blas_handle);
            }
        }
        if !self.stream.is_null() {
            unsafe {
                let _ = hipStreamDestroy(self.stream);
            }
        }
    }
}

impl Inkling2Engine {
    pub fn open(opts: Inkling2Options) -> Result<Self> {
        let pack_on = std::env::var_os("TALUS_INKLING2_Q8_PACKED").is_some_and(|v| {
            v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
        });
        if pack_on && std::env::var_os("STRATA_Q8_PACKED").is_none() {
            std::env::set_var("STRATA_Q8_PACKED", "1");
        }
        let tki = Tki::load()?;
        let mut stream: hipStream_t = std::ptr::null_mut();
        unsafe {
            hip_ok(
                hipStreamCreateWithFlags(&mut stream, hipStreamNonBlocking),
                "hipStreamCreateWithFlags",
            )?;
        }
        let backend = FfiKernelBackend::open_for_engine(
            "inkling2",
            0,
            None,
            StreamHandle {
                raw: stream as u64,
                device: talus_core_api::DeviceId(0),
            },
        )?;
        let expert_cache_cfg = opts
            .expert_cache_config
            .clone()
            .unwrap_or_else(talus_mem::ExpertCacheConfig::from_env);
        let (weights, mut expert_cache, expert_source) =
            Inkling2Weights::load_with_expert_cache(&opts.model_path, &backend, &expert_cache_cfg)?;
        if let Some(ref mut ec) = expert_cache {
            let pairs: Vec<(usize, usize)> = (0..weights.meta.n_phys)
                .map(|ip| (2 * ip, 2 * ip + 1))
                .collect();
            let _ = ec.init_gpu_guard(talus_core_api::DeviceId(0), pairs);
        }
        let max_t = opts.max_chunk.max(MAX_VERIFY_TOKENS);
        let fv51_moe_dp4a: u8 = if weights.is_fv51() {
            match std::env::var("TALUS_FV51_MOE_DP4A")
                .ok()
                .as_deref()
                .map(str::trim)
            {
                Some("1") | Some("g576") | Some("chunk") => 1,
                Some("2") | Some("g64") | Some("group") => 2,
                _ => 0,
            }
        } else {
            0
        };
        if fv51_moe_dp4a > 0 {
            eprintln!(
                "talus-fv51-moe-dp4a: enabled (mode={})",
                if fv51_moe_dp4a == 2 { "g64" } else { "g576" }
            );
        }
        let sc =
            Inkling2Scratch::alloc(&weights.meta, max_t, weights.is_fv51(), fv51_moe_dp4a > 0)?;
        let n_slots = opts.batch_slots.clamp(1, MAX_BATCH_SLOTS);
        let n_sess = n_slots;
        // Size the SWA ring >= swa_win + max_t (next power of two) so a chunked prefill or
        // speculative verify write never overwrites past slots still inside the SWA attention window.
        let swa_ring = (weights.meta.swa_win.max(1024) + max_t).next_power_of_two();
        let mut sessions: Vec<Inkling2Session> = (0..n_sess)
            .map(|_| Inkling2Session::empty(swa_ring))
            .collect();
        let kv_cfg = opts.effective_kv_config();
        let mut kv_ledger = KvPoolLedger::new(kv_cfg, opts.max_ctx, n_sess);
        {
            let mut kv_backend = Inkling2KvBackend {
                sessions: &mut sessions,
                meta: &weights.meta,
                kv_format: opts.kv_format,
                stream,
            };
            kv_ledger.init_alloc(&mut kv_backend)?;
        }
        let cc_cfg = opts.effective_conv_cache_config();
        let disk_ident = DiskIdentity {
            hash: talus_state::fnv64(
                format!(
                    "inkling2:{}:{}:{}:{}:{}:{}:{}",
                    weights.meta.arch,
                    weights.meta.n_phys,
                    weights.meta.n_visits,
                    weights.meta.hidden,
                    weights.meta.n_kv,
                    weights.meta.head_dim,
                    opts.kv_format
                )
                .as_bytes(),
            ),
            desc: format!("inkling2-{}-kv{}", weights.meta.arch, opts.kv_format),
        };
        let conv_cache = TieredConvCache::from_cli_config(
            &cc_cfg,
            disk_ident,
            std::sync::Arc::new(|p: &Inkling2ParkedState| Ok(encode_session_payload(&[], p))),
            std::sync::Arc::new(|b: &[u8]| {
                decode_session_payload(b)
                    .map(|(_, st)| st)
                    .map_err(|e| e.to_string())
            }),
        );
        let mut blas_handle: *mut c_void = std::ptr::null_mut();
        unsafe {
            check_tki((tki.tki_blas_create)(&mut blas_handle), "tki_blas_create")?;
        }
        let use_graphs = !std::env::var_os("TALUS_INKLING2_GRAPH")
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"));
        let dspark = if let Some(ref dp) = opts.dspark_path {
            if is_feag3_weights(dp) {
                if !weights.is_fv51() {
                    return Err(invalid(
                        "FEAG3M01 drafter requires FV51MAC1 Neutrino-2 target weights",
                    ));
                }
                Some(Inkling2Drafter::Feag3(Box::new(Feag3Runtime::open(
                    dp, n_sess, max_t,
                )?)))
            } else {
                Some(Inkling2Drafter::DSpark(Box::new(DSparkRuntime::open(
                    dp,
                    n_sess,
                    opts.max_ctx,
                    max_t,
                    weights.meta.vocab_padded,
                )?)))
            }
        } else {
            None
        };

        let fv51_npu = if weights.is_fv51() {
            Fv51NpuState::open_from_env(&tki, weights.layers.len(), weights.meta.n_experts)
        } else {
            None
        };

        Ok(Self {
            opts,
            weights,
            tki,
            backend,
            stream,
            blas_handle,
            decode_graphs: HashMap::new(),
            verify_graphs: HashMap::new(),
            verify_tree_graphs: HashMap::new(),
            use_graphs,
            sessions,
            kv_ledger,
            expert_cache,
            expert_source,
            expert_cache_cfg,
            guard_active: false,
            sconv_shadow: DevBuf::empty(),
            conv_cache,
            dspark,
            fv51_npu,
            fv51_moe_dp4a,
            sc,
            yield_snap: None,
        })
    }

    /// O(1) zero-copy swap of two session slots (KV caches, ShortConv histories, drafter state).
    /// Used when an idle batch slot already holds a prefix for a solo pull-back or new request,
    /// avoiding both ConversationCache RAM limits and multi-second 32K re-prefills.
    pub fn swap_slots(&mut self, a: usize, b: usize) {
        if a == b || a >= self.sessions.len() || b >= self.sessions.len() {
            return;
        }
        self.drop_graphs();
        self.sessions.swap(a, b);
        if let Some(ref mut dr) = self.dspark {
            dr.swap_slots(a, b);
        }
    }

    pub fn drop_graphs(&mut self) {
        for (_, exec) in self.decode_graphs.drain() {
            if !exec.is_null() {
                unsafe {
                    let _ = hipGraphExecDestroy(exec);
                }
            }
        }
        for (_, exec) in self.verify_graphs.drain() {
            if !exec.is_null() {
                unsafe {
                    let _ = hipGraphExecDestroy(exec);
                }
            }
        }
        for (_, exec) in self.verify_tree_graphs.drain() {
            if !exec.is_null() {
                unsafe {
                    let _ = hipGraphExecDestroy(exec);
                }
            }
        }
    }

    pub fn meta(&self) -> &Inkling2Meta {
        &self.weights.meta
    }

    pub fn blas_handle(&self) -> *mut c_void {
        self.blas_handle
    }

    /// Live MoE expert-cache statistics (honest `reclaimable_bytes = 0` when eager/non-VMM).
    pub fn expert_cache_stats(&self) -> talus_mem::ExpertCacheStats {
        self.expert_cache
            .as_ref()
            .map(talus_mem::SparseVmmExpertCache::stats)
            .unwrap_or_default()
    }

    /// True when the GPU residency guard kernel is available and every MoE layer has at least one
    /// resident fallback expert (allowing zero-sync speculative HIP graph execution under partial
    /// residency).
    #[inline]
    fn can_speculate_guard(&self) -> bool {
        self.backend.lib().tk_expert_residency_guard.is_some()
            && self
                .expert_cache
                .as_ref()
                .is_some_and(talus_mem::SparseVmmExpertCache::guard_ready)
    }

    /// True when HIP decode/verify graphs may safely capture and replay: either expert caching is
    /// off, all experts are resident, or the GPU residency guard is ready for partial residency.
    #[inline]
    fn graphs_allowed(&self) -> bool {
        self.use_graphs
            && match self.expert_cache.as_ref() {
                None => true,
                Some(ec) => ec.all_resident() || self.can_speculate_guard(),
            }
    }

    /// Async GPU-side snapshot of `slot_ids`' ShortConv-4 histories into `self.sconv_shadow`
    /// (~1.76 MiB/slot, ~7 us D2D, zero CPU sync) for exact rollback on a speculative decode miss.
    fn snapshot_sconv_dev(&mut self, slot_ids: &[usize]) -> Result<()> {
        let total_b: usize = slot_ids.iter().map(|&s| self.sessions[s].sc_bytes).sum();
        if total_b == 0 {
            return Ok(());
        }
        if self.sconv_shadow.bytes() < total_b {
            self.sconv_shadow = DevBuf::alloc(total_b)?;
        }
        let mut off = 0usize;
        let base = self.sconv_shadow.as_mut_ptr() as *mut u8;
        for &s in slot_ids {
            let sess = &self.sessions[s];
            for b in sess
                .sc_k_hist
                .iter()
                .chain(sess.sc_v_hist.iter())
                .chain(sess.sc_attn_hist.iter())
                .chain(sess.sc_mlp_hist.iter())
            {
                let n = b.bytes();
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            base.add(off) as *mut c_void,
                            b.as_ptr(),
                            n,
                            hipMemcpyDeviceToDevice,
                            self.stream,
                        ),
                        "sconv shadow save D2D",
                    )?;
                }
                off += n;
            }
        }
        Ok(())
    }

    /// Restores `slot_ids`' ShortConv-4 histories from `self.sconv_shadow` after a speculative miss.
    fn restore_sconv_dev(&mut self, slot_ids: &[usize]) -> Result<()> {
        let mut off = 0usize;
        let base = self.sconv_shadow.as_ptr() as *const u8;
        for &s in slot_ids {
            let sess = &mut self.sessions[s];
            for b in sess
                .sc_k_hist
                .iter_mut()
                .chain(sess.sc_v_hist.iter_mut())
                .chain(sess.sc_attn_hist.iter_mut())
                .chain(sess.sc_mlp_hist.iter_mut())
            {
                let n = b.bytes();
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            b.as_mut_ptr(),
                            base.add(off) as *const c_void,
                            n,
                            hipMemcpyDeviceToDevice,
                            self.stream,
                        ),
                        "sconv shadow restore D2D",
                    )?;
                }
                off += n;
            }
        }
        Ok(())
    }

    /// Reclaims up to `target_bytes` of cold unpinned VMM expert chunks (`ShedClass::ExpertCache`).
    pub fn shrink_expert_cache(&mut self, target_bytes: u64) -> u64 {
        let (bytes, drop_g) = {
            let Some(ref mut ec) = self.expert_cache else {
                return 0;
            };
            let rep = ec.evict_coldest(target_bytes);
            // Captured graphs remain valid as long as every layer still has >= 1 fallback expert
            // for `tk_expert_residency_guard`; only drop if a layer was completely emptied.
            let drop_g = rep.slots > 0 && !ec.all_resident() && !ec.guard_ready();
            (rep.bytes, drop_g)
        };
        if drop_g {
            self.drop_graphs();
        }
        bytes
    }

    pub fn mem_figures(&self) -> Inkling2MemFigures {
        let kv: usize = self.sessions.iter().map(|s| s.kv_bytes).sum();
        Inkling2MemFigures {
            weights: self.weights.total_bytes,
            packed: self.weights.packed_bytes(),
            drafter: self
                .dspark
                .as_ref()
                .map(Inkling2Drafter::footprint_bytes)
                .unwrap_or(0),
            scratch: self.sc.total_bytes,
            kv,
            conv_cache: self.conv_cache.bytes(),
        }
    }

    pub fn total_kv_tokens(&self) -> usize {
        self.sessions.iter().map(|s| s.n_seen).sum()
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.sessions.len() {
            return Err(invalid(format!("slot {slot} out of range")));
        }
        self.sessions[slot].reset_state(self.stream)?;
        if let Some(ref dr) = self.dspark {
            dr.reset_slot(slot);
        }
        Ok(())
    }

    /// Ensures `slot` can hold at least `needed_rows` via the unified [`KvPoolLedger`].
    /// Returns `Ok(true)` if buffers were allocated or resized (callers invalidate HIP graphs).
    pub fn ensure_slot_kv(
        &mut self,
        slot: usize,
        needed_rows: usize,
        copy_rows: usize,
        busy: &[bool],
    ) -> Result<bool> {
        let mut backend = Inkling2KvBackend {
            sessions: &mut self.sessions,
            meta: &self.weights.meta,
            kv_format: self.opts.kv_format,
            stream: self.stream,
        };
        let out = self.kv_ledger.ensure_capacity(
            &mut backend,
            slot,
            needed_rows,
            copy_rows,
            busy,
            |_, _| {},
        )?;
        self.kv_ledger.set_used(slot, needed_rows);
        if out.resized || !out.evicted.is_empty() {
            self.drop_graphs();
        }
        Ok(out.resized)
    }

    /// Reclaim idle unpinned sessions' KV + ShortConv GPU memory (`SHRINK` / co-residency).
    pub fn shrink_idle(
        &mut self,
        target_bytes: usize,
        active_mask: &[bool],
    ) -> (Vec<usize>, usize) {
        let (evicted, freed) = {
            let mut backend = Inkling2KvBackend {
                sessions: &mut self.sessions,
                meta: &self.weights.meta,
                kv_format: self.opts.kv_format,
                stream: self.stream,
            };
            self.kv_ledger
                .shrink(&mut backend, target_bytes as u64, active_mask, |_, _| {})
        };
        if !evicted.is_empty() {
            self.drop_graphs();
        }
        (evicted, freed as usize)
    }

    /// Explicit `EVICT`/`BEVICT`: evicts all idle unpinned sessions even if siblings are busy.
    pub fn evict_now_idle(&mut self, active_mask: &[bool]) -> (bool, Vec<usize>) {
        let (any_busy, evicted) = {
            let mut backend = Inkling2KvBackend {
                sessions: &mut self.sessions,
                meta: &self.weights.meta,
                kv_format: self.opts.kv_format,
                stream: self.stream,
            };
            self.kv_ledger
                .evict_now(&mut backend, active_mask, |_, _| {})
        };
        if !evicted.is_empty() {
            self.drop_graphs();
        }
        (any_busy, evicted)
    }

    /// Evict idle sessions older than `idle_evict_s`.
    pub fn evict_expired_idle(&mut self, active_mask: &[bool]) -> Vec<usize> {
        let evicted = {
            let mut backend = Inkling2KvBackend {
                sessions: &mut self.sessions,
                meta: &self.weights.meta,
                kv_format: self.opts.kv_format,
                stream: self.stream,
            };
            self.kv_ledger
                .evict_idle(&mut backend, Instant::now(), active_mask, |_, _| {})
        };
        if !evicted.is_empty() {
            self.drop_graphs();
        }
        evicted
    }

    /// Snapshot live session `slot` (SWA rings, active Global KV rows `0..n_seen`, and ShortConv-4
    /// histories) from GPU into a host-RAM [`Inkling2ParkedState`].
    pub fn snapshot_slot(&self, slot: usize) -> Result<Option<(Vec<i32>, Inkling2ParkedState)>> {
        let sess = self
            .sessions
            .get(slot)
            .ok_or_else(|| invalid(format!("slot {slot} out of range")))?;
        if !sess.allocated || sess.n_seen == 0 {
            return Ok(None);
        }
        unsafe {
            hip_ok(hipStreamSynchronize(self.stream), "snapshot sync")?;
        }
        let d2h = |buf: &DevBuf, bytes: usize| -> Result<Vec<u8>> {
            let mut v = vec![0u8; bytes];
            if bytes > 0 {
                unsafe {
                    hip_ok(
                        hipMemcpy(
                            v.as_mut_ptr() as *mut c_void,
                            buf.as_ptr(),
                            bytes,
                            hipMemcpyDeviceToHost,
                        ),
                        "snapshot d2h",
                    )?;
                }
            }
            Ok(v)
        };
        let meta = &self.weights.meta;
        let geom = inkling2_kv_geometry(meta, sess.kv.swa_ring, self.opts.kv_format);
        let kv = sess.kv.snapshot_host(geom, sess.n_seen)?;
        let mut sc_k_hist = Vec::with_capacity(sess.sc_k_hist.len());
        let mut sc_v_hist = Vec::with_capacity(sess.sc_v_hist.len());
        let mut sc_attn_hist = Vec::with_capacity(sess.sc_attn_hist.len());
        let mut sc_mlp_hist = Vec::with_capacity(sess.sc_mlp_hist.len());
        for i in 0..sess.sc_k_hist.len() {
            sc_k_hist.push(d2h(&sess.sc_k_hist[i], sess.sc_k_hist[i].bytes())?);
            sc_v_hist.push(d2h(&sess.sc_v_hist[i], sess.sc_v_hist[i].bytes())?);
            sc_attn_hist.push(d2h(&sess.sc_attn_hist[i], sess.sc_attn_hist[i].bytes())?);
            sc_mlp_hist.push(d2h(&sess.sc_mlp_hist[i], sess.sc_mlp_hist[i].bytes())?);
        }
        Ok(Some((
            sess.seen_tokens.clone(),
            Inkling2ParkedState {
                n_seen: sess.n_seen,
                kv_format: self.opts.kv_format,
                kv,
                sc_k_hist,
                sc_v_hist,
                sc_attn_hist,
                sc_mlp_hist,
            },
        )))
    }

    /// Upload a parked [`Inkling2ParkedState`] into live session `slot`.
    pub fn restore_state_into_slot(
        &mut self,
        slot: usize,
        tokens: Vec<i32>,
        st: &Inkling2ParkedState,
    ) -> Result<()> {
        if st.kv_format != self.opts.kv_format {
            return Err(invalid(format!(
                "parked kv_format {} != active {}",
                st.kv_format, self.opts.kv_format
            )));
        }
        if slot >= self.sessions.len() {
            return Err(invalid(format!("slot {slot} out of range")));
        }
        self.drop_graphs();
        let _ = self.ensure_slot_kv(slot, st.n_seen.max(1), 0, &[])?;
        let h2d = |dst: &DevBuf, src: &[u8]| -> Result<()> {
            if !src.is_empty() {
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            dst.as_mut_ptr(),
                            src.as_ptr() as *const c_void,
                            src.len(),
                            hipMemcpyHostToDevice,
                            self.stream,
                        ),
                        "restore h2d",
                    )?;
                }
            }
            Ok(())
        };
        let sess = &mut self.sessions[slot];
        sess.kv.restore_host(&st.kv, self.stream)?;
        for i in 0..sess.sc_k_hist.len().min(st.sc_k_hist.len()) {
            h2d(&sess.sc_k_hist[i], &st.sc_k_hist[i])?;
            h2d(&sess.sc_v_hist[i], &st.sc_v_hist[i])?;
            h2d(&sess.sc_attn_hist[i], &st.sc_attn_hist[i])?;
            h2d(&sess.sc_mlp_hist[i], &st.sc_mlp_hist[i])?;
        }
        unsafe {
            hip_ok(hipStreamSynchronize(self.stream), "restore sync")?;
        }
        sess.n_seen = st.n_seen;
        sess.seen_tokens = tokens;
        sess.last_used = Instant::now();
        Ok(())
    }

    /// Park session `slot` into the shared [`ConversationCache`] if eligible and RAM headroom allows.
    pub fn park_slot(&mut self, slot: usize) -> Result<bool> {
        if !self.conv_cache.enabled() {
            return Ok(false);
        }
        let Some((tokens, st)) = self.snapshot_slot(slot)? else {
            return Ok(false);
        };
        let payload_bytes = st.byte_size();
        if !self.conv_cache.eligible(tokens.len(), payload_bytes) {
            return Ok(false);
        }
        let entry = ParkedEntry {
            tokens,
            img_keys: Vec::new(),
            payload: st,
            payload_bytes,
            pinned: self.sessions[slot].pinned,
            last_used: 0,
        };
        let avail = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| conversation_mem_available(&s))
            .map(|v| v as u64);
        Ok(matches!(
            self.conv_cache.insert_with_admission(entry, avail, false),
            AdmitOutcome::Inserted { .. }
        ))
    }

    /// Search [`ConversationCache`] for an exact full-prefix hit longer than `slot`'s live prefix
    /// and restore it into `slot`. Returns the restored token count (0 on miss).
    pub fn try_restore_parked(&mut self, slot: usize, prompt: &[i32]) -> Result<usize> {
        if !self.conv_cache.enabled() || prompt.len() < 2 {
            return Ok(0);
        }
        let prefix_limit = prompt.len().saturating_sub(1);
        let live_match = self
            .sessions
            .get(slot)
            .map(|s| {
                s.seen_tokens
                    .iter()
                    .zip(prompt.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .unwrap_or(0);
        let Some((tokens, _keys, payload, _from_disk)) =
            self.conv_cache
                .find_and_restore_tiered(&prompt[..prefix_limit], None, |n| n > live_match)
        else {
            return Ok(0);
        };
        let matched = tokens.len();
        self.restore_state_into_slot(slot, tokens, &payload)?;
        Ok(matched)
    }

    fn session_fingerprints(&self) -> (u64, u64) {
        let m = &self.weights.meta;
        let model_tag = format!(
            "inkling2:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}",
            m.arch,
            m.n_phys,
            m.n_visits,
            m.hidden,
            m.inter,
            m.n_head,
            m.n_kv,
            m.head_dim,
            m.d_rel,
            m.rel_extent,
            m.swa_win,
            m.sconv_k,
            m.block_size,
            m.n_experts,
            m.top_k,
            m.vocab_padded,
            m.vocab_unpadded,
            m.n_ctx_train
        );
        let cfg_tag = format!(
            "kv_format={}:swa_ring={}:max_ctx={}",
            self.opts.kv_format,
            self.sessions
                .first()
                .map_or(m.swa_win.max(1024), |s| s.kv.swa_ring),
            self.opts.max_ctx
        );
        (
            talus_state::fnv64(model_tag.as_bytes()),
            talus_state::fnv64(cfg_tag.as_bytes()),
        )
    }

    /// Save live session `slot` in the shared checksummed `STRSESS\x01` container.
    pub fn save_slot_file(&self, slot: usize, path: &Path) -> SessionFileResult<(usize, u64)> {
        let Some((tokens, st)) = self.snapshot_slot(slot).map_err(core_session_error)? else {
            return Err((
                session_status(talus_state::SessionError::Invalid),
                "session is empty (nothing to SAVE)".to_string(),
            ));
        };
        let raw = encode_session_payload(&tokens, &st);
        let (model_fp, config_fp) = self.session_fingerprints();
        let (written, _status) =
            talus_state::write_session_container(path, model_fp, config_fp, &raw)?;
        Ok((st.n_seen, written))
    }

    /// Restore a shared `STRSESS\x01` session file into `slot`, verifying both fingerprints and
    /// all container/payload checksums before touching GPU state.
    pub fn restore_slot_file(
        &mut self,
        slot: usize,
        path: &Path,
    ) -> SessionFileResult<(usize, u64)> {
        let (model_fp, config_fp) = self.session_fingerprints();
        let (raw, total_bytes) = talus_state::read_session_container(path, model_fp, config_fp)
            .map_err(|(error, why)| (session_status(error), why))?;
        let (tokens, st) = decode_session_payload(&raw)
            .map_err(|why| (session_status(talus_state::SessionError::Invalid), why))?;
        if st.n_seen == 0 || st.n_seen > self.opts.max_ctx {
            return Err((
                session_status(talus_state::SessionError::Invalid),
                format!("invalid restored session length {}", st.n_seen),
            ));
        }
        self.restore_state_into_slot(slot, tokens, &st)
            .map_err(core_session_error)?;
        Ok((st.n_seen, total_bytes))
    }

    /// Quantize `x_f32` ONCE and project against multiple weight matrices sharing the same input
    /// (for `wq/wr/wgate` on all 48 visits, and all 5 `wq/wk/wv/wr/wgate` on SWA pass-0 visits).
    fn project_q_shared_x(
        &self,
        x_f32: *const f32,
        n_in: usize,
        targets: &[(&DevMatrix, *mut f32)],
        n_tok: usize,
    ) -> Result<()> {
        if n_tok >= 16 {
            for &(w, y_f32) in targets {
                self.project_q(w, x_f32, y_f32, n_tok)?;
            }
            return Ok(());
        }
        let tk = self.backend.lib();
        let ctx = self.backend.raw_ctx();
        unsafe {
            let rc = (tk.tk_quantize_q8_1)(
                ctx,
                x_f32,
                self.sc.xq.as_mut_ptr(),
                n_in as i32,
                n_tok as i32,
                self.stream as tk_stream,
            );
            if rc != TK_OK {
                return Err(invalid(format!("tk_quantize_q8_1 shared failed: {rc}")));
            }
            for &(w, y_f32) in targets {
                let rc = if let Some(ref pk) = w.packed {
                    (tk.tk_mmvq_packed)(
                        ctx,
                        pk.as_ptr(),
                        self.sc.xq.as_ptr(),
                        y_f32,
                        n_tok as i32,
                        self.stream as tk_stream,
                    )
                } else {
                    (tk.tk_mmvq)(
                        ctx,
                        quant_type_to_tk(w.qtype),
                        w.buf.as_ptr(),
                        self.sc.xq.as_ptr(),
                        y_f32,
                        w.n_in as i32,
                        w.n_out as i32,
                        n_tok as i32,
                        self.stream as tk_stream,
                    )
                };
                if rc != TK_OK {
                    return Err(invalid(format!("project_q_shared_x failed: {rc}")));
                }
            }
        }
        Ok(())
    }

    /// Shared quantized linear projection: `y[T, n_out] = x[T, n_in] @ w^T`.
    /// Uses hipBLAS FP16 WMMA Tensor Cores for `Q8_0` trunk prefill (`n_tok >= 16`) and
    /// wave32 `tk_mmvq` for decode/verify (`n_tok <= 15` or vocab head).
    fn project_q(
        &self,
        w: &DevMatrix,
        x_f32: *const f32,
        y_f32: *mut f32,
        n_tok: usize,
    ) -> Result<()> {
        if w.qtype == QuantType::Q8_0
            && n_tok >= 16
            && w.n_out * w.n_in * 2 <= self.sc.pf_w_f16.bytes()
        {
            unsafe {
                check_tki(
                    (self.tki.tki_q8_0_gemm_f16)(
                        self.blas_handle,
                        w.buf.as_ptr(),
                        x_f32,
                        y_f32,
                        self.sc.pf_w_f16.as_mut_ptr(),
                        self.sc.pf_x_f16.as_mut_ptr(),
                        n_tok as i32,
                        w.n_in as i32,
                        w.n_out as i32,
                        self.stream as *mut c_void,
                    ),
                    "tki_q8_0_gemm_f16",
                )?;
            }
            return Ok(());
        }
        let tk = self.backend.lib();
        let ctx = self.backend.raw_ctx();
        let qtype = quant_type_to_tk(w.qtype);
        let mut off = 0usize;
        while off < n_tok {
            let chunk = (n_tok - off).min(64);
            unsafe {
                let x_ptr = x_f32.add(off * w.n_in);
                let y_ptr = y_f32.add(off * w.n_out);
                let rc = (tk.tk_quantize_q8_1)(
                    ctx,
                    x_ptr,
                    self.sc.xq.as_mut_ptr(),
                    w.n_in as i32,
                    chunk as i32,
                    self.stream as tk_stream,
                );
                if rc != TK_OK {
                    return Err(invalid(format!("tk_quantize_q8_1 failed: {rc}")));
                }
                let rc = if chunk <= 16 {
                    if let Some(ref pk) = w.packed {
                        (tk.tk_mmvq_packed)(
                            ctx,
                            pk.as_ptr(),
                            self.sc.xq.as_ptr(),
                            y_ptr,
                            chunk as i32,
                            self.stream as tk_stream,
                        )
                    } else {
                        (tk.tk_mmvq)(
                            ctx,
                            qtype,
                            w.buf.as_ptr(),
                            self.sc.xq.as_ptr(),
                            y_ptr,
                            w.n_in as i32,
                            w.n_out as i32,
                            chunk as i32,
                            self.stream as tk_stream,
                        )
                    }
                } else {
                    (tk.tk_mmvq)(
                        ctx,
                        qtype,
                        w.buf.as_ptr(),
                        self.sc.xq.as_ptr(),
                        y_ptr,
                        w.n_in as i32,
                        w.n_out as i32,
                        chunk as i32,
                        self.stream as tk_stream,
                    )
                };
                if rc != TK_OK {
                    return Err(invalid(format!("project_q (chunk={chunk}) failed: {rc}")));
                }
            }
            off += chunk;
        }
        Ok(())
    }

    /// Run a contiguous prefill chunk `[tokens]` for `slot` starting at `pos0 = sessions[slot].n_seen`.
    /// Returns logits for the last token if `want_logits` is true.
    pub fn prefill_chunk(
        &mut self,
        slot: usize,
        tokens: &[i32],
        want_logits: bool,
        on_visit: Option<&mut dyn FnMut(usize)>,
    ) -> Result<Option<Vec<f32>>> {
        self.prefill_chunk_with_vision(slot, tokens, &[], want_logits, on_visit)
    }

    /// Same as [`Self::prefill_chunk`], but replaces token positions `(local_idx, embed_row)` in
    /// `self.sc.cur` with pre-computed ViT soft-token embeddings (for `<|content_image|>` spans).
    pub fn prefill_chunk_with_vision(
        &mut self,
        slot: usize,
        tokens: &[i32],
        vision_overrides: &[(usize, &[f32])],
        want_logits: bool,
        on_visit: Option<&mut dyn FnMut(usize)>,
    ) -> Result<Option<Vec<f32>>> {
        let mut disabled = talus_sched::LayerYieldPlanner::new(0.0);
        let outcome = self.prefill_chunk_with_vision_yield(
            slot,
            tokens,
            vision_overrides,
            want_logits,
            on_visit,
            &mut disabled,
            false,
            0.0,
            None,
        )?;
        Ok(outcome.logits)
    }

    /// Chunked prefill with optional vision embedding overrides and full intra-visit
    /// activation save/restore yielding so sibling decode slots can interleave mid-chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_chunk_with_vision_yield(
        &mut self,
        slot: usize,
        tokens: &[i32],
        vision_overrides: &[(usize, &[f32])],
        want_logits: bool,
        mut on_visit: Option<&mut dyn FnMut(usize)>,
        yield_planner: &mut talus_sched::LayerYieldPlanner,
        has_decoders: bool,
        decode_share: f64,
        on_yield: Option<&mut dyn FnMut(&mut Inkling2Engine, f64) -> Result<(f64, bool)>>,
    ) -> Result<Inkling2PrefillOutcome> {
        let t_len = tokens.len();
        if t_len == 0 {
            return Ok(Inkling2PrefillOutcome {
                logits: None,
                decode_ms: 0.0,
                unyielded_tail_ms: None,
                yields_done: 0,
            });
        }
        if t_len > self.opts.max_chunk {
            return Err(invalid(format!(
                "prefill_chunk T={t_len} > max_chunk={}",
                self.opts.max_chunk
            )));
        }
        let meta = self.weights.meta.clone();
        let pos0 = self.sessions[slot].n_seen;
        let end_pos = pos0 + t_len;
        let _ = self.ensure_slot_kv(slot, end_pos, pos0, &[])?;
        self.sessions[slot].last_used = Instant::now();

        let pos_host: Vec<i32> = (0..t_len).map(|i| (pos0 + i) as i32).collect();
        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    self.sc.tok_ids.as_mut_ptr(),
                    tokens.as_ptr() as *const c_void,
                    t_len * 4,
                    hipMemcpyHostToDevice,
                    self.stream,
                ),
                "h2d tok_ids",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.sc.pos_dev.as_mut_ptr(),
                    pos_host.as_ptr() as *const c_void,
                    t_len * 4,
                    hipMemcpyHostToDevice,
                    self.stream,
                ),
                "h2d pos_dev",
            )?;
        }

        let npu_lease = self
            .fv51_npu
            .as_ref()
            .and_then(|n| n.begin_chunk_lease(&self.tki, t_len));
        let mut yield_ctx = on_yield.and_then(|cb| {
            let sess = yield_planner.begin_chunk(t_len, meta.n_visits, has_decoders, decode_share);
            sess.is_enabled().then(|| VisitYieldCtx {
                planner: yield_planner,
                sess,
                n_visits: meta.n_visits,
                t_slice: Instant::now(),
                decode_ms: 0.0,
                last_slice_ms: None,
                on_yield: cb,
            })
        });
        let visits_res = self.run_48_visits(
            &[slot],
            Some((slot, pos0)),
            t_len,
            want_logits,
            false,
            false,
            vision_overrides,
            &mut on_visit,
            yield_ctx.as_mut(),
        );
        if let Err(e) = visits_res {
            if let Some(ref npu) = self.fv51_npu {
                npu.end_chunk_lease(&self.tki, npu_lease, pos0, t_len);
            }
            return Err(e);
        }
        let (decode_ms, unyielded_tail_ms, yields_done) = match yield_ctx {
            Some(ctx) => {
                let tail_ms = (ctx.sess.yields_done() > 0)
                    .then(|| ctx.t_slice.elapsed().as_secs_f64() * 1000.0);
                (ctx.decode_ms, tail_ms, ctx.sess.yields_done())
            }
            None => (0.0, None, 0),
        };

        self.sessions[slot].n_seen = end_pos;
        self.sessions[slot].seen_tokens.extend_from_slice(tokens);

        let tail_res = (|| -> Result<Option<Vec<f32>>> {
            if let Some(ref ds) = self.dspark {
                let taps = [
                    self.sc.taps[0].as_ptr() as *const f32,
                    self.sc.taps[1].as_ptr() as *const f32,
                    self.sc.taps[2].as_ptr() as *const f32,
                    self.sc.taps[3].as_ptr() as *const f32,
                ];
                ds.ingest_taps(slot, taps, &pos_host, &self.tki, &self.backend, self.stream)?;
            }

            if want_logits {
                let v_u = meta.vocab_unpadded;
                let mut out = vec![0.0f32; v_u];
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            out.as_mut_ptr() as *mut c_void,
                            self.sc.logits.as_ptr(),
                            v_u * 4,
                            hipMemcpyDeviceToHost,
                            self.stream,
                        ),
                        "d2h logits",
                    )?;
                    hip_ok(hipStreamSynchronize(self.stream), "sync prefill logits")?;
                }
                Ok(Some(out))
            } else {
                unsafe {
                    hip_ok(hipStreamSynchronize(self.stream), "sync prefill chunk")?;
                }
                Ok(None)
            }
        })();

        if let Some(ref npu) = self.fv51_npu {
            npu.end_chunk_lease(&self.tki, npu_lease, pos0, t_len);
        }
        let out = tail_res?;

        Ok(Inkling2PrefillOutcome {
            logits: out,
            decode_ms,
            unyielded_tail_ms,
            yields_done,
        })
    }

    /// Saves/restores cross-visit prefill activations around a yielded decode callback.
    fn run_visit_yield(
        &mut self,
        ctx: &mut VisitYieldCtx<'_>,
        visit: usize,
        n_tok: usize,
        save_prelude: bool,
        save_bank: bool,
        active_blocks: &[usize],
    ) -> Result<()> {
        if !ctx.sess.should_yield_after(visit, ctx.n_visits) {
            return Ok(());
        }
        unsafe {
            hip_ok(hipStreamSynchronize(self.stream), "yield pre-sync")?;
        }
        let slice_ms = ctx.t_slice.elapsed().as_secs_f64() * 1000.0;
        let need_alloc = self
            .yield_snap
            .as_ref()
            .is_none_or(|s| s.cap_tok < n_tok || s.hidden != self.weights.meta.hidden);
        if need_alloc {
            self.yield_snap = Some(PrefillYieldSnapshot::alloc(
                self.opts.max_chunk.max(n_tok),
                self.weights.meta.hidden,
            )?);
        }
        let save_taps = self.dspark.is_some();
        let mut snap = self.yield_snap.take().unwrap();
        PrefillYieldSnapshot::copy_between(
            true,
            &mut snap,
            &mut self.sc,
            n_tok,
            save_prelude,
            save_bank,
            save_taps,
            active_blocks,
            self.stream,
        )?;
        let res = (ctx.on_yield)(self, slice_ms);
        let restore_res = PrefillYieldSnapshot::copy_between(
            false,
            &mut snap,
            &mut self.sc,
            n_tok,
            save_prelude,
            save_bank,
            save_taps,
            active_blocks,
            self.stream,
        );
        self.yield_snap = Some(snap);
        let (dec_ms, keep) = res?;
        restore_res?;
        ctx.decode_ms += dec_ms;
        ctx.last_slice_ms = Some(slice_ms);
        ctx.sess
            .record_yield(ctx.planner, visit, ctx.n_visits, slice_ms);
        if !keep {
            ctx.sess = talus_sched::ChunkYieldSession::disabled();
        }
        ctx.t_slice = Instant::now();
        Ok(())
    }

    /// Upload all 48-visit per-slot KV descriptors and ShortConv history pointers in one batch
    /// before decode / HIP graph replay (zero H2D copies inside the 48-visit loop!).
    fn upload_decode_tables(&self, slot_ids: &[usize]) -> Result<()> {
        let meta = &self.weights.meta;
        let b_len = slot_ids.len();
        let kv_fmt = self.opts.kv_format;
        let s = self.stream;

        let mut swa_descs = Vec::with_capacity(meta.n_swa_visits * b_len);
        for kv_slot in 0..meta.n_swa_visits {
            for &si in slot_ids {
                let sess = &self.sessions[si];
                swa_descs.push(TkiAttnSlotDesc {
                    k_buf: sess.kv.k_swa[kv_slot].as_ptr() as *mut c_void,
                    v_buf: sess.kv.v_swa[kv_slot].as_ptr() as *mut c_void,
                    k_scale: std::ptr::null_mut(),
                    v_scale: std::ptr::null_mut(),
                    page_table: std::ptr::null(),
                    pos: sess.n_seen as i32,
                    kv_cap: sess.kv.swa_ring as i32,
                });
            }
        }
        let mut glob_descs = Vec::with_capacity(meta.n_global_visits * b_len);
        for kv_slot in 0..meta.n_global_visits {
            for &si in slot_ids {
                let sess = &self.sessions[si];
                glob_descs.push(TkiAttnSlotDesc {
                    k_buf: sess.kv.k_glob[kv_slot].as_ptr() as *mut c_void,
                    v_buf: sess.kv.v_glob[kv_slot].as_ptr() as *mut c_void,
                    k_scale: if kv_has_scales(kv_fmt) {
                        sess.kv.ks_glob[kv_slot].as_ptr() as *mut c_void
                    } else {
                        std::ptr::null_mut()
                    },
                    v_scale: if kv_has_scales(kv_fmt) {
                        sess.kv.vs_glob[kv_slot].as_ptr() as *mut c_void
                    } else {
                        std::ptr::null_mut()
                    },
                    page_table: std::ptr::null(),
                    pos: sess.n_seen as i32,
                    kv_cap: sess.kv.global_cap as i32,
                });
            }
        }
        let mut sc_k = Vec::with_capacity(meta.n_visits * b_len);
        let mut sc_v = Vec::with_capacity(meta.n_visits * b_len);
        let mut sc_a = Vec::with_capacity(meta.n_visits * b_len);
        let mut sc_m = Vec::with_capacity(meta.n_visits * b_len);
        for v_idx in 0..meta.n_visits {
            for &si in slot_ids {
                let sess = &self.sessions[si];
                sc_k.push(sess.sc_k_hist[v_idx].as_ptr() as *mut f32);
                sc_v.push(sess.sc_v_hist[v_idx].as_ptr() as *mut f32);
                sc_a.push(sess.sc_attn_hist[v_idx].as_ptr() as *mut f32);
                sc_m.push(sess.sc_mlp_hist[v_idx].as_ptr() as *mut f32);
            }
        }
        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    self.sc.swa_descs_all.as_mut_ptr(),
                    swa_descs.as_ptr() as *const c_void,
                    swa_descs.len() * std::mem::size_of::<TkiAttnSlotDesc>(),
                    hipMemcpyHostToDevice,
                    s,
                ),
                "h2d swa_descs_all",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.sc.glob_descs_all.as_mut_ptr(),
                    glob_descs.as_ptr() as *const c_void,
                    glob_descs.len() * std::mem::size_of::<TkiAttnSlotDesc>(),
                    hipMemcpyHostToDevice,
                    s,
                ),
                "h2d glob_descs_all",
            )?;
            let ptr_b = sc_k.len() * std::mem::size_of::<*mut f32>();
            hip_ok(
                hipMemcpyAsync(
                    self.sc.sc_k_ptrs_all.as_mut_ptr(),
                    sc_k.as_ptr() as *const c_void,
                    ptr_b,
                    hipMemcpyHostToDevice,
                    s,
                ),
                "h2d sc_k_ptrs_all",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.sc.sc_v_ptrs_all.as_mut_ptr(),
                    sc_v.as_ptr() as *const c_void,
                    ptr_b,
                    hipMemcpyHostToDevice,
                    s,
                ),
                "h2d sc_v_ptrs_all",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.sc.sc_a_ptrs_all.as_mut_ptr(),
                    sc_a.as_ptr() as *const c_void,
                    ptr_b,
                    hipMemcpyHostToDevice,
                    s,
                ),
                "h2d sc_a_ptrs_all",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.sc.sc_m_ptrs_all.as_mut_ptr(),
                    sc_m.as_ptr() as *const c_void,
                    ptr_b,
                    hipMemcpyHostToDevice,
                    s,
                ),
                "h2d sc_m_ptrs_all",
            )?;
        }
        Ok(())
    }

    /// Run one batched decode step across `slot_ids` (`1..=MAX_BATCH_SLOTS`) with 1 token per slot.
    /// Uses captured HIP graphs (keyed by `B`) for zero host launch overhead across all 48 visits.
    pub fn decode_slots(&mut self, slot_ids: &[usize], tokens: &[i32]) -> Result<Vec<Vec<f32>>> {
        let b_len = slot_ids.len();
        if b_len == 0 || b_len != tokens.len() || b_len > MAX_BATCH_SLOTS {
            return Err(invalid("invalid decode_slots batch"));
        }
        let mut pos_host = Vec::with_capacity(b_len);
        let mut busy_mask = vec![false; self.sessions.len()];
        for &s in slot_ids {
            if s < busy_mask.len() {
                busy_mask[s] = true;
            }
        }
        for &s in slot_ids {
            let pos = self.sessions[s].n_seen;
            let _ = self.ensure_slot_kv(s, pos + 1, pos, &busy_mask)?;
            self.sessions[s].last_used = Instant::now();
            pos_host.push(pos as i32);
        }
        let meta = self.weights.meta.clone();

        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    self.sc.tok_ids.as_mut_ptr(),
                    tokens.as_ptr() as *const c_void,
                    b_len * 4,
                    hipMemcpyHostToDevice,
                    self.stream,
                ),
                "h2d decode tok_ids",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.sc.pos_dev.as_mut_ptr(),
                    pos_host.as_ptr() as *const c_void,
                    b_len * 4,
                    hipMemcpyHostToDevice,
                    self.stream,
                ),
                "h2d decode pos_dev",
            )?;
        }
        self.upload_decode_tables(slot_ids)?;

        let v_u = meta.vocab_unpadded;
        let v_p = meta.vocab_padded;
        let mut flat = vec![0.0f32; b_len * v_p];
        let spec_guard = self.can_speculate_guard();
        let max_attempts = if spec_guard { 4 } else { 1 };
        let mut done = false;
        for _attempt in 0..max_attempts {
            let use_guard = self.can_speculate_guard();
            if use_guard {
                if !self
                    .expert_cache
                    .as_ref()
                    .is_some_and(talus_mem::SparseVmmExpertCache::all_resident)
                {
                    self.snapshot_sconv_dev(slot_ids)?;
                }
                if let Some(ref mut ec) = self.expert_cache {
                    ec.reset_guard_misses();
                }
                self.guard_active = true;
            }
            let step_res: Result<()> = (|| {
                if self.graphs_allowed() {
                    if let Some(&exec) = self.decode_graphs.get(&b_len) {
                        unsafe {
                            hip_ok(hipGraphLaunch(exec, self.stream), "hipGraphLaunch decode")?;
                        }
                    } else {
                        let mut graph: hipGraph_t = std::ptr::null_mut();
                        let mut exec: hipGraphExec_t = std::ptr::null_mut();
                        unsafe {
                            hip_ok(
                                hipStreamBeginCapture(
                                    self.stream,
                                    hipStreamCaptureMode::hipStreamCaptureModeThreadLocal,
                                ),
                                "hipStreamBeginCapture decode",
                            )?;
                        }
                        let mut no_cb: Option<&mut dyn FnMut(usize)> = None;
                        let cap_res = self.run_48_visits(
                            slot_ids,
                            None,
                            b_len,
                            true,
                            true,
                            false,
                            &[],
                            &mut no_cb,
                            None,
                        );
                        unsafe {
                            let end_rc = hipStreamEndCapture(self.stream, &mut graph);
                            if cap_res.is_err() || !end_rc.is_success() || graph.is_null() {
                                if !graph.is_null() {
                                    let _ = hipGraphDestroy(graph);
                                }
                                cap_res?;
                                hip_ok(end_rc, "hipStreamEndCapture decode")?;
                            }
                            let inst_rc = hipGraphInstantiate(
                                &mut exec,
                                graph,
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                0,
                            );
                            let _ = hipGraphDestroy(graph);
                            hip_ok(inst_rc, "hipGraphInstantiate decode")?;
                            hip_ok(hipGraphLaunch(exec, self.stream), "hipGraphLaunch decode")?;
                        }
                        self.decode_graphs.insert(b_len, exec);
                    }
                } else {
                    let mut no_cb: Option<&mut dyn FnMut(usize)> = None;
                    self.run_48_visits(
                        slot_ids,
                        None,
                        b_len,
                        true,
                        true,
                        false,
                        &[],
                        &mut no_cb,
                        None,
                    )?;
                }
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            flat.as_mut_ptr() as *mut c_void,
                            self.sc.logits.as_ptr(),
                            b_len * v_p * 4,
                            hipMemcpyDeviceToHost,
                            self.stream,
                        ),
                        "d2h decode logits",
                    )?;
                    hip_ok(hipStreamSynchronize(self.stream), "sync decode logits")?;
                }
                Ok(())
            })();
            self.guard_active = false;
            step_res?;
            if use_guard {
                let misses = self
                    .expert_cache
                    .as_mut()
                    .map(talus_mem::SparseVmmExpertCache::take_guard_misses)
                    .unwrap_or_default();
                if !misses.is_empty() {
                    self.restore_sconv_dev(slot_ids)?;
                    if let (Some(ref mut ec), Some(ref mut es)) =
                        (&mut self.expert_cache, &mut self.expert_source)
                    {
                        ec.fault_guard_misses(&misses, es).map_err(invalid)?;
                    }
                    continue;
                }
            }
            done = true;
            break;
        }
        if !done {
            // Pathological tiny slot cap: fall back to host-synced ungraphed step.
            let mut no_cb: Option<&mut dyn FnMut(usize)> = None;
            self.run_48_visits(
                slot_ids,
                None,
                b_len,
                true,
                true,
                false,
                &[],
                &mut no_cb,
                None,
            )?;
            unsafe {
                hip_ok(
                    hipMemcpyAsync(
                        flat.as_mut_ptr() as *mut c_void,
                        self.sc.logits.as_ptr(),
                        b_len * v_p * 4,
                        hipMemcpyDeviceToHost,
                        self.stream,
                    ),
                    "d2h decode logits",
                )?;
                hip_ok(hipStreamSynchronize(self.stream), "sync decode logits")?;
            }
        }

        for (&s, &tok) in slot_ids.iter().zip(tokens.iter()) {
            self.sessions[s].n_seen += 1;
            self.sessions[s].seen_tokens.push(tok);
        }
        if let Some(ref ds) = self.dspark {
            let d = meta.hidden;
            for (i, &sl) in slot_ids.iter().enumerate() {
                let pos = (self.sessions[sl].n_seen.saturating_sub(1)) as i32;
                let taps = unsafe {
                    [
                        (self.sc.taps[0].as_ptr() as *const f32).add(i * d),
                        (self.sc.taps[1].as_ptr() as *const f32).add(i * d),
                        (self.sc.taps[2].as_ptr() as *const f32).add(i * d),
                        (self.sc.taps[3].as_ptr() as *const f32).add(i * d),
                    ]
                };
                ds.ingest_taps(sl, taps, &[pos], &self.tki, &self.backend, self.stream)?;
            }
        }
        Ok((0..b_len)
            .map(|i| flat[i * v_p..i * v_p + v_u].to_vec())
            .collect())
    }

    /// Commit `n_commit` (`1..=window_len`) verified tokens starting at `pos0` after
    /// [`Self::verify_window`]: restores each visit's exact post-step ShortConv-4 history from the
    /// on-GPU trace in O(1) D2D copies (zero re-prefill!) and ingests the committed taps into DSpark.
    pub fn commit_verify(
        &mut self,
        slot: usize,
        pos0: usize,
        n_commit: usize,
        window_len: usize,
    ) -> Result<()> {
        let meta = &self.weights.meta;
        let kv_dim = meta.kv_dim();
        let d = meta.hidden;
        let kv_hist_b = 3 * kv_dim * 4;
        let d_hist_b = 3 * d * 4;
        if n_commit < window_len && n_commit > 0 {
            let t_idx = n_commit - 1;
            let sess = &mut self.sessions[slot];
            for v in 0..meta.n_visits {
                let kv_off = (v * MAX_VERIFY_TOKENS + t_idx) * 3 * kv_dim;
                let d_off = (v * MAX_VERIFY_TOKENS + t_idx) * 3 * d;
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            sess.sc_k_hist[v].as_mut_ptr(),
                            (self.sc.sc_k_trace.as_ptr() as *const f32).add(kv_off)
                                as *const c_void,
                            kv_hist_b,
                            hipMemcpyDeviceToDevice,
                            self.stream,
                        ),
                        "commit_verify sc_k",
                    )?;
                    hip_ok(
                        hipMemcpyAsync(
                            sess.sc_v_hist[v].as_mut_ptr(),
                            (self.sc.sc_v_trace.as_ptr() as *const f32).add(kv_off)
                                as *const c_void,
                            kv_hist_b,
                            hipMemcpyDeviceToDevice,
                            self.stream,
                        ),
                        "commit_verify sc_v",
                    )?;
                    hip_ok(
                        hipMemcpyAsync(
                            sess.sc_attn_hist[v].as_mut_ptr(),
                            (self.sc.sc_a_trace.as_ptr() as *const f32).add(d_off) as *const c_void,
                            d_hist_b,
                            hipMemcpyDeviceToDevice,
                            self.stream,
                        ),
                        "commit_verify sc_a",
                    )?;
                    hip_ok(
                        hipMemcpyAsync(
                            sess.sc_mlp_hist[v].as_mut_ptr(),
                            (self.sc.sc_m_trace.as_ptr() as *const f32).add(d_off) as *const c_void,
                            d_hist_b,
                            hipMemcpyDeviceToDevice,
                            self.stream,
                        ),
                        "commit_verify sc_m",
                    )?;
                }
            }
            sess.n_seen = pos0 + n_commit;
            sess.seen_tokens.truncate(pos0 + n_commit);
        }
        self.commit_dspark_verify_taps(slot, pos0, n_commit)
    }

    /// Commit the winning root-to-leaf path `path_nodes` (`path_nodes[0] == 0`) after [`Self::verify_tree`]:
    /// - Restores exact post-step ShortConv-4 histories from `sc_*_trace[v][leaf]`
    /// - Compacts SWA & Global KV rows in-place via `tki_kv_compact_rows` (no-op when main branch won!)
    /// - Compacts `self.sc.taps[0..4]` rows if an alternate branch won and ingests into FEAG3/DSpark.
    pub fn commit_tree(
        &mut self,
        slot: usize,
        pos0: usize,
        path_nodes: &[usize],
        path_tokens: &[i32],
    ) -> Result<()> {
        if path_nodes.is_empty() {
            return Ok(());
        }
        let leaf = *path_nodes.last().unwrap();
        let meta = self.weights.meta.clone();
        let kv_dim = meta.kv_dim();
        let d = meta.hidden;
        let kv_hist_b = 3 * kv_dim * 4;
        let d_hist_b = 3 * d * 4;

        // 1. Restore exact ShortConv-4 post-step history of `leaf` across all 48 visits.
        {
            let sess = &mut self.sessions[slot];
            for v in 0..meta.n_visits {
                let kv_off = (v * MAX_VERIFY_TOKENS + leaf) * 3 * kv_dim;
                let d_off = (v * MAX_VERIFY_TOKENS + leaf) * 3 * d;
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            sess.sc_k_hist[v].as_mut_ptr(),
                            (self.sc.sc_k_trace.as_ptr() as *const f32).add(kv_off)
                                as *const c_void,
                            kv_hist_b,
                            hipMemcpyDeviceToDevice,
                            self.stream,
                        ),
                        "commit_tree sc_k",
                    )?;
                    hip_ok(
                        hipMemcpyAsync(
                            sess.sc_v_hist[v].as_mut_ptr(),
                            (self.sc.sc_v_trace.as_ptr() as *const f32).add(kv_off)
                                as *const c_void,
                            kv_hist_b,
                            hipMemcpyDeviceToDevice,
                            self.stream,
                        ),
                        "commit_tree sc_v",
                    )?;
                    hip_ok(
                        hipMemcpyAsync(
                            sess.sc_attn_hist[v].as_mut_ptr(),
                            (self.sc.sc_a_trace.as_ptr() as *const f32).add(d_off) as *const c_void,
                            d_hist_b,
                            hipMemcpyDeviceToDevice,
                            self.stream,
                        ),
                        "commit_tree sc_a",
                    )?;
                    hip_ok(
                        hipMemcpyAsync(
                            sess.sc_mlp_hist[v].as_mut_ptr(),
                            (self.sc.sc_m_trace.as_ptr() as *const f32).add(d_off) as *const c_void,
                            d_hist_b,
                            hipMemcpyDeviceToDevice,
                            self.stream,
                        ),
                        "commit_tree sc_m",
                    )?;
                }
            }
        }

        // 2. If an alternate branch won (`nd != k`), compact winning KV rows & tap rows in-place.
        let mut src_pos = Vec::with_capacity(path_nodes.len());
        let mut dst_pos = Vec::with_capacity(path_nodes.len());
        for (k, &nd) in path_nodes.iter().enumerate() {
            if nd != k {
                src_pos.push((pos0 + nd) as i32);
                dst_pos.push((pos0 + k) as i32);
            }
        }
        if !src_pos.is_empty() {
            let n_moves = src_pos.len();
            unsafe {
                hip_ok(
                    hipMemcpyAsync(
                        self.sc.tree_compact_src_dev.as_mut_ptr(),
                        src_pos.as_ptr() as *const c_void,
                        n_moves * 4,
                        hipMemcpyHostToDevice,
                        self.stream,
                    ),
                    "commit_tree src_pos H2D",
                )?;
                hip_ok(
                    hipMemcpyAsync(
                        self.sc.tree_compact_dst_dev.as_mut_ptr(),
                        dst_pos.as_ptr() as *const c_void,
                        n_moves * 4,
                        hipMemcpyHostToDevice,
                        self.stream,
                    ),
                    "commit_tree dst_pos H2D",
                )?;
                let sess = &self.sessions[slot];
                let kv_fmt = self.opts.kv_format;
                let has_sc = kv_has_scales(kv_fmt);
                for kv_slot in 0..meta.n_swa_visits {
                    check_tki(
                        (self.tki.tki_kv_compact_rows)(
                            sess.kv.k_swa[kv_slot].as_ptr() as *mut c_void,
                            sess.kv.v_swa[kv_slot].as_ptr() as *mut c_void,
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            self.sc.tree_compact_src_dev.as_ptr() as *const i32,
                            self.sc.tree_compact_dst_dev.as_ptr() as *const i32,
                            n_moves as i32,
                            meta.n_kv as i32,
                            meta.head_dim as i32,
                            sess.kv.swa_ring as i32,
                            1,
                            TKI_KV_F16,
                            0,
                            self.stream as *mut c_void,
                        ),
                        "commit_tree kv_compact swa",
                    )?;
                }
                for kv_slot in 0..meta.n_global_visits {
                    check_tki(
                        (self.tki.tki_kv_compact_rows)(
                            sess.kv.k_glob[kv_slot].as_ptr() as *mut c_void,
                            sess.kv.v_glob[kv_slot].as_ptr() as *mut c_void,
                            if has_sc {
                                sess.kv.ks_glob[kv_slot].as_ptr() as *mut c_void
                            } else {
                                std::ptr::null_mut()
                            },
                            if has_sc {
                                sess.kv.vs_glob[kv_slot].as_ptr() as *mut c_void
                            } else {
                                std::ptr::null_mut()
                            },
                            std::ptr::null(),
                            self.sc.tree_compact_src_dev.as_ptr() as *const i32,
                            self.sc.tree_compact_dst_dev.as_ptr() as *const i32,
                            n_moves as i32,
                            meta.n_kv as i32,
                            meta.head_dim as i32,
                            sess.kv.global_cap as i32,
                            0,
                            kv_fmt,
                            0,
                            self.stream as *mut c_void,
                        ),
                        "commit_tree kv_compact global",
                    )?;
                }
                // Compact `self.sc.taps[0..4]` rows in strictly ascending k order (safe since nd > k).
                for tap in &self.sc.taps {
                    let base = tap.as_ptr() as *mut f32;
                    for (k, &nd) in path_nodes.iter().enumerate() {
                        if nd != k {
                            hip_ok(
                                hipMemcpyAsync(
                                    base.add(k * d) as *mut c_void,
                                    base.add(nd * d) as *const c_void,
                                    d * 4,
                                    hipMemcpyDeviceToDevice,
                                    self.stream,
                                ),
                                "commit_tree compact tap",
                            )?;
                        }
                    }
                }
            }
        }

        // 3. Advance session state and ingest compacted winning taps into FEAG3 / DSpark.
        let n_commit = path_nodes.len();
        let sess = &mut self.sessions[slot];
        sess.n_seen = pos0 + n_commit;
        sess.seen_tokens.truncate(pos0);
        sess.seen_tokens.extend_from_slice(path_tokens);
        self.commit_dspark_verify_taps(slot, pos0, n_commit)
    }

    /// Commit `n_commit` accepted verify-window target taps starting at `pos0` into DSpark.
    pub fn commit_dspark_verify_taps(
        &self,
        slot: usize,
        pos0: usize,
        n_commit: usize,
    ) -> Result<()> {
        let Some(ref ds) = self.dspark else {
            return Ok(());
        };
        if n_commit == 0 {
            return Ok(());
        }
        let positions: Vec<i32> = (0..n_commit).map(|i| (pos0 + i) as i32).collect();
        let taps = [
            self.sc.taps[0].as_ptr() as *const f32,
            self.sc.taps[1].as_ptr() as *const f32,
            self.sc.taps[2].as_ptr() as *const f32,
            self.sc.taps[3].as_ptr() as *const f32,
        ];
        ds.ingest_taps(
            slot,
            taps,
            &positions,
            &self.tki,
            &self.backend,
            self.stream,
        )
    }

    /// Draft speculative tokens using the loaded DSpark Block-8 or native FEAG3M01 drafter.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_dspark(
        &self,
        slot: usize,
        anchor_tok: i32,
        apos: usize,
        max_k: usize,
        conf_thr: f32,
        skip_conf0: f32,
        ignore_eos: bool,
        eos_ids: &[i32],
    ) -> Result<Option<(Vec<i32>, Vec<f32>)>> {
        let Some(ref drafter) = self.dspark else {
            return Ok(None);
        };
        let res = match drafter {
            Inkling2Drafter::DSpark(ds) => {
                let target_vocab = match &self.weights.vocab {
                    Inkling2VocabWeights::Gguf { token_embd, output } => DSparkTargetVocab::Gguf {
                        embed_ptr: token_embd.buf.as_ptr(),
                        embed_qtype: token_embd.qtype,
                        lm_head_ptr: output.buf.as_ptr(),
                        lm_head_qtype: output.qtype,
                    },
                    Inkling2VocabWeights::Fv51(fv) => DSparkTargetVocab::Fv51 {
                        fv,
                        x_rot_scratch: self.sc.fv51_x_rot.as_ref().unwrap().as_ptr() as *mut c_void,
                    },
                };
                ds.draft_block(
                    slot,
                    anchor_tok,
                    apos,
                    target_vocab,
                    &self.tki,
                    &self.backend,
                    self.stream,
                )?
            }
            Inkling2Drafter::Feag3(fe) => {
                let fv = self
                    .weights
                    .fv51()
                    .ok_or_else(|| invalid("FEAG3M01 drafter requires FV51MAC1 weights"))?;
                fe.draft_chain(
                    slot,
                    anchor_tok,
                    apos,
                    max_k,
                    conf_thr,
                    skip_conf0,
                    ignore_eos,
                    eos_ids,
                    fv,
                    &self.weights.token_embd_norm,
                    &self.tki,
                    &self.backend,
                    self.stream,
                )?
            }
        };
        Ok(Some(res))
    }

    /// Draft stochastic speculative tokens (`d ~ q_s`) with exact sparse proposal distributions
    /// when a native `FEAG3M01` drafter is loaded (`temperature > 0`). Returns `Ok(None)` for
    /// non-FEAG3 drafters so callers fall back to greedy/point-mass `draft_dspark`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_dspark_sampled(
        &self,
        slot: usize,
        anchor_tok: i32,
        apos: usize,
        max_k: usize,
        samp: &SampCfg,
        rng: &mut Mt19937_64,
        matcher: Option<&Matcher>,
        ignore_eos: bool,
        eos_ids: &[i32],
    ) -> Result<Option<SampledDraftBatch>> {
        let Some(Inkling2Drafter::Feag3(ref fe)) = self.dspark else {
            return Ok(None);
        };
        let fv = self
            .weights
            .fv51()
            .ok_or_else(|| invalid("FEAG3M01 drafter requires FV51MAC1 weights"))?;
        let batch = fe.draft_chain_sampled(
            slot,
            anchor_tok,
            apos,
            max_k,
            samp,
            rng,
            matcher,
            ignore_eos,
            eos_ids,
            fv,
            &self.weights.token_embd_norm,
            &self.tki,
            &self.backend,
            self.stream,
        )?;
        Ok(Some(batch))
    }

    /// Draft an EV-pruned greedy speculative tree via native `FEAG3M01` (returns `Ok(None)` if not FEAG3).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_feag_tree_greedy(
        &self,
        slot: usize,
        anchor_tok: i32,
        apos: usize,
        max_tree_nodes: usize,
        conf_thr: f32,
        skip_conf0: f32,
        branch_p2_thr: f32,
        dt_ms: f32,
        ignore_eos: bool,
        eos_ids: &[i32],
    ) -> Result<Option<SpecTree>> {
        let Some(Inkling2Drafter::Feag3(ref fe)) = self.dspark else {
            return Ok(None);
        };
        let fv = self
            .weights
            .fv51()
            .ok_or_else(|| invalid("FEAG3M01 drafter requires FV51MAC1 weights"))?;
        let tree = fe.draft_tree_greedy(
            slot,
            anchor_tok,
            apos,
            max_tree_nodes,
            conf_thr,
            skip_conf0,
            branch_p2_thr,
            dt_ms,
            ignore_eos,
            eos_ids,
            fv,
            &self.weights.token_embd_norm,
            &self.tki,
            &self.backend,
            self.stream,
        )?;
        Ok(Some(tree))
    }

    /// Draft a stochastic speculative tree via native `FEAG3M01` for lossless hybrid Leviathan +
    /// residual tree verification (returns `Ok(None)` if not FEAG3).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_feag_tree_sampled(
        &self,
        slot: usize,
        anchor_tok: i32,
        apos: usize,
        max_tree_nodes: usize,
        branch_p2_thr: f32,
        samp: &SampCfg,
        rng: &mut Mt19937_64,
        matcher: Option<&Matcher>,
        ignore_eos: bool,
        eos_ids: &[i32],
    ) -> Result<Option<SampledDraftTree>> {
        let Some(Inkling2Drafter::Feag3(ref fe)) = self.dspark else {
            return Ok(None);
        };
        let fv = self
            .weights
            .fv51()
            .ok_or_else(|| invalid("FEAG3M01 drafter requires FV51MAC1 weights"))?;
        let batch = fe.draft_tree_sampled(
            slot,
            anchor_tok,
            apos,
            max_tree_nodes,
            branch_p2_thr,
            samp,
            rng,
            matcher,
            ignore_eos,
            eos_ids,
            fv,
            &self.weights.token_embd_norm,
            &self.tki,
            &self.backend,
            self.stream,
        )?;
        Ok(Some(batch))
    }

    /// Snapshot all 48 visits' ShortConv-4 histories of `slot` into host/device memory for exact
    /// speculative-verify rollback.
    pub fn snapshot_sconv(&self, slot: usize) -> Result<Vec<Vec<u8>>> {
        let sess = &self.sessions[slot];
        if !sess.allocated {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(sess.sc_k_hist.len() * 4);
        unsafe {
            hip_ok(hipStreamSynchronize(self.stream), "sync before sconv snap")?;
        }
        for b in sess
            .sc_k_hist
            .iter()
            .chain(sess.sc_v_hist.iter())
            .chain(sess.sc_attn_hist.iter())
            .chain(sess.sc_mlp_hist.iter())
        {
            let mut host = vec![0u8; b.bytes()];
            unsafe {
                hip_ok(
                    hipMemcpyAsync(
                        host.as_mut_ptr() as *mut c_void,
                        b.as_ptr(),
                        b.bytes(),
                        hipMemcpyDeviceToHost,
                        self.stream,
                    ),
                    "d2h sconv snap",
                )?;
            }
            out.push(host);
        }
        unsafe {
            hip_ok(hipStreamSynchronize(self.stream), "sync sconv snap")?;
        }
        Ok(out)
    }

    /// Restore a ShortConv-4 snapshot captured by [`Self::snapshot_sconv`] and rewind `n_seen` to
    /// `keep_len`.
    pub fn restore_sconv(&mut self, slot: usize, snap: &[Vec<u8>], keep_len: usize) -> Result<()> {
        let sess = &mut self.sessions[slot];
        sess.n_seen = keep_len;
        sess.seen_tokens.truncate(keep_len);
        if !sess.allocated || snap.is_empty() {
            return Ok(());
        }
        for (b, host) in sess
            .sc_k_hist
            .iter_mut()
            .chain(sess.sc_v_hist.iter_mut())
            .chain(sess.sc_attn_hist.iter_mut())
            .chain(sess.sc_mlp_hist.iter_mut())
            .zip(snap.iter())
        {
            unsafe {
                hip_ok(
                    hipMemcpyAsync(
                        b.as_mut_ptr(),
                        host.as_ptr() as *const c_void,
                        host.len(),
                        hipMemcpyHostToDevice,
                        self.stream,
                    ),
                    "h2d sconv restore",
                )?;
            }
        }
        unsafe {
            hip_ok(hipStreamSynchronize(self.stream), "sync sconv restore")?;
        }
        Ok(())
    }

    /// Multi-token speculative verify pass for ONE slot: runs `tokens` (`1..=MAX_BATCH_SLOTS`)
    /// causally in a single 48-visit pass and returns `[tokens.len()][vocab_unpadded]` logits.
    /// Callers snapshot ShortConv-4 before calling and call [`Self::commit_verify`] with the
    /// number of accepted tokens (1..=tokens.len()).
    pub fn verify_window(&mut self, slot: usize, tokens: &[i32]) -> Result<Vec<Vec<f32>>> {
        let m = tokens.len();
        if m == 0 || m > MAX_VERIFY_TOKENS {
            return Err(invalid(format!("verify_window invalid len {m}")));
        }
        let meta = self.weights.meta.clone();
        let pos0 = self.sessions[slot].n_seen;
        let end_pos = pos0 + m;
        let _ = self.ensure_slot_kv(slot, end_pos, pos0, &[])?;
        self.sessions[slot].last_used = Instant::now();

        let pos_host: Vec<i32> = (0..m).map(|i| (pos0 + i) as i32).collect();
        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    self.sc.tok_ids.as_mut_ptr(),
                    tokens.as_ptr() as *const c_void,
                    m * 4,
                    hipMemcpyHostToDevice,
                    self.stream,
                ),
                "h2d verify tok_ids",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.sc.pos_dev.as_mut_ptr(),
                    pos_host.as_ptr() as *const c_void,
                    m * 4,
                    hipMemcpyHostToDevice,
                    self.stream,
                ),
                "h2d verify pos_dev",
            )?;
        }
        let v_u = meta.vocab_unpadded;
        let v_p = meta.vocab_padded;
        let mut flat = vec![0.0f32; m * v_p];
        let spec_guard = self.can_speculate_guard();
        let max_attempts = if spec_guard { 4 } else { 1 };
        let mut done = false;
        for _attempt in 0..max_attempts {
            let use_guard = self.can_speculate_guard();
            if use_guard {
                if let Some(ref mut ec) = self.expert_cache {
                    ec.reset_guard_misses();
                }
                self.guard_active = true;
            }
            let step_res: Result<()> = (|| {
                if self.graphs_allowed() {
                    let key = (slot, m);
                    if let Some(&exec) = self.verify_graphs.get(&key) {
                        unsafe {
                            hip_ok(hipGraphLaunch(exec, self.stream), "hipGraphLaunch verify")?;
                        }
                    } else {
                        let mut graph: hipGraph_t = std::ptr::null_mut();
                        let mut exec: hipGraphExec_t = std::ptr::null_mut();
                        unsafe {
                            hip_ok(
                                hipStreamBeginCapture(
                                    self.stream,
                                    hipStreamCaptureMode::hipStreamCaptureModeThreadLocal,
                                ),
                                "hipStreamBeginCapture verify",
                            )?;
                        }
                        let mut no_cb: Option<&mut dyn FnMut(usize)> = None;
                        let cap_res = self.run_48_visits(
                            &[slot],
                            Some((slot, pos0)),
                            m,
                            true,
                            true,
                            false,
                            &[],
                            &mut no_cb,
                            None,
                        );
                        unsafe {
                            let end_rc = hipStreamEndCapture(self.stream, &mut graph);
                            if cap_res.is_err() || !end_rc.is_success() || graph.is_null() {
                                if !graph.is_null() {
                                    let _ = hipGraphDestroy(graph);
                                }
                                self.use_graphs = false;
                                self.run_48_visits(
                                    &[slot],
                                    Some((slot, pos0)),
                                    m,
                                    true,
                                    true,
                                    false,
                                    &[],
                                    &mut no_cb,
                                    None,
                                )?;
                            } else {
                                let inst_rc = hipGraphInstantiate(
                                    &mut exec,
                                    graph,
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    0,
                                );
                                let _ = hipGraphDestroy(graph);
                                if !inst_rc.is_success() || exec.is_null() {
                                    self.use_graphs = false;
                                    self.run_48_visits(
                                        &[slot],
                                        Some((slot, pos0)),
                                        m,
                                        true,
                                        true,
                                        false,
                                        &[],
                                        &mut no_cb,
                                        None,
                                    )?;
                                } else {
                                    self.verify_graphs.insert(key, exec);
                                    hip_ok(
                                        hipGraphLaunch(exec, self.stream),
                                        "hipGraphLaunch verify (first)",
                                    )?;
                                }
                            }
                        }
                    }
                } else {
                    let mut no_cb: Option<&mut dyn FnMut(usize)> = None;
                    self.run_48_visits(
                        &[slot],
                        Some((slot, pos0)),
                        m,
                        true,
                        true,
                        false,
                        &[],
                        &mut no_cb,
                        None,
                    )?;
                }
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            flat.as_mut_ptr() as *mut c_void,
                            self.sc.logits.as_ptr(),
                            m * v_p * 4,
                            hipMemcpyDeviceToHost,
                            self.stream,
                        ),
                        "d2h verify logits",
                    )?;
                    hip_ok(hipStreamSynchronize(self.stream), "sync verify logits")?;
                }
                Ok(())
            })();
            self.guard_active = false;
            step_res?;
            if use_guard {
                let misses = self
                    .expert_cache
                    .as_mut()
                    .map(talus_mem::SparseVmmExpertCache::take_guard_misses)
                    .unwrap_or_default();
                if !misses.is_empty() {
                    if let (Some(ref mut ec), Some(ref mut es)) =
                        (&mut self.expert_cache, &mut self.expert_source)
                    {
                        ec.fault_guard_misses(&misses, es).map_err(invalid)?;
                    }
                    continue;
                }
            }
            done = true;
            break;
        }
        if !done {
            let mut no_cb: Option<&mut dyn FnMut(usize)> = None;
            self.run_48_visits(
                &[slot],
                Some((slot, pos0)),
                m,
                true,
                true,
                false,
                &[],
                &mut no_cb,
                None,
            )?;
            unsafe {
                hip_ok(
                    hipMemcpyAsync(
                        flat.as_mut_ptr() as *mut c_void,
                        self.sc.logits.as_ptr(),
                        m * v_p * 4,
                        hipMemcpyDeviceToHost,
                        self.stream,
                    ),
                    "d2h verify logits",
                )?;
                hip_ok(hipStreamSynchronize(self.stream), "sync verify logits")?;
            }
        }

        self.sessions[slot].n_seen = end_pos;
        self.sessions[slot].seen_tokens.extend_from_slice(tokens);
        Ok((0..m)
            .map(|i| flat[i * v_p..i * v_p + v_u].to_vec())
            .collect())
    }

    /// Tree-masked speculative verification for ONE slot (`1 <= tree.len() <= 16`): runs all tree
    /// nodes in ONE 48-visit pass (HIP-graph capturable per `(slot, T)` across arbitrary `pos0`
    /// and arbitrary tree topologies!) and returns `[tree.len()][vocab_unpadded]` logits.
    ///
    /// Leaves `sessions[slot].n_seen` and ShortConv-4 histories untouched until [`Self::commit_tree`].
    pub fn verify_tree(&mut self, slot: usize, tree: &SpecTree) -> Result<Vec<Vec<f32>>> {
        let m = tree.len();
        if m == 0 || m > 16 {
            return Err(invalid(format!("verify_tree invalid len {m}")));
        }
        let meta = self.weights.meta.clone();
        let pos0 = self.sessions[slot].n_seen;
        let end_pos = pos0 + m;
        let _ = self.ensure_slot_kv(slot, end_pos, pos0, &[])?;
        self.sessions[slot].last_used = Instant::now();

        let mut pos_host = Vec::with_capacity(m);
        let mut kv_slot_host = Vec::with_capacity(m);
        let mut lags_host = vec![0i32; m * 3];
        for t in 0..m {
            pos_host.push((pos0 + tree.depth[t] as usize) as i32);
            kv_slot_host.push((pos0 + t) as i32);
            let p1 = tree.parent[t];
            let p2 = if p1 >= 0 {
                tree.parent[p1 as usize]
            } else {
                -2
            };
            let p3 = if p2 >= 0 {
                tree.parent[p2 as usize]
            } else if p1 >= 0 {
                -2
            } else {
                -3
            };
            lags_host[t * 3] = if p3 >= 0 {
                p3
            } else if p2 >= 0 {
                -1
            } else if p1 >= 0 {
                -2
            } else {
                -3
            };
            lags_host[t * 3 + 1] = if p2 >= 0 {
                p2
            } else if p1 >= 0 {
                -1
            } else {
                -2
            };
            lags_host[t * 3 + 2] = if p1 >= 0 { p1 } else { -1 };
        }
        let pos0_i32 = pos0 as i32;

        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    self.sc.tok_ids.as_mut_ptr(),
                    tree.tokens.as_ptr() as *const c_void,
                    m * 4,
                    hipMemcpyHostToDevice,
                    self.stream,
                ),
                "h2d verify_tree tok_ids",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.sc.pos_dev.as_mut_ptr(),
                    pos_host.as_ptr() as *const c_void,
                    m * 4,
                    hipMemcpyHostToDevice,
                    self.stream,
                ),
                "h2d verify_tree pos_dev",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.sc.tree_kv_slot_dev.as_mut_ptr(),
                    kv_slot_host.as_ptr() as *const c_void,
                    m * 4,
                    hipMemcpyHostToDevice,
                    self.stream,
                ),
                "h2d verify_tree kv_slot",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.sc.tree_kv_pos0_dev.as_mut_ptr(),
                    &pos0_i32 as *const i32 as *const c_void,
                    4,
                    hipMemcpyHostToDevice,
                    self.stream,
                ),
                "h2d verify_tree kv_pos0",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.sc.tree_lags_dev.as_mut_ptr(),
                    lags_host.as_ptr() as *const c_void,
                    m * 3 * 4,
                    hipMemcpyHostToDevice,
                    self.stream,
                ),
                "h2d verify_tree lags",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.sc.tree_anc_mask_dev.as_mut_ptr(),
                    tree.mask.as_ptr() as *const c_void,
                    m * 4,
                    hipMemcpyHostToDevice,
                    self.stream,
                ),
                "h2d verify_tree anc_mask",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.sc.tree_depth_dev.as_mut_ptr(),
                    tree.depth.as_ptr() as *const c_void,
                    m * 4,
                    hipMemcpyHostToDevice,
                    self.stream,
                ),
                "h2d verify_tree depth",
            )?;
        }

        let v_u = meta.vocab_unpadded;
        let v_p = meta.vocab_padded;
        let mut flat = vec![0.0f32; m * v_p];
        let spec_guard = self.can_speculate_guard();
        let max_attempts = if spec_guard { 4 } else { 1 };
        let mut done = false;
        for _attempt in 0..max_attempts {
            let use_guard = self.can_speculate_guard();
            if use_guard {
                if let Some(ref mut ec) = self.expert_cache {
                    ec.reset_guard_misses();
                }
                self.guard_active = true;
            }
            let step_res: Result<()> = (|| {
                if self.graphs_allowed() {
                    let key = (slot, m);
                    if let Some(&exec) = self.verify_tree_graphs.get(&key) {
                        unsafe {
                            hip_ok(
                                hipGraphLaunch(exec, self.stream),
                                "hipGraphLaunch verify_tree",
                            )?;
                        }
                    } else {
                        let mut graph: hipGraph_t = std::ptr::null_mut();
                        let mut exec: hipGraphExec_t = std::ptr::null_mut();
                        unsafe {
                            hip_ok(
                                hipStreamBeginCapture(
                                    self.stream,
                                    hipStreamCaptureMode::hipStreamCaptureModeThreadLocal,
                                ),
                                "hipStreamBeginCapture verify_tree",
                            )?;
                        }
                        let mut no_cb: Option<&mut dyn FnMut(usize)> = None;
                        let cap_res = self.run_48_visits(
                            &[slot],
                            Some((slot, pos0)),
                            m,
                            true,
                            true,
                            true,
                            &[],
                            &mut no_cb,
                            None,
                        );
                        unsafe {
                            let end_rc = hipStreamEndCapture(self.stream, &mut graph);
                            if cap_res.is_err() || !end_rc.is_success() || graph.is_null() {
                                if !graph.is_null() {
                                    let _ = hipGraphDestroy(graph);
                                }
                                self.use_graphs = false;
                                self.run_48_visits(
                                    &[slot],
                                    Some((slot, pos0)),
                                    m,
                                    true,
                                    true,
                                    true,
                                    &[],
                                    &mut no_cb,
                                    None,
                                )?;
                            } else {
                                let inst_rc = hipGraphInstantiate(
                                    &mut exec,
                                    graph,
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    0,
                                );
                                let _ = hipGraphDestroy(graph);
                                if !inst_rc.is_success() || exec.is_null() {
                                    self.use_graphs = false;
                                    self.run_48_visits(
                                        &[slot],
                                        Some((slot, pos0)),
                                        m,
                                        true,
                                        true,
                                        true,
                                        &[],
                                        &mut no_cb,
                                        None,
                                    )?;
                                } else {
                                    self.verify_tree_graphs.insert(key, exec);
                                    hip_ok(
                                        hipGraphLaunch(exec, self.stream),
                                        "hipGraphLaunch verify_tree (first)",
                                    )?;
                                }
                            }
                        }
                    }
                } else {
                    let mut no_cb: Option<&mut dyn FnMut(usize)> = None;
                    self.run_48_visits(
                        &[slot],
                        Some((slot, pos0)),
                        m,
                        true,
                        true,
                        true,
                        &[],
                        &mut no_cb,
                        None,
                    )?;
                }
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            flat.as_mut_ptr() as *mut c_void,
                            self.sc.logits.as_ptr(),
                            m * v_p * 4,
                            hipMemcpyDeviceToHost,
                            self.stream,
                        ),
                        "d2h verify_tree logits",
                    )?;
                    hip_ok(hipStreamSynchronize(self.stream), "sync verify_tree logits")?;
                }
                Ok(())
            })();
            self.guard_active = false;
            step_res?;
            if use_guard {
                let misses = self
                    .expert_cache
                    .as_mut()
                    .map(talus_mem::SparseVmmExpertCache::take_guard_misses)
                    .unwrap_or_default();
                if !misses.is_empty() {
                    if let (Some(ref mut ec), Some(ref mut es)) =
                        (&mut self.expert_cache, &mut self.expert_source)
                    {
                        ec.fault_guard_misses(&misses, es).map_err(invalid)?;
                    }
                    continue;
                }
            }
            done = true;
            break;
        }
        if !done {
            let mut no_cb: Option<&mut dyn FnMut(usize)> = None;
            self.run_48_visits(
                &[slot],
                Some((slot, pos0)),
                m,
                true,
                true,
                true,
                &[],
                &mut no_cb,
                None,
            )?;
            unsafe {
                hip_ok(
                    hipMemcpyAsync(
                        flat.as_mut_ptr() as *mut c_void,
                        self.sc.logits.as_ptr(),
                        m * v_p * 4,
                        hipMemcpyDeviceToHost,
                        self.stream,
                    ),
                    "d2h verify_tree logits",
                )?;
                hip_ok(hipStreamSynchronize(self.stream), "sync verify_tree logits")?;
            }
        }
        Ok((0..m)
            .map(|i| flat[i * v_p..i * v_p + v_u].to_vec())
            .collect())
    }

    /// Core 48-visit looped forward pass shared by chunked prefill (`prefill_seq = Some((slot, pos0))`),
    /// speculative verification (`all_logits = true`, optional `tree_mode`), and multi-slot decode (`prefill_seq = None`).
    #[allow(clippy::too_many_arguments)]
    fn run_48_visits(
        &mut self,
        _slot_ids: &[usize],
        prefill_seq: Option<(usize, usize)>,
        n_tok: usize,
        want_logits: bool,
        all_logits: bool,
        tree_mode: bool,
        embed_overrides: &[(usize, &[f32])],
        on_visit: &mut Option<&mut dyn FnMut(usize)>,
        mut yield_ctx: Option<&mut VisitYieldCtx<'_>>,
    ) -> Result<()> {
        let meta = self.weights.meta.clone();
        let meta = &meta;
        let d = meta.hidden;
        let kv_dim = meta.kv_dim();
        let tk = self.backend.lib();
        let ctx = self.backend.raw_ctx();
        let s = self.stream;

        // 1. Token embedding + embed_norm
        unsafe {
            match &self.weights.vocab {
                Inkling2VocabWeights::Gguf { token_embd, .. } => {
                    let rc = (tk.tk_embed_q8_0)(
                        ctx,
                        token_embd.buf.as_ptr(),
                        self.sc.tok_ids.as_ptr() as *const i32,
                        self.sc.cur.as_mut_ptr() as *mut f32,
                        d as i32,
                        n_tok as i32,
                        s as tk_stream,
                    );
                    if rc != TK_OK {
                        return Err(invalid(format!("tk_embed_q8_0 failed: {rc}")));
                    }
                }
                Inkling2VocabWeights::Fv51(fv) => {
                    check_tki(
                        (self.tki.tki_fv51_embed)(
                            fv.ptr(fv.embed_tier_of_tok) as *const u8,
                            fv.ptr(fv.embed_row_of_tok) as *const u32,
                            fv.ptr(fv.embed_q4_q) as *const u8,
                            fv.ptr(fv.embed_q4_sc),
                            fv.ptr(fv.embed_q3_q) as *const u8,
                            fv.ptr(fv.embed_q3_sc),
                            fv.ptr(fv.embed_tail_p) as *const u8,
                            fv.ptr(fv.embed_tail_al),
                            fv.ptr(fv.embed_t0_w) as *const f32,
                            fv.ptr(fv.embed_sg) as *const f32,
                            fv.ptr(fv.embed_q9) as *const f32,
                            fv.vocab_lut_i8.as_ptr() as *const i8,
                            self.sc.tok_ids.as_ptr() as *const i32,
                            self.sc.cur.as_mut_ptr() as *mut f32,
                            n_tok as i32,
                            meta.vocab_unpadded as i32,
                            fv.embed_tail_r as i32,
                            s as *mut c_void,
                        ),
                        "fv51_embed",
                    )?;
                }
            }
        }
        unsafe {
            let rc = (tk.tk_rms_norm)(
                ctx,
                self.sc.cur.as_mut_ptr() as *mut f32,
                self.weights.token_embd_norm.as_ptr() as *const f32,
                n_tok as i64,
                d as i64,
                meta.rms_eps,
                s as tk_stream,
            );
            if rc != TK_OK {
                return Err(invalid(format!("tk_rms_norm embed failed: {rc}")));
            }
            // Overwrite `<|content_image|>` rows with GPU ViT soft-token embeddings when present.
            for &(local_idx, row) in embed_overrides {
                if local_idx < n_tok && row.len() >= d {
                    hip_ok(
                        hipMemcpyAsync(
                            (self.sc.cur.as_mut_ptr() as *mut f32).add(local_idx * d)
                                as *mut c_void,
                            row.as_ptr() as *const c_void,
                            d * 4,
                            hipMemcpyHostToDevice,
                            s,
                        ),
                        "h2d vision embed override",
                    )?;
                }
            }
        }

        // Depth block tracking (indices into self.sc.blocks)
        let mut active_blocks: Vec<usize> = Vec::with_capacity(6);
        let mut prelude_blocks: Vec<usize> = Vec::new();
        let mut visit = 0usize;

        let make_bp = |blocks: &[usize], sc: &Inkling2Scratch| -> TkiBlockPtrs12 {
            let mut bp = TkiBlockPtrs12::default();
            for (k, &bi) in blocks.iter().enumerate() {
                bp.p[k] = sc.blocks[bi].as_ptr() as *const f32;
            }
            bp
        };

        let prof = !self.use_graphs && std::env::var_os("TALUS_INKLING2_PROF").is_some();
        let mut t_attn_res = 0.0f64;
        let mut t_qkv = 0.0f64;
        let mut t_sconv_qkvr = 0.0f64;
        let mut t_attn = 0.0f64;
        let mut t_wo = 0.0f64;
        let mut t_mlp_prep = 0.0f64;
        let mut t_moe_nvfp4 = 0.0f64;
        let mut t_moe_q8 = 0.0f64;
        let mut t_mlp_sconv = 0.0f64;
        let mut t_lmhead = 0.0f64;
        let sync_ms = |stream: hipStream_t, t0: Instant| -> f64 {
            unsafe {
                let _ = hipStreamSynchronize(stream);
            }
            t0.elapsed().as_secs_f64() * 1000.0
        };

        // Helper closure-style macro for running one virtual visit
        let mut run_one_visit = |eng: &mut Inkling2Engine,
                                 ip: usize,
                                 v_idx: usize,
                                 has_msgs: bool,
                                 active_blocks: &mut Vec<usize>|
         -> Result<()> {
            let meta = &eng.weights.meta;
            let layer = &eng.weights.layers[ip];
            let is_swa = layer.is_swa;
            let kv_slot = meta.visit_kv_slot[v_idx];
            let tk = eng.backend.lib();
            let ctx = eng.backend.raw_ctx();
            let s = eng.stream;
            let bytes_td = n_tok * d * 4;

            // Capture DSpark target taps [5, 23, 41] before visit 5, 23, 41 (HIP-graph safe).
            if eng.dspark.as_ref().is_some_and(|dr| !dr.is_feag3()) {
                let tap_idx = match v_idx {
                    5 => Some(0usize),
                    23 => Some(1usize),
                    41 => Some(2usize),
                    _ => None,
                };
                if let Some(ti) = tap_idx {
                    unsafe {
                        hip_ok(
                            hipMemcpyAsync(
                                eng.sc.taps[ti].as_mut_ptr(),
                                eng.sc.cur.as_ptr(),
                                bytes_td,
                                hipMemcpyDeviceToDevice,
                                s,
                            ),
                            "capture dspark tap",
                        )?;
                    }
                }
            }

            let tp0 = if prof {
                unsafe {
                    let _ = hipStreamSynchronize(s);
                }
                Instant::now()
            } else {
                Instant::now()
            };
            // k1: AttnRes depth mix -> in0, in1, in2 (fused with RMSNorm on non-msg visits;
            //     zero D2D memcpys on SWA has_msgs by staging into in_tmp -> loop_ctrl_step3!)
            let swa_fused_norm = is_swa && !has_msgs && ip > 0;
            let glob_fused_norm = !is_swa && !has_msgs && ip > 0;
            let swa_msg_in_tmp = is_swa && has_msgs && ip > 0;
            if ip > 0 {
                let bp = make_bp(active_blocks, &eng.sc);
                let q_res = layer.attn_res_query.as_ref().unwrap().as_ptr() as *const f32;
                if is_swa {
                    unsafe {
                        if swa_fused_norm {
                            let an = layer.attn_norm.as_ref().unwrap().as_ptr() as *const f32;
                            check_tki(
                                (eng.tki.tki_attn_res_mix_norm)(
                                    bp,
                                    active_blocks.len() as i32,
                                    eng.sc.cur.as_ptr() as *const f32,
                                    q_res,
                                    an,
                                    eng.sc.in0.as_mut_ptr() as *mut f32,
                                    n_tok as i32,
                                    d as i32,
                                    meta.rms_eps,
                                    s as *mut c_void,
                                ),
                                "attn_res_mix_norm swa",
                            )?;
                        } else {
                            // Write single SWA AttnRes output into in_tmp; loop_ctrl_step3 reads
                            // [in_tmp, in_tmp, in_tmp] and writes [in0, in1, in2] with zero D2D copies!
                            check_tki(
                                (eng.tki.tki_attn_res_mix)(
                                    bp,
                                    active_blocks.len() as i32,
                                    eng.sc.cur.as_ptr() as *const f32,
                                    q_res,
                                    eng.sc.in_tmp.as_mut_ptr() as *mut f32,
                                    n_tok as i32,
                                    1,
                                    d as i32,
                                    meta.rms_eps,
                                    s as *mut c_void,
                                ),
                                "attn_res_mix(1) swa_msg",
                            )?;
                        }
                    }
                } else {
                    unsafe {
                        let out3 = TkiMutFPtr3 {
                            p: [
                                eng.sc.in0.as_mut_ptr() as *mut f32,
                                eng.sc.in1.as_mut_ptr() as *mut f32,
                                eng.sc.in2.as_mut_ptr() as *mut f32,
                            ],
                        };
                        let nw3 = if glob_fused_norm {
                            TkiFPtr3 {
                                p: [
                                    layer.q_inp_norm.as_ref().unwrap().as_ptr() as *const f32,
                                    layer.k_inp_norm.as_ref().unwrap().as_ptr() as *const f32,
                                    layer.v_inp_norm.as_ref().unwrap().as_ptr() as *const f32,
                                ],
                            }
                        } else {
                            TkiFPtr3 {
                                p: [std::ptr::null(); 3],
                            }
                        };
                        check_tki(
                            (eng.tki.tki_attn_res_mix3)(
                                bp,
                                active_blocks.len() as i32,
                                eng.sc.cur.as_ptr() as *const f32,
                                q_res,
                                out3,
                                nw3,
                                n_tok as i32,
                                d as i32,
                                meta.rms_eps,
                                s as *mut c_void,
                            ),
                            "attn_res_mix3",
                        )?;
                    }
                }
            } else {
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            eng.sc.in0.as_mut_ptr(),
                            eng.sc.cur.as_ptr(),
                            bytes_td,
                            hipMemcpyDeviceToDevice,
                            s,
                        ),
                        "l0 in0",
                    )?;
                    if !is_swa || has_msgs {
                        hip_ok(
                            hipMemcpyAsync(
                                eng.sc.in1.as_mut_ptr(),
                                eng.sc.cur.as_ptr(),
                                bytes_td,
                                hipMemcpyDeviceToDevice,
                                s,
                            ),
                            "l0 in1",
                        )?;
                        hip_ok(
                            hipMemcpyAsync(
                                eng.sc.in2.as_mut_ptr(),
                                eng.sc.cur.as_ptr(),
                                bytes_td,
                                hipMemcpyDeviceToDevice,
                                s,
                            ),
                            "l0 in2",
                        )?;
                    }
                }
            }

            // Optional Rank-64 Loop Message Controller (pass > 0 on core layers)
            if has_msgs {
                let ctrls = layer.controllers.as_ref().unwrap();
                let bf16 = i32::from(ctrls[0].bf16);
                let cur_in = if swa_msg_in_tmp {
                    let p = eng.sc.in_tmp.as_ptr() as *const f32;
                    TkiFPtr3 { p: [p, p, p] }
                } else {
                    TkiFPtr3 {
                        p: [
                            eng.sc.in0.as_ptr() as *const f32,
                            eng.sc.in1.as_ptr() as *const f32,
                            eng.sc.in2.as_ptr() as *const f32,
                        ],
                    }
                };
                let wd = TkiPtr3 {
                    p: [
                        ctrls[0].down.as_ptr(),
                        ctrls[1].down.as_ptr(),
                        ctrls[2].down.as_ptr(),
                    ],
                };
                let wg = TkiPtr3 {
                    p: [
                        ctrls[0].gain.as_ptr(),
                        ctrls[1].gain.as_ptr(),
                        ctrls[2].gain.as_ptr(),
                    ],
                };
                let wf = TkiPtr3 {
                    p: [
                        ctrls[0].forget.as_ptr(),
                        ctrls[1].forget.as_ptr(),
                        ctrls[2].forget.as_ptr(),
                    ],
                };
                let out_p = TkiMutFPtr3 {
                    p: [
                        eng.sc.in0.as_mut_ptr() as *mut f32,
                        eng.sc.in1.as_mut_ptr() as *mut f32,
                        eng.sc.in2.as_mut_ptr() as *mut f32,
                    ],
                };
                unsafe {
                    check_tki(
                        (eng.tki.tki_loop_ctrl_step3)(
                            cur_in,
                            eng.sc.msgs.as_ptr() as *const f32,
                            wd,
                            wg,
                            wf,
                            bf16,
                            eng.sc.lc_inv.as_mut_ptr() as *mut f32,
                            eng.sc.lc_gate.as_mut_ptr() as *mut f32,
                            out_p,
                            n_tok as i32,
                            d as i32,
                            meta.gate_rank as i32,
                            meta.rms_eps,
                            s as *mut c_void,
                        ),
                        "loop_ctrl_step3",
                    )?;
                }
            }

            // Input RMSNorm(s) — batched into ONE tki_rmsnorm3 when all 3 branches are live!
            unsafe {
                if is_swa {
                    if !swa_fused_norm {
                        let an = layer.attn_norm.as_ref().unwrap().as_ptr() as *const f32;
                        if has_msgs {
                            check_tki(
                                (eng.tki.tki_rmsnorm3)(
                                    TkiMutFPtr3 {
                                        p: [
                                            eng.sc.in0.as_mut_ptr() as *mut f32,
                                            eng.sc.in1.as_mut_ptr() as *mut f32,
                                            eng.sc.in2.as_mut_ptr() as *mut f32,
                                        ],
                                    },
                                    TkiFPtr3 { p: [an, an, an] },
                                    n_tok as i32,
                                    d as i32,
                                    meta.rms_eps,
                                    s as *mut c_void,
                                ),
                                "rmsnorm3 swa",
                            )?;
                        } else {
                            let rc = (tk.tk_rms_norm)(
                                ctx,
                                eng.sc.in0.as_mut_ptr() as *mut f32,
                                an,
                                n_tok as i64,
                                d as i64,
                                meta.rms_eps,
                                s as tk_stream,
                            );
                            if rc != TK_OK {
                                return Err(invalid(format!("tk_rms_norm in0 failed: {rc}")));
                            }
                        }
                    }
                } else if !glob_fused_norm {
                    check_tki(
                        (eng.tki.tki_rmsnorm3)(
                            TkiMutFPtr3 {
                                p: [
                                    eng.sc.in0.as_mut_ptr() as *mut f32,
                                    eng.sc.in1.as_mut_ptr() as *mut f32,
                                    eng.sc.in2.as_mut_ptr() as *mut f32,
                                ],
                            },
                            TkiFPtr3 {
                                p: [
                                    layer.q_inp_norm.as_ref().unwrap().as_ptr() as *const f32,
                                    layer.k_inp_norm.as_ref().unwrap().as_ptr() as *const f32,
                                    layer.v_inp_norm.as_ref().unwrap().as_ptr() as *const f32,
                                ],
                            },
                            n_tok as i32,
                            d as i32,
                            meta.rms_eps,
                            s as *mut c_void,
                        ),
                        "rmsnorm3 global",
                    )?;
                }
            }

            if prof {
                t_attn_res += sync_ms(s, tp0);
            }
            let tp_qkv = Instant::now();
            let mut fv51_og_npu_pad_m: Option<i32> = None;
            // Q, K, V, R, Sink, Gate projections
            match &layer.proj {
                Inkling2LayerProj::Gguf(gp) => {
                    if is_swa && !has_msgs {
                        eng.project_q_shared_x(
                            eng.sc.in0.as_ptr() as *const f32,
                            d,
                            &[
                                (&gp.wq, eng.sc.q.as_mut_ptr() as *mut f32),
                                (&gp.wk, eng.sc.k_raw.as_mut_ptr() as *mut f32),
                                (&gp.wv, eng.sc.v_raw.as_mut_ptr() as *mut f32),
                                (&gp.wr, eng.sc.r_raw.as_mut_ptr() as *mut f32),
                                (&gp.wgate, eng.sc.gate_a.as_mut_ptr() as *mut f32),
                            ],
                            n_tok,
                        )?;
                    } else {
                        eng.project_q_shared_x(
                            eng.sc.in0.as_ptr() as *const f32,
                            d,
                            &[
                                (&gp.wq, eng.sc.q.as_mut_ptr() as *mut f32),
                                (&gp.wr, eng.sc.r_raw.as_mut_ptr() as *mut f32),
                                (&gp.wgate, eng.sc.gate_a.as_mut_ptr() as *mut f32),
                            ],
                            n_tok,
                        )?;
                        eng.project_q(
                            &gp.wk,
                            eng.sc.in1.as_ptr() as *const f32,
                            eng.sc.k_raw.as_mut_ptr() as *mut f32,
                            n_tok,
                        )?;
                        eng.project_q(
                            &gp.wv,
                            eng.sc.in2.as_ptr() as *const f32,
                            eng.sc.v_raw.as_mut_ptr() as *mut f32,
                            n_tok,
                        )?;
                    }
                }
                Inkling2LayerProj::Fv51(fl) => {
                    let fv = eng.weights.fv51().unwrap();
                    let x_rot0 = eng.sc.fv51_x_rot.as_ref().unwrap().as_ptr() as *mut c_void;
                    let eora_t = eng.sc.fv51_eora_t.as_ref().unwrap().as_ptr() as *mut f32;
                    let q_eb = fl.q_eora_b.map_or(std::ptr::null(), |o| fv.ptr(o));
                    let q_ea = fl.q_eora_a.map_or(std::ptr::null(), |o| fv.ptr(o));
                    let same_inputs = is_swa && !has_msgs;
                    let rot_mask = if same_inputs { 0 } else { 3 };
                    let k_slot = if same_inputs { 0 } else { 1 };
                    let v_slot = if same_inputs { 0 } else { 2 };
                    let k_nf4 = fl.k_bits == 4;
                    let v_nf4 = fl.v_bits == 4;
                    let include_kv = i32::from(k_nf4) | (i32::from(v_nf4) << 1);
                    unsafe {
                        // 1. Fused R51-2304 (1 or 3 inputs) + optional Q EoRA-B + 24-row BF16 sink_proj!
                        check_tki(
                            (eng.tki.tki_fv51_r51_qkv_2304)(
                                eng.sc.in0.as_ptr() as *const f32,
                                eng.sc.in1.as_ptr() as *const f32,
                                eng.sc.in2.as_ptr() as *const f32,
                                fv.ptr(fl.sg_attn_in) as *const f32,
                                fv.ptr(fl.q_attn_in) as *const f32,
                                x_rot0,
                                q_eb,
                                eora_t,
                                layer.sink_proj.as_ptr() as *const u16,
                                eng.sc.sinks.as_mut_ptr() as *mut f32,
                                n_tok as i32,
                                rot_mask,
                                s as *mut c_void,
                            ),
                            "fv51_r51_qkv_2304",
                        )?;
                        // 2. Attention projections: direct RDNA 3.5 FP16 WMMA for prefill (n_tok > 32),
                        //    or fused NF4/NF5 (register 1r/4r/8r + BM=16/32 WMMA) for decode & verify!
                        if n_tok > 32 {
                            // Try async XDNA2 NPU offload for og_proj (3x1024 = 3072 cols) FIRST so it
                            // overlaps 100% with GPU q/rel/k/v + sconv4 + qkvr + kv_store!
                            if prefill_seq.is_some() && !all_logits {
                                if let Some(ref npu) = eng.fv51_npu {
                                    if npu.attn_og_on
                                        && n_tok >= npu.attn_min_t
                                        && npu.ready(&eng.tki)
                                    {
                                        if let Some(pad_m) =
                                            npu.pick_pad_m(&eng.tki, n_tok, d as i32)
                                        {
                                            let b_ids_opt = if let Ok(mut st) = npu.inner.lock() {
                                                if st.og_b_ids[ip].is_none() {
                                                    let mut ids = [0i32; 3];
                                                    let rc =
                                                        (eng.tki.tki_fv51_npu_encode_nf4_slices)(
                                                            npu.ctx,
                                                            fv.ptr(fl.og_pay),
                                                            fv.ptr(fl.og_sc),
                                                            d as i32,
                                                            meta.q_dim() as i32,
                                                            0,
                                                            3,
                                                            ids.as_mut_ptr(),
                                                            s as *mut c_void,
                                                        );
                                                    if rc == 0 {
                                                        st.og_b_ids[ip] = Some(ids);
                                                    }
                                                }
                                                st.og_b_ids[ip]
                                            } else {
                                                None
                                            };
                                            if let Some(b_ids) = b_ids_opt {
                                                if (eng.tki.tki_fv51_npu_submit_f16)(
                                                    npu.ctx,
                                                    0,
                                                    x_rot0 as *const c_void,
                                                    n_tok as i32,
                                                    pad_m,
                                                    d as i32,
                                                    b_ids.as_ptr(),
                                                    3,
                                                    s as *mut c_void,
                                                ) == 0
                                                {
                                                    fv51_og_npu_pad_m = Some(pad_m);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            let xr_k = (x_rot0 as *const u8).add(k_slot as usize * n_tok * d * 2)
                                as *const c_void;
                            let xr_v = (x_rot0 as *const u8).add(v_slot as usize * n_tok * d * 2)
                                as *const c_void;
                            let sw = eng.sc.pf_w_f16.as_ptr() as *mut c_void;
                            check_tki(
                                (eng.tki.tki_fv51_nf4_gemm_f16)(
                                    eng.blas_handle,
                                    fv.ptr(fl.q_pay),
                                    fv.ptr(fl.q_sc),
                                    x_rot0 as *const c_void,
                                    eng.sc.q.as_mut_ptr() as *mut f32,
                                    q_ea,
                                    eora_t as *const f32,
                                    sw,
                                    n_tok as i32,
                                    d as i32,
                                    meta.q_dim() as i32,
                                    s as *mut c_void,
                                ),
                                "fv51 q wmma",
                            )?;
                            if fv51_og_npu_pad_m.is_none() {
                                check_tki(
                                    (eng.tki.tki_fv51_nf4_gemm_f16)(
                                        eng.blas_handle,
                                        fv.ptr(fl.og_pay),
                                        fv.ptr(fl.og_sc),
                                        x_rot0 as *const c_void,
                                        eng.sc.gate_a.as_mut_ptr() as *mut f32,
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        sw,
                                        n_tok as i32,
                                        d as i32,
                                        meta.q_dim() as i32,
                                        s as *mut c_void,
                                    ),
                                    "fv51 og wmma",
                                )?;
                            }
                            check_tki(
                                (eng.tki.tki_fv51_nf4_gemm_f16)(
                                    eng.blas_handle,
                                    fv.ptr(fl.rel_pay),
                                    fv.ptr(fl.rel_sc),
                                    x_rot0 as *const c_void,
                                    eng.sc.r_raw.as_mut_ptr() as *mut f32,
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    sw,
                                    n_tok as i32,
                                    d as i32,
                                    (meta.n_head * meta.d_rel) as i32,
                                    s as *mut c_void,
                                ),
                                "fv51 rel wmma",
                            )?;
                            if k_nf4 {
                                check_tki(
                                    (eng.tki.tki_fv51_nf4_gemm_f16)(
                                        eng.blas_handle,
                                        fv.ptr(fl.k_pay),
                                        fv.ptr(fl.k_sc),
                                        xr_k,
                                        eng.sc.k_raw.as_mut_ptr() as *mut f32,
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        sw,
                                        n_tok as i32,
                                        d as i32,
                                        kv_dim as i32,
                                        s as *mut c_void,
                                    ),
                                    "fv51 k nf4 wmma",
                                )?;
                            } else {
                                check_tki(
                                    (eng.tki.tki_fv51_nf5_gemm_f16)(
                                        eng.blas_handle,
                                        fv.ptr(fl.k_pay),
                                        fv.ptr(fl.k_sc),
                                        xr_k,
                                        eng.sc.k_raw.as_mut_ptr() as *mut f32,
                                        sw,
                                        n_tok as i32,
                                        d as i32,
                                        kv_dim as i32,
                                        s as *mut c_void,
                                    ),
                                    "fv51 k nf5 wmma",
                                )?;
                            }
                            if v_nf4 {
                                check_tki(
                                    (eng.tki.tki_fv51_nf4_gemm_f16)(
                                        eng.blas_handle,
                                        fv.ptr(fl.v_pay),
                                        fv.ptr(fl.v_sc),
                                        xr_v,
                                        eng.sc.v_raw.as_mut_ptr() as *mut f32,
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        sw,
                                        n_tok as i32,
                                        d as i32,
                                        kv_dim as i32,
                                        s as *mut c_void,
                                    ),
                                    "fv51 v nf4 wmma",
                                )?;
                            } else {
                                check_tki(
                                    (eng.tki.tki_fv51_nf5_gemm_f16)(
                                        eng.blas_handle,
                                        fv.ptr(fl.v_pay),
                                        fv.ptr(fl.v_sc),
                                        xr_v,
                                        eng.sc.v_raw.as_mut_ptr() as *mut f32,
                                        sw,
                                        n_tok as i32,
                                        d as i32,
                                        kv_dim as i32,
                                        s as *mut c_void,
                                    ),
                                    "fv51 v nf5 wmma",
                                )?;
                            }
                        } else {
                            check_tki(
                                (eng.tki.tki_fv51_attn_qkv_nf4)(
                                    fv.ptr(fl.q_pay),
                                    fv.ptr(fl.q_sc),
                                    fv.ptr(fl.og_pay),
                                    fv.ptr(fl.og_sc),
                                    fv.ptr(fl.rel_pay),
                                    fv.ptr(fl.rel_sc),
                                    fv.ptr(fl.k_pay),
                                    fv.ptr(fl.k_sc),
                                    fv.ptr(fl.v_pay),
                                    fv.ptr(fl.v_sc),
                                    q_ea,
                                    eora_t as *const f32,
                                    x_rot0 as *const c_void,
                                    eng.sc.q.as_mut_ptr() as *mut f32,
                                    eng.sc.gate_a.as_mut_ptr() as *mut f32,
                                    eng.sc.r_raw.as_mut_ptr() as *mut f32,
                                    eng.sc.k_raw.as_mut_ptr() as *mut f32,
                                    eng.sc.v_raw.as_mut_ptr() as *mut f32,
                                    n_tok as i32,
                                    include_kv,
                                    k_slot,
                                    v_slot,
                                    s as *mut c_void,
                                ),
                                "fv51_attn_qkv_nf4",
                            )?;
                            if !k_nf4 || !v_nf4 {
                                check_tki(
                                    (eng.tki.tki_fv51_attn_kv_nf5)(
                                        fv.ptr(fl.k_pay),
                                        fv.ptr(fl.k_sc),
                                        fv.ptr(fl.v_pay),
                                        fv.ptr(fl.v_sc),
                                        x_rot0 as *const c_void,
                                        eng.sc.k_raw.as_mut_ptr() as *mut f32,
                                        eng.sc.v_raw.as_mut_ptr() as *mut f32,
                                        n_tok as i32,
                                        i32::from(!k_nf4),
                                        i32::from(!v_nf4),
                                        k_slot,
                                        v_slot,
                                        s as *mut c_void,
                                    ),
                                    "fv51_attn_kv_nf5",
                                )?;
                            }
                        }
                    }
                }
            }
            if matches!(layer.proj, Inkling2LayerProj::Gguf(_)) {
                unsafe {
                    check_tki(
                        (eng.tki.tki_bf16_matmul)(
                            eng.sc.in0.as_ptr() as *const f32,
                            layer.sink_proj.as_ptr() as *const u16,
                            eng.sc.sinks.as_mut_ptr() as *mut f32,
                            n_tok as i32,
                            meta.n_head as i32,
                            d as i32,
                            s as *mut c_void,
                        ),
                        "sink_proj",
                    )?;
                }
            }

            let (k_dyn_ptr, v_dyn_ptr) = if !is_swa {
                unsafe {
                    check_tki(
                        (eng.tki.tki_bf16_matmul)(
                            eng.sc.in1.as_ptr() as *const f32,
                            layer.k_sconv_dyn.as_ref().unwrap().as_ptr() as *const u16,
                            eng.sc.k_dyn.as_mut_ptr() as *mut f32,
                            n_tok as i32,
                            (meta.n_kv * 4) as i32,
                            d as i32,
                            s as *mut c_void,
                        ),
                        "k_sconv_dyn",
                    )?;
                    check_tki(
                        (eng.tki.tki_bf16_matmul)(
                            eng.sc.in2.as_ptr() as *const f32,
                            layer.v_sconv_dyn.as_ref().unwrap().as_ptr() as *const u16,
                            eng.sc.v_dyn.as_mut_ptr() as *mut f32,
                            n_tok as i32,
                            (meta.n_kv * 4) as i32,
                            d as i32,
                            s as *mut c_void,
                        ),
                        "v_sconv_dyn",
                    )?;
                }
                (
                    eng.sc.k_dyn.as_ptr() as *const f32,
                    eng.sc.v_dyn.as_ptr() as *const f32,
                )
            } else {
                (std::ptr::null(), std::ptr::null())
            };

            if prof {
                t_qkv += sync_ms(s, tp_qkv);
            }
            let tp_sc = Instant::now();
            // Fused K+V ShortConv-4 in ONE kernel launch!
            if let Some((pslot, _pos0)) = prefill_seq {
                let sess = &eng.sessions[pslot];
                let k_tr = if all_logits {
                    unsafe {
                        (eng.sc.sc_k_trace.as_mut_ptr() as *mut f32)
                            .add(v_idx * MAX_VERIFY_TOKENS * 3 * kv_dim)
                    }
                } else {
                    std::ptr::null_mut()
                };
                let v_tr = if all_logits {
                    unsafe {
                        (eng.sc.sc_v_trace.as_mut_ptr() as *mut f32)
                            .add(v_idx * MAX_VERIFY_TOKENS * 3 * kv_dim)
                    }
                } else {
                    std::ptr::null_mut()
                };
                unsafe {
                    if tree_mode {
                        check_tki(
                            (eng.tki.tki_sconv4_kv_tree_trace)(
                                eng.sc.k_raw.as_ptr() as *const f32,
                                layer.k_sconv.as_ptr() as *const f32,
                                k_dyn_ptr,
                                sess.sc_k_hist[v_idx].as_ptr() as *const f32,
                                k_tr,
                                eng.sc.k_conv.as_mut_ptr() as *mut f32,
                                eng.sc.v_raw.as_ptr() as *const f32,
                                layer.v_sconv.as_ptr() as *const f32,
                                v_dyn_ptr,
                                sess.sc_v_hist[v_idx].as_ptr() as *const f32,
                                v_tr,
                                eng.sc.v_conv.as_mut_ptr() as *mut f32,
                                eng.sc.tree_lags_dev.as_ptr() as *const i32,
                                n_tok as i32,
                                kv_dim as i32,
                                meta.n_kv as i32,
                                s as *mut c_void,
                            ),
                            "sconv4_kv_tree",
                        )?;
                    } else {
                        check_tki(
                            (eng.tki.tki_sconv4_kv_seq_trace)(
                                eng.sc.k_raw.as_ptr() as *const f32,
                                layer.k_sconv.as_ptr() as *const f32,
                                k_dyn_ptr,
                                sess.sc_k_hist[v_idx].as_ptr() as *mut f32,
                                k_tr,
                                eng.sc.k_conv.as_mut_ptr() as *mut f32,
                                eng.sc.v_raw.as_ptr() as *const f32,
                                layer.v_sconv.as_ptr() as *const f32,
                                v_dyn_ptr,
                                sess.sc_v_hist[v_idx].as_ptr() as *mut f32,
                                v_tr,
                                eng.sc.v_conv.as_mut_ptr() as *mut f32,
                                n_tok as i32,
                                kv_dim as i32,
                                meta.n_kv as i32,
                                s as *mut c_void,
                            ),
                            "sconv4_kv_seq",
                        )?;
                    }
                }
            } else {
                unsafe {
                    let k_ptrs =
                        (eng.sc.sc_k_ptrs_all.as_ptr() as *const *mut f32).add(v_idx * n_tok);
                    let v_ptrs =
                        (eng.sc.sc_v_ptrs_all.as_ptr() as *const *mut f32).add(v_idx * n_tok);
                    check_tki(
                        (eng.tki.tki_sconv4_kv_step_slots)(
                            eng.sc.k_raw.as_ptr() as *const f32,
                            layer.k_sconv.as_ptr() as *const f32,
                            k_dyn_ptr,
                            k_ptrs,
                            eng.sc.k_conv.as_mut_ptr() as *mut f32,
                            eng.sc.v_raw.as_ptr() as *const f32,
                            layer.v_sconv.as_ptr() as *const f32,
                            v_dyn_ptr,
                            v_ptrs,
                            eng.sc.v_conv.as_mut_ptr() as *mut f32,
                            n_tok as i32,
                            kv_dim as i32,
                            meta.n_kv as i32,
                            s as *mut c_void,
                        ),
                        "sconv4_kv_step",
                    )?;
                }
            }

            // QK/Rel L2 clip + V weightless RMSNorm + global tau
            unsafe {
                check_tki(
                    (eng.tki.tki_qkvr_prep)(
                        eng.sc.q.as_mut_ptr() as *mut f32,
                        eng.sc.r_raw.as_mut_ptr() as *mut f32,
                        eng.sc.k_conv.as_mut_ptr() as *mut f32,
                        eng.sc.v_conv.as_mut_ptr() as *mut f32,
                        layer.q_clip_scale.as_ptr() as *const f32,
                        i32::from(layer.q_clip_per_head),
                        layer.r_clip_scale.as_ptr() as *const f32,
                        i32::from(layer.r_clip_per_head),
                        eng.sc.pos_dev.as_ptr() as *const i32,
                        i32::from(!is_swa),
                        n_tok as i32,
                        meta.n_head as i32,
                        meta.n_kv as i32,
                        meta.head_dim as i32,
                        meta.d_rel as i32,
                        meta.qk_l2_clip,
                        meta.rel_l2_clip,
                        meta.rms_eps,
                        meta.log_scale_floor,
                        meta.log_scale_alpha,
                        s as *mut c_void,
                    ),
                    "qkvr_prep",
                )?;
            }

            if prof {
                t_sconv_qkvr += sync_ms(s, tp_sc);
            }
            let tp_at = Instant::now();
            // KV store + RelPos Sink GQA Attention + sigmoid(gate_a)
            let kv_fmt = eng.opts.kv_format;
            if let Some((pslot, _pos0)) = prefill_seq {
                let sess = &eng.sessions[pslot];
                let (k_buf, v_buf, k_sc, v_sc, kv_cap) = if is_swa {
                    (
                        sess.kv.k_swa[kv_slot].as_ptr() as *mut c_void,
                        sess.kv.v_swa[kv_slot].as_ptr() as *mut c_void,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        sess.kv.swa_ring as i32,
                    )
                } else {
                    (
                        sess.kv.k_glob[kv_slot].as_ptr() as *mut c_void,
                        sess.kv.v_glob[kv_slot].as_ptr() as *mut c_void,
                        if kv_has_scales(kv_fmt) {
                            sess.kv.ks_glob[kv_slot].as_ptr() as *mut c_void
                        } else {
                            std::ptr::null_mut()
                        },
                        if kv_has_scales(kv_fmt) {
                            sess.kv.vs_glob[kv_slot].as_ptr() as *mut c_void
                        } else {
                            std::ptr::null_mut()
                        },
                        sess.kv.global_cap as i32,
                    )
                };
                unsafe {
                    let kv_store_pos = if tree_mode {
                        eng.sc.tree_kv_slot_dev.as_ptr() as *const i32
                    } else {
                        eng.sc.pos_dev.as_ptr() as *const i32
                    };
                    check_tki(
                        (eng.tki.tki_kv_store_seq_dev)(
                            eng.sc.k_conv.as_ptr() as *const f32,
                            eng.sc.v_conv.as_ptr() as *const f32,
                            k_buf,
                            v_buf,
                            k_sc,
                            v_sc,
                            std::ptr::null(),
                            kv_store_pos,
                            n_tok as i32,
                            meta.n_kv as i32,
                            meta.head_dim as i32,
                            kv_cap,
                            i32::from(is_swa),
                            kv_fmt,
                            0,
                            s as *mut c_void,
                        ),
                        "kv_store_seq_dev",
                    )?;
                    // Finish overlapped NPU og_proj right before attention consumes gate_a (with GPU fallback).
                    if let Some(pad_m) = fv51_og_npu_pad_m {
                        let ok = eng.fv51_npu.as_ref().is_some_and(|npu| {
                            (eng.tki.tki_fv51_npu_finish_f32)(
                                npu.ctx,
                                0,
                                n_tok as i32,
                                pad_m,
                                3,
                                0,
                                meta.q_dim() as i32,
                                eng.sc.gate_a.as_mut_ptr() as *mut f32,
                                std::ptr::null(),
                                std::ptr::null(),
                                s as *mut c_void,
                            ) == 0
                        });
                        if !ok {
                            if let Inkling2LayerProj::Fv51(fl) = &layer.proj {
                                let fv = eng.weights.fv51().unwrap();
                                let x_rot0 = eng.sc.fv51_x_rot.as_ref().unwrap().as_ptr();
                                check_tki(
                                    (eng.tki.tki_fv51_nf4_gemm_f16)(
                                        eng.blas_handle,
                                        fv.ptr(fl.og_pay),
                                        fv.ptr(fl.og_sc),
                                        x_rot0 as *const c_void,
                                        eng.sc.gate_a.as_mut_ptr() as *mut f32,
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        eng.sc.pf_w_f16.as_ptr() as *mut c_void,
                                        n_tok as i32,
                                        d as i32,
                                        meta.q_dim() as i32,
                                        s as *mut c_void,
                                    ),
                                    "fv51 og wmma fallback",
                                )?;
                            }
                        }
                    }
                    let n_split_pf = if is_swa { 16 } else { 64 };
                    if tree_mode {
                        check_tki(
                            (eng.tki.tki_attn_verify_tree_split)(
                                eng.sc.q.as_ptr() as *const f32,
                                eng.sc.r_raw.as_ptr() as *const f32,
                                eng.sc.sinks.as_ptr() as *const f32,
                                eng.sc.gate_a.as_ptr() as *const f32,
                                layer.rel_proj_t.as_ptr() as *const f32,
                                k_buf,
                                v_buf,
                                k_sc,
                                v_sc,
                                std::ptr::null(),
                                eng.sc.attn_split_sc.as_mut_ptr() as *mut f32,
                                eng.sc.attn_out.as_mut_ptr() as *mut f32,
                                eng.sc.pos_dev.as_ptr() as *const i32,
                                eng.sc.tree_kv_pos0_dev.as_ptr() as *const i32,
                                eng.sc.tree_anc_mask_dev.as_ptr() as *const u32,
                                eng.sc.tree_depth_dev.as_ptr() as *const i32,
                                n_tok as i32,
                                meta.n_head as i32,
                                meta.n_kv as i32,
                                meta.head_dim as i32,
                                meta.d_rel as i32,
                                meta.rel_extent as i32,
                                meta.swa_win as i32,
                                kv_cap,
                                i32::from(is_swa),
                                kv_fmt,
                                0,
                                n_split_pf,
                                s as *mut c_void,
                            ),
                            "attn_verify_tree_split",
                        )?;
                    } else {
                        check_tki(
                            (eng.tki.tki_attn_prefill_seq_dev_split)(
                                eng.sc.q.as_ptr() as *const f32,
                                eng.sc.r_raw.as_ptr() as *const f32,
                                eng.sc.sinks.as_ptr() as *const f32,
                                eng.sc.gate_a.as_ptr() as *const f32,
                                layer.rel_proj_t.as_ptr() as *const f32,
                                k_buf,
                                v_buf,
                                k_sc,
                                v_sc,
                                std::ptr::null(),
                                eng.sc.attn_split_sc.as_mut_ptr() as *mut f32,
                                eng.sc.attn_out.as_mut_ptr() as *mut f32,
                                eng.sc.pos_dev.as_ptr() as *const i32,
                                n_tok as i32,
                                meta.n_head as i32,
                                meta.n_kv as i32,
                                meta.head_dim as i32,
                                meta.d_rel as i32,
                                meta.rel_extent as i32,
                                meta.swa_win as i32,
                                kv_cap,
                                i32::from(is_swa),
                                kv_fmt,
                                0,
                                n_split_pf,
                                s as *mut c_void,
                            ),
                            "attn_prefill_seq_dev_split",
                        )?;
                    }
                }
            } else {
                unsafe {
                    let descs_ptr = if is_swa {
                        (eng.sc.swa_descs_all.as_ptr() as *const TkiAttnSlotDesc)
                            .add(kv_slot * n_tok)
                    } else {
                        (eng.sc.glob_descs_all.as_ptr() as *const TkiAttnSlotDesc)
                            .add(kv_slot * n_tok)
                    };
                    check_tki(
                        (eng.tki.tki_kv_store_slots)(
                            eng.sc.k_conv.as_ptr() as *const f32,
                            eng.sc.v_conv.as_ptr() as *const f32,
                            descs_ptr,
                            n_tok as i32,
                            meta.n_kv as i32,
                            meta.head_dim as i32,
                            i32::from(is_swa),
                            kv_fmt,
                            0,
                            s as *mut c_void,
                        ),
                        "kv_store_slots",
                    )?;
                    let n_split_dec = if is_swa { 16 } else { 64 };
                    check_tki(
                        (eng.tki.tki_attn_decode_slots_split)(
                            eng.sc.q.as_ptr() as *const f32,
                            eng.sc.r_raw.as_ptr() as *const f32,
                            eng.sc.sinks.as_ptr() as *const f32,
                            eng.sc.gate_a.as_ptr() as *const f32,
                            layer.rel_proj_t.as_ptr() as *const f32,
                            descs_ptr,
                            eng.sc.attn_split_sc.as_mut_ptr() as *mut f32,
                            eng.sc.attn_out.as_mut_ptr() as *mut f32,
                            n_tok as i32,
                            meta.n_head as i32,
                            meta.n_kv as i32,
                            meta.head_dim as i32,
                            meta.d_rel as i32,
                            meta.rel_extent as i32,
                            meta.swa_win as i32,
                            i32::from(is_swa),
                            kv_fmt,
                            0,
                            n_split_dec,
                            s as *mut c_void,
                        ),
                        "attn_decode_slots_split",
                    )?;
                }
            }

            if prof {
                t_attn += sync_ms(s, tp_at);
            }
            let tp_wo = Instant::now();
            // O-proj (optional XDNA2 NPU K=3072 prefill offload when TALUS_NPU_DIR is set) + post-attn ShortConv
            match &layer.proj {
                Inkling2LayerProj::Gguf(gp) => {
                    let mut npu_done = false;
                    if prefill_seq.is_some() && n_tok >= 256 && gp.wo.n_in == 3072 {
                        if let Some(npu) = crate::npu_prefill::NpuPrefill::global() {
                            if npu.eligible(n_tok, 3072) {
                                let ggml_t = quant_type_to_tk(gp.wo.qtype) as i32;
                                let n_slices =
                                    gp.wo.n_out.div_ceil(crate::npu_prefill::NPU_N as usize);
                                unsafe {
                                    if let Some(op) = npu.start_proj(
                                        s as *mut c_void,
                                        gp.wo.buf.as_ptr(),
                                        ggml_t,
                                        gp.wo.n_in,
                                        gp.wo.n_out,
                                        0,
                                        n_slices,
                                        eng.sc.attn_out.as_ptr() as *const f32,
                                        std::ptr::null(),
                                        n_tok,
                                        true,
                                        false,
                                    ) {
                                        let covered = op.npu_rows;
                                        npu.finish_proj(
                                            s as *mut c_void,
                                            &op,
                                            eng.sc.o_proj.as_mut_ptr() as *mut f32,
                                            gp.wo.n_out,
                                        );
                                        if covered < n_tok {
                                            let tail = n_tok - covered;
                                            eng.project_q(
                                                &gp.wo,
                                                (eng.sc.attn_out.as_ptr() as *const f32)
                                                    .add(covered * gp.wo.n_in),
                                                (eng.sc.o_proj.as_mut_ptr() as *mut f32)
                                                    .add(covered * gp.wo.n_out),
                                                tail,
                                            )?;
                                        }
                                        npu_done = true;
                                    }
                                }
                            }
                        }
                    }
                    if !npu_done {
                        eng.project_q(
                            &gp.wo,
                            eng.sc.attn_out.as_ptr() as *const f32,
                            eng.sc.o_proj.as_mut_ptr() as *mut f32,
                            n_tok,
                        )?;
                    }
                }
                Inkling2LayerProj::Fv51(fl) => {
                    let fv = eng.weights.fv51().unwrap();
                    let x_rot0 = eng.sc.fv51_x_rot.as_ref().unwrap().as_ptr() as *mut c_void;
                    let eora_t = eng.sc.fv51_eora_t.as_ref().unwrap().as_ptr() as *mut f32;
                    let o_eb = fl.o_eora_b.map_or(std::ptr::null(), |o| fv.ptr(o));
                    let o_ea = fl.o_eora_a.map_or(std::ptr::null(), |o| fv.ptr(o));
                    unsafe {
                        check_tki(
                            (eng.tki.tki_fv51_r51_3072)(
                                eng.sc.attn_out.as_ptr() as *const f32,
                                fv.ptr(fl.sg_o_in) as *const f32,
                                fv.ptr(fl.q_o_in) as *const f32,
                                x_rot0,
                                o_eb,
                                eora_t,
                                n_tok as i32,
                                s as *mut c_void,
                            ),
                            "fv51_r51_3072",
                        )?;
                        if n_tok > 32 {
                            let mut o_npu_done = false;
                            if prefill_seq.is_some() && !all_logits {
                                if let Some(ref npu) = eng.fv51_npu {
                                    if npu.attn_o_on
                                        && n_tok >= npu.attn_min_t
                                        && npu.ready(&eng.tki)
                                    {
                                        if let Some(pad_m) =
                                            npu.pick_pad_m(&eng.tki, n_tok, meta.q_dim() as i32)
                                        {
                                            let b_ids_opt = if let Ok(mut st) = npu.inner.lock() {
                                                if st.o_b_ids[ip].is_none() {
                                                    let mut ids = [0i32; 2];
                                                    let rc =
                                                        (eng.tki.tki_fv51_npu_encode_nf4_slices)(
                                                            npu.ctx,
                                                            fv.ptr(fl.o_pay),
                                                            fv.ptr(fl.o_sc),
                                                            meta.q_dim() as i32,
                                                            d as i32,
                                                            0,
                                                            2,
                                                            ids.as_mut_ptr(),
                                                            s as *mut c_void,
                                                        );
                                                    if rc == 0 {
                                                        st.o_b_ids[ip] = Some(ids);
                                                    }
                                                }
                                                st.o_b_ids[ip]
                                            } else {
                                                None
                                            };
                                            if let Some(b_ids) = b_ids_opt {
                                                if (eng.tki.tki_fv51_npu_submit_f16)(
                                                    npu.ctx,
                                                    1,
                                                    x_rot0 as *const c_void,
                                                    n_tok as i32,
                                                    pad_m,
                                                    meta.q_dim() as i32,
                                                    b_ids.as_ptr(),
                                                    2,
                                                    s as *mut c_void,
                                                ) == 0
                                                {
                                                    // Concurrently run trailing 256 cols [2048..2304) on GPU!
                                                    if d > 2048 {
                                                        check_tki(
                                                            (eng.tki.tki_fv51_nf4_gemm_f16_cols)(
                                                                fv.ptr(fl.o_pay),
                                                                fv.ptr(fl.o_sc),
                                                                x_rot0 as *const c_void,
                                                                eng.sc.o_proj.as_mut_ptr()
                                                                    as *mut f32,
                                                                o_ea,
                                                                eora_t as *const f32,
                                                                n_tok as i32,
                                                                meta.q_dim() as i32,
                                                                d as i32,
                                                                2048,
                                                                (d - 2048) as i32,
                                                                s as *mut c_void,
                                                            ),
                                                            "fv51 o tail wmma",
                                                        )?;
                                                    }
                                                    if (eng.tki.tki_fv51_npu_finish_f32)(
                                                        npu.ctx,
                                                        1,
                                                        n_tok as i32,
                                                        pad_m,
                                                        2,
                                                        0,
                                                        d as i32,
                                                        eng.sc.o_proj.as_mut_ptr() as *mut f32,
                                                        o_ea,
                                                        eora_t as *const f32,
                                                        s as *mut c_void,
                                                    ) == 0
                                                    {
                                                        o_npu_done = true;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if !o_npu_done {
                                check_tki(
                                    (eng.tki.tki_fv51_nf4_gemm_f16)(
                                        eng.blas_handle,
                                        fv.ptr(fl.o_pay),
                                        fv.ptr(fl.o_sc),
                                        x_rot0 as *const c_void,
                                        eng.sc.o_proj.as_mut_ptr() as *mut f32,
                                        o_ea,
                                        eora_t as *const f32,
                                        eng.sc.pf_w_f16.as_ptr() as *mut c_void,
                                        n_tok as i32,
                                        meta.q_dim() as i32,
                                        d as i32,
                                        s as *mut c_void,
                                    ),
                                    "fv51 o wmma",
                                )?;
                            }
                        } else {
                            check_tki(
                                (eng.tki.tki_fv51_nf4_g128)(
                                    fv.ptr(fl.o_pay),
                                    fv.ptr(fl.o_sc),
                                    x_rot0 as *const c_void,
                                    eng.sc.o_proj.as_mut_ptr() as *mut f32,
                                    o_ea,
                                    eora_t as *const f32,
                                    std::ptr::null(),
                                    0,
                                    n_tok as i32,
                                    meta.q_dim() as i32,
                                    d as i32,
                                    d as i32,
                                    s as *mut c_void,
                                ),
                                "fv51 o",
                            )?;
                        }
                    }
                }
            }
            // Attention-Residual block boundary rule + fused Post-Attn ShortConv-4:
            //   - Boundary (ip % block_size == 0): push unmodified `cur` to blocks[blk_slot], then
            //     write sconv4 directly into `cur` (zero sconv_out D2D copy!).
            //   - Non-boundary small-T (n_tok <= 16, decode/verify): fuse `cur += sconv4(o_proj)`
            //     in ONE launch (L2-resident, zero tki_add!).
            //   - Non-boundary prefill (n_tok > 16): write sequential sconv4 to `in_tmp`, then
            //     40-CU vectorized `tki_add` (avoids 9-CU DRAM RMW inside sequential T loop).
            let is_blk_boundary = ip % meta.block_size == 0;
            if is_blk_boundary {
                let blk_slot = active_blocks.len();
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            eng.sc.blocks[blk_slot].as_mut_ptr(),
                            eng.sc.cur.as_ptr(),
                            bytes_td,
                            hipMemcpyDeviceToDevice,
                            s,
                        ),
                        "push block",
                    )?;
                }
                active_blocks.push(blk_slot);
            }
            if let Some((pslot, _)) = prefill_seq {
                let a_tr = if all_logits {
                    unsafe {
                        (eng.sc.sc_a_trace.as_mut_ptr() as *mut f32)
                            .add(v_idx * MAX_VERIFY_TOKENS * 3 * d)
                    }
                } else {
                    std::ptr::null_mut()
                };
                if tree_mode {
                    let sc_fn = if is_blk_boundary {
                        eng.tki.tki_sconv4_tree_trace
                    } else {
                        eng.tki.tki_sconv4_tree_trace_add
                    };
                    unsafe {
                        check_tki(
                            sc_fn(
                                eng.sc.o_proj.as_ptr() as *const f32,
                                layer.attn_sconv.as_ptr() as *const f32,
                                std::ptr::null(),
                                eng.sessions[pslot].sc_attn_hist[v_idx].as_ptr() as *const f32,
                                a_tr,
                                eng.sc.cur.as_mut_ptr() as *mut f32,
                                eng.sc.tree_lags_dev.as_ptr() as *const i32,
                                n_tok as i32,
                                d as i32,
                                0,
                                s as *mut c_void,
                            ),
                            "sconv4_tree attn",
                        )?;
                    }
                } else if is_blk_boundary || n_tok <= 16 {
                    let sc_fn = if is_blk_boundary {
                        eng.tki.tki_sconv4_seq_trace
                    } else {
                        eng.tki.tki_sconv4_seq_trace_add
                    };
                    unsafe {
                        check_tki(
                            sc_fn(
                                eng.sc.o_proj.as_ptr() as *const f32,
                                layer.attn_sconv.as_ptr() as *const f32,
                                std::ptr::null(),
                                eng.sessions[pslot].sc_attn_hist[v_idx].as_ptr() as *mut f32,
                                a_tr,
                                eng.sc.cur.as_mut_ptr() as *mut f32,
                                n_tok as i32,
                                d as i32,
                                0,
                                s as *mut c_void,
                            ),
                            "sconv4_seq attn",
                        )?;
                    }
                } else {
                    unsafe {
                        check_tki(
                            (eng.tki.tki_sconv4_seq_trace)(
                                eng.sc.o_proj.as_ptr() as *const f32,
                                layer.attn_sconv.as_ptr() as *const f32,
                                std::ptr::null(),
                                eng.sessions[pslot].sc_attn_hist[v_idx].as_ptr() as *mut f32,
                                a_tr,
                                eng.sc.in_tmp.as_mut_ptr() as *mut f32,
                                n_tok as i32,
                                d as i32,
                                0,
                                s as *mut c_void,
                            ),
                            "sconv4_seq attn pf",
                        )?;
                        check_tki(
                            (eng.tki.tki_add)(
                                eng.sc.cur.as_ptr() as *const f32,
                                eng.sc.in_tmp.as_ptr() as *const f32,
                                eng.sc.cur.as_mut_ptr() as *mut f32,
                                (n_tok * d) as i32,
                                s as *mut c_void,
                            ),
                            "cur += a_sconv pf",
                        )?;
                    }
                }
            } else {
                let sc_fn = if is_blk_boundary {
                    eng.tki.tki_sconv4_step_slots
                } else {
                    eng.tki.tki_sconv4_step_slots_add
                };
                unsafe {
                    let a_ptrs =
                        (eng.sc.sc_a_ptrs_all.as_ptr() as *const *mut f32).add(v_idx * n_tok);
                    check_tki(
                        sc_fn(
                            eng.sc.o_proj.as_ptr() as *const f32,
                            layer.attn_sconv.as_ptr() as *const f32,
                            std::ptr::null(),
                            a_ptrs,
                            eng.sc.cur.as_mut_ptr() as *mut f32,
                            n_tok as i32,
                            d as i32,
                            0,
                            s as *mut c_void,
                        ),
                        "sconv4_step attn",
                    )?;
                }
            }

            // MoE sublayer: AttnRes mix -> optional FFN loop controller -> ffn_norm
            // (`cur` stays unmodified until post-sconv `cur += m_sconv`, eliminating 48 more D2D copies!)
            if prof {
                t_wo += sync_ms(s, tp_wo);
            }
            let tp_mp = Instant::now();
            unsafe {
                let bp = make_bp(active_blocks, &eng.sc);
                if !has_msgs {
                    check_tki(
                        (eng.tki.tki_attn_res_mix_norm)(
                            bp,
                            active_blocks.len() as i32,
                            eng.sc.cur.as_ptr() as *const f32,
                            layer.ffn_res_query.as_ptr() as *const f32,
                            layer.ffn_norm.as_ptr() as *const f32,
                            eng.sc.mlp_in.as_mut_ptr() as *mut f32,
                            n_tok as i32,
                            d as i32,
                            meta.rms_eps,
                            s as *mut c_void,
                        ),
                        "attn_res_mix_norm mlp",
                    )?;
                } else {
                    check_tki(
                        (eng.tki.tki_attn_res_mix)(
                            bp,
                            active_blocks.len() as i32,
                            eng.sc.cur.as_ptr() as *const f32,
                            layer.ffn_res_query.as_ptr() as *const f32,
                            eng.sc.mlp_in.as_mut_ptr() as *mut f32,
                            n_tok as i32,
                            1,
                            d as i32,
                            meta.rms_eps,
                            s as *mut c_void,
                        ),
                        "attn_res_mix mlp",
                    )?;
                    let c_mlp = &layer.controllers.as_ref().unwrap()[3];
                    check_tki(
                        (eng.tki.tki_loop_ctrl_step)(
                            eng.sc.mlp_in.as_ptr() as *const f32,
                            eng.sc.msgs.as_ptr() as *const f32,
                            4,
                            3,
                            c_mlp.down.as_ptr(),
                            c_mlp.gain.as_ptr(),
                            c_mlp.forget.as_ptr(),
                            i32::from(c_mlp.bf16),
                            eng.sc.lc_inv.as_mut_ptr() as *mut f32,
                            eng.sc.lc_gate.as_mut_ptr() as *mut f32,
                            eng.sc.mlp_in.as_mut_ptr() as *mut f32,
                            n_tok as i32,
                            d as i32,
                            meta.gate_rank as i32,
                            meta.rms_eps,
                            s as *mut c_void,
                        ),
                        "loop_ctrl_step mlp",
                    )?;
                    let rc = (tk.tk_rms_norm)(
                        ctx,
                        eng.sc.mlp_in.as_mut_ptr() as *mut f32,
                        layer.ffn_norm.as_ptr() as *const f32,
                        n_tok as i64,
                        d as i64,
                        meta.rms_eps,
                        s as tk_stream,
                    );
                    if rc != TK_OK {
                        return Err(invalid(format!("tk_rms_norm mlp failed: {rc}")));
                    }
                }
            }

            // Router logits [n_tok, n_experts] (F32) + Sigmoid+Bias Top-8 Routing
            // For FV51, fuse R51-2304 rotation + FP16 router matvec in ONE launch!
            unsafe {
                match &layer.proj {
                    Inkling2LayerProj::Fv51(fl) => {
                        let fv = eng.weights.fv51().unwrap();
                        let x_rot0 = eng.sc.fv51_x_rot.as_ref().unwrap().as_ptr() as *mut c_void;
                        check_tki(
                            (eng.tki.tki_fv51_moe_r51_router)(
                                eng.sc.mlp_in.as_ptr() as *const f32,
                                fv.ptr(fl.sg_gu) as *const f32,
                                fv.ptr(fl.q_gu) as *const f32,
                                x_rot0,
                                fl.router_w_f16.as_ptr(),
                                eng.sc.router_logits.as_mut_ptr() as *mut f32,
                                n_tok as i32,
                                s as *mut c_void,
                            ),
                            "fv51_moe_r51_router",
                        )?;
                    }
                    Inkling2LayerProj::Gguf(_) => {
                        let rc = if n_tok <= 8 {
                            (tk.tk_f32_matvec_rows_n)(
                                ctx,
                                layer.router_w.as_ptr() as *const f32,
                                eng.sc.mlp_in.as_ptr() as *const f32,
                                eng.sc.router_logits.as_mut_ptr() as *mut f32,
                                d as i32,
                                meta.n_experts as i32,
                                n_tok as i32,
                                s as tk_stream,
                            )
                        } else {
                            (tk.tk_f32_matmul)(
                                ctx,
                                layer.router_w.as_ptr() as *const f32,
                                eng.sc.mlp_in.as_ptr() as *const f32,
                                eng.sc.router_logits.as_mut_ptr() as *mut f32,
                                d as i32,
                                meta.n_experts as i32,
                                n_tok as i32,
                                s as tk_stream,
                            )
                        };
                        if rc != TK_OK {
                            return Err(invalid(format!("router matmul failed: {rc}")));
                        }
                    }
                }
                check_tki(
                    (eng.tki.tki_route_sigmoid_bias_topk)(
                        eng.sc.router_logits.as_ptr() as *const f32,
                        layer.router_b.as_ptr() as *const f32,
                        eng.sc.route_ids.as_mut_ptr() as *mut i32,
                        eng.sc.route_w.as_mut_ptr() as *mut f32,
                        n_tok as i32,
                        meta.n_experts as i32,
                        meta.top_k as i32,
                        meta.route_scale,
                        s as *mut c_void,
                    ),
                    "route_sigmoid_bias_topk",
                )?;
            }

            if prof {
                t_mlp_prep += sync_ms(s, tp_mp);
            }
            let tp_moe = Instant::now();
            // MoE Experts: GGUF (NVFP4 / Q8_0) or Neutrino-2 FV51MAC1 Trellis
            let n_ids = n_tok * meta.top_k;
            match &layer.proj {
                Inkling2LayerProj::Fv51(fl) => {
                    let mut sparse_pinned = false;
                    if eng.guard_active {
                        if let (Some(guard_fn), Some(ec)) = (
                            eng.backend.lib().tk_expert_residency_guard,
                            eng.expert_cache.as_ref(),
                        ) {
                            if let Some(gp) = ec.guard_pair_ptrs(2 * ip, 2 * ip + 1) {
                                let rc = unsafe {
                                    guard_fn(
                                        eng.backend.raw_ctx(),
                                        eng.sc.route_ids.as_mut_ptr() as *mut i32,
                                        n_ids as i32,
                                        gp.resident_a,
                                        gp.resident_b,
                                        gp.n_experts,
                                        gp.fallback_ptr,
                                        gp.layer_id,
                                        gp.miss_count,
                                        gp.miss_pairs,
                                        gp.max_misses,
                                        s as tk_stream,
                                    )
                                };
                                if rc != TK_OK {
                                    return Err(invalid(format!(
                                        "tk_expert_residency_guard fv51 failed: {rc}"
                                    )));
                                }
                            }
                        }
                    } else if let (Some(ec), Some(es)) =
                        (eng.expert_cache.as_mut(), eng.expert_source.as_mut())
                    {
                        if !ec.layer_all_resident(2 * ip) || !ec.layer_all_resident(2 * ip + 1) {
                            let mut h_ids = vec![0i32; n_ids];
                            unsafe {
                                hip_ok(
                                    hipMemcpyAsync(
                                        h_ids.as_mut_ptr() as *mut c_void,
                                        eng.sc.route_ids.as_ptr(),
                                        n_ids * 4,
                                        hipMemcpyDeviceToHost,
                                        s,
                                    ),
                                    "fv51 sparse route_ids D2H",
                                )?;
                                hip_ok(hipStreamSynchronize(s), "fv51 sparse route_ids sync")?;
                            }
                            h_ids.sort_unstable();
                            h_ids.dedup();
                            ec.pin_layer(2 * ip);
                            ec.pin_layer(2 * ip + 1);
                            sparse_pinned = true;
                            let r_gu = ec.ensure_experts(2 * ip, &h_ids, es);
                            let r_dn = r_gu.and_then(|_| ec.ensure_experts(2 * ip + 1, &h_ids, es));
                            if let Err(err) = r_dn {
                                ec.unpin_layer(2 * ip);
                                ec.unpin_layer(2 * ip + 1);
                                return Err(invalid(err));
                            }
                        }
                    }
                    let fv = eng.weights.fv51().unwrap();
                    let x_rot0 = eng.sc.fv51_x_rot.as_ref().unwrap().as_ptr() as *const c_void;
                    let dn_rot = eng.sc.fv51_moe_dn_rot.as_ref().unwrap().as_ptr() as *mut c_void;
                    let fv_res: Result<()> = (|| {
                        unsafe {
                            if n_tok >= 2 {
                                // Expert-grouped Trellis MoE: streaming BK=64 LDS->WMMA for prefill (n_tok >= 32),
                                // 4-token grouped VALU for small verify windows (n_tok = 2..31).
                                check_tki(
                                    (eng.tki.tki_moe_group_tokens)(
                                        eng.sc.route_ids.as_ptr() as *const i32,
                                        eng.sc.route_w.as_ptr() as *const f32,
                                        eng.sc.pf_moe_offsets.as_mut_ptr() as *mut i32,
                                        eng.sc.pf_moe_idx.as_mut_ptr() as *mut i32,
                                        eng.sc.pf_moe_w.as_mut_ptr() as *mut f32,
                                        n_tok as i32,
                                        meta.top_k as i32,
                                        meta.n_experts as i32,
                                        s as *mut c_void,
                                    ),
                                    "moe_group_tokens fv51",
                                )?;
                                // Optional Streaming Zero-Cache Trellis MoE Hybrid (GPU + XDNA2 NPU concurrent!)
                                let mut moe_npu_active = false;
                                let mut moe_npu_dn_max_exp = 0usize;
                                if prefill_seq.is_some() && !all_logits && n_tok >= 192 {
                                    if let Some(ref npu) = eng.fv51_npu {
                                        let (moe_min_mc, moe_max_exp, dn_max_exp) =
                                            npu.moe_params(n_tok);
                                        moe_npu_dn_max_exp = dn_max_exp;
                                        if npu.moe_on
                                            && n_tok >= npu.moe_min_t
                                            && moe_max_exp > 0
                                            && npu.ready_for_moe(&eng.tki)
                                        {
                                            if let Ok(mut st) = npu.inner.lock() {
                                                hip_ok(
                                                    hipMemcpyAsync(
                                                        st.offsets_host.as_mut_ptr() as *mut c_void,
                                                        eng.sc.pf_moe_offsets.as_ptr(),
                                                        (meta.n_experts + 1) * 4,
                                                        hipMemcpyDeviceToHost,
                                                        s,
                                                    ),
                                                    "fv51 npu moe offsets D2H",
                                                )?;
                                                hip_ok(
                                                    hipStreamSynchronize(s),
                                                    "fv51 npu moe offsets sync",
                                                )?;
                                                // Select up to moe_max_exp heaviest experts with mc >= moe_min_mc
                                                let mut cands: Vec<(usize, usize)> = (0..meta
                                                    .n_experts)
                                                    .filter_map(|e| {
                                                        let mc = (st.offsets_host[e + 1]
                                                            - st.offsets_host[e])
                                                            .max(0)
                                                            as usize;
                                                        if mc >= moe_min_mc {
                                                            Some((mc, e))
                                                        } else {
                                                            None
                                                        }
                                                    })
                                                    .collect();
                                                cands.sort_unstable_by_key(|a| {
                                                    std::cmp::Reverse(a.0)
                                                });
                                                cands.truncate(moe_max_exp);
                                                if !cands.is_empty() {
                                                    st.npu_experts.clear();
                                                    st.skip_mask_host.fill(0);
                                                    for &(_, e) in &cands {
                                                        st.npu_experts.push(e as i32);
                                                        st.skip_mask_host[e] = 1;
                                                    }
                                                    hip_ok(
                                                        hipMemcpyAsync(
                                                            st.skip_mask_dev.as_mut_ptr(),
                                                            st.skip_mask_host.as_ptr()
                                                                as *const c_void,
                                                            meta.n_experts,
                                                            hipMemcpyHostToDevice,
                                                            s,
                                                        ),
                                                        "fv51 npu skip_mask H2D",
                                                    )?;
                                                    let rc_l = (eng
                                                        .tki
                                                        .tki_fv51_npu_moe_stream_launch)(
                                                        npu.ctx,
                                                        1,
                                                        fl.gu_pay_ptr(fv),
                                                        fv.ptr(fl.moe_gu_al),
                                                        fv.ptr(fl.moe_meta),
                                                        st.offsets_host.as_ptr(),
                                                        eng.sc.pf_moe_idx.as_ptr() as *const i32,
                                                        std::ptr::null(),
                                                        x_rot0,
                                                        fv.exp_cb128k.as_ptr(),
                                                        eng.sc.moe_gu.as_mut_ptr() as *mut f32,
                                                        st.npu_experts.as_ptr(),
                                                        st.npu_experts.len() as i32,
                                                        s as *mut c_void,
                                                    );
                                                    if rc_l == 0 {
                                                        // Concurrently run all remaining experts on GPU!
                                                        check_tki(
                                                            (eng.tki.tki_fv51_moe_gu_wmma_masked)(
                                                                fl.gu_pay_ptr(fv),
                                                                fv.ptr(fl.moe_gu_al),
                                                                fv.ptr(fl.moe_meta),
                                                                eng.sc.pf_moe_offsets.as_ptr()
                                                                    as *const i32,
                                                                eng.sc.pf_moe_idx.as_ptr()
                                                                    as *const i32,
                                                                x_rot0,
                                                                fv.exp_cb128k.as_ptr(),
                                                                eng.sc.moe_gu.as_mut_ptr()
                                                                    as *mut f32,
                                                                st.skip_mask_dev.as_ptr()
                                                                    as *const u8,
                                                                meta.n_experts as i32,
                                                                s as *mut c_void,
                                                            ),
                                                            "fv51_moe_gu_wmma_masked",
                                                        )?;
                                                        let rc_j =
                                                            (eng.tki.tki_fv51_npu_moe_stream_join)(
                                                                npu.ctx,
                                                                s as *mut c_void,
                                                            );
                                                        if rc_j == 0 {
                                                            moe_npu_active = true;
                                                        } else if rc_j != -2 {
                                                            check_tki(
                                                                rc_j,
                                                                "fv51_npu_moe_gu_join",
                                                            )?;
                                                        }
                                                    }
                                                }
                                            }
                                            if moe_npu_active {
                                                npu.check_contention(&eng.tki);
                                            }
                                        }
                                    }
                                }
                                if !moe_npu_active {
                                    if n_tok >= 192 {
                                        check_tki(
                                            (eng.tki.tki_fv51_moe_gu_wmma)(
                                                fl.gu_pay_ptr(fv),
                                                fv.ptr(fl.moe_gu_al),
                                                fv.ptr(fl.moe_meta),
                                                eng.sc.pf_moe_offsets.as_ptr() as *const i32,
                                                eng.sc.pf_moe_idx.as_ptr() as *const i32,
                                                x_rot0,
                                                fv.exp_cb128k.as_ptr(),
                                                eng.sc.moe_gu.as_mut_ptr() as *mut f32,
                                                meta.n_experts as i32,
                                                s as *mut c_void,
                                            ),
                                            "fv51_moe_gu_wmma",
                                        )?;
                                    } else if eng.fv51_moe_dp4a > 0 {
                                        let per_g64 = i32::from(eng.fv51_moe_dp4a == 2);
                                        let xi8 =
                                            eng.sc.fv51_x_i8.as_ref().unwrap().as_ptr() as *mut u32;
                                        let xsc =
                                            eng.sc.fv51_x_sc.as_ref().unwrap().as_ptr() as *mut f32;
                                        check_tki(
                                            (eng.tki.tki_fv51_quant_x_i8)(
                                                x_rot0,
                                                xi8,
                                                xsc,
                                                n_tok as i32,
                                                4,
                                                per_g64,
                                                s as *mut c_void,
                                            ),
                                            "fv51_quant_x_i8 gu_grouped",
                                        )?;
                                        check_tki(
                                            (eng.tki.tki_fv51_moe_gu_grouped_dp4a)(
                                                fl.gu_pay_ptr(fv),
                                                fv.ptr(fl.moe_gu_al),
                                                fv.ptr(fl.moe_meta),
                                                eng.sc.pf_moe_offsets.as_ptr() as *const i32,
                                                eng.sc.pf_moe_idx.as_ptr() as *const i32,
                                                xi8 as *const u32,
                                                xsc as *const f32,
                                                fv.exp_lut_i8.as_ptr(),
                                                eng.sc.moe_gu.as_mut_ptr() as *mut f32,
                                                meta.n_experts as i32,
                                                per_g64,
                                                s as *mut c_void,
                                            ),
                                            "fv51_moe_gu_grouped_dp4a",
                                        )?;
                                    } else {
                                        check_tki(
                                            (eng.tki.tki_fv51_moe_gu_grouped)(
                                                fl.gu_pay_ptr(fv),
                                                fv.ptr(fl.moe_gu_al),
                                                fv.ptr(fl.moe_meta),
                                                eng.sc.pf_moe_offsets.as_ptr() as *const i32,
                                                eng.sc.pf_moe_idx.as_ptr() as *const i32,
                                                x_rot0,
                                                fv.exp_cb128k.as_ptr(),
                                                eng.sc.moe_gu.as_mut_ptr() as *mut f32,
                                                meta.n_experts as i32,
                                                s as *mut c_void,
                                            ),
                                            "fv51_moe_gu_grouped",
                                        )?;
                                    }
                                }
                                check_tki(
                                    (eng.tki.tki_fv51_moe_situ_r51)(
                                        eng.sc.moe_gu.as_ptr() as *const f32,
                                        fv.ptr(fl.sg_dn) as *const f32,
                                        fv.ptr(fl.q_dn) as *const f32,
                                        dn_rot,
                                        n_ids as i32,
                                        meta.situ_beta,
                                        meta.situ_lb,
                                        s as *mut c_void,
                                    ),
                                    "fv51_moe_situ_r51 grouped",
                                )?;
                                hip_ok(
                                    hipMemsetAsync(eng.sc.moe_out.as_mut_ptr(), 0, bytes_td, s),
                                    "zero moe_out fv51 grouped",
                                )?;
                                let mut dn_npu_done = false;
                                if moe_npu_active && moe_npu_dn_max_exp > 0 {
                                    if let Some(ref npu) = eng.fv51_npu {
                                        if npu.ready_for_moe(&eng.tki) {
                                            if let Ok(mut st) = npu.inner.lock() {
                                                let dn_cnt =
                                                    st.npu_experts.len().min(moe_npu_dn_max_exp);
                                                if dn_cnt < st.npu_experts.len() {
                                                    for idx in dn_cnt..st.npu_experts.len() {
                                                        let e = st.npu_experts[idx] as usize;
                                                        st.skip_mask_host[e] = 0;
                                                    }
                                                    hip_ok(
                                                        hipMemcpyAsync(
                                                            st.skip_mask_dev.as_mut_ptr(),
                                                            st.skip_mask_host.as_ptr()
                                                                as *const c_void,
                                                            meta.n_experts,
                                                            hipMemcpyHostToDevice,
                                                            s,
                                                        ),
                                                        "fv51 npu dn skip_mask H2D",
                                                    )?;
                                                }
                                                let rc_l = (eng.tki.tki_fv51_npu_moe_stream_launch)(
                                                    npu.ctx,
                                                    0,
                                                    fl.dn_pay_ptr(fv),
                                                    fv.ptr(fl.moe_dn_al),
                                                    fv.ptr(fl.moe_meta),
                                                    st.offsets_host.as_ptr(),
                                                    eng.sc.pf_moe_idx.as_ptr() as *const i32,
                                                    eng.sc.pf_moe_w.as_ptr() as *const f32,
                                                    dn_rot as *const c_void,
                                                    fv.exp_cb128k.as_ptr(),
                                                    eng.sc.moe_out.as_mut_ptr() as *mut f32,
                                                    st.npu_experts.as_ptr(),
                                                    dn_cnt as i32,
                                                    s as *mut c_void,
                                                );
                                                if rc_l == 0 {
                                                    check_tki(
                                                        (eng.tki.tki_fv51_moe_dn_wmma_masked)(
                                                            fl.dn_pay_ptr(fv),
                                                            fv.ptr(fl.moe_dn_al),
                                                            fv.ptr(fl.moe_meta),
                                                            eng.sc.pf_moe_offsets.as_ptr()
                                                                as *const i32,
                                                            eng.sc.pf_moe_idx.as_ptr()
                                                                as *const i32,
                                                            eng.sc.pf_moe_w.as_ptr() as *const f32,
                                                            dn_rot as *const c_void,
                                                            fv.exp_cb128k.as_ptr(),
                                                            eng.sc.moe_out.as_mut_ptr() as *mut f32,
                                                            st.skip_mask_dev.as_ptr() as *const u8,
                                                            meta.n_experts as i32,
                                                            s as *mut c_void,
                                                        ),
                                                        "fv51_moe_dn_wmma_masked",
                                                    )?;
                                                    let rc_j =
                                                        (eng.tki.tki_fv51_npu_moe_stream_join)(
                                                            npu.ctx,
                                                            s as *mut c_void,
                                                        );
                                                    if rc_j == 0 {
                                                        dn_npu_done = true;
                                                    } else if rc_j == -2 {
                                                        // NPU timed out/failed on this visit; re-zero
                                                        // moe_out and fall through seamlessly to GPU.
                                                        hip_ok(
                                                        hipMemsetAsync(
                                                            eng.sc.moe_out.as_mut_ptr(),
                                                            0,
                                                            bytes_td,
                                                            s,
                                                        ),
                                                        "re-zero moe_out after npu join fallback",
                                                    )?;
                                                    } else {
                                                        check_tki(rc_j, "fv51_npu_moe_dn_join")?;
                                                    }
                                                } else {
                                                    // Partial NPU scatters may have atomicAdd'd into moe_out;
                                                    // join stage_stream and re-zero before GPU fallback.
                                                    let _ = (eng.tki.tki_fv51_npu_moe_stream_join)(
                                                        npu.ctx,
                                                        s as *mut c_void,
                                                    );
                                                    hip_ok(
                                                        hipMemsetAsync(
                                                            eng.sc.moe_out.as_mut_ptr(),
                                                            0,
                                                            bytes_td,
                                                            s,
                                                        ),
                                                        "re-zero moe_out after npu fallback",
                                                    )?;
                                                }
                                            }
                                        }
                                    }
                                }
                                if !dn_npu_done {
                                    if n_tok >= 192 {
                                        check_tki(
                                            (eng.tki.tki_fv51_moe_dn_wmma)(
                                                fl.dn_pay_ptr(fv),
                                                fv.ptr(fl.moe_dn_al),
                                                fv.ptr(fl.moe_meta),
                                                eng.sc.pf_moe_offsets.as_ptr() as *const i32,
                                                eng.sc.pf_moe_idx.as_ptr() as *const i32,
                                                eng.sc.pf_moe_w.as_ptr() as *const f32,
                                                dn_rot as *const c_void,
                                                fv.exp_cb128k.as_ptr(),
                                                eng.sc.moe_out.as_mut_ptr() as *mut f32,
                                                meta.n_experts as i32,
                                                s as *mut c_void,
                                            ),
                                            "fv51_moe_dn_wmma",
                                        )?;
                                    } else if eng.fv51_moe_dp4a > 0 {
                                        let per_g64 = i32::from(eng.fv51_moe_dp4a == 2);
                                        let xi8 =
                                            eng.sc.fv51_x_i8.as_ref().unwrap().as_ptr() as *mut u32;
                                        let xsc =
                                            eng.sc.fv51_x_sc.as_ref().unwrap().as_ptr() as *mut f32;
                                        check_tki(
                                            (eng.tki.tki_fv51_quant_x_i8)(
                                                dn_rot as *const c_void,
                                                xi8,
                                                xsc,
                                                n_ids as i32,
                                                2,
                                                per_g64,
                                                s as *mut c_void,
                                            ),
                                            "fv51_quant_x_i8 dn_grouped",
                                        )?;
                                        check_tki(
                                            (eng.tki.tki_fv51_moe_dn_grouped_dp4a)(
                                                fl.dn_pay_ptr(fv),
                                                fv.ptr(fl.moe_dn_al),
                                                fv.ptr(fl.moe_meta),
                                                eng.sc.pf_moe_offsets.as_ptr() as *const i32,
                                                eng.sc.pf_moe_idx.as_ptr() as *const i32,
                                                eng.sc.pf_moe_w.as_ptr() as *const f32,
                                                xi8 as *const u32,
                                                xsc as *const f32,
                                                fv.exp_lut_i8.as_ptr(),
                                                eng.sc.moe_out.as_mut_ptr() as *mut f32,
                                                meta.n_experts as i32,
                                                per_g64,
                                                s as *mut c_void,
                                            ),
                                            "fv51_moe_dn_grouped_dp4a",
                                        )?;
                                    } else {
                                        check_tki(
                                            (eng.tki.tki_fv51_moe_dn_grouped)(
                                                fl.dn_pay_ptr(fv),
                                                fv.ptr(fl.moe_dn_al),
                                                fv.ptr(fl.moe_meta),
                                                eng.sc.pf_moe_offsets.as_ptr() as *const i32,
                                                eng.sc.pf_moe_idx.as_ptr() as *const i32,
                                                eng.sc.pf_moe_w.as_ptr() as *const f32,
                                                dn_rot as *const c_void,
                                                fv.exp_cb128k.as_ptr(),
                                                eng.sc.moe_out.as_mut_ptr() as *mut f32,
                                                meta.n_experts as i32,
                                                s as *mut c_void,
                                            ),
                                            "fv51_moe_dn_grouped",
                                        )?;
                                    }
                                }
                            } else if eng.fv51_moe_dp4a > 0 {
                                let per_g64 = i32::from(eng.fv51_moe_dp4a == 2);
                                let xi8 = eng.sc.fv51_x_i8.as_ref().unwrap().as_ptr() as *mut u32;
                                let xsc = eng.sc.fv51_x_sc.as_ref().unwrap().as_ptr() as *mut f32;
                                check_tki(
                                    (eng.tki.tki_fv51_quant_x_i8)(
                                        x_rot0,
                                        xi8,
                                        xsc,
                                        n_tok as i32,
                                        4,
                                        per_g64,
                                        s as *mut c_void,
                                    ),
                                    "fv51_quant_x_i8 gu",
                                )?;
                                check_tki(
                                    (eng.tki.tki_fv51_moe_gu_dp4a)(
                                        fl.gu_pay_ptr(fv),
                                        fv.ptr(fl.moe_gu_al),
                                        fv.ptr(fl.moe_meta),
                                        eng.sc.route_ids.as_ptr() as *const i32,
                                        xi8 as *const u32,
                                        xsc as *const f32,
                                        fv.exp_lut_i8.as_ptr(),
                                        eng.sc.moe_gu.as_mut_ptr() as *mut f32,
                                        n_tok as i32,
                                        meta.top_k as i32,
                                        per_g64,
                                        s as *mut c_void,
                                    ),
                                    "fv51_moe_gu_dp4a",
                                )?;
                                check_tki(
                                    (eng.tki.tki_fv51_moe_situ_r51)(
                                        eng.sc.moe_gu.as_ptr() as *const f32,
                                        fv.ptr(fl.sg_dn) as *const f32,
                                        fv.ptr(fl.q_dn) as *const f32,
                                        dn_rot,
                                        n_ids as i32,
                                        meta.situ_beta,
                                        meta.situ_lb,
                                        s as *mut c_void,
                                    ),
                                    "fv51_moe_situ_r51",
                                )?;
                                check_tki(
                                    (eng.tki.tki_fv51_quant_x_i8)(
                                        dn_rot as *const c_void,
                                        xi8,
                                        xsc,
                                        n_ids as i32,
                                        2,
                                        per_g64,
                                        s as *mut c_void,
                                    ),
                                    "fv51_quant_x_i8 dn",
                                )?;
                                check_tki(
                                    (eng.tki.tki_fv51_moe_dn_dp4a)(
                                        fl.dn_pay_ptr(fv),
                                        fv.ptr(fl.moe_dn_al),
                                        fv.ptr(fl.moe_meta),
                                        eng.sc.route_ids.as_ptr() as *const i32,
                                        xi8 as *const u32,
                                        xsc as *const f32,
                                        fv.exp_lut_i8.as_ptr(),
                                        eng.sc.moe_dn.as_mut_ptr() as *mut f32,
                                        n_ids as i32,
                                        per_g64,
                                        s as *mut c_void,
                                    ),
                                    "fv51_moe_dn_dp4a",
                                )?;
                                hip_ok(
                                    hipMemsetAsync(eng.sc.moe_out.as_mut_ptr(), 0, bytes_td, s),
                                    "zero moe_out fv51 dp4a",
                                )?;
                                let rc = (tk.tk_moe_combine_multi)(
                                    ctx,
                                    eng.sc.moe_dn.as_ptr() as *const f32,
                                    eng.sc.route_w.as_ptr() as *const f32,
                                    std::ptr::null(),
                                    eng.sc.moe_out.as_mut_ptr() as *mut f32,
                                    d as i64,
                                    meta.top_k as i32,
                                    n_tok as i32,
                                    s as tk_stream,
                                );
                                if rc != TK_OK {
                                    return Err(invalid(format!(
                                        "tk_moe_combine_multi fv51 dp4a failed: {rc}"
                                    )));
                                }
                            } else {
                                check_tki(
                                    (eng.tki.tki_fv51_moe_gu)(
                                        fl.gu_pay_ptr(fv),
                                        fv.ptr(fl.moe_gu_al),
                                        fv.ptr(fl.moe_meta),
                                        eng.sc.route_ids.as_ptr() as *const i32,
                                        x_rot0,
                                        fv.exp_cb128k.as_ptr(),
                                        eng.sc.moe_gu.as_mut_ptr() as *mut f32,
                                        n_tok as i32,
                                        meta.top_k as i32,
                                        s as *mut c_void,
                                    ),
                                    "fv51_moe_gu",
                                )?;
                                check_tki(
                                    (eng.tki.tki_fv51_moe_situ_r51)(
                                        eng.sc.moe_gu.as_ptr() as *const f32,
                                        fv.ptr(fl.sg_dn) as *const f32,
                                        fv.ptr(fl.q_dn) as *const f32,
                                        dn_rot,
                                        n_ids as i32,
                                        meta.situ_beta,
                                        meta.situ_lb,
                                        s as *mut c_void,
                                    ),
                                    "fv51_moe_situ_r51",
                                )?;
                                check_tki(
                                    (eng.tki.tki_fv51_moe_dn)(
                                        fl.dn_pay_ptr(fv),
                                        fv.ptr(fl.moe_dn_al),
                                        fv.ptr(fl.moe_meta),
                                        eng.sc.route_ids.as_ptr() as *const i32,
                                        dn_rot as *const c_void,
                                        fv.exp_cb128k.as_ptr(),
                                        eng.sc.moe_dn.as_mut_ptr() as *mut f32,
                                        n_ids as i32,
                                        s as *mut c_void,
                                    ),
                                    "fv51_moe_dn",
                                )?;
                                hip_ok(
                                    hipMemsetAsync(eng.sc.moe_out.as_mut_ptr(), 0, bytes_td, s),
                                    "zero moe_out fv51",
                                )?;
                                let rc = (tk.tk_moe_combine_multi)(
                                    ctx,
                                    eng.sc.moe_dn.as_ptr() as *const f32,
                                    eng.sc.route_w.as_ptr() as *const f32,
                                    std::ptr::null(),
                                    eng.sc.moe_out.as_mut_ptr() as *mut f32,
                                    d as i64,
                                    meta.top_k as i32,
                                    n_tok as i32,
                                    s as tk_stream,
                                );
                                if rc != TK_OK {
                                    return Err(invalid(format!(
                                        "tk_moe_combine_multi fv51 failed: {rc}"
                                    )));
                                }
                            }
                        }
                        Ok(())
                    })();
                    if sparse_pinned {
                        if let Some(ec) = eng.expert_cache.as_mut() {
                            ec.unpin_layer(2 * ip);
                            ec.unpin_layer(2 * ip + 1);
                        }
                    }
                    fv_res?;
                    if prof {
                        t_moe_nvfp4 += sync_ms(s, tp_moe);
                    }
                }
                Inkling2LayerProj::Gguf(gp) => {
                    let mut sparse_pinned_g = false;
                    if eng.guard_active {
                        if let (Some(guard_fn), Some(ec)) = (
                            eng.backend.lib().tk_expert_residency_guard,
                            eng.expert_cache.as_ref(),
                        ) {
                            if let Some(gp) = ec.guard_pair_ptrs(2 * ip, 2 * ip + 1) {
                                let rc = unsafe {
                                    guard_fn(
                                        eng.backend.raw_ctx(),
                                        eng.sc.route_ids.as_mut_ptr() as *mut i32,
                                        n_ids as i32,
                                        gp.resident_a,
                                        gp.resident_b,
                                        gp.n_experts,
                                        gp.fallback_ptr,
                                        gp.layer_id,
                                        gp.miss_count,
                                        gp.miss_pairs,
                                        gp.max_misses,
                                        s as tk_stream,
                                    )
                                };
                                if rc != TK_OK {
                                    return Err(invalid(format!(
                                        "tk_expert_residency_guard gguf failed: {rc}"
                                    )));
                                }
                            }
                        }
                    } else if let (Some(ec), Some(es)) =
                        (eng.expert_cache.as_mut(), eng.expert_source.as_mut())
                    {
                        if !ec.layer_all_resident(2 * ip) || !ec.layer_all_resident(2 * ip + 1) {
                            let mut h_ids = vec![0i32; n_ids];
                            unsafe {
                                hip_ok(
                                    hipMemcpyAsync(
                                        h_ids.as_mut_ptr() as *mut c_void,
                                        eng.sc.route_ids.as_ptr(),
                                        n_ids * 4,
                                        hipMemcpyDeviceToHost,
                                        s,
                                    ),
                                    "gguf sparse route_ids D2H",
                                )?;
                                hip_ok(hipStreamSynchronize(s), "gguf sparse route_ids sync")?;
                            }
                            h_ids.sort_unstable();
                            h_ids.dedup();
                            ec.pin_layer(2 * ip);
                            ec.pin_layer(2 * ip + 1);
                            sparse_pinned_g = true;
                            let r_gu = ec.ensure_experts(2 * ip, &h_ids, es);
                            let r_dn = r_gu.and_then(|_| ec.ensure_experts(2 * ip + 1, &h_ids, es));
                            if let Err(err) = r_dn {
                                ec.unpin_layer(2 * ip);
                                ec.unpin_layer(2 * ip + 1);
                                return Err(invalid(err));
                            }
                        }
                    }
                    let gg_res: Result<()> = (|| {
                        let use_grouped_gpu = n_tok >= 2
                            && (gp.exp_gu.qtype == QuantType::NVFP4
                                || (gp.exp_gu.qtype == QuantType::Q8_0
                                    && gp.exp_dn.qtype == QuantType::Q8_0));

                        if use_grouped_gpu {
                            let is_nvfp4 = gp.exp_gu.qtype == QuantType::NVFP4;
                            let wmma_bit: i32 = if n_tok >= 32 { 2 } else { 0 };
                            let gu_scale_ptr = gp
                                .exp_gu_scale
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32);
                            let dn_scale_ptr = gp
                                .exp_dn_scale
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32);
                            unsafe {
                                check_tki(
                                    (eng.tki.tki_moe_group_tokens)(
                                        eng.sc.route_ids.as_ptr() as *const i32,
                                        eng.sc.route_w.as_ptr() as *const f32,
                                        eng.sc.pf_moe_offsets.as_mut_ptr() as *mut i32,
                                        eng.sc.pf_moe_idx.as_mut_ptr() as *mut i32,
                                        eng.sc.pf_moe_w.as_mut_ptr() as *mut f32,
                                        n_tok as i32,
                                        meta.top_k as i32,
                                        meta.n_experts as i32,
                                        s as *mut c_void,
                                    ),
                                    "moe_group_tokens",
                                )?;
                                if is_nvfp4 {
                                    check_tki(
                                        (eng.tki.tki_nvfp4_grouped_mm)(
                                            gp.exp_gu.ptr(),
                                            gp.exp_gu.expert_bytes,
                                            gu_scale_ptr,
                                            eng.sc.pf_moe_offsets.as_ptr() as *const i32,
                                            eng.sc.pf_moe_idx.as_ptr() as *const i32,
                                            std::ptr::null(),
                                            eng.sc.mlp_in.as_ptr() as *const f32,
                                            eng.sc.moe_gu.as_mut_ptr() as *mut f32,
                                            meta.n_experts as i32,
                                            d as i32,
                                            (2 * meta.inter) as i32,
                                            1 | wmma_bit,
                                            s as *mut c_void,
                                        ),
                                        "nvfp4_grouped_mm gu",
                                    )?;
                                } else {
                                    check_tki(
                                        (eng.tki.tki_q8_0_grouped_mm)(
                                            gp.exp_gu.ptr(),
                                            gp.exp_gu.expert_bytes,
                                            eng.sc.pf_moe_offsets.as_ptr() as *const i32,
                                            eng.sc.pf_moe_idx.as_ptr() as *const i32,
                                            std::ptr::null(),
                                            eng.sc.mlp_in.as_ptr() as *const f32,
                                            eng.sc.moe_gu.as_mut_ptr() as *mut f32,
                                            meta.n_experts as i32,
                                            d as i32,
                                            (2 * meta.inter) as i32,
                                            1 | wmma_bit,
                                            s as *mut c_void,
                                        ),
                                        "q8_0_grouped_mm gu",
                                    )?;
                                }
                                check_tki(
                                    (eng.tki.tki_situ_concat)(
                                        eng.sc.moe_gu.as_ptr() as *const f32,
                                        eng.sc.moe_act.as_mut_ptr() as *mut f32,
                                        n_ids as i32,
                                        meta.inter as i32,
                                        meta.situ_beta,
                                        meta.situ_lb,
                                        s as *mut c_void,
                                    ),
                                    "situ_concat grouped",
                                )?;
                                hip_ok(
                                    hipMemsetAsync(eng.sc.moe_out.as_mut_ptr(), 0, bytes_td, s),
                                    "zero moe_out grouped",
                                )?;
                                if is_nvfp4 {
                                    check_tki(
                                        (eng.tki.tki_nvfp4_grouped_mm)(
                                            gp.exp_dn.ptr(),
                                            gp.exp_dn.expert_bytes,
                                            dn_scale_ptr,
                                            eng.sc.pf_moe_offsets.as_ptr() as *const i32,
                                            eng.sc.pf_moe_idx.as_ptr() as *const i32,
                                            eng.sc.pf_moe_w.as_ptr() as *const f32,
                                            eng.sc.moe_act.as_ptr() as *const f32,
                                            eng.sc.moe_out.as_mut_ptr() as *mut f32,
                                            meta.n_experts as i32,
                                            meta.inter as i32,
                                            d as i32,
                                            wmma_bit,
                                            s as *mut c_void,
                                        ),
                                        "nvfp4_grouped_mm dn",
                                    )?;
                                } else {
                                    check_tki(
                                        (eng.tki.tki_q8_0_grouped_mm)(
                                            gp.exp_dn.ptr(),
                                            gp.exp_dn.expert_bytes,
                                            eng.sc.pf_moe_offsets.as_ptr() as *const i32,
                                            eng.sc.pf_moe_idx.as_ptr() as *const i32,
                                            eng.sc.pf_moe_w.as_ptr() as *const f32,
                                            eng.sc.moe_act.as_ptr() as *const f32,
                                            eng.sc.moe_out.as_mut_ptr() as *mut f32,
                                            meta.n_experts as i32,
                                            meta.inter as i32,
                                            d as i32,
                                            wmma_bit,
                                            s as *mut c_void,
                                        ),
                                        "q8_0_grouped_mm dn",
                                    )?;
                                }
                            }
                        } else {
                            let gu_scale_ptr = gp
                                .exp_gu_scale
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32);
                            let dn_scale_ptr = gp
                                .exp_dn_scale
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32);

                            if gp.exp_gu.qtype == QuantType::NVFP4 {
                                unsafe {
                                    check_tki(
                                        (eng.tki.tki_nvfp4_mmvq_ids)(
                                            gp.exp_gu.ptr(),
                                            gp.exp_gu.expert_bytes,
                                            gu_scale_ptr,
                                            eng.sc.route_ids.as_ptr() as *const i32,
                                            n_ids as i32,
                                            meta.top_k as i32,
                                            eng.sc.mlp_in.as_ptr() as *const f32,
                                            0,
                                            eng.sc.moe_gu.as_mut_ptr() as *mut f32,
                                            d as i32,
                                            (2 * meta.inter) as i32,
                                            s as *mut c_void,
                                        ),
                                        "nvfp4_mmvq_ids gu",
                                    )?;
                                }
                            } else {
                                let qt = quant_type_to_tk(gp.exp_gu.qtype);
                                let q8_row_bytes = (d / 32) * 36;
                                unsafe {
                                    (tk.tk_quantize_q8_1)(
                                        ctx,
                                        eng.sc.mlp_in.as_ptr() as *const f32,
                                        eng.sc.xq.as_mut_ptr(),
                                        d as i32,
                                        n_tok as i32,
                                        s as tk_stream,
                                    );
                                    // tk_mmvq_ids with x_per_id=false broadcasts x[0] across all n_ids;
                                    // dispatch per token so each token's top_k experts read its own x[t].
                                    for t in 0..n_tok {
                                        let rc = (tk.tk_mmvq_ids)(
                                            ctx,
                                            qt,
                                            gp.exp_gu.ptr(),
                                            gp.exp_gu.expert_bytes,
                                            (eng.sc.route_ids.as_ptr() as *const i32)
                                                .add(t * meta.top_k),
                                            meta.top_k as i32,
                                            (eng.sc.xq.as_ptr() as *const u8).add(t * q8_row_bytes)
                                                as *const c_void,
                                            false,
                                            (eng.sc.moe_gu.as_mut_ptr() as *mut f32)
                                                .add(t * meta.top_k * 2 * meta.inter),
                                            d as i32,
                                            (2 * meta.inter) as i32,
                                            std::ptr::null(),
                                            std::ptr::null_mut(),
                                            s as tk_stream,
                                        );
                                        if rc != TK_OK {
                                            return Err(invalid(format!(
                                                "tk_mmvq_ids gu failed: {rc}"
                                            )));
                                        }
                                    }
                                }
                            }

                            unsafe {
                                check_tki(
                                    (eng.tki.tki_situ_concat)(
                                        eng.sc.moe_gu.as_ptr() as *const f32,
                                        eng.sc.moe_act.as_mut_ptr() as *mut f32,
                                        n_ids as i32,
                                        meta.inter as i32,
                                        meta.situ_beta,
                                        meta.situ_lb,
                                        s as *mut c_void,
                                    ),
                                    "situ_concat",
                                )?;
                            }

                            if gp.exp_dn.qtype == QuantType::NVFP4 {
                                unsafe {
                                    check_tki(
                                        (eng.tki.tki_nvfp4_mmvq_ids)(
                                            gp.exp_dn.ptr(),
                                            gp.exp_dn.expert_bytes,
                                            dn_scale_ptr,
                                            eng.sc.route_ids.as_ptr() as *const i32,
                                            n_ids as i32,
                                            1,
                                            eng.sc.moe_act.as_ptr() as *const f32,
                                            1,
                                            eng.sc.moe_dn.as_mut_ptr() as *mut f32,
                                            meta.inter as i32,
                                            d as i32,
                                            s as *mut c_void,
                                        ),
                                        "nvfp4_mmvq_ids dn",
                                    )?;
                                }
                            } else {
                                let qt = quant_type_to_tk(gp.exp_dn.qtype);
                                unsafe {
                                    (tk.tk_quantize_q8_1)(
                                        ctx,
                                        eng.sc.moe_act.as_ptr() as *const f32,
                                        eng.sc.xq.as_mut_ptr(),
                                        meta.inter as i32,
                                        n_ids as i32,
                                        s as tk_stream,
                                    );
                                    let rc = (tk.tk_mmvq_ids)(
                                        ctx,
                                        qt,
                                        gp.exp_dn.ptr(),
                                        gp.exp_dn.expert_bytes,
                                        eng.sc.route_ids.as_ptr() as *const i32,
                                        n_ids as i32,
                                        eng.sc.xq.as_ptr(),
                                        true,
                                        eng.sc.moe_dn.as_mut_ptr() as *mut f32,
                                        meta.inter as i32,
                                        d as i32,
                                        std::ptr::null(),
                                        std::ptr::null_mut(),
                                        s as tk_stream,
                                    );
                                    if rc != TK_OK {
                                        return Err(invalid(format!(
                                            "tk_mmvq_ids dn failed: {rc}"
                                        )));
                                    }
                                }
                            }

                            // Weighted combine: moe_out[t] = sum_k route_w[t, k] * moe_dn[t*top_k + k]
                            unsafe {
                                hip_ok(
                                    hipMemsetAsync(eng.sc.moe_out.as_mut_ptr(), 0, bytes_td, s),
                                    "zero moe_out",
                                )?;
                                let rc = (tk.tk_moe_combine_multi)(
                                    ctx,
                                    eng.sc.moe_dn.as_ptr() as *const f32,
                                    eng.sc.route_w.as_ptr() as *const f32,
                                    std::ptr::null(),
                                    eng.sc.moe_out.as_mut_ptr() as *mut f32,
                                    d as i64,
                                    meta.top_k as i32,
                                    n_tok as i32,
                                    s as tk_stream,
                                );
                                if rc != TK_OK {
                                    return Err(invalid(format!(
                                        "tk_moe_combine_multi failed: {rc}"
                                    )));
                                }
                            }
                        }
                        Ok(())
                    })();
                    if sparse_pinned_g {
                        if let Some(ec) = eng.expert_cache.as_mut() {
                            ec.unpin_layer(2 * ip);
                            ec.unpin_layer(2 * ip + 1);
                        }
                    }
                    gg_res?;

                    if prof {
                        if gp.exp_gu.qtype == QuantType::NVFP4 {
                            t_moe_nvfp4 += sync_ms(s, tp_moe);
                        } else {
                            t_moe_q8 += sync_ms(s, tp_moe);
                        }
                    }
                }
            }
            let tp_msc = Instant::now();
            // Fused Post-MLP ShortConv-4 + residual add (L2-resident for n_tok <= 16; 40-CU tki_add for prefill).
            if let Some((pslot, _)) = prefill_seq {
                let m_tr = if all_logits {
                    unsafe {
                        (eng.sc.sc_m_trace.as_mut_ptr() as *mut f32)
                            .add(v_idx * MAX_VERIFY_TOKENS * 3 * d)
                    }
                } else {
                    std::ptr::null_mut()
                };
                if tree_mode {
                    unsafe {
                        check_tki(
                            (eng.tki.tki_sconv4_tree_trace_add)(
                                eng.sc.moe_out.as_ptr() as *const f32,
                                layer.mlp_sconv.as_ptr() as *const f32,
                                std::ptr::null(),
                                eng.sessions[pslot].sc_mlp_hist[v_idx].as_ptr() as *const f32,
                                m_tr,
                                eng.sc.cur.as_mut_ptr() as *mut f32,
                                eng.sc.tree_lags_dev.as_ptr() as *const i32,
                                n_tok as i32,
                                d as i32,
                                0,
                                s as *mut c_void,
                            ),
                            "sconv4_tree_add mlp",
                        )?;
                    }
                } else if n_tok <= 16 {
                    unsafe {
                        check_tki(
                            (eng.tki.tki_sconv4_seq_trace_add)(
                                eng.sc.moe_out.as_ptr() as *const f32,
                                layer.mlp_sconv.as_ptr() as *const f32,
                                std::ptr::null(),
                                eng.sessions[pslot].sc_mlp_hist[v_idx].as_ptr() as *mut f32,
                                m_tr,
                                eng.sc.cur.as_mut_ptr() as *mut f32,
                                n_tok as i32,
                                d as i32,
                                0,
                                s as *mut c_void,
                            ),
                            "sconv4_seq_add mlp",
                        )?;
                    }
                } else {
                    unsafe {
                        check_tki(
                            (eng.tki.tki_sconv4_seq_trace)(
                                eng.sc.moe_out.as_ptr() as *const f32,
                                layer.mlp_sconv.as_ptr() as *const f32,
                                std::ptr::null(),
                                eng.sessions[pslot].sc_mlp_hist[v_idx].as_ptr() as *mut f32,
                                m_tr,
                                eng.sc.in_tmp.as_mut_ptr() as *mut f32,
                                n_tok as i32,
                                d as i32,
                                0,
                                s as *mut c_void,
                            ),
                            "sconv4_seq mlp pf",
                        )?;
                        check_tki(
                            (eng.tki.tki_add)(
                                eng.sc.cur.as_ptr() as *const f32,
                                eng.sc.in_tmp.as_ptr() as *const f32,
                                eng.sc.cur.as_mut_ptr() as *mut f32,
                                (n_tok * d) as i32,
                                s as *mut c_void,
                            ),
                            "cur += m_sconv pf",
                        )?;
                    }
                }
            } else {
                unsafe {
                    let m_ptrs =
                        (eng.sc.sc_m_ptrs_all.as_ptr() as *const *mut f32).add(v_idx * n_tok);
                    check_tki(
                        (eng.tki.tki_sconv4_step_slots_add)(
                            eng.sc.moe_out.as_ptr() as *const f32,
                            layer.mlp_sconv.as_ptr() as *const f32,
                            std::ptr::null(),
                            m_ptrs,
                            eng.sc.cur.as_mut_ptr() as *mut f32,
                            n_tok as i32,
                            d as i32,
                            0,
                            s as *mut c_void,
                        ),
                        "sconv4_step_add mlp",
                    )?;
                }
            }
            if prof {
                t_mlp_sconv += sync_ms(s, tp_msc);
            }
            Ok(())
        };

        // 2a. Prelude: physical layers 0..core_start
        for ip in 0..meta.core_start {
            run_one_visit(self, ip, visit, false, &mut active_blocks)?;
            if let Some(cb) = on_visit.as_deref_mut() {
                cb(visit);
            }
            if let Some(ctx) = yield_ctx.as_deref_mut() {
                self.run_visit_yield(ctx, visit, n_tok, false, false, &active_blocks)?;
            }
            visit += 1;
        }

        // 2b. Looped Core: physical layers core_start..core_end x num_passes
        let bytes_td = n_tok * d * 4;
        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    self.sc.prelude.as_mut_ptr(),
                    self.sc.cur.as_ptr(),
                    bytes_td,
                    hipMemcpyDeviceToDevice,
                    s,
                ),
                "save prelude",
            )?;
        }
        prelude_blocks.clone_from(&active_blocks);

        for p_idx in 0..meta.num_passes {
            if p_idx > 0 {
                // bank = blocks[prelude_blocks.len() + 1 ..] (1 block for core_len=12, block_size=6)
                let bank_idx = active_blocks[prelude_blocks.len() + 1];
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            self.sc.bank_b.as_mut_ptr(),
                            self.sc.blocks[bank_idx].as_ptr(),
                            bytes_td,
                            hipMemcpyDeviceToDevice,
                            s,
                        ),
                        "save bank_b",
                    )?;
                    hip_ok(
                        hipMemcpyAsync(
                            self.sc.bank_out.as_mut_ptr(),
                            self.sc.cur.as_ptr(),
                            bytes_td,
                            hipMemcpyDeviceToDevice,
                            s,
                        ),
                        "save bank_out",
                    )?;
                    hip_ok(
                        hipMemcpyAsync(
                            self.sc.cur.as_mut_ptr(),
                            self.sc.prelude.as_ptr(),
                            bytes_td,
                            hipMemcpyDeviceToDevice,
                            s,
                        ),
                        "restore prelude",
                    )?;
                }
                active_blocks.clone_from(&prelude_blocks);
            }
            for ip in meta.core_start..meta.core_end {
                if p_idx > 0 {
                    let mut bank_bp = TkiBlockPtrs12::default();
                    bank_bp.p[0] = self.sc.bank_b.as_ptr() as *const f32;
                    let mq = self.weights.layers[ip]
                        .loop_msg_query
                        .as_ref()
                        .unwrap()
                        .as_ptr() as *const f32;
                    unsafe {
                        check_tki(
                            (self.tki.tki_attn_res_mix_multi)(
                                bank_bp,
                                1,
                                self.sc.bank_out.as_ptr() as *const f32,
                                mq,
                                self.sc.msgs.as_mut_ptr() as *mut f32,
                                n_tok as i32,
                                4,
                                d as i32,
                                meta.rms_eps,
                                s as *mut c_void,
                            ),
                            "cross-pass msgs",
                        )?;
                    }
                }
                run_one_visit(self, ip, visit, p_idx > 0, &mut active_blocks)?;
                if let Some(cb) = on_visit.as_deref_mut() {
                    cb(visit);
                }
                if let Some(ctx) = yield_ctx.as_deref_mut() {
                    self.run_visit_yield(ctx, visit, n_tok, true, p_idx > 0, &active_blocks)?;
                }
                visit += 1;
            }
            // Capture FEAG3M01 core_exit_post_l17 taps [17, 29, 41] after each core pass (HIP-graph safe).
            if self.dspark.as_ref().is_some_and(Inkling2Drafter::is_feag3) && p_idx < 3 {
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            self.sc.taps[p_idx].as_mut_ptr(),
                            self.sc.cur.as_ptr(),
                            bytes_td,
                            hipMemcpyDeviceToDevice,
                            s,
                        ),
                        "capture feag3 tap",
                    )?;
                }
            }
        }

        // 2c. Coda: physical layers core_end..n_phys
        for ip in meta.core_end..meta.n_phys {
            run_one_visit(self, ip, visit, false, &mut active_blocks)?;
            if let Some(cb) = on_visit.as_deref_mut() {
                cb(visit);
            }
            if let Some(ctx) = yield_ctx.as_deref_mut() {
                self.run_visit_yield(ctx, visit, n_tok, true, true, &active_blocks)?;
            }
            visit += 1;
        }

        // 3. Output AttnRes + output_norm + unembed + softcap(30.0)
        if want_logits || self.dspark.is_some() {
            let bp = make_bp(&active_blocks, &self.sc);
            unsafe {
                check_tki(
                    (self.tki.tki_attn_res_mix_norm)(
                        bp,
                        active_blocks.len() as i32,
                        self.sc.cur.as_ptr() as *const f32,
                        self.weights.output_res_query.as_ptr() as *const f32,
                        self.weights.output_norm.as_ptr() as *const f32,
                        self.sc.mlp_in.as_mut_ptr() as *mut f32,
                        n_tok as i32,
                        d as i32,
                        meta.rms_eps,
                        s as *mut c_void,
                    ),
                    "output attn_res_mix_norm",
                )?;
                if self.dspark.is_some() {
                    hip_ok(
                        hipMemcpyAsync(
                            self.sc.taps[3].as_mut_ptr(),
                            self.sc.mlp_in.as_ptr(),
                            n_tok * d * 4,
                            hipMemcpyDeviceToDevice,
                            s,
                        ),
                        "capture dspark tap[3]",
                    )?;
                }
            }
            if want_logits {
                let (h_ptr, n_logit_rows) = if prefill_seq.is_some() && !all_logits {
                    // Only compute logits for the final token of the prefill chunk!
                    let last_ptr =
                        unsafe { (self.sc.mlp_in.as_ptr() as *const f32).add((n_tok - 1) * d) };
                    (last_ptr, 1usize)
                } else {
                    (self.sc.mlp_in.as_ptr() as *const f32, n_tok)
                };
                let tp_lm = Instant::now();
                match &self.weights.vocab {
                    Inkling2VocabWeights::Gguf { output, .. } => {
                        self.project_q(
                            output,
                            h_ptr,
                            self.sc.logits.as_mut_ptr() as *mut f32,
                            n_logit_rows,
                        )?;
                    }
                    Inkling2VocabWeights::Fv51(fv) => {
                        let x_rot0 = self.sc.fv51_x_rot.as_ref().unwrap().as_ptr() as *mut c_void;
                        let perm = fv.head_perm.as_ptr() as *const u32;
                        let logits = self.sc.logits.as_mut_ptr() as *mut f32;
                        let v_u = meta.vocab_unpadded as i32;
                        let v_p = meta.vocab_padded as i32;
                        let nr = n_logit_rows as i32;
                        unsafe {
                            check_tki(
                                (self.tki.tki_fv51_r51_2304)(
                                    h_ptr,
                                    fv.ptr(fv.head_sg) as *const f32,
                                    fv.ptr(fv.head_q9) as *const f32,
                                    x_rot0,
                                    std::ptr::null(),
                                    std::ptr::null_mut(),
                                    nr,
                                    s as *mut c_void,
                                ),
                                "fv51_r51_2304 head",
                            )?;
                            check_tki(
                                (self.tki.tki_fv51_lmhead_t0)(
                                    fv.ptr(fv.head_t0_w),
                                    h_ptr,
                                    perm,
                                    (fv.head_n4 + fv.head_n3 + fv.head_nt) as i32,
                                    logits,
                                    nr,
                                    fv.head_n0 as i32,
                                    v_u,
                                    v_p,
                                    s as *mut c_void,
                                ),
                                "fv51_lmhead_t0",
                            )?;
                            check_tki(
                                (self.tki.tki_fv51_nf4_g128)(
                                    fv.ptr(fv.head_t1_pay),
                                    fv.ptr(fv.head_t1_sc),
                                    x_rot0 as *const c_void,
                                    logits,
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    perm,
                                    0,
                                    nr,
                                    d as i32,
                                    fv.head_n4 as i32,
                                    v_p,
                                    s as *mut c_void,
                                ),
                                "fv51_lmhead_t1",
                            )?;
                            check_tki(
                                (self.tki.tki_fv51_nf3_g128)(
                                    fv.ptr(fv.head_t2_pay),
                                    fv.ptr(fv.head_t2_sc),
                                    x_rot0 as *const c_void,
                                    perm,
                                    fv.head_n4 as i32,
                                    logits,
                                    nr,
                                    d as i32,
                                    fv.head_n3 as i32,
                                    v_p,
                                    s as *mut c_void,
                                ),
                                "fv51_lmhead_t2",
                            )?;
                            check_tki(
                                (self.tki.tki_fv51_lmhead_t3_trellis)(
                                    fv.ptr(fv.head_t3_pay),
                                    fv.ptr(fv.head_t3_al),
                                    x_rot0 as *const c_void,
                                    fv.vocab_cb128k.as_ptr(),
                                    perm,
                                    (fv.head_n4 + fv.head_n3) as i32,
                                    logits,
                                    nr,
                                    fv.head_nt as i32,
                                    v_p,
                                    s as *mut c_void,
                                ),
                                "fv51_lmhead_t3",
                            )?;
                        }
                    }
                }
                if meta.logit_softcap > 0.0 {
                    unsafe {
                        check_tki(
                            (self.tki.tki_softcap)(
                                self.sc.logits.as_mut_ptr() as *mut f32,
                                (n_logit_rows * meta.vocab_padded) as i32,
                                meta.logit_softcap,
                                s as *mut c_void,
                            ),
                            "logit softcap",
                        )?;
                    }
                }
                if prof {
                    t_lmhead += sync_ms(s, tp_lm);
                }
            }
        }

        if prof {
            let sum = t_attn_res
                + t_qkv
                + t_sconv_qkvr
                + t_attn
                + t_wo
                + t_mlp_prep
                + t_moe_nvfp4
                + t_moe_q8
                + t_mlp_sconv
                + t_lmhead;
            eprintln!(
                "PROF n_tok={n_tok:4}: total={sum:7.1}ms | res+lc={t_attn_res:6.1} qkv={t_qkv:6.1} sc+qkvr={t_sconv_qkvr:6.1} attn={t_attn:6.1} wo+sc={t_wo:6.1} mlp_prep={t_mlp_prep:6.1} moe_fp4={t_moe_nvfp4:6.1} moe_q8={t_moe_q8:6.1} mlp_sc={t_mlp_sconv:6.1} lmhead={t_lmhead:5.1}"
            );
        }

        Ok(())
    }
}

#[cfg(test)]
mod session_payload_tests {
    use super::*;

    fn parked_state() -> Inkling2ParkedState {
        Inkling2ParkedState {
            n_seen: 3,
            kv_format: TKI_KV_F16,
            kv: ParkedKvBuffers {
                k_swa: vec![vec![1, 2, 3]],
                v_swa: vec![vec![4, 5]],
                k_glob: Vec::new(),
                v_glob: Vec::new(),
                ks_glob: Vec::new(),
                vs_glob: Vec::new(),
            },
            sc_k_hist: vec![vec![6, 7, 8, 9]],
            sc_v_hist: Vec::new(),
            sc_attn_hist: Vec::new(),
            sc_mlp_hist: Vec::new(),
        }
    }

    #[test]
    fn payload_roundtrip_and_trailing_data_rejection() {
        let tokens = vec![10, 11, 12];
        let state = parked_state();
        let raw = encode_session_payload(&tokens, &state);
        let (decoded_tokens, decoded) = decode_session_payload(&raw).unwrap();
        assert_eq!(decoded_tokens, tokens);
        assert_eq!(decoded.n_seen, state.n_seen);
        assert_eq!(decoded.kv_format, state.kv_format);
        assert_eq!(decoded.kv.k_swa, state.kv.k_swa);
        assert_eq!(decoded.kv.v_swa, state.kv.v_swa);
        assert_eq!(decoded.sc_k_hist, state.sc_k_hist);

        let mut with_trailing = raw;
        with_trailing.push(0);
        assert!(decode_session_payload(&with_trailing).is_err());
    }
}
