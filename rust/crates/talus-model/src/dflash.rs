//! Generic, engine-agnostic DFlash2 block-diffusion speculative drafter runtime.
//!
//! Designed to be shared across all Talus engines (`nemochonk`, `qwen4exp`, `qwen35`, `laguna`,
//! `mimo`, and future architectures) with zero cross-engine `.so` dependencies: every GPU kernel
//! (`tk_q36_dflash_*`, `tk_q36_embed_rows`, `tk_mmvq`, `tk_quantize_q8_1`) is dynamically loaded
//! from `libtalus_kernels_common.so`.
//!
//! Supports the full `general.architecture = "dflash"` (`MODEL_ARCH.DFLASH`) GGUF contract:
//! - Arbitrary `d_model`, `d_ff`, `n_heads`, `n_kv` (including non-power-of-two GQA such as `24:8`),
//!   `head_dim = 128`, `block_size` (`8` or `16`), `causal` (`true` or `false`).
//! - Dynamic depthwise conv kernel sizes `2` and `4` (`dflash.conv_kernel_size`).
//! - Top-16 and top-32 low-rank bilinear candidate selector chains (`dflash.selector_top_k`).
//! - Per-layer NoPE (`dflash.no_rope_layers`) and sliding-window patterns
//!   (`dflash.attention.sliding_window_pattern`).
//! - Fast 2-bit Q2 shortlist head + exact target-head rescore (`Q8_0` / `Q6_K`), tiled Q4_K / Q6_K
//!   multi-output GEMVs, FP16 WMMA prefill KV injection, and per-slot captured HIP graphs.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;

use hip_sys::{
    hipFree, hipFreeHost, hipGraphDestroy, hipGraphExecDestroy, hipGraphExec_t,
    hipGraphInstantiate, hipGraphLaunch, hipGraph_t, hipHostMalloc, hipMalloc, hipMemcpyAsync,
    hipMemcpyDeviceToDevice, hipMemcpyDeviceToHost, hipMemcpyHostToDevice, hipMemsetAsync,
    hipStreamBeginCapture, hipStreamCaptureMode, hipStreamEndCapture, hipStreamSynchronize,
    hipStream_t, hipSuccess,
};
use talus_core_api::{CoreError, Result};
use talus_gguf::{GgufFile, GgufValue};

use crate::qwen35::ffi::{GgufFileExt, TensorInfoExt};
use crate::qwen35::weights::qtype_row_bytes;

pub const DFLASH_TAPS: usize = 5;
pub const DFLASH_LAYERS: usize = 5;
pub const DFLASH_MAX_BATCH: usize = 4;
pub const DFLASH_SPEC_Q_STRIDE: usize = 128;
const DFLASH_VER_TAP_CAP: usize = 32;
const DFLASH_MAX_DRAFT_ROWS: usize = 32;
const DFKV_MAGIC: &[u8; 4] = b"DFKV";
pub const DFKV_HEADER_BYTES: usize = 24;

/// Binary header for serialized per-slot DFlash2 FP16 K/V ring snapshots (`DFKV`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingBlobHeader {
    pub n_layers: usize,
    pub kv_width: usize,
    pub start_pos: i64,
    pub rows: usize,
}

pub fn encode_ring_header(hdr: RingBlobHeader) -> [u8; DFKV_HEADER_BYTES] {
    let mut out = [0u8; DFKV_HEADER_BYTES];
    out[0..4].copy_from_slice(DFKV_MAGIC);
    out[4..6].copy_from_slice(&(hdr.n_layers as u16).to_le_bytes());
    out[6..8].copy_from_slice(&(hdr.kv_width as u16).to_le_bytes());
    out[8..16].copy_from_slice(&hdr.start_pos.to_le_bytes());
    out[16..24].copy_from_slice(&(hdr.rows as u64).to_le_bytes());
    out
}

pub fn parse_ring_header(data: &[u8]) -> Option<RingBlobHeader> {
    if data.len() < DFKV_HEADER_BYTES || &data[0..4] != DFKV_MAGIC {
        return None;
    }
    let n_layers = u16::from_le_bytes([data[4], data[5]]) as usize;
    let kv_width = u16::from_le_bytes([data[6], data[7]]) as usize;
    let start_pos = i64::from_le_bytes(data[8..16].try_into().ok()?);
    let rows = u64::from_le_bytes(data[16..24].try_into().ok()?) as usize;
    if n_layers == 0 || kv_width == 0 || start_pos < 0 || rows == 0 {
        return None;
    }
    let plane_bytes = rows.checked_mul(kv_width)?.checked_mul(2)?;
    let expected = DFKV_HEADER_BYTES.checked_add(plane_bytes.checked_mul(2 * n_layers)?)?;
    if data.len() != expected {
        return None;
    }
    Some(RingBlobHeader {
        n_layers,
        kv_width,
        start_pos,
        rows,
    })
}

/// Per-slot request passed to [`DFlashEngine::draft_batch`].
#[derive(Debug, Clone, Copy)]
pub struct DFlashBatchReq {
    pub slot: usize,
    pub anchor: i32,
    pub pos: usize,
    pub max_drafts: usize,
}

/// Which drafter serves a decode round.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DrafterMode {
    /// MTP sidecar only (default when no DFlash2 GGUF is configured).
    #[default]
    MtpOnly,
    /// DFlash2 only.
    DFlashOnly,
    /// Hybrid: solo turns use DFlash2, multi-slot batches use MTP (or DFlash2 up to batch cap).
    Hybrid,
}

impl DrafterMode {
    pub fn describe(self) -> &'static str {
        match self {
            DrafterMode::MtpOnly => "mtp-only",
            DrafterMode::DFlashOnly => "dflash-only",
            DrafterMode::Hybrid => "hybrid (solo -> DFlash2; batch -> MTP)",
        }
    }

    pub fn uses_dflash(self) -> bool {
        !matches!(self, DrafterMode::MtpOnly)
    }
}

/// Parsed `MODEL_ARCH.DFLASH` GGUF metadata contract.
#[derive(Debug, Clone)]
pub struct DFlashMeta {
    pub block_count: usize,
    pub d_model: i32,
    pub d_ff: i32,
    pub n_heads: i32,
    pub n_kv: i32,
    pub head_dim: i32,
    pub block_size: i32,
    pub conv_kernel: i32,
    pub conv_group: i32,
    pub selector_rank: i32,
    pub selector_top_k: i32,
    pub target_layers: Vec<i64>,
    pub tap_mode: String,
    pub no_rope_layers: Vec<i64>,
    pub no_rope_mask: u32,
    pub sliding_window: i32,
    pub sliding_window_pattern: Vec<i32>,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub causal: bool,
    pub mask_token_id: i32,
    pub n_vocab: i32,
}

impl DFlashMeta {
    /// Returns the effective attention window for drafter layer `l`, honoring
    /// `dflash.attention.sliding_window_pattern` (`0` = full ring).
    #[inline]
    pub fn layer_window(&self, layer: usize, ring_len: i32) -> i32 {
        let use_swa = self.sliding_window_pattern.get(layer).copied().unwrap_or(1) != 0;
        if use_swa && self.sliding_window > 0 {
            self.sliding_window.min(ring_len)
        } else {
            ring_len
        }
    }

    /// Returns `0.0` for NoPE drafter layers, else `self.rope_theta`.
    #[inline]
    pub fn layer_rope_theta(&self, layer: usize) -> f32 {
        if (self.no_rope_mask & (1u32 << layer)) != 0 {
            0.0
        } else {
            self.rope_theta
        }
    }
}

/// Optional compact vocabulary shortlist for fast `q2_head` drafting.
///
/// Scores `[0..prefix_rows)` plus optional trailing special tokens
/// `[n_vocab - tail_rows .. n_vocab)` in `gemv_q2_head_sub` / `top32_batched_sub`
/// with zero extra VRAM (reads directly from the existing `q2_head` weight table).
/// Per-slot automatic fallback (`DFlashEngine::observe_tokens`) transparently switches
/// any slot that encounters an out-of-shortlist token back to the full vocabulary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DFlashShortlist {
    /// Leading vocabulary rows `[0..prefix_rows)` (multiple of 16; `0` disables shortlist).
    pub prefix_rows: i32,
    /// Optional trailing special-token rows `[n_vocab - tail_rows .. n_vocab)` (multiple of 16).
    pub tail_rows: i32,
}

impl DFlashShortlist {
    /// Parse `TALUS_DFLASH_SHORTLIST` (integer `prefix_rows`, `0` disables) over defaults.
    pub fn from_env(default_prefix: i32, default_tail: i32, n_vocab: i32) -> Self {
        let prefix = match std::env::var("TALUS_DFLASH_SHORTLIST") {
            Ok(v) => v.trim().parse::<i32>().unwrap_or(default_prefix),
            Err(_) => default_prefix,
        };
        Self {
            prefix_rows: prefix,
            tail_rows: default_tail,
        }
        .sanitized(n_vocab)
    }

    /// Align bounds to 16-row `q2_head` blocks and disable if ineffective for `n_vocab`.
    pub fn sanitized(self, n_vocab: i32) -> Self {
        if self.prefix_rows <= 0 || n_vocab <= 0 {
            return Self::default();
        }
        let prefix = (self.prefix_rows & !15).min(n_vocab);
        let mut tail = if self.tail_rows > 0 {
            (self.tail_rows + 15) & !15
        } else {
            0
        };
        if tail > 0 && (n_vocab & 15) != 0 {
            // Tail block delta must be a multiple of 16 rows for `k_gemv_q2_head_wmma`.
            tail = 0;
        }
        if prefix <= 0 || prefix + tail >= n_vocab {
            return Self::default();
        }
        Self {
            prefix_rows: prefix,
            tail_rows: tail,
        }
    }

    #[inline]
    pub fn is_active(self, n_vocab: i32) -> bool {
        let s = self.sanitized(n_vocab);
        s.prefix_rows > 0 && s.prefix_rows + s.tail_rows < n_vocab
    }

    /// Returns `(nv_eff, prefix_arg, tail_delta)` for `gemv_q2_head_sub` / `top*_batched_sub`.
    #[inline]
    pub fn kernel_params(self, n_vocab: i32) -> (i32, i32, i32) {
        let s = self.sanitized(n_vocab);
        if s.prefix_rows <= 0 {
            return (n_vocab, 0, 0);
        }
        let nv_eff = s.prefix_rows + s.tail_rows;
        if s.tail_rows > 0 {
            (nv_eff, s.prefix_rows, n_vocab - nv_eff)
        } else {
            (nv_eff, 0, 0)
        }
    }

    /// True if token `tok` is covered by the shortlist `[0..prefix_rows) U [n_vocab - tail_rows..n_vocab)`.
    #[inline]
    pub fn contains(self, tok: i32, n_vocab: i32) -> bool {
        if tok < 0 || tok >= n_vocab {
            return true;
        }
        if self.prefix_rows <= 0 {
            return true;
        }
        tok < self.prefix_rows || (self.tail_rows > 0 && tok >= n_vocab - self.tail_rows)
    }
}

/// Build a generic ASCII + special-token shortlist map (`Vec<i32>`) from any GGUF tokenizer.
///
/// Works across arbitrary vocabulary layouts (including Tekken/Mistral tokenizers like NemoChonk
/// where English/code BPE tokens are interleaved with non-ASCII scripts across the entire vocab):
/// includes all special/control/byte tokens (`token_type != 1` or single-byte tokens) plus
/// pure-ASCII BPE pieces (printable ASCII + GPT-2/Tekken space/newline/tab markers `Ġ`/`Ċ`/`ĉ`/`č`
/// and SentencePiece `▁`) in merge-rank order, capped to `max_tokens` (aligned to 64).
///
/// Honors `TALUS_DFLASH_SHORTLIST` (`0` disables; integer overrides `default_max`).
pub fn build_ascii_shortlist_from_gguf(gguf_path: &Path, default_max: usize) -> Option<Vec<i32>> {
    let max_tokens: usize = match std::env::var("TALUS_DFLASH_SHORTLIST") {
        Ok(v) => v.trim().parse::<usize>().unwrap_or(default_max),
        Err(_) => default_max,
    };
    if max_tokens < 64 {
        return None;
    }
    let f = GgufFile::open(gguf_path).ok()?;
    let Some(GgufValue::Array(toks)) = f.metadata().get("tokenizer.ggml.tokens") else {
        return None;
    };
    let nv = toks.len();
    if nv <= max_tokens {
        return None;
    }
    let tok_types: Option<&[GgufValue]> = match f.metadata().get("tokenizer.ggml.token_type") {
        Some(GgufValue::Array(a)) if a.len() == nv => Some(a.as_slice()),
        _ => None,
    };
    let is_ascii_piece = |s: &str| -> bool {
        if s.is_empty() {
            return true;
        }
        s.chars().all(|ch| {
            let o = ch as u32;
            o < 128 || matches!(o, 0x0120 | 0x010A | 0x0109 | 0x010D | 0x2581)
        })
    };

    // Pass 1: always include every special/control/byte token (`token_type != 1`), regardless of ID.
    let mut selected = vec![false; nv];
    let mut ids: Vec<i32> = Vec::with_capacity(max_tokens.min(nv));
    if let Some(tt) = tok_types {
        for (i, v) in tt.iter().enumerate() {
            let t = match v {
                GgufValue::I32(x) => *x,
                GgufValue::U32(x) => *x as i32,
                GgufValue::I64(x) => *x as i32,
                GgufValue::U64(x) => *x as i32,
                GgufValue::U8(x) => *x as i32,
                _ => 1,
            };
            if t != 1 {
                selected[i] = true;
                ids.push(i as i32);
            }
        }
    }
    // Pass 2: fill remaining budget in vocabulary merge-rank order with single-byte and pure-ASCII pieces.
    for (i, v) in toks.iter().enumerate() {
        if ids.len() >= max_tokens {
            break;
        }
        if selected[i] {
            continue;
        }
        let keep = match v {
            GgufValue::String(s) => is_ascii_piece(s) || (s.chars().count() == 1 && (i < 2048)),
            _ => false,
        };
        if keep {
            selected[i] = true;
            ids.push(i as i32);
        }
    }
    let aligned = ids.len() & !63;
    if aligned < 64 || aligned >= nv {
        return None;
    }
    ids.truncate(aligned);
    ids.sort_unstable();
    Some(ids)
}

/// Engine-agnostic description of the target model's device embedding table and LM head.
#[derive(Debug, Clone)]
pub struct DFlashTargetHead {
    pub embed_ptr: *const c_void,
    /// GGML type ID of `embed_ptr` (`8` = Q8_0, `14` = Q6_K, `12` = Q4_K, `2` = Q4_0, `30` = BF16, `1` = F16, `0` = F32).
    pub embed_qtype: i32,
    pub embed_row_bytes: usize,
    pub lm_head_ptr: *const c_void,
    /// GGML type ID of `lm_head_ptr` (`8` = Q8_0, `14` = Q6_K, `12` = Q4_K, `2` = Q4_0).
    pub lm_head_qtype: i32,
    pub n_vocab: i32,
    /// Optional contiguous prefix+tail shortlist bounds for `q2_head` (zero extra VRAM).
    pub shortlist: DFlashShortlist,
    /// Optional arbitrary token-ID shortlist map (aligned to 64, e.g. from [`build_ascii_shortlist_from_gguf`]).
    /// When provided, takes precedence over `shortlist` and packs a compact mapped `q2_head_short`.
    pub shortlist_map: Option<Vec<i32>>,
}

/// Draft output returned by `DFlashEngine::draft_solo`.
///
/// When drafted with `tau > 0.0`, `cand` and `q` hold the full top-`topk` candidate IDs and
/// normalized proposal probabilities per draft step (`step * topk + c`), enabling exact
/// speculative rejection sampling via [`Self::q_prob`] / [`talus_spec::decide_sparse_row`].
#[derive(Debug, Clone, Default)]
pub struct DFlashDraftOut {
    pub tokens: Vec<i32>,
    pub scores: Vec<f32>,
    /// Row-major `[tokens.len(), topk]` candidate token IDs (empty when `tau == 0.0`).
    pub cand: Vec<i32>,
    /// Row-major `[tokens.len(), topk]` proposal probabilities `q_i(cand[i, c])` (empty when `tau == 0.0`).
    pub q: Vec<f32>,
    pub topk: usize,
    pub stochastic: bool,
}

impl DFlashDraftOut {
    /// Proposal probability `q_step(tok)` for exact speculative rejection sampling.
    ///
    /// Sums across duplicate candidate entries if present and returns `0.0` outside the
    /// top-`topk` support (matching `qwen35::DFlash::q_host`).
    #[inline]
    pub fn q_prob(&self, step: usize, tok: i32) -> f64 {
        if !self.stochastic || self.topk == 0 {
            return 0.0;
        }
        let off = step * self.topk;
        if off + self.topk > self.cand.len() || off + self.topk > self.q.len() {
            return 0.0;
        }
        let mut sum = 0.0f64;
        for c in 0..self.topk {
            if self.cand[off + c] == tok {
                sum += self.q[off + c] as f64;
            }
        }
        sum
    }

    /// True if full proposal distributions `q_i` are populated (stochastic `tau > 0.0` draft).
    #[inline]
    pub fn has_q(&self) -> bool {
        self.stochastic && self.topk > 0 && !self.q.is_empty()
    }

    /// Truncates the drafted chain and parallel candidate/`q` rows to at most `n` tokens.
    pub fn truncate(&mut self, n: usize) {
        self.tokens.truncate(n);
        self.scores.truncate(n);
        if self.topk > 0 && !self.cand.is_empty() {
            self.cand.truncate(n * self.topk);
            self.q.truncate(n * self.topk);
        }
    }

    /// Packs stochastic top-`k` candidate IDs and proposal probabilities into the 128-`i32`
    /// (`DFLASH_SPEC_Q_STRIDE`) row layout consumed by `sample_tokens_spec`:
    /// `[0..k] = cand IDs`, `[k] = -1` sentinel (when `k < 64`), `[64..64+k] = q.to_bits() as i32`.
    /// Returns the number of rows written.
    pub fn write_q_stride_rows(&self, dst: &mut [i32]) -> usize {
        if !self.has_q() {
            return 0;
        }
        let k = self.topk.min(64);
        let max_rows = (dst.len() / DFLASH_SPEC_Q_STRIDE).min(self.tokens.len());
        for i in 0..max_rows {
            let src_off = i * self.topk;
            if src_off + k > self.cand.len() || src_off + k > self.q.len() {
                return i;
            }
            let row = &mut dst[i * DFLASH_SPEC_Q_STRIDE..(i + 1) * DFLASH_SPEC_Q_STRIDE];
            for j in 0..k {
                row[j] = self.cand[src_off + j];
                row[64 + j] = self.q[src_off + j].to_bits() as i32;
            }
            if k < 64 {
                row[k] = -1;
            }
        }
        max_rows
    }

    /// Reusable EV-optimal verify-width selector maximizing `E[tokens] / (t_base_ms + dt_ms * k)`.
    ///
    /// `score_exp` adjusts per-step acceptance calibration from `score[i] = max_j q_i(j)`:
    /// use `1.0` for greedy (`tau == 0.0`) and `< 1.0` (e.g. `0.5`) for stochastic `q_i` drafts
    /// where `sum_j min(p_j, q_j) >= max_j q_j`.
    pub fn select_ev_optimal(&self, t_base_ms: f32, dt_ms: f32, score_exp: f32) -> usize {
        if self.tokens.is_empty() {
            return 0;
        }
        let map_p = |sc: f32| -> f32 {
            let p = sc.clamp(0.0, 1.0);
            if (score_exp - 1.0).abs() < 1e-4 {
                p
            } else {
                p.powf(score_exp)
            }
        };
        let mut best_k = 1usize;
        let mut best_tps =
            (1.0f32 + map_p(self.scores.first().copied().unwrap_or(0.0))) / (t_base_ms + dt_ms);
        let mut cum_p = 1.0f32;
        let mut exp_tok = 1.0f32;
        for (i, &sc) in self.scores.iter().enumerate() {
            cum_p *= map_p(sc);
            exp_tok += cum_p;
            let k = i + 1;
            let tps = exp_tok / (t_base_ms + dt_ms * (k as f32));
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        best_k
    }
}

fn meta_i64(f: &GgufFile, k: &str, def: i64) -> i64 {
    match f.metadata().get(k) {
        Some(GgufValue::I64(v)) => *v,
        Some(GgufValue::U64(v)) => *v as i64,
        Some(GgufValue::I32(v)) => *v as i64,
        Some(GgufValue::U32(v)) => *v as i64,
        Some(GgufValue::I16(v)) => *v as i64,
        Some(GgufValue::U16(v)) => *v as i64,
        Some(GgufValue::I8(v)) => *v as i64,
        Some(GgufValue::U8(v)) => *v as i64,
        _ => def,
    }
}

fn meta_f32(f: &GgufFile, k: &str, def: f32) -> f32 {
    match f.metadata().get(k) {
        Some(GgufValue::F32(v)) => *v,
        Some(GgufValue::F64(v)) => *v as f32,
        _ => def,
    }
}

fn meta_bool(f: &GgufFile, k: &str, def: bool) -> bool {
    match f.metadata().get(k) {
        Some(GgufValue::Bool(v)) => *v,
        Some(GgufValue::I32(v)) => *v != 0,
        Some(GgufValue::U32(v)) => *v != 0,
        Some(GgufValue::I64(v)) => *v != 0,
        Some(GgufValue::U64(v)) => *v != 0,
        Some(GgufValue::U8(v)) => *v != 0,
        _ => def,
    }
}

fn meta_i64_array(f: &GgufFile, k: &str) -> Vec<i64> {
    match f.metadata().get(k) {
        Some(GgufValue::Array(items)) => items
            .iter()
            .map(|v| match v {
                GgufValue::I64(x) => *x,
                GgufValue::U64(x) => *x as i64,
                GgufValue::I32(x) => *x as i64,
                GgufValue::U32(x) => *x as i64,
                GgufValue::I16(x) => *x as i64,
                GgufValue::U16(x) => *x as i64,
                GgufValue::I8(x) => *x as i64,
                GgufValue::U8(x) => *x as i64,
                GgufValue::Bool(x) => i64::from(*x),
                _ => 0,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// Compute the proposal sampling temperature `tau` for DFlash2 given the target request's
/// sampling temperature.
///
/// Honors `TALUS_DFLASH_TAU_SCALE` (default `1.0` for causal drafters, `0.0` greedy 1-hot for
/// non-causal block-diffusion drafters where the target distribution is sharper than the
/// drafter's `q_i`). Speculative rejection sampling via [`talus_spec::decide_sparse_row`] is
/// mathematically exact for any `tau >= 0`.
pub fn effective_draft_tau(target_temp: f32, causal: bool) -> f32 {
    if target_temp <= 0.0 {
        return 0.0;
    }
    let default_scale = if causal { 1.0f32 } else { 0.0f32 };
    let scale = std::env::var("TALUS_DFLASH_TAU_SCALE")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .unwrap_or(default_scale)
        .max(0.0);
    target_temp * scale
}

/// Parse `--dflash` / `--dflash-gguf` and `--drafter auto|mtp|dflash` from CLI arguments
/// plus optional engine env var (`env_dflash_key`) and `STRATA_DRAFTER`.
pub fn parse_drafter_cli<S: AsRef<str>>(
    argv: &[S],
    env_dflash_key: &str,
) -> std::result::Result<(Option<String>, DrafterMode), String> {
    let mut has_mtp = false;
    let mut no_mtp = false;
    let mut dflash_path: Option<String> = None;
    let mut drafter_override: Option<String> = None;
    let mut i = 1usize;
    while i < argv.len() {
        let a = argv[i].as_ref();
        match a {
            "--no-mtp" => {
                no_mtp = true;
                i += 1;
            }
            "--mtp" | "--mtp-gguf" | "--mtp-n" if i + 1 < argv.len() => {
                let v = argv[i + 1].as_ref().trim();
                if !v.is_empty() && v != "0" {
                    has_mtp = true;
                }
                i += 2;
            }
            "--dflash" | "--dflash-gguf" if i + 1 < argv.len() => {
                let p = argv[i + 1].as_ref().trim();
                if !p.is_empty() {
                    dflash_path = Some(p.to_string());
                }
                i += 2;
            }
            "--drafter" if i + 1 < argv.len() => {
                let v = argv[i + 1].as_ref().trim().to_ascii_lowercase();
                if !matches!(v.as_str(), "auto" | "mtp" | "dflash") {
                    return Err(format!(
                        "dflash: --drafter must be one of auto, mtp, dflash (got {:?})",
                        argv[i + 1].as_ref()
                    ));
                }
                drafter_override = Some(v);
                i += 2;
            }
            _ => i += 1,
        }
    }
    if no_mtp {
        has_mtp = false;
    }
    if dflash_path.is_none() && !env_dflash_key.is_empty() {
        dflash_path = std::env::var(env_dflash_key)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
    }
    if drafter_override.is_none() {
        if let Ok(v) = std::env::var("STRATA_DRAFTER") {
            let low = v.trim().to_ascii_lowercase();
            if matches!(low.as_str(), "auto" | "mtp" | "dflash") {
                drafter_override = Some(low);
            }
        }
    }
    let mode = match drafter_override.as_deref() {
        Some("mtp") => DrafterMode::MtpOnly,
        Some("dflash") if dflash_path.is_some() => DrafterMode::DFlashOnly,
        Some("dflash") => {
            return Err(format!(
                "dflash: --drafter dflash requires --dflash <path> (or {env_dflash_key})"
            ));
        }
        _ => match (has_mtp, dflash_path.is_some()) {
            (true, true) => DrafterMode::Hybrid,
            (false, true) => DrafterMode::DFlashOnly,
            _ => DrafterMode::MtpOnly,
        },
    };
    Ok((
        if mode == DrafterMode::MtpOnly {
            None
        } else {
            dflash_path
        },
        mode,
    ))
}

/// Read and validate the `MODEL_ARCH.DFLASH` metadata contract from a GGUF file.
pub fn load_dflash_meta(path: &Path) -> Result<DFlashMeta> {
    let f = GgufFile::open(path).map_err(|e| CoreError::InvalidArgument {
        reason: format!("dflash: open {}: {e}", path.display()),
    })?;
    if f.arch() != Some("dflash") {
        return Err(CoreError::InvalidArgument {
            reason: format!(
                "dflash: {}: unexpected GGUF arch {:?}, want \"dflash\"",
                path.display(),
                f.arch()
            ),
        });
    }
    let block_count = meta_i64(&f, "dflash.block_count", 0) as usize;
    let target_layers = meta_i64_array(&f, "dflash.target_layers");
    if block_count == 0 || target_layers.is_empty() {
        return Err(CoreError::InvalidArgument {
            reason: format!(
                "dflash: {}: invalid block_count={block_count} or target_layers={target_layers:?}",
                path.display()
            ),
        });
    }
    let no_rope_layers = meta_i64_array(&f, "dflash.no_rope_layers");
    let mut no_rope_mask = 0u32;
    for &l in &no_rope_layers {
        if (0..32).contains(&l) {
            no_rope_mask |= 1u32 << (l as u32);
        }
    }
    let sliding_window_pattern: Vec<i32> =
        meta_i64_array(&f, "dflash.attention.sliding_window_pattern")
            .into_iter()
            .map(|v| v as i32)
            .collect();
    let tap_mode = match f.metadata().get("dflash.tap_mode") {
        Some(GgufValue::String(s)) => s.clone(),
        _ => match f.metadata().get("dflash.target_feature") {
            Some(GgufValue::String(s)) => s.clone(),
            _ => "hc_mixed".to_string(),
        },
    };
    let n_vocab = f
        .tensor("selector_predecessor.weight")
        .map(|ti| ti.dims[1] as i32)
        .unwrap_or_else(|| {
            meta_i64(&f, "dflash.vocab_size", 0).max(meta_i64(&f, "nemochonk.vocab_size", 0)) as i32
        });
    Ok(DFlashMeta {
        block_count,
        d_model: meta_i64(&f, "dflash.embedding_length", 0) as i32,
        d_ff: meta_i64(&f, "dflash.feed_forward_length", 0) as i32,
        n_heads: meta_i64(&f, "dflash.attention.head_count", 0) as i32,
        n_kv: meta_i64(&f, "dflash.attention.head_count_kv", 0) as i32,
        head_dim: meta_i64(&f, "dflash.attention.key_length", 128) as i32,
        block_size: meta_i64(&f, "dflash.block_size", 8) as i32,
        conv_kernel: meta_i64(&f, "dflash.conv_kernel_size", 2) as i32,
        conv_group: meta_i64(&f, "dflash.conv_group_size", 16) as i32,
        selector_rank: meta_i64(&f, "dflash.selector_rank", 256) as i32,
        selector_top_k: meta_i64(&f, "dflash.selector_top_k", 16) as i32,
        target_layers,
        tap_mode,
        no_rope_layers,
        no_rope_mask,
        sliding_window: meta_i64(&f, "dflash.attention.sliding_window", 2048) as i32,
        sliding_window_pattern,
        rope_theta: meta_f32(&f, "dflash.rope.freq_base", 1e7),
        rms_eps: meta_f32(&f, "dflash.attention.layer_norm_rms_epsilon", 1e-6),
        causal: meta_bool(&f, "dflash.attention.causal", true),
        mask_token_id: meta_i64(&f, "tokenizer.ggml.mask_token_id", 248077) as i32,
        n_vocab,
    })
}

// ---- Dynamic FFI bindings to `libtalus_kernels_common.so` ----

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name).map_err(|_| CoreError::InvalidArgument {
        reason: format!("dflash: invalid symbol name {name}"),
    })?;
    let p = dlsym(handle, cname.as_ptr());
    if p.is_null() {
        return Err(CoreError::KernelError {
            code: -1,
            message: format!("dflash: missing symbol {name} in libtalus_kernels_common.so"),
        });
    }
    Ok(std::mem::transmute_copy(&p))
}

fn discover_common_lib() -> Result<(*mut c_void, PathBuf)> {
    // If an engine kernel library (split `libtalus_kernels_common.so` via DT_NEEDED or monolithic
    // `libtalus_kernels.so`) was already loaded with RTLD_GLOBAL, reuse the process symbol table.
    if unsafe { load_sym::<*mut c_void>(ptr::null_mut(), "tk_q36_dflash_rms_rows_q8").is_ok() }
        && unsafe { load_sym::<*mut c_void>(ptr::null_mut(), "tk_ctx_create").is_ok() }
    {
        return Ok((ptr::null_mut(), PathBuf::from("<RTLD_DEFAULT>")));
    }
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("TALUS_KERNELS_COMMON_LIB") {
        let p = p.trim();
        if !p.is_empty() {
            cands.push(PathBuf::from(p));
        }
    }
    if let Ok(dir) = std::env::var("TALUS_KERNELS_PREBUILT") {
        let dir = dir.trim();
        if !dir.is_empty() {
            cands.push(PathBuf::from(dir).join("libtalus_kernels_common.so"));
            cands.push(PathBuf::from(dir).join("libtalus_kernels.so"));
        }
    }
    if let Ok(p) = std::env::var("TALUS_KERNELS_LIB") {
        let path = PathBuf::from(p.trim());
        if let Some(dir) = path.parent() {
            cands.push(dir.join("libtalus_kernels_common.so"));
            if let Some(root) = dir.parent() {
                cands.push(root.join("build/libtalus_kernels_common.so"));
            }
        }
        cands.push(path);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            cands.push(dir.join("libtalus_kernels_common.so"));
            if let Some(p2) = dir
                .parent()
                .and_then(|d| d.parent())
                .and_then(|d| d.parent())
            {
                cands.push(p2.join("build/libtalus_kernels_common.so"));
            }
        }
    }
    cands.push(PathBuf::from("build/libtalus_kernels_common.so"));
    cands.push(PathBuf::from("/usr/local/lib/libtalus_kernels_common.so"));
    cands.push(PathBuf::from("libtalus_kernels_common.so"));

    let mut last_err = String::new();
    for cand in cands {
        let Ok(cpath) = CString::new(cand.to_string_lossy().as_bytes()) else {
            continue;
        };
        let h = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
        if !h.is_null() {
            return Ok((h, cand));
        }
        let err = unsafe { dlerror() };
        if !err.is_null() {
            last_err = unsafe { CStr::from_ptr(err) }
                .to_string_lossy()
                .into_owned();
        }
    }
    Err(CoreError::KernelError {
        code: -1,
        message: format!("dflash: cannot load libtalus_kernels_common.so ({last_err})"),
    })
}

type FnCtxCreate = unsafe extern "C" fn(i32, *const c_void, *mut *mut c_void) -> i32;
type FnCtxDestroy = unsafe extern "C" fn(*mut c_void);
type FnMmvq = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *const c_void,
    *const c_void,
    *mut f32,
    i32,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnQuantQ8 =
    unsafe extern "C" fn(*mut c_void, *const f32, *mut c_void, i32, i32, *mut c_void) -> i32;
type FnEmbedRows = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *const c_void,
    usize,
    *const i32,
    i64,
    i64,
    *mut f32,
    *mut c_void,
) -> i32;
type FnRmsRowsQ8 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *mut f32,
    *mut c_void,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
type FnDynConvKQ8 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnConvAddNormKQ8 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *const f32,
    *mut f32,
    *const f32,
    *mut f32,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
type FnQkNormRope = unsafe extern "C" fn(
    *mut c_void,
    *mut f32,
    *const f32,
    i32,
    i32,
    i32,
    *const i32,
    f32,
    f32,
    *mut c_void,
) -> i32;
type FnKvStoreF16 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    *const i32,
    i32,
    *mut c_void,
) -> i32;
type FnAttnScratchRows = unsafe extern "C" fn(i32, i32, i32, i32) -> usize;
type FnBlockAttnF16Q8 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const c_void,
    *const c_void,
    *const i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    f32,
    i32,
    *mut f32,
    *mut f32,
    *mut c_void,
    *mut c_void,
) -> i32;
type FnSwigluQ8 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *const f32,
    *mut f32,
    *mut c_void,
    i64,
    *mut c_void,
) -> i32;
type FnBlockTokens =
    unsafe extern "C" fn(*mut c_void, *const i32, *mut i32, i32, i32, *mut c_void) -> i32;
type FnSetI32 = unsafe extern "C" fn(*mut c_void, *mut i32, i32, *mut c_void) -> i32;
type FnSelectChainQ = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const f32,
    *const f32,
    *const c_void,
    *const c_void,
    *const i32,
    *mut i32,
    *mut f32,
    *mut f32,
    *const f32,
    *const u32,
    *const u32,
    i32,
    *mut c_void,
) -> i32;
type FnSelectTree = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    *const f32,
    *const f32,
    *const c_void,
    *const c_void,
    *const i32,
    *mut i32,
    *mut i32,
    *mut f32,
    *mut i32,
    i32,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
type FnDequantF16 =
    unsafe extern "C" fn(*mut c_void, *const c_void, *mut u16, i32, i32, *mut c_void) -> i32;
type FnGemmF16 = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    *mut u16,
    *const u16,
    *mut f32,
    i32,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
type FnQuantHeadQ2 = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    i32,
    *mut c_void,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnQuantHeadQ2Map = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    i32,
    *const i32,
    *mut c_void,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnGemvQ2HeadSub = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnTopKBatchedSub = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    i32,
    i32,
    i32,
    *const i32,
    *const c_void,
    i32,
    *const c_void,
    i32,
    *mut i32,
    *mut f32,
    *mut f32,
    *mut i32,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnPackTile16 =
    unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void, i32, i32, *mut c_void) -> i32;
type FnGemvTiledMulti = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    *const *const c_void,
    *const *mut f32,
    *const i32,
    *const c_void,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnQuantTaps5Q8 =
    unsafe extern "C" fn(*mut c_void, *const *const f32, *mut c_void, i32, i32, *mut c_void) -> i32;
type FnInjectKvScatterEx = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *const *mut f32,
    *const *const f32,
    *const *const f32,
    *const *mut c_void,
    *const *mut c_void,
    i32,
    i32,
    i32,
    *const i32,
    i32,
    f32,
    f32,
    u32,
    *mut c_void,
) -> i32;

struct DfCommonFfi {
    ctx_create: FnCtxCreate,
    ctx_destroy: FnCtxDestroy,
    mmvq: FnMmvq,
    quantize_q8_1: FnQuantQ8,
    embed_rows: FnEmbedRows,
    rms_rows_q8: FnRmsRowsQ8,
    dyn_conv_k_q8: FnDynConvKQ8,
    conv_add_norm_k_q8: FnConvAddNormKQ8,
    qk_norm_rope: FnQkNormRope,
    kv_store_f16: FnKvStoreF16,
    attn_scratch_rows: FnAttnScratchRows,
    block_attn_f16_q8: FnBlockAttnF16Q8,
    swiglu_q8: FnSwigluQ8,
    block_tokens: FnBlockTokens,
    set_i32: FnSetI32,
    select_chain16_q: FnSelectChainQ,
    select_chain32_q: FnSelectChainQ,
    select_tree16: FnSelectTree,
    select_tree32: FnSelectTree,
    dequant_q4k_f16: FnDequantF16,
    dequant_q6k_f16: FnDequantF16,
    gemm_f16: FnGemmF16,
    quant_head_q2: FnQuantHeadQ2,
    quant_head_q2_map: FnQuantHeadQ2Map,
    gemv_q2_head_sub: FnGemvQ2HeadSub,
    top16_batched_sub: FnTopKBatchedSub,
    top32_batched_sub: FnTopKBatchedSub,
    pack_q4k_tile16: FnPackTile16,
    pack_q6k_tile16: FnPackTile16,
    gemv_tiled_multi: FnGemvTiledMulti,
    quant_taps5_q8: FnQuantTaps5Q8,
    inject_kv_scatter_f16_ex: FnInjectKvScatterEx,
}

impl DfCommonFfi {
    unsafe fn load(h: *mut c_void) -> Result<Self> {
        Ok(Self {
            ctx_create: load_sym(h, "tk_ctx_create")?,
            ctx_destroy: load_sym(h, "tk_ctx_destroy")?,
            mmvq: load_sym(h, "tk_mmvq")?,
            quantize_q8_1: load_sym(h, "tk_quantize_q8_1")?,
            embed_rows: load_sym(h, "tk_q36_embed_rows")?,
            rms_rows_q8: load_sym(h, "tk_q36_dflash_rms_rows_q8")?,
            dyn_conv_k_q8: load_sym(h, "tk_q36_dflash_dyn_conv_k_q8")?,
            conv_add_norm_k_q8: load_sym(h, "tk_q36_dflash_conv_add_norm_k_q8")?,
            qk_norm_rope: load_sym(h, "tk_q36_dflash_qk_norm_rope")?,
            kv_store_f16: load_sym(h, "tk_q36_dflash_kv_store_f16")?,
            attn_scratch_rows: load_sym(h, "tk_q36_dflash_attn_scratch_floats_rows")?,
            block_attn_f16_q8: load_sym(h, "tk_q36_dflash_block_attn_f16_q8")?,
            swiglu_q8: load_sym(h, "tk_q36_dflash_swiglu_q8")?,
            block_tokens: load_sym(h, "tk_q36_dflash_block_tokens")?,
            set_i32: load_sym(h, "tk_q36_dflash_set_i32")?,
            select_chain16_q: load_sym(h, "tk_q36_dflash_select_chain_q")?,
            select_chain32_q: load_sym(h, "tk_q36_dflash_select_chain32_q")?,
            select_tree16: load_sym(h, "tk_q36_dflash_select_tree16")?,
            select_tree32: load_sym(h, "tk_q36_dflash_select_tree32")?,
            dequant_q4k_f16: load_sym(h, "tk_q36_dflash_dequant_q4k_f16")?,
            dequant_q6k_f16: load_sym(h, "tk_q36_dflash_dequant_q6k_f16")?,
            gemm_f16: load_sym(h, "tk_q36_dflash_gemm_f16")?,
            quant_head_q2: load_sym(h, "tk_q36_dflash_quant_head_q2")?,
            quant_head_q2_map: load_sym(h, "tk_q36_dflash_quant_head_q2_map")?,
            gemv_q2_head_sub: load_sym(h, "tk_q36_dflash_gemv_q2_head_sub")?,
            top16_batched_sub: load_sym(h, "tk_q36_dflash_top16_batched_sub")?,
            top32_batched_sub: load_sym(h, "tk_q36_dflash_top32_batched_sub")?,
            pack_q4k_tile16: load_sym(h, "tk_q36_dflash_pack_q4k_tile16")?,
            pack_q6k_tile16: load_sym(h, "tk_q36_dflash_pack_q6k_tile16")?,
            gemv_tiled_multi: load_sym(h, "tk_q36_dflash_gemv_tiled_multi")?,
            quant_taps5_q8: load_sym(h, "tk_q36_dflash_quant_taps5_q8")?,
            inject_kv_scatter_f16_ex: load_sym(h, "tk_q36_dflash_inject_kv_scatter_f16_ex")?,
        })
    }
}

#[derive(Default)]
struct AllocLedger {
    dev: Vec<(*mut c_void, usize)>,
    host: Vec<(*mut c_void, usize)>,
}

impl AllocLedger {
    fn alloc_dev(&mut self, bytes: usize) -> Result<*mut u8> {
        let mut p: *mut c_void = ptr::null_mut();
        let rc = unsafe { hipMalloc(&mut p, bytes.max(16)) };
        if rc != hipSuccess || p.is_null() {
            return Err(CoreError::KernelError {
                code: rc.0 as i32,
                message: format!("dflash: hipMalloc({bytes}) failed ({rc:?})"),
            });
        }
        self.dev.push((p, bytes));
        Ok(p.cast::<u8>())
    }

    fn alloc_host(&mut self, bytes: usize) -> Result<*mut u8> {
        let mut p: *mut c_void = ptr::null_mut();
        let rc = unsafe { hipHostMalloc(&mut p, bytes.max(16), 0) };
        if rc != hipSuccess || p.is_null() {
            return Err(CoreError::KernelError {
                code: rc.0 as i32,
                message: format!("dflash: hipHostMalloc({bytes}) failed ({rc:?})"),
            });
        }
        self.host.push((p, bytes));
        Ok(p.cast::<u8>())
    }

    fn upload_bytes(&mut self, data: &[u8], stream: hipStream_t) -> Result<*mut u8> {
        let dst = self.alloc_dev(data.len())?;
        let rc = unsafe {
            hipMemcpyAsync(
                dst.cast::<c_void>(),
                data.as_ptr().cast::<c_void>(),
                data.len(),
                hipMemcpyHostToDevice,
                stream,
            )
        };
        if rc != hipSuccess {
            return Err(CoreError::KernelError {
                code: rc.0 as i32,
                message: format!(
                    "dflash: hipMemcpyAsync H2D {} B failed ({rc:?})",
                    data.len()
                ),
            });
        }
        Ok(dst)
    }

    fn total_dev_bytes(&self) -> u64 {
        self.dev.iter().map(|&(_, b)| b as u64).sum()
    }
}

impl Drop for AllocLedger {
    fn drop(&mut self) {
        for (p, _) in self.dev.drain(..) {
            if !p.is_null() {
                unsafe {
                    let _ = hipFree(p);
                }
            }
        }
        for (p, _) in self.host.drain(..) {
            if !p.is_null() {
                unsafe {
                    let _ = hipFreeHost(p);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct DfMat {
    d: *mut u8,
    d_tiled: *mut u8,
    qtype: i32,
    n_in: i32,
    n_out: i32,
}

#[derive(Clone, Copy)]
struct DfLayer {
    norm_q: *mut f32,
    norm_ffn: *mut f32,
    q_norm: *mut f32,
    k_norm: *mut f32,
    conv_base: *mut f32,
    ffn_conv_base: *mut f32,
    w_dyn: DfMat,
    w_ffn_dyn: DfMat,
    wq: DfMat,
    wk: DfMat,
    wv: DfMat,
    wo: DfMat,
    wgate: DfMat,
    wup: DfMat,
    wdown: DfMat,
    wk_f16: *mut u16,
    wv_f16: *mut u16,
}

/// 14-bin online acceptance calibration + long-run rate width selector for DFlash2.
///
/// Sampled requests enforce a strict stopping rule (no lookahead past a rejected width) so the
/// target output distribution remains exact. Reusable across engines (`qwen4exp`, `nemochonk`).
#[derive(Clone, Debug)]
pub struct Dflash2Policy {
    seen: [f64; 14],
    hit: [f64; 14],
    pub sampled: bool,
    rate_tok_per_ms: f64,
    last_scores: [f32; 16],
    last_n: usize,
    last_b16: bool,
}

impl Dflash2Policy {
    const GREEDY_PRIOR: [f64; 14] = [
        0.05, 0.08, 0.08, 0.21, 0.26, 0.35, 0.46, 0.55, 0.66, 0.80, 0.84, 0.92, 0.97, 0.994,
    ];
    const SAMPLED_PRIOR: [f64; 14] = [
        0.03, 0.03, 0.03, 0.08, 0.18, 0.27, 0.30, 0.34, 0.34, 0.34, 0.45, 0.55, 0.65, 0.79,
    ];
    const VERIFY_ONE_MS: [f64; 17] = [
        0.0, 18.8, 21.5, 23.3, 25.1, 27.1, 28.7, 30.5, 32.5, 35.0, 36.9, 39.0, 41.2, 43.3, 45.6,
        47.8, 49.8,
    ];
    const DRAFT_SOLO_MS: f64 = 1.9;
    const DRAFT_SOLO_B16_MS: f64 = 2.1;
    const DRAFT_PER_SESSION_MS: f64 = 0.55;
    const VERIFY_BASE_MS: [f64; 9] = [0.0, 18.0, 26.5, 30.2, 36.8, 43.4, 48.5, 53.5, 54.1];
    const VERIFY_SLOPE_MS: [f64; 3] = [2.72, 2.55, 2.35];

    pub fn new(sampled: bool) -> Self {
        let prior = if sampled {
            Self::SAMPLED_PRIOR
        } else {
            Self::GREEDY_PRIOR
        };
        let mut hit = [0.0; 14];
        for i in 0..14 {
            hit[i] = 16.0 * prior[i];
        }
        Self {
            seen: [16.0; 14],
            hit,
            sampled,
            rate_tok_per_ms: 2.0 / (Self::DRAFT_SOLO_MS + Self::VERIFY_ONE_MS[2]),
            last_scores: [0.0; 16],
            last_n: 0,
            last_b16: false,
        }
    }

    pub fn reset_mode(&mut self, sampled: bool) {
        if self.sampled != sampled {
            *self = Self::new(sampled);
        } else {
            self.last_n = 0;
            self.last_b16 = false;
        }
    }

    fn bin(p: f32) -> usize {
        if !p.is_finite() || p <= 0.0 {
            return 0;
        }
        if p < 0.9 {
            return ((p * 10.0).clamp(0.0, 8.0)) as usize;
        }
        let mut b = 9usize;
        for edge in [0.95f32, 0.98, 0.99, 0.998] {
            if p >= edge {
                b += 1;
            }
        }
        b
    }

    pub fn estimate(&self, p: f32) -> f64 {
        let b = Self::bin(p);
        self.hit[b] / self.seen[b]
    }

    pub fn observe_round(&mut self, accepted: usize, depth: i64) {
        let n = self.last_n;
        if n == 0 {
            return;
        }
        let acc = accepted.min(n);
        for i in 0..acc {
            self.observe_one(self.last_scores[i], true);
        }
        if acc < n {
            self.observe_one(self.last_scores[acc], false);
        }
        let draft_ms = if self.last_b16 {
            Self::DRAFT_SOLO_B16_MS
        } else {
            Self::DRAFT_SOLO_MS
        };
        let step_ms = Self::verify_cost_solo(n + 1, depth) + draft_ms;
        let obs_rate = ((acc + 1) as f64) / step_ms;
        self.rate_tok_per_ms = 0.85 * self.rate_tok_per_ms + 0.15 * obs_rate;
        self.last_n = 0;
    }

    fn observe_one(&mut self, p: f32, accepted: bool) {
        let b = Self::bin(p);
        self.seen[b] += 1.0;
        if accepted {
            self.hit[b] += 1.0;
        }
        if self.seen[b] > 1024.0 {
            self.seen[b] *= 0.5;
            self.hit[b] *= 0.5;
        }
    }

    fn verify_cost_solo(rows: usize, depth: i64) -> f64 {
        let r = rows.clamp(1, 16);
        let k = (depth.clamp(0, 262_144) as f64) / 4096.0;
        Self::VERIFY_ONE_MS[r] + k * (0.1 + 0.02 * (r - 1) as f64)
    }

    /// Choose verification width `w in 0..=cap` via long-run rate maximization.
    /// Sampled requests stop at the first non-improving width for exact distribution preservation.
    pub fn choose_solo(&mut self, scores: &[f32], cap: usize, depth: i64, is_b16: bool) -> usize {
        let cap = cap.min(scores.len()).min(15);
        if cap == 0 {
            self.last_n = 0;
            self.last_b16 = is_b16;
            return 0;
        }
        let draft_ms = if is_b16 {
            Self::DRAFT_SOLO_B16_MS
        } else {
            Self::DRAFT_SOLO_MS
        };
        let rate = self.rate_tok_per_ms.max(0.04);
        let base_c = draft_ms + Self::verify_cost_solo(1, depth);
        let mut best_w = 0usize;
        let mut best_obj = 1.0 - rate * base_c;
        let mut surv = 1.0f64;
        let mut exp_tok = 1.0f64;
        for w in 1..=cap {
            surv *= self.estimate(scores[w - 1]);
            exp_tok += surv;
            let c = draft_ms + Self::verify_cost_solo(w + 1, depth);
            let obj = exp_tok - rate * c;
            if obj >= best_obj {
                best_obj = obj;
                best_w = w;
            } else if self.sampled {
                break;
            }
        }
        for i in 0..best_w {
            self.last_scores[i] = scores[i];
        }
        self.last_n = best_w;
        self.last_b16 = is_b16;
        best_w
    }

    fn verify_cost_batch(rows: usize, sessions: usize, depth: i64) -> f64 {
        let s = sessions.clamp(1, 8);
        let r = rows.max(s);
        let base = if s == 1 && r <= 8 {
            Self::VERIFY_ONE_MS[r]
        } else {
            let slope = if s <= 3 {
                Self::VERIFY_SLOPE_MS[0]
            } else if s == 4 {
                Self::VERIFY_SLOPE_MS[1]
            } else {
                Self::VERIFY_SLOPE_MS[2]
            };
            Self::VERIFY_BASE_MS[s] + slope * ((r - s) as f64)
        };
        let k = (depth.clamp(0, 262_144) as f64) / 4096.0;
        base + k * (0.1 * (s as f64) + 0.02 * ((r - s) as f64))
    }

    /// Optimal greedy marginal-rate batch width allocator across up to 8 sessions.
    pub fn choose_batch_multi(
        policies: &[&Dflash2Policy],
        scores: &[[f32; 8]],
        caps: &[usize],
        total_sessions: usize,
        max_depth: i64,
        out_w: &mut [usize],
    ) {
        let ns = policies.len();
        if ns == 0 {
            return;
        }
        let mut surv = [1.0f64; 8];
        let mut at = [0usize; 8];
        let mut order = [0usize; 65];
        for w in out_w.iter_mut().take(ns) {
            *w = 0;
        }
        let s_all = total_sessions.max(ns).clamp(1, 8);
        let draft_ms = Self::DRAFT_SOLO_MS + Self::DRAFT_PER_SESSION_MS * ((s_all - 1) as f64);
        let mut rows = ns;
        let mut expect = ns as f64;
        let mut best_rate = expect / (draft_ms + Self::verify_cost_batch(rows, s_all, max_depth));
        let mut best_rows = rows;
        let row_cap = 32usize;
        while rows < row_cap {
            let mut pick: Option<usize> = None;
            let mut best_gain = 0.0f64;
            for i in 0..ns {
                if at[i] >= caps[i].min(7) {
                    continue;
                }
                let g = surv[i] * policies[i].estimate(scores[i][at[i]]);
                if pick.is_none() || g > best_gain {
                    pick = Some(i);
                    best_gain = g;
                }
            }
            let Some(i) = pick else {
                break;
            };
            surv[i] *= policies[i].estimate(scores[i][at[i]]);
            at[i] += 1;
            order[rows] = i;
            rows += 1;
            expect += best_gain;
            let rate = expect / (draft_ms + Self::verify_cost_batch(rows, s_all, max_depth));
            if rate > best_rate {
                best_rate = rate;
                best_rows = rows;
            }
        }
        for &slot_i in order.iter().take(best_rows).skip(ns) {
            out_w[slot_i] += 1;
        }
    }

    pub fn record_batch_draft(&mut self, scores: &[f32], n: usize) {
        let n = n.min(scores.len()).min(15);
        for i in 0..n {
            self.last_scores[i] = scores[i];
        }
        self.last_n = n;
        self.last_b16 = false;
    }
}

/// Graph cache key for batched drafting: `(ng, slots, block_size, use_short, stream)`.
type BatchGraphKey = (usize, [usize; DFLASH_MAX_BATCH], i32, bool, usize);

struct DfSlot {
    k_ring: [*mut u16; DFLASH_LAYERS],
    v_ring: [*mut u16; DFLASH_LAYERS],
    pos: usize,
    /// Earliest contiguous logical token position still valid inside this slot's KV ring.
    ring_valid_start: usize,
    use_shortlist: bool,
    seen_toks: usize,
    miss_toks: usize,
    draft_graph_b8: hipGraphExec_t,
    draft_graph_b16: hipGraphExec_t,
    draft_graph_b8_short: hipGraphExec_t,
    draft_graph_b16_short: hipGraphExec_t,
    graph_stream: hipStream_t,
}

impl DfSlot {
    fn note_written(&mut self, pos0: usize, count: usize, ring_len: usize) {
        if count == 0 {
            return;
        }
        let end = pos0 + count;
        if self.pos == 0 || pos0 > self.pos || pos0 < self.ring_valid_start {
            self.ring_valid_start = pos0;
        }
        self.pos = end;
        if self.pos > ring_len {
            self.ring_valid_start = self.ring_valid_start.max(self.pos - ring_len);
        }
    }

    fn destroy_graphs(&mut self) {
        for g in [
            &mut self.draft_graph_b8,
            &mut self.draft_graph_b16,
            &mut self.draft_graph_b8_short,
            &mut self.draft_graph_b16_short,
        ] {
            if !g.is_null() {
                unsafe {
                    let _ = hipGraphExecDestroy(*g);
                }
                *g = ptr::null_mut();
            }
        }
        self.graph_stream = ptr::null_mut();
    }
}

/// Reusable, instantiable DFlash2 engine shared across Talus model backends.
pub struct DFlashEngine {
    ffi: DfCommonFfi,
    tk_ctx: *mut c_void,
    meta: DFlashMeta,
    target: DFlashTargetHead,
    ring_len: i32,
    pf_tap_cap: usize,
    q8_row_bytes_e: usize,

    // Weights
    fc_full: DfMat,
    tap_proj_f16: [*mut u16; DFLASH_TAPS],
    tap_norm: *mut f32,
    out_norm: *mut f32,
    sel_hidden: DfMat,
    trans_pred: *mut u8,
    trans_succ: *mut u8,
    layers: [DfLayer; DFLASH_LAYERS],
    q2_head: *mut u8,
    q2_head_short: *mut u8,
    shortlist_map_d: *mut i32,
    shortlist_map_nv: i32,
    shortlist_bits: Vec<u64>,

    // Tap buffers (fixed device addresses for HIP graph capture)
    pf_tap: [*mut f32; DFLASH_TAPS],
    ver_tap: [*mut f32; DFLASH_TAPS],
    /// Lazily allocated contiguous staging taps for multi-slot `inject_verify_batch`.
    inj_tap: [*mut f32; DFLASH_TAPS],

    // Prefill FP16 WMMA injection scratch
    pf_x_f16: *mut u16,
    pf_ctx_f32: *mut f32,
    pf_k_f32: *mut f32,
    pf_v_f32: *mut f32,

    // Draft / small-inject scratch (sized for up to DFLASH_MAX_DRAFT_ROWS = 32 rows)
    ctx_vec: *mut f32,
    k_inj: [*mut f32; DFLASH_LAYERS],
    v_inj: [*mut f32; DFLASH_LAYERS],
    x: *mut f32,
    h_q: *mut f32,
    x_q8: *mut u8,
    h_x_q8: *mut u8,
    dyn_w: *mut f32,
    dyn_f: *mut f32,
    conv_out: *mut f32,
    q: *mut f32,
    k: *mut f32,
    v: *mut f32,
    att_part: *mut f32,
    att: *mut f32,
    ffn_out: *mut f32,
    g_buf: *mut f32,
    u_buf: *mut f32,
    s_buf: *mut f32,
    trans_gate: *mut f32,
    logits: *mut f32,
    logits_cap_rows: usize,
    cand_d: *mut i32,
    unary_d: *mut f32,
    tk_scratch_v: *mut f32,
    tk_scratch_i: *mut i32,
    block_tok: *mut i32,
    anchor_d: *mut i32,
    pos_d: *mut i32,
    inj_pos_d: *mut i32,
    anchor_h: *mut i32,
    pos_h: *mut i32,
    inj_pos_h: *mut i32,
    draft_tok_d: *mut i32,
    draft_score_d: *mut f32,
    draft_q_d: *mut f32,
    tau_d: *mut f32,
    seed_d: *mut u32,
    ctr_d: *mut u32,
    draft_tok_h: *mut i32,
    draft_score_h: *mut f32,
    cand_h: *mut i32,
    draft_q_h: *mut f32,
    tree_tok_d: *mut i32,
    tree_par_d: *mut i32,
    tree_prob_d: *mut f32,
    tree_cnt_d: *mut i32,
    tree_tok_h: *mut i32,
    tree_par_h: *mut i32,
    tree_prob_h: *mut f32,
    tree_cnt_h: *mut i32,
    shortlist: DFlashShortlist,

    slots: Vec<DfSlot>,
    batch_graphs: HashMap<BatchGraphKey, hipGraphExec_t>,
    weight_bytes: u64,
    kv_scratch_bytes: u64,
    _weight_allocs: AllocLedger,
    _rt_allocs: AllocLedger,
    _pf_allocs: AllocLedger,
    _logits_alloc: AllocLedger,
    _batch_inj_alloc: AllocLedger,
}

unsafe impl Send for DFlashEngine {}

impl Drop for DFlashEngine {
    fn drop(&mut self) {
        for s in &mut self.slots {
            s.destroy_graphs();
        }
        for (_, g) in self.batch_graphs.drain() {
            if !g.is_null() {
                unsafe {
                    let _ = hipGraphExecDestroy(g);
                }
            }
        }
        if !self.tk_ctx.is_null() {
            unsafe {
                (self.ffi.ctx_destroy)(self.tk_ctx);
            }
            self.tk_ctx = ptr::null_mut();
        }
    }
}

impl DFlashEngine {
    /// Load a `MODEL_ARCH.DFLASH` GGUF and bind it to `target`'s embedding & LM head on GPU.
    pub fn load(
        path: &Path,
        target: DFlashTargetHead,
        max_slots: usize,
        stream: hipStream_t,
    ) -> Result<Self> {
        let meta = load_dflash_meta(path)?;
        if meta.block_count != DFLASH_LAYERS {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "dflash: block_count={} (currently supported: {DFLASH_LAYERS})",
                    meta.block_count
                ),
            });
        }
        if meta.target_layers.len() != DFLASH_TAPS {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "dflash: target_layers.len()={} (expected {DFLASH_TAPS})",
                    meta.target_layers.len()
                ),
            });
        }
        if !matches!(meta.conv_kernel, 2 | 4) {
            return Err(CoreError::InvalidArgument {
                reason: format!("dflash: unsupported conv_kernel_size={}", meta.conv_kernel),
            });
        }
        if !matches!(meta.selector_top_k, 16 | 32) {
            return Err(CoreError::InvalidArgument {
                reason: format!("dflash: unsupported selector_top_k={}", meta.selector_top_k),
            });
        }
        let (lib_h, lib_path) = discover_common_lib()?;
        let ffi = unsafe { DfCommonFfi::load(lib_h)? };
        let mut tk_ctx: *mut c_void = ptr::null_mut();
        let crc = unsafe { (ffi.ctx_create)(0, ptr::null(), &mut tk_ctx) };
        if crc != 0 || tk_ctx.is_null() {
            return Err(CoreError::KernelError {
                code: crc,
                message: format!("dflash: tk_ctx_create failed ({crc})"),
            });
        }
        let f = GgufFile::open(path).map_err(|e| CoreError::InvalidArgument {
            reason: format!("dflash: open {}: {e}", path.display()),
        })?;

        let mut w_allocs = AllocLedger::default();
        let mut rt_allocs = AllocLedger::default();
        let mut pf_allocs = AllocLedger::default();
        let st = stream.cast::<c_void>();

        let load_f32 = |name: &str, want: usize, allocs: &mut AllocLedger| -> Result<*mut f32> {
            let ti = f.tensor(name).ok_or_else(|| CoreError::InvalidArgument {
                reason: format!("dflash: missing tensor {name}"),
            })?;
            if ti.ggml_type_u32() != 0 || ti.n_elements() as usize != want {
                return Err(CoreError::InvalidArgument {
                    reason: format!("dflash: {name}: expected F32 x {want}"),
                });
            }
            let raw = f.tensor_data(ti).map_err(|e| CoreError::InvalidArgument {
                reason: format!("dflash: read {name}: {e}"),
            })?;
            Ok(allocs.upload_bytes(raw, stream)?.cast::<f32>())
        };

        let pack_tiled = |d: *mut u8,
                          qtype: i32,
                          n_in: i32,
                          n_out: i32,
                          allocs: &mut AllocLedger|
         -> Result<*mut u8> {
            if (n_in & 255) != 0 || (qtype != 12 && qtype != 14) {
                return Ok(ptr::null_mut());
            }
            let nblk = (n_in as usize) >> 8;
            let nb16 = ((n_out as usize) + 15) >> 4;
            let tile_b = if qtype == 12 { 2304usize } else { 3584usize };
            let dst = allocs.alloc_dev(nb16 * nblk * tile_b)?;
            let rc = unsafe {
                if qtype == 12 {
                    (ffi.pack_q4k_tile16)(
                        ptr::null_mut(),
                        d.cast::<c_void>(),
                        dst.cast::<c_void>(),
                        n_in,
                        n_out,
                        st,
                    )
                } else {
                    (ffi.pack_q6k_tile16)(
                        ptr::null_mut(),
                        d.cast::<c_void>(),
                        dst.cast::<c_void>(),
                        n_in,
                        n_out,
                        st,
                    )
                }
            };
            if rc != 0 {
                return Err(CoreError::KernelError {
                    code: rc,
                    message: format!("dflash: pack_tile16 qtype={qtype} failed ({rc})"),
                });
            }
            Ok(dst)
        };

        let load_mat =
            |name: &str, n_in: i32, n_out: i32, allocs: &mut AllocLedger| -> Result<DfMat> {
                let ti = f.tensor(name).ok_or_else(|| CoreError::InvalidArgument {
                    reason: format!("dflash: missing tensor {name}"),
                })?;
                if ti.dims[0] as i32 != n_in || ti.dims[1] as i32 != n_out {
                    return Err(CoreError::InvalidArgument {
                        reason: format!(
                            "dflash: {name}: dims {:?}, want [{n_in}, {n_out}]",
                            &ti.dims[..ti.n_dims as usize]
                        ),
                    });
                }
                let qt = ti.ggml_type_u32() as i32;
                let raw = f.tensor_data(ti).map_err(|e| CoreError::InvalidArgument {
                    reason: format!("dflash: read {name}: {e}"),
                })?;
                let d = allocs.upload_bytes(raw, stream)?;
                let d_tiled = pack_tiled(d, qt, n_in, n_out, allocs)?;
                Ok(DfMat {
                    d,
                    d_tiled,
                    qtype: qt,
                    n_in,
                    n_out,
                })
            };

        let dequant_f16 = |m: &DfMat, allocs: &mut AllocLedger| -> Result<*mut u16> {
            let dst = allocs
                .alloc_dev((m.n_in as usize) * (m.n_out as usize) * 2)?
                .cast::<u16>();
            let rc = unsafe {
                if m.qtype == 12 {
                    (ffi.dequant_q4k_f16)(
                        ptr::null_mut(),
                        m.d.cast::<c_void>(),
                        dst,
                        m.n_in,
                        m.n_out,
                        st,
                    )
                } else if m.qtype == 14 {
                    (ffi.dequant_q6k_f16)(
                        ptr::null_mut(),
                        m.d.cast::<c_void>(),
                        dst,
                        m.n_in,
                        m.n_out,
                        st,
                    )
                } else {
                    return Err(CoreError::InvalidArgument {
                        reason: format!(
                            "dflash: unsupported prefill F16 dequant qtype {}",
                            m.qtype
                        ),
                    });
                }
            };
            if rc != 0 {
                return Err(CoreError::KernelError {
                    code: rc,
                    message: format!("dflash: dequant_f16 failed ({rc})"),
                });
            }
            Ok(dst)
        };

        let e = meta.d_model;
        let eu = e as usize;
        let ff = meta.d_ff;
        let q_w = meta.n_heads * meta.head_dim;
        let kv_w = meta.n_kv * meta.head_dim;
        let dyn_out = 2 * meta.conv_kernel * (e / meta.conv_group);
        let conv_base_elems = (2 * meta.conv_kernel) as usize * eu;

        // Load fc.weight [5 * d_model, d_model] and slice into 5 tap projections [d_model, d_model]
        let fc_ti = f
            .tensor("fc.weight")
            .ok_or_else(|| CoreError::InvalidArgument {
                reason: "dflash: missing fc.weight".into(),
            })?;
        let fc_qt = fc_ti.ggml_type_u32();
        let fc_raw = f
            .tensor_data(fc_ti)
            .map_err(|err| CoreError::InvalidArgument {
                reason: format!("dflash: read fc.weight: {err}"),
            })?;
        let fc_full_d = w_allocs.upload_bytes(fc_raw, stream)?;
        let fc_full_tiled = pack_tiled(fc_full_d, fc_qt as i32, 5 * e, e, &mut w_allocs)?;
        let fc_full = DfMat {
            d: fc_full_d,
            d_tiled: fc_full_tiled,
            qtype: fc_qt as i32,
            n_in: 5 * e,
            n_out: e,
        };
        let slice_row_b =
            qtype_row_bytes(fc_qt, e as i64).ok_or_else(|| CoreError::InvalidArgument {
                reason: format!("dflash: unsupported fc.weight qtype {fc_qt}"),
            })?;
        let full_row_b = slice_row_b * DFLASH_TAPS;
        let mut tap_proj = [DfMat {
            d: ptr::null_mut(),
            d_tiled: ptr::null_mut(),
            qtype: fc_qt as i32,
            n_in: e,
            n_out: e,
        }; DFLASH_TAPS];
        let mut tap_proj_f16 = [ptr::null_mut::<u16>(); DFLASH_TAPS];
        let mut slice_buf = vec![0u8; eu * slice_row_b];
        for t in 0..DFLASH_TAPS {
            for r in 0..eu {
                let src_off = r * full_row_b + t * slice_row_b;
                slice_buf[r * slice_row_b..(r + 1) * slice_row_b]
                    .copy_from_slice(&fc_raw[src_off..src_off + slice_row_b]);
            }
            let d = w_allocs.upload_bytes(&slice_buf, stream)?;
            tap_proj[t] = DfMat {
                d,
                d_tiled: ptr::null_mut(),
                qtype: fc_qt as i32,
                n_in: e,
                n_out: e,
            };
            tap_proj_f16[t] = dequant_f16(&tap_proj[t], &mut w_allocs)?;
        }

        let tap_norm = load_f32("enc.output_norm.weight", eu, &mut w_allocs)?;
        let out_norm = load_f32("output_norm.weight", eu, &mut w_allocs)?;
        let sel_hidden = load_mat(
            "selector_hidden.weight",
            e,
            meta.selector_rank,
            &mut w_allocs,
        )?;

        let load_sel_book = |name: &str, allocs: &mut AllocLedger| -> Result<*mut u8> {
            let ti = f.tensor(name).ok_or_else(|| CoreError::InvalidArgument {
                reason: format!("dflash: missing {name}"),
            })?;
            if ti.ggml_type_u32() != 12 || ti.dims[0] as i32 != meta.selector_rank {
                return Err(CoreError::InvalidArgument {
                    reason: format!(
                        "dflash: {name}: expected Q4_K [{}, vocab]",
                        meta.selector_rank
                    ),
                });
            }
            let raw = f
                .tensor_data(ti)
                .map_err(|err| CoreError::InvalidArgument {
                    reason: format!("dflash: read {name}: {err}"),
                })?;
            allocs.upload_bytes(raw, stream)
        };
        let trans_pred = load_sel_book("selector_predecessor.weight", &mut w_allocs)?;
        let trans_succ = load_sel_book("selector_successor.weight", &mut w_allocs)?;

        let empty_mat = DfMat {
            d: ptr::null_mut(),
            d_tiled: ptr::null_mut(),
            qtype: 0,
            n_in: 0,
            n_out: 0,
        };
        let mut layers = [DfLayer {
            norm_q: ptr::null_mut(),
            norm_ffn: ptr::null_mut(),
            q_norm: ptr::null_mut(),
            k_norm: ptr::null_mut(),
            conv_base: ptr::null_mut(),
            ffn_conv_base: ptr::null_mut(),
            w_dyn: empty_mat,
            w_ffn_dyn: empty_mat,
            wq: empty_mat,
            wk: empty_mat,
            wv: empty_mat,
            wo: empty_mat,
            wgate: empty_mat,
            wup: empty_mat,
            wdown: empty_mat,
            wk_f16: ptr::null_mut(),
            wv_f16: ptr::null_mut(),
        }; DFLASH_LAYERS];

        for l in 0..DFLASH_LAYERS {
            let p = format!("blk.{l}.");
            let wk = load_mat(&format!("{p}attn_k.weight"), e, kv_w, &mut w_allocs)?;
            let wv = load_mat(&format!("{p}attn_v.weight"), e, kv_w, &mut w_allocs)?;
            let wk_f16 = dequant_f16(&wk, &mut w_allocs)?;
            let wv_f16 = dequant_f16(&wv, &mut w_allocs)?;
            layers[l] = DfLayer {
                norm_q: load_f32(&format!("{p}attn_norm.weight"), eu, &mut w_allocs)?,
                norm_ffn: load_f32(&format!("{p}ffn_norm.weight"), eu, &mut w_allocs)?,
                q_norm: load_f32(
                    &format!("{p}attn_q_norm.weight"),
                    meta.head_dim as usize,
                    &mut w_allocs,
                )?,
                k_norm: load_f32(
                    &format!("{p}attn_k_norm.weight"),
                    meta.head_dim as usize,
                    &mut w_allocs,
                )?,
                conv_base: load_f32(
                    &format!("{p}attn_conv_base"),
                    conv_base_elems,
                    &mut w_allocs,
                )?,
                ffn_conv_base: load_f32(
                    &format!("{p}ffn_conv_base"),
                    conv_base_elems,
                    &mut w_allocs,
                )?,
                w_dyn: load_mat(
                    &format!("{p}attn_conv_proj.weight"),
                    e,
                    dyn_out,
                    &mut w_allocs,
                )?,
                w_ffn_dyn: load_mat(
                    &format!("{p}ffn_conv_proj.weight"),
                    e,
                    dyn_out,
                    &mut w_allocs,
                )?,
                wq: load_mat(&format!("{p}attn_q.weight"), e, q_w, &mut w_allocs)?,
                wk,
                wv,
                wo: load_mat(&format!("{p}attn_output.weight"), q_w, e, &mut w_allocs)?,
                wgate: load_mat(&format!("{p}ffn_gate.weight"), e, ff, &mut w_allocs)?,
                wup: load_mat(&format!("{p}ffn_up.weight"), e, ff, &mut w_allocs)?,
                wdown: load_mat(&format!("{p}ffn_down.weight"), ff, e, &mut w_allocs)?,
                wk_f16,
                wv_f16,
            };
        }

        // Build draft-only 2-bit Q2 shortlist copy of target LM head (Q8_0/Q6_K/Q4_K/Q4_0)
        let disable_q2 = std::env::var("TALUS_DFLASH_NO_Q2").as_deref() == Ok("1");
        let nv = target.n_vocab;
        let q2_head = if !disable_q2
            && !target.lm_head_ptr.is_null()
            && matches!(target.lm_head_qtype, 8 | 14 | 12 | 2)
            && (e & 255) == 0
        {
            let nb16 = ((nv as usize) + 15) >> 4;
            let nblk = eu >> 8;
            let dst = w_allocs.alloc_dev(nb16 * nblk * (16 * 84))?;
            let rc = unsafe {
                (ffi.quant_head_q2)(
                    ptr::null_mut(),
                    target.lm_head_ptr,
                    target.lm_head_qtype,
                    dst.cast::<c_void>(),
                    e,
                    nv,
                    st,
                )
            };
            if rc != 0 {
                return Err(CoreError::KernelError {
                    code: rc,
                    message: format!("dflash: quant_head_q2 failed ({rc})"),
                });
            }
            dst
        } else {
            ptr::null_mut()
        };

        // Build optional compacted mapped Q2 shortlist head (for tokenizers where frequent/ASCII
        // tokens are interleaved across the vocabulary, e.g. Tekken/NemoChonk).
        let mut q2_head_short: *mut u8 = ptr::null_mut();
        let mut shortlist_map_d: *mut i32 = ptr::null_mut();
        let mut shortlist_map_nv: i32 = 0;
        let mut shortlist_bits: Vec<u64> = Vec::new();
        if !q2_head.is_null() {
            if let Some(ref map_ids) = target.shortlist_map {
                let m_nv = (map_ids.len() & !63) as i32;
                if m_nv >= 64 && m_nv < nv {
                    let bytes = (m_nv as usize) * 4;
                    let raw_bytes =
                        unsafe { std::slice::from_raw_parts(map_ids.as_ptr().cast::<u8>(), bytes) };
                    shortlist_map_d = w_allocs.upload_bytes(raw_bytes, stream)?.cast::<i32>();
                    let nb16 = ((m_nv as usize) + 15) >> 4;
                    let nblk = eu >> 8;
                    let dst = w_allocs.alloc_dev(nb16 * nblk * (16 * 84))?;
                    let rc = unsafe {
                        (ffi.quant_head_q2_map)(
                            ptr::null_mut(),
                            target.lm_head_ptr,
                            target.lm_head_qtype,
                            shortlist_map_d as *const i32,
                            dst.cast::<c_void>(),
                            e,
                            m_nv,
                            st,
                        )
                    };
                    if rc != 0 {
                        return Err(CoreError::KernelError {
                            code: rc,
                            message: format!("dflash: quant_head_q2_map failed ({rc})"),
                        });
                    }
                    q2_head_short = dst;
                    shortlist_map_nv = m_nv;
                    shortlist_bits = vec![0u64; ((nv as usize) + 63) / 64];
                    for &id in &map_ids[..m_nv as usize] {
                        if id >= 0 && id < nv {
                            let u = id as usize;
                            shortlist_bits[u >> 6] |= 1u64 << (u & 63);
                        }
                    }
                }
            }
        }

        // Compute KV ring capacity (power-of-two >= sliding_window + 64)
        let base_win = meta.sliding_window.max(2048) as usize;
        let ring_len = (base_win + 64).next_power_of_two() as i32;
        // Support up to B=16 burst solo AND up to DFLASH_MAX_BATCH=4 batched slots (<= 32 rows).
        let max_b = (meta.block_size.max(16) as usize).max(DFLASH_MAX_DRAFT_ROWS);
        let topk = meta.selector_top_k as usize;

        // Allocate runtime scratch buffers
        let q8_row_bytes_e = (eu / 32) * 36;
        let max_q8_cols = eu.max(ff as usize).max(q_w as usize).max(DFLASH_TAPS * eu);
        let x_q8_bytes = max_b.max(DFLASH_VER_TAP_CAP) * (max_q8_cols / 32) * 36;

        let mut ver_tap = [ptr::null_mut::<f32>(); DFLASH_TAPS];
        for t in 0..DFLASH_TAPS {
            ver_tap[t] = rt_allocs
                .alloc_dev(DFLASH_VER_TAP_CAP * eu * 4)?
                .cast::<f32>();
        }
        let ctx_vec = rt_allocs
            .alloc_dev(DFLASH_VER_TAP_CAP * eu * 4)?
            .cast::<f32>();
        let mut k_inj = [ptr::null_mut::<f32>(); DFLASH_LAYERS];
        let mut v_inj = [ptr::null_mut::<f32>(); DFLASH_LAYERS];
        for l in 0..DFLASH_LAYERS {
            k_inj[l] = rt_allocs
                .alloc_dev(DFLASH_VER_TAP_CAP * (kv_w as usize) * 4)?
                .cast::<f32>();
            v_inj[l] = rt_allocs
                .alloc_dev(DFLASH_VER_TAP_CAP * (kv_w as usize) * 4)?
                .cast::<f32>();
        }

        let att_floats =
            unsafe { (ffi.attn_scratch_rows)(meta.n_heads, meta.head_dim, ring_len, 16) };
        let x = rt_allocs.alloc_dev(max_b * eu * 4)?.cast::<f32>();
        let h_q = rt_allocs.alloc_dev(max_b * eu * 4)?.cast::<f32>();
        let x_q8 = rt_allocs.alloc_dev(x_q8_bytes)?;
        let h_x_q8 = rt_allocs.alloc_dev(max_b * q8_row_bytes_e)?;
        let dyn_w = rt_allocs
            .alloc_dev(max_b * (dyn_out as usize) * 4)?
            .cast::<f32>();
        let dyn_f = rt_allocs
            .alloc_dev(max_b * (dyn_out as usize) * 4)?
            .cast::<f32>();
        let conv_out = rt_allocs.alloc_dev(max_b * eu * 4)?.cast::<f32>();
        let q = rt_allocs
            .alloc_dev(max_b * (q_w as usize) * 4)?
            .cast::<f32>();
        let k = rt_allocs
            .alloc_dev(max_b * (kv_w as usize) * 4)?
            .cast::<f32>();
        let v = rt_allocs
            .alloc_dev(max_b * (kv_w as usize) * 4)?
            .cast::<f32>();
        let att_part = rt_allocs.alloc_dev(att_floats * 4)?.cast::<f32>();
        let att = rt_allocs
            .alloc_dev(max_b * (q_w as usize) * 4)?
            .cast::<f32>();
        let ffn_out = rt_allocs.alloc_dev(max_b * eu * 4)?.cast::<f32>();
        let g_buf = rt_allocs
            .alloc_dev(max_b * (ff as usize) * 4)?
            .cast::<f32>();
        let u_buf = rt_allocs
            .alloc_dev(max_b * (ff as usize) * 4)?
            .cast::<f32>();
        let s_buf = rt_allocs
            .alloc_dev(max_b * (ff as usize) * 4)?
            .cast::<f32>();
        // +1 leading row so slot `g`'s rows `1..=b1` sit at `trans_gate + g * b1 * rank + rank`.
        let trans_gate = rt_allocs
            .alloc_dev((max_b + 1) * (meta.selector_rank as usize) * 4)?
            .cast::<f32>();
        let logits_cap_rows = (meta.block_size.max(16) as usize).max(16);
        let mut logits_alloc = AllocLedger::default();
        let logits = logits_alloc
            .alloc_dev(logits_cap_rows * (nv as usize) * 4)?
            .cast::<f32>();
        let cand_d = rt_allocs.alloc_dev(max_b * topk * 4)?.cast::<i32>();
        let unary_d = rt_allocs.alloc_dev(max_b * topk * 4)?.cast::<f32>();
        let ng_grp = ((nv as usize) + 31) / 32;
        let tk_scratch_v = rt_allocs.alloc_dev(max_b * 32 * 4)?.cast::<f32>();
        let tk_scratch_i = rt_allocs
            .alloc_dev(max_b * ng_grp.max(32) * 4)?
            .cast::<i32>();
        let block_tok = rt_allocs.alloc_dev(max_b * 4)?.cast::<i32>();
        let anchor_d = rt_allocs.alloc_dev(DFLASH_MAX_BATCH * 4)?.cast::<i32>();
        let pos_d = rt_allocs.alloc_dev(DFLASH_MAX_BATCH * 4)?.cast::<i32>();
        let inj_pos_d = rt_allocs.alloc_dev(8 * 4)?.cast::<i32>();
        let anchor_h = rt_allocs.alloc_host(DFLASH_MAX_BATCH * 4)?.cast::<i32>();
        let pos_h = rt_allocs.alloc_host(DFLASH_MAX_BATCH * 4)?.cast::<i32>();
        let inj_pos_h = rt_allocs.alloc_host(8 * 4)?.cast::<i32>();
        let draft_tok_d = rt_allocs.alloc_dev(max_b * 4)?.cast::<i32>();
        let draft_score_d = rt_allocs.alloc_dev(max_b * 4)?.cast::<f32>();
        let draft_q_d = rt_allocs.alloc_dev(max_b * topk * 4)?.cast::<f32>();
        let tau_d = rt_allocs.alloc_dev(4)?.cast::<f32>();
        let seed_d = rt_allocs.alloc_dev(4)?.cast::<u32>();
        let ctr_d = rt_allocs.alloc_dev(4)?.cast::<u32>();
        let draft_tok_h = rt_allocs.alloc_host(max_b * 4)?.cast::<i32>();
        let draft_score_h = rt_allocs.alloc_host(max_b * 4)?.cast::<f32>();
        let cand_h = rt_allocs.alloc_host(max_b * topk * 4)?.cast::<i32>();
        let draft_q_h = rt_allocs.alloc_host(max_b * topk * 4)?.cast::<f32>();
        let tree_cap = talus_spec::MAX_SPEC_TREE_NODES;
        let tree_tok_d = rt_allocs.alloc_dev(tree_cap * 4)?.cast::<i32>();
        let tree_par_d = rt_allocs.alloc_dev(tree_cap * 4)?.cast::<i32>();
        let tree_prob_d = rt_allocs.alloc_dev(tree_cap * 4)?.cast::<f32>();
        let tree_cnt_d = rt_allocs.alloc_dev(4)?.cast::<i32>();
        let tree_tok_h = rt_allocs.alloc_host(tree_cap * 4)?.cast::<i32>();
        let tree_par_h = rt_allocs.alloc_host(tree_cap * 4)?.cast::<i32>();
        let tree_prob_h = rt_allocs.alloc_host(tree_cap * 4)?.cast::<f32>();
        let tree_cnt_h = rt_allocs.alloc_host(4)?.cast::<i32>();
        let shortlist = if !q2_head.is_null() && q2_head_short.is_null() {
            target.shortlist.sanitized(nv)
        } else {
            DFlashShortlist::default()
        };
        let sl_active = !q2_head_short.is_null() || shortlist.is_active(nv);

        // Allocate per-slot FP16 KV rings
        let ring_bytes = (ring_len as usize) * (kv_w as usize) * 2;
        let n_slots = max_slots.max(1);
        let mut slots = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            let mut k_ring = [ptr::null_mut::<u16>(); DFLASH_LAYERS];
            let mut v_ring = [ptr::null_mut::<u16>(); DFLASH_LAYERS];
            for l in 0..DFLASH_LAYERS {
                k_ring[l] = rt_allocs.alloc_dev(ring_bytes)?.cast::<u16>();
                v_ring[l] = rt_allocs.alloc_dev(ring_bytes)?.cast::<u16>();
            }
            slots.push(DfSlot {
                k_ring,
                v_ring,
                pos: 0,
                ring_valid_start: 0,
                use_shortlist: sl_active,
                seen_toks: 0,
                miss_toks: 0,
                draft_graph_b8: ptr::null_mut(),
                draft_graph_b16: ptr::null_mut(),
                draft_graph_b8_short: ptr::null_mut(),
                draft_graph_b16_short: ptr::null_mut(),
                graph_stream: ptr::null_mut(),
            });
        }

        // Initial prefill tap + FP16 WMMA injection scratch (2048 rows; grows on demand if needed)
        let pf_tap_cap = 2048usize;
        let (pf_tap, pf_x_f16, pf_ctx_f32, pf_k_f32, pf_v_f32) =
            Self::alloc_pf_buffers(&mut pf_allocs, pf_tap_cap, eu, kv_w as usize)?;

        let rc = unsafe { hipStreamSynchronize(stream) };
        if rc != hipSuccess {
            return Err(CoreError::KernelError {
                code: rc.0 as i32,
                message: format!("dflash: hipStreamSynchronize after load failed ({rc:?})"),
            });
        }

        let weight_bytes = w_allocs.total_dev_bytes();
        let kv_scratch_bytes = rt_allocs.total_dev_bytes()
            + pf_allocs.total_dev_bytes()
            + logits_alloc.total_dev_bytes();
        let sl_desc = if !q2_head_short.is_null() {
            format!("shortlist=map({shortlist_map_nv}/{nv})")
        } else if shortlist.is_active(nv) {
            format!(
                "shortlist={}+{}",
                shortlist.prefix_rows, shortlist.tail_rows
            )
        } else {
            format!("shortlist=off(nv={nv})")
        };
        eprintln!(
            "talus-dflash: loaded {} via {} ({}L d={} ff={} H={}:{} B={} conv_k={} topk={} causal={} no_rope={:?} taps={:?} ring={} slots={} {}, {:.1} MiB weights + {:.1} MiB kv/scratch)",
            path.display(),
            lib_path.display(),
            meta.block_count,
            meta.d_model,
            meta.d_ff,
            meta.n_heads,
            meta.n_kv,
            meta.block_size,
            meta.conv_kernel,
            meta.selector_top_k,
            meta.causal,
            meta.no_rope_layers,
            meta.target_layers,
            ring_len,
            n_slots,
            sl_desc,
            weight_bytes as f64 / (1024.0 * 1024.0),
            kv_scratch_bytes as f64 / (1024.0 * 1024.0),
        );

        Ok(Self {
            ffi,
            tk_ctx,
            meta,
            target,
            ring_len,
            pf_tap_cap,
            q8_row_bytes_e,
            fc_full,
            tap_proj_f16,
            tap_norm,
            out_norm,
            sel_hidden,
            trans_pred,
            trans_succ,
            layers,
            q2_head,
            q2_head_short,
            shortlist_map_d,
            shortlist_map_nv,
            shortlist_bits,
            pf_tap,
            ver_tap,
            inj_tap: [ptr::null_mut(); DFLASH_TAPS],
            pf_x_f16,
            pf_ctx_f32,
            pf_k_f32,
            pf_v_f32,
            ctx_vec,
            k_inj,
            v_inj,
            x,
            h_q,
            x_q8,
            h_x_q8,
            dyn_w,
            dyn_f,
            conv_out,
            q,
            k,
            v,
            att_part,
            att,
            ffn_out,
            g_buf,
            u_buf,
            s_buf,
            trans_gate,
            logits,
            logits_cap_rows,
            cand_d,
            unary_d,
            tk_scratch_v,
            tk_scratch_i,
            block_tok,
            anchor_d,
            pos_d,
            inj_pos_d,
            anchor_h,
            pos_h,
            inj_pos_h,
            draft_tok_d,
            draft_score_d,
            draft_q_d,
            tau_d,
            seed_d,
            ctr_d,
            draft_tok_h,
            draft_score_h,
            cand_h,
            draft_q_h,
            tree_tok_d,
            tree_par_d,
            tree_prob_d,
            tree_cnt_d,
            tree_tok_h,
            tree_par_h,
            tree_prob_h,
            tree_cnt_h,
            shortlist,
            slots,
            batch_graphs: HashMap::new(),
            weight_bytes,
            kv_scratch_bytes,
            _weight_allocs: w_allocs,
            _rt_allocs: rt_allocs,
            _pf_allocs: pf_allocs,
            _logits_alloc: logits_alloc,
            _batch_inj_alloc: AllocLedger::default(),
        })
    }

    fn alloc_pf_buffers(
        allocs: &mut AllocLedger,
        cap: usize,
        eu: usize,
        kv_w: usize,
    ) -> Result<(
        [*mut f32; DFLASH_TAPS],
        *mut u16,
        *mut f32,
        *mut f32,
        *mut f32,
    )> {
        let mut pf_tap = [ptr::null_mut::<f32>(); DFLASH_TAPS];
        for t in 0..DFLASH_TAPS {
            pf_tap[t] = allocs.alloc_dev(cap * eu * 4)?.cast::<f32>();
        }
        let pf_x_f16 = allocs.alloc_dev(cap * eu * 2)?.cast::<u16>();
        let pf_ctx_f32 = allocs.alloc_dev(cap * eu * 4)?.cast::<f32>();
        let pf_k_f32 = allocs.alloc_dev(cap * kv_w * 4)?.cast::<f32>();
        let pf_v_f32 = allocs.alloc_dev(cap * kv_w * 4)?.cast::<f32>();
        Ok((pf_tap, pf_x_f16, pf_ctx_f32, pf_k_f32, pf_v_f32))
    }

    #[inline]
    pub fn meta(&self) -> &DFlashMeta {
        &self.meta
    }

    #[inline]
    pub fn footprint_bytes(&self) -> (u64, u64) {
        (self.weight_bytes, self.kv_scratch_bytes)
    }

    /// Returns `Some(0..5)` if trunk `layer` is one of `dflash.target_layers`.
    #[inline]
    pub fn tap_index(&self, layer: usize) -> Option<usize> {
        let l = layer as i64;
        self.meta.target_layers.iter().position(|&t| t == l)
    }

    #[inline]
    pub fn ring_len(&self) -> usize {
        self.ring_len as usize
    }

    #[inline]
    pub fn window(&self) -> usize {
        let w = if self.meta.sliding_window > 0 {
            self.meta.sliding_window as usize
        } else {
            self.ring_len as usize
        };
        w.min(self.ring_len as usize)
    }

    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Fixed target-layer indices and verify/decode tap pointers (graph-capturable).
    #[inline]
    pub fn ver_tap_ptrs(&self) -> ([i64; DFLASH_TAPS], [*mut f32; DFLASH_TAPS]) {
        let mut layers = [-1i64; DFLASH_TAPS];
        for (i, &l) in self.meta.target_layers.iter().take(DFLASH_TAPS).enumerate() {
            layers[i] = l;
        }
        (layers, self.ver_tap)
    }

    /// Fixed target-layer indices and bulk prefill tap pointers.
    #[inline]
    pub fn pf_tap_ptrs(&self) -> ([i64; DFLASH_TAPS], [*mut f32; DFLASH_TAPS]) {
        let mut layers = [-1i64; DFLASH_TAPS];
        for (i, &l) in self.meta.target_layers.iter().take(DFLASH_TAPS).enumerate() {
            layers[i] = l;
        }
        (layers, self.pf_tap)
    }

    /// True if a prefill chunk with `rem_after` tokens still following it overlaps the drafter's
    /// sliding attention window and therefore needs tap capture.
    #[inline]
    pub fn tap_needed_for_chunk(&self, rem_after: usize) -> bool {
        rem_after < self.window()
    }

    /// Fixed device buffer for bulk prefill tap `tap_idx` (`[pf_tap_cap, d_model]` FP32).
    #[inline]
    pub fn pf_tap_buf(&self, tap_idx: usize) -> *mut f32 {
        self.pf_tap[tap_idx]
    }

    /// Fixed device buffer for verify/decode tap `tap_idx` (`[32, d_model]` FP32, HIP-graph-safe).
    #[inline]
    pub fn ver_tap_buf(&self, tap_idx: usize) -> *mut f32 {
        self.ver_tap[tap_idx]
    }

    fn update_kv_scratch_bytes(&mut self) {
        self.kv_scratch_bytes = self._rt_allocs.total_dev_bytes()
            + self._pf_allocs.total_dev_bytes()
            + self._logits_alloc.total_dev_bytes()
            + self._batch_inj_alloc.total_dev_bytes();
    }

    fn ensure_logits_rows(&mut self, rows: usize) -> Result<()> {
        if rows <= self.logits_cap_rows {
            return Ok(());
        }
        let new_cap = rows.max(DFLASH_MAX_DRAFT_ROWS);
        let mut fresh = AllocLedger::default();
        let logits = fresh
            .alloc_dev(new_cap * (self.target.n_vocab as usize) * 4)?
            .cast::<f32>();
        for s in &mut self.slots {
            s.destroy_graphs();
        }
        for (_, g) in self.batch_graphs.drain() {
            if !g.is_null() {
                unsafe {
                    let _ = hipGraphExecDestroy(g);
                }
            }
        }
        self.logits = logits;
        self.logits_cap_rows = new_cap;
        self._logits_alloc = fresh;
        self.update_kv_scratch_bytes();
        Ok(())
    }

    fn ensure_batch_inj_taps(&mut self) -> Result<()> {
        if !self.inj_tap[0].is_null() {
            return Ok(());
        }
        let eu = self.meta.d_model as usize;
        let mut ledger = AllocLedger::default();
        let mut taps = [ptr::null_mut::<f32>(); DFLASH_TAPS];
        for t in 0..DFLASH_TAPS {
            taps[t] = ledger.alloc_dev(DFLASH_VER_TAP_CAP * eu * 4)?.cast::<f32>();
        }
        self.inj_tap = taps;
        self._batch_inj_alloc = ledger;
        self.update_kv_scratch_bytes();
        Ok(())
    }

    /// Ensures the prefill tap & FP16 injection scratch can hold at least `rows` tokens.
    pub fn ensure_pf_tap_cap(&mut self, rows: usize) -> Result<()> {
        if rows <= self.pf_tap_cap {
            return Ok(());
        }
        let new_cap = rows.next_power_of_two();
        let mut fresh = AllocLedger::default();
        let kv_w = (self.meta.n_kv * self.meta.head_dim) as usize;
        let (pf_tap, pf_x_f16, pf_ctx_f32, pf_k_f32, pf_v_f32) =
            Self::alloc_pf_buffers(&mut fresh, new_cap, self.meta.d_model as usize, kv_w)?;
        self.pf_tap = pf_tap;
        self.pf_x_f16 = pf_x_f16;
        self.pf_ctx_f32 = pf_ctx_f32;
        self.pf_k_f32 = pf_k_f32;
        self.pf_v_f32 = pf_v_f32;
        self.pf_tap_cap = new_cap;
        self._pf_allocs = fresh;
        self.update_kv_scratch_bytes();
        Ok(())
    }

    /// Serialized byte size of a `DFKV` per-slot ring snapshot up to logical token `upto`.
    pub fn slot_ring_bytes(&self, upto: usize) -> usize {
        let kv_w = (self.meta.n_kv * self.meta.head_dim) as usize;
        let rows = upto.min(self.window());
        if rows == 0 || kv_w == 0 {
            return 0;
        }
        DFKV_HEADER_BYTES + 2 * DFLASH_LAYERS * rows * kv_w * 2
    }

    /// Captures `slot`'s contiguous FP16 K/V ring window `[max(0, upto - window)..upto)` into an
    /// opaque `DFKV` byte blob for checkpointing or exact-prompt caching.
    pub fn save_slot_ring(&self, slot: usize, upto: usize, stream: hipStream_t) -> Option<Vec<u8>> {
        let ss = self.slots.get(slot)?;
        if upto == 0 {
            return None;
        }
        let kv_w = (self.meta.n_kv * self.meta.head_dim) as usize;
        let ring_len = self.ring_len as usize;
        let rows = upto.min(self.window());
        if rows == 0 || kv_w == 0 {
            return None;
        }
        let start_pos = upto - rows;
        if start_pos < ss.ring_valid_start || upto > ss.pos {
            return None;
        }
        let ring_mask = ring_len - 1;
        let first_idx = start_pos & ring_mask;
        let tail_rows = (ring_len - first_idx).min(rows);
        let head_rows = rows - tail_rows;
        let plane_bytes = rows * kv_w * 2;
        let total_bytes = DFKV_HEADER_BYTES + 2 * DFLASH_LAYERS * plane_bytes;
        let mut out = vec![0u8; total_bytes];
        let hdr = encode_ring_header(RingBlobHeader {
            n_layers: DFLASH_LAYERS,
            kv_width: kv_w,
            start_pos: start_pos as i64,
            rows,
        });
        out[..DFKV_HEADER_BYTES].copy_from_slice(&hdr);
        let k_base = DFKV_HEADER_BYTES;
        let v_base = DFKV_HEADER_BYTES + DFLASH_LAYERS * plane_bytes;
        let tail_bytes = tail_rows * kv_w * 2;
        let head_bytes = head_rows * kv_w * 2;
        unsafe {
            for l in 0..DFLASH_LAYERS {
                let k_dst = out.as_mut_ptr().add(k_base + l * plane_bytes);
                let v_dst = out.as_mut_ptr().add(v_base + l * plane_bytes);
                if hipMemcpyAsync(
                    k_dst.cast::<c_void>(),
                    ss.k_ring[l].add(first_idx * kv_w).cast::<c_void>(),
                    tail_bytes,
                    hipMemcpyDeviceToHost,
                    stream,
                ) != hipSuccess
                    || hipMemcpyAsync(
                        v_dst.cast::<c_void>(),
                        ss.v_ring[l].add(first_idx * kv_w).cast::<c_void>(),
                        tail_bytes,
                        hipMemcpyDeviceToHost,
                        stream,
                    ) != hipSuccess
                {
                    return None;
                }
                if head_bytes > 0
                    && (hipMemcpyAsync(
                        k_dst.add(tail_bytes).cast::<c_void>(),
                        ss.k_ring[l].cast::<c_void>(),
                        head_bytes,
                        hipMemcpyDeviceToHost,
                        stream,
                    ) != hipSuccess
                        || hipMemcpyAsync(
                            v_dst.add(tail_bytes).cast::<c_void>(),
                            ss.v_ring[l].cast::<c_void>(),
                            head_bytes,
                            hipMemcpyDeviceToHost,
                            stream,
                        ) != hipSuccess)
                {
                    return None;
                }
            }
            if hipStreamSynchronize(stream) != hipSuccess {
                return None;
            }
        }
        Some(out)
    }

    /// Restores a previously captured `DFKV` ring blob into `slot`'s device KV rings.
    /// Synchronizes `stream` before returning so callers may drop `data` immediately.
    pub fn restore_slot_ring(
        &mut self,
        slot: usize,
        data: &[u8],
        upto: usize,
        stream: hipStream_t,
    ) -> Result<bool> {
        if slot >= self.slots.len() || data.is_empty() || upto == 0 {
            return Ok(false);
        }
        let Some(hdr) = parse_ring_header(data) else {
            return Ok(false);
        };
        let kv_w = (self.meta.n_kv * self.meta.head_dim) as usize;
        let ring_len = self.ring_len as usize;
        if hdr.n_layers != DFLASH_LAYERS
            || hdr.kv_width != kv_w
            || hdr.rows > ring_len
            || (hdr.start_pos as usize) + hdr.rows != upto
        {
            return Ok(false);
        }
        let start_pos = hdr.start_pos as usize;
        let rows = hdr.rows;
        let ring_mask = ring_len - 1;
        let first_idx = start_pos & ring_mask;
        let tail_rows = (ring_len - first_idx).min(rows);
        let head_rows = rows - tail_rows;
        let plane_bytes = rows * kv_w * 2;
        let k_base = DFKV_HEADER_BYTES;
        let v_base = DFKV_HEADER_BYTES + DFLASH_LAYERS * plane_bytes;
        let tail_bytes = tail_rows * kv_w * 2;
        let head_bytes = head_rows * kv_w * 2;
        let k_ring = self.slots[slot].k_ring;
        let v_ring = self.slots[slot].v_ring;
        unsafe {
            for l in 0..DFLASH_LAYERS {
                let k_src = data.as_ptr().add(k_base + l * plane_bytes);
                let v_src = data.as_ptr().add(v_base + l * plane_bytes);
                if hipMemcpyAsync(
                    k_ring[l].add(first_idx * kv_w).cast::<c_void>(),
                    k_src.cast::<c_void>(),
                    tail_bytes,
                    hipMemcpyHostToDevice,
                    stream,
                ) != hipSuccess
                    || hipMemcpyAsync(
                        v_ring[l].add(first_idx * kv_w).cast::<c_void>(),
                        v_src.cast::<c_void>(),
                        tail_bytes,
                        hipMemcpyHostToDevice,
                        stream,
                    ) != hipSuccess
                {
                    return Err(CoreError::KernelError {
                        code: -1,
                        message: "dflash: restore_slot_ring H2D failed".into(),
                    });
                }
                if head_bytes > 0
                    && (hipMemcpyAsync(
                        k_ring[l].cast::<c_void>(),
                        k_src.add(tail_bytes).cast::<c_void>(),
                        head_bytes,
                        hipMemcpyHostToDevice,
                        stream,
                    ) != hipSuccess
                        || hipMemcpyAsync(
                            v_ring[l].cast::<c_void>(),
                            v_src.add(tail_bytes).cast::<c_void>(),
                            head_bytes,
                            hipMemcpyHostToDevice,
                            stream,
                        ) != hipSuccess)
                {
                    return Err(CoreError::KernelError {
                        code: -1,
                        message: "dflash: restore_slot_ring wrap H2D failed".into(),
                    });
                }
            }
            if hipStreamSynchronize(stream) != hipSuccess {
                return Err(CoreError::KernelError {
                    code: -1,
                    message: "dflash: restore_slot_ring sync failed".into(),
                });
            }
        }
        self.slots[slot].ring_valid_start = start_pos;
        self.slots[slot].pos = upto;
        Ok(true)
    }

    #[inline]
    fn shortlist_enabled(&self) -> bool {
        !self.q2_head_short.is_null() || self.shortlist.is_active(self.target.n_vocab)
    }

    #[inline]
    fn shortlist_contains(&self, tok: i32) -> bool {
        let nv = self.target.n_vocab;
        if tok < 0 || tok >= nv {
            return true;
        }
        if !self.shortlist_bits.is_empty() {
            let u = tok as usize;
            return ((self.shortlist_bits[u >> 6] >> (u & 63)) & 1) != 0;
        }
        self.shortlist.contains(tok, nv)
    }

    pub fn reset_slot(&mut self, slot: usize) {
        let sl_active = self.shortlist_enabled();
        if let Some(s) = self.slots.get_mut(slot) {
            s.pos = 0;
            s.ring_valid_start = 0;
            s.use_shortlist = sl_active;
            s.seen_toks = 0;
            s.miss_toks = 0;
        }
    }

    /// Observe prompt or generated tokens on `slot` for automatic shortlist fallback:
    /// if a slot's out-of-shortlist rate exceeds 5% (with at least 4 misses, e.g. CJK/Cyrillic/
    /// Arabic/multilingual turns), switches `slot` cleanly to the full vocabulary `q2_head` graph
    /// while ignoring isolated rare English/technical words.
    pub fn observe_tokens(&mut self, slot: usize, toks: &[i32]) {
        if !self.shortlist_enabled() || slot >= self.slots.len() || !self.slots[slot].use_shortlist
        {
            return;
        }
        let mut misses = 0usize;
        for &t in toks {
            if !self.shortlist_contains(t) {
                misses += 1;
            }
        }
        let s = &mut self.slots[slot];
        s.seen_toks += toks.len();
        s.miss_toks += misses;
        if s.miss_toks >= 4 && s.miss_toks * 20 > s.seen_toks {
            s.use_shortlist = false;
        }
    }

    #[inline]
    pub fn slot_uses_shortlist(&self, slot: usize) -> bool {
        self.slots
            .get(slot)
            .map(|s| s.use_shortlist)
            .unwrap_or(false)
    }

    pub fn slot_pos(&self, slot: usize) -> usize {
        self.slots.get(slot).map(|s| s.pos).unwrap_or(0)
    }

    pub fn truncate_slot(&mut self, slot: usize, new_pos: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.pos = s.pos.min(new_pos);
            if s.pos < s.ring_valid_start {
                s.ring_valid_start = s.pos;
            }
        }
    }

    /// Copy the active K/V ring contents from `src` to `dst` when reusing a cross-slot prefix.
    pub fn copy_slot(
        &mut self,
        src: usize,
        dst: usize,
        upto_pos: usize,
        stream: hipStream_t,
    ) -> Result<()> {
        if src == dst || src >= self.slots.len() || dst >= self.slots.len() {
            return Ok(());
        }
        let kv_w = (self.meta.n_kv * self.meta.head_dim) as usize;
        let ring_bytes = (self.ring_len as usize) * kv_w * 2;
        let src_k = self.slots[src].k_ring;
        let src_v = self.slots[src].v_ring;
        let src_valid_start = self.slots[src].ring_valid_start;
        let src_short = self.slots[src].use_shortlist;
        let src_seen = self.slots[src].seen_toks;
        let src_miss = self.slots[src].miss_toks;
        let dst_k = self.slots[dst].k_ring;
        let dst_v = self.slots[dst].v_ring;
        for l in 0..DFLASH_LAYERS {
            unsafe {
                let rc1 = hipMemcpyAsync(
                    dst_k[l].cast::<c_void>(),
                    src_k[l].cast::<c_void>(),
                    ring_bytes,
                    hipMemcpyDeviceToDevice,
                    stream,
                );
                let rc2 = hipMemcpyAsync(
                    dst_v[l].cast::<c_void>(),
                    src_v[l].cast::<c_void>(),
                    ring_bytes,
                    hipMemcpyDeviceToDevice,
                    stream,
                );
                if rc1 != hipSuccess || rc2 != hipSuccess {
                    return Err(CoreError::KernelError {
                        code: -1,
                        message: "dflash: copy_slot ring memcpy failed".into(),
                    });
                }
            }
        }
        self.slots[dst].pos = upto_pos;
        self.slots[dst].ring_valid_start = src_valid_start.min(upto_pos);
        self.slots[dst].use_shortlist = src_short;
        self.slots[dst].seen_toks = src_seen;
        self.slots[dst].miss_toks = src_miss;
        Ok(())
    }

    unsafe fn mm_preq8(&self, m: &DfMat, y: *mut f32, cols: i32, stream: *mut c_void) {
        if !m.d_tiled.is_null() && (m.qtype == 12 || m.qtype == 14) && cols <= 32 {
            let wp = [m.d_tiled.cast::<c_void>() as *const c_void];
            let yp = [y];
            let mo = [m.n_out];
            if (self.ffi.gemv_tiled_multi)(
                ptr::null_mut(),
                m.qtype,
                1,
                wp.as_ptr(),
                yp.as_ptr(),
                mo.as_ptr(),
                self.x_q8.cast::<c_void>(),
                m.n_in,
                cols,
                stream,
            ) != 0
            {
                return;
            }
        }
        let _ = (self.ffi.mmvq)(
            self.tk_ctx,
            m.qtype,
            m.d.cast::<c_void>(),
            self.x_q8.cast::<c_void>(),
            y,
            m.n_in,
            m.n_out,
            cols,
            stream,
        );
    }

    unsafe fn mm_tiled_set(
        &self,
        mats: &[&DfMat],
        ys: &[*mut f32],
        cols: i32,
        stream: *mut c_void,
    ) {
        debug_assert_eq!(mats.len(), ys.len());
        if mats.is_empty() {
            return;
        }
        let qt = mats[0].qtype;
        let nin = mats[0].n_in;
        if (qt == 12 || qt == 14)
            && cols <= 32
            && mats.len() <= 8
            && mats
                .iter()
                .all(|m| !m.d_tiled.is_null() && m.qtype == qt && m.n_in == nin)
        {
            let mut wp = [ptr::null::<c_void>(); 8];
            let mut yp = [ptr::null_mut::<f32>(); 8];
            let mut mo = [0i32; 8];
            for (i, m) in mats.iter().enumerate() {
                wp[i] = m.d_tiled.cast::<c_void>();
                yp[i] = ys[i];
                mo[i] = m.n_out;
            }
            if (self.ffi.gemv_tiled_multi)(
                ptr::null_mut(),
                qt,
                mats.len() as i32,
                wp.as_ptr(),
                yp.as_ptr(),
                mo.as_ptr(),
                self.x_q8.cast::<c_void>(),
                nin,
                cols,
                stream,
            ) != 0
            {
                return;
            }
        }
        for (m, &y) in mats.iter().zip(ys.iter()) {
            self.mm_preq8(m, y, cols, stream);
        }
    }

    /// Inject `n_rows` bulk prefill feature rows already written into `pf_tap_buf(0..5)` into
    /// `slot`'s 5-layer FP16 K/V rings starting at `pos0`.
    pub fn inject_prefill(
        &mut self,
        slot: usize,
        pos0: usize,
        n_rows: usize,
        stream: hipStream_t,
    ) -> Result<()> {
        if n_rows == 0 || slot >= self.slots.len() {
            return Ok(());
        }
        if n_rows > self.pf_tap_cap {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "dflash: inject_prefill n_rows={n_rows} > cap={}",
                    self.pf_tap_cap
                ),
            });
        }
        let st = stream.cast::<c_void>();
        let e = self.meta.d_model;
        let kv_w = self.meta.n_kv * self.meta.head_dim;
        let rows = n_rows as i32;
        let k_ring = self.slots[slot].k_ring;
        let v_ring = self.slots[slot].v_ring;

        unsafe {
            // 1. Project & sum 5 taps into pf_ctx_f32 via FP16 WMMA GEMM
            for t in 0..DFLASH_TAPS {
                let beta = if t == 0 { 0.0f32 } else { 1.0f32 };
                let _ = (self.ffi.gemm_f16)(
                    ptr::null_mut(),
                    self.pf_tap[t],
                    self.pf_x_f16,
                    self.tap_proj_f16[t],
                    self.pf_ctx_f32,
                    rows,
                    e,
                    e,
                    beta,
                    st,
                );
            }
            // 2. enc.output_norm (RMSNorm) on pf_ctx_f32
            let _ = (self.ffi.rms_rows_q8)(
                ptr::null_mut(),
                self.pf_ctx_f32,
                self.tap_norm,
                self.pf_ctx_f32,
                ptr::null_mut(),
                e,
                rows,
                self.meta.rms_eps,
                st,
            );
            // 3. Set device pos0 once, then project K/V per layer via FP16 WMMA and store into ring
            let _ = (self.ffi.set_i32)(ptr::null_mut(), self.inj_pos_d, pos0 as i32, st);
            for l in 0..DFLASH_LAYERS {
                let lay = &self.layers[l];
                let x_src = if l == 0 {
                    self.pf_ctx_f32 as *const f32
                } else {
                    ptr::null()
                };
                let _ = (self.ffi.gemm_f16)(
                    ptr::null_mut(),
                    x_src,
                    self.pf_x_f16,
                    lay.wk_f16,
                    self.pf_k_f32,
                    rows,
                    kv_w,
                    e,
                    0.0,
                    st,
                );
                let _ = (self.ffi.gemm_f16)(
                    ptr::null_mut(),
                    ptr::null(),
                    self.pf_x_f16,
                    lay.wv_f16,
                    self.pf_v_f32,
                    rows,
                    kv_w,
                    e,
                    0.0,
                    st,
                );
                let _ = (self.ffi.qk_norm_rope)(
                    ptr::null_mut(),
                    self.pf_k_f32,
                    lay.k_norm,
                    self.meta.n_kv,
                    self.meta.head_dim,
                    rows,
                    self.inj_pos_d,
                    self.meta.layer_rope_theta(l),
                    self.meta.rms_eps,
                    st,
                );
                let _ = (self.ffi.kv_store_f16)(
                    ptr::null_mut(),
                    self.pf_k_f32,
                    self.pf_v_f32,
                    k_ring[l].cast::<c_void>(),
                    v_ring[l].cast::<c_void>(),
                    kv_w,
                    kv_w,
                    rows,
                    self.inj_pos_d,
                    self.ring_len,
                    st,
                );
            }
        }
        let ring_len = self.ring_len as usize;
        self.slots[slot].note_written(pos0, n_rows, ring_len);
        Ok(())
    }

    /// Inject `n_rows` (`1..=32`) verify/decode feature rows already written into `ver_tap_buf(0..5)`
    /// starting at row `0` into `slot`'s 5-layer FP16 K/V rings starting at `pos0`.
    pub fn inject_verify(
        &mut self,
        slot: usize,
        pos0: usize,
        n_rows: usize,
        stream: hipStream_t,
    ) -> Result<()> {
        self.inject_verify_at(slot, 0, pos0, n_rows, stream)
    }

    /// Inject `n_rows` (`1..=32`) verify/decode feature rows already written into `ver_tap_buf(0..5)`
    /// starting at `tap_row0` into `slot`'s 5-layer FP16 K/V rings starting at `pos0`.
    pub fn inject_verify_at(
        &mut self,
        slot: usize,
        tap_row0: usize,
        pos0: usize,
        n_rows: usize,
        stream: hipStream_t,
    ) -> Result<()> {
        if n_rows == 0 || slot >= self.slots.len() {
            return Ok(());
        }
        if tap_row0 + n_rows > DFLASH_VER_TAP_CAP {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "dflash: inject_verify_at tap_row0={tap_row0} + n_rows={n_rows} > {DFLASH_VER_TAP_CAP}"
                ),
            });
        }
        let eu = self.meta.d_model as usize;
        if std::env::var("TALUS_DFLASH_USE_PF_INJECT").as_deref() == Ok("1") {
            let bytes = n_rows * eu * 4;
            for t in 0..DFLASH_TAPS {
                unsafe {
                    let _ = hipMemcpyAsync(
                        self.pf_tap[t].cast::<c_void>(),
                        self.ver_tap[t].add(tap_row0 * eu).cast::<c_void>(),
                        bytes,
                        hipMemcpyDeviceToDevice,
                        stream,
                    );
                }
            }
            return self.inject_prefill(slot, pos0, n_rows, stream);
        }
        let st = stream.cast::<c_void>();
        let e = self.meta.d_model;
        let count = n_rows as i32;
        let k_ring = self.slots[slot].k_ring;
        let v_ring = self.slots[slot].v_ring;

        unsafe {
            let _ = (self.ffi.set_i32)(ptr::null_mut(), self.inj_pos_d, pos0 as i32, st);
            let taps: [*const f32; DFLASH_TAPS] = [
                self.ver_tap[0].add(tap_row0 * eu),
                self.ver_tap[1].add(tap_row0 * eu),
                self.ver_tap[2].add(tap_row0 * eu),
                self.ver_tap[3].add(tap_row0 * eu),
                self.ver_tap[4].add(tap_row0 * eu),
            ];
            let _ = (self.ffi.quant_taps5_q8)(
                ptr::null_mut(),
                taps.as_ptr(),
                self.x_q8.cast::<c_void>(),
                e,
                count,
                st,
            );
            self.mm_preq8(&self.fc_full, self.ctx_vec, count, st);
            let _ = (self.ffi.rms_rows_q8)(
                ptr::null_mut(),
                self.ctx_vec,
                self.tap_norm,
                self.ctx_vec,
                self.x_q8.cast::<c_void>(),
                e,
                count,
                self.meta.rms_eps,
                st,
            );
            self.inject_project_kv_all_layers(count, st);
            self.scatter_kv_to_slot(k_ring, v_ring, 0, count, self.inj_pos_d, st);
        }
        let ring_len = self.ring_len as usize;
        self.slots[slot].note_written(pos0, n_rows, ring_len);
        Ok(())
    }

    /// Batch-injects verified feature rows for multiple slots `(slot, tap_row0, n_rows, pos0)`
    /// in a single weight pass (`fc_full` + all 5 layers' `wk`/`wv` read once).
    pub fn inject_verify_batch(
        &mut self,
        items: &[(usize, usize, usize, usize)],
        stream: hipStream_t,
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 {
            let (slot, row0, n_rows, pos0) = items[0];
            return self.inject_verify_at(slot, row0, pos0, n_rows, stream);
        }
        if items.len() > 8 {
            for chunk in items.chunks(8) {
                self.inject_verify_batch(chunk, stream)?;
            }
            return Ok(());
        }
        let total_rows: usize = items.iter().map(|&(_, _, n, _)| n).sum();
        if total_rows == 0 {
            return Ok(());
        }
        if total_rows > DFLASH_VER_TAP_CAP {
            for &(slot, row0, n_rows, pos0) in items {
                self.inject_verify_at(slot, row0, pos0, n_rows, stream)?;
            }
            return Ok(());
        }
        self.ensure_batch_inj_taps()?;
        let st = stream.cast::<c_void>();
        let e = self.meta.d_model;
        let eu = e as usize;
        let mut offsets = [0usize; 8];
        let mut off = 0usize;
        unsafe {
            for (i, &(slot, row0, n_rows, pos0)) in items.iter().enumerate() {
                if slot >= self.slots.len() || row0 + n_rows > DFLASH_VER_TAP_CAP {
                    return Err(CoreError::InvalidArgument {
                        reason: format!(
                            "dflash: inject_verify_batch invalid item (slot={slot}, row0={row0}, n_rows={n_rows})"
                        ),
                    });
                }
                offsets[i] = off;
                *self.inj_pos_h.add(i) = pos0 as i32;
                if n_rows > 0 {
                    let bytes = n_rows * eu * 4;
                    for t in 0..DFLASH_TAPS {
                        let _ = hipMemcpyAsync(
                            self.inj_tap[t].add(off * eu).cast::<c_void>(),
                            self.ver_tap[t].add(row0 * eu).cast::<c_void>(),
                            bytes,
                            hipMemcpyDeviceToDevice,
                            stream,
                        );
                    }
                    off += n_rows;
                }
            }
            let _ = hipMemcpyAsync(
                self.inj_pos_d.cast::<c_void>(),
                self.inj_pos_h.cast::<c_void>(),
                items.len() * 4,
                hipMemcpyHostToDevice,
                stream,
            );
            let count = total_rows as i32;
            let taps: [*const f32; DFLASH_TAPS] = [
                self.inj_tap[0],
                self.inj_tap[1],
                self.inj_tap[2],
                self.inj_tap[3],
                self.inj_tap[4],
            ];
            let _ = (self.ffi.quant_taps5_q8)(
                ptr::null_mut(),
                taps.as_ptr(),
                self.x_q8.cast::<c_void>(),
                e,
                count,
                st,
            );
            self.mm_preq8(&self.fc_full, self.ctx_vec, count, st);
            let _ = (self.ffi.rms_rows_q8)(
                ptr::null_mut(),
                self.ctx_vec,
                self.tap_norm,
                self.ctx_vec,
                self.x_q8.cast::<c_void>(),
                e,
                count,
                self.meta.rms_eps,
                st,
            );
            self.inject_project_kv_all_layers(count, st);
            for (i, &(slot, _, n_rows, _)) in items.iter().enumerate() {
                if n_rows == 0 {
                    continue;
                }
                let k_ring = self.slots[slot].k_ring;
                let v_ring = self.slots[slot].v_ring;
                self.scatter_kv_to_slot(
                    k_ring,
                    v_ring,
                    offsets[i],
                    n_rows as i32,
                    self.inj_pos_d.add(i),
                    st,
                );
            }
        }
        let ring_len = self.ring_len as usize;
        for &(slot, _, n_rows, pos0) in items {
            self.slots[slot].note_written(pos0, n_rows, ring_len);
        }
        Ok(())
    }

    unsafe fn inject_project_kv_all_layers(&self, count: i32, st: *mut c_void) {
        let mut q4_m: Vec<&DfMat> = Vec::with_capacity(2 * DFLASH_LAYERS);
        let mut q4_y: Vec<*mut f32> = Vec::with_capacity(2 * DFLASH_LAYERS);
        let mut q6_m: Vec<&DfMat> = Vec::with_capacity(2 * DFLASH_LAYERS);
        let mut q6_y: Vec<*mut f32> = Vec::with_capacity(2 * DFLASH_LAYERS);
        for l in 0..DFLASH_LAYERS {
            let lay = &self.layers[l];
            for (m, y) in [(&lay.wk, self.k_inj[l]), (&lay.wv, self.v_inj[l])] {
                if m.qtype == 12 {
                    q4_m.push(m);
                    q4_y.push(y);
                } else if m.qtype == 14 {
                    q6_m.push(m);
                    q6_y.push(y);
                } else {
                    self.mm_preq8(m, y, count, st);
                }
            }
        }
        for chunk in (0..q4_m.len()).step_by(8) {
            let end = (chunk + 8).min(q4_m.len());
            self.mm_tiled_set(&q4_m[chunk..end], &q4_y[chunk..end], count, st);
        }
        for chunk in (0..q6_m.len()).step_by(8) {
            let end = (chunk + 8).min(q6_m.len());
            self.mm_tiled_set(&q6_m[chunk..end], &q6_y[chunk..end], count, st);
        }
    }

    unsafe fn scatter_kv_to_slot(
        &self,
        k_ring: [*mut u16; DFLASH_LAYERS],
        v_ring: [*mut u16; DFLASH_LAYERS],
        row_off: usize,
        count: i32,
        pos_d: *const i32,
        st: *mut c_void,
    ) {
        let kv_w = (self.meta.n_kv * self.meta.head_dim) as usize;
        let mut k_ptrs = [ptr::null_mut::<f32>(); DFLASH_LAYERS];
        let mut v_ptrs = [ptr::null::<f32>(); DFLASH_LAYERS];
        let mut kn_ptrs = [ptr::null::<f32>(); DFLASH_LAYERS];
        let mut kr_ptrs = [ptr::null_mut::<c_void>(); DFLASH_LAYERS];
        let mut vr_ptrs = [ptr::null_mut::<c_void>(); DFLASH_LAYERS];
        for l in 0..DFLASH_LAYERS {
            k_ptrs[l] = self.k_inj[l].add(row_off * kv_w);
            v_ptrs[l] = self.v_inj[l].add(row_off * kv_w) as *const f32;
            kn_ptrs[l] = self.layers[l].k_norm as *const f32;
            kr_ptrs[l] = k_ring[l].cast::<c_void>();
            vr_ptrs[l] = v_ring[l].cast::<c_void>();
        }
        let _ = (self.ffi.inject_kv_scatter_f16_ex)(
            ptr::null_mut(),
            DFLASH_LAYERS as i32,
            k_ptrs.as_ptr(),
            v_ptrs.as_ptr(),
            kn_ptrs.as_ptr(),
            kr_ptrs.as_ptr(),
            vr_ptrs.as_ptr(),
            self.meta.n_kv,
            self.meta.head_dim,
            count,
            pos_d,
            self.ring_len,
            self.meta.rope_theta,
            self.meta.rms_eps,
            self.meta.no_rope_mask,
            st,
        );
    }

    /// Record the 5-layer DFlash2 body + head + selector for `ng` batched slots (`1..=DFLASH_MAX_BATCH`).
    /// When `ng == 1`, every kernel launch matches solo execution with zero extra overhead.
    unsafe fn record_draft_slots(
        &self,
        slots: &[usize],
        b: i32,
        use_short: bool,
        stream: hipStream_t,
    ) -> Result<()> {
        let ng = slots.len();
        debug_assert!((1..=DFLASH_MAX_BATCH).contains(&ng));
        let st = stream.cast::<c_void>();
        let bu = b as usize;
        let b1 = b - 1;
        let b1u = b1 as usize;
        let rows = (ng as i32) * b;
        let hrows = (ng as i32) * b1;
        let e = self.meta.d_model;
        let eu = e as usize;
        let h = self.meta.n_heads;
        let hkv = self.meta.n_kv;
        let hd = self.meta.head_dim;
        let q_w = (h * hd) as usize;
        let kv_w = (hkv * hd) as usize;
        let ff = self.meta.d_ff;
        let eps = self.meta.rms_eps;
        let sc = 1.0f32 / (hd as f32).sqrt();
        let attn_rows = if self.meta.causal { -b } else { b };
        let conv_rows = if b == 16 { -rows } else { rows };
        let ksize = self.meta.conv_kernel;
        let fuse_wo_q8 = q_w == eu;
        let topk = self.meta.selector_top_k as usize;
        let rank = self.meta.selector_rank as usize;

        // 1. Assemble [anchor, mask, ..., mask] per slot and embed via target's embedding table
        for g in 0..ng {
            if (self.ffi.block_tokens)(
                ptr::null_mut(),
                self.anchor_d.add(g),
                self.block_tok.add(g * bu),
                b,
                self.meta.mask_token_id,
                st,
            ) != 0
            {
                return Err(CoreError::KernelError {
                    code: -1,
                    message: "dflash: block_tokens failed".into(),
                });
            }
        }
        if (self.ffi.embed_rows)(
            ptr::null_mut(),
            self.target.embed_qtype,
            self.target.embed_ptr,
            self.target.embed_row_bytes,
            self.block_tok,
            rows as i64,
            e as i64,
            self.x,
            st,
        ) != 0
        {
            return Err(CoreError::KernelError {
                code: -1,
                message: "dflash: embed_rows failed".into(),
            });
        }

        // Initial RMSNorm for layer 0
        let _ = (self.ffi.rms_rows_q8)(
            ptr::null_mut(),
            self.x,
            self.layers[0].norm_q,
            self.h_q,
            self.x_q8.cast::<c_void>(),
            e,
            rows,
            eps,
            st,
        );

        // 2. 5-layer DFlash2 transformer body (all GEMVs batched across all `rows = ng * b`)
        for l in 0..DFLASH_LAYERS {
            let lay = &self.layers[l];
            self.mm_preq8(&lay.w_dyn, self.dyn_w, rows, st);
            let _ = (self.ffi.dyn_conv_k_q8)(
                ptr::null_mut(),
                self.h_q,
                self.dyn_w,
                lay.conv_base,
                self.conv_out,
                self.x_q8.cast::<c_void>(),
                e,
                conv_rows,
                self.meta.conv_group,
                0,
                ksize,
                st,
            );
            if lay.wq.qtype == lay.wk.qtype && lay.wk.qtype == lay.wv.qtype {
                self.mm_tiled_set(
                    &[&lay.wq, &lay.wk, &lay.wv],
                    &[self.q, self.k, self.v],
                    rows,
                    st,
                );
            } else if lay.wq.qtype == lay.wk.qtype {
                self.mm_tiled_set(&[&lay.wq, &lay.wk], &[self.q, self.k], rows, st);
                self.mm_preq8(&lay.wv, self.v, rows, st);
            } else {
                self.mm_preq8(&lay.wq, self.q, rows, st);
                self.mm_preq8(&lay.wk, self.k, rows, st);
                self.mm_preq8(&lay.wv, self.v, rows, st);
            }

            let theta = self.meta.layer_rope_theta(l);
            let win = self.meta.layer_window(l, self.ring_len);
            for (g, &slot_idx) in slots.iter().enumerate() {
                let k_ring = self.slots[slot_idx].k_ring;
                let v_ring = self.slots[slot_idx].v_ring;
                let qg = self.q.add(g * bu * q_w);
                let kg = self.k.add(g * bu * kv_w);
                let vg = self.v.add(g * bu * kv_w);
                let attg = self.att.add(g * bu * q_w);
                let posg = self.pos_d.add(g);
                let _ = (self.ffi.qk_norm_rope)(
                    ptr::null_mut(),
                    qg,
                    lay.q_norm,
                    h,
                    hd,
                    b,
                    posg,
                    theta,
                    eps,
                    st,
                );
                let _ = (self.ffi.qk_norm_rope)(
                    ptr::null_mut(),
                    kg,
                    lay.k_norm,
                    hkv,
                    hd,
                    b,
                    posg,
                    theta,
                    eps,
                    st,
                );
                let _ = (self.ffi.kv_store_f16)(
                    ptr::null_mut(),
                    kg,
                    vg,
                    k_ring[l].cast::<c_void>(),
                    v_ring[l].cast::<c_void>(),
                    kv_w as i32,
                    kv_w as i32,
                    b,
                    posg,
                    self.ring_len,
                    st,
                );
                let wo_q8 = if fuse_wo_q8 {
                    self.x_q8.add(g * bu * self.q8_row_bytes_e).cast::<c_void>()
                } else {
                    ptr::null_mut()
                };
                let rc = (self.ffi.block_attn_f16_q8)(
                    ptr::null_mut(),
                    qg,
                    k_ring[l].cast::<c_void>(),
                    v_ring[l].cast::<c_void>(),
                    posg,
                    h,
                    hkv,
                    hd,
                    self.ring_len,
                    win,
                    sc,
                    attn_rows,
                    self.att_part,
                    attg,
                    wo_q8,
                    st,
                );
                if rc != 0 {
                    return Err(CoreError::KernelError {
                        code: rc,
                        message: format!("dflash: block_attn_f16_q8 failed ({rc})"),
                    });
                }
            }
            if !fuse_wo_q8 {
                let _ = (self.ffi.quantize_q8_1)(
                    self.tk_ctx,
                    self.att,
                    self.x_q8.cast::<c_void>(),
                    q_w as i32,
                    rows,
                    st,
                );
            }
            self.mm_preq8(&lay.wo, self.ffn_out, rows, st);
            let _ = (self.ffi.conv_add_norm_k_q8)(
                ptr::null_mut(),
                self.ffn_out,
                self.dyn_w,
                lay.conv_base,
                self.x,
                lay.norm_ffn,
                self.h_q,
                self.x_q8.cast::<c_void>(),
                e,
                conv_rows,
                self.meta.conv_group,
                ksize,
                eps,
                st,
            );

            self.mm_preq8(&lay.w_ffn_dyn, self.dyn_f, rows, st);
            let _ = (self.ffi.dyn_conv_k_q8)(
                ptr::null_mut(),
                self.h_q,
                self.dyn_f,
                lay.ffn_conv_base,
                self.conv_out,
                self.x_q8.cast::<c_void>(),
                e,
                conv_rows,
                self.meta.conv_group,
                0,
                ksize,
                st,
            );
            if lay.wgate.qtype == lay.wup.qtype {
                self.mm_tiled_set(&[&lay.wgate, &lay.wup], &[self.g_buf, self.u_buf], rows, st);
            } else {
                self.mm_preq8(&lay.wgate, self.g_buf, rows, st);
                self.mm_preq8(&lay.wup, self.u_buf, rows, st);
            }
            let _ = (self.ffi.swiglu_q8)(
                ptr::null_mut(),
                self.g_buf,
                self.u_buf,
                self.s_buf,
                self.x_q8.cast::<c_void>(),
                (rows as i64) * (ff as i64),
                st,
            );
            self.mm_preq8(&lay.wdown, self.ffn_out, rows, st);
            let next_norm = if l + 1 < DFLASH_LAYERS {
                self.layers[l + 1].norm_q
            } else {
                self.out_norm
            };
            let _ = (self.ffi.conv_add_norm_k_q8)(
                ptr::null_mut(),
                self.ffn_out,
                self.dyn_f,
                lay.ffn_conv_base,
                self.x,
                next_norm,
                self.h_q,
                self.x_q8.cast::<c_void>(),
                e,
                conv_rows,
                self.meta.conv_group,
                ksize,
                eps,
                st,
            );
        }

        // 3. Compact rows [1..b-1] per slot into h_x_q8 for selector_hidden + LM head
        for g in 0..ng {
            let _ = hipMemcpyAsync(
                self.h_x_q8
                    .add(g * b1u * self.q8_row_bytes_e)
                    .cast::<c_void>(),
                self.x_q8
                    .add((g * bu + 1) * self.q8_row_bytes_e)
                    .cast::<c_void>(),
                b1u * self.q8_row_bytes_e,
                hipMemcpyDeviceToDevice,
                stream,
            );
        }
        // Selector hidden projection -> trans_gate[1 .. 1 + hrows]
        let _ = (self.ffi.mmvq)(
            self.tk_ctx,
            self.sel_hidden.qtype,
            self.sel_hidden.d.cast::<c_void>(),
            self.h_x_q8.cast::<c_void>(),
            self.trans_gate.add(rank),
            e,
            self.meta.selector_rank,
            hrows,
            st,
        );
        // LM head logits on rows [1..b-1] across all slots
        let full_nv = self.target.n_vocab;
        let (q2_ptr, nv, map_ptr, prefix_rows, tail_delta) =
            if use_short && !self.q2_head_short.is_null() {
                (
                    self.q2_head_short,
                    self.shortlist_map_nv,
                    self.shortlist_map_d as *const i32,
                    0,
                    0,
                )
            } else if use_short && !self.q2_head.is_null() && self.shortlist.is_active(full_nv) {
                let (nv_eff, p_rows, t_delta) = self.shortlist.kernel_params(full_nv);
                (self.q2_head, nv_eff, ptr::null(), p_rows, t_delta)
            } else {
                (self.q2_head, full_nv, ptr::null(), 0, 0)
            };
        if !q2_ptr.is_null() {
            let _ = (self.ffi.gemv_q2_head_sub)(
                self.tk_ctx,
                q2_ptr.cast::<c_void>(),
                self.h_x_q8.cast::<c_void>(),
                self.logits,
                e,
                nv,
                hrows,
                prefix_rows,
                tail_delta,
                st,
            );
        } else {
            let _ = (self.ffi.mmvq)(
                self.tk_ctx,
                self.target.lm_head_qtype,
                self.target.lm_head_ptr,
                self.h_x_q8.cast::<c_void>(),
                self.logits,
                e,
                full_nv,
                hrows,
                st,
            );
        }

        let exact_head = if !q2_ptr.is_null() && matches!(self.target.lm_head_qtype, 8 | 14) {
            self.target.lm_head_ptr
        } else {
            ptr::null()
        };
        if self.meta.selector_top_k == 32 {
            let _ = (self.ffi.top32_batched_sub)(
                ptr::null_mut(),
                self.logits,
                nv,
                ng as i32,
                b1,
                map_ptr,
                exact_head,
                self.target.lm_head_qtype,
                self.h_x_q8.cast::<c_void>(),
                e,
                self.cand_d,
                self.unary_d,
                self.tk_scratch_v,
                self.tk_scratch_i,
                prefix_rows,
                tail_delta,
                st,
            );
            for g in 0..ng {
                let _ = (self.ffi.select_chain32_q)(
                    ptr::null_mut(),
                    self.cand_d.add(g * bu * topk),
                    self.unary_d.add(g * bu * topk),
                    self.trans_gate.add(g * b1u * rank),
                    self.trans_pred.cast::<c_void>(),
                    self.trans_succ.cast::<c_void>(),
                    self.anchor_d.add(g),
                    self.draft_tok_d.add(g * bu),
                    self.draft_score_d.add(g * bu),
                    self.draft_q_d.add(g * bu * topk),
                    self.tau_d,
                    self.seed_d,
                    self.ctr_d,
                    b1,
                    st,
                );
            }
        } else {
            let _ = (self.ffi.top16_batched_sub)(
                ptr::null_mut(),
                self.logits,
                nv,
                ng as i32,
                b1,
                map_ptr,
                exact_head,
                self.target.lm_head_qtype,
                self.h_x_q8.cast::<c_void>(),
                e,
                self.cand_d,
                self.unary_d,
                self.tk_scratch_v,
                self.tk_scratch_i,
                prefix_rows,
                tail_delta,
                st,
            );
            for g in 0..ng {
                let _ = (self.ffi.select_chain16_q)(
                    ptr::null_mut(),
                    self.cand_d.add(g * bu * topk),
                    self.unary_d.add(g * bu * topk),
                    self.trans_gate.add(g * b1u * rank),
                    self.trans_pred.cast::<c_void>(),
                    self.trans_succ.cast::<c_void>(),
                    self.anchor_d.add(g),
                    self.draft_tok_d.add(g * bu),
                    self.draft_score_d.add(g * bu),
                    self.draft_q_d.add(g * bu * topk),
                    self.tau_d,
                    self.seed_d,
                    self.ctr_d,
                    b1,
                    st,
                );
            }
        }
        Ok(())
    }

    /// Draft up to `max_drafts` tokens for `slot` starting from `anchor` at KV position `pos`.
    /// Uses a captured HIP graph per `(slot, block_size, shortlist)` for minimal launch overhead.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_solo(
        &mut self,
        slot: usize,
        anchor: i32,
        pos: usize,
        max_drafts: usize,
        tau: f32,
        seed: u32,
        ctr: u32,
        stream: hipStream_t,
    ) -> Result<DFlashDraftOut> {
        if slot >= self.slots.len() || max_drafts == 0 {
            return Ok(DFlashDraftOut::default());
        }
        self.observe_tokens(slot, &[anchor]);
        // Non-causal (bidirectional) block-diffusion drafters trained at B=16 always run at B=16;
        // causal drafters use B=8 for max_drafts <= 7 and expand to B=16 (burst) when max_drafts >= 8.
        let b = if !self.meta.causal || max_drafts >= 8 {
            16i32.min(
                self.meta
                    .block_size
                    .max(if self.meta.causal { 16 } else { 8 }),
            )
        } else {
            8i32.min(self.meta.block_size)
        };
        let b1 = (b - 1) as usize;
        let out_n = max_drafts.min(b1);
        let pos_i32 = pos as i32;
        let topk = self.meta.selector_top_k as usize;
        let stochastic = tau > 0.0;

        unsafe {
            let _ = hipMemcpyAsync(
                self.anchor_d.cast::<c_void>(),
                (&anchor as *const i32).cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                stream,
            );
            let _ = hipMemcpyAsync(
                self.pos_d.cast::<c_void>(),
                (&pos_i32 as *const i32).cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                stream,
            );
            let _ = hipMemcpyAsync(
                self.tau_d.cast::<c_void>(),
                (&tau as *const f32).cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                stream,
            );
            let _ = hipMemcpyAsync(
                self.seed_d.cast::<c_void>(),
                (&seed as *const u32).cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                stream,
            );
            let _ = hipMemcpyAsync(
                self.ctr_d.cast::<c_void>(),
                (&ctr as *const u32).cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                stream,
            );

            let use_b16 = b == 16;
            let use_short = self.slots[slot].use_shortlist && !self.q2_head.is_null();
            if self.slots[slot].graph_stream != stream {
                self.slots[slot].destroy_graphs();
                self.slots[slot].graph_stream = stream;
            }
            let existing = match (use_b16, use_short) {
                (true, true) => self.slots[slot].draft_graph_b16_short,
                (true, false) => self.slots[slot].draft_graph_b16,
                (false, true) => self.slots[slot].draft_graph_b8_short,
                (false, false) => self.slots[slot].draft_graph_b8,
            };
            if !existing.is_null() {
                let rc = hipGraphLaunch(existing, stream);
                if rc != hipSuccess {
                    return Err(CoreError::KernelError {
                        code: rc.0 as i32,
                        message: format!("dflash: hipGraphLaunch failed ({rc:?})"),
                    });
                }
            } else {
                // Warm up eagerly once, then capture into per-slot graph
                self.record_draft_slots(&[slot], b, use_short, stream)?;
                let _ = hipStreamSynchronize(stream);
                if hipStreamBeginCapture(
                    stream,
                    hipStreamCaptureMode::hipStreamCaptureModeThreadLocal,
                ) == hipSuccess
                {
                    let rec = self.record_draft_slots(&[slot], b, use_short, stream);
                    let mut g: hipGraph_t = ptr::null_mut();
                    let ce = hipStreamEndCapture(stream, &mut g);
                    if rec.is_ok() && ce == hipSuccess && !g.is_null() {
                        let mut exec: hipGraphExec_t = ptr::null_mut();
                        let ie =
                            hipGraphInstantiate(&mut exec, g, ptr::null_mut(), ptr::null_mut(), 0);
                        let _ = hipGraphDestroy(g);
                        if ie == hipSuccess && !exec.is_null() {
                            match (use_b16, use_short) {
                                (true, true) => self.slots[slot].draft_graph_b16_short = exec,
                                (true, false) => self.slots[slot].draft_graph_b16 = exec,
                                (false, true) => self.slots[slot].draft_graph_b8_short = exec,
                                (false, false) => self.slots[slot].draft_graph_b8 = exec,
                            }
                        }
                    } else if !g.is_null() {
                        let _ = hipGraphDestroy(g);
                    }
                }
            }

            let _ = hipMemcpyAsync(
                self.draft_tok_h.cast::<c_void>(),
                self.draft_tok_d.cast::<c_void>(),
                out_n * 4,
                hipMemcpyDeviceToHost,
                stream,
            );
            let _ = hipMemcpyAsync(
                self.draft_score_h.cast::<c_void>(),
                self.draft_score_d.cast::<c_void>(),
                out_n * 4,
                hipMemcpyDeviceToHost,
                stream,
            );
            if stochastic {
                // `cand_d` rows 1..=out_n correspond to draft steps 0..out_n (`draft_q_d` rows 0..out_n).
                let _ = hipMemcpyAsync(
                    self.cand_h.cast::<c_void>(),
                    self.cand_d.add(topk).cast::<c_void>(),
                    out_n * topk * 4,
                    hipMemcpyDeviceToHost,
                    stream,
                );
                let _ = hipMemcpyAsync(
                    self.draft_q_h.cast::<c_void>(),
                    self.draft_q_d.cast::<c_void>(),
                    out_n * topk * 4,
                    hipMemcpyDeviceToHost,
                    stream,
                );
            }
            let rc = hipStreamSynchronize(stream);
            if rc != hipSuccess {
                return Err(CoreError::KernelError {
                    code: rc.0 as i32,
                    message: format!("dflash: draft_solo sync failed ({rc:?})"),
                });
            }

            let mut tokens = Vec::with_capacity(out_n);
            let mut scores = Vec::with_capacity(out_n);
            for i in 0..out_n {
                tokens.push(*self.draft_tok_h.add(i));
                scores.push(*self.draft_score_h.add(i));
            }
            let (cand, q) = if stochastic {
                let n = out_n * topk;
                let mut cv = Vec::with_capacity(n);
                let mut qv = Vec::with_capacity(n);
                for i in 0..n {
                    cv.push(*self.cand_h.add(i));
                    qv.push(*self.draft_q_h.add(i));
                }
                // Recover temperature-invariant (tau=1.0) top-1 confidence for EV-optimal stopping:
                // since q_j(tau) ∝ exp(sc_j / tau), q_j(tau)^tau ∝ exp(sc_j).
                if (tau - 1.0).abs() > 1e-3 {
                    for step in 0..out_n {
                        let row = &qv[step * topk..(step + 1) * topk];
                        let mut mx = 0.0f32;
                        let mut sum = 0.0f32;
                        for &p in row {
                            if p > 0.0 {
                                let w = p.powf(tau);
                                if w > mx {
                                    mx = w;
                                }
                                sum += w;
                            }
                        }
                        if sum > 0.0 {
                            scores[step] = mx / sum;
                        }
                    }
                }
                (cv, qv)
            } else {
                (Vec::new(), Vec::new())
            };
            if std::env::var("TALUS_DFLASH_DEBUG").as_deref() == Ok("1") {
                let preview: Vec<String> = tokens
                    .iter()
                    .zip(scores.iter())
                    .take(8)
                    .map(|(t, s)| format!("{t}({s:.2})"))
                    .collect();
                eprintln!(
                    "talus-dflash-dbg: slot={slot} pos={pos} anchor={anchor} b={b} short={use_short} tau={tau:.2} drafts=[{}]",
                    preview.join(" ")
                );
            }
            let _ = hipMemsetAsync;
            Ok(DFlashDraftOut {
                tokens,
                scores,
                cand,
                q,
                topk,
                stochastic,
            })
        }
    }

    /// Batched multi-slot greedy drafting: drafts for multiple active slots reading every DFlash2
    /// weight matrix once per chunk (up to 4 slots at `B=8` or 2 slots at `B=16`), with captured
    /// HIP graphs cached per slot-set configuration.
    pub fn draft_batch(
        &mut self,
        reqs: &[DFlashBatchReq],
        stream: hipStream_t,
    ) -> Result<Vec<DFlashDraftOut>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        if reqs.len() == 1 {
            let r = reqs[0];
            return Ok(vec![self.draft_solo(
                r.slot,
                r.anchor,
                r.pos,
                r.max_drafts,
                0.0,
                0,
                0,
                stream,
            )?]);
        }
        let b = if !self.meta.causal {
            self.meta.block_size.min(16)
        } else {
            8i32.min(self.meta.block_size)
        };
        let bu = b as usize;
        let b1 = (b - 1) as usize;
        let max_per_chunk = (DFLASH_MAX_DRAFT_ROWS / bu).clamp(1, DFLASH_MAX_BATCH);
        let mut results = Vec::with_capacity(reqs.len());

        for chunk in reqs.chunks(max_per_chunk) {
            let ng = chunk.len();
            if ng == 1 {
                let r = chunk[0];
                results.push(self.draft_solo(
                    r.slot,
                    r.anchor,
                    r.pos,
                    r.max_drafts,
                    0.0,
                    0,
                    0,
                    stream,
                )?);
                continue;
            }
            self.ensure_logits_rows(ng * b1)?;
            let mut slot_ids = [0usize; DFLASH_MAX_BATCH];
            let mut all_short = !self.q2_head.is_null();
            for (g, r) in chunk.iter().enumerate() {
                if r.slot >= self.slots.len() {
                    return Err(CoreError::InvalidArgument {
                        reason: format!(
                            "dflash: draft_batch slot {} out of range ({})",
                            r.slot,
                            self.slots.len()
                        ),
                    });
                }
                self.observe_tokens(r.slot, &[r.anchor]);
                slot_ids[g] = r.slot;
                all_short = all_short && self.slots[r.slot].use_shortlist;
                unsafe {
                    *self.anchor_h.add(g) = r.anchor;
                    *self.pos_h.add(g) = r.pos as i32;
                }
            }

            let zero_tau = 0.0f32;
            let zero_u32 = 0u32;
            unsafe {
                let _ = hipMemcpyAsync(
                    self.anchor_d.cast::<c_void>(),
                    self.anchor_h.cast::<c_void>(),
                    ng * 4,
                    hipMemcpyHostToDevice,
                    stream,
                );
                let _ = hipMemcpyAsync(
                    self.pos_d.cast::<c_void>(),
                    self.pos_h.cast::<c_void>(),
                    ng * 4,
                    hipMemcpyHostToDevice,
                    stream,
                );
                let _ = hipMemcpyAsync(
                    self.tau_d.cast::<c_void>(),
                    (&zero_tau as *const f32).cast::<c_void>(),
                    4,
                    hipMemcpyHostToDevice,
                    stream,
                );
                let _ = hipMemcpyAsync(
                    self.seed_d.cast::<c_void>(),
                    (&zero_u32 as *const u32).cast::<c_void>(),
                    4,
                    hipMemcpyHostToDevice,
                    stream,
                );
                let _ = hipMemcpyAsync(
                    self.ctr_d.cast::<c_void>(),
                    (&zero_u32 as *const u32).cast::<c_void>(),
                    4,
                    hipMemcpyHostToDevice,
                    stream,
                );

                let gkey: BatchGraphKey = (ng, slot_ids, b, all_short, stream as usize);
                if let Some(&exec) = self.batch_graphs.get(&gkey) {
                    let rc = hipGraphLaunch(exec, stream);
                    if rc != hipSuccess {
                        return Err(CoreError::KernelError {
                            code: rc.0 as i32,
                            message: format!("dflash: batch hipGraphLaunch failed ({rc:?})"),
                        });
                    }
                } else {
                    self.record_draft_slots(&slot_ids[..ng], b, all_short, stream)?;
                    let _ = hipStreamSynchronize(stream);
                    if self.batch_graphs.len() < 64
                        && hipStreamBeginCapture(
                            stream,
                            hipStreamCaptureMode::hipStreamCaptureModeThreadLocal,
                        ) == hipSuccess
                    {
                        let rec = self.record_draft_slots(&slot_ids[..ng], b, all_short, stream);
                        let mut g: hipGraph_t = ptr::null_mut();
                        let ce = hipStreamEndCapture(stream, &mut g);
                        if rec.is_ok() && ce == hipSuccess && !g.is_null() {
                            let mut exec: hipGraphExec_t = ptr::null_mut();
                            let ie = hipGraphInstantiate(
                                &mut exec,
                                g,
                                ptr::null_mut(),
                                ptr::null_mut(),
                                0,
                            );
                            let _ = hipGraphDestroy(g);
                            if ie == hipSuccess && !exec.is_null() {
                                self.batch_graphs.insert(gkey, exec);
                            }
                        } else if !g.is_null() {
                            let _ = hipGraphDestroy(g);
                        }
                    }
                }

                let _ = hipMemcpyAsync(
                    self.draft_tok_h.cast::<c_void>(),
                    self.draft_tok_d.cast::<c_void>(),
                    ng * bu * 4,
                    hipMemcpyDeviceToHost,
                    stream,
                );
                let _ = hipMemcpyAsync(
                    self.draft_score_h.cast::<c_void>(),
                    self.draft_score_d.cast::<c_void>(),
                    ng * bu * 4,
                    hipMemcpyDeviceToHost,
                    stream,
                );
                let rc = hipStreamSynchronize(stream);
                if rc != hipSuccess {
                    return Err(CoreError::KernelError {
                        code: rc.0 as i32,
                        message: format!("dflash: draft_batch sync failed ({rc:?})"),
                    });
                }

                for (g, r) in chunk.iter().enumerate() {
                    let out_n = r.max_drafts.min(b1);
                    let mut tokens = Vec::with_capacity(out_n);
                    let mut scores = Vec::with_capacity(out_n);
                    for i in 0..out_n {
                        tokens.push(*self.draft_tok_h.add(g * bu + i));
                        scores.push(*self.draft_score_h.add(g * bu + i));
                    }
                    results.push(DFlashDraftOut {
                        tokens,
                        scores,
                        cand: Vec::new(),
                        q: Vec::new(),
                        topk: 0,
                        stochastic: false,
                    });
                }
            }
        }
        Ok(results)
    }

    /// Draft a priority-expanded candidate tree for `slot` starting from `anchor` at KV position
    /// `pos` (`max_nodes <= 32`, `max_depth <= block_size - 1`, `max_branch` children/node).
    ///
    /// Reuses the slot's cached HIP graph for the 5-layer DFlash2 forward + `q2_head` + top-K
    /// rescore, then runs `tk_q36_dflash_select_tree{16,32}` on GPU to construct an adaptive
    /// candidate tree in topological order and returns a DFS-ordered [`talus_spec::SpecTree`].
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree_solo(
        &mut self,
        slot: usize,
        anchor: i32,
        pos: usize,
        max_nodes: usize,
        max_depth: usize,
        max_branch: usize,
        min_branch_p: f32,
        stream: hipStream_t,
    ) -> Result<talus_spec::SpecTree> {
        if slot >= self.slots.len() || max_nodes < 2 || max_depth == 0 {
            return Ok(talus_spec::SpecTree::from_chain(anchor, &[], &[]));
        }
        self.observe_tokens(slot, &[anchor]);
        let b = if !self.meta.causal || (max_depth >= 8 && self.meta.block_size >= 16) {
            self.meta.block_size.min(16)
        } else {
            8i32.min(self.meta.block_size)
        };
        let b1 = (b - 1) as usize;
        let cap_n = max_nodes.clamp(2, talus_spec::MAX_SPEC_TREE_NODES) as i32;
        let cap_d = max_depth.clamp(1, b1) as i32;
        let cap_b = max_branch.clamp(1, self.meta.selector_top_k as usize) as i32;
        let pos_i32 = pos as i32;
        let zero_tau = 0.0f32;
        let zero_u32 = 0u32;

        unsafe {
            let _ = hipMemcpyAsync(
                self.anchor_d.cast::<c_void>(),
                (&anchor as *const i32).cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                stream,
            );
            let _ = hipMemcpyAsync(
                self.pos_d.cast::<c_void>(),
                (&pos_i32 as *const i32).cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                stream,
            );
            let _ = hipMemcpyAsync(
                self.tau_d.cast::<c_void>(),
                (&zero_tau as *const f32).cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                stream,
            );
            let _ = hipMemcpyAsync(
                self.seed_d.cast::<c_void>(),
                (&zero_u32 as *const u32).cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                stream,
            );
            let _ = hipMemcpyAsync(
                self.ctr_d.cast::<c_void>(),
                (&zero_u32 as *const u32).cast::<c_void>(),
                4,
                hipMemcpyHostToDevice,
                stream,
            );

            let use_b16 = b == 16;
            let use_short = self.slots[slot].use_shortlist && !self.q2_head.is_null();
            if self.slots[slot].graph_stream != stream {
                self.slots[slot].destroy_graphs();
                self.slots[slot].graph_stream = stream;
            }
            let existing = match (use_b16, use_short) {
                (true, true) => self.slots[slot].draft_graph_b16_short,
                (true, false) => self.slots[slot].draft_graph_b16,
                (false, true) => self.slots[slot].draft_graph_b8_short,
                (false, false) => self.slots[slot].draft_graph_b8,
            };
            if !existing.is_null() {
                let rc = hipGraphLaunch(existing, stream);
                if rc != hipSuccess {
                    return Err(CoreError::KernelError {
                        code: rc.0 as i32,
                        message: format!("dflash: hipGraphLaunch(tree) failed ({rc:?})"),
                    });
                }
            } else {
                self.record_draft_slots(&[slot], b, use_short, stream)?;
                let _ = hipStreamSynchronize(stream);
                if hipStreamBeginCapture(
                    stream,
                    hipStreamCaptureMode::hipStreamCaptureModeThreadLocal,
                ) == hipSuccess
                {
                    let rec = self.record_draft_slots(&[slot], b, use_short, stream);
                    let mut g: hipGraph_t = ptr::null_mut();
                    let ce = hipStreamEndCapture(stream, &mut g);
                    if rec.is_ok() && ce == hipSuccess && !g.is_null() {
                        let mut exec: hipGraphExec_t = ptr::null_mut();
                        let ie =
                            hipGraphInstantiate(&mut exec, g, ptr::null_mut(), ptr::null_mut(), 0);
                        let _ = hipGraphDestroy(g);
                        if ie == hipSuccess && !exec.is_null() {
                            match (use_b16, use_short) {
                                (true, true) => self.slots[slot].draft_graph_b16_short = exec,
                                (true, false) => self.slots[slot].draft_graph_b16 = exec,
                                (false, true) => self.slots[slot].draft_graph_b8_short = exec,
                                (false, false) => self.slots[slot].draft_graph_b8 = exec,
                            }
                        }
                    } else if !g.is_null() {
                        let _ = hipGraphDestroy(g);
                    }
                }
            }

            let st = stream.cast::<c_void>();
            let sel_rc = if self.meta.selector_top_k == 32 {
                (self.ffi.select_tree32)(
                    ptr::null_mut(),
                    self.cand_d,
                    self.unary_d,
                    self.trans_gate,
                    self.trans_pred.cast::<c_void>(),
                    self.trans_succ.cast::<c_void>(),
                    self.anchor_d,
                    self.tree_tok_d,
                    self.tree_par_d,
                    self.tree_prob_d,
                    self.tree_cnt_d,
                    cap_n,
                    cap_d,
                    cap_b,
                    min_branch_p,
                    st,
                )
            } else {
                (self.ffi.select_tree16)(
                    ptr::null_mut(),
                    self.cand_d,
                    self.unary_d,
                    self.trans_gate,
                    self.trans_pred.cast::<c_void>(),
                    self.trans_succ.cast::<c_void>(),
                    self.anchor_d,
                    self.tree_tok_d,
                    self.tree_par_d,
                    self.tree_prob_d,
                    self.tree_cnt_d,
                    cap_n,
                    cap_d,
                    cap_b,
                    min_branch_p,
                    st,
                )
            };
            if sel_rc != 0 {
                return Err(CoreError::KernelError {
                    code: sel_rc,
                    message: format!("dflash: select_tree failed ({sel_rc})"),
                });
            }

            let n_bytes = (cap_n as usize) * 4;
            let _ = hipMemcpyAsync(
                self.tree_tok_h.cast::<c_void>(),
                self.tree_tok_d.cast::<c_void>(),
                n_bytes,
                hipMemcpyDeviceToHost,
                stream,
            );
            let _ = hipMemcpyAsync(
                self.tree_par_h.cast::<c_void>(),
                self.tree_par_d.cast::<c_void>(),
                n_bytes,
                hipMemcpyDeviceToHost,
                stream,
            );
            let _ = hipMemcpyAsync(
                self.tree_prob_h.cast::<c_void>(),
                self.tree_prob_d.cast::<c_void>(),
                n_bytes,
                hipMemcpyDeviceToHost,
                stream,
            );
            let _ = hipMemcpyAsync(
                self.tree_cnt_h.cast::<c_void>(),
                self.tree_cnt_d.cast::<c_void>(),
                4,
                hipMemcpyDeviceToHost,
                stream,
            );
            let rc = hipStreamSynchronize(stream);
            if rc != hipSuccess {
                return Err(CoreError::KernelError {
                    code: rc.0 as i32,
                    message: format!("dflash: draft_tree_solo sync failed ({rc:?})"),
                });
            }

            let count = (*self.tree_cnt_h).clamp(1, cap_n) as usize;
            let mut tokens = Vec::with_capacity(count);
            let mut parent = Vec::with_capacity(count);
            let mut prob = Vec::with_capacity(count);
            for i in 0..count {
                tokens.push(*self.tree_tok_h.add(i));
                parent.push(*self.tree_par_h.add(i));
                prob.push(*self.tree_prob_h.add(i));
            }
            Ok(talus_spec::SpecTree::from_topological(tokens, parent, prob).reorder_dfs())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_drafter_cli_handles_auto_mtp_dflash_modes() {
        let argv = [
            "talus-cli",
            "--mtp-gguf",
            "mtp.gguf",
            "--dflash",
            "df.gguf",
            "--drafter",
            "auto",
        ];
        let (p, m) = parse_drafter_cli(&argv, "").unwrap();
        assert_eq!(p.as_deref(), Some("df.gguf"));
        assert_eq!(m, DrafterMode::Hybrid);

        let argv_mtp = [
            "talus-cli",
            "--mtp-gguf",
            "mtp.gguf",
            "--dflash",
            "df.gguf",
            "--drafter",
            "mtp",
        ];
        let (p2, m2) = parse_drafter_cli(&argv_mtp, "").unwrap();
        assert_eq!(p2, None);
        assert_eq!(m2, DrafterMode::MtpOnly);

        let argv_df = ["talus-cli", "--dflash", "df.gguf", "--drafter", "dflash"];
        let (p3, m3) = parse_drafter_cli(&argv_df, "").unwrap();
        assert_eq!(p3.as_deref(), Some("df.gguf"));
        assert_eq!(m3, DrafterMode::DFlashOnly);
    }

    #[test]
    fn load_real_dflash_ggufs_if_present() {
        let nemo = Path::new("/home/jlo/hf/loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-DFlash2-Q4_K_M.gguf");
        if nemo.exists() {
            let meta = load_dflash_meta(nemo).expect("nemochonk dflash meta");
            assert_eq!(meta.block_count, 5);
            assert_eq!(meta.d_model, 3072);
            assert_eq!(meta.d_ff, 12288);
            assert_eq!(meta.n_heads, 24);
            assert_eq!(meta.n_kv, 8);
            assert_eq!(meta.block_size, 16);
            assert_eq!(meta.conv_kernel, 4);
            assert_eq!(meta.selector_top_k, 32);
            assert_eq!(meta.target_layers, vec![0, 10, 19, 29, 39]);
            assert_eq!(meta.no_rope_mask, 1u32 << 4);
            assert!(!meta.causal);
            assert_eq!(meta.layer_rope_theta(3), 10000.0);
            assert_eq!(meta.layer_rope_theta(4), 0.0);
            assert_eq!(meta.layer_window(0, 4096), 4096);
            assert_eq!(meta.layer_window(4, 8192), 8192);
        }
        let q4 = Path::new(
            "/home/jlo/hf/ukisai/Swift-Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
        );
        if q4.exists() {
            let meta = load_dflash_meta(q4).expect("qwen4 dflash meta");
            assert_eq!(meta.block_count, 5);
            assert_eq!(meta.d_model, 2048);
            assert_eq!(meta.conv_kernel, 2);
            assert_eq!(meta.selector_top_k, 16);
            assert_eq!(meta.no_rope_mask, 0);
            assert!(meta.causal);
        }
    }

    #[test]
    fn dflash_shortlist_params_and_membership() {
        // Prefix-only shortlist (NemoChonk: special tokens in [0..999], nv=262144)
        let sl = DFlashShortlist {
            prefix_rows: 65536,
            tail_rows: 0,
        };
        assert!(sl.is_active(262144));
        assert_eq!(sl.kernel_params(262144), (65536, 0, 0));
        assert!(sl.contains(0, 262144));
        assert!(sl.contains(999, 262144));
        assert!(sl.contains(65535, 262144));
        assert!(!sl.contains(65536, 262144));

        // Prefix + tail shortlist (Qwen3.5: special tokens at tail, nv=248320)
        let qsl = DFlashShortlist {
            prefix_rows: 49152,
            tail_rows: 276,
        }
        .sanitized(248320);
        assert_eq!(qsl.prefix_rows, 49152);
        assert_eq!(qsl.tail_rows, 288);
        assert_eq!(qsl.kernel_params(248320), (49440, 49152, 248320 - 49440));
        assert!(qsl.contains(49151, 248320));
        assert!(!qsl.contains(49152, 248320));
        assert!(!qsl.contains(248320 - 289, 248320));
        assert!(qsl.contains(248320 - 288, 248320));
        assert!(qsl.contains(248319, 248320));
    }

    #[test]
    fn dflash_draft_out_q_prob_and_truncate() {
        let mut out = DFlashDraftOut {
            tokens: vec![10, 20, 30],
            scores: vec![0.9, 0.8, 0.1],
            cand: vec![10, 11, 10, 12, 20, 21, 22, 23, 30, 31, 32, 33],
            q: vec![
                0.5, 0.2, 0.1, 0.2, 0.7, 0.1, 0.1, 0.1, 0.25, 0.25, 0.25, 0.25,
            ],
            topk: 4,
            stochastic: true,
        };
        assert!((out.q_prob(0, 10) - 0.6).abs() < 1e-6);
        assert!((out.q_prob(0, 12) - 0.2).abs() < 1e-6);
        assert_eq!(out.q_prob(0, 999), 0.0);
        assert!((out.q_prob(1, 20) - 0.7).abs() < 1e-6);
        out.truncate(2);
        assert_eq!(out.tokens, vec![10, 20]);
        assert_eq!(out.cand.len(), 8);
        assert_eq!(out.q.len(), 8);
        assert_eq!(out.q_prob(2, 30), 0.0);

        let mut stride = vec![0i32; 2 * DFLASH_SPEC_Q_STRIDE];
        assert_eq!(out.write_q_stride_rows(&mut stride), 2);
        assert_eq!(&stride[0..5], &[10, 11, 10, 12, -1]);
        assert_eq!(f32::from_bits(stride[64] as u32), 0.5);
        assert_eq!(
            &stride[DFLASH_SPEC_Q_STRIDE..DFLASH_SPEC_Q_STRIDE + 5],
            &[20, 21, 22, 23, -1]
        );
        assert_eq!(
            f32::from_bits(stride[DFLASH_SPEC_Q_STRIDE + 64] as u32),
            0.7
        );
    }

    #[test]
    fn ring_blob_header_and_slot_validity_roundtrip() {
        let hdr = RingBlobHeader {
            n_layers: DFLASH_LAYERS,
            kv_width: 1024,
            start_pos: 512,
            rows: 128,
        };
        let encoded = encode_ring_header(hdr);
        let plane = hdr.rows * hdr.kv_width * 2;
        let mut blob = vec![0u8; DFKV_HEADER_BYTES + 2 * hdr.n_layers * plane];
        blob[..DFKV_HEADER_BYTES].copy_from_slice(&encoded);
        assert_eq!(parse_ring_header(&blob), Some(hdr));
        assert_eq!(parse_ring_header(&blob[..DFKV_HEADER_BYTES]), None);
        blob[0] = b'X';
        assert_eq!(parse_ring_header(&blob), None);

        let mut slot = DfSlot {
            k_ring: [ptr::null_mut(); DFLASH_LAYERS],
            v_ring: [ptr::null_mut(); DFLASH_LAYERS],
            pos: 0,
            ring_valid_start: 0,
            use_shortlist: false,
            seen_toks: 0,
            miss_toks: 0,
            draft_graph_b8: ptr::null_mut(),
            draft_graph_b16: ptr::null_mut(),
            draft_graph_b8_short: ptr::null_mut(),
            draft_graph_b16_short: ptr::null_mut(),
            graph_stream: ptr::null_mut(),
        };
        slot.note_written(0, 1000, 2048);
        assert_eq!((slot.ring_valid_start, slot.pos), (0, 1000));
        slot.note_written(1000, 1500, 2048);
        assert_eq!((slot.ring_valid_start, slot.pos), (452, 2500));
        // Non-contiguous jump resets valid start to the new write start.
        slot.note_written(5000, 200, 2048);
        assert_eq!((slot.ring_valid_start, slot.pos), (5000, 5200));
    }

    #[test]
    fn dflash2_policy_greedy_vs_sampled_stopping_rule() {
        let mut greedy = Dflash2Policy::new(false);
        let mut sampled = Dflash2Policy::new(true);
        // Low score at pos 0 followed by high scores: sampled stops at 0 (no lookahead),
        // while greedy may still inspect later widths.
        let dip_scores = [0.02f32, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99];
        assert_eq!(sampled.choose_solo(&dip_scores, 7, 1024, false), 0);
        let high_scores = [0.99f32, 0.99, 0.98, 0.95, 0.90, 0.50, 0.10];
        let wg = greedy.choose_solo(&high_scores, 7, 1024, false);
        let ws = sampled.choose_solo(&high_scores, 7, 1024, false);
        assert!(wg >= 3 && ws >= 1);
    }
}
