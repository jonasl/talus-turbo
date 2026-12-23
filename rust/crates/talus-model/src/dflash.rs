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
const DFLASH_VER_TAP_CAP: usize = 32;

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

/// Engine-agnostic description of the target model's device embedding table and LM head.
#[derive(Debug, Clone, Copy)]
pub struct DFlashTargetHead {
    pub embed_ptr: *const c_void,
    /// GGML type ID of `embed_ptr` (`8` = Q8_0, `14` = Q6_K, `12` = Q4_K, `2` = Q4_0, `30` = BF16, `1` = F16, `0` = F32).
    pub embed_qtype: i32,
    pub embed_row_bytes: usize,
    pub lm_head_ptr: *const c_void,
    /// GGML type ID of `lm_head_ptr` (`8` = Q8_0, `14` = Q6_K, `12` = Q4_K, `2` = Q4_0).
    pub lm_head_qtype: i32,
    pub n_vocab: i32,
}

/// Draft output returned by `DFlashEngine::draft_solo`.
#[derive(Debug, Clone)]
pub struct DFlashDraftOut {
    pub tokens: Vec<i32>,
    pub scores: Vec<f32>,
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
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("TALUS_KERNELS_COMMON_LIB") {
        let p = p.trim();
        if !p.is_empty() {
            cands.push(PathBuf::from(p));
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
    dequant_q4k_f16: FnDequantF16,
    dequant_q6k_f16: FnDequantF16,
    gemm_f16: FnGemmF16,
    quant_head_q2: FnQuantHeadQ2,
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
            dequant_q4k_f16: load_sym(h, "tk_q36_dflash_dequant_q4k_f16")?,
            dequant_q6k_f16: load_sym(h, "tk_q36_dflash_dequant_q6k_f16")?,
            gemm_f16: load_sym(h, "tk_q36_dflash_gemm_f16")?,
            quant_head_q2: load_sym(h, "tk_q36_dflash_quant_head_q2")?,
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

struct DfSlot {
    k_ring: [*mut u16; DFLASH_LAYERS],
    v_ring: [*mut u16; DFLASH_LAYERS],
    pos: usize,
    draft_graph_b8: hipGraphExec_t,
    draft_graph_b16: hipGraphExec_t,
    graph_stream: hipStream_t,
}

impl DfSlot {
    fn destroy_graphs(&mut self) {
        if !self.draft_graph_b8.is_null() {
            unsafe {
                let _ = hipGraphExecDestroy(self.draft_graph_b8);
            }
            self.draft_graph_b8 = ptr::null_mut();
        }
        if !self.draft_graph_b16.is_null() {
            unsafe {
                let _ = hipGraphExecDestroy(self.draft_graph_b16);
            }
            self.draft_graph_b16 = ptr::null_mut();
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

    // Tap buffers (fixed device addresses for HIP graph capture)
    pf_tap: [*mut f32; DFLASH_TAPS],
    ver_tap: [*mut f32; DFLASH_TAPS],

    // Prefill FP16 WMMA injection scratch
    pf_x_f16: *mut u16,
    pf_ctx_f32: *mut f32,
    pf_k_f32: *mut f32,
    pf_v_f32: *mut f32,

    // Draft / small-inject scratch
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
    cand_d: *mut i32,
    unary_d: *mut f32,
    tk_scratch_v: *mut f32,
    tk_scratch_i: *mut i32,
    block_tok: *mut i32,
    anchor_d: *mut i32,
    pos_d: *mut i32,
    inj_pos_d: *mut i32,
    draft_tok_d: *mut i32,
    draft_score_d: *mut f32,
    draft_q_d: *mut f32,
    tau_d: *mut f32,
    seed_d: *mut u32,
    ctr_d: *mut u32,
    draft_tok_h: *mut i32,
    draft_score_h: *mut f32,

    slots: Vec<DfSlot>,
    weight_bytes: u64,
    kv_scratch_bytes: u64,
    _weight_allocs: AllocLedger,
    _rt_allocs: AllocLedger,
    _pf_allocs: AllocLedger,
}

unsafe impl Send for DFlashEngine {}

impl Drop for DFlashEngine {
    fn drop(&mut self) {
        for s in &mut self.slots {
            s.destroy_graphs();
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

        // Compute KV ring capacity (power-of-two >= sliding_window + 64)
        let base_win = meta.sliding_window.max(2048) as usize;
        let ring_len = (base_win + 64).next_power_of_two() as i32;
        let max_b = meta.block_size.max(8) as usize;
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
            unsafe { (ffi.attn_scratch_rows)(meta.n_heads, meta.head_dim, ring_len, max_b as i32) };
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
        let trans_gate = rt_allocs
            .alloc_dev(max_b * (meta.selector_rank as usize) * 4)?
            .cast::<f32>();
        let logits = rt_allocs
            .alloc_dev(max_b * (nv as usize) * 4)?
            .cast::<f32>();
        let cand_d = rt_allocs.alloc_dev(max_b * topk * 4)?.cast::<i32>();
        let unary_d = rt_allocs.alloc_dev(max_b * topk * 4)?.cast::<f32>();
        let ng_grp = ((nv as usize) + 31) / 32;
        let tk_scratch_v = rt_allocs.alloc_dev(max_b * 32 * 4)?.cast::<f32>();
        let tk_scratch_i = rt_allocs
            .alloc_dev(max_b * ng_grp.max(32) * 4)?
            .cast::<i32>();
        let block_tok = rt_allocs.alloc_dev(max_b * 4)?.cast::<i32>();
        let anchor_d = rt_allocs.alloc_dev(4)?.cast::<i32>();
        let pos_d = rt_allocs.alloc_dev(4)?.cast::<i32>();
        let inj_pos_d = rt_allocs.alloc_dev(4)?.cast::<i32>();
        let draft_tok_d = rt_allocs.alloc_dev(max_b * 4)?.cast::<i32>();
        let draft_score_d = rt_allocs.alloc_dev(max_b * 4)?.cast::<f32>();
        let draft_q_d = rt_allocs.alloc_dev(max_b * topk * 4)?.cast::<f32>();
        let tau_d = rt_allocs.alloc_dev(4)?.cast::<f32>();
        let seed_d = rt_allocs.alloc_dev(4)?.cast::<u32>();
        let ctr_d = rt_allocs.alloc_dev(4)?.cast::<u32>();
        let draft_tok_h = rt_allocs.alloc_host(max_b * 4)?.cast::<i32>();
        let draft_score_h = rt_allocs.alloc_host(max_b * 4)?.cast::<f32>();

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
                draft_graph_b8: ptr::null_mut(),
                draft_graph_b16: ptr::null_mut(),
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
        let kv_scratch_bytes = rt_allocs.total_dev_bytes() + pf_allocs.total_dev_bytes();
        eprintln!(
            "talus-dflash: loaded {} via {} ({}L d={} ff={} H={}:{} B={} conv_k={} topk={} causal={} no_rope={:?} taps={:?} ring={} slots={}, {:.1} MiB weights + {:.1} MiB kv/scratch)",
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
            pf_tap,
            ver_tap,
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
            cand_d,
            unary_d,
            tk_scratch_v,
            tk_scratch_i,
            block_tok,
            anchor_d,
            pos_d,
            inj_pos_d,
            draft_tok_d,
            draft_score_d,
            draft_q_d,
            tau_d,
            seed_d,
            ctr_d,
            draft_tok_h,
            draft_score_h,
            slots,
            weight_bytes,
            kv_scratch_bytes,
            _weight_allocs: w_allocs,
            _rt_allocs: rt_allocs,
            _pf_allocs: pf_allocs,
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
        self.kv_scratch_bytes =
            self._rt_allocs.total_dev_bytes() + self._pf_allocs.total_dev_bytes();
        Ok(())
    }

    pub fn reset_slot(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.pos = 0;
        }
    }

    pub fn slot_pos(&self, slot: usize) -> usize {
        self.slots.get(slot).map(|s| s.pos).unwrap_or(0)
    }

    pub fn truncate_slot(&mut self, slot: usize, new_pos: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.pos = s.pos.min(new_pos);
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
        self.slots[slot].pos = pos0 + n_rows;
        Ok(())
    }

    /// Inject `n_rows` (`1..=32`) verify/decode feature rows already written into `ver_tap_buf(0..5)`
    /// into `slot`'s 5-layer FP16 K/V rings starting at `pos0`.
    pub fn inject_verify(
        &mut self,
        slot: usize,
        pos0: usize,
        n_rows: usize,
        stream: hipStream_t,
    ) -> Result<()> {
        if n_rows == 0 || slot >= self.slots.len() {
            return Ok(());
        }
        if n_rows > DFLASH_VER_TAP_CAP {
            return Err(CoreError::InvalidArgument {
                reason: format!("dflash: inject_verify n_rows={n_rows} > {DFLASH_VER_TAP_CAP}"),
            });
        }
        if std::env::var("TALUS_DFLASH_USE_PF_INJECT").as_deref() == Ok("1") {
            let bytes = n_rows * (self.meta.d_model as usize) * 4;
            for t in 0..DFLASH_TAPS {
                unsafe {
                    let _ = hipMemcpyAsync(
                        self.pf_tap[t].cast::<c_void>(),
                        self.ver_tap[t].cast::<c_void>(),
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
                self.ver_tap[0],
                self.ver_tap[1],
                self.ver_tap[2],
                self.ver_tap[3],
                self.ver_tap[4],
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
            let mut v_ptrs = [ptr::null::<f32>(); DFLASH_LAYERS];
            let mut kn_ptrs = [ptr::null::<f32>(); DFLASH_LAYERS];
            let mut kr_ptrs = [ptr::null_mut::<c_void>(); DFLASH_LAYERS];
            let mut vr_ptrs = [ptr::null_mut::<c_void>(); DFLASH_LAYERS];
            for l in 0..DFLASH_LAYERS {
                v_ptrs[l] = self.v_inj[l] as *const f32;
                kn_ptrs[l] = self.layers[l].k_norm as *const f32;
                kr_ptrs[l] = k_ring[l].cast::<c_void>();
                vr_ptrs[l] = v_ring[l].cast::<c_void>();
            }
            let _ = (self.ffi.inject_kv_scatter_f16_ex)(
                ptr::null_mut(),
                DFLASH_LAYERS as i32,
                self.k_inj.as_ptr(),
                v_ptrs.as_ptr(),
                kn_ptrs.as_ptr(),
                kr_ptrs.as_ptr(),
                vr_ptrs.as_ptr(),
                self.meta.n_kv,
                self.meta.head_dim,
                count,
                self.inj_pos_d,
                self.ring_len,
                self.meta.rope_theta,
                self.meta.rms_eps,
                self.meta.no_rope_mask,
                st,
            );
        }
        self.slots[slot].pos = pos0 + n_rows;
        Ok(())
    }

    unsafe fn record_draft_solo(&self, slot: usize, b: i32, stream: hipStream_t) -> Result<()> {
        let st = stream.cast::<c_void>();
        let b1 = b - 1;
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
        let conv_rows = if b == 16 { -b } else { b };
        let ksize = self.meta.conv_kernel;
        let fuse_wo_q8 = q_w == eu;
        let k_ring = self.slots[slot].k_ring;
        let v_ring = self.slots[slot].v_ring;

        // 1. Assemble [anchor, mask, ..., mask] and embed via target's embedding table
        if (self.ffi.block_tokens)(
            ptr::null_mut(),
            self.anchor_d,
            self.block_tok,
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
        if (self.ffi.embed_rows)(
            ptr::null_mut(),
            self.target.embed_qtype,
            self.target.embed_ptr,
            self.target.embed_row_bytes,
            self.block_tok,
            b as i64,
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
            b,
            eps,
            st,
        );

        // 2. 5-layer DFlash2 transformer body
        for l in 0..DFLASH_LAYERS {
            let lay = &self.layers[l];
            self.mm_preq8(&lay.w_dyn, self.dyn_w, b, st);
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
                    b,
                    st,
                );
            } else if lay.wq.qtype == lay.wk.qtype {
                self.mm_tiled_set(&[&lay.wq, &lay.wk], &[self.q, self.k], b, st);
                self.mm_preq8(&lay.wv, self.v, b, st);
            } else {
                self.mm_preq8(&lay.wq, self.q, b, st);
                self.mm_preq8(&lay.wk, self.k, b, st);
                self.mm_preq8(&lay.wv, self.v, b, st);
            }

            let theta = self.meta.layer_rope_theta(l);
            let _ = (self.ffi.qk_norm_rope)(
                ptr::null_mut(),
                self.q,
                lay.q_norm,
                h,
                hd,
                b,
                self.pos_d,
                theta,
                eps,
                st,
            );
            let _ = (self.ffi.qk_norm_rope)(
                ptr::null_mut(),
                self.k,
                lay.k_norm,
                hkv,
                hd,
                b,
                self.pos_d,
                theta,
                eps,
                st,
            );
            let _ = (self.ffi.kv_store_f16)(
                ptr::null_mut(),
                self.k,
                self.v,
                k_ring[l].cast::<c_void>(),
                v_ring[l].cast::<c_void>(),
                kv_w as i32,
                kv_w as i32,
                b,
                self.pos_d,
                self.ring_len,
                st,
            );
            let wo_q8 = if fuse_wo_q8 {
                self.x_q8.cast::<c_void>()
            } else {
                ptr::null_mut()
            };
            let win = self.meta.layer_window(l, self.ring_len);
            let rc = (self.ffi.block_attn_f16_q8)(
                ptr::null_mut(),
                self.q,
                k_ring[l].cast::<c_void>(),
                v_ring[l].cast::<c_void>(),
                self.pos_d,
                h,
                hkv,
                hd,
                self.ring_len,
                win,
                sc,
                attn_rows,
                self.att_part,
                self.att,
                wo_q8,
                st,
            );
            if rc != 0 {
                return Err(CoreError::KernelError {
                    code: rc,
                    message: format!("dflash: block_attn_f16_q8 failed ({rc})"),
                });
            }
            if !fuse_wo_q8 {
                let _ = (self.ffi.quantize_q8_1)(
                    self.tk_ctx,
                    self.att,
                    self.x_q8.cast::<c_void>(),
                    q_w as i32,
                    b,
                    st,
                );
            }
            self.mm_preq8(&lay.wo, self.ffn_out, b, st);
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

            self.mm_preq8(&lay.w_ffn_dyn, self.dyn_f, b, st);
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
                self.mm_tiled_set(&[&lay.wgate, &lay.wup], &[self.g_buf, self.u_buf], b, st);
            } else {
                self.mm_preq8(&lay.wgate, self.g_buf, b, st);
                self.mm_preq8(&lay.wup, self.u_buf, b, st);
            }
            let _ = (self.ffi.swiglu_q8)(
                ptr::null_mut(),
                self.g_buf,
                self.u_buf,
                self.s_buf,
                self.x_q8.cast::<c_void>(),
                (b as i64) * (ff as i64),
                st,
            );
            self.mm_preq8(&lay.wdown, self.ffn_out, b, st);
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

        // 3. Compact rows [1..b-1] into h_x_q8 for selector_hidden + LM head
        let _ = hipMemcpyAsync(
            self.h_x_q8.cast::<c_void>(),
            self.x_q8.add(self.q8_row_bytes_e).cast::<c_void>(),
            (b1 as usize) * self.q8_row_bytes_e,
            hipMemcpyDeviceToDevice,
            stream,
        );
        // Selector hidden projection -> trans_gate[1..b-1]
        let _ = (self.ffi.mmvq)(
            self.tk_ctx,
            self.sel_hidden.qtype,
            self.sel_hidden.d.cast::<c_void>(),
            self.h_x_q8.cast::<c_void>(),
            self.trans_gate.add(self.meta.selector_rank as usize),
            e,
            self.meta.selector_rank,
            b1,
            st,
        );
        // LM head logits on rows [1..b-1]
        let nv = self.target.n_vocab;
        if !self.q2_head.is_null() {
            let _ = (self.ffi.gemv_q2_head_sub)(
                self.tk_ctx,
                self.q2_head.cast::<c_void>(),
                self.h_x_q8.cast::<c_void>(),
                self.logits,
                e,
                nv,
                b1,
                0,
                0,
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
                nv,
                b1,
                st,
            );
        }

        let exact_head = if !self.q2_head.is_null() && matches!(self.target.lm_head_qtype, 8 | 14) {
            self.target.lm_head_ptr
        } else {
            ptr::null()
        };
        if self.meta.selector_top_k == 32 {
            let _ = (self.ffi.top32_batched_sub)(
                ptr::null_mut(),
                self.logits,
                nv,
                1,
                b1,
                ptr::null(),
                exact_head,
                self.target.lm_head_qtype,
                self.h_x_q8.cast::<c_void>(),
                e,
                self.cand_d,
                self.unary_d,
                self.tk_scratch_v,
                self.tk_scratch_i,
                0,
                0,
                st,
            );
            let _ = (self.ffi.select_chain32_q)(
                ptr::null_mut(),
                self.cand_d,
                self.unary_d,
                self.trans_gate,
                self.trans_pred.cast::<c_void>(),
                self.trans_succ.cast::<c_void>(),
                self.anchor_d,
                self.draft_tok_d,
                self.draft_score_d,
                self.draft_q_d,
                self.tau_d,
                self.seed_d,
                self.ctr_d,
                b1,
                st,
            );
        } else {
            let _ = (self.ffi.top16_batched_sub)(
                ptr::null_mut(),
                self.logits,
                nv,
                1,
                b1,
                ptr::null(),
                exact_head,
                self.target.lm_head_qtype,
                self.h_x_q8.cast::<c_void>(),
                e,
                self.cand_d,
                self.unary_d,
                self.tk_scratch_v,
                self.tk_scratch_i,
                0,
                0,
                st,
            );
            let _ = (self.ffi.select_chain16_q)(
                ptr::null_mut(),
                self.cand_d,
                self.unary_d,
                self.trans_gate,
                self.trans_pred.cast::<c_void>(),
                self.trans_succ.cast::<c_void>(),
                self.anchor_d,
                self.draft_tok_d,
                self.draft_score_d,
                self.draft_q_d,
                self.tau_d,
                self.seed_d,
                self.ctr_d,
                b1,
                st,
            );
        }
        Ok(())
    }

    /// Draft up to `max_drafts` tokens for `slot` starting from `anchor` at KV position `pos`.
    /// Uses a captured HIP graph per `(slot, block_size)` for minimal launch overhead.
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
            return Ok(DFlashDraftOut {
                tokens: Vec::new(),
                scores: Vec::new(),
            });
        }
        // Non-causal (bidirectional) block-diffusion drafters trained at B=16 must always run at B=16;
        // causal drafters can shrink to B=8 when max_drafts < 8.
        let b = if !self.meta.causal || (max_drafts >= 8 && self.meta.block_size >= 16) {
            self.meta.block_size.min(16)
        } else {
            8i32.min(self.meta.block_size)
        };
        let b1 = (b - 1) as usize;
        let out_n = max_drafts.min(b1);
        let pos_i32 = pos as i32;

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
            if self.slots[slot].graph_stream != stream {
                self.slots[slot].destroy_graphs();
                self.slots[slot].graph_stream = stream;
            }
            let existing = if use_b16 {
                self.slots[slot].draft_graph_b16
            } else {
                self.slots[slot].draft_graph_b8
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
                self.record_draft_solo(slot, b, stream)?;
                let _ = hipStreamSynchronize(stream);
                if hipStreamBeginCapture(
                    stream,
                    hipStreamCaptureMode::hipStreamCaptureModeThreadLocal,
                ) == hipSuccess
                {
                    let rec = self.record_draft_solo(slot, b, stream);
                    let mut g: hipGraph_t = ptr::null_mut();
                    let ce = hipStreamEndCapture(stream, &mut g);
                    if rec.is_ok() && ce == hipSuccess && !g.is_null() {
                        let mut exec: hipGraphExec_t = ptr::null_mut();
                        let ie =
                            hipGraphInstantiate(&mut exec, g, ptr::null_mut(), ptr::null_mut(), 0);
                        let _ = hipGraphDestroy(g);
                        if ie == hipSuccess && !exec.is_null() {
                            if use_b16 {
                                self.slots[slot].draft_graph_b16 = exec;
                            } else {
                                self.slots[slot].draft_graph_b8 = exec;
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
                b1 * 4,
                hipMemcpyDeviceToHost,
                stream,
            );
            let _ = hipMemcpyAsync(
                self.draft_score_h.cast::<c_void>(),
                self.draft_score_d.cast::<c_void>(),
                b1 * 4,
                hipMemcpyDeviceToHost,
                stream,
            );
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
            if std::env::var("TALUS_DFLASH_DEBUG").as_deref() == Ok("1") {
                let preview: Vec<String> = tokens
                    .iter()
                    .zip(scores.iter())
                    .take(8)
                    .map(|(t, s)| format!("{t}({s:.2})"))
                    .collect();
                eprintln!(
                    "talus-dflash-dbg: slot={slot} pos={pos} anchor={anchor} b={b} drafts=[{}]",
                    preview.join(" ")
                );
            }
            let _ = hipMemsetAsync;
            Ok(DFlashDraftOut { tokens, scores })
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
}
