//! GGUF metadata + device weight catalog for Gemma 4 26B A4B (`gemma4`).
//!
//! Tensor roles follow the Unsloth/`llama.cpp` export of the upstream
//! `Gemma4ForConditionalGeneration` checkpoint:
//!
//! ```text
//! blk.{i}.attn_q|attn_k|attn_v|attn_output.weight   attn_{q,k}_norm.weight   attn_norm.weight
//! blk.{i}.post_attention_norm.weight                ffn_norm.weight          post_ffw_norm.weight
//! blk.{i}.post_ffw_norm_{1,2}.weight  pre_ffw_norm_2.weight   layer_output_scale.weight [1]
//! blk.{i}.ffn_{gate,up,down}.weight                  (dense shared expert, 2112)
//! blk.{i}.ffn_gate_inp.{weight,scale}                (router proj [128, 2816] + scale)
//! blk.{i}.ffn_gate_up_exps.weight [128, 1408, 2816]  ffn_down_exps.{weight,scale} [128, ...]
//! token_embd.weight  output_norm.weight  rope_freqs.weight [256]
//! ```
//!
//! Sliding-window layers carry a separate `attn_v` projection; the five global
//! layers omit it (`attn_k_eq_v`), so the executor derives V from the
//! weightless-normed, un-roped raw `k_proj` rows and stores it in a separate V
//! pool (not aliased to the norm+rope'd K). Norm weights are read as FP32 (the
//! export keeps them unquantized) and carry the Gemma `+ 1.0` offset baked in:
//! `Gemma4Model::load` sanity-checks that means stay in the positive `(≈1+w)` band.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::Path;

use talus_core_api::{CoreError, QuantType, Result};
use talus_gguf::{GgufFile, GgufValue, TensorEntry};
use talus_hip::DevBuf;

/// `general.architecture` for the target model.
pub const ARCH_NAME: &str = "gemma4";

/// Control token ids from the checkpoint's `tokenizer.json` `added_tokens`
/// map (`decode()` masks them, so they are metadata, never stream text).
/// `<eos>` (1) and `<turn|>` (106) arrive via `--eos-ids`; `thought` labels
/// the thinking channel the budget cap in `serve` enforces.
pub const TOK_THINK: i32 = 98;
pub const TOK_CHANNEL_OPEN: i32 = 100;
pub const TOK_CHANNEL_CLOSE: i32 = 101;
pub const TOK_TURN: i32 = 106;
pub const TOK_THOUGHT: i32 = 45518;
/// `general.architecture` for the MTP draft assistant (`nextn.*`).
pub const ASSISTANT_ARCH: &str = "gemma4-assistant";

/// Transformer block count (25 sliding-window + 5 global).
pub const K_LAYERS: usize = 30;
/// Global (full attention) layers: `sliding_window_pattern` zeros.
pub const FULL_LAYER_COUNT: usize = 5;
/// Sliding-window size in KV cells.
pub const SWA_WINDOW: i32 = 1024;
/// Routed-expert count.
pub const K_EXPERTS: usize = 128;
/// Routed experts selected per token.
pub const K_TOP_K: usize = 8;
/// Active routed experts per token (`expert_used_count`).
pub const K_EXPERT_USED: usize = K_TOP_K;
/// Sliding-window head dimension (`gemma4.attention.key_length_swa`).
pub const HEAD_DIM: usize = 256;
/// Global-layer unified head dimension (`gemma4.attention.key_length`).
pub const GLOBAL_HEAD_DIM: usize = 512;
/// KV heads on sliding-window layers.
pub const KV_HEADS_SWA: usize = 8;
/// KV heads on global layers (unified K=V).
pub const KV_HEADS_GLOBAL: usize = 2;
/// Query heads on every layer.
pub const Q_HEADS: usize = 16;
/// Embedding scale (`Gemma4TextScaledWordEmbedding`): `sqrt(2816)`.
pub const EMBD_SCALE: f32 = 53.066_f32;

/// Derived GGUF metadata for one `gemma4` file.
#[derive(Debug, Clone)]
pub struct Gemma4Meta {
    pub n_layer: usize,
    pub n_ctx_train: usize,
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_ffn_shared: usize,
    pub n_ffn_expert: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub rms_eps: f32,
    pub logit_softcap: f32,
    pub swa_window: i32,
    /// `true` for global full-attention layers (index 0..n_layer).
    pub is_full: Vec<bool>,
    /// KV head count per layer (8 swa, 2 global).
    pub n_head_kv: Vec<usize>,
    /// Head dimension per layer (256 swa, 512 global).
    pub head_dim: Vec<usize>,
    /// RoPE frequency-table entries rotated per layer (128 swa, 256 global,
    /// of which only `rope_angles` = 64 pairs carry nonzero frequencies on
    /// global layers; the remainder are NoPE identity pairs).
    pub rope_pairs: Vec<usize>,
    /// Nonzero frequency-pair count per layer.
    pub rope_angles: Vec<usize>,
    /// `gemma4.rope.freq_base` (global layers, 1e6).
    pub freq_base: f64,
    /// `gemma4.rope.freq_base_swa` (sliding layers, 1e4).
    pub freq_base_swa: f64,
}

impl Gemma4Meta {
    /// Parses `general.architecture == "gemma4"` metadata, validating the
    /// heterogeneous per-layer arrays against the constants this engine was
    /// written for.
    pub fn from_gguf(f: &GgufFile) -> Result<Self> {
        let want = f
            .get_str("general.architecture")
            .ok_or_else(|| invalid("missing general.architecture".to_string()))?;
        if want != ARCH_NAME {
            return Err(invalid(format!(
                "not a Gemma 4 GGUF (architecture {want:?})"
            )));
        }
        let k = |key: &str| -> Result<u64> {
            f.get_u64(key)
                .ok_or_else(|| invalid(format!("missing {key}")))
        };
        let kf = |key: &str| -> Result<f64> {
            f.get_f64(key)
                .ok_or_else(|| invalid(format!("missing {key}")))
        };
        // Arrays hold scalar values; `sliding_window_pattern` is BOOL-typed,
        // `head_count_kv` integer-typed. Map either to i64.
        let arr = |key: &str| -> Result<Vec<i64>> {
            let vals = f
                .get_metadata(key)
                .and_then(|v| v.as_array())
                .ok_or_else(|| invalid(format!("gemma4: missing array {key}")))?;
            vals.iter()
                .map(|e| {
                    e.as_i64()
                        .or_else(|| e.as_bool().map(<bool>::into))
                        .ok_or_else(|| {
                            invalid(format!("gemma4: array {key} has non-scalar entries"))
                        })
                })
                .collect()
        };

        let n_layer = k("gemma4.block_count")? as usize;
        if n_layer != K_LAYERS && n_layer != 4 {
            return Err(invalid(format!(
                "gemma4: expected {K_LAYERS} layers (4 for the assistant), got {n_layer}"
            )));
        }
        let pattern = arr("gemma4.attention.sliding_window_pattern")?;
        if pattern.len() != n_layer {
            return Err(invalid(format!(
                "sliding_window_pattern len {} != {n_layer}",
                pattern.len()
            )));
        }
        let kv = arr("gemma4.attention.head_count_kv")?;
        if kv.len() != n_layer {
            return Err(invalid(format!(
                "head_count_kv len {} != {n_layer}",
                kv.len()
            )));
        }
        let is_full: Vec<bool> = pattern.iter().map(|&swa| swa == 0).collect();
        let head_dim: Vec<usize> = is_full
            .iter()
            .map(|&full| if full { GLOBAL_HEAD_DIM } else { HEAD_DIM })
            .collect();
        // `rope.dimension_count{,_swa}` are head dimensions; the rotary table
        // covers half of them in frequency pairs, with only
        // `partial_rotary_factor` (0.25 on globals) nonzero entries.
        let rope_dim = |key: &str, alt: usize| -> Result<usize> {
            Ok(f.get_u64(key).map(|v| v as usize).unwrap_or(alt))
        };
        let rd_full = rope_dim("gemma4.rope.dimension_count", GLOBAL_HEAD_DIM)?;
        let rd_swa = rope_dim("gemma4.rope.dimension_count_swa", HEAD_DIM)?;
        if rd_full != GLOBAL_HEAD_DIM || rd_swa != HEAD_DIM {
            return Err(invalid(format!(
                "gemma4: unexpected rope dimension_count {rd_full}/{rd_swa}"
            )));
        }
        let rope_pairs: Vec<usize> = head_dim.iter().map(|&h| h / 2).collect();
        let rope_angles: Vec<usize> = rope_pairs
            .iter()
            .zip(is_full.iter())
            .map(|(&p, &full)| {
                if full {
                    (p as f64 * 0.25).round() as usize
                } else {
                    p
                }
            })
            .collect();
        for (il, (&kv_n, &full)) in kv.iter().zip(is_full.iter()).enumerate() {
            let want_kv = if full { KV_HEADS_GLOBAL } else { KV_HEADS_SWA };
            if kv_n as usize != want_kv {
                return Err(invalid(format!(
                    "gemma4: layer {il} head_count_kv={kv_n}, expected {want_kv}"
                )));
            }
        }
        Ok(Gemma4Meta {
            n_layer,
            n_ctx_train: k("gemma4.context_length")? as usize,
            n_vocab: f
                .get_metadata("tokenizer.ggml.tokens")
                .and_then(|v| v.as_array())
                .map(<[GgufValue]>::len)
                .unwrap_or(0),
            n_embd: k("gemma4.embedding_length")? as usize,
            n_ffn_shared: k("gemma4.feed_forward_length")? as usize,
            n_ffn_expert: k("gemma4.expert_feed_forward_length").unwrap_or(0) as usize,
            n_experts: k("gemma4.expert_count")? as usize,
            top_k: k("gemma4.expert_used_count")? as usize,
            rms_eps: kf("gemma4.attention.layer_norm_rms_epsilon")? as f32,
            logit_softcap: f.get_f64("gemma4.final_logit_softcapping").unwrap_or(0.0) as f32,
            swa_window: f
                .get_u64("gemma4.attention.sliding_window")
                .unwrap_or(SWA_WINDOW as u64) as i32,
            is_full,
            n_head_kv: kv.iter().map(|&v| v as usize).collect(),
            head_dim,
            rope_pairs,
            rope_angles,
            freq_base: kf("gemma4.rope.freq_base")?,
            freq_base_swa: kf("gemma4.rope.freq_base_swa")?,
        })
    }

    #[inline]
    pub fn head_dim(&self, il: usize) -> usize {
        self.head_dim[il]
    }
    #[inline]
    pub fn n_head_kv(&self, il: usize) -> usize {
        self.n_head_kv[il]
    }
    #[inline]
    pub fn is_full(&self, il: usize) -> bool {
        self.is_full[il]
    }
    /// Q projection width.
    #[inline]
    pub fn n_q(&self, il: usize) -> usize {
        Q_HEADS * self.head_dim(il)
    }
    /// K (=V on global layers) projection width.
    #[inline]
    pub fn n_kv(&self, il: usize) -> usize {
        self.n_head_kv(il) * self.head_dim(il)
    }
    /// Host-computed NEOX frequency tables: `2 * pairs` cos/sin columns worth
    /// of `inv_freq` where the trailing (NoPE) entries are zero. Global
    /// layers use `freq_base` with only `rope_angles` nonzero entries;
    /// sliding layers use `freq_base_swa` fully populated.
    pub fn rope_tables(&self) -> Vec<Vec<f32>> {
        (0..self.n_layer)
            .map(|il| {
                let full = self.is_full(il);
                let pairs = self.rope_pairs[il];
                let angles = self.rope_angles[il];
                let dim = self.head_dim(il) as f64;
                let base = if full {
                    self.freq_base
                } else {
                    self.freq_base_swa
                };
                (0..pairs)
                    .map(|j| {
                        if j < angles {
                            (base.powf(-2.0 * j as f64 / dim)) as f32
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect()
    }
}

// ---- device catalog ------------------------------------------------------

/// A quantized tensor resident on the HIP device.
pub struct DevTensor {
    pub dev: *mut c_void,
    pub qtype: QuantType,
    /// Expert count for 3-D tensors, else 1.
    pub n_experts: usize,
    pub n_in: usize,
    pub n_out: usize,
    pub nbytes: usize,
    pub row_bytes: usize,
    /// Per-expert dequant gain (`ffn_down_exps.scale`), else all 1.
    pub expert_scale: Option<Box<[f32]>>,
    /// Device copy of `expert_scale` ([n_experts] f32) for the P17 device
    /// router's weight fold; None mirrors `expert_scale`.
    pub expert_scale_dev: Option<DevBuf>,
}

// SAFETY: single-owner device pointers, freed in `Gemma4Model::free`.
unsafe impl Send for DevTensor {}
unsafe impl Sync for DevTensor {}

impl DevTensor {
    #[inline]
    pub fn as_f32(&self) -> *const f32 {
        self.dev as *const f32
    }
    #[inline]
    pub fn as_u8(&self) -> *const u8 {
        self.dev as *const u8
    }
}

/// One transformer block.
pub struct Gemma4Layer {
    pub attn_q: DevTensor,
    pub attn_k: DevTensor,
    /// Absent on global layers (unified K=V).
    pub attn_v: Option<DevTensor>,
    pub attn_output: DevTensor,
    /// `[head_dim]` each, on device (`upload_gains`).
    pub attn_q_norm: DevBuf,
    /// Raw gain (no baked +1; see `host_f32_raw`).
    pub attn_k_norm: DevBuf,
    pub attn_norm: DevBuf,
    pub post_attention_norm: DevBuf,
    pub ffn_norm: DevBuf,
    pub post_ffw_norm: DevBuf,
    pub post_ffw_norm_1: DevBuf,
    pub post_ffw_norm_2: DevBuf,
    pub pre_ffw_norm_2: DevBuf,
    pub layer_scalar: f32,
    /// Shared-expert FFN (gate/up fused width 2*n_ffn_shared via separate
    /// tensors, down n_ffn_shared).
    pub sh_gate: DevTensor,
    pub sh_up: DevTensor,
    /// P24: concatenated [gate | up] row-major Q8_0 slab (`n_out` = gate + up
    /// rows) for the fused GeGLU GEMM.  `None` when either half is ineligible
    /// (non-Q8_0 wire type or mismatched geometry).
    pub sh_gate_up: Option<DevTensor>,
    /// P30: concatenated [q | k (| v)] row-major Q8_0 slab (`n_out` = sum of
    /// the segments' rows) so one WMMA GEMM feeds the fused QKV post-pass.
    /// `None` when any segment is ineligible (non-Q8_0 or mismatched geometry).
    pub attn_qkv: Option<DevTensor>,
    /// P34: host-converted binary16 twins of the QKV slab and o_proj weights
    /// (`TALUS_GEMMA4_F16W`); `None` when the flag is off or shapes are
    /// ineligible.  Accumulation order differs from the Q8 dequant path.
    pub attn_qkv_h: Option<DevBuf>,
    pub attn_o_h: Option<DevBuf>,
    /// P34 follow-on: binary16 twin of the fused [gate|up] slab.
    pub sh_gate_up_h: Option<DevBuf>,
    pub sh_down: DevTensor,
    /// Router projection with `ffn_gate_inp.scale` folded column-wise, FP32
    /// `[n_experts, n_embd]` on device.
    pub router: DevTensor,
    pub router_scale: Box<[f32]>,
    pub per_expert_scale: Box<[f32]>,
    /// `[n_experts, 2*n_ffn_expert, n_embd]` fused gate/up slab.
    pub exp_gate_up: DevTensor,
    /// `[n_experts, n_embd, n_ffn_expert]`.
    pub exp_down: DevTensor,
    /// `(gate_up_layer, down_layer)` indices in [`talus_mem::SparseVmmExpertCache`] when sparse-backed.
    pub sparse_expert_pair: Option<(usize, usize)>,
    /// Optional K-padded down-projection layer index in [`talus_mem::SparseVmmExpertCache`] for
    /// grouped MMQ prefill when `n_ffn_expert % 256 != 0` (`n_ffn_expert % 32 == 0`).
    pub sparse_dn_pad: Option<usize>,
}

/// File-backed [`talus_mem::ExpertSource`] for Gemma-4 supporting on-fault row K-padding
/// (`n_ffn_expert -> ceil_256(n_ffn_expert)`) for grouped MMQ prefill without eager VRAM duplication.
pub struct Gemma4ExpertSource {
    inner: talus_mem::FileExpertSource,
    /// Per-layer optional `(n_rows, row_orig_bytes, row_pad_bytes)` K-pad descriptor.
    kpad: Vec<Option<(usize, usize, usize)>>,
    raw_buf: Vec<u8>,
}

impl talus_mem::ExpertSource for Gemma4ExpertSource {
    fn n_layers(&self) -> usize {
        self.inner.n_layers()
    }

    fn n_experts(&self) -> usize {
        self.inner.n_experts()
    }

    fn blob_bytes(&self, layer: usize, expert: usize) -> usize {
        if let Some((n_rows, _, row_pad)) = self.kpad.get(layer).copied().flatten() {
            n_rows.saturating_mul(row_pad)
        } else {
            self.inner.blob_bytes(layer, expert)
        }
    }

    fn read_into(
        &mut self,
        layer: usize,
        expert: usize,
        dst: &mut [u8],
    ) -> std::result::Result<(), String> {
        let Some((n_rows, row_orig, row_pad)) = self.kpad.get(layer).copied().flatten() else {
            return self.inner.read_into(layer, expert, dst);
        };
        let raw_len = n_rows.saturating_mul(row_orig);
        let pad_len = n_rows.saturating_mul(row_pad);
        if dst.len() < pad_len {
            return Err(format!(
                "Gemma4ExpertSource: buffer {} < padded blob {pad_len}",
                dst.len()
            ));
        }
        if self.raw_buf.len() < raw_len {
            self.raw_buf.resize(raw_len, 0);
        }
        self.inner
            .read_into(layer, expert, &mut self.raw_buf[..raw_len])?;
        dst[..pad_len].fill(0);
        for r in 0..n_rows {
            let s = r * row_orig;
            let d = r * row_pad;
            dst[d..d + row_orig].copy_from_slice(&self.raw_buf[s..s + row_orig]);
        }
        Ok(())
    }
}

/// Target-model device catalog.
pub struct Gemma4Model {
    pub meta: Gemma4Meta,
    pub layers: Vec<Gemma4Layer>,
    pub token_embd: DevTensor,
    pub output_norm: DevBuf,
    /// Declared last so its munmap runs after every field that aliases its
    /// pages; zero-copy weight pointers reference this mapping directly.
    file: GgufFile,
    /// Base of the GGUF mapping registered with the runtime, when zero-copy
    /// weight residency is active.
    zero_copy: Option<*mut u8>,
}

// SAFETY: registration is process-wide and the model owns the mapping its
// weight pointers alias, so moving it between threads is fine.
unsafe impl Send for Gemma4Model {}

impl Drop for Gemma4Model {
    fn drop(&mut self) {
        if let Some(base) = self.zero_copy.take() {
            // SAFETY: registered once in `load` for this base; kernels are
            // drained well before model teardown.
            unsafe {
                let _ = hip_sys::hipHostUnregister(base as *mut c_void);
                let _ = hip_sys::hipGetLastError();
            }
            eprintln!(
                "gemma4: unregistered {:.1} GiB weight mapping",
                self.file.mapped_len() as f64 / (1 << 30) as f64
            );
        }
    }
}

// The `+1.0`-baked norm convention, checked at load: mean of `w` over a
// healthy Gemma norm must be positive and its minimum not far negative.
pub(crate) fn check_baked_norm(name: &str, w: &[f32]) -> Result<()> {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &v in w {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let _ = mx;
    // Baked norms are ≥ +1 near the init constants and larger where trained;
    // only a near-zero mean betrays the +1 offset being absent (an unbaked
    // init constant). Trained baked norms legitimately carry negative
    // entries, so the spread is not a usable signal — the mean is.
    let mean: f32 = w.iter().sum::<f32>() / w.len() as f32;
    if mean < 0.2 {
        return Err(invalid(format!(
            "gemma4: {name} looks like an unbaked (raw w, mean {mean:+.3}, min {mn:+.3}) norm; \
             expected the +1.0 offset baked into the GGUF"
        )));
    }
    Ok(())
}

impl Gemma4Model {
    /// Whether the big weight tensors alias the registered GGUF mapping
    /// (zero-copy residency): their bytes are file-resident pages, so a MEM
    /// reporter must not also price them as `file_bytes=`.
    #[inline]
    pub fn weights_are_mapped(&self) -> bool {
        self.zero_copy.is_some()
    }

    /// Loads and uploads the catalog eagerly (no expert cache).
    pub fn load(path: &Path, device: i32) -> Result<Self> {
        let off = talus_mem::ExpertCacheConfig {
            mode: talus_mem::ExpertCacheMode::Off,
            ..talus_mem::ExpertCacheConfig::default()
        };
        let (m, _, _) = Self::load_with_expert_cache(path, device, &off)?;
        Ok(m)
    }

    /// Loads dense weights and (when `expert_cfg.mode != Off`, HIP VMM is available, and the
    /// expert tensors are non-BF16 quantized slabs) backs `exp_gate_up` / `exp_down` with
    /// [`talus_mem::SparseVmmExpertCache`] + [`talus_mem::FileExpertSource`].
    pub fn load_with_expert_cache(
        path: &Path,
        device: i32,
        expert_cfg: &talus_mem::ExpertCacheConfig,
    ) -> Result<(
        Self,
        Option<talus_mem::SparseVmmExpertCache>,
        Option<Gemma4ExpertSource>,
    )> {
        let file = GgufFile::open(path)?;
        let mut meta = Gemma4Meta::from_gguf(&file)?;
        // On an APU "device memory" *is* GTT-mapped system memory, so a
        // registered file mapping is already device-resident: kernels read
        // the file's own pages and the classic upload's weight copy (15.8
        // GiB here) collapses to driver bookkeeping (~1.5 GiB measured on
        // this driver, flat under kernel reads). Registered pages are pinned
        // like `mlock`, but the copy pinned them twice over: GTT pages plus
        // the page cache holding the file's. `TALUS_GEMMA4_COPY_WEIGHTS`
        // forces the copy path for A/B checks.
        let want_sparse = expert_cfg.mode != talus_mem::ExpertCacheMode::Off
            && talus_hip::vmm::available()
            && file.path().is_some();
        // Skip whole-file `hipHostRegister` when sparse VMM expert caching is active:
        // `hipHostRegister` pins the entire GGUF mapping (including cold experts) in RAM,
        // defeating physical VMM eviction on unified-memory APUs.
        let zero_copy = match (
            !want_sparse && std::env::var_os("TALUS_GEMMA4_COPY_WEIGHTS").is_none(),
            file.mapped_base(),
        ) {
            (true, Some(base)) => {
                let flags = hip_sys::hipHostRegisterMapped | hip_sys::hipHostRegisterPortable;
                // SAFETY: registers the whole mapping; `file` is stored
                // ahead of the weight fields so every derived pointer
                // outlives it.
                let err = unsafe {
                    hip_sys::hipHostRegister(base as *mut c_void, file.mapped_len(), flags)
                };
                if err == hip_sys::hipSuccess {
                    eprintln!(
                        "gemma4: {:.1} GiB of weights mapped zero-copy",
                        file.mapped_len() as f64 / (1 << 30) as f64
                    );
                    Some(base)
                } else {
                    unsafe {
                        let _ = hip_sys::hipGetLastError();
                    }
                    eprintln!("gemma4: registration refused; copying weights to GTT");
                    None
                }
            }
            _ => None,
        };
        let _ = device; // hipMalloc honors the current device set by talus-hip.

        let n_vocab = meta.n_vocab;
        let mut by_name: BTreeMap<&str, &TensorEntry> = BTreeMap::new();
        for t in file.tensors() {
            by_name.insert(t.name.as_str(), t);
        }
        let tensor = |name: &str| -> Result<&TensorEntry> {
            by_name
                .get(name)
                .copied()
                .ok_or_else(|| invalid(format!("gemma4: missing tensor {name}")))
        };
        let host_f32 = |name: &str| -> Result<Box<[f32]>> {
            let t = tensor(name)?;
            let raw = file.tensor_data(t)?;
            let n = t.elements() as usize;
            let mut v = vec![0f32; n];
            dequant_row(t.qtype, raw, &mut v)?;
            check_baked_norm(name, &v)?;
            Ok(v.into_boxed_slice())
        };
        // `attn_k_norm.weight` ships as the RAW gain (constant ≈0.12/0.06, no
        // +1 offset): a weightless RMSNorm times w is its final form, so the
        // per-head norm+rope fold must NOT assume the baked parameterization.
        let host_f32_raw = |name: &str| -> Result<Box<[f32]>> {
            let t = tensor(name)?;
            let raw = file.tensor_data(t)?;
            let n = t.elements() as usize;
            let mut v = vec![0f32; n];
            dequant_row(t.qtype, raw, &mut v)?;
            Ok(v.into_boxed_slice())
        };
        let upload = |name: &str, scale_tensor: Option<&str>| -> Result<DevTensor> {
            let t = tensor(name)?;
            upload_tensor(&file, t, scale_tensor.map(tensor).transpose()?, zero_copy)
        };
        // Item 4 (QAT WMMA fast paths): the QAT export is uniform smart-Q4_0,
        // so every dense projection lands as Q4_0 and the Q8_0-gated prefill
        // fast paths — the P30 attn_qkv slab, the P24a fused GeGLU, and the P7
        // dense WMMA GEMM (`pf_dense_ok`) — all refuse and fall back to mmvq.
        // Repack those dense tensors to Q8_0 at load (exact: the centred 4-bit
        // codes sit on the Q8_0 grid, factor 1.0 = no rescale) so the fast
        // paths arm.  Routed experts stay Q4_0; the grouped prefill now decodes
        // them natively via the vendored kQ4_0 routed GEMM (see engine.rs).
        // Kill switch TALUS_GEMMA4_Q4_DENSE_REPACK=0 restores the Q4_0/mmvq
        // behavior for A/B against the fallback.
        let q4_dense_repack = std::env::var("TALUS_GEMMA4_Q4_DENSE_REPACK")
            .map(|v| v != "0")
            .unwrap_or(true);
        let upload_dense = |name: &str| -> Result<DevTensor> {
            let t = tensor(name)?;
            if q4_dense_repack && t.qtype == QuantType::Q4_0 {
                use std::sync::atomic::{AtomicBool, Ordering};
                static LOGGED: AtomicBool = AtomicBool::new(false);
                if !LOGGED.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "gemma4: QAT dense Q4_0 -> Q8_0 repack ON (TALUS_GEMMA4_Q4_DENSE_REPACK=0 restores mmvq)"
                    );
                }
                upload_prescaled_q4_emb(&file, t, 1.0)
            } else {
                upload_tensor(&file, t, None, zero_copy)
            }
        };

        let n_e = meta.n_experts;
        let mut sparse_specs: Vec<(usize, usize)> = Vec::new();
        let mut sparse_layout: Vec<(u64, usize, usize)> = Vec::new();
        let mut sparse_kpad: Vec<Option<(usize, usize, usize)>> = Vec::new();
        let mut sparse_layer_ids: Vec<(usize, usize, usize, Option<usize>)> = Vec::new();
        let describe_sparse_exp = |name: &str,
                                   scale_name: Option<&str>|
         -> Result<Option<(DevTensor, u64, usize, usize)>> {
            let t = tensor(name)?;
            // Wire type 30 may carry BF16 (2 B/elem), which has no GPU matvec/MMvQ lane and
            // must be requantized host-side to Q8_0 (see `upload_tensor`). Raw FileExpertSource
            // copies bytes verbatim without transcoding, so BF16 expert slabs stay eager.
            if t.qtype == QuantType::BF16 {
                return Ok(None);
            }
            let shape = t.shape();
            if shape.len() != 3 {
                return Ok(None);
            }
            let (n_experts, n_out, n_in) =
                (shape[2] as usize, shape[1] as usize, shape[0] as usize);
            if n_experts <= 1 {
                return Ok(None);
            }
            let row_bytes = block_bytes(t.qtype, n_in)?;
            let exp_bytes = n_out * row_bytes;
            let total_bytes = n_experts * exp_bytes;
            let (expert_scale, expert_scale_dev) = if let Some(sn) = scale_name {
                if let Some(st) = by_name.get(sn).copied() {
                    let raw = file.tensor_data(st)?;
                    let mut v = vec![1f32; n_experts];
                    dequant_row(st.qtype, raw, &mut v)?;
                    let dev = DevBuf::alloc(v.len() * 4)?;
                    hip_write(dev.as_mut_ptr(), by_bytes(&v))?;
                    (Some(v.into_boxed_slice()), Some(dev))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            let abs_off = file.data_start() + t.offset;
            let dt = DevTensor {
                dev: std::ptr::null_mut(),
                qtype: t.qtype,
                n_experts,
                n_in,
                n_out,
                nbytes: total_bytes,
                row_bytes,
                expert_scale,
                expert_scale_dev,
            };
            Ok(Some((dt, abs_off, n_experts, exp_bytes)))
        };
        let mut layers = Vec::with_capacity(meta.n_layer);
        for il in 0..meta.n_layer {
            let b = |s: &str| format!("blk.{il}.{s}");
            let head_dim = meta.head_dim(il);
            let attn_q_norm = host_f32(&b("attn_q_norm.weight"))?;
            if attn_q_norm.len() != head_dim {
                return Err(invalid(format!(
                    "gemma4: blk.{il} attn_q_norm len {} != head_dim {head_dim}",
                    attn_q_norm.len()
                )));
            }
            let router_scale = host_f32(&b("ffn_gate_inp.scale"))?;
            let proj_t = tensor(&b("ffn_gate_inp.weight"))?;
            let mut router_h = vec![0f32; meta.n_embd * n_e];
            dequant_row(proj_t.qtype, file.tensor_data(proj_t)?, &mut router_h)?;
            // Fold `router.scale` column-wise so the normed stream needs no
            // separate elementwise multiply (`y = h·(W ⊙ s)^T`).
            if router_scale.len() == meta.n_embd {
                for e in 0..n_e {
                    for j in 0..meta.n_embd {
                        router_h[e * meta.n_embd + j] *= router_scale[j];
                    }
                }
            }
            // HF: expert_scores = proj(h * scale) * hidden^-0.5 - the
            // scalar_root_size is a SOFTMAX TEMPERATURE, not decoration;
            // omitting it sharpens the routing distribution ~sqrt(h)x hot.
            let root = 1f32 / (meta.n_embd as f32).sqrt();
            for v in router_h.iter_mut() {
                *v *= root;
            }
            let per_expert_scale = match by_name.get(b("ffn_gate_inp.per_expert_scale").as_str()) {
                Some(t) => {
                    let raw = file.tensor_data(t)?;
                    let mut v = vec![1f32; n_e];
                    dequant_row(t.qtype, raw, &mut v)?;
                    v
                }
                None => vec![1f32; n_e],
            };
            let (gate_up, exp_down) = if want_sparse {
                if let (Some((gu, go, gn, gb)), Some((dn, doff, dn_n, db))) = (
                    describe_sparse_exp(&b("ffn_gate_up_exps.weight"), None)?,
                    describe_sparse_exp(
                        &b("ffn_down_exps.weight"),
                        Some(&b("ffn_down_exps.scale")),
                    )?,
                ) {
                    let gu_s = sparse_specs.len();
                    sparse_specs.push((gn, gb));
                    sparse_layout.push((go, gn, gb));
                    sparse_kpad.push(None);
                    let dn_s = sparse_specs.len();
                    sparse_specs.push((dn_n, db));
                    sparse_layout.push((doff, dn_n, db));
                    sparse_kpad.push(None);
                    let f = meta.n_ffn_expert;
                    let h = meta.n_embd;
                    let dn_pad_s =
                        if f % 256 != 0 && f % 32 == 0 && h > 0 && db % (h * (f / 32)) == 0 {
                            let dn_kpad = f.div_ceil(256) * 256;
                            let blk = db / (h * (f / 32));
                            let row_orig = (f / 32) * blk;
                            let row_pad = (dn_kpad / 32) * blk;
                            let pad_eb = h * row_pad;
                            let ps = sparse_specs.len();
                            sparse_specs.push((dn_n, pad_eb));
                            sparse_layout.push((doff, dn_n, db));
                            sparse_kpad.push(Some((h, row_orig, row_pad)));
                            Some(ps)
                        } else {
                            None
                        };
                    sparse_layer_ids.push((il, gu_s, dn_s, dn_pad_s));
                    (gu, dn)
                } else {
                    (
                        upload(&b("ffn_gate_up_exps.weight"), None)?,
                        upload(&b("ffn_down_exps.weight"), Some(&b("ffn_down_exps.scale")))?,
                    )
                }
            } else {
                (
                    upload(&b("ffn_gate_up_exps.weight"), None)?,
                    upload(&b("ffn_down_exps.weight"), Some(&b("ffn_down_exps.scale")))?,
                )
            };
            if gate_up.n_experts != n_e {
                return Err(invalid(format!(
                    "gemma4: blk.{il} expert slab count {} != {n_e}",
                    gate_up.n_experts
                )));
            }

            if std::env::var_os("TALUS_GEMMA4_QTYPES").is_some() && (il == 0 || il == 5) {
                let qt = |n: &str| by_name.get(n).map_or(0, |t| t.qtype as u8);
                eprintln!(
                    "gemma4-qtypes: il {il} q={} k={} v={} o={} sh_gate={} sh_up={} sh_down={} gate_up_exp={} down_exp={}",
                    qt(&b("attn_q.weight")), qt(&b("attn_k.weight")), qt(&b("attn_v.weight")),
                    qt(&b("attn_output.weight")), qt(&b("ffn_gate.weight")), qt(&b("ffn_up.weight")),
                    qt(&b("ffn_down.weight")), qt(&b("ffn_gate_exps.weight")), qt(&b("ffn_down_exps.weight"))
                );
            }

            let sh_gate = upload_dense(&b("ffn_gate.weight"))?;
            let sh_up = upload_dense(&b("ffn_up.weight"))?;
            // P24: the fused GeGLU GEMM reads one [gate | up] row-major slab —
            // both halves share `n_in` here, so the concatenation is a plain
            // device-side copy of the uploaded slabs (~2 MiB/layer).
            let sh_gate_up = if matches!(sh_gate.qtype, QuantType::Q8_0)
                && matches!(sh_up.qtype, QuantType::Q8_0)
                && sh_gate.n_experts == 1
                && sh_up.n_experts == 1
                && sh_gate.n_in == sh_up.n_in
                && sh_gate.row_bytes == sh_up.row_bytes
            {
                let nbytes = sh_gate.nbytes + sh_up.nbytes;
                let dev = hip_alloc_bytes(nbytes)?;
                hip_copy_d2d(dev, sh_gate.dev, sh_gate.nbytes)?;
                hip_copy_d2d(
                    unsafe { (dev as *mut u8).add(sh_gate.nbytes) as *mut c_void },
                    sh_up.dev,
                    sh_up.nbytes,
                )?;
                Some(DevTensor {
                    dev,
                    qtype: QuantType::Q8_0,
                    n_experts: 1,
                    n_in: sh_gate.n_in,
                    n_out: sh_gate.n_out + sh_up.n_out,
                    nbytes,
                    row_bytes: sh_gate.row_bytes,
                    expert_scale: None,
                    expert_scale_dev: None,
                })
            } else {
                None
            };

            // P30: concatenate the attention projections into one row-major
            // Q8_0 slab ([q | k | v], v omitted on global layers) so the fused
            // post-pass runs a single WMMA GEMM — same precedent as
            // `sh_gate_up` above (plain device-side copy of uploaded slabs).
            let attn_q = upload_dense(&b("attn_q.weight"))?;
            let attn_k = upload_dense(&b("attn_k.weight"))?;
            let attn_v = match by_name.get(b("attn_v.weight").as_str()) {
                Some(_) => Some(upload_dense(&b("attn_v.weight"))?),
                None => None,
            };
            let seg_ok = |w: &DevTensor| {
                matches!(w.qtype, QuantType::Q8_0) && w.n_experts == 1 && w.n_in == meta.n_embd
            };
            let attn_qkv = {
                let mut segs: Vec<&DevTensor> = vec![&attn_q, &attn_k];
                if let Some(v) = attn_v.as_ref() {
                    segs.push(v);
                }
                let homogeneous = segs.iter().all(|w| seg_ok(w))
                    && segs[0].n_in == segs[1].n_in
                    && segs.windows(2).all(|p| p[0].row_bytes == p[1].row_bytes);
                if !homogeneous {
                    None
                } else {
                    let nbytes: usize = segs.iter().map(|w| w.nbytes).sum();
                    let dev = hip_alloc_bytes(nbytes)?;
                    let mut off = 0usize;
                    for w in &segs {
                        hip_copy_d2d(
                            unsafe { (dev as *mut u8).add(off) as *mut c_void },
                            w.dev,
                            w.nbytes,
                        )?;
                        off += w.nbytes;
                    }
                    Some(DevTensor {
                        dev,
                        qtype: QuantType::Q8_0,
                        n_experts: 1,
                        n_in: segs[0].n_in,
                        n_out: segs.iter().map(|w| w.n_out).sum(),
                        nbytes,
                        row_bytes: segs[0].row_bytes,
                        expert_scale: None,
                        expert_scale_dev: None,
                    })
                }
            };
            let attn_output = upload_dense(&b("attn_output.weight"))?;
            let f16w = std::env::var_os("TALUS_GEMMA4_F16W")
                .map(|v| v != "0")
                .unwrap_or(false);
            if il == 0 && std::env::var_os("TALUS_GEMMA4_F16W").is_some() {
                eprintln!(
                    "gemma4-f16w-load: flag set, qkv slab {} o qtype {}",
                    attn_qkv.is_some(),
                    attn_output.qtype as i32
                );
            }
            let (attn_qkv_h, attn_o_h, sh_gate_up_h) = if f16w {
                (
                    attn_qkv
                        .as_ref()
                        .and_then(|s| q8_dev_to_f16(s.dev, s.nbytes, s.n_in)),
                    if matches!(attn_output.qtype, QuantType::Q8_0) && attn_output.n_experts == 1 {
                        q8_dev_to_f16(attn_output.dev, attn_output.nbytes, attn_output.n_in)
                    } else {
                        None
                    },
                    sh_gate_up
                        .as_ref()
                        .and_then(|s| q8_dev_to_f16(s.dev, s.nbytes, s.n_in)),
                )
            } else {
                (None, None, None)
            };
            layers.push(Gemma4Layer {
                attn_q,
                attn_k,
                attn_v,
                attn_qkv,
                attn_qkv_h,
                attn_o_h,
                sh_gate_up_h,
                attn_output,
                attn_k_norm: upload_gains(&host_f32_raw(&b("attn_k_norm.weight"))?)?,
                attn_q_norm: upload_gains(&attn_q_norm)?,
                attn_norm: upload_gains(&host_f32(&b("attn_norm.weight"))?)?,
                post_attention_norm: upload_gains(&host_f32(&b("post_attention_norm.weight"))?)?,
                ffn_norm: upload_gains(&host_f32(&b("ffn_norm.weight"))?)?,
                post_ffw_norm: upload_gains(&host_f32(&b("post_ffw_norm.weight"))?)?,
                post_ffw_norm_1: upload_gains(&host_f32(&b("post_ffw_norm_1.weight"))?)?,
                post_ffw_norm_2: upload_gains(&host_f32(&b("post_ffw_norm_2.weight"))?)?,
                pre_ffw_norm_2: upload_gains(&host_f32(&b("pre_ffw_norm_2.weight"))?)?,
                layer_scalar: host_f32_raw(&b("layer_output_scale.weight"))?[0],
                sh_gate,
                sh_up,
                sh_gate_up,
                sh_down: upload_dense(&b("ffn_down.weight"))?,
                router: DevTensor {
                    dev: hip_alloc_bytes(router_h.len() * 4)?,
                    qtype: QuantType::F32,
                    n_experts: 1,
                    n_in: meta.n_embd,
                    n_out: n_e,
                    nbytes: router_h.len() * 4,
                    row_bytes: meta.n_embd * 4,
                    expert_scale: None,
                    expert_scale_dev: None,
                },
                router_scale,
                per_expert_scale: per_expert_scale.into_boxed_slice(),
                exp_gate_up: gate_up,
                exp_down,
                sparse_expert_pair: None,
                sparse_dn_pad: None,
            });
            // Upload the folded router after constructing its DevTensor slot.
            let l = layers.last_mut().unwrap();
            hip_write(l.router.dev, by_bytes(&router_h))?;
            // Global layers must omit `attn_v` (k_eq_v) and swa layers must
            // carry it; the alias decision at forward time keys off this.
            if meta.is_full(il) {
                if layers[il].attn_v.is_some() {
                    return Err(invalid(format!(
                        "gemma4: global layer {il} unexpectedly carries attn_v"
                    )));
                }
            } else if layers[il].attn_v.is_none() {
                return Err(invalid(format!(
                    "gemma4: sliding layer {il} is missing attn_v"
                )));
            }
        }

        let emb_t = tensor("token_embd.weight")?;
        if meta.n_vocab == 0 {
            // `tokenizer.ggml.tokens` absent: recover the table height.
            meta.n_vocab = emb_t.shape().get(1).copied().unwrap_or(0) as usize;
        }
        // `TextScaledWordEmbedding`: fold `sqrt(n_embd)` into the Q8_0 block
        // deltas so `tk_embed_q8_0` yields the scaled stream directly; the
        // tied-head logits are unscaled by the same constant before the
        // softcap (engine).
        // Some exports omit or store the tokenizer array in a shape the
        // generic accessor misses; the embedding table is authoritative for
        // output width either way.
        let emb_rows = emb_t.dims[1] as usize;
        if meta.n_vocab != 0 && meta.n_vocab != emb_rows {
            return Err(invalid(format!(
                "gemma4: tokenizer n_vocab {} != token_embd rows {emb_rows}",
                meta.n_vocab
            )));
        }
        meta.n_vocab = emb_rows;
        eprintln!(
            "gemma4-dbg: n_vocab {emb_rows} (tokenizer {})",
            if meta.n_vocab == 0 { 0 } else { emb_rows }
        );
        let token_embd = match emb_t.qtype {
            QuantType::Q8_0 => upload_prescaled_q8(&file, emb_t, EMBD_SCALE)?,
            // QAT exports ship the table as smart-Q4_0; requantize at load so
            // `tk_embed_q8_0` and the tied head see their Q8_0 layout.
            QuantType::Q4_0 => upload_prescaled_q4_emb(&file, emb_t, EMBD_SCALE)?,
            other => {
                return Err(invalid(format!(
                    "gemma4: token_embd.weight is {other:?}; the embed kernel reads Q8_0 rows \
                     (convert the checkpoint first — Q4_0 requantizes at load)"
                )))
            }
        };
        let _ = n_vocab;

        let (expert_cache, expert_source) = if want_sparse && !sparse_specs.is_empty() {
            let sc = talus_mem::SparseVmmExpertCache::open(expert_cfg.clone(), &sparse_specs)
                .map_err(invalid)?;
            let inner = talus_mem::FileExpertSource::open(
                file.path().unwrap(),
                sparse_layout,
                expert_cfg.io,
            )
            .map_err(invalid)?;
            let es = Gemma4ExpertSource {
                inner,
                kpad: sparse_kpad,
                raw_buf: Vec::new(),
            };
            for (il, gu_s, dn_s, dn_pad_s) in sparse_layer_ids {
                layers[il].exp_gate_up.dev = sc.layer_base(gu_s) as *mut c_void;
                layers[il].exp_down.dev = sc.layer_base(dn_s) as *mut c_void;
                layers[il].sparse_expert_pair = Some((gu_s, dn_s));
                layers[il].sparse_dn_pad = dn_pad_s;
            }
            eprintln!(
                "gemma4: sparse VMM expert cache active ({} expert tensors, io={})",
                sparse_specs.len(),
                expert_cfg.io.as_str()
            );
            (Some(sc), Some(es))
        } else {
            (None, None)
        };

        Ok((
            Gemma4Model {
                meta,
                layers,
                token_embd,
                output_norm: upload_gains(&host_f32("output_norm.weight")?)?,
                file,
                zero_copy,
            },
            expert_cache,
            expert_source,
        ))
    }
}

/// Uploads a Q8_0 tensor with every block's FP16 delta pre-multiplied by
/// `factor` (quant codes untouched). Delta rounding (~2^-11 relative) is far
/// below Q8_0's own quantization step.
fn upload_prescaled_q8(file: &GgufFile, t: &TensorEntry, factor: f32) -> Result<DevTensor> {
    use talus_kernels::f32_to_f16;
    let shape = t.shape();
    if shape.len() != 2 {
        return upload_tensor(file, t, None, None);
    }
    let (n_in, n_out) = (shape[0] as usize, shape[1] as usize);
    let row_bytes = block_bytes(QuantType::Q8_0, n_in)?;
    let nbytes = n_out * row_bytes;
    let mut buf = file.tensor_data(t)?[..nbytes].to_vec();
    for blk in buf.chunks_exact_mut(34) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        blk[0..2].copy_from_slice(&f32_to_f16(d * factor).to_le_bytes());
    }
    let dev = hip_alloc_bytes(nbytes)?;
    hip_write(dev, &buf)?;
    Ok(DevTensor {
        dev,
        qtype: QuantType::Q8_0,
        n_experts: 1,
        n_in,
        n_out,
        nbytes,
        row_bytes,
        expert_scale: None,
        expert_scale_dev: None,
    })
}

/// Uploads a Q4_0 tensor as prescaled Q8_0: every 32-weight block dequantizes
/// host-side (`d * (q - 8)`, the centred ggml code) and requantizes with
/// `factor` folded into the new block delta.  The centred codes (-8..=7) sit
/// exactly on the Q8_0 grid, so this is lossless up to the same f16-delta
/// rounding as `upload_prescaled_q8`.  Used for QAT exports whose
/// `token_embd.weight` is smart-Q4_0 while `tk_embed_q8_0` (and the tied
/// head) read Q8_0 rows.
fn upload_prescaled_q4_emb(file: &GgufFile, t: &TensorEntry, factor: f32) -> Result<DevTensor> {
    use talus_kernels::f32_to_f16;
    let shape = t.shape();
    if shape.len() != 2 {
        return Err(invalid(format!(
            "gemma4: Q4_0 token_embd.weight has rank {}",
            shape.len()
        )));
    }
    let (n_in, n_out) = (shape[0] as usize, shape[1] as usize);
    if n_in % 32 != 0 {
        return Err(invalid(format!(
            "gemma4: Q4_0 token_embd width {n_in} not a multiple of 32"
        )));
    }
    let in_row = block_bytes(QuantType::Q4_0, n_in)?;
    let out_row = block_bytes(QuantType::Q8_0, n_in)?;
    let nbytes_in = n_out * in_row;
    let raw = file.tensor_data(t)?[..nbytes_in].to_vec();
    let mut buf = vec![0u8; n_out * out_row];
    for col in 0..n_out {
        for b in 0..n_in / 32 {
            let src = &raw[col * in_row + b * 18..][..18];
            let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]])) * factor;
            let dst = &mut buf[col * out_row + b * 34..][..34];
            dst[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            // Canonical ggml Q4_0: byte j holds element j in its low nibble and
            // element j+16 in its high one, and the codes are CENTRED — the
            // value is d*(q-8), not d*q (ggml-quants.c dequantize_row_q4_0).
            // Store the centred code on the Q8_0 grid so tk_embed_q8_0's
            // d*int8(code) reproduces the true value.
            for j in 0..32 {
                let byte = src[2 + j % 16];
                let q = if j < 16 { byte & 0xF } else { byte >> 4 };
                dst[2 + j] = (q as i8).wrapping_sub(8) as u8; // -8..=7: exact on the Q8_0 grid
            }
        }
    }
    let dev = hip_alloc_bytes(n_out * out_row)?;
    hip_write(dev, &buf)?;
    let mib = (n_out * out_row) >> 20;
    if mib >= 64 {
        // Only the embedding table is worth a boot-log line; the QAT dense
        // repack runs this per projection (30 layers x 7) at a few MiB each.
        eprintln!("gemma4: Q4_0 -> prescaled Q8_0 repack ({mib} MiB host pass)");
    }
    Ok(DevTensor {
        dev,
        qtype: QuantType::Q8_0,
        n_experts: 1,
        n_in,
        n_out,
        nbytes: n_out * out_row,
        row_bytes: out_row,
        expert_scale: None,
        expert_scale_dev: None,
    })
}

/// P34: host-side Q8_0 (34-byte blocks, row-major [n_out][n_in]) -> binary16
/// conversion for the f16-weight dense twins.  `None` on ineligible shapes.
fn q8_dev_to_f16(dev: *mut c_void, nbytes: usize, n_in: usize) -> Option<DevBuf> {
    use talus_kernels::f32_to_f16;
    if n_in % 32 != 0 {
        return None;
    }
    let blocks = n_in / 32;
    let row_bytes = blocks * 34;
    if nbytes % row_bytes != 0 {
        return None;
    }
    let rows = nbytes / row_bytes;
    let mut raw = vec![0u8; nbytes];
    let st = unsafe {
        hip_sys::hipMemcpy(
            raw.as_mut_ptr() as *mut c_void,
            dev,
            nbytes,
            hip_sys::hipMemcpyDeviceToHost,
        )
    };
    if st != hip_sys::hipSuccess {
        return None;
    }
    let mut out = vec![0u8; rows * n_in * 2];
    for r in 0..rows {
        for b in 0..blocks {
            let blk = &raw[r * row_bytes + b * 34..][..34];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..32 {
                let q = blk[2 + j] as i8 as f32;
                let h = f32_to_f16(q * d).to_le_bytes();
                out[(r * n_in + b * 32 + j) * 2..][..2].copy_from_slice(&h);
            }
        }
    }
    let db = DevBuf::alloc(rows * n_in * 2).ok()?;
    hip_write(db.as_mut_ptr(), &out).ok()?;
    Some(db)
}

// ---- helpers -------------------------------------------------------------

/// Host dequantizer for the small FP32-destination loads (norms, router,
/// scalars, embedding). Mirrors `laguna::weights::dequant_embd_row`.
pub fn dequant_row(qtype: QuantType, raw: &[u8], dst: &mut [f32]) -> Result<()> {
    use QuantType::*;
    let n = dst.len();
    match qtype {
        F32 => {
            let need = n * 4;
            if raw.len() < need {
                return Err(invalid("dequant F32: short data"));
            }
            for i in 0..n {
                dst[i] = f32::from_le_bytes([
                    raw[i * 4],
                    raw[i * 4 + 1],
                    raw[i * 4 + 2],
                    raw[i * 4 + 3],
                ]);
            }
            Ok(())
        }
        F16 => {
            for i in 0..n {
                let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                dst[i] = f16_to_f32(bits);
            }
            Ok(())
        }
        BF16 => {
            for i in 0..n {
                let bits = (raw[i * 2] as u32) | ((raw[i * 2 + 1] as u32) << 8);
                dst[i] = f32::from_bits(bits << 16);
            }
            Ok(())
        }
        Q8_0 => {
            const BS: usize = 32;
            let blocks = n / BS + usize::from(n % BS != 0);
            if raw.len() < blocks * (2 + BS) {
                return Err(invalid("dequant Q8_0: short data"));
            }
            let mut off = 0usize;
            for b in 0..blocks {
                let d = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                off += 2;
                let lim = (n - b * BS).min(BS);
                for j in 0..BS {
                    let q = raw[off + j] as i8 as f32;
                    if j < lim {
                        dst[b * BS + j] = d * q;
                    }
                    // always advance: all 32 bytes are on the wire
                }
                off += BS;
            }
            Ok(())
        }
        other => Err(invalid(format!(
            "gemma4: host dequant unsupported for {other:?}"
        ))),
    }
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1f;
    let man = (bits & 0x3ff) as u32;
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        let mut e = 127 - 15 + 1;
        let mut m = man;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
    } else if exp == 0x1f {
        f32::from_bits(sign | 0x7f80_0000 | (man << 13))
    } else {
        f32::from_bits(sign | (((exp as u32) + 127 - 15) << 23) | (man << 13))
    }
}

/// Uploads one GGUF tensor to the device verbatim, resolving optional
/// per-expert FP32 scale sidecars (e.g. `ffn_down_exps.scale`).
pub(crate) fn upload_tensor(
    file: &GgufFile,
    t: &TensorEntry,
    scale: Option<&TensorEntry>,
    zero_copy: Option<*mut u8>,
) -> Result<DevTensor> {
    // GGUF dims are innermost-first: 2-D is `(K, N)`, 3-D expert slabs are
    // `(K, N, E)` with each expert a contiguous `(N, K)` row-major block.
    let shape = t.shape();
    let (n_experts, n_out, n_in) = match shape.len() {
        2 => (1usize, shape[1] as usize, shape[0] as usize),
        3 => (shape[2] as usize, shape[1] as usize, shape[0] as usize),
        _ => {
            return Err(invalid(format!(
                "gemma4: tensor {} has {} dims, expected 2 or 3",
                t.name,
                shape.len()
            )))
        }
    };
    let total = n_experts * n_out;
    // Wire 30 is contested between BF16 (classical GGML) and Q8_K
    // (llama.cpp current).  The file's own offsets disambiguate per tensor:
    // a BF16 row is 2 B/elem, a quantised row strictly more; anything wider
    // than 2 B/elem is not BF16 data regardless of the type tag.
    let wire_bf16 =
        t.qtype == QuantType::BF16 && file.tensor_data(t)?.len() <= n_experts * n_out * n_in * 2;
    let qtype = if wire_bf16 { QuantType::Q8_0 } else { t.qtype };
    let row_bytes = block_bytes(qtype, n_in)?;
    let nbytes = total * row_bytes;
    let raw = file.tensor_data(t)?;
    if raw.len() < nbytes {
        return Err(invalid(format!(
            "gemma4: tensor {} short by {} bytes",
            t.name,
            nbytes - raw.len()
        )));
    }
    // No MMvQ or matvec lane speaks BF16 weights, and the checkpoints'
    // BF16 rows (UD "Q8_K_XL" exports ship hot blocks this way) are
    // exactly 2 B/elem.  Requantize host-side to Q8_0 — the format every
    // lane already runs, the format the file's own projection tensors
    // ride in, and one block format for q/k/v/gate/down *and* the
    // 128-expert slabs.  Rows quantize on their own extents, so shared
    // helpers (dequant_row on the golden path) see faithful magnitudes.
    let mut cow;
    let raw: &[u8] = if wire_bf16 {
        use talus_kernels::f32_to_f16;
        let elems = n_experts * n_out * n_in;
        cow = Vec::with_capacity(nbytes);
        for r in 0..(elems / 32) {
            let mut amax = 0f32;
            for i in 0..32 {
                let bits =
                    u32::from_le_bytes([raw[(r * 32 + i) * 2], raw[(r * 32 + i) * 2 + 1], 0, 0]);
                let a = f32::from_bits(bits << 16).abs();
                if a > amax {
                    amax = a;
                }
            }
            let delta = if amax == 0f32 { 1f32 } else { amax / 127f32 };
            cow.extend_from_slice(&f32_to_f16(delta).to_le_bytes());
            for i in 0..32 {
                let bits =
                    u32::from_le_bytes([raw[(r * 32 + i) * 2], raw[(r * 32 + i) * 2 + 1], 0, 0]);
                let v = f32::from_bits(bits << 16);
                let q = (v / delta).round().clamp(-127f32, 127f32) as i8;
                cow.push(q as u8);
            }
        }
        debug_assert_eq!(cow.len(), nbytes);
        &cow
    } else {
        raw
    };
    // With a registered mapping the tensor's bytes are already device
    // readable, so the "upload" is the slice pointer itself — except for
    // host-requantised BF16, whose bytes exist only in the cow.
    let dev = match zero_copy.filter(|_| !wire_bf16) {
        Some(_) => raw.as_ptr() as *mut c_void,
        None => {
            let d = hip_alloc_bytes(nbytes)?;
            hip_write(d, raw)?;
            d
        }
    };
    let expert_scale = match scale {
        Some(s) => {
            let mut v = vec![1f32; n_experts];
            dequant_row(s.qtype, file.tensor_data(s)?, &mut v)?;
            Some(v.into_boxed_slice())
        }
        None => None,
    };
    // P17: the device router folds the down scale into the combine weights, so
    // it needs a device-resident copy (tiny: n_experts f32 per layer).
    let expert_scale_dev = match &expert_scale {
        Some(v) => {
            let d = DevBuf::alloc(v.len() * 4)?;
            hip_write(d.as_mut_ptr(), unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4)
            })?;
            Some(d)
        }
        None => None,
    };
    Ok(DevTensor {
        dev,
        qtype,
        n_experts,
        n_in,
        n_out,
        nbytes,
        row_bytes,
        expert_scale,
        expert_scale_dev,
    })
}

/// Bytes per row of `n_in` elements for a quantized/unquantized GGML type.
/// Requires `n_in` to be a multiple of the type's block size (guaranteed by
/// `talus_gguf::compute_tensor_byte_size` at header parse time; re-checked
/// here so per-expert row addressing can never silently truncate).
pub fn block_bytes(qtype: QuantType, n_in: usize) -> Result<usize> {
    let (bs, ts) = talus_gguf::block_geometry(qtype);
    let (bs, ts) = (bs as usize, ts as usize);
    if bs == 0 || n_in % bs != 0 {
        return Err(invalid(format!(
            "gemma4: n_in={n_in} not divisible by {qtype:?} block size {bs}"
        )));
    }
    Ok(n_in / bs * ts)
}

#[inline]
fn by_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// `CoreError::InvalidArgument` shorthand (the enum has no plain `Invalid`).
#[inline]
fn invalid(reason: impl Into<String>) -> CoreError {
    CoreError::InvalidArgument {
        reason: reason.into(),
    }
}

/// Uploads a host FP32 gain vector to an RAII device buffer.  The RMSNorm
/// and fused norm+rope kernels dereference their weight arrays on the GPU,
/// so every `*_norm` gain must be device-resident before the forward pass.
pub(crate) fn upload_gains(v: &[f32]) -> Result<DevBuf> {
    let buf = DevBuf::alloc(v.len() * 4)?;
    let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    hip_write(buf.as_mut_ptr(), raw)?;
    Ok(buf)
}

// Thin hip_sys wrappers so tests can override allocations if needed.
fn hip_alloc_bytes(n: usize) -> Result<*mut c_void> {
    let mut p: *mut c_void = std::ptr::null_mut();
    let err = unsafe { hip_sys::hipMalloc(&mut p, n) };
    if err != hip_sys::hipSuccess {
        return Err(CoreError::HipError {
            code: err.0,
            message: format!("gemma4: hipMalloc({n}) failed"),
        });
    }
    Ok(p)
}
fn hip_write(dst: *mut c_void, src: &[u8]) -> Result<()> {
    let err = unsafe {
        hip_sys::hipMemcpy(
            dst,
            src.as_ptr() as *const c_void,
            src.len(),
            hip_sys::hipMemcpyHostToDevice,
        )
    };
    if err != hip_sys::hipSuccess {
        return Err(CoreError::HipError {
            code: err.0,
            message: "gemma4: hipMemcpy H2D failed".to_string(),
        });
    }
    Ok(())
}
/// P24: device-to-device copy for the concatenated [gate | up] slab — both
/// endpoints are device-resident (uploaded slabs or registered zero-copy
/// mappings), so D2D never touches the host.
fn hip_copy_d2d(dst: *mut c_void, src: *const c_void, n: usize) -> Result<()> {
    let err = unsafe { hip_sys::hipMemcpy(dst, src, n, hip_sys::hipMemcpyDeviceToDevice) };
    if err != hip_sys::hipSuccess {
        return Err(CoreError::HipError {
            code: err.0,
            message: "gemma4: hipMemcpy D2D failed".to_string(),
        });
    }
    Ok(())
}
