//! NemoChonk weights: GGUF hyperparameter parsing, per-layer tensor table validation,
//! and one-pass pread -> device weight loading.

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;

use talus_core_api::{CoreError, Result};
use talus_gguf::{GgufModel, GgufValue, TensorEntry, TensorLocation};

use super::ffi::{
    block32_bytes, ck, ckh, hipStream_t, DevBuf, Tkn, TKN_QTYPE_Q4_0, TKN_QTYPE_Q5_0,
    TKN_QTYPE_Q6_0, TKN_QTYPE_Q8_0, TKN_QTYPE_Q8_0_PACKED,
};

/// Dynamic load-time GPU requantization policy for `Q8_0` dense trunk tensors (`--trunk-quant`).
/// Native `MXFP4` routed experts, `F32` norms/routers/HC-mix/conv1d, `token_embd.weight`,
/// `ssm_alpha`, `ssm_beta`, and `indexer.*` are NEVER requantized.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrunkQuant {
    /// Leave all `Q8_0` trunk tensors untouched (lossless reference, default).
    #[default]
    Off,
    /// Requantize only low-sensitivity MLPs (`ffn_up/down`, `shexp`, `latent_*`) to `Q4_0`.
    Ffn,
    /// Sensitivity-tiered mix: MLPs -> `Q4_0`, GDP/MQA mixers -> `Q5_0`, `output.weight` -> `Q6_0`.
    Balanced,
    /// Maximum bandwidth: MLPs & GDP/MQA mixers -> `Q4_0`, `output.weight` -> `Q6_0`.
    Fast,
}

impl TrunkQuant {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "q8" | "q8_0" => Some(Self::Off),
            "ffn" | "mlp" => Some(Self::Ffn),
            "balanced" | "bal" | "q5" | "auto" => Some(Self::Balanced),
            "fast" | "aggressive" | "q4" => Some(Self::Fast),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Ffn => "ffn",
            Self::Balanced => "balanced",
            Self::Fast => "fast",
        }
    }

    /// Returns the target `qtype` for tensor `name` given its GGUF `TensorEntry`.
    pub fn target_qtype(self, name: &str, e: &TensorEntry) -> u32 {
        let raw = e.qtype as u32;
        if self == Self::Off
            || raw != TKN_QTYPE_Q8_0
            || e.n_dims < 2
            || e.dims[0] < 32
            || (e.dims[0] % 32) != 0
            || e.dims[1] == 0
            || e.dims[2] != 1
            || e.dims[3] != 1
        {
            return raw;
        }
        // Always preserve embedding lookup & tiny sensitive control/indexer projections at Q8_0
        if name == "token_embd.weight"
            || name.contains("ssm_alpha")
            || name.contains("ssm_beta")
            || name.contains("indexer.")
        {
            return raw;
        }
        if name == "output.weight" {
            return match self {
                Self::Balanced | Self::Fast => TKN_QTYPE_Q6_0,
                Self::Off | Self::Ffn => raw,
            };
        }
        let is_mlp = name.ends_with(".ffn_up.weight")
            || name.ends_with(".ffn_down.weight")
            || name.ends_with(".ffn_up_shexp.weight")
            || name.ends_with(".ffn_down_shexp.weight")
            || name.ends_with(".ffn_latent_down.weight")
            || name.ends_with(".ffn_latent_up.weight");
        if is_mlp {
            return TKN_QTYPE_Q4_0;
        }
        let is_mixer = name.ends_with(".attn_q.weight")
            || name.ends_with(".attn_k.weight")
            || name.ends_with(".attn_v.weight")
            || name.ends_with(".attn_output.weight")
            || name.ends_with(".attn_gate.weight")
            || name.ends_with(".nextn.eh_proj.weight");
        if is_mixer {
            return match self {
                Self::Balanced => TKN_QTYPE_Q5_0,
                Self::Fast => TKN_QTYPE_Q4_0,
                Self::Off | Self::Ffn => raw,
            };
        }
        raw
    }

    /// Final GPU byte size of tensor `e` after applying `self.target_qtype(name, e)`.
    pub fn target_bytes(self, name: &str, e: &TensorEntry) -> (u32, usize) {
        let raw = e.qtype as u32;
        let qt = self.target_qtype(name, e);
        if qt == raw {
            return (raw, e.byte_size as usize);
        }
        let n_in = e.dims[0] as usize;
        let n_out = e.dims[1] as usize;
        let blk_b = block32_bytes(qt).expect("requant target block bytes");
        (qt, n_out * (n_in / 32) * blk_b)
    }
}

pub const ARCH_NAME: &str = "nemochonk";

/// GGML tensor type IDs used by NemoChonk checkpoints.
pub mod gt {
    pub const F32: u32 = 0;
    pub const F16: u32 = 1;
    pub const Q8_0: u32 = 8;
    pub const BF16: u32 = 30;
    pub const MXFP4: u32 = 39;
}

/// Layer mixer type (`M` = recurrent GDP, `*` = NoPE MQA + DSA indexer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    Gdp,
    Mqa,
}

/// Layer feed-forward type (none, dense `-`, or latent-space MoE `E`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense { n_ff: usize },
    Moe { n_ff_exp: usize },
}

#[derive(Debug, Clone)]
pub struct NemochonkHparams {
    pub n_layer_all: usize,
    pub n_layer: usize,
    pub n_layer_nextn: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub ctx_train: usize,
    // Attention (NoPE MQA + DSA)
    pub n_head: usize,
    pub head_dim: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    // Recurrent GDP
    pub ssm_conv_kernel: usize,
    pub ssm_n_group: usize,
    pub ssm_d_state: usize,
    pub ssm_d_inner: usize,
    pub ssm_dt_rank: usize,
    pub ssm_householder: usize,
    pub ssm_decay_min: f32,
    // Wide-Residual HC
    pub hc_mult: usize,
    // MoE & FFN
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub moe_latent_size: usize,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub router_bias_on_logits: bool,
    pub relu_clamp: f32,
    // Norms
    pub rms_eps: f32,
    pub norm_eps: f32,
    // Per-block layout (length = n_layer_all)
    pub mixers: Vec<MixerKind>,
    pub ffns: Vec<FfnKind>,
    // Special tokens
    pub bos: u32,
    pub eos: u32,
}

fn md_u(g: &GgufModel, k: &str) -> Result<usize> {
    g.get_metadata(k)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .ok_or_else(|| CoreError::InvalidArgument {
            reason: format!("nemochonk: missing GGUF key {k}"),
        })
}

fn md_f(g: &GgufModel, k: &str) -> Result<f32> {
    g.get_metadata(k)
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .ok_or_else(|| CoreError::InvalidArgument {
            reason: format!("nemochonk: missing GGUF key {k}"),
        })
}

fn md_arr_u(g: &GgufModel, k: &str, n: usize) -> Result<Vec<usize>> {
    match g.get_metadata(k) {
        Some(GgufValue::Array(a)) => {
            Ok(a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect())
        }
        Some(v) => Ok(vec![v.as_u64().unwrap_or(0) as usize; n]),
        None => Err(CoreError::InvalidArgument {
            reason: format!("nemochonk: missing GGUF key {k}"),
        }),
    }
}

impl NemochonkHparams {
    pub fn from_gguf(g: &GgufModel) -> Result<Self> {
        let arch = g
            .get_metadata("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if arch != ARCH_NAME {
            return Err(CoreError::InvalidArgument {
                reason: format!("expected general.architecture={ARCH_NAME:?}, got {arch:?}"),
            });
        }
        let n_layer_all = md_u(g, "nemochonk.block_count")?;
        let n_layer_nextn = g
            .get_metadata("nemochonk.nextn_predict_layers")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        if n_layer_nextn > 1 || n_layer_all <= n_layer_nextn {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "nemochonk: invalid block_count={n_layer_all}, nextn={n_layer_nextn}"
                ),
            });
        }
        let n_layer = n_layer_all - n_layer_nextn;
        let n_embd = md_u(g, "nemochonk.embedding_length")?;
        let n_vocab = g
            .get_metadata("nemochonk.vocab_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .or_else(|| {
                g.get_metadata("tokenizer.ggml.tokens")
                    .and_then(|v| match v {
                        GgufValue::Array(a) => Some(a.len()),
                        _ => None,
                    })
            })
            .ok_or_else(|| CoreError::InvalidArgument {
                reason: "nemochonk: missing vocab_size".into(),
            })?;
        let ctx_train = md_u(g, "nemochonk.context_length")?;

        let n_head = md_u(g, "nemochonk.attention.head_count")?;
        let head_dim = md_u(g, "nemochonk.attention.key_length")?;
        let v_head_dim = md_u(g, "nemochonk.attention.value_length")?;
        if head_dim != v_head_dim {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "nemochonk: key_length ({head_dim}) != value_length ({v_head_dim})"
                ),
            });
        }
        let idx_heads = md_u(g, "nemochonk.attention.indexer.head_count")?;
        let idx_dim = md_u(g, "nemochonk.attention.indexer.key_length")?;
        let idx_topk = md_u(g, "nemochonk.attention.indexer.top_k")?;

        let ssm_conv_kernel = md_u(g, "nemochonk.ssm.conv_kernel")?;
        let ssm_n_group = md_u(g, "nemochonk.ssm.group_count")?;
        let ssm_d_state = md_u(g, "nemochonk.ssm.state_size")?;
        let ssm_d_inner = md_u(g, "nemochonk.ssm.inner_size")?;
        let ssm_dt_rank = md_u(g, "nemochonk.ssm.time_step_rank")?;
        let ssm_decay_min = g
            .get_metadata("nemochonk.ssm.decay_min")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;

        let hc_mult = md_u(g, "nemochonk.hyper_connection.count")?;
        let n_expert = md_u(g, "nemochonk.expert_count")?;
        let n_expert_used = md_u(g, "nemochonk.expert_used_count")?;
        let n_expert_shared = md_u(g, "nemochonk.expert_shared_count")?;
        let moe_latent_size = md_u(g, "nemochonk.moe_latent_size")?;
        let expert_weights_scale = md_f(g, "nemochonk.expert_weights_scale")?;
        let expert_weights_norm = g
            .get_metadata("nemochonk.expert_weights_norm")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let bias_space = g
            .get_metadata("nemochonk.router_bias_space")
            .and_then(|v| v.as_str())
            .unwrap_or("score");
        if bias_space != "score" && bias_space != "logit" {
            return Err(CoreError::InvalidArgument {
                reason: format!("nemochonk: unsupported router_bias_space {bias_space:?}"),
            });
        }
        let router_bias_on_logits = bias_space == "logit";

        let rms_eps = md_f(g, "nemochonk.attention.layer_norm_rms_epsilon")?;
        let norm_eps = md_f(g, "nemochonk.attention.layer_norm_epsilon")?;

        // Validate architecture invariants matching llama.cpp nemochonk.cpp
        if ssm_d_state != 128
            || ssm_dt_rank != ssm_n_group
            || ssm_d_inner != 64 * ssm_n_group
            || ssm_conv_kernel != 4
            || hc_mult != 3
            || n_expert_shared != 1
            || idx_topk == 0
        {
            return Err(CoreError::InvalidArgument {
                reason: "nemochonk: unsupported hyperparameter combination".into(),
            });
        }

        let kv_heads = md_arr_u(g, "nemochonk.attention.head_count_kv", n_layer_all)?;
        let n_ff_arr = md_arr_u(g, "nemochonk.feed_forward_length", n_layer_all)?;
        let n_ff_exp_arr = md_arr_u(g, "nemochonk.expert_feed_forward_length", n_layer_all)?;
        if kv_heads.len() != n_layer_all
            || n_ff_arr.len() != n_layer_all
            || n_ff_exp_arr.len() != n_layer_all
        {
            return Err(CoreError::InvalidArgument {
                reason: "nemochonk: per-layer metadata array length mismatch".into(),
            });
        }

        let mut mixers = Vec::with_capacity(n_layer_all);
        let mut ffns = Vec::with_capacity(n_layer_all);
        for i in 0..n_layer_all {
            let m = if kv_heads[i] == 0 {
                MixerKind::Gdp
            } else if kv_heads[i] == 1 {
                MixerKind::Mqa
            } else {
                return Err(CoreError::InvalidArgument {
                    reason: format!(
                        "nemochonk: layer {i} has unsupported head_count_kv={}",
                        kv_heads[i]
                    ),
                });
            };
            mixers.push(m);
            let f = if n_ff_exp_arr[i] > 0 {
                FfnKind::Moe {
                    n_ff_exp: n_ff_exp_arr[i],
                }
            } else if n_ff_arr[i] > 0 {
                FfnKind::Dense { n_ff: n_ff_arr[i] }
            } else {
                FfnKind::None
            };
            ffns.push(f);
        }

        let bos = g
            .get_metadata("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as u32;
        let eos = g
            .get_metadata("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(2) as u32;

        Ok(Self {
            n_layer_all,
            n_layer,
            n_layer_nextn,
            n_embd,
            n_vocab,
            ctx_train,
            n_head,
            head_dim,
            idx_heads,
            idx_dim,
            idx_topk,
            ssm_conv_kernel,
            ssm_n_group,
            ssm_d_state,
            ssm_d_inner,
            ssm_dt_rank,
            ssm_householder: 3,
            ssm_decay_min,
            hc_mult,
            n_expert,
            n_expert_used,
            n_expert_shared,
            moe_latent_size,
            expert_weights_scale,
            expert_weights_norm,
            router_bias_on_logits,
            relu_clamp: 16.0,
            rms_eps,
            norm_eps,
            mixers,
            ffns,
            bos,
            eos,
        })
    }

    pub fn n_gdp_layers(&self) -> usize {
        self.mixers[..self.n_layer]
            .iter()
            .filter(|&&m| m == MixerKind::Gdp)
            .count()
    }

    pub fn n_mqa_layers(&self) -> usize {
        self.mixers[..self.n_layer]
            .iter()
            .filter(|&&m| m == MixerKind::Mqa)
            .count()
    }

    pub fn n_moe_layers(&self) -> usize {
        self.ffns[..self.n_layer]
            .iter()
            .filter(|f| matches!(f, FfnKind::Moe { .. }))
            .count()
    }

    pub fn n_dense_ffn_layers(&self) -> usize {
        self.ffns[..self.n_layer]
            .iter()
            .filter(|f| matches!(f, FfnKind::Dense { .. }))
            .count()
    }
}

/// Device-resident tensor handle (pointer into one of `NemochonkWeights`'s owned arenas).
#[derive(Debug, Clone, Copy)]
pub struct DevTensor {
    pub ptr: *const c_void,
    pub qtype: u32,
    pub bytes: usize,
}

unsafe impl Send for DevTensor {}
unsafe impl Sync for DevTensor {}

impl DevTensor {
    pub fn as_f32(&self) -> *const f32 {
        self.ptr as *const f32
    }
}

#[derive(Debug, Clone)]
pub enum MixerWeights {
    Gdp {
        wq: DevTensor,
        wk: DevTensor,
        wv: DevTensor,
        wo: DevTensor,
        wg: DevTensor,
        conv1d: DevTensor,
        alpha: DevTensor,
        beta: DevTensor,
        ssm_a: DevTensor,
        dt_b: DevTensor,
        ssm_norm: DevTensor,
    },
    Mqa {
        wq: DevTensor,
        wk: DevTensor,
        wv: DevTensor,
        wo: DevTensor,
        idx_q_norm: DevTensor,
        idx_q_norm_b: DevTensor,
        idx_k_norm: DevTensor,
        idx_k_norm_b: DevTensor,
        idx_q_b: DevTensor,
        idx_k: DevTensor,
        idx_proj: DevTensor,
    },
}

#[derive(Debug, Clone)]
pub struct MoeWeights {
    pub ffn_norm: DevTensor,
    pub hc_ffn_read: DevTensor,
    pub hc_ffn_write: DevTensor,
    pub hc_ffn_mix: DevTensor,
    pub hc_moe_read: DevTensor,
    pub pre_exp_norm: DevTensor,
    pub gate_inp: DevTensor,
    pub exp_probs_b: DevTensor,
    pub latent_down: DevTensor,
    pub latent_up: DevTensor,
    pub routed_norm: DevTensor,
    pub up_exps: DevTensor,
    pub down_exps: DevTensor,
    pub up_shexp: DevTensor,
    pub down_shexp: DevTensor,
}

#[derive(Debug, Clone)]
pub enum FfnWeights {
    None,
    Dense {
        ffn_norm: DevTensor,
        hc_ffn_read: DevTensor,
        hc_ffn_write: DevTensor,
        hc_ffn_mix: DevTensor,
        up: DevTensor,
        down: DevTensor,
    },
    Moe(Box<MoeWeights>),
}

#[derive(Debug, Clone)]
pub struct NemochonkLayer {
    pub attn_norm: DevTensor,
    pub hc_attn_read: DevTensor,
    pub hc_attn_write: DevTensor,
    pub hc_attn_mix: DevTensor,
    pub mixer: MixerWeights,
    pub ffn: FfnWeights,
}

/// Complete device-resident trunk weights for NemoChonk.
pub struct NemochonkWeights {
    pub hp: NemochonkHparams,
    pub tok_embd: DevTensor,
    pub output_norm: DevTensor,
    pub hc_head_read: DevTensor,
    pub output: DevTensor,
    pub layers: Vec<NemochonkLayer>,
    /// Owned GPU weight slabs (one contiguous buffer per GGUF shard or chunk).
    _arenas: Vec<DevBuf>,
    pub total_bytes: usize,
}

/// Lists every required trunk tensor name for `hp` (used for both pre-load validation and loading).
pub fn required_trunk_tensors(hp: &NemochonkHparams) -> Vec<String> {
    let mut names = vec![
        "token_embd.weight".to_string(),
        "output_norm.weight".to_string(),
        "hc_head_read.weight".to_string(),
        "output.weight".to_string(),
    ];
    for i in 0..hp.n_layer {
        names.push(format!("blk.{i}.attn_norm.weight"));
        names.push(format!("blk.{i}.hc_attn_read.weight"));
        names.push(format!("blk.{i}.hc_attn_write.weight"));
        names.push(format!("blk.{i}.hc_attn_mix.weight"));
        match hp.mixers[i] {
            MixerKind::Gdp => {
                for s in [
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "attn_gate.weight",
                    "ssm_conv1d.weight",
                    "ssm_alpha.weight",
                    "ssm_beta.weight",
                    "ssm_a.weight",
                    "ssm_dt.bias",
                    "ssm_norm.weight",
                ] {
                    names.push(format!("blk.{i}.{s}"));
                }
            }
            MixerKind::Mqa => {
                for s in [
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "indexer.q_norm.weight",
                    "indexer.q_norm.bias",
                    "indexer.k_norm.weight",
                    "indexer.k_norm.bias",
                    "indexer.attn_q_b.weight",
                    "indexer.attn_k.weight",
                    "indexer.proj.weight",
                ] {
                    names.push(format!("blk.{i}.{s}"));
                }
            }
        }
        match hp.ffns[i] {
            FfnKind::None => {}
            FfnKind::Dense { .. } => {
                for s in [
                    "ffn_norm.weight",
                    "hc_ffn_read.weight",
                    "hc_ffn_write.weight",
                    "hc_ffn_mix.weight",
                    "ffn_up.weight",
                    "ffn_down.weight",
                ] {
                    names.push(format!("blk.{i}.{s}"));
                }
            }
            FfnKind::Moe { .. } => {
                for s in [
                    "ffn_norm.weight",
                    "hc_ffn_read.weight",
                    "hc_ffn_write.weight",
                    "hc_ffn_mix.weight",
                    "hc_moe_read.weight",
                    "ffn_pre_exp_norm.weight",
                    "ffn_gate_inp.weight",
                    "exp_probs_b.bias",
                    "ffn_latent_down.weight",
                    "ffn_latent_up.weight",
                    "ffn_routed_norm.weight",
                    "ffn_up_exps.weight",
                    "ffn_down_exps.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ] {
                    names.push(format!("blk.{i}.{s}"));
                }
            }
        }
    }
    names
}

/// Validates that a GGUF file contains all required NemoChonk trunk tensors and returns
/// `(hparams, total_weight_bytes)` without allocating GPU memory.
pub fn validate_trunk_gguf(path: &Path) -> Result<(NemochonkHparams, usize)> {
    let g = GgufModel::open(path)?;
    let hp = NemochonkHparams::from_gguf(&g)?;
    let required = required_trunk_tensors(&hp);
    let mut total = 0usize;
    for name in &required {
        let (e, _loc) = g
            .find_tensor(name)
            .ok_or_else(|| CoreError::InvalidArgument {
                reason: format!("nemochonk: missing required tensor {name}"),
            })?;
        total += e.byte_size as usize;
    }
    Ok((hp, total))
}

/// Streams tensor `e` from `file` into device memory `dst`, optionally running on-the-fly GPU
/// requantization (`Q8_0 -> Q4_0 / Q5_0 / Q6_0`) when `target_qtype != e.qtype`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_tensor_maybe_requant(
    file: &File,
    start_pos: u64,
    name: &str,
    e: &TensorEntry,
    target_qtype: u32,
    dst: *mut u8,
    stage: &mut [u8],
    req_stage_d: Option<(&DevBuf, &Tkn, hipStream_t)>,
) -> Result<(u32, usize)> {
    let raw_bytes = e.byte_size as usize;
    let raw_qtype = e.qtype as u32;

    if target_qtype == TKN_QTYPE_Q8_0_PACKED && raw_qtype == TKN_QTYPE_Q8_0 {
        let (dev_stage, tkn, stream) = req_stage_d.ok_or_else(|| CoreError::InvalidArgument {
            reason: format!("nemochonk: missing GPU pack staging buffer for {name}"),
        })?;
        if raw_bytes <= stage.len().min(dev_stage.bytes()) {
            let n_in = e.dims[0] as usize;
            let n_out = e.dims[1] as usize;
            file.read_exact_at(&mut stage[..raw_bytes], start_pos)
                .map_err(|err| CoreError::InvalidArgument {
                    reason: format!("nemochonk: pread {name}: {err}"),
                })?;
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        dev_stage.as_mut_ptr(),
                        stage.as_ptr() as *const c_void,
                        raw_bytes,
                        hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                        stream,
                    )
                },
                "hipMemcpyAsync H2D pack_q8_0 stage",
            )?;
            ck(
                unsafe {
                    (tkn.requant_q8_0)(
                        dev_stage.as_ptr(),
                        dst as *mut c_void,
                        TKN_QTYPE_Q8_0_PACKED as c_int,
                        n_out as c_int,
                        n_in as c_int,
                        stream as *mut c_void,
                    )
                },
                "tkn_requant_q8_0 pack",
            )?;
            ckh(
                unsafe { hip_sys::hipStreamSynchronize(stream) },
                "hipStreamSynchronize pack_q8_0",
            )?;
            return Ok((TKN_QTYPE_Q8_0_PACKED, raw_bytes));
        }
    }

    if target_qtype != raw_qtype && raw_qtype == TKN_QTYPE_Q8_0 {
        let (dev_stage, tkn, stream) = req_stage_d.ok_or_else(|| CoreError::InvalidArgument {
            reason: format!("nemochonk: missing GPU requant staging buffer for {name}"),
        })?;
        let n_in = e.dims[0] as usize;
        let n_out = e.dims[1] as usize;
        let nb = n_in / 32;
        let src_row_bytes = nb * 34;
        let dst_blk_bytes =
            block32_bytes(target_qtype).ok_or_else(|| CoreError::InvalidArgument {
                reason: format!("nemochonk: unsupported requant target qtype {target_qtype}"),
            })?;
        let dst_row_bytes = nb * dst_blk_bytes;
        let max_rows = (stage.len().min(dev_stage.bytes()) / src_row_bytes).max(1);
        let mut r0 = 0usize;
        while r0 < n_out {
            let nr = (n_out - r0).min(max_rows);
            let chunk_bytes = nr * src_row_bytes;
            let fpos = start_pos + (r0 * src_row_bytes) as u64;
            file.read_exact_at(&mut stage[..chunk_bytes], fpos)
                .map_err(|err| CoreError::InvalidArgument {
                    reason: format!("nemochonk: pread {name}: {err}"),
                })?;
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        dev_stage.as_mut_ptr(),
                        stage.as_ptr() as *const c_void,
                        chunk_bytes,
                        hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                        stream,
                    )
                },
                "hipMemcpyAsync H2D requant stage",
            )?;
            ck(
                unsafe {
                    (tkn.requant_q8_0)(
                        dev_stage.as_ptr(),
                        dst.add(r0 * dst_row_bytes) as *mut c_void,
                        target_qtype as c_int,
                        nr as c_int,
                        n_in as c_int,
                        stream as *mut c_void,
                    )
                },
                "tkn_requant_q8_0",
            )?;
            ckh(
                unsafe { hip_sys::hipStreamSynchronize(stream) },
                "hipStreamSynchronize requant",
            )?;
            r0 += nr;
        }
        return Ok((target_qtype, n_out * dst_row_bytes));
    }

    let mut file_pos = start_pos;
    let mut copied = 0usize;
    while copied < raw_bytes {
        let n = (raw_bytes - copied).min(stage.len());
        file.read_exact_at(&mut stage[..n], file_pos)
            .map_err(|err| CoreError::InvalidArgument {
                reason: format!("nemochonk: pread {name}: {err}"),
            })?;
        ckh(
            unsafe {
                hip_sys::hipMemcpy(
                    dst.add(copied) as *mut c_void,
                    stage.as_ptr() as *const c_void,
                    n,
                    hip_sys::hipMemcpyKind::hipMemcpyHostToDevice,
                )
            },
            "hipMemcpy H2D weight",
        )?;
        file_pos += n as u64;
        copied += n;
    }
    Ok((raw_qtype, raw_bytes))
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

/// Default host OS headroom kept free when validating memory before loading weights (4 GiB).
pub const DEFAULT_MEM_RESERVE_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// Probes `/proc/meminfo` `MemAvailable` and returns an error if loading `weight_bytes` plus
/// `runtime_bytes` (KV + recurrent state + scratch + OS reserve) would exceed available memory.
/// Set `TALUS_NEMOCHONK_SKIP_MEM_CHECK=1` to bypass this guard.
pub fn check_available_memory(weight_bytes: usize, runtime_bytes: usize) -> Result<usize> {
    let raw = match std::fs::read_to_string("/proc/meminfo") {
        Ok(s) => s,
        Err(_) => return Ok(usize::MAX),
    };
    let Some(avail) = talus_mem::probe::parse_meminfo(&raw).map(|m| m.mem_available_bytes) else {
        return Ok(usize::MAX);
    };
    let needed = weight_bytes
        .saturating_add(runtime_bytes)
        .saturating_add(DEFAULT_MEM_RESERVE_BYTES);
    if std::env::var("TALUS_NEMOCHONK_SKIP_MEM_CHECK").as_deref() == Ok("1") {
        return Ok(avail);
    }
    if avail < needed {
        let gib = 1024.0 * 1024.0 * 1024.0;
        return Err(CoreError::KernelError {
            code: -12,
            message: format!(
                "nemochonk: insufficient memory: {:.2} GiB available, need ~{:.2} GiB ({:.2} GiB weights + {:.2} GiB runtime + {:.1} GiB reserve); stop or unload other running models first",
                avail as f64 / gib,
                needed as f64 / gib,
                weight_bytes as f64 / gib,
                runtime_bytes as f64 / gib,
                DEFAULT_MEM_RESERVE_BYTES as f64 / gib,
            ),
        });
    }
    Ok(avail)
}

impl NemochonkWeights {
    /// Loads all trunk tensors from `path` into GPU device memory using a single sequential pread pass.
    pub fn load(path: &Path) -> Result<Self> {
        Self::load_with_runtime_estimate(path, 512 * 1024 * 1024, TrunkQuant::Off, false, None)
    }

    /// Loads all trunk tensors after verifying `MemAvailable` can cover weights + `runtime_bytes` + reserve.
    /// When `trunk_quant != Off`, requantizes eligible `Q8_0` trunk tensors on GPU during load.
    /// When `preserve_output_q8` is true (e.g. DFlash2 active), keeps `output.weight` in `Q8_0` so
    /// DFlash2's Q2 shortlist + exact Q8_0 target rescore works seamlessly under `balanced`/`fast`.
    pub fn load_with_runtime_estimate(
        path: &Path,
        runtime_bytes: usize,
        trunk_quant: TrunkQuant,
        preserve_output_q8: bool,
        requant_ctx: Option<(&Tkn, hipStream_t)>,
    ) -> Result<Self> {
        let off = talus_mem::ExpertCacheConfig {
            mode: talus_mem::ExpertCacheMode::Off,
            ..talus_mem::ExpertCacheConfig::default()
        };
        let (w, _, _) = Self::load_with_expert_cache(
            path,
            runtime_bytes,
            trunk_quant,
            preserve_output_q8,
            requant_ctx,
            &off,
        )?;
        Ok(w)
    }

    /// Loads dense trunk weights eagerly and (when `expert_cfg.mode != Off` and HIP VMM is
    /// available) backs all MoE `ffn_up_exps.weight` / `ffn_down_exps.weight` tensors with
    /// [`talus_mem::SparseVmmExpertCache`] + [`talus_mem::ShardedExpertSource`].
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_expert_cache(
        path: &Path,
        runtime_bytes: usize,
        trunk_quant: TrunkQuant,
        preserve_output_q8: bool,
        requant_ctx: Option<(&Tkn, hipStream_t)>,
        expert_cfg: &talus_mem::ExpertCacheConfig,
    ) -> Result<(
        Self,
        Option<talus_mem::SparseVmmExpertCache>,
        Option<talus_mem::ShardedExpertSource>,
    )> {
        let g = GgufModel::open(path)?;
        let hp = NemochonkHparams::from_gguf(&g)?;
        let required = required_trunk_tensors(&hp);
        let shard_paths: Vec<std::path::PathBuf> = g
            .shards()
            .iter()
            .filter_map(|s| s.path().map(|p| p.to_path_buf()))
            .collect();
        let use_sparse = expert_cfg.mode != talus_mem::ExpertCacheMode::Off
            && talus_hip::vmm::available()
            && shard_paths.len() == g.shards().len();
        let mut sparse_specs: Vec<(usize, usize)> = Vec::new();
        let mut shard_layout: Vec<(usize, u64, usize, usize)> = Vec::new();
        let mut sparse_entries: Vec<(String, usize, u32, usize)> = Vec::new();

        let mut entries: Vec<(String, TensorEntry, TensorLocation, u32, usize)> =
            Vec::with_capacity(required.len());
        const ALIGN: usize = 4096;
        const MAX_SLAB_BYTES: usize = 2 * 1024 * 1024 * 1024; // 2 GiB slabs avoid KFD single-BO limits
        const CHUNK: usize = 64 * 1024 * 1024;
        // Keep native contiguous Q8_0 by default: k_q8_0_q8_1_matvec_t streams adjacent (d, qs)
        // in one cache line per 32 elements and measured 15-25% faster on decode/verify than split
        // (qs, dpl) Q8_0_PACKED. Opt-in via TALUS_NEMOCHONK_PACK_Q8=1 for experimental testing.
        let pack_q8 =
            requant_ctx.is_some() && std::env::var("TALUS_NEMOCHONK_PACK_Q8").as_deref() == Ok("1");
        let mut total_aligned = 0usize;
        let mut raw_total_bytes = 0usize;
        let mut n_requant = 0usize;
        let mut n_packed = 0usize;
        let mut slab_plan: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut cur_slab_size = 0usize;
        let mut cur_slab_indices: Vec<usize> = Vec::new();
        for name in required {
            let (e, loc) = g
                .find_tensor(&name)
                .ok_or_else(|| CoreError::InvalidArgument {
                    reason: format!("nemochonk: missing required tensor {name}"),
                })?;
            let (mut target_qt, mut target_bytes) = trunk_quant.target_bytes(&name, e);
            if use_sparse
                && (name.ends_with(".ffn_up_exps.weight")
                    || name.ends_with(".ffn_down_exps.weight"))
            {
                let n_exp = *e.dims.get(2).unwrap_or(&1) as usize;
                let total_b = e.byte_size as usize;
                let exp_b = total_b / n_exp.max(1);
                if n_exp > 1 && exp_b * n_exp == total_b && target_qt == e.qtype as u32 {
                    let s_idx = sparse_specs.len();
                    let abs_off = g.shards()[loc.shard_idx].data_start() + loc.offset;
                    sparse_specs.push((n_exp, exp_b));
                    shard_layout.push((loc.shard_idx, abs_off, n_exp, exp_b));
                    sparse_entries.push((name, s_idx, e.qtype as u32, total_b));
                    continue;
                }
            }
            if preserve_output_q8 && name == "output.weight" && e.qtype as u32 == TKN_QTYPE_Q8_0 {
                target_qt = TKN_QTYPE_Q8_0;
                target_bytes = e.byte_size as usize;
            }
            if target_qt != e.qtype as u32 {
                n_requant += 1;
            } else if pack_q8
                && target_qt == TKN_QTYPE_Q8_0
                && name != "token_embd.weight"
                && name != "output.weight"
                && (e.byte_size as usize) <= CHUNK
                && e.n_dims >= 2
                && e.dims[0] >= 32
                && (e.dims[0] % 32) == 0
                && e.dims[1] > 0
                && e.dims[2] == 1
                && e.dims[3] == 1
            {
                target_qt = TKN_QTYPE_Q8_0_PACKED;
                n_packed += 1;
            }
            raw_total_bytes += align_up(e.byte_size as usize, ALIGN);
            let sz = align_up(target_bytes, ALIGN);
            if !cur_slab_indices.is_empty() && cur_slab_size + sz > MAX_SLAB_BYTES {
                slab_plan.push((cur_slab_size, std::mem::take(&mut cur_slab_indices)));
                cur_slab_size = 0;
            }
            cur_slab_indices.push(entries.len());
            cur_slab_size += sz;
            total_aligned += sz;
            entries.push((name, e.clone(), loc, target_qt, target_bytes));
        }
        if !cur_slab_indices.is_empty() {
            slab_plan.push((cur_slab_size, cur_slab_indices));
        }

        let avail = check_available_memory(total_aligned, runtime_bytes)?;
        eprintln!(
            "talus-nemochonk: memory check ok ({:.2} GiB available, loading {:.2} GiB weights in {} slabs, trunk_quant={}, q8_packed={})",
            avail as f64 / (1024.0 * 1024.0 * 1024.0),
            total_aligned as f64 / (1024.0 * 1024.0 * 1024.0),
            slab_plan.len(),
            trunk_quant.as_str(),
            n_packed,
        );

        // Open shard files once and copy tensor-by-tensor through a 64 MiB host staging buffer.
        let shards = g.shards();
        let mut files: Vec<File> = Vec::with_capacity(shards.len());
        let mut data_offsets: Vec<u64> = Vec::with_capacity(shards.len());
        for shard in shards {
            let sp = shard.path().ok_or_else(|| CoreError::InvalidArgument {
                reason: "nemochonk: in-memory GGUF shard has no file path".into(),
            })?;
            files.push(File::open(sp).map_err(|e| CoreError::InvalidArgument {
                reason: format!("nemochonk: open {}: {e}", sp.display()),
            })?);
            data_offsets.push(shard.data_start());
        }

        let mut stage = vec![0u8; CHUNK];
        let req_stage_d = if n_requant > 0 || n_packed > 0 {
            Some(DevBuf::alloc(CHUNK)?)
        } else {
            None
        };
        let mut map: HashMap<String, DevTensor> = HashMap::with_capacity(entries.len());
        let mut arenas: Vec<DevBuf> = Vec::with_capacity(slab_plan.len());

        for (slab_bytes, idxs) in slab_plan {
            let arena = DevBuf::alloc(slab_bytes)?;
            let base_ptr = arena.as_mut_ptr() as *mut u8;
            let mut cur_off = 0usize;
            for idx in idxs {
                let (name, e, loc, target_qt, _target_bytes) = &entries[idx];
                cur_off = align_up(cur_off, ALIGN);
                let raw_bytes = e.byte_size as usize;
                let dst = unsafe { base_ptr.add(cur_off) };
                let file = &files[loc.shard_idx];
                let start_pos = data_offsets[loc.shard_idx] + loc.offset;
                let req_arg = req_stage_d
                    .as_ref()
                    .zip(requant_ctx)
                    .map(|(buf, (tkn, s))| (buf, tkn, s));
                let (qtype, final_bytes) = upload_tensor_maybe_requant(
                    file, start_pos, name, e, *target_qt, dst, &mut stage, req_arg,
                )?;
                // Drop page cache behind tensor reads so host RAM doesn't double-count the 50 GiB file.
                #[cfg(target_os = "linux")]
                unsafe {
                    unsafe extern "C" {
                        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
                    }
                    const POSIX_FADV_DONTNEED: i32 = 4;
                    let _ = posix_fadvise(
                        file.as_raw_fd(),
                        start_pos as i64,
                        raw_bytes as i64,
                        POSIX_FADV_DONTNEED,
                    );
                }
                map.insert(
                    name.clone(),
                    DevTensor {
                        ptr: dst as *const c_void,
                        qtype,
                        bytes: final_bytes,
                    },
                );
                cur_off += final_bytes;
            }
            arenas.push(arena);
        }
        if n_requant > 0 {
            let saved_gib =
                raw_total_bytes.saturating_sub(total_aligned) as f64 / (1024.0 * 1024.0 * 1024.0);
            eprintln!(
                "talus-nemochonk: dynamic trunk-quant={} requantized {n_requant} Q8_0 tensors ({:.2} -> {:.2} GiB, -{:.2} GiB VRAM)",
                trunk_quant.as_str(),
                raw_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                total_aligned as f64 / (1024.0 * 1024.0 * 1024.0),
                saved_gib,
            );
        }

        let (expert_cache, expert_source) = if use_sparse && !sparse_specs.is_empty() {
            let sc = talus_mem::SparseVmmExpertCache::open(expert_cfg.clone(), &sparse_specs)
                .map_err(|reason| CoreError::InvalidArgument { reason })?;
            let es =
                talus_mem::ShardedExpertSource::open(&shard_paths, shard_layout, expert_cfg.io)
                    .map_err(|reason| CoreError::InvalidArgument { reason })?;
            for (name, s_idx, qtype, bytes) in sparse_entries {
                map.insert(
                    name,
                    DevTensor {
                        ptr: sc.layer_base(s_idx) as *const c_void,
                        qtype,
                        bytes,
                    },
                );
            }
            eprintln!(
                "talus-nemochonk: sparse VMM expert cache active (dense={:.2} GiB, {} expert tensors, io={})",
                total_aligned as f64 / (1024.0 * 1024.0 * 1024.0),
                sparse_specs.len(),
                expert_cfg.io.as_str()
            );
            (Some(sc), Some(es))
        } else {
            (None, None)
        };

        let get = |k: &str| -> DevTensor { *map.get(k).expect("validated tensor") };
        let bget = |i: usize, s: &str| -> DevTensor { get(&format!("blk.{i}.{s}")) };

        let mut layers = Vec::with_capacity(hp.n_layer);
        for i in 0..hp.n_layer {
            let mixer = match hp.mixers[i] {
                MixerKind::Gdp => MixerWeights::Gdp {
                    wq: bget(i, "attn_q.weight"),
                    wk: bget(i, "attn_k.weight"),
                    wv: bget(i, "attn_v.weight"),
                    wo: bget(i, "attn_output.weight"),
                    wg: bget(i, "attn_gate.weight"),
                    conv1d: bget(i, "ssm_conv1d.weight"),
                    alpha: bget(i, "ssm_alpha.weight"),
                    beta: bget(i, "ssm_beta.weight"),
                    ssm_a: bget(i, "ssm_a.weight"),
                    dt_b: bget(i, "ssm_dt.bias"),
                    ssm_norm: bget(i, "ssm_norm.weight"),
                },
                MixerKind::Mqa => MixerWeights::Mqa {
                    wq: bget(i, "attn_q.weight"),
                    wk: bget(i, "attn_k.weight"),
                    wv: bget(i, "attn_v.weight"),
                    wo: bget(i, "attn_output.weight"),
                    idx_q_norm: bget(i, "indexer.q_norm.weight"),
                    idx_q_norm_b: bget(i, "indexer.q_norm.bias"),
                    idx_k_norm: bget(i, "indexer.k_norm.weight"),
                    idx_k_norm_b: bget(i, "indexer.k_norm.bias"),
                    idx_q_b: bget(i, "indexer.attn_q_b.weight"),
                    idx_k: bget(i, "indexer.attn_k.weight"),
                    idx_proj: bget(i, "indexer.proj.weight"),
                },
            };
            let ffn = match hp.ffns[i] {
                FfnKind::None => FfnWeights::None,
                FfnKind::Dense { .. } => FfnWeights::Dense {
                    ffn_norm: bget(i, "ffn_norm.weight"),
                    hc_ffn_read: bget(i, "hc_ffn_read.weight"),
                    hc_ffn_write: bget(i, "hc_ffn_write.weight"),
                    hc_ffn_mix: bget(i, "hc_ffn_mix.weight"),
                    up: bget(i, "ffn_up.weight"),
                    down: bget(i, "ffn_down.weight"),
                },
                FfnKind::Moe { .. } => FfnWeights::Moe(Box::new(MoeWeights {
                    ffn_norm: bget(i, "ffn_norm.weight"),
                    hc_ffn_read: bget(i, "hc_ffn_read.weight"),
                    hc_ffn_write: bget(i, "hc_ffn_write.weight"),
                    hc_ffn_mix: bget(i, "hc_ffn_mix.weight"),
                    hc_moe_read: bget(i, "hc_moe_read.weight"),
                    pre_exp_norm: bget(i, "ffn_pre_exp_norm.weight"),
                    gate_inp: bget(i, "ffn_gate_inp.weight"),
                    exp_probs_b: bget(i, "exp_probs_b.bias"),
                    latent_down: bget(i, "ffn_latent_down.weight"),
                    latent_up: bget(i, "ffn_latent_up.weight"),
                    routed_norm: bget(i, "ffn_routed_norm.weight"),
                    up_exps: bget(i, "ffn_up_exps.weight"),
                    down_exps: bget(i, "ffn_down_exps.weight"),
                    up_shexp: bget(i, "ffn_up_shexp.weight"),
                    down_shexp: bget(i, "ffn_down_shexp.weight"),
                })),
            };
            layers.push(NemochonkLayer {
                attn_norm: bget(i, "attn_norm.weight"),
                hc_attn_read: bget(i, "hc_attn_read.weight"),
                hc_attn_write: bget(i, "hc_attn_write.weight"),
                hc_attn_mix: bget(i, "hc_attn_mix.weight"),
                mixer,
                ffn,
            });
        }

        Ok((
            Self {
                hp,
                tok_embd: get("token_embd.weight"),
                output_norm: get("output_norm.weight"),
                hc_head_read: get("hc_head_read.weight"),
                output: get("output.weight"),
                layers,
                _arenas: arenas,
                total_bytes: total_aligned,
            },
            expert_cache,
            expert_source,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_nemochonk_gguf_header_validates_when_present() {
        let p = Path::new("/home/jlo/hf/loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf");
        if !p.exists() {
            return;
        }
        let (hp, total_bytes) = validate_trunk_gguf(p).expect("validate real NemoChonk GGUF");
        assert_eq!(hp.n_layer, 40);
        assert_eq!(hp.n_layer_nextn, 0);
        assert_eq!(hp.n_embd, 3072);
        assert_eq!(hp.n_vocab, 262144);
        assert_eq!(hp.n_gdp_layers(), 32);
        assert_eq!(hp.n_mqa_layers(), 8);
        assert_eq!(hp.n_moe_layers(), 28);
        assert_eq!(hp.n_dense_ffn_layers(), 4);
        assert_eq!(hp.n_expert, 512);
        assert_eq!(hp.n_expert_used, 10);
        assert_eq!(hp.moe_latent_size, 768);
        assert_eq!(hp.idx_heads, 4);
        assert_eq!(hp.idx_dim, 128);
        assert_eq!(hp.idx_topk, 2048);
        assert!(!hp.router_bias_on_logits);
        assert_eq!(required_trunk_tensors(&hp).len(), 1048);
        assert!(total_bytes > 50_000_000_000);

        // Verify TrunkQuant::Balanced actually selects 300+ Q8_0 trunk tensors and saves > 1.5 GiB!
        let g = GgufModel::open(p).unwrap();
        let mut n_req = 0usize;
        let mut saved = 0usize;
        for name in required_trunk_tensors(&hp) {
            let (e, _) = g.find_tensor(&name).unwrap();
            let (qt, tb) = TrunkQuant::Balanced.target_bytes(&name, e);
            if qt != e.qtype as u32 {
                n_req += 1;
                saved += (e.byte_size as usize) - tb;
            }
        }
        assert!(
            n_req > 300,
            "expected >300 requantized tensors, got {n_req}"
        );
        assert!(saved > 1_500_000_000, "expected >1.5 GB saved, got {saved}");
    }
}
