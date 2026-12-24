//! Generic, engine-agnostic DSpark Block-8 Recurrent Markov speculative drafter loader & runtime.
//!
//! Designed to be shared across all Talus engines (`inkling2`, and any future model carrying a
//! mainline llama.cpp `#32218` `general.architecture = "dflash"` drafter with
//! `dflash.has_markov_context = true`), reusing `talus-gguf` and `talus-hip::DevBuf` with zero
//! engine-specific `.so` coupling.
//!
//! Architecture (e.g. `dspark-Inkling-2-Mini-Q8_0.gguf`, 58 tensors):
//! - 3 transformer layers with dual context K/V (`attn_k_ctx`, `attn_v_ctx`, `ctx_mix`, `ctx_norm`),
//!   RoPE (`rope_theta = 1e6`), sliding window pattern (`[true, false, true]`, window `1025`).
//! - Target hidden-state taps at `dflash.target_layers` (e.g. `[5, 23, 41, 48]`).
//! - Block-8 Recurrent Markov head (`markov_ctx_mix`, `markov_ctx_norm`, `markov_w1`, `markov_w2`,
//!   `joint_proj`, `mask_embd`, `output_norm`, `token_embd_norm`) predicting up to `block_size - 1`
//!   chained draft tokens per round.

use std::path::Path;

use talus_core_api::{CoreError, Result};
use talus_gguf::{GgufFile, GgufModel, GgufValue};

fn invalid(reason: impl Into<String>) -> CoreError {
    CoreError::InvalidArgument {
        reason: reason.into(),
    }
}

/// Parsed metadata for a generic DSpark (`dflash` + `has_markov_context = true`) drafter GGUF.
#[derive(Debug, Clone)]
pub struct DSparkMeta {
    pub n_layers: usize,
    pub hidden: usize,
    pub inter: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub logit_softcap: f32,
    pub swa_window: usize,
    pub swa_pattern: Vec<bool>,
    pub target_layers: Vec<usize>,
    pub has_markov_context: bool,
    pub has_confidence_head: bool,
    pub sample_from_anchor: bool,
    pub vocab_size: usize,
    pub markov_rank: usize,
}

impl DSparkMeta {
    pub fn from_gguf(f: &GgufFile) -> Result<Self> {
        let arch = f
            .get_str("general.architecture")
            .ok_or_else(|| invalid("dspark GGUF missing general.architecture"))?;
        if arch != "dflash" {
            return Err(invalid(format!(
                "dspark GGUF expected general.architecture == \"dflash\", got {arch:?}"
            )));
        }
        let has_markov_context = f
            .get_metadata("dflash.has_markov_context")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);
        if !has_markov_context {
            return Err(invalid(
                "GGUF is a standard DFlash2 drafter (dflash.has_markov_context != true); use DFlashEngine",
            ));
        }

        let u = |k: &str, def: usize| f.get_u64(k).map(|v| v as usize).unwrap_or(def);
        let fl = |k: &str, def: f32| f.get_f64(k).map(|v| v as f32).unwrap_or(def);

        let n_layers = u("dflash.block_count", 3);
        let hidden = u("dflash.embedding_length", 2304);
        let inter = u("dflash.feed_forward_length", 9216);
        let n_head = u("dflash.attention.head_count", 24);
        let n_kv = u("dflash.attention.head_count_kv", 8);
        let head_dim = u("dflash.attention.key_length", 128);
        let block_size = u("dflash.block_size", 8);
        let rope_theta = fl("dflash.rope.freq_base", 1_000_000.0);
        let rms_eps = fl("dflash.attention.layer_norm_rms_epsilon", 1e-6);
        let logit_softcap = fl("dflash.final_logit_softcapping", 30.0);
        let swa_window = u("dflash.attention.sliding_window", 1025);
        let has_confidence_head = f
            .get_metadata("dflash.has_confidence_head")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);
        let sample_from_anchor = f
            .get_metadata("dflash.sample_from_anchor")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);

        let swa_pattern: Vec<bool> = f
            .get_metadata("dflash.attention.sliding_window_pattern")
            .and_then(GgufValue::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_bool().unwrap_or(v.as_i64().unwrap_or(0) != 0))
                    .collect()
            })
            .unwrap_or_else(|| vec![true, false, true]);

        let target_layers: Vec<usize> = f
            .get_metadata("dflash.target_layers")
            .and_then(GgufValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().or_else(|| v.as_i64().map(|x| x as u64)))
                    .map(|x| x as usize)
                    .collect()
            })
            .unwrap_or_else(|| vec![5, 23, 41, 48]);

        let (markov_rank, vocab_size) = f
            .find_tensor("markov_w1.weight")
            .map(|t| (t.dims[0] as usize, t.dims[1] as usize))
            .unwrap_or((256, 200_058));

        Ok(Self {
            n_layers,
            hidden,
            inter,
            n_head,
            n_kv,
            head_dim,
            block_size,
            rope_theta,
            rms_eps,
            logit_softcap,
            swa_window,
            swa_pattern,
            target_layers,
            has_markov_context,
            has_confidence_head,
            sample_from_anchor,
            vocab_size,
            markov_rank,
        })
    }
}

/// Returns `true` if `path` is a mainline DSpark drafter GGUF
/// (`general.architecture == "dflash"` and `dflash.has_markov_context == true`).
pub fn is_dspark_gguf(path: &Path) -> bool {
    match GgufFile::open_header(path, None) {
        Ok(f) => DSparkMeta::from_gguf(&f).is_ok(),
        Err(_) => false,
    }
}

/// Validates and opens a DSpark GGUF model, returning its parsed [`DSparkMeta`] and tensor count.
pub fn open_dspark_meta(path: &Path) -> Result<(DSparkMeta, usize)> {
    let gm = GgufModel::open(path)?;
    let meta = DSparkMeta::from_gguf(gm.meta_shard())?;
    Ok((meta, gm.tensor_count()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_inkling2_dspark_gguf_metadata_parses_when_present() {
        let p =
            Path::new("/home/jlo/hf/unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf");
        if !p.exists() {
            return;
        }
        assert!(is_dspark_gguf(p));
        let (meta, n_tensors) = open_dspark_meta(p).expect("open dspark meta");
        assert_eq!(meta.n_layers, 3);
        assert_eq!(meta.hidden, 2304);
        assert_eq!(meta.block_size, 8);
        assert_eq!(meta.markov_rank, 256);
        assert_eq!(meta.vocab_size, 200_058);
        assert_eq!(meta.target_layers, vec![5, 23, 41, 48]);
        assert_eq!(n_tensors, 58);
    }
}
