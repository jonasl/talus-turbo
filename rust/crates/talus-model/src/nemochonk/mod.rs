//! Mistral 5 Nano / Flash (`nemochonk`) model adapter.
//!
//! Hybrid 40-block architecture (Mistral 5 Nano 95B-A7B):
//! - 3-stream static wide-residual hyper-connections (`hc_{attn,ffn}_{read,write,mix}`, `hc_moe_read`, `hc_head_read`)
//! - 32 recurrent GDP (Gated Delta Product, `r = 3` Householder updates, `H = 24`, `d_k = 128`, `d_v = 64`) layers
//! - 8 NoPE MQA (`16Q : 1KV`, `head_dim = 256`) + DSA Lightning Indexer (`4H x 128`, `top_k = 2048`) attention layers
//! - 4 dense FFNs (`n_ff = 12288`) + 28 latent-space MoE layers (`512` native MXFP4 experts, top-10, `latent = 768`,
//!   `expert_ff = 4096`, shortcut input from pre-attention stream, tanh-clamped squared-ReLU with limit `16.0`,
//!   1 dense shared expert)
//! - Separate HIP kernel library: `build-nemochonk/libtalus_kernels_nemochonk.so` (`include/talus_nemochonk_kernels.h`).

pub mod engine;
pub mod ffi;
pub mod mtp;
pub mod serve;
pub mod vision;
pub mod weights;

pub use engine::{
    estimate_runtime_bytes, kv_format_name, per_session_kv_cap, NemochonkEngine, NemochonkOptions,
    PrefillI4Scope, INITIAL_KV_ROWS, MAX_BATCH_SLOTS, MAX_VERIFY_ROWS,
};
pub use ffi::{DevBuf, Tkn, KERNELS_LIB_NEMOCHONK, TKN_ABI_VERSION};
pub use mtp::{validate_mtp_gguf, NemochonkMtpWeights};
pub use vision::{NemochonkVision, IMG_END_TOK, IMG_TOK};
pub use weights::{
    FfnKind, MixerKind, NemochonkHparams, NemochonkLayer, NemochonkWeights, TrunkQuant, ARCH_NAME,
};

/// Returns `true` if `path` is a GGUF file (or split shard) with `general.architecture == "nemochonk"`.
pub fn is_nemochonk_gguf(path: &std::path::Path) -> bool {
    match talus_gguf::GgufModel::open(path) {
        Ok(m) => m.meta_shard().get_str("general.architecture") == Some(ARCH_NAME),
        Err(_) => false,
    }
}
