//! Gemma 4 26B A4B (`gemma4`) architecture adapter.
//!
//! A 30-layer MoE hybrid-attention transformer executed by a pure-Rust host on
//! the shared `talus-kernels` HIP kernel surface (no bespoke kernels): 25 local
//! sliding-window layers (`window = 1024`, `head_dim = 256`, 8 KV heads with
//! separate K and V) and 5 global layers (layers 5, 11, 17, 23, 29; `head_dim =
//! 512`, 2 KV heads with *unified* Keys and Values, `attn_k_eq_v`) as declared
//! by the GGUF's `gemma4.attention.sliding_window_pattern` /
//! `head_count_kv` arrays. Global layers use Proportional RoPE: only the first
//! `rope_angles = partial_rotary_factor * dimension_count / 2 = 64` frequency
//! pairs rotate (trailing pairs carry zero frequencies and stay NoPE).
//!
//! Each block carries seven RMSNorms with the `+ 1.0` Gemma offset already
//! baked into the exported weights (Unsloth convention, verified at load time
//! against the stored means), a router-normalized top-8-of-128 routed-expert
//! MoE (`expert_feed_forward_length = 704`) summed with a dense shared-expert
//! FFN (`feed_forward_length = 2112`), and a per-layer `layer_output_scale`
//! scalar applied to the *stream* (residual included) after every block.
//! LM logits are tanh softcapped at `gemma4.final_logit_softcapping = 30.0`
//! against the tied `token_embd` table, which is scaled by `sqrt(2816)` at
//! lookup (`Gemma4TextScaledWordEmbedding`).
//!
//! Speculative decoding uses the native MTP drafter GGUF
//! (`general.architecture == "gemma4-assistant"`, `nextn.*` tensors): a
//! 4-layer 1024-hidden transformer whose block inputs are
//! `pre_projection([embed(token+1) | target_hidden])` and whose KV reads are
//! served from the target model's last sliding-window (layer 28) and last
//! global (layer 29) caches, verified exactly in one batched target pass.

pub mod engine;
pub mod mtp;
pub mod serve;
pub mod vision;
pub mod weights;

#[cfg(test)]
mod ssamp_tests;

pub use engine::{Gemma4Engine, Gemma4MemFigures, Gemma4Options};
pub use mtp::{Gemma4Mtp, MTP_DRAFT_LAYERS};
pub use serve::{serve, serve_batched, serve_main, serve_softcap};
pub use weights::{
    Gemma4Meta, Gemma4Model, ARCH_NAME, ASSISTANT_ARCH, FULL_LAYER_COUNT, GLOBAL_HEAD_DIM,
    HEAD_DIM, K_EXPERTS, K_EXPERT_USED, K_LAYERS, K_TOP_K, SWA_WINDOW, TOK_CHANNEL_CLOSE,
    TOK_CHANNEL_OPEN, TOK_THINK, TOK_THOUGHT, TOK_TURN,
};

use std::path::Path;

use talus_gguf::GgufFile;

/// Opens `path` (header only when it is a split shard without mapped data)
/// and reports whether `general.architecture == "gemma4"`.
pub fn is_gemma4_gguf(path: &Path) -> bool {
    match GgufFile::open_header(path, None) {
        Ok(f) => f.get_str("general.architecture") == Some(ARCH_NAME),
        Err(e) => {
            if std::env::var_os("TALUS_GEMMA4_DETECT_DEBUG").is_some() {
                eprintln!("gemma4: header probe of {path:?}: {e}");
            }
            false
        }
    }
}
