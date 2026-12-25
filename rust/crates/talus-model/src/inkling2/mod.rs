//! Inkling-2-Mini (`inkling2` / `inkling2_loop`) pure-Rust architecture adapter.
//!
//! Looped 26.4B MoE transformer (Thinking Machines Lab, Apache-2.0; HIP kernel designs
//! ported from Strata `engine/src/inkling2/hip/`, Copyright (c) 2026 Niko1221 and the
//! Strata contributors, MIT):
//! - 24 physical layers expanded to 48 virtual visits: prelude `[0..6)`, looped core
//!   `[6..18)` × 3 passes with rank-64 tanh gain/forget message gates, coda `[18..24)`.
//! - 20 local sliding-window (`SWA-1024`) layers (40 virtual visits) + 4 global layers
//!   (`5, 11, 17, 23` -> 8 virtual global KV layers), with NoPE + relative position bias
//!   (`d_rel = 16`, `rel_extent = 1024`), QK/Rel L2 clip, weightless V norm, log-pos tau,
//!   per-head attention sinks, gated output, and 4-tap causal ShortConv (static + global dynamic).
//! - Attention-Residual depth mixing (`block_size = 6`) across sublayers & loop passes.
//! - Top-8 of 128 routed experts (`intermediate_size = 1152`, `route_scale = 8.0`,
//!   sigmoid + bias routing, SITU activation `beta = 4.0, lb = 25.0`), 0 shared experts.
//! - Logits tanh-softcapped at `30.0`, unpadded vocab `200,058` (`eos = 200006`).
//!
//! Reuses `libtalus_kernels_common.so` (`talus-kernels-sys`) for standard GGML matvec/MMQ/RMSNorm
//! primitives and links thin `libtalus_kernels_inkling2.so` (`tki_*`) for Inkling-2-specific ops.

pub mod engine;
pub mod feag3;
pub mod ffi;
pub mod fv51;
pub mod serve;
pub mod vision;
pub mod weights;

pub use engine::{
    Inkling2Drafter, Inkling2Engine, Inkling2Options, MAX_BATCH_SLOTS, MAX_VERIFY_TOKENS,
};
pub use feag3::{is_feag3_weights, Feag3Runtime};
pub use ffi::{Tki, KERNELS_LIB_INKLING2, TKI_ABI_VERSION};
pub use fv51::is_fv51_weights;
pub use vision::{Inkling2Vision, Inkling2VisionMeta, Inkling2VisionPic};
pub use weights::{Inkling2Layer, Inkling2Meta, Inkling2Weights, ARCH_NAMES};

use std::path::Path;

/// Returns `true` if `path` is a GGUF file (or split shard) whose `general.architecture` is
/// `"inkling2_loop"` or `"inkling2"`.
pub fn is_inkling2_gguf(path: &Path) -> bool {
    match talus_gguf::GgufFile::open_header(path, None) {
        Ok(f) => f
            .get_str("general.architecture")
            .is_some_and(|a| ARCH_NAMES.contains(&a)),
        Err(_) => false,
    }
}

/// Returns `true` if `path` is an Inkling-2-Mini GGUF or a Neutrino-2 `FV51MAC1` weights file/dir.
pub fn is_inkling2_model(path: &Path) -> bool {
    is_fv51_weights(path) || is_inkling2_gguf(path)
}
