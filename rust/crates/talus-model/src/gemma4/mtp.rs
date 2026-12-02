//! Native MTP drafter (`gemma4-assistant` GGUF, `nextn.*` tensors).
//!
//! A 4-layer 1024-hidden transformer draft head whose block input is
//! `pre_projection([embed(next_token) | target_hidden])` and whose KV reads
//! are served from the target model's last sliding-window (layer 28) and last
//! global (layer 29) caches. Draft tokens are verified in one batched target
//! pass; acceptance uses the shared `talus_spec::ssamp` machinery.
//!
//! The tensor-name map is settled; the loader and the draft/verify loop
//! follow the laguna `step_n` pattern and land together with the attention
//! kernels.

/// Draft-layer count fixed by the assistant checkpoint.
pub const MTP_DRAFT_LAYERS: usize = 4;

/// Drafter catalog + draft loop (WIP: see `docs` above; construction from a
/// `gemma4-assistant` GGUF mirrors `Gemma4Model::load` with `nextn.*`
/// pre/post projections and shared-KV reads).
pub struct Gemma4Mtp;
