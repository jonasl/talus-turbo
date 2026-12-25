//! Pure-Rust SenseNova-Decision-4B engine built on Talus foundation crates.
//!
//! Architecture:
//! - Qwen3.5-4B dense backbone (24 causal Gated DeltaNet layers + 8 bidirectional full-attention layers)
//! - Native Qwen3.5 ViT vision tower (`crate::vision::NativeVisionTower`) supporting both still
//!   images and 2-frame temporal video patches
//! - Five pure-Rust F32 prediction heads (`choice`, `noul`, `score`, `bbox`, `temporal_grounding`)

pub mod engine;
pub mod heads;
pub mod meta;
pub mod prompt;
pub mod serve;
pub mod weights;

pub use engine::{DecisionOutput, DecisionQuestionInput, SenseNovaEngine, SenseNovaOptions};
pub use heads::{
    argmax_first, calibrated_softmax, choice_confidence, score_stats, BboxPrediction, ClsHead,
    DecisionHeads, ScalarHead, TemporalPrediction,
};
pub use meta::{
    is_sensenova_decision_model, DecisionVideoPolicy, SenseNovaMeta, BBOX_MARKER_IDS,
    DEFAULT_CODEBOOK, IMAGE_MAX_PIXELS, IMAGE_MAX_TOKENS, IMAGE_MIN_TOKENS, MODEL_NAME,
    TEMPORAL_MARKER_IDS, TOKEN_IMAGE_PAD, TOKEN_VIDEO_PAD, TOKEN_VISION_END, TOKEN_VISION_START,
};
pub use serve::serve_stdio;
pub use weights::SenseNovaWeights;
