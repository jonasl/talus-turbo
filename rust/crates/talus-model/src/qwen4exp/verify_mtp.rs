//! Speculative verifier & MTP POD types, constants, and Rust-owned arenas (`verify_mtp/owned.rs`).

pub mod owned;

use std::ffi::c_void;

/// `strata::kernels::kVerifyMaxT`: widest speculative verify window (32, copy windows).
pub const K_VERIFY_MAX_T: usize = 32;
/// Default copy verify window width (`TALUS_COPY_VERIFY=16` restores 16).
pub const K_COPY_VERIFY_DEFAULT: usize = 32;
/// Widest copy window needing no whole wide window before it.
pub const K_COPY_MID_ROWS: usize = 16;
/// `strata::core::kSpecQStride`: one q row = 64 ids then 64 probability float bits.
pub const K_SPEC_Q_STRIDE: usize = 128;
/// `strata::core::kCoupledHistCap`: coupled drafter penalty window cap.
pub const K_COUPLED_HIST_CAP: i32 = 4096;
/// `strata::kernels::PLE_N_HEADS`: n-gram rows per token.
pub const PLE_N_HEADS: usize = 16;
/// `strata::kernels::kStepCount`.
pub const K_STEP_COUNT: usize = 4;

/// `strata::kernels::SamplerParams` (`sampler.hpp`), field-for-field ABI mirror.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerParams {
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub temperature: f32,
    pub min_keep: i32,
    pub penalty_last_n: i32,
    pub penalty_repeat: f32,
    pub penalty_freq: f32,
    pub penalty_present: f32,
    pub seed: u64,
    pub counter: u64,
    pub greedy: bool,
    pub logit_bias: *const f32,
    pub gumbel: bool,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            temperature: 1.0,
            min_keep: 1,
            penalty_last_n: 0,
            penalty_repeat: 1.0,
            penalty_freq: 0.0,
            penalty_present: 0.0,
            seed: 0,
            counter: 0,
            greedy: false,
            logit_bias: std::ptr::null(),
            gumbel: false,
        }
    }
}

/// Per-slot batch draft request passed to MTP / DFlash2 batch drafters.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TkP4SlotDraftReq {
    pub slot: i32,
    pub slot_mtp: *mut c_void,
    pub r_rows: *const f32,
    pub tokens: *const i32,
    pub p: i64,
    pub keep: i32,
    pub max_drafts: i32,
    pub min_p: f32,
    pub drafts: *mut i32,
    pub n_drafts: *mut i32,
}

/// Legacy hook retained as 0 for standalone cache-plan sizing (standalone runtime measures
/// `objects.mtp_arena` directly).
pub fn mtp_footprint_bytes() -> u64 {
    0
}
