//! Batch configuration shared by `qwen4exp`'s pure-Rust standalone runtime (`runtime.rs`, `builder.rs`).

/// Multi-slot batch and speculative decode configuration (`sizeof == 88`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchConfig {
    pub max_context: i64,
    pub eos_ptr: *const i64,
    pub eos_n: i64,
    pub spec_min_p: f64,
    pub mtp_max_t: i64,
    pub spec: i32,
    pub prompt_cache: i64,
    pub adapt_every: i64,
    pub batch_mtp: i32,
    pub dflash_batch_max_c: i32,
    pub k_verify_max_t_base: i32,
    pub k_penalty_window_cap: i32,
    pub n_layers: i32,
    pub k_verify_max_t: i32,
}

const _: () = {
    assert!(std::mem::size_of::<BatchConfig>() == 88);
};
