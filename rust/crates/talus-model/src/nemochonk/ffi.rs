//! NemoChonk FFI: `dlopen`/`dlsym` loader for `libtalus_kernels_nemochonk.so` (`include/talus_nemochonk_kernels.h`)
//! and safe HIP device buffer helpers via `hip-sys`.

#![allow(non_snake_case, clippy::too_many_arguments, clippy::missing_safety_doc)]

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;

pub use hip_sys::{hipError_t, hipStream_t, hipSuccess};
use talus_core_api::{CoreError, Result};

pub const TKN_ABI_VERSION: c_int = 20;
pub const TKN_MAX_GDP_LAYERS: usize = 64;
pub const TKN_MAX_MQA_LAYERS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TknSlotView {
    pub gdp_conv: [*mut f32; TKN_MAX_GDP_LAYERS],
    pub gdp_ssm: [*mut f32; TKN_MAX_GDP_LAYERS],
    pub mqa_k: [*mut c_void; TKN_MAX_MQA_LAYERS],
    pub mqa_v: [*mut c_void; TKN_MAX_MQA_LAYERS],
    pub mqa_k_idx: [*mut c_void; TKN_MAX_MQA_LAYERS],
    pub pos: i32,
    pub ld_scores: i32,
}

impl Default for TknSlotView {
    fn default() -> Self {
        Self {
            gdp_conv: [ptr::null_mut(); TKN_MAX_GDP_LAYERS],
            gdp_ssm: [ptr::null_mut(); TKN_MAX_GDP_LAYERS],
            mqa_k: [ptr::null_mut(); TKN_MAX_MQA_LAYERS],
            mqa_v: [ptr::null_mut(); TKN_MAX_MQA_LAYERS],
            mqa_k_idx: [ptr::null_mut(); TKN_MAX_MQA_LAYERS],
            pos: 0,
            ld_scores: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TknNpuStats {
    pub submits: u64,
    pub waits: u64,
    pub slices_run: u64,
    pub encode_us_total: f64,
    pub npu_wait_us_total: f64,
    pub host_wait_us_total: f64,
}
pub const TKN_QTYPE_Q4_0: u32 = 2;
pub const TKN_QTYPE_Q5_0: u32 = 6;
pub const TKN_QTYPE_Q8_0: u32 = 8;
pub const TKN_QTYPE_Q6_0: u32 = 106;
pub const TKN_QTYPE_Q8_0_PACKED: u32 = 108;
pub const KERNELS_LIB_NEMOCHONK: &str = "libtalus_kernels_nemochonk.so";

/// Function pointer type for `tkn_expert_residency_guard`.
pub type TknExpertResidencyGuardFn = unsafe extern "C" fn(
    *mut i32,
    c_int,
    *const u8,
    *const u8,
    c_int,
    *const i32,
    c_int,
    *mut u32,
    *mut i32,
    c_int,
    S,
) -> c_int;

/// Returns true for quantized weight formats supported directly by `tkn_linear_q8`.
#[inline]
pub fn is_q8_1_weight_qtype(qtype: u32) -> bool {
    matches!(
        qtype,
        TKN_QTYPE_Q8_0 | TKN_QTYPE_Q8_0_PACKED | TKN_QTYPE_Q4_0 | TKN_QTYPE_Q5_0 | TKN_QTYPE_Q6_0
    )
}

/// Byte size of one 32-element quantized block for `Q8_0`/`Q4_0`/`Q5_0`/`Q6_0`.
#[inline]
pub fn block32_bytes(qtype: u32) -> Option<usize> {
    match qtype {
        TKN_QTYPE_Q8_0 | TKN_QTYPE_Q8_0_PACKED => Some(34),
        TKN_QTYPE_Q4_0 => Some(18),
        TKN_QTYPE_Q5_0 => Some(22),
        TKN_QTYPE_Q6_0 => Some(26),
        _ => None,
    }
}

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;

fn dl_err() -> String {
    // SAFETY: dlerror returns a thread-local static string or NULL.
    unsafe {
        let p = dlerror();
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

pub fn kerr(msg: impl Into<String>) -> CoreError {
    CoreError::KernelError {
        code: -1,
        message: msg.into(),
    }
}

pub fn hip_err_str(rc: c_int) -> String {
    // SAFETY: hipGetErrorString returns a static string.
    unsafe {
        let p = hip_sys::hipGetErrorString(hipError_t(rc));
        if p.is_null() {
            format!("hip error {rc}")
        } else {
            format!("{} ({rc})", CStr::from_ptr(p).to_string_lossy())
        }
    }
}

#[inline]
pub fn ck(rc: c_int, what: &str) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(CoreError::KernelError {
            code: rc,
            message: format!("{what}: {}", hip_err_str(rc)),
        })
    }
}

#[inline]
pub fn ckh(e: hipError_t, what: &str) -> Result<()> {
    ck(e.0, what)
}

type S = *mut c_void;

/// NemoChonk kernel entry points (`include/talus_nemochonk_kernels.h`).
#[derive(Clone, Copy)]
pub struct Tkn {
    pub abi_version: unsafe extern "C" fn() -> c_int,
    pub blas_create: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    pub blas_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub hc_repeat: unsafe extern "C" fn(*const f32, *mut f32, c_int, c_int, c_int, S) -> c_int,
    pub hc_read_norm: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub hc_write: unsafe extern "C" fn(
        *mut f32,
        *const f32,
        *const f32,
        *const f32,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub rms_norm:
        unsafe extern "C" fn(*const f32, *const f32, *mut f32, c_int, c_int, f32, S) -> c_int,
    pub layer_norm: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub relu_clamp_sqr: unsafe extern "C" fn(*const f32, *mut f32, c_int, f32, S) -> c_int,
    pub add: unsafe extern "C" fn(*mut f32, *const f32, c_int, S) -> c_int,
    pub concat_norm2: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub embed:
        unsafe extern "C" fn(c_int, *const c_void, *const i32, *mut f32, c_int, c_int, S) -> c_int,
    pub argmax_rows: unsafe extern "C" fn(*const f32, c_int, c_int, c_int, *mut i32, S) -> c_int,
    pub argmax_prob_rows:
        unsafe extern "C" fn(*const f32, c_int, c_int, c_int, *mut i32, *mut f32, S) -> c_int,
    pub topk_logits_rows: unsafe extern "C" fn(
        *const f32,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        *mut i32,
        *mut f32,
        *mut f32,
        *mut f32,
        S,
    ) -> c_int,
    pub check_finite_f32: unsafe extern "C" fn(*const f32, c_int, *mut i32, c_int, S) -> c_int,
    pub expert_residency_guard: Option<TknExpertResidencyGuardFn>,
    pub quantize_q8_1: unsafe extern "C" fn(*const f32, *mut c_void, c_int, c_int, S) -> c_int,
    pub hc_read:
        unsafe extern "C" fn(*const f32, *const f32, *mut f32, c_int, c_int, c_int, S) -> c_int,
    pub hc_read_norm_q8: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub hc_write_read_norm_q8: unsafe extern "C" fn(
        *mut f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub hc_write_read2_norm_q8: unsafe extern "C" fn(
        *mut f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut c_void,
        *const f32,
        *const f32,
        *mut f32,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub rms_norm_q8: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        *mut c_void,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub relu_clamp_sqr_q8:
        unsafe extern "C" fn(*const f32, *mut c_void, c_int, c_int, f32, S) -> c_int,
    pub concat_norm2_q8: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut c_void,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub f32_matvec:
        unsafe extern "C" fn(*const f32, *const f32, *mut f32, c_int, c_int, c_int, S) -> c_int,
    pub linear: unsafe extern "C" fn(
        *mut c_void,
        c_int,
        *const c_void,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
        S,
    ) -> c_int,
    pub linear_q8: unsafe extern "C" fn(
        c_int,
        *const c_void,
        c_int,
        *const c_void,
        *mut f32,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub dequant_q8_1_to_bf16:
        unsafe extern "C" fn(*const c_void, *mut c_void, c_int, c_int, S) -> c_int,
    pub linear_bf16_x: unsafe extern "C" fn(
        c_int,
        *const c_void,
        c_int,
        *const c_void,
        *mut f32,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub gather_rows:
        unsafe extern "C" fn(*const c_void, *const i32, *mut c_void, c_int, usize, S) -> c_int,
    pub requant_q8_0:
        unsafe extern "C" fn(*const c_void, *mut c_void, c_int, c_int, c_int, S) -> c_int,
    pub set_prefill_i8: unsafe extern "C" fn(c_int),
    pub get_prefill_i8: unsafe extern "C" fn() -> c_int,
    pub set_prefill_i4: unsafe extern "C" fn(c_int),
    pub get_prefill_i4: unsafe extern "C" fn() -> c_int,
    pub linear_q8_i4: unsafe extern "C" fn(
        c_int,
        *const c_void,
        c_int,
        *const c_void,
        *mut f32,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub set_mxfp4_i8: unsafe extern "C" fn(c_int),
    pub get_mxfp4_i8: unsafe extern "C" fn() -> c_int,
    pub dequant_mxfp4_f32: unsafe extern "C" fn(*const c_void, *mut f32, c_int, c_int, S) -> c_int,
    pub dequant_mxfp4_f16:
        unsafe extern "C" fn(*const c_void, *mut c_void, c_int, c_int, S) -> c_int,
    pub mxfp4_ids_matvec: unsafe extern "C" fn(
        *const c_void,
        usize,
        *const i32,
        c_int,
        c_int,
        *const f32,
        c_int,
        *mut f32,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub mxfp4_up_relu2_q8: unsafe extern "C" fn(
        *const c_void,
        usize,
        *const i32,
        c_int,
        c_int,
        *const c_void,
        c_int,
        *mut c_void,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub mxfp4_ids_matvec_q8: unsafe extern "C" fn(
        *const c_void,
        usize,
        *const i32,
        c_int,
        c_int,
        *const c_void,
        c_int,
        *mut f32,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub router: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut i32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        f32,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub moe_combine:
        unsafe extern "C" fn(*const f32, *const f32, *mut f32, c_int, c_int, c_int, S) -> c_int,
    pub moe_combine_norm_q8: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub gdp_conv_silu: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *const f32,
        *mut f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub gdp_step: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        S,
    ) -> c_int,
    pub gdp_gate_norm: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub gdp_gate_norm_q8: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub gdp_conv_silu_batch: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const *mut f32,
        *const f32,
        *mut f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub gdp_step_batch: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        S,
    ) -> c_int,
    pub gdp_conv_silu_snaps: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        *const f32,
        *mut f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub gdp_step_snaps: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        S,
    ) -> c_int,
    pub kv_store_f16: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub idx_store_f16: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        f32,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub idx_scores: unsafe extern "C" fn(
        *const f32,
        *const c_void,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub idx_topk:
        unsafe extern "C" fn(*const f32, *mut i32, c_int, c_int, c_int, c_int, S) -> c_int,
    pub mqa_attn: unsafe extern "C" fn(
        *const f32,
        *const c_void,
        *const c_void,
        *const i32,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub graph_prepare: unsafe extern "C" fn(c_int, c_int) -> c_int,
    pub kv_store_f16_posd: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut c_void,
        *mut c_void,
        *const i32,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub idx_store_f16_posd: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        f32,
        *mut c_void,
        *const i32,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub mqa_attn_posd: unsafe extern "C" fn(
        *const f32,
        *const c_void,
        *const c_void,
        *mut f32,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub idx_scores_posd: unsafe extern "C" fn(
        *const f32,
        *const c_void,
        *const f32,
        *mut f32,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub idx_topk_posd:
        unsafe extern "C" fn(*const f32, *mut i32, *const i32, c_int, c_int, c_int, S) -> c_int,
    pub mqa_attn_sparse_posd: unsafe extern "C" fn(
        *const f32,
        *const c_void,
        *const c_void,
        *const i32,
        c_int,
        *mut f32,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub gdp_conv_silu_snaps_view: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const TknSlotView,
        c_int,
        *mut f32,
        *const f32,
        *mut f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub gdp_step_snaps_view: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const TknSlotView,
        c_int,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        S,
    ) -> c_int,
    pub kv_store_f16_view: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const TknSlotView,
        c_int,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub idx_store_f16_view: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        f32,
        *const TknSlotView,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub mqa_attn_view: unsafe extern "C" fn(
        *const f32,
        *const TknSlotView,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub idx_scores_view: unsafe extern "C" fn(
        *const f32,
        *const TknSlotView,
        c_int,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    pub idx_topk_view:
        unsafe extern "C" fn(*const f32, *mut i32, *const TknSlotView, c_int, c_int, S) -> c_int,
    pub mqa_attn_sparse_view: unsafe extern "C" fn(
        *const f32,
        *const TknSlotView,
        c_int,
        *const i32,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        S,
    ) -> c_int,
    // Quantized-KV variants (tkn_kv_store_fmt* / tkn_mqa_attn*_fmt*; trailing c_int = TKN_KV_*).
    pub kv_store_fmt: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub kv_store_fmt_posd: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut c_void,
        *mut c_void,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub kv_store_fmt_view: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const TknSlotView,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub mqa_attn_fmt: unsafe extern "C" fn(
        *const f32,
        *const c_void,
        *const c_void,
        *const i32,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        c_int,
        S,
    ) -> c_int,
    pub mqa_attn_fmt_posd: unsafe extern "C" fn(
        *const f32,
        *const c_void,
        *const c_void,
        *mut f32,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        c_int,
        S,
    ) -> c_int,
    pub mqa_attn_sparse_fmt_posd: unsafe extern "C" fn(
        *const f32,
        *const c_void,
        *const c_void,
        *const i32,
        c_int,
        *mut f32,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        c_int,
        S,
    ) -> c_int,
    pub mqa_attn_fmt_view: unsafe extern "C" fn(
        *const f32,
        *const TknSlotView,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        c_int,
        S,
    ) -> c_int,
    pub mqa_attn_sparse_fmt_view: unsafe extern "C" fn(
        *const f32,
        *const TknSlotView,
        c_int,
        *const i32,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        c_int,
        S,
    ) -> c_int,
    pub gdp_conv_silu_tree_snaps: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *const f32,
        *const i32,
        *mut f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub gdp_step_tree_snaps: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *const i32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        S,
    ) -> c_int,
    pub idx_scores_tree_mask:
        unsafe extern "C" fn(*mut f32, c_int, c_int, c_int, *const u32, S) -> c_int,
    pub mqa_attn_tree_fmt: unsafe extern "C" fn(
        *const f32,
        *const c_void,
        *const c_void,
        *const i32,
        c_int,
        *const u32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        c_int,
        S,
    ) -> c_int,
    pub mqa_compact_kv: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        c_int,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub gather_f32_rows: unsafe extern "C" fn(*mut f32, *const i32, c_int, c_int, S) -> c_int,
    pub gdp_conv_silu_tree_snaps_view: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const TknSlotView,
        c_int,
        *mut f32,
        *const f32,
        *const i32,
        *mut f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    pub gdp_step_tree_snaps_view: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const TknSlotView,
        c_int,
        *mut f32,
        *const i32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        S,
    ) -> c_int,
    pub idx_scores_tree_mask_view:
        unsafe extern "C" fn(*mut f32, *const TknSlotView, c_int, *const u32, S) -> c_int,
    pub mqa_attn_tree_fmt_view: unsafe extern "C" fn(
        *const f32,
        *const TknSlotView,
        c_int,
        *const i32,
        c_int,
        *const u32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        c_int,
        S,
    ) -> c_int,
    pub vision_load:
        unsafe extern "C" fn(*const c_char, *mut *mut c_void, *mut c_char, usize) -> c_int,
    pub vision_destroy: unsafe extern "C" fn(*mut c_void),
    pub vision_mem_bytes: unsafe extern "C" fn(*const c_void) -> usize,
    pub vision_geom:
        unsafe extern "C" fn(*const c_void, *mut c_int, *mut c_int, *mut c_int, *mut c_int),
    pub vision_predict_rows: unsafe extern "C" fn(
        *const c_void,
        c_int,
        c_int,
        *mut c_int,
        *mut c_int,
        *mut c_int,
    ) -> c_int,
    pub vision_encode: unsafe extern "C" fn(
        *mut c_void,
        *const u8,
        usize,
        *mut f32,
        c_int,
        *mut c_int,
        *mut f64,
        *mut f64,
        *mut c_char,
        usize,
    ) -> c_int,
    pub npu_create:
        unsafe extern "C" fn(*const c_char, *mut *mut c_void, *mut c_char, usize) -> c_int,
    pub npu_destroy: unsafe extern "C" fn(*mut c_void),
    pub npu_healthy: unsafe extern "C" fn(*const c_void) -> c_int,
    pub npu_has_shape: unsafe extern "C" fn(*const c_void, c_int, c_int, c_int) -> c_int,
    pub npu_get_stats: unsafe extern "C" fn(*const c_void, *mut TknNpuStats),
    pub npu_encode_weight_slices: unsafe extern "C" fn(
        *mut c_void,
        c_int,
        *const c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut i32,
        c_int,
        *mut c_int,
        S,
    ) -> c_int,
    pub npu_alloc_a: unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut i32) -> c_int,
    pub npu_alloc_c: unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut i32) -> c_int,
    pub npu_submit_f32: unsafe extern "C" fn(
        *mut c_void,
        *const f32,
        c_int,
        c_int,
        c_int,
        c_int,
        i32,
        *const i32,
        *const i32,
        c_int,
        S,
    ) -> c_int,
    pub npu_submit_reuse_a: unsafe extern "C" fn(
        *mut c_void,
        c_int,
        c_int,
        c_int,
        i32,
        *const i32,
        *const i32,
        c_int,
        S,
    ) -> c_int,
    pub npu_wait: unsafe extern "C" fn(*mut c_void, S) -> c_int,
    pub npu_decode_slices_f32: unsafe extern "C" fn(
        *mut c_void,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut f32,
        c_int,
        S,
    ) -> c_int,
    pub npu_chain_relu2_submit: unsafe extern "C" fn(
        *mut c_void,
        *const i32,
        c_int,
        f32,
        c_int,
        c_int,
        c_int,
        c_int,
        i32,
        *const i32,
        *const i32,
        c_int,
        S,
    ) -> c_int,
    pub npu_begin_chunk_check: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub npu_end_chunk_check: unsafe extern "C" fn(*mut c_void) -> c_int,
}

unsafe impl Send for Tkn {}
unsafe impl Sync for Tkn {}

/// Candidate search paths for `libtalus_kernels_nemochonk.so`.
pub fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(p) = std::env::var("TALUS_KERNELS_LIB") {
        if !p.is_empty() {
            out.push(PathBuf::from(p));
        }
    }
    if let Ok(d) = std::env::var("TALUS_KERNELS_PREBUILT") {
        if !d.is_empty() {
            out.push(PathBuf::from(d).join(KERNELS_LIB_NEMOCHONK));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            out.push(dir.join(KERNELS_LIB_NEMOCHONK));
            // Development layout: rust/target/{release,debug}/talus-cli -> build-nemochonk/
            if let Some(root) = dir
                .parent()
                .and_then(|p| p.parent())
                .and_then(|p| p.parent())
            {
                out.push(root.join("build-nemochonk").join(KERNELS_LIB_NEMOCHONK));
            }
        }
    }
    out.push(PathBuf::from("build-nemochonk").join(KERNELS_LIB_NEMOCHONK));
    out.push(PathBuf::from(KERNELS_LIB_NEMOCHONK));
    out
}

fn load_sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name).map_err(|_| kerr(format!("invalid symbol name {name}")))?;
    // SAFETY: handle was returned by dlopen; caller matches signature to talus_nemochonk_kernels.h.
    let p = unsafe { dlsym(h, cname.as_ptr()) };
    if p.is_null() {
        return Err(kerr(format!("missing symbol {name}: {}", dl_err())));
    }
    Ok(unsafe { std::mem::transmute_copy(&p) })
}

impl Tkn {
    /// Loads `libtalus_kernels_nemochonk.so` from an explicit path or standard discovery locations.
    pub fn load(explicit: Option<&Path>) -> Result<(Self, PathBuf)> {
        let mut paths = Vec::new();
        if let Some(p) = explicit {
            paths.push(p.to_path_buf());
        } else {
            paths = candidate_lib_paths();
        }
        let mut last_err = String::new();
        for p in paths {
            let cs = match CString::new(p.to_string_lossy().as_bytes()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            // SAFETY: dlopen with NUL-terminated path.
            let h = unsafe { dlopen(cs.as_ptr(), RTLD_NOW) };
            if h.is_null() {
                last_err = format!("{}: {}", p.display(), dl_err());
                continue;
            }
            let tkn = Self {
                abi_version: load_sym(h, "tkn_abi_version")?,
                blas_create: load_sym(h, "tkn_blas_create")?,
                blas_destroy: load_sym(h, "tkn_blas_destroy")?,
                hc_repeat: load_sym(h, "tkn_hc_repeat")?,
                hc_read_norm: load_sym(h, "tkn_hc_read_norm")?,
                hc_write: load_sym(h, "tkn_hc_write")?,
                rms_norm: load_sym(h, "tkn_rms_norm")?,
                layer_norm: load_sym(h, "tkn_layer_norm")?,
                relu_clamp_sqr: load_sym(h, "tkn_relu_clamp_sqr")?,
                add: load_sym(h, "tkn_add")?,
                concat_norm2: load_sym(h, "tkn_concat_norm2")?,
                embed: load_sym(h, "tkn_embed")?,
                argmax_rows: load_sym(h, "tkn_argmax_rows")?,
                argmax_prob_rows: load_sym(h, "tkn_argmax_prob_rows")?,
                topk_logits_rows: load_sym(h, "tkn_topk_logits_rows")?,
                check_finite_f32: load_sym(h, "tkn_check_finite_f32")?,
                expert_residency_guard: load_sym(h, "tkn_expert_residency_guard").ok(),
                quantize_q8_1: load_sym(h, "tkn_quantize_q8_1")?,
                hc_read: load_sym(h, "tkn_hc_read")?,
                hc_read_norm_q8: load_sym(h, "tkn_hc_read_norm_q8")?,
                hc_write_read_norm_q8: load_sym(h, "tkn_hc_write_read_norm_q8")?,
                hc_write_read2_norm_q8: load_sym(h, "tkn_hc_write_read2_norm_q8")?,
                rms_norm_q8: load_sym(h, "tkn_rms_norm_q8")?,
                relu_clamp_sqr_q8: load_sym(h, "tkn_relu_clamp_sqr_q8")?,
                concat_norm2_q8: load_sym(h, "tkn_concat_norm2_q8")?,
                f32_matvec: load_sym(h, "tkn_f32_matvec")?,
                linear: load_sym(h, "tkn_linear")?,
                linear_q8: load_sym(h, "tkn_linear_q8")?,
                dequant_q8_1_to_bf16: load_sym(h, "tkn_dequant_q8_1_to_bf16")?,
                linear_bf16_x: load_sym(h, "tkn_linear_bf16_x")?,
                gather_rows: load_sym(h, "tkn_gather_rows")?,
                requant_q8_0: load_sym(h, "tkn_requant_q8_0")?,
                set_prefill_i8: load_sym(h, "tkn_set_prefill_i8")?,
                get_prefill_i8: load_sym(h, "tkn_get_prefill_i8")?,
                set_prefill_i4: load_sym(h, "tkn_set_prefill_i4")?,
                get_prefill_i4: load_sym(h, "tkn_get_prefill_i4")?,
                linear_q8_i4: load_sym(h, "tkn_linear_q8_i4")?,
                set_mxfp4_i8: load_sym(h, "tkn_set_mxfp4_i8")?,
                get_mxfp4_i8: load_sym(h, "tkn_get_mxfp4_i8")?,
                dequant_mxfp4_f32: load_sym(h, "tkn_dequant_mxfp4_f32")?,
                dequant_mxfp4_f16: load_sym(h, "tkn_dequant_mxfp4_f16")?,
                mxfp4_ids_matvec: load_sym(h, "tkn_mxfp4_ids_matvec")?,
                mxfp4_up_relu2_q8: load_sym(h, "tkn_mxfp4_up_relu2_q8")?,
                mxfp4_ids_matvec_q8: load_sym(h, "tkn_mxfp4_ids_matvec_q8")?,
                router: load_sym(h, "tkn_router")?,
                moe_combine: load_sym(h, "tkn_moe_combine")?,
                moe_combine_norm_q8: load_sym(h, "tkn_moe_combine_norm_q8")?,
                gdp_conv_silu: load_sym(h, "tkn_gdp_conv_silu")?,
                gdp_step: load_sym(h, "tkn_gdp_step")?,
                gdp_gate_norm: load_sym(h, "tkn_gdp_gate_norm")?,
                gdp_gate_norm_q8: load_sym(h, "tkn_gdp_gate_norm_q8")?,
                gdp_conv_silu_batch: load_sym(h, "tkn_gdp_conv_silu_batch")?,
                gdp_step_batch: load_sym(h, "tkn_gdp_step_batch")?,
                gdp_conv_silu_snaps: load_sym(h, "tkn_gdp_conv_silu_snaps")?,
                gdp_step_snaps: load_sym(h, "tkn_gdp_step_snaps")?,
                kv_store_f16: load_sym(h, "tkn_kv_store_f16")?,
                idx_store_f16: load_sym(h, "tkn_idx_store_f16")?,
                idx_scores: load_sym(h, "tkn_idx_scores")?,
                idx_topk: load_sym(h, "tkn_idx_topk")?,
                mqa_attn: load_sym(h, "tkn_mqa_attn")?,
                graph_prepare: load_sym(h, "tkn_graph_prepare")?,
                kv_store_f16_posd: load_sym(h, "tkn_kv_store_f16_posd")?,
                idx_store_f16_posd: load_sym(h, "tkn_idx_store_f16_posd")?,
                mqa_attn_posd: load_sym(h, "tkn_mqa_attn_posd")?,
                idx_scores_posd: load_sym(h, "tkn_idx_scores_posd")?,
                idx_topk_posd: load_sym(h, "tkn_idx_topk_posd")?,
                mqa_attn_sparse_posd: load_sym(h, "tkn_mqa_attn_sparse_posd")?,
                gdp_conv_silu_snaps_view: load_sym(h, "tkn_gdp_conv_silu_snaps_view")?,
                gdp_step_snaps_view: load_sym(h, "tkn_gdp_step_snaps_view")?,
                kv_store_f16_view: load_sym(h, "tkn_kv_store_f16_view")?,
                idx_store_f16_view: load_sym(h, "tkn_idx_store_f16_view")?,
                mqa_attn_view: load_sym(h, "tkn_mqa_attn_view")?,
                idx_scores_view: load_sym(h, "tkn_idx_scores_view")?,
                idx_topk_view: load_sym(h, "tkn_idx_topk_view")?,
                mqa_attn_sparse_view: load_sym(h, "tkn_mqa_attn_sparse_view")?,
                kv_store_fmt: load_sym(h, "tkn_kv_store_fmt")?,
                kv_store_fmt_posd: load_sym(h, "tkn_kv_store_fmt_posd")?,
                kv_store_fmt_view: load_sym(h, "tkn_kv_store_fmt_view")?,
                mqa_attn_fmt: load_sym(h, "tkn_mqa_attn_fmt")?,
                mqa_attn_fmt_posd: load_sym(h, "tkn_mqa_attn_fmt_posd")?,
                mqa_attn_sparse_fmt_posd: load_sym(h, "tkn_mqa_attn_sparse_fmt_posd")?,
                mqa_attn_fmt_view: load_sym(h, "tkn_mqa_attn_fmt_view")?,
                mqa_attn_sparse_fmt_view: load_sym(h, "tkn_mqa_attn_sparse_fmt_view")?,
                gdp_conv_silu_tree_snaps: load_sym(h, "tkn_gdp_conv_silu_tree_snaps")?,
                gdp_step_tree_snaps: load_sym(h, "tkn_gdp_step_tree_snaps")?,
                idx_scores_tree_mask: load_sym(h, "tkn_idx_scores_tree_mask")?,
                mqa_attn_tree_fmt: load_sym(h, "tkn_mqa_attn_tree_fmt")?,
                mqa_compact_kv: load_sym(h, "tkn_mqa_compact_kv")?,
                gather_f32_rows: load_sym(h, "tkn_gather_f32_rows")?,
                gdp_conv_silu_tree_snaps_view: load_sym(h, "tkn_gdp_conv_silu_tree_snaps_view")?,
                gdp_step_tree_snaps_view: load_sym(h, "tkn_gdp_step_tree_snaps_view")?,
                idx_scores_tree_mask_view: load_sym(h, "tkn_idx_scores_tree_mask_view")?,
                mqa_attn_tree_fmt_view: load_sym(h, "tkn_mqa_attn_tree_fmt_view")?,
                vision_load: load_sym(h, "tkn_vision_load")?,
                vision_destroy: load_sym(h, "tkn_vision_destroy")?,
                vision_mem_bytes: load_sym(h, "tkn_vision_mem_bytes")?,
                vision_geom: load_sym(h, "tkn_vision_geom")?,
                vision_predict_rows: load_sym(h, "tkn_vision_predict_rows")?,
                vision_encode: load_sym(h, "tkn_vision_encode")?,
                npu_create: load_sym(h, "tkn_npu_create")?,
                npu_destroy: load_sym(h, "tkn_npu_destroy")?,
                npu_healthy: load_sym(h, "tkn_npu_healthy")?,
                npu_has_shape: load_sym(h, "tkn_npu_has_shape")?,
                npu_get_stats: load_sym(h, "tkn_npu_get_stats")?,
                npu_encode_weight_slices: load_sym(h, "tkn_npu_encode_weight_slices")?,
                npu_alloc_a: load_sym(h, "tkn_npu_alloc_a")?,
                npu_alloc_c: load_sym(h, "tkn_npu_alloc_c")?,
                npu_submit_f32: load_sym(h, "tkn_npu_submit_f32")?,
                npu_submit_reuse_a: load_sym(h, "tkn_npu_submit_reuse_a")?,
                npu_wait: load_sym(h, "tkn_npu_wait")?,
                npu_decode_slices_f32: load_sym(h, "tkn_npu_decode_slices_f32")?,
                npu_chain_relu2_submit: load_sym(h, "tkn_npu_chain_relu2_submit")?,
                npu_begin_chunk_check: load_sym(h, "tkn_npu_begin_chunk_check")?,
                npu_end_chunk_check: load_sym(h, "tkn_npu_end_chunk_check")?,
            };
            let v = unsafe { (tkn.abi_version)() };
            if v != TKN_ABI_VERSION {
                return Err(kerr(format!(
                    "{}: ABI version {v} != expected {TKN_ABI_VERSION}",
                    p.display()
                )));
            }
            return Ok((tkn, p));
        }
        Err(kerr(format!(
            "cannot load {KERNELS_LIB_NEMOCHONK} ({last_err})"
        )))
    }
}

/// Re-exported untyped RAII device buffer from [`talus_hip`].
pub use talus_hip::DevBuf;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_paths_include_build_nemochonk() {
        let paths = candidate_lib_paths();
        assert!(paths
            .iter()
            .any(|p| p.ends_with("build-nemochonk/libtalus_kernels_nemochonk.so")));
    }
}
