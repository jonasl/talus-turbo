//! Dynamic FFI bindings to `libtalus_kernels_inkling2.so` (`include/talus_inkling2_kernels.h`).
//!
//! Reuses `talus_hip::DevBuf` and `talus_kernels_sys::LibTalusKernels` for standard GGML ops.

use std::ffi::{c_int, c_void, CString};
use std::path::{Path, PathBuf};

use talus_core_api::{CoreError, Result};

pub const TKI_ABI_VERSION: i32 = 1;
pub const KERNELS_LIB_INKLING2: &str = "libtalus_kernels_inkling2.so";

pub const TKI_KV_F16: i32 = 0;
pub const TKI_KV_INT8: i32 = 1;
pub const TKI_KV_Q4: i32 = 2;
pub const TKI_KV_RHT_K4V4: i32 = 3;
pub const TKI_KV_RHT_K4V2: i32 = 4;
pub const TKI_KV_RHT_K2V2: i32 = 5;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TkiBlockPtrs12 {
    pub p: [*const f32; 12],
}

impl Default for TkiBlockPtrs12 {
    fn default() -> Self {
        Self {
            p: [std::ptr::null(); 12],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TkiPtr3 {
    pub p: [*const c_void; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TkiFPtr3 {
    pub p: [*const f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TkiMutFPtr3 {
    pub p: [*mut f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TkiAttnSlotDesc {
    pub k_buf: *mut c_void,
    pub v_buf: *mut c_void,
    pub k_scale: *mut c_void,
    pub v_scale: *mut c_void,
    pub page_table: *const i32,
    pub pos: i32,
    pub kv_cap: i32,
}

impl Default for TkiAttnSlotDesc {
    fn default() -> Self {
        Self {
            k_buf: std::ptr::null_mut(),
            v_buf: std::ptr::null_mut(),
            k_scale: std::ptr::null_mut(),
            v_scale: std::ptr::null_mut(),
            page_table: std::ptr::null(),
            pos: 0,
            kv_cap: 0,
        }
    }
}

#[allow(non_snake_case)]
pub struct Tki {
    _lib: *mut c_void,
    pub path: PathBuf,
    pub tki_abi_version: unsafe extern "C" fn() -> c_int,
    pub tki_attn_res_mix: unsafe extern "C" fn(
        TkiBlockPtrs12,
        c_int,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        f32,
        *mut c_void,
    ) -> c_int,
    pub tki_attn_res_mix_norm: unsafe extern "C" fn(
        TkiBlockPtrs12,
        c_int,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        f32,
        *mut c_void,
    ) -> c_int,
    pub tki_attn_res_mix_multi: unsafe extern "C" fn(
        TkiBlockPtrs12,
        c_int,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        f32,
        *mut c_void,
    ) -> c_int,
    pub tki_loop_ctrl_step: unsafe extern "C" fn(
        *const f32,
        *const f32,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        *const c_void,
        c_int,
        *mut f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        f32,
        *mut c_void,
    ) -> c_int,
    pub tki_loop_ctrl_step3: unsafe extern "C" fn(
        TkiFPtr3,
        *const f32,
        TkiPtr3,
        TkiPtr3,
        TkiPtr3,
        c_int,
        *mut f32,
        *mut f32,
        TkiMutFPtr3,
        c_int,
        c_int,
        c_int,
        f32,
        *mut c_void,
    ) -> c_int,
    pub tki_sconv4_step_slots: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_sconv4_seq: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_sconv4_seq_trace: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_qkvr_prep: unsafe extern "C" fn(
        *mut f32,
        *mut f32,
        *mut f32,
        *mut f32,
        *const f32,
        c_int,
        *const f32,
        c_int,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        f32,
        c_int,
        f32,
        *mut c_void,
    ) -> c_int,
    pub tki_kv_store_slots: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const TkiAttnSlotDesc,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_kv_store_seq: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_kv_store_seq_dev: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *const i32,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_attn_decode_slots: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const TkiAttnSlotDesc,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_attn_decode_slots_split: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const TkiAttnSlotDesc,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_attn_prefill_seq: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const i32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_attn_prefill_seq_dev_split: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const i32,
        *mut f32,
        *mut f32,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_attn_prefill_seq_dev: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const i32,
        *mut f32,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_route_sigmoid_bias_topk: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut i32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        f32,
        *mut c_void,
    ) -> c_int,
    pub tki_situ_concat:
        unsafe extern "C" fn(*const f32, *mut f32, c_int, c_int, f32, f32, *mut c_void) -> c_int,
    pub tki_situ_interleaved:
        unsafe extern "C" fn(*const f32, *mut f32, c_int, c_int, f32, f32, *mut c_void) -> c_int,
    pub tki_situ_split: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        f32,
        f32,
        *mut c_void,
    ) -> c_int,
    pub tki_blas_create: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    pub tki_blas_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub tki_deinterleave3: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_gather_f32:
        unsafe extern "C" fn(*const f32, *const i32, *mut f32, c_int, c_int, *mut c_void) -> c_int,
    pub tki_scatter_add_f32: unsafe extern "C" fn(
        *const f32,
        *const i32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_q8_0_gemm_f16: unsafe extern "C" fn(
        *mut c_void,
        *const c_void,
        *const f32,
        *mut f32,
        *mut c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_nvfp4_gemm_f16: unsafe extern "C" fn(
        *mut c_void,
        *const c_void,
        f32,
        *const f32,
        *mut f32,
        *mut c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_nvfp4_mmvq_ids: unsafe extern "C" fn(
        *const c_void,
        usize,
        *const f32,
        *const i32,
        c_int,
        c_int,
        *const f32,
        c_int,
        *mut f32,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_nvfp4_dequant_f16:
        unsafe extern "C" fn(*const c_void, f32, *mut c_void, c_int, c_int, *mut c_void) -> c_int,
    pub tki_moe_group_tokens: unsafe extern "C" fn(
        *const i32,
        *const f32,
        *mut i32,
        *mut i32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_nvfp4_grouped_mm: unsafe extern "C" fn(
        *const c_void,
        usize,
        *const f32,
        *const i32,
        *const i32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_q8_0_grouped_mm: unsafe extern "C" fn(
        *const c_void,
        usize,
        *const i32,
        *const i32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_bf16_matmul: unsafe extern "C" fn(
        *const f32,
        *const u16,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_softcap: unsafe extern "C" fn(*mut f32, c_int, f32, *mut c_void) -> c_int,
    pub tki_add:
        unsafe extern "C" fn(*const f32, *const f32, *mut f32, c_int, *mut c_void) -> c_int,
    pub tki_dspark_mix_taps: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *const i32,
        c_int,
        c_int,
        c_int,
        f32,
        *mut c_void,
    ) -> c_int,
    pub tki_dspark_rmsnorm_rope: unsafe extern "C" fn(
        *mut f32,
        *const f32,
        *const i32,
        f32,
        f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_dspark_kv_store_f16: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut c_void,
        *mut c_void,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_dspark_fill_mask:
        unsafe extern "C" fn(*const f32, *mut f32, c_int, c_int, *mut c_void) -> c_int,
    pub tki_dspark_block_attn: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const c_void,
        *const c_void,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut f32,
        *mut c_void,
    ) -> c_int,
    pub tki_dspark_swiglu:
        unsafe extern "C" fn(*const f32, *const f32, *mut f32, c_int, *mut c_void) -> c_int,
    pub tki_dspark_build_screen_i4:
        unsafe extern "C" fn(*const c_void, *mut u8, *mut f32, c_int, c_int, *mut c_void) -> c_int,
    pub tki_dspark_screen_i4: unsafe extern "C" fn(
        *const u8,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_dspark_top_cand: unsafe extern "C" fn(
        *const f32,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut i32,
        *mut f32,
        *mut i32,
        *mut f32,
        *mut c_void,
    ) -> c_int,
    pub tki_dspark_markov_prep: unsafe extern "C" fn(
        *const i32,
        *const f32,
        *const f32,
        *const f32,
        *const i32,
        c_int,
        *const u16,
        *mut f32,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_dspark_bf16_matvec_bias: unsafe extern "C" fn(
        *const u16,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_dspark_markov_gru_upd:
        unsafe extern "C" fn(*const f32, *mut f32, *mut f32, c_int, *mut c_void) -> c_int,
    pub tki_dspark_markov_score_top1: unsafe extern "C" fn(
        *const u16,
        *const f32,
        *const f32,
        *const i32,
        *const f32,
        c_int,
        c_int,
        f32,
        *mut i32,
        *mut i32,
        *mut f32,
        *mut c_void,
    ) -> c_int,
    pub tki_vit_layernorm: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        f32,
        *mut c_void,
    ) -> c_int,
    pub tki_vit_rope_2d: unsafe extern "C" fn(
        *mut f32,
        *mut f32,
        *const f32,
        *const f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_vit_attn_bidir: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_vit_gelu_exact: unsafe extern "C" fn(*mut f32, c_int, *mut c_void) -> c_int,
    pub tki_vit_layerscale_add:
        unsafe extern "C" fn(*mut f32, *const f32, *const f32, c_int, c_int, *mut c_void) -> c_int,
    pub tki_vit_bf16_gemm_bias: unsafe extern "C" fn(
        *mut c_void,
        *const u16,
        *const f32,
        *const f32,
        *mut f32,
        *mut c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    // Neutrino-2 (FV51MAC1) native compressed weight kernels
    pub tki_fv51_embed: unsafe extern "C" fn(
        *const u8,
        *const u32,
        *const u8,
        *const c_void,
        *const u8,
        *const c_void,
        *const u8,
        *const c_void,
        *const f32,
        *const f32,
        *const f32,
        *const i8,
        *const i32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_r51_2304: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut c_void,
        *const c_void,
        *mut f32,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_r51_3072: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut c_void,
        *const c_void,
        *mut f32,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_nf4_g128: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *mut f32,
        *const c_void,
        *const f32,
        *const u32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_nf5_g64: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_nf3_g128: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const u32,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_lmhead_t0: unsafe extern "C" fn(
        *const c_void,
        *const f32,
        *const u32,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_lmhead_t3_trellis: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const u32,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_moe_gu: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const i32,
        *const c_void,
        *const c_void,
        *mut f32,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_moe_situ_r51: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut c_void,
        c_int,
        f32,
        f32,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_moe_dn: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const i32,
        *const c_void,
        *const c_void,
        *mut f32,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_r51_qkv_2304: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut c_void,
        *const c_void,
        *mut f32,
        *const u16,
        *mut f32,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_attn_qkv_nf4: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const f32,
        *const c_void,
        *mut f32,
        *mut f32,
        *mut f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_attn_kv_nf5: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_moe_r51_router: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut c_void,
        *const c_void,
        *mut f32,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_moe_gu_grouped: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const i32,
        *const i32,
        *const c_void,
        *const c_void,
        *mut f32,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_moe_dn_grouped: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const i32,
        *const i32,
        *const f32,
        *const c_void,
        *const c_void,
        *mut f32,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_moe_dn_combine: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const i32,
        *const f32,
        *const c_void,
        *const c_void,
        *mut f32,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_nf4_gemm_f16: unsafe extern "C" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *mut f32,
        *const c_void,
        *const f32,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_nf5_gemm_f16: unsafe extern "C" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *mut f32,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_moe_gu_wmma: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const i32,
        *const i32,
        *const c_void,
        *const c_void,
        *mut f32,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_moe_dn_wmma: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const i32,
        *const i32,
        *const f32,
        *const c_void,
        *const c_void,
        *mut f32,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_lmhead_t3_mask: unsafe extern "C" fn(
        *const u32,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    // Neutrino-2 FEAG3M01 (Eagle-3 v2 NF4) drafter helpers
    pub tki_f32_to_f16: unsafe extern "C" fn(*const f32, *mut c_void, c_int, *mut c_void) -> c_int,
    pub tki_feag_fuse_taps: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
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
        *mut f32,
        c_int,
        c_int,
        f32,
        *mut c_void,
    ) -> c_int,
    pub tki_feag_step_input: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        f32,
        *mut c_void,
    ) -> c_int,
    pub tki_feag_attn_step: unsafe extern "C" fn(
        *const f32,
        *const c_void,
        *const c_void,
        *const f32,
        *const f32,
        *const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut f32,
        *mut c_void,
    ) -> c_int,
    pub tki_feag_shortlist_top1: unsafe extern "C" fn(
        *const f32,
        *const i32,
        c_int,
        f32,
        *mut i32,
        *mut f32,
        *mut c_void,
    ) -> c_int,
    // Neutrino-2 XDNA2 NPU hybrid GPU+NPU prefill helpers
    pub tki_fv51_nf4_gemm_f16_cols: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *mut f32,
        *const c_void,
        *const f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_moe_gu_wmma_masked: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const i32,
        *const i32,
        *const c_void,
        *const c_void,
        *mut f32,
        *const u8,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_moe_dn_wmma_masked: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_void,
        *const i32,
        *const i32,
        *const f32,
        *const c_void,
        *const c_void,
        *mut f32,
        *const u8,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_npu_create: unsafe extern "C" fn(
        *const core::ffi::c_char,
        *mut *mut c_void,
        *mut core::ffi::c_char,
        usize,
    ) -> c_int,
    pub tki_fv51_npu_destroy: unsafe extern "C" fn(*mut c_void),
    pub tki_fv51_npu_healthy: unsafe extern "C" fn(*const c_void) -> c_int,
    pub tki_fv51_npu_has_shape: unsafe extern "C" fn(*const c_void, c_int, c_int, c_int) -> c_int,
    pub tki_fv51_npu_get_stats:
        unsafe extern "C" fn(*const c_void, *mut u64, *mut u64, *mut u64, *mut u64, *mut u64),
    pub tki_fv51_npu_encode_nf4_slices: unsafe extern "C" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut i32,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_npu_submit_f16: unsafe extern "C" fn(
        *mut c_void,
        c_int,
        *const c_void,
        c_int,
        c_int,
        c_int,
        *const i32,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_npu_finish_f32: unsafe extern "C" fn(
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut f32,
        *const c_void,
        *const f32,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_npu_moe_stream_launch: unsafe extern "C" fn(
        *mut c_void,
        c_int,
        *const c_void,
        *const c_void,
        *const c_void,
        *const i32,
        *const i32,
        *const f32,
        *const c_void,
        *const c_void,
        *mut f32,
        *const i32,
        c_int,
        *mut c_void,
    ) -> c_int,
    pub tki_fv51_npu_moe_stream_join: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
}

unsafe impl Send for Tki {}
unsafe impl Sync for Tki {}

#[cfg(unix)]
unsafe fn dlopen_path(path: &Path) -> Result<*mut c_void> {
    extern "C" {
        fn dlopen(filename: *const core::ffi::c_char, flags: c_int) -> *mut c_void;
        fn dlerror() -> *const core::ffi::c_char;
    }
    const RTLD_NOW: c_int = 2;
    const RTLD_GLOBAL: c_int = 0x100;
    let cpath = CString::new(path.to_string_lossy().as_bytes()).map_err(|_| {
        CoreError::InvalidArgument {
            reason: format!("invalid library path: {}", path.display()),
        }
    })?;
    let h = dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_GLOBAL);
    if h.is_null() {
        let ep = dlerror();
        let msg = if ep.is_null() {
            "unknown dlopen error".to_string()
        } else {
            std::ffi::CStr::from_ptr(ep).to_string_lossy().into_owned()
        };
        return Err(CoreError::IoError {
            message: format!("dlopen {}: {msg}", path.display()),
        });
    }
    Ok(h)
}

#[cfg(unix)]
unsafe fn dlsym_fn<T>(lib: *mut c_void, name: &str) -> Result<T> {
    extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const core::ffi::c_char) -> *mut c_void;
    }
    let cname = CString::new(name).unwrap();
    let ptr = dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        return Err(CoreError::InvalidArgument {
            reason: format!("missing symbol {name} in {KERNELS_LIB_INKLING2}"),
        });
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&ptr))
}

fn candidate_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(p) = std::env::var("TALUS_INKLING2_KERNELS_LIB") {
        if !p.trim().is_empty() {
            out.push(PathBuf::from(p.trim()));
        }
    }
    if let Ok(p) = std::env::var("TALUS_KERNELS_LIB") {
        let pb = PathBuf::from(p.trim());
        if pb
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains("inkling2"))
        {
            out.push(pb.clone());
        }
        if let Some(dir) = pb.parent() {
            out.push(dir.join(KERNELS_LIB_INKLING2));
        }
    }
    if let Ok(d) = std::env::var("TALUS_KERNELS_PREBUILT") {
        if !d.trim().is_empty() {
            out.push(PathBuf::from(d.trim()).join(KERNELS_LIB_INKLING2));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            out.push(dir.join(KERNELS_LIB_INKLING2));
            if let Some(root) = dir
                .parent()
                .and_then(|p| p.parent())
                .and_then(|p| p.parent())
            {
                out.push(root.join("build").join(KERNELS_LIB_INKLING2));
            }
        }
    }
    out.push(PathBuf::from("build").join(KERNELS_LIB_INKLING2));
    out
}

impl Tki {
    pub fn load() -> Result<Self> {
        let cands = candidate_paths();
        let mut last_err = None;
        for p in &cands {
            if !p.exists() {
                continue;
            }
            match Self::load_from(p) {
                Ok(tki) => return Ok(tki),
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.unwrap_or_else(|| CoreError::IoError {
            message: format!(
                "could not find {KERNELS_LIB_INKLING2} (searched {:?}); run ./build.sh",
                cands
            ),
        }))
    }

    #[cfg(unix)]
    pub fn load_from(path: &Path) -> Result<Self> {
        unsafe {
            let lib = dlopen_path(path)?;
            let tki_abi_version: unsafe extern "C" fn() -> c_int =
                dlsym_fn(lib, "tki_abi_version")?;
            let ver = tki_abi_version();
            if ver != TKI_ABI_VERSION {
                return Err(CoreError::InvalidArgument {
                    reason: format!(
                        "{}: ABI version mismatch (got {ver}, expected {TKI_ABI_VERSION})",
                        path.display()
                    ),
                });
            }
            Ok(Self {
                _lib: lib,
                path: path.to_path_buf(),
                tki_abi_version,
                tki_attn_res_mix: dlsym_fn(lib, "tki_attn_res_mix")?,
                tki_attn_res_mix_norm: dlsym_fn(lib, "tki_attn_res_mix_norm")?,
                tki_attn_res_mix_multi: dlsym_fn(lib, "tki_attn_res_mix_multi")?,
                tki_loop_ctrl_step: dlsym_fn(lib, "tki_loop_ctrl_step")?,
                tki_loop_ctrl_step3: dlsym_fn(lib, "tki_loop_ctrl_step3")?,
                tki_sconv4_step_slots: dlsym_fn(lib, "tki_sconv4_step_slots")?,
                tki_sconv4_seq: dlsym_fn(lib, "tki_sconv4_seq")?,
                tki_sconv4_seq_trace: dlsym_fn(lib, "tki_sconv4_seq_trace")?,
                tki_qkvr_prep: dlsym_fn(lib, "tki_qkvr_prep")?,
                tki_kv_store_slots: dlsym_fn(lib, "tki_kv_store_slots")?,
                tki_kv_store_seq: dlsym_fn(lib, "tki_kv_store_seq")?,
                tki_kv_store_seq_dev: dlsym_fn(lib, "tki_kv_store_seq_dev")?,
                tki_attn_decode_slots: dlsym_fn(lib, "tki_attn_decode_slots")?,
                tki_attn_decode_slots_split: dlsym_fn(lib, "tki_attn_decode_slots_split")?,
                tki_attn_prefill_seq: dlsym_fn(lib, "tki_attn_prefill_seq")?,
                tki_attn_prefill_seq_dev_split: dlsym_fn(lib, "tki_attn_prefill_seq_dev_split")?,
                tki_attn_prefill_seq_dev: dlsym_fn(lib, "tki_attn_prefill_seq_dev")?,
                tki_route_sigmoid_bias_topk: dlsym_fn(lib, "tki_route_sigmoid_bias_topk")?,
                tki_situ_concat: dlsym_fn(lib, "tki_situ_concat")?,
                tki_situ_interleaved: dlsym_fn(lib, "tki_situ_interleaved")?,
                tki_situ_split: dlsym_fn(lib, "tki_situ_split")?,
                tki_blas_create: dlsym_fn(lib, "tki_blas_create")?,
                tki_blas_destroy: dlsym_fn(lib, "tki_blas_destroy")?,
                tki_deinterleave3: dlsym_fn(lib, "tki_deinterleave3")?,
                tki_gather_f32: dlsym_fn(lib, "tki_gather_f32")?,
                tki_scatter_add_f32: dlsym_fn(lib, "tki_scatter_add_f32")?,
                tki_q8_0_gemm_f16: dlsym_fn(lib, "tki_q8_0_gemm_f16")?,
                tki_nvfp4_gemm_f16: dlsym_fn(lib, "tki_nvfp4_gemm_f16")?,
                tki_nvfp4_mmvq_ids: dlsym_fn(lib, "tki_nvfp4_mmvq_ids")?,
                tki_nvfp4_dequant_f16: dlsym_fn(lib, "tki_nvfp4_dequant_f16")?,
                tki_moe_group_tokens: dlsym_fn(lib, "tki_moe_group_tokens")?,
                tki_nvfp4_grouped_mm: dlsym_fn(lib, "tki_nvfp4_grouped_mm")?,
                tki_q8_0_grouped_mm: dlsym_fn(lib, "tki_q8_0_grouped_mm")?,
                tki_bf16_matmul: dlsym_fn(lib, "tki_bf16_matmul")?,
                tki_softcap: dlsym_fn(lib, "tki_softcap")?,
                tki_add: dlsym_fn(lib, "tki_add")?,
                tki_dspark_mix_taps: dlsym_fn(lib, "tki_dspark_mix_taps")?,
                tki_dspark_rmsnorm_rope: dlsym_fn(lib, "tki_dspark_rmsnorm_rope")?,
                tki_dspark_kv_store_f16: dlsym_fn(lib, "tki_dspark_kv_store_f16")?,
                tki_dspark_fill_mask: dlsym_fn(lib, "tki_dspark_fill_mask")?,
                tki_dspark_block_attn: dlsym_fn(lib, "tki_dspark_block_attn")?,
                tki_dspark_swiglu: dlsym_fn(lib, "tki_dspark_swiglu")?,
                tki_dspark_build_screen_i4: dlsym_fn(lib, "tki_dspark_build_screen_i4")?,
                tki_dspark_screen_i4: dlsym_fn(lib, "tki_dspark_screen_i4")?,
                tki_dspark_top_cand: dlsym_fn(lib, "tki_dspark_top_cand")?,
                tki_dspark_markov_prep: dlsym_fn(lib, "tki_dspark_markov_prep")?,
                tki_dspark_bf16_matvec_bias: dlsym_fn(lib, "tki_dspark_bf16_matvec_bias")?,
                tki_dspark_markov_gru_upd: dlsym_fn(lib, "tki_dspark_markov_gru_upd")?,
                tki_dspark_markov_score_top1: dlsym_fn(lib, "tki_dspark_markov_score_top1")?,
                tki_vit_layernorm: dlsym_fn(lib, "tki_vit_layernorm")?,
                tki_vit_rope_2d: dlsym_fn(lib, "tki_vit_rope_2d")?,
                tki_vit_attn_bidir: dlsym_fn(lib, "tki_vit_attn_bidir")?,
                tki_vit_gelu_exact: dlsym_fn(lib, "tki_vit_gelu_exact")?,
                tki_vit_layerscale_add: dlsym_fn(lib, "tki_vit_layerscale_add")?,
                tki_vit_bf16_gemm_bias: dlsym_fn(lib, "tki_vit_bf16_gemm_bias")?,
                tki_fv51_embed: dlsym_fn(lib, "tki_fv51_embed")?,
                tki_fv51_r51_2304: dlsym_fn(lib, "tki_fv51_r51_2304")?,
                tki_fv51_r51_3072: dlsym_fn(lib, "tki_fv51_r51_3072")?,
                tki_fv51_nf4_g128: dlsym_fn(lib, "tki_fv51_nf4_g128")?,
                tki_fv51_nf5_g64: dlsym_fn(lib, "tki_fv51_nf5_g64")?,
                tki_fv51_nf3_g128: dlsym_fn(lib, "tki_fv51_nf3_g128")?,
                tki_fv51_lmhead_t0: dlsym_fn(lib, "tki_fv51_lmhead_t0")?,
                tki_fv51_lmhead_t3_trellis: dlsym_fn(lib, "tki_fv51_lmhead_t3_trellis")?,
                tki_fv51_moe_gu: dlsym_fn(lib, "tki_fv51_moe_gu")?,
                tki_fv51_moe_situ_r51: dlsym_fn(lib, "tki_fv51_moe_situ_r51")?,
                tki_fv51_moe_dn: dlsym_fn(lib, "tki_fv51_moe_dn")?,
                tki_fv51_r51_qkv_2304: dlsym_fn(lib, "tki_fv51_r51_qkv_2304")?,
                tki_fv51_attn_qkv_nf4: dlsym_fn(lib, "tki_fv51_attn_qkv_nf4")?,
                tki_fv51_attn_kv_nf5: dlsym_fn(lib, "tki_fv51_attn_kv_nf5")?,
                tki_fv51_moe_r51_router: dlsym_fn(lib, "tki_fv51_moe_r51_router")?,
                tki_fv51_moe_gu_grouped: dlsym_fn(lib, "tki_fv51_moe_gu_grouped")?,
                tki_fv51_moe_dn_grouped: dlsym_fn(lib, "tki_fv51_moe_dn_grouped")?,
                tki_fv51_moe_dn_combine: dlsym_fn(lib, "tki_fv51_moe_dn_combine")?,
                tki_fv51_nf4_gemm_f16: dlsym_fn(lib, "tki_fv51_nf4_gemm_f16")?,
                tki_fv51_nf5_gemm_f16: dlsym_fn(lib, "tki_fv51_nf5_gemm_f16")?,
                tki_fv51_moe_gu_wmma: dlsym_fn(lib, "tki_fv51_moe_gu_wmma")?,
                tki_fv51_moe_dn_wmma: dlsym_fn(lib, "tki_fv51_moe_dn_wmma")?,
                tki_fv51_lmhead_t3_mask: dlsym_fn(lib, "tki_fv51_lmhead_t3_mask")?,
                tki_f32_to_f16: dlsym_fn(lib, "tki_f32_to_f16")?,
                tki_feag_fuse_taps: dlsym_fn(lib, "tki_feag_fuse_taps")?,
                tki_feag_step_input: dlsym_fn(lib, "tki_feag_step_input")?,
                tki_feag_attn_step: dlsym_fn(lib, "tki_feag_attn_step")?,
                tki_feag_shortlist_top1: dlsym_fn(lib, "tki_feag_shortlist_top1")?,
                tki_fv51_nf4_gemm_f16_cols: dlsym_fn(lib, "tki_fv51_nf4_gemm_f16_cols")?,
                tki_fv51_moe_gu_wmma_masked: dlsym_fn(lib, "tki_fv51_moe_gu_wmma_masked")?,
                tki_fv51_moe_dn_wmma_masked: dlsym_fn(lib, "tki_fv51_moe_dn_wmma_masked")?,
                tki_fv51_npu_create: dlsym_fn(lib, "tki_fv51_npu_create")?,
                tki_fv51_npu_destroy: dlsym_fn(lib, "tki_fv51_npu_destroy")?,
                tki_fv51_npu_healthy: dlsym_fn(lib, "tki_fv51_npu_healthy")?,
                tki_fv51_npu_has_shape: dlsym_fn(lib, "tki_fv51_npu_has_shape")?,
                tki_fv51_npu_get_stats: dlsym_fn(lib, "tki_fv51_npu_get_stats")?,
                tki_fv51_npu_encode_nf4_slices: dlsym_fn(lib, "tki_fv51_npu_encode_nf4_slices")?,
                tki_fv51_npu_submit_f16: dlsym_fn(lib, "tki_fv51_npu_submit_f16")?,
                tki_fv51_npu_finish_f32: dlsym_fn(lib, "tki_fv51_npu_finish_f32")?,
                tki_fv51_npu_moe_stream_launch: dlsym_fn(lib, "tki_fv51_npu_moe_stream_launch")?,
                tki_fv51_npu_moe_stream_join: dlsym_fn(lib, "tki_fv51_npu_moe_stream_join")?,
            })
        }
    }
}

pub fn check_tki(rc: c_int, op: &str) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(CoreError::InvalidArgument {
            reason: format!("inkling2 kernel {op} failed with HIP error {rc}"),
        })
    }
}
