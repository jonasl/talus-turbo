//! Safe Rust wrapper for the Talus XDNA2 NPU C ABI (`include/talus_npu.h`).

use core::ffi::{c_char, c_void};
use std::ffi::{CStr, CString};
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use talus_core_api::{CoreError, Result};
use talus_kernels_sys::LibTalusKernels;

#[repr(C)]
pub struct talus_npu_ctx {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TalusNpuConfigRaw {
    pub xclbin_path: *const c_char,
    pub insts_path: *const c_char,
    pub tokens: u32,
    pub k: u32,
    pub n: u32,
    pub timeout_ms: u32,
    pub isolate: i32,
    pub keepalive: i32,
    pub allow_unheld_fclk: i32,
    pub kernel_name: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TalusNpuStats {
    pub submits: u64,
    pub waits: u64,
    pub slices_run: u64,
    pub encode_us_total: f64,
    pub npu_wait_us_total: f64,
    pub host_wait_us_total: f64,
    pub copy_us_total: f64,
}

/// Configuration for creating a [`NpuContext`].
#[derive(Debug, Clone)]
pub struct NpuConfig {
    pub xclbin_path: String,
    pub insts_path: String,
    pub tokens: u32,
    pub k: u32,
    pub n: u32,
    pub timeout_ms: u32,
    pub isolate: bool,
    pub keepalive: bool,
    pub allow_unheld_fclk: bool,
    pub kernel_name: Option<String>,
}

impl NpuConfig {
    pub fn new(xclbin_path: impl Into<String>, insts_path: impl Into<String>) -> Self {
        Self {
            xclbin_path: xclbin_path.into(),
            insts_path: insts_path.into(),
            tokens: 4096,
            k: 2560,
            n: 1024,
            timeout_ms: 8000,
            isolate: false,
            keepalive: true,
            allow_unheld_fclk: true,
            kernel_name: None,
        }
    }
}

#[derive(Clone, Copy)]
pub struct NpuFns {
    pub config_default: unsafe extern "C" fn(*mut TalusNpuConfigRaw),
    pub create: unsafe extern "C" fn(
        *const TalusNpuConfigRaw,
        *mut *mut talus_npu_ctx,
        *mut c_char,
        usize,
    ) -> i32,
    pub destroy: unsafe extern "C" fn(*mut talus_npu_ctx),
    pub healthy: unsafe extern "C" fn(*const talus_npu_ctx) -> i32,
    pub try_recover: Option<unsafe extern "C" fn(*mut talus_npu_ctx) -> i32>,
    pub tokens: unsafe extern "C" fn(*const talus_npu_ctx) -> u32,
    pub k: unsafe extern "C" fn(*const talus_npu_ctx) -> u32,
    pub n: unsafe extern "C" fn(*const talus_npu_ctx) -> u32,
    pub a_bytes: unsafe extern "C" fn(*const talus_npu_ctx) -> usize,
    pub b_bytes: unsafe extern "C" fn(*const talus_npu_ctx) -> usize,
    pub c_bytes: unsafe extern "C" fn(*const talus_npu_ctx) -> usize,
    pub alloc_buffer: unsafe extern "C" fn(*mut talus_npu_ctx, usize, *mut c_char, usize) -> i32,
    pub host_ptr: unsafe extern "C" fn(*const talus_npu_ctx, i32) -> *mut c_void,
    pub device_ptr: unsafe extern "C" fn(*const talus_npu_ctx, i32) -> *mut c_void,
    pub staged_ptr: unsafe extern "C" fn(*const talus_npu_ctx, i32) -> *mut c_void,
    pub finalize_weights: unsafe extern "C" fn(*mut talus_npu_ctx, i32),
    pub stage_stream: unsafe extern "C" fn(*const talus_npu_ctx) -> *mut c_void,
    pub submit: unsafe extern "C" fn(
        *mut talus_npu_ctx,
        *mut c_void,
        i32,
        *const i32,
        *const i32,
        i32,
    ) -> i32,
    pub register_kernel: unsafe extern "C" fn(
        *mut talus_npu_ctx,
        *const c_char,
        *const c_char,
        u32,
        u32,
        u32,
        *mut c_char,
        usize,
    ) -> i32,
    pub find_kernel: unsafe extern "C" fn(*const talus_npu_ctx, u32, u32, u32) -> i32,
    pub submit_kernel: unsafe extern "C" fn(
        *mut talus_npu_ctx,
        i32,
        *mut c_void,
        i32,
        *const i32,
        *const i32,
        i32,
    ) -> i32,
    pub wait: unsafe extern "C" fn(*mut talus_npu_ctx, *mut c_void) -> i32,
    pub get_stats: unsafe extern "C" fn(*const talus_npu_ctx, *mut TalusNpuStats),
    pub check_env_safety: unsafe extern "C" fn(*mut c_char, usize) -> i32,
    pub encode_activations_f16:
        unsafe extern "C" fn(*const u16, usize, u32, u32, u32, u32, u32, *mut c_void, *mut c_void),
    pub encode_activations_bf16:
        unsafe extern "C" fn(*const u16, usize, u32, u32, u32, u32, u32, *mut c_void, *mut c_void),
    pub encode_weights_q8: unsafe extern "C" fn(
        *const c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut c_void,
    ),
    pub encode_weights_q8_pair: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut c_void,
    ),
    pub encode_weights_f16: unsafe extern "C" fn(
        *const u16,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut c_void,
    ),
    pub encode_weights_bf16: unsafe extern "C" fn(
        *const u16,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut c_void,
    ),
    pub decode_output: unsafe extern "C" fn(
        *const c_void,
        *mut f32,
        u32,
        u32,
        u32,
        usize,
        u32,
        i32,
        u32,
        *mut c_void,
    ),
    pub swiglu: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *mut u16,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
    ),
    pub swiglu_packed:
        unsafe extern "C" fn(*const c_void, *mut u16, u32, u32, u32, u32, *mut c_void),
    pub f32_to_bf16: unsafe extern "C" fn(*const f32, *mut u16, i64, *mut c_void),
    pub f32_to_f16: unsafe extern "C" fn(*const f32, *mut u16, i64, *mut c_void),
    pub encode_weights_ggml: unsafe extern "C" fn(
        i32,
        *const c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut u16,
        *mut c_void,
    ) -> i32,
}

impl NpuFns {
    #[cfg(unix)]
    pub fn resolve(lib: &LibTalusKernels) -> Result<Self> {
        let map_err = |e: String| CoreError::CapabilityRefused {
            arch: "npu".to_string(),
            reason: e,
        };
        unsafe {
            Ok(Self {
                config_default: lib
                    .resolve_symbol("talus_npu_config_default")
                    .map_err(map_err)?,
                create: lib.resolve_symbol("talus_npu_create").map_err(map_err)?,
                destroy: lib.resolve_symbol("talus_npu_destroy").map_err(map_err)?,
                healthy: lib.resolve_symbol("talus_npu_healthy").map_err(map_err)?,
                try_recover: lib.resolve_symbol("talus_npu_try_recover").ok(),
                tokens: lib.resolve_symbol("talus_npu_tokens").map_err(map_err)?,
                k: lib.resolve_symbol("talus_npu_k").map_err(map_err)?,
                n: lib.resolve_symbol("talus_npu_n").map_err(map_err)?,
                a_bytes: lib.resolve_symbol("talus_npu_a_bytes").map_err(map_err)?,
                b_bytes: lib.resolve_symbol("talus_npu_b_bytes").map_err(map_err)?,
                c_bytes: lib.resolve_symbol("talus_npu_c_bytes").map_err(map_err)?,
                alloc_buffer: lib
                    .resolve_symbol("talus_npu_alloc_buffer")
                    .map_err(map_err)?,
                host_ptr: lib.resolve_symbol("talus_npu_host_ptr").map_err(map_err)?,
                device_ptr: lib
                    .resolve_symbol("talus_npu_device_ptr")
                    .map_err(map_err)?,
                staged_ptr: lib
                    .resolve_symbol("talus_npu_staged_ptr")
                    .map_err(map_err)?,
                finalize_weights: lib
                    .resolve_symbol("talus_npu_finalize_weights")
                    .map_err(map_err)?,
                stage_stream: lib
                    .resolve_symbol("talus_npu_stage_stream")
                    .map_err(map_err)?,
                submit: lib.resolve_symbol("talus_npu_submit").map_err(map_err)?,
                register_kernel: lib
                    .resolve_symbol("talus_npu_register_kernel")
                    .map_err(map_err)?,
                find_kernel: lib
                    .resolve_symbol("talus_npu_find_kernel")
                    .map_err(map_err)?,
                submit_kernel: lib
                    .resolve_symbol("talus_npu_submit_kernel")
                    .map_err(map_err)?,
                wait: lib.resolve_symbol("talus_npu_wait").map_err(map_err)?,
                get_stats: lib.resolve_symbol("talus_npu_get_stats").map_err(map_err)?,
                check_env_safety: lib
                    .resolve_symbol("talus_npu_check_env_safety")
                    .map_err(map_err)?,
                encode_activations_f16: lib
                    .resolve_symbol("talus_npu_encode_activations_f16")
                    .map_err(map_err)?,
                encode_activations_bf16: lib
                    .resolve_symbol("talus_npu_encode_activations_bf16")
                    .map_err(map_err)?,
                encode_weights_q8: lib
                    .resolve_symbol("talus_npu_encode_weights_q8")
                    .map_err(map_err)?,
                encode_weights_q8_pair: lib
                    .resolve_symbol("talus_npu_encode_weights_q8_pair")
                    .map_err(map_err)?,
                encode_weights_f16: lib
                    .resolve_symbol("talus_npu_encode_weights_f16")
                    .map_err(map_err)?,
                encode_weights_bf16: lib
                    .resolve_symbol("talus_npu_encode_weights_bf16")
                    .map_err(map_err)?,
                decode_output: lib
                    .resolve_symbol("talus_npu_decode_output")
                    .map_err(map_err)?,
                swiglu: lib.resolve_symbol("talus_npu_swiglu").map_err(map_err)?,
                swiglu_packed: lib
                    .resolve_symbol("talus_npu_swiglu_packed")
                    .map_err(map_err)?,
                f32_to_bf16: lib
                    .resolve_symbol("talus_npu_f32_to_bf16")
                    .map_err(map_err)?,
                f32_to_f16: lib
                    .resolve_symbol("talus_npu_f32_to_f16")
                    .map_err(map_err)?,
                encode_weights_ggml: lib
                    .resolve_symbol("talus_npu_encode_weights_ggml")
                    .map_err(map_err)?,
            })
        }
    }
}

/// Owned handle to a Talus XDNA2 NPU context.
pub struct NpuContext {
    fns: NpuFns,
    ctx: *mut talus_npu_ctx,
}

unsafe impl Send for NpuContext {}
unsafe impl Sync for NpuContext {}

impl NpuContext {
    pub fn check_env_safety(fns: &NpuFns) -> (bool, String) {
        let mut buf = [0 as c_char; 256];
        let safe = unsafe { (fns.check_env_safety)(buf.as_mut_ptr(), buf.len()) } != 0;
        let msg = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        (safe, msg)
    }

    pub fn create(fns: NpuFns, cfg: &NpuConfig) -> Result<Self> {
        let cx =
            CString::new(cfg.xclbin_path.as_str()).map_err(|e| CoreError::InvalidArgument {
                reason: e.to_string(),
            })?;
        let ci = CString::new(cfg.insts_path.as_str()).map_err(|e| CoreError::InvalidArgument {
            reason: e.to_string(),
        })?;
        let ck = cfg
            .kernel_name
            .as_deref()
            .map(|s| {
                CString::new(s).map_err(|e| CoreError::InvalidArgument {
                    reason: e.to_string(),
                })
            })
            .transpose()?;
        let mut raw = TalusNpuConfigRaw {
            xclbin_path: cx.as_ptr(),
            insts_path: ci.as_ptr(),
            tokens: cfg.tokens,
            k: cfg.k,
            n: cfg.n,
            timeout_ms: cfg.timeout_ms,
            isolate: i32::from(cfg.isolate),
            keepalive: i32::from(cfg.keepalive),
            allow_unheld_fclk: i32::from(cfg.allow_unheld_fclk),
            kernel_name: ck.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        };
        let mut ctx: *mut talus_npu_ctx = std::ptr::null_mut();
        let mut err = [0 as c_char; 512];
        let rc = unsafe { (fns.create)(&mut raw, &mut ctx, err.as_mut_ptr(), err.len()) };
        if rc != 0 || ctx.is_null() {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(CoreError::CapabilityRefused {
                arch: "xdna2".to_string(),
                reason: if msg.is_empty() {
                    format!("talus_npu_create failed with rc={rc}")
                } else {
                    msg
                },
            });
        }
        Ok(Self { fns, ctx })
    }

    pub fn healthy(&self) -> bool {
        unsafe { (self.fns.healthy)(self.ctx) != 0 }
    }

    pub fn try_recover(&mut self) -> bool {
        match self.fns.try_recover {
            Some(f) => unsafe { f(self.ctx) != 0 },
            None => self.healthy(),
        }
    }

    pub fn shape(&self) -> (u32, u32, u32) {
        unsafe {
            (
                (self.fns.tokens)(self.ctx),
                (self.fns.k)(self.ctx),
                (self.fns.n)(self.ctx),
            )
        }
    }

    pub fn buffer_sizes(&self) -> (usize, usize, usize) {
        unsafe {
            (
                (self.fns.a_bytes)(self.ctx),
                (self.fns.b_bytes)(self.ctx),
                (self.fns.c_bytes)(self.ctx),
            )
        }
    }

    pub fn alloc_buffer(&self, bytes: usize) -> Result<i32> {
        let mut err = [0 as c_char; 256];
        let id = unsafe { (self.fns.alloc_buffer)(self.ctx, bytes, err.as_mut_ptr(), err.len()) };
        if id < 0 {
            let _msg = unsafe { CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(CoreError::OutOfMemory {
                requested_bytes: bytes as u64,
                available_bytes: 0,
            });
        }
        Ok(id)
    }

    pub fn host_ptr(&self, buf_id: i32) -> *mut c_void {
        unsafe { (self.fns.host_ptr)(self.ctx, buf_id) }
    }

    pub fn device_ptr(&self, buf_id: i32) -> *mut c_void {
        unsafe { (self.fns.device_ptr)(self.ctx, buf_id) }
    }

    pub fn staged_ptr(&self, buf_id: i32) -> *mut c_void {
        unsafe { (self.fns.staged_ptr)(self.ctx, buf_id) }
    }

    pub fn finalize_weights(&self, buf_id: i32) {
        unsafe { (self.fns.finalize_weights)(self.ctx, buf_id) };
    }

    pub fn stage_stream(&self) -> *mut c_void {
        unsafe { (self.fns.stage_stream)(self.ctx) }
    }

    pub fn register_kernel(
        &self,
        kernel_name: &str,
        insts_path: &str,
        tokens: u32,
        k: u32,
        n: u32,
    ) -> Result<i32> {
        let ck = CString::new(kernel_name).map_err(|e| CoreError::InvalidArgument {
            reason: e.to_string(),
        })?;
        let ci = CString::new(insts_path).map_err(|e| CoreError::InvalidArgument {
            reason: e.to_string(),
        })?;
        let mut err = [0 as c_char; 256];
        let kid = unsafe {
            (self.fns.register_kernel)(
                self.ctx,
                ck.as_ptr(),
                ci.as_ptr(),
                tokens,
                k,
                n,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if kid < 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(CoreError::CapabilityRefused {
                arch: "xdna2".to_string(),
                reason: if msg.is_empty() {
                    format!("talus_npu_register_kernel failed for {kernel_name}")
                } else {
                    msg
                },
            });
        }
        Ok(kid)
    }

    pub fn find_kernel(&self, tokens: u32, k: u32, n: u32) -> Option<i32> {
        let kid = unsafe { (self.fns.find_kernel)(self.ctx, tokens, k, n) };
        (kid >= 0).then_some(kid)
    }

    /// # Safety
    /// `ready_stream`, if non-null, must be a valid `hipStream_t` handle.
    pub unsafe fn submit(
        &self,
        ready_stream: *mut c_void,
        a_id: i32,
        b_ids: &[i32],
        c_ids: &[i32],
    ) -> Result<()> {
        if b_ids.len() != c_ids.len() {
            return Err(CoreError::InvalidArgument {
                reason: "npu submit: b_ids and c_ids length mismatch".to_string(),
            });
        }
        let ok = unsafe {
            (self.fns.submit)(
                self.ctx,
                ready_stream,
                a_id,
                b_ids.as_ptr(),
                c_ids.as_ptr(),
                b_ids.len() as i32,
            )
        };
        if ok == 0 {
            return Err(CoreError::KernelError {
                code: -1,
                message: "talus_npu_submit failed".to_string(),
            });
        }
        Ok(())
    }

    /// # Safety
    /// `ready_stream`, if non-null, must be a valid `hipStream_t` handle.
    pub unsafe fn submit_kernel(
        &self,
        kernel_id: i32,
        ready_stream: *mut c_void,
        a_id: i32,
        b_ids: &[i32],
        c_ids: &[i32],
    ) -> Result<()> {
        if b_ids.len() != c_ids.len() {
            return Err(CoreError::InvalidArgument {
                reason: "npu submit_kernel: b_ids and c_ids length mismatch".to_string(),
            });
        }
        let ok = unsafe {
            (self.fns.submit_kernel)(
                self.ctx,
                kernel_id,
                ready_stream,
                a_id,
                b_ids.as_ptr(),
                c_ids.as_ptr(),
                b_ids.len() as i32,
            )
        };
        if ok == 0 {
            return Err(CoreError::KernelError {
                code: -1,
                message: "talus_npu_submit_kernel failed".to_string(),
            });
        }
        Ok(())
    }

    /// # Safety
    /// `consumer_stream`, if non-null, must be a valid `hipStream_t` handle.
    pub unsafe fn wait(&self, consumer_stream: *mut c_void) -> Result<()> {
        let ok = unsafe { (self.fns.wait)(self.ctx, consumer_stream) };
        if ok == 0 {
            return Err(CoreError::KernelError {
                code: -1,
                message: "talus_npu_wait failed".to_string(),
            });
        }
        Ok(())
    }

    pub fn stats(&self) -> TalusNpuStats {
        let mut s = TalusNpuStats::default();
        unsafe { (self.fns.get_stats)(self.ctx, &mut s) };
        s
    }

    pub fn fns(&self) -> &NpuFns {
        &self.fns
    }

    /// # Safety
    /// Device pointers (`x_f16`, `dst_dev`) and `hip_stream` must be valid on the active HIP device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_activations_f16(
        &self,
        x_f16: *const u16,
        ldx: usize,
        tokens: u32,
        valid_tokens: u32,
        k_slice: u32,
        k_offset: u32,
        k_valid: u32,
        dst_dev: *mut c_void,
        hip_stream: *mut c_void,
    ) {
        (self.fns.encode_activations_f16)(
            x_f16,
            ldx,
            tokens,
            valid_tokens,
            k_slice,
            k_offset,
            k_valid,
            dst_dev,
            hip_stream,
        );
    }

    /// # Safety
    /// Device pointers (`x_bf16`, `dst_dev`) and `hip_stream` must be valid on the active HIP device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_activations_bf16(
        &self,
        x_bf16: *const u16,
        ldx: usize,
        tokens: u32,
        valid_tokens: u32,
        k_slice: u32,
        k_offset: u32,
        k_valid: u32,
        dst_dev: *mut c_void,
        hip_stream: *mut c_void,
    ) {
        (self.fns.encode_activations_bf16)(
            x_bf16,
            ldx,
            tokens,
            valid_tokens,
            k_slice,
            k_offset,
            k_valid,
            dst_dev,
            hip_stream,
        );
    }

    /// # Safety
    /// Device pointers (`src_dev`, `out_dev`) and `hip_stream` must be valid on the active HIP device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_output(
        &self,
        src_dev: *const c_void,
        out_dev: *mut f32,
        tokens: u32,
        valid_tokens: u32,
        cols: u32,
        out_pitch: usize,
        col0: u32,
        accumulate: bool,
        valid_cols: u32,
        hip_stream: *mut c_void,
    ) {
        (self.fns.decode_output)(
            src_dev,
            out_dev,
            tokens,
            valid_tokens,
            cols,
            out_pitch,
            col0,
            i32::from(accumulate),
            valid_cols,
            hip_stream,
        );
    }

    /// # Safety
    /// Device pointers (`x_f32`, `y_bf16`) and `hip_stream` must be valid on the active HIP device.
    pub unsafe fn f32_to_bf16(
        &self,
        x_f32: *const f32,
        y_bf16: *mut u16,
        n: i64,
        hip_stream: *mut c_void,
    ) {
        (self.fns.f32_to_bf16)(x_f32, y_bf16, n, hip_stream);
    }

    /// # Safety
    /// Device pointers (`x_f32`, `y_f16`) and `hip_stream` must be valid on the active HIP device.
    pub unsafe fn f32_to_f16(
        &self,
        x_f32: *const f32,
        y_f16: *mut u16,
        n: i64,
        hip_stream: *mut c_void,
    ) {
        (self.fns.f32_to_f16)(x_f32, y_f16, n, hip_stream);
    }

    /// # Safety
    /// `w_src`, `dst_dev`, `w_scratch_f16`, and `hip_stream` must be valid HIP device pointers/streams.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_weights_ggml(
        &self,
        ggml_type: i32,
        w_src: *const c_void,
        k_total: u32,
        row0: u32,
        cols: u32,
        valid_cols: u32,
        k_slice: u32,
        k_offset: u32,
        k_valid: u32,
        dst_dev: *mut c_void,
        w_scratch_f16: *mut u16,
        hip_stream: *mut c_void,
    ) -> Result<()> {
        let rc = (self.fns.encode_weights_ggml)(
            ggml_type,
            w_src,
            k_total,
            row0,
            cols,
            valid_cols,
            k_slice,
            k_offset,
            k_valid,
            dst_dev,
            w_scratch_f16,
            hip_stream,
        );
        if rc != 0 {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "talus_npu_encode_weights_ggml unsupported ggml_type={ggml_type} or null scratch"
                ),
            });
        }
        Ok(())
    }

    pub fn raw(&self) -> *mut talus_npu_ctx {
        self.ctx
    }
}

impl Drop for NpuContext {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { (self.fns.destroy)(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

/// Compute `v8bfp16ebs8` byte size for `rows * cols` elements (`cols % 8 == 0`).
pub const fn v8bfp16ebs8_bytes(rows: usize, cols: usize) -> usize {
    (rows * cols / 8) * 9
}

/// Resolve NPU `.xclbin` and default `4096x2560x1024` instruction paths from `dir`,
/// preferring multi-kernel `talus_npu_aie2p.xclbin` + `insts_4096x2560x1024.bin`.
pub fn default_kernel_paths(dir: impl AsRef<Path>) -> (String, String) {
    let d = dir.as_ref();
    let multi_x = d.join("talus_npu_aie2p.xclbin");
    let multi_i = d.join("insts_4096x2560x1024.bin");
    if multi_x.exists() && multi_i.exists() {
        return (
            multi_x.to_string_lossy().into_owned(),
            multi_i.to_string_lossy().into_owned(),
        );
    }
    (
        d.join("final_4096x2560x1024_128x64x128.xclbin")
            .to_string_lossy()
            .into_owned(),
        d.join("insts_4096x2560x1024_128x64x128.txt")
            .to_string_lossy()
            .into_owned(),
    )
}

/// Resolve the instruction path for a multi-kernel `(tokens, k, n)` tile in `dir`.
pub fn multi_kernel_insts_path(dir: impl AsRef<Path>, tokens: u32, k: u32, n: u32) -> String {
    dir.as_ref()
        .join(format!("insts_{tokens}x{k}x{n}.bin"))
        .to_string_lossy()
        .into_owned()
}

/// RAII lease returned by [`NpuContentionGuard::try_acquire_chunk_lease`] that holds an
/// advisory non-blocking cross-process lock on the shared Talus NPU lock file for the duration
/// of a single prefill chunk. Automatically released on drop (and by the OS on process exit).
#[derive(Debug)]
pub struct NpuChunkLease {
    lock_file: Option<File>,
}

impl Drop for NpuChunkLease {
    fn drop(&mut self) {
        if let Some(ref f) = self.lock_file {
            let _ = f.unlock();
        }
    }
}

fn default_npu_lock_path() -> PathBuf {
    if let Ok(p) = std::env::var("TALUS_NPU_LOCK_FILE") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    // Use a single fixed path rather than $XDG_RUNTIME_DIR so systemd services (which often omit
    // XDG_RUNTIME_DIR) and interactive tmux/CLI sessions always arbitrate on the same lock file.
    PathBuf::from("/tmp/talus-npu.lock")
}

/// Reads `/sys/class/accel/accel0/device/power/runtime_usage` (`amdxdna_cmd_submit` increments
/// this via `amdxdna_pm_resume_get` while any command is in flight across all users/processes).
fn accel0_runtime_usage() -> u32 {
    std::fs::read_to_string("/sys/class/accel/accel0/device/power/runtime_usage")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0)
}

/// Zero-overhead XDNA2 NPU contention auto-backoff guard shared across all pure-Rust engines
/// (`inkling2`, `nemochonk`, and `npu_prefill` serving `qwen4exp`/`qwen35`/`glm`).
///
/// Combines three cooperative sidecar mechanisms:
/// 1. Non-blocking cross-process `flock` per prefill chunk (`TALUS_NPU_LOCK=0` to disable) so
///    co-resident Talus instances never fight for the NPU on overlapping chunks.
/// 2. Proactive external-tenant check via `/sys/class/accel/accel0/device/power/runtime_usage`
///    (`TALUS_NPU_EXTERNAL_CHECK=0` to disable) so active non-Talus tenants (e.g. FastFlowLM)
///    are yielded to before submitting a colliding command.
/// 3. Monotonic `(slices_run, npu_wait_us_total)` latency tracking plus explicit
///    [`Self::trip_cooldown`] on mid-chunk errors.
///
/// Environment overrides:
/// - `TALUS_NPU_CONTENTION_GUARD=0`: disable auto-backoff.
/// - `TALUS_NPU_CONTENTION_US`: override latency threshold in microseconds per slice.
/// - `TALUS_NPU_CONTENTION_COOLDOWN_S`: override cooldown duration in seconds (default `15`).
/// - `TALUS_NPU_EXTERNAL_COOLDOWN_S`: override external-busy cooldown in seconds (default `5`).
/// - `TALUS_NPU_LOCK=0`: disable cross-process Talus chunk flock arbitration.
/// - `TALUS_NPU_LOCK_FILE`: override shared lock file path.
/// - `TALUS_NPU_EXTERNAL_CHECK=0`: disable `accel0` `runtime_usage` external-tenant check.
#[derive(Debug, Clone)]
pub struct NpuContentionGuard {
    enabled: bool,
    tag: &'static str,
    threshold_us_per_slice: u64,
    min_slices_sample: u64,
    cooldown: Duration,
    external_cooldown: Duration,
    lock_enabled: bool,
    lock_path: PathBuf,
    external_check: bool,
    last_slices: u64,
    last_npu_wait_us: u64,
    cooldown_until: Option<Instant>,
    last_own_chunk_end: Option<Instant>,
}

impl NpuContentionGuard {
    /// Construct a guard with engine-appropriate defaults, honoring `TALUS_NPU_CONTENTION_*` env vars.
    pub fn from_env(
        tag: &'static str,
        default_threshold_us_per_slice: u64,
        min_slices_sample: u64,
    ) -> Self {
        let env_bool = |name: &str, default: bool| -> bool {
            std::env::var(name)
                .ok()
                .map(|v| {
                    !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false"))
                })
                .unwrap_or(default)
        };
        let enabled = env_bool("TALUS_NPU_CONTENTION_GUARD", true);
        let threshold_us_per_slice = std::env::var("TALUS_NPU_CONTENTION_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(default_threshold_us_per_slice);
        let cooldown_s = std::env::var("TALUS_NPU_CONTENTION_COOLDOWN_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(15);
        let external_cooldown_s = std::env::var("TALUS_NPU_EXTERNAL_COOLDOWN_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(5);
        let mut g = Self::new(
            tag,
            enabled,
            threshold_us_per_slice,
            min_slices_sample.max(1),
            Duration::from_secs(cooldown_s),
        );
        g.external_cooldown = Duration::from_secs(external_cooldown_s);
        g.lock_enabled = env_bool("TALUS_NPU_LOCK", true);
        g.lock_path = default_npu_lock_path();
        g.external_check = env_bool("TALUS_NPU_EXTERNAL_CHECK", true);
        g
    }

    /// Construct a guard with explicit parameters (useful for tests).
    pub fn new(
        tag: &'static str,
        enabled: bool,
        threshold_us_per_slice: u64,
        min_slices_sample: u64,
        cooldown: Duration,
    ) -> Self {
        Self {
            enabled,
            tag,
            threshold_us_per_slice: threshold_us_per_slice.max(1),
            min_slices_sample: min_slices_sample.max(1),
            cooldown,
            external_cooldown: Duration::from_secs(5),
            lock_enabled: false,
            lock_path: PathBuf::new(),
            external_check: false,
            last_slices: 0,
            last_npu_wait_us: 0,
            cooldown_until: None,
            last_own_chunk_end: None,
        }
    }

    /// Returns `true` if NPU submission is currently allowed (not in a contention cooldown).
    #[inline]
    pub fn allow(&self) -> bool {
        self.allow_at(Instant::now())
    }

    /// Time-parameterized variant of [`Self::allow`] for deterministic testing.
    #[inline]
    pub fn allow_at(&self, now: Instant) -> bool {
        if !self.enabled {
            return true;
        }
        self.cooldown_until.is_none_or(|until| now >= until)
    }

    /// Immediately enter cooldown (e.g. after a mid-chunk NPU timeout/error) so subsequent chunks
    /// stay cleanly on GPU until the cooldown expires.
    pub fn trip_cooldown(&mut self, reason: &str) {
        self.trip_cooldown_for(self.cooldown, reason, Instant::now());
    }

    fn trip_cooldown_for(&mut self, dur: Duration, reason: &str, now: Instant) {
        if !self.enabled {
            return;
        }
        let was_allowed = self.allow_at(now);
        let target = now + dur;
        self.cooldown_until = Some(match self.cooldown_until {
            Some(prev) if prev > target => prev,
            _ => target,
        });
        if was_allowed {
            eprintln!(
                "{}: {reason}; yielding NPU to GPU for {}s",
                self.tag,
                dur.as_secs(),
            );
        }
    }

    /// Record completion of an owned NPU chunk so brief kernel `free_job` PM release latency
    /// immediately after our own chunk is not mistaken for an external tenant.
    pub fn mark_chunk_done(&mut self) {
        self.last_own_chunk_end = Some(Instant::now());
    }

    /// Attempt to claim exclusive sidecar access to the NPU for one prefill chunk.
    ///
    /// Returns `None` (without blocking) if the guard is in cooldown, another Talus instance holds
    /// the chunk lock, or an external process (e.g. FastFlowLM) currently has in-flight work on
    /// `/dev/accel/accel0`.
    pub fn try_acquire_chunk_lease(&mut self) -> Option<NpuChunkLease> {
        let now = Instant::now();
        if !self.allow_at(now) {
            return None;
        }
        let lock_file = if self.lock_enabled && !self.lock_path.as_os_str().is_empty() {
            match OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(&self.lock_path)
            {
                Ok(f) => match f.try_lock() {
                    Ok(()) => Some(f),
                    Err(std::fs::TryLockError::WouldBlock) => return None,
                    Err(_) => None,
                },
                Err(_) => None,
            }
        } else {
            None
        };

        if self.external_check {
            let mut usage = accel0_runtime_usage();
            if usage > 0 {
                // If our own chunk just ended (< 50 ms ago), allow drm_sched's async free_job
                // (`amdxdna_sched_job_cleanup`) up to 1 ms to drop runtime_usage before treating
                // it as an external tenant.
                if self
                    .last_own_chunk_end
                    .is_some_and(|t| now.saturating_duration_since(t) < Duration::from_millis(50))
                {
                    std::thread::sleep(Duration::from_millis(1));
                    usage = accel0_runtime_usage();
                }
                if usage > 0 {
                    if let Some(ref f) = lock_file {
                        let _ = f.unlock();
                    }
                    self.trip_cooldown_for(
                        self.external_cooldown,
                        "external NPU tenant active on accel0",
                        Instant::now(),
                    );
                    return None;
                }
            }
        }

        Some(NpuChunkLease { lock_file })
    }

    /// Sample monotonic `(slices_run, npu_wait_us_total)` counters. Returns `Some(us_per_slice)`
    /// if a new contention cooldown was just triggered.
    pub fn observe(&mut self, slices_run: u64, npu_wait_us_total: u64) -> Option<u64> {
        let triggered = self.observe_at(slices_run, npu_wait_us_total, Instant::now());
        if let Some(us) = triggered {
            eprintln!(
                "{}: contention detected ({us} us/slice > {} us/slice); yielding NPU to GPU for {}s",
                self.tag,
                self.threshold_us_per_slice,
                self.cooldown.as_secs(),
            );
        }
        triggered
    }

    /// Time-parameterized variant of [`Self::observe`] (quiet, for unit testing).
    pub fn observe_at(
        &mut self,
        slices_run: u64,
        npu_wait_us_total: u64,
        now: Instant,
    ) -> Option<u64> {
        if !self.enabled {
            return None;
        }
        let ds = slices_run.saturating_sub(self.last_slices);
        if ds < self.min_slices_sample {
            return None;
        }
        let du = npu_wait_us_total.saturating_sub(self.last_npu_wait_us);
        self.last_slices = slices_run;
        self.last_npu_wait_us = npu_wait_us_total;
        let us_per_slice = du / ds;
        if us_per_slice > self.threshold_us_per_slice {
            self.cooldown_until = Some(now + self.cooldown);
            Some(us_per_slice)
        } else {
            self.cooldown_until = None;
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contention_guard_triggers_yields_and_recovers() {
        let t0 = Instant::now();
        let mut g = NpuContentionGuard::new("test-npu", true, 2500, 16, Duration::from_secs(15));
        assert!(g.allow_at(t0));

        // Too few slices (< 16): does not advance baseline or trigger.
        assert_eq!(g.observe_at(8, 80_000, t0), None);
        assert!(g.allow_at(t0));

        // Healthy window: 32 slices @ 400 us/slice -> stays open.
        assert_eq!(g.observe_at(32, 12_800, t0), None);
        assert!(g.allow_at(t0));

        // Contended window: +32 slices @ 4000 us/slice -> enters 15s cooldown.
        assert_eq!(g.observe_at(64, 12_800 + 128_000, t0), Some(4000));
        assert!(!g.allow_at(t0 + Duration::from_secs(5)));
        assert!(!g.allow_at(t0 + Duration::from_secs(14)));

        // After 15s cooldown expires -> allows re-probe and clears cooldown when healthy.
        let t1 = t0 + Duration::from_secs(15);
        assert!(g.allow_at(t1));
        assert_eq!(g.observe_at(96, 12_800 + 128_000 + 9_600, t1), None);
        assert!(g.allow_at(t1));

        // Disabled guard never blocks.
        let mut off = NpuContentionGuard::new("off", false, 100, 1, Duration::from_secs(15));
        assert_eq!(off.observe_at(64, 1_000_000, t0), None);
        assert!(off.allow_at(t0));
    }

    #[test]
    fn chunk_lease_arbitrates_nonblocking_and_respects_trip_cooldown() {
        let path = std::env::temp_dir().join(format!("talus-npu-test-{}.lock", std::process::id()));
        let mut g1 = NpuContentionGuard::new("g1", true, 5000, 16, Duration::from_secs(15));
        g1.lock_enabled = true;
        g1.lock_path = path.clone();
        let mut g2 = NpuContentionGuard::new("g2", true, 5000, 16, Duration::from_secs(15));
        g2.lock_enabled = true;
        g2.lock_path = path.clone();

        let lease1 = g1.try_acquire_chunk_lease();
        assert!(lease1.is_some(), "first acquirer should obtain lease");
        assert!(
            g2.try_acquire_chunk_lease().is_none(),
            "second acquirer must immediately yield while first holds lease"
        );
        drop(lease1);

        let lease2 = g2.try_acquire_chunk_lease();
        assert!(
            lease2.is_some(),
            "second acquirer should succeed after first releases lease"
        );
        drop(lease2);

        g1.trip_cooldown("simulated timeout");
        assert!(
            g1.try_acquire_chunk_lease().is_none(),
            "guard in cooldown must not acquire chunk lease"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn v8bfp16ebs8_byte_counts_match_4096x2560x1024() {
        assert_eq!(v8bfp16ebs8_bytes(4096, 2560), 11_796_480);
        assert_eq!(v8bfp16ebs8_bytes(2560, 1024), 2_949_120);
        assert_eq!(v8bfp16ebs8_bytes(4096, 1024), 4_718_592);
    }

    #[test]
    fn npu_config_defaults() {
        let cfg = NpuConfig::new("/tmp/a.xclbin", "/tmp/i.txt");
        assert_eq!(cfg.tokens, 4096);
        assert_eq!(cfg.k, 2560);
        assert_eq!(cfg.n, 1024);
        assert_eq!(cfg.timeout_ms, 8000);
        assert!(!cfg.isolate);
        assert!(cfg.keepalive);
        assert!(cfg.allow_unheld_fclk);
        assert!(cfg.kernel_name.is_none());
    }

    #[test]
    fn c_abi_struct_sizes_match_c_header() {
        assert_eq!(
            std::mem::size_of::<TalusNpuStats>(),
            3 * std::mem::size_of::<u64>() + 4 * std::mem::size_of::<f64>()
        );
        assert_eq!(
            std::mem::size_of::<TalusNpuConfigRaw>(),
            3 * std::mem::size_of::<*const c_char>() + 4 * 4 + 3 * 4 + 4
        );
    }

    #[test]
    fn resolve_npu_symbols_if_lib_present() {
        let candidates = [
            "build/libtalus_kernels.so",
            "../../../build/libtalus_kernels.so",
        ];
        let Some(so) = candidates.iter().find(|p| Path::new(p).exists()) else {
            return;
        };
        let lib = LibTalusKernels::load(so).expect("load libtalus_kernels.so");
        let fns = NpuFns::resolve(&lib).expect("resolve talus_npu_* symbols");
        let (_safe, diag) = NpuContext::check_env_safety(&fns);
        assert!(!diag.is_empty());
    }
}
