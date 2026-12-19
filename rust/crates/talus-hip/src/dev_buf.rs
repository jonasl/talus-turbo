//! Untyped RAII device memory buffer shared across model engines and disk staging.
//!
//! Consolidates the previously duplicated `DevBuf` wrappers from `gemma4/engine.rs`,
//! `nemochonk/ffi.rs`, and `talus-state/src/q36_disk.rs`.

use std::ffi::c_void;
use std::ptr;

use hip_sys::{hipFree, hipMalloc, hipMemset};
use talus_core_api::{CoreError, Result};

/// Single-owner untyped GPU buffer allocated via `hipMalloc` and freed on drop.
///
/// An empty stub (`DevBuf::empty()`) holds a null pointer and zero bytes so lazy
/// session pools can store placeholders without allocating device memory.
pub struct DevBuf {
    ptr: *mut c_void,
    bytes: usize,
}

// SAFETY: single-owner device allocation; callers synchronize GPU stream access.
unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    /// Returns an unallocated zero-byte stub.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            ptr: ptr::null_mut(),
            bytes: 0,
        }
    }

    /// True if this buffer is an empty stub (null pointer or zero byte length).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ptr.is_null() || self.bytes == 0
    }

    /// Allocates `bytes` bytes of device memory (`hipMalloc(bytes.max(1))`).
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut p: *mut c_void = ptr::null_mut();
        let sz = bytes.max(1);
        // SAFETY: allocates a fresh device buffer of `sz` bytes.
        let err = unsafe { hipMalloc(&mut p, sz) };
        if !err.is_success() {
            return Err(CoreError::HipError {
                code: err.code(),
                message: format!("hipMalloc({sz}): {}", hip_sys::error_string(err)),
            });
        }
        Ok(Self { ptr: p, bytes })
    }

    /// Allocates `bytes` bytes of device memory and zeroes them via `hipMemset`.
    pub fn alloc_zeroed(bytes: usize) -> Result<Self> {
        let buf = Self::alloc(bytes)?;
        if bytes > 0 {
            // SAFETY: `buf.ptr` is valid for at least `bytes` bytes.
            let err = unsafe { hipMemset(buf.ptr, 0, bytes) };
            if !err.is_success() {
                return Err(CoreError::HipError {
                    code: err.code(),
                    message: format!("hipMemset({bytes}): {}", hip_sys::error_string(err)),
                });
            }
        }
        Ok(buf)
    }

    /// Allocates `bytes` bytes, returning `None` on failure (convenience for staging paths).
    pub fn try_alloc(bytes: usize) -> Option<Self> {
        Self::alloc(bytes).ok()
    }

    /// Raw const device pointer (`null` when empty).
    #[inline]
    pub const fn as_ptr(&self) -> *const c_void {
        self.ptr
    }

    /// Raw mutable device pointer (`null` when empty).
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Raw pointer cast to `*const f32`.
    #[inline]
    pub const fn as_f32(&self) -> *const f32 {
        self.ptr as *const f32
    }

    /// Raw pointer cast to `*mut f32`.
    #[inline]
    pub fn as_mut_f32(&self) -> *mut f32 {
        self.ptr as *mut f32
    }

    /// Raw pointer cast to `*const i32`.
    #[inline]
    pub const fn as_i32(&self) -> *const i32 {
        self.ptr as *const i32
    }

    /// Raw pointer cast to `*mut i32`.
    #[inline]
    pub fn as_mut_i32(&self) -> *mut i32 {
        self.ptr as *mut i32
    }

    /// Raw pointer cast to `*mut u8`.
    #[inline]
    pub fn as_mut_u8(&self) -> *mut u8 {
        self.ptr as *mut u8
    }

    /// Logical byte size requested at allocation time.
    #[inline]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Pointer offset by `elems` `f32` elements (matching `gemma4::DevBuf::off`).
    ///
    /// # Safety
    /// Caller must ensure `elems * size_of::<f32>() <= self.bytes`.
    #[inline]
    pub unsafe fn offset_f32(&self, elems: usize) -> *mut c_void {
        (self.ptr as *mut f32).add(elems) as *mut c_void
    }

    /// Reads the buffer as a host-visible `&[f32]` slice (unified memory only).
    ///
    /// # Safety
    /// Valid only on unified/host-visible device memory with no concurrent GPU writes.
    #[inline]
    pub unsafe fn as_f32_slice(&self) -> &[f32] {
        let len = self.bytes / std::mem::size_of::<f32>();
        if len == 0 || self.ptr.is_null() {
            &[]
        } else {
            std::slice::from_raw_parts(self.ptr as *const f32, len)
        }
    }
}

impl Default for DevBuf {
    fn default() -> Self {
        Self::empty()
    }
}

impl std::fmt::Debug for DevBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DevBuf")
            .field("ptr", &self.ptr)
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: pointer was allocated by `hipMalloc` and has not been freed yet.
            unsafe {
                let _ = hipFree(self.ptr);
            }
            self.ptr = ptr::null_mut();
            self.bytes = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_stub_is_null_and_safe_to_drop() {
        let b = DevBuf::empty();
        assert!(b.is_empty());
        assert_eq!(b.bytes(), 0);
        assert!(b.as_ptr().is_null());
        assert!(b.as_f32().is_null());
        assert!(b.as_i32().is_null());
        // SAFETY: empty stub returns an empty slice without dereferencing null.
        assert_eq!(unsafe { b.as_f32_slice() }, &[]);
    }

    #[test]
    fn alloc_and_zeroed_roundtrip_on_sim_or_gpu() {
        let b = DevBuf::alloc_zeroed(64).expect("alloc_zeroed(64)");
        assert!(!b.is_empty());
        assert_eq!(b.bytes(), 64);
        assert!(!b.as_ptr().is_null());
        drop(b);
    }
}
