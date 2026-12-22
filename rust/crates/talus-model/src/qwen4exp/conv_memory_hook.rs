//! C ABI hook exposing `qwen4exp::conv_state::memory::sample_host_memory` to the
//! remaining C++ engine shim.  Host RAM/cgroup/cap admission checks in `generate.cpp`
//! (`batch > 0`, `BgParker`, and the legacy conversation paths) execute in Rust.

use std::ffi::{c_char, c_void, CString};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::qwen4exp::conv_state::memory::{sample_host_memory, MemorySource};

static MEMORY_LIMIT_BYTES: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct TkHostMemReading {
    pub available: u64,
    pub source: i32,
    pub pad: i32,
    pub limit: u64,
    pub current: u64,
    pub credit: u64,
    pub mem_available: u64,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct TkConvMemoryHooks {
    pub sample_host_memory: unsafe extern "C" fn(u64, *mut TkHostMemReading) -> i32,
    pub set_memory_limit: unsafe extern "C" fn(u64),
    pub memory_limit: unsafe extern "C" fn() -> u64,
}

unsafe extern "C" fn hook_sample_host_memory(
    explicit_limit: u64,
    out: *mut TkHostMemReading,
) -> i32 {
    if out.is_null() {
        return 0;
    }
    let Some(r) = sample_host_memory(explicit_limit) else {
        return 0;
    };
    let source = match r.source {
        MemorySource::Meminfo => 0,
        MemorySource::Cgroup => 1,
        MemorySource::Flag => 2,
    };
    *out = TkHostMemReading {
        available: r.available,
        source,
        pad: 0,
        limit: r.limit,
        current: r.current,
        credit: r.credit,
        mem_available: r.mem_available,
    };
    1
}

unsafe extern "C" fn hook_set_memory_limit(bytes: u64) {
    MEMORY_LIMIT_BYTES.store(bytes, Ordering::Relaxed);
}

unsafe extern "C" fn hook_memory_limit() -> u64 {
    MEMORY_LIMIT_BYTES.load(Ordering::Relaxed)
}

/// Set the operator cap before the C++ engine shim is removed.  The shim also calls
/// this through its hook table, so both startup paths share the same value.
pub fn set_memory_limit_bytes(bytes: u64) {
    MEMORY_LIMIT_BYTES.store(bytes, Ordering::Relaxed);
}

const HOOKS: TkConvMemoryHooks = TkConvMemoryHooks {
    sample_host_memory: hook_sample_host_memory,
    set_memory_limit: hook_set_memory_limit,
    memory_limit: hook_memory_limit,
};

extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

/// Registers the Rust host-memory admission hook into `libtalus_kernels*.so` if exported.
pub fn install_conv_memory_hooks(dl_handle: *mut c_void) -> bool {
    if dl_handle.is_null() {
        return false;
    }
    let sym = CString::new("tk_conv_memory_register_hooks").unwrap();
    // SAFETY: dl_handle is the live RTLD_GLOBAL handle returned by dlopen.
    let ptr = unsafe { dlsym(dl_handle, sym.as_ptr()) };
    if ptr.is_null() {
        return false;
    }
    // SAFETY: matches `extern "C" void tk_conv_memory_register_hooks(const tk_conv_memory_hooks_t*)`.
    let register: unsafe extern "C" fn(*const TkConvMemoryHooks) =
        unsafe { std::mem::transmute(ptr) };
    unsafe { register(&HOOKS) };
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv_memory_hook_samples_host() {
        let mut reading = TkHostMemReading::default();
        // SAFETY: valid stack pointer.
        let ok = unsafe { (HOOKS.sample_host_memory)(0, &mut reading) };
        #[cfg(target_os = "linux")]
        {
            assert_eq!(ok, 1);
            assert!(reading.available > 0);
            assert!(reading.mem_available > 0);
            assert!((0..=2).contains(&reading.source));
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = ok;
        }
    }
}
