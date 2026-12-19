//! C ABI hook table exposing `talus_state::AsyncParkWorker` to `BgParker` in
//! `src/program/generate.cpp` so `qwen4exp` async conversation parking reuses the exact
//! same background worker implementation as the rest of the Rust host.

use std::ffi::CString;
use std::ffi::{c_char, c_void};

use talus_state::AsyncParkWorker;

pub type TkAsyncParkJobFn = unsafe extern "C" fn(*mut c_void);

#[repr(C)]
#[derive(Copy, Clone)]
pub struct TkAsyncParkHooks {
    pub create: unsafe extern "C" fn() -> *mut c_void,
    pub destroy: unsafe extern "C" fn(*mut c_void),
    pub ensure_started: unsafe extern "C" fn(*mut c_void),
    pub submit: unsafe extern "C" fn(*mut c_void, TkAsyncParkJobFn, *mut c_void),
    pub flush: unsafe extern "C" fn(*mut c_void),
}

struct SendPtr(*mut c_void);
// SAFETY: C++ caller owns job payload lifetime until `flush()` completes before reading or dropping.
unsafe impl Send for SendPtr {}

unsafe extern "C" fn hook_create() -> *mut c_void {
    Box::into_raw(Box::new(AsyncParkWorker::new())) as *mut c_void
}

unsafe extern "C" fn hook_destroy(h: *mut c_void) {
    if !h.is_null() {
        drop(Box::from_raw(h as *mut AsyncParkWorker));
    }
}

unsafe extern "C" fn hook_ensure_started(h: *mut c_void) {
    if !h.is_null() {
        (*(h as *mut AsyncParkWorker)).ensure_started();
    }
}

unsafe extern "C" fn hook_submit(h: *mut c_void, job: TkAsyncParkJobFn, user: *mut c_void) {
    if h.is_null() {
        return;
    }
    let ptr = SendPtr(user);
    (*(h as *mut AsyncParkWorker)).submit(move || {
        let p = ptr;
        // SAFETY: C++ caller guarantees `user` remains valid until `hook_flush` returns.
        job(p.0);
        Ok(())
    });
}

unsafe extern "C" fn hook_flush(h: *mut c_void) {
    if !h.is_null() {
        (*(h as *mut AsyncParkWorker)).flush();
    }
}

const HOOKS: TkAsyncParkHooks = TkAsyncParkHooks {
    create: hook_create,
    destroy: hook_destroy,
    ensure_started: hook_ensure_started,
    submit: hook_submit,
    flush: hook_flush,
};

extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

/// Registers the Rust `talus_state::AsyncParkWorker` hook table into `libtalus_kernels*.so`.
pub fn install_async_park_hooks(dl_handle: *mut c_void) -> bool {
    if dl_handle.is_null() {
        return false;
    }
    let sym = CString::new("tk_async_park_register_hooks").unwrap();
    // SAFETY: dl_handle is the live RTLD_GLOBAL handle returned by dlopen.
    let ptr = unsafe { dlsym(dl_handle, sym.as_ptr()) };
    if ptr.is_null() {
        return false;
    }
    // SAFETY: matches `extern "C" void tk_async_park_register_hooks(const tk_async_park_hooks_t*)`.
    let register: unsafe extern "C" fn(*const TkAsyncParkHooks) =
        unsafe { std::mem::transmute(ptr) };
    unsafe { register(&HOOKS) };
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    unsafe extern "C" fn bump(user: *mut c_void) {
        let c = &*(user as *const AtomicUsize);
        c.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn async_park_hook_executes_and_flushes() {
        let counter = AtomicUsize::new(0);
        unsafe {
            let h = (HOOKS.create)();
            (HOOKS.ensure_started)(h);
            for _ in 0..4 {
                (HOOKS.submit)(h, bump, &counter as *const AtomicUsize as *mut c_void);
            }
            (HOOKS.flush)(h);
            assert_eq!(counter.load(Ordering::SeqCst), 4);
            (HOOKS.destroy)(h);
        }
    }
}
