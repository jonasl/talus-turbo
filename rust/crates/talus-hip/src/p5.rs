//! Launch-only conversation-state copy primitives, ported from `src/program/qwen4exp_p5.cpp`
//! (CPP_REMOVAL_PLAN Cut 2A step 4: the pinned copy helper moves into `talus-hip`).
//!
//! [`p5_copy`] is one non-blocking stream per device and thread (process lifetime), the copy synchronized
//! there; large copies into unregistered pageable host buffers go through a double-buffered pinned
//! stage, which avoids ROCm's ~3.5 GB/s synchronous pageable bounce path on gfx1151 unified memory.
//! Each landed copy is progress for the watchdog ([`install_progress_beat`]), like the C++ original's
//! `strata::core::progress_beat()`.

use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void};
use std::ptr::{self, null_mut};
use std::sync::atomic::{AtomicPtr, Ordering};

use hip_sys::{
    hipDeviceSynchronize, hipError_t, hipEventCreateWithFlags, hipEventDestroy,
    hipEventDisableTiming, hipEventRecord, hipEventSynchronize, hipEvent_t, hipFreeHost,
    hipGetDevice, hipGetErrorString, hipGetLastError, hipHostMalloc, hipHostMallocDefault,
    hipMemcpyAsync, hipMemcpyDefault, hipMemcpyDeviceToHost, hipMemcpyHostToDevice,
    hipMemoryTypeDevice, hipMemoryTypeUnregistered, hipPointerAttribute_t, hipPointerGetAttributes,
    hipStreamCreateWithFlags, hipStreamNonBlocking, hipStreamSynchronize, hipStream_t, hipSuccess,
};

/// 4 MiB per half (8 MiB total), as in the C++ `P5PinnedStage`.
const K_CHUNK: usize = 4 << 20;
/// Below this a copy is not worth staging through pinned memory.
const K_MIN_STAGE: usize = 256 << 10;

type BeatFn = unsafe extern "C" fn();
static BEAT: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

/// Install the watchdog heartbeat the caller resolves for its progress API (the C++ forwarder);
/// `None` disables beating. Called once per engine resolve; last writer wins (they are the same fn).
pub fn install_progress_beat(f: Option<BeatFn>) {
    BEAT.store(
        f.map_or(ptr::null_mut(), |g| g as *mut c_void),
        Ordering::Relaxed,
    );
}

fn beat() {
    let p = BEAT.load(Ordering::Relaxed);
    if !p.is_null() {
        // SAFETY: install_progress_beat only stores pointers to `extern "C" fn()` items.
        unsafe { std::mem::transmute_copy::<*mut c_void, BeatFn>(&p)() };
    }
}

fn put_error(err: *mut c_char, cap: usize, what: &str) {
    if err.is_null() || cap == 0 {
        return;
    }
    // SAFETY: `err` points at `cap` writable bytes for the whole call (the caller's buffer).
    unsafe {
        let n = what.len().min(cap - 1);
        ptr::copy_nonoverlapping(what.as_ptr() as *const c_char, err, n);
        *err.add(n) = 0;
    }
}

fn err_string(e: hipError_t) -> String {
    // SAFETY: `hipGetErrorString` returns a static NUL-terminated string for any code.
    let s = unsafe { hipGetErrorString(e) };
    if s.is_null() {
        return format!("hip error {}", e.code());
    }
    // SAFETY: `s` is NUL-terminated and lives for the process.
    unsafe { std::ffi::CStr::from_ptr(s) }
        .to_string_lossy()
        .into_owned()
}

/// Double-buffered pinned staging, thread-local like the C++ `thread_local P5PinnedStage`.
struct Stage {
    buf: [*mut c_void; 2],
    ev: [hipEvent_t; 2],
    init_done: bool,
    ok: bool,
}

// SAFETY: raw device/host handles owned by this thread only.
unsafe impl Send for Stage {}

impl Stage {
    const fn new() -> Self {
        Self {
            buf: [null_mut(); 2],
            ev: [ptr::null_mut(); 2],
            init_done: false,
            ok: false,
        }
    }

    fn ensure(&mut self) -> bool {
        if self.init_done {
            return self.ok;
        }
        self.init_done = true;
        // SAFETY: fresh allocations recorded in `self.buf`/`self.ev`; failures are released below.
        unsafe {
            for i in 0..2 {
                let mut b: *mut c_void = null_mut();
                if hipHostMalloc(&mut b, K_CHUNK, hipHostMallocDefault) != hipSuccess {
                    self.release();
                    let _ = hipGetLastError();
                    self.ok = false;
                    return false;
                }
                self.buf[i] = b;
            }
            for i in 0..2 {
                if hipEventCreateWithFlags(&mut self.ev[i], hipEventDisableTiming) != hipSuccess {
                    self.release();
                    let _ = hipGetLastError();
                    self.ok = false;
                    return false;
                }
            }
        }
        self.ok = true;
        true
    }

    /// SAFETY: frees whatever `ensure` allocated so far.
    unsafe fn release(&mut self) {
        for i in 0..2 {
            if !self.ev[i].is_null() {
                let _ = hipEventDestroy(self.ev[i]);
                self.ev[i] = ptr::null_mut();
            }
            if !self.buf[i].is_null() {
                let _ = hipFreeHost(self.buf[i]);
                self.buf[i] = null_mut();
            }
        }
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        // SAFETY: releases this thread's own staging buffers/events, like the C++ destructor.
        unsafe { self.release() };
    }
}

thread_local! {
    static STAGE: RefCell<Stage> = const { RefCell::new(Stage::new()) };
    static STREAMS: RefCell<Vec<hipStream_t>> = const { RefCell::new(Vec::new()) };
}

/// True when `p` is device memory; a failed query answers false (as the C++ helper).
fn is_device_ptr(p: *const c_void) -> bool {
    let mut attr = hipPointerAttribute_t::default();
    // SAFETY: `attr` is a valid out-param; `p` is any pointer value HIP may or may not know.
    if unsafe { hipPointerGetAttributes(&mut attr, p) } != hipSuccess {
        let _ = unsafe { hipGetLastError() };
        return false;
    }
    attr.mem_type == hipMemoryTypeDevice
}

/// True when `p` is unregistered host memory; a failed query answers true (as the C++ helper).
fn is_unregistered_host(p: *const c_void) -> bool {
    let mut attr = hipPointerAttribute_t::default();
    // SAFETY: `attr` is a valid out-param; `p` is any pointer value HIP may or may not know.
    if unsafe { hipPointerGetAttributes(&mut attr, p) } != hipSuccess {
        let _ = unsafe { hipGetLastError() };
        return true;
    }
    attr.mem_type == hipMemoryTypeUnregistered
}

/// The thread's non-blocking stream for `dev`, created on demand (process lifetime, like the C++).
fn thread_stream(dev: c_int) -> Result<hipStream_t, hipError_t> {
    STREAMS.with(|s| {
        let mut v = s.borrow_mut();
        let idx = if dev < 0 { 0 } else { dev as usize };
        while v.len() <= idx {
            // SAFETY: fresh stream handle recorded in `v`.
            let mut st: hipStream_t = ptr::null_mut();
            let e = unsafe { hipStreamCreateWithFlags(&mut st, hipStreamNonBlocking) };
            if e != hipSuccess {
                v.push(ptr::null_mut());
                // Creation failed earlier for this slot; stay on the error path.
                return Err(hipError_t(1));
            }
            v.push(st);
        }
        let st = v[idx];
        if st.is_null() {
            Err(hipError_t(1))
        } else {
            Ok(st)
        }
    })
}

/// Drain one landed half of the pinned stage into `out`.
///
/// SAFETY: `ev[cur ^ 1]`/`buf[cur ^ 1]` belong to this thread's stage and the event was recorded on
/// this thread's stream; `out.add(prev_off)` names `prev_len` caller-owned bytes.
unsafe fn drain_prev(out: *mut c_void, prev_off: usize, prev_len: usize, cur: usize) -> hipError_t {
    unsafe {
        let ev = STAGE.with(|st| st.borrow().ev[cur ^ 1]);
        let e = hipEventSynchronize(ev);
        if e == hipSuccess {
            let buf = STAGE.with(|st| st.borrow().buf[cur ^ 1]);
            ptr::copy_nonoverlapping(buf as *const c_void, out.add(prev_off), prev_len);
        }
        e
    }
}

/// `tk_qwen4exp_p5_copy`: 0 = ok, nonzero = the hip error code (message in `err`).
///
/// # Safety
/// `dst`/`src` name `n` bytes of memory the caller owns; `err`/`err_cap` follow the C convention.
pub unsafe extern "C" fn p5_copy(
    dst: *mut u8,
    src: *const u8,
    n: usize,
    err: *mut c_char,
    err_cap: usize,
) -> i32 {
    if n == 0 {
        return 0;
    }
    let mut dev = 0;
    // SAFETY: `dev` is a valid out-param.
    let e0 = unsafe { hipGetDevice(&mut dev) };
    if e0 != hipSuccess {
        put_error(err, err_cap, &err_string(e0));
        return e0.code();
    }
    let s = match thread_stream(dev) {
        Ok(s) => s,
        Err(e) => {
            put_error(err, err_cap, &err_string(e));
            return e.code();
        }
    };
    if n >= K_MIN_STAGE {
        let src_dev = is_device_ptr(src.cast());
        let dst_dev = is_device_ptr(dst.cast());
        if src_dev && !dst_dev && is_unregistered_host(dst.cast()) {
            // D2H into unregistered pageable memory: stage through pinned halves.
            if STAGE.with(|st| st.borrow().ok || st.borrow_mut().ensure()) {
                let out = dst as *mut c_void;
                let inp = src as *const c_void;
                let mut off = 0usize;
                let mut cur = 0usize;
                let mut prev_off = 0usize;
                let mut prev_len = 0usize;
                let mut has_prev = false;
                let mut e = hipSuccess;
                while off < n && e == hipSuccess {
                    let len = K_CHUNK.min(n - off);
                    // SAFETY: the pinned half `buf[cur]` is owned by this thread and was drained
                    // before reuse (double buffering); the async copy and event live on `s`.
                    unsafe {
                        e = hipMemcpyAsync(
                            STAGE.with(|st| st.borrow().buf[cur]),
                            inp.add(off),
                            len,
                            hipMemcpyDeviceToHost,
                            s,
                        );
                        if e == hipSuccess {
                            e = hipEventRecord(STAGE.with(|st| st.borrow().ev[cur]), s);
                        }
                        if has_prev && e == hipSuccess {
                            e = drain_prev(out, prev_off, prev_len, cur);
                        }
                    }
                    prev_off = off;
                    prev_len = len;
                    has_prev = true;
                    off += len;
                    cur ^= 1;
                }
                if has_prev && e == hipSuccess {
                    // SAFETY: as above; drains the last in-flight half before returning.
                    unsafe { e = drain_prev(out, prev_off, prev_len, cur) };
                }
                if e == hipSuccess {
                    beat();
                    return 0;
                }
            }
        } else if dst_dev && !src_dev && is_unregistered_host(src.cast()) {
            // H2D from unregistered pageable memory: stage through pinned halves.
            if STAGE.with(|st| st.borrow().ok || st.borrow_mut().ensure()) {
                let out = dst as *mut c_void;
                let inp = src as *const c_void;
                let mut off = 0usize;
                let mut cur = 0usize;
                let mut used = [false; 2];
                let mut e = hipSuccess;
                while off < n && e == hipSuccess {
                    let len = K_CHUNK.min(n - off);
                    // SAFETY: the pinned half is synchronized before reuse (`used[cur]`), then the
                    // async copy and event are recorded on `s`.
                    unsafe {
                        if used[cur] {
                            let ev = STAGE.with(|st| st.borrow().ev[cur]);
                            e = hipEventSynchronize(ev);
                            if e != hipSuccess {
                                break;
                            }
                        }
                        ptr::copy_nonoverlapping(
                            inp.add(off),
                            STAGE.with(|st| st.borrow().buf[cur]),
                            len,
                        );
                        e = hipMemcpyAsync(
                            out.add(off),
                            STAGE.with(|st| st.borrow().buf[cur]),
                            len,
                            hipMemcpyHostToDevice,
                            s,
                        );
                        if e == hipSuccess {
                            let ev = STAGE.with(|st| st.borrow().ev[cur]);
                            e = hipEventRecord(ev, s);
                            used[cur] = true;
                        }
                    }
                    off += len;
                    cur ^= 1;
                }
                if e == hipSuccess {
                    // SAFETY: `s` is this thread's stream; synchronizing it drains every copy.
                    unsafe { e = hipStreamSynchronize(s) };
                }
                if e == hipSuccess {
                    beat();
                    return 0;
                }
            }
        }
    }
    // SAFETY: `dst`/`src` name `n` bytes; the stream copy is synchronized before returning.
    let mut e = unsafe { hipMemcpyAsync(dst.cast(), src.cast(), n, hipMemcpyDefault, s) };
    if e == hipSuccess {
        // SAFETY: as above.
        unsafe { e = hipStreamSynchronize(s) };
    }
    if e == hipSuccess {
        beat();
        return 0;
    }
    put_error(err, err_cap, &err_string(e));
    e.code()
}

/// `tk_qwen4exp_p5_sync`: 0 = ok, nonzero = the hip error code (message in `err`).
///
/// # Safety
/// `err`/`err_cap` follow the C convention.
pub unsafe extern "C" fn p5_sync(err: *mut c_char, err_cap: usize) -> i32 {
    // SAFETY: device-wide synchronization touches no caller memory.
    let e = unsafe { hipDeviceSynchronize() };
    if e == hipSuccess {
        return 0;
    }
    put_error(err, err_cap, &err_string(e));
    e.code()
}
