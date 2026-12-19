//! C ABI hook table exposing `talus_mem::kv_pool::KvChunkMap` to `src/core/kv_chunks.cpp`
//! so `qwen4exp` `batch > 0` KV chunk policy runs directly in Rust with zero pointer churn.

use std::ffi::{c_void, CString};
use talus_mem::kv_pool::KvChunkMap;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct TkKvChunksHooks {
    create: unsafe extern "C" fn() -> *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void),
    init: unsafe extern "C" fn(*mut c_void, i64),
    add_lane: unsafe extern "C" fn(*mut c_void, i64) -> i32,
    reserve: unsafe extern "C" fn(*mut c_void, i32, i64, *mut i32) -> i32,
    shrink: unsafe extern "C" fn(*mut c_void, i32, i64) -> i32,
    swap: unsafe extern "C" fn(*mut c_void, i32, i32) -> i32,
    steal: unsafe extern "C" fn(*mut c_void, i32, *mut i32, i64) -> i64,
    give_back: unsafe extern "C" fn(*mut c_void, *const i32, i64),
    held: unsafe extern "C" fn(*const c_void, i32) -> i64,
    logical: unsafe extern "C" fn(*const c_void, i32) -> i64,
    table_ptr: unsafe extern "C" fn(*const c_void, i32) -> *const i32,
    free_chunks: unsafe extern "C" fn(*const c_void) -> i64,
    n_chunks: unsafe extern "C" fn(*const c_void) -> i64,
    version: unsafe extern "C" fn(*const c_void) -> u64,
}

unsafe extern "C" fn hook_create() -> *mut c_void {
    Box::into_raw(Box::new(KvChunkMap::new())) as *mut c_void
}

unsafe extern "C" fn hook_destroy(h: *mut c_void) {
    if !h.is_null() {
        drop(Box::from_raw(h as *mut KvChunkMap));
    }
}

unsafe extern "C" fn hook_init(h: *mut c_void, n_chunks: i64) {
    let m = &mut *(h as *mut KvChunkMap);
    m.init(n_chunks.max(0) as usize);
}

unsafe extern "C" fn hook_add_lane(h: *mut c_void, logical_chunks: i64) -> i32 {
    let m = &mut *(h as *mut KvChunkMap);
    m.add_lane(logical_chunks.max(0) as usize) as i32
}

unsafe extern "C" fn hook_reserve(h: *mut c_void, lane: i32, need: i64, changed: *mut i32) -> i32 {
    let m = &mut *(h as *mut KvChunkMap);
    match m.reserve(lane.max(0) as usize, need.max(0) as usize) {
        Ok(ch) => {
            if !changed.is_null() {
                *changed = i32::from(ch);
            }
            1
        }
        Err(()) => {
            if !changed.is_null() {
                *changed = 0;
            }
            0
        }
    }
}

unsafe extern "C" fn hook_shrink(h: *mut c_void, lane: i32, keep: i64) -> i32 {
    let m = &mut *(h as *mut KvChunkMap);
    i32::from(m.shrink(lane.max(0) as usize, keep.max(0) as usize))
}

unsafe extern "C" fn hook_swap(h: *mut c_void, a: i32, b: i32) -> i32 {
    let m = &mut *(h as *mut KvChunkMap);
    i32::from(m.swap(a.max(0) as usize, b.max(0) as usize))
}

unsafe extern "C" fn hook_steal(h: *mut c_void, lane: i32, out_buf: *mut i32, out_cap: i64) -> i64 {
    let m = &mut *(h as *mut KvChunkMap);
    let stolen = m.steal(lane.max(0) as usize);
    let n = stolen.len().min(out_cap.max(0) as usize);
    if !out_buf.is_null() && n > 0 {
        std::ptr::copy_nonoverlapping(stolen.as_ptr(), out_buf, n);
    }
    n as i64
}

unsafe extern "C" fn hook_give_back(h: *mut c_void, chunks: *const i32, n: i64) {
    if chunks.is_null() || n <= 0 {
        return;
    }
    let m = &mut *(h as *mut KvChunkMap);
    let slice = std::slice::from_raw_parts(chunks, n as usize);
    m.give_back(slice);
}

unsafe extern "C" fn hook_held(h: *const c_void, lane: i32) -> i64 {
    let m = &*(h as *const KvChunkMap);
    m.held(lane.max(0) as usize) as i64
}

unsafe extern "C" fn hook_logical(h: *const c_void, lane: i32) -> i64 {
    let m = &*(h as *const KvChunkMap);
    m.logical(lane.max(0) as usize) as i64
}

unsafe extern "C" fn hook_table_ptr(h: *const c_void, lane: i32) -> *const i32 {
    let m = &*(h as *const KvChunkMap);
    m.table(lane.max(0) as usize).as_ptr()
}

unsafe extern "C" fn hook_free_chunks(h: *const c_void) -> i64 {
    let m = &*(h as *const KvChunkMap);
    m.free_chunks() as i64
}

unsafe extern "C" fn hook_n_chunks(h: *const c_void) -> i64 {
    let m = &*(h as *const KvChunkMap);
    m.n_chunks() as i64
}

unsafe extern "C" fn hook_version(h: *const c_void) -> u64 {
    let m = &*(h as *const KvChunkMap);
    m.version()
}

const HOOKS: TkKvChunksHooks = TkKvChunksHooks {
    create: hook_create,
    destroy: hook_destroy,
    init: hook_init,
    add_lane: hook_add_lane,
    reserve: hook_reserve,
    shrink: hook_shrink,
    swap: hook_swap,
    steal: hook_steal,
    give_back: hook_give_back,
    held: hook_held,
    logical: hook_logical,
    table_ptr: hook_table_ptr,
    free_chunks: hook_free_chunks,
    n_chunks: hook_n_chunks,
    version: hook_version,
};

extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
}

/// Registers the Rust `talus_mem::kv_pool::KvChunkMap` hook table into `libtalus_kernels*.so`
/// if it exports `tk_kv_chunks_register_hooks`. Returns `true` when installed.
pub fn install_kv_chunks_hooks(dl_handle: *mut c_void) -> bool {
    if dl_handle.is_null() {
        return false;
    }
    let sym = CString::new("tk_kv_chunks_register_hooks").unwrap();
    // SAFETY: dl_handle is the live RTLD_GLOBAL handle returned by dlopen.
    let ptr = unsafe { dlsym(dl_handle, sym.as_ptr()) };
    if ptr.is_null() {
        return false;
    }
    // SAFETY: matches `extern "C" void tk_kv_chunks_register_hooks(const tk_kv_chunks_hooks_t*)`.
    let register: unsafe extern "C" fn(*const TkKvChunksHooks) =
        unsafe { std::mem::transmute(ptr) };
    unsafe { register(&HOOKS) };
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_chunks_hook_table_roundtrip() {
        unsafe {
            let h = (HOOKS.create)();
            (HOOKS.init)(h, 6);
            let l0 = (HOOKS.add_lane)(h, 4);
            let l1 = (HOOKS.add_lane)(h, 4);
            assert_eq!((HOOKS.logical)(h, l0), 4);
            assert_eq!((HOOKS.free_chunks)(h), 6);

            let p0 = (HOOKS.table_ptr)(h, l0);
            let mut changed = 0i32;
            assert_eq!((HOOKS.reserve)(h, l0, 3, &mut changed), 1);
            assert_eq!(changed, 1);
            assert_eq!((HOOKS.held)(h, l0), 3);
            assert_eq!((HOOKS.table_ptr)(h, l0), p0); // stable pointer
            assert_eq!(std::slice::from_raw_parts(p0, 4), &[0, 1, 2, 6]);

            // Insufficient free chunks leaves state untouched.
            assert_eq!((HOOKS.reserve)(h, l1, 4, &mut changed), 0);
            assert_eq!(changed, 0);
            assert_eq!((HOOKS.held)(h, l1), 0);

            assert_eq!((HOOKS.swap)(h, l0, l1), 1);
            assert_eq!((HOOKS.held)(h, l0), 0);
            assert_eq!((HOOKS.held)(h, l1), 3);

            let mut buf = [0i32; 4];
            assert_eq!((HOOKS.steal)(h, l1, buf.as_mut_ptr(), 4), 3);
            assert_eq!(&buf[..3], &[0, 1, 2]);
            (HOOKS.give_back)(h, buf.as_ptr(), 3);
            assert_eq!((HOOKS.free_chunks)(h), 6);
            assert!((HOOKS.version)(h) >= 4);
            (HOOKS.destroy)(h);
        }
    }
}
