//! C ABI hook table exposing `talus_mem::kv_vmm::KvVmmPool` to `src/core/kv_pool.hpp` (CPP_REMOVAL_PLAN Cut 2B):
//! the elastic K/V pool's policy - chunk tables, VMM map/unmap, retain hysteresis, page-table uploads - runs in
//! Rust; C++ keeps only the device-pointer wiring into `QsaState` and the launch wrappers' pointer structs.

use std::ffi::{c_char, c_void, CString};
use std::sync::Mutex;

use talus_mem::kv_vmm::{BindLayerIn, KvFormat, KvVmmPool, Shapes, StageInit};

/// One stage's init record: device, the reference session's QSA ordinal range, and its layers' format codes
/// (-1 none, 0 fp16, 1 int8, 2 q4, 3 hybrid). Mirrors the C++ `tk_kv_vmm_stage_init_t` (32 bytes).
#[repr(C)]
pub struct TkKvVmmStageInit {
    pub device: i32,
    pub qsa_ord0: i64,
    pub n_layers: i64,
    pub formats: *const i32,
}

/// One QSA layer's bind input. Mirrors the C++ `tk_kv_vmm_bind_in_t` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TkKvVmmBindIn {
    pub kv_mode: i32,
    pub page_table: *mut i32,
    pub n_pages: i64,
}

/// One QSA layer's bind output: the pool pointers to write into `QsaState`. Mirrors the C++
/// `tk_kv_vmm_bind_out_t` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TkKvVmmBindOut {
    pub k_pool: *mut c_void,
    pub v_pool: *mut c_void,
    pub k_q: *mut i8,
    pub v_q: *mut i8,
    pub k_scale: *mut u16,
    pub v_scale: *mut u16,
    pub k_q4: *mut u8,
    pub v_q4: *mut u8,
    pub chunk_host: *const i32,
    pub chunk_shift: i32,
    pub kv_shared_vram: i32,
}

const _: () = {
    assert!(std::mem::size_of::<TkKvVmmStageInit>() == 32);
    assert!(std::mem::size_of::<TkKvVmmBindIn>() == 24);
    assert!(std::mem::size_of::<TkKvVmmBindOut>() == 80);
};

struct State {
    pool: Mutex<KvVmmPool>,
}

// SAFETY: the handle crosses the C ABI; every accessor locks the pool's mutex first.
unsafe impl Send for State {}
unsafe impl Sync for State {}

fn fmt_of(code: i32) -> KvFormat {
    match code {
        -1 => KvFormat::None,
        1 => KvFormat::Int8,
        2 => KvFormat::Q4,
        3 => KvFormat::Hybrid,
        _ => KvFormat::F16,
    }
}

fn write_err(err: &str, buf: *mut c_char, len: i64) {
    if buf.is_null() || len <= 0 {
        return;
    }
    let n = (err.len() as i64).min(len - 1);
    // SAFETY: `buf` points at `len` writable bytes owned by the caller's error string.
    unsafe {
        std::ptr::copy_nonoverlapping(err.as_ptr() as *const c_char, buf, n as usize);
        *buf.add(n as usize) = 0;
    }
}

/// The C++ `uploaded_or_die`: a table the movers disagree with would corrupt every kernel write.
fn uploaded_or_die(r: Result<(), String>) {
    if let Err(e) = r {
        eprintln!("talus: {e}");
        std::process::exit(1);
    }
}

unsafe fn state<'a>(h: *mut c_void) -> &'a mut State {
    // SAFETY: the handle came from `hook_create` and outlives this call (the C++ shim owns it).
    unsafe { &mut *(h as *mut State) }
}

unsafe extern "C" fn hook_create() -> *mut c_void {
    Box::into_raw(Box::new(State {
        pool: Mutex::new(KvVmmPool::default()),
    })) as *mut c_void
}

unsafe extern "C" fn hook_destroy(h: *mut c_void) {
    if !h.is_null() {
        drop(Box::from_raw(h as *mut State));
    }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn hook_init(
    h: *mut c_void,
    n_head_kv: i64,
    page_size: i64,
    head_dim: i64,
    tokens: i64,
    vram: i32,
    grow: i32,
    stages: *const TkKvVmmStageInit,
    n_stages: i64,
    err: *mut c_char,
    errlen: i64,
) -> i32 {
    if vram == 0 {
        write_err(
            "kv pool: the --kv-resident streaming pool went with the C++ KvPool; use the VRAM pool (--kv-grow)",
            err,
            errlen,
        );
        return 0;
    }
    let st = unsafe { state(h) };
    let mut pool = match st.pool.lock() {
        Ok(p) => p,
        Err(_) => {
            write_err("kv pool: Rust pool mutex poisoned", err, errlen);
            return 0;
        }
    };
    let shapes = Shapes {
        n_head_kv: n_head_kv.max(0) as usize,
        page_size: page_size.max(0) as usize,
        head_dim: head_dim.max(0) as usize,
    };
    let mut stage_inits = Vec::with_capacity(n_stages.max(0) as usize);
    for i in 0..n_stages.max(0) as usize {
        // SAFETY: `stages` has `n_stages` valid records.
        let s = unsafe { &*stages.add(i) };
        if s.formats.is_null() && s.n_layers > 0 {
            write_err(
                "kv pool: a stage came without its layer formats",
                err,
                errlen,
            );
            return 0;
        }
        // SAFETY: each record's `formats` points at `n_layers` format codes.
        let formats = if s.n_layers > 0 {
            unsafe { std::slice::from_raw_parts(s.formats, s.n_layers as usize) }
                .iter()
                .map(|&c| fmt_of(c))
                .collect()
        } else {
            Vec::new()
        };
        stage_inits.push(StageInit {
            device: s.device,
            qsa_ord0: s.qsa_ord0,
            formats,
        });
    }
    match pool.init(shapes, &stage_inits, tokens, grow != 0) {
        Ok(()) => 1,
        Err(e) => {
            write_err(&e, err, errlen);
            0
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn hook_attach(
    h: *mut c_void,
    ss: *const c_void,
    qsa_ord0: i64,
    max_cells: i64,
    layers: *const TkKvVmmBindIn,
    n: i64,
    out: *mut TkKvVmmBindOut,
    err: *mut c_char,
    errlen: i64,
) -> i32 {
    let st = unsafe { state(h) };
    let mut pool = match st.pool.lock() {
        Ok(p) => p,
        Err(_) => {
            write_err("kv pool: Rust pool mutex poisoned", err, errlen);
            return 0;
        }
    };
    // SAFETY: `layers` has `n` valid records; `out` has room for the same count.
    let ins: Vec<BindLayerIn> = unsafe {
        (0..n.max(0) as usize)
            .map(|i| {
                let l = &*layers.add(i);
                BindLayerIn {
                    kv_mode: l.kv_mode,
                    page_table: l.page_table,
                    n_pages: l.n_pages,
                }
            })
            .collect()
    };
    match pool.attach(ss as usize, qsa_ord0, max_cells, &ins) {
        Ok(outs) => {
            for (i, o) in outs.iter().enumerate() {
                // SAFETY: `out` has room for `n` records and the pool returned exactly `ins.len()`.
                unsafe { *out.add(i) = TkKvVmmBindOut::from(o) };
            }
            1
        }
        Err(e) => {
            write_err(&e, err, errlen);
            0
        }
    }
}

impl From<&talus_mem::kv_vmm::BindOut> for TkKvVmmBindOut {
    fn from(o: &talus_mem::kv_vmm::BindOut) -> Self {
        Self {
            k_pool: o.k_pool,
            v_pool: o.v_pool,
            k_q: o.k_q,
            v_q: o.v_q,
            k_scale: o.k_scale,
            v_scale: o.v_scale,
            k_q4: o.k_q4,
            v_q4: o.v_q4,
            chunk_host: o.chunk_host,
            chunk_shift: o.chunk_shift,
            kv_shared_vram: o.kv_shared_vram,
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn hook_attach_stage(
    h: *mut c_void,
    head: *const c_void,
    ss: *const c_void,
    qsa_ord0: i64,
    stage: i64,
    layers: *const TkKvVmmBindIn,
    n: i64,
    out: *mut TkKvVmmBindOut,
    err: *mut c_char,
    errlen: i64,
) -> i32 {
    let st = unsafe { state(h) };
    let mut pool = match st.pool.lock() {
        Ok(p) => p,
        Err(_) => {
            write_err("kv pool: Rust pool mutex poisoned", err, errlen);
            return 0;
        }
    };
    // SAFETY: `layers` has `n` valid records; `out` has room for the same count.
    let ins: Vec<BindLayerIn> = unsafe {
        (0..n.max(0) as usize)
            .map(|i| {
                let l = &*layers.add(i);
                BindLayerIn {
                    kv_mode: l.kv_mode,
                    page_table: l.page_table,
                    n_pages: l.n_pages,
                }
            })
            .collect()
    };
    match pool.attach_stage(
        head as usize,
        ss as usize,
        qsa_ord0,
        stage.max(0) as usize,
        &ins,
    ) {
        Ok(outs) => {
            for (i, o) in outs.iter().enumerate() {
                // SAFETY: `out` has room for `n` records and the pool returned exactly `ins.len()`.
                unsafe { *out.add(i) = TkKvVmmBindOut::from(o) };
            }
            1
        }
        Err(e) => {
            write_err(&e, err, errlen);
            0
        }
    }
}

unsafe extern "C" fn hook_detach(h: *mut c_void, ss: *const c_void) -> i32 {
    let st = unsafe { state(h) };
    let mut pool = match st.pool.lock() {
        Ok(p) => p,
        Err(_) => return 0,
    };
    uploaded_or_die(pool.detach(ss as usize));
    1
}

unsafe extern "C" fn hook_reserve(h: *mut c_void, ss: *const c_void, cells: i64) -> i32 {
    let st = unsafe { state(h) };
    let mut pool = match st.pool.lock() {
        Ok(p) => p,
        Err(_) => return 0,
    };
    match pool.reserve(ss as usize, cells) {
        Ok(true) => 1,
        Ok(false) => 0,
        Err(e) => {
            uploaded_or_die(Err(e));
            0
        }
    }
}

unsafe extern "C" fn hook_shrink(h: *mut c_void, ss: *const c_void, cells: i64) -> i32 {
    let st = unsafe { state(h) };
    let mut pool = match st.pool.lock() {
        Ok(p) => p,
        Err(_) => return 0,
    };
    uploaded_or_die(pool.shrink(ss as usize, cells));
    1
}

unsafe extern "C" fn hook_swap(h: *mut c_void, a: *const c_void, b: *const c_void) -> i32 {
    let st = unsafe { state(h) };
    let mut pool = match st.pool.lock() {
        Ok(p) => p,
        Err(_) => return 0,
    };
    match pool.swap(a as usize, b as usize) {
        Ok(true) => 1,
        Ok(false) => 0,
        Err(e) => {
            uploaded_or_die(Err(e));
            0
        }
    }
}

unsafe extern "C" fn hook_steal(h: *mut c_void, ss: *const c_void, buf: *mut i32, cap: i64) -> i64 {
    let st = unsafe { state(h) };
    let mut pool = match st.pool.lock() {
        Ok(p) => p,
        Err(_) => return 0,
    };
    let stolen = match pool.steal(ss as usize) {
        Ok(s) => s,
        Err(e) => {
            uploaded_or_die(Err(e));
            Vec::new()
        }
    };
    let n = stolen.len().min(cap.max(0) as usize);
    if !buf.is_null() && n > 0 {
        // SAFETY: `buf` has room for `cap` chunks.
        unsafe { std::ptr::copy_nonoverlapping(stolen.as_ptr(), buf, n) };
    }
    n as i64
}

unsafe extern "C" fn hook_return_chunks(h: *mut c_void, chunks: *const i32, n: i64) {
    if chunks.is_null() || n <= 0 {
        return;
    }
    let st = unsafe { state(h) };
    let mut pool = match st.pool.lock() {
        Ok(p) => p,
        Err(_) => return,
    };
    // SAFETY: `chunks` has `n` valid chunk ids.
    let slice = unsafe { std::slice::from_raw_parts(chunks, n as usize) };
    pool.return_chunks(slice);
}

unsafe extern "C" fn hook_flush_retained(h: *mut c_void) {
    let st = unsafe { state(h) };
    if let Ok(mut pool) = st.pool.lock() {
        pool.flush_retained();
    }
}

unsafe extern "C" fn hook_reserved_cells(h: *mut c_void, ss: *const c_void) -> i64 {
    let st = unsafe { state(h) };
    if let Ok(pool) = st.pool.lock() {
        pool.reserved_cells(ss as usize)
    } else {
        0
    }
}

unsafe extern "C" fn hook_free_cells(h: *mut c_void) -> i64 {
    let st = unsafe { state(h) };
    if let Ok(pool) = st.pool.lock() {
        pool.map().free_chunks() as i64 * pool.chunk_cells()
    } else {
        0
    }
}

unsafe extern "C" fn hook_total_cells(h: *mut c_void) -> i64 {
    let st = unsafe { state(h) };
    if let Ok(pool) = st.pool.lock() {
        pool.map().n_chunks() as i64 * pool.chunk_cells()
    } else {
        0
    }
}

unsafe extern "C" fn hook_chunk_cells(h: *mut c_void) -> i64 {
    let st = unsafe { state(h) };
    if let Ok(pool) = st.pool.lock() {
        pool.chunk_cells()
    } else {
        0
    }
}

unsafe extern "C" fn hook_version(h: *mut c_void) -> u64 {
    let st = unsafe { state(h) };
    if let Ok(pool) = st.pool.lock() {
        pool.map().version()
    } else {
        0
    }
}

unsafe extern "C" fn hook_vram_bytes(h: *mut c_void) -> u64 {
    let st = unsafe { state(h) };
    if let Ok(pool) = st.pool.lock() {
        pool.vram_bytes()
    } else {
        0
    }
}

unsafe extern "C" fn hook_virtual_bytes(h: *mut c_void) -> u64 {
    let st = unsafe { state(h) };
    if let Ok(pool) = st.pool.lock() {
        pool.virtual_bytes()
    } else {
        0
    }
}

unsafe extern "C" fn hook_unmapped_bytes(h: *mut c_void) -> u64 {
    let st = unsafe { state(h) };
    if let Ok(pool) = st.pool.lock() {
        pool.unmapped_bytes()
    } else {
        0
    }
}

unsafe extern "C" fn hook_active(h: *mut c_void) -> i32 {
    let st = unsafe { state(h) };
    if let Ok(pool) = st.pool.lock() {
        i32::from(pool.active())
    } else {
        0
    }
}

unsafe extern "C" fn hook_grow(h: *mut c_void) -> i32 {
    let st = unsafe { state(h) };
    if let Ok(pool) = st.pool.lock() {
        i32::from(pool.grow())
    } else {
        0
    }
}

#[repr(C)]
pub struct TkKvVmmHooks {
    create: unsafe extern "C" fn() -> *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void),
    init: unsafe extern "C" fn(
        *mut c_void,
        i64,
        i64,
        i64,
        i64,
        i32,
        i32,
        *const TkKvVmmStageInit,
        i64,
        *mut c_char,
        i64,
    ) -> i32,
    attach: unsafe extern "C" fn(
        *mut c_void,
        *const c_void,
        i64,
        i64,
        *const TkKvVmmBindIn,
        i64,
        *mut TkKvVmmBindOut,
        *mut c_char,
        i64,
    ) -> i32,
    attach_stage: unsafe extern "C" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        i64,
        i64,
        *const TkKvVmmBindIn,
        i64,
        *mut TkKvVmmBindOut,
        *mut c_char,
        i64,
    ) -> i32,
    detach: unsafe extern "C" fn(*mut c_void, *const c_void) -> i32,
    reserve: unsafe extern "C" fn(*mut c_void, *const c_void, i64) -> i32,
    shrink: unsafe extern "C" fn(*mut c_void, *const c_void, i64) -> i32,
    swap: unsafe extern "C" fn(*mut c_void, *const c_void, *const c_void) -> i32,
    steal: unsafe extern "C" fn(*mut c_void, *const c_void, *mut i32, i64) -> i64,
    return_chunks: unsafe extern "C" fn(*mut c_void, *const i32, i64),
    flush_retained: unsafe extern "C" fn(*mut c_void),
    reserved_cells: unsafe extern "C" fn(*mut c_void, *const c_void) -> i64,
    free_cells: unsafe extern "C" fn(*mut c_void) -> i64,
    total_cells: unsafe extern "C" fn(*mut c_void) -> i64,
    chunk_cells: unsafe extern "C" fn(*mut c_void) -> i64,
    version: unsafe extern "C" fn(*mut c_void) -> u64,
    vram_bytes: unsafe extern "C" fn(*mut c_void) -> u64,
    virtual_bytes: unsafe extern "C" fn(*mut c_void) -> u64,
    unmapped_bytes: unsafe extern "C" fn(*mut c_void) -> u64,
    active: unsafe extern "C" fn(*mut c_void) -> i32,
    grow: unsafe extern "C" fn(*mut c_void) -> i32,
}

const HOOKS: TkKvVmmHooks = TkKvVmmHooks {
    create: hook_create,
    destroy: hook_destroy,
    init: hook_init,
    attach: hook_attach,
    attach_stage: hook_attach_stage,
    detach: hook_detach,
    reserve: hook_reserve,
    shrink: hook_shrink,
    swap: hook_swap,
    steal: hook_steal,
    return_chunks: hook_return_chunks,
    flush_retained: hook_flush_retained,
    reserved_cells: hook_reserved_cells,
    free_cells: hook_free_cells,
    total_cells: hook_total_cells,
    chunk_cells: hook_chunk_cells,
    version: hook_version,
    vram_bytes: hook_vram_bytes,
    virtual_bytes: hook_virtual_bytes,
    unmapped_bytes: hook_unmapped_bytes,
    active: hook_active,
    grow: hook_grow,
};

extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
}

/// Registers the Rust `talus_mem::kv_vmm::KvVmmPool` hook table into `libtalus_kernels*.so`
/// if it exports `tk_kv_vmm_register_hooks`. Returns `true` when installed.
pub fn install_kv_pool_hooks(dl_handle: *mut c_void) -> bool {
    if dl_handle.is_null() {
        return false;
    }
    let sym = CString::new("tk_kv_vmm_register_hooks").unwrap();
    // SAFETY: dl_handle is the live RTLD_GLOBAL handle returned by dlopen.
    let ptr = unsafe { dlsym(dl_handle, sym.as_ptr()) };
    if ptr.is_null() {
        return false;
    }
    // SAFETY: matches `extern "C" void tk_kv_vmm_register_hooks(const tk_kv_vmm_hooks_t*)`.
    let register: unsafe extern "C" fn(*const TkKvVmmHooks) = unsafe { std::mem::transmute(ptr) };
    unsafe { register(&HOOKS) };
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_struct_sizes_match_the_cpp_mirrors() {
        assert_eq!(std::mem::size_of::<TkKvVmmStageInit>(), 32);
        assert_eq!(std::mem::size_of::<TkKvVmmBindIn>(), 24);
        assert_eq!(std::mem::size_of::<TkKvVmmBindOut>(), 80);
    }

    #[test]
    fn init_without_vram_reports_the_removal() {
        unsafe {
            let h = (HOOKS.create)();
            let mut buf = [0i8; 256];
            let ok = (HOOKS.init)(
                h,
                8,
                32,
                256,
                8192,
                0,
                0,
                std::ptr::null(),
                0,
                buf.as_mut_ptr(),
                256,
            );
            assert_eq!(ok, 0);
            let msg = std::ffi::CStr::from_ptr(buf.as_ptr()).to_str().unwrap();
            assert!(msg.contains("--kv-resident"), "{msg}");
            (HOOKS.destroy)(h);
        }
    }

    #[test]
    fn inactive_pool_answers_zero_gauges() {
        unsafe {
            let h = (HOOKS.create)();
            assert_eq!((HOOKS.active)(h), 0);
            assert_eq!((HOOKS.total_cells)(h), 0);
            assert_eq!((HOOKS.free_cells)(h), 0);
            assert_eq!((HOOKS.version)(h), 0);
            assert_eq!((HOOKS.vram_bytes)(h), 0);
            (HOOKS.destroy)(h);
        }
    }
}
