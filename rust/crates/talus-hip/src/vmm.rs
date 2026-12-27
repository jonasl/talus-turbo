//! HIP virtual memory management (the elastic K/V pool, `--kv-grow`), ported from `src/core/vmm.cpp`
//! (CPP_REMOVAL_PLAN Cut 2B step 1): an address range reserved once, whose physical memory is mapped and
//! unmapped in chunks of the device's granularity (2 MiB on gfx1151). The K/V pools grow with the context by
//! taking chunks the expert cache gives up, and neither moves: every captured graph and stored pointer stays
//! valid. Availability is probed once per process (device attribute 83 + a recommended-granularity query);
//! when it answers no, `reserve` fails and callers stay on their non-elastic path.

use std::ffi::c_void;
use std::sync::OnceLock;

use hip_sys::{
    hipDeviceAttributeVirtualMemoryManagementSupported, hipGetDevice, hipGetLastError,
    hipMemAccessDesc, hipMemAccessFlagsProtReadWrite, hipMemAllocationGranularityRecommended,
    hipMemAllocationProp, hipMemAllocationTypePinned, hipMemCreate, hipMemGetAllocationGranularity,
    hipMemLocation, hipMemLocationTypeDevice, hipMemMap, hipMemRelease, hipMemSetAccess,
    hipMemUnmap, hipSuccess,
};

/// The physical chunk size in bytes (0 when VMM is unavailable on this device).
pub fn granularity() -> usize {
    static G: OnceLock<usize> = OnceLock::new();
    *G.get_or_init(probe)
}

/// True when the current device supports HIP VMM and the entry points resolved.
pub fn available() -> bool {
    granularity() != 0
}

fn probe() -> usize {
    let mut dev: i32 = 0;
    // SAFETY: `dev` is a valid out-param; the attribute query takes no caller memory beyond it.
    if unsafe { hipGetDevice(&mut dev) } != hipSuccess {
        return 0;
    }
    let mut vmm = 0;
    // SAFETY: as above; attribute 83 is `hipDeviceAttributeVirtualMemoryManagementSupported`.
    if unsafe {
        hip_sys::hipDeviceGetAttribute(
            &mut vmm,
            hipDeviceAttributeVirtualMemoryManagementSupported,
            dev,
        )
    } != hipSuccess
        || vmm == 0
    {
        return 0;
    }
    let prop = hipMemAllocationProp {
        alloc_type: hipMemAllocationTypePinned,
        location: hipMemLocation {
            mem_type: hipMemLocationTypeDevice,
            id: dev,
        },
        ..Default::default()
    };
    let mut g = 0usize;
    // SAFETY: `prop` and `g` are valid for the call; the recommended granularity is what the C++ prefers.
    if unsafe {
        hipMemGetAllocationGranularity(&mut g, &prop, hipMemAllocationGranularityRecommended)
    } != hipSuccess
        || g == 0
    {
        let _ = unsafe { hipGetLastError() };
        // SAFETY: as above; the minimum granularity is the fallback the C++ takes.
        if unsafe {
            hipMemGetAllocationGranularity(
                &mut g,
                &prop,
                hip_sys::hipMemAllocationGranularityMinimum,
            )
        } != hipSuccess
            || g == 0
        {
            let _ = unsafe { hipGetLastError() };
            return 0;
        }
    }
    g
}

/// One physical chunk: the driver's allocation handle (a pointer); null = none.
pub type VmmChunk = *mut c_void;

fn chunk_new(gran: usize) -> VmmChunk {
    let mut dev: i32 = 0;
    // SAFETY: `dev` is a valid out-param.
    if unsafe { hipGetDevice(&mut dev) } != hipSuccess {
        return std::ptr::null_mut();
    }
    let prop = hipMemAllocationProp {
        alloc_type: hipMemAllocationTypePinned,
        location: hipMemLocation {
            mem_type: hipMemLocationTypeDevice,
            id: dev,
        },
        ..Default::default()
    };
    let mut h: VmmChunk = std::ptr::null_mut();
    // SAFETY: `h` and `prop` are valid for the call; one granularity-sized pinned device chunk.
    let rc = unsafe { hipMemCreate(&mut h, gran, &prop, 0) };
    if rc != hipSuccess {
        eprintln!("talus-hip vmm: hipMemCreate({gran}) failed on device {dev}: {rc:?}");
        let _ = unsafe { hipGetLastError() };
        return std::ptr::null_mut();
    }
    h
}

///
/// # Safety
///
/// `h` came from [`chunk_new`] (or a previous [`VmmRange::unmap`]) and is not released yet.
pub unsafe fn free_chunk(h: VmmChunk) {
    if !h.is_null() {
        // SAFETY: as above; release failures leak one chunk, exactly like the C++ `(void)` cast.
        let _ = unsafe { hipMemRelease(h) };
    }
}

/// A reserved address range whose physical chunks map and unmap on demand (the C++ `VmmRange`).
#[derive(Default)]
pub struct VmmRange {
    base: usize,
    gran: usize,
    handles: Vec<VmmChunk>,
}

// SAFETY: single-owner device address space; the KvVmmPool transfers it between threads under its lock,
// like the C++ class under `KvPool::mu_`.
unsafe impl Send for VmmRange {}

impl Drop for VmmRange {
    fn drop(&mut self) {
        self.release();
    }
}

impl VmmRange {
    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped. False when VMM is
    /// unavailable or the driver refuses; a previous range is released first (as the C++ does).
    pub fn reserve(&mut self, bytes: usize) -> bool {
        self.release();
        let gran = granularity();
        if gran == 0 || bytes == 0 {
            return false;
        }
        let n = bytes.div_ceil(gran);
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: `p` is a valid out-param; the reservation is `n * gran` bytes, unaligned, no hint.
        if unsafe { hip_sys::hipMemAddressReserve(&mut p, n * gran, 0, std::ptr::null_mut(), 0) }
            != hipSuccess
            || p.is_null()
        {
            let _ = unsafe { hipGetLastError() };
            return false;
        }
        self.base = p as usize;
        self.gran = gran;
        self.handles.resize_with(n, std::ptr::null_mut);
        true
    }

    /// Unmaps and frees every chunk, then the addresses.
    pub fn release(&mut self) {
        if self.base == 0 {
            return;
        }
        for i in 0..self.handles.len() as i64 {
            // SAFETY: each handle came from `chunk_new`/`map_one` and is released exactly once here.
            unsafe { free_chunk(self.unmap(i)) };
        }
        // SAFETY: the reservation covers `handles.len() * gran` bytes at `base`.
        let _ = unsafe {
            hip_sys::hipMemAddressFree(self.base as *mut c_void, self.handles.len() * self.gran)
        };
        self.base = 0;
        self.handles.clear();
    }

    /// The reserved range's base address (null before [`reserve`]).
    pub fn base(&self) -> *mut c_void {
        self.base as *mut c_void
    }

    pub fn chunks(&self) -> i64 {
        self.handles.len() as i64
    }

    pub fn mapped(&self, i: i64) -> bool {
        i >= 0 && (i as usize) < self.handles.len() && !self.handles[i as usize].is_null()
    }

    pub fn mapped_count(&self) -> i64 {
        self.handles.iter().filter(|h| !(*h).is_null()).count() as i64
    }

    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns null, to a new
    /// chunk. Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    pub fn map_range(&mut self, lo: i64, hi: i64, mut take: impl FnMut() -> VmmChunk) -> bool {
        let lo = lo.max(0);
        let hi = hi.min(self.chunks());
        let mut run = -1i64; // access is set once per run of newly mapped chunks (it costs as much as the map)
        for i in lo..hi {
            if self.mapped(i) {
                if run >= 0 && !self.commit_run(run, i) {
                    return false;
                }
                run = -1;
                continue;
            }
            let mut h = take();
            if h.is_null() {
                h = chunk_new(self.gran);
            }
            if h.is_null() || !self.map_one(i, h) {
                // SAFETY: `h` was not mapped anywhere when `map_one` failed.
                unsafe { free_chunk(h) };
                if run >= 0 {
                    self.commit_run(run, i);
                }
                return false;
            }
            if run < 0 {
                run = i;
            }
        }
        run < 0 || self.commit_run(run, hi)
    }

    /// Unmaps chunk `i` and hands back its physical chunk (null when it was not mapped).
    pub fn unmap(&mut self, i: i64) -> VmmChunk {
        if !self.mapped(i) {
            return std::ptr::null_mut();
        }
        let h = self.handles[i as usize];
        // SAFETY: the chunk maps exactly `gran` bytes at `base + i * gran` inside this range.
        if unsafe {
            hipMemUnmap(
                (self.base + i as usize * self.gran) as *mut c_void,
                self.gran,
            )
        } != hipSuccess
        {
            let _ = unsafe { hipGetLastError() };
            return std::ptr::null_mut();
        }
        self.handles[i as usize] = std::ptr::null_mut();
        h
    }

    fn map_one(&mut self, i: i64, h: VmmChunk) -> bool {
        // SAFETY: the chunk maps exactly `gran` bytes at `base + i * gran` inside this range.
        let rc = unsafe {
            hipMemMap(
                (self.base + i as usize * self.gran) as *mut c_void,
                self.gran,
                0,
                h,
                0,
            )
        };
        if rc != hipSuccess {
            eprintln!(
                "talus-hip vmm: hipMemMap(chunk={i}, gran={}) failed: {rc:?}",
                self.gran
            );
            let _ = unsafe { hipGetLastError() };
            return false;
        }
        self.handles[i as usize] = h;
        true
    }

    fn set_access(&self, lo: i64, hi: i64) -> bool {
        if hi <= lo {
            return true;
        }
        let mut dev: i32 = 0;
        // SAFETY: `dev` is a valid out-param.
        if unsafe { hipGetDevice(&mut dev) } != hipSuccess {
            return false;
        }
        let d = hipMemAccessDesc {
            location: hipMemLocation {
                mem_type: hipMemLocationTypeDevice,
                id: dev,
            },
            flags: hipMemAccessFlagsProtReadWrite,
        };
        // SAFETY: the range covers `(hi - lo) * gran` readable+writable bytes inside this reservation.
        let rc = unsafe {
            hipMemSetAccess(
                (self.base + lo as usize * self.gran) as *mut c_void,
                (hi - lo) as usize * self.gran,
                &d,
                1,
            )
        };
        if rc != hipSuccess {
            eprintln!(
                "talus-hip vmm: hipMemSetAccess(lo={lo}, hi={hi}, gran={}) failed on device {dev}: {rc:?}",
                self.gran
            );
            let _ = unsafe { hipGetLastError() };
            return false;
        }
        true
    }

    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed
    /// again, so no chunk counts as mapped without access.
    fn commit_run(&mut self, lo: i64, hi: i64) -> bool {
        if self.set_access(lo, hi) {
            return true;
        }
        for c in lo..hi {
            // SAFETY: each handle came from `chunk_new`/`map_one` and is released exactly once here.
            unsafe { free_chunk(self.unmap(c)) };
        }
        false
    }
}
