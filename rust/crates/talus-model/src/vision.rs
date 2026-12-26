//! Shared pure-Rust vision tower wrapper (`tk_vision_*`), LRU row cache, and
//! Qwen-VL / Qwen3.5 interleaved M-RoPE grid builder.
//!
//! Reusable across multimodal engines (`sensenova`, `qwen4exp`, `gemma4`, and future
//! VLMs) so non-kernel vision orchestration lives in one place in Rust.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::sync::Arc;

use talus_sched::vision_worker::{LruRowCache, RowBuf};

pub use crate::qwen4exp::vision::MappedRows;

/// Static geometry reported by `tk_vision_info`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionTowerInfo {
    pub out_dim: usize,
    pub layers: usize,
    pub width: usize,
    pub patch: usize,
    pub merge: usize,
    pub align: usize,
    pub min_tokens: usize,
    pub max_tokens: usize,
    pub device_bytes: usize,
}

/// One encoded visual block (either a still image or a 2-frame temporal video patch):
/// `n = nx * ny` rows of `out_dim` FP32 embeddings in coherent mapped memory.
pub struct EncodedVisual {
    pub rows: Arc<MappedRows>,
    pub n: usize,
    pub nx: usize,
    pub ny: usize,
    pub out_dim: usize,
}

impl EncodedVisual {
    #[inline]
    pub fn dev_ptr(&self) -> Option<*const f32> {
        self.rows.dev_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        self.rows.as_slice()
    }
}

impl RowBuf for EncodedVisual {
    #[inline]
    fn byte_len(&self) -> usize {
        self.n * self.out_dim * std::mem::size_of::<f32>()
    }
}

type AllocDevFn = unsafe extern "C" fn(*mut c_void, LibcLong) -> *mut f32;
type LibcLong = std::os::raw::c_long;

type FnLoad = unsafe extern "C" fn(*const c_char, LibcLong, *mut c_char, usize) -> *mut c_void;
type FnInfo = unsafe extern "C" fn(*const c_void, *mut LibcLong) -> LibcLong;
type FnEncodeDev = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    LibcLong,
    LibcLong,
    *mut f32,
    *mut LibcLong,
    *mut LibcLong,
    *mut c_char,
    usize,
) -> LibcLong;
type FnEncodeRawDevBounded = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    LibcLong,
    LibcLong,
    LibcLong,
    AllocDevFn,
    *mut c_void,
    *mut LibcLong,
    *mut LibcLong,
    *mut LibcLong,
    *mut c_char,
    usize,
) -> LibcLong;
type FnEncodePairDev = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    *const u8,
    LibcLong,
    LibcLong,
    *mut f32,
    *mut LibcLong,
    *mut LibcLong,
    *mut c_char,
    usize,
) -> LibcLong;
type FnDestroy = unsafe extern "C" fn(*mut c_void);

#[cfg(unix)]
unsafe fn dlsym_vision<T: Copy>(name: &str) -> Option<T> {
    extern "C" {
        fn dlopen(filename: *const c_char, flags: std::os::raw::c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: std::os::raw::c_int = 2;
    const RTLD_NOLOAD: std::os::raw::c_int = 4;

    let cname = CString::new(name).ok()?;
    // 1. Try RTLD_DEFAULT first (if linked or loaded with RTLD_GLOBAL).
    let ptr = dlsym(std::ptr::null_mut(), cname.as_ptr());
    if !ptr.is_null() {
        return Some(std::mem::transmute_copy(&ptr));
    }
    // 2. Look inside already-loaded `libtalus_kernels_common.so` / `TALUS_KERNELS_LIB` / `libtalus_kernels.so`.
    let mut cands: Vec<String> = Vec::new();
    if let Ok(p) = std::env::var("TALUS_KERNELS_LIB") {
        if !p.is_empty() {
            cands.push(p);
        }
    }
    if let Ok(dir) = std::env::var("TALUS_KERNELS_PREBUILT") {
        if !dir.is_empty() {
            cands.push(format!("{dir}/libtalus_kernels_common.so"));
            cands.push(format!("{dir}/libtalus_kernels.so"));
        }
    }
    cands.push("libtalus_kernels_common.so".to_string());
    cands.push("libtalus_kernels.so".to_string());
    for cand in cands {
        let Ok(cpath) = CString::new(cand.as_bytes()) else {
            continue;
        };
        let h = dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_NOLOAD);
        if !h.is_null() {
            let p = dlsym(h, cname.as_ptr());
            if !p.is_null() {
                return Some(std::mem::transmute_copy(&p));
            }
        }
    }
    None
}

#[cfg(not(unix))]
unsafe fn dlsym_vision<T: Copy>(_name: &str) -> Option<T> {
    None
}

struct AllocCtx {
    rows: Option<MappedRows>,
}

unsafe extern "C" fn alloc_mapped_cb(ctx: *mut c_void, nfloats: LibcLong) -> *mut f32 {
    if ctx.is_null() || nfloats <= 0 {
        return std::ptr::null_mut();
    }
    let state = &mut *ctx.cast::<AllocCtx>();
    let Some(mut m) = MappedRows::alloc_mapped(nfloats as usize) else {
        return std::ptr::null_mut();
    };
    let Some(dev) = m.dev_mut_ptr() else {
        return std::ptr::null_mut();
    };
    state.rows = Some(m);
    dev
}

/// Pure-Rust handle over the GPU `tk_vision_*` tower with an LRU row cache.
///
/// Supports:
/// - Still-image raw decode + smart_resize + encode with custom `(min_tokens, max_tokens)` bounds
/// - Pre-resized RGB8 single-frame encode
/// - Pre-resized RGB8 2-frame temporal pair encode (for Qwen3.5/Qwen3-VL video conv3d)
pub struct NativeVisionTower {
    handle: *mut c_void,
    info: VisionTowerInfo,
    encode_dev: FnEncodeDev,
    encode_raw_dev_bounded: FnEncodeRawDevBounded,
    encode_pair_dev: Option<FnEncodePairDev>,
    destroy: FnDestroy,
    cache: LruRowCache<String, Arc<EncodedVisual>>,
}

// SAFETY: `tk_vision_t` is accessed sequentially through `&mut self`.
unsafe impl Send for NativeVisionTower {}

impl Drop for NativeVisionTower {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl NativeVisionTower {
    /// Load `mmproj` using the already-loaded `libtalus_kernels.so` (`RTLD_DEFAULT`).
    pub fn open(mmproj: &Path, max_patches: usize, cache_bytes: usize) -> Result<Self, String> {
        let (load, info_fn, encode_dev, encode_raw_dev_bounded, encode_pair_dev, destroy) = unsafe {
            let load: FnLoad = dlsym_vision("tk_vision_load")
                .ok_or_else(|| "libtalus_kernels lacks tk_vision_load".to_string())?;
            let info_fn: FnInfo = dlsym_vision("tk_vision_info")
                .ok_or_else(|| "libtalus_kernels lacks tk_vision_info".to_string())?;
            let encode_dev: FnEncodeDev = dlsym_vision("tk_vision_encode_dev")
                .ok_or_else(|| "libtalus_kernels lacks tk_vision_encode_dev".to_string())?;
            let encode_raw_dev_bounded: FnEncodeRawDevBounded =
                dlsym_vision("tk_vision_encode_raw_dev_bounded").ok_or_else(|| {
                    "libtalus_kernels lacks tk_vision_encode_raw_dev_bounded (rebuild libtalus_kernels.so)"
                        .to_string()
                })?;
            let encode_pair_dev: Option<FnEncodePairDev> =
                dlsym_vision("tk_vision_encode_pair_dev");
            let destroy: FnDestroy = dlsym_vision("tk_vision_destroy")
                .ok_or_else(|| "libtalus_kernels lacks tk_vision_destroy".to_string())?;
            (
                load,
                info_fn,
                encode_dev,
                encode_raw_dev_bounded,
                encode_pair_dev,
                destroy,
            )
        };

        let cpath = CString::new(mmproj.to_string_lossy().as_bytes())
            .map_err(|_| "mmproj path contains interior NUL".to_string())?;
        let mut err = [0 as c_char; 512];
        let handle = unsafe {
            load(
                cpath.as_ptr(),
                max_patches as LibcLong,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if handle.is_null() {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned() };
            return Err(format!("tk_vision_load({}): {msg}", mmproj.display()));
        }

        let mut raw8 = [0 as LibcLong; 8];
        let device_bytes = unsafe { info_fn(handle, raw8.as_mut_ptr()) }.max(0) as usize;
        let info = VisionTowerInfo {
            out_dim: raw8[0].max(0) as usize,
            layers: raw8[1].max(0) as usize,
            width: raw8[2].max(0) as usize,
            patch: raw8[3].max(0) as usize,
            merge: raw8[4].max(0) as usize,
            align: raw8[5].max(0) as usize,
            min_tokens: raw8[6].max(0) as usize,
            max_tokens: raw8[7].max(0) as usize,
            device_bytes,
        };

        Ok(Self {
            handle,
            info,
            encode_dev,
            encode_raw_dev_bounded,
            encode_pair_dev,
            destroy,
            cache: LruRowCache::new(cache_bytes),
        })
    }

    pub fn info(&self) -> VisionTowerInfo {
        self.info
    }

    pub fn clear_cache(&mut self) -> usize {
        self.cache.clear()
    }

    pub fn cache_bytes(&self) -> usize {
        self.cache.bytes()
    }

    pub fn reclaim_cache(&mut self, target_bytes: usize) -> usize {
        self.cache.reclaim_bytes(target_bytes)
    }

    /// Encode a raw compressed still image (JPEG/PNG/BMP/GIF) with custom `(min_tokens, max_tokens)`
    /// smart_resize bounds, cached under `cache_key`.
    pub fn encode_raw_bounded(
        &mut self,
        cache_key: &str,
        bytes: &[u8],
        min_tokens: usize,
        max_tokens: usize,
    ) -> Result<Arc<EncodedVisual>, String> {
        if let Some(hit) = self.cache.get(&cache_key.to_string()) {
            return Ok(hit.clone());
        }
        let mut alloc_ctx = AllocCtx { rows: None };
        let mut nfloats: LibcLong = 0;
        let mut nx: LibcLong = 0;
        let mut ny: LibcLong = 0;
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            (self.encode_raw_dev_bounded)(
                self.handle,
                bytes.as_ptr(),
                bytes.len() as LibcLong,
                min_tokens as LibcLong,
                max_tokens as LibcLong,
                alloc_mapped_cb,
                (&mut alloc_ctx as *mut AllocCtx).cast::<c_void>(),
                &mut nfloats,
                &mut nx,
                &mut ny,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc < 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned() };
            return Err(msg);
        }
        let rows = alloc_ctx
            .rows
            .ok_or_else(|| "vision: mapped allocation missing after encode".to_string())?;
        let vis = Arc::new(EncodedVisual {
            rows: Arc::new(rows),
            n: rc as usize,
            nx: nx as usize,
            ny: ny as usize,
            out_dim: self.info.out_dim,
        });
        self.cache.put(cache_key.to_string(), vis.clone());
        Ok(vis)
    }

    /// Encode a pre-resized RGB8 image (`w` and `h` multiples of `info.align`).
    pub fn encode_rgb(
        &mut self,
        cache_key: &str,
        rgb: &[u8],
        w: usize,
        h: usize,
    ) -> Result<Arc<EncodedVisual>, String> {
        if let Some(hit) = self.cache.get(&cache_key.to_string()) {
            return Ok(hit.clone());
        }
        let align = self.info.align.max(1);
        if w == 0 || h == 0 || !w.is_multiple_of(align) || !h.is_multiple_of(align) {
            return Err(format!("vision: {w}x{h} is not aligned to {align}"));
        }
        if rgb.len() != w * h * 3 {
            return Err(format!(
                "vision: RGB8 buffer len {} != {}x{}x3",
                rgb.len(),
                w,
                h
            ));
        }
        let pred_rows = (w / align) * (h / align);
        let pred_floats = pred_rows * self.info.out_dim;
        let mut mapped = MappedRows::alloc_mapped(pred_floats)
            .ok_or_else(|| "vision: hipHostMallocMapped failed".to_string())?;
        let dst_dev = mapped
            .dev_mut_ptr()
            .ok_or_else(|| "vision: no device pointer for mapped rows".to_string())?;
        let mut nx: LibcLong = 0;
        let mut ny: LibcLong = 0;
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            (self.encode_dev)(
                self.handle,
                rgb.as_ptr(),
                w as LibcLong,
                h as LibcLong,
                dst_dev,
                &mut nx,
                &mut ny,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc < 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned() };
            return Err(msg);
        }
        let vis = Arc::new(EncodedVisual {
            rows: Arc::new(mapped),
            n: rc as usize,
            nx: nx as usize,
            ny: ny as usize,
            out_dim: self.info.out_dim,
        });
        self.cache.put(cache_key.to_string(), vis.clone());
        Ok(vis)
    }

    /// Encode a 2-frame temporal video patch pair (`rgb_a`, `rgb_b` of identical aligned `w x h`).
    pub fn encode_pair_rgb(
        &mut self,
        cache_key: &str,
        rgb_a: &[u8],
        rgb_b: &[u8],
        w: usize,
        h: usize,
    ) -> Result<Arc<EncodedVisual>, String> {
        if let Some(hit) = self.cache.get(&cache_key.to_string()) {
            return Ok(hit.clone());
        }
        let Some(encode_pair_dev) = self.encode_pair_dev else {
            return Err(
                "libtalus_kernels lacks tk_vision_encode_pair_dev (rebuild libtalus_kernels.so)"
                    .to_string(),
            );
        };
        let align = self.info.align.max(1);
        if w == 0 || h == 0 || !w.is_multiple_of(align) || !h.is_multiple_of(align) {
            return Err(format!(
                "vision: video frame {w}x{h} is not aligned to {align}"
            ));
        }
        let expect = w * h * 3;
        if rgb_a.len() != expect || rgb_b.len() != expect {
            return Err(format!(
                "vision: RGB8 pair buffer lens ({}, {}) != {expect}",
                rgb_a.len(),
                rgb_b.len()
            ));
        }
        let pred_rows = (w / align) * (h / align);
        let pred_floats = pred_rows * self.info.out_dim;
        let mut mapped = MappedRows::alloc_mapped(pred_floats)
            .ok_or_else(|| "vision: hipHostMallocMapped failed".to_string())?;
        let dst_dev = mapped
            .dev_mut_ptr()
            .ok_or_else(|| "vision: no device pointer for mapped rows".to_string())?;
        let mut nx: LibcLong = 0;
        let mut ny: LibcLong = 0;
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            encode_pair_dev(
                self.handle,
                rgb_a.as_ptr(),
                rgb_b.as_ptr(),
                w as LibcLong,
                h as LibcLong,
                dst_dev,
                &mut nx,
                &mut ny,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc < 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned() };
            return Err(msg);
        }
        let vis = Arc::new(EncodedVisual {
            rows: Arc::new(mapped),
            n: rc as usize,
            nx: nx as usize,
            ny: ny as usize,
            out_dim: self.info.out_dim,
        });
        self.cache.put(cache_key.to_string(), vis.clone());
        Ok(vis)
    }
}

/// Grid dimensions `(nx, ny)` for one visual block spliced into a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisualSpan {
    /// Start token index in the expanded token sequence.
    pub token_start: usize,
    /// Width in merged visual tokens (`w / align`).
    pub nx: usize,
    /// Height in merged visual tokens (`h / align`).
    pub ny: usize,
}

impl VisualSpan {
    #[inline]
    pub fn n_tokens(&self) -> usize {
        self.nx * self.ny
    }
}

/// Build an interleaved M-RoPE `[seq_len * 3]` `(t, h, w)` position table for Qwen3.5 / Qwen3-VL.
///
/// Each text token gets `(p, p, p)` and advances `p += 1`. Each visual block (still image OR
/// individual 2-frame `<timestamp><|vision_start|><|video_pad|>*N<|vision_end|>` video block)
/// gets `(p, p + y, p + x)` for `y in 0..ny, x in 0..nx`, and advances `p += max(nx, ny)`.
pub fn build_qwen_mrope_table(seq_len: usize, spans: &[VisualSpan]) -> Result<Vec<i32>, String> {
    let mut table = vec![0i32; seq_len * 3];
    let mut pos: i32 = 0;
    let mut idx = 0usize;
    let mut span_i = 0usize;

    while idx < seq_len {
        if span_i < spans.len() && spans[span_i].token_start == idx {
            let sp = spans[span_i];
            let n = sp.n_tokens();
            if idx + n > seq_len {
                return Err(format!(
                    "visual span at {idx} (len {n}) exceeds sequence length {seq_len}"
                ));
            }
            for j in 0..n {
                let y = (j / sp.nx) as i32;
                let x = (j % sp.nx) as i32;
                let base = (idx + j) * 3;
                table[base] = pos;
                table[base + 1] = pos + y;
                table[base + 2] = pos + x;
            }
            pos += sp.nx.max(sp.ny) as i32;
            idx += n;
            span_i += 1;
        } else {
            let base = idx * 3;
            table[base] = pos;
            table[base + 1] = pos;
            table[base + 2] = pos;
            pos += 1;
            idx += 1;
        }
    }
    if span_i != spans.len() {
        return Err(format!(
            "unconsumed visual spans ({span_i} of {} placed)",
            spans.len()
        ));
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrope_table_text_and_visual_span() {
        // 2 text tokens, then a 2x3 visual span (6 tokens), then 1 text token -> total 9 tokens.
        let spans = [VisualSpan {
            token_start: 2,
            nx: 2,
            ny: 3,
        }];
        let tab = build_qwen_mrope_table(9, &spans).unwrap();
        assert_eq!(&tab[0..6], &[0, 0, 0, 1, 1, 1]);
        // Visual span starts at pos = 2: (t=2, h=2+y, w=2+x)
        assert_eq!(&tab[6..9], &[2, 2, 2]); // (0, 0)
        assert_eq!(&tab[9..12], &[2, 2, 3]); // (0, 1)
        assert_eq!(&tab[12..15], &[2, 3, 2]); // (1, 0)
        assert_eq!(&tab[15..18], &[2, 3, 3]); // (1, 1)
        assert_eq!(&tab[18..21], &[2, 4, 2]); // (2, 0)
        assert_eq!(&tab[21..24], &[2, 4, 3]); // (2, 1)
                                              // Next text token advances by max(2, 3) = 3 -> pos = 5
        assert_eq!(&tab[24..27], &[5, 5, 5]);
    }
}
