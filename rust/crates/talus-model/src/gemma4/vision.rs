//! The gemma4 native vision sidecar: the `tk_gemma4v_*` tower behind a row cache
//! and the GENI `@raw` frame plan.  talus-server owns the prompt expansion (its
//! family-aware splice turns each template `<|image|>` into `<|image>` + rows x
//! `<|image|>` + `<image|>` with gufo's resize prediction); [`expand_ids`] is the
//! engine-side sibling for standalone prompts, and both funnel into the same
//! scan-based row injector in `engine.rs`.
//!
//! Wire contract (talus-server's GENI/BGENI `@raw` form): the request line carries
//! `img_keys=` (per picture, the first 8 bytes of SHA-256 hex), `img_bytes=` (the
//! frame's per-picture byte lengths) and `img_px=` (the server's predicted resized
//! sizes, for the row-count check); the frame itself follows the line with no
//! newline.  The tower decodes + resizes each picture under the default soft-token
//! budget; the engine expands the placeholders to the tower's actual rows, so a
//! prediction that drifts from the tower fails the request instead of corrupting
//! the prompt.
//!
//! Token ids: gemma-4's vocabulary carries `<|image>` (start), `<|image|>` (the
//! soft placeholder the chat template writes per picture) and `<image|>` (end).
//! The ids are checkpoint constants, like the geometry constants across this
//! engine; [`expand_ids`] fails loudly when the prompt does not carry exactly one
//! soft token per picture.

use std::collections::HashMap;
use std::path::Path;

use talus_kernels_sys::LibTalusKernels;

use crate::qwen4exp::vision::MappedRows;

/// `<|image>` — the start marker gufo's prompt builder wraps each picture in.
pub const IMG_START: i32 = 255999;
/// `<|image|>` — the soft placeholder (one per picture out of the chat template).
pub const IMG_SOFT: i32 = 258880;
/// `<image|>` — the end marker.
pub const IMG_END: i32 = 258882;
/// The default `max_soft_tokens` budget (Gemma4ImageProcessor's default).
pub const SOFT_TOKENS: u32 = 280;
/// Resize granularity: patch 16 x pool 3.
pub const ALIGN: i32 = 48;

/// One encoded picture: the rows in coherent mapped memory (zero-copy for the
/// prefill embed) and how many of its `width`-wide rows are live.
pub struct VisionPic {
    pub rows: std::sync::Arc<MappedRows>,
    pub n: usize,
    pub width: usize,
}

impl VisionPic {
    /// The device pointer the prefill D2D copies read from (None on the non-HIP
    /// fallback backing, which the engine then uploads like a host slice).
    pub fn dev_ptr(&self) -> Option<*const f32> {
        self.rows.dev_ptr()
    }
}

/// A picture's placement in the expanded prompt: `pos` is the first soft row slot
/// (the token after the start marker), `n` rows follow.
pub struct PicSpan {
    pub pos: usize,
    pub n: usize,
    pub pic: std::sync::Arc<VisionPic>,
}

struct CacheEntry {
    pic: std::sync::Arc<VisionPic>,
}

/// The tower handle plus the engine-side row cache (keyed by the server's picture
/// keys; a repeat sighting skips decode+resize+encode entirely).
pub struct Gemma4Vision {
    encode: unsafe extern "C" fn(
        *mut std::ffi::c_void,
        *const u8,
        i64,
        *mut f32,
        i64,
        i64,
        *mut std::os::raw::c_char,
        usize,
    ) -> i64,
    last_phase: unsafe extern "C" fn(*const std::ffi::c_void, *mut f64, *mut f64),
    destroy: unsafe extern "C" fn(*mut std::ffi::c_void),
    resident_sym: Option<unsafe extern "C" fn(*const std::ffi::c_void) -> usize>,
    handle: *mut std::ffi::c_void,
    width: usize,
    soft_tokens: u32,
    cache: HashMap<String, CacheEntry>,
    order: Vec<String>,
    cap_bytes: usize,
    /// Row-cache hits since load (the `VROW` fourth field).
    hits: u64,
    /// Per-request image-row cap (`TALUS_VISION_MAX_ROWS`, same name and default as
    /// the qwen encoder's): every picture's rows count, cache hits included.
    max_rows: usize,
}

impl Drop for Gemma4Vision {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: the handle came from `load` and is destroyed exactly once.
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl Gemma4Vision {
    /// Opens the sidecar for a text model of `width` (the LM's n_embd; the tower
    /// rejects a mismatched projection_dim).  Every `tk_gemma4v_*` symbol must be
    /// present — a library without the tower is an Err, never a silent disable.
    pub fn open(
        tk: &LibTalusKernels,
        mmproj: &Path,
        width: usize,
        cap_bytes: usize,
    ) -> Result<Self, String> {
        let (Some(load), Some(encode), Some(last_phase), Some(destroy)) = (
            tk.tk_gemma4v_load,
            tk.tk_gemma4v_encode,
            tk.tk_gemma4v_last_phase_ms,
            tk.tk_gemma4v_destroy,
        ) else {
            return Err("libtalus_kernels has no tk_gemma4v_* symbols".into());
        };
        let path = std::ffi::CString::new(mmproj.to_string_lossy().as_bytes())
            .map_err(|_| "mmproj path is not valid UTF-8".to_string())?;
        let mut err = [0i8; 512];
        let handle = unsafe { load(path.as_ptr(), width as i64, err.as_mut_ptr(), err.len()) };
        if handle.is_null() {
            let cstr = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) };
            return Err(format!(
                "gemma4v: {}: {}",
                mmproj.display(),
                cstr.to_string_lossy()
            ));
        }
        Ok(Self {
            encode,
            last_phase,
            destroy,
            resident_sym: tk.tk_gemma4v_resident,
            handle,
            width,
            soft_tokens: SOFT_TOKENS,
            cache: HashMap::new(),
            order: Vec::new(),
            cap_bytes: cap_bytes.max(1),
            hits: 0,
            max_rows: std::env::var("TALUS_VISION_MAX_ROWS")
                .ok()
                .and_then(|s| s.parse().ok())
                .filter(|n| *n > 0)
                .unwrap_or(16384),
        })
    }

    pub fn soft_tokens(&self) -> u32 {
        self.soft_tokens
    }

    /// Device bytes resident in the tower (reporting).
    pub fn resident_bytes(&self) -> usize {
        match self.resident_sym {
            Some(f) => unsafe { f(self.handle) },
            None => 0,
        }
    }

    /// The last encode's phase split (host prep ms, device tower ms).
    pub fn last_phase_ms(&self) -> (f64, f64) {
        let mut prep = -1.0;
        let mut tower = -1.0;
        // SAFETY: two doubles out; the handle is live for the engine's duration.
        unsafe { (self.last_phase)(self.handle as *const _, &mut prep, &mut tower) };
        (prep, tower)
    }

    /// `VROW <row_bytes> <row_cap> <entries> <hits> <tower_bytes> <floor_bytes>` —
    /// the server's memory-facing surfaces read it instance-wide (the bus router
    /// keeps no queue for it).  Floor is 0: this engine claims no pressure floor.
    pub fn vrow_line(&self) -> String {
        let bytes: usize = self
            .cache
            .values()
            .map(|e| e.pic.n * e.pic.width * std::mem::size_of::<f32>())
            .sum();
        format!(
            "VROW {} {} {} {} {} 0",
            bytes,
            self.cap_bytes,
            self.cache.len(),
            self.hits,
            self.resident_bytes()
        )
    }

    /// One GENI request's pictures: split the frame by `img_bytes`, encode each
    /// miss under the row cache, and check the server's `img_px` predictions
    /// against the tower's actual grids.  Returns the pictures in prompt order.
    pub fn plan(
        &mut self,
        keys_csv: &str,
        lens_csv: &str,
        px_csv: Option<&str>,
        frame: &[u8],
    ) -> Result<Vec<std::sync::Arc<VisionPic>>, String> {
        let keys: Vec<&str> = keys_csv.split(',').filter(|s| !s.is_empty()).collect();
        let lens: Vec<u64> = lens_csv
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse()
                    .map_err(|_| format!("img_bytes: bad length {s:?}"))
            })
            .collect::<Result<_, String>>()?;
        if keys.len() != lens.len() || keys.is_empty() {
            return Err(format!(
                "img_keys/img_bytes disagree ({} keys, {} lengths)",
                keys.len(),
                lens.len()
            ));
        }
        let total: u64 = lens.iter().sum();
        if total as usize > frame.len() {
            return Err(format!(
                "the @raw frame carries {} bytes, img_bytes asks for {total}",
                frame.len()
            ));
        }
        let px: Vec<Option<(i32, i32)>> = match px_csv {
            Some(csv) => csv
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| {
                    let (w, h) = s
                        .split_once('x')
                        .ok_or_else(|| format!("img_px: bad size {s:?}"))?;
                    Ok::<_, String>(Some((
                        w.parse()
                            .map_err(|_| format!("img_px: bad width in {s:?}"))?,
                        h.parse()
                            .map_err(|_| format!("img_px: bad height in {s:?}"))?,
                    )))
                })
                .collect::<Result<_, _>>()?,
            None => vec![None; keys.len()],
        };
        if px.len() != keys.len() {
            return Err("img_px and img_keys disagree".into());
        }
        let mut out = Vec::with_capacity(keys.len());
        let mut off = 0usize;
        for (i, (key, &len)) in keys.iter().zip(lens.iter()).enumerate() {
            let bytes = &frame[off..off + len as usize];
            off += len as usize;
            let pic = self.encode_one(key, bytes, px[i])?;
            out.push(pic);
        }
        let total: usize = out.iter().map(|p| p.n).sum();
        if total > self.max_rows {
            return Err(format!(
                "the pictures need {total} rows; this engine takes at most {} per \
                 request (every picture counts, cached ones included) - retrying the same \
                 pictures cannot succeed: send fewer or smaller pictures, start a fresh \
                 conversation so older pictures stop riding along, or raise the cap \
                 (\"max_rows\" in talus-server's vision config, or TALUS_VISION_MAX_ROWS \
                 in the engine's environment)",
                self.max_rows
            ));
        }
        Ok(out)
    }

    /// Cache hit or tower encode for one picture.
    fn encode_one(
        &mut self,
        key: &str,
        bytes: &[u8],
        expect_px: Option<(i32, i32)>,
    ) -> Result<std::sync::Arc<VisionPic>, String> {
        if let Some(e) = self.cache.remove(key) {
            self.order.retain(|k| k != key);
            self.order.push(key.to_string());
            self.hits += 1;
            let pic = e.pic.clone();
            self.cache
                .insert(key.to_string(), CacheEntry { pic: pic.clone() });
            return Ok(pic);
        }
        // The budget bounds the pooled rows: (w/48)*(h/48) <= soft_tokens exactly
        // (the resize floors both sides under the patch budget), so the mapped
        // allocation never needs to grow.
        let cap_rows = self.soft_tokens as usize;
        let mut mapped = MappedRows::alloc_mapped(cap_rows * self.width)
            .ok_or_else(|| "gemma4v: no coherent mapped memory for the vision rows".to_string())?;
        let n = unsafe {
            let errlen = 256;
            let mut err = vec![0i8; errlen];
            let rc = (self.encode)(
                self.handle,
                bytes.as_ptr(),
                bytes.len() as i64,
                mapped.dev_mut_ptr().unwrap_or(std::ptr::null_mut()),
                cap_rows as i64,
                self.soft_tokens as i64,
                err.as_mut_ptr(),
                errlen,
            );
            if rc < 0 {
                let cstr = std::ffi::CStr::from_ptr(err.as_ptr());
                return Err(format!("gemma4v encode: {}", cstr.to_string_lossy()));
            }
            rc as usize
        };
        if n == 0 || n > cap_rows {
            return Err(format!("gemma4v: encoder returned {n} rows"));
        }
        if let Some((pw, ph)) = expect_px {
            let want = (pw as usize / ALIGN as usize) * (ph as usize / ALIGN as usize);
            if want != n {
                return Err(format!(
                    "the server predicted {want} rows for a {pw}x{ph} picture; the tower produced {n}"
                ));
            }
        }
        let pic = std::sync::Arc::new(VisionPic {
            rows: std::sync::Arc::new(mapped),
            n,
            width: self.width,
        });
        // Row cache: byte-capped, oldest-out on overflow (the entries are small;
        // a 256-row picture is ~2.9 MiB of f32).  The newest entry always survives.
        self.order.push(key.to_string());
        self.cache
            .insert(key.to_string(), CacheEntry { pic: pic.clone() });
        loop {
            let used: usize = self
                .cache
                .values()
                .map(|e| e.pic.n * e.pic.width * std::mem::size_of::<f32>())
                .sum();
            if used <= self.cap_bytes || self.cache.len() <= 1 {
                break;
            }
            let oldest = self.order.remove(0);
            self.cache.remove(&oldest);
        }
        Ok(pic)
    }
}

/// Expands the prompt: every `IMG_SOFT` placeholder (one per picture, in order)
/// becomes `IMG_START`, that picture's `n` soft rows, and `IMG_END`.  The picture
/// count must match exactly; a quoted `<|image|>` in user text trips the same
/// mismatch as qwen's splice does.  Returns the expanded ids and each picture's
/// span (the position of its first row slot).
pub fn expand_ids(
    ids: &[i32],
    pics: &[std::sync::Arc<VisionPic>],
) -> Result<(Vec<i32>, Vec<PicSpan>), String> {
    let n_soft = ids.iter().filter(|&&t| t == IMG_SOFT).count();
    if n_soft != pics.len() {
        return Err(format!(
            "the prompt carries {n_soft} <|image|> placeholders for {} pictures",
            pics.len()
        ));
    }
    let mut out = Vec::with_capacity(ids.len() + pics.iter().map(|p| p.n + 1).sum::<usize>());
    let mut spans = Vec::with_capacity(pics.len());
    let mut k = 0usize;
    for &t in ids {
        if t == IMG_SOFT {
            let pic = pics[k].clone();
            k += 1;
            out.push(IMG_START);
            let pos = out.len();
            out.resize(out.len() + pic.n, IMG_SOFT);
            out.push(IMG_END);
            spans.push(PicSpan { pos, n: pic.n, pic });
        } else {
            out.push(t);
        }
    }
    Ok((out, spans))
}

/// Picture spans for a server-expanded prompt: the serve loop's GENI ids carry
/// each picture's rows already expanded (start + n x soft + end, spliced by
/// talus-server), so injection consumes the pictures in order and the positions
/// are irrelevant to the scan-based injector.
pub fn spans(pics: Vec<std::sync::Arc<VisionPic>>) -> Vec<PicSpan> {
    pics.into_iter()
        .map(|pic| PicSpan {
            pos: 0,
            n: pic.n,
            pic,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pic(n: usize) -> std::sync::Arc<VisionPic> {
        std::sync::Arc::new(VisionPic {
            rows: std::sync::Arc::new(MappedRows::from_vec(vec![0.0; n * 4])),
            n,
            width: 4,
        })
    }

    #[test]
    fn expansion_wraps_each_placeholder() {
        let ids = vec![7, IMG_SOFT, 8, IMG_SOFT, 9];
        let pics = vec![pic(2), pic(3)];
        let (out, spans) = expand_ids(&ids, &pics).unwrap();
        assert_eq!(
            out,
            vec![
                7, IMG_START, IMG_SOFT, IMG_SOFT, IMG_END, 8, IMG_START, IMG_SOFT, IMG_SOFT,
                IMG_SOFT, IMG_END, 9
            ]
        );
        assert_eq!(spans.len(), 2);
        assert_eq!((spans[0].pos, spans[0].n), (2, 2));
        assert_eq!((spans[1].pos, spans[1].n), (7, 3));
    }

    #[test]
    fn expansion_rejects_count_mismatch() {
        let ids = vec![IMG_SOFT];
        assert!(expand_ids(&ids, &[pic(1), pic(1)]).is_err());
        assert!(expand_ids(&ids, &[]).is_err());
        let (_, spans) = expand_ids(&ids, &[pic(1)]).unwrap();
        assert_eq!(spans[0].n, 1);
    }

    #[test]
    fn text_without_images_passes_through() {
        let ids = vec![1, 2, 3];
        let (out, spans) = expand_ids(&ids, &[]).unwrap();
        assert_eq!(out, ids);
        assert!(spans.is_empty());
    }
}
