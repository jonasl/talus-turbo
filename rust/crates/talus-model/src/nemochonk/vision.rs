//! Native Pixtral vision tower wrapper (`tkn_vision_*` in `libtalus_kernels_nemochonk.so`)
//! with an engine-side LRU row cache keyed by `talus-server`'s `img_keys` SHA-256 prefix.

use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use talus_core_api::{CoreError, Result};

use super::ffi::Tkn;

/// Tekken `[IMG]` placeholder token ID emitted by `mistralai-NemoChonk.jinja`.
pub const IMG_TOK: i32 = 10;
/// Tekken `[IMG_END]` closing token ID appended after each image's vision embeddings.
pub const IMG_END_TOK: i32 = 13;

#[derive(Clone)]
pub struct CachedPic {
    pub rows: Arc<Vec<f32>>,
    pub n_rows: usize,
    pub bytes: usize,
}

pub struct NemochonkVision {
    tkn: Tkn,
    ctx: *mut c_void,
    pub align: i32,
    pub longest_edge: i32,
    pub max_tokens: i32,
    pub proj_dim: usize,
    pub weight_bytes: usize,
    cache: HashMap<String, CachedPic>,
    order: VecDeque<String>,
    cache_bytes: usize,
    cap_bytes: usize,
    hits: u64,
}

unsafe impl Send for NemochonkVision {}

fn format_vrow(
    row_bytes: usize,
    row_cap: usize,
    entries: usize,
    hits: u64,
    tower_bytes: usize,
    floor_bytes: usize,
) -> String {
    format!("VROW {row_bytes} {row_cap} {entries} {hits} {tower_bytes} {floor_bytes}")
}

impl Drop for NemochonkVision {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { (self.tkn.vision_destroy)(self.ctx) };
            self.ctx = ptr::null_mut();
        }
    }
}

impl NemochonkVision {
    pub fn load(tkn: Tkn, mmproj: &Path, expected_dim: usize, cap_bytes: usize) -> Result<Self> {
        let cpath = CString::new(mmproj.to_string_lossy().as_bytes()).map_err(|_| {
            CoreError::InvalidArgument {
                reason: format!("nemochonk vision: invalid path {}", mmproj.display()),
            }
        })?;
        let mut ctx: *mut c_void = ptr::null_mut();
        let mut ebuf = [0u8; 512];
        let rc = unsafe {
            (tkn.vision_load)(
                cpath.as_ptr(),
                &mut ctx,
                ebuf.as_mut_ptr() as *mut c_char,
                ebuf.len(),
            )
        };
        if rc != 0 || ctx.is_null() {
            let msg = unsafe { CStr::from_ptr(ebuf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            return Err(CoreError::KernelError {
                code: rc,
                message: format!("nemochonk vision load failed: {msg}"),
            });
        }
        let mut align: c_int = 28;
        let mut longest_edge: c_int = 1540;
        let mut max_tokens: c_int = 3079;
        let mut proj_dim: c_int = 3072;
        unsafe {
            (tkn.vision_geom)(
                ctx,
                &mut align,
                &mut longest_edge,
                &mut max_tokens,
                &mut proj_dim,
            );
        }
        if proj_dim as usize != expected_dim {
            unsafe { (tkn.vision_destroy)(ctx) };
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "nemochonk vision: mmproj projection_dim {proj_dim} != model n_embd {expected_dim}"
                ),
            });
        }
        let weight_bytes = unsafe { (tkn.vision_mem_bytes)(ctx) };
        Ok(Self {
            tkn,
            ctx,
            align,
            longest_edge,
            max_tokens,
            proj_dim: proj_dim as usize,
            weight_bytes,
            cache: HashMap::new(),
            order: VecDeque::new(),
            cache_bytes: 0,
            cap_bytes: cap_bytes.max(32 * 1024 * 1024),
            hits: 0,
        })
    }

    /// `VGEOM <align> <longest_edge> <max_tokens>` line answered to `talus-server`.
    pub fn vgeom_line(&self) -> String {
        format!(
            "VGEOM {} {} {}",
            self.align, self.longest_edge, self.max_tokens
        )
    }

    /// `VROW <row_bytes> <row_cap> <entries> <hits> <tower_bytes> <floor_bytes>`
    /// telemetry line for `talus-server` / `talus-tui`. The tower's weight arena is
    /// resident at load, even before the first image; NemoChonk does not install
    /// the pressure guard, so its floor claim is zero.
    pub fn vrow_line(&self) -> String {
        format_vrow(
            self.cache_bytes,
            self.cap_bytes,
            self.cache.len(),
            self.hits,
            self.weight_bytes,
            0,
        )
    }

    /// Drop every cached picture embedding while keeping the loaded vision tower and its weights.
    ///
    /// The cache is owned by this object, so callers must serialize this with encoding (the serve
    /// loop does that by submitting the clear to its `VisionWorker`). Hits are a cumulative
    /// telemetry counter and are intentionally retained; row bytes and entries drop to zero.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.order.clear();
        self.cache_bytes = 0;
    }

    /// Encodes `img_bytes` (or returns cached embeddings for `key`).
    /// Returns `(rows_flat, n_rows, prep_ms, tower_ms)`.
    pub fn encode_cached(
        &mut self,
        key: &str,
        img_bytes: &[u8],
    ) -> Result<(Arc<Vec<f32>>, usize, f64, f64)> {
        if let Some(hit) = self.cache.get(key).cloned() {
            self.hits += 1;
            if let Some(pos) = self.order.iter().position(|k| k == key) {
                self.order.remove(pos);
            }
            self.order.push_back(key.to_string());
            return Ok((hit.rows, hit.n_rows, 0.0, 0.0));
        }

        let max_rows = self.max_tokens as usize;
        let mut buf = vec![0.0f32; max_rows * self.proj_dim];
        let mut n_rows: c_int = 0;
        let mut prep_ms: f64 = 0.0;
        let mut tower_ms: f64 = 0.0;
        let mut ebuf = [0u8; 512];
        let rc = unsafe {
            (self.tkn.vision_encode)(
                self.ctx,
                img_bytes.as_ptr(),
                img_bytes.len(),
                buf.as_mut_ptr(),
                max_rows as c_int,
                &mut n_rows,
                &mut prep_ms,
                &mut tower_ms,
                ebuf.as_mut_ptr() as *mut c_char,
                ebuf.len(),
            )
        };
        if rc != 0 || n_rows <= 0 {
            let msg = unsafe { CStr::from_ptr(ebuf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            return Err(CoreError::KernelError {
                code: rc,
                message: format!("nemochonk vision encode failed: {msg}"),
            });
        }
        let n_rows = n_rows as usize;
        buf.truncate(n_rows * self.proj_dim);
        let bytes = buf.len() * 4;
        let arc = Arc::new(buf);

        if !key.is_empty() && bytes <= self.cap_bytes {
            while self.cache_bytes + bytes > self.cap_bytes {
                let Some(old) = self.order.pop_front() else {
                    break;
                };
                if let Some(rm) = self.cache.remove(&old) {
                    self.cache_bytes = self.cache_bytes.saturating_sub(rm.bytes);
                }
            }
            self.cache.insert(
                key.to_string(),
                CachedPic {
                    rows: Arc::clone(&arc),
                    n_rows,
                    bytes,
                },
            );
            self.order.push_back(key.to_string());
            self.cache_bytes += bytes;
        }

        Ok((arc, n_rows, prep_ms, tower_ms))
    }
}

#[cfg(test)]
mod tests {
    use super::format_vrow;

    #[test]
    fn vrow_carries_the_loaded_tower_and_pressure_floor() {
        assert_eq!(
            format_vrow(0, 256 * 1024 * 1024, 0, 0, 1_700_000_000, 0),
            "VROW 0 268435456 0 0 1700000000 0"
        );
    }
}
