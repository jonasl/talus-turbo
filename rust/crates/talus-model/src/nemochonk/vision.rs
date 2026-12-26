//! Native Pixtral vision tower wrapper (`tkn_vision_*` in `libtalus_kernels_nemochonk.so`)
//! with an engine-side LRU row cache keyed by `talus-server`'s `img_keys` SHA-256 prefix.
//! Storage rides on [`talus_sched::vision_worker::LruRowCache`]; `VROW` lines are formatted via
//! [`talus_sched::telemetry::format_vrow_line`].

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;
use std::ptr;
use std::sync::Arc;

use talus_core_api::{CoreError, Result};
use talus_sched::vision_worker::{LruRowCache, RowBuf};

use super::ffi::Tkn;

/// Tekken `[IMG]` placeholder token ID emitted by `mistralai-NemoChonk.jinja`.
pub const IMG_TOK: i32 = 10;
/// Tekken `[IMG_END]` closing token ID appended after each image's vision embeddings.
pub const IMG_END_TOK: i32 = 13;

#[derive(Clone)]
pub struct CachedPic {
    pub rows: Arc<Vec<f32>>,
    pub n_rows: usize,
}

impl RowBuf for CachedPic {
    #[inline]
    fn byte_len(&self) -> usize {
        self.rows.len() * std::mem::size_of::<f32>()
    }
}

pub struct NemochonkVision {
    tkn: Tkn,
    ctx: *mut c_void,
    pub align: i32,
    pub longest_edge: i32,
    pub max_tokens: i32,
    pub proj_dim: usize,
    pub weight_bytes: usize,
    cache: LruRowCache<String, CachedPic>,
}

unsafe impl Send for NemochonkVision {}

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
            cache: LruRowCache::new(cap_bytes.max(32 * 1024 * 1024)),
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
    /// telemetry line (without trailing newline) for `talus-server` / `talus-tui`.
    pub fn vrow_line(&self) -> String {
        talus_sched::telemetry::format_vrow_line(
            self.cache.bytes() as u64,
            self.cache.cap() as u64,
            self.cache.entries(),
            self.cache.hits(),
            self.weight_bytes as u64,
            0,
        )
    }

    /// Trims oldest cached picture embeddings down to `target_bytes`, returning bytes freed.
    pub fn trim_cache(&mut self, target_bytes: usize) -> usize {
        self.cache.trim_to(target_bytes)
    }

    /// Reclaims `target_bytes` (`0` = all) of cached picture embeddings, returning bytes freed.
    pub fn reclaim_cache(&mut self, target_bytes: usize) -> usize {
        self.cache.reclaim_bytes(target_bytes)
    }

    /// Drop every cached picture embedding while keeping the loaded vision tower and its weights.
    ///
    /// The cache is owned by this object, so callers must serialize this with encoding (the serve
    /// loop does that by submitting the clear to its `VisionWorker`). Hits are a cumulative
    /// telemetry counter and are intentionally retained; row bytes and entries drop to zero.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Encodes `img_bytes` (or returns cached embeddings for `key`).
    /// Returns `(rows_flat, n_rows, prep_ms, tower_ms)`.
    pub fn encode_cached(
        &mut self,
        key: &str,
        img_bytes: &[u8],
    ) -> Result<(Arc<Vec<f32>>, usize, f64, f64)> {
        if let Some(hit) = self.cache.get(key) {
            return Ok((Arc::clone(&hit.rows), hit.n_rows, 0.0, 0.0));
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
        let bytes = buf.len() * std::mem::size_of::<f32>();
        let arc = Arc::new(buf);

        if !key.is_empty() && bytes <= self.cache.cap() {
            self.cache.put(
                key.to_string(),
                CachedPic {
                    rows: Arc::clone(&arc),
                    n_rows,
                },
            );
        }

        Ok((arc, n_rows, prep_ms, tower_ms))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vrow_carries_the_loaded_tower_and_pressure_floor_without_trailing_newline() {
        let line =
            talus_sched::telemetry::format_vrow_line(0, 256 * 1024 * 1024, 0, 0, 1_700_000_000, 0);
        assert_eq!(line, "VROW 0 268435456 0 0 1700000000 0");
        assert!(!line.ends_with('\n'));
    }

    #[test]
    fn row_cache_tracks_bytes_hits_and_trim() {
        let mut c: LruRowCache<String, CachedPic> = LruRowCache::new(2 * 4 * 4);
        c.put(
            "a".to_string(),
            CachedPic {
                rows: Arc::new(vec![1.0f32; 4]),
                n_rows: 1,
            },
        );
        c.put(
            "b".to_string(),
            CachedPic {
                rows: Arc::new(vec![2.0f32; 4]),
                n_rows: 1,
            },
        );
        assert_eq!(c.bytes(), 2 * 4 * 4);
        assert!(c.get("a").is_some());
        assert_eq!(c.hits(), 1);
        c.put(
            "c".to_string(),
            CachedPic {
                rows: Arc::new(vec![3.0f32; 4]),
                n_rows: 1,
            },
        );
        assert!(c.peek("b").is_none());
        assert_eq!(c.trim_to(0), 2 * 4 * 4);
        assert_eq!(c.entries(), 0);
    }
}
