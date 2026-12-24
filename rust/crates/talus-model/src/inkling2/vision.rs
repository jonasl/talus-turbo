//! Inkling-2-Mini native vision metadata & shared `LruRowCache` (`talus-sched::vision_worker`).
//!
//! Reads `mmproj-BF16.gguf` (`clip.vision.projector_type == "inkling2v"`, 23-layer ViT,
//! `patch_size = 20`, `spatial_merge_size = 2`, `align = 40`, `image_size = 640`,
//! `projection_dim = 2304`) and reuses `LruRowCache` + `format_vrow_line` for unified
//! `VROW` telemetry and cheapest-first `SHRINK` reclamation.

use std::path::Path;
use std::sync::Arc;

use talus_core_api::{CoreError, Result};
use talus_gguf::GgufFile;
use talus_sched::telemetry::format_vrow_line;
use talus_sched::vision_worker::{LruRowCache, RowBuf};

/// Cached encoded vision soft-token embeddings (`[n_rows, projection_dim]` f32).
#[derive(Debug, Clone)]
pub struct Inkling2VisionPic {
    pub n_rows: usize,
    pub hidden: usize,
    pub embeds: Vec<f32>,
}

impl RowBuf for Inkling2VisionPic {
    fn byte_len(&self) -> usize {
        self.embeds.len() * std::mem::size_of::<f32>()
    }
}

/// Parsed metadata from an Inkling-2-Mini `mmproj-*.gguf` (`inkling2v`).
#[derive(Debug, Clone)]
pub struct Inkling2VisionMeta {
    pub image_size: usize,
    pub patch_size: usize,
    pub spatial_merge: usize,
    pub hidden: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub projection_dim: usize,
    pub layer_norm_eps: f32,
}

impl Inkling2VisionMeta {
    pub fn from_gguf(path: &Path) -> Result<Self> {
        let f = GgufFile::open_header(path, None)?;
        let proj = f.get_str("clip.vision.projector_type").unwrap_or_default();
        if proj != "inkling2v" {
            return Err(CoreError::InvalidArgument {
                reason: format!("expected inkling2v mmproj, got projector_type={proj:?}"),
            });
        }
        let u = |k: &str, def: usize| f.get_u64(k).map(|v| v as usize).unwrap_or(def);
        Ok(Self {
            image_size: u("clip.vision.image_size", 640),
            patch_size: u("clip.vision.patch_size", 20),
            spatial_merge: u("clip.vision.spatial_merge_size", 2),
            hidden: u("clip.vision.embedding_length", 1024),
            n_layers: u("clip.vision.block_count", 23),
            n_heads: u("clip.vision.attention.head_count", 16),
            projection_dim: u("clip.vision.projection_dim", 2304),
            layer_norm_eps: f
                .get_f64("clip.vision.attention.layer_norm_epsilon")
                .unwrap_or(1e-5) as f32,
        })
    }

    /// Spatial alignment in pixels (`patch_size * spatial_merge = 40`).
    #[inline]
    pub fn align_px(&self) -> usize {
        self.patch_size * self.spatial_merge
    }

    /// Max soft-token rows for a single `image_size x image_size` image (`(640/40)^2 = 256`).
    #[inline]
    pub fn max_image_rows(&self) -> usize {
        let g = self.image_size / self.align_px().max(1);
        g * g
    }
}

/// Shared LRU vision row cache + metadata wrapper for Inkling-2-Mini.
pub struct Inkling2Vision {
    pub meta: Inkling2VisionMeta,
    pub cache: LruRowCache<String, Arc<Inkling2VisionPic>>,
    pub tower_bytes: u64,
    pub floor_bytes: u64,
}

impl Inkling2Vision {
    pub fn open(mmproj_path: &Path, cache_cap_bytes: usize) -> Result<Self> {
        let meta = Inkling2VisionMeta::from_gguf(mmproj_path)?;
        let tower_bytes = std::fs::metadata(mmproj_path).map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            meta,
            cache: LruRowCache::new(cache_cap_bytes),
            tower_bytes,
            floor_bytes: 0,
        })
    }

    /// Formats the unified `VROW` wire line (no trailing newline).
    pub fn vrow_line(&self) -> String {
        format_vrow_line(
            self.cache.bytes() as u64,
            self.cache.cap() as u64,
            self.cache.entries(),
            self.cache.hits(),
            self.tower_bytes,
            self.floor_bytes,
        )
    }

    /// Formats the `VGEOM` wire response (`align max_side max_tokens`).
    pub fn vgeom_line(&self) -> String {
        format!(
            "VGEOM {} {} {}",
            self.meta.align_px(),
            self.meta.image_size,
            self.meta.max_image_rows()
        )
    }

    /// Trims cached vision rows to reclaim up to `target_bytes`, returning exact freed bytes.
    pub fn trim_cache(&mut self, target_bytes: usize) -> usize {
        let before = self.cache.bytes();
        let keep = before.saturating_sub(target_bytes);
        self.cache.trim_to(keep);
        before.saturating_sub(self.cache.bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_inkling2_mmproj_metadata_parses_when_present() {
        let p = Path::new("/home/jlo/hf/unsloth/Inkling-2-Mini-GGUF/mmproj-BF16.gguf");
        if !p.exists() {
            return;
        }
        let vis = Inkling2Vision::open(p, 64 * 1024 * 1024).expect("open inkling2 mmproj");
        assert_eq!(vis.meta.patch_size, 20);
        assert_eq!(vis.meta.spatial_merge, 2);
        assert_eq!(vis.meta.align_px(), 40);
        assert_eq!(vis.meta.max_image_rows(), 256);
        assert_eq!(vis.meta.projection_dim, 2304);
        assert_eq!(vis.vgeom_line(), "VGEOM 40 640 256");
    }
}
