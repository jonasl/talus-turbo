//! Inkling-2-Mini native vision metadata & shared `LruRowCache` (`talus-sched::vision_worker`).
//!
//! Reads `mmproj-BF16.gguf` (`clip.vision.projector_type == "inkling2v"`, 23-layer ViT,
//! `patch_size = 20`, `spatial_merge_size = 2`, `align = 40`, `image_size = 640`,
//! `projection_dim = 2304`) and reuses `LruRowCache` + `format_vrow_line` for unified
//! `VROW` telemetry and cheapest-first `SHRINK` reclamation.

use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hip_sys::{
    hipMemcpy, hipMemcpyAsync, hipMemcpyDeviceToHost, hipMemcpyHostToDevice, hipStreamSynchronize,
    hipStream_t,
};
use talus_core_api::{CoreError, Result};
use talus_gguf::{GgufFile, GgufModel};
use talus_hip::DevBuf;
use talus_sched::telemetry::format_vrow_line;
use talus_sched::vision_worker::{LruRowCache, RowBuf};

use crate::inkling2::ffi::{check_tki, Tki};

fn hip_ok(err: hip_sys::hipError_t, what: &str) -> Result<()> {
    if err.is_success() {
        Ok(())
    } else {
        Err(CoreError::HipError {
            code: err.code(),
            message: format!("inkling2-vit {what}: {}", hip_sys::error_string(err)),
        })
    }
}

fn load_f32_host(gm: &GgufModel, name: &str) -> Result<Vec<f32>> {
    let (_, loc) = gm
        .find_tensor(name)
        .ok_or_else(|| CoreError::InvalidArgument {
            reason: format!("mmproj missing tensor {name}"),
        })?;
    let raw = gm.shards()[loc.shard_idx].tensor_bytes(name)?;
    if raw.len() % 4 != 0 {
        return Err(CoreError::InvalidArgument {
            reason: format!("mmproj {name} not f32-aligned ({} bytes)", raw.len()),
        });
    }
    let mut out = vec![0.0f32; raw.len() / 4];
    unsafe {
        std::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr() as *mut u8, raw.len());
    }
    Ok(out)
}

fn upload_dev(gm: &GgufModel, name: &str) -> Result<DevBuf> {
    let (_, loc) = gm
        .find_tensor(name)
        .ok_or_else(|| CoreError::InvalidArgument {
            reason: format!("mmproj missing tensor {name}"),
        })?;
    let raw = gm.shards()[loc.shard_idx].tensor_bytes(name)?;
    let buf = DevBuf::alloc(raw.len())?;
    unsafe {
        hip_ok(
            hipMemcpy(
                buf.as_mut_ptr(),
                raw.as_ptr() as *const c_void,
                raw.len(),
                hipMemcpyHostToDevice,
            ),
            name,
        )?;
    }
    Ok(buf)
}

struct VitLayerGpu {
    ln1_w: DevBuf,
    ln1_b: DevBuf,
    q_w: DevBuf,
    q_b: DevBuf,
    k_w: DevBuf,
    k_b: DevBuf,
    v_w: DevBuf,
    v_b: DevBuf,
    o_w: DevBuf,
    o_b: DevBuf,
    ls1: DevBuf,
    ln2_w: DevBuf,
    ln2_b: DevBuf,
    up_w: DevBuf,
    up_b: DevBuf,
    dn_w: DevBuf,
    dn_b: DevBuf,
    ls2: DevBuf,
}

struct Inkling2VitGpu {
    // Host-side patchify/embed tables (tiny: ~5 MiB total)
    class_embd: Vec<f32>,
    class_pos_embd: Vec<f32>,
    patch_embd_w: Vec<f32>, // [1024, 1200]
    pos_embd_w: Vec<f32>,   // [1024, 1024] = [32, 32, 1024]
    // GPU-resident ViT tower + projector
    pre_ln_w: DevBuf,
    pre_ln_b: DevBuf,
    layers: Vec<VitLayerGpu>,
    mm1_w: DevBuf, // [4096, 4096] BF16
    mm2_w: DevBuf, // [2304, 4096] BF16
}

// Device allocations are owned exclusively by `Inkling2Vision` and moved once onto the
// dedicated `talus_sched::AsyncVisionWorker` thread; they are never shared concurrently.
unsafe impl Send for Inkling2VitGpu {}

impl Inkling2VitGpu {
    fn load(path: &Path, n_layers: usize) -> Result<Self> {
        let gm = GgufModel::open(path)?;
        let class_embd = load_f32_host(&gm, "v.class_embd")?;
        let class_pos_embd = load_f32_host(&gm, "v.class_position_embd.weight")?;
        let patch_embd_w = load_f32_host(&gm, "v.patch_embd.weight")?;
        let pos_embd_w = load_f32_host(&gm, "v.position_embd.weight")?;
        let pre_ln_w = upload_dev(&gm, "v.pre_ln.weight")?;
        let pre_ln_b = upload_dev(&gm, "v.pre_ln.bias")?;
        let mut layers = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let p = format!("v.blk.{il}.");
            layers.push(VitLayerGpu {
                ln1_w: upload_dev(&gm, &format!("{p}ln1.weight"))?,
                ln1_b: upload_dev(&gm, &format!("{p}ln1.bias"))?,
                q_w: upload_dev(&gm, &format!("{p}attn_q.weight"))?,
                q_b: upload_dev(&gm, &format!("{p}attn_q.bias"))?,
                k_w: upload_dev(&gm, &format!("{p}attn_k.weight"))?,
                k_b: upload_dev(&gm, &format!("{p}attn_k.bias"))?,
                v_w: upload_dev(&gm, &format!("{p}attn_v.weight"))?,
                v_b: upload_dev(&gm, &format!("{p}attn_v.bias"))?,
                o_w: upload_dev(&gm, &format!("{p}attn_out.weight"))?,
                o_b: upload_dev(&gm, &format!("{p}attn_out.bias"))?,
                ls1: upload_dev(&gm, &format!("{p}ls1.weight"))?,
                ln2_w: upload_dev(&gm, &format!("{p}ln2.weight"))?,
                ln2_b: upload_dev(&gm, &format!("{p}ln2.bias"))?,
                up_w: upload_dev(&gm, &format!("{p}ffn_up.weight"))?,
                up_b: upload_dev(&gm, &format!("{p}ffn_up.bias"))?,
                dn_w: upload_dev(&gm, &format!("{p}ffn_down.weight"))?,
                dn_b: upload_dev(&gm, &format!("{p}ffn_down.bias"))?,
                ls2: upload_dev(&gm, &format!("{p}ls2.weight"))?,
            });
        }
        let mm1_w = upload_dev(&gm, "mm.1.weight")?;
        let mm2_w = upload_dev(&gm, "mm.2.weight")?;
        Ok(Self {
            class_embd,
            class_pos_embd,
            patch_embd_w,
            pos_embd_w,
            pre_ln_w,
            pre_ln_b,
            layers,
            mm1_w,
            mm2_w,
        })
    }
}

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

/// Shared LRU vision row cache + lazy GPU 23-layer ViT encoder for Inkling-2-Mini.
pub struct Inkling2Vision {
    pub path: PathBuf,
    pub meta: Inkling2VisionMeta,
    pub cache: LruRowCache<String, Arc<Inkling2VisionPic>>,
    pub tower_bytes: u64,
    pub floor_bytes: u64,
    gpu: Option<Inkling2VitGpu>,
}

impl Inkling2Vision {
    pub fn open(mmproj_path: &Path, cache_cap_bytes: usize) -> Result<Self> {
        let meta = Inkling2VisionMeta::from_gguf(mmproj_path)?;
        let tower_bytes = std::fs::metadata(mmproj_path).map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            path: mmproj_path.to_path_buf(),
            meta,
            cache: LruRowCache::new(cache_cap_bytes),
            tower_bytes,
            floor_bytes: 0,
            gpu: None,
        })
    }

    /// Encode an RGB8 image (`w x h x 3`) into `[grid_h * grid_w, 2304]` F32 soft-token embeddings
    /// using the 23-layer GPU ViT (cached by `img_key` in the shared [`LruRowCache`]).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rgb(
        &mut self,
        rgb_u8: &[u8],
        w: usize,
        h: usize,
        img_key: &str,
        tki: &Tki,
        blas_handle: *mut c_void,
        stream: hipStream_t,
    ) -> Result<Arc<Inkling2VisionPic>> {
        if !img_key.is_empty() {
            if let Some(hit) = self.cache.get(img_key) {
                return Ok(hit.clone());
            }
        }
        if rgb_u8.len() < w * h * 3 || w == 0 || h == 0 {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "inkling2-vit invalid rgb buffer {} for {w}x{h}",
                    rgb_u8.len()
                ),
            });
        }
        if self.gpu.is_none() {
            self.gpu = Some(Inkling2VitGpu::load(&self.path, self.meta.n_layers)?);
        }
        let gpu = self.gpu.as_ref().unwrap();
        let patch = self.meta.patch_size;
        let merge = self.meta.spatial_merge;
        let cell = patch * merge; // 40
        let grid_w = w.div_ceil(cell);
        let grid_h = h.div_ceil(cell);
        let pw = grid_w * merge;
        let ph = grid_h * merge;
        let n_tok = grid_h * grid_w;
        let n_patches = n_tok * merge * merge;
        let s_len = n_patches + 1; // +1 for CLS
        let d = self.meta.hidden; // 1024
        let inter = d * 4; // 4096
        let n_heads = self.meta.n_heads; // 16
        let hd = d / n_heads; // 64
        let out_d = self.meta.projection_dim; // 2304
        let patch_in = 3 * patch * patch; // 1200

        // 1. Patchify + linear patch embed + bilinear 32x32 pos_embd + prepend CLS on host.
        let mut cur_host = vec![0.0f32; s_len * d];
        for j in 0..d {
            cur_host[j] = gpu.class_embd[j] + gpu.class_pos_embd[j];
        }
        let mut pos_h = vec![0i32; s_len];
        let mut pos_w = vec![0i32; s_len];
        let mut patch_vec = vec![0.0f32; patch_in];
        let g_grid = 32usize;
        let mut pi = 0usize;
        for gr in 0..grid_h {
            for gc in 0..grid_w {
                for mr in 0..merge {
                    for mc in 0..merge {
                        let mut idx = 0usize;
                        for py in 0..patch {
                            let y = gr * cell + mr * patch + py;
                            for px in 0..patch {
                                let x = gc * cell + mc * patch + px;
                                if y < h && x < w {
                                    let off = (y * w + x) * 3;
                                    patch_vec[idx] = (rgb_u8[off] as f32) * (2.0 / 255.0) - 1.0;
                                    patch_vec[idx + 1] =
                                        (rgb_u8[off + 1] as f32) * (2.0 / 255.0) - 1.0;
                                    patch_vec[idx + 2] =
                                        (rgb_u8[off + 2] as f32) * (2.0 / 255.0) - 1.0;
                                } else {
                                    patch_vec[idx] = -1.0;
                                    patch_vec[idx + 1] = -1.0;
                                    patch_vec[idx + 2] = -1.0;
                                }
                                idx += 3;
                            }
                        }
                        let ph_i = gr * merge + mr;
                        let pw_i = gc * merge + mc;
                        pos_h[pi + 1] = (ph_i + 1) as i32;
                        pos_w[pi + 1] = (pw_i + 1) as i32;

                        // Bilinear interpolation (align_corners=False) from [32, 32] to [ph, pw]
                        let fy = (ph_i as f32 + 0.5) * (g_grid as f32 / ph as f32) - 0.5;
                        let fx = (pw_i as f32 + 0.5) * (g_grid as f32 / pw as f32) - 0.5;
                        let y0 = (fy.floor() as isize).clamp(0, (g_grid - 1) as isize) as usize;
                        let y1 = (y0 + 1).min(g_grid - 1);
                        let x0 = (fx.floor() as isize).clamp(0, (g_grid - 1) as isize) as usize;
                        let x1 = (x0 + 1).min(g_grid - 1);
                        let wy = (fy - y0 as f32).clamp(0.0, 1.0);
                        let wx = (fx - x0 as f32).clamp(0.0, 1.0);
                        let w00 = (1.0 - wy) * (1.0 - wx);
                        let w01 = (1.0 - wy) * wx;
                        let w10 = wy * (1.0 - wx);
                        let w11 = wy * wx;
                        let p00 = &gpu.pos_embd_w[(y0 * g_grid + x0) * d..];
                        let p01 = &gpu.pos_embd_w[(y0 * g_grid + x1) * d..];
                        let p10 = &gpu.pos_embd_w[(y1 * g_grid + x0) * d..];
                        let p11 = &gpu.pos_embd_w[(y1 * g_grid + x1) * d..];

                        let dst = &mut cur_host[(pi + 1) * d..(pi + 2) * d];
                        for j in 0..d {
                            let wr = &gpu.patch_embd_w[j * patch_in..(j + 1) * patch_in];
                            let mut acc = 0.0f32;
                            for k in 0..patch_in {
                                acc += wr[k] * patch_vec[k];
                            }
                            dst[j] =
                                acc + w00 * p00[j] + w01 * p01[j] + w10 * p10[j] + w11 * p11[j];
                        }
                        pi += 1;
                    }
                }
            }
        }

        // 2. Axial 2D RoPE cos/sin table [S, hd]: [w_freqs, h_freqs] pairwise
        let sp_dim = hd / 2;
        let n_freq = sp_dim / 2;
        let inv_freq: Vec<f32> = (0..n_freq)
            .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / sp_dim as f32))
            .collect();
        let mut cos_h = vec![0.0f32; s_len * hd];
        let mut sin_h = vec![0.0f32; s_len * hd];
        for t in 0..s_len {
            for i in 0..n_freq {
                let aw = pos_w[t] as f32 * inv_freq[i];
                let ah = pos_h[t] as f32 * inv_freq[i];
                cos_h[t * hd + 2 * i] = aw.cos();
                cos_h[t * hd + 2 * i + 1] = aw.cos();
                sin_h[t * hd + 2 * i] = aw.sin();
                sin_h[t * hd + 2 * i + 1] = aw.sin();
                cos_h[t * hd + sp_dim + 2 * i] = ah.cos();
                cos_h[t * hd + sp_dim + 2 * i + 1] = ah.cos();
                sin_h[t * hd + sp_dim + 2 * i] = ah.sin();
                sin_h[t * hd + sp_dim + 2 * i + 1] = ah.sin();
            }
        }

        // 3. Allocate GPU scratch and run pre_ln + 23 ViT layers + 2x2 merge projector.
        let cur_dev = DevBuf::alloc(s_len * d * 4)?;
        let norm_dev = DevBuf::alloc(s_len * d * 4)?;
        let q_dev = DevBuf::alloc(s_len * d * 4)?;
        let k_dev = DevBuf::alloc(s_len * d * 4)?;
        let v_dev = DevBuf::alloc(s_len * d * 4)?;
        let attn_dev = DevBuf::alloc(s_len * d * 4)?;
        let proj_dev = DevBuf::alloc(s_len * d * 4)?;
        let mlp_dev = DevBuf::alloc(s_len * inter * 4)?;
        let cos_dev = DevBuf::alloc(s_len * hd * 4)?;
        let sin_dev = DevBuf::alloc(s_len * hd * 4)?;
        let sc_w_f16 = DevBuf::alloc(inter * inter * 2)?;
        let sc_x_f16 = DevBuf::alloc(s_len * inter * 2)?;
        let mm_mid_dev = DevBuf::alloc(n_tok * inter * 4)?;
        let out_dev = DevBuf::alloc(n_tok * out_d * 4)?;

        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    cur_dev.as_mut_ptr(),
                    cur_host.as_ptr() as *const c_void,
                    cur_host.len() * 4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "vit cur H2D",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    cos_dev.as_mut_ptr(),
                    cos_h.as_ptr() as *const c_void,
                    cos_h.len() * 4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "vit cos H2D",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    sin_dev.as_mut_ptr(),
                    sin_h.as_ptr() as *const c_void,
                    sin_h.len() * 4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "vit sin H2D",
            )?;

            check_tki(
                (tki.tki_vit_layernorm)(
                    cur_dev.as_ptr() as *const f32,
                    gpu.pre_ln_w.as_ptr() as *const f32,
                    gpu.pre_ln_b.as_ptr() as *const f32,
                    cur_dev.as_mut_ptr() as *mut f32,
                    s_len as c_int,
                    d as c_int,
                    self.meta.layer_norm_eps,
                    stream as *mut c_void,
                ),
                "vit pre_ln",
            )?;

            for lw in &gpu.layers {
                check_tki(
                    (tki.tki_vit_layernorm)(
                        cur_dev.as_ptr() as *const f32,
                        lw.ln1_w.as_ptr() as *const f32,
                        lw.ln1_b.as_ptr() as *const f32,
                        norm_dev.as_mut_ptr() as *mut f32,
                        s_len as c_int,
                        d as c_int,
                        self.meta.layer_norm_eps,
                        stream as *mut c_void,
                    ),
                    "vit ln1",
                )?;
                for (w_b, b_b, dst) in [
                    (&lw.q_w, &lw.q_b, &q_dev),
                    (&lw.k_w, &lw.k_b, &k_dev),
                    (&lw.v_w, &lw.v_b, &v_dev),
                ] {
                    check_tki(
                        (tki.tki_vit_bf16_gemm_bias)(
                            blas_handle,
                            w_b.as_ptr() as *const u16,
                            b_b.as_ptr() as *const f32,
                            norm_dev.as_ptr() as *const f32,
                            dst.as_mut_ptr() as *mut f32,
                            sc_w_f16.as_mut_ptr(),
                            sc_x_f16.as_mut_ptr(),
                            s_len as c_int,
                            d as c_int,
                            d as c_int,
                            stream as *mut c_void,
                        ),
                        "vit qkv",
                    )?;
                }
                check_tki(
                    (tki.tki_vit_rope_2d)(
                        q_dev.as_mut_ptr() as *mut f32,
                        k_dev.as_mut_ptr() as *mut f32,
                        cos_dev.as_ptr() as *const f32,
                        sin_dev.as_ptr() as *const f32,
                        s_len as c_int,
                        n_heads as c_int,
                        hd as c_int,
                        stream as *mut c_void,
                    ),
                    "vit rope_2d",
                )?;
                check_tki(
                    (tki.tki_vit_attn_bidir)(
                        q_dev.as_ptr() as *const f32,
                        k_dev.as_ptr() as *const f32,
                        v_dev.as_ptr() as *const f32,
                        attn_dev.as_mut_ptr() as *mut f32,
                        s_len as c_int,
                        n_heads as c_int,
                        hd as c_int,
                        stream as *mut c_void,
                    ),
                    "vit attn_bidir",
                )?;
                check_tki(
                    (tki.tki_vit_bf16_gemm_bias)(
                        blas_handle,
                        lw.o_w.as_ptr() as *const u16,
                        lw.o_b.as_ptr() as *const f32,
                        attn_dev.as_ptr() as *const f32,
                        proj_dev.as_mut_ptr() as *mut f32,
                        sc_w_f16.as_mut_ptr(),
                        sc_x_f16.as_mut_ptr(),
                        s_len as c_int,
                        d as c_int,
                        d as c_int,
                        stream as *mut c_void,
                    ),
                    "vit o_proj",
                )?;
                check_tki(
                    (tki.tki_vit_layerscale_add)(
                        cur_dev.as_mut_ptr() as *mut f32,
                        proj_dev.as_ptr() as *const f32,
                        lw.ls1.as_ptr() as *const f32,
                        s_len as c_int,
                        d as c_int,
                        stream as *mut c_void,
                    ),
                    "vit ls1",
                )?;
                check_tki(
                    (tki.tki_vit_layernorm)(
                        cur_dev.as_ptr() as *const f32,
                        lw.ln2_w.as_ptr() as *const f32,
                        lw.ln2_b.as_ptr() as *const f32,
                        norm_dev.as_mut_ptr() as *mut f32,
                        s_len as c_int,
                        d as c_int,
                        self.meta.layer_norm_eps,
                        stream as *mut c_void,
                    ),
                    "vit ln2",
                )?;
                check_tki(
                    (tki.tki_vit_bf16_gemm_bias)(
                        blas_handle,
                        lw.up_w.as_ptr() as *const u16,
                        lw.up_b.as_ptr() as *const f32,
                        norm_dev.as_ptr() as *const f32,
                        mlp_dev.as_mut_ptr() as *mut f32,
                        sc_w_f16.as_mut_ptr(),
                        sc_x_f16.as_mut_ptr(),
                        s_len as c_int,
                        d as c_int,
                        inter as c_int,
                        stream as *mut c_void,
                    ),
                    "vit ffn_up",
                )?;
                check_tki(
                    (tki.tki_vit_gelu_exact)(
                        mlp_dev.as_mut_ptr() as *mut f32,
                        (s_len * inter) as c_int,
                        stream as *mut c_void,
                    ),
                    "vit gelu",
                )?;
                check_tki(
                    (tki.tki_vit_bf16_gemm_bias)(
                        blas_handle,
                        lw.dn_w.as_ptr() as *const u16,
                        lw.dn_b.as_ptr() as *const f32,
                        mlp_dev.as_ptr() as *const f32,
                        proj_dev.as_mut_ptr() as *mut f32,
                        sc_w_f16.as_mut_ptr(),
                        sc_x_f16.as_mut_ptr(),
                        s_len as c_int,
                        inter as c_int,
                        d as c_int,
                        stream as *mut c_void,
                    ),
                    "vit ffn_dn",
                )?;
                check_tki(
                    (tki.tki_vit_layerscale_add)(
                        cur_dev.as_mut_ptr() as *mut f32,
                        proj_dev.as_ptr() as *const f32,
                        lw.ls2.as_ptr() as *const f32,
                        s_len as c_int,
                        d as c_int,
                        stream as *mut c_void,
                    ),
                    "vit ls2",
                )?;
            }

            // 4. Drop CLS (offset +d) -> 2x2 merged [n_tok, 4096] -> mm.1 -> GELU -> mm.2 -> [n_tok, 2304]
            let patch_states = (cur_dev.as_ptr() as *const f32).add(d);
            check_tki(
                (tki.tki_vit_bf16_gemm_bias)(
                    blas_handle,
                    gpu.mm1_w.as_ptr() as *const u16,
                    std::ptr::null(),
                    patch_states,
                    mm_mid_dev.as_mut_ptr() as *mut f32,
                    sc_w_f16.as_mut_ptr(),
                    sc_x_f16.as_mut_ptr(),
                    n_tok as c_int,
                    inter as c_int,
                    inter as c_int,
                    stream as *mut c_void,
                ),
                "vit mm.1",
            )?;
            check_tki(
                (tki.tki_vit_gelu_exact)(
                    mm_mid_dev.as_mut_ptr() as *mut f32,
                    (n_tok * inter) as c_int,
                    stream as *mut c_void,
                ),
                "vit mm gelu",
            )?;
            check_tki(
                (tki.tki_vit_bf16_gemm_bias)(
                    blas_handle,
                    gpu.mm2_w.as_ptr() as *const u16,
                    std::ptr::null(),
                    mm_mid_dev.as_ptr() as *const f32,
                    out_dev.as_mut_ptr() as *mut f32,
                    sc_w_f16.as_mut_ptr(),
                    sc_x_f16.as_mut_ptr(),
                    n_tok as c_int,
                    inter as c_int,
                    out_d as c_int,
                    stream as *mut c_void,
                ),
                "vit mm.2",
            )?;

            let mut embeds = vec![0.0f32; n_tok * out_d];
            hip_ok(
                hipMemcpyAsync(
                    embeds.as_mut_ptr() as *mut c_void,
                    out_dev.as_ptr(),
                    embeds.len() * 4,
                    hipMemcpyDeviceToHost,
                    stream,
                ),
                "vit out D2H",
            )?;
            hip_ok(hipStreamSynchronize(stream), "vit sync")?;
            let pic = Arc::new(Inkling2VisionPic {
                n_rows: n_tok,
                hidden: out_d,
                embeds,
            });
            if !img_key.is_empty() {
                self.cache.put(img_key.to_string(), Arc::clone(&pic));
            }
            Ok(pic)
        }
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
    /// Passing `0` empties the cache completely (matching `SHRINK 0 vision_cache`).
    pub fn trim_cache(&mut self, target_bytes: usize) -> usize {
        self.cache.reclaim_bytes(target_bytes)
    }

    /// Reclaims `target_bytes` (`0` = all) of cached vision rows, returning exact freed bytes.
    pub fn reclaim_cache(&mut self, target_bytes: usize) -> usize {
        self.cache.reclaim_bytes(target_bytes)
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

    #[test]
    #[ignore = "requires gfx1151 GPU + mmproj-BF16.gguf + libtalus_kernels_inkling2.so"]
    fn real_inkling2_vit_gpu_encode_160x160() {
        let p = Path::new("/home/jlo/hf/unsloth/Inkling-2-Mini-GGUF/mmproj-BF16.gguf");
        assert!(p.exists(), "missing mmproj-BF16.gguf");
        let tki = Tki::load().expect("load libtalus_kernels_inkling2.so");
        let mut blas: *mut c_void = std::ptr::null_mut();
        unsafe {
            check_tki((tki.tki_blas_create)(&mut blas), "tki_blas_create").unwrap();
        }
        let mut vis = Inkling2Vision::open(p, 64 * 1024 * 1024).unwrap();
        let w = 160usize;
        let h = 160usize;
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 3;
                rgb[o] = ((x * 255) / w) as u8;
                rgb[o + 1] = ((y * 255) / h) as u8;
                rgb[o + 2] = 128;
            }
        }
        let t0 = std::time::Instant::now();
        let pic = vis
            .encode_rgb(&rgb, w, h, "test_160x160", &tki, blas, std::ptr::null_mut())
            .expect("encode_rgb");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(pic.n_rows, 16);
        assert_eq!(pic.hidden, 2304);
        assert_eq!(pic.embeds.len(), 16 * 2304);
        assert!(pic.embeds.iter().all(|v| v.is_finite()));
        let norm: f32 = pic.embeds.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            norm > 1.0,
            "expected non-zero ViT embeddings, got norm={norm}"
        );
        // Verify LruRowCache hit on second call
        let pic2 = vis
            .encode_rgb(&rgb, w, h, "test_160x160", &tki, blas, std::ptr::null_mut())
            .expect("encode_rgb cached");
        assert_eq!(vis.cache.hits(), 1);
        assert_eq!(pic2.embeds[0], pic.embeds[0]);
        eprintln!(
            "inkling2-vit 160x160 (16 rows x 2304): {ms:.1} ms (norm={norm:.2}, cache_hits={})",
            vis.cache.hits()
        );
        unsafe {
            let _ = (tki.tki_blas_destroy)(blas);
        }
    }
}
