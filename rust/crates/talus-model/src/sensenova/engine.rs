//! Pure-Rust layer-major executor for SenseNova-Decision-4B.
//!
//! Executes one independent question per forward pass:
//! - 24 causal Gated DeltaNet layers (carrying a single reused recurrent state across token chunks)
//! - 8 bidirectional full-attention layers (Pass 1 fills a single shared layer K/V buffer with
//!   interleaved M-RoPE; Pass 2 runs chunked `tk_attn_prefill_fa_bidir` over all `0..S` keys)
//! - Readout-only `output_norm` + pure-Rust F32 prediction heads (`ClsHead` / `ScalarHead`)

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;

use talus_core_api::{CoreError, QuantType, Result};
use talus_hip::DevBuf;
use talus_kernels::{FfiConfig, FfiKernelBackend};
use talus_kernels_sys::*;

use crate::vision::{build_qwen_mrope_table, EncodedVisual, NativeVisionTower, VisualSpan};

use super::heads::{calibrated_softmax, BboxPrediction, TemporalPrediction};
use super::meta::SenseNovaMeta;
use super::weights::{
    AttnLayerWeights, DevTensor, GdnLayerWeights, SenseNovaLayerWeights, SenseNovaWeights,
};

/// Default chunk width for layer-major forward passes.
pub const DEFAULT_CHUNK: usize = 512;

/// Startup options for [`SenseNovaEngine`].
#[derive(Clone, Debug)]
pub struct SenseNovaOptions {
    pub model_path: PathBuf,
    pub mmproj_path: Option<PathBuf>,
    pub max_ctx: usize,
    pub chunk_size: usize,
    pub vision_cache_mib: usize,
}

impl Default for SenseNovaOptions {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            mmproj_path: None,
            max_ctx: 262_144,
            chunk_size: DEFAULT_CHUNK,
            vision_cache_mib: 256,
        }
    }
}

/// Task kind determining which prediction head is evaluated at the end of the forward pass.
#[derive(Clone, Debug)]
pub enum DecisionTaskKind {
    Choice { n_options: usize },
    Score { n_levels: usize },
    Noul,
    Bbox,
    Temporal { duration: f64 },
}

/// One encoded question ready for GPU execution.
pub struct DecisionQuestionInput {
    pub token_ids: Vec<u32>,
    pub visual_blocks: Vec<(VisualSpan, Arc<EncodedVisual>)>,
    /// Token indices to read out after layer 31:
    /// - Classification: `[seq_len - 1]`
    /// - Bbox: 4 marker positions
    /// - Temporal: 2 marker positions
    pub readout_positions: Vec<usize>,
    pub kind: DecisionTaskKind,
    pub has_media: bool,
}

/// Raw numeric prediction returned by [`SenseNovaEngine::forward_question`].
#[derive(Clone, Debug)]
pub enum DecisionOutput {
    Classification {
        logits: Vec<f32>,
        probabilities: Vec<f64>,
    },
    Bbox(BboxPrediction),
    Temporal(TemporalPrediction),
}

#[inline]
fn ck(tk: &LibTalusKernels, ctx: *mut tk_ctx, st: tk_status) -> Result<()> {
    if st != TK_OK {
        let msg = unsafe {
            let p = (tk.tk_last_error)(ctx);
            if p.is_null() {
                String::new()
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        return Err(CoreError::KernelError {
            code: st,
            message: msg,
        });
    }
    Ok(())
}

fn hip_h2d_async(stream: *mut c_void, dst: *mut c_void, src: &[u8]) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let e = unsafe {
        hip_sys::hipMemcpyAsync(
            dst,
            src.as_ptr().cast::<c_void>(),
            src.len(),
            hip_sys::hipMemcpyHostToDevice,
            stream as hip_sys::hipStream_t,
        )
    };
    if e != hip_sys::hipSuccess {
        return Err(CoreError::HipError {
            code: e.0,
            message: "hipMemcpyAsync H2D".into(),
        });
    }
    Ok(())
}

fn hip_d2d_async(
    stream: *mut c_void,
    dst: *mut c_void,
    src: *const c_void,
    nbytes: usize,
) -> Result<()> {
    if nbytes == 0 {
        return Ok(());
    }
    let e = unsafe {
        hip_sys::hipMemcpyAsync(
            dst,
            src,
            nbytes,
            hip_sys::hipMemcpyDeviceToDevice,
            stream as hip_sys::hipStream_t,
        )
    };
    if e != hip_sys::hipSuccess {
        return Err(CoreError::HipError {
            code: e.0,
            message: "hipMemcpyAsync D2D".into(),
        });
    }
    Ok(())
}

fn hip_d2h(dst: &mut [u8], src: *const c_void) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let e = unsafe {
        hip_sys::hipMemcpy(
            dst.as_mut_ptr().cast::<c_void>(),
            src,
            dst.len(),
            hip_sys::hipMemcpyDeviceToHost,
        )
    };
    if e != hip_sys::hipSuccess {
        return Err(CoreError::HipError {
            code: e.0,
            message: "hipMemcpy D2H".into(),
        });
    }
    Ok(())
}

fn hip_zero_async(stream: *mut c_void, dst: *mut c_void, nbytes: usize) -> Result<()> {
    if nbytes == 0 {
        return Ok(());
    }
    let e = unsafe { hip_sys::hipMemsetAsync(dst, 0, nbytes, stream as hip_sys::hipStream_t) };
    if e != hip_sys::hipSuccess {
        return Err(CoreError::HipError {
            code: e.0,
            message: "hipMemsetAsync".into(),
        });
    }
    Ok(())
}

/// Reusable sequence-sized + chunk-sized device scratch buffers.
struct Workspace {
    /// Allocated sequence capacity (padded to 256 for FA stride).
    seq_cap: usize,
    chunk_cap: usize,
    // Sequence-sized buffers (freed on `shrink()`):
    x_seq: DevBuf,      // [seq_cap, n_embd] f32
    tok_ids: DevBuf,    // [seq_cap] i32
    mrope_tab: DevBuf,  // [seq_cap, 3] i32
    kc_shared: DevBuf,  // [n_head_kv, seq_cap, head_dim] f16
    vc_shared: DevBuf,  // [n_head_kv, seq_cap, head_dim] f16
    fattn_mask: DevBuf, // [chunk_cap, seq_cap] f16
    // Single-layer GDN state (reused across all 24 GDN layers):
    ssm_state: DevBuf, // [d_state, HV, d_state] f32
    conv_hist: DevBuf, // [conv_k - 1, conv_dim] f32
    // Chunk-sized scratch:
    pos0: DevBuf,   // [1] i32
    h: DevBuf,      // [chunk_cap, n_embd] f32
    y: DevBuf,      // [chunk_cap, n_embd] f32
    q8_act: DevBuf, // Q8_1 activations for mmvq (`<= 64` cols)
    mmq_q8: DevBuf, // MMQ-layout quantized activations for `tk_prefill_mmq`
    // Attention chunk scratch:
    qg: DevBuf,       // [chunk_cap, 2 * n_head * head_dim] f32
    k_tmp: DevBuf,    // [chunk_cap, n_head_kv * head_dim] f32
    v_tmp: DevBuf,    // [chunk_cap, n_head_kv * head_dim] f32
    q_buf: DevBuf,    // [chunk_cap, n_head * head_dim] f32
    gate_buf: DevBuf, // [chunk_cap, n_head * head_dim] f32
    att_buf: DevBuf,  // [chunk_cap, n_head * head_dim] f32
    // GDN chunk scratch:
    gdn_qkv: DevBuf,  // [chunk_cap, conv_dim] f32
    gdn_z: DevBuf,    // [chunk_cap, value_dim] f32
    gdn_hc: DevBuf,   // [chunk_cap, conv_dim] f32
    gdn_ab: DevBuf,   // [chunk_cap, 2 * HV] f32
    gdn_gate: DevBuf, // [chunk_cap, HV] f32
    gdn_beta: DevBuf, // [chunk_cap, HV] f32
    gdn_oraw: DevBuf, // [chunk_cap, value_dim] f32
    gdn_out: DevBuf,  // [chunk_cap, value_dim] f32
    // FFN chunk scratch:
    ffn_gate: DevBuf, // [chunk_cap, n_ff] f32
    ffn_up: DevBuf,   // [chunk_cap, n_ff] f32
    // Readout scratch (up to 4 rows):
    readout_in: DevBuf,  // [4, n_embd] f32
    readout_out: DevBuf, // [4, n_embd] f32
}

impl Workspace {
    fn alloc(meta: &SenseNovaMeta, seq_cap: usize, chunk_cap: usize) -> Result<Self> {
        let s_pad = ((seq_cap.max(256) + 255) / 256) * 256;
        let b = chunk_cap.max(64);
        let e = meta.n_embd;
        let f = meta.n_ff;
        let h = meta.n_head;
        let hkv = meta.n_head_kv;
        let hd = meta.head_dim;
        let conv_dim = meta.ssm_conv_dim();
        let val_dim = meta.ssm_inner_size;
        let hv = meta.ssm_dt_rank;
        let d_state = meta.ssm_state_size;
        let conv_hist_rows = meta.ssm_conv_kernel.saturating_sub(1).max(1);
        let max_in = e.max(f).max(h * hd).max(val_dim);
        let q8_bytes = 64 * (max_in / 32) * 36;
        let mmq_q8_bytes = (b + 16) * (max_in / 32) * 40;

        Ok(Self {
            seq_cap: s_pad,
            chunk_cap: b,
            x_seq: DevBuf::alloc(s_pad * e * 4)?,
            tok_ids: DevBuf::alloc(s_pad * 4)?,
            mrope_tab: DevBuf::alloc(s_pad * 3 * 4)?,
            kc_shared: DevBuf::alloc(hkv * s_pad * hd * 2)?,
            vc_shared: DevBuf::alloc(hkv * s_pad * hd * 2)?,
            fattn_mask: DevBuf::alloc(b * s_pad * 2)?,
            ssm_state: DevBuf::alloc_zeroed(d_state * hv * d_state * 4)?,
            conv_hist: DevBuf::alloc_zeroed(conv_hist_rows * conv_dim * 4)?,
            pos0: DevBuf::alloc_zeroed(4)?,
            h: DevBuf::alloc(b * e * 4)?,
            y: DevBuf::alloc(b * e * 4)?,
            q8_act: DevBuf::alloc(q8_bytes)?,
            mmq_q8: DevBuf::alloc(mmq_q8_bytes)?,
            qg: DevBuf::alloc(b * 2 * h * hd * 4)?,
            k_tmp: DevBuf::alloc(b * hkv * hd * 4)?,
            v_tmp: DevBuf::alloc(b * hkv * hd * 4)?,
            q_buf: DevBuf::alloc(b * h * hd * 4)?,
            gate_buf: DevBuf::alloc(b * h * hd * 4)?,
            att_buf: DevBuf::alloc(b * h * hd * 4)?,
            gdn_qkv: DevBuf::alloc(b * conv_dim * 4)?,
            gdn_z: DevBuf::alloc(b * val_dim * 4)?,
            gdn_hc: DevBuf::alloc(b * conv_dim * 4)?,
            gdn_ab: DevBuf::alloc(b * 2 * hv * 4)?,
            gdn_gate: DevBuf::alloc(b * hv * 4)?,
            gdn_beta: DevBuf::alloc(b * hv * 4)?,
            gdn_oraw: DevBuf::alloc(b * val_dim * 4)?,
            gdn_out: DevBuf::alloc(b * val_dim * 4)?,
            ffn_gate: DevBuf::alloc(b * f * 4)?,
            ffn_up: DevBuf::alloc(b * f * 4)?,
            readout_in: DevBuf::alloc(4 * e * 4)?,
            readout_out: DevBuf::alloc(4 * e * 4)?,
        })
    }
}

/// Pure-Rust SenseNova-Decision-4B engine.
pub struct SenseNovaEngine {
    pub weights: SenseNovaWeights,
    pub vision: Option<NativeVisionTower>,
    pub max_ctx: usize,
    pub chunk_size: usize,
    backend: FfiKernelBackend,
    stream: hip_sys::hipStream_t,
    ws: Option<Workspace>,
}

impl Drop for SenseNovaEngine {
    fn drop(&mut self) {
        self.ws = None;
        if !self.stream.is_null() {
            let _ = unsafe { hip_sys::hipStreamDestroy(self.stream) };
            self.stream = std::ptr::null_mut();
        }
    }
}

impl SenseNovaEngine {
    /// Load weights, initialize HIP kernel context + optional native vision tower.
    pub fn new(opts: SenseNovaOptions) -> Result<Self> {
        let lib = Arc::new(
            LibTalusKernels::load_default().map_err(|e| CoreError::IoError {
                message: format!("load libtalus_kernels: {e}"),
            })?,
        );
        let mut stream: hip_sys::hipStream_t = std::ptr::null_mut();
        let e = unsafe { hip_sys::hipStreamCreateWithFlags(&mut stream, 0) };
        if e != hip_sys::hipSuccess {
            return Err(CoreError::HipError {
                code: e.0,
                message: "hipStreamCreateWithFlags".into(),
            });
        }
        let cfg = FfiConfig::for_arch(lib.clone(), &talus_core_api::GpuArch::Gfx1151)?;
        let backend = FfiKernelBackend::new(
            lib,
            0,
            Some(&cfg),
            talus_core_api::StreamHandle::null(talus_core_api::DeviceId(0)),
        )?;

        let weights = SenseNovaWeights::load(&opts.model_path)?;
        let max_ctx = opts.max_ctx.min(weights.meta.n_ctx_train).max(256);

        let vision = match &opts.mmproj_path {
            Some(path) => {
                let cache_bytes = opts.vision_cache_mib.saturating_mul(1024 * 1024);
                let tower =
                    NativeVisionTower::open(path, 4096 * 4, cache_bytes).map_err(|msg| {
                        CoreError::InvalidArgument {
                            reason: format!("sensenova vision load failed: {msg}"),
                        }
                    })?;
                if tower.info().out_dim != weights.meta.n_embd {
                    return Err(CoreError::InvalidArgument {
                        reason: format!(
                            "mmproj out_dim {} != model n_embd {}",
                            tower.info().out_dim,
                            weights.meta.n_embd
                        ),
                    });
                }
                Some(tower)
            }
            None => None,
        };

        Ok(Self {
            weights,
            vision,
            max_ctx,
            chunk_size: opts.chunk_size.clamp(64, 2048),
            backend,
            stream,
            ws: None,
        })
    }

    pub fn meta(&self) -> &SenseNovaMeta {
        &self.weights.meta
    }

    /// Release transient sequence workspace and vision row cache (for `SHRINK` / idle memory reclaim).
    pub fn shrink(&mut self) -> usize {
        let mut freed = 0usize;
        if let Some(ref mut v) = self.vision {
            freed += v.clear_cache();
        }
        if let Some(ws) = self.ws.take() {
            freed += ws.seq_cap * self.weights.meta.n_embd * 4;
        }
        freed
    }

    fn ensure_workspace(&mut self, seq_len: usize) -> Result<()> {
        let need = ((seq_len.max(256) + 255) / 256) * 256;
        if let Some(ref ws) = self.ws {
            if ws.seq_cap >= need {
                return Ok(());
            }
        }
        self.ws = None;
        self.ws = Some(Workspace::alloc(&self.weights.meta, need, self.chunk_size)?);
        Ok(())
    }

    /// Project `y[n_tok, w.n_out] = x[n_tok, w.n_in] * w^T` using the fastest available shared kernel.
    fn proj(
        tk: &LibTalusKernels,
        ctx: *mut tk_ctx,
        stream: *mut c_void,
        w: &DevTensor,
        x: *const f32,
        y: *mut f32,
        q8_buf: *mut c_void,
        mmq_q8_buf: *mut c_void,
        n_tok: usize,
    ) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        let n_in = w.n_in as i32;
        let n_out = w.n_out as i32;
        if w.qtype == QuantType::F32 {
            let st = unsafe {
                (tk.tk_f32_matmul)(ctx, w.as_f32(), x, y, n_in, n_out, n_tok as i32, stream)
            };
            return ck(tk, ctx, st);
        }
        // Prefer `tk_prefill_mmq` for multi-token chunks when supported by the quant and alignment.
        if n_tok > 64 && w.n_in.is_multiple_of(256) {
            let mmq_built = unsafe { (tk.tk_q36_mmq_built)() };
            let mmq_ok = mmq_built
                && unsafe { (tk.tk_q36_mmq_supported_fits)(w.raw_ggml_type(), w.n_out as i64) };
            if mmq_ok {
                let q_ok = unsafe {
                    (tk.tk_q36_mmq_quantize)(
                        ctx,
                        x,
                        std::ptr::null(),
                        mmq_q8_buf,
                        w.raw_ggml_type(),
                        w.n_in as i64,
                        w.n_in as i64,
                        n_tok as i64,
                        stream,
                    )
                };
                if q_ok == TK_OK {
                    let st = unsafe {
                        (tk.tk_prefill_mmq)(
                            ctx,
                            w.tk_qtype(),
                            w.as_ptr(),
                            mmq_q8_buf,
                            y,
                            n_tok as i64,
                            w.n_out as i64,
                            w.n_in as i64,
                            w.n_out as i64,
                            stream,
                        )
                    };
                    return ck(tk, ctx, st);
                }
            }
        }
        // Fallback / small-batch path: chunked `tk_quantize_q8_1` + `tk_mmvq` (up to 64 cols per launch).
        let mut off = 0usize;
        while off < n_tok {
            let cols = (n_tok - off).min(64);
            let x_ptr = unsafe { x.add(off * w.n_in) };
            let y_ptr = unsafe { y.add(off * w.n_out) };
            let st_q =
                unsafe { (tk.tk_quantize_q8_1)(ctx, x_ptr, q8_buf, n_in, cols as i32, stream) };
            ck(tk, ctx, st_q)?;
            let st_m = unsafe {
                (tk.tk_mmvq)(
                    ctx,
                    w.tk_qtype(),
                    w.as_ptr(),
                    q8_buf,
                    y_ptr,
                    n_in,
                    n_out,
                    cols as i32,
                    stream,
                )
            };
            ck(tk, ctx, st_m)?;
            off += cols;
        }
        Ok(())
    }

    fn run_ffn_chunk(
        tk: &LibTalusKernels,
        ctx: *mut tk_ctx,
        stream: *mut c_void,
        ws: &Workspace,
        x_chunk: *mut f32,
        post_norm: &DevTensor,
        ffn_gate: &DevTensor,
        ffn_up: &DevTensor,
        ffn_down: &DevTensor,
        n_embd: usize,
        n_ff: usize,
        eps: f32,
        t: usize,
    ) -> Result<()> {
        let st = unsafe {
            (tk.tk_q36_rms)(
                ctx,
                t as i32,
                x_chunk,
                post_norm.as_f32(),
                ws.h.as_mut_f32(),
                n_embd as i32,
                eps,
                stream,
            )
        };
        ck(tk, ctx, st)?;
        Self::proj(
            tk,
            ctx,
            stream,
            ffn_gate,
            ws.h.as_mut_f32(),
            ws.ffn_gate.as_mut_f32(),
            ws.q8_act.as_mut_ptr(),
            ws.mmq_q8.as_mut_ptr(),
            t,
        )?;
        Self::proj(
            tk,
            ctx,
            stream,
            ffn_up,
            ws.h.as_mut_f32(),
            ws.ffn_up.as_mut_f32(),
            ws.q8_act.as_mut_ptr(),
            ws.mmq_q8.as_mut_ptr(),
            t,
        )?;
        let st = unsafe {
            (tk.tk_q36_swiglu)(
                ctx,
                ws.ffn_gate.as_mut_f32(),
                ws.ffn_up.as_mut_f32(),
                ws.ffn_gate.as_mut_f32(),
                (t * n_ff) as i64,
                stream,
            )
        };
        ck(tk, ctx, st)?;
        Self::proj(
            tk,
            ctx,
            stream,
            ffn_down,
            ws.ffn_gate.as_mut_f32(),
            ws.y.as_mut_f32(),
            ws.q8_act.as_mut_ptr(),
            ws.mmq_q8.as_mut_ptr(),
            t,
        )?;
        let st = unsafe {
            (tk.tk_q36_add)(ctx, x_chunk, ws.y.as_mut_f32(), (t * n_embd) as i64, stream)
        };
        ck(tk, ctx, st)
    }

    fn run_gdn_layer(
        tk: &LibTalusKernels,
        ctx: *mut tk_ctx,
        stream: *mut c_void,
        meta: &SenseNovaMeta,
        ws: &Workspace,
        layer: &GdnLayerWeights,
        seq_len: usize,
    ) -> Result<()> {
        let e = meta.n_embd;
        let f = meta.n_ff;
        let eps = meta.rms_norm_eps;
        let conv_dim = meta.ssm_conv_dim();
        let hk = meta.ssm_n_group as i32;
        let hv = meta.ssm_dt_rank as i32;
        let d_state = meta.ssm_state_size;
        let conv_hist_rows = meta.ssm_conv_kernel.saturating_sub(1).max(1);

        // Reset per-layer causal GDN recurrent state and conv history to zero.
        hip_zero_async(
            stream,
            ws.ssm_state.as_mut_ptr(),
            d_state * (hv as usize) * d_state * 4,
        )?;
        hip_zero_async(
            stream,
            ws.conv_hist.as_mut_ptr(),
            conv_hist_rows * conv_dim * 4,
        )?;

        let mut c0 = 0usize;
        while c0 < seq_len {
            let t = (seq_len - c0).min(ws.chunk_cap);
            let x_chunk = unsafe { ws.x_seq.as_mut_f32().add(c0 * e) };

            let st = unsafe {
                (tk.tk_q36_rms)(
                    ctx,
                    t as i32,
                    x_chunk,
                    layer.attn_norm.as_f32(),
                    ws.h.as_mut_f32(),
                    e as i32,
                    eps,
                    stream,
                )
            };
            ck(tk, ctx, st)?;

            Self::proj(
                tk,
                ctx,
                stream,
                &layer.wqkv,
                ws.h.as_mut_f32(),
                ws.gdn_qkv.as_mut_f32(),
                ws.q8_act.as_mut_ptr(),
                ws.mmq_q8.as_mut_ptr(),
                t,
            )?;
            Self::proj(
                tk,
                ctx,
                stream,
                &layer.wgate,
                ws.h.as_mut_f32(),
                ws.gdn_z.as_mut_f32(),
                ws.q8_act.as_mut_ptr(),
                ws.mmq_q8.as_mut_ptr(),
                t,
            )?;
            Self::proj(
                tk,
                ctx,
                stream,
                &layer.ssm_ab_f32,
                ws.h.as_mut_f32(),
                ws.gdn_ab.as_mut_f32(),
                ws.q8_act.as_mut_ptr(),
                ws.mmq_q8.as_mut_ptr(),
                t,
            )?;
            let st = unsafe {
                (tk.tk_q36_gdn_gb2)(
                    ctx,
                    ws.gdn_ab.as_mut_f32(),
                    layer.ssm_dt_bias.as_f32(),
                    layer.ssm_a.as_f32(),
                    ws.gdn_gate.as_mut_f32(),
                    ws.gdn_beta.as_mut_f32(),
                    hv,
                    t as i32,
                    stream,
                )
            };
            ck(tk, ctx, st)?;

            let st = unsafe {
                (tk.tk_q36_conv_par)(
                    ctx,
                    ws.conv_hist.as_mut_f32(),
                    ws.gdn_qkv.as_mut_f32(),
                    layer.ssm_conv1d.as_f32(),
                    ws.gdn_hc.as_mut_f32(),
                    conv_dim as i32,
                    2 * hk,
                    eps,
                    t as i32,
                    stream,
                )
            };
            ck(tk, ctx, st)?;
            let st = unsafe {
                (tk.tk_q36_conv_hist)(
                    ctx,
                    ws.conv_hist.as_mut_f32(),
                    ws.gdn_qkv.as_mut_f32(),
                    conv_dim as i32,
                    t as i32,
                    stream,
                )
            };
            ck(tk, ctx, st)?;

            let st = unsafe {
                (tk.tk_q36_gdn_seq_warp)(
                    ctx,
                    8,
                    ws.ssm_state.as_mut_f32(),
                    ws.gdn_hc.as_mut_f32(),
                    conv_dim as i32,
                    ws.gdn_gate.as_mut_f32(),
                    ws.gdn_beta.as_mut_f32(),
                    ws.gdn_oraw.as_mut_f32(),
                    hk,
                    hv,
                    t as i32,
                    stream,
                )
            };
            ck(tk, ctx, st)?;
            let st = unsafe {
                (tk.tk_q36_gdn_norm)(
                    ctx,
                    t as i32,
                    ws.gdn_oraw.as_mut_f32(),
                    ws.gdn_z.as_mut_f32(),
                    layer.ssm_norm.as_f32(),
                    eps,
                    ws.gdn_out.as_mut_f32(),
                    hv,
                    stream,
                )
            };
            ck(tk, ctx, st)?;

            Self::proj(
                tk,
                ctx,
                stream,
                &layer.ssm_out,
                ws.gdn_out.as_mut_f32(),
                ws.y.as_mut_f32(),
                ws.q8_act.as_mut_ptr(),
                ws.mmq_q8.as_mut_ptr(),
                t,
            )?;
            let st =
                unsafe { (tk.tk_q36_add)(ctx, x_chunk, ws.y.as_mut_f32(), (t * e) as i64, stream) };
            ck(tk, ctx, st)?;

            Self::run_ffn_chunk(
                tk,
                ctx,
                stream,
                ws,
                x_chunk,
                &layer.post_norm,
                &layer.ffn_gate,
                &layer.ffn_up,
                &layer.ffn_down,
                e,
                f,
                eps,
                t,
            )?;

            c0 += t;
        }
        Ok(())
    }

    fn run_bidir_attn_layer(
        tk: &LibTalusKernels,
        ctx: *mut tk_ctx,
        stream: *mut c_void,
        meta: &SenseNovaMeta,
        ws: &Workspace,
        layer: &AttnLayerWeights,
        seq_len: usize,
    ) -> Result<()> {
        let Some(prep_mrope) = tk.tk_q36_attn_prep_mrope else {
            return Err(CoreError::KernelError {
                code: TK_ERR_UNSUPPORTED,
                message:
                    "libtalus_kernels lacks tk_q36_attn_prep_mrope (rebuild libtalus_kernels.so)"
                        .into(),
            });
        };
        let Some(fa_bidir) = tk.tk_attn_prefill_fa_bidir else {
            return Err(CoreError::KernelError {
                code: TK_ERR_UNSUPPORTED,
                message:
                    "libtalus_kernels lacks tk_attn_prefill_fa_bidir (rebuild libtalus_kernels.so)"
                        .into(),
            });
        };

        let e = meta.n_embd;
        let f = meta.n_ff;
        let h = meta.n_head as i32;
        let hkv = meta.n_head_kv as i32;
        let hd = meta.head_dim as i32;
        let n_rot = meta.n_rot as i32;
        let eps = meta.rms_norm_eps;
        let base = meta.rope_freq_base;
        let s_pad = ws.seq_cap as i32;
        let scale = 1.0f32 / (meta.head_dim as f32).sqrt();

        // Pass 1: fill shared K/V buffer across the full sequence [0..seq_len).
        let mut c0 = 0usize;
        while c0 < seq_len {
            let t = (seq_len - c0).min(ws.chunk_cap);
            let x_chunk = unsafe { ws.x_seq.as_mut_f32().add(c0 * e) };
            let st = unsafe {
                (tk.tk_q36_rms)(
                    ctx,
                    t as i32,
                    x_chunk,
                    layer.attn_norm.as_f32(),
                    ws.h.as_mut_f32(),
                    e as i32,
                    eps,
                    stream,
                )
            };
            ck(tk, ctx, st)?;
            Self::proj(
                tk,
                ctx,
                stream,
                &layer.wk,
                ws.h.as_mut_f32(),
                ws.k_tmp.as_mut_f32(),
                ws.q8_act.as_mut_ptr(),
                ws.mmq_q8.as_mut_ptr(),
                t,
            )?;
            Self::proj(
                tk,
                ctx,
                stream,
                &layer.wv,
                ws.h.as_mut_f32(),
                ws.v_tmp.as_mut_f32(),
                ws.q8_act.as_mut_ptr(),
                ws.mmq_q8.as_mut_ptr(),
                t,
            )?;
            let pos_val = c0 as i32;
            hip_h2d_async(stream, ws.pos0.as_mut_ptr(), &pos_val.to_ne_bytes())?;
            let st = unsafe {
                prep_mrope(
                    ctx,
                    t as i32,
                    std::ptr::null(),
                    ws.k_tmp.as_mut_f32(),
                    ws.v_tmp.as_mut_f32(),
                    std::ptr::null(),
                    layer.k_norm.as_f32(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    ws.kc_shared.as_mut_ptr(),
                    ws.vc_shared.as_mut_ptr(),
                    h,
                    hkv,
                    hd,
                    n_rot,
                    ws.pos0.as_mut_i32(),
                    ws.mrope_tab.as_mut_i32(),
                    s_pad,
                    base,
                    eps,
                    std::ptr::null_mut(),
                    0,
                    stream,
                )
            };
            ck(tk, ctx, st)?;
            c0 += t;
        }

        // Pass 2: chunked Q projection + bidirectional attention over ALL 0..seq_len keys + O + FFN.
        let mut c0 = 0usize;
        while c0 < seq_len {
            let t = (seq_len - c0).min(ws.chunk_cap);
            let x_chunk = unsafe { ws.x_seq.as_mut_f32().add(c0 * e) };
            let st = unsafe {
                (tk.tk_q36_rms)(
                    ctx,
                    t as i32,
                    x_chunk,
                    layer.attn_norm.as_f32(),
                    ws.h.as_mut_f32(),
                    e as i32,
                    eps,
                    stream,
                )
            };
            ck(tk, ctx, st)?;
            Self::proj(
                tk,
                ctx,
                stream,
                &layer.wq,
                ws.h.as_mut_f32(),
                ws.qg.as_mut_f32(),
                ws.q8_act.as_mut_ptr(),
                ws.mmq_q8.as_mut_ptr(),
                t,
            )?;
            let pos_val = c0 as i32;
            hip_h2d_async(stream, ws.pos0.as_mut_ptr(), &pos_val.to_ne_bytes())?;
            let st = unsafe {
                prep_mrope(
                    ctx,
                    t as i32,
                    ws.qg.as_mut_f32(),
                    std::ptr::null(),
                    std::ptr::null(),
                    layer.q_norm.as_f32(),
                    std::ptr::null(),
                    ws.q_buf.as_mut_f32(),
                    ws.gate_buf.as_mut_f32(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    h,
                    hkv,
                    hd,
                    n_rot,
                    ws.pos0.as_mut_i32(),
                    ws.mrope_tab.as_mut_i32(),
                    s_pad,
                    base,
                    eps,
                    std::ptr::null_mut(),
                    0,
                    stream,
                )
            };
            ck(tk, ctx, st)?;

            let st = unsafe {
                fa_bidir(
                    ctx,
                    ws.q_buf.as_mut_f32(),
                    ws.kc_shared.as_mut_ptr(),
                    ws.vc_shared.as_mut_ptr(),
                    ws.att_buf.as_mut_f32(),
                    t as i32,
                    h,
                    hkv,
                    hd,
                    s_pad as i64,
                    seq_len as i64,
                    scale,
                    ws.fattn_mask.as_mut_ptr(),
                    stream,
                )
            };
            ck(tk, ctx, st)?;
            let st = unsafe {
                (tk.tk_q36_gate_mul)(
                    ctx,
                    ws.att_buf.as_mut_f32(),
                    ws.gate_buf.as_mut_f32(),
                    (t * meta.n_head * meta.head_dim) as i64,
                    stream,
                )
            };
            ck(tk, ctx, st)?;

            Self::proj(
                tk,
                ctx,
                stream,
                &layer.wo,
                ws.att_buf.as_mut_f32(),
                ws.y.as_mut_f32(),
                ws.q8_act.as_mut_ptr(),
                ws.mmq_q8.as_mut_ptr(),
                t,
            )?;
            let st =
                unsafe { (tk.tk_q36_add)(ctx, x_chunk, ws.y.as_mut_f32(), (t * e) as i64, stream) };
            ck(tk, ctx, st)?;

            Self::run_ffn_chunk(
                tk,
                ctx,
                stream,
                ws,
                x_chunk,
                &layer.post_norm,
                &layer.ffn_gate,
                &layer.ffn_up,
                &layer.ffn_down,
                e,
                f,
                eps,
                t,
            )?;

            c0 += t;
        }
        Ok(())
    }

    /// Run one independent SenseNova-Decision question end-to-end and return its structured prediction.
    pub fn forward_question(&mut self, input: &DecisionQuestionInput) -> Result<DecisionOutput> {
        let seq_len = input.token_ids.len();
        if seq_len == 0 || seq_len > self.max_ctx {
            return Err(CoreError::InvalidArgument {
                reason: format!("sequence length {seq_len} outside 1..={}", self.max_ctx),
            });
        }
        if input.readout_positions.is_empty() || input.readout_positions.len() > 4 {
            return Err(CoreError::InvalidArgument {
                reason: format!(
                    "expected 1..=4 readout positions, got {}",
                    input.readout_positions.len()
                ),
            });
        }
        for &rp in &input.readout_positions {
            if rp >= seq_len {
                return Err(CoreError::InvalidArgument {
                    reason: format!("readout position {rp} >= seq_len {seq_len}"),
                });
            }
        }

        // Build M-RoPE table before allocating/touching GPU buffers so layout errors fail fast.
        let spans: Vec<VisualSpan> = input.visual_blocks.iter().map(|(s, _)| *s).collect();
        let mrope_host = build_qwen_mrope_table(seq_len, &spans)
            .map_err(|reason| CoreError::InvalidArgument { reason })?;

        self.ensure_workspace(seq_len)?;
        let stream = self.stream as *mut c_void;
        let tk = self.backend.lib();
        let ctx = self.backend.raw_ctx();
        let e = self.weights.meta.n_embd;

        {
            let ws = self.ws.as_ref().unwrap();
            // Upload token IDs & M-RoPE table.
            let ids_i32: Vec<i32> = input.token_ids.iter().map(|&t| t as i32).collect();
            let ids_bytes = unsafe {
                std::slice::from_raw_parts(ids_i32.as_ptr().cast::<u8>(), ids_i32.len() * 4)
            };
            hip_h2d_async(stream, ws.tok_ids.as_mut_ptr(), ids_bytes)?;
            let mrope_bytes = unsafe {
                std::slice::from_raw_parts(mrope_host.as_ptr().cast::<u8>(), mrope_host.len() * 4)
            };
            hip_h2d_async(stream, ws.mrope_tab.as_mut_ptr(), mrope_bytes)?;

            // Embed all text tokens.
            let st = unsafe {
                (tk.tk_q36_embed_rows)(
                    ctx,
                    self.weights.tok_embd.raw_ggml_type(),
                    self.weights.tok_embd.as_ptr(),
                    self.weights.tok_embd.row_bytes,
                    ws.tok_ids.as_mut_i32(),
                    seq_len as i64,
                    e as i64,
                    ws.x_seq.as_mut_f32(),
                    stream,
                )
            };
            ck(tk, ctx, st)?;

            // Splice visual embeddings into <|image_pad|> / <|video_pad|> spans.
            for (span, vis) in &input.visual_blocks {
                let dst =
                    unsafe { ws.x_seq.as_mut_f32().add(span.token_start * e) }.cast::<c_void>();
                let nbytes = span.n_tokens() * e * 4;
                if let Some(dev) = vis.dev_ptr() {
                    hip_d2d_async(stream, dst, dev.cast::<c_void>(), nbytes)?;
                } else {
                    let s = vis.as_slice();
                    let raw =
                        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), s.len() * 4) };
                    hip_h2d_async(stream, dst, raw)?;
                }
            }

            // Layer-major forward pass across all 32 layers.
            for layer in &self.weights.layers {
                match layer {
                    SenseNovaLayerWeights::Gdn(gdn) => {
                        Self::run_gdn_layer(tk, ctx, stream, &self.weights.meta, ws, gdn, seq_len)?;
                    }
                    SenseNovaLayerWeights::Attn(attn) => {
                        Self::run_bidir_attn_layer(
                            tk,
                            ctx,
                            stream,
                            &self.weights.meta,
                            ws,
                            attn,
                            seq_len,
                        )?;
                    }
                }
            }

            // Gather readout rows -> output_norm -> D2H.
            let n_ro = input.readout_positions.len();
            for (i, &pos) in input.readout_positions.iter().enumerate() {
                let src = unsafe { ws.x_seq.as_mut_f32().add(pos * e) }.cast::<c_void>();
                let dst = unsafe { ws.readout_in.as_mut_f32().add(i * e) }.cast::<c_void>();
                hip_d2d_async(stream, dst, src, e * 4)?;
            }
            let st = unsafe {
                (tk.tk_q36_rms)(
                    ctx,
                    n_ro as i32,
                    ws.readout_in.as_mut_f32(),
                    self.weights.output_norm.as_f32(),
                    ws.readout_out.as_mut_f32(),
                    e as i32,
                    self.weights.meta.rms_norm_eps,
                    stream,
                )
            };
            ck(tk, ctx, st)?;

            let sync_e = unsafe { hip_sys::hipStreamSynchronize(self.stream) };
            if sync_e != hip_sys::hipSuccess {
                return Err(CoreError::HipError {
                    code: sync_e.0,
                    message: "hipStreamSynchronize".into(),
                });
            }

            let mut host_ro = vec![0.0f32; n_ro * e];
            let dst_bytes = unsafe {
                std::slice::from_raw_parts_mut(host_ro.as_mut_ptr().cast::<u8>(), host_ro.len() * 4)
            };
            hip_d2h(dst_bytes, ws.readout_out.as_mut_ptr() as *const c_void)?;

            // Evaluate pure-Rust F32 prediction heads.
            match &input.kind {
                DecisionTaskKind::Choice { n_options } => {
                    let logits = self.weights.heads.cls.forward(&host_ro[..e], *n_options)?;
                    let temp =
                        self.weights
                            .meta
                            .temperature_for("choice", *n_options, input.has_media);
                    let probabilities = calibrated_softmax(&logits, temp, None)?;
                    Ok(DecisionOutput::Classification {
                        logits,
                        probabilities,
                    })
                }
                DecisionTaskKind::Score { n_levels } => {
                    let logits = self.weights.heads.cls.forward(&host_ro[..e], *n_levels)?;
                    let temp =
                        self.weights
                            .meta
                            .temperature_for("score", *n_levels, input.has_media);
                    let bias = self
                        .weights
                        .meta
                        .score_bias
                        .get(n_levels)
                        .map(Vec::as_slice);
                    let probabilities = calibrated_softmax(&logits, temp, bias)?;
                    Ok(DecisionOutput::Classification {
                        logits,
                        probabilities,
                    })
                }
                DecisionTaskKind::Noul => {
                    let logits = self.weights.heads.cls.forward(&host_ro[..e], 2)?;
                    let temp = self
                        .weights
                        .meta
                        .temperature_for("noul", 2, input.has_media);
                    let probabilities = calibrated_softmax(&logits, temp, None)?;
                    Ok(DecisionOutput::Classification {
                        logits,
                        probabilities,
                    })
                }
                DecisionTaskKind::Bbox => {
                    let (Some(ref head), Some(ref qhead)) =
                        (&self.weights.heads.bbox, &self.weights.heads.bbox_quality)
                    else {
                        return Err(CoreError::InvalidArgument {
                            reason: "loaded GGUF has no bbox head".into(),
                        });
                    };
                    let coords = head.forward_sigmoid(&host_ro, 4)?;
                    let qual = qhead.forward_sigmoid(&host_ro, 4)?;
                    Ok(DecisionOutput::Bbox(BboxPrediction::from_raw(
                        &coords, qual[0],
                    )?))
                }
                DecisionTaskKind::Temporal { duration } => {
                    let (Some(ref head), Some(ref qhead)) =
                        (&self.weights.heads.time, &self.weights.heads.time_quality)
                    else {
                        return Err(CoreError::InvalidArgument {
                            reason: "loaded GGUF has no temporal_grounding head".into(),
                        });
                    };
                    let coords = head.forward_sigmoid(&host_ro, 2)?;
                    let qual = qhead.forward_sigmoid(&host_ro, 2)?;
                    Ok(DecisionOutput::Temporal(TemporalPrediction::from_raw(
                        &coords, qual[0], *duration,
                    )?))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use talus_kernels::{AttnBidirArgs, CpuMockBackend, KernelBackend};

    /// End-to-end CPU unit test verifying that `CpuMockBackend::attn_prefill_bidir`
    /// allows token 0 to attend to future token `S - 1` (distinct from causal attention).
    #[test]
    fn cpu_mock_bidirectional_attention_sees_future_tokens() {
        let cpu = CpuMockBackend::new();
        // S = 2, n_head = 1, n_kv = 1, head_dim = 2
        let q = [1.0f32, 0.0, 0.0, 1.0];
        // Token 0 key = [0, 1], val = [10, 0]; Token 1 key = [1, 0], val = [0, 20]
        let k = [0.0f32, 1.0, 1.0, 0.0];
        let v = [10.0f32, 0.0, 0.0, 20.0];
        let k_bytes: Vec<u8> = k.iter().flat_map(|x| x.to_le_bytes()).collect();
        let v_bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut out = vec![0.0f32; 4];

        cpu.attn_prefill_bidir(AttnBidirArgs {
            q: &q,
            k_pool: &k_bytes,
            v_pool: &v_bytes,
            kv_f16: false,
            out: &mut out,
            n_tok: 2,
            n_head: 1,
            n_kv: 1,
            head_dim: 2,
            head_dim_v: 2,
            kv_stride: 2,
            n_kv_valid: 2,
            scale: 10.0,
            q_gate: None,
        })
        .unwrap();

        // Query 0 ([1, 0]) strongly matches Key 1 ([1, 0]) -> attends to Value 1 ([0, 20])!
        // Causal attention would have forced Query 0 to see only Value 0 ([10, 0]).
        assert!(out[0] < 0.01, "expected ~0, got {}", out[0]);
        assert!((out[1] - 20.0).abs() < 0.05, "expected ~20, got {}", out[1]);
        // Query 1 ([0, 1]) strongly matches Key 0 ([0, 1]) -> attends to Value 0 ([10, 0]).
        assert!((out[2] - 10.0).abs() < 0.05, "expected ~10, got {}", out[2]);
        assert!(out[3] < 0.01, "expected ~0, got {}", out[3]);
    }
}
