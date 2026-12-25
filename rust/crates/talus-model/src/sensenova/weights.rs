//! GGUF weight loader for SenseNova-Decision-4B.
//!
//! Uploads the Qwen3.5 backbone weights directly to GPU `DevBuf` (preserving GGUF quantization
//! types such as `Q8_0`, `Q4_K`, `Q6_K`, `F16`, `BF16`, `F32`) and dequantizes the five tiny
//! decision readout heads into host F32 (`DecisionHeads`) for exact CPU evaluation.

use std::ffi::c_void;
use std::path::Path;

use talus_core_api::{CoreError, QuantType, Result};
use talus_gguf::GgufFile;
use talus_hip::DevBuf;
use talus_kernels::quant::{dequantize_row, row_bytes};
use talus_kernels::quant_type_to_tk;
use talus_kernels_sys::tk_qtype;

use super::heads::{ClsHead, DecisionHeads, ScalarHead};
use super::meta::SenseNovaMeta;

/// Device-resident 2D matrix or 1D vector loaded verbatim from GGUF.
pub struct DevTensor {
    pub buf: DevBuf,
    pub qtype: QuantType,
    pub n_in: usize,
    pub n_out: usize,
    pub row_bytes: usize,
}

impl DevTensor {
    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        self.buf.as_mut_ptr() as *const c_void
    }

    #[inline]
    pub fn as_f32(&self) -> *const f32 {
        self.buf.as_mut_f32() as *const f32
    }

    #[inline]
    pub fn tk_qtype(&self) -> tk_qtype {
        quant_type_to_tk(self.qtype)
    }

    #[inline]
    pub fn raw_ggml_type(&self) -> i32 {
        self.qtype.ggml_type_id() as i32
    }
}

/// Linear attention (Gated DeltaNet) layer weights.
pub struct GdnLayerWeights {
    pub attn_norm: DevTensor,
    pub post_norm: DevTensor,
    /// Separate `attn_qkv.weight` (`[n_embd, conv_dim]`).
    pub wqkv: DevTensor,
    /// Separate `attn_gate.weight` (`[n_embd, value_dim]`).
    pub wgate: DevTensor,
    /// `ssm_alpha.weight` (`[n_embd, HV]`) — always dequantized to F32 for fast GEMM.
    pub ssm_alpha: DevTensor,
    /// `ssm_beta.weight` (`[n_embd, HV]`) — always dequantized to F32 for fast GEMM.
    pub ssm_beta: DevTensor,
    /// Concatenated `[alpha; beta]` F32 matrix `[2 * HV, n_embd]` for single-GEMM `tk_q36_gdn_gb2`.
    pub ssm_ab_f32: DevTensor,
    pub ssm_conv1d: DevTensor,
    pub ssm_dt_bias: DevTensor,
    pub ssm_a: DevTensor,
    pub ssm_norm: DevTensor,
    pub ssm_out: DevTensor,
    pub ffn_gate: DevTensor,
    pub ffn_up: DevTensor,
    pub ffn_down: DevTensor,
}

/// Full bidirectional attention layer weights.
pub struct AttnLayerWeights {
    pub attn_norm: DevTensor,
    pub post_norm: DevTensor,
    /// `attn_q.weight` (`[n_embd, 2 * n_head * head_dim]` — interleaved Q + output gate).
    pub wq: DevTensor,
    pub wk: DevTensor,
    pub wv: DevTensor,
    pub wo: DevTensor,
    pub q_norm: DevTensor,
    pub k_norm: DevTensor,
    pub ffn_gate: DevTensor,
    pub ffn_up: DevTensor,
    pub ffn_down: DevTensor,
}

pub enum SenseNovaLayerWeights {
    Gdn(GdnLayerWeights),
    Attn(AttnLayerWeights),
}

/// All device-resident backbone weights + host F32 decision readout heads.
pub struct SenseNovaWeights {
    pub meta: SenseNovaMeta,
    pub tok_embd: DevTensor,
    pub output_norm: DevTensor,
    pub layers: Vec<SenseNovaLayerWeights>,
    pub heads: DecisionHeads,
    pub total_device_bytes: usize,
}

fn h2d_bytes(dst: &DevBuf, src: &[u8]) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let e = unsafe {
        hip_sys::hipMemcpy(
            dst.as_mut_ptr(),
            src.as_ptr().cast::<c_void>(),
            src.len(),
            hip_sys::hipMemcpyHostToDevice,
        )
    };
    if e != hip_sys::hipSuccess {
        return Err(CoreError::HipError {
            code: e.0,
            message: "hipMemcpy H2D failed".into(),
        });
    }
    Ok(())
}

/// Read any GGUF tensor and dequantize it row-by-row to host `Vec<f32>`.
pub fn read_tensor_f32(gguf: &GgufFile, name: &str) -> Result<(Vec<f32>, Vec<u64>)> {
    let entry = gguf
        .find_tensor(name)
        .ok_or_else(|| CoreError::MissingTensor {
            name: name.to_string(),
        })?;
    let raw = gguf.tensor_data(entry)?;
    let shape = entry.shape().to_vec();
    let n_in = shape.first().copied().unwrap_or(0) as usize;
    let n_rows: usize = shape
        .iter()
        .skip(1)
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);
    let rb = row_bytes(entry.qtype, n_in)?;
    let mut out = vec![0.0f32; n_rows * n_in];
    for r in 0..n_rows {
        let src = &raw[r * rb..(r + 1) * rb];
        dequantize_row(entry.qtype, src, &mut out[r * n_in..(r + 1) * n_in])?;
    }
    Ok((out, shape))
}

fn upload_raw(gguf: &GgufFile, name: &str, total: &mut usize) -> Result<DevTensor> {
    let entry = gguf
        .find_tensor(name)
        .ok_or_else(|| CoreError::MissingTensor {
            name: name.to_string(),
        })?;
    let raw = gguf.tensor_data(entry)?;
    let shape = entry.shape();
    let n_in = shape.first().copied().unwrap_or(0) as usize;
    let n_out: usize = shape
        .iter()
        .skip(1)
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);
    let rb = row_bytes(entry.qtype, n_in).unwrap_or(raw.len() / n_out.max(1));
    let buf = DevBuf::alloc(raw.len())?;
    h2d_bytes(&buf, raw)?;
    *total += raw.len();
    Ok(DevTensor {
        buf,
        qtype: entry.qtype,
        n_in,
        n_out,
        row_bytes: rb,
    })
}

fn upload_f32(gguf: &GgufFile, name: &str, total: &mut usize) -> Result<DevTensor> {
    let (vals, shape) = read_tensor_f32(gguf, name)?;
    let n_in = shape.first().copied().unwrap_or(0) as usize;
    let n_out: usize = shape
        .iter()
        .skip(1)
        .map(|&d| d as usize)
        .product::<usize>()
        .max(1);
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), vals.len() * 4) };
    let buf = DevBuf::alloc(bytes.len())?;
    h2d_bytes(&buf, bytes)?;
    *total += bytes.len();
    Ok(DevTensor {
        buf,
        qtype: QuantType::F32,
        n_in,
        n_out,
        row_bytes: n_in * 4,
    })
}

fn upload_f32_slice(
    vals: &[f32],
    n_in: usize,
    n_out: usize,
    total: &mut usize,
) -> Result<DevTensor> {
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), vals.len() * 4) };
    let buf = DevBuf::alloc(bytes.len())?;
    h2d_bytes(&buf, bytes)?;
    *total += bytes.len();
    Ok(DevTensor {
        buf,
        qtype: QuantType::F32,
        n_in,
        n_out,
        row_bytes: n_in * 4,
    })
}

fn load_scalar_head(
    gguf: &GgufFile,
    prefix: &str,
    hidden_size: usize,
    slots: usize,
) -> Result<Option<ScalarHead>> {
    let in_name = format!("{prefix}.in.weight");
    if gguf.find_tensor(&in_name).is_none() {
        return Ok(None);
    }
    let (norm_w, _) = read_tensor_f32(gguf, &format!("{prefix}.norm.weight"))?;
    let (norm_b, _) = read_tensor_f32(gguf, &format!("{prefix}.norm.bias"))?;
    let (in_w, in_shape) = read_tensor_f32(gguf, &in_name)?;
    let (in_b, _) = read_tensor_f32(gguf, &format!("{prefix}.in.bias"))?;
    let (out_w, _) = read_tensor_f32(gguf, &format!("{prefix}.out.weight"))?;
    let (out_b_vec, _) = read_tensor_f32(gguf, &format!("{prefix}.out.bias"))?;
    let width = in_shape.get(1).copied().unwrap_or(0) as usize;
    if norm_w.len() != hidden_size
        || norm_b.len() != hidden_size
        || in_b.len() != width
        || out_w.len() != width
        || out_b_vec.len() != 1
    {
        return Err(CoreError::InvalidArgument {
            reason: format!("head {prefix} tensor shapes do not match hidden={hidden_size} slots={slots} width={width}"),
        });
    }
    Ok(Some(ScalarHead {
        norm_w,
        norm_b,
        in_w,
        in_b,
        out_w,
        out_b: out_b_vec[0],
        hidden_size,
        width,
        slots,
    }))
}

impl SenseNovaWeights {
    /// Open `gguf_path`, validate SenseNova-Decision metadata, and upload backbone weights to GPU.
    pub fn load(gguf_path: &Path) -> Result<Self> {
        let gguf = GgufFile::open(gguf_path)?;
        Self::load_from_gguf(&gguf)
    }

    pub fn load_from_gguf(gguf: &GgufFile) -> Result<Self> {
        let meta = SenseNovaMeta::from_gguf(gguf)?;
        let mut total = 0usize;

        let tok_embd = upload_raw(gguf, "token_embd.weight", &mut total)?;
        let output_norm = upload_f32(gguf, "output_norm.weight", &mut total)?;

        // Classification head (host F32).
        let (cls_w, cls_shape) = read_tensor_f32(gguf, "cls.output.weight")?;
        let n_classes = cls_shape.get(1).copied().unwrap_or(0) as usize;
        let cls_b = if gguf.find_tensor("cls.output.bias").is_some() {
            Some(read_tensor_f32(gguf, "cls.output.bias")?.0)
        } else {
            None
        };
        let heads = DecisionHeads {
            cls: ClsHead {
                weight: cls_w,
                bias: cls_b,
                n_embd: meta.n_embd,
                n_classes,
            },
            bbox: load_scalar_head(gguf, "decision.bbox", meta.n_embd, 1)?,
            bbox_quality: load_scalar_head(gguf, "decision.bbox_quality", meta.n_embd, 4)?,
            time: load_scalar_head(gguf, "decision.time", meta.n_embd, 1)?,
            time_quality: load_scalar_head(gguf, "decision.time_quality", meta.n_embd, 2)?,
        };

        let mut layers = Vec::with_capacity(meta.n_layer);
        for il in 0..meta.n_layer {
            let p = format!("blk.{il}.");
            let attn_norm = upload_f32(gguf, &format!("{p}attn_norm.weight"), &mut total)?;
            let post_norm =
                upload_f32(gguf, &format!("{p}post_attention_norm.weight"), &mut total)?;
            let ffn_gate = upload_raw(gguf, &format!("{p}ffn_gate.weight"), &mut total)?;
            let ffn_up = upload_raw(gguf, &format!("{p}ffn_up.weight"), &mut total)?;
            let ffn_down = upload_raw(gguf, &format!("{p}ffn_down.weight"), &mut total)?;

            if meta.is_full_attn(il) {
                let wq = upload_raw(gguf, &format!("{p}attn_q.weight"), &mut total)?;
                let wk = upload_raw(gguf, &format!("{p}attn_k.weight"), &mut total)?;
                let wv = upload_raw(gguf, &format!("{p}attn_v.weight"), &mut total)?;
                let wo = upload_raw(gguf, &format!("{p}attn_output.weight"), &mut total)?;
                let q_norm = upload_f32(gguf, &format!("{p}attn_q_norm.weight"), &mut total)?;
                let k_norm = upload_f32(gguf, &format!("{p}attn_k_norm.weight"), &mut total)?;
                layers.push(SenseNovaLayerWeights::Attn(AttnLayerWeights {
                    attn_norm,
                    post_norm,
                    wq,
                    wk,
                    wv,
                    wo,
                    q_norm,
                    k_norm,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                }));
            } else {
                let (wqkv, wgate) =
                    if let Some(fused) = gguf.find_tensor(&format!("{p}attn_qkv_gate.weight")) {
                        let raw = gguf.tensor_data(fused)?;
                        let n_in = fused.shape().first().copied().unwrap_or(0) as usize;
                        let rb = row_bytes(fused.qtype, n_in)?;
                        let conv_dim = meta.ssm_conv_dim();
                        let val_dim = meta.ssm_inner_size;
                        let qkv_bytes = conv_dim * rb;
                        let gate_bytes = val_dim * rb;
                        if raw.len() < qkv_bytes + gate_bytes {
                            return Err(CoreError::InvalidArgument {
                                reason: format!(
                                    "{p}attn_qkv_gate.weight too small ({} < {})",
                                    raw.len(),
                                    qkv_bytes + gate_bytes
                                ),
                            });
                        }
                        let buf_qkv = DevBuf::alloc(qkv_bytes)?;
                        h2d_bytes(&buf_qkv, &raw[..qkv_bytes])?;
                        let buf_gate = DevBuf::alloc(gate_bytes)?;
                        h2d_bytes(&buf_gate, &raw[qkv_bytes..qkv_bytes + gate_bytes])?;
                        total += qkv_bytes + gate_bytes;
                        (
                            DevTensor {
                                buf: buf_qkv,
                                qtype: fused.qtype,
                                n_in,
                                n_out: conv_dim,
                                row_bytes: rb,
                            },
                            DevTensor {
                                buf: buf_gate,
                                qtype: fused.qtype,
                                n_in,
                                n_out: val_dim,
                                row_bytes: rb,
                            },
                        )
                    } else {
                        (
                            upload_raw(gguf, &format!("{p}attn_qkv.weight"), &mut total)?,
                            upload_raw(gguf, &format!("{p}attn_gate.weight"), &mut total)?,
                        )
                    };

                let (alpha_f32, beta_f32) = if gguf
                    .find_tensor(&format!("{p}ssm_beta_alpha.weight"))
                    .is_some()
                {
                    // In Qwen3.5 GGUFs `ssm_beta_alpha.weight` stores beta rows [0..HV) first,
                    // followed by alpha rows [HV..2*HV). `tk_q36_gdn_gb2` expects [alpha; beta].
                    let (ba, _) = read_tensor_f32(gguf, &format!("{p}ssm_beta_alpha.weight"))?;
                    let half = meta.ssm_dt_rank * meta.n_embd;
                    if ba.len() != 2 * half {
                        return Err(CoreError::InvalidArgument {
                            reason: format!(
                                "{p}ssm_beta_alpha.weight len {} != {}",
                                ba.len(),
                                2 * half
                            ),
                        });
                    }
                    (ba[half..].to_vec(), ba[..half].to_vec())
                } else {
                    (
                        read_tensor_f32(gguf, &format!("{p}ssm_alpha.weight"))?.0,
                        read_tensor_f32(gguf, &format!("{p}ssm_beta.weight"))?.0,
                    )
                };
                let mut ab = Vec::with_capacity(alpha_f32.len() + beta_f32.len());
                ab.extend_from_slice(&alpha_f32);
                ab.extend_from_slice(&beta_f32);
                let ssm_alpha =
                    upload_f32_slice(&alpha_f32, meta.n_embd, meta.ssm_dt_rank, &mut total)?;
                let ssm_beta =
                    upload_f32_slice(&beta_f32, meta.n_embd, meta.ssm_dt_rank, &mut total)?;
                let ssm_ab_f32 =
                    upload_f32_slice(&ab, meta.n_embd, 2 * meta.ssm_dt_rank, &mut total)?;
                let ssm_conv1d = upload_f32(gguf, &format!("{p}ssm_conv1d.weight"), &mut total)?;
                let ssm_dt_bias = upload_f32(gguf, &format!("{p}ssm_dt.bias"), &mut total)?;
                let ssm_a = upload_f32(gguf, &format!("{p}ssm_a"), &mut total)?;
                let ssm_norm = upload_f32(gguf, &format!("{p}ssm_norm.weight"), &mut total)?;
                let ssm_out = upload_raw(gguf, &format!("{p}ssm_out.weight"), &mut total)?;
                layers.push(SenseNovaLayerWeights::Gdn(GdnLayerWeights {
                    attn_norm,
                    post_norm,
                    wqkv,
                    wgate,
                    ssm_alpha,
                    ssm_beta,
                    ssm_ab_f32,
                    ssm_conv1d,
                    ssm_dt_bias,
                    ssm_a,
                    ssm_norm,
                    ssm_out,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                }));
            }
        }

        Ok(Self {
            meta,
            tok_embd,
            output_norm,
            layers,
            heads,
            total_device_bytes: total,
        })
    }
}
