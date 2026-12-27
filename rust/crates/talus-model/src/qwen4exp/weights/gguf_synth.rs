//! In-memory GGUF synthesis for `qwen4exp` (replaces `tools/qwen4_split_gguf.py` and
//! `tools/iq_pack.py` on disk).
//!
//! Reads one or more standard HuggingFace / Unsloth GGUF shards via [`talus_gguf::GgufModel`] and:
//! 1. Splits the 4 fused llama.cpp projections per layer (`attn_qkv_gate`, `ssm_beta_alpha`,
//!    `hc_attn_down_inject`, `hc_ffn_down_inject`) along `ne1` as byte-exact row slices.
//! 2. Skips in-file MTP blocks (`blk.<trunk>.*` and above) and the PLE table
//!    (`per_layer_token_embd.weight`, whose shard path is returned separately).
//! 3. Builds the canonical [`PackIndex`] + in-memory `dense_bytes` buffer (converting the small
//!    projections/norms to BF16/F16/F32 matching the kernels' contract) and the
//!    [`NativeExpertsLayout`] directly from the GGUF shard headers.

use std::collections::HashMap;

use talus_core_api::QuantType;
use talus_gguf::{GgufModel, TensorEntry};
use talus_kernels::quant::{dequantize_row, f32_to_bf16, f32_to_f16};

use super::native::block_geometry;
use super::pack::{NativeExpertRow, NativeExpertsLayout, PackIndex, PackIndexRow, WeightKind};
use crate::qwen4exp::skeleton::Qwen4ExpModelConfig;

const ALIGN: usize = 256;

/// One virtual row-slice target produced by splitting a fused llama.cpp tensor along `ne1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergedSlice {
    pub target_name: String,
    pub row_start: u64,
    pub row_end: u64,
}

/// Maps every fused llama.cpp tensor name (`blk.L.attn_qkv_gate.weight`, etc.) in trunk layers
/// `0..cfg.n_layers` to its byte-exact output-dimension row slices.
pub fn merged_splits(cfg: &Qwen4ExpModelConfig) -> HashMap<String, Vec<MergedSlice>> {
    let trunk = cfg.n_layers.max(0) as usize;
    let qkv_w = (2 * cfg.ssm_k_heads * cfg.ssm_state_size + cfg.ssm_value_dim) as u64;
    let gate_w = cfg.ssm_value_dim as u64;
    let beta_w = (if cfg.ssm_state_size > 0 {
        cfg.ssm_value_dim / cfg.ssm_state_size
    } else {
        cfg.ssm_v_heads
    }) as u64;
    let hc = cfg.hc as u64;
    let lr = cfg.hc_lr as u64;

    let mut out = HashMap::with_capacity(trunk * 4);
    for l in 0..trunk {
        let b = format!("blk.{l}.");
        out.insert(
            format!("{b}attn_qkv_gate.weight"),
            vec![
                MergedSlice {
                    target_name: format!("{b}attn_qkv.weight"),
                    row_start: 0,
                    row_end: qkv_w,
                },
                MergedSlice {
                    target_name: format!("{b}attn_gate.weight"),
                    row_start: qkv_w,
                    row_end: qkv_w + gate_w,
                },
            ],
        );
        out.insert(
            format!("{b}ssm_beta_alpha.weight"),
            vec![
                MergedSlice {
                    target_name: format!("{b}ssm_beta.weight"),
                    row_start: 0,
                    row_end: beta_w,
                },
                MergedSlice {
                    target_name: format!("{b}ssm_alpha.weight"),
                    row_start: beta_w,
                    row_end: 2 * beta_w,
                },
            ],
        );
        out.insert(
            format!("{b}hc_attn_down_inject.weight"),
            vec![
                MergedSlice {
                    target_name: format!("{b}hc_attn_down.weight"),
                    row_start: 0,
                    row_end: lr,
                },
                MergedSlice {
                    target_name: format!("{b}hc_attn_inject.weight"),
                    row_start: lr,
                    row_end: lr + hc,
                },
            ],
        );
        out.insert(
            format!("{b}hc_ffn_down_inject.weight"),
            vec![
                MergedSlice {
                    target_name: format!("{b}hc_ffn_down.weight"),
                    row_start: 0,
                    row_end: lr,
                },
                MergedSlice {
                    target_name: format!("{b}hc_ffn_inject.weight"),
                    row_start: lr,
                    row_end: lr + hc,
                },
            ],
        );
    }
    out
}

/// Returns `Some(layer)` if `name` starts with `blk.<layer>.`.
pub fn parse_blk_layer(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse::<usize>().ok()
}

/// Strips a leading `blk.<N>.` prefix from a tensor name.
fn strip_blk_prefix(name: &str) -> &str {
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some(dot) = rest.find('.') {
            if rest[..dot].bytes().all(|b| b.is_ascii_digit()) {
                return &rest[dot + 1..];
            }
        }
    }
    name
}

/// Required kernel dtype for a small non-native tensor (mirrors `tools/iq_pack.py::FORM`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetForm {
    Bf16,
    F16,
    F32,
}

pub fn form_of(name: &str) -> Option<TargetForm> {
    match strip_blk_prefix(name) {
        "ffn_gate_inp.weight"
        | "ffn_gate_inp_shexp.weight"
        | "hc_attn_down.weight"
        | "hc_attn_up.weight"
        | "hc_attn_inject.weight"
        | "hc_ffn_down.weight"
        | "hc_ffn_up.weight"
        | "hc_ffn_inject.weight"
        | "output_hc_down.weight"
        | "output_hc_up.weight"
        | "indexer.k_proj.weight"
        | "indexer.q_proj.weight"
        | "ssm_alpha.weight"
        | "ssm_beta.weight"
        | "ple_key.weight"
        | "ple_value.weight" => Some(TargetForm::Bf16),
        "ple_conv1d.weight" => Some(TargetForm::F16),
        "attn_q_norm.weight"
        | "attn_k_norm.weight"
        | "hc_attn_norm.weight"
        | "hc_ffn_norm.weight"
        | "output_hc_norm.weight"
        | "indexer.q_norm.weight"
        | "indexer.k_norm.weight"
        | "ple_norm_conv.weight"
        | "ple_norm_key.weight"
        | "ple_norm_query.weight"
        | "ssm_a"
        | "ssm_conv1d.weight"
        | "ssm_dt.bias"
        | "ssm_norm.weight" => Some(TargetForm::F32),
        _ => None,
    }
}

/// Whether `name` with source quant type is a native PLE key served directly from the GGUF.
pub fn is_native_ple_key(name: &str, qtype: QuantType) -> bool {
    name == "blk.1.ple_key.weight"
        && matches!(
            qtype,
            QuantType::Q2_0 | QuantType::Q8_0 | QuantType::IQ3_XXS | QuantType::IQ4_XS
        )
}

fn is_routed_expert_tensor(name: &str) -> bool {
    matches!(
        strip_blk_prefix(name),
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
    )
}

fn is_float_qtype(qtype: QuantType) -> bool {
    matches!(qtype, QuantType::F32 | QuantType::F16 | QuantType::BF16)
}

/// Dequantizes a row-sliced view `[row_start..row_end]` of a GGUF tensor into `Vec<f32>`.
pub fn dequant_tensor_rows_f32(
    raw: &[u8],
    qtype: QuantType,
    ne0: usize,
    row_start: usize,
    row_end: usize,
) -> Result<Vec<f32>, String> {
    let ty_id = qtype.ggml_type_id();
    let (be, bb) = block_geometry(ty_id)
        .ok_or_else(|| format!("gguf_synth: unsupported block geometry for {:?}", qtype))?;
    if ne0 == 0 || !ne0.is_multiple_of(be as usize) {
        return Err(format!(
            "gguf_synth: ne0={ne0} not divisible by block size {be} for {:?}",
            qtype
        ));
    }
    let row_bytes = (ne0 / be as usize) * bb as usize;
    let n_rows = row_end
        .checked_sub(row_start)
        .ok_or_else(|| "gguf_synth: row_end < row_start".to_string())?;
    let mut out = vec![0.0f32; n_rows * ne0];
    for r in 0..n_rows {
        let src_off = (row_start + r) * row_bytes;
        let src_end = src_off + row_bytes;
        if src_end > raw.len() {
            return Err(format!(
                "gguf_synth: row {} out of bounds ({src_end} > {})",
                row_start + r,
                raw.len()
            ));
        }
        let dst = &mut out[r * ne0..(r + 1) * ne0];
        dequantize_row(qtype, &raw[src_off..src_end], dst)
            .map_err(|e| format!("gguf_synth: dequantize_row({:?}): {e}", qtype))?;
    }
    Ok(out)
}

fn push_aligned(buf: &mut Vec<u8>, bytes: &[u8]) -> u64 {
    let pad = (ALIGN - (buf.len() % ALIGN)) % ALIGN;
    if pad > 0 {
        buf.resize(buf.len() + pad, 0);
    }
    let off = buf.len() as u64;
    buf.extend_from_slice(bytes);
    off
}

fn encode_form(f32_vals: &[f32], form: TargetForm) -> (WeightKind, bool, Vec<u8>) {
    match form {
        TargetForm::Bf16 => {
            let mut out = Vec::with_capacity(f32_vals.len() * 2);
            for &v in f32_vals {
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            (WeightKind::Bf16InF32, true, out)
        }
        TargetForm::F16 => {
            let mut out = Vec::with_capacity(f32_vals.len() * 2);
            for &v in f32_vals {
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            (WeightKind::F16InF32, true, out)
        }
        TargetForm::F32 => {
            let mut out = Vec::with_capacity(f32_vals.len() * 4);
            for &v in f32_vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            (WeightKind::F32, false, out)
        }
    }
}

/// Complete in-memory replacement for a Strata pack directory (`index.txt`, `dense.bin`,
/// `native_experts.txt`) plus the auto-discovered shard holding `per_layer_token_embd.weight`.
#[derive(Debug)]
pub struct SynthesizedPack {
    pub index: PackIndex,
    pub dense_bytes: Vec<u8>,
    pub native_experts: NativeExpertsLayout,
    pub ple_shard: Option<String>,
}

/// Returns the `(ne0, ne1)` 2-D matrix shape for a GGUF tensor (`ne1 = 1` for 1-D vectors).
#[inline]
fn tensor_ne0_ne1(t: &TensorEntry) -> (u64, u64) {
    let ne0 = t.dims[0];
    let ne1 = if t.n_dims >= 2 { t.dims[1] } else { 1 };
    (ne0, ne1)
}

/// Synthesizes [`PackIndex`], in-memory `dense_bytes`, [`NativeExpertsLayout`], and optional
/// PLE shard path directly from standard GGUF shard paths (no `qwen4_split_gguf.py` or
/// `iq_pack.py` needed).
pub fn synthesize_from_gguf(
    shard_paths: &[String],
    cfg: &Qwen4ExpModelConfig,
    include_ple_key: bool,
) -> Result<SynthesizedPack, String> {
    if shard_paths.is_empty() {
        return Err("gguf_synth: no shard paths provided".into());
    }
    let gm = GgufModel::open_paths(shard_paths.iter().map(String::as_str))
        .map_err(|e| format!("gguf_synth: open shards: {e}"))?;
    let trunk_layers = cfg.n_layers.max(0) as usize;
    let splits = merged_splits(cfg);

    let mut dense_bytes = Vec::<u8>::new();
    let mut rows = Vec::<PackIndexRow>::new();
    let mut ple_shard: Option<String> = None;

    // Collect routed expert locations per layer: (gate, up, down)
    #[derive(Clone)]
    struct ExpRole {
        shard_name: String,
        abs_off: u64,
        qtype: QuantType,
        per_exp_bytes: u64,
    }
    let mut exp_gate: Vec<Option<ExpRole>> = vec![None; trunk_layers];
    let mut exp_up: Vec<Option<ExpRole>> = vec![None; trunk_layers];
    let mut exp_down: Vec<Option<ExpRole>> = vec![None; trunk_layers];

    // Walk every shard and every tensor in deterministic order.
    for shard in gm.shards() {
        let shard_name = shard
            .path()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let shard_full = shard
            .path()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();

        for t in shard.tensors() {
            if t.name == "per_layer_token_embd.weight" {
                ple_shard = Some(shard_full.clone());
                continue;
            }
            if let Some(l) = parse_blk_layer(&t.name) {
                if l >= trunk_layers {
                    // Skip in-file MTP blocks (e.g. blk.40.*); loaded separately in memory if used.
                    continue;
                }
                if is_routed_expert_tensor(&t.name) {
                    let ty_id = t.qtype.ggml_type_id();
                    let (be, bb) = block_geometry(ty_id).ok_or_else(|| {
                        format!(
                            "gguf_synth: unsupported expert type {:?} for {}",
                            t.qtype, t.name
                        )
                    })?;
                    let n_exp = if t.n_dims >= 3 { t.dims[2] } else { 1 };
                    let per_exp = (t.dims[0] / be) * bb * t.dims[1];
                    let role = ExpRole {
                        shard_name: shard_name.clone(),
                        abs_off: shard.data_start() + t.offset,
                        qtype: t.qtype,
                        per_exp_bytes: per_exp,
                    };
                    if n_exp == 0 {
                        return Err(format!("gguf_synth: empty expert tensor {}", t.name));
                    }
                    match strip_blk_prefix(&t.name) {
                        "ffn_gate_exps.weight" => exp_gate[l] = Some(role),
                        "ffn_up_exps.weight" => exp_up[l] = Some(role),
                        "ffn_down_exps.weight" => exp_down[l] = Some(role),
                        _ => {}
                    }
                    continue;
                }
            }

            let (ne0, ne1) = tensor_ne0_ne1(t);
            let ty_id = t.qtype.ggml_type_id();
            let raw = shard
                .tensor_data(t)
                .map_err(|e| format!("gguf_synth: read {}: {e}", t.name))?;

            // Expand fused llama.cpp tensors into virtual target rows.
            let targets: Vec<(String, u64, u64)> = if let Some(slices) = splits.get(&t.name) {
                slices
                    .iter()
                    .map(|s| (s.target_name.clone(), s.row_start, s.row_end))
                    .collect()
            } else {
                vec![(t.name.clone(), 0, ne1)]
            };

            for (tname, r0, r1) in targets {
                let target_ne1 = r1.saturating_sub(r0);
                let form = form_of(&tname);
                let keep_native_ple = include_ple_key && is_native_ple_key(&tname, t.qtype);

                let store_in_dense = match form {
                    Some(_) if !keep_native_ple => true,
                    None => is_float_qtype(t.qtype),
                    Some(_) => false,
                };

                if store_in_dense {
                    let target_form = form.unwrap_or(match t.qtype {
                        QuantType::BF16 => TargetForm::Bf16,
                        QuantType::F16 => TargetForm::F16,
                        _ => TargetForm::F32,
                    });
                    // Fast exact copy when source type & target form match with no conversion needed.
                    let (kind, raw16, bytes_vec) =
                        if t.qtype == QuantType::BF16 && target_form == TargetForm::Bf16 {
                            let rb = ne0 as usize * 2;
                            let s0 = r0 as usize * rb;
                            let s1 = r1 as usize * rb;
                            (WeightKind::Bf16InF32, true, raw[s0..s1].to_vec())
                        } else if t.qtype == QuantType::F16 && target_form == TargetForm::F16 {
                            let rb = ne0 as usize * 2;
                            let s0 = r0 as usize * rb;
                            let s1 = r1 as usize * rb;
                            (WeightKind::F16InF32, true, raw[s0..s1].to_vec())
                        } else if t.qtype == QuantType::F32 && target_form == TargetForm::F32 {
                            let rb = ne0 as usize * 4;
                            let s0 = r0 as usize * rb;
                            let s1 = r1 as usize * rb;
                            (WeightKind::F32, false, raw[s0..s1].to_vec())
                        } else {
                            let f32_vals = dequant_tensor_rows_f32(
                                raw,
                                t.qtype,
                                ne0 as usize,
                                r0 as usize,
                                r1 as usize,
                            )?;
                            encode_form(&f32_vals, target_form)
                        };
                    let src_len = bytes_vec.len() as u64;
                    let src_off = push_aligned(&mut dense_bytes, &bytes_vec);
                    rows.push(PackIndexRow {
                        name: tname,
                        file: 0,
                        kind,
                        src_off,
                        src_bytes: src_len,
                        dst_off: src_off,
                        dst_bytes: src_len,
                        ne0: ne0 as i64,
                        ne1: target_ne1 as i64,
                        code_bits: 0,
                        code_bias: 0,
                        group_elems: 0,
                        codebook: 0,
                        has_offset: 0,
                        codes_bytes: 0,
                        scales_bytes: 0,
                        offset_bytes: 0,
                        scales_fp16: 0,
                        act_kind: 0,
                        raw16,
                    });
                } else {
                    // Quantized dense / token_embd / output: served natively from the GGUF.
                    rows.push(PackIndexRow {
                        name: tname,
                        file: 0,
                        kind: WeightKind::Verbatim,
                        src_off: 0,
                        src_bytes: 0,
                        dst_off: 0,
                        dst_bytes: 0,
                        ne0: ne0 as i64,
                        ne1: target_ne1 as i64,
                        code_bits: ty_id.max(1) as i32,
                        code_bias: 0,
                        group_elems: 0,
                        codebook: 0,
                        has_offset: 0,
                        codes_bytes: 0,
                        scales_bytes: 0,
                        offset_bytes: 0,
                        scales_fp16: 0,
                        act_kind: 0,
                        raw16: false,
                    });
                }
            }
        }
    }

    // Build NativeExpertsLayout across trunk layers.
    let first_shard_name = std::path::Path::new(&shard_paths[0])
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut expert_rows = Vec::with_capacity(trunk_layers);
    let n_expert = cfg.n_expert.max(0) as u64;
    let mut expert_offset = 0u64;
    for l in 0..trunk_layers {
        let g = exp_gate[l]
            .as_ref()
            .ok_or_else(|| format!("gguf_synth: missing blk.{l}.ffn_gate_exps.weight"))?;
        let u = exp_up[l]
            .as_ref()
            .ok_or_else(|| format!("gguf_synth: missing blk.{l}.ffn_up_exps.weight"))?;
        let d = exp_down[l]
            .as_ref()
            .ok_or_else(|| format!("gguf_synth: missing blk.{l}.ffn_down_exps.weight"))?;
        let blob_bytes = g.per_exp_bytes + u.per_exp_bytes + d.per_exp_bytes;
        let shard_col = if g.shard_name == u.shard_name && u.shard_name == d.shard_name {
            if g.shard_name == first_shard_name {
                None
            } else {
                Some(g.shard_name.clone())
            }
        } else {
            let col = |s: &str| -> String {
                if s == first_shard_name {
                    String::new()
                } else {
                    s.to_string()
                }
            };
            Some(format!(
                "{},{},{}",
                col(&g.shard_name),
                col(&u.shard_name),
                col(&d.shard_name)
            ))
        };
        expert_rows.push(NativeExpertRow {
            layer: l,
            gu_type: g.qtype.ggml_type_id() as i32,
            d_type: d.qtype.ggml_type_id() as i32,
            offset: expert_offset,
            blob_bytes,
            gate_off: g.abs_off,
            up_off: u.abs_off,
            down_off: d.abs_off,
            shard: shard_col,
        });
        expert_offset += blob_bytes * n_expert;
    }

    let pool = dense_bytes.len() as u64;
    Ok(SynthesizedPack {
        index: PackIndex {
            align: ALIGN as i32,
            pool,
            rows,
        },
        dense_bytes,
        native_experts: NativeExpertsLayout { rows: expert_rows },
        ple_shard,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merged_splits_q4_lite_geometry() {
        let mut cfg = Qwen4ExpModelConfig::default();
        cfg.n_layers = 40;
        cfg.n_embd = 2048;
        cfg.ssm_state_size = 128;
        cfg.ssm_k_heads = 16;
        cfg.ssm_v_heads = 32;
        cfg.ssm_value_dim = 4096;
        cfg.ssm_conv_channels = 2 * 16 * 128 + 4096; // 8192
        cfg.hc = 4;
        cfg.hc_lr = 256;

        let sp = merged_splits(&cfg);
        assert_eq!(sp.len(), 160);
        let qkv_g = &sp["blk.0.attn_qkv_gate.weight"];
        assert_eq!(qkv_g[0].target_name, "blk.0.attn_qkv.weight");
        assert_eq!((qkv_g[0].row_start, qkv_g[0].row_end), (0, 8192));
        assert_eq!(qkv_g[1].target_name, "blk.0.attn_gate.weight");
        assert_eq!((qkv_g[1].row_start, qkv_g[1].row_end), (8192, 12288));

        let ba = &sp["blk.39.ssm_beta_alpha.weight"];
        assert_eq!(ba[0].target_name, "blk.39.ssm_beta.weight");
        assert_eq!((ba[0].row_start, ba[0].row_end), (0, 32));
        assert_eq!(ba[1].target_name, "blk.39.ssm_alpha.weight");
        assert_eq!((ba[1].row_start, ba[1].row_end), (32, 64));

        let hc = &sp["blk.5.hc_attn_down_inject.weight"];
        assert_eq!(hc[0].target_name, "blk.5.hc_attn_down.weight");
        assert_eq!((hc[0].row_start, hc[0].row_end), (0, 256));
        assert_eq!(hc[1].target_name, "blk.5.hc_attn_inject.weight");
        assert_eq!((hc[1].row_start, hc[1].row_end), (256, 260));
    }

    #[test]
    fn form_of_matches_iq_pack_table() {
        assert_eq!(form_of("blk.0.ffn_gate_inp.weight"), Some(TargetForm::Bf16));
        assert_eq!(
            form_of("blk.3.hc_attn_inject.weight"),
            Some(TargetForm::Bf16)
        );
        assert_eq!(form_of("blk.1.ple_conv1d.weight"), Some(TargetForm::F16));
        assert_eq!(form_of("blk.1.ssm_norm.weight"), Some(TargetForm::F32));
        assert_eq!(form_of("blk.0.attn_qkv.weight"), None);
    }
}
