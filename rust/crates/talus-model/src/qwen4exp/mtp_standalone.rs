//! Standalone pure-Rust loader for `qwen4exp` MTP drafter packs (`dense.bin`/`dense.txt` +
//! `experts.bin`/`experts.txt`, e.g. `mtp/rt-dec7`), enabling `batch-mtp` drafting on top of
//! `OwnedMtpArena` without C++ `MtpDrafter*`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use talus_hip::{DeviceBuf, DeviceId};

/// Parsed metadata from `experts.txt`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpExpertsMeta {
    pub format: String,
    pub gu_type: i32,
    pub d_type: i32,
    pub n_expert: i64,
    pub n_embd: i64,
    pub n_ff: i64,
    pub blob_bytes: u64,
}

/// Parsed entry from `dense.txt`: `name kind rows cols off bytes`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpDenseEntry {
    pub name: String,
    pub kind: String,
    pub rows: i64,
    pub cols: i64,
    pub off: u64,
    pub bytes: u64,
}

/// Parse `dense.txt` lines (`name kind rows cols off bytes`).
pub fn parse_dense_txt(text: &str) -> Result<Vec<MtpDenseEntry>, String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let w: Vec<&str> = line.split_ascii_whitespace().collect();
        if w.len() < 6 {
            return Err(format!("mtp standalone: malformed dense.txt line: {line}"));
        }
        let bad = || format!("mtp standalone: invalid number in dense.txt line: {line}");
        out.push(MtpDenseEntry {
            name: w[0].to_string(),
            kind: w[1].to_string(),
            rows: w[2].parse().map_err(|_| bad())?,
            cols: w[3].parse().map_err(|_| bad())?,
            off: w[4].parse().map_err(|_| bad())?,
            bytes: w[5].parse().map_err(|_| bad())?,
        });
    }
    Ok(out)
}

/// Parse `experts.txt` key-value lines.
pub fn parse_experts_txt(text: &str) -> Result<MtpExpertsMeta, String> {
    let mut map = BTreeMap::<String, String>::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_ascii_whitespace();
        let (Some(k), Some(v)) = (it.next(), it.next()) else {
            return Err(format!(
                "mtp standalone: malformed experts.txt line: {line}"
            ));
        };
        map.insert(k.to_string(), v.to_string());
    }
    let get = |k: &str| {
        map.get(k)
            .cloned()
            .ok_or_else(|| format!("mtp standalone: experts.txt missing key `{k}`"))
    };
    let get_i64 = |k: &str| {
        get(k)?
            .parse::<i64>()
            .map_err(|_| format!("mtp standalone: invalid `{k}` in experts.txt"))
    };
    Ok(MtpExpertsMeta {
        format: get("format")?,
        gu_type: get_i64("gu_type")? as i32,
        d_type: get_i64("d_type")? as i32,
        n_expert: get_i64("n_expert")?,
        n_embd: get_i64("n_embd")?,
        n_ff: get_i64("n_ff")?,
        blob_bytes: get("blob_bytes")?
            .parse::<u64>()
            .map_err(|_| "mtp standalone: invalid `blob_bytes` in experts.txt".to_string())?,
    })
}

/// Resolved stateless `tk_qwen4exp_p3_*` launchers used to execute the single-layer
/// MTP drafter over `OwnedMtpArena` without C++ `MtpDrafter*`.
#[derive(Clone, Copy)]
pub struct StandaloneMtpFns {
    pub rms_norm: unsafe extern "C" fn(
        *mut f32,
        *const f32,
        std::ffi::c_int,
        std::ffi::c_int,
        f32,
        std::ffi::c_int,
        *mut std::ffi::c_void,
    ) -> std::ffi::c_int,
    pub quantize_q8_1: unsafe extern "C" fn(
        *const f32,
        *mut std::ffi::c_void,
        std::ffi::c_int,
        std::ffi::c_int,
        *mut std::ffi::c_void,
    ) -> std::ffi::c_int,
    pub mmvq: unsafe extern "C" fn(
        std::ffi::c_int,
        *const std::ffi::c_void,
        *const std::ffi::c_void,
        *mut f32,
        std::ffi::c_int,
        std::ffi::c_int,
        std::ffi::c_int,
        *mut std::ffi::c_void,
    ) -> std::ffi::c_int,
    pub qsa_gate: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        std::ffi::c_int,
        std::ffi::c_int,
        std::ffi::c_int,
        *const std::ffi::c_void,
        *mut std::ffi::c_void,
    ) -> std::ffi::c_int,
    pub gdn_commit_layers_raw: unsafe extern "C" fn(
        *mut f32,
        i64,
        i64,
        *const f32,
        i64,
        *const f32,
        i64,
        *const f32,
        *const f32,
        i64,
        std::ffi::c_int,
        std::ffi::c_int,
        std::ffi::c_int,
        std::ffi::c_int,
        std::ffi::c_int,
        *const i32,
        *mut std::ffi::c_void,
    ) -> std::ffi::c_int,
}

unsafe impl Send for StandaloneMtpFns {}
unsafe impl Sync for StandaloneMtpFns {}

impl StandaloneMtpFns {
    /// Resolve stateless MTP kernel launchers from the currently loaded kernel `.so`.
    pub fn load() -> Result<Self, String> {
        extern "C" {
            fn dlsym(
                handle: *mut std::ffi::c_void,
                symbol: *const std::ffi::c_char,
            ) -> *mut std::ffi::c_void;
        }
        let sym = |name: &std::ffi::CStr| -> Result<*mut std::ffi::c_void, String> {
            let p = unsafe { dlsym(std::ptr::null_mut(), name.as_ptr()) };
            if p.is_null() {
                Err(format!(
                    "mtp standalone: missing symbol {}",
                    name.to_string_lossy()
                ))
            } else {
                Ok(p)
            }
        };
        let rms = sym(c"tk_qwen4exp_p3_rms_norm")?;
        let qq8 = sym(c"tk_qwen4exp_p3_quantize_q8_1")?;
        let mmvq = sym(c"tk_qwen4exp_p3_mmvq")?;
        let gate = sym(c"tk_qwen4exp_p3_qsa_gate")?;
        let gdn_c = sym(c"tk_qwen4exp_p3_gdn_commit_layers_raw")?;
        unsafe {
            Ok(Self {
                rms_norm: std::mem::transmute_copy(&rms),
                quantize_q8_1: std::mem::transmute_copy(&qq8),
                mmvq: std::mem::transmute_copy(&mmvq),
                qsa_gate: std::mem::transmute_copy(&gate),
                gdn_commit_layers_raw: std::mem::transmute_copy(&gdn_c),
            })
        }
    }
}

/// Validated raw device pointers for all 28 tensors in an `rt-dec*` MTP drafter pack.
#[derive(Debug, Clone, Copy)]
pub struct StandaloneMtpRefs {
    pub fc_embedding: *const u8,
    pub fc_hidden: *const u8,
    pub pre_fc_norm_embedding: *const f32,
    pub pre_fc_norm_hidden: *const f32,
    pub hc_in_down: *const u16,
    pub hc_in_up: *const u16,
    pub hc_in_norm: *const f32,
    pub hc_attn_down: *const u16,
    pub hc_attn_inject: *const u16,
    pub hc_attn_up: *const u16,
    pub hc_attn_norm: *const f32,
    pub hc_mlp_down: *const u16,
    pub hc_mlp_inject: *const u16,
    pub hc_mlp_up: *const u16,
    pub hc_mlp_norm: *const f32,
    pub q_proj: *const u8,
    pub k_proj: *const u8,
    pub v_proj: *const u8,
    pub o_proj: *const u8,
    pub q_norm: *const f32,
    pub k_norm: *const f32,
    pub sh_gate: *const u8,
    pub sh_up: *const u8,
    pub sh_down: *const u8,
    pub gate: *const u16,
    pub sh_gate_inp: *const u16,
    pub token_embd: *const u8,
    pub output: *const u8,
}

// SAFETY: immutable device pointers owned by `StandaloneMtpWeights`.
unsafe impl Send for StandaloneMtpRefs {}
unsafe impl Sync for StandaloneMtpRefs {}

/// Device-resident weights loaded from an `rt-dec*` MTP drafter directory.
pub struct StandaloneMtpWeights {
    pub dense_dev: DeviceBuf<u8>,
    pub experts_dev: DeviceBuf<u8>,
    pub dense_entries: BTreeMap<String, MtpDenseEntry>,
    pub experts_meta: MtpExpertsMeta,
    pub refs: StandaloneMtpRefs,
}

impl StandaloneMtpWeights {
    /// Load `dense.bin`/`dense.txt` and `experts.bin`/`experts.txt` from `dir` onto `device`.
    pub fn load(device: DeviceId, dir: &Path) -> Result<Self, String> {
        let dense_txt = fs::read_to_string(dir.join("dense.txt"))
            .map_err(|e| format!("mtp standalone: read dense.txt: {e}"))?;
        let experts_txt = fs::read_to_string(dir.join("experts.txt"))
            .map_err(|e| format!("mtp standalone: read experts.txt: {e}"))?;
        let dense_list = parse_dense_txt(&dense_txt)?;
        let experts_meta = parse_experts_txt(&experts_txt)?;

        let dense_bytes = fs::read(dir.join("dense.bin"))
            .map_err(|e| format!("mtp standalone: read dense.bin: {e}"))?;
        let experts_bytes = fs::read(dir.join("experts.bin"))
            .map_err(|e| format!("mtp standalone: read experts.bin: {e}"))?;

        Self::from_buffers(
            device,
            dense_list,
            &dense_bytes,
            experts_meta,
            &experts_bytes,
        )
    }

    /// Load an in-file MTP block (`blk.<block_idx>.*`) or standalone MTP sidecar GGUF directly in
    /// memory (replaces `tools/mtp_qwen4_rt.py` on disk).
    pub fn load_from_gguf(
        device: DeviceId,
        gguf_path: &Path,
        block_idx: usize,
    ) -> Result<Self, String> {
        use talus_core_api::QuantType;
        use talus_gguf::GgufModel;
        use talus_kernels::quant::{dequantize_row, f32_to_bf16, quantize_row_q8_0};

        let gm = GgufModel::open(gguf_path)
            .map_err(|e| format!("mtp gguf: open {}: {e}", gguf_path.display()))?;
        let pfx = format!("blk.{block_idx}.");

        let find =
            |name: &str| -> Result<(&talus_gguf::GgufFile, &talus_gguf::TensorEntry), String> {
                let loc = gm
                    .tensor_location(name)
                    .ok_or_else(|| format!("mtp gguf: missing tensor `{name}`"))?;
                let shard = &gm.shards()[loc.shard_idx];
                let entry = shard
                    .find_tensor(name)
                    .ok_or_else(|| format!("mtp gguf: missing tensor entry `{name}`"))?;
                Ok((shard, entry))
            };

        let dequant_all = |name: &str| -> Result<(Vec<f32>, usize, usize), String> {
            let (shard, entry) = find(name)?;
            let ne0 = entry.dims[0] as usize;
            let ne1 = if entry.n_dims >= 2 {
                entry.dims[1] as usize
            } else {
                1
            };
            let raw = shard
                .tensor_data(entry)
                .map_err(|e| format!("mtp gguf: read {name}: {e}"))?;
            let rb = talus_kernels::quant::row_bytes(entry.qtype, ne0)
                .map_err(|e| format!("mtp gguf: row_bytes {name}: {e}"))?;
            let mut out = vec![0.0f32; ne0 * ne1];
            for r in 0..ne1 {
                dequantize_row(
                    entry.qtype,
                    &raw[r * rb..(r + 1) * rb],
                    &mut out[r * ne0..(r + 1) * ne0],
                )
                .map_err(|e| format!("mtp gguf: dequantize {name}: {e}"))?;
            }
            Ok((out, ne1, ne0))
        };

        let encode_q8_0_rows =
            |vals: &[f32], rows: usize, cols: usize| -> Result<Vec<u8>, String> {
                let rb = (cols / 32) * 34;
                let mut out = vec![0u8; rows * rb];
                for r in 0..rows {
                    quantize_row_q8_0(
                        &vals[r * cols..(r + 1) * cols],
                        &mut out[r * rb..(r + 1) * rb],
                    )
                    .map_err(|e| format!("mtp gguf: quantize_row_q8_0: {e}"))?;
                }
                Ok(out)
            };

        let encode_bf16 = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            out
        };

        let encode_f32 = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };

        let q8_or_raw = |name: &str| -> Result<(Vec<u8>, i64, i64), String> {
            let (shard, entry) = find(name)?;
            let ne0 = entry.dims[0] as usize;
            let ne1 = if entry.n_dims >= 2 {
                entry.dims[1] as usize
            } else {
                1
            };
            if entry.qtype == QuantType::Q8_0 {
                let raw = shard
                    .tensor_data(entry)
                    .map_err(|e| format!("mtp gguf: read {name}: {e}"))?;
                return Ok((raw.to_vec(), ne1 as i64, ne0 as i64));
            }
            let (vals, rows, cols) = dequant_all(name)?;
            Ok((
                encode_q8_0_rows(&vals, rows, cols)?,
                rows as i64,
                cols as i64,
            ))
        };

        let mut dense_bytes = Vec::<u8>::new();
        let mut dense_list = Vec::<MtpDenseEntry>::new();
        let mut push = |name: &str, kind: &str, rows: i64, cols: i64, raw: &[u8]| {
            let pad = (256 - (dense_bytes.len() % 256)) % 256;
            if pad > 0 {
                dense_bytes.resize(dense_bytes.len() + pad, 0);
            }
            let off = dense_bytes.len() as u64;
            dense_bytes.extend_from_slice(raw);
            dense_list.push(MtpDenseEntry {
                name: name.to_string(),
                kind: kind.to_string(),
                rows,
                cols,
                off,
                bytes: raw.len() as u64,
            });
        };

        // ---- input branches: eh_proj [n, 2n] -> fc_embedding | fc_hidden
        let (eh, eh_rows, eh_cols) = dequant_all(&format!("{pfx}nextn.eh_proj.weight"))?;
        let n = eh_rows;
        if eh_cols != 2 * n {
            return Err(format!(
                "mtp gguf: expected eh_proj shape ({n}, {}), got ({eh_rows}, {eh_cols})",
                2 * n
            ));
        }
        let mut fc_emb = Vec::with_capacity(n * n);
        let mut fc_hid = Vec::with_capacity(n * n);
        for r in 0..n {
            fc_emb.extend_from_slice(&eh[r * eh_cols..r * eh_cols + n]);
            fc_hid.extend_from_slice(&eh[r * eh_cols + n..r * eh_cols + 2 * n]);
        }
        push(
            "fc_embedding.weight",
            "q8_0",
            n as i64,
            n as i64,
            &encode_q8_0_rows(&fc_emb, n, n)?,
        );
        push(
            "fc_hidden.weight",
            "q8_0",
            n as i64,
            n as i64,
            &encode_q8_0_rows(&fc_hid, n, n)?,
        );
        let (enorm, _, _) = dequant_all(&format!("{pfx}nextn.enorm.weight"))?;
        push(
            "pre_fc_norm_embedding.weight",
            "f32",
            1,
            enorm.len() as i64,
            &encode_f32(&enorm),
        );
        let (hnorm, _, _) = dequant_all(&format!("{pfx}nextn.hnorm.weight"))?;
        push(
            "pre_fc_norm_hidden.weight",
            "f32",
            1,
            hnorm.len() as i64,
            &encode_f32(&hnorm),
        );

        // ---- hc head mixer
        let (hm, hm_r, hm_c) = dequant_all(&format!("{pfx}nextn.hc_head_down.weight"))?;
        let (hu, hu_r, hu_c) = dequant_all(&format!("{pfx}nextn.hc_head_up.weight"))?;
        let (hcn, _, _) = dequant_all(&format!("{pfx}nextn.hc_head_norm.weight"))?;
        push(
            "hyper_connection_mixer.input_mix_weight_down.weight",
            "bf16",
            hm_r as i64,
            hm_c as i64,
            &encode_bf16(&hm),
        );
        push(
            "hyper_connection_mixer.input_mix_weight_up.weight",
            "bf16",
            hu_r as i64,
            hu_c as i64,
            &encode_bf16(&hu),
        );
        push(
            "hyper_connection_mixer.hc_norm.weight",
            "f32",
            1,
            hcn.len() as i64,
            &encode_f32(&hcn),
        );

        // ---- attention / FFN hyper-connections (fused down+inject -> split)
        let hc_dim_count = 4usize;
        for (dst_pfx, src_di, src_up, src_norm) in [
            (
                "attn_hyper_connection",
                format!("{pfx}hc_attn_down_inject.weight"),
                format!("{pfx}hc_attn_up.weight"),
                format!("{pfx}hc_attn_norm.weight"),
            ),
            (
                "mlp_hyper_connection",
                format!("{pfx}hc_ffn_down_inject.weight"),
                format!("{pfx}hc_ffn_up.weight"),
                format!("{pfx}hc_ffn_norm.weight"),
            ),
        ] {
            let (di, di_r, di_c) = dequant_all(&src_di)?;
            let lr = di_r
                .checked_sub(hc_dim_count)
                .ok_or_else(|| format!("mtp gguf: {src_di} has too few rows ({di_r})"))?;
            push(
                &format!("{dst_pfx}.input_mix_weight_down.weight"),
                "bf16",
                lr as i64,
                di_c as i64,
                &encode_bf16(&di[..lr * di_c]),
            );
            push(
                &format!("{dst_pfx}.block_inject_weight.weight"),
                "bf16",
                hc_dim_count as i64,
                di_c as i64,
                &encode_bf16(&di[lr * di_c..]),
            );
            let (u, u_r, u_c) = dequant_all(&src_up)?;
            push(
                &format!("{dst_pfx}.input_mix_weight_up.weight"),
                "bf16",
                u_r as i64,
                u_c as i64,
                &encode_bf16(&u),
            );
            let (g, _, _) = dequant_all(&src_norm)?;
            push(
                &format!("{dst_pfx}.hc_norm.weight"),
                "f32",
                1,
                g.len() as i64,
                &encode_f32(&g),
            );
        }

        // ---- attention projections & norms
        for (src_s, dst_s) in [
            ("attn_q.weight", "self_attn.q_proj.weight"),
            ("attn_k.weight", "self_attn.k_proj.weight"),
            ("attn_v.weight", "self_attn.v_proj.weight"),
            ("attn_output.weight", "self_attn.o_proj.weight"),
        ] {
            let (raw, r, c) = q8_or_raw(&format!("{pfx}{src_s}"))?;
            push(dst_s, "q8_0", r, c, &raw);
        }
        for (src_s, dst_s) in [
            ("attn_q_norm.weight", "self_attn.q_norm.weight"),
            ("attn_k_norm.weight", "self_attn.k_norm.weight"),
        ] {
            let (g, _, _) = dequant_all(&format!("{pfx}{src_s}"))?;
            push(dst_s, "f32", 1, g.len() as i64, &encode_f32(&g));
        }

        // ---- shared expert, its gate, and router
        for (src_s, dst_s) in [
            (
                "ffn_gate_shexp.weight",
                "mlp.shared_expert.gate_proj.weight",
            ),
            ("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
            (
                "ffn_down_shexp.weight",
                "mlp.shared_expert.down_proj.weight",
            ),
        ] {
            let (raw, r, c) = q8_or_raw(&format!("{pfx}{src_s}"))?;
            push(dst_s, "q8_0", r, c, &raw);
        }
        let (rg, rg_r, rg_c) = dequant_all(&format!("{pfx}ffn_gate_inp.weight"))?;
        push(
            "mlp.gate.weight",
            "bf16",
            rg_r as i64,
            rg_c as i64,
            &encode_bf16(&rg),
        );
        let (sg, _, _) = dequant_all(&format!("{pfx}ffn_gate_inp_shexp.weight"))?;
        push(
            "mlp.shared_expert_gate.weight",
            "bf16",
            1,
            sg.len() as i64,
            &encode_bf16(&sg),
        );

        // ---- embedding / output head
        for src in ["token_embd.weight", "output.weight"] {
            let (raw, r, c) = q8_or_raw(src)?;
            push(src, "q8_0", r, c, &raw);
        }

        // ---- routed experts: interleave per expert [gate | up | down] in native GGUF quant format
        let (gs, ge) = find(&format!("{pfx}ffn_gate_exps.weight"))?;
        let (us, ue) = find(&format!("{pfx}ffn_up_exps.weight"))?;
        let (ds, de) = find(&format!("{pfx}ffn_down_exps.weight"))?;
        let n_expert = ge.dims[2] as usize;
        let n_embd = ge.dims[0] as usize;
        let n_ff = ge.dims[1] as usize;
        let g_raw = gs
            .tensor_data(ge)
            .map_err(|e| format!("mtp gguf: read gate_exps: {e}"))?;
        let u_raw = us
            .tensor_data(ue)
            .map_err(|e| format!("mtp gguf: read up_exps: {e}"))?;
        let d_raw = ds
            .tensor_data(de)
            .map_err(|e| format!("mtp gguf: read down_exps: {e}"))?;
        let g_exp_bytes = g_raw.len() / n_expert;
        let u_exp_bytes = u_raw.len() / n_expert;
        let d_exp_bytes = d_raw.len() / n_expert;
        let blob_bytes = g_exp_bytes + u_exp_bytes + d_exp_bytes;
        let mut experts_bytes = Vec::with_capacity(n_expert * blob_bytes);
        for e in 0..n_expert {
            experts_bytes.extend_from_slice(&g_raw[e * g_exp_bytes..(e + 1) * g_exp_bytes]);
            experts_bytes.extend_from_slice(&u_raw[e * u_exp_bytes..(e + 1) * u_exp_bytes]);
            experts_bytes.extend_from_slice(&d_raw[e * d_exp_bytes..(e + 1) * d_exp_bytes]);
        }
        let experts_meta = MtpExpertsMeta {
            format: ge.qtype.name().to_ascii_lowercase(),
            gu_type: ge.qtype.ggml_type_id() as i32,
            d_type: de.qtype.ggml_type_id() as i32,
            n_expert: n_expert as i64,
            n_embd: n_embd as i64,
            n_ff: n_ff as i64,
            blob_bytes: blob_bytes as u64,
        };

        Self::from_buffers(
            device,
            dense_list,
            &dense_bytes,
            experts_meta,
            &experts_bytes,
        )
    }

    fn from_buffers(
        device: DeviceId,
        dense_list: Vec<MtpDenseEntry>,
        dense_bytes: &[u8],
        experts_meta: MtpExpertsMeta,
        experts_bytes: &[u8],
    ) -> Result<Self, String> {
        let expected_exp = experts_meta
            .n_expert
            .max(0)
            .checked_mul(experts_meta.blob_bytes as i64)
            .ok_or_else(|| "mtp standalone: experts size overflow".to_string())?
            as usize;
        if experts_bytes.len() < expected_exp {
            return Err(format!(
                "mtp standalone: experts.bin truncated ({} < {})",
                experts_bytes.len(),
                expected_exp
            ));
        }

        let mut dense_entries = BTreeMap::new();
        for e in dense_list {
            let end = e
                .off
                .checked_add(e.bytes)
                .ok_or_else(|| format!("mtp standalone: overflow for tensor {}", e.name))?;
            if end as usize > dense_bytes.len() {
                return Err(format!(
                    "mtp standalone: dense.bin truncated for {} ({end} > {})",
                    e.name,
                    dense_bytes.len()
                ));
            }
            dense_entries.insert(e.name.clone(), e);
        }

        let dense_dev = DeviceBuf::<u8>::alloc(device, dense_bytes.len())
            .map_err(|e| format!("mtp standalone: alloc dense ({}B): {e}", dense_bytes.len()))?;
        dense_dev
            .copy_from_host(dense_bytes)
            .map_err(|e| format!("mtp standalone: upload dense: {e}"))?;

        let experts_dev = DeviceBuf::<u8>::alloc(device, experts_bytes.len()).map_err(|e| {
            format!(
                "mtp standalone: alloc experts ({}B): {e}",
                experts_bytes.len()
            )
        })?;
        experts_dev
            .copy_from_host(experts_bytes)
            .map_err(|e| format!("mtp standalone: upload experts: {e}"))?;

        let ptr = |name: &str| -> Result<*const u8, String> {
            let e = dense_entries
                .get(name)
                .ok_or_else(|| format!("mtp standalone: missing tensor `{name}` in dense.txt"))?;
            Ok(unsafe { dense_dev.as_ptr().add(e.off as usize) })
        };
        let refs = StandaloneMtpRefs {
            fc_embedding: ptr("fc_embedding.weight")?,
            fc_hidden: ptr("fc_hidden.weight")?,
            pre_fc_norm_embedding: ptr("pre_fc_norm_embedding.weight")?.cast(),
            pre_fc_norm_hidden: ptr("pre_fc_norm_hidden.weight")?.cast(),
            hc_in_down: ptr("hyper_connection_mixer.input_mix_weight_down.weight")?.cast(),
            hc_in_up: ptr("hyper_connection_mixer.input_mix_weight_up.weight")?.cast(),
            hc_in_norm: ptr("hyper_connection_mixer.hc_norm.weight")?.cast(),
            hc_attn_down: ptr("attn_hyper_connection.input_mix_weight_down.weight")?.cast(),
            hc_attn_inject: ptr("attn_hyper_connection.block_inject_weight.weight")?.cast(),
            hc_attn_up: ptr("attn_hyper_connection.input_mix_weight_up.weight")?.cast(),
            hc_attn_norm: ptr("attn_hyper_connection.hc_norm.weight")?.cast(),
            hc_mlp_down: ptr("mlp_hyper_connection.input_mix_weight_down.weight")?.cast(),
            hc_mlp_inject: ptr("mlp_hyper_connection.block_inject_weight.weight")?.cast(),
            hc_mlp_up: ptr("mlp_hyper_connection.input_mix_weight_up.weight")?.cast(),
            hc_mlp_norm: ptr("mlp_hyper_connection.hc_norm.weight")?.cast(),
            q_proj: ptr("self_attn.q_proj.weight")?,
            k_proj: ptr("self_attn.k_proj.weight")?,
            v_proj: ptr("self_attn.v_proj.weight")?,
            o_proj: ptr("self_attn.o_proj.weight")?,
            q_norm: ptr("self_attn.q_norm.weight")?.cast(),
            k_norm: ptr("self_attn.k_norm.weight")?.cast(),
            sh_gate: ptr("mlp.shared_expert.gate_proj.weight")?,
            sh_up: ptr("mlp.shared_expert.up_proj.weight")?,
            sh_down: ptr("mlp.shared_expert.down_proj.weight")?,
            gate: ptr("mlp.gate.weight")?.cast(),
            sh_gate_inp: ptr("mlp.shared_expert_gate.weight")?.cast(),
            token_embd: ptr("token_embd.weight")?,
            output: ptr("output.weight")?,
        };

        Ok(Self {
            dense_dev,
            experts_dev,
            dense_entries,
            experts_meta,
            refs,
        })
    }

    /// Return a raw device pointer to the named dense tensor, or `None` if absent.
    pub fn tensor_ptr(&self, name: &str) -> Option<*const u8> {
        let e = self.dense_entries.get(name)?;
        // SAFETY: `e.off + e.bytes <= dense_dev.len()` verified at load time.
        Some(unsafe { self.dense_dev.as_ptr().add(e.off as usize) })
    }

    /// Total GPU memory footprint in bytes.
    pub fn total_bytes(&self) -> u64 {
        (self.dense_dev.len() + self.experts_dev.len()) as u64
    }
}

/// Pure-Rust single-layer batched MTP drafter running over `StandaloneMtpWeights`
/// without any C++ `MtpDrafter*` pointer. Supports up to `MTP_MAX_BATCH = 8` concurrent slots
/// in a single weight pass per draft step.
#[allow(dead_code)]
pub struct StandaloneMtpDrafter {
    pub fns: MtpRunnerFns,
    pub max_batch: usize,
    pub win_len: usize,
    pub n_embd: i64,
    pub hc: i64,
    pub hc_lr: i64,
    pub n_head: i64,
    pub n_kv: i64,
    pub head_dim: i64,
    pub n_rot: i64,
    pub n_ff: i64,
    pub n_expert: i64,
    pub k_used: i64,
    pub n_vocab: i64,
    pub gu_type: i32,
    pub d_type: i32,
    pub blob_bytes: i64,
    // Per-slot F16 KV rings (`[win_len, n_kv * head_dim]`) via `tk_qwen4exp_p3_kv_append_raw`.
    pub k_rings: Vec<DeviceBuf<u16>>,
    pub v_rings: Vec<DeviceBuf<u16>>,
    pub qsa_sel_dev: DeviceBuf<i32>,
    pub page_table_dev: DeviceBuf<i32>,
    pub step_dev: DeviceBuf<i32>,
    pub qsa_scratch: DeviceBuf<f32>,
    pub slot_kv_len: Vec<i32>,
    // Resident expert identity tables (all 256 experts are device-resident).
    pub res_dev: DeviceBuf<i32>,
    pub slot_off_dev: DeviceBuf<u64>,
    // Scratch buffers sized for `max_batch`.
    pub tok_dev: DeviceBuf<i32>,
    pub pos_dev: DeviceBuf<i32>,
    pub pos_head_dev: DeviceBuf<i32>,
    pub pos_kv_dev: DeviceBuf<i32>,
    pub out_tok_dev: DeviceBuf<i32>,
    pub emb: DeviceBuf<f32>,
    pub en: DeviceBuf<f32>,
    pub e2: DeviceBuf<f32>,
    pub hn: DeviceBuf<f32>,
    pub h2: DeviceBuf<f32>,
    pub r: DeviceBuf<f32>,
    pub r_out: DeviceBuf<f32>,
    pub mixed: DeviceBuf<f32>,
    pub bo: DeviceBuf<f32>,
    pub inj: DeviceBuf<f32>,
    pub inj2: DeviceBuf<f32>,
    pub gr_lo: DeviceBuf<f32>,
    pub gr_rs: DeviceBuf<f32>,
    pub gr_xn: DeviceBuf<f32>,
    pub qfull: DeviceBuf<f32>,
    pub qcur: DeviceBuf<f32>,
    pub kcur: DeviceBuf<f32>,
    pub vcur: DeviceBuf<f32>,
    pub attn: DeviceBuf<f32>,
    pub attn_part: DeviceBuf<f32>,
    pub attn32: DeviceBuf<f32>,
    pub xq: DeviceBuf<u8>,
    pub logits_exp: DeviceBuf<f32>,
    pub ids: DeviceBuf<i32>,
    pub w: DeviceBuf<f32>,
    pub plan: DeviceBuf<i32>,
    pub plan_err: DeviceBuf<u32>,
    pub parts: DeviceBuf<f32>,
    pub hit_scratch: DeviceBuf<u8>,
    pub sh_bf16: DeviceBuf<u16>,
    pub sh_gate: DeviceBuf<f32>,
    pub sh_up: DeviceBuf<f32>,
    pub sh_g: DeviceBuf<f32>,
    pub shared: DeviceBuf<f32>,
    pub vocab_logits: DeviceBuf<f32>,
    pub sub_output_dev: Option<DeviceBuf<u8>>,
    pub sub_head_type: i32,
    pub sub_ids_dev: Option<DeviceBuf<i32>>,
    pub sub_ids_host: Vec<i32>,
    pub sub_n: i32,
    pub argmax_scratch: DeviceBuf<u8>,
    pub r_in_buf: DeviceBuf<f32>,
    pub rin_ptrs: Vec<usize>,
    pub step_graphs:
        std::collections::BTreeMap<(Vec<usize>, bool), talus_hip::graph::CapturedGraph>,
    pub stream_raw: *mut std::ffi::c_void,
}

unsafe impl Send for StandaloneMtpDrafter {}

/// Resolved stateless launchers from `libtalus_kernels_qwen4_q4lite.so` and `libtalus_kernels_common.so`.
#[derive(Clone, Copy)]
#[allow(clippy::type_complexity)]
pub struct MtpRunnerFns {
    pub embed_rows: unsafe extern "C" fn(
        *mut std::ffi::c_void,
        i32,
        *const std::ffi::c_void,
        usize,
        *const i32,
        i64,
        i64,
        *mut f32,
        *mut std::ffi::c_void,
    ) -> i32,
    pub rms_norm: unsafe extern "C" fn(
        *mut f32,
        *const f32,
        i32,
        i32,
        f32,
        i32,
        *mut std::ffi::c_void,
    ) -> i32,
    pub rms_norm_grouped: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        i32,
        f32,
        *mut std::ffi::c_void,
    ),
    pub add_streams_broadcast: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        i64,
        i32,
        i32,
        *mut std::ffi::c_void,
    ),
    pub quantize_q8_1: unsafe extern "C" fn(
        *const f32,
        *mut std::ffi::c_void,
        i32,
        i32,
        *mut std::ffi::c_void,
    ) -> i32,
    pub mmvq: unsafe extern "C" fn(
        i32,
        *const std::ffi::c_void,
        *const std::ffi::c_void,
        *mut f32,
        i32,
        i32,
        i32,
        *mut std::ffi::c_void,
    ) -> i32,
    pub bf16_gemv_multi: unsafe extern "C" fn(
        *const f32,
        i64,
        *const u16,
        *mut f32,
        i64,
        i64,
        i64,
        i32,
        *mut std::ffi::c_void,
    ) -> i32,
    pub fused_gr_read_multi: unsafe extern "C" fn(
        *const super::ffi::TkP3GrArgs,
        i32,
        *mut f32,
        *mut std::ffi::c_void,
    ) -> i32,
    pub gr_write: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        i64,
        i64,
        i64,
        *mut f32,
        i32,
        i32,
        *mut std::ffi::c_void,
    ) -> i32,
    pub rms_norm_rope: unsafe extern "C" fn(
        *const f32,
        i32,
        *const f32,
        *mut f32,
        i32,
        i32,
        i32,
        f32,
        *const i32,
        *mut std::ffi::c_void,
    ) -> i32,
    pub kv_append_raw: unsafe extern "C" fn(
        *const super::decode::TkP3QsaRaw,
        *const i32,
        i32,
        *const f32,
        *const f32,
        i32,
        i32,
        *mut std::ffi::c_void,
    ) -> i32,
    pub qsa_attn_raw: unsafe extern "C" fn(
        *const super::decode::TkP3QsaRaw,
        *const f32,
        *const i32,
        *const i32,
        i64,
        *mut f32,
        *mut f32,
        i64,
        *mut std::ffi::c_void,
    ) -> i32,
    pub qsa_gate: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        i32,
        i32,
        i32,
        *const std::ffi::c_void,
        *mut std::ffi::c_void,
    ) -> i32,
    pub router_topk_plan_256k8: unsafe extern "C" fn(
        *const f32,
        *mut i32,
        *mut f32,
        i32,
        *const i32,
        *const u8,
        *const u64,
        i64,
        *mut i32,
        i64,
        *mut u32,
        u32,
        *mut u32,
        *mut std::ffi::c_void,
    ) -> i32,
    pub expert_grouped_raw: unsafe extern "C" fn(
        i32,
        i32,
        i64,
        i64,
        *const u64,
        *const i32,
        *const i32,
        *const i32,
        *const i32,
        i64,
        *const std::ffi::c_void,
        *mut std::ffi::c_void,
        *mut f32,
        i64,
        *mut std::ffi::c_void,
    ) -> i32,
    pub f32_to_bf16: unsafe extern "C" fn(*const f32, *mut u16, i64, *mut std::ffi::c_void) -> i32,
    pub shared_expert_multi: unsafe extern "C" fn(
        i32,
        *const f32,
        *const u16,
        i32,
        *const std::ffi::c_void,
        i32,
        *const std::ffi::c_void,
        i32,
        *const std::ffi::c_void,
        *mut std::ffi::c_void,
        *const u16,
        *mut f32,
        *mut f32,
        *mut f32,
        *mut f32,
        i64,
        i64,
        *const std::ffi::c_void,
        i32,
        *mut std::ffi::c_void,
    ) -> i32,
    pub moe_combine: unsafe extern "C" fn(
        i32,
        *const f32,
        *const f32,
        *const i32,
        *const i32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        i64,
        i64,
        i32,
        *mut std::ffi::c_void,
    ) -> i32,
    pub sample_greedy:
        unsafe extern "C" fn(*const f32, i32, i32, *mut i32, *mut std::ffi::c_void) -> i32,
    pub map_ids: unsafe extern "C" fn(*mut i32, *const i32, i32, *mut std::ffi::c_void),
}

unsafe impl Send for MtpRunnerFns {}
unsafe impl Sync for MtpRunnerFns {}

impl MtpRunnerFns {
    pub fn load() -> Result<Self, String> {
        extern "C" {
            fn dlsym(
                handle: *mut std::ffi::c_void,
                symbol: *const std::ffi::c_char,
            ) -> *mut std::ffi::c_void;
        }
        let sym = |name: &std::ffi::CStr| -> Result<*mut std::ffi::c_void, String> {
            let p = unsafe { dlsym(std::ptr::null_mut(), name.as_ptr()) };
            if p.is_null() {
                Err(format!(
                    "mtp runner: missing symbol {}",
                    name.to_string_lossy()
                ))
            } else {
                Ok(p)
            }
        };
        unsafe {
            Ok(Self {
                embed_rows: std::mem::transmute_copy(&sym(c"tk_q36_embed_rows")?),
                rms_norm: std::mem::transmute_copy(&sym(c"tk_qwen4exp_p3_rms_norm")?),
                rms_norm_grouped: std::mem::transmute_copy(&sym(
                    c"tk_qwen4exp_p2_rms_norm_grouped",
                )?),
                add_streams_broadcast: std::mem::transmute_copy(&sym(
                    c"tk_qwen4exp_p2_add_streams_broadcast",
                )?),
                quantize_q8_1: std::mem::transmute_copy(&sym(c"tk_qwen4exp_p3_quantize_q8_1")?),
                mmvq: std::mem::transmute_copy(&sym(c"tk_qwen4exp_p3_mmvq")?),
                bf16_gemv_multi: std::mem::transmute_copy(&sym(c"tk_qwen4exp_p3_bf16_gemv_multi")?),
                fused_gr_read_multi: std::mem::transmute_copy(&sym(
                    c"tk_qwen4exp_p3_fused_gr_read_multi",
                )?),
                gr_write: std::mem::transmute_copy(&sym(c"tk_qwen4exp_p3_gr_write")?),
                rms_norm_rope: std::mem::transmute_copy(&sym(c"tk_qwen4exp_p3_rms_norm_rope")?),
                kv_append_raw: std::mem::transmute_copy(&sym(c"tk_qwen4exp_p3_kv_append_raw")?),
                qsa_attn_raw: std::mem::transmute_copy(&sym(c"tk_qwen4exp_p3_qsa_attn_raw")?),
                qsa_gate: std::mem::transmute_copy(&sym(c"tk_qwen4exp_p3_qsa_gate")?),
                router_topk_plan_256k8: std::mem::transmute_copy(&sym(
                    c"tk_qwen4exp_p3_router_topk_plan_256k8",
                )?),
                expert_grouped_raw: std::mem::transmute_copy(&sym(
                    c"tk_qwen4exp_p3_expert_grouped_raw",
                )?),
                f32_to_bf16: std::mem::transmute_copy(&sym(c"tk_qwen4exp_p3_f32_to_bf16")?),
                shared_expert_multi: std::mem::transmute_copy(&sym(
                    c"tk_qwen4exp_p3_shared_expert_multi",
                )?),
                moe_combine: std::mem::transmute_copy(&sym(c"tk_qwen4exp_p3_moe_combine")?),
                sample_greedy: std::mem::transmute_copy(&sym(c"tk_qwen4exp_p3_sample_greedy")?),
                map_ids: std::mem::transmute_copy(&sym(c"_ZN6strata7kernels7map_idsEPiPKiiPv")?),
            })
        }
    }
}

impl StandaloneMtpDrafter {
    pub const MAX_BATCH: usize = 8;

    /// Allocate per-slot KV rings and scratch buffers for the 1-layer MTP drafter.
    /// If `draft_vocab_path` is non-empty and valid (e.g. `data/draft_vocab_en.bin`), gathers
    /// only those rows of `output.weight` into `sub_output_dev` (84 MiB vs 540 MiB full head).
    pub fn new(
        device: DeviceId,
        weights: &StandaloneMtpWeights,
        max_batch: usize,
        win_len: usize,
        draft_vocab_path: &str,
        stream_raw: *mut std::ffi::c_void,
    ) -> Result<Self, String> {
        // Pack all 9 MTP q8_0 projections + subset draft head (matching `main:src/core/mtp.cpp:749`).
        {
            extern "C" {
                fn dlsym(
                    handle: *mut std::ffi::c_void,
                    symbol: *const std::ffi::c_char,
                ) -> *mut std::ffi::c_void;
            }
            let sym = unsafe {
                dlsym(
                    std::ptr::null_mut(),
                    c"_ZN6strata7kernels16native_q8_0_packEPKviiPKc".as_ptr(),
                )
            };
            if !sym.is_null() {
                type FnPackQ8 =
                    unsafe extern "C" fn(*const std::ffi::c_void, i32, i32, *const i8) -> bool;
                let pack: FnPackQ8 = unsafe { std::mem::transmute_copy(&sym) };
                let r = &weights.refs;
                let (ne, nh, hd, nkv, nf) = (
                    weights.experts_meta.n_embd as i32,
                    16i32,
                    256i32,
                    2i32,
                    weights.experts_meta.n_ff as i32,
                );
                let items: [(*const std::ffi::c_void, i32, i32, &std::ffi::CStr); 9] = [
                    (r.fc_embedding.cast(), ne, ne, c"mtp.fc_embedding"),
                    (r.fc_hidden.cast(), ne, ne, c"mtp.fc_hidden"),
                    (r.q_proj.cast(), ne, nh * 2 * hd, c"mtp.q_proj"),
                    (r.k_proj.cast(), ne, nkv * hd, c"mtp.k_proj"),
                    (r.v_proj.cast(), ne, nkv * hd, c"mtp.v_proj"),
                    (r.o_proj.cast(), nh * hd, ne, c"mtp.o_proj"),
                    (r.sh_gate.cast(), ne, nf, c"mtp.sh_gate"),
                    (r.sh_up.cast(), ne, nf, c"mtp.sh_up"),
                    (r.sh_down.cast(), nf, ne, c"mtp.sh_down"),
                ];
                let mut packed = 0usize;
                for (ptr, k_in, n_out, name) in items {
                    if !ptr.is_null() && unsafe { pack(ptr, k_in, n_out, name.as_ptr()) } {
                        packed += 1;
                    }
                }
                if packed > 0 {
                    eprintln!("talus-qwen4exp: MTP packed {packed}/9 Q8_0 matrices for decode");
                }
            }
        }

        let fns = MtpRunnerFns::load()?;
        let mb = max_batch.clamp(1, Self::MAX_BATCH);
        let wl = win_len.clamp(64, 4096);
        let meta = &weights.experts_meta;
        let n_embd = meta.n_embd; // 2048
        let n_ff = meta.n_ff; // 512
        let n_expert = meta.n_expert; // 256
        let k_used = 8i64;
        let hc = 4i64;
        let hc_lr = 256i64;
        let n_head = 16i64;
        let n_kv = 2i64;
        let head_dim = 256i64;
        let n_rot = 64i64;
        let n_vocab = weights
            .dense_entries
            .get("output.weight")
            .map(|e| e.rows)
            .unwrap_or(248_320);

        let kv_width = (n_kv * head_dim) as usize;
        let mut k_rings = Vec::with_capacity(mb);
        let mut v_rings = Vec::with_capacity(mb);
        for _ in 0..mb {
            k_rings.push(
                DeviceBuf::<u16>::zeros(device, wl * kv_width)
                    .map_err(|e| format!("mtp runner: k_ring alloc: {e}"))?,
            );
            v_rings.push(
                DeviceBuf::<u16>::zeros(device, wl * kv_width)
                    .map_err(|e| format!("mtp runner: v_ring alloc: {e}"))?,
            );
        }
        let sel_host: Vec<i32> = (0..wl as i32).collect();
        let qsa_sel_dev = DeviceBuf::<i32>::from_slice(device, &sel_host)
            .map_err(|e| format!("mtp runner: qsa_sel_dev: {e}"))?;
        let page_table_dev = DeviceBuf::<i32>::from_slice(device, &sel_host)
            .map_err(|e| format!("mtp runner: page_table_dev: {e}"))?;
        let step_dev = DeviceBuf::<i32>::zeros(device, mb * 4)
            .map_err(|e| format!("mtp runner: step_dev: {e}"))?;
        let qsa_scratch = DeviceBuf::<f32>::zeros(device, (n_head as usize) * wl * 2 + 65536)
            .map_err(|e| format!("mtp runner: qsa_scratch: {e}"))?;
        let slot_kv_len = vec![0i32; mb];

        let res_host: Vec<i32> = (0..n_expert as i32).collect();
        let slot_off_host: Vec<u64> = (0..n_expert as u64).map(|e| e * meta.blob_bytes).collect();
        let res_dev = DeviceBuf::<i32>::alloc(device, res_host.len())
            .map_err(|e| format!("mtp runner: res_dev: {e}"))?;
        res_dev
            .copy_from_host(&res_host)
            .map_err(|e| format!("mtp runner: res upload: {e}"))?;
        let slot_off_dev = DeviceBuf::<u64>::alloc(device, slot_off_host.len())
            .map_err(|e| format!("mtp runner: slot_off_dev: {e}"))?;
        slot_off_dev
            .copy_from_host(&slot_off_host)
            .map_err(|e| format!("mtp runner: slot_off upload: {e}"))?;

        let n = n_embd as usize;
        let hcn = (hc * n_embd) as usize;
        let hclr = hc_lr as usize;
        let capx = mb * k_used as usize;
        let plan_i32 = 4 + (capx + 1) + 2 * capx + 2 + 8 * capx + (capx + 1) + 32;
        let attn_part_f = 1024usize;

        let a_f32 = |cnt: usize| -> Result<DeviceBuf<f32>, String> {
            DeviceBuf::<f32>::zeros(device, cnt.max(1))
                .map_err(|e| format!("mtp runner: alloc f32[{cnt}]: {e}"))
        };
        let a_u8 = |cnt: usize| -> Result<DeviceBuf<u8>, String> {
            DeviceBuf::<u8>::zeros(device, cnt.max(1))
                .map_err(|e| format!("mtp runner: alloc u8[{cnt}]: {e}"))
        };
        let a_i32 = |cnt: usize| -> Result<DeviceBuf<i32>, String> {
            DeviceBuf::<i32>::zeros(device, cnt.max(1))
                .map_err(|e| format!("mtp runner: alloc i32[{cnt}]: {e}"))
        };

        Ok(Self {
            fns,
            max_batch: mb,
            win_len: wl,
            n_embd,
            hc,
            hc_lr,
            n_head,
            n_kv,
            head_dim,
            n_rot,
            n_ff,
            n_expert,
            k_used,
            n_vocab,
            gu_type: meta.gu_type,
            d_type: meta.d_type,
            blob_bytes: meta.blob_bytes as i64,
            k_rings,
            v_rings,
            qsa_sel_dev,
            page_table_dev,
            step_dev,
            qsa_scratch,
            slot_kv_len,
            res_dev,
            slot_off_dev,
            tok_dev: a_i32(mb)?,
            pos_dev: a_i32(mb)?,
            pos_head_dev: a_i32(mb * n_head as usize)?,
            pos_kv_dev: a_i32(mb * n_kv as usize)?,
            out_tok_dev: a_i32(mb)?,
            emb: a_f32(mb * n)?,
            en: a_f32(mb * n)?,
            e2: a_f32(mb * n)?,
            hn: a_f32(mb * hcn)?,
            h2: a_f32(mb * hcn)?,
            r: a_f32(mb * hcn)?,
            r_out: a_f32(mb * hcn)?,
            mixed: a_f32(mb * n)?,
            bo: a_f32(mb * n)?,
            inj: a_f32(mb * hc as usize)?,
            inj2: a_f32(mb * hc as usize)?,
            gr_lo: a_f32(mb * hclr)?,
            gr_rs: a_f32(mb * hc as usize)?,
            gr_xn: a_f32(mb * hcn)?,
            qfull: a_f32(mb * (n_head * 2 * head_dim) as usize)?,
            qcur: a_f32(mb * (n_head * head_dim) as usize)?,
            kcur: a_f32(mb * kv_width)?,
            vcur: a_f32(mb * kv_width)?,
            attn: a_f32(mb * (n_head * head_dim) as usize)?,
            attn_part: a_f32(mb * attn_part_f)?,
            attn32: a_f32(mb * (n_head * head_dim) as usize)?,
            xq: a_u8(mb * (n_head * head_dim) as usize * 36 / 32 + 1024)?,
            logits_exp: a_f32(mb * n_expert as usize)?,
            ids: a_i32(capx)?,
            w: a_f32(capx)?,
            plan: a_i32(plan_i32)?,
            plan_err: DeviceBuf::<u32>::zeros(device, 4)
                .map_err(|e| format!("mtp runner: alloc plan_err: {e}"))?,
            parts: a_f32(capx * n)?,
            hit_scratch: a_u8(16 << 20)?,
            sh_bf16: DeviceBuf::<u16>::zeros(device, mb * n)
                .map_err(|e| format!("mtp runner: alloc sh_bf16: {e}"))?,
            sh_gate: a_f32(mb * n_ff as usize)?,
            sh_up: a_f32(mb * n_ff as usize)?,
            sh_g: a_f32(mb)?,
            shared: a_f32(mb * n)?,
            vocab_logits: a_f32(mb * n_vocab as usize)?,
            sub_output_dev: {
                let full_head = std::env::var("STRATA_MTP_FULL_HEAD")
                    .map(|v| v.starts_with('1'))
                    .unwrap_or(false);
                if !full_head && !draft_vocab_path.trim().is_empty() {
                    if let Ok(raw) = fs::read(draft_vocab_path.trim()) {
                        if raw.len() >= 4 && raw.len() % 4 == 0 {
                            let n_sub = raw.len() / 4;
                            let row_bytes = (n / 32) * 34;
                            let ids: Vec<i32> = raw
                                .chunks_exact(4)
                                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect();
                            if ids.iter().all(|&id| id >= 0 && (id as i64) < n_vocab) {
                                extern "C" {
                                    fn dlsym(
                                        handle: *mut std::ffi::c_void,
                                        symbol: *const std::ffi::c_char,
                                    ) -> *mut std::ffi::c_void;
                                }
                                let sym = unsafe {
                                    dlsym(
                                        std::ptr::null_mut(),
                                        c"_ZN6strata7kernels11gather_rowsEPKhlPKilPhPv".as_ptr(),
                                    )
                                };
                                if !sym.is_null() {
                                    type FnGatherRows = unsafe extern "C" fn(
                                        *const u8,
                                        i64,
                                        *const i32,
                                        i64,
                                        *mut u8,
                                        *mut std::ffi::c_void,
                                    );
                                    let gather: FnGatherRows =
                                        unsafe { std::mem::transmute_copy(&sym) };
                                    let dvocab = DeviceBuf::<i32>::from_slice(device, &ids).ok();
                                    let dhead =
                                        DeviceBuf::<u8>::alloc(device, n_sub * row_bytes).ok();
                                    if let (Some(dv), Some(dh)) = (dvocab, dhead) {
                                        unsafe {
                                            gather(
                                                weights.refs.output,
                                                row_bytes as i64,
                                                dv.as_ptr(),
                                                n_sub as i64,
                                                dh.as_mut_ptr(),
                                                stream_raw,
                                            );
                                            let _ =
                                                hip_sys::hipStreamSynchronize(stream_raw.cast());
                                        }
                                        eprintln!(
                                            "talus-qwen4exp: MTP draft vocab loaded ({n_sub}/{n_vocab} tokens, {:.1} MiB vs {:.1} MiB)",
                                            (n_sub * row_bytes) as f64 / (1024.0 * 1024.0),
                                            (n_vocab as usize * row_bytes) as f64
                                                / (1024.0 * 1024.0)
                                        );
                                        let mut q4_res: Option<DeviceBuf<u8>> = None;
                                        let use_q4_head =
                                            std::env::var("TALUS_MTP_NO_Q4_HEAD").ok().as_deref()
                                                != Some("1");
                                        if use_q4_head {
                                            let q4_row_bytes = (n / 32) * 18;
                                            let mut q8_host = vec![0u8; n_sub * row_bytes];
                                            let rc_d = unsafe {
                                                hip_sys::hipMemcpy(
                                                    q8_host.as_mut_ptr().cast(),
                                                    dh.as_ptr().cast(),
                                                    q8_host.len(),
                                                    hip_sys::hipMemcpyDeviceToHost,
                                                )
                                            };
                                            if rc_d == hip_sys::hipSuccess {
                                                let n_blk = n_sub * (n / 32);
                                                let mut q4_host = vec![0u8; n_sub * q4_row_bytes];
                                                q8_0_to_q4_0_blocks(&q8_host, &mut q4_host, n_blk);
                                                if let Ok(q4_dev) =
                                                    DeviceBuf::<u8>::from_slice(device, &q4_host)
                                                {
                                                    eprintln!(
                                                        "talus-qwen4exp: MTP Q4_0 draft vocab head ({n_sub}x{n}, {:.1} MiB vs {:.1} MiB Q8_0)",
                                                        q4_host.len() as f64 / (1024.0 * 1024.0),
                                                        q8_host.len() as f64 / (1024.0 * 1024.0)
                                                    );
                                                    q4_res = Some(q4_dev);
                                                }
                                            }
                                        }
                                        if let Some(q4_dev) = q4_res {
                                            Some(q4_dev)
                                        } else {
                                            let pack_sym = unsafe {
                                                dlsym(
                                                    std::ptr::null_mut(),
                                                    c"_ZN6strata7kernels16native_q8_0_packEPKviiPKc"
                                                        .as_ptr(),
                                                )
                                            };
                                            if !pack_sym.is_null() {
                                                type FnPackQ8 = unsafe extern "C" fn(
                                                    *const std::ffi::c_void,
                                                    i32,
                                                    i32,
                                                    *const i8,
                                                )
                                                    -> bool;
                                                let pack: FnPackQ8 =
                                                    unsafe { std::mem::transmute_copy(&pack_sym) };
                                                if unsafe {
                                                    pack(
                                                        dh.as_ptr().cast(),
                                                        n as i32,
                                                        n_sub as i32,
                                                        c"mtp.dhead".as_ptr(),
                                                    )
                                                } {
                                                    eprintln!(
                                                        "talus-qwen4exp: MTP packed draft vocab head ({n_sub}x{n})"
                                                    );
                                                }
                                            }
                                            Some(dh)
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            },
            sub_head_type: if std::env::var("TALUS_MTP_NO_Q4_HEAD").ok().as_deref() == Some("1") {
                8
            } else {
                2
            },
            sub_ids_dev: {
                let full_head = std::env::var("STRATA_MTP_FULL_HEAD")
                    .map(|v| v.starts_with('1'))
                    .unwrap_or(false);
                if !full_head && !draft_vocab_path.trim().is_empty() {
                    fs::read(draft_vocab_path.trim())
                        .ok()
                        .filter(|raw| raw.len() >= 4 && raw.len() % 4 == 0)
                        .map(|raw| {
                            raw.chunks_exact(4)
                                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect::<Vec<i32>>()
                        })
                        .filter(|ids| ids.iter().all(|&id| id >= 0 && (id as i64) < n_vocab))
                        .and_then(|ids| DeviceBuf::<i32>::from_slice(device, &ids).ok())
                } else {
                    None
                }
            },
            sub_ids_host: {
                let full_head = std::env::var("STRATA_MTP_FULL_HEAD")
                    .map(|v| v.starts_with('1'))
                    .unwrap_or(false);
                if !full_head && !draft_vocab_path.trim().is_empty() {
                    fs::read(draft_vocab_path.trim())
                        .ok()
                        .filter(|raw| raw.len() >= 4 && raw.len() % 4 == 0)
                        .map(|raw| {
                            raw.chunks_exact(4)
                                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect::<Vec<i32>>()
                        })
                        .filter(|ids| ids.iter().all(|&id| id >= 0 && (id as i64) < n_vocab))
                        .unwrap_or_default()
                } else {
                    Vec::new()
                }
            },
            sub_n: 0,
            argmax_scratch: a_u8(256 << 10)?,
            r_in_buf: a_f32(mb * hcn)?,
            rin_ptrs: vec![0; mb],
            step_graphs: std::collections::BTreeMap::new(),
            stream_raw,
        })
    }

    pub fn reset_slot(&mut self, slot_idx: usize) {
        if let Some(len) = self.slot_kv_len.get_mut(slot_idx) {
            *len = 0;
        }
    }

    /// Run `n_steps` autoregressive batched MTP draft steps for `slots.len()` concurrent slots.
    /// Each entry in `slots` is `(slot_idx, anchor_tok, r_row_ptr, pos_of_anchor)`.
    /// Populates `out_drafts[i][0..n_steps]` for each slot `i`.
    ///
    /// # Safety
    /// Caller must ensure `r_row_ptr` points to a valid device buffer of `hc * n_embd` f32s
    /// for the duration of the call, and `weights` remains alive.
    #[allow(clippy::needless_range_loop)]
    pub unsafe fn draft_slots_batch(
        &mut self,
        weights: &StandaloneMtpWeights,
        slots: &[(usize, i32, *const f32, i32)],
        n_steps: usize,
        out_drafts: &mut [[i32; 16]],
    ) -> Result<usize, String> {
        let c = slots.len();
        if c == 0 || c > self.max_batch || n_steps == 0 {
            return Ok(0);
        }
        let steps = n_steps.min(15);
        let cs = self.stream_raw;
        let f = &self.fns;
        let refs = &weights.refs;
        let nn = self.n_embd;
        let n = nn as i32;
        let hc = self.hc as i32;
        let hcn = (self.hc * nn) as usize;
        let nh = self.n_head as i32;
        let nkv = self.n_kv as i32;
        let hd = self.head_dim as i32;
        let n_rot = self.n_rot as i32;
        let kv_w = (nkv * hd) as usize;
        let eps = 1e-6f32;
        let q8_0_type = 8i32;
        let q8_0_row_bytes = (n as usize / 32) * 34;
        let _ = hd;
        let cap = (c as i64) * self.k_used;
        let capx = cap;
        let mut cur_toks = [0i32; Self::MAX_BATCH];
        let mut cur_pos = [0i32; Self::MAX_BATCH];
        let mut pos_all = vec![0i32; steps * c];
        let mut pos_head_all = vec![0i32; steps * c * nh as usize];
        let mut pos_kv_all = vec![0i32; steps * c * nkv as usize];
        let mut drafts_host = vec![0i32; steps * c];

        // Stage initial hidden rows from target verifier into contiguous `r_in_buf`.
        for i in 0..c {
            let (_, tok, r_ptr, pos) = slots[i];
            cur_toks[i] = tok;
            cur_pos[i] = pos;
            let rc = hip_sys::hipMemcpyAsync(
                self.r_in_buf.as_mut_ptr().add(i * hcn).cast(),
                r_ptr.cast(),
                hcn * 4,
                hip_sys::hipMemcpyDeviceToDevice,
                cs.cast(),
            );
            if rc != hip_sys::hipSuccess {
                return Err(format!("mtp draft: r_in copy failed ({rc:?})"));
            }
            for step in 0..steps {
                let p = pos + step as i32;
                pos_all[step * c + i] = step as i32;
                for h in 0..nh as usize {
                    pos_head_all[(step * c + i) * nh as usize + h] = p;
                }
                for h in 0..nkv as usize {
                    pos_kv_all[(step * c + i) * nkv as usize + h] = p;
                }
            }
        }
        // Upload step-0 tokens ONCE before the loop (subsequent steps feed `out_tok_dev -> tok_dev` on GPU).
        let _ = hip_sys::hipMemcpyAsync(
            self.tok_dev.as_mut_ptr().cast(),
            cur_toks.as_ptr().cast(),
            c * 4,
            hip_sys::hipMemcpyHostToDevice,
            cs.cast(),
        );

        let ck = |rc: i32, name: &str| -> Result<(), String> {
            if rc != 0 {
                Err(format!("mtp draft: {name} failed (rc={rc})"))
            } else {
                Ok(())
            }
        };

        for step in 0..steps {
            // Async upload only this step's positions (no sync in loop).
            let _ = hip_sys::hipMemcpyAsync(
                self.pos_dev.as_mut_ptr().cast(),
                pos_all.as_ptr().add(step * c).cast(),
                c * 4,
                hip_sys::hipMemcpyHostToDevice,
                cs.cast(),
            );
            let _ = hip_sys::hipMemcpyAsync(
                self.pos_head_dev.as_mut_ptr().cast(),
                pos_head_all.as_ptr().add(step * c * nh as usize).cast(),
                c * nh as usize * 4,
                hip_sys::hipMemcpyHostToDevice,
                cs.cast(),
            );
            let _ = hip_sys::hipMemcpyAsync(
                self.pos_kv_dev.as_mut_ptr().cast(),
                pos_kv_all.as_ptr().add(step * c * nkv as usize).cast(),
                c * nkv as usize * 4,
                hip_sys::hipMemcpyHostToDevice,
                cs.cast(),
            );
            let mut steps_host = [0i32; Self::MAX_BATCH * 4];
            for i in 0..c {
                let slot_idx = slots[i].0 % self.max_batch;
                let cell = (self.slot_kv_len[slot_idx].max(0) as usize) % self.win_len;
                let n_kv_valid = (self.slot_kv_len[slot_idx] + 1).clamp(1, self.win_len as i32);
                let n_bid = (n_kv_valid + 3) / 4;
                steps_host[i * 4] = cell as i32;
                steps_host[i * 4 + 1] = n_kv_valid;
                steps_host[i * 4 + 2] = n_bid;
                steps_host[i * 4 + 3] = n_kv_valid;
            }
            let _ = hip_sys::hipMemcpyAsync(
                self.step_dev.as_mut_ptr().cast(),
                steps_host.as_ptr().cast(),
                c * 4 * 4,
                hip_sys::hipMemcpyHostToDevice,
                cs.cast(),
            );

            let use_graph = std::env::var("TALUS_FN_NO_GRAPH").ok().as_deref() != Some("1")
                && std::env::var("TALUS_MTP_NO_GRAPH").ok().as_deref() != Some("1");
            let slot_key: Vec<usize> = slots.iter().map(|s| s.0 % self.max_batch).collect();
            let graph_key = (slot_key, step == 0);
            let raw_stream: hip_sys::hipStream_t = cs.cast();
            let mut launched_graph = false;
            if use_graph {
                if let Some(g) = self.step_graphs.get(&graph_key) {
                    g.launch(raw_stream)?;
                    launched_graph = true;
                }
            }
            let mut g_cap = if use_graph && !launched_graph {
                let mut g = talus_hip::graph::CapturedGraph::new();
                let _ = hip_sys::hipGetLastError();
                if g.begin(raw_stream).is_ok() {
                    Some(g)
                } else {
                    None
                }
            } else {
                None
            };
            let run_res: Result<(), String> = if launched_graph {
                Ok(())
            } else {
                (|| -> Result<(), String> {
                    // 1. Token embedding + norm + fc_embedding.
                    ck(
                        (f.embed_rows)(
                            std::ptr::null_mut(),
                            q8_0_type,
                            refs.token_embd.cast(),
                            q8_0_row_bytes,
                            self.tok_dev.as_ptr(),
                            c as i64,
                            nn,
                            self.emb.as_mut_ptr(),
                            cs,
                        ),
                        "embed_rows",
                    )?;
                    let _ = hip_sys::hipMemcpyAsync(
                        self.en.as_mut_ptr().cast(),
                        self.emb.as_ptr().cast(),
                        c * n as usize * 4,
                        hip_sys::hipMemcpyDeviceToDevice,
                        cs.cast(),
                    );
                    ck(
                        (f.rms_norm)(
                            self.en.as_mut_ptr(),
                            refs.pre_fc_norm_embedding,
                            c as i32,
                            n,
                            eps,
                            1,
                            cs,
                        ),
                        "rms_norm_emb",
                    )?;
                    ck(
                        (f.quantize_q8_1)(
                            self.en.as_ptr(),
                            self.xq.as_mut_ptr().cast(),
                            n,
                            c as i32,
                            cs,
                        ),
                        "quant_en",
                    )?;
                    ck(
                        (f.mmvq)(
                            q8_0_type,
                            refs.fc_embedding.cast(),
                            self.xq.as_ptr().cast(),
                            self.e2.as_mut_ptr(),
                            n,
                            n,
                            c as i32,
                            cs,
                        ),
                        "fc_embedding",
                    )?;

                    // 2. Hidden state norm + fc_hidden (chunked by 8 rows).
                    // Default `qwen4` uses full-width RMSNorm across all `hc * n = 8192` elements per token.
                    let src_r = if step == 0 {
                        self.r_in_buf.as_ptr()
                    } else {
                        self.r_out.as_ptr()
                    };
                    let _ = hip_sys::hipMemcpyAsync(
                        self.hn.as_mut_ptr().cast(),
                        src_r.cast(),
                        c * hcn * 4,
                        hip_sys::hipMemcpyDeviceToDevice,
                        cs.cast(),
                    );
                    ck(
                        (f.rms_norm)(
                            self.hn.as_mut_ptr(),
                            refs.pre_fc_norm_hidden,
                            c as i32,
                            hc * n,
                            eps,
                            1,
                            cs,
                        ),
                        "rms_norm_hidden",
                    )?;
                    let mut c0 = 0i32;
                    let total_hc = (c as i32) * hc;
                    while c0 < total_hc {
                        let nc = 8.min(total_hc - c0);
                        ck(
                            (f.quantize_q8_1)(
                                self.hn.as_ptr().add((c0 * n) as usize),
                                self.xq.as_mut_ptr().cast(),
                                n,
                                nc,
                                cs,
                            ),
                            "quant_hn",
                        )?;
                        ck(
                            (f.mmvq)(
                                q8_0_type,
                                refs.fc_hidden.cast(),
                                self.xq.as_ptr().cast(),
                                self.h2.as_mut_ptr().add((c0 * n) as usize),
                                n,
                                n,
                                nc,
                                cs,
                            ),
                            "fc_hidden",
                        )?;
                        c0 += 8;
                    }
                    (f.add_streams_broadcast)(
                        self.h2.as_ptr(),
                        self.e2.as_ptr(),
                        self.r.as_mut_ptr(),
                        nn,
                        hc,
                        c as i32,
                        cs,
                    );

                    // 3. Attention hyper-connection read.
                    let mut gr_args = [super::ffi::TkP3GrArgs::default(); Self::MAX_BATCH];
                    for i in 0..c {
                        gr_args[i] = super::ffi::TkP3GrArgs {
                            r: self.r.as_ptr().add(i * hcn),
                            r_out: self.r_out.as_mut_ptr().add(i * hcn),
                            apply: 0,
                            bo_prev: std::ptr::null(),
                            inj_prev: std::ptr::null(),
                            w_norm: refs.hc_attn_norm,
                            w_down: refs.hc_attn_down,
                            w_up: refs.hc_attn_up,
                            w_inject: refs.hc_attn_inject,
                            eps,
                            lo: self.gr_lo.as_mut_ptr().add(i * self.hc_lr as usize),
                            rs: self.gr_rs.as_mut_ptr().add(i * hc as usize),
                            inject_out: self.inj.as_mut_ptr().add(i * hc as usize),
                            mixed: self.mixed.as_mut_ptr().add(i * n as usize),
                            ..Default::default()
                        };
                    }
                    let _ = (f.fused_gr_read_multi)(
                        gr_args.as_ptr(),
                        c as i32,
                        self.gr_xn.as_mut_ptr(),
                        cs,
                    );

                    // 4. Q/K/V projections + RMSNorm + RoPE.
                    ck(
                        (f.quantize_q8_1)(
                            self.mixed.as_ptr(),
                            self.xq.as_mut_ptr().cast(),
                            n,
                            c as i32,
                            cs,
                        ),
                        "quant_mixed_attn",
                    )?;
                    ck(
                        (f.mmvq)(
                            q8_0_type,
                            refs.k_proj.cast(),
                            self.xq.as_ptr().cast(),
                            self.kcur.as_mut_ptr(),
                            n,
                            nkv * hd,
                            c as i32,
                            cs,
                        ),
                        "k_proj",
                    )?;
                    ck(
                        (f.mmvq)(
                            q8_0_type,
                            refs.v_proj.cast(),
                            self.xq.as_ptr().cast(),
                            self.vcur.as_mut_ptr(),
                            n,
                            nkv * hd,
                            c as i32,
                            cs,
                        ),
                        "v_proj",
                    )?;
                    ck(
                        (f.mmvq)(
                            q8_0_type,
                            refs.q_proj.cast(),
                            self.xq.as_ptr().cast(),
                            self.qfull.as_mut_ptr(),
                            n,
                            nh * 2 * hd,
                            c as i32,
                            cs,
                        ),
                        "q_proj",
                    )?;
                    ck(
                        (f.rms_norm_rope)(
                            self.kcur.as_ptr(),
                            hd,
                            refs.k_norm,
                            self.kcur.as_mut_ptr(),
                            (c as i32) * nkv,
                            hd,
                            n_rot,
                            eps,
                            self.pos_kv_dev.as_ptr(),
                            cs,
                        ),
                        "k_norm_rope",
                    )?;
                    ck(
                        (f.rms_norm_rope)(
                            self.qfull.as_ptr(),
                            2 * hd,
                            refs.q_norm,
                            self.qcur.as_mut_ptr(),
                            (c as i32) * nh,
                            hd,
                            n_rot,
                            eps,
                            self.pos_head_dev.as_ptr(),
                            cs,
                        ),
                        "q_norm_rope",
                    )?;

                    // 5. Append K/V into each slot's F16 ring and run exact hd=256 GQA 16:2 attention.
                    for i in 0..c {
                        let slot_idx = slots[i].0 % self.max_batch;
                        let q_raw = super::decode::TkP3QsaRaw {
                            n_head: self.n_head,
                            n_head_kv: self.n_kv,
                            head_dim: self.head_dim,
                            n_rot: self.n_rot,
                            idx_q_heads: 4,
                            idx_key_dim: 128,
                            idx_block: 4,
                            idx_top_k: self.win_len as i64,
                            max_cells: self.win_len as i64,
                            n_pages: self.win_len as i64,
                            page_size: 1,
                            kv_int8: 0,
                            kv_q4: 0,
                            kv_hybrid: 0,
                            kv_rot: 0,
                            pad0: 0,
                            k_pool: self.k_rings[slot_idx].as_mut_ptr(),
                            v_pool: self.v_rings[slot_idx].as_mut_ptr(),
                            k_q: std::ptr::null_mut(),
                            v_q: std::ptr::null_mut(),
                            k_scale: std::ptr::null_mut(),
                            v_scale: std::ptr::null_mut(),
                            k_q4: std::ptr::null_mut(),
                            v_q4: std::ptr::null_mut(),
                            page_table: self.page_table_dev.as_mut_ptr(),
                            idx_tail: std::ptr::null_mut(),
                            idx_dead: std::ptr::null_mut(),
                            idx_pooled: std::ptr::null_mut(),
                            idx_block_pos: std::ptr::null_mut(),
                        };
                        let step_ptr = self.step_dev.as_ptr().add(i * 4);
                        ck(
                            (f.kv_append_raw)(
                                &q_raw,
                                step_ptr,
                                4,
                                self.kcur.as_ptr().add(i * kv_w),
                                self.vcur.as_ptr().add(i * kv_w),
                                kv_w as i32,
                                1,
                                cs,
                            ),
                            "mtp_kv_append",
                        )?;
                        ck(
                            (f.qsa_attn_raw)(
                                &q_raw,
                                self.qcur.as_ptr().add(i * (nh * hd) as usize),
                                self.qsa_sel_dev.as_ptr(),
                                step_ptr,
                                self.win_len as i64,
                                self.qsa_scratch.as_mut_ptr(),
                                self.attn.as_mut_ptr().add(i * (nh * hd) as usize),
                                1,
                                cs,
                            ),
                            "mtp_qsa_attn",
                        )?;
                    }

                    // 6. Attention gate + o_proj.
                    ck(
                        (f.qsa_gate)(
                            self.attn.as_ptr(),
                            self.qfull.as_ptr(),
                            self.attn32.as_mut_ptr(),
                            (c as i32) * nh,
                            hd,
                            1,
                            std::ptr::null(),
                            cs,
                        ),
                        "qsa_gate",
                    )?;
                    ck(
                        (f.quantize_q8_1)(
                            self.attn32.as_ptr(),
                            self.xq.as_mut_ptr().cast(),
                            nh * hd,
                            c as i32,
                            cs,
                        ),
                        "quant_attn32",
                    )?;
                    ck(
                        (f.mmvq)(
                            q8_0_type,
                            refs.o_proj.cast(),
                            self.xq.as_ptr().cast(),
                            self.bo.as_mut_ptr(),
                            nh * hd,
                            n,
                            c as i32,
                            cs,
                        ),
                        "o_proj",
                    )?;

                    // 7. MLP hyper-connection read (applies attention `bo` into `r_out`).
                    for i in 0..c {
                        gr_args[i] = super::ffi::TkP3GrArgs {
                            r: self.r.as_ptr().add(i * hcn),
                            r_out: self.r_out.as_mut_ptr().add(i * hcn),
                            apply: 1,
                            bo_prev: self.bo.as_ptr().add(i * n as usize),
                            inj_prev: self.inj.as_ptr().add(i * hc as usize),
                            w_norm: refs.hc_mlp_norm,
                            w_down: refs.hc_mlp_down,
                            w_up: refs.hc_mlp_up,
                            w_inject: refs.hc_mlp_inject,
                            eps,
                            lo: self.gr_lo.as_mut_ptr().add(i * self.hc_lr as usize),
                            rs: self.gr_rs.as_mut_ptr().add(i * hc as usize),
                            inject_out: self.inj2.as_mut_ptr().add(i * hc as usize),
                            mixed: self.mixed.as_mut_ptr().add(i * n as usize),
                            ..Default::default()
                        };
                    }
                    let _ = (f.fused_gr_read_multi)(
                        gr_args.as_ptr(),
                        c as i32,
                        self.gr_xn.as_mut_ptr(),
                        cs,
                    );

                    // 8. Router + all-resident 256-expert MoE + shared expert + combine.
                    ck(
                        (f.bf16_gemv_multi)(
                            self.mixed.as_ptr(),
                            nn,
                            refs.gate,
                            self.logits_exp.as_mut_ptr(),
                            self.n_expert,
                            nn,
                            self.n_expert,
                            c as i32,
                            cs,
                        ),
                        "mtp_router",
                    )?;
                    ck(
                        (f.router_topk_plan_256k8)(
                            self.logits_exp.as_ptr(),
                            self.ids.as_mut_ptr(),
                            self.w.as_mut_ptr(),
                            c as i32,
                            self.res_dev.as_ptr(),
                            weights.experts_dev.as_ptr(),
                            self.slot_off_dev.as_ptr(),
                            self.blob_bytes,
                            self.plan.as_mut_ptr(),
                            capx,
                            std::ptr::null_mut(),
                            0,
                            self.plan_err.as_mut_ptr(),
                            cs,
                        ),
                        "router_topk_plan",
                    )?;
                    let pl = self.plan.as_ptr();
                    let p_counts = pl;
                    let p_start = p_counts.add(4);
                    let p_dst = p_start.add(capx as usize + 1);
                    let p_tok = p_dst.add(capx as usize);
                    let ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & !1i64;
                    let p_ptr = pl.add(ptr_off as usize) as *const u64;

                    ck(
                        (f.quantize_q8_1)(
                            self.mixed.as_ptr(),
                            self.xq.as_mut_ptr().cast(),
                            n,
                            c as i32,
                            cs,
                        ),
                        "quant_moe_x",
                    )?;
                    ck(
                        (f.expert_grouped_raw)(
                            self.gu_type,
                            self.d_type,
                            nn,
                            self.n_ff,
                            p_ptr,
                            p_start,
                            p_counts,
                            p_dst,
                            p_tok,
                            cap,
                            self.xq.as_ptr().cast(),
                            self.hit_scratch.as_mut_ptr().cast(),
                            self.parts.as_mut_ptr(),
                            0,
                            cs,
                        ),
                        "mtp_experts",
                    )?;
                    ck(
                        (f.f32_to_bf16)(
                            self.mixed.as_ptr(),
                            self.sh_bf16.as_mut_ptr(),
                            (c as i64) * nn,
                            cs,
                        ),
                        "sh_bf16",
                    )?;
                    ck(
                        (f.shared_expert_multi)(
                            c as i32,
                            self.mixed.as_ptr(),
                            self.sh_bf16.as_ptr(),
                            q8_0_type,
                            refs.sh_gate.cast(),
                            q8_0_type,
                            refs.sh_up.cast(),
                            q8_0_type,
                            refs.sh_down.cast(),
                            self.xq.as_mut_ptr().cast(),
                            refs.sh_gate_inp,
                            self.sh_gate.as_mut_ptr(),
                            self.sh_up.as_mut_ptr(),
                            self.sh_g.as_mut_ptr(),
                            self.shared.as_mut_ptr(),
                            nn,
                            self.n_ff,
                            std::ptr::null(),
                            0,
                            cs,
                        ),
                        "mtp_shared",
                    )?;
                    ck(
                        (f.moe_combine)(
                            0,
                            self.parts.as_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            self.w.as_ptr(),
                            self.shared.as_ptr(),
                            std::ptr::null(),
                            self.bo.as_mut_ptr(),
                            nn,
                            self.k_used,
                            c as i32,
                            cs,
                        ),
                        "mtp_combine",
                    )?;

                    // 9. Final residual write + input mixer read + output head + argmax.
                    ck(
                        (f.gr_write)(
                            self.r_out.as_ptr(),
                            self.bo.as_ptr(),
                            self.inj2.as_ptr(),
                            nn,
                            self.hc,
                            self.hc_lr,
                            self.r.as_mut_ptr(),
                            c as i32,
                            1,
                            cs,
                        ),
                        "mtp_gr_write",
                    )?;
                    for i in 0..c {
                        gr_args[i] = super::ffi::TkP3GrArgs {
                            r: self.r.as_ptr().add(i * hcn),
                            r_out: self.r_out.as_mut_ptr().add(i * hcn),
                            apply: 0,
                            bo_prev: std::ptr::null(),
                            inj_prev: std::ptr::null(),
                            w_norm: refs.hc_in_norm,
                            w_down: refs.hc_in_down,
                            w_up: refs.hc_in_up,
                            w_inject: std::ptr::null(),
                            eps,
                            lo: self.gr_lo.as_mut_ptr().add(i * self.hc_lr as usize),
                            rs: self.gr_rs.as_mut_ptr().add(i * hc as usize),
                            inject_out: std::ptr::null_mut(),
                            mixed: self.mixed.as_mut_ptr().add(i * n as usize),
                            ..Default::default()
                        };
                    }
                    let _ = (f.fused_gr_read_multi)(
                        gr_args.as_ptr(),
                        c as i32,
                        self.gr_xn.as_mut_ptr(),
                        cs,
                    );
                    ck(
                        (f.quantize_q8_1)(
                            self.mixed.as_ptr(),
                            self.xq.as_mut_ptr().cast(),
                            n,
                            c as i32,
                            cs,
                        ),
                        "quant_head",
                    )?;
                    let (head_ptr, head_type, head_n) = if let Some(ref sub) = self.sub_output_dev {
                        if !self.sub_ids_host.is_empty() {
                            (
                                sub.as_ptr().cast::<std::ffi::c_void>(),
                                self.sub_head_type,
                                self.sub_ids_host.len() as i32,
                            )
                        } else {
                            (
                                refs.output.cast::<std::ffi::c_void>(),
                                q8_0_type,
                                self.n_vocab as i32,
                            )
                        }
                    } else {
                        (
                            refs.output.cast::<std::ffi::c_void>(),
                            q8_0_type,
                            self.n_vocab as i32,
                        )
                    };
                    ck(
                        (f.mmvq)(
                            head_type,
                            head_ptr,
                            self.xq.as_ptr().cast(),
                            self.vocab_logits.as_mut_ptr(),
                            n,
                            head_n,
                            c as i32,
                            cs,
                        ),
                        "mtp_output",
                    )?;
                    ck(
                        (f.sample_greedy)(
                            self.vocab_logits.as_ptr(),
                            c as i32,
                            head_n,
                            self.out_tok_dev.as_mut_ptr(),
                            cs,
                        ),
                        "mtp_sample_greedy",
                    )?;
                    if let Some(ref dv) = self.sub_ids_dev {
                        if self.sub_output_dev.is_some() {
                            (f.map_ids)(self.out_tok_dev.as_mut_ptr(), dv.as_ptr(), c as i32, cs);
                        }
                    }
                    Ok(())
                })()
            };
            if let Some(mut g) = g_cap.take() {
                let end_res = g.end(raw_stream);
                run_res?;
                end_res?;
                g.launch(raw_stream)?;
                self.step_graphs.insert(graph_key, g);
            } else {
                run_res?;
            }
            for i in 0..c {
                let slot_idx = slots[i].0 % self.max_batch;
                self.slot_kv_len[slot_idx] += 1;
            }
            // Queue async D2H of this step's drafted tokens + feed mapped token IDs into next step.
            let rc = hip_sys::hipMemcpyAsync(
                drafts_host.as_mut_ptr().add(step * c).cast(),
                self.out_tok_dev.as_ptr().cast(),
                c * 4,
                hip_sys::hipMemcpyDeviceToHost,
                cs.cast(),
            );
            if rc != hip_sys::hipSuccess {
                return Err(format!("mtp draft: out_tok copy failed ({rc:?})"));
            }
            if step + 1 < steps {
                // `map_ids` already mapped subset indices to full vocab IDs inside the graph (ZERO sync between steps).
                let _ = hip_sys::hipMemcpyAsync(
                    self.tok_dev.as_mut_ptr().cast(),
                    self.out_tok_dev.as_ptr().cast(),
                    c * 4,
                    hip_sys::hipMemcpyDeviceToDevice,
                    cs.cast(),
                );
                let _ = hip_sys::hipMemcpyAsync(
                    self.r_out.as_mut_ptr().cast(),
                    self.r.as_ptr().cast(),
                    c * hcn * 4,
                    hip_sys::hipMemcpyDeviceToDevice,
                    cs.cast(),
                );
            }
            for i in 0..c {
                cur_pos[i] += 1;
            }
        }
        // Single stream sync after all `steps` have been queued.
        let rc = hip_sys::hipStreamSynchronize(cs.cast());
        if rc != hip_sys::hipSuccess {
            return Err(format!("mtp draft: sync failed ({rc:?})"));
        }
        // `map_ids` already ran on GPU inside the captured graph, so `drafts_host` holds full vocab IDs.
        for step in 0..steps {
            for i in 0..c {
                out_drafts[i][step] = drafts_host[step * c + i];
            }
        }
        Ok(steps)
    }
}

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(s);
        }
        let mut mm = m;
        let mut ee = -14i32;
        while (mm & 0x400) == 0 {
            mm <<= 1;
            ee -= 1;
        }
        mm &= 0x3ff;
        f32::from_bits(s | (((ee + 127) as u32) << 23) | (mm << 13))
    } else if e == 31 {
        f32::from_bits(s | 0x7f80_0000 | (m << 13))
    } else {
        f32::from_bits(s | ((e + 112) << 23) | (m << 13))
    }
}

#[inline]
fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x007f_ffff;
    if e <= 0 {
        s
    } else if e >= 31 {
        s | 0x7c00
    } else {
        s | ((e as u16) << 10) | ((m >> 13) as u16)
    }
}

/// Convert `n_blocks` contiguous GGML `Q8_0` blocks (34 B each) to `Q4_0` blocks (18 B each).
pub fn q8_0_to_q4_0_blocks(src: &[u8], dst: &mut [u8], n_blocks: usize) {
    for b in 0..n_blocks {
        let s = &src[b * 34..(b + 1) * 34];
        let o = &mut dst[b * 18..(b + 1) * 18];
        let d_q8 = f16_bits_to_f32(u16::from_le_bytes([s[0], s[1]]));
        let mut amax = 0.0f32;
        let mut vmax = 0.0f32;
        for j in 0..32 {
            let v = d_q8 * ((s[2 + j] as i8) as f32);
            let av = v.abs();
            if av > amax {
                amax = av;
                vmax = v;
            }
        }
        let d_q4 = vmax / -8.0;
        let id = if d_q4 != 0.0 { 1.0 / d_q4 } else { 0.0 };
        let dh = f32_to_f16_bits(d_q4).to_le_bytes();
        o[0] = dh[0];
        o[1] = dh[1];
        for j in 0..16 {
            let v0 = d_q8 * ((s[2 + j] as i8) as f32);
            let v1 = d_q8 * ((s[2 + j + 16] as i8) as f32);
            let q0 = ((v0 * id + 8.5).trunc() as i32).clamp(0, 15) as u8;
            let q1 = ((v1 * id + 8.5).trunc() as i32).clamp(0, 15) as u8;
            o[2 + j] = q0 | (q1 << 4);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dense_and_experts_txt() {
        let dense = "fc_embedding.weight q8_0 2048 2048 0 4456448\noutput.weight q8_0 248320 2048 4456448 540344320\n";
        let list = parse_dense_txt(dense).unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].name, "fc_embedding.weight");
        assert_eq!(list[0].kind, "q8_0");
        assert_eq!(list[1].rows, 248320);

        let exps = "format native\ngu_type 2\nd_type 2\nn_expert 256\nn_embd 2048\nn_ff 512\nblob_bytes 1769472\n";
        let meta = parse_experts_txt(exps).unwrap();
        assert_eq!(meta.format, "native");
        assert_eq!(meta.gu_type, 2);
        assert_eq!(meta.n_expert, 256);
        assert_eq!(meta.blob_bytes, 1_769_472);
    }
}
