//! Fermion Research Neutrino-2 (`FV51MAC1` / `fermion_v51_mac_v1`) native weight loader.
//!
//! Loads `neutrino-2-mac.weights` directly into GPU memory using a single contiguous `DevBuf`
//! slab for all packed FV51 tensors (~4.43 GiB, streamed in 64 MiB chunks with
//! `POSIX_FADV_DONTNEED` to avoid doubling host page-cache residency) and populates the exact
//! same `Inkling2Weights` / `Inkling2Layer` side tensors used by GGUF Inkling-2-Mini.
//!
//! Format layout adapted from incoai/splash (`runtime/model/Fv51File.mm`, Apache-2.0).

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde_json::Value;
use talus_core_api::{CoreError, Result};
use talus_hip::DevBuf;

use crate::inkling2::weights::{
    upload_bytes, Inkling2Layer, Inkling2LayerProj, Inkling2Meta, Inkling2VocabWeights,
    Inkling2Weights, LoopCtrlWeights,
};

pub const FV51_MAGIC: &[u8; 8] = b"FV51MAC1";
pub const FV51_FORMAT: &str = "fermion_v51_mac_v1";

fn invalid(reason: impl Into<String>) -> CoreError {
    CoreError::InvalidArgument {
        reason: reason.into(),
    }
}

fn io_err(e: std::io::Error, ctx: &str) -> CoreError {
    CoreError::IoError {
        message: format!("fv51 {ctx}: {e}"),
    }
}

/// Convert IEEE-754 binary16 bits to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal binary16: (-1)^s * 2^-14 * (mant / 2^10)
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xFF << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

/// Round-to-nearest-even `f32 -> bf16`.
#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    ((u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

#[derive(Debug, Clone)]
pub struct Fv51Entry {
    pub offset: u64,
    pub nbytes: u64,
    pub dtype: String,
    pub shape: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct Fv51Header {
    pub file_bytes: u64,
    pub format: String,
    pub config: Value,
    pub attn_bits: HashMap<String, u32>,
    pub head_n4: u32,
    pub head_n3: u32,
    pub head_nt: u32,
    pub head_n0: u32,
    pub embed_tail_r: u32,
    pub entries: HashMap<String, Fv51Entry>,
}

impl Fv51Header {
    pub fn require(&self, name: &str) -> Result<&Fv51Entry> {
        self.entries
            .get(name)
            .ok_or_else(|| invalid(format!("fv51 weights missing entry: {name}")))
    }

    pub fn get(&self, name: &str) -> Option<&Fv51Entry> {
        self.entries.get(name)
    }
}

/// Returns `true` if `path` is a `FV51MAC1` `.weights` file or a directory containing one.
pub fn is_fv51_weights(path: &Path) -> bool {
    resolve_fv51_file(path).is_ok()
}

/// Resolves a `.weights` file path (or a directory containing a single `FV51MAC1` `*.weights` file).
pub fn resolve_fv51_file(path: &Path) -> Result<PathBuf> {
    let check_magic = |p: &Path| -> bool {
        let Ok(mut f) = File::open(p) else {
            return false;
        };
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).is_ok() && &magic == FV51_MAGIC
    };

    if path.is_file() {
        return if check_magic(path) {
            Ok(path.to_path_buf())
        } else {
            Err(invalid(format!(
                "not an FV51MAC1 weights file: {}",
                path.display()
            )))
        };
    }
    if path.is_dir() {
        let mut matches = Vec::new();
        let rd = std::fs::read_dir(path).map_err(|e| io_err(e, "read_dir"))?;
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_file()
                && p.extension().and_then(|s| s.to_str()) == Some("weights")
                && check_magic(&p)
            {
                matches.push(p);
            }
        }
        matches.sort();
        if matches.len() == 1 {
            return Ok(matches.remove(0));
        }
        if matches.len() > 1 {
            // Prefer neutrino-2-mac.weights if multiple exist
            if let Some(p) = matches.iter().find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains("mac"))
            }) {
                return Ok(p.clone());
            }
            return Ok(matches.remove(0));
        }
    }
    Err(invalid(format!(
        "no FV51MAC1 .weights file found at {}",
        path.display()
    )))
}

/// Parse the JSON header of a `FV51MAC1` weights file (no GPU required).
pub fn parse_fv51_header(path: &Path) -> Result<Fv51Header> {
    let resolved = resolve_fv51_file(path)?;
    let mut f = File::open(&resolved).map_err(|e| io_err(e, "open"))?;
    let file_bytes = f.metadata().map_err(|e| io_err(e, "metadata"))?.len();
    if file_bytes < 16 {
        return Err(invalid("fv51 file too small (< 16 bytes)"));
    }
    let mut prefix = [0u8; 16];
    f.read_exact(&mut prefix)
        .map_err(|e| io_err(e, "read prefix"))?;
    if &prefix[..8] != FV51_MAGIC {
        return Err(invalid("fv51 invalid magic (expected FV51MAC1)"));
    }
    let json_len = u64::from_le_bytes(prefix[8..16].try_into().unwrap());
    if json_len == 0 || json_len > file_bytes - 16 || json_len > 64 * 1024 * 1024 {
        return Err(invalid(format!(
            "fv51 JSON header length out of bounds: {json_len}"
        )));
    }
    let mut json_bytes = vec![0u8; json_len as usize];
    f.read_exact(&mut json_bytes)
        .map_err(|e| io_err(e, "read JSON header"))?;
    let root: Value = serde_json::from_slice(&json_bytes)
        .map_err(|e| invalid(format!("fv51 JSON header parse failed: {e}")))?;

    let format = root
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    if format != FV51_FORMAT {
        return Err(invalid(format!(
            "unsupported fv51 format {format:?} (expected {FV51_FORMAT:?})"
        )));
    }

    let mut attn_bits = HashMap::new();
    if let Some(ab) = root.get("attn_bits").and_then(Value::as_object) {
        for (k, v) in ab {
            if let Some(b) = v.as_u64() {
                attn_bits.insert(k.clone(), b as u32);
            }
        }
    }

    let hm = root.get("head_meta").and_then(Value::as_object);
    let head_n4 = hm
        .and_then(|m| m.get("n4"))
        .and_then(Value::as_u64)
        .unwrap_or(32768) as u32;
    let head_n3 = hm
        .and_then(|m| m.get("n3"))
        .and_then(Value::as_u64)
        .unwrap_or(65536) as u32;
    let head_nt = hm
        .and_then(|m| m.get("nt"))
        .and_then(Value::as_u64)
        .unwrap_or(101696) as u32;
    let head_n0 = hm
        .and_then(|m| m.get("n0"))
        .and_then(Value::as_u64)
        .unwrap_or(58) as u32;

    let embed_tail_r = root
        .get("embed_meta")
        .and_then(|m| m.get("tail_r"))
        .and_then(Value::as_u64)
        .unwrap_or(7) as u32;

    let entries_arr = root
        .get("entries")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("fv51 header missing entries array"))?;
    let mut entries = HashMap::with_capacity(entries_arr.len());
    for item in entries_arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let (Some(name), Some(off), Some(nb), Some(dt)) = (
            obj.get("name").and_then(Value::as_str),
            obj.get("offset").and_then(Value::as_u64),
            obj.get("nbytes").and_then(Value::as_u64),
            obj.get("dtype").and_then(Value::as_str),
        ) else {
            continue;
        };
        if off > file_bytes || nb > file_bytes - off {
            return Err(invalid(format!("fv51 entry out of bounds: {name}")));
        }
        let shape = obj
            .get("shape")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default();
        entries.insert(
            name.to_string(),
            Fv51Entry {
                offset: off,
                nbytes: nb,
                dtype: dt.to_string(),
                shape,
            },
        );
    }

    Ok(Fv51Header {
        file_bytes,
        format,
        config: root.get("config").cloned().unwrap_or(Value::Null),
        attn_bits,
        head_n4,
        head_n3,
        head_nt,
        head_n0,
        embed_tail_r,
        entries,
    })
}

/// Build [`Inkling2Meta`] from a parsed [`Fv51Header`].
pub fn meta_from_fv51(hdr: &Fv51Header) -> Result<Inkling2Meta> {
    let tc = hdr.config.get("text_config").unwrap_or(&hdr.config);
    let get_f = |k: &str, def: f64| -> f64 {
        tc.get(k)
            .and_then(|v| v.as_f64().or_else(|| v.as_i64().map(|x| x as f64)))
            .unwrap_or(def)
    };
    let lc = tc.get("loop_config");
    let get_lf = |k: &str, def: f64| -> f64 {
        lc.and_then(|c| c.get(k))
            .and_then(|v| v.as_f64().or_else(|| v.as_i64().map(|x| x as f64)))
            .unwrap_or(def)
    };

    let n_phys = get_f("num_hidden_layers", 24.0) as usize;
    let hidden = get_f("hidden_size", 2304.0) as usize;
    let inter = get_f("intermediate_size", 1152.0) as usize;
    let n_head = get_f("num_attention_heads", 24.0) as usize;
    let n_kv = get_f("num_key_value_heads", 8.0) as usize;
    let head_dim = get_f("head_dim", 128.0) as usize;
    let d_rel = get_f("d_rel", 16.0) as usize;
    let rel_extent = get_f("rel_extent", 1024.0) as usize;
    let swa_win = get_f("sliding_window_size", 1024.0) as usize;
    let sconv_k = get_f("sconv_kernel_size", 4.0) as usize;
    let block_size = get_f("n_layers_per_attn_res_block", 6.0) as usize;
    let n_experts = get_f("n_routed_experts", 128.0) as usize;
    let top_k = get_f("num_experts_per_tok", 8.0) as usize;
    let route_scale = get_f("route_scale", 8.0) as f32;
    let situ_beta = get_f("mlp_gate_softcap", 4.0) as f32;
    let situ_lb = get_f("mlp_up_softcap", 25.0) as f32;
    let qk_l2_clip = get_f("qk_l2_clip_threshold", 22.627_416_997_969_522) as f32;
    let rel_l2_clip = get_f("rel_l2_clip_threshold", 8.0) as f32;
    let log_scale_floor = get_f("log_scaling_n_floor", 8192.0) as i32;
    let log_scale_alpha = get_f("log_scaling_alpha", 0.1) as f32;
    let logit_softcap = get_f("final_logit_softcapping", 30.0) as f32;
    let rms_eps = get_f("rms_norm_eps", 1e-6) as f32;
    let vocab_padded = get_f("vocab_size", 201_024.0) as usize;
    let vocab_unpadded = get_f("unpadded_vocab_size", 200_058.0) as usize;
    let n_ctx_train = get_f("model_max_length", 1_048_576.0) as usize;
    let eos_token_id = hdr
        .config
        .get("eos_token_id")
        .and_then(Value::as_i64)
        .unwrap_or(200_006) as i32;

    let num_passes = get_lf("num_passes", 3.0) as usize;
    let core_start = get_lf("core_start", 6.0) as usize;
    let core_end = get_lf("core_end", 18.0) as usize;
    let gate_rank = get_lf("gate_rank", 64.0) as usize;

    let mut is_swa = vec![false; n_phys];
    if let Some(local_ids) = tc.get("local_layer_ids").and_then(Value::as_array) {
        for v in local_ids {
            if let Some(idx) = v.as_u64() {
                if (idx as usize) < n_phys {
                    is_swa[idx as usize] = true;
                }
            }
        }
    } else {
        for l in 0..n_phys {
            is_swa[l] = (l % 6) != 5;
        }
    }

    let mut visit_phys = Vec::new();
    let mut visit_pass = Vec::new();
    let mut visit_kv_slot = Vec::new();
    let mut n_swa_visits = 0usize;
    let mut n_global_visits = 0usize;

    let mut push_visit = |pl: usize, pass: usize| {
        visit_phys.push(pl);
        visit_pass.push(pass);
        if is_swa[pl] {
            visit_kv_slot.push(n_swa_visits);
            n_swa_visits += 1;
        } else {
            visit_kv_slot.push(n_global_visits);
            n_global_visits += 1;
        }
    };
    for pl in 0..core_start.min(n_phys) {
        push_visit(pl, 0);
    }
    for p in 0..num_passes {
        for pl in core_start..core_end.min(n_phys) {
            push_visit(pl, p);
        }
    }
    for pl in core_end..n_phys {
        push_visit(pl, 0);
    }
    let n_visits = visit_phys.len();

    Ok(Inkling2Meta {
        arch: "neutrino2".to_string(),
        n_phys,
        n_visits,
        core_start,
        core_end,
        num_passes,
        gate_rank,
        hidden,
        inter,
        n_head,
        n_kv,
        head_dim,
        d_rel,
        rel_extent,
        swa_win,
        sconv_k,
        block_size,
        n_experts,
        top_k,
        route_scale,
        situ_beta,
        situ_lb,
        qk_l2_clip,
        rel_l2_clip,
        log_scale_floor,
        log_scale_alpha,
        logit_softcap,
        rms_eps,
        vocab_padded,
        vocab_unpadded,
        eos_token_id,
        n_ctx_train,
        is_swa,
        visit_phys,
        visit_pass,
        visit_kv_slot,
        n_swa_visits,
        n_global_visits,
    })
}

/// Global GPU buffers and offsets for FV51MAC1 embedding, LM head, codebooks, and packed weight slab.
pub struct Fv51GlobalWeights {
    pub slab: DevBuf,
    pub slab_base_off: u64,
    pub vocab_lut_i8: DevBuf,
    pub vocab_cb128k: DevBuf,
    pub exp_lut_i8: DevBuf,
    pub exp_cb128k: DevBuf,
    pub head_perm: DevBuf, // [vocab_unpadded] u32: sorted_row -> vocab_tok

    // Embed offsets into `slab`
    pub embed_tier_of_tok: usize,
    pub embed_row_of_tok: usize,
    pub embed_q4_q: usize,
    pub embed_q4_sc: usize,
    pub embed_q3_q: usize,
    pub embed_q3_sc: usize,
    pub embed_tail_p: usize,
    pub embed_tail_al: usize,
    pub embed_t0_w: usize,
    pub embed_sg: usize,
    pub embed_q9: usize,
    pub embed_tail_r: u32,

    // LM Head offsets into `slab`
    pub head_sg: usize,
    pub head_q9: usize,
    pub head_t0_w: usize,
    pub head_t1_pay: usize,
    pub head_t1_sc: usize,
    pub head_t2_pay: usize,
    pub head_t2_sc: usize,
    pub head_t3_pay: usize,
    pub head_t3_al: usize,
    pub head_n4: u32,
    pub head_n3: u32,
    pub head_nt: u32,
    pub head_n0: u32,
}

impl Fv51GlobalWeights {
    #[inline]
    pub fn ptr(&self, off: usize) -> *const c_void {
        unsafe { (self.slab.as_ptr() as *const u8).add(off) as *const c_void }
    }
}

/// Per-layer byte offsets into [`Fv51GlobalWeights::slab`].
pub struct Fv51LayerWeights {
    pub sg_attn_in: usize,
    pub q_attn_in: usize,
    pub sg_o_in: usize,
    pub q_o_in: usize,
    pub sg_gu: usize,
    pub q_gu: usize,
    pub sg_dn: usize,
    pub q_dn: usize,

    pub q_pay: usize,
    pub q_sc: usize,
    pub k_pay: usize,
    pub k_sc: usize,
    pub v_pay: usize,
    pub v_sc: usize,
    pub o_pay: usize,
    pub o_sc: usize,
    pub og_pay: usize,
    pub og_sc: usize,
    pub rel_pay: usize,
    pub rel_sc: usize,
    pub k_bits: u32,
    pub v_bits: u32,

    // Optional rank-32 EoRA adapters (loop layers L06..L17)
    pub q_eora_a: Option<usize>,
    pub q_eora_b: Option<usize>,
    pub o_eora_a: Option<usize>,
    pub o_eora_b: Option<usize>,

    // MoE Trellis weights + native FP16 router weights [128, 2304]
    pub moe_gu_pay: usize,
    pub moe_gu_al: usize,
    pub moe_dn_pay: usize,
    pub moe_dn_al: usize,
    pub moe_meta: usize,
    /// Direct sparse-VA base pointer for `moe.gu_pay` when `SparseVmmExpertCache` is active (0 = use `fv.ptr(moe_gu_pay)`).
    pub moe_gu_pay_ptr: usize,
    /// Direct sparse-VA base pointer for `moe.dn_pay` when `SparseVmmExpertCache` is active (0 = use `fv.ptr(moe_dn_pay)`).
    pub moe_dn_pay_ptr: usize,
    pub router_w_f16: DevBuf,
}

impl Fv51LayerWeights {
    #[inline]
    pub fn gu_pay_ptr(&self, fv: &Fv51GlobalWeights) -> *const c_void {
        if self.moe_gu_pay_ptr != 0 {
            self.moe_gu_pay_ptr as *const c_void
        } else {
            fv.ptr(self.moe_gu_pay)
        }
    }

    #[inline]
    pub fn dn_pay_ptr(&self, fv: &Fv51GlobalWeights) -> *const c_void {
        if self.moe_dn_pay_ptr != 0 {
            self.moe_dn_pay_ptr as *const c_void
        } else {
            fv.ptr(self.moe_dn_pay)
        }
    }
}

fn read_exact_at(f: &mut File, offset: u64, nbytes: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; nbytes];
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| io_err(e, "seek"))?;
    f.read_exact(&mut buf).map_err(|e| io_err(e, "read"))?;
    Ok(buf)
}

fn read_f32_vec(f: &mut File, hdr: &Fv51Header, name: &str, expected: usize) -> Result<Vec<f32>> {
    let e = hdr.require(name)?;
    let raw = read_exact_at(f, e.offset, e.nbytes as usize)?;
    match e.dtype.as_str() {
        "<f4" => {
            if raw.len() != expected * 4 {
                return Err(invalid(format!(
                    "fv51 {name}: expected {} f32 bytes, got {}",
                    expected * 4,
                    raw.len()
                )));
            }
            let mut out = vec![0.0f32; expected];
            unsafe {
                std::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr() as *mut u8, raw.len());
            }
            Ok(out)
        }
        "<f2" => {
            if raw.len() != expected * 2 {
                return Err(invalid(format!(
                    "fv51 {name}: expected {} f16 bytes, got {}",
                    expected * 2,
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(expected);
            for i in 0..expected {
                let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                out.push(f16_to_f32(bits));
            }
            Ok(out)
        }
        other => Err(invalid(format!(
            "fv51 {name}: unsupported side tensor dtype {other:?}"
        ))),
    }
}

fn upload_f32_slice(vals: &[f32]) -> Result<DevBuf> {
    let bytes = unsafe {
        std::slice::from_raw_parts(vals.as_ptr() as *const u8, std::mem::size_of_val(vals))
    };
    upload_bytes(bytes)
}

fn upload_side_f32(f: &mut File, hdr: &Fv51Header, name: &str, expected: usize) -> Result<DevBuf> {
    let vals = read_f32_vec(f, hdr, name, expected)?;
    upload_f32_slice(&vals)
}

fn upload_side_bf16(f: &mut File, hdr: &Fv51Header, name: &str, expected: usize) -> Result<DevBuf> {
    let vals = read_f32_vec(f, hdr, name, expected)?;
    let mut bf = Vec::with_capacity(expected);
    for v in vals {
        bf.push(f32_to_bf16_rne(v));
    }
    let bytes = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, bf.len() * 2) };
    upload_bytes(bytes)
}

fn transpose_f32(src: &[f32], rows: usize, cols: usize, reverse_inner: bool) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let dst_col = if reverse_inner { rows - 1 - r } else { r };
        for c in 0..cols {
            dst[c * rows + dst_col] = src[r * cols + c];
        }
    }
    dst
}

fn upload_slab_chunked(f: &mut File, start: u64, len: usize) -> Result<DevBuf> {
    let slab = DevBuf::alloc(len)?;
    const CHUNK: usize = 64 * 1024 * 1024;
    let mut host_buf = vec![0u8; CHUNK.min(len)];
    f.seek(SeekFrom::Start(start))
        .map_err(|e| io_err(e, "seek slab"))?;
    let mut done = 0usize;
    while done < len {
        let take = (len - done).min(host_buf.len());
        f.read_exact(&mut host_buf[..take])
            .map_err(|e| io_err(e, "read slab chunk"))?;
        let err = unsafe {
            hip_sys::hipMemcpy(
                (slab.as_mut_ptr() as *mut u8).add(done) as *mut c_void,
                host_buf.as_ptr() as *const c_void,
                take,
                hip_sys::hipMemcpyHostToDevice,
            )
        };
        if !err.is_success() {
            return Err(CoreError::HipError {
                code: err.code(),
                message: format!(
                    "fv51 slab hipMemcpy H2D ({take} B at +{done}): {}",
                    hip_sys::error_string(err)
                ),
            });
        }
        done += take;
    }
    Ok(slab)
}

#[cfg(target_os = "linux")]
fn drop_page_cache(f: &File) {
    use std::os::unix::io::AsRawFd;
    extern "C" {
        fn posix_fadvise(
            fd: std::ffi::c_int,
            offset: i64,
            len: i64,
            advice: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }
    const POSIX_FADV_DONTNEED: std::ffi::c_int = 4;
    unsafe {
        let _ = posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
    }
}

#[cfg(not(target_os = "linux"))]
fn drop_page_cache(_f: &File) {}

fn is_slab_entry(name: &str) -> bool {
    !name.starts_with("side.")
        && !matches!(
            name,
            "router_bias"
                | "exp_lut_i8"
                | "exp_cb128k"
                | "vocab_lut_i8"
                | "vocab_cb128k"
                | "head.inv_perm"
        )
}

fn is_moe_pay_entry(name: &str) -> bool {
    name.ends_with(".moe.gu_pay") || name.ends_with(".moe.dn_pay")
}

/// Load a `FV51MAC1` Neutrino-2 model eagerly (no expert cache).
pub fn load_fv51_weights(path: &Path) -> Result<Inkling2Weights> {
    let cfg = talus_mem::ExpertCacheConfig {
        mode: talus_mem::ExpertCacheMode::Off,
        ..talus_mem::ExpertCacheConfig::default()
    };
    let (w, _, _) = load_fv51_weights_with_expert_cache(path, &cfg)?;
    Ok(w)
}

/// Load a `FV51MAC1` Neutrino-2 model with optional sparse-VA VMM expert caching.
///
/// When `expert_cfg.mode != Off` and HIP VMM is available, only dense weights (~0.7 GiB) are
/// uploaded eagerly into a compact slab; all 24 layers' variable-bitrate `moe.{gu,dn}_pay`
/// tensors (~3.8 GiB) are backed by [`talus_mem::SparseVmmExpertCache`] +
/// [`talus_mem::FileExpertSource`] (`pread` + `POSIX_FADV_DONTNEED`) and loaded on demand.
pub fn load_fv51_weights_with_expert_cache(
    path: &Path,
    expert_cfg: &talus_mem::ExpertCacheConfig,
) -> Result<(
    Inkling2Weights,
    Option<talus_mem::SparseVmmExpertCache>,
    Option<talus_mem::FileExpertSource>,
)> {
    let resolved = resolve_fv51_file(path)?;
    let hdr = parse_fv51_header(&resolved)?;
    let meta = meta_from_fv51(&hdr)?;

    if hdr.embed_tail_r == 0 || hdr.embed_tail_r > 8 {
        return Err(invalid(format!(
            "fv51 embed_meta.tail_r={} out of range 1..=8",
            hdr.embed_tail_r
        )));
    }
    let head_total =
        hdr.head_n4 as usize + hdr.head_n3 as usize + hdr.head_nt as usize + hdr.head_n0 as usize;
    if hdr.head_n4 % 32 != 0
        || hdr.head_n3 % 32 != 0
        || hdr.head_nt % 32 != 0
        || head_total != meta.vocab_unpadded
    {
        return Err(invalid(format!(
            "fv51 head_meta tiers ({}+{}+{}+{}={head_total}) != vocab_unpadded {}",
            hdr.head_n4, hdr.head_n3, hdr.head_nt, hdr.head_n0, meta.vocab_unpadded
        )));
    }

    let _d = meta.hidden;
    let _kv_dim = meta.kv_dim();
    let use_sparse_experts =
        expert_cfg.mode != talus_mem::ExpertCacheMode::Off && talus_hip::vmm::available();
    let mut f = File::open(&resolved).map_err(|e| io_err(e, "open"))?;

    // 1. Build either a compact dense-only slab (sparse VMM experts) or the full contiguous slab.
    let mut dense_offs: HashMap<String, usize> = HashMap::new();
    let (slab, slab_start, mut sparse_cache, file_source) = if use_sparse_experts {
        let mut sorted: Vec<(&String, &Fv51Entry)> = hdr
            .entries
            .iter()
            .filter(|(name, _)| is_slab_entry(name) && !is_moe_pay_entry(name))
            .collect();
        sorted.sort_by_key(|&(_, e)| e.offset);
        let mut cur = 0usize;
        for &(name, e) in &sorted {
            cur = (cur + 255) & !255;
            dense_offs.insert(name.clone(), cur);
            cur += e.nbytes as usize;
        }
        let slab = DevBuf::alloc(cur.max(256))?;
        let mut stage = vec![0u8; 8 * 1024 * 1024];
        for &(name, e) in &sorted {
            let dst_off = dense_offs[name];
            let nbytes = e.nbytes as usize;
            let mut done = 0usize;
            while done < nbytes {
                let take = (nbytes - done).min(stage.len());
                f.seek(SeekFrom::Start(e.offset + done as u64))
                    .map_err(|err| io_err(err, "seek dense"))?;
                f.read_exact(&mut stage[..take])
                    .map_err(|err| io_err(err, "read dense"))?;
                unsafe {
                    let rc = hip_sys::hipMemcpy(
                        (slab.as_mut_ptr() as *mut u8).add(dst_off + done) as *mut c_void,
                        stage.as_ptr() as *const c_void,
                        take,
                        hip_sys::hipMemcpyHostToDevice,
                    );
                    if !rc.is_success() {
                        return Err(CoreError::HipError {
                            code: rc.code(),
                            message: format!(
                                "fv51 dense h2d failed: {}",
                                hip_sys::error_string(rc)
                            ),
                        });
                    }
                }
                done += take;
            }
        }
        drop_page_cache(&f);

        // Parse per-layer moe.meta [n_experts, 4] u32 = (gu_bits, dn_bits, gu_off, dn_off).
        let mut vmm_specs: Vec<(u64, Vec<(u64, u64)>)> = Vec::with_capacity(meta.n_phys * 2);
        let mut file_spans: Vec<Vec<(u64, usize)>> = Vec::with_capacity(meta.n_phys * 2);
        for il in 0..meta.n_phys {
            let lp = format!("L{il:02}.");
            let gu_e = hdr.require(&format!("{lp}moe.gu_pay"))?;
            let dn_e = hdr.require(&format!("{lp}moe.dn_pay"))?;
            let me = hdr.require(&format!("{lp}moe.meta"))?;
            let raw_meta = read_exact_at(&mut f, me.offset, me.nbytes as usize)?;
            let ne = meta.n_experts;
            let mut gu_offs = Vec::with_capacity(ne);
            let mut dn_offs = Vec::with_capacity(ne);
            for ei in 0..ne {
                let b = ei * 16;
                let gu_o = u32::from_le_bytes(raw_meta[b + 8..b + 12].try_into().unwrap()) as u64;
                let dn_o = u32::from_le_bytes(raw_meta[b + 12..b + 16].try_into().unwrap()) as u64;
                gu_offs.push(gu_o);
                dn_offs.push(dn_o);
            }
            let mut gu_v = Vec::with_capacity(ne);
            let mut gu_f = Vec::with_capacity(ne);
            let mut dn_v = Vec::with_capacity(ne);
            let mut dn_f = Vec::with_capacity(ne);
            for ei in 0..ne {
                let gu_end = if ei + 1 < ne {
                    gu_offs[ei + 1]
                } else {
                    gu_e.nbytes
                };
                let gu_len = gu_end.saturating_sub(gu_offs[ei]);
                gu_v.push((gu_offs[ei], gu_len));
                gu_f.push((gu_e.offset + gu_offs[ei], gu_len as usize));

                let dn_end = if ei + 1 < ne {
                    dn_offs[ei + 1]
                } else {
                    dn_e.nbytes
                };
                let dn_len = dn_end.saturating_sub(dn_offs[ei]);
                dn_v.push((dn_offs[ei], dn_len));
                dn_f.push((dn_e.offset + dn_offs[ei], dn_len as usize));
            }
            vmm_specs.push((gu_e.nbytes, gu_v));
            file_spans.push(gu_f);
            vmm_specs.push((dn_e.nbytes, dn_v));
            file_spans.push(dn_f);
        }
        let sc = talus_mem::SparseVmmExpertCache::open_variable(expert_cfg.clone(), &vmm_specs)
            .map_err(invalid)?;
        let fs = talus_mem::FileExpertSource::open_variable(&resolved, file_spans, expert_cfg.io)
            .map_err(invalid)?;
        eprintln!(
            "fv51: sparse VMM expert cache active (dense={:.1} MiB, {} expert layers, io={})",
            slab.bytes() as f64 / (1024.0 * 1024.0),
            meta.n_phys * 2,
            expert_cfg.io.as_str()
        );
        (slab, 0u64, Some(sc), Some(fs))
    } else {
        let mut slab_start = u64::MAX;
        let mut slab_end = 0u64;
        for (name, e) in &hdr.entries {
            if is_slab_entry(name) {
                slab_start = slab_start.min(e.offset);
                slab_end = slab_end.max(e.offset + e.nbytes);
            }
        }
        if slab_start >= slab_end {
            return Err(invalid("fv51 header contains no packed GPU entries"));
        }
        let slab_len = (slab_end - slab_start) as usize;
        let slab = upload_slab_chunked(&mut f, slab_start, slab_len)?;
        for (name, e) in &hdr.entries {
            if is_slab_entry(name) {
                dense_offs.insert(name.clone(), (e.offset - slab_start) as usize);
            }
        }
        (slab, slab_start, None, None)
    };
    let mut total_bytes = slab.bytes();

    let slab_off = |name: &str| -> Result<usize> {
        dense_offs
            .get(name)
            .copied()
            .ok_or_else(|| invalid(format!("fv51 entry {name} missing from GPU slab")))
    };
    let opt_slab_off = |name: &str| -> Option<usize> { dense_offs.get(name).copied() };

    // 2. Upload codebooks + invert head.inv_perm -> head_perm (sorted_row -> vocab_tok).
    let upload_raw_entry = |f: &mut File, name: &str| -> Result<DevBuf> {
        let e = hdr.require(name)?;
        let raw = read_exact_at(f, e.offset, e.nbytes as usize)?;
        upload_bytes(&raw)
    };
    let vocab_lut_i8 = upload_raw_entry(&mut f, "vocab_lut_i8")?;
    let vocab_cb128k = upload_raw_entry(&mut f, "vocab_cb128k")?;
    let exp_lut_i8 = upload_raw_entry(&mut f, "exp_lut_i8")?;
    let exp_cb128k = upload_raw_entry(&mut f, "exp_cb128k")?;
    total_bytes +=
        vocab_lut_i8.bytes() + vocab_cb128k.bytes() + exp_lut_i8.bytes() + exp_cb128k.bytes();

    let head_perm = {
        let e = hdr.require("head.inv_perm")?;
        let v_u = meta.vocab_unpadded;
        if e.dtype != "<u4" || e.nbytes as usize != v_u * 4 {
            return Err(invalid("fv51 head.inv_perm size/dtype mismatch"));
        }
        let raw = read_exact_at(&mut f, e.offset, e.nbytes as usize)?;
        let mut perm = vec![0u32; v_u];
        for tok in 0..v_u {
            let row = u32::from_le_bytes(raw[tok * 4..tok * 4 + 4].try_into().unwrap()) as usize;
            if row >= v_u {
                return Err(invalid(format!(
                    "fv51 head.inv_perm[{tok}] = {row} >= {v_u}"
                )));
            }
            perm[row] = tok as u32;
        }
        let bytes =
            unsafe { std::slice::from_raw_parts(perm.as_ptr() as *const u8, perm.len() * 4) };
        upload_bytes(bytes)?
    };
    total_bytes += head_perm.bytes();

    let fv51_global = Fv51GlobalWeights {
        slab,
        slab_base_off: slab_start,
        vocab_lut_i8,
        vocab_cb128k,
        exp_lut_i8,
        exp_cb128k,
        head_perm,
        embed_tier_of_tok: slab_off("embed.tier_of_tok")?,
        embed_row_of_tok: slab_off("embed.row_of_tok")?,
        embed_q4_q: slab_off("embed.q4_q")?,
        embed_q4_sc: slab_off("embed.q4_sc")?,
        embed_q3_q: slab_off("embed.q3_q")?,
        embed_q3_sc: slab_off("embed.q3_sc")?,
        embed_tail_p: slab_off("embed.tail_p")?,
        embed_tail_al: slab_off("embed.tail_al")?,
        embed_t0_w: slab_off("embed.t0_w")?,
        embed_sg: slab_off("embed.sg")?,
        embed_q9: slab_off("embed.Q")?,
        embed_tail_r: hdr.embed_tail_r,
        head_sg: slab_off("head.sg")?,
        head_q9: slab_off("head.Q")?,
        head_t0_w: slab_off("head.t0_w")?,
        head_t1_pay: slab_off("head.t1_pay")?,
        head_t1_sc: slab_off("head.t1_sc")?,
        head_t2_pay: slab_off("head.t2_pay")?,
        head_t2_sc: slab_off("head.t2_sc")?,
        head_t3_pay: slab_off("head.t3_pay")?,
        head_t3_al: slab_off("head.t3_al")?,
        head_n4: hdr.head_n4,
        head_n3: hdr.head_n3,
        head_nt: hdr.head_nt,
        head_n0: hdr.head_n0,
    };

    // 3. Upload global side tensors.
    let d = meta.hidden;
    let kv_dim = meta.kv_dim();
    let token_embd_norm = upload_side_f32(&mut f, &hdr, "side.embed_tokens.embed_norm.weight", d)?;
    let output_norm = upload_side_f32(&mut f, &hdr, "side.norm.weight", d)?;
    let output_res_query = upload_side_f32(&mut f, &hdr, "side.final_input.query", d)?;
    total_bytes += token_embd_norm.bytes() + output_norm.bytes() + output_res_query.bytes();

    let router_bias_all = read_f32_vec(&mut f, &hdr, "router_bias", meta.n_phys * meta.n_experts)?;
    let core_len = meta.core_end.saturating_sub(meta.core_start);
    let msg_queries_all = if meta.num_passes > 1 && core_len > 0 {
        read_f32_vec(&mut f, &hdr, "side.message_input.query", core_len * 4 * d)?
    } else {
        Vec::new()
    };

    // 4. Per-layer FV51 offsets + standard Inkling2 side tensors.
    let mut layers = Vec::with_capacity(meta.n_phys);
    for il in 0..meta.n_phys {
        let lp = format!("L{il:02}.");
        let sp = format!("side.layers.{il}.");
        let is_swa = meta.is_swa[il];

        let k_bits = hdr.attn_bits.get(&format!("{lp}k")).copied().unwrap_or(4);
        let v_bits = hdr.attn_bits.get(&format!("{lp}v")).copied().unwrap_or(4);
        if (k_bits != 4 && k_bits != 5) || (v_bits != 4 && v_bits != 5) {
            return Err(invalid(format!(
                "fv51 {lp}: unsupported k_bits={k_bits}/v_bits={v_bits}"
            )));
        }

        let router_w_f16 = {
            let rname = format!("{sp}mlp.gate.weight");
            let re = hdr.require(&rname)?;
            if re.dtype != "<f2" || re.nbytes as usize != meta.n_experts * d * 2 {
                return Err(invalid(format!(
                    "fv51 {rname}: expected f16 [{}x{}], got {} ({} B)",
                    meta.n_experts, d, re.dtype, re.nbytes
                )));
            }
            let raw = read_exact_at(&mut f, re.offset, re.nbytes as usize)?;
            upload_bytes(&raw)?
        };
        total_bytes += router_w_f16.bytes();

        let fv_layer = Fv51LayerWeights {
            sg_attn_in: slab_off(&format!("{lp}sg.attn_in"))?,
            q_attn_in: slab_off(&format!("{lp}Q.attn_in"))?,
            sg_o_in: slab_off(&format!("{lp}sg.o_in"))?,
            q_o_in: slab_off(&format!("{lp}Q.o_in"))?,
            sg_gu: slab_off(&format!("{lp}sg.gu"))?,
            q_gu: slab_off(&format!("{lp}Q.gu"))?,
            sg_dn: slab_off(&format!("{lp}sg.dn"))?,
            q_dn: slab_off(&format!("{lp}Q.dn"))?,
            q_pay: slab_off(&format!("{lp}attn.q.pay"))?,
            q_sc: slab_off(&format!("{lp}attn.q.sc"))?,
            k_pay: slab_off(&format!("{lp}attn.k.pay"))?,
            k_sc: slab_off(&format!("{lp}attn.k.sc"))?,
            v_pay: slab_off(&format!("{lp}attn.v.pay"))?,
            v_sc: slab_off(&format!("{lp}attn.v.sc"))?,
            o_pay: slab_off(&format!("{lp}attn.o.pay"))?,
            o_sc: slab_off(&format!("{lp}attn.o.sc"))?,
            og_pay: slab_off(&format!("{lp}attn.og.pay"))?,
            og_sc: slab_off(&format!("{lp}attn.og.sc"))?,
            rel_pay: slab_off(&format!("{lp}attn.rel.pay"))?,
            rel_sc: slab_off(&format!("{lp}attn.rel.sc"))?,
            k_bits,
            v_bits,
            q_eora_a: opt_slab_off(&format!("{lp}attn.q.eora_A")),
            q_eora_b: opt_slab_off(&format!("{lp}attn.q.eora_B")),
            o_eora_a: opt_slab_off(&format!("{lp}attn.o.eora_A")),
            o_eora_b: opt_slab_off(&format!("{lp}attn.o.eora_B")),
            moe_gu_pay: if sparse_cache.is_some() {
                0
            } else {
                slab_off(&format!("{lp}moe.gu_pay"))?
            },
            moe_gu_al: slab_off(&format!("{lp}moe.gu_al"))?,
            moe_dn_pay: if sparse_cache.is_some() {
                0
            } else {
                slab_off(&format!("{lp}moe.dn_pay"))?
            },
            moe_dn_al: slab_off(&format!("{lp}moe.dn_al"))?,
            moe_meta: slab_off(&format!("{lp}moe.meta"))?,
            moe_gu_pay_ptr: sparse_cache
                .as_ref()
                .map_or(0, |sc| sc.layer_base(2 * il) as usize),
            moe_dn_pay_ptr: sparse_cache
                .as_ref()
                .map_or(0, |sc| sc.layer_base(2 * il + 1) as usize),
            router_w_f16,
        };

        let (attn_norm, q_inp_norm, k_inp_norm, v_inp_norm) = if is_swa {
            let n = upload_side_f32(&mut f, &hdr, &format!("{sp}input_layernorm.weight"), d)?;
            total_bytes += n.bytes();
            (Some(n), None, None, None)
        } else {
            let qn = upload_side_f32(&mut f, &hdr, &format!("{sp}q_input_layernorm.weight"), d)?;
            let kn = upload_side_f32(&mut f, &hdr, &format!("{sp}k_input_layernorm.weight"), d)?;
            let vn = upload_side_f32(&mut f, &hdr, &format!("{sp}v_input_layernorm.weight"), d)?;
            total_bytes += qn.bytes() + kn.bytes() + vn.bytes();
            (None, Some(qn), Some(kn), Some(vn))
        };
        let ffn_norm = upload_side_f32(
            &mut f,
            &hdr,
            &format!("{sp}post_attention_layernorm.weight"),
            d,
        )?;
        total_bytes += ffn_norm.bytes();

        let attn_res_query = if il > 0 {
            let elems = if is_swa { d } else { 3 * d };
            let q = upload_side_f32(&mut f, &hdr, &format!("{sp}attention_input.query"), elems)?;
            total_bytes += q.bytes();
            Some(q)
        } else {
            None
        };
        let ffn_res_query = upload_side_f32(&mut f, &hdr, &format!("{sp}mlp_input.query"), d)?;
        total_bytes += ffn_res_query.bytes();

        let sink_proj = upload_side_bf16(
            &mut f,
            &hdr,
            &format!("{sp}self_attn.sink_proj.weight"),
            meta.n_head * d,
        )?;
        let q_clip_scale = upload_side_f32(
            &mut f,
            &hdr,
            &format!("{sp}self_attn.q_proj.norm.scale"),
            meta.q_dim(),
        )?;
        let r_clip_scale = upload_side_f32(
            &mut f,
            &hdr,
            &format!("{sp}self_attn.relative_position_bias.norm.scale"),
            meta.n_head * meta.d_rel,
        )?;
        let rel_raw = read_f32_vec(
            &mut f,
            &hdr,
            &format!("{sp}self_attn.relative_position_bias.proj"),
            meta.d_rel * meta.rel_extent,
        )?;
        let rel_proj_t =
            upload_f32_slice(&transpose_f32(&rel_raw, meta.d_rel, meta.rel_extent, false))?;
        total_bytes +=
            sink_proj.bytes() + q_clip_scale.bytes() + r_clip_scale.bytes() + rel_proj_t.bytes();

        let (k_sconv, v_sconv, k_sconv_dyn, v_sconv_dyn) = if is_swa {
            let ks = upload_side_f32(
                &mut f,
                &hdr,
                &format!("{sp}self_attn.k_proj.sconv.conv1d.weight"),
                kv_dim * meta.sconv_k,
            )?;
            let vs = upload_side_f32(
                &mut f,
                &hdr,
                &format!("{sp}self_attn.v_proj.sconv.conv1d.weight"),
                kv_dim * meta.sconv_k,
            )?;
            total_bytes += ks.bytes() + vs.bytes();
            (ks, vs, None, None)
        } else {
            let kr = read_f32_vec(
                &mut f,
                &hdr,
                &format!("{sp}self_attn.k_proj.sconv.static_weight"),
                meta.sconv_k * kv_dim,
            )?;
            let vr = read_f32_vec(
                &mut f,
                &hdr,
                &format!("{sp}self_attn.v_proj.sconv.static_weight"),
                meta.sconv_k * kv_dim,
            )?;
            let ks = upload_f32_slice(&transpose_f32(&kr, meta.sconv_k, kv_dim, true))?;
            let vs = upload_f32_slice(&transpose_f32(&vr, meta.sconv_k, kv_dim, true))?;
            let kd = upload_side_bf16(
                &mut f,
                &hdr,
                &format!("{sp}self_attn.k_proj.sconv.weight_proj.weight"),
                meta.n_kv * meta.sconv_k * d,
            )?;
            let vd = upload_side_bf16(
                &mut f,
                &hdr,
                &format!("{sp}self_attn.v_proj.sconv.weight_proj.weight"),
                meta.n_kv * meta.sconv_k * d,
            )?;
            total_bytes += ks.bytes() + vs.bytes() + kd.bytes() + vd.bytes();
            (ks, vs, Some(kd), Some(vd))
        };

        let attn_sconv = upload_side_f32(
            &mut f,
            &hdr,
            &format!("{sp}post_attention_convolution.conv1d.weight"),
            d * meta.sconv_k,
        )?;
        let mlp_sconv = upload_side_f32(
            &mut f,
            &hdr,
            &format!("{sp}post_mlp_convolution.conv1d.weight"),
            d * meta.sconv_k,
        )?;
        total_bytes += attn_sconv.bytes() + mlp_sconv.bytes();

        let (loop_msg_query, controllers) =
            if meta.num_passes > 1 && il >= meta.core_start && il < meta.core_end {
                let loop_idx = il - meta.core_start;
                let mq_slice = &msg_queries_all[loop_idx * 4 * d..(loop_idx + 1) * 4 * d];
                let mq = upload_f32_slice(mq_slice)?;
                total_bytes += mq.bytes();
                let mods = [
                    "q_message_gate",
                    "k_message_gate",
                    "v_message_gate",
                    "mlp_message_gate",
                ];
                let mut ctrls = Vec::with_capacity(4);
                for m in mods {
                    // Convert FP16 side weights to BF16 (2x less memory bandwidth, matching GGUF Inkling-2-Mini).
                    let dn = upload_side_bf16(
                        &mut f,
                        &hdr,
                        &format!("{sp}{m}.down_proj.weight"),
                        meta.gate_rank * 2 * d,
                    )?;
                    let gn = upload_side_bf16(
                        &mut f,
                        &hdr,
                        &format!("{sp}{m}.message_gate_proj.weight"),
                        d * meta.gate_rank,
                    )?;
                    let fg = upload_side_bf16(
                        &mut f,
                        &hdr,
                        &format!("{sp}{m}.forget_gate_proj.weight"),
                        d * meta.gate_rank,
                    )?;
                    total_bytes += dn.bytes() + gn.bytes() + fg.bytes();
                    ctrls.push(LoopCtrlWeights {
                        down: dn,
                        gain: gn,
                        forget: fg,
                        bf16: true,
                    });
                }
                let arr: [LoopCtrlWeights; 4] = ctrls.try_into().ok().unwrap();
                (Some(mq), Some(arr))
            } else {
                (None, None)
            };

        let router_w = DevBuf::empty();
        let router_b =
            upload_f32_slice(&router_bias_all[il * meta.n_experts..(il + 1) * meta.n_experts])?;
        total_bytes += router_b.bytes();

        layers.push(Inkling2Layer {
            is_swa,
            attn_norm,
            q_inp_norm,
            k_inp_norm,
            v_inp_norm,
            ffn_norm,
            attn_res_query,
            ffn_res_query,
            sink_proj,
            q_clip_scale,
            q_clip_per_head: true,
            r_clip_scale,
            r_clip_per_head: true,
            rel_proj_t,
            k_sconv,
            v_sconv,
            attn_sconv,
            mlp_sconv,
            k_sconv_dyn,
            v_sconv_dyn,
            loop_msg_query,
            controllers,
            router_w,
            router_b,
            proj: Inkling2LayerProj::Fv51(Box::new(fv_layer)),
        });
    }

    drop_page_cache(&f);
    unsafe {
        let _ = hip_sys::hipDeviceSynchronize();
    }

    let _ = &mut sparse_cache;
    Ok((
        Inkling2Weights {
            meta,
            vocab: Inkling2VocabWeights::Fv51(fv51_global),
            token_embd_norm,
            output_norm,
            output_res_query,
            layers,
            total_bytes,
        },
        sparse_cache,
        file_source,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_and_bf16_helpers_roundtrip() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        // Subnormal binary16: 0x0001 = 2^-24
        assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
        // RNE bf16
        assert_eq!(f32_to_bf16_rne(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_rne(-2.5), 0xC020);
    }

    #[test]
    fn synthetic_fv51_header_parses() {
        let dir = std::env::temp_dir().join(format!("talus_fv51_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("tiny.weights");
        let hdr_json = serde_json::json!({
            "format": "fermion_v51_mac_v1",
            "config": {
                "eos_token_id": 200006,
                "text_config": {
                    "hidden_size": 2304,
                    "num_hidden_layers": 24,
                    "vocab_size": 201024,
                    "unpadded_vocab_size": 200058,
                    "num_attention_heads": 24,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
                    "loop_config": { "core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64 }
                }
            },
            "attn_bits": { "L06.k": 5, "L06.v": 5 },
            "head_meta": { "n4": 32768, "n3": 65536, "nt": 101696, "n0": 58 },
            "embed_meta": { "tail_r": 7 },
            "entries": [
                { "name": "embed.sg", "offset": 4096, "nbytes": 16, "dtype": "<f4", "shape": [4] }
            ]
        });
        let jb = serde_json::to_vec(&hdr_json).unwrap();
        let mut raw = Vec::with_capacity(4112);
        raw.extend_from_slice(FV51_MAGIC);
        raw.extend_from_slice(&(jb.len() as u64).to_le_bytes());
        raw.extend_from_slice(&jb);
        raw.resize(4112, 0u8);
        std::fs::write(&path, &raw).unwrap();

        assert!(is_fv51_weights(&path));
        assert!(is_fv51_weights(&dir));
        let parsed = parse_fv51_header(&dir).expect("parse header");
        assert_eq!(parsed.format, FV51_FORMAT);
        assert_eq!(parsed.attn_bits.get("L06.k"), Some(&5));
        assert_eq!(parsed.head_n4, 32768);
        assert_eq!(parsed.embed_tail_r, 7);
        let meta = meta_from_fv51(&parsed).expect("meta");
        assert_eq!(meta.arch, "neutrino2");
        assert_eq!(meta.n_phys, 24);
        assert_eq!(meta.n_visits, 48);
        assert_eq!(meta.n_swa_visits, 40);
        assert_eq!(meta.n_global_visits, 8);
        assert_eq!(meta.vocab_unpadded, 200_058);
        assert_eq!(meta.vocab_padded, 201_024);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_neutrino2_header_parses_when_present() {
        let p = Path::new("/home/jlo/hf/FermionResearch/Neutrino-2/neutrino-2-mac.weights");
        if !p.exists() {
            return;
        }
        assert!(is_fv51_weights(p));
        let hdr = parse_fv51_header(p).expect("parse real neutrino-2 header");
        assert_eq!(hdr.entries.len(), 1149);
        assert_eq!(
            hdr.head_n4 + hdr.head_n3 + hdr.head_nt + hdr.head_n0,
            200_058
        );
        let meta = meta_from_fv51(&hdr).expect("meta from real neutrino-2");
        assert_eq!(meta.n_phys, 24);
        assert_eq!(meta.n_visits, 48);
        assert_eq!(meta.hidden, 2304);
        assert_eq!(meta.inter, 1152);
        assert_eq!(meta.n_experts, 128);
        assert_eq!(meta.top_k, 8);
    }
}
