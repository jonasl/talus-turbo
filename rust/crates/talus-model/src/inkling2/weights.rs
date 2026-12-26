//! Inkling-2-Mini GGUF metadata & GPU weight loader (`talus-gguf` + `talus-hip::DevBuf`).
//!
//! Supports mainline `inkling2_loop` GGUFs (Unsloth / llama.cpp #32694) with native `Q8_0`
//! attention/embed/output, `NVFP4` (or `Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`) MoE experts with per-expert
//! scales, `BF16` sink & dynamic conv projections, and `F32` norms/convs/routers/loop controllers.

use std::path::Path;

use talus_core_api::{CoreError, QuantType, Result};
use talus_gguf::{GgufFile, GgufModel, GgufValue};
use talus_hip::DevBuf;
use talus_kernels::{FfiKernelBackend, FfiPackedWeights};

use crate::inkling2::fv51::{Fv51GlobalWeights, Fv51LayerWeights};

pub const ARCH_NAMES: &[&str] = &["inkling2_loop", "inkling2"];

fn invalid(reason: impl Into<String>) -> CoreError {
    CoreError::InvalidArgument {
        reason: reason.into(),
    }
}

#[derive(Debug, Clone)]
pub struct Inkling2Meta {
    pub arch: String,
    pub n_phys: usize,
    pub n_visits: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub hidden: usize,
    pub inter: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub swa_win: usize,
    pub sconv_k: usize,
    pub block_size: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub route_scale: f32,
    pub situ_beta: f32,
    pub situ_lb: f32,
    pub qk_l2_clip: f32,
    pub rel_l2_clip: f32,
    pub log_scale_floor: i32,
    pub log_scale_alpha: f32,
    pub logit_softcap: f32,
    pub rms_eps: f32,
    pub vocab_padded: usize,
    pub vocab_unpadded: usize,
    pub eos_token_id: i32,
    pub n_ctx_train: usize,
    /// Per physical layer: true = SWA-1024 local layer, false = global layer.
    pub is_swa: Vec<bool>,
    /// Per virtual visit (0..n_visits): physical layer index.
    pub visit_phys: Vec<usize>,
    /// Per virtual visit: pass index (0 for prelude/coda/pass0, 1..num_passes-1 for core).
    pub visit_pass: Vec<usize>,
    /// Per virtual visit: index into SWA layers (0..n_swa_visits) or global layers (0..n_global_visits).
    pub visit_kv_slot: Vec<usize>,
    pub n_swa_visits: usize,
    pub n_global_visits: usize,
}

impl Inkling2Meta {
    pub fn from_gguf(f: &GgufFile) -> Result<Self> {
        let arch = f
            .get_str("general.architecture")
            .ok_or_else(|| invalid("missing general.architecture"))?
            .to_string();
        if !ARCH_NAMES.contains(&arch.as_str()) {
            return Err(invalid(format!("not an Inkling-2 GGUF (arch={arch:?})")));
        }
        let ap = format!("{arch}.");

        let get_num = |keys: &[&str], def: f64| -> f64 {
            for k in keys {
                let full = format!("{ap}{k}");
                if let Some(v) = f.get_metadata(&full) {
                    if let Some(arr) = v.as_array() {
                        if let Some(first) = arr.first() {
                            if let Some(x) = val_as_f64(first) {
                                return x;
                            }
                        }
                    } else if let Some(x) = val_as_f64(v) {
                        return x;
                    }
                }
            }
            def
        };

        let n_blocks_meta = get_num(&["block_count"], 24.0) as usize;
        let hidden = get_num(&["embedding_length"], 2304.0) as usize;
        let inter = get_num(
            &["expert_feed_forward_length", "feed_forward_length"],
            1152.0,
        ) as usize;
        let n_head = get_num(&["attention.head_count"], 24.0) as usize;
        let n_kv = get_num(&["attention.head_count_kv"], 8.0) as usize;
        let head_dim = get_num(&["attention.key_length"], 128.0) as usize;
        let rms_eps = get_num(&["attention.layer_norm_rms_epsilon"], 1e-6) as f32;
        let n_experts = get_num(&["expert_count"], 128.0) as usize;
        let top_k = get_num(&["expert_used_count"], 8.0) as usize;
        let route_scale = get_num(&["expert_weights_scale"], 8.0) as f32;
        let swa_win = get_num(&["attention.sliding_window"], 1024.0) as usize;
        let d_rel = get_num(&["attention.relative_length", "d_rel"], 16.0) as usize;
        let rel_extent = get_num(&["attention.relative_extent", "rel_extent"], 1024.0) as usize;
        let sconv_k = get_num(&["shortconv.l_cache", "shortconv_kernel"], 4.0) as usize;
        let log_scale_floor = get_num(
            &["attention.log_scale_floor", "log_scaling_n_floor"],
            8192.0,
        ) as i32;
        let log_scale_alpha =
            get_num(&["attention.log_scale_alpha", "log_scaling_alpha"], 0.1) as f32;
        let qk_l2_clip = get_num(
            &["attention.qk_clip", "qk_clip_threshold"],
            22.627_416_997_969_522,
        ) as f32;
        let rel_l2_clip = get_num(&["attention.relative_clip", "rel_clip_threshold"], 8.0) as f32;
        let block_size = get_num(&["attn_res.block_size"], 6.0) as usize;
        let situ_beta = get_num(&["activation.situ_beta", "mlp_gate_softcap"], 4.0) as f32;
        let situ_lb = get_num(&["activation.situ_linear_beta", "mlp_up_softcap"], 25.0) as f32;
        let logit_softcap = get_num(&["final_logit_softcapping"], 30.0) as f32;
        let vocab_unpadded =
            get_num(&["vocab_size_unpadded", "unpadded_vocab_size"], 200_058.0) as usize;
        let vocab_padded = f
            .find_tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|d| d as usize)
            .unwrap_or_else(|| get_num(&["vocab_size"], 201_024.0) as usize);
        let num_passes = get_num(&["loop.count", "num_loops"], 3.0) as usize;
        let core_start = get_num(&["loop.start", "loop.core_start"], 6.0) as usize;
        let core_end = get_num(&["loop.end", "loop.core_end"], 18.0) as usize;
        let gate_rank = get_num(&["loop.gate_rank"], 64.0) as usize;
        let n_ctx_train = get_num(&["context_length"], 1_048_576.0) as usize;
        let eos_token_id = f.get_u64("tokenizer.ggml.eos_token_id").unwrap_or(200_006) as i32;

        let core_len = if num_passes > 1 && core_end > core_start {
            core_end - core_start
        } else {
            0
        };
        let n_phys = if arch == "inkling2_loop" || n_blocks_meta <= core_end + 6 {
            n_blocks_meta
        } else {
            n_blocks_meta.saturating_sub((num_passes - 1) * core_len)
        };

        let mut is_swa = vec![true; n_phys];
        if let Some(pat) = f
            .get_metadata(&format!("{ap}attention.sliding_window_pattern"))
            .and_then(|v| v.as_array())
        {
            if pat.len() >= n_phys {
                let phys_indexed = pat.len() == n_phys;
                for l in 0..n_phys {
                    let idx = if phys_indexed || l < core_end {
                        l
                    } else {
                        l + (num_passes - 1) * core_len
                    };
                    if let Some(val) = pat.get(idx).and_then(val_as_f64) {
                        is_swa[l] = val != 0.0;
                    }
                }
            }
        } else {
            for l in (5..n_phys).step_by(6) {
                is_swa[l] = false;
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

        Ok(Self {
            arch,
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

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.n_kv * self.head_dim
    }
}

fn val_as_f64(v: &GgufValue) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_i64().map(|x| x as f64))
        .or_else(|| v.as_u64().map(|x| x as f64))
        .or_else(|| v.as_bool().map(|b| if b { 1.0 } else { 0.0 }))
}

/// Device-resident quantized or dense matrix weight with its GGML quant type & geometry.
pub struct DevMatrix {
    pub buf: DevBuf,
    pub packed: Option<FfiPackedWeights>,
    pub qtype: QuantType,
    pub n_in: usize,
    pub n_out: usize,
    pub n_experts: usize,
    pub expert_bytes: usize,
    /// Direct sparse-VA pointer when backed by `SparseVmmExpertCache` (`0` = use `buf.as_ptr()`).
    pub sparse_ptr: usize,
}

impl DevMatrix {
    /// Device base pointer (sparse VMM base if active, else `buf.as_ptr()`).
    #[inline]
    pub fn ptr(&self) -> *const std::ffi::c_void {
        if self.sparse_ptr != 0 {
            self.sparse_ptr as *const std::ffi::c_void
        } else {
            self.buf.as_ptr()
        }
    }

    /// Extra device bytes owned by the optional packed decode copy.  The source
    /// matrix remains in `buf` and is counted separately in `total_bytes`.
    pub fn packed_bytes(&self) -> usize {
        self.packed.as_ref().map_or(0, FfiPackedWeights::bytes)
    }
}

pub struct LoopCtrlWeights {
    pub down: DevBuf,   // [rank, 2*D] f32
    pub gain: DevBuf,   // [D, rank] f32
    pub forget: DevBuf, // [D, rank] f32
    pub bf16: bool,
}

pub struct Inkling2GgufLayerProj {
    pub wq: DevMatrix,
    pub wk: DevMatrix,
    pub wv: DevMatrix,
    pub wr: DevMatrix,
    pub wgate: DevMatrix,
    pub wo: DevMatrix,
    pub exp_gu: DevMatrix,
    pub exp_gu_scale: Option<DevBuf>, // [n_experts] f32 (NVFP4)
    pub exp_gu_scale_host: Vec<f32>,  // [n_experts] host copy for grouped FP16 prefill
    pub exp_dn: DevMatrix,
    pub exp_dn_scale: Option<DevBuf>, // [n_experts] f32 (NVFP4)
    pub exp_dn_scale_host: Vec<f32>,  // [n_experts] host copy for grouped FP16 prefill
}

pub enum Inkling2LayerProj {
    Gguf(Box<Inkling2GgufLayerProj>),
    Fv51(Box<Fv51LayerWeights>),
}

pub enum Inkling2VocabWeights {
    Gguf {
        token_embd: DevMatrix,
        output: DevMatrix,
    },
    Fv51(Fv51GlobalWeights),
}

pub struct Inkling2Layer {
    pub is_swa: bool,
    // Input norms (local uses attn_norm; global uses q/k/v_inp_norm)
    pub attn_norm: Option<DevBuf>,
    pub q_inp_norm: Option<DevBuf>,
    pub k_inp_norm: Option<DevBuf>,
    pub v_inp_norm: Option<DevBuf>,
    pub ffn_norm: DevBuf,
    // Attn-Res queries
    pub attn_res_query: Option<DevBuf>, // None for layer 0; [D] (SWA) or [3, D] (global)
    pub ffn_res_query: DevBuf,          // [D]
    pub sink_proj: DevBuf,              // [n_head, D] bf16
    // QK/Rel clip scales & RelPos bias table [rel_extent, d_rel] f32
    pub q_clip_scale: DevBuf,
    pub q_clip_per_head: bool,
    pub r_clip_scale: DevBuf,
    pub r_clip_per_head: bool,
    pub rel_proj_t: DevBuf,
    // 4-tap causal ShortConv weights [C, 4] f32 (lag 3..0)
    pub k_sconv: DevBuf,
    pub v_sconv: DevBuf,
    pub attn_sconv: DevBuf,
    pub mlp_sconv: DevBuf,
    // Global dynamic tap projections [n_kv*4, D] bf16
    pub k_sconv_dyn: Option<DevBuf>,
    pub v_sconv_dyn: Option<DevBuf>,
    // Core loop controllers (layers core_start..core_end only): [attn, k, v, mlp]
    pub loop_msg_query: Option<DevBuf>, // [4, D] f32
    pub controllers: Option<[LoopCtrlWeights; 4]>,
    // MoE router
    pub router_w: DevBuf, // [n_experts, D] f32
    pub router_b: DevBuf, // [n_experts] f32
    // Quantized linear & MoE expert weights (GGUF or FV51MAC1)
    pub proj: Inkling2LayerProj,
}

pub struct Inkling2Weights {
    pub meta: Inkling2Meta,
    pub vocab: Inkling2VocabWeights,
    pub token_embd_norm: DevBuf,
    pub output_norm: DevBuf,
    pub output_res_query: DevBuf,
    pub layers: Vec<Inkling2Layer>,
    pub total_bytes: usize,
}

impl Inkling2Weights {
    #[inline]
    pub fn is_fv51(&self) -> bool {
        matches!(self.vocab, Inkling2VocabWeights::Fv51(_))
    }

    #[inline]
    pub fn fv51(&self) -> Option<&Fv51GlobalWeights> {
        match &self.vocab {
            Inkling2VocabWeights::Fv51(g) => Some(g),
            Inkling2VocabWeights::Gguf { .. } => None,
        }
    }

    /// Bytes in optional Q8/Q6 packed decode copies, excluding the source
    /// matrices already included in [`Self::total_bytes`].  FV51 keeps its
    /// compressed tensors in its main slab and has no separate packed handles.
    pub fn packed_bytes(&self) -> usize {
        let mut total = match &self.vocab {
            Inkling2VocabWeights::Gguf { token_embd, output } => {
                token_embd.packed_bytes() + output.packed_bytes()
            }
            Inkling2VocabWeights::Fv51(_) => 0,
        };
        for layer in &self.layers {
            let Inkling2LayerProj::Gguf(proj) = &layer.proj else {
                continue;
            };
            for matrix in [
                &proj.wq,
                &proj.wk,
                &proj.wv,
                &proj.wr,
                &proj.wgate,
                &proj.wo,
                &proj.exp_gu,
                &proj.exp_dn,
            ] {
                total += matrix.packed_bytes();
            }
        }
        total
    }
}

pub(crate) fn upload_bytes(bytes: &[u8]) -> Result<DevBuf> {
    let buf = DevBuf::alloc(bytes.len())?;
    let err = unsafe {
        hip_sys::hipMemcpy(
            buf.as_mut_ptr(),
            bytes.as_ptr() as *const std::ffi::c_void,
            bytes.len(),
            hip_sys::hipMemcpyHostToDevice,
        )
    };
    if !err.is_success() {
        return Err(CoreError::HipError {
            code: err.code(),
            message: format!(
                "hipMemcpy H2D ({} B): {}",
                bytes.len(),
                hip_sys::error_string(err)
            ),
        });
    }
    Ok(buf)
}

fn upload_raw(gm: &GgufModel, name: &str) -> Result<(DevBuf, QuantType, Vec<u64>)> {
    let (ti, loc) = gm
        .find_tensor(name)
        .ok_or_else(|| invalid(format!("inkling2 GGUF missing tensor {name}")))?;
    let bytes = gm.shards()[loc.shard_idx].tensor_bytes(name)?;
    let buf = upload_bytes(bytes)?;
    Ok((buf, ti.qtype, ti.dims[..ti.n_dims as usize].to_vec()))
}

fn q8_packed_enabled() -> bool {
    std::env::var_os("TALUS_INKLING2_Q8_PACKED")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on"))
}

fn upload_matrix(
    gm: &GgufModel,
    name: &str,
    pack_backend: Option<&FfiKernelBackend>,
) -> Result<DevMatrix> {
    let (ti, loc) = gm
        .find_tensor(name)
        .ok_or_else(|| invalid(format!("inkling2 GGUF missing tensor {name}")))?;
    let bytes = gm.shards()[loc.shard_idx].tensor_bytes(name)?;
    let buf = upload_bytes(bytes)?;
    let dims = &ti.dims[..ti.n_dims as usize];
    let n_in = *dims.first().unwrap_or(&0) as usize;
    let n_out = *dims.get(1).unwrap_or(&1) as usize;
    let n_experts = *dims.get(2).unwrap_or(&1) as usize;
    let expert_bytes = if n_experts > 1 {
        buf.bytes() / n_experts
    } else {
        buf.bytes()
    };
    let packed = if n_experts == 1 && ti.qtype == QuantType::Q8_0 {
        pack_backend.and_then(|b| unsafe { b.pack_q8_dev(buf.as_ptr(), n_in, n_out) }.ok())
    } else {
        None
    };
    Ok(DevMatrix {
        buf,
        packed,
        qtype: ti.qtype,
        n_in,
        n_out,
        n_experts,
        expert_bytes,
        sparse_ptr: 0,
    })
}

fn describe_sparse_matrix(
    gm: &GgufModel,
    name: &str,
) -> Result<(DevMatrix, usize, u64, usize, usize)> {
    let (ti, loc) = gm
        .find_tensor(name)
        .ok_or_else(|| invalid(format!("inkling2 GGUF missing tensor {name}")))?;
    let shard = &gm.shards()[loc.shard_idx];
    let dims = &ti.dims[..ti.n_dims as usize];
    let n_in = *dims.first().unwrap_or(&0) as usize;
    let n_out = *dims.get(1).unwrap_or(&1) as usize;
    let n_experts = *dims.get(2).unwrap_or(&1) as usize;
    let total_bytes = ti.byte_size as usize;
    let expert_bytes = if n_experts > 1 {
        total_bytes / n_experts
    } else {
        total_bytes
    };
    let abs_off = shard.data_start() + loc.offset;
    let dm = DevMatrix {
        buf: DevBuf::empty(),
        packed: None,
        qtype: ti.qtype,
        n_in,
        n_out,
        n_experts,
        expert_bytes,
        sparse_ptr: 0,
    };
    Ok((dm, loc.shard_idx, abs_off, n_experts, expert_bytes))
}

fn read_f32_host(gm: &GgufModel, name: &str) -> Result<Vec<f32>> {
    let (ti, loc) = gm
        .find_tensor(name)
        .ok_or_else(|| invalid(format!("inkling2 GGUF missing tensor {name}")))?;
    let raw = gm.shards()[loc.shard_idx].tensor_bytes(name)?;
    if ti.qtype != QuantType::F32 {
        return Err(invalid(format!("expected F32 for {name}")));
    }
    let n = raw.len() / 4;
    let mut out = vec![0.0f32; n];
    unsafe {
        std::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr() as *mut u8, n * 4);
    }
    Ok(out)
}

fn upload_f32(gm: &GgufModel, name: &str) -> Result<(DevBuf, Vec<u64>)> {
    let (ti, loc) = gm
        .find_tensor(name)
        .ok_or_else(|| invalid(format!("inkling2 GGUF missing tensor {name}")))?;
    let raw = gm.shards()[loc.shard_idx].tensor_bytes(name)?;
    let dims = ti.dims[..ti.n_dims as usize].to_vec();
    match ti.qtype {
        QuantType::F32 => {
            let buf = upload_bytes(raw)?;
            Ok((buf, dims))
        }
        QuantType::BF16 => {
            let n = raw.len() / 2;
            let mut f32v = vec![0.0f32; n];
            for i in 0..n {
                let h = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                f32v[i] = f32::from_bits((h as u32) << 16);
            }
            let slice = unsafe { std::slice::from_raw_parts(f32v.as_ptr() as *const u8, n * 4) };
            let buf = upload_bytes(slice)?;
            Ok((buf, dims))
        }
        other => Err(invalid(format!(
            "inkling2: expected F32/BF16 for {name}, got {other:?}"
        ))),
    }
}

fn upload_bf16(gm: &GgufModel, name: &str) -> Result<DevBuf> {
    let (ti, loc) = gm
        .find_tensor(name)
        .ok_or_else(|| invalid(format!("inkling2 GGUF missing tensor {name}")))?;
    let raw = gm.shards()[loc.shard_idx].tensor_bytes(name)?;
    match ti.qtype {
        QuantType::BF16 => upload_bytes(raw),
        QuantType::F32 => {
            let n = raw.len() / 4;
            let mut bf = vec![0u16; n];
            for i in 0..n {
                let bits = u32::from_le_bytes([
                    raw[4 * i],
                    raw[4 * i + 1],
                    raw[4 * i + 2],
                    raw[4 * i + 3],
                ]);
                bf[i] = (bits >> 16) as u16;
            }
            let slice = unsafe { std::slice::from_raw_parts(bf.as_ptr() as *const u8, n * 2) };
            upload_bytes(slice)
        }
        other => Err(invalid(format!(
            "inkling2: expected BF16/F32 for {name}, got {other:?}"
        ))),
    }
}

impl Inkling2Weights {
    pub fn load(path: &Path, backend: &FfiKernelBackend) -> Result<Self> {
        let off = talus_mem::ExpertCacheConfig {
            mode: talus_mem::ExpertCacheMode::Off,
            ..talus_mem::ExpertCacheConfig::default()
        };
        let (w, _, _) = Self::load_with_expert_cache(path, backend, &off)?;
        Ok(w)
    }

    pub fn load_with_expert_cache(
        path: &Path,
        backend: &FfiKernelBackend,
        expert_cfg: &talus_mem::ExpertCacheConfig,
    ) -> Result<(
        Self,
        Option<talus_mem::SparseVmmExpertCache>,
        Option<talus_mem::AnyExpertSource>,
    )> {
        if crate::inkling2::fv51::is_fv51_weights(path) {
            let (w, ec, es) =
                crate::inkling2::fv51::load_fv51_weights_with_expert_cache(path, expert_cfg)?;
            return Ok((w, ec, es.map(talus_mem::AnyExpertSource::Single)));
        }
        let gm = GgufModel::open(path)?;
        let meta = Inkling2Meta::from_gguf(gm.meta_shard())?;
        let pack_b = q8_packed_enabled().then_some(backend);
        let shard_paths: Vec<std::path::PathBuf> = gm
            .shards()
            .iter()
            .filter_map(|s| s.path().map(|p| p.to_path_buf()))
            .collect();
        let use_sparse = expert_cfg.mode != talus_mem::ExpertCacheMode::Off
            && talus_hip::vmm::available()
            && shard_paths.len() == gm.shards().len();
        let mut sparse_specs: Vec<(usize, usize)> = Vec::new();
        let mut shard_layout: Vec<(usize, u64, usize, usize)> = Vec::new();

        let mut total_bytes = 0usize;
        let token_embd = upload_matrix(&gm, "token_embd.weight", None)?;
        total_bytes += token_embd.buf.bytes();
        let (token_embd_norm, _) = upload_f32(&gm, "token_embd_norm.weight")?;
        total_bytes += token_embd_norm.bytes();
        let (output_norm, _) = upload_f32(&gm, "output_norm.weight")?;
        total_bytes += output_norm.bytes();
        let (output_res_query, _) = upload_f32(&gm, "output_res_query.weight")?;
        total_bytes += output_res_query.bytes();
        let output = upload_matrix(&gm, "output.weight", pack_b)?;
        total_bytes += output.buf.bytes();

        let mut layers = Vec::with_capacity(meta.n_phys);
        for il in 0..meta.n_phys {
            let b = format!("blk.{il}.");
            let is_swa = meta.is_swa[il];

            let (attn_norm, q_inp_norm, k_inp_norm, v_inp_norm) = if is_swa {
                let (n, _) = upload_f32(&gm, &format!("{b}attn_norm.weight"))?;
                total_bytes += n.bytes();
                (Some(n), None, None, None)
            } else {
                let (qn, _) = upload_f32(&gm, &format!("{b}attn_q_inp_norm.weight"))?;
                let (kn, _) = upload_f32(&gm, &format!("{b}attn_k_inp_norm.weight"))?;
                let (vn, _) = upload_f32(&gm, &format!("{b}attn_v_inp_norm.weight"))?;
                total_bytes += qn.bytes() + kn.bytes() + vn.bytes();
                (None, Some(qn), Some(kn), Some(vn))
            };
            let (ffn_norm, _) = upload_f32(&gm, &format!("{b}ffn_norm.weight"))?;
            total_bytes += ffn_norm.bytes();

            let attn_res_query = if il > 0 {
                let (q, _) = upload_f32(&gm, &format!("{b}attn_res_query.weight"))?;
                total_bytes += q.bytes();
                Some(q)
            } else {
                None
            };
            let (ffn_res_query, _) = upload_f32(&gm, &format!("{b}ffn_res_query.weight"))?;
            total_bytes += ffn_res_query.bytes();

            let wq = upload_matrix(&gm, &format!("{b}attn_q.weight"), pack_b)?;
            let wk = upload_matrix(&gm, &format!("{b}attn_k.weight"), pack_b)?;
            let wv = upload_matrix(&gm, &format!("{b}attn_v.weight"), pack_b)?;
            let wr = upload_matrix(&gm, &format!("{b}attn_rel.weight"), pack_b)?;
            let wgate = upload_matrix(&gm, &format!("{b}attn_gate.weight"), pack_b)?;
            let wo = upload_matrix(&gm, &format!("{b}attn_output.weight"), pack_b)?;
            let sink_proj = upload_bf16(&gm, &format!("{b}attn_sink_proj.weight"))?;
            total_bytes += wq.buf.bytes()
                + wk.buf.bytes()
                + wv.buf.bytes()
                + wr.buf.bytes()
                + wgate.buf.bytes()
                + wo.buf.bytes()
                + sink_proj.bytes();

            let (q_clip_scale, q_dims) = upload_f32(&gm, &format!("{b}attn_q_clip.weight"))?;
            let q_clip_per_head = q_dims.iter().product::<u64>() as usize >= meta.q_dim();
            let (r_clip_scale, r_dims) = upload_f32(&gm, &format!("{b}attn_rel_clip.weight"))?;
            let r_clip_per_head =
                r_dims.iter().product::<u64>() as usize >= meta.n_head * meta.d_rel;
            let (rel_proj_t, _) = upload_f32(&gm, &format!("{b}attn_rel_bias.weight"))?;
            total_bytes += q_clip_scale.bytes() + r_clip_scale.bytes() + rel_proj_t.bytes();

            let (k_sconv, _) = upload_f32(&gm, &format!("{b}attn_k_conv.weight"))?;
            let (v_sconv, _) = upload_f32(&gm, &format!("{b}attn_v_conv.weight"))?;
            let (attn_sconv, _) = upload_f32(&gm, &format!("{b}attn_post_conv.weight"))?;
            let (mlp_sconv, _) = upload_f32(&gm, &format!("{b}ffn_post_conv.weight"))?;
            total_bytes +=
                k_sconv.bytes() + v_sconv.bytes() + attn_sconv.bytes() + mlp_sconv.bytes();

            let (k_sconv_dyn, v_sconv_dyn) = if !is_swa {
                let kd = upload_bf16(&gm, &format!("{b}attn_k_conv_proj.weight"))?;
                let vd = upload_bf16(&gm, &format!("{b}attn_v_conv_proj.weight"))?;
                total_bytes += kd.bytes() + vd.bytes();
                (Some(kd), Some(vd))
            } else {
                (None, None)
            };

            let (loop_msg_query, controllers) = if meta.num_passes > 1
                && il >= meta.core_start
                && il < meta.core_end
            {
                let (mq, _) = upload_f32(&gm, &format!("{b}loop_msg_query.weight"))?;
                total_bytes += mq.bytes();
                let mods = ["q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl"];
                let mut ctrls = Vec::with_capacity(4);
                for m in mods {
                    let (dn, dt, _) = upload_raw(&gm, &format!("{b}loop_{m}_down.weight"))?;
                    let (gn, gt, _) = upload_raw(&gm, &format!("{b}loop_{m}_gain.weight"))?;
                    let (fg, ft, _) = upload_raw(&gm, &format!("{b}loop_{m}_forget.weight"))?;
                    let bf16 =
                        dt == QuantType::BF16 && gt == QuantType::BF16 && ft == QuantType::BF16;
                    if !bf16
                        && (dt != QuantType::F32 || gt != QuantType::F32 || ft != QuantType::F32)
                    {
                        return Err(invalid(format!(
                            "inkling2: unsupported loop ctrl types {dt:?}/{gt:?}/{ft:?}"
                        )));
                    }
                    total_bytes += dn.bytes() + gn.bytes() + fg.bytes();
                    ctrls.push(LoopCtrlWeights {
                        down: dn,
                        gain: gn,
                        forget: fg,
                        bf16,
                    });
                }
                let arr: [LoopCtrlWeights; 4] = ctrls.try_into().ok().unwrap();
                (Some(mq), Some(arr))
            } else {
                (None, None)
            };

            let (router_w, _) = upload_f32(&gm, &format!("{b}ffn_gate_inp.weight"))?;
            let (router_b, _) = upload_f32(&gm, &format!("{b}exp_probs_b.bias"))?;
            let (exp_gu, exp_dn) = if use_sparse {
                let (gu, gs, go, gn, gb) =
                    describe_sparse_matrix(&gm, &format!("{b}ffn_gate_up_exps.weight"))?;
                let (dn, ds, doff, dn_n, db) =
                    describe_sparse_matrix(&gm, &format!("{b}ffn_down_exps.weight"))?;
                sparse_specs.push((gn, gb));
                shard_layout.push((gs, go, gn, gb));
                sparse_specs.push((dn_n, db));
                shard_layout.push((ds, doff, dn_n, db));
                (gu, dn)
            } else {
                (
                    upload_matrix(&gm, &format!("{b}ffn_gate_up_exps.weight"), None)?,
                    upload_matrix(&gm, &format!("{b}ffn_down_exps.weight"), None)?,
                )
            };
            let (exp_gu_scale, exp_gu_scale_host) = if gm
                .find_tensor(&format!("{b}ffn_gate_up_exps.scale"))
                .is_some()
            {
                let name = format!("{b}ffn_gate_up_exps.scale");
                let h = read_f32_host(&gm, &name)?;
                let (s, _) = upload_f32(&gm, &name)?;
                total_bytes += s.bytes();
                (Some(s), h)
            } else {
                (None, vec![1.0f32; meta.n_experts])
            };
            let (exp_dn_scale, exp_dn_scale_host) =
                if gm.find_tensor(&format!("{b}ffn_down_exps.scale")).is_some() {
                    let name = format!("{b}ffn_down_exps.scale");
                    let h = read_f32_host(&gm, &name)?;
                    let (s, _) = upload_f32(&gm, &name)?;
                    total_bytes += s.bytes();
                    (Some(s), h)
                } else {
                    (None, vec![1.0f32; meta.n_experts])
                };
            total_bytes +=
                router_w.bytes() + router_b.bytes() + exp_gu.buf.bytes() + exp_dn.buf.bytes();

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
                q_clip_per_head,
                r_clip_scale,
                r_clip_per_head,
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
                proj: Inkling2LayerProj::Gguf(Box::new(Inkling2GgufLayerProj {
                    wq,
                    wk,
                    wv,
                    wr,
                    wgate,
                    wo,
                    exp_gu,
                    exp_gu_scale,
                    exp_gu_scale_host,
                    exp_dn,
                    exp_dn_scale,
                    exp_dn_scale_host,
                })),
            });
        }

        let (expert_cache, expert_source) = if use_sparse && !sparse_specs.is_empty() {
            let sc = talus_mem::SparseVmmExpertCache::open(expert_cfg.clone(), &sparse_specs)
                .map_err(invalid)?;
            let es =
                talus_mem::ShardedExpertSource::open(&shard_paths, shard_layout, expert_cfg.io)
                    .map_err(invalid)?;
            for (il, layer) in layers.iter_mut().enumerate() {
                if let Inkling2LayerProj::Gguf(ref mut gp) = layer.proj {
                    gp.exp_gu.sparse_ptr = sc.layer_base(2 * il) as usize;
                    gp.exp_dn.sparse_ptr = sc.layer_base(2 * il + 1) as usize;
                }
            }
            eprintln!(
                "inkling2: sparse VMM expert cache active (dense={:.1} MiB, {} expert layers, io={})",
                total_bytes as f64 / (1024.0 * 1024.0),
                sparse_specs.len(),
                expert_cfg.io.as_str()
            );
            (Some(sc), Some(talus_mem::AnyExpertSource::Sharded(es)))
        } else {
            (None, None)
        };
        unsafe {
            let _ = hip_sys::hipDeviceSynchronize();
        }
        Ok((
            Self {
                meta,
                vocab: Inkling2VocabWeights::Gguf { token_embd, output },
                token_embd_norm,
                output_norm,
                output_res_query,
                layers,
                total_bytes,
            },
            expert_cache,
            expert_source,
        ))
    }
}
