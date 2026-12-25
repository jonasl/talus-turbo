//! Generic, engine-agnostic DSpark Block-8 Recurrent Markov speculative drafter loader & runtime.
//!
//! Designed to be shared across all Talus engines (`inkling2`, and any future model carrying a
//! mainline llama.cpp `#32218` `general.architecture = "dflash"` drafter with
//! `dflash.has_markov_context = true`), reusing `talus-gguf` and `talus-hip::DevBuf` with zero
//! engine-specific `.so` coupling.
//!
//! Architecture (e.g. `dspark-Inkling-2-Mini-Q8_0.gguf`, 58 tensors):
//! - 3 transformer layers with dual context K/V (`attn_k_ctx`, `attn_v_ctx`, `ctx_mix`, `ctx_norm`),
//!   RoPE (`rope_theta = 1e6`), sliding window pattern (`[true, false, true]`, window `1025`).
//! - Target hidden-state taps at `dflash.target_layers` (e.g. `[5, 23, 41, 48]`).
//! - Block-8 Recurrent Markov head (`markov_ctx_mix`, `markov_ctx_norm`, `markov_w1`, `markov_w2`,
//!   `joint_proj`, `mask_embd`, `output_norm`, `token_embd_norm`) predicting up to `block_size - 1`
//!   chained draft tokens per round.

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::path::Path;
use std::sync::Mutex;

use hip_sys::{
    hipGraphDestroy, hipGraphExecDestroy, hipGraphExec_t, hipGraphInstantiate, hipGraphLaunch,
    hipGraph_t, hipMemcpy, hipMemcpyAsync, hipMemcpyDeviceToDevice, hipMemcpyDeviceToHost,
    hipMemcpyHostToDevice, hipMemsetAsync, hipStreamBeginCapture, hipStreamCaptureMode,
    hipStreamEndCapture, hipStreamSynchronize, hipStream_t,
};
use talus_core_api::{CoreError, QuantType, Result};
use talus_gguf::{GgufFile, GgufModel, GgufValue};
use talus_hip::DevBuf;
use talus_kernels::FfiKernelBackend;
use talus_kernels_sys::{tk_qtype, tk_stream, TK_OK};

use crate::inkling2::ffi::{check_tki, Tki};
use crate::inkling2::fv51::Fv51GlobalWeights;

/// Target model embedding + LM head binding borrowed by [`DSparkRuntime::draft_block`].
pub enum DSparkTargetVocab<'a> {
    Gguf {
        embed_ptr: *const c_void,
        embed_qtype: QuantType,
        lm_head_ptr: *const c_void,
        lm_head_qtype: QuantType,
    },
    Fv51 {
        fv: &'a Fv51GlobalWeights,
        x_rot_scratch: *mut c_void,
    },
}

fn invalid(reason: impl Into<String>) -> CoreError {
    CoreError::InvalidArgument {
        reason: reason.into(),
    }
}

/// Parsed metadata for a generic DSpark (`dflash` + `has_markov_context = true`) drafter GGUF.
#[derive(Debug, Clone)]
pub struct DSparkMeta {
    pub n_layers: usize,
    pub hidden: usize,
    pub inter: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub logit_softcap: f32,
    pub swa_window: usize,
    pub swa_pattern: Vec<bool>,
    pub target_layers: Vec<usize>,
    pub has_markov_context: bool,
    pub has_confidence_head: bool,
    pub sample_from_anchor: bool,
    pub vocab_size: usize,
    pub markov_rank: usize,
}

impl DSparkMeta {
    pub fn from_gguf(f: &GgufFile) -> Result<Self> {
        let arch = f
            .get_str("general.architecture")
            .ok_or_else(|| invalid("dspark GGUF missing general.architecture"))?;
        if arch != "dflash" {
            return Err(invalid(format!(
                "dspark GGUF expected general.architecture == \"dflash\", got {arch:?}"
            )));
        }
        let has_markov_context = f
            .get_metadata("dflash.has_markov_context")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);
        if !has_markov_context {
            return Err(invalid(
                "GGUF is a standard DFlash2 drafter (dflash.has_markov_context != true); use DFlashEngine",
            ));
        }

        let u = |k: &str, def: usize| f.get_u64(k).map(|v| v as usize).unwrap_or(def);
        let fl = |k: &str, def: f32| f.get_f64(k).map(|v| v as f32).unwrap_or(def);

        let n_layers = u("dflash.block_count", 3);
        let hidden = u("dflash.embedding_length", 2304);
        let inter = u("dflash.feed_forward_length", 9216);
        let n_head = u("dflash.attention.head_count", 24);
        let n_kv = u("dflash.attention.head_count_kv", 8);
        let head_dim = u("dflash.attention.key_length", 128);
        let block_size = u("dflash.block_size", 8);
        let rope_theta = fl("dflash.rope.freq_base", 1_000_000.0);
        let rms_eps = fl("dflash.attention.layer_norm_rms_epsilon", 1e-6);
        let logit_softcap = fl("dflash.final_logit_softcapping", 30.0);
        let swa_window = u("dflash.attention.sliding_window", 1025);
        let has_confidence_head = f
            .get_metadata("dflash.has_confidence_head")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);
        let sample_from_anchor = f
            .get_metadata("dflash.sample_from_anchor")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);

        let swa_pattern: Vec<bool> = f
            .get_metadata("dflash.attention.sliding_window_pattern")
            .and_then(GgufValue::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_bool().unwrap_or(v.as_i64().unwrap_or(0) != 0))
                    .collect()
            })
            .unwrap_or_else(|| vec![true, false, true]);

        let target_layers: Vec<usize> = f
            .get_metadata("dflash.target_layers")
            .and_then(GgufValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().or_else(|| v.as_i64().map(|x| x as u64)))
                    .map(|x| x as usize)
                    .collect()
            })
            .unwrap_or_else(|| vec![5, 23, 41, 48]);

        let (markov_rank, vocab_size) = f
            .find_tensor("markov_w1.weight")
            .map(|t| (t.dims[0] as usize, t.dims[1] as usize))
            .unwrap_or((256, 200_058));

        Ok(Self {
            n_layers,
            hidden,
            inter,
            n_head,
            n_kv,
            head_dim,
            block_size,
            rope_theta,
            rms_eps,
            logit_softcap,
            swa_window,
            swa_pattern,
            target_layers,
            has_markov_context,
            has_confidence_head,
            sample_from_anchor,
            vocab_size,
            markov_rank,
        })
    }
}

/// Returns `true` if `path` is a mainline DSpark drafter GGUF
/// (`general.architecture == "dflash"` and `dflash.has_markov_context == true`).
pub fn is_dspark_gguf(path: &Path) -> bool {
    match GgufFile::open_header(path, None) {
        Ok(f) => DSparkMeta::from_gguf(&f).is_ok(),
        Err(_) => false,
    }
}

/// Validates and opens a DSpark GGUF model, returning its parsed [`DSparkMeta`] and tensor count.
pub fn open_dspark_meta(path: &Path) -> Result<(DSparkMeta, usize)> {
    let gm = GgufModel::open(path)?;
    let meta = DSparkMeta::from_gguf(gm.meta_shard())?;
    Ok((meta, gm.tensor_count()))
}

/// Device-resident quantized or dense weight tensor for [`DSparkWeights`].
pub struct DSparkTensor {
    pub buf: DevBuf,
    pub qtype: QuantType,
    pub dims: Vec<u64>,
}

/// One DSpark transformer layer (dual context K/V + SwiGLU FFN).
pub struct DSparkLayerWeights {
    pub attn_norm: DSparkTensor,
    pub attn_q: DSparkTensor,
    pub attn_k: DSparkTensor,
    pub attn_v: DSparkTensor,
    pub attn_k_ctx: DSparkTensor,
    pub attn_v_ctx: DSparkTensor,
    pub attn_output: DSparkTensor,
    pub attn_q_norm: DSparkTensor,
    pub attn_k_norm: DSparkTensor,
    pub attn_k_ctx_norm: DSparkTensor,
    pub ctx_mix: DSparkTensor,
    pub ctx_norm: DSparkTensor,
    pub ffn_norm: DSparkTensor,
    pub ffn_gate: DSparkTensor,
    pub ffn_up: DSparkTensor,
    pub ffn_down: DSparkTensor,
}

/// Generic GPU-resident DSpark Block-8 Recurrent Markov drafter weights.
pub struct DSparkWeights {
    pub meta: DSparkMeta,
    pub layers: Vec<DSparkLayerWeights>,
    pub markov_ctx_mix: DSparkTensor,
    pub markov_ctx_norm: DSparkTensor,
    pub markov_w1: DSparkTensor,
    pub markov_w2: DSparkTensor,
    pub markov_w2_bias: DSparkTensor,
    pub joint_proj_w: DSparkTensor,
    pub joint_proj_b: DSparkTensor,
    pub mask_embd: DSparkTensor,
    pub output_norm: DSparkTensor,
    pub token_embd_norm: DSparkTensor,
    pub total_bytes: usize,
}

fn upload_dspark_tensor(gm: &GgufModel, name: &str) -> Result<DSparkTensor> {
    let (ti, loc) = gm
        .find_tensor(name)
        .ok_or_else(|| invalid(format!("dspark GGUF missing tensor {name}")))?;
    let raw = gm.shards()[loc.shard_idx].tensor_bytes(name)?;
    let buf = DevBuf::alloc(raw.len())?;
    let err = unsafe {
        hip_sys::hipMemcpy(
            buf.as_mut_ptr(),
            raw.as_ptr() as *const std::ffi::c_void,
            raw.len(),
            hip_sys::hipMemcpyHostToDevice,
        )
    };
    if !err.is_success() {
        return Err(CoreError::HipError {
            code: err.code(),
            message: format!(
                "dspark hipMemcpy H2D {name}: {}",
                hip_sys::error_string(err)
            ),
        });
    }
    Ok(DSparkTensor {
        buf,
        qtype: ti.qtype,
        dims: ti.dims[..ti.n_dims as usize].to_vec(),
    })
}

impl DSparkWeights {
    /// Load all tensors of a mainline DSpark drafter GGUF directly onto GPU memory.
    pub fn load(path: &Path) -> Result<Self> {
        let gm = GgufModel::open(path)?;
        let meta = DSparkMeta::from_gguf(gm.meta_shard())?;
        let mut total_bytes = 0usize;
        let mut load = |name: &str| -> Result<DSparkTensor> {
            let t = upload_dspark_tensor(&gm, name)?;
            total_bytes += t.buf.bytes();
            Ok(t)
        };
        let mut layers = Vec::with_capacity(meta.n_layers);
        for il in 0..meta.n_layers {
            let b = format!("blk.{il}.");
            layers.push(DSparkLayerWeights {
                attn_norm: load(&format!("{b}attn_norm.weight"))?,
                attn_q: load(&format!("{b}attn_q.weight"))?,
                attn_k: load(&format!("{b}attn_k.weight"))?,
                attn_v: load(&format!("{b}attn_v.weight"))?,
                attn_k_ctx: load(&format!("{b}attn_k_ctx.weight"))?,
                attn_v_ctx: load(&format!("{b}attn_v_ctx.weight"))?,
                attn_output: load(&format!("{b}attn_output.weight"))?,
                attn_q_norm: load(&format!("{b}attn_q_norm.weight"))?,
                attn_k_norm: load(&format!("{b}attn_k_norm.weight"))?,
                attn_k_ctx_norm: load(&format!("{b}attn_k_ctx_norm.weight"))?,
                ctx_mix: load(&format!("{b}ctx_mix.weight"))?,
                ctx_norm: load(&format!("{b}ctx_norm.weight"))?,
                ffn_norm: load(&format!("{b}ffn_norm.weight"))?,
                ffn_gate: load(&format!("{b}ffn_gate.weight"))?,
                ffn_up: load(&format!("{b}ffn_up.weight"))?,
                ffn_down: load(&format!("{b}ffn_down.weight"))?,
            });
        }
        let markov_ctx_mix = load("markov_ctx_mix.weight")?;
        let markov_ctx_norm = load("markov_ctx_norm.weight")?;
        let markov_w1 = load("markov_w1.weight")?;
        let markov_w2 = load("markov_w2.weight")?;
        let markov_w2_bias = load("markov_w2.bias")?;
        let joint_proj_w = load("joint_proj.weight")?;
        let joint_proj_b = load("joint_proj.bias")?;
        let mask_embd = load("mask_embd.weight")?;
        let output_norm = load("output_norm.weight")?;
        let token_embd_norm = load("token_embd_norm.weight")?;
        Ok(Self {
            meta,
            layers,
            markov_ctx_mix,
            markov_ctx_norm,
            markov_w1,
            markov_w2,
            markov_w2_bias,
            joint_proj_w,
            joint_proj_b,
            mask_embd,
            output_norm,
            token_embd_norm,
            total_bytes,
        })
    }
}

const DSPARK_K_CAND: usize = 256;
const DSPARK_FRNN_CAP: usize = 32;

fn dspark_tk_qtype(q: QuantType) -> Result<tk_qtype> {
    match q {
        QuantType::Q8_0 => Ok(tk_qtype::TK_QTYPE_Q8_0),
        QuantType::Q4_K => Ok(tk_qtype::TK_QTYPE_Q4_K),
        QuantType::Q5_K => Ok(tk_qtype::TK_QTYPE_Q5_K),
        QuantType::Q6_K => Ok(tk_qtype::TK_QTYPE_Q6_K),
        QuantType::Q4_0 => Ok(tk_qtype::TK_QTYPE_Q4_0),
        other => Err(invalid(format!("dspark unsupported mmvq qtype {other:?}"))),
    }
}

fn hip_ok(err: hip_sys::hipError_t, what: &str) -> Result<()> {
    if err.is_success() {
        Ok(())
    } else {
        Err(CoreError::HipError {
            code: err.code(),
            message: format!("dspark {what}: {}", hip_sys::error_string(err)),
        })
    }
}

/// Per-slot DSpark context KV caches (FP16) and recurrent Markov context ring (`f_rnn`).
struct DSparkSlotState {
    ctx_k: Vec<DevBuf>, // [n_layers] of [cap, n_kv * head_dim] f16
    ctx_v: Vec<DevBuf>,
    ctx_cap: Vec<usize>,
    f_rnn: DevBuf, // [DSPARK_FRNN_CAP, hidden] f32
    kv_bytes: usize,
}

impl DSparkSlotState {
    fn alloc(meta: &DSparkMeta, max_ctx: usize) -> Result<Self> {
        let kv_dim = meta.n_kv * meta.head_dim;
        let swa_cap = (meta.swa_window + 64).min(max_ctx.max(meta.swa_window + 64));
        let glob_cap = max_ctx.max(1024);
        let mut ctx_k = Vec::with_capacity(meta.n_layers);
        let mut ctx_v = Vec::with_capacity(meta.n_layers);
        let mut ctx_cap = Vec::with_capacity(meta.n_layers);
        let mut kv_bytes = 0usize;
        for il in 0..meta.n_layers {
            let is_swa = meta.swa_pattern.get(il).copied().unwrap_or(false);
            let cap = if is_swa { swa_cap } else { glob_cap };
            let bytes = cap * kv_dim * 2;
            let kb = DevBuf::alloc_zeroed(bytes)?;
            let vb = DevBuf::alloc_zeroed(bytes)?;
            kv_bytes += kb.bytes() + vb.bytes();
            ctx_k.push(kb);
            ctx_v.push(vb);
            ctx_cap.push(cap);
        }
        let f_rnn = DevBuf::alloc_zeroed(DSPARK_FRNN_CAP * meta.hidden * 4)?;
        kv_bytes += f_rnn.bytes();
        Ok(Self {
            ctx_k,
            ctx_v,
            ctx_cap,
            f_rnn,
            kv_bytes,
        })
    }

    fn reset(&self, stream: hipStream_t) -> Result<()> {
        unsafe {
            hip_ok(
                hipMemsetAsync(self.f_rnn.as_mut_ptr(), 0, self.f_rnn.bytes(), stream),
                "reset f_rnn",
            )?;
        }
        Ok(())
    }
}

/// Generic on-GPU DSpark Block-8 Recurrent Markov drafter runtime.
pub struct DSparkRuntime {
    pub weights: DSparkWeights,
    slots: Vec<DSparkSlotState>,
    max_ingest: usize,
    lm_head_vocab_ld: usize,
    // Shared scratch buffers
    ctx_tmp: DevBuf,     // [max_ingest, hidden] f32
    kc_tmp: DevBuf,      // [max_ingest, kv_dim] f32
    vc_tmp: DevBuf,      // [max_ingest, kv_dim] f32
    cur: DevBuf,         // [B, hidden] f32
    h: DevBuf,           // [B, hidden] f32
    q: DevBuf,           // [B, q_dim] f32
    k: DevBuf,           // [B, kv_dim] f32
    v: DevBuf,           // [B, kv_dim] f32
    attn_out: DevBuf,    // [B, q_dim] f32
    gate: DevBuf,        // [B, inter] f32
    up: DevBuf,          // [B, inter] f32
    act: DevBuf,         // [B, inter] f32
    proj: DevBuf,        // [B, hidden] f32
    q8_1: DevBuf,        // [max(16, B), max(inter, q_dim, hidden) / 32 * 36]
    base_logits: DevBuf, // [(B-1) * lm_head_vocab_ld] f32
    tmp_ids: DevBuf,     // [(B-1) * 2048] i32
    tmp_vals: DevBuf,    // [(B-1) * 2048] f32
    cand_ids: DevBuf,    // [(B-1) * K_CAND] i32
    cand_base: DevBuf,   // [(B-1) * K_CAND] f32
    rnn_state: DevBuf,   // [R] f32
    rnn_joint: DevBuf,   // [2*R + 2*hidden] f32
    rnn_proj: DevBuf,    // [3*R] f32
    rnn_lat: DevBuf,     // [R] f32
    pos_dev: DevBuf,     // [max(max_ingest, B)] i32
    anchor_dev: DevBuf,  // [1] i32 (immutable input to captured draft graph)
    prev_tok_dev: DevBuf,
    out_ids_dev: DevBuf,
    out_conf_dev: DevBuf,
    screen_i4: Mutex<Option<(DevBuf, DevBuf)>>, // lazy 220 MiB INT4 screening plane (w_i4, scales)
    draft_graphs: Mutex<HashMap<usize, usize>>, // slot -> hipGraphExec_t
    use_graphs: bool,
    pub total_bytes: usize,
}

impl Drop for DSparkRuntime {
    fn drop(&mut self) {
        if let Ok(mut map) = self.draft_graphs.lock() {
            for (_, raw) in map.drain() {
                if raw != 0 {
                    unsafe {
                        let _ = hipGraphExecDestroy(raw as hipGraphExec_t);
                    }
                }
            }
        }
    }
}

impl DSparkRuntime {
    pub fn open(
        path: &Path,
        n_slots: usize,
        max_ctx: usize,
        max_ingest: usize,
        lm_head_vocab_ld: usize,
    ) -> Result<Self> {
        let weights = DSparkWeights::load(path)?;
        let meta = &weights.meta;
        let b = meta.block_size.max(2);
        let n_dr = b - 1;
        let d = meta.hidden;
        let q_dim = meta.n_head * meta.head_dim;
        let kv_dim = meta.n_kv * meta.head_dim;
        let inter = meta.inter;
        let r = meta.markov_rank;
        let max_ing = max_ingest.max(b);
        let v_ld = lm_head_vocab_ld.max(meta.vocab_size);

        let mut slots = Vec::with_capacity(n_slots);
        let mut kv_total = 0usize;
        for _ in 0..n_slots {
            let st = DSparkSlotState::alloc(meta, max_ctx)?;
            kv_total += st.kv_bytes;
            slots.push(st);
        }

        let mut sc_bytes = 0usize;
        let mut mk = |bytes: usize| -> Result<DevBuf> {
            let buf = DevBuf::alloc(bytes.max(16))?;
            sc_bytes += buf.bytes();
            Ok(buf)
        };
        let q8_cols = b.max(16);
        let max_k = inter.max(q_dim).max(d);
        let q8_row = (max_k / 32) * 36;

        let ctx_tmp = mk(max_ing * d * 4)?;
        let kc_tmp = mk(max_ing * kv_dim * 4)?;
        let vc_tmp = mk(max_ing * kv_dim * 4)?;
        let cur = mk(b * d * 4)?;
        let h = mk(b * d * 4)?;
        let q = mk(b * q_dim * 4)?;
        let k = mk(b * kv_dim * 4)?;
        let v = mk(b * kv_dim * 4)?;
        let attn_out = mk(b * q_dim * 4)?;
        let gate = mk(b * inter * 4)?;
        let up = mk(b * inter * 4)?;
        let act = mk(b * inter * 4)?;
        let proj = mk(b * d * 4)?;
        let q8_1 = mk(q8_cols * q8_row)?;
        let base_logits = mk(n_dr * v_ld * 4)?;
        let tmp_ids = mk(n_dr * 2048 * 4)?;
        let tmp_vals = mk(n_dr * 2048 * 4)?;
        let cand_ids = mk(n_dr * DSPARK_K_CAND * 4)?;
        let cand_base = mk(n_dr * DSPARK_K_CAND * 4)?;
        let rnn_state = mk(r * 4)?;
        let rnn_joint = mk((2 * r + 2 * d) * 4)?;
        let rnn_proj = mk(3 * r * 4)?;
        let rnn_lat = mk(r * 4)?;
        let pos_dev = mk(max_ing * 4)?;
        let anchor_dev = mk(4)?;
        let prev_tok_dev = mk(4)?;
        let out_ids_dev = mk(n_dr * 4)?;
        let out_conf_dev = mk(n_dr * 4)?;
        let total_bytes = weights.total_bytes + kv_total + sc_bytes;
        let use_graphs = !std::env::var_os("TALUS_INKLING2_GRAPH")
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"));

        Ok(Self {
            total_bytes,
            ctx_tmp,
            kc_tmp,
            vc_tmp,
            cur,
            h,
            q,
            k,
            v,
            attn_out,
            gate,
            up,
            act,
            proj,
            q8_1,
            base_logits,
            tmp_ids,
            tmp_vals,
            cand_ids,
            cand_base,
            rnn_state,
            rnn_joint,
            rnn_proj,
            rnn_lat,
            pos_dev,
            anchor_dev,
            prev_tok_dev,
            out_ids_dev,
            out_conf_dev,
            screen_i4: Mutex::new(None),
            draft_graphs: Mutex::new(HashMap::new()),
            use_graphs,
            weights,
            slots,
            max_ingest: max_ing,
            lm_head_vocab_ld: v_ld,
        })
    }

    /// Total device memory owned by the drafter, including the optional lazy
    /// INT4 screening plane.  `total_bytes` covers the allocations made at open;
    /// the screening plane is allocated on first use and is added when present.
    pub fn footprint_bytes(&self) -> usize {
        let screen_bytes = self
            .screen_i4
            .lock()
            .ok()
            .and_then(|guard| {
                guard
                    .as_ref()
                    .map(|(weights, scales)| weights.bytes() + scales.bytes())
            })
            .unwrap_or(0);
        self.total_bytes.saturating_add(screen_bytes)
    }

    pub fn swap_slots(&mut self, a: usize, b: usize) {
        if a != b && a < self.slots.len() && b < self.slots.len() {
            self.slots.swap(a, b);
        }
    }

    pub fn reset_slot(&self, slot: usize, stream: hipStream_t) -> Result<()> {
        if let Some(st) = self.slots.get(slot) {
            st.reset(stream)?;
        }
        Ok(())
    }

    fn project_q8_rows(
        &self,
        backend: &FfiKernelBackend,
        w: &DSparkTensor,
        x_f32: *const f32,
        y_f32: *mut f32,
        n_in: usize,
        n_out: usize,
        n_tok: usize,
        stream: hipStream_t,
    ) -> Result<()> {
        let tk = backend.lib();
        let ctx = backend.raw_ctx();
        let qt = dspark_tk_qtype(w.qtype)?;
        let mut off = 0usize;
        while off < n_tok {
            let chunk = (n_tok - off).min(16);
            unsafe {
                let rc = (tk.tk_quantize_q8_1)(
                    ctx,
                    x_f32.add(off * n_in),
                    self.q8_1.as_mut_ptr(),
                    n_in as i32,
                    chunk as i32,
                    stream as tk_stream,
                );
                if rc != TK_OK {
                    return Err(invalid(format!("dspark tk_quantize_q8_1 failed: {rc}")));
                }
                let rc = (tk.tk_mmvq)(
                    ctx,
                    qt,
                    w.buf.as_ptr(),
                    self.q8_1.as_ptr(),
                    y_f32.add(off * n_out),
                    n_in as i32,
                    n_out as i32,
                    chunk as i32,
                    stream as tk_stream,
                );
                if rc != TK_OK {
                    return Err(invalid(format!("dspark tk_mmvq failed: {rc}")));
                }
            }
            off += chunk;
        }
        Ok(())
    }

    /// Ingest `n_tok` target hidden-state taps `[4][n_tok, hidden]` at `positions[0..n_tok]`
    /// into slot `slot`'s DSpark context KV caches and Markov `f_rnn` ring.
    pub fn ingest_taps(
        &self,
        slot: usize,
        taps: [*const f32; 4],
        positions: &[i32],
        tki: &Tki,
        backend: &FfiKernelBackend,
        stream: hipStream_t,
    ) -> Result<()> {
        let n_tok = positions.len();
        if n_tok == 0 || slot >= self.slots.len() {
            return Ok(());
        }
        let meta = &self.weights.meta;
        let d = meta.hidden;
        let kv_dim = meta.n_kv * meta.head_dim;
        let st = &self.slots[slot];

        let mut base = 0usize;
        while base < n_tok {
            let m = (n_tok - base).min(self.max_ingest);
            let pos_slice = &positions[base..base + m];
            unsafe {
                hip_ok(
                    hipMemcpy(
                        self.pos_dev.as_mut_ptr(),
                        pos_slice.as_ptr() as *const c_void,
                        m * 4,
                        hipMemcpyHostToDevice,
                    ),
                    "ingest pos H2D",
                )?;
            }
            let t0 = unsafe { taps[0].add(base * d) };
            let t1 = unsafe { taps[1].add(base * d) };
            let t2 = unsafe { taps[2].add(base * d) };
            let t3 = unsafe { taps[3].add(base * d) };

            for il in 0..meta.n_layers {
                let lw = &self.weights.layers[il];
                let is_swa = meta.swa_pattern.get(il).copied().unwrap_or(false) as c_int;
                unsafe {
                    check_tki(
                        (tki.tki_dspark_mix_taps)(
                            t0,
                            t1,
                            t2,
                            t3,
                            lw.ctx_mix.buf.as_ptr() as *const f32,
                            lw.ctx_norm.buf.as_ptr() as *const f32,
                            self.ctx_tmp.as_mut_ptr() as *mut f32,
                            std::ptr::null(),
                            0,
                            m as c_int,
                            d as c_int,
                            meta.rms_eps,
                            stream as *mut c_void,
                        ),
                        "tki_dspark_mix_taps",
                    )?;
                }
                self.project_q8_rows(
                    backend,
                    &lw.attn_k_ctx,
                    self.ctx_tmp.as_ptr() as *const f32,
                    self.kc_tmp.as_mut_ptr() as *mut f32,
                    d,
                    kv_dim,
                    m,
                    stream,
                )?;
                self.project_q8_rows(
                    backend,
                    &lw.attn_v_ctx,
                    self.ctx_tmp.as_ptr() as *const f32,
                    self.vc_tmp.as_mut_ptr() as *mut f32,
                    d,
                    kv_dim,
                    m,
                    stream,
                )?;
                unsafe {
                    check_tki(
                        (tki.tki_dspark_rmsnorm_rope)(
                            self.kc_tmp.as_mut_ptr() as *mut f32,
                            lw.attn_k_ctx_norm.buf.as_ptr() as *const f32,
                            self.pos_dev.as_ptr() as *const i32,
                            meta.rope_theta,
                            meta.rms_eps,
                            m as c_int,
                            meta.n_kv as c_int,
                            meta.head_dim as c_int,
                            stream as *mut c_void,
                        ),
                        "tki_dspark_rmsnorm_rope(kc)",
                    )?;
                    check_tki(
                        (tki.tki_dspark_kv_store_f16)(
                            self.kc_tmp.as_ptr() as *const f32,
                            self.vc_tmp.as_ptr() as *const f32,
                            st.ctx_k[il].as_mut_ptr(),
                            st.ctx_v[il].as_mut_ptr(),
                            self.pos_dev.as_ptr() as *const i32,
                            m as c_int,
                            meta.n_kv as c_int,
                            meta.head_dim as c_int,
                            st.ctx_cap[il] as c_int,
                            is_swa,
                            stream as *mut c_void,
                        ),
                        "tki_dspark_kv_store_f16",
                    )?;
                }
            }
            unsafe {
                check_tki(
                    (tki.tki_dspark_mix_taps)(
                        t0,
                        t1,
                        t2,
                        t3,
                        self.weights.markov_ctx_mix.buf.as_ptr() as *const f32,
                        self.weights.markov_ctx_norm.buf.as_ptr() as *const f32,
                        st.f_rnn.as_mut_ptr() as *mut f32,
                        self.pos_dev.as_ptr() as *const i32,
                        DSPARK_FRNN_CAP as c_int,
                        m as c_int,
                        d as c_int,
                        meta.rms_eps,
                        stream as *mut c_void,
                    ),
                    "tki_dspark_mix_taps(f_rnn)",
                )?;
            }
            base += m;
        }
        Ok(())
    }

    /// Draft `block_size - 1` (e.g. 7) speculative tokens from `anchor_tok` at context position
    /// `apos` using the 3-layer dual-context transformer + Recurrent Markov head.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &self,
        slot: usize,
        anchor_tok: i32,
        apos: usize,
        target_vocab: DSparkTargetVocab<'_>,
        tki: &Tki,
        backend: &FfiKernelBackend,
        stream: hipStream_t,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        let meta = &self.weights.meta;
        let b = meta.block_size;
        let n_dr = b - 1;
        let d = meta.hidden;
        let q_dim = meta.n_head * meta.head_dim;
        let kv_dim = meta.n_kv * meta.head_dim;
        let inter = meta.inter;
        let r = meta.markov_rank;
        let st = &self.slots[slot];
        let tk = backend.lib();
        let ctx = backend.raw_ctx();

        let rms_copy = |src: *const f32, dst: *mut f32, w: *const f32, rows: usize| -> Result<()> {
            unsafe {
                if src as *const c_void != dst as *const c_void {
                    hip_ok(
                        hipMemcpyAsync(
                            dst as *mut c_void,
                            src as *const c_void,
                            rows * d * 4,
                            hipMemcpyDeviceToDevice,
                            stream,
                        ),
                        "dspark rms copy",
                    )?;
                }
                let rc = (tk.tk_rms_norm)(
                    ctx,
                    dst,
                    w,
                    rows as i64,
                    d as i64,
                    meta.rms_eps,
                    stream as tk_stream,
                );
                if rc != TK_OK {
                    return Err(invalid(format!("dspark tk_rms_norm failed: {rc}")));
                }
            }
            Ok(())
        };

        let quant_b = |x_f32: *const f32, n_in: usize, ncols: usize| -> Result<()> {
            unsafe {
                let rc = (tk.tk_quantize_q8_1)(
                    ctx,
                    x_f32,
                    self.q8_1.as_mut_ptr(),
                    n_in as i32,
                    ncols as i32,
                    stream as tk_stream,
                );
                if rc != TK_OK {
                    return Err(invalid(format!("dspark tk_quantize_q8_1 failed: {rc}")));
                }
            }
            Ok(())
        };

        let mmvq_b = |qt: QuantType,
                      w_ptr: *const c_void,
                      y_f32: *mut f32,
                      n_in: usize,
                      n_out: usize,
                      ncols: usize|
         -> Result<()> {
            unsafe {
                let rc = (tk.tk_mmvq)(
                    ctx,
                    dspark_tk_qtype(qt)?,
                    w_ptr,
                    self.q8_1.as_ptr(),
                    y_f32,
                    n_in as i32,
                    n_out as i32,
                    ncols as i32,
                    stream as tk_stream,
                );
                if rc != TK_OK {
                    return Err(invalid(format!("dspark tk_mmvq failed: {rc}")));
                }
            }
            Ok(())
        };

        // Opt-in compact 220 MiB INT4 screening plane (TALUS_DSPARK_SCREEN_I4=1) for Q8_0 GGUF.
        let use_screen_i4 = std::env::var_os("TALUS_DSPARK_SCREEN_I4")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let screen_ptrs: Option<(*const u8, *const f32)> = match target_vocab {
            DSparkTargetVocab::Gguf {
                lm_head_ptr,
                lm_head_qtype,
                ..
            } if use_screen_i4 && lm_head_qtype == QuantType::Q8_0 && d <= 2304 && n_dr <= 7 => {
                let mut guard = self.screen_i4.lock().ok();
                if let Some(ref mut opt) = guard {
                    if opt.is_none() {
                        if let (Ok(wi4), Ok(wsc)) = (
                            DevBuf::alloc(meta.vocab_size * (d / 2)),
                            DevBuf::alloc(meta.vocab_size * 4),
                        ) {
                            let ok = unsafe {
                                (tki.tki_dspark_build_screen_i4)(
                                    lm_head_ptr,
                                    wi4.as_mut_ptr() as *mut u8,
                                    wsc.as_mut_ptr() as *mut f32,
                                    meta.vocab_size as c_int,
                                    d as c_int,
                                    stream as *mut c_void,
                                ) == 0
                            };
                            if ok {
                                let _ = unsafe { hipStreamSynchronize(stream) };
                                **opt = Some((wi4, wsc));
                            }
                        }
                    }
                    opt.as_ref()
                        .map(|(wi4, wsc)| (wi4.as_ptr() as *const u8, wsc.as_ptr() as *const f32))
                } else {
                    None
                }
            }
            _ => None,
        };
        let fv51_include_tail = std::env::var_os("TALUS_FV51_DSPARK_TAIL")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

        // 0. Upload anchor token (4 B) + draft positions [apos..apos+B] (32 B) outside graph.
        let pos_host: Vec<i32> = (0..b).map(|i| (apos + i) as i32).collect();
        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    self.anchor_dev.as_mut_ptr(),
                    &anchor_tok as *const i32 as *const c_void,
                    4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "anchor tok H2D",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.pos_dev.as_mut_ptr(),
                    pos_host.as_ptr() as *const c_void,
                    b * 4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "draft pos H2D",
            )?;
        }

        let emit_body = || -> Result<()> {
            // 1. Embed anchor into cur[0] + token_embd_norm, fill cur[1..B-1] with mask_embd.
            unsafe {
                match target_vocab {
                    DSparkTargetVocab::Gguf { embed_ptr, .. } => {
                        let rc = (tk.tk_embed_q8_0)(
                            ctx,
                            embed_ptr,
                            self.anchor_dev.as_ptr() as *const i32,
                            self.cur.as_mut_ptr() as *mut f32,
                            d as i32,
                            1,
                            stream as tk_stream,
                        );
                        if rc != TK_OK {
                            return Err(invalid(format!("dspark tk_embed_q8_0 failed: {rc}")));
                        }
                    }
                    DSparkTargetVocab::Fv51 { fv, .. } => {
                        check_tki(
                            (tki.tki_fv51_embed)(
                                fv.ptr(fv.embed_tier_of_tok) as *const u8,
                                fv.ptr(fv.embed_row_of_tok) as *const u32,
                                fv.ptr(fv.embed_q4_q) as *const u8,
                                fv.ptr(fv.embed_q4_sc),
                                fv.ptr(fv.embed_q3_q) as *const u8,
                                fv.ptr(fv.embed_q3_sc),
                                fv.ptr(fv.embed_tail_p) as *const u8,
                                fv.ptr(fv.embed_tail_al),
                                fv.ptr(fv.embed_t0_w) as *const f32,
                                fv.ptr(fv.embed_sg) as *const f32,
                                fv.ptr(fv.embed_q9) as *const f32,
                                fv.vocab_lut_i8.as_ptr() as *const i8,
                                self.anchor_dev.as_ptr() as *const i32,
                                self.cur.as_mut_ptr() as *mut f32,
                                1,
                                meta.vocab_size as i32,
                                fv.embed_tail_r as i32,
                                stream as *mut c_void,
                            ),
                            "dspark fv51_embed",
                        )?;
                    }
                }
                rms_copy(
                    self.cur.as_ptr() as *const f32,
                    self.cur.as_mut_ptr() as *mut f32,
                    self.weights.token_embd_norm.buf.as_ptr() as *const f32,
                    1,
                )?;
                check_tki(
                    (tki.tki_dspark_fill_mask)(
                        self.weights.mask_embd.buf.as_ptr() as *const f32,
                        self.cur.as_mut_ptr() as *mut f32,
                        b as c_int,
                        d as c_int,
                        stream as *mut c_void,
                    ),
                    "tki_dspark_fill_mask",
                )?;
            }

            // 2. 3-layer Block-B non-causal transformer backbone.
            for il in 0..meta.n_layers {
                let lw = &self.weights.layers[il];
                let is_swa = meta.swa_pattern.get(il).copied().unwrap_or(false) as c_int;
                rms_copy(
                    self.cur.as_ptr() as *const f32,
                    self.h.as_mut_ptr() as *mut f32,
                    lw.attn_norm.buf.as_ptr() as *const f32,
                    b,
                )?;
                quant_b(self.h.as_ptr() as *const f32, d, b)?;
                mmvq_b(
                    lw.attn_q.qtype,
                    lw.attn_q.buf.as_ptr(),
                    self.q.as_mut_ptr() as *mut f32,
                    d,
                    q_dim,
                    b,
                )?;
                mmvq_b(
                    lw.attn_k.qtype,
                    lw.attn_k.buf.as_ptr(),
                    self.k.as_mut_ptr() as *mut f32,
                    d,
                    kv_dim,
                    b,
                )?;
                mmvq_b(
                    lw.attn_v.qtype,
                    lw.attn_v.buf.as_ptr(),
                    self.v.as_mut_ptr() as *mut f32,
                    d,
                    kv_dim,
                    b,
                )?;
                unsafe {
                    check_tki(
                        (tki.tki_dspark_rmsnorm_rope)(
                            self.q.as_mut_ptr() as *mut f32,
                            lw.attn_q_norm.buf.as_ptr() as *const f32,
                            self.pos_dev.as_ptr() as *const i32,
                            meta.rope_theta,
                            meta.rms_eps,
                            b as c_int,
                            meta.n_head as c_int,
                            meta.head_dim as c_int,
                            stream as *mut c_void,
                        ),
                        "dspark q rope",
                    )?;
                    check_tki(
                        (tki.tki_dspark_rmsnorm_rope)(
                            self.k.as_mut_ptr() as *mut f32,
                            lw.attn_k_norm.buf.as_ptr() as *const f32,
                            self.pos_dev.as_ptr() as *const i32,
                            meta.rope_theta,
                            meta.rms_eps,
                            b as c_int,
                            meta.n_kv as c_int,
                            meta.head_dim as c_int,
                            stream as *mut c_void,
                        ),
                        "dspark k rope",
                    )?;
                    check_tki(
                        (tki.tki_dspark_block_attn)(
                            self.q.as_ptr() as *const f32,
                            self.k.as_ptr() as *const f32,
                            self.v.as_ptr() as *const f32,
                            st.ctx_k[il].as_ptr(),
                            st.ctx_v[il].as_ptr(),
                            self.pos_dev.as_ptr() as *const i32,
                            is_swa,
                            meta.swa_window as c_int,
                            st.ctx_cap[il] as c_int,
                            b as c_int,
                            meta.n_head as c_int,
                            meta.n_kv as c_int,
                            meta.head_dim as c_int,
                            self.attn_out.as_mut_ptr() as *mut f32,
                            stream as *mut c_void,
                        ),
                        "tki_dspark_block_attn",
                    )?;
                }
                quant_b(self.attn_out.as_ptr() as *const f32, q_dim, b)?;
                mmvq_b(
                    lw.attn_output.qtype,
                    lw.attn_output.buf.as_ptr(),
                    self.proj.as_mut_ptr() as *mut f32,
                    q_dim,
                    d,
                    b,
                )?;
                unsafe {
                    check_tki(
                        (tki.tki_add)(
                            self.cur.as_ptr() as *const f32,
                            self.proj.as_ptr() as *const f32,
                            self.cur.as_mut_ptr() as *mut f32,
                            (b * d) as c_int,
                            stream as *mut c_void,
                        ),
                        "dspark attn add",
                    )?;
                }

                rms_copy(
                    self.cur.as_ptr() as *const f32,
                    self.h.as_mut_ptr() as *mut f32,
                    lw.ffn_norm.buf.as_ptr() as *const f32,
                    b,
                )?;
                quant_b(self.h.as_ptr() as *const f32, d, b)?;
                mmvq_b(
                    lw.ffn_gate.qtype,
                    lw.ffn_gate.buf.as_ptr(),
                    self.gate.as_mut_ptr() as *mut f32,
                    d,
                    inter,
                    b,
                )?;
                mmvq_b(
                    lw.ffn_up.qtype,
                    lw.ffn_up.buf.as_ptr(),
                    self.up.as_mut_ptr() as *mut f32,
                    d,
                    inter,
                    b,
                )?;
                unsafe {
                    check_tki(
                        (tki.tki_dspark_swiglu)(
                            self.gate.as_ptr() as *const f32,
                            self.up.as_ptr() as *const f32,
                            self.act.as_mut_ptr() as *mut f32,
                            (b * inter) as c_int,
                            stream as *mut c_void,
                        ),
                        "tki_dspark_swiglu",
                    )?;
                }
                quant_b(self.act.as_ptr() as *const f32, inter, b)?;
                mmvq_b(
                    lw.ffn_down.qtype,
                    lw.ffn_down.buf.as_ptr(),
                    self.proj.as_mut_ptr() as *mut f32,
                    inter,
                    d,
                    b,
                )?;
                unsafe {
                    check_tki(
                        (tki.tki_add)(
                            self.cur.as_ptr() as *const f32,
                            self.proj.as_ptr() as *const f32,
                            self.cur.as_mut_ptr() as *mut f32,
                            (b * d) as c_int,
                            stream as *mut c_void,
                        ),
                        "dspark ffn add",
                    )?;
                }
            }

            // 3. Final output_norm + compact INT4 screening (or Q8_0 lm_head fallback) + 2-stage Top-K.
            rms_copy(
                self.cur.as_ptr() as *const f32,
                self.cur.as_mut_ptr() as *mut f32,
                self.weights.output_norm.buf.as_ptr() as *const f32,
                b,
            )?;
            let hs1 = unsafe { (self.cur.as_ptr() as *const f32).add(d) };
            let screen_ld = match target_vocab {
                DSparkTargetVocab::Gguf {
                    lm_head_ptr,
                    lm_head_qtype,
                    ..
                } => {
                    if let Some((wi4_ptr, wsc_ptr)) = screen_ptrs {
                        unsafe {
                            check_tki(
                                (tki.tki_dspark_screen_i4)(
                                    wi4_ptr,
                                    wsc_ptr,
                                    hs1,
                                    self.base_logits.as_mut_ptr() as *mut f32,
                                    meta.vocab_size as c_int,
                                    d as c_int,
                                    n_dr as c_int,
                                    stream as *mut c_void,
                                ),
                                "tki_dspark_screen_i4",
                            )?;
                        }
                        meta.vocab_size
                    } else {
                        quant_b(hs1, d, n_dr)?;
                        mmvq_b(
                            lm_head_qtype,
                            lm_head_ptr,
                            self.base_logits.as_mut_ptr() as *mut f32,
                            d,
                            self.lm_head_vocab_ld,
                            n_dr,
                        )?;
                        self.lm_head_vocab_ld
                    }
                }
                DSparkTargetVocab::Fv51 { fv, x_rot_scratch } => {
                    let perm = fv.head_perm.as_ptr() as *const u32;
                    let logits = self.base_logits.as_mut_ptr() as *mut f32;
                    let v_u = meta.vocab_size as i32;
                    let v_p = self.lm_head_vocab_ld as i32;
                    let nr = n_dr as i32;
                    unsafe {
                        check_tki(
                            (tki.tki_fv51_r51_2304)(
                                hs1,
                                fv.ptr(fv.head_sg) as *const f32,
                                fv.ptr(fv.head_q9) as *const f32,
                                x_rot_scratch,
                                std::ptr::null(),
                                std::ptr::null_mut(),
                                nr,
                                stream as *mut c_void,
                            ),
                            "dspark fv51_r51_2304 head",
                        )?;
                        check_tki(
                            (tki.tki_fv51_lmhead_t0)(
                                fv.ptr(fv.head_t0_w),
                                hs1,
                                perm,
                                (fv.head_n4 + fv.head_n3 + fv.head_nt) as i32,
                                logits,
                                nr,
                                fv.head_n0 as i32,
                                v_u,
                                v_p,
                                stream as *mut c_void,
                            ),
                            "dspark fv51_lmhead_t0",
                        )?;
                        check_tki(
                            (tki.tki_fv51_nf4_g128)(
                                fv.ptr(fv.head_t1_pay),
                                fv.ptr(fv.head_t1_sc),
                                x_rot_scratch as *const c_void,
                                logits,
                                std::ptr::null(),
                                std::ptr::null(),
                                perm,
                                0,
                                nr,
                                d as i32,
                                fv.head_n4 as i32,
                                v_p,
                                stream as *mut c_void,
                            ),
                            "dspark fv51_lmhead_t1",
                        )?;
                        check_tki(
                            (tki.tki_fv51_nf3_g128)(
                                fv.ptr(fv.head_t2_pay),
                                fv.ptr(fv.head_t2_sc),
                                x_rot_scratch as *const c_void,
                                perm,
                                fv.head_n4 as i32,
                                logits,
                                nr,
                                d as i32,
                                fv.head_n3 as i32,
                                v_p,
                                stream as *mut c_void,
                            ),
                            "dspark fv51_lmhead_t2",
                        )?;
                        if fv51_include_tail {
                            check_tki(
                                (tki.tki_fv51_lmhead_t3_trellis)(
                                    fv.ptr(fv.head_t3_pay),
                                    fv.ptr(fv.head_t3_al),
                                    x_rot_scratch as *const c_void,
                                    fv.vocab_cb128k.as_ptr(),
                                    perm,
                                    (fv.head_n4 + fv.head_n3) as i32,
                                    logits,
                                    nr,
                                    fv.head_nt as i32,
                                    v_p,
                                    stream as *mut c_void,
                                ),
                                "dspark fv51_lmhead_t3",
                            )?;
                        } else {
                            check_tki(
                                (tki.tki_fv51_lmhead_t3_mask)(
                                    perm,
                                    (fv.head_n4 + fv.head_n3) as i32,
                                    logits,
                                    nr,
                                    fv.head_nt as i32,
                                    v_p,
                                    stream as *mut c_void,
                                ),
                                "dspark fv51_lmhead_t3_mask",
                            )?;
                        }
                    }
                    self.lm_head_vocab_ld
                }
            };
            unsafe {
                check_tki(
                    (tki.tki_dspark_top_cand)(
                        self.base_logits.as_ptr() as *const f32,
                        meta.vocab_size as c_int,
                        screen_ld as c_int,
                        n_dr as c_int,
                        DSPARK_K_CAND as c_int,
                        self.tmp_ids.as_mut_ptr() as *mut i32,
                        self.tmp_vals.as_mut_ptr() as *mut f32,
                        self.cand_ids.as_mut_ptr() as *mut i32,
                        self.cand_base.as_mut_ptr() as *mut f32,
                        stream as *mut c_void,
                    ),
                    "tki_dspark_top_cand",
                )?;
            }

            // 4. 7-step on-GPU Recurrent Markov head (zero host syncs between steps).
            unsafe {
                hip_ok(
                    hipMemsetAsync(self.rnn_state.as_mut_ptr(), 0, r * 4, stream),
                    "zero rnn_state",
                )?;
                hip_ok(
                    hipMemcpyAsync(
                        self.prev_tok_dev.as_mut_ptr(),
                        self.anchor_dev.as_ptr(),
                        4,
                        hipMemcpyDeviceToDevice,
                        stream,
                    ),
                    "anchor D2D",
                )?;
                for s in 0..n_dr {
                    let hs = (self.cur.as_ptr() as *const f32).add((s + 1) * d);
                    check_tki(
                        (tki.tki_dspark_markov_prep)(
                            self.prev_tok_dev.as_ptr() as *const i32,
                            self.rnn_state.as_ptr() as *const f32,
                            hs,
                            st.f_rnn.as_ptr() as *const f32,
                            self.pos_dev.as_ptr() as *const i32,
                            DSPARK_FRNN_CAP as c_int,
                            self.weights.markov_w1.buf.as_ptr() as *const u16,
                            self.rnn_joint.as_mut_ptr() as *mut f32,
                            r as c_int,
                            d as c_int,
                            stream as *mut c_void,
                        ),
                        "tki_dspark_markov_prep",
                    )?;
                    check_tki(
                        (tki.tki_dspark_bf16_matvec_bias)(
                            self.weights.joint_proj_w.buf.as_ptr() as *const u16,
                            self.weights.joint_proj_b.buf.as_ptr() as *const f32,
                            self.rnn_joint.as_ptr() as *const f32,
                            self.rnn_proj.as_mut_ptr() as *mut f32,
                            (2 * r + 2 * d) as c_int,
                            (3 * r) as c_int,
                            stream as *mut c_void,
                        ),
                        "tki_dspark_bf16_matvec_bias",
                    )?;
                    check_tki(
                        (tki.tki_dspark_markov_gru_upd)(
                            self.rnn_proj.as_ptr() as *const f32,
                            self.rnn_state.as_mut_ptr() as *mut f32,
                            self.rnn_lat.as_mut_ptr() as *mut f32,
                            r as c_int,
                            stream as *mut c_void,
                        ),
                        "tki_dspark_markov_gru_upd",
                    )?;
                    check_tki(
                        (tki.tki_dspark_markov_score_top1)(
                            self.weights.markov_w2.buf.as_ptr() as *const u16,
                            self.weights.markov_w2_bias.buf.as_ptr() as *const f32,
                            self.rnn_lat.as_ptr() as *const f32,
                            (self.cand_ids.as_ptr() as *const i32).add(s * DSPARK_K_CAND),
                            (self.cand_base.as_ptr() as *const f32).add(s * DSPARK_K_CAND),
                            DSPARK_K_CAND as c_int,
                            r as c_int,
                            meta.logit_softcap,
                            self.prev_tok_dev.as_mut_ptr() as *mut i32,
                            (self.out_ids_dev.as_mut_ptr() as *mut i32).add(s),
                            (self.out_conf_dev.as_mut_ptr() as *mut f32).add(s),
                            stream as *mut c_void,
                        ),
                        "tki_dspark_markov_score_top1",
                    )?;
                }
            }
            Ok(())
        };

        if self.use_graphs {
            let cached = self
                .draft_graphs
                .lock()
                .ok()
                .and_then(|g| g.get(&slot).copied());
            if let Some(raw_exec) = cached {
                unsafe {
                    hip_ok(
                        hipGraphLaunch(raw_exec as hipGraphExec_t, stream),
                        "hipGraphLaunch dspark",
                    )?;
                }
            } else {
                let mut graph: hipGraph_t = std::ptr::null_mut();
                let mut exec: hipGraphExec_t = std::ptr::null_mut();
                let began = unsafe {
                    hipStreamBeginCapture(
                        stream,
                        hipStreamCaptureMode::hipStreamCaptureModeThreadLocal,
                    )
                    .is_success()
                };
                if began {
                    let cap_res = emit_body();
                    let end_ok = unsafe { hipStreamEndCapture(stream, &mut graph).is_success() };
                    if cap_res.is_ok() && end_ok && !graph.is_null() {
                        let inst_ok = unsafe {
                            hipGraphInstantiate(
                                &mut exec,
                                graph,
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                0,
                            )
                            .is_success()
                        };
                        unsafe {
                            let _ = hipGraphDestroy(graph);
                        }
                        if inst_ok && !exec.is_null() {
                            if let Ok(mut map) = self.draft_graphs.lock() {
                                map.insert(slot, exec as usize);
                            }
                            unsafe {
                                hip_ok(
                                    hipGraphLaunch(exec, stream),
                                    "hipGraphLaunch dspark (first)",
                                )?;
                            }
                        } else {
                            emit_body()?;
                        }
                    } else {
                        if !graph.is_null() {
                            unsafe {
                                let _ = hipGraphDestroy(graph);
                            }
                        }
                        emit_body()?;
                    }
                } else {
                    emit_body()?;
                }
            }
        } else {
            emit_body()?;
        }

        unsafe {
            let mut ids = vec![0i32; n_dr];
            let mut confs = vec![0.0f32; n_dr];
            hip_ok(
                hipMemcpyAsync(
                    ids.as_mut_ptr() as *mut c_void,
                    self.out_ids_dev.as_ptr(),
                    n_dr * 4,
                    hipMemcpyDeviceToHost,
                    stream,
                ),
                "draft ids D2H",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    confs.as_mut_ptr() as *mut c_void,
                    self.out_conf_dev.as_ptr(),
                    n_dr * 4,
                    hipMemcpyDeviceToHost,
                    stream,
                ),
                "draft confs D2H",
            )?;
            hip_ok(hipStreamSynchronize(stream), "draft sync")?;
            Ok((ids, confs))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_inkling2_dspark_gguf_metadata_parses_when_present() {
        let p =
            Path::new("/home/jlo/hf/unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf");
        if !p.exists() {
            return;
        }
        assert!(is_dspark_gguf(p));
        let (meta, n_tensors) = open_dspark_meta(p).expect("open dspark meta");
        assert_eq!(meta.n_layers, 3);
        assert_eq!(meta.hidden, 2304);
        assert_eq!(meta.block_size, 8);
        assert_eq!(meta.markov_rank, 256);
        assert_eq!(meta.vocab_size, 200_058);
        assert_eq!(meta.target_layers, vec![5, 23, 41, 48]);
        assert_eq!(n_tensors, 58);
    }
}
