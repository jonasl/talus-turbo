//! Neutrino-2 native `FEAG3M01` (`eagle3_v2_nf4_g128_v2`) speculative drafter runtime.
//!
//! Loads `neutrino-2-draft-mac-v4.weights` (131 MiB NF4-g128, `rot_mode = "none"`, 3 layers,
//! sliding windows `[1024, 8192, 1024]`, 32,826-token shortlist matching `head.t1 + head.t0`)
//! into a single contiguous GPU `DevBuf` slab and executes the full K-step autoregressive draft
//! chain inside ONE captured HIP graph (zero host syncs between steps).

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use hip_sys::{
    hipError_t, hipGraphDestroy, hipGraphExecDestroy, hipGraphExec_t, hipGraphInstantiate,
    hipGraphLaunch, hipGraph_t, hipMemcpy, hipMemcpyAsync, hipMemcpyDeviceToDevice,
    hipMemcpyDeviceToHost, hipMemcpyHostToDevice, hipStreamBeginCapture, hipStreamCaptureMode,
    hipStreamEndCapture, hipStreamSynchronize, hipStream_t,
};
use serde_json::Value;
use talus_core_api::{CoreError, Result};
use talus_hip::DevBuf;
use talus_kernels::FfiKernelBackend;
use talus_spec::sampling::{draw_dist_sparse, make_dist_sparse, Mt19937_64, SampCfg};
use talus_spec::tree::SpecTree;
use talus_text::json_grammar::{mask_has, Matcher};

use crate::inkling2::ffi::{check_tki, Tki, TkiFeagSparseOut};
use crate::inkling2::fv51::Fv51GlobalWeights;

pub const FEAG3_MAGIC: &[u8; 8] = b"FEAG3M01";
pub const FEAG3_MAX_DRAFT_K: usize = 12;

/// Stochastic draft batch for lossless Leviathan rejection sampling (`temperature > 0`):
/// each step carries its drawn target token ID and its sparse sorted `(target_tok_id, q_prob)`
/// proposal distribution over the drafter's 32K shortlist (implicit `0.0` outside the shortlist).
pub struct SampledDraftBatch {
    pub ids: Vec<i32>,
    pub q_rows: Vec<Vec<(i32, f64)>>,
}

/// Stochastic speculative tree batch for lossless hybrid Leviathan + residual tree verification.
///
/// `q_rows[node]` holds `Some(q)` for each internal node whose primary child (first child in DFS
/// order) was sampled from `q`, and `None` for leaf nodes.
pub struct SampledDraftTree {
    pub tree: SpecTree,
    pub q_rows: Vec<Option<Vec<(i32, f64)>>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StepHeadMode {
    Top1,
    Top2,
    SoftcapOnly,
}

fn invalid(reason: impl Into<String>) -> CoreError {
    CoreError::InvalidArgument {
        reason: reason.into(),
    }
}

fn io_err(e: std::io::Error, ctx: &str) -> CoreError {
    CoreError::IoError {
        message: format!("feag3 {ctx}: {e}"),
    }
}

fn hip_ok(code: hipError_t, op: &str) -> Result<()> {
    if code.is_success() {
        Ok(())
    } else {
        Err(CoreError::HipError {
            code: code.code(),
            message: format!("feag3 HIP {op} failed: {}", hip_sys::error_string(code)),
        })
    }
}

#[derive(Debug, Clone)]
pub struct Feag3Entry {
    pub offset: u64,
    pub nbytes: u64,
    pub dtype: String,
    pub shape: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct Feag3Meta {
    pub hidden: usize,
    pub n_layers: usize,
    pub inter: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub shortlist_size: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub softcap: f32,
    pub layer_windows: Vec<usize>,
    pub target_layer_ids: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct Feag3Header {
    pub file_bytes: u64,
    pub format: String,
    pub meta: Feag3Meta,
    pub entries: HashMap<String, Feag3Entry>,
}

impl Feag3Header {
    pub fn require(&self, name: &str) -> Result<&Feag3Entry> {
        self.entries
            .get(name)
            .ok_or_else(|| invalid(format!("feag3 missing entry: {name}")))
    }
}

/// Returns `true` if `path` is a `FEAG3M01` `.weights` file or a directory containing one.
pub fn is_feag3_weights(path: &Path) -> bool {
    resolve_feag3_file(path).is_ok()
}

pub fn resolve_feag3_file(path: &Path) -> Result<PathBuf> {
    let check_magic = |p: &Path| -> bool {
        let Ok(mut f) = File::open(p) else {
            return false;
        };
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).is_ok() && &magic == FEAG3_MAGIC
    };
    if path.is_file() {
        return if check_magic(path) {
            Ok(path.to_path_buf())
        } else {
            Err(invalid(format!(
                "not a FEAG3M01 weights file: {}",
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
        if let Some(p) = matches.iter().find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains("v4"))
        }) {
            return Ok(p.clone());
        }
        if let Some(p) = matches.into_iter().next() {
            return Ok(p);
        }
    }
    Err(invalid(format!(
        "no FEAG3M01 .weights file found at {}",
        path.display()
    )))
}

pub fn parse_feag3_header(path: &Path) -> Result<Feag3Header> {
    let resolved = resolve_feag3_file(path)?;
    let mut f = File::open(&resolved).map_err(|e| io_err(e, "open"))?;
    let file_bytes = f.metadata().map_err(|e| io_err(e, "metadata"))?.len();
    if file_bytes < 16 {
        return Err(invalid("feag3 file too small"));
    }
    let mut prefix = [0u8; 16];
    f.read_exact(&mut prefix)
        .map_err(|e| io_err(e, "read prefix"))?;
    if &prefix[..8] != FEAG3_MAGIC {
        return Err(invalid("feag3 invalid magic (expected FEAG3M01)"));
    }
    let json_len = u64::from_le_bytes(prefix[8..16].try_into().unwrap());
    if json_len == 0 || json_len > file_bytes - 16 || json_len > 16 * 1024 * 1024 {
        return Err(invalid(format!("feag3 JSON len out of bounds: {json_len}")));
    }
    let mut jb = vec![0u8; json_len as usize];
    f.read_exact(&mut jb).map_err(|e| io_err(e, "read JSON"))?;
    let root: Value = serde_json::from_slice(&jb)
        .map_err(|e| invalid(format!("feag3 JSON parse failed: {e}")))?;

    let format = root
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let cfg = root
        .get("config")
        .ok_or_else(|| invalid("feag3 missing config"))?;
    let get_f = |k: &str, def: f64| -> f64 {
        cfg.get(k)
            .and_then(|v| v.as_f64().or_else(|| v.as_i64().map(|x| x as f64)))
            .unwrap_or(def)
    };

    let entries_arr = root
        .get("entries")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("feag3 missing entries"))?;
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
            return Err(invalid(format!("feag3 entry out of bounds: {name}")));
        }
        let shape = obj
            .get("shape")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default();
        entries.insert(
            name.to_string(),
            Feag3Entry {
                offset: off,
                nbytes: nb,
                dtype: dt.to_string(),
                shape,
            },
        );
    }

    let shortlist_size = entries
        .get("vocab_ids")
        .and_then(|e| e.shape.first().copied())
        .unwrap_or(32_826) as usize;
    let layer_windows = cfg
        .get("layer_windows")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_u64)
                .map(|v| v as usize)
                .collect()
        })
        .unwrap_or_else(|| vec![1024, 8192, 1024]);
    let target_layer_ids = cfg
        .get("target_layer_ids")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_u64)
                .map(|v| v as usize)
                .collect()
        })
        .unwrap_or_else(|| vec![17, 29, 41, 48]);

    let meta = Feag3Meta {
        hidden: get_f("hidden_size", 2304.0) as usize,
        n_layers: get_f("num_hidden_layers", 3.0) as usize,
        inter: get_f("intermediate_size", 9216.0) as usize,
        n_head: get_f("num_attention_heads", 24.0) as usize,
        n_kv: get_f("num_key_value_heads", 8.0) as usize,
        head_dim: get_f("head_dim", 128.0) as usize,
        vocab_size: get_f("vocab_size", 200_058.0) as usize,
        shortlist_size,
        rms_eps: get_f("rms_norm_eps", 1e-6) as f32,
        rope_theta: get_f("rope_theta", 1_000_000.0) as f32,
        softcap: get_f("final_logit_softcapping", 30.0) as f32,
        layer_windows,
        target_layer_ids,
    };

    Ok(Feag3Header {
        file_bytes,
        format,
        meta,
        entries,
    })
}

struct Feag3LayerOffs {
    dflare_norm: usize,
    in_norm: usize,
    post_norm: usize,
    q_norm: usize,
    k_norm: usize,
    k_norm_ctx: usize,
    q_pay: usize,
    q_sc: usize,
    k_pay: usize,
    k_sc: usize,
    v_pay: usize,
    v_sc: usize,
    k_ctx_pay: usize,
    k_ctx_sc: usize,
    v_ctx_pay: usize,
    v_ctx_sc: usize,
    o_pay: usize,
    o_sc: usize,
    gate_pay: usize,
    gate_sc: usize,
    up_pay: usize,
    up_sc: usize,
    down_pay: usize,
    down_sc: usize,
}

struct Feag3SlotState {
    ctx_k: Vec<DevBuf>,   // [n_layers] of [win_l, kv_dim] f16 ring
    ctx_v: Vec<DevBuf>,   // [n_layers] of [win_l, kv_dim] f16 ring
    in_feat_last: DevBuf, // [D] f32: fused input feature from last committed target token
}

struct SendGraphExec(hipGraphExec_t);
unsafe impl Send for SendGraphExec {}

pub struct Feag3Runtime {
    pub meta: Feag3Meta,
    pub draft_k: usize,
    slab: DevBuf,
    vocab_ids: usize,
    vocab_ids_host: Vec<i32>,
    tap_norm: [usize; 4],
    fuse_ch_weight: usize,
    step_bias: usize,
    gate_tgt: usize,
    gate_rec: usize,
    input_dflare_norm: usize,
    rec_norm: usize,
    out_norm: usize,
    layers: Vec<Feag3LayerOffs>,

    slots: Vec<Feag3SlotState>,

    // Shared scratch buffers (commit + draft)
    cf_bufs: [DevBuf; 3], // [max_t, D] f32
    x_f16: DevBuf,        // [max(max_t * D, inter)] f16
    commit_k: DevBuf,     // [max_t, kv_dim] f32
    commit_v: DevBuf,     // [max_t, kv_dim] f32
    commit_pos: DevBuf,   // [max_t] i32
    // Autoregressive draft step scratch (single token per step, K steps graphed!)
    tok_buf: DevBuf,          // [FEAG3_MAX_DRAFT_K + 1] i32
    conf_buf: DevBuf,         // [FEAG3_MAX_DRAFT_K] f32
    top2_tok_buf: DevBuf,     // [2] i32
    top2_conf_buf: DevBuf,    // [2] f32
    sparse_out_buf: DevBuf,   // TkiFeagSparseOut (1032 B)
    apos_dev: DevBuf,         // [1] i32
    step_pos_dev: DevBuf,     // [FEAG3_MAX_DRAFT_K] i32
    emb: DevBuf,              // [D] f32
    h: DevBuf,                // [D] f32
    h_saved: DevBuf,          // [D] f32 (root snapshot for tree branch 2)
    hn: DevBuf,               // [D] f32
    q: DevBuf,                // [q_dim] f32
    gate: DevBuf,             // [inter] f32
    up: DevBuf,               // [inter] f32
    draft_k_buf: Vec<DevBuf>, // [n_layers] of [FEAG3_MAX_DRAFT_K, kv_dim] f32
    draft_v_buf: Vec<DevBuf>, // [n_layers] of [FEAG3_MAX_DRAFT_K, kv_dim] f32
    logits: DevBuf,           // [shortlist_size] f32

    draft_graphs: Mutex<HashMap<(usize, usize), SendGraphExec>>,
    step_graphs: Mutex<HashMap<(usize, usize), SendGraphExec>>,
    step_graphs_greedy: Mutex<HashMap<(usize, usize), SendGraphExec>>,
    step_graphs_top2: Mutex<HashMap<(usize, usize), SendGraphExec>>,
    fixed_k: Option<usize>,
    samp_skip_thr: f64,
    samp_stop_thr: f64,
    ema_acc: Mutex<Vec<f32>>,
    use_graphs: bool,
    pub total_bytes: usize,
}

impl Drop for Feag3Runtime {
    fn drop(&mut self) {
        for map in [
            &self.draft_graphs,
            &self.step_graphs,
            &self.step_graphs_greedy,
            &self.step_graphs_top2,
        ] {
            if let Ok(mut gs) = map.lock() {
                for (_, SendGraphExec(exec)) in gs.drain() {
                    if !exec.is_null() {
                        unsafe {
                            let _ = hipGraphExecDestroy(exec);
                        }
                    }
                }
            }
        }
    }
}

impl Feag3Runtime {
    #[inline]
    fn ptr(&self, off: usize) -> *const c_void {
        unsafe { (self.slab.as_ptr() as *const u8).add(off) as *const c_void }
    }

    pub fn open(path: &Path, n_slots: usize, max_t: usize) -> Result<Self> {
        let resolved = resolve_feag3_file(path)?;
        let hdr = parse_feag3_header(&resolved)?;
        let meta = hdr.meta.clone();
        if meta.n_layers != 3 {
            return Err(invalid(format!(
                "feag3: expected 3 draft layers, got {}",
                meta.n_layers
            )));
        }

        // Upload entire entry span into one contiguous GPU slab (~137 MiB).
        let mut slab_start = u64::MAX;
        let mut slab_end = 0u64;
        for e in hdr.entries.values() {
            slab_start = slab_start.min(e.offset);
            slab_end = slab_end.max(e.offset + e.nbytes);
        }
        let slab_len = (slab_end - slab_start) as usize;
        let slab = DevBuf::alloc(slab_len)?;
        let mut raw = vec![0u8; slab_len];
        let mut f = File::open(&resolved).map_err(|e| io_err(e, "open"))?;
        f.seek(SeekFrom::Start(slab_start))
            .map_err(|e| io_err(e, "seek slab"))?;
        f.read_exact(&mut raw).map_err(|e| io_err(e, "read slab"))?;
        unsafe {
            hip_ok(
                hipMemcpy(
                    slab.as_mut_ptr(),
                    raw.as_ptr() as *const c_void,
                    slab_len,
                    hipMemcpyHostToDevice,
                ),
                "feag3 slab H2D",
            )?;
        }
        let off = |name: &str| -> Result<usize> {
            let e = hdr.require(name)?;
            Ok((e.offset - slab_start) as usize)
        };

        let vocab_ids_off = off("vocab_ids")?;
        let vocab_ids_bytes = &raw[vocab_ids_off..vocab_ids_off + meta.shortlist_size * 4];
        let vocab_ids_host: Vec<i32> = vocab_ids_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        drop(raw);

        let mut layers = Vec::with_capacity(3);
        for l in 0..3 {
            let p = format!("E{l}.");
            layers.push(Feag3LayerOffs {
                dflare_norm: off(&format!("{p}dflare_norm"))?,
                in_norm: off(&format!("{p}in_norm"))?,
                post_norm: off(&format!("{p}post_norm"))?,
                q_norm: off(&format!("{p}q_norm"))?,
                k_norm: off(&format!("{p}k_norm"))?,
                k_norm_ctx: off(&format!("{p}k_norm_ctx"))?,
                q_pay: off(&format!("{p}attn.q_proj.pay"))?,
                q_sc: off(&format!("{p}attn.q_proj.sc"))?,
                k_pay: off(&format!("{p}attn.k_proj.pay"))?,
                k_sc: off(&format!("{p}attn.k_proj.sc"))?,
                v_pay: off(&format!("{p}attn.v_proj.pay"))?,
                v_sc: off(&format!("{p}attn.v_proj.sc"))?,
                k_ctx_pay: off(&format!("{p}attn.k_proj_ctx.pay"))?,
                k_ctx_sc: off(&format!("{p}attn.k_proj_ctx.sc"))?,
                v_ctx_pay: off(&format!("{p}attn.v_proj_ctx.pay"))?,
                v_ctx_sc: off(&format!("{p}attn.v_proj_ctx.sc"))?,
                o_pay: off(&format!("{p}attn.o_proj.pay"))?,
                o_sc: off(&format!("{p}attn.o_proj.sc"))?,
                gate_pay: off(&format!("{p}mlp.gate_proj.pay"))?,
                gate_sc: off(&format!("{p}mlp.gate_proj.sc"))?,
                up_pay: off(&format!("{p}mlp.up_proj.pay"))?,
                up_sc: off(&format!("{p}mlp.up_proj.sc"))?,
                down_pay: off(&format!("{p}mlp.down_proj.pay"))?,
                down_sc: off(&format!("{p}mlp.down_proj.sc"))?,
            });
        }

        let d = meta.hidden;
        let q_dim = meta.n_head * meta.head_dim;
        let kv_dim = meta.n_kv * meta.head_dim;
        let inter = meta.inter;
        let mut total_bytes = slab.bytes();

        let mut slots = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            let mut ctx_k = Vec::with_capacity(3);
            let mut ctx_v = Vec::with_capacity(3);
            for l in 0..3 {
                let win = meta.layer_windows.get(l).copied().unwrap_or(1024);
                let kb = DevBuf::alloc_zeroed(win * kv_dim * 2)?;
                let vb = DevBuf::alloc_zeroed(win * kv_dim * 2)?;
                total_bytes += kb.bytes() + vb.bytes();
                ctx_k.push(kb);
                ctx_v.push(vb);
            }
            let in_feat_last = DevBuf::alloc_zeroed(d * 4)?;
            total_bytes += in_feat_last.bytes();
            slots.push(Feag3SlotState {
                ctx_k,
                ctx_v,
                in_feat_last,
            });
        }

        let mut mk = |bytes: usize| -> Result<DevBuf> {
            let b = DevBuf::alloc(bytes.max(64))?;
            total_bytes += b.bytes();
            Ok(b)
        };
        let cf_bufs = [mk(max_t * d * 4)?, mk(max_t * d * 4)?, mk(max_t * d * 4)?];
        let x_f16 = mk((max_t * d).max(q_dim).max(inter) * 2)?;
        let commit_k = mk(max_t * kv_dim * 4)?;
        let commit_v = mk(max_t * kv_dim * 4)?;
        let commit_pos = mk(max_t * 4)?;
        let mut draft_k_buf = Vec::with_capacity(3);
        let mut draft_v_buf = Vec::with_capacity(3);
        for _ in 0..3 {
            draft_k_buf.push(mk(FEAG3_MAX_DRAFT_K * kv_dim * 4)?);
            draft_v_buf.push(mk(FEAG3_MAX_DRAFT_K * kv_dim * 4)?);
        }

        let fixed_k = std::env::var("TALUS_FEAG_DRAFT_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|k| k.clamp(1, FEAG3_MAX_DRAFT_K));
        let draft_k = fixed_k.unwrap_or(6);
        let samp_skip_thr = std::env::var("TALUS_FEAG_SAMP_SKIP")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.62);
        let samp_stop_thr = std::env::var("TALUS_FEAG_SAMP_STOP")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.50);
        let use_graphs = !std::env::var_os("TALUS_INKLING2_GRAPH")
            .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"));

        Ok(Self {
            meta: meta.clone(),
            draft_k,
            slab,
            vocab_ids: vocab_ids_off,
            vocab_ids_host,
            tap_norm: [
                off("tap_norm.0")?,
                off("tap_norm.1")?,
                off("tap_norm.2")?,
                off("tap_norm.3")?,
            ],
            fuse_ch_weight: off("fuse_ch_weight")?,
            step_bias: off("step_bias")?,
            gate_tgt: off("gate_tgt")?,
            gate_rec: off("gate_rec")?,
            input_dflare_norm: off("input_dflare_norm")?,
            rec_norm: off("rec_norm")?,
            out_norm: off("norm.weight")?,
            layers,
            slots,
            cf_bufs,
            x_f16,
            commit_k,
            commit_v,
            commit_pos,
            tok_buf: mk((FEAG3_MAX_DRAFT_K + 1) * 4)?,
            conf_buf: mk(FEAG3_MAX_DRAFT_K * 4)?,
            top2_tok_buf: mk(2 * 4)?,
            top2_conf_buf: mk(2 * 4)?,
            sparse_out_buf: mk(std::mem::size_of::<TkiFeagSparseOut>())?,
            apos_dev: mk(4)?,
            step_pos_dev: mk(FEAG3_MAX_DRAFT_K * 4)?,
            emb: mk(d * 4)?,
            h: mk(d * 4)?,
            h_saved: mk(d * 4)?,
            hn: mk(d * 4)?,
            q: mk(q_dim * 4)?,
            gate: mk(inter * 4)?,
            up: mk(inter * 4)?,
            draft_k_buf,
            draft_v_buf,
            logits: mk(meta.shortlist_size * 4)?,
            draft_graphs: Mutex::new(HashMap::new()),
            step_graphs: Mutex::new(HashMap::new()),
            step_graphs_greedy: Mutex::new(HashMap::new()),
            step_graphs_top2: Mutex::new(HashMap::new()),
            fixed_k,
            samp_skip_thr,
            samp_stop_thr,
            ema_acc: Mutex::new(vec![0.70f32; n_slots]),
            use_graphs,
            total_bytes,
        })
    }

    pub fn swap_slots(&mut self, a: usize, b: usize) {
        if a == b || a >= self.slots.len() || b >= self.slots.len() {
            return;
        }
        self.slots.swap(a, b);
        if let Ok(mut ema) = self.ema_acc.lock() {
            if a < ema.len() && b < ema.len() {
                ema.swap(a, b);
            }
        }
        for map in [
            &self.draft_graphs,
            &self.step_graphs,
            &self.step_graphs_greedy,
            &self.step_graphs_top2,
        ] {
            if let Ok(mut gs) = map.lock() {
                let to_drop: Vec<(usize, usize)> = gs
                    .keys()
                    .copied()
                    .filter(|&(s, _)| s == a || s == b)
                    .collect();
                for k in to_drop {
                    if let Some(SendGraphExec(exec)) = gs.remove(&k) {
                        if !exec.is_null() {
                            unsafe {
                                let _ = hipGraphExecDestroy(exec);
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn block_size(&self) -> usize {
        self.draft_k + 1
    }

    /// Reset per-slot EMA acceptance rate to its neutral default on a fresh request.
    pub fn reset_slot(&self, slot: usize) {
        if let Ok(mut ema) = self.ema_acc.lock() {
            if let Some(v) = ema.get_mut(slot) {
                *v = 0.70;
            }
        }
    }

    /// Update per-slot EMA acceptance rate to adaptively select draft depth K in `{2, 4, 7}`.
    pub fn record_outcome(&self, slot: usize, accepted: usize, offered: usize) {
        if offered == 0 {
            return;
        }
        let rate = accepted as f32 / offered as f32;
        if let Ok(mut ema) = self.ema_acc.lock() {
            if let Some(v) = ema.get_mut(slot) {
                *v = 0.85 * *v + 0.15 * rate;
            }
        }
    }

    fn choose_k(&self, slot: usize) -> usize {
        if let Some(k) = self.fixed_k {
            return k;
        }
        let ema = self
            .ema_acc
            .lock()
            .ok()
            .and_then(|v| v.get(slot).copied())
            .unwrap_or(0.70);
        if ema >= 0.85 {
            10
        } else if ema >= 0.75 {
            8
        } else if ema >= 0.45 {
            6
        } else {
            3
        }
    }

    /// Commit `positions.len()` newly processed target tokens into slot's 3-layer sliding-window
    /// context KV caches and update `in_feat_last` for the last position.
    #[allow(clippy::too_many_arguments)]
    pub fn ingest_taps(
        &self,
        slot: usize,
        taps: [*const f32; 4],
        positions: &[i32],
        tki: &Tki,
        stream: hipStream_t,
    ) -> Result<()> {
        let n_tok = positions.len();
        if n_tok == 0 {
            return Ok(());
        }
        let d = self.meta.hidden;
        let kv_dim = self.meta.n_kv * self.meta.head_dim;
        let st = &self.slots[slot];

        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    self.commit_pos.as_mut_ptr(),
                    positions.as_ptr() as *const c_void,
                    n_tok * 4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "feag3 commit pos H2D",
            )?;
            check_tki(
                (tki.tki_feag_fuse_taps)(
                    taps[0],
                    taps[1],
                    taps[2],
                    taps[3],
                    self.ptr(self.tap_norm[0]) as *const f32,
                    self.ptr(self.tap_norm[1]) as *const f32,
                    self.ptr(self.tap_norm[2]) as *const f32,
                    self.ptr(self.tap_norm[3]) as *const f32,
                    self.ptr(self.fuse_ch_weight) as *const f32,
                    self.ptr(self.layers[0].dflare_norm) as *const f32,
                    self.ptr(self.layers[1].dflare_norm) as *const f32,
                    self.ptr(self.layers[2].dflare_norm) as *const f32,
                    self.ptr(self.input_dflare_norm) as *const f32,
                    self.cf_bufs[0].as_mut_ptr() as *mut f32,
                    self.cf_bufs[1].as_mut_ptr() as *mut f32,
                    self.cf_bufs[2].as_mut_ptr() as *mut f32,
                    st.in_feat_last.as_mut_ptr() as *mut f32,
                    n_tok as c_int,
                    d as c_int,
                    self.meta.rms_eps,
                    stream as *mut c_void,
                ),
                "feag_fuse_taps",
            )?;

            for l in 0..3 {
                let lw = &self.layers[l];
                let win = self.meta.layer_windows.get(l).copied().unwrap_or(1024);
                check_tki(
                    (tki.tki_f32_to_f16)(
                        self.cf_bufs[l].as_ptr() as *const f32,
                        self.x_f16.as_mut_ptr(),
                        (n_tok * d) as c_int,
                        stream as *mut c_void,
                    ),
                    "feag commit f32_to_f16",
                )?;
                check_tki(
                    (tki.tki_fv51_nf4_g128)(
                        self.ptr(lw.k_ctx_pay),
                        self.ptr(lw.k_ctx_sc),
                        self.x_f16.as_ptr(),
                        self.commit_k.as_mut_ptr() as *mut f32,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        n_tok as c_int,
                        d as c_int,
                        kv_dim as c_int,
                        kv_dim as c_int,
                        stream as *mut c_void,
                    ),
                    "feag k_ctx",
                )?;
                check_tki(
                    (tki.tki_fv51_nf4_g128)(
                        self.ptr(lw.v_ctx_pay),
                        self.ptr(lw.v_ctx_sc),
                        self.x_f16.as_ptr(),
                        self.commit_v.as_mut_ptr() as *mut f32,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        n_tok as c_int,
                        d as c_int,
                        kv_dim as c_int,
                        kv_dim as c_int,
                        stream as *mut c_void,
                    ),
                    "feag v_ctx",
                )?;
                check_tki(
                    (tki.tki_dspark_rmsnorm_rope)(
                        self.commit_k.as_mut_ptr() as *mut f32,
                        self.ptr(lw.k_norm_ctx) as *const f32,
                        self.commit_pos.as_ptr() as *const i32,
                        self.meta.rope_theta,
                        self.meta.rms_eps,
                        n_tok as c_int,
                        self.meta.n_kv as c_int,
                        self.meta.head_dim as c_int,
                        stream as *mut c_void,
                    ),
                    "feag k_ctx rope",
                )?;
                check_tki(
                    (tki.tki_dspark_kv_store_f16)(
                        self.commit_k.as_ptr() as *const f32,
                        self.commit_v.as_ptr() as *const f32,
                        st.ctx_k[l].as_mut_ptr(),
                        st.ctx_v[l].as_mut_ptr(),
                        self.commit_pos.as_ptr() as *const i32,
                        n_tok as c_int,
                        self.meta.n_kv as c_int,
                        self.meta.head_dim as c_int,
                        win as c_int,
                        1, // always ring buffer of size layer_windows[l]
                        stream as *mut c_void,
                    ),
                    "feag kv_store",
                )?;
            }
        }
        Ok(())
    }

    /// Emit one autoregressive FEAG3M01 step `s` into `stream` (fused kernels, zero D2D memcpys!).
    #[allow(clippy::too_many_arguments)]
    fn emit_draft_step(
        &self,
        slot: usize,
        s: usize,
        fv: &Fv51GlobalWeights,
        token_embd_norm: &DevBuf,
        tki: &Tki,
        _backend: &FfiKernelBackend,
        stream: hipStream_t,
        head_mode: StepHeadMode,
    ) -> Result<()> {
        let d = self.meta.hidden;
        let q_dim = self.meta.n_head * self.meta.head_dim;
        let kv_dim = self.meta.n_kv * self.meta.head_dim;
        let inter = self.meta.inter;
        let st = &self.slots[slot];

        unsafe {
            let tok_in_ptr = (self.tok_buf.as_ptr() as *const i32).add(s);
            let pos_ptr = (self.step_pos_dev.as_ptr() as *const i32).add(s);
            // 1. Target FV51 embed + fused in-place RMSNorm(token_embd_norm)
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
                    tok_in_ptr,
                    self.emb.as_mut_ptr() as *mut f32,
                    1,
                    self.meta.vocab_size as c_int,
                    fv.embed_tail_r as c_int,
                    stream as *mut c_void,
                ),
                "feag embed",
            )?;
            check_tki(
                (tki.tki_feag_rms_norm_out)(
                    self.emb.as_ptr() as *const f32,
                    token_embd_norm.as_ptr() as *const f32,
                    std::ptr::null_mut(),
                    self.emb.as_mut_ptr() as *mut f32,
                    d as c_int,
                    self.meta.rms_eps,
                    stream as *mut c_void,
                ),
                "feag embed rms",
            )?;
            // 2. Step input fusion (s==0: in_feat_last * gate_tgt; s>0: rms(h, rec_norm) * gate_rec)
            if s == 0 {
                check_tki(
                    (tki.tki_feag_step_input)(
                        self.emb.as_ptr() as *const f32,
                        st.in_feat_last.as_ptr() as *const f32,
                        std::ptr::null(),
                        self.ptr(self.gate_tgt) as *const f32,
                        self.ptr(self.step_bias) as *const f32,
                        self.h.as_mut_ptr() as *mut f32,
                        d as c_int,
                        self.meta.rms_eps,
                        stream as *mut c_void,
                    ),
                    "feag step_input s0",
                )?;
            } else {
                check_tki(
                    (tki.tki_feag_step_input)(
                        self.emb.as_ptr() as *const f32,
                        self.h.as_ptr() as *const f32,
                        self.ptr(self.rec_norm) as *const f32,
                        self.ptr(self.gate_rec) as *const f32,
                        self.ptr(self.step_bias) as *const f32,
                        self.h.as_mut_ptr() as *mut f32,
                        d as c_int,
                        self.meta.rms_eps,
                        stream as *mut c_void,
                    ),
                    "feag step_input s+",
                )?;
            }

            // 3. 3 NF4 pre-norm transformer layers (fused RMS->f16, QKV direct-to-draft-KV,
            //    fused QK RoPE, attn->f16, o_proj+add, fused GateUp, SwiGLU->f16, down_proj+add!)
            for l in 0..3 {
                let lw = &self.layers[l];
                let win = self.meta.layer_windows.get(l).copied().unwrap_or(1024);
                let dk_slot = (self.draft_k_buf[l].as_mut_ptr() as *mut f32).add(s * kv_dim);
                let dv_slot = (self.draft_v_buf[l].as_mut_ptr() as *mut f32).add(s * kv_dim);

                check_tki(
                    (tki.tki_feag_rms_norm_out)(
                        self.h.as_ptr() as *const f32,
                        self.ptr(lw.in_norm) as *const f32,
                        self.x_f16.as_mut_ptr(),
                        std::ptr::null_mut(),
                        d as c_int,
                        self.meta.rms_eps,
                        stream as *mut c_void,
                    ),
                    "feag attn rms_f16",
                )?;
                check_tki(
                    (tki.tki_feag_qkv_nf4)(
                        self.ptr(lw.q_pay),
                        self.ptr(lw.q_sc),
                        self.ptr(lw.k_pay),
                        self.ptr(lw.k_sc),
                        self.ptr(lw.v_pay),
                        self.ptr(lw.v_sc),
                        self.x_f16.as_ptr(),
                        self.q.as_mut_ptr() as *mut f32,
                        dk_slot,
                        dv_slot,
                        d as c_int,
                        q_dim as c_int,
                        kv_dim as c_int,
                        stream as *mut c_void,
                    ),
                    "feag qkv_nf4",
                )?;
                check_tki(
                    (tki.tki_feag_qk_rope)(
                        self.q.as_mut_ptr() as *mut f32,
                        dk_slot,
                        self.ptr(lw.q_norm) as *const f32,
                        self.ptr(lw.k_norm) as *const f32,
                        pos_ptr,
                        self.meta.rope_theta,
                        self.meta.rms_eps,
                        self.meta.n_head as c_int,
                        self.meta.n_kv as c_int,
                        self.meta.head_dim as c_int,
                        stream as *mut c_void,
                    ),
                    "feag qk_rope",
                )?;
                check_tki(
                    (tki.tki_feag_attn_step_f16)(
                        self.q.as_ptr() as *const f32,
                        st.ctx_k[l].as_ptr(),
                        st.ctx_v[l].as_ptr(),
                        self.draft_k_buf[l].as_ptr() as *const f32,
                        self.draft_v_buf[l].as_ptr() as *const f32,
                        self.apos_dev.as_ptr() as *const i32,
                        (s + 1) as c_int,
                        win as c_int,
                        self.meta.n_head as c_int,
                        self.meta.n_kv as c_int,
                        self.meta.head_dim as c_int,
                        self.x_f16.as_mut_ptr(),
                        stream as *mut c_void,
                    ),
                    "feag attn_step_f16",
                )?;
                check_tki(
                    (tki.tki_feag_nf4_add)(
                        self.ptr(lw.o_pay),
                        self.ptr(lw.o_sc),
                        self.x_f16.as_ptr(),
                        self.h.as_mut_ptr() as *mut f32,
                        q_dim as c_int,
                        d as c_int,
                        stream as *mut c_void,
                    ),
                    "feag o_nf4_add",
                )?;

                // SwiGLU MLP
                check_tki(
                    (tki.tki_feag_rms_norm_out)(
                        self.h.as_ptr() as *const f32,
                        self.ptr(lw.post_norm) as *const f32,
                        self.x_f16.as_mut_ptr(),
                        std::ptr::null_mut(),
                        d as c_int,
                        self.meta.rms_eps,
                        stream as *mut c_void,
                    ),
                    "feag mlp rms_f16",
                )?;
                check_tki(
                    (tki.tki_feag_gate_up_nf4)(
                        self.ptr(lw.gate_pay),
                        self.ptr(lw.gate_sc),
                        self.ptr(lw.up_pay),
                        self.ptr(lw.up_sc),
                        self.x_f16.as_ptr(),
                        self.gate.as_mut_ptr() as *mut f32,
                        self.up.as_mut_ptr() as *mut f32,
                        d as c_int,
                        inter as c_int,
                        stream as *mut c_void,
                    ),
                    "feag gate_up_nf4",
                )?;
                check_tki(
                    (tki.tki_feag_swiglu_f16)(
                        self.gate.as_ptr() as *const f32,
                        self.up.as_ptr() as *const f32,
                        self.x_f16.as_mut_ptr(),
                        inter as c_int,
                        stream as *mut c_void,
                    ),
                    "feag swiglu_f16",
                )?;
                check_tki(
                    (tki.tki_feag_nf4_add)(
                        self.ptr(lw.down_pay),
                        self.ptr(lw.down_sc),
                        self.x_f16.as_ptr(),
                        self.h.as_mut_ptr() as *mut f32,
                        inter as c_int,
                        d as c_int,
                        stream as *mut c_void,
                    ),
                    "feag down_nf4_add",
                )?;
            }

            // 4. Final norm + 32,826 shortlist LM head (head.t1 + head.t0)
            check_tki(
                (tki.tki_feag_rms_norm_out)(
                    self.h.as_ptr() as *const f32,
                    self.ptr(self.out_norm) as *const f32,
                    std::ptr::null_mut(),
                    self.hn.as_mut_ptr() as *mut f32,
                    d as c_int,
                    self.meta.rms_eps,
                    stream as *mut c_void,
                ),
                "feag final rms",
            )?;
            check_tki(
                (tki.tki_fv51_r51_2304)(
                    self.hn.as_ptr() as *const f32,
                    fv.ptr(fv.head_sg) as *const f32,
                    fv.ptr(fv.head_q9) as *const f32,
                    self.x_f16.as_mut_ptr(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    1,
                    stream as *mut c_void,
                ),
                "feag head r51",
            )?;
            check_tki(
                (tki.tki_fv51_nf4_g128)(
                    fv.ptr(fv.head_t1_pay),
                    fv.ptr(fv.head_t1_sc),
                    self.x_f16.as_ptr(),
                    self.logits.as_mut_ptr() as *mut f32,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    1,
                    d as c_int,
                    fv.head_n4 as c_int,
                    self.meta.shortlist_size as c_int,
                    stream as *mut c_void,
                ),
                "feag head t1",
            )?;
            check_tki(
                (tki.tki_fv51_lmhead_t0)(
                    fv.ptr(fv.head_t0_w),
                    self.hn.as_ptr() as *const f32,
                    std::ptr::null(),
                    fv.head_n4 as c_int,
                    self.logits.as_mut_ptr() as *mut f32,
                    1,
                    fv.head_n0 as c_int,
                    self.meta.shortlist_size as c_int,
                    self.meta.shortlist_size as c_int,
                    stream as *mut c_void,
                ),
                "feag head t0",
            )?;
            match head_mode {
                StepHeadMode::Top1 => {
                    let tok_out_ptr = (self.tok_buf.as_mut_ptr() as *mut i32).add(s + 1);
                    let conf_out_ptr = (self.conf_buf.as_mut_ptr() as *mut f32).add(s);
                    check_tki(
                        (tki.tki_feag_shortlist_top1)(
                            self.logits.as_ptr() as *const f32,
                            self.ptr(self.vocab_ids) as *const i32,
                            self.meta.shortlist_size as c_int,
                            self.meta.softcap,
                            tok_out_ptr,
                            conf_out_ptr,
                            stream as *mut c_void,
                        ),
                        "feag shortlist_top1",
                    )?;
                }
                StepHeadMode::Top2 => {
                    check_tki(
                        (tki.tki_feag_shortlist_top2)(
                            self.logits.as_ptr() as *const f32,
                            self.ptr(self.vocab_ids) as *const i32,
                            self.meta.shortlist_size as c_int,
                            self.meta.softcap,
                            self.top2_tok_buf.as_mut_ptr() as *mut i32,
                            self.top2_conf_buf.as_mut_ptr() as *mut f32,
                            stream as *mut c_void,
                        ),
                        "feag shortlist_top2",
                    )?;
                }
                StepHeadMode::SoftcapOnly => {
                    if self.meta.softcap > 0.0 {
                        check_tki(
                            (tki.tki_softcap)(
                                self.logits.as_mut_ptr() as *mut f32,
                                self.meta.shortlist_size as c_int,
                                self.meta.softcap,
                                stream as *mut c_void,
                            ),
                            "feag logits softcap",
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Execute one FEAG3M01 step `s` with per-`(slot, s)` captured HIP graph replay/capture.
    #[allow(clippy::too_many_arguments)]
    fn run_step_graphed(
        &self,
        slot: usize,
        s: usize,
        fv: &Fv51GlobalWeights,
        token_embd_norm: &DevBuf,
        tki: &Tki,
        backend: &FfiKernelBackend,
        stream: hipStream_t,
        head_mode: StepHeadMode,
    ) -> Result<()> {
        let map = match head_mode {
            StepHeadMode::Top1 => &self.step_graphs_greedy,
            StepHeadMode::Top2 => &self.step_graphs_top2,
            StepHeadMode::SoftcapOnly => &self.step_graphs,
        };
        let mut ran_graph = false;
        if self.use_graphs {
            if let Ok(mut gs) = map.lock() {
                if let Some(SendGraphExec(exec)) = gs.get(&(slot, s)) {
                    unsafe {
                        hip_ok(hipGraphLaunch(*exec, stream), "feag step graph launch")?;
                    }
                    ran_graph = true;
                } else {
                    let mut graph: hipGraph_t = std::ptr::null_mut();
                    let mut exec: hipGraphExec_t = std::ptr::null_mut();
                    unsafe {
                        if hipStreamBeginCapture(
                            stream,
                            hipStreamCaptureMode::hipStreamCaptureModeThreadLocal,
                        )
                        .is_success()
                        {
                            let cap_res = self.emit_draft_step(
                                slot,
                                s,
                                fv,
                                token_embd_norm,
                                tki,
                                backend,
                                stream,
                                head_mode,
                            );
                            let end_rc = hipStreamEndCapture(stream, &mut graph);
                            if cap_res.is_ok() && end_rc.is_success() && !graph.is_null() {
                                let inst_rc = hipGraphInstantiate(
                                    &mut exec,
                                    graph,
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    0,
                                );
                                let _ = hipGraphDestroy(graph);
                                if inst_rc.is_success() && !exec.is_null() {
                                    gs.insert((slot, s), SendGraphExec(exec));
                                    hip_ok(
                                        hipGraphLaunch(exec, stream),
                                        "feag step graph launch (first)",
                                    )?;
                                    ran_graph = true;
                                }
                            } else if !graph.is_null() {
                                let _ = hipGraphDestroy(graph);
                            }
                        }
                    }
                }
            }
        }
        if !ran_graph {
            self.emit_draft_step(
                slot,
                s,
                fv,
                token_embd_norm,
                tki,
                backend,
                stream,
                head_mode,
            )?;
        }
        Ok(())
    }

    /// Draft up to `max_k` greedy autoregressive tokens from `anchor_tok` at position `apos`.
    /// When `conf_thr > 0.0`, uses per-step captured HIP graphs with online `cum_conf` early-stopping
    /// (zero wasted draft steps on uncertain tokens!). Otherwise uses one multi-step HIP graph.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_chain(
        &self,
        slot: usize,
        anchor_tok: i32,
        apos: usize,
        max_k: usize,
        conf_thr: f32,
        skip_conf0: f32,
        ignore_eos: bool,
        eos_ids: &[i32],
        fv: &Fv51GlobalWeights,
        token_embd_norm: &DevBuf,
        tki: &Tki,
        backend: &FfiKernelBackend,
        stream: hipStream_t,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        let base_k = if conf_thr > 0.0 && self.fixed_k.is_none() {
            // Online early-stopping cuts uncertain steps automatically; allow up to 7 when ema >= 0.45
            // so high-confidence code/edit spans draft full windows without artificial k=4 caps.
            let ema = self
                .ema_acc
                .lock()
                .ok()
                .and_then(|v| v.get(slot).copied())
                .unwrap_or(0.85);
            if ema >= 0.45 {
                FEAG3_MAX_DRAFT_K
            } else {
                4
            }
        } else {
            self.choose_k(slot)
        };
        let k_steps = base_k.min(max_k).min(FEAG3_MAX_DRAFT_K);
        if k_steps == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        // 0. Upload anchor_tok, apos, and step positions [apos..apos+K) outside graph.
        let apos_i32 = apos as i32;
        let step_pos_host: Vec<i32> = (0..k_steps).map(|s| (apos + s) as i32).collect();
        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    self.tok_buf.as_mut_ptr(),
                    &anchor_tok as *const i32 as *const c_void,
                    4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "feag anchor H2D",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.apos_dev.as_mut_ptr(),
                    &apos_i32 as *const i32 as *const c_void,
                    4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "feag apos H2D",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.step_pos_dev.as_mut_ptr(),
                    step_pos_host.as_ptr() as *const c_void,
                    k_steps * 4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "feag step_pos H2D",
            )?;
        }

        // Fast online early-stop path when confidence thresholding is active:
        // per-step captured HIP graphs + 8-byte (tok, conf) D2H check avoids drafting steps that
        // ConfPrefix would discard anyway!
        if conf_thr > 0.0 {
            let mut toks = Vec::with_capacity(k_steps);
            let mut confs = Vec::with_capacity(k_steps);
            let mut cum_conf = 1.0f32;
            for s in 0..k_steps {
                self.run_step_graphed(
                    slot,
                    s,
                    fv,
                    token_embd_norm,
                    tki,
                    backend,
                    stream,
                    StepHeadMode::Top1,
                )?;

                let mut tok_s = 0i32;
                let mut conf_s = 0.0f32;
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            &mut tok_s as *mut i32 as *mut c_void,
                            (self.tok_buf.as_ptr() as *const i32).add(s + 1) as *const c_void,
                            4,
                            hipMemcpyDeviceToHost,
                            stream,
                        ),
                        "feag greedy step tok D2H",
                    )?;
                    hip_ok(
                        hipMemcpyAsync(
                            &mut conf_s as *mut f32 as *mut c_void,
                            (self.conf_buf.as_ptr() as *const f32).add(s) as *const c_void,
                            4,
                            hipMemcpyDeviceToHost,
                            stream,
                        ),
                        "feag greedy step conf D2H",
                    )?;
                    hip_ok(hipStreamSynchronize(stream), "feag greedy step sync")?;
                }
                toks.push(tok_s);
                confs.push(conf_s);

                if !ignore_eos && eos_ids.contains(&tok_s) {
                    break;
                }
                if s == 0 && skip_conf0 > 0.0 && conf_s < skip_conf0 {
                    break;
                }
                let p = if conf_s.is_finite() {
                    conf_s.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                cum_conf *= p;
                if cum_conf < conf_thr {
                    break;
                }
            }
            return Ok((toks, confs));
        }

        let emit_chain = || -> Result<()> {
            for s in 0..k_steps {
                self.emit_draft_step(
                    slot,
                    s,
                    fv,
                    token_embd_norm,
                    tki,
                    backend,
                    stream,
                    StepHeadMode::Top1,
                )?;
            }
            Ok(())
        };

        // Replay or capture ONE HIP graph for the entire (slot, K)-step autoregressive draft chain!
        let mut ran_graph = false;
        if self.use_graphs {
            if let Ok(mut gs) = self.draft_graphs.lock() {
                if let Some(SendGraphExec(exec)) = gs.get(&(slot, k_steps)) {
                    unsafe {
                        hip_ok(hipGraphLaunch(*exec, stream), "feag graph launch")?;
                    }
                    ran_graph = true;
                } else {
                    let mut graph: hipGraph_t = std::ptr::null_mut();
                    let mut exec: hipGraphExec_t = std::ptr::null_mut();
                    unsafe {
                        if hipStreamBeginCapture(
                            stream,
                            hipStreamCaptureMode::hipStreamCaptureModeThreadLocal,
                        )
                        .is_success()
                        {
                            let cap_res = emit_chain();
                            let end_rc = hipStreamEndCapture(stream, &mut graph);
                            if cap_res.is_ok() && end_rc.is_success() && !graph.is_null() {
                                let inst_rc = hipGraphInstantiate(
                                    &mut exec,
                                    graph,
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    0,
                                );
                                let _ = hipGraphDestroy(graph);
                                if inst_rc.is_success() && !exec.is_null() {
                                    gs.insert((slot, k_steps), SendGraphExec(exec));
                                    hip_ok(
                                        hipGraphLaunch(exec, stream),
                                        "feag graph launch (first)",
                                    )?;
                                    ran_graph = true;
                                }
                            } else if !graph.is_null() {
                                let _ = hipGraphDestroy(graph);
                            }
                        }
                    }
                }
            }
        }
        if !ran_graph {
            emit_chain()?;
        }

        // Single tiny D2H for all K drafted tokens + confidences
        let mut toks = vec![0i32; k_steps];
        let mut confs = vec![0.0f32; k_steps];
        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    toks.as_mut_ptr() as *mut c_void,
                    (self.tok_buf.as_ptr() as *const i32).add(1) as *const c_void,
                    k_steps * 4,
                    hipMemcpyDeviceToHost,
                    stream,
                ),
                "feag toks D2H",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    confs.as_mut_ptr() as *mut c_void,
                    self.conf_buf.as_ptr(),
                    k_steps * 4,
                    hipMemcpyDeviceToHost,
                    stream,
                ),
                "feag confs D2H",
            )?;
            hip_ok(hipStreamSynchronize(stream), "feag sync")?;
        }
        Ok((toks, confs))
    }

    /// Draft up to `max_k` stochastic autoregressive tokens (`d ~ q_s`) using per-step captured
    /// HIP graphs and exact sparse proposal distributions `q_s` for lossless Leviathan rejection
    /// sampling (`min(1, p(d) / q(d))`, residual `max(0, p - q)`).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_chain_sampled(
        &self,
        slot: usize,
        anchor_tok: i32,
        apos: usize,
        max_k: usize,
        samp: &SampCfg,
        rng: &mut Mt19937_64,
        matcher: Option<&Matcher>,
        ignore_eos: bool,
        eos_ids: &[i32],
        fv: &Fv51GlobalWeights,
        token_embd_norm: &DevBuf,
        tki: &Tki,
        backend: &FfiKernelBackend,
        stream: hipStream_t,
    ) -> Result<SampledDraftBatch> {
        let k_steps = self.choose_k(slot).min(max_k).min(FEAG3_MAX_DRAFT_K);
        if k_steps == 0 {
            return Ok(SampledDraftBatch {
                ids: Vec::new(),
                q_rows: Vec::new(),
            });
        }

        let apos_i32 = apos as i32;
        let step_pos_host: Vec<i32> = (0..k_steps).map(|s| (apos + s) as i32).collect();
        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    self.tok_buf.as_mut_ptr(),
                    &anchor_tok as *const i32 as *const c_void,
                    4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "feag sampled anchor H2D",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.apos_dev.as_mut_ptr(),
                    &apos_i32 as *const i32 as *const c_void,
                    4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "feag sampled apos H2D",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.step_pos_dev.as_mut_ptr(),
                    step_pos_host.as_ptr() as *const c_void,
                    k_steps * 4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "feag sampled step_pos H2D",
            )?;
        }

        let n_short = self.meta.shortlist_size;
        let mut logits_host: Vec<f32> = Vec::new();
        let mut idx_sub = Vec::with_capacity(256);
        let mut p_sub = Vec::with_capacity(256);
        let mut sparse_cands: Vec<(i32, f64)> = Vec::with_capacity(128);
        let mut ids = Vec::with_capacity(k_steps);
        let mut q_rows = Vec::with_capacity(k_steps);
        let mut cum_conf = 1.0f64;
        let skip_thr = self.samp_skip_thr;
        let stop_thr = self.samp_stop_thr;

        for s in 0..k_steps {
            self.run_step_graphed(
                slot,
                s,
                fv,
                token_embd_norm,
                tki,
                backend,
                stream,
                StepHeadMode::SoftcapOnly,
            )?;

            // Fast GPU sparse softmax shortlist extraction (1032 B D2H instead of 131 KB + 32K CPU
            // exp/sort). Falls back transparently to full shortlist D2H on grammar-masked step 0 or
            // high-entropy overflow (> 128 tokens within 8 nats of max).
            let mut fast_step: Option<(i32, f64, Vec<(i32, f64)>)> = None;
            let mut fast_skip = false;
            if !(s == 0 && matcher.is_some()) && samp.temp > 0.0 {
                let mut sparse_host = TkiFeagSparseOut::default();
                unsafe {
                    check_tki(
                        (tki.tki_feag_shortlist_sparse)(
                            self.logits.as_ptr() as *const f32,
                            self.ptr(self.vocab_ids) as *const i32,
                            n_short as c_int,
                            0.0,
                            1.0 / samp.temp,
                            -8.0,
                            self.sparse_out_buf.as_mut_ptr() as *mut TkiFeagSparseOut,
                            stream as *mut c_void,
                        ),
                        "feag shortlist_sparse",
                    )?;
                    hip_ok(
                        hipMemcpyAsync(
                            &mut sparse_host as *mut TkiFeagSparseOut as *mut c_void,
                            self.sparse_out_buf.as_ptr(),
                            std::mem::size_of::<TkiFeagSparseOut>(),
                            hipMemcpyDeviceToHost,
                            stream,
                        ),
                        "feag sparse D2H",
                    )?;
                    hip_ok(hipStreamSynchronize(stream), "feag sparse sync")?;
                }
                if sparse_host.count > 0 && (sparse_host.count as usize) <= 128 {
                    let cnt = sparse_host.count as usize;
                    sparse_cands.clear();
                    for i in 0..cnt {
                        let p = sparse_host.probs[i] as f64;
                        if p > 0.0 && p.is_finite() {
                            sparse_cands.push((sparse_host.ids[i], p));
                        }
                    }
                    if sparse_cands.is_empty() {
                        break;
                    }
                    sparse_cands
                        .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    if samp.top_k > 0 && sparse_cands.len() > samp.top_k as usize {
                        sparse_cands.truncate(samp.top_k as usize);
                    }
                    if samp.top_p > 0.0 && samp.top_p < 1.0 && sparse_cands.len() > 1 {
                        let mut cum = 0.0f64;
                        let mut keep = sparse_cands.len();
                        for (i, &(_, p)) in sparse_cands.iter().enumerate() {
                            cum += p;
                            if cum >= samp.top_p as f64 {
                                keep = i + 1;
                                break;
                            }
                        }
                        sparse_cands.truncate(keep);
                    }
                    if samp.min_p > 0.0 && sparse_cands.len() > 1 {
                        let thr = sparse_cands[0].1 * (samp.min_p as f64);
                        let mut keep = 1usize;
                        while keep < sparse_cands.len() && sparse_cands[keep].1 >= thr {
                            keep += 1;
                        }
                        sparse_cands.truncate(keep);
                    }
                    let p_tot: f64 = sparse_cands.iter().map(|&(_, p)| p).sum();
                    if p_tot <= 0.0 {
                        break;
                    }
                    let inv_tot = 1.0 / p_tot;
                    let max_q = sparse_cands[0].1 * inv_tot;
                    if s == 0 && skip_thr > 0.0 && max_q < skip_thr {
                        fast_skip = true;
                    } else {
                        let mut q_row: Vec<(i32, f64)> = Vec::with_capacity(sparse_cands.len());
                        for &(tid, pr) in &sparse_cands {
                            q_row.push((tid, pr * inv_tot));
                        }
                        let tok = if q_row.len() == 1 {
                            q_row[0].0
                        } else {
                            let r = rng.uniform_range(1.0);
                            let mut acc = 0.0f64;
                            let mut picked = q_row.last().unwrap().0;
                            for &(tid, qn) in &q_row {
                                acc += qn;
                                if r <= acc {
                                    picked = tid;
                                    break;
                                }
                            }
                            picked
                        };
                        fast_step = Some((tok, max_q, q_row));
                    }
                } else if s == 0
                    && skip_thr > 0.0
                    && samp.top_k <= 0
                    && samp.min_p <= 0.0
                    && sparse_host.max_p.is_finite()
                    && (sparse_host.max_p as f64) / (samp.top_p.clamp(0.05, 1.0) as f64) < skip_thr
                {
                    // Even if top_p cuts off the tail, renormalized max_q <= max_p / top_p < skip_thr.
                    fast_skip = true;
                }
            }
            if fast_skip {
                break;
            }

            let (tok, max_q, q_row) = if let Some(fs) = fast_step {
                fs
            } else {
                if logits_host.len() != n_short {
                    logits_host.resize(n_short, 0.0f32);
                }
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            logits_host.as_mut_ptr() as *mut c_void,
                            self.logits.as_ptr(),
                            n_short * 4,
                            hipMemcpyDeviceToHost,
                            stream,
                        ),
                        "feag sampled logits D2H",
                    )?;
                    hip_ok(hipStreamSynchronize(stream), "feag sampled sync")?;
                }

                // On step 0, if grammar is active, mask disallowed shortlist tokens so draft 0 is
                // guaranteed grammar-legal (and any valid q stays 100% lossless in rejection sampling).
                if s == 0 {
                    if let Some(m) = matcher {
                        let mask = m.mask();
                        let mut any = false;
                        for (sub_i, slot_v) in logits_host.iter_mut().enumerate() {
                            let tid = self.vocab_ids_host[sub_i];
                            if tid >= 0 && mask_has(&mask, tid as usize) {
                                any = true;
                            } else {
                                *slot_v = f32::NEG_INFINITY;
                            }
                        }
                        if !any {
                            break;
                        }
                    }
                }

                make_dist_sparse(
                    &logits_host,
                    n_short as i32,
                    samp,
                    &[],
                    &mut idx_sub,
                    &mut p_sub,
                );
                if idx_sub.is_empty() {
                    break;
                }
                let p_tot: f64 = p_sub.iter().sum();
                let inv_tot = if p_tot > 0.0 { 1.0 / p_tot } else { 1.0 };
                let mut max_q = 0.0f64;
                for &pr in &p_sub {
                    let qn = pr * inv_tot;
                    if qn > max_q {
                        max_q = qn;
                    }
                }
                if s == 0 && skip_thr > 0.0 && max_q < skip_thr {
                    break;
                }
                let sub_tok = if idx_sub.len() == 1 || p_tot <= 0.0 {
                    idx_sub[0]
                } else {
                    draw_dist_sparse(&idx_sub, &p_sub, p_tot, rng)
                };
                let tok = self.vocab_ids_host[sub_tok as usize];
                let mut q_row: Vec<(i32, f64)> = Vec::with_capacity(idx_sub.len());
                for (&si, &pr) in idx_sub.iter().zip(p_sub.iter()) {
                    q_row.push((self.vocab_ids_host[si as usize], pr * inv_tot));
                }
                (tok, max_q, q_row)
            };

            ids.push(tok);
            q_rows.push(q_row);

            if !ignore_eos && eos_ids.contains(&tok) {
                break;
            }
            // Online lossless early-stop: stop drafting further steps once cumulative top-1
            // certainty drops below 0.30 (saves both remaining FEAG3 GPU steps and MoE verify rows!).
            // Since we only decide whether to draft step s+1 (never altering q_0..q_s or drawn
            // tokens 0..s), Leviathan rejection sampling remains 100% exact in distribution.
            cum_conf *= max_q;
            if s + 1 < k_steps && stop_thr > 0.0 && cum_conf < stop_thr {
                break;
            }
            if s + 1 < k_steps {
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            (self.tok_buf.as_mut_ptr() as *mut i32).add(s + 1) as *mut c_void,
                            &tok as *const i32 as *const c_void,
                            4,
                            hipMemcpyHostToDevice,
                            stream,
                        ),
                        "feag sampled next tok H2D",
                    )?;
                }
            }
        }

        Ok(SampledDraftBatch { ids, q_rows })
    }

    /// Draft an EV-pruned greedy speculative tree (depth <= `FEAG3_MAX_DRAFT_K`, nodes <= `max_tree_nodes`)
    /// using `tki_feag_shortlist_top2` at the root and per-step captured HIP graphs for both branches.
    ///
    /// On confident tokens (`p2 < branch_p2_thr`), emits a pure linear chain (`tree.is_chain() == true`)
    /// with zero overhead; on ambiguous tokens (`p2 >= branch_p2_thr`), forks a second root branch from
    /// the saved root hidden state (`self.h_saved`, 9 KB D2D) and applies `SpecTree::prune_ev_optimal`
    /// calibrated to Neutrino-2's sub-linear MoE verify curve.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree_greedy(
        &self,
        slot: usize,
        anchor_tok: i32,
        apos: usize,
        max_tree_nodes: usize,
        conf_thr: f32,
        skip_conf0: f32,
        branch_p2_thr: f32,
        dt_ms: f32,
        ignore_eos: bool,
        eos_ids: &[i32],
        fv: &Fv51GlobalWeights,
        token_embd_norm: &DevBuf,
        tki: &Tki,
        backend: &FfiKernelBackend,
        stream: hipStream_t,
    ) -> Result<SpecTree> {
        let cap = max_tree_nodes.min(16);
        if cap < 2 {
            return Ok(SpecTree::default());
        }
        let max_depth = (cap - 1).min(FEAG3_MAX_DRAFT_K);
        let d = self.meta.hidden;

        // Upload anchor_tok, apos, and step positions [apos..apos+max_depth).
        let apos_i32 = apos as i32;
        let step_pos_host: Vec<i32> = (0..max_depth).map(|s| (apos + s) as i32).collect();
        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    self.tok_buf.as_mut_ptr(),
                    &anchor_tok as *const i32 as *const c_void,
                    4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "feag tree anchor H2D",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.apos_dev.as_mut_ptr(),
                    &apos_i32 as *const i32 as *const c_void,
                    4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "feag tree apos H2D",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.step_pos_dev.as_mut_ptr(),
                    step_pos_host.as_ptr() as *const c_void,
                    max_depth * 4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "feag tree step_pos H2D",
            )?;
        }

        // Step 0: run root with fused Top-2 shortlist head.
        self.run_step_graphed(
            slot,
            0,
            fv,
            token_embd_norm,
            tki,
            backend,
            stream,
            StepHeadMode::Top2,
        )?;
        let mut tok2 = [0i32; 2];
        let mut conf2 = [0.0f32; 2];
        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    tok2.as_mut_ptr() as *mut c_void,
                    self.top2_tok_buf.as_ptr(),
                    8,
                    hipMemcpyDeviceToHost,
                    stream,
                ),
                "feag tree top2 tok D2H",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    conf2.as_mut_ptr() as *mut c_void,
                    self.top2_conf_buf.as_ptr(),
                    8,
                    hipMemcpyDeviceToHost,
                    stream,
                ),
                "feag tree top2 conf D2H",
            )?;
            hip_ok(hipStreamSynchronize(stream), "feag tree top2 sync")?;
        }
        let d1 = tok2[0];
        let d2 = tok2[1];
        let p1 = if conf2[0].is_finite() {
            conf2[0].clamp(0.0, 1.0)
        } else {
            0.0
        };
        let p2 = if conf2[1].is_finite() {
            conf2[1].clamp(0.0, 1.0)
        } else {
            0.0
        };

        let want_branch2 =
            cap >= 3 && d2 != d1 && p2 >= branch_p2_thr && !(!ignore_eos && eos_ids.contains(&d2));

        // On weak roots, fall back to plain decode unless combined top-2 mass rescues root acceptance.
        if skip_conf0 > 0.0 && p1 < skip_conf0 {
            if !(want_branch2 && (p1 + p2) >= 0.65) {
                return Ok(SpecTree::default());
            }
        }

        if want_branch2 {
            unsafe {
                hip_ok(
                    hipMemcpyAsync(
                        self.h_saved.as_mut_ptr(),
                        self.h.as_ptr(),
                        d * 4,
                        hipMemcpyDeviceToDevice,
                        stream,
                    ),
                    "feag tree save h_root",
                )?;
            }
        }

        let mut tokens = Vec::with_capacity(cap);
        let mut parent = Vec::with_capacity(cap);
        let mut node_prob = Vec::with_capacity(cap);
        tokens.push(anchor_tok);
        parent.push(-1);
        node_prob.push(1.0);
        tokens.push(d1);
        parent.push(0);
        node_prob.push(p1);

        // Never truncate Branch 1 prematurely: let Branch 1 expand its full ConfPrefix chain first,
        // then spend remaining slots (within `cap <= 8`) on Branch 2 when `p2 >= branch_p2_thr`.
        let base_k = if conf_thr > 0.0 && self.fixed_k.is_none() {
            let ema = self
                .ema_acc
                .lock()
                .ok()
                .and_then(|v| v.get(slot).copied())
                .unwrap_or(0.85);
            if ema >= 0.45 {
                FEAG3_MAX_DRAFT_K
            } else {
                4
            }
        } else {
            self.choose_k(slot)
        };
        let b1_cap = base_k.min(max_depth);

        let b1_eos = !ignore_eos && eos_ids.contains(&d1);
        let b1_thr = conf_thr;
        let mut cum1 = p1;
        if !b1_eos && b1_cap > 1 && (b1_thr <= 0.0 || cum1 >= b1_thr) {
            unsafe {
                hip_ok(
                    hipMemcpyAsync(
                        (self.tok_buf.as_mut_ptr() as *mut i32).add(1) as *mut c_void,
                        &d1 as *const i32 as *const c_void,
                        4,
                        hipMemcpyHostToDevice,
                        stream,
                    ),
                    "feag tree b1 d1 H2D",
                )?;
            }
            let mut prev = 1i32;
            for s in 1..b1_cap {
                self.run_step_graphed(
                    slot,
                    s,
                    fv,
                    token_embd_norm,
                    tki,
                    backend,
                    stream,
                    StepHeadMode::Top1,
                )?;
                let mut tok_s = 0i32;
                let mut conf_s = 0.0f32;
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            &mut tok_s as *mut i32 as *mut c_void,
                            (self.tok_buf.as_ptr() as *const i32).add(s + 1) as *const c_void,
                            4,
                            hipMemcpyDeviceToHost,
                            stream,
                        ),
                        "feag tree b1 tok D2H",
                    )?;
                    hip_ok(
                        hipMemcpyAsync(
                            &mut conf_s as *mut f32 as *mut c_void,
                            (self.conf_buf.as_ptr() as *const f32).add(s) as *const c_void,
                            4,
                            hipMemcpyDeviceToHost,
                            stream,
                        ),
                        "feag tree b1 conf D2H",
                    )?;
                    hip_ok(hipStreamSynchronize(stream), "feag tree b1 sync")?;
                }
                let ps = if conf_s.is_finite() {
                    conf_s.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                cum1 *= ps;
                if b1_thr > 0.0 && cum1 < b1_thr {
                    break;
                }
                tokens.push(tok_s);
                parent.push(prev);
                node_prob.push(cum1);
                prev = (tokens.len() - 1) as i32;
                if !ignore_eos && eos_ids.contains(&tok_s) {
                    break;
                }
            }
        }

        const T0_MS: f32 = 19.0;
        let b1_nodes = tokens.len();
        let b1_exp: f32 = node_prob.iter().sum();
        let b1_tps = b1_exp / (T0_MS + dt_ms * (b1_nodes - 1) as f32);
        let rescued_weak_root = skip_conf0 > 0.0 && p1 < skip_conf0;

        // Skip Branch 2 drafting completely if even `p2` alone cannot beat `b1_tps` (every
        // descendant of `d2` has `node_prob <= p2`, so `prune_ev_optimal` would discard it).
        let branch2_viable = want_branch2 && (rescued_weak_root || (p2 / dt_ms) > b1_tps);
        if branch2_viable {
            let rem = cap.saturating_sub(tokens.len());
            if rem >= 1 {
                let b2_root = tokens.len() as i32;
                tokens.push(d2);
                parent.push(0);
                node_prob.push(p2);

                let b2_thr = if rescued_weak_root {
                    0.26
                } else {
                    (b1_tps * dt_ms).max(branch_p2_thr)
                };
                let b2_steps = rem.min(max_depth);
                let expand_b2 = b2_steps > 1 && (rescued_weak_root || p2 >= 0.34);
                if expand_b2 {
                    unsafe {
                        hip_ok(
                            hipMemcpyAsync(
                                self.h.as_mut_ptr(),
                                self.h_saved.as_ptr(),
                                d * 4,
                                hipMemcpyDeviceToDevice,
                                stream,
                            ),
                            "feag tree restore h_root",
                        )?;
                        hip_ok(
                            hipMemcpyAsync(
                                (self.tok_buf.as_mut_ptr() as *mut i32).add(1) as *mut c_void,
                                &d2 as *const i32 as *const c_void,
                                4,
                                hipMemcpyHostToDevice,
                                stream,
                            ),
                            "feag tree b2 d2 H2D",
                        )?;
                    }
                    let mut cum2 = p2;
                    let mut prev = b2_root;
                    for s in 1..b2_steps {
                        self.run_step_graphed(
                            slot,
                            s,
                            fv,
                            token_embd_norm,
                            tki,
                            backend,
                            stream,
                            StepHeadMode::Top1,
                        )?;
                        let mut tok_s = 0i32;
                        let mut conf_s = 0.0f32;
                        unsafe {
                            hip_ok(
                                hipMemcpyAsync(
                                    &mut tok_s as *mut i32 as *mut c_void,
                                    (self.tok_buf.as_ptr() as *const i32).add(s + 1)
                                        as *const c_void,
                                    4,
                                    hipMemcpyDeviceToHost,
                                    stream,
                                ),
                                "feag tree b2 tok D2H",
                            )?;
                            hip_ok(
                                hipMemcpyAsync(
                                    &mut conf_s as *mut f32 as *mut c_void,
                                    (self.conf_buf.as_ptr() as *const f32).add(s) as *const c_void,
                                    4,
                                    hipMemcpyDeviceToHost,
                                    stream,
                                ),
                                "feag tree b2 conf D2H",
                            )?;
                            hip_ok(hipStreamSynchronize(stream), "feag tree b2 sync")?;
                        }
                        let ps = if conf_s.is_finite() {
                            conf_s.clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        cum2 *= ps;
                        if cum2 < b2_thr {
                            break;
                        }
                        tokens.push(tok_s);
                        parent.push(prev);
                        node_prob.push(cum2);
                        prev = (tokens.len() - 1) as i32;
                        if !ignore_eos && eos_ids.contains(&tok_s) {
                            break;
                        }
                    }
                }
            }
        }

        let raw_tree =
            SpecTree::from_topological(tokens.clone(), parent.clone(), node_prob.clone());
        if raw_tree.is_chain() {
            if rescued_weak_root {
                return Ok(SpecTree::default());
            }
            return Ok(raw_tree);
        }
        let pruned = raw_tree.prune_ev_optimal(T0_MS, dt_ms, cap);
        let pruned_exp: f32 = pruned.node_prob.iter().sum();
        let pruned_tps = pruned_exp / (T0_MS + dt_ms * (pruned.len() - 1) as f32);
        if rescued_weak_root {
            if !pruned.is_chain() && pruned_tps > 0.055 {
                Ok(pruned)
            } else {
                Ok(SpecTree::default())
            }
        } else if !pruned.is_chain() && pruned_tps > b1_tps {
            Ok(pruned)
        } else {
            Ok(SpecTree::from_topological(
                tokens[..b1_nodes].to_vec(),
                parent[..b1_nodes].to_vec(),
                node_prob[..b1_nodes].to_vec(),
            ))
        }
    }

    /// Draft a stochastic speculative tree (`d1 ~ q_0`, deterministic backup `d2 = argmax_{v != d1} q_0(v)`)
    /// for 100% lossless hybrid Leviathan + residual verification (`decide_tree_leviathan_hybrid`).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree_sampled(
        &self,
        slot: usize,
        anchor_tok: i32,
        apos: usize,
        max_tree_nodes: usize,
        branch_p2_thr: f32,
        samp: &SampCfg,
        rng: &mut Mt19937_64,
        matcher: Option<&Matcher>,
        ignore_eos: bool,
        eos_ids: &[i32],
        fv: &Fv51GlobalWeights,
        token_embd_norm: &DevBuf,
        tki: &Tki,
        backend: &FfiKernelBackend,
        stream: hipStream_t,
    ) -> Result<SampledDraftTree> {
        let cap = max_tree_nodes.min(16);
        let k_base = self
            .choose_k(slot)
            .min(cap.saturating_sub(1))
            .min(FEAG3_MAX_DRAFT_K);
        if cap < 2 || k_base == 0 {
            return Ok(SampledDraftTree {
                tree: SpecTree::default(),
                q_rows: Vec::new(),
            });
        }
        let max_depth = (cap - 1).min(FEAG3_MAX_DRAFT_K);
        let d = self.meta.hidden;

        let apos_i32 = apos as i32;
        let step_pos_host: Vec<i32> = (0..max_depth).map(|s| (apos + s) as i32).collect();
        unsafe {
            hip_ok(
                hipMemcpyAsync(
                    self.tok_buf.as_mut_ptr(),
                    &anchor_tok as *const i32 as *const c_void,
                    4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "feag tree sampled anchor H2D",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.apos_dev.as_mut_ptr(),
                    &apos_i32 as *const i32 as *const c_void,
                    4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "feag tree sampled apos H2D",
            )?;
            hip_ok(
                hipMemcpyAsync(
                    self.step_pos_dev.as_mut_ptr(),
                    step_pos_host.as_ptr() as *const c_void,
                    max_depth * 4,
                    hipMemcpyHostToDevice,
                    stream,
                ),
                "feag tree sampled step_pos H2D",
            )?;
        }

        let n_short = self.meta.shortlist_size;
        let mut logits_host = vec![0.0f32; n_short];
        let mut idx_sub = Vec::with_capacity(256);
        let mut p_sub = Vec::with_capacity(256);

        // Helper to execute step `s`, download shortlist logits, build normalized sparse `q`.
        let mut eval_step =
            |s: usize, apply_grammar: bool| -> Result<Option<(Vec<(i32, f64)>, f64, f64, i32)>> {
                self.run_step_graphed(
                    slot,
                    s,
                    fv,
                    token_embd_norm,
                    tki,
                    backend,
                    stream,
                    StepHeadMode::SoftcapOnly,
                )?;
                unsafe {
                    hip_ok(
                        hipMemcpyAsync(
                            logits_host.as_mut_ptr() as *mut c_void,
                            self.logits.as_ptr(),
                            n_short * 4,
                            hipMemcpyDeviceToHost,
                            stream,
                        ),
                        "feag tree sampled logits D2H",
                    )?;
                    hip_ok(hipStreamSynchronize(stream), "feag tree sampled sync")?;
                }
                if apply_grammar {
                    if let Some(m) = matcher {
                        let mask = m.mask();
                        let mut any = false;
                        for (sub_i, slot_v) in logits_host.iter_mut().enumerate() {
                            let tid = self.vocab_ids_host[sub_i];
                            if tid >= 0 && mask_has(&mask, tid as usize) {
                                any = true;
                            } else {
                                *slot_v = f32::NEG_INFINITY;
                            }
                        }
                        if !any {
                            return Ok(None);
                        }
                    }
                }
                make_dist_sparse(
                    &logits_host,
                    n_short as i32,
                    samp,
                    &[],
                    &mut idx_sub,
                    &mut p_sub,
                );
                if idx_sub.is_empty() {
                    return Ok(None);
                }
                let p_tot: f64 = p_sub.iter().sum();
                let inv_tot = if p_tot > 0.0 { 1.0 / p_tot } else { 1.0 };
                let mut max1 = 0.0f64;
                let mut max2 = 0.0f64;
                let mut q_row: Vec<(i32, f64)> = Vec::with_capacity(idx_sub.len());
                for (&si, &pr) in idx_sub.iter().zip(p_sub.iter()) {
                    let qn = pr * inv_tot;
                    if qn > max1 {
                        max2 = max1;
                        max1 = qn;
                    } else if qn > max2 {
                        max2 = qn;
                    }
                    q_row.push((self.vocab_ids_host[si as usize], qn));
                }
                let sub_tok = if idx_sub.len() == 1 || p_tot <= 0.0 {
                    idx_sub[0]
                } else {
                    draw_dist_sparse(&idx_sub, &p_sub, p_tot, rng)
                };
                let drawn = self.vocab_ids_host[sub_tok as usize];
                Ok(Some((q_row, max1, max2, drawn)))
            };

        let Some((q0, max1_0, max2_0, d1)) = eval_step(0, true)? else {
            return Ok(SampledDraftTree {
                tree: SpecTree::default(),
                q_rows: Vec::new(),
            });
        };

        // Lossless root skip: depends solely on q_0 before target verification.
        if self.samp_skip_thr > 0.0
            && max1_0 < self.samp_skip_thr
            && (max1_0 + max2_0) < (self.samp_skip_thr + 0.15).min(0.95)
        {
            return Ok(SampledDraftTree {
                tree: SpecTree::default(),
                q_rows: Vec::new(),
            });
        }

        // Deterministic backup child d2 = argmax_{v != d1} q_0(v) (independent of target p_0).
        let mut d2 = -1i32;
        let mut q2 = 0.0f64;
        for &(tid, qp) in &q0 {
            if tid != d1 && qp > q2 {
                q2 = qp;
                d2 = tid;
            }
        }
        let want_branch2 = cap >= 3
            && d2 >= 0
            && d2 != d1
            && q2 >= f64::from(branch_p2_thr)
            && max1_0 < 0.85
            && !(!ignore_eos && eos_ids.contains(&d2));

        if want_branch2 {
            unsafe {
                hip_ok(
                    hipMemcpyAsync(
                        self.h_saved.as_mut_ptr(),
                        self.h.as_ptr(),
                        d * 4,
                        hipMemcpyDeviceToDevice,
                        stream,
                    ),
                    "feag tree sampled save h_root",
                )?;
            }
        }

        let mut tokens = Vec::with_capacity(cap);
        let mut parent = Vec::with_capacity(cap);
        let mut node_prob = Vec::with_capacity(cap);
        let mut q_rows: Vec<Option<Vec<(i32, f64)>>> = Vec::with_capacity(cap);

        tokens.push(anchor_tok);
        parent.push(-1);
        node_prob.push(1.0);
        q_rows.push(Some(q0));

        tokens.push(d1);
        parent.push(0);
        node_prob.push(max1_0 as f32);
        q_rows.push(None);

        let b1_cap = if !want_branch2 {
            k_base
        } else if q2 >= 0.24 && cap >= 6 {
            k_base.min(cap - 3)
        } else {
            k_base.min(cap - 2)
        };

        let mut cum_conf = max1_0;
        let mut prev_node = 1usize;
        if !(!ignore_eos && eos_ids.contains(&d1))
            && b1_cap > 1
            && (self.samp_stop_thr <= 0.0 || cum_conf >= self.samp_stop_thr)
        {
            unsafe {
                hip_ok(
                    hipMemcpyAsync(
                        (self.tok_buf.as_mut_ptr() as *mut i32).add(1) as *mut c_void,
                        &d1 as *const i32 as *const c_void,
                        4,
                        hipMemcpyHostToDevice,
                        stream,
                    ),
                    "feag tree sampled b1 d1 H2D",
                )?;
            }
            for s in 1..b1_cap {
                let Some((qs, max_qs, _, tok_s)) = eval_step(s, false)? else {
                    break;
                };
                q_rows[prev_node] = Some(qs);
                tokens.push(tok_s);
                parent.push(prev_node as i32);
                cum_conf *= max_qs;
                node_prob.push(cum_conf as f32);
                q_rows.push(None);
                prev_node = tokens.len() - 1;
                if (!ignore_eos && eos_ids.contains(&tok_s))
                    || (self.samp_stop_thr > 0.0 && cum_conf < self.samp_stop_thr)
                {
                    break;
                }
                if s + 1 < b1_cap {
                    unsafe {
                        hip_ok(
                            hipMemcpyAsync(
                                (self.tok_buf.as_mut_ptr() as *mut i32).add(s + 1) as *mut c_void,
                                &tok_s as *const i32 as *const c_void,
                                4,
                                hipMemcpyHostToDevice,
                                stream,
                            ),
                            "feag tree sampled b1 next H2D",
                        )?;
                    }
                }
            }
        }

        if want_branch2 {
            let rem = cap.saturating_sub(tokens.len());
            if rem >= 1 {
                let b2_root = tokens.len();
                tokens.push(d2);
                parent.push(0);
                node_prob.push(q2 as f32);
                q_rows.push(None);

                // Optionally expand backup branch by 1 sampled step when q2 is strong and budget remains.
                if rem >= 2 && q2 >= 0.22 {
                    unsafe {
                        hip_ok(
                            hipMemcpyAsync(
                                self.h.as_mut_ptr(),
                                self.h_saved.as_ptr(),
                                d * 4,
                                hipMemcpyDeviceToDevice,
                                stream,
                            ),
                            "feag tree sampled restore h_root",
                        )?;
                        hip_ok(
                            hipMemcpyAsync(
                                (self.tok_buf.as_mut_ptr() as *mut i32).add(1) as *mut c_void,
                                &d2 as *const i32 as *const c_void,
                                4,
                                hipMemcpyHostToDevice,
                                stream,
                            ),
                            "feag tree sampled b2 d2 H2D",
                        )?;
                    }
                    if let Some((q_b2, max_qb2, _, tok_b2)) = eval_step(1, false)? {
                        if max_qb2 >= 0.35 {
                            q_rows[b2_root] = Some(q_b2);
                            tokens.push(tok_b2);
                            parent.push(b2_root as i32);
                            node_prob.push((q2 * max_qb2) as f32);
                            q_rows.push(None);
                        }
                    }
                }
            }
        }

        let tree = SpecTree::from_topological(tokens, parent, node_prob);
        Ok(SampledDraftTree { tree, q_rows })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_neutrino2_draft_header_parses_when_present() {
        let p = Path::new(
            "/home/jlo/hf/FermionResearch/Neutrino-2-Draft/neutrino-2-draft-mac-v4.weights",
        );
        if !p.exists() {
            return;
        }
        assert!(is_feag3_weights(p));
        let hdr = parse_feag3_header(p).expect("parse FEAG3M01 header");
        assert_eq!(hdr.entries.len(), 90);
        assert_eq!(hdr.meta.n_layers, 3);
        assert_eq!(hdr.meta.hidden, 2304);
        assert_eq!(hdr.meta.inter, 9216);
        assert_eq!(hdr.meta.shortlist_size, 32_826);
        assert_eq!(hdr.meta.layer_windows, vec![1024, 8192, 1024]);
        assert_eq!(hdr.meta.target_layer_ids, vec![17, 29, 41, 48]);
    }
}
