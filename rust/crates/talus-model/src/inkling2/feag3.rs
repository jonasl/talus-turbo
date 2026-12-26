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
    hipGraphLaunch, hipGraph_t, hipMemcpy, hipMemcpyAsync, hipMemcpyDeviceToHost,
    hipMemcpyHostToDevice, hipStreamBeginCapture, hipStreamCaptureMode, hipStreamEndCapture,
    hipStreamSynchronize, hipStream_t,
};
use serde_json::Value;
use talus_core_api::{CoreError, Result};
use talus_hip::DevBuf;
use talus_kernels::FfiKernelBackend;
use talus_spec::sampling::{draw_dist_sparse, make_dist_sparse, Mt19937_64, SampCfg};
use talus_text::json_grammar::{mask_has, Matcher};

use crate::inkling2::ffi::{check_tki, Tki};
use crate::inkling2::fv51::Fv51GlobalWeights;

pub const FEAG3_MAGIC: &[u8; 8] = b"FEAG3M01";
pub const FEAG3_MAX_DRAFT_K: usize = 7;

/// Stochastic draft batch for lossless Leviathan rejection sampling (`temperature > 0`):
/// each step carries its drawn target token ID and its sparse sorted `(target_tok_id, q_prob)`
/// proposal distribution over the drafter's 32K shortlist (implicit `0.0` outside the shortlist).
pub struct SampledDraftBatch {
    pub ids: Vec<i32>,
    pub q_rows: Vec<Vec<(i32, f64)>>,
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
    apos_dev: DevBuf,         // [1] i32
    step_pos_dev: DevBuf,     // [FEAG3_MAX_DRAFT_K] i32
    emb: DevBuf,              // [D] f32
    h: DevBuf,                // [D] f32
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
    fixed_k: Option<usize>,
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
            apos_dev: mk(4)?,
            step_pos_dev: mk(FEAG3_MAX_DRAFT_K * 4)?,
            emb: mk(d * 4)?,
            h: mk(d * 4)?,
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
            fixed_k,
            ema_acc: Mutex::new(vec![0.85f32; n_slots]),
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
            .unwrap_or(0.85);
        if ema >= 0.72 {
            7
        } else if ema >= 0.45 {
            4
        } else {
            2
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
    /// When `with_top1` is true, appends `tki_feag_shortlist_top1` (greedy chain); otherwise
    /// appends `tki_softcap` so `self.logits` is ready for stochastic sampling on host.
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
        with_top1: bool,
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
            if with_top1 {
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
            } else if self.meta.softcap > 0.0 {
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
                let mut ran_graph = false;
                if self.use_graphs {
                    if let Ok(mut gs) = self.step_graphs_greedy.lock() {
                        if let Some(SendGraphExec(exec)) = gs.get(&(slot, s)) {
                            unsafe {
                                hip_ok(
                                    hipGraphLaunch(*exec, stream),
                                    "feag greedy step graph launch",
                                )?;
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
                                        true,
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
                                                "feag greedy step graph launch (first)",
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
                    self.emit_draft_step(slot, s, fv, token_embd_norm, tki, backend, stream, true)?;
                }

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
                self.emit_draft_step(slot, s, fv, token_embd_norm, tki, backend, stream, true)?;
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
        let base_k = if self.fixed_k.is_none() {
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
        let mut logits_host = vec![0.0f32; n_short];
        let mut idx_sub = Vec::with_capacity(256);
        let mut p_sub = Vec::with_capacity(256);
        let mut ids = Vec::with_capacity(k_steps);
        let mut q_rows = Vec::with_capacity(k_steps);
        let mut cum_conf = 1.0f64;

        for s in 0..k_steps {
            // Replay or capture ONE per-step HIP graph for (slot, s)
            let mut ran_graph = false;
            if self.use_graphs {
                if let Ok(mut gs) = self.step_graphs.lock() {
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
                                    false,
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
                self.emit_draft_step(slot, s, fv, token_embd_norm, tki, backend, stream, false)?;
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
            // Lossless MoE verify skip: on step 0, if the drafter's own top-1 probability is < 0.35,
            // m=2 MoE verify (~1.5x plain decode + draft cost) loses to plain m=1 decode. Skipping
            // based purely on q_0 (before drawing d_0 and independent of target p_0) is 100% exact.
            if s == 0 && max_q < 0.35 {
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
            if s + 1 < k_steps && cum_conf < 0.30 {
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
