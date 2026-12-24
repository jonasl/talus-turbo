//! Native MTP drafter (`gemma4-assistant` GGUF, P1).
//!
//! The assistant checkpoint is a 4-layer, 1024-hidden transformer draft head
//! with **no K/V projections of its own** (`attention.shared_kv_layers = 4`):
//! its sliding blocks (hd 256, 8 KV heads) read the target's last SWA layer
//! pool and its single global block (hd 512, 2 KV heads) reads the target's
//! last global pool — the same mapping the reference driver uses
//! (`share(il) = is_swa(il) ? n_layer-2 : n_layer-1` in
//! `llama-model.cpp`, verified against `models/gemma4-assistant.cpp`).
//!
//! One draft step (reference graph, transcribed exactly):
//!
//! ```text
//! x    = target_token_embd[tok] · √h            (engine's pre-scaled Q8_0 table)
//! cur  = pre_projection([x | h_in])             (5632 → 1024, Q8_0)
//! for il in 0..4:                               (0-2 SWA → pool 28, 3 global → pool 29)
//!     n   = rms(cur, attn_norm[il])
//!     q   = wq[il]·n → per-head rms(q, q_norm[il]) ⊗ rope(pos0)
//!         (SWA: full 128-pair rotation @ base 1e4 ≡ engine omega slot 0;
//!          global: 64-pair p-RoPE @ base 1e6 ≡ engine omega slot 1 — the
//!          file's own rope_freqs [1.0×64 | 1e30×192] encodes the same)
//!     a   = attn_decode(q, shared pool, mask bound = committed-1) · wo[il]
//!     cur = cur + rms(a, post_attention_norm[il])
//!     f   = down[il]( gelu(gate[il]·n₂) ⊙ up[il]·n₂ ),  n₂ = rms(cur, ffn_norm[il])
//!         (ggml GEGLU is the tanh-approx gelu — the engine's `gelu_mul`)
//!     cur = (cur + rms(f, post_ffw_norm[il])) · layer_output_scale[il]
//! r   = rms(cur, output_norm)
//! tok' = argmax(head·r)                         (own Q8_0 [1024 → vocab] head)
//! h_out= post_projection(r)                     (1024 → 2816, chains the next step)
//! ```
//!
//! Round semantics (reference: `tools/server/server-context.cpp`
//! `handle_last_sampled_token` + `common_speculative.cpp`, and the HF
//! gemma4_assistant note "same position for all draft tokens"): the drafter
//! seeds with `(pending_token, h_of_last_committed_row)` — the DeepSeek
//! right-shifted pairing — and every draft step runs at rope position
//! `n_seen` (the pending token's logical slot) while attending only to the
//! committed KV (`mask bound = n_seen - 1`, since the drafter writes no KV of
//! its own). The verify pass is one target forward over
//! `[seed, d_1..d_D]`; greedy acceptance compares `tk_argmax_rows` picks
//! against the drafts row-by-row.
//!
//! Norm conventions match the target: the assistant export carries the Gemma
//! `+1` offset baked into every gain (load-time `check_baked_norm`), so the
//! engine's weight-multiplying RMSNorm kernels apply verbatim.

use std::collections::BTreeMap;
use std::path::Path;

use talus_core_api::{CoreError, QuantType, Result};
use talus_gguf::GgufFile;

use talus_hip::DevBuf;

use crate::gemma4::engine::q8_1_bytes;
use crate::gemma4::weights::{
    check_baked_norm, dequant_row, upload_gains, upload_tensor, DevTensor, Gemma4Meta,
};

/// Draft-layer count fixed by the assistant checkpoint.
pub const MTP_DRAFT_LAYERS: usize = 4;
/// Assistant hidden width (every tensor and both projections key off it).
pub const MTP_HIDDEN: usize = 1024;
/// Q heads per assistant block (`attention.head_count`; shapes cross-checked).
pub const MTP_N_HEAD: usize = 16;

fn invalid(msg: String) -> CoreError {
    CoreError::InvalidArgument { reason: msg }
}

/// One assistant block (attention reads the shared target pools; only Q/O and
/// the GEGLU FFN are local).
pub struct MtpBlock {
    pub attn_norm: DevBuf,
    /// `[MTP_HIDDEN → MTP_N_HEAD·head_dim]`, Q8_0 verbatim.
    pub q: DevTensor,
    /// Per-head gain over `head_dim` (fused into the norm+rope kernel).
    pub q_norm: DevBuf,
    /// `[MTP_N_HEAD·head_dim → MTP_HIDDEN]`.
    pub o: DevTensor,
    pub post_attention_norm: DevBuf,
    pub ffn_norm: DevBuf,
    pub gate: DevTensor,
    pub up: DevTensor,
    pub down: DevTensor,
    pub post_ffw_norm: DevBuf,
    /// `layer_output_scale.weight` — applied to the block output as-is.
    pub out_scale: f32,
    /// Global (full-context) block iff true; SWA blocks otherwise.  The
    /// engine maps these onto the target's last global / last SWA pools.
    pub full: bool,
    pub head_dim: usize,
    /// FFN intermediate width (8192 in the shipped checkpoint).
    pub ffn: usize,
}

/// The loaded drafter catalog.
pub struct Gemma4Mtp {
    pub blocks: Vec<MtpBlock>,
    /// `[2·h_target → MTP_HIDDEN]`: input is `[target_emb(tok) | h_in]`.
    pub pre_proj: DevTensor,
    /// `[MTP_HIDDEN → h_target]`: the chain hidden for the next draft step.
    pub post_proj: DevTensor,
    /// Own output head `[MTP_HIDDEN → n_vocab]`, Q8_0 verbatim (no √h
    /// prescale — argmax is scale-invariant and the reference graph applies
    /// no scaling here).
    pub head: DevTensor,
    pub output_norm: DevBuf,
}

impl Gemma4Mtp {
    /// Loads the assistant GGUF and uploads every tensor.  `meta` is the
    /// TARGET's metadata — used only for cross-checks (hidden width, vocab).
    pub fn load(path: &Path, meta: &Gemma4Meta) -> Result<Self> {
        let file = GgufFile::open(path)?;
        let arch = file
            .get_metadata("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_owned();
        if arch != "gemma4-assistant" {
            return Err(invalid(format!(
                "gemma4 mtp: {path:?} is `{arch}`, expected `gemma4-assistant`"
            )));
        }
        let mut by_name: BTreeMap<&str, _> = BTreeMap::new();
        for t in file.tensors() {
            by_name.insert(t.name.as_str(), t);
        }
        let tensor = |name: &str| -> Result<_> {
            by_name
                .get(name)
                .copied()
                .ok_or_else(|| invalid(format!("gemma4 mtp: missing tensor {name}")))
        };
        let host_f32 = |name: &str| -> Result<Box<[f32]>> {
            let t = tensor(name)?;
            let raw = file.tensor_data(t)?;
            let n = t.elements() as usize;
            let mut v = vec![0f32; n];
            dequant_row(t.qtype, raw, &mut v)?;
            check_baked_norm(name, &v)?;
            Ok(v.into_boxed_slice())
        };
        // Q8_0-verbatim matrix upload: the assistant ships every projection
        // quantized (file_type = Q8_0); any other wire type is a different
        // export and would silently change numerics.
        let mat = |name: &str| -> Result<DevTensor> {
            let t = tensor(name)?;
            if t.qtype != QuantType::Q8_0 {
                return Err(invalid(format!(
                    "gemma4 mtp: {name} is {:?}, expected Q8_0",
                    t.qtype
                )));
            }
            upload_tensor(&file, t, None, None)
        };

        let h = meta.n_embd;
        let mut blocks = Vec::new();
        for il in 0..MTP_DRAFT_LAYERS {
            let p = |s: &str| format!("blk.{il}.{s}");
            let q = mat(&p("attn_q.weight"))?;
            if q.n_in != MTP_HIDDEN {
                return Err(invalid(format!(
                    "gemma4 mtp: blk.{il} attn_q input {} != {MTP_HIDDEN}",
                    q.n_in
                )));
            }
            let head_dim = q.n_out / MTP_N_HEAD;
            if !matches!(head_dim, 256 | 512) || q.n_out != MTP_N_HEAD * head_dim {
                return Err(invalid(format!(
                    "gemma4 mtp: blk.{il} attn_q output {} is not {MTP_N_HEAD}×(256|512)",
                    q.n_out
                )));
            }
            let full = head_dim == 512;
            let gate = mat(&p("ffn_gate.weight"))?;
            let up = mat(&p("ffn_up.weight"))?;
            let down = mat(&p("ffn_down.weight"))?;
            if gate.n_in != MTP_HIDDEN || up.n_in != MTP_HIDDEN || down.n_in != gate.n_out {
                return Err(invalid(format!(
                    "gemma4 mtp: blk.{il} FFN shapes inconsistent ({},{},{})",
                    gate.n_out, up.n_out, down.n_out
                )));
            }
            let ffn = gate.n_out;
            let out_scale = {
                let mut v = [0f32; 1];
                let t = tensor(&p("layer_output_scale.weight"))?;
                dequant_row(t.qtype, file.tensor_data(t)?, &mut v)?;
                v[0]
            };
            blocks.push(MtpBlock {
                attn_norm: upload_gains(&host_f32(&p("attn_norm.weight"))?)?,
                q,
                q_norm: upload_gains(&host_f32(&p("attn_q_norm.weight"))?)?,
                o: mat(&p("attn_output.weight"))?,
                post_attention_norm: upload_gains(&host_f32(&p("post_attention_norm.weight"))?)?,
                ffn_norm: upload_gains(&host_f32(&p("ffn_norm.weight"))?)?,
                gate,
                up,
                down,
                post_ffw_norm: upload_gains(&host_f32(&p("post_ffw_norm.weight"))?)?,
                out_scale,
                full,
                head_dim,
                ffn,
            });
        }
        let n_full = blocks.iter().filter(|b| b.full).count();
        if n_full != 1 {
            return Err(invalid(format!(
                "gemma4 mtp: expected exactly one global block, found {n_full}"
            )));
        }

        let pre_proj = mat("nextn.pre_projection.weight")?;
        if pre_proj.n_in != 2 * h || pre_proj.n_out != MTP_HIDDEN {
            return Err(invalid(format!(
                "gemma4 mtp: pre_projection {}→{} != {}→{MTP_HIDDEN}",
                pre_proj.n_in,
                pre_proj.n_out,
                2 * h
            )));
        }
        let post_proj = mat("nextn.post_projection.weight")?;
        if post_proj.n_in != MTP_HIDDEN || post_proj.n_out != h {
            return Err(invalid(format!(
                "gemma4 mtp: post_projection {}→{} != {MTP_HIDDEN}→{h}",
                post_proj.n_in, post_proj.n_out
            )));
        }
        let head = mat("token_embd.weight")?;
        if head.n_in != MTP_HIDDEN || head.n_out != meta.n_vocab {
            return Err(invalid(format!(
                "gemma4 mtp: head {}→{} != {MTP_HIDDEN}→{}",
                head.n_in, head.n_out, meta.n_vocab
            )));
        }

        // The assistant's own rope_freqs (global block only) must encode the
        // same p-RoPE pattern as the target's slot-1 omega: first `angles`
        // factors 1.0 (rotate), tail huge (NoPE).  Informational cross-check —
        // the engine's omega slots are authoritative for both block types.
        if let Ok(t) = tensor("rope_freqs.weight") {
            let raw = file.tensor_data(t)?;
            let mut v = vec![0f32; t.elements() as usize];
            dequant_row(t.qtype, raw, &mut v)?;
            let ones = v.iter().filter(|&&x| x == 1.0).count();
            let big = v.iter().filter(|&&x| x >= 1e29).count();
            eprintln!(
                "gemma4 mtp: rope_freqs cross-check: {}×1.0 + {}×1e30 of {} (target p-RoPE pattern)",
                ones,
                big,
                v.len()
            );
        }

        let bytes: usize = blocks
            .iter()
            .map(|b| b.q.nbytes + b.o.nbytes + b.gate.nbytes + b.up.nbytes + b.down.nbytes)
            .sum::<usize>()
            + pre_proj.nbytes
            + post_proj.nbytes
            + head.nbytes;
        let out = Self {
            blocks,
            pre_proj,
            post_proj,
            head,
            output_norm: upload_gains(&host_f32("output_norm.weight")?)?,
        };
        eprintln!(
            "gemma4 mtp: drafter loaded ({} blocks, {:.0} MiB of Q8_0 weights)",
            out.blocks.len(),
            bytes as f64 / (1u64 << 10) as f64 / 1024.0
        );
        Ok(out)
    }

    /// Source target-pool layer for a block: global blocks read the last
    /// layer, SWA blocks the last sliding one (reference `share(il)`).
    pub fn pool_layer(&self, b: &MtpBlock, meta: &Gemma4Meta) -> usize {
        if b.full {
            meta.n_layer - 1
        } else {
            (0..meta.n_layer)
                .rev()
                .find(|&il| !meta.is_full(il))
                .expect("target has a sliding layer")
        }
    }
}

/// Device scratch for the draft/verify window (sized by `max_rows = D+1`).
pub struct MtpScratch {
    /// `[2h]`: pre_projection input (`[emb | h_in]`).
    pub cat: DevBuf,
    /// `[MTP_HIDDEN]`: block stream.
    pub cur: DevBuf,
    /// `[MTP_HIDDEN]`: norm destination.
    pub normed: DevBuf,
    /// q8_1 activations for the widest draft input (`2h`).
    pub xq: DevBuf,
    /// `[MTP_N_HEAD·512]`: projected Q (global width worst case).
    pub q: DevBuf,
    /// `[MTP_N_HEAD·512]`: attention output.
    pub o: DevBuf,
    /// `[MTP_HIDDEN]` ×2: O-proj / FFN-down outputs.
    pub aux: DevBuf,
    pub aux2: DevBuf,
    /// `[ffn]` ×2: GEGLU accumulator and the up projection.
    pub g: DevBuf,
    pub u: DevBuf,
    /// `[h]`: chain hidden — seeded from `h_row`, then overwritten by
    /// post_projection each step (the old value is consumed by `cat` first).
    pub h_in: DevBuf,
    /// i32×1: the token feeding this step's embedding (device-resident so
    /// drafted tokens never round-trip through the host mid-chain).
    pub tok: DevBuf,
    /// i32×max_rows: per-step / per-row argmax picks.
    pub picks: DevBuf,
    /// i32×1: attention mask bound (`n_seen - 1`) — the committed KV limit.
    pub mask_pos: DevBuf,
    /// `[n_vocab]`: one draft step's logits (device).
    pub logits: DevBuf,
    /// `[max_rows × n_vocab]`: verify-window logits (device).
    pub logits_rows: DevBuf,
    /// `[max_rows × h]`: verify-window captured post-norm hidden rows.
    pub h_all: DevBuf,
    /// `[h]`: post-norm hidden of the last committed row (seed source);
    /// refreshed by the commit path from `h_all[accepted]`.
    pub h_row: DevBuf,
    /// Speculative-tail save area for the KV rollback (see engine): per pool,
    /// `[k t rows | v t rows]` at the physical slots the verify wrote past
    /// the commit point.  Wrapped-ring saves are two segments; layout is
    /// linear over pools in `seg1` then `seg2` order.
    pub save_k: DevBuf,
    pub save_v: DevBuf,
    /// Host mirror of `picks` (draft tokens and verify picks).
    pub picks_host: Vec<i32>,
    pub max_rows: usize,
    pub h: usize,
    pub vocab: usize,
}

impl MtpScratch {
    /// `ffn_w` is the widest assistant FFN (from the loaded blocks);
    /// `max_rows` the verify window (`D+1`).  The save area covers, per pool,
    /// `max_rows` K rows and `max_rows` V rows — the region a verify pass can
    /// write past the commit point on a wrapped ring.
    pub fn alloc(meta: &Gemma4Meta, max_rows: usize, ffn_w: usize) -> Result<Self> {
        let (h, v) = (meta.n_embd, meta.n_vocab);
        let hd_max = 512;
        let save_bytes: usize = (0..meta.n_layer)
            .map(|il| meta.n_head_kv(il) * meta.head_dim(il) * 4 * max_rows)
            .sum();
        Ok(Self {
            cat: DevBuf::alloc(2 * h * 4)?,
            cur: DevBuf::alloc(MTP_HIDDEN * 4)?,
            normed: DevBuf::alloc(MTP_HIDDEN * 4)?,
            // Widest Q8_1 activation any block quantizes into `xq`: the
            // embed-cat (2·n_embd), the GLOBAL block's attention output
            // (MTP_N_HEAD·512 = 8192 floats — this one overflowed the old
            // 2·n_embd sizing by 2.9 KiB on every draft step, harmless only
            // while the next page stayed mapped), or the widest FFN row.
            xq: DevBuf::alloc(q8_1_bytes((2 * h).max(MTP_N_HEAD * hd_max).max(ffn_w), 1))?,
            q: DevBuf::alloc(MTP_N_HEAD * hd_max * 4)?,
            o: DevBuf::alloc(MTP_N_HEAD * hd_max * 4)?,
            aux: DevBuf::alloc(MTP_HIDDEN * 4)?,
            aux2: DevBuf::alloc(MTP_HIDDEN * 4)?,
            g: DevBuf::alloc(ffn_w * 4)?,
            u: DevBuf::alloc(ffn_w * 4)?,
            h_in: DevBuf::alloc(h * 4)?,
            tok: DevBuf::alloc(4)?,
            picks: DevBuf::alloc(max_rows * 4)?,
            mask_pos: DevBuf::alloc(4)?,
            logits: DevBuf::alloc(v * 4)?,
            logits_rows: DevBuf::alloc(max_rows * v * 4)?,
            h_all: DevBuf::alloc(max_rows * h * 4)?,
            h_row: DevBuf::alloc(h * 4)?,
            save_k: DevBuf::alloc(save_bytes)?,
            save_v: DevBuf::alloc(save_bytes)?,
            picks_host: vec![0i32; max_rows],
            max_rows,
            h,
            vocab: v,
        })
    }
}

// SAFETY: single-owner device allocations, driven by one serve thread.
unsafe impl Send for Gemma4Mtp {}
unsafe impl Sync for Gemma4Mtp {}
