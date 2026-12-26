//! Standalone pure-Rust `qwen4exp` engine runtime bundle (Cut 3C step 2/3).
//!
//! Owns the HIP stream, validated [`Q4EnginePlan`], all nine Rust-owned engine objects
//! ([`Q4EngineObjects`]), and the precomputed serve/batch/generate metadata templates
//! without entering C++ `qwen4exp_engine_main` or `tk_qwen4exp_*` engine exports.

use talus_core_api::DeviceId;
use talus_hip::{DeviceBuf, HostMapped, Stream};

use super::batch::BatchConfig;
use super::builder::{Q4EngineObjects, Q4EnginePlan};
use super::decode::{
    RtFlags, StandaloneEmbed, StandaloneExperts, StandalonePle, StandaloneQsa, TkP3QsaRaw,
    WindowEnv, WindowRecorder,
};
use super::ffi::{
    Fnp3Fns, P2Ffi, TkP3HeadWeights, TkP3LayerWeights, TkP3QsaView, TkP3WindowView,
    TkQwen4ExpGenInfo, TkQwen4ExpServeInfo,
};
use super::weights::pack::WeightKind;

/// Sizing parameters for the Rust-owned speculative arenas and expert cache.
#[derive(Clone, Copy, Debug)]
pub struct StandaloneSpecSizes {
    pub max_t: i32,
    pub plan_i32: i64,
    pub hit_grouped_scratch: u64,
    pub native_expert_scratch: u64,
    pub argmax_scratch: u64,
    pub top_scratch: u64,
    pub expert_cache_slots: i64,
}

impl Default for StandaloneSpecSizes {
    fn default() -> Self {
        Self {
            max_t: 32,
            plan_i32: 4096,
            hit_grouped_scratch: 16 << 20,
            native_expert_scratch: 16 << 20,
            argmax_scratch: 256 << 10,
            top_scratch: 64 << 10,
            expert_cache_slots: 0,
        }
    }
}

/// Page-locked host/device mapped I/O buffers backing a Rust-owned [`WindowRecorder`].
pub struct MappedWindowIo {
    pub m_tok: HostMapped<i32>,
    pub m_step: HostMapped<i32>,
    pub m_pos: HostMapped<i32>,
    pub m_ple: HostMapped<f32>,
    pub m_out: HostMapped<i32>,
    pub m_flag: HostMapped<u32>,
    pub m_flag_a: HostMapped<u32>,
    pub m_flag_b: HostMapped<u32>,
    pub m_seq: HostMapped<u32>,
    pub m_nf: HostMapped<u32>,
    pub m_plan_err: HostMapped<u32>,
    pub m_plan: HostMapped<i32>,
    pub m_x: HostMapped<f32>,
    pub m_ids: HostMapped<i32>,
    pub m_w: HostMapped<f32>,
    pub m_ymiss: HostMapped<f32>,
}

impl MappedWindowIo {
    /// Allocate all zero-initialized mapped host/device buffers for up to `max_t` window rows.
    pub fn alloc(
        device: DeviceId,
        cfg: &super::skeleton::Qwen4ExpModelConfig,
        max_t: i32,
        plan_i32: i64,
    ) -> Result<Self, String> {
        let t = max_t.max(1) as usize;
        let n = cfg.n_embd.max(1) as usize;
        let k = cfg.n_expert_used.max(1) as usize;
        let pos_stride = (cfg.n_head + cfg.n_head_kv + cfg.idx_q_heads).max(1) as usize;
        let plan_len = (plan_i32.max(1) as usize).saturating_mul(2);
        let map_err = |name: &str, e: talus_hip::HipError| format!("mapped io {name}: {e}");
        Ok(Self {
            m_tok: HostMapped::zeros(device, t).map_err(|e| map_err("m_tok", e))?,
            m_step: HostMapped::zeros(device, t * super::session::K_STEP_COUNT)
                .map_err(|e| map_err("m_step", e))?,
            m_pos: HostMapped::zeros(device, t * pos_stride).map_err(|e| map_err("m_pos", e))?,
            m_ple: HostMapped::zeros(device, t * n).map_err(|e| map_err("m_ple", e))?,
            m_out: HostMapped::zeros(device, t).map_err(|e| map_err("m_out", e))?,
            m_flag: HostMapped::zeros(device, 4).map_err(|e| map_err("m_flag", e))?,
            m_flag_a: HostMapped::zeros(device, 4).map_err(|e| map_err("m_flag_a", e))?,
            m_flag_b: HostMapped::zeros(device, 4).map_err(|e| map_err("m_flag_b", e))?,
            m_seq: HostMapped::zeros(device, 4).map_err(|e| map_err("m_seq", e))?,
            m_nf: HostMapped::zeros(device, 4).map_err(|e| map_err("m_nf", e))?,
            m_plan_err: HostMapped::zeros(device, 4).map_err(|e| map_err("m_plan_err", e))?,
            m_plan: HostMapped::zeros(device, plan_len).map_err(|e| map_err("m_plan", e))?,
            m_x: HostMapped::zeros(device, t * n).map_err(|e| map_err("m_x", e))?,
            m_ids: HostMapped::zeros(device, t * k).map_err(|e| map_err("m_ids", e))?,
            m_w: HostMapped::zeros(device, t * k).map_err(|e| map_err("m_w", e))?,
            m_ymiss: HostMapped::zeros(device, t * k * n).map_err(|e| map_err("m_ymiss", e))?,
        })
    }

    /// Stage a single token, its 4-element `QsaStep` descriptor (`kStepPos`, `kStepNKv`,
    /// `kStepNBid`, `kStepWidth`), and its RoPE positions into row 0 of the mapped input buffers.
    pub fn stage_single_token(
        &mut self,
        token: i32,
        pos: i32,
        mrope_offset: i32,
        idx_top_k: i64,
        idx_block: i64,
    ) {
        self.m_tok.as_mut_slice()[0] = token;
        let n_kv = i64::from(pos) + 1;
        let n_bid = n_kv / idx_block.max(1);
        let width = super::session::qsa_selection_width(n_kv, idx_top_k, idx_block);
        let step = self.m_step.as_mut_slice();
        step[0] = pos;
        step[1] = n_kv as i32;
        step[2] = n_bid as i32;
        step[3] = width as i32;
        let rpos = (pos + mrope_offset).max(0);
        for p in self.m_pos.as_mut_slice().iter_mut() {
            *p = rpos;
        }
        self.m_out.as_mut_slice()[0] = -1;
        self.m_nf.as_mut_slice()[0] = 0;
        self.m_plan_err.as_mut_slice()[0] = 0;
    }

    /// Write `pos` into the 3 planar RoPE position tables (`Q[0..mt*nh]`, `K[mt*nh..mt*(nh+nkv)]`,
    /// `IdxQ[mt*(nh+nkv)..mt*(nh+nkv+iq)]`) matching `decode.rs:2266-2268`.
    #[inline]
    pub fn set_row_pos(
        &mut self,
        row: usize,
        pos: i32,
        max_t: usize,
        nh: usize,
        nkv: usize,
        iq: usize,
    ) {
        let mp = self.m_pos.as_mut_slice();
        let q0 = row * nh;
        let k0 = max_t * nh + row * nkv;
        let i0 = max_t * (nh + nkv) + row * iq;
        if q0 + nh <= mp.len() {
            mp[q0..q0 + nh].fill(pos);
        }
        if k0 + nkv <= mp.len() {
            mp[k0..k0 + nkv].fill(pos);
        }
        if i0 + iq <= mp.len() {
            mp[i0..i0 + iq].fill(pos);
        }
    }

    /// Stage `tokens.len()` tokens at consecutive positions `pos0..pos0 + t` into mapped I/O buffers
    /// for a multi-token verify/decode window (`t = 1..=max_t`).
    #[allow(clippy::too_many_arguments)]
    pub fn stage_window_tokens(
        &mut self,
        tokens: &[i32],
        pos0: i32,
        mrope_offset: i32,
        max_t: usize,
        nh: usize,
        nkv: usize,
        iq: usize,
        idx_top_k: i64,
        idx_block: i64,
    ) {
        for (i, &tok) in tokens.iter().enumerate() {
            let pos = pos0 + i as i32;
            self.m_tok.as_mut_slice()[i] = tok;
            let n_kv = i64::from(pos) + 1;
            let n_bid = n_kv / idx_block.max(1);
            let width = super::session::qsa_selection_width(n_kv, idx_top_k, idx_block);
            let base = i * super::session::K_STEP_COUNT;
            let step_s = self.m_step.as_mut_slice();
            step_s[base] = pos;
            step_s[base + 1] = n_kv as i32;
            step_s[base + 2] = n_bid as i32;
            step_s[base + 3] = width as i32;
            self.set_row_pos(i, (pos + mrope_offset).max(0), max_t, nh, nkv, iq);
            self.m_out.as_mut_slice()[i] = -1;
        }
        self.m_nf.as_mut_slice()[0] = 0;
        self.m_plan_err.as_mut_slice()[0] = 0;
    }

    /// Total mapped bytes allocated for this window I/O bundle.
    pub fn total_bytes(&self) -> u64 {
        (self.m_tok.byte_len()
            + self.m_step.byte_len()
            + self.m_pos.byte_len()
            + self.m_ple.byte_len()
            + self.m_out.byte_len()
            + self.m_flag.byte_len()
            + self.m_flag_a.byte_len()
            + self.m_flag_b.byte_len()
            + self.m_seq.byte_len()
            + self.m_nf.byte_len()
            + self.m_plan_err.byte_len()
            + self.m_plan.byte_len()
            + self.m_x.byte_len()
            + self.m_ids.byte_len()
            + self.m_w.byte_len()
            + self.m_ymiss.byte_len()) as u64
    }
}

/// Per-lane live conversation and PLE n-gram state tracked for main (`lane 0`) and each batch slot.
#[derive(Clone, Debug)]
pub struct StandaloneLaneState {
    pub live_ids: Vec<i32>,
    pub ple_prev: [i32; 2],
    pub ple_token: i32,
    pub last_active: std::time::Instant,
    pub pinned: bool,
    /// In-RAM checkpoint chain for fast warm multi-turn prefix reuse (GDN + PLE + QSA tails/dead/block_pos).
    pub checkpoints: Vec<super::conv_state::Checkpoint>,
    /// Greedy first output token corresponding to each entry in `checkpoints`, for exact-prompt reuse.
    pub checkpoint_preds: Vec<Option<i32>>,
    /// Device-resident copies of `checkpoints[i].gdn` for ~0.3 ms D2D restore on `exact_pred`/prefix hits.
    pub checkpoint_gdn_dev: Vec<Option<std::sync::Arc<talus_hip::DeviceBuf<u8>>>>,
    /// Vision 3D M-RoPE offset for text tokens decoded after image patches (`0` for text-only prompts).
    pub mrope_offset: i32,
}

impl Default for StandaloneLaneState {
    fn default() -> Self {
        Self {
            live_ids: Vec::new(),
            ple_prev: [-1, -1],
            ple_token: -1,
            last_active: std::time::Instant::now(),
            pinned: false,
            checkpoints: Vec::new(),
            checkpoint_preds: Vec::new(),
            checkpoint_gdn_dev: Vec::new(),
            mrope_offset: 0,
        }
    }
}

impl StandaloneLaneState {
    /// Reset live token history and n-gram PLE state for this lane.
    pub fn clear(&mut self) {
        self.live_ids.clear();
        self.ple_prev = [-1, -1];
        self.ple_token = -1;
        self.last_active = std::time::Instant::now();
        self.checkpoints.clear();
        self.checkpoint_preds.clear();
        self.checkpoint_gdn_dev.clear();
        self.mrope_offset = 0;
    }

    /// Find an exact-match checkpoint with a cached greedy first token whose KV prefix is still live.
    pub fn exact_checkpoint_index(&self, prompt: &[i64]) -> Option<(usize, i32)> {
        for (i, ckpt) in self.checkpoints.iter().enumerate() {
            let n = ckpt.ids.len();
            if n != prompt.len() || n == 0 {
                continue;
            }
            if self.live_ids.len() < n || self.live_ids[..n] != ckpt.ids[..n] {
                continue;
            }
            if let Some(Some(pred)) = self.checkpoint_preds.get(i).copied() {
                if ckpt
                    .ids
                    .iter()
                    .zip(prompt.iter())
                    .all(|(&a, &b)| i64::from(a) == b)
                {
                    return Some((i, pred));
                }
            }
        }
        None
    }

    /// Find the longest in-RAM checkpoint whose `ids` are a strict prefix of `prompt` and still live in KV.
    pub fn best_checkpoint_index(&self, prompt: &[i64]) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (i, ckpt) in self.checkpoints.iter().enumerate() {
            let n = ckpt.ids.len();
            if n == 0 || n >= prompt.len() {
                continue;
            }
            if self.live_ids.len() < n || self.live_ids[..n] != ckpt.ids[..n] {
                continue;
            }
            if ckpt
                .ids
                .iter()
                .zip(prompt.iter())
                .all(|(&a, &b)| i64::from(a) == b)
            {
                if best.is_none_or(|(_, bn)| n > bn) {
                    best = Some((i, n));
                }
            }
        }
        best.map(|(i, _)| i)
    }

    /// Compute how many prefix tokens of `prompt` can be reused directly from `self.live_ids`.
    /// Returns `Some(self.live_ids.len())` when `prompt` strictly extends or matches `self.live_ids`
    /// (preserving restored checkpoints and multi-turn continuations), or `None` when a reset is needed.
    pub fn reusable_prefix(&self, prompt: &[i64]) -> Option<usize> {
        let live_len = self.live_ids.len();
        if live_len == 0 || prompt.len() < live_len {
            return None;
        }
        let matches = self
            .live_ids
            .iter()
            .zip(prompt.iter())
            .all(|(&a, &b)| i64::from(a) == b);
        if matches {
            Some(live_len)
        } else {
            None
        }
    }
}

/// Complete Rust-owned `qwen4exp` runtime state ready to drive stateless GPU kernel launchers.
pub struct StandaloneRuntime {
    pub device: DeviceId,
    pub stream: Stream,
    pub plan: Q4EnginePlan,
    pub objects: Q4EngineObjects,
    pub window_io: MappedWindowIo,
    pub d_res: Option<DeviceBuf<i32>>,
    pub slot_off_d: Option<DeviceBuf<u64>>,
    pub ple_scratch: Option<DeviceBuf<u8>>,
    pub ple_scratch_bytes: i64,
    pub qcnt: Option<DeviceBuf<u32>>,
    pub sh_stream: Option<Stream>,
    pub ev_fork: Option<talus_hip::Event>,
    pub ev_join: Option<talus_hip::Event>,
    pub plan_i32: i64,
    pub max_blob: u64,
    pub serve_info: TkQwen4ExpServeInfo,
    pub batch_cfg: BatchConfig,
    pub gen_info: TkQwen4ExpGenInfo,
    pub p2: Option<P2Ffi>,
    pub p3: Option<Fnp3Fns>,
    pub owned_prefill: Option<super::prefill_owned::OwnedPrefill>,
    pub mtp_weights: Option<super::mtp_standalone::StandaloneMtpWeights>,
    pub mtp_drafter: Option<super::mtp_standalone::StandaloneMtpDrafter>,
    pub vision_encoder: Option<super::vision::NativeEncoder>,
    pub vision_cache: super::vision::VisionRowCache,
    pub main_lane: StandaloneLaneState,
    pub batch_lanes: Vec<StandaloneLaneState>,
    pub batch_graphs:
        std::collections::BTreeMap<(Vec<usize>, bool), talus_hip::graph::CapturedGraph>,
    pub qsa_ik_norms: Vec<usize>,
    pub batch_tail_snap: Option<talus_hip::DeviceBuf<f32>>,
    pub d_spec_dtok: Option<talus_hip::DeviceBuf<i32>>,
    pub d_spec_qbuf: Option<talus_hip::DeviceBuf<i32>>,
    pub d_sample_out: Option<talus_hip::DeviceBuf<i32>>,
    /// Lazily opened `<pack>/experts.bin` handle for on-demand hybrid / post-eviction expert reloads.
    pub experts_bin_file: Option<std::fs::File>,
    /// Reusable host staging buffer for `pread` reads from `experts.bin`.
    pub experts_bin_buf: Vec<u8>,
}

impl StandaloneRuntime {
    /// Boot all Rust-owned objects on `device` from a validated [`Q4EnginePlan`] without
    /// calling into C++ `qwen4exp_engine_main`.
    pub fn boot(
        device: DeviceId,
        plan: Q4EnginePlan,
        sizes: StandaloneSpecSizes,
    ) -> Result<Self, String> {
        // Apply gfx1151/gfx1201 architecture defaults (matching `tk_populate_arch_defaults` in
        // `include/strata/kernels/tk_internal.hpp`) with unset-only semantics before any kernel
        // reads its static env switches (e.g. `STRATA_GDN_HEAD=1` enables wmma128 chunked GDN).
        talus_kernels::knobs::apply(
            "qwen4exp-gfx1151",
            &[
                // Prompt switches
                ("STRATA_GDN_HEAD", "1"),
                ("STRATA_GDN_PP", "3"),
                ("STRATA_GDN_CONVL2", "1"),
                ("STRATA_GDN_NOY", "1"),
                ("STRATA_CVEC_FUSE", "1"),
                ("STRATA_HCD_EXACT", "1"),
                ("STRATA_PF_PAD", "1"),
                // Decode switches
                ("STRATA_Q8_PACKED", "1"),
                ("STRATA_Q6_PACKED", "1"),
                ("STRATA_MMVF_ROWS", "1"),
                ("STRATA_ATTN_LANECELL", "1"),
                ("STRATA_EXPERT_V2", "1"),
                ("STRATA_TSUM", "1"),
                ("STRATA_LFUSE", "1"),
                ("STRATA_GDN_SPLIT", "1"),
                ("STRATA_QFUSE", "1"),
                ("STRATA_PLE_BATCH", "1"),
                ("STRATA_SH_STREAM", "1"),
            ],
        );
        let stream = Stream::new(device).map_err(|e| format!("standalone stream create: {e}"))?;
        let raw_stream = stream.raw().cast();
        let mut objects = plan.build_with_spec_arenas(
            device,
            raw_stream,
            sizes.max_t,
            sizes.plan_i32,
            sizes.hit_grouped_scratch,
            sizes.native_expert_scratch,
            sizes.argmax_scratch,
            sizes.top_scratch,
        )?;
        if sizes.expert_cache_slots > 0 {
            objects.allocate_expert_cache(&plan, sizes.expert_cache_slots)?;
        }
        // Initialize identity page tables `[0, 1, ..., n_pages - 1]` on non-pooled QSA states
        // (matching `src/core/layer.cpp:856-859`). Shared-VRAM pooled states are owned by `kv_pool`.
        for ss in std::iter::once(&objects.main_session).chain(objects.batch_sessions.iter()) {
            for j in 0..ss.qsa_alloc.max(0) as usize {
                let st = &ss.qsa_states[ss.qsa_ord0.max(0) as usize + j];
                if !st.kv_shared_vram && !st.page_table.is_null() && st.n_pages > 0 {
                    let tab: Vec<i32> = (0..st.n_pages as i32).collect();
                    let rc = unsafe {
                        hip_sys::hipMemcpy(
                            st.page_table.cast(),
                            tab.as_ptr().cast(),
                            tab.len() * 4,
                            hip_sys::hipMemcpyHostToDevice,
                        )
                    };
                    if rc != hip_sys::hipSuccess {
                        return Err(format!("standalone page_table init failed ({rc:?})"));
                    }
                }
            }
        }
        // Initialize `verifier_arena` slot 59 (`one_`) to constant `1i32` for `self_commit`
        // (matching `Verifier::init`). Without this, `gdn_step_norm_multi` reads `n_keep = 0`
        // and never commits GDN recurrent state!
        if let Some(va) = objects.verifier_arena.as_ref() {
            let one: i32 = 1;
            let rc = unsafe {
                hip_sys::hipMemcpy(
                    va.slot(59).cast(),
                    (&one as *const i32).cast(),
                    4,
                    hip_sys::hipMemcpyHostToDevice,
                )
            };
            if rc != hip_sys::hipSuccess {
                return Err(format!("standalone verifier one_ init failed ({rc:?})"));
            }
        }
        // SAFETY: `raw_stream` is live on `device` and `r_init` is null (zero-init).
        unsafe {
            objects.zero_sessions_async(std::ptr::null(), raw_stream);
        }
        let (d_res, slot_off_d) = if let Some(cache) = objects.expert_cache.as_ref() {
            let dr = if cache.residency.is_empty() {
                None
            } else {
                Some(
                    DeviceBuf::from_slice(device, &cache.residency)
                        .map_err(|e| format!("standalone d_res upload: {e}"))?,
                )
            };
            let so = if cache.off.is_empty() {
                None
            } else {
                Some(
                    DeviceBuf::from_slice(device, &cache.off)
                        .map_err(|e| format!("standalone slot_off_d upload: {e}"))?,
                )
            };
            (dr, so)
        } else {
            (None, None)
        };
        let max_blob = plan
            .native_experts
            .as_ref()
            .map(|l| l.max_blob_bytes())
            .unwrap_or(0);
        let window_io =
            MappedWindowIo::alloc(device, &plan.model_cfg, sizes.max_t, sizes.plan_i32)?;
        let use_mtp = objects.mtp_arena.is_some();
        let slot_prefill = plan.opts.batch > 0;
        let serve_info = plan.serve_info_template(use_mtp, slot_prefill, false);
        let batch_cfg = plan.batch_config_template(8, sizes.max_t.max(8), 0);
        let gen_info = plan.gen_info_template();
        let n_batch = objects.batch_sessions.len();
        let qcnt = {
            let qn = (plan.model_cfg.n_embd / 32).max(1) as usize;
            let z = vec![0u32; qn];
            DeviceBuf::from_slice(device, &z).ok()
        };
        let (sh_stream, ev_fork, ev_join) = match (
            Stream::new(device),
            talus_hip::Event::disable_timing(device),
            talus_hip::Event::disable_timing(device),
        ) {
            (Ok(s), Ok(f), Ok(j)) => (Some(s), Some(f), Some(j)),
            _ => (None, None, None),
        };
        let mtp_weights = if use_mtp && !plan.opts.mtp.is_empty() && plan.opts.batch > 0 {
            match super::mtp_standalone::StandaloneMtpWeights::load(
                device,
                std::path::Path::new(&plan.opts.mtp),
            ) {
                Ok(w) => {
                    eprintln!(
                        "talus-qwen4exp: standalone MTP weights loaded ({} dense tensors, {} experts, {:.1} MiB)",
                        w.dense_entries.len(),
                        w.experts_meta.n_expert,
                        w.total_bytes() as f64 / (1024.0 * 1024.0)
                    );
                    Some(w)
                }
                Err(e) => {
                    eprintln!("talus-qwen4exp: standalone MTP weights unavailable ({e})");
                    None
                }
            }
        } else {
            None
        };
        let mtp_drafter = if let Some(ref w) = mtp_weights {
            let max_b = (plan.opts.batch.max(1) as usize)
                .min(super::mtp_standalone::StandaloneMtpDrafter::MAX_BATCH);
            let win_len = (plan.opts.mtp_window.max(256) as usize).min(4096);
            match super::mtp_standalone::StandaloneMtpDrafter::new(
                device,
                w,
                max_b,
                win_len,
                &plan.opts.mtp_draft_vocab,
                stream.raw().cast(),
            ) {
                Ok(d) => {
                    eprintln!(
                        "talus-qwen4exp: standalone MTP batch drafter ready (max_batch={max_b}, win_len={win_len})"
                    );
                    Some(d)
                }
                Err(e) => {
                    eprintln!("talus-qwen4exp: standalone MTP drafter unavailable ({e})");
                    None
                }
            }
        } else {
            None
        };
        let n_qsa_l = objects.main_session.qsa_states.len();
        let ts_elems =
            ((plan.model_cfg.idx_block - 1).max(0) * plan.model_cfg.idx_key_dim) as usize;
        let batch_tail_snap = if n_batch > 0 && n_qsa_l > 0 && ts_elems > 0 {
            talus_hip::DeviceBuf::<f32>::alloc(device, n_batch * n_qsa_l * ts_elems).ok()
        } else {
            None
        };
        Ok(Self {
            device,
            stream,
            plan,
            objects,
            window_io,
            d_res,
            slot_off_d,
            ple_scratch: None,
            ple_scratch_bytes: 0,
            qcnt,
            sh_stream,
            ev_fork,
            ev_join,
            plan_i32: sizes.plan_i32,
            max_blob,
            serve_info,
            batch_cfg,
            gen_info,
            p2: None,
            p3: None,
            owned_prefill: None,
            mtp_weights,
            mtp_drafter,
            vision_encoder: None,
            vision_cache: super::vision::VisionRowCache::new(512 << 20),
            main_lane: StandaloneLaneState::default(),
            batch_lanes: vec![StandaloneLaneState::default(); n_batch],
            batch_graphs: std::collections::BTreeMap::new(),
            qsa_ik_norms: Vec::new(),
            batch_tail_snap,
            d_spec_dtok: None,
            d_spec_qbuf: None,
            d_sample_out: None,
            experts_bin_file: None,
            experts_bin_buf: Vec::new(),
        })
    }

    /// Return the active vision M-RoPE offset for `slot` (`0` for text-only prompts).
    #[inline]
    pub fn lane_mrope_offset(&self, slot: Option<usize>) -> i32 {
        match slot {
            None => self.main_lane.mrope_offset,
            Some(idx) => self
                .batch_lanes
                .get(idx)
                .map(|l| l.mrope_offset)
                .unwrap_or(0),
        }
    }

    /// Set the active vision M-RoPE offset for `slot`.
    #[inline]
    pub fn set_lane_mrope_offset(&mut self, slot: Option<usize>, off: i32) {
        match slot {
            None => self.main_lane.mrope_offset = off,
            Some(idx) => {
                if let Some(l) = self.batch_lanes.get_mut(idx) {
                    l.mrope_offset = off;
                }
            }
        }
    }

    /// Boot only if `estimate_boot_bytes(plan, &sizes) <= available_bytes`.
    pub fn boot_checked(
        device: DeviceId,
        plan: Q4EnginePlan,
        sizes: StandaloneSpecSizes,
        available_bytes: u64,
    ) -> Result<Self, String> {
        let est = estimate_boot_bytes(&plan, &sizes);
        if est > available_bytes {
            return Err(format!(
                "standalone boot refused: estimated {} MiB exceeds available {} MiB",
                est >> 20,
                available_bytes >> 20
            ));
        }
        Self::boot(device, plan, sizes)
    }

    /// Synchronize the host [`ExpertCacheArena::residency`] and `off` tables to GPU device buffers.
    pub fn sync_expert_residency(&mut self) -> Result<(), String> {
        let Some(cache) = self.objects.expert_cache.as_ref() else {
            return Ok(());
        };
        if !cache.residency.is_empty() {
            match self.d_res.as_ref() {
                Some(dr) if dr.len() == cache.residency.len() => dr
                    .copy_from_host(&cache.residency)
                    .map_err(|e| format!("standalone d_res sync: {e}"))?,
                _ => {
                    self.d_res = Some(
                        DeviceBuf::from_slice(self.device, &cache.residency)
                            .map_err(|e| format!("standalone d_res alloc: {e}"))?,
                    );
                }
            }
        }
        if !cache.off.is_empty() {
            match self.slot_off_d.as_ref() {
                Some(so) if so.len() == cache.off.len() => so
                    .copy_from_host(&cache.off)
                    .map_err(|e| format!("standalone slot_off_d sync: {e}"))?,
                _ => {
                    self.slot_off_d = Some(
                        DeviceBuf::from_slice(self.device, &cache.off)
                            .map_err(|e| format!("standalone slot_off_d alloc: {e}"))?,
                    );
                }
            }
        }
        Ok(())
    }

    /// Populate every `(layer, expert)` slot of the Rust-owned [`ExpertCacheArena`] from
    /// [`FileSource`] and upload the updated residency table to GPU.
    /// Returns the number of expert blobs filled.
    pub fn populate_expert_cache_all(&mut self) -> Result<usize, String> {
        let n_layers = self.plan.model_cfg.n_layers;
        let n_expert = self.plan.model_cfg.n_expert;
        let (Some(src), Some(cache)) = (
            self.objects.file_source.as_ref(),
            self.objects.expert_cache.as_mut(),
        ) else {
            return Err("standalone: file_source and expert_cache are both required".into());
        };
        let experts_bin = std::path::Path::new(&self.plan.opts.pack).join("experts.bin");
        let mut filled = 0usize;
        if experts_bin.is_file() {
            use std::io::{Read, Seek, SeekFrom};
            let lay = self
                .plan
                .native_experts
                .as_ref()
                .ok_or("standalone: native_experts layout missing for experts.bin")?;
            let mut f = std::fs::File::open(&experts_bin)
                .map_err(|e| format!("standalone: open experts.bin: {e}"))?;
            let mut buf = Vec::new();
            for l in 0..n_layers {
                let row = &lay.rows[l as usize];
                let bb = row.blob_bytes as usize;
                if buf.len() < bb {
                    buf.resize(bb, 0u8);
                }
                f.seek(SeekFrom::Start(row.offset))
                    .map_err(|e| format!("standalone: seek experts.bin layer {l}: {e}"))?;
                for e in 0..n_expert {
                    f.read_exact(&mut buf[..bb])
                        .map_err(|err| format!("standalone: read experts.bin ({l}, {e}): {err}"))?;
                    let slot = cache.admit(l, e);
                    if slot < 0 {
                        return Err(format!(
                            "standalone: expert cache full at ({l}, {e}) after {filled} fills (slots={})",
                            cache.slots
                        ));
                    }
                    cache.fill_slot_blocking(slot, buf.as_ptr(), bb as i64)?;
                    filled += 1;
                }
            }
            self.sync_expert_residency()?;
            return Ok(filled);
        }
        if !src.mapped() {
            src.open(
                &self.plan.opts.pack,
                &self.plan.opts.native_preset,
                n_layers,
                n_expert,
            )?;
        }
        for l in 0..n_layers {
            let bb = cache.blob;
            for e in 0..n_expert {
                let ptr = src.blob(l, e);
                if ptr.is_null() {
                    return Err(format!("standalone: missing expert blob ({l}, {e})"));
                }
                let slot = cache.admit(l, e);
                if slot < 0 {
                    return Err(format!(
                        "standalone: expert cache full at ({l}, {e}) after {filled} fills (slots={})",
                        cache.slots
                    ));
                }
                cache.fill_slot_blocking(slot, ptr, bb)?;
                filled += 1;
            }
        }
        self.sync_expert_residency()?;
        Ok(filled)
    }

    /// True if every `(layer, expert)` in `self.plan.model_cfg` has a resident slot in `expert_cache`.
    pub fn all_experts_resident(&self) -> bool {
        let Some(cache) = self.objects.expert_cache.as_ref() else {
            return false;
        };
        let need =
            (self.plan.model_cfg.n_layers.max(0) * self.plan.model_cfg.n_expert.max(0)) as usize;
        cache.residency.len() >= need && cache.residency[..need].iter().all(|&s| s >= 0)
    }

    /// Graph registry key for `(slot, run_post)` so each lane and MoE mode caches its own HIP graph.
    #[inline]
    pub fn lane_graph_kind(slot: Option<usize>, run_post: bool) -> i32 {
        let base = match slot {
            None => 0,
            Some(idx) => (idx as i32) + 1,
        };
        if run_post {
            base
        } else {
            base + 1000
        }
    }

    /// True if a captured HIP graph for `(kind, t)` is already present in `verifier_arena`.
    pub fn has_verify_graph(&self, kind: i32, t: i32) -> bool {
        self.objects
            .verifier_arena
            .as_ref()
            .and_then(|a| a.graphs.find(kind, t))
            .is_some()
    }

    /// Capture the `t`-token forward pass for `(slot, run_post)` into `verifier_arena.graphs` if not yet cached.
    pub fn ensure_verify_graph_captured(
        &mut self,
        slot: Option<usize>,
        t: i32,
        max_t: i32,
        run_post: bool,
    ) -> Result<i32, String> {
        let kind = Self::lane_graph_kind(slot, run_post);
        if self.has_verify_graph(kind, t) {
            return Ok(kind);
        }
        let cs: *mut std::ffi::c_void = self.stream.raw().cast();
        let n_layers = self.plan.model_cfg.n_layers;
        let p3 = self
            .p3
            .ok_or_else(|| "standalone runtime: stateless P3 launchers not bound".to_string())?;
        let mut rec = self.bind_window_recorder_with_p3(&p3, slot, max_t)?;
        if run_post {
            rec.v.ar_on = 1;
        }
        let prior = unsafe { hip_sys::hipGetLastError() };
        if prior != hip_sys::hipSuccess {
            eprintln!("talus-qwen4exp: cleared prior HIP error before capture: {prior:?}");
        }
        let mut capture_err: Option<String> = None;
        // Record into `verifier_arena.graphs` using the arena's primary stream.
        // SAFETY: `rec` borrows local `p3` (copy of function-pointer table) and only enqueues
        // capture-safe device kernels onto `cs` (`verifier_arena.graphs`'s stream).
        let cap_res = {
            let arena = self
                .objects
                .verifier_arena
                .as_mut()
                .ok_or_else(|| "standalone: verifier_arena not allocated".to_string())?;
            unsafe {
                arena.capture_window(kind, t, || {
                    let run = (|| -> Result<(), String> {
                        rec.begin(t, cs)?;
                        rec.record_inputs()?;
                        for l in 0..n_layers {
                            rec.record_pre(l, 0)?;
                            if run_post {
                                rec.record_post(l, 0)?;
                            }
                        }
                        rec.record_head()
                    })();
                    if let Err(e) = run {
                        capture_err = Some(e);
                    }
                })
            }
        };
        if let Some(e) = capture_err {
            return Err(format!("standalone graph capture(kind={kind}, t={t}): {e}"));
        }
        cap_res?;
        Ok(kind)
    }

    /// Commit `n_keep` tokens (`1..=t`) of GDN conv history + recurrent state after a multi-token
    /// (`t > 1`) verify/prefill window using `tk_qwen4exp_p3_gdn_commit_layers_raw` (1 GPU launch
    /// across all GDN layers, matching `Verifier::capture_commit`).
    pub fn commit_window_slot(
        &mut self,
        slot: Option<usize>,
        t: i32,
        n_keep: i32,
        max_t: i32,
    ) -> Result<(), String> {
        if n_keep <= 0 || t <= 1 {
            return Ok(());
        }
        let va = self
            .objects
            .verifier_arena
            .as_ref()
            .ok_or_else(|| "standalone commit: verifier_arena not allocated".to_string())?;
        let ss = match slot {
            None => &self.objects.main_session,
            Some(idx) => self
                .objects
                .batch_sessions
                .get(idx)
                .ok_or_else(|| format!("standalone commit: batch slot {idx} out of range"))?,
        };
        let cs: *mut std::ffi::c_void = self.stream.raw().cast();
        // Write `n_keep` to `va.slot(3)` (`commit_[0]`).
        let commit_dev = va.slot(3).cast::<i32>();
        let rc = unsafe {
            hip_sys::hipMemcpyAsync(
                commit_dev.cast(),
                (&n_keep as *const i32).cast(),
                4,
                hip_sys::hipMemcpyHostToDevice,
                cs.cast(),
            )
        };
        if rc != hip_sys::hipSuccess {
            return Err(format!("standalone commit n_keep upload failed ({rc:?})"));
        }
        type FnGdnCommitLayers = unsafe extern "C" fn(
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
            i32,
            i32,
            i32,
            i32,
            i32,
            *const i32,
            *mut std::ffi::c_void,
        ) -> i32;
        static GDN_COMMIT_WIN_SYM: std::sync::OnceLock<Result<usize, String>> =
            std::sync::OnceLock::new();
        let sym_addr = *GDN_COMMIT_WIN_SYM
            .get_or_init(|| {
                extern "C" {
                    fn dlsym(
                        handle: *mut std::ffi::c_void,
                        symbol: *const std::ffi::c_char,
                    ) -> *mut std::ffi::c_void;
                }
                let sym = unsafe {
                    dlsym(
                        std::ptr::null_mut(),
                        c"tk_qwen4exp_p3_gdn_commit_layers_raw".as_ptr(),
                    )
                };
                if sym.is_null() {
                    Err("standalone commit: missing tk_qwen4exp_p3_gdn_commit_layers_raw".into())
                } else {
                    Ok(sym as usize)
                }
            })
            .as_ref()
            .map_err(|e| e.clone())?;
        let sym = sym_addr as *mut std::ffi::c_void;
        let f_commit: FnGdnCommitLayers = unsafe { std::mem::transmute_copy(&sym) };
        let c = self.plan.model_cfg;
        let gdn_floats = super::session::gdn_state_floats(&c) as i64;
        let state_floats = c.ssm_state_size * c.ssm_v_heads * c.ssm_state_size;
        let ch = c.ssm_conv_channels;
        let hv = c.ssm_v_heads;
        let hk = c.ssm_k_heads as i32;
        let mt = i64::from(max_t.max(1));
        let qkv_l = va.slot(17).cast::<f32>();
        let h_l = va.slot(18).cast::<f32>();
        let gate_l = va.slot(19).cast::<f32>();
        let beta_l = va.slot(20).cast::<f32>();
        let n_gdn = ss.gdn_alloc.max(0) as i32;
        if n_gdn > 0 {
            let r = unsafe {
                f_commit(
                    ss.gdn_state,
                    gdn_floats,
                    state_floats,
                    qkv_l,
                    mt * ch,
                    h_l,
                    mt * ch,
                    gate_l,
                    beta_l,
                    mt * hv,
                    ch as i32,
                    hk,
                    hv as i32,
                    max_t,
                    n_gdn,
                    commit_dev,
                    cs,
                )
            };
            if r < 0 {
                return Err("standalone commit: gdn_commit_layers failed".into());
            }
        }
        // Roll back PLE history and QSA indexer tails whenever any draft was rejected (`n_keep < t`).
        if n_keep < t {
            let hs = (super::session::NG_HIST as i64 * c.hc * c.n_embd) as usize;
            if hs > 0 && !ss.ple_hist.is_null() {
                let hist_snap = va.slot(60).cast::<f32>();
                let src = unsafe { hist_snap.add((n_keep as usize - 1) * hs) };
                let rc_h = unsafe {
                    hip_sys::hipMemcpyAsync(
                        ss.ple_hist.cast(),
                        src.cast(),
                        hs * 4,
                        hip_sys::hipMemcpyDeviceToDevice,
                        cs.cast(),
                    )
                };
                if rc_h != hip_sys::hipSuccess {
                    return Err(format!(
                        "standalone commit ple_hist restore failed ({rc_h:?})"
                    ));
                }
            }
            static IDX_APPEND_SYM: std::sync::OnceLock<Result<usize, String>> =
                std::sync::OnceLock::new();
            let ix_addr = *IDX_APPEND_SYM
                .get_or_init(|| {
                    extern "C" {
                        fn dlsym(
                            handle: *mut std::ffi::c_void,
                            symbol: *const std::ffi::c_char,
                        ) -> *mut std::ffi::c_void;
                    }
                    let sym = unsafe {
                        dlsym(
                            std::ptr::null_mut(),
                            c"tk_qwen4exp_p3_indexer_append_raw".as_ptr(),
                        )
                    };
                    if sym.is_null() {
                        Err("standalone commit: missing tk_qwen4exp_p3_indexer_append_raw".into())
                    } else {
                        Ok(sym as usize)
                    }
                })
                .as_ref()
                .map_err(|e| e.clone())?;
            let ix_p = ix_addr as *mut std::ffi::c_void;
            type FnIdxAppendRaw = unsafe extern "C" fn(
                *const TkP3QsaRaw,
                *const f32,
                i64,
                *const i32,
                i32,
                i32,
                *const f32,
                f32,
                *mut std::ffi::c_void,
            ) -> i32;
            let idx_append_raw: FnIdxAppendRaw = unsafe { std::mem::transmute_copy(&ix_p) };
            let tail_snap = va.slot(35).cast::<f32>();
            let idx_raw_l = va.slot(28).cast::<f32>();
            if self.qsa_ik_norms.is_empty() {
                let (_, qsa_idx) = self.layer_ordinals();
                let mut norms = Vec::new();
                for (l, &qi) in qsa_idx.iter().enumerate() {
                    if qi < 0 {
                        continue;
                    }
                    let ik_name = format!("blk.{l}.indexer.k_norm.weight");
                    let ptr = self
                        .objects
                        .weights
                        .table
                        .find(&ik_name)
                        .ok_or_else(|| format!("standalone commit: missing {ik_name}"))?
                        .data as usize;
                    norms.push(ptr);
                }
                self.qsa_ik_norms = norms;
            }
            let ss_q = match slot {
                None => &self.objects.main_session,
                Some(idx) => &self.objects.batch_sessions[idx],
            };
            let ts = ((c.idx_block - 1).max(0) * c.idx_key_dim) as usize;
            let id = c.idx_key_dim;
            let eps = c.rms_eps as f32;
            let m_step = self.window_io.m_step.as_device_ptr();
            let sc = super::session::K_STEP_COUNT as i32;
            let page_size = self.plan.session_alloc_options().page_size.max(1) as i32;
            for (qi_u, st) in ss_q.qsa_states.iter().enumerate() {
                if qi_u >= self.qsa_ik_norms.len() {
                    break;
                }
                if ts > 0 && !st.idx_tail.is_null() {
                    let rc_t = unsafe {
                        hip_sys::hipMemcpyAsync(
                            st.idx_tail.cast(),
                            tail_snap.add(qi_u * ts).cast(),
                            ts * 4,
                            hip_sys::hipMemcpyDeviceToDevice,
                            cs.cast(),
                        )
                    };
                    if rc_t != hip_sys::hipSuccess {
                        return Err(format!(
                            "standalone commit idx_tail restore QSA#{qi_u} failed ({rc_t:?})"
                        ));
                    }
                }
                let qr = TkP3QsaRaw {
                    n_head: c.n_head,
                    n_head_kv: c.n_head_kv,
                    head_dim: c.head_dim,
                    n_rot: c.n_rot,
                    idx_q_heads: c.idx_q_heads,
                    idx_key_dim: c.idx_key_dim,
                    idx_block: c.idx_block,
                    idx_top_k: c.idx_top_k,
                    max_cells: st.max_cells,
                    n_pages: st.n_pages,
                    page_size,
                    kv_int8: i32::from(st.kv_int8),
                    kv_q4: st.kv_q4_code(),
                    kv_hybrid: i32::from(st.kv_hybrid),
                    kv_rot: i32::from(st.kv_rot),
                    pad0: 0,
                    k_pool: st.k_pool,
                    v_pool: st.v_pool,
                    k_q: st.k_q,
                    v_q: st.v_q,
                    k_scale: st.k_scale,
                    v_scale: st.v_scale,
                    k_q4: st.k_q4,
                    v_q4: st.v_q4,
                    page_table: st.page_table,
                    idx_tail: st.idx_tail,
                    idx_dead: st.idx_dead,
                    idx_pooled: st.idx_pooled,
                    idx_block_pos: st.idx_block_pos,
                };
                let ik_norm = self.qsa_ik_norms[qi_u] as *const f32;
                let raw = unsafe { idx_raw_l.add((qi_u as i64 * mt * id) as usize) };
                let rc_i =
                    unsafe { idx_append_raw(&qr, raw, id, m_step, sc, n_keep, ik_norm, eps, cs) };
                if rc_i < 0 {
                    return Err(format!(
                        "standalone commit indexer_append QSA#{qi_u} failed"
                    ));
                }
            }
        }
        self.sync_stream()
    }

    /// Hybrid/offloaded & post-eviction expert miss servicing: ensures every expert ID in `ids`
    /// for `layer` is resident in `objects.expert_cache`, reading missing blobs from
    /// `<pack>/experts.bin` (via `pread`) or `objects.file_source`, remapping VMM chunks as needed,
    /// and updating `d_res` on device.
    pub fn ensure_experts_for_layer(&mut self, layer: i64, ids: &[i32]) -> Result<usize, String> {
        use std::os::unix::fs::FileExt;

        let n_layers = self.plan.model_cfg.n_layers;
        let n_expert = self.plan.model_cfg.n_expert;
        let Some(cache) = self.objects.expert_cache.as_mut() else {
            return Err("standalone hybrid: expert_cache not allocated".into());
        };
        let total_slots = cache.slots.max(0) as usize;
        if total_slots == 0 {
            return Err("standalone hybrid: expert_cache has 0 slots".into());
        }
        let layer_row = self
            .plan
            .native_experts
            .as_ref()
            .and_then(|l| l.rows.get(layer as usize))
            .map(|r| (r.offset, r.blob_bytes));
        let blob_bytes = layer_row
            .map(|(_, bb)| bb)
            .unwrap_or(cache.blob.max(0) as u64) as usize;

        // Fast path: check if all routed experts for this layer are already resident before touching I/O.
        let mut any_miss = false;
        for &e in ids {
            if e < 0 || i64::from(e) >= n_expert {
                continue;
            }
            let flat = (layer * n_expert + i64::from(e)) as usize;
            if flat < cache.residency.len() && cache.residency[flat] >= 0 {
                cache.touch(layer, i64::from(e));
            } else {
                any_miss = true;
            }
        }
        if !any_miss {
            return Ok(0);
        }

        // Open backing source lazily: `<pack>/experts.bin` when present, else GGUF-direct FileSource.
        let experts_bin_path = std::path::Path::new(&self.plan.opts.pack).join("experts.bin");
        let use_experts_bin = self.experts_bin_file.is_some() || experts_bin_path.is_file();
        if use_experts_bin && self.experts_bin_file.is_none() {
            let f = std::fs::File::open(&experts_bin_path)
                .map_err(|e| format!("standalone hybrid: open experts.bin: {e}"))?;
            self.experts_bin_file = Some(f);
        }
        if !use_experts_bin {
            let Some(src) = self.objects.file_source.as_ref() else {
                return Err("standalone hybrid: file_source not open".into());
            };
            if !src.mapped() {
                src.open(
                    &self.plan.opts.pack,
                    &self.plan.opts.native_preset,
                    n_layers,
                    n_expert,
                )?;
            }
        }
        if use_experts_bin && self.experts_bin_buf.len() < blob_bytes {
            self.experts_bin_buf.resize(blob_bytes, 0u8);
        }

        let Some(cache) = self.objects.expert_cache.as_mut() else {
            return Err("standalone hybrid: expert_cache not allocated".into());
        };
        let mut misses = 0usize;
        for &e in ids {
            if e < 0 || i64::from(e) >= n_expert {
                continue;
            }
            let flat = (layer * n_expert + i64::from(e)) as usize;
            if flat < cache.residency.len() && cache.residency[flat] >= 0 {
                cache.touch(layer, i64::from(e));
                continue;
            }
            let host_blob: *const u8 = if use_experts_bin {
                let (row_off, _) = layer_row
                    .ok_or("standalone hybrid: native_experts layout missing for experts.bin")?;
                let off = row_off.saturating_add((e as u64) * (blob_bytes as u64));
                self.experts_bin_file
                    .as_ref()
                    .unwrap()
                    .read_exact_at(&mut self.experts_bin_buf[..blob_bytes], off)
                    .map_err(|err| {
                        format!("standalone hybrid: pread experts.bin ({layer}, {e}): {err}")
                    })?;
                self.experts_bin_buf.as_ptr()
            } else {
                let ptr = self
                    .objects
                    .file_source
                    .as_ref()
                    .unwrap()
                    .blob(layer, i64::from(e));
                if ptr.is_null() {
                    return Err(format!(
                        "standalone hybrid: missing blob for layer {layer} expert {e}"
                    ));
                }
                ptr
            };

            let admitted = cache.admit(layer, i64::from(e));
            let victim_slot = if admitted >= 0 {
                admitted as usize
            } else {
                // Pick a victim slot that is not already protecting another expert routed in `ids`.
                let mut s = (flat + misses) % total_slots;
                for _ in 0..total_slots {
                    let protected = ids.iter().any(|&other| {
                        if other < 0 || i64::from(other) >= n_expert {
                            return false;
                        }
                        let oflat = (layer * n_expert + i64::from(other)) as usize;
                        cache.residency.get(oflat).copied() == Some(s as i32)
                    });
                    if !protected {
                        break;
                    }
                    s = (s + 1) % total_slots;
                }
                for entry in cache.residency.iter_mut() {
                    if *entry == s as i32 {
                        *entry = -1;
                    }
                }
                s
            };
            cache.fill_slot_blocking(victim_slot as i32, host_blob, blob_bytes as i64)?;
            if flat < cache.residency.len() {
                cache.residency[flat] = victim_slot as i32;
            }
            cache.touch(layer, i64::from(e));
            misses += 1;
        }
        if misses > 0 {
            self.sync_expert_residency()?;
        }
        Ok(misses)
    }

    /// Run a true batched multi-slot decode step (1 token per slot, `t = slots.len()`) across
    /// multiple active batch slots in a single forward pass, reading dense & expert weights ONCE
    /// for all slots. Returns the `t` greedy argmax token predictions.
    pub fn forward_batch_slots(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[i32],
        max_t: i32,
        run_post: bool,
    ) -> Result<Vec<i32>, String> {
        let t = tokens.len();
        if t == 0 || t != slots.len() || t != positions.len() || (t as i32) > max_t {
            return Err(format!(
                "standalone forward_batch_slots: invalid t={t} max_t={max_t}"
            ));
        }
        let n_embd = self.plan.model_cfg.n_embd.max(1) as usize;
        let ple_on = self.objects.ple_table.is_some() && self.ple_scratch.is_some();
        if ple_on {
            let n_heads = super::weights::ple_reader::PLE_N_HEADS;
            let mut all_rows = vec![0u32; t * n_heads];
            for (i, (&s, &tok)) in slots.iter().zip(tokens.iter()).enumerate() {
                let prev = self.objects.batch_sessions[s].ple_prev;
                let mut rows = [0u32; super::weights::ple_reader::PLE_N_HEADS];
                super::weights::ple::ngram_rows_one(tok, prev, &mut rows);
                all_rows[i * n_heads..(i + 1) * n_heads].copy_from_slice(&rows);
                let next_prev = [prev[1], tok];
                self.objects.batch_sessions[s].ple_prev = next_prev;
                self.objects.batch_sessions[s].ple_token = tok;
                self.batch_lanes[s].ple_prev = next_prev;
                self.batch_lanes[s].ple_token = tok;
            }
            let ple_host = self.window_io.m_ple.as_mut_slice();
            self.objects.ple_table.as_ref().unwrap().gather_batch(
                &all_rows,
                t,
                &mut ple_host[..t * n_embd],
            )?;
        }
        let nh = self.plan.model_cfg.n_head.max(1) as usize;
        let nkv = self.plan.model_cfg.n_head_kv.max(1) as usize;
        let iq = self.plan.model_cfg.idx_q_heads.max(1) as usize;
        let max_t_u = max_t.max(1) as usize;
        let sc = super::session::K_STEP_COUNT;
        for (i, (&tok, &pos)) in tokens.iter().zip(positions.iter()).enumerate() {
            self.window_io.m_tok.as_mut_slice()[i] = tok;
            let n_kv = pos + 1;
            let n_bid = n_kv / self.plan.model_cfg.idx_block.max(1) as i32;
            let width = super::session::qsa_selection_width(
                i64::from(n_kv),
                self.plan.model_cfg.idx_top_k,
                self.plan.model_cfg.idx_block,
            ) as i32;
            let ms = self.window_io.m_step.as_mut_slice();
            ms[i * sc] = pos;
            ms[i * sc + 1] = n_kv;
            ms[i * sc + 2] = n_bid;
            ms[i * sc + 3] = width;
            let moff = self.lane_mrope_offset(Some(slots[i]));
            self.window_io
                .set_row_pos(i, (pos + moff).max(0), max_t_u, nh, nkv, iq);
        }
        let use_graph = std::env::var("TALUS_FN_NO_GRAPH").ok().as_deref() != Some("1")
            && std::env::var("TALUS_FN_BATCH_NO_GRAPH").ok().as_deref() != Some("1");
        let graph_key = (slots.to_vec(), run_post);
        let raw_stream: hip_sys::hipStream_t = self.stream.raw();
        if use_graph {
            if let Some(g) = self.batch_graphs.get(&graph_key) {
                unsafe { g.launch(raw_stream)? };
                if !g.wait_ms(30_000) {
                    return Err("standalone batch graph launch timed out".into());
                }
                return Ok(self.window_io.m_out.as_slice()[..t].to_vec());
            }
        }
        static BATCH_SYMS: std::sync::OnceLock<Result<(usize, usize, usize), String>> =
            std::sync::OnceLock::new();
        let (sym_addr, conv_addr, step_addr) = BATCH_SYMS
            .get_or_init(|| {
                extern "C" {
                    fn dlsym(
                        handle: *mut std::ffi::c_void,
                        symbol: *const std::ffi::c_char,
                    ) -> *mut std::ffi::c_void;
                }
                let sym = unsafe {
                    dlsym(
                        std::ptr::null_mut(),
                        c"tk_qwen4exp_p3_kv_append_batch_raw".as_ptr(),
                    )
                };
                if sym.is_null() {
                    return Err(
                        "standalone batch: missing tk_qwen4exp_p3_kv_append_batch_raw".into(),
                    );
                }
                let conv_commit_sym = unsafe {
                    dlsym(
                        std::ptr::null_mut(),
                        c"tk_qwen4exp_p3_gdn_conv_l2_batch_slots_commit".as_ptr(),
                    )
                };
                let step_commit_sym = unsafe {
                    dlsym(
                        std::ptr::null_mut(),
                        c"tk_qwen4exp_p3_gdn_step_norm_batch_slots_commit".as_ptr(),
                    )
                };
                if conv_commit_sym.is_null() || step_commit_sym.is_null() {
                    return Err("standalone batch: missing gdn_*_batch_slots_commit symbols".into());
                }
                Ok((
                    sym as usize,
                    conv_commit_sym as usize,
                    step_commit_sym as usize,
                ))
            })
            .clone()?;
        let sym = sym_addr as *mut std::ffi::c_void;
        let conv_commit_sym = conv_addr as *mut std::ffi::c_void;
        let step_commit_sym = step_addr as *mut std::ffi::c_void;
        let n_batch = self.objects.batch_sessions.len();
        let mut gdn_states = Vec::with_capacity(n_batch);
        let mut ple_hists = Vec::with_capacity(n_batch);
        let mut qsa_list = Vec::with_capacity(n_batch);
        for s in 0..n_batch {
            let ss = &self.objects.batch_sessions[s];
            gdn_states.push(ss.gdn_state);
            ple_hists.push(ss.ple_hist);
            qsa_list.push(
                self.standalone_qsa_for_slot(Some(s))?
                    .ok_or_else(|| format!("standalone batch: missing qsa for slot {s}"))?,
            );
        }
        let brow_i32: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
        let p3 = self
            .p3
            .ok_or_else(|| "standalone batch: P3 launchers not bound".to_string())?;
        let mut rec = self.bind_window_recorder_with_p3(&p3, Some(slots[0]), max_t)?;
        rec.v.batch_rec = 1;
        rec.v.brow = brow_i32.as_ptr();
        rec.v.n_slots = n_batch as i32;
        if run_post {
            rec.v.ar_on = 1;
        }
        rec.set_standalone_batch(super::decode::StandaloneBatchSlots {
            gdn_states,
            ple_hists,
            qsa: qsa_list,
            kv_append_batch_raw: unsafe { std::mem::transmute_copy(&sym) },
            gdn_conv_l2_batch_slots_commit: Some(unsafe {
                std::mem::transmute_copy(&conv_commit_sym)
            }),
            gdn_step_norm_batch_slots_commit: Some(unsafe {
                std::mem::transmute_copy(&step_commit_sym)
            }),
        });
        let cs: *mut std::ffi::c_void = self.stream.raw().cast();
        let n_layers = self.plan.model_cfg.n_layers;
        if use_graph {
            let mut g = talus_hip::graph::CapturedGraph::new();
            let prior = unsafe { hip_sys::hipGetLastError() };
            if prior != hip_sys::hipSuccess {
                eprintln!(
                    "talus-qwen4exp: cleared prior HIP error before batch graph capture: {prior:?}"
                );
            }
            let cap_res = (|| -> Result<(), String> {
                unsafe { g.begin(raw_stream)? };
                let body = (|| -> Result<(), String> {
                    rec.begin(t as i32, cs)?;
                    rec.record_inputs()?;
                    for l in 0..n_layers {
                        rec.record_pre(l, 0)?;
                        if run_post {
                            rec.record_post(l, 0)?;
                        }
                    }
                    rec.record_head()
                })();
                let end_res = unsafe { g.end(raw_stream) };
                body?;
                end_res
            })();
            if cap_res.is_ok() && g.is_recorded() {
                unsafe { g.launch(raw_stream)? };
                if !g.wait_ms(30_000) {
                    return Err("standalone batch graph initial launch timed out".into());
                }
                self.batch_graphs.insert(graph_key, g);
                return Ok(self.window_io.m_out.as_slice()[..t].to_vec());
            }
            eprintln!(
                "talus-qwen4exp: batch graph capture({graph_key:?}) fallback to eager: {:?}",
                cap_res.err()
            );
        }
        rec.begin(t as i32, cs)?;
        rec.record_inputs()?;
        for l in 0..n_layers {
            rec.record_pre(l, 0)?;
            if run_post {
                rec.record_post(l, 0)?;
            }
        }
        rec.record_head()?;
        self.sync_stream()?;
        Ok(self.window_io.m_out.as_slice()[..t].to_vec())
    }

    /// Read-only multi-token batched speculative verification across multiple active batch slots.
    /// Each entry in `windows` is `(slot_idx, tokens, pos0)`. GDN conv & recurrent state are NOT
    /// committed during the forward pass; call [`Self::commit_batch_slot`] for each slot with its
    /// accepted `n_keep` (`1..=tokens.len()`). Returns `(preds, ver_r_base)`.
    pub fn forward_batch_slots_verify(
        &mut self,
        windows: &[(usize, &[i32], i32)],
        max_t: i32,
        run_post: bool,
    ) -> Result<(Vec<i32>, *const f32), String> {
        let total_t: usize = windows.iter().map(|(_, w, _)| w.len()).sum();
        if windows.is_empty() || total_t == 0 || (total_t as i32) > max_t {
            return Err(format!(
                "standalone forward_batch_slots_verify: invalid total_t={total_t} max_t={max_t}"
            ));
        }
        let n_embd = self.plan.model_cfg.n_embd.max(1) as usize;
        let ple_on = self.objects.ple_table.is_some() && self.ple_scratch.is_some();
        if ple_on {
            let n_heads = super::weights::ple_reader::PLE_N_HEADS;
            let mut all_rows = vec![0u32; total_t * n_heads];
            let mut row = 0usize;
            for &(s, toks, _) in windows {
                let mut prev = self.objects.batch_sessions[s].ple_prev;
                for &tok in toks {
                    let mut rows = [0u32; super::weights::ple_reader::PLE_N_HEADS];
                    super::weights::ple::ngram_rows_one(tok, prev, &mut rows);
                    all_rows[row * n_heads..(row + 1) * n_heads].copy_from_slice(&rows);
                    prev = [prev[1], tok];
                    row += 1;
                }
            }
            let ple_host = self.window_io.m_ple.as_mut_slice();
            self.objects.ple_table.as_ref().unwrap().gather_batch(
                &all_rows,
                total_t,
                &mut ple_host[..total_t * n_embd],
            )?;
        }
        let nh = self.plan.model_cfg.n_head.max(1) as usize;
        let nkv = self.plan.model_cfg.n_head_kv.max(1) as usize;
        let iq = self.plan.model_cfg.idx_q_heads.max(1) as usize;
        let max_t_u = max_t.max(1) as usize;
        let sc = super::session::K_STEP_COUNT;
        let mut brow_i32 = Vec::with_capacity(total_t);
        let mut row = 0usize;
        for &(s, toks, pos0) in windows {
            for (j, &tok) in toks.iter().enumerate() {
                let pos = pos0 + j as i32;
                self.window_io.m_tok.as_mut_slice()[row] = tok;
                let n_kv = pos + 1;
                let n_bid = n_kv / self.plan.model_cfg.idx_block.max(1) as i32;
                let width = super::session::qsa_selection_width(
                    i64::from(n_kv),
                    self.plan.model_cfg.idx_top_k,
                    self.plan.model_cfg.idx_block,
                ) as i32;
                let ms = self.window_io.m_step.as_mut_slice();
                ms[row * sc] = pos;
                ms[row * sc + 1] = n_kv;
                ms[row * sc + 2] = n_bid;
                ms[row * sc + 3] = width;
                let moff = self.lane_mrope_offset(Some(s));
                self.window_io
                    .set_row_pos(row, (pos + moff).max(0), max_t_u, nh, nkv, iq);
                brow_i32.push(s as i32);
                row += 1;
            }
        }
        let ev_prof = std::env::var("TALUS_BATCH_EVPROF").ok().as_deref() == Some("1");
        let use_graph = !ev_prof
            && std::env::var("TALUS_FN_NO_GRAPH").ok().as_deref() != Some("1")
            && std::env::var("TALUS_FN_BATCH_NO_GRAPH").ok().as_deref() != Some("1");
        let graph_key = (
            brow_i32.iter().map(|&x| x as usize).collect::<Vec<_>>(),
            run_post,
        );
        let raw_stream: hip_sys::hipStream_t = self.stream.raw();
        let r_base = self
            .objects
            .verifier_arena
            .as_ref()
            .ok_or_else(|| "standalone batch verify: verifier_arena not allocated".to_string())?
            .slot(6)
            .cast::<f32>();
        if use_graph && graph_key.0.len() > windows.len() {
            // Only reuse cached read-only graphs for multi-token verify keys (never collide with
            // single-token commit=true graphs in `batch_graphs` since those have len == windows.len()).
            if let Some(g) = self.batch_graphs.get(&graph_key) {
                unsafe { g.launch(raw_stream)? };
                if !g.wait_ms(30_000) {
                    return Err("standalone batch verify graph launch timed out".into());
                }
                super::dflash::note_ver_run(r_base);
                return Ok((self.window_io.m_out.as_slice()[..total_t].to_vec(), r_base));
            }
        }
        static KV_BATCH_SYM: std::sync::OnceLock<Result<usize, String>> =
            std::sync::OnceLock::new();
        let sym_addr = *KV_BATCH_SYM
            .get_or_init(|| {
                extern "C" {
                    fn dlsym(
                        handle: *mut std::ffi::c_void,
                        symbol: *const std::ffi::c_char,
                    ) -> *mut std::ffi::c_void;
                }
                let sym = unsafe {
                    dlsym(
                        std::ptr::null_mut(),
                        c"tk_qwen4exp_p3_kv_append_batch_raw".as_ptr(),
                    )
                };
                if sym.is_null() {
                    Err(
                        "standalone batch verify: missing tk_qwen4exp_p3_kv_append_batch_raw"
                            .into(),
                    )
                } else {
                    Ok(sym as usize)
                }
            })
            .as_ref()
            .map_err(|e| e.clone())?;
        let sym = sym_addr as *mut std::ffi::c_void;
        let n_batch = self.objects.batch_sessions.len();
        let mut gdn_states = Vec::with_capacity(n_batch);
        let mut ple_hists = Vec::with_capacity(n_batch);
        let mut qsa_list = Vec::with_capacity(n_batch);
        for s in 0..n_batch {
            let ss = &self.objects.batch_sessions[s];
            gdn_states.push(ss.gdn_state);
            ple_hists.push(ss.ple_hist);
            qsa_list.push(
                self.standalone_qsa_for_slot(Some(s))?
                    .ok_or_else(|| format!("standalone batch verify: missing qsa for slot {s}"))?,
            );
        }
        let p3 = self
            .p3
            .ok_or_else(|| "standalone batch verify: P3 launchers not bound".to_string())?;
        let mut rec = self.bind_window_recorder_with_p3(&p3, Some(windows[0].0), max_t)?;
        rec.v.batch_rec = 1;
        rec.v.brow = brow_i32.as_ptr();
        rec.v.n_slots = n_batch as i32;
        if run_post {
            rec.v.ar_on = 1;
        }
        // Read-only GDN: commit happens per-slot via `commit_batch_slot` after verification.
        rec.set_standalone_batch(super::decode::StandaloneBatchSlots {
            gdn_states,
            ple_hists,
            qsa: qsa_list,
            kv_append_batch_raw: unsafe { std::mem::transmute_copy(&sym) },
            gdn_conv_l2_batch_slots_commit: None,
            gdn_step_norm_batch_slots_commit: None,
        });
        let cs: *mut std::ffi::c_void = self.stream.raw().cast();
        let n_layers = self.plan.model_cfg.n_layers;
        if use_graph && graph_key.0.len() > windows.len() {
            let mut g = talus_hip::graph::CapturedGraph::new();
            let cap_res = (|| -> Result<(), String> {
                unsafe { g.begin(raw_stream)? };
                let body = (|| -> Result<(), String> {
                    rec.begin(total_t as i32, cs)?;
                    rec.record_inputs()?;
                    for l in 0..n_layers {
                        rec.record_pre(l, 0)?;
                        if run_post {
                            rec.record_post(l, 0)?;
                        }
                    }
                    rec.record_head()
                })();
                let end_res = unsafe { g.end(raw_stream) };
                body?;
                end_res
            })();
            if cap_res.is_ok() && g.is_recorded() {
                unsafe { g.launch(raw_stream)? };
                if !g.wait_ms(30_000) {
                    return Err("standalone batch verify graph initial launch timed out".into());
                }
                self.batch_graphs.insert(graph_key, g);
                super::dflash::note_ver_run(r_base);
                return Ok((self.window_io.m_out.as_slice()[..total_t].to_vec(), r_base));
            } else if let Err(ref e) = cap_res {
                if std::env::var("TALUS_BATCH_PROF").ok().as_deref() == Some("1") {
                    eprintln!(
                        "[batch_graph] verify capture failed total_t={total_t} c={}: {e}",
                        windows.len()
                    );
                }
            }
        }
        if ev_prof {
            let mut evs: Vec<(usize, hip_sys::hipEvent_t)> = Vec::new();
            let mut mark = |ph: usize| {
                let mut ev: hip_sys::hipEvent_t = std::ptr::null_mut();
                if unsafe { hip_sys::hipEventCreate(&mut ev) } == hip_sys::hipSuccess {
                    let _ = unsafe { hip_sys::hipEventRecord(ev, raw_stream) };
                    evs.push((ph, ev));
                }
            };
            let (_, qsa_idx) = self.layer_ordinals();
            rec.begin(total_t as i32, cs)?;
            mark(0); // inputs
            rec.record_inputs()?;
            for l in 0..n_layers {
                let ph_pre = if l == 1 {
                    1 // L1 (includes PLE)
                } else if qsa_idx[l as usize] >= 0 {
                    3 // QSA pre
                } else {
                    2 // GDN pre
                };
                mark(ph_pre);
                rec.record_pre(l, 0)?;
                if run_post {
                    mark(4); // post (MoE)
                    rec.record_post(l, 0)?;
                }
            }
            mark(5); // head
            rec.record_head()?;
            mark(6); // end
            self.sync_stream()?;
            let mut ms = [0.0f64; 6];
            for i in 0..evs.len().saturating_sub(1) {
                let mut dt = 0.0f32;
                if unsafe { hip_sys::hipEventElapsedTime(&mut dt, evs[i].1, evs[i + 1].1) }
                    == hip_sys::hipSuccess
                    && evs[i].0 < ms.len()
                {
                    ms[evs[i].0] += dt as f64;
                }
            }
            for &(_, ev) in &evs {
                let _ = unsafe { hip_sys::hipEventDestroy(ev) };
            }
            let tot: f64 = ms.iter().sum();
            eprintln!(
                "[batch_ev] c={} total_t={total_t} gpu={tot:.2}ms inp={:.2} l1_ple={:.2} gdn_pre={:.2} qsa_pre={:.2} post={:.2} head={:.2}",
                windows.len(),
                ms[0],
                ms[1],
                ms[2],
                ms[3],
                ms[4],
                ms[5]
            );
        } else {
            rec.begin(total_t as i32, cs)?;
            rec.record_inputs()?;
            for l in 0..n_layers {
                rec.record_pre(l, 0)?;
                if run_post {
                    rec.record_post(l, 0)?;
                }
            }
            rec.record_head()?;
            self.sync_stream()?;
        }
        super::dflash::note_ver_run(r_base);
        Ok((self.window_io.m_out.as_slice()[..total_t].to_vec(), r_base))
    }

    /// Commit `n_keep` accepted tokens across 1..=8 batch slots in ONE batched launch (2 GPU kernels
    /// total instead of `2 * n_slots` sequential launches), then restore each slot's `ple_hist`.
    pub fn commit_batch_slots(
        &mut self,
        items: &[(usize, usize, i32, i32)],
        max_t: i32,
    ) -> Result<(), String> {
        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 || items.len() > 8 {
            for &(slot, row0, n_keep, _win_len) in items {
                self.commit_batch_slot(slot, row0, n_keep, max_t)?;
            }
            return Ok(());
        }
        type FnGdnCommitBatch = unsafe extern "C" fn(
            *const *mut f32,
            i64,
            i64,
            *const *const f32,
            i64,
            *const *const f32,
            i64,
            *const *const f32,
            *const *const f32,
            i64,
            *const i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            *mut std::ffi::c_void,
        ) -> i32;
        static SYM: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let sym_opt = *SYM.get_or_init(|| {
            extern "C" {
                fn dlsym(
                    handle: *mut std::ffi::c_void,
                    symbol: *const std::ffi::c_char,
                ) -> *mut std::ffi::c_void;
            }
            let p = unsafe {
                dlsym(
                    std::ptr::null_mut(),
                    c"tk_qwen4exp_p3_gdn_commit_layers_batch_slots_raw".as_ptr(),
                )
            };
            if p.is_null() {
                None
            } else {
                Some(p as usize)
            }
        });
        let Some(sym_addr) = sym_opt else {
            for &(slot, row0, n_keep, _win_len) in items {
                self.commit_batch_slot(slot, row0, n_keep, max_t)?;
            }
            return Ok(());
        };
        let va =
            self.objects.verifier_arena.as_ref().ok_or_else(|| {
                "standalone batch commit: verifier_arena not allocated".to_string()
            })?;
        let mc = self.plan.model_cfg;
        let ch = mc.ssm_conv_channels as usize;
        let hv = mc.ssm_v_heads as usize;
        let hk = mc.ssm_k_heads as usize;
        let gdn_floats = super::session::gdn_state_floats(&mc) as i64;
        let state_floats = mc.ssm_state_size * mc.ssm_v_heads * mc.ssm_state_size;
        let mt = max_t.max(1) as usize;
        let qkv_stride = mt * ch;
        let h_stride = mt * ch;
        let gb_stride = mt * hv;
        let mut states = [std::ptr::null_mut::<f32>(); 8];
        let mut qkvs = [std::ptr::null::<f32>(); 8];
        let mut hs = [std::ptr::null::<f32>(); 8];
        let mut gates = [std::ptr::null::<f32>(); 8];
        let mut betas = [std::ptr::null::<f32>(); 8];
        let mut keeps = [0i32; 8];
        let mut n_gdn = 0i32;
        for (i, &(slot, row0, n_keep, _win_len)) in items.iter().enumerate() {
            let ss = self
                .objects
                .batch_sessions
                .get(slot)
                .ok_or_else(|| format!("standalone batch commit: slot {slot} out of range"))?;
            n_gdn = n_gdn.max(ss.gdn_alloc.max(0) as i32);
            states[i] = ss.gdn_state;
            qkvs[i] = unsafe { va.slot(17).cast::<f32>().add(row0 * ch) };
            hs[i] = unsafe { va.slot(18).cast::<f32>().add(row0 * ch) };
            gates[i] = unsafe { va.slot(19).cast::<f32>().add(row0 * hv) };
            betas[i] = unsafe { va.slot(20).cast::<f32>().add(row0 * hv) };
            keeps[i] = n_keep;
        }
        let cs: *mut std::ffi::c_void = self.stream.raw().cast();
        if n_gdn > 0 {
            let f: FnGdnCommitBatch = unsafe { std::mem::transmute_copy(&sym_addr) };
            let rc = unsafe {
                f(
                    states.as_ptr(),
                    gdn_floats,
                    state_floats,
                    qkvs.as_ptr(),
                    qkv_stride as i64,
                    hs.as_ptr(),
                    h_stride as i64,
                    gates.as_ptr(),
                    betas.as_ptr(),
                    gb_stride as i64,
                    keeps.as_ptr(),
                    items.len() as i32,
                    ch as i32,
                    hk as i32,
                    hv as i32,
                    n_gdn,
                    cs,
                )
            };
            if rc != 0 {
                return Err(
                    "standalone batch commit: gdn_commit_layers_batch_slots_raw failed".into(),
                );
            }
        }
        // Restore each slot's `ple_hist` from its accepted row in `hist_snap`.
        let hist_floats = (super::session::NG_HIST as i64 * mc.hc * mc.n_embd) as usize;
        let idx_raw_l = va.slot(28).cast::<f32>();
        if hist_floats > 0 {
            let snap_base = va.slot(60).cast::<f32>();
            for &(slot, row0, n_keep, _win_len) in items {
                if n_keep <= 0 {
                    continue;
                }
                let ss = &self.objects.batch_sessions[slot];
                if ss.ple_hist.is_null() {
                    continue;
                }
                let src = unsafe { snap_base.add((row0 + n_keep as usize - 1) * hist_floats) };
                let rc_h = unsafe {
                    hip_sys::hipMemcpyAsync(
                        ss.ple_hist.cast(),
                        src.cast(),
                        hist_floats * 4,
                        hip_sys::hipMemcpyDeviceToDevice,
                        cs.cast(),
                    )
                };
                if rc_h != hip_sys::hipSuccess {
                    return Err(format!(
                        "standalone batch commit ple_hist restore failed ({rc_h:?})"
                    ));
                }
            }
        }
        // Roll back QSA indexer tails for any slot that rejected >= 1 draft (`n_keep < win_len`).
        let any_reject = items.iter().any(|&(_, _, nk, wl)| nk > 0 && nk < wl);
        if any_reject {
            if let Some(tsb_ptr) = self.batch_tail_snap.as_ref().map(|b| b.as_ptr()) {
                static IDX_APPEND_BSYM: std::sync::OnceLock<Result<usize, String>> =
                    std::sync::OnceLock::new();
                let ix_addr = *IDX_APPEND_BSYM
                    .get_or_init(|| {
                        extern "C" {
                            fn dlsym(
                                handle: *mut std::ffi::c_void,
                                symbol: *const std::ffi::c_char,
                            ) -> *mut std::ffi::c_void;
                        }
                        let sym = unsafe {
                            dlsym(
                                std::ptr::null_mut(),
                                c"tk_qwen4exp_p3_indexer_append_raw".as_ptr(),
                            )
                        };
                        if sym.is_null() {
                            Err("standalone batch commit: missing tk_qwen4exp_p3_indexer_append_raw"
                                .into())
                        } else {
                            Ok(sym as usize)
                        }
                    })
                    .as_ref()
                    .map_err(|e| e.clone())?;
                let ix_p = ix_addr as *mut std::ffi::c_void;
                type FnIdxAppendRaw = unsafe extern "C" fn(
                    *const TkP3QsaRaw,
                    *const f32,
                    i64,
                    *const i32,
                    i32,
                    i32,
                    *const f32,
                    f32,
                    *mut std::ffi::c_void,
                ) -> i32;
                let idx_append_raw: FnIdxAppendRaw = unsafe { std::mem::transmute_copy(&ix_p) };
                if self.qsa_ik_norms.is_empty() {
                    let (_, qsa_idx) = self.layer_ordinals();
                    let mut norms = Vec::new();
                    for (l, &qi) in qsa_idx.iter().enumerate() {
                        if qi < 0 {
                            continue;
                        }
                        let ik_name = format!("blk.{l}.indexer.k_norm.weight");
                        let ptr = self
                            .objects
                            .weights
                            .table
                            .find(&ik_name)
                            .ok_or_else(|| format!("standalone batch commit: missing {ik_name}"))?
                            .data as usize;
                        norms.push(ptr);
                    }
                    self.qsa_ik_norms = norms;
                }
                let ts = ((mc.idx_block - 1).max(0) * mc.idx_key_dim) as usize;
                let id = mc.idx_key_dim;
                let eps = mc.rms_eps as f32;
                let sc = super::session::K_STEP_COUNT as i32;
                let m_step = self.window_io.m_step.as_device_ptr();
                let page_size = self.plan.session_alloc_options().page_size.max(1) as i32;
                let n_qsa_l = self.objects.main_session.qsa_states.len();
                for &(slot, row0, n_keep, win_len) in items {
                    if n_keep <= 0 || n_keep >= win_len {
                        continue;
                    }
                    let ss = &self.objects.batch_sessions[slot];
                    let step_row = unsafe { m_step.add(row0 * (sc as usize)) };
                    for (qi_u, st) in ss.qsa_states.iter().enumerate() {
                        if qi_u >= self.qsa_ik_norms.len() {
                            break;
                        }
                        if ts > 0 && !st.idx_tail.is_null() {
                            let src = unsafe { tsb_ptr.add((slot * n_qsa_l + qi_u) * ts) };
                            let rc_t = unsafe {
                                hip_sys::hipMemcpyAsync(
                                    st.idx_tail.cast(),
                                    src.cast(),
                                    ts * 4,
                                    hip_sys::hipMemcpyDeviceToDevice,
                                    cs.cast(),
                                )
                            };
                            if rc_t != hip_sys::hipSuccess {
                                return Err(format!(
                                    "standalone batch commit idx_tail restore s={slot} QSA#{qi_u} failed ({rc_t:?})"
                                ));
                            }
                        }
                        let qr = TkP3QsaRaw {
                            n_head: mc.n_head,
                            n_head_kv: mc.n_head_kv,
                            head_dim: mc.head_dim,
                            n_rot: mc.n_rot,
                            idx_q_heads: mc.idx_q_heads,
                            idx_key_dim: mc.idx_key_dim,
                            idx_block: mc.idx_block,
                            idx_top_k: mc.idx_top_k,
                            max_cells: st.max_cells,
                            n_pages: st.n_pages,
                            page_size,
                            kv_int8: i32::from(st.kv_int8),
                            kv_q4: st.kv_q4_code(),
                            kv_hybrid: i32::from(st.kv_hybrid),
                            kv_rot: i32::from(st.kv_rot),
                            pad0: 0,
                            k_pool: st.k_pool,
                            v_pool: st.v_pool,
                            k_q: st.k_q,
                            v_q: st.v_q,
                            k_scale: st.k_scale,
                            v_scale: st.v_scale,
                            k_q4: st.k_q4,
                            v_q4: st.v_q4,
                            page_table: st.page_table,
                            idx_tail: st.idx_tail,
                            idx_dead: st.idx_dead,
                            idx_pooled: st.idx_pooled,
                            idx_block_pos: st.idx_block_pos,
                        };
                        let ik_norm = self.qsa_ik_norms[qi_u] as *const f32;
                        let raw =
                            unsafe { idx_raw_l.add(((qi_u * mt + row0) as i64 * id) as usize) };
                        let rc_i = unsafe {
                            idx_append_raw(&qr, raw, id, step_row, sc, n_keep, ik_norm, eps, cs)
                        };
                        if rc_i < 0 {
                            return Err(format!(
                                "standalone batch commit indexer_append s={slot} QSA#{qi_u} failed"
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Commit `n_keep` accepted tokens starting at batch row `row0` for batch `slot`:
    /// advances GDN conv/recurrent state across all GDN layers in 1 launch and restores `ple_hist`
    /// from `hist_snap[(row0 + n_keep - 1) * hs]`.
    pub fn commit_batch_slot(
        &mut self,
        slot: usize,
        row0: usize,
        n_keep: i32,
        max_t: i32,
    ) -> Result<(), String> {
        if n_keep <= 0 {
            return Ok(());
        }
        let va =
            self.objects.verifier_arena.as_ref().ok_or_else(|| {
                "standalone batch commit: verifier_arena not allocated".to_string()
            })?;
        let ss = self
            .objects
            .batch_sessions
            .get(slot)
            .ok_or_else(|| format!("standalone batch commit: slot {slot} out of range"))?;
        let cs: *mut std::ffi::c_void = self.stream.raw().cast();
        // Pre-populated device lookup table [0..=32] eliminates pageable-stack H2D syncs per slot.
        static COMMIT_LUT: std::sync::OnceLock<Result<talus_hip::DeviceBuf<i32>, String>> =
            std::sync::OnceLock::new();
        let lut = COMMIT_LUT
            .get_or_init(|| {
                let host: Vec<i32> = (0..=32).collect();
                talus_hip::DeviceBuf::<i32>::from_slice(self.device, &host)
                    .map_err(|e| format!("standalone batch commit LUT alloc failed: {e}"))
            })
            .as_ref()
            .map_err(|e| e.clone())?;
        let commit_dev = unsafe { lut.as_ptr().add((n_keep.clamp(0, 32)) as usize) };
        type FnGdnCommitLayers = unsafe extern "C" fn(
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
            i32,
            i32,
            i32,
            i32,
            i32,
            *const i32,
            *mut std::ffi::c_void,
        ) -> i32;
        static GDN_COMMIT_SYM: std::sync::OnceLock<Result<usize, String>> =
            std::sync::OnceLock::new();
        let sym_addr = *GDN_COMMIT_SYM
            .get_or_init(|| {
                extern "C" {
                    fn dlsym(
                        handle: *mut std::ffi::c_void,
                        symbol: *const std::ffi::c_char,
                    ) -> *mut std::ffi::c_void;
                }
                let sym = unsafe {
                    dlsym(
                        std::ptr::null_mut(),
                        c"tk_qwen4exp_p3_gdn_commit_layers_raw".as_ptr(),
                    )
                };
                if sym.is_null() {
                    Err(
                        "standalone batch commit: missing tk_qwen4exp_p3_gdn_commit_layers_raw"
                            .into(),
                    )
                } else {
                    Ok(sym as usize)
                }
            })
            .as_ref()
            .map_err(|e| e.clone())?;
        let f_commit: FnGdnCommitLayers =
            unsafe { std::mem::transmute_copy(&(sym_addr as *mut std::ffi::c_void)) };
        let c = &self.plan.model_cfg;
        let gdn_floats = super::session::gdn_state_floats(c) as i64;
        let state_floats = c.ssm_state_size * c.ssm_v_heads * c.ssm_state_size;
        let ch = c.ssm_conv_channels;
        let hv = c.ssm_v_heads;
        let hk = c.ssm_k_heads as i32;
        let mt = i64::from(max_t.max(1));
        let r0 = row0 as i64;
        let qkv_l = unsafe { va.slot(17).cast::<f32>().offset((r0 * ch) as isize) };
        let h_l = unsafe { va.slot(18).cast::<f32>().offset((r0 * ch) as isize) };
        let gate_l = unsafe { va.slot(19).cast::<f32>().offset((r0 * hv) as isize) };
        let beta_l = unsafe { va.slot(20).cast::<f32>().offset((r0 * hv) as isize) };
        let n_gdn = ss.gdn_alloc.max(0) as i32;
        if n_gdn > 0 {
            let r = unsafe {
                f_commit(
                    ss.gdn_state,
                    gdn_floats,
                    state_floats,
                    qkv_l,
                    mt * ch,
                    h_l,
                    mt * ch,
                    gate_l,
                    beta_l,
                    mt * hv,
                    ch as i32,
                    hk,
                    hv as i32,
                    max_t,
                    n_gdn,
                    commit_dev,
                    cs,
                )
            };
            if r < 0 {
                return Err("standalone batch commit: gdn_commit_layers failed".into());
            }
        }
        // Restore `ple_hist` from `hist_snap[(row0 + n_keep - 1) * hs]`.
        let hs = (super::session::NG_HIST as i64 * c.hc * c.n_embd) as usize;
        if hs > 0 && !ss.ple_hist.is_null() {
            let snap_row = row0 + (n_keep as usize) - 1;
            let src = unsafe { va.slot(60).cast::<f32>().add(snap_row * hs) };
            let rc = unsafe {
                hip_sys::hipMemcpyAsync(
                    ss.ple_hist.cast(),
                    src.cast(),
                    hs * 4,
                    hip_sys::hipMemcpyDeviceToDevice,
                    cs.cast(),
                )
            };
            if rc != hip_sys::hipSuccess {
                return Err(format!(
                    "standalone batch commit ple_hist restore failed ({rc:?})"
                ));
            }
        }
        self.sync_stream()
    }

    /// Run a multi-token (`t = 1..=max_t`) forward pass on `slot` using captured HIP graph replay,
    /// returning the `t` greedy argmax token predictions from `window_io.m_out[..t]`.
    pub fn forward_window_slot(
        &mut self,
        slot: Option<usize>,
        tokens: &[i32],
        pos0: i32,
        max_t: i32,
        run_post: bool,
    ) -> Result<Vec<i32>, String> {
        let t = tokens.len() as i32;
        if t <= 0 || t > max_t {
            return Err(format!(
                "standalone forward_window: t={t} out of 1..={max_t}"
            ));
        }
        let no_graph = std::env::var("TALUS_FN_NO_GRAPH").ok().as_deref() == Some("1");
        if no_graph {
            let mut out = Vec::with_capacity(tokens.len());
            for (i, &tok) in tokens.iter().enumerate() {
                out.push(self.forward_token_slot(slot, tok, pos0 + i as i32, max_t, run_post)?);
            }
            return Ok(out);
        }
        if run_post && !self.all_experts_resident() {
            // Hybrid/offloaded fallback: process token-by-token with on-demand expert miss loading.
            let mut out = Vec::with_capacity(tokens.len());
            for (i, &tok) in tokens.iter().enumerate() {
                out.push(self.forward_token_slot(slot, tok, pos0 + i as i32, max_t, true)?);
            }
            return Ok(out);
        }
        let nh = self.plan.model_cfg.n_head.max(1) as usize;
        let nkv = self.plan.model_cfg.n_head_kv.max(1) as usize;
        let iq = self.plan.model_cfg.idx_q_heads.max(1) as usize;
        let moff = self.lane_mrope_offset(slot);
        self.window_io.stage_window_tokens(
            tokens,
            pos0,
            moff,
            max_t.max(1) as usize,
            nh,
            nkv,
            iq,
            self.plan.model_cfg.idx_top_k,
            self.plan.model_cfg.idx_block,
        );
        let kind = self.ensure_verify_graph_captured(slot, t, max_t, run_post)?;
        // SAFETY: `kind`/`t` was just verified/captured in `verifier_arena.graphs`.
        unsafe {
            self.launch_verify_window(kind, t, 30_000)?;
        }
        Ok(self.window_io.m_out.as_slice()[..t as usize].to_vec())
    }

    /// Run a complete single-token forward pass on `slot` (`None` = main session,
    /// `Some(i)` = batch slot `i`). Uses captured HIP graph replay when all experts are resident;
    /// falls back to on-demand hybrid expert streaming when `expert_cache < total_experts`.
    pub fn forward_token_slot(
        &mut self,
        slot: Option<usize>,
        token: i32,
        pos: i32,
        max_t: i32,
        run_post: bool,
    ) -> Result<i32, String> {
        let all_res = self.all_experts_resident();
        let trace = std::env::var("TALUS_FN_STANDALONE_TRACE").ok().as_deref() == Some("1");
        let no_graph = std::env::var("TALUS_FN_NO_GRAPH").ok().as_deref() == Some("1");
        let moff = self.lane_mrope_offset(slot);
        if !trace && !no_graph && (!run_post || all_res) && self.objects.verifier_arena.is_some() {
            self.window_io.stage_single_token(
                token,
                pos,
                moff,
                self.plan.model_cfg.idx_top_k,
                self.plan.model_cfg.idx_block,
            );
            let kind = self.ensure_verify_graph_captured(slot, 1, max_t, run_post)?;
            // SAFETY: `kind`/`1` was just verified/captured in `verifier_arena.graphs`.
            unsafe {
                self.launch_verify_window(kind, 1, 30_000)?;
            }
            return Ok(self.window_io.m_out.as_slice()[0]);
        }
        // Hybrid/offloaded path: run layer-by-layer and service any expert cache misses on demand.
        if run_post && !all_res {
            self.window_io.stage_single_token(
                token,
                pos,
                moff,
                self.plan.model_cfg.idx_top_k,
                self.plan.model_cfg.idx_block,
            );
            let cs: *mut std::ffi::c_void = self.stream.raw().cast();
            let n_layers = self.plan.model_cfg.n_layers;
            let k = self.plan.model_cfg.n_expert_used.max(1) as usize;
            let p3 = self
                .p3
                .ok_or_else(|| "standalone hybrid: p3 launchers not bound".to_string())?;
            let mut rec = self.bind_window_recorder_with_p3(&p3, slot, max_t)?;
            rec.v.ar_on = 1;
            rec.begin(1, cs)?;
            rec.record_inputs()?;
            let mut routed = vec![0i32; k];
            for l in 0..n_layers {
                rec.record_pre(l, 0)?;
                self.sync_stream()?;
                let rc = unsafe {
                    hip_sys::hipMemcpy(
                        routed.as_mut_ptr().cast(),
                        rec.v.ids.cast(),
                        k * 4,
                        hip_sys::hipMemcpyDeviceToHost,
                    )
                };
                if rc != hip_sys::hipSuccess {
                    return Err(format!(
                        "standalone hybrid: ids D2H layer {l} failed ({rc:?})"
                    ));
                }
                let misses = self.ensure_experts_for_layer(l, &routed)?;
                if misses > 0 {
                    if let Some(dr) = self.d_res.as_ref() {
                        rec.v.d_res = dr.device_ptr() as *const i32;
                    }
                    rec.record_resident_plan(l, 0)?;
                }
                rec.record_post(l, 0)?;
            }
            rec.record_head()?;
            self.sync_stream()?;
            return Ok(self.window_io.m_out.as_slice()[0]);
        }
        self.window_io.stage_single_token(
            token,
            pos,
            moff,
            self.plan.model_cfg.idx_top_k,
            self.plan.model_cfg.idx_block,
        );
        let cs = self.stream.raw().cast();
        let n_layers = self.plan.model_cfg.n_layers;
        let mut rec = self.bind_window_recorder_for_slot(slot, max_t)?;
        if run_post {
            rec.v.ar_on = 1;
        }
        let dump_sum = |tag: &str, ptr: *const f32, n: usize, stream: &Stream| {
            let _ = stream.synchronize();
            let mut h = vec![0f32; n];
            let rc = unsafe {
                hip_sys::hipMemcpy(
                    h.as_mut_ptr().cast(),
                    ptr.cast(),
                    n * 4,
                    hip_sys::hipMemcpyDeviceToHost,
                )
            };
            if rc == hip_sys::hipSuccess {
                let sum: f64 = h.iter().map(|&x| x as f64).sum();
                let l2: f64 = h
                    .iter()
                    .map(|&x| (x as f64) * (x as f64))
                    .sum::<f64>()
                    .sqrt();
                eprintln!(
                    "[standalone-trace] {tag}: sum={sum:.6} l2={l2:.6} first4={:?}",
                    &h[..4.min(h.len())]
                );
            }
        };
        rec.begin(1, cs)?;
        rec.record_inputs()?;
        if trace {
            dump_sum(
                "after_inputs_emb",
                rec.v.emb,
                self.plan.model_cfg.n_embd as usize,
                &self.stream,
            );
        }
        for l in 0..n_layers {
            rec.record_pre(l, 0)?;
            if run_post {
                rec.record_post(l, 0)?;
            }
            if trace && l == 0 {
                let n = self.plan.model_cfg.n_embd as usize;
                let k = self.plan.model_cfg.n_expert_used as usize;
                dump_sum("L0_mixed", rec.v.mixed, n, &self.stream);
                dump_sum("L0_shared", rec.v.shared, n, &self.stream);
                dump_sum("L0_bo", rec.v.bo, n, &self.stream);
                dump_sum("L0_gdn_state", rec.v.gdn_state, 548864, &self.stream);
                dump_sum(
                    "L1_ple_hist",
                    rec.v.ple_hist,
                    (9 * 8192) as usize,
                    &self.stream,
                );
                let mut m_h = vec![0u8; n * 4];
                let mut ids_h = vec![0i32; k];
                let mut w_h = vec![0f32; k];
                let _ = self.stream.synchronize();
                unsafe {
                    let _ = hip_sys::hipMemcpy(
                        m_h.as_mut_ptr().cast(),
                        rec.v.mixed.cast(),
                        n * 4,
                        hip_sys::hipMemcpyDeviceToHost,
                    );
                    let _ = hip_sys::hipMemcpy(
                        ids_h.as_mut_ptr().cast(),
                        rec.v.ids.cast(),
                        k * 4,
                        hip_sys::hipMemcpyDeviceToHost,
                    );
                    let _ = hip_sys::hipMemcpy(
                        w_h.as_mut_ptr().cast(),
                        rec.v.w.cast(),
                        k * 4,
                        hip_sys::hipMemcpyDeviceToHost,
                    );
                }
                let _ = std::fs::write("/tmp/opencode/l0_ffn_mixed.f32", &m_h);
                eprintln!("[standalone-trace] L0_ids={ids_h:?} L0_w={w_h:?}");
            }
            if trace && (l == 16 || l == 24) {
                let n = self.plan.model_cfg.n_embd as usize;
                let k = self.plan.model_cfg.n_expert_used as usize;
                dump_sum(&format!("L{l}_mixed"), rec.v.mixed, n, &self.stream);
                dump_sum(&format!("L{l}_shared"), rec.v.shared, n, &self.stream);
                dump_sum(&format!("L{l}_bo"), rec.v.bo, n, &self.stream);
                let mut m_h = vec![0u8; n * 4];
                let mut ids_h = vec![0i32; k];
                let mut w_h = vec![0f32; k];
                let _ = self.stream.synchronize();
                unsafe {
                    let _ = hip_sys::hipMemcpy(
                        m_h.as_mut_ptr().cast(),
                        rec.v.mixed.cast(),
                        n * 4,
                        hip_sys::hipMemcpyDeviceToHost,
                    );
                    let _ = hip_sys::hipMemcpy(
                        ids_h.as_mut_ptr().cast(),
                        rec.v.ids.cast(),
                        k * 4,
                        hip_sys::hipMemcpyDeviceToHost,
                    );
                    let _ = hip_sys::hipMemcpy(
                        w_h.as_mut_ptr().cast(),
                        rec.v.w.cast(),
                        k * 4,
                        hip_sys::hipMemcpyDeviceToHost,
                    );
                }
                let _ = std::fs::write(format!("/tmp/opencode/l{l}_ffn_mixed.f32"), &m_h);
                eprintln!("[standalone-trace] L{l}_ids={ids_h:?} L{l}_w={w_h:?}");
            }
            if trace && l == 1 {
                let n = self.plan.model_cfg.n_embd as usize;
                dump_sum("L1_m_ple", rec.v.m_ple, n, &self.stream);
                dump_sum("L1_ple_dev", rec.v.ple, n, &self.stream);
            }
            if trace && l == 3 {
                let qn = (self.plan.model_cfg.n_head * self.plan.model_cfg.head_dim) as usize;
                let kvn = (self.plan.model_cfg.n_head_kv * self.plan.model_cfg.head_dim) as usize;
                dump_sum("L3_qcur", rec.v.qcur, qn, &self.stream);
                dump_sum("L3_kcur", rec.v.kcur, kvn, &self.stream);
                dump_sum("L3_vcur", rec.v.vcur, kvn, &self.stream);
                dump_sum("L3_attn", rec.v.attn, qn, &self.stream);
                dump_sum(
                    "L3_bo",
                    rec.v.bo,
                    self.plan.model_cfg.n_embd as usize,
                    &self.stream,
                );
            }
            if trace {
                let r_elems = (self.plan.model_cfg.hc * self.plan.model_cfg.n_embd) as usize;
                dump_sum(&format!("L{l}_R"), rec.v.r, r_elems, &self.stream);
                if l == n_layers - 1 {
                    let mut rh = vec![0u8; r_elems * 4];
                    unsafe {
                        let _ = hip_sys::hipMemcpy(
                            rh.as_mut_ptr().cast(),
                            rec.v.r.cast(),
                            r_elems * 4,
                            hip_sys::hipMemcpyDeviceToHost,
                        );
                    }
                    let _ = std::fs::write("/tmp/opencode/l39_r.f32", &rh);
                }
            }
        }
        rec.record_head()?;
        if trace {
            let n = self.plan.model_cfg.n_embd as usize;
            let nv = self.plan.model_cfg.n_vocab as usize;
            dump_sum("head_mixed", rec.v.head_mixed, n, &self.stream);
            let mut hm = vec![0u8; n * 4];
            let mut lg = vec![0f32; nv];
            unsafe {
                let _ = hip_sys::hipMemcpy(
                    hm.as_mut_ptr().cast(),
                    rec.v.head_mixed.cast(),
                    n * 4,
                    hip_sys::hipMemcpyDeviceToHost,
                );
                let _ = hip_sys::hipMemcpy(
                    lg.as_mut_ptr().cast(),
                    rec.v.head_logits.cast(),
                    nv * 4,
                    hip_sys::hipMemcpyDeviceToHost,
                );
            }
            let _ = std::fs::write("/tmp/opencode/head_mixed.f32", &hm);
            let mut idx: Vec<(usize, f32)> = lg.iter().copied().enumerate().collect();
            idx.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!(
                "[standalone-trace] top5_logits={:?}",
                &idx[..5.min(idx.len())]
            );
            eprintln!(
                "[standalone-trace] tok198_logit={:.6}",
                lg.get(198).copied().unwrap_or(f32::NAN)
            );
        }
        self.sync_stream()?;
        Ok(self.window_io.m_out.as_slice()[0])
    }

    /// Run a complete single-token forward pass on the main session.
    pub fn forward_token_full(
        &mut self,
        token: i32,
        pos: i32,
        max_t: i32,
        run_post: bool,
    ) -> Result<i32, String> {
        self.forward_token_slot(None, token, pos, max_t, run_post)
    }

    /// Run a single-token forward pass (`record_inputs` -> all 40 `record_pre` layers -> `record_head`).
    pub fn forward_token(&mut self, token: i32, pos: i32, max_t: i32) -> Result<i32, String> {
        self.forward_token_full(token, pos, max_t, false)
    }

    /// Classify and handle a single control line for the standalone Rust stdio serve loop.
    /// Returns `Ok(Some(reply))` for control replies, `Ok(None)` for silent/unhandled lines.
    pub fn handle_serve_control_line(&mut self, line: &str) -> Result<Option<String>, String> {
        use super::cli::{classify_serve_line, ServeCommandKind};
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        match classify_serve_line(trimmed) {
            ServeCommandKind::Empty => Ok(None),
            ServeCommandKind::Ping => Ok(Some("PONG".to_string())),
            ServeCommandKind::Quit => Ok(Some("BYE".to_string())),
            ServeCommandKind::Stop => Ok(Some("OK".to_string())),
            ServeCommandKind::Pin => {
                self.main_lane.pinned = true;
                Ok(Some("OK".to_string()))
            }
            ServeCommandKind::Unpin => {
                self.main_lane.pinned = false;
                Ok(Some("OK".to_string()))
            }
            ServeCommandKind::CheckpointInfo => self.checkpoint_info_line(None).map(Some),
            ServeCommandKind::CheckpointSave => {
                let path = trimmed.split_whitespace().nth(1);
                match path {
                    Some(p) => match self.save_session_file(p, None) {
                        Ok((tokens, bytes, ms)) => {
                            Ok(Some(format!("SAVED {tokens} {bytes} {ms:.1}")))
                        }
                        Err((kind, published, why)) => {
                            Ok(Some(talus_state::format_serr_line(kind, published, &why)))
                        }
                    },
                    None => Ok(Some(talus_state::format_serr_line(
                        super::conv_state::file::SessionError::Invalid,
                        false,
                        "missing path",
                    ))),
                }
            }
            ServeCommandKind::CheckpointLoad => {
                let path = trimmed.split_whitespace().nth(1);
                match path {
                    Some(p) => match self.restore_session_file(p, None) {
                        Ok((tokens, ms)) => Ok(Some(format!("RESTORED {tokens} {ms:.1}"))),
                        Err((kind, published, why)) => {
                            Ok(Some(talus_state::format_serr_line(kind, published, &why)))
                        }
                    },
                    None => Ok(Some(talus_state::format_serr_line(
                        super::conv_state::file::SessionError::Invalid,
                        false,
                        "missing path",
                    ))),
                }
            }
            ServeCommandKind::Warmup => {
                self.reset_all_sessions()?;
                Ok(Some("OK".to_string()))
            }
            _ => Ok(None),
        }
    }

    /// Build [`TkP3WindowView`] bound to `slot` (`None` = `main_session`, `Some(i)` = `batch_sessions[i]`).
    pub fn build_window_view_for_slot(
        &self,
        slot: Option<usize>,
        max_t: i32,
    ) -> Result<TkP3WindowView, String> {
        let mut v = self.build_window_view(max_t)?;
        if let Some(idx) = slot {
            let ss = self
                .objects
                .batch_sessions
                .get(idx)
                .ok_or_else(|| format!("standalone: batch slot {idx} out of range"))?;
            v.gdn_state = ss.gdn_state;
            v.ple_hist = ss.ple_hist;
            v.gdn_ord0 = ss.gdn_ord0;
        }
        Ok(v)
    }

    /// Build [`TkP3QsaView`] for `qi` on `slot` (`None` = `main_session`, `Some(i)` = `batch_sessions[i]`).
    pub fn build_qsa_view_for_slot(
        &self,
        slot: Option<usize>,
        qi: usize,
    ) -> Result<TkP3QsaView, String> {
        let ss = match slot {
            None => &self.objects.main_session,
            Some(idx) => self
                .objects
                .batch_sessions
                .get(idx)
                .ok_or_else(|| format!("standalone: batch slot {idx} out of range"))?,
        };
        let st = ss
            .qsa_states
            .get(qi)
            .ok_or_else(|| format!("standalone: qsa layer index {qi} out of range"))?;
        Ok(TkP3QsaView {
            idx_tail: st.idx_tail,
            idx_dead: st.idx_dead,
            idx_pooled: st.idx_pooled,
            idx_block_pos: st.idx_block_pos,
            cos_tab: st.cos_tab,
            sin_tab: st.sin_tab,
            max_cells: st.max_cells,
            kv_rot: i32::from(st.kv_rot),
            kv_hybrid: i32::from(st.kv_hybrid),
            kv_q4: st.kv_q4_code(),
            kv_int8: i32::from(st.kv_int8),
        })
    }

    /// Total device bytes owned by the Rust-owned MTP drafter arena (`0` when disabled).
    pub fn mtp_arena_bytes(&self) -> u64 {
        self.objects
            .mtp_arena
            .as_ref()
            .map(|a| a.total_bytes)
            .unwrap_or(0)
    }

    /// Return raw device pointer for slot `idx` in the Rust-owned MTP drafter arena.
    pub fn mtp_arena_slot(&self, idx: usize) -> Option<*mut std::ffi::c_void> {
        self.objects.mtp_arena.as_ref().map(|a| a.slot(idx))
    }

    /// Return raw device pointer for slot `idx` in the Rust-owned verifier arena.
    pub fn verifier_arena_slot(&self, idx: usize) -> Option<*mut std::ffi::c_void> {
        self.objects.verifier_arena.as_ref().map(|a| a.slot(idx))
    }

    /// Total device bytes needed to snapshot `slot`'s QSA indexer state (`idx_tail`, `idx_dead`,
    /// `idx_pooled`) across all allocated QSA layers.
    pub fn qsa_indexer_checkpoint_bytes(&self, slot: Option<usize>) -> Result<u64, String> {
        let ss = match slot {
            None => &self.objects.main_session,
            Some(idx) => self
                .objects
                .batch_sessions
                .get(idx)
                .ok_or_else(|| format!("standalone: batch slot {idx} out of range"))?,
        };
        let c = &self.plan.model_cfg;
        let tail_bytes = (c.idx_block.max(1) as u64 - 1) * c.idx_key_dim.max(0) as u64 * 4;
        let dead_bytes = c.idx_key_dim.max(0) as u64 * 4;
        let mut total = 0u64;
        for j in 0..ss.qsa_alloc.max(0) as usize {
            let st = &ss.qsa_states[ss.qsa_ord0.max(0) as usize + j];
            let pooled_bytes = st.idx_pooled_rows.max(0) as u64 * c.idx_key_dim.max(0) as u64 * 4;
            total = total
                .saturating_add(tail_bytes)
                .saturating_add(dead_bytes)
                .saturating_add(pooled_bytes);
        }
        Ok(total)
    }

    /// Total device bytes owned by the Rust-owned verifier arena (`0` when absent).
    pub fn verifier_arena_bytes(&self) -> u64 {
        self.objects
            .verifier_arena
            .as_ref()
            .map(|a| a.total_bytes)
            .unwrap_or(0)
    }

    /// Zero only the main session asynchronously and clear `main_lane`, leaving batch slots intact.
    pub fn reset_main_session(&mut self) -> Result<(), String> {
        let stream = self.stream.raw().cast();
        // SAFETY: `stream` is live on `self.device`.
        unsafe {
            self.objects
                .main_session
                .zero_async(std::ptr::null(), stream);
        }
        self.reset_ple_history();
        self.main_lane.clear();
        self.sync_stream()
    }

    /// Zero the main session and every batch slot session asynchronously, then synchronize.
    pub fn reset_all_sessions(&mut self) -> Result<(), String> {
        let stream = self.stream.raw().cast();
        // SAFETY: `stream` is live on `self.device`.
        unsafe {
            self.objects.zero_sessions_async(std::ptr::null(), stream);
        }
        self.reset_ple_history();
        self.main_lane.clear();
        for ss in &mut self.objects.batch_sessions {
            ss.ple_prev = [-1, -1];
            ss.ple_token = -1;
        }
        for lane in &mut self.batch_lanes {
            lane.clear();
        }
        self.sync_stream()
    }

    /// Build a [`super::conv_state::P5Layout`] describing `slot`'s Rust-owned session buffers,
    /// matching `generate.cpp`'s `layout_fill` byte-for-byte for `STRSESS\x01` compatibility.
    pub fn build_p5_layout(
        &self,
        slot: Option<usize>,
    ) -> Result<super::conv_state::P5Layout, String> {
        use super::conv_state::{P5Layout, P5Qsa, P5_MAX_QSA};
        let ss = match slot {
            None => &self.objects.main_session,
            Some(idx) => self
                .objects
                .batch_sessions
                .get(idx)
                .ok_or_else(|| format!("standalone: batch slot {idx} out of range"))?,
        };
        let g = &self.plan.model_cfg;
        let mut out = P5Layout::default();
        out.geometry = [
            g.n_embd,
            g.n_layers,
            g.qsa_interval,
            g.ssm_state_size,
            g.ssm_k_heads,
            g.ssm_v_heads,
            g.ssm_d_conv,
            g.ssm_conv_channels,
            g.ssm_value_dim,
            g.n_head,
            g.n_head_kv,
            g.head_dim,
            g.idx_q_heads,
            g.idx_key_dim,
            g.hc,
            g.hc_lr,
            g.n_expert,
            g.n_ff,
        ];
        out.layer_lo = ss.layer_lo;
        out.layer_hi = ss.layer_hi;
        out.n_gdn_layers = g.n_gdn_layers() as i64;
        out.n_qsa_layers = g.n_qsa_layers() as i64;
        out.gdn_alloc = ss.gdn_alloc;
        out.qsa_ord0 = ss.qsa_ord0;
        out.qsa_alloc = ss.qsa_alloc;
        out.max_cells = ss.max_cells;
        out.ssm_state_size = g.ssm_state_size;
        out.ssm_v_heads = g.ssm_v_heads;
        out.ssm_conv_channels = g.ssm_conv_channels;
        out.ssm_d_conv = g.ssm_d_conv;
        out.idx_key_dim = g.idx_key_dim;
        out.n_head_kv = g.n_head_kv;
        out.head_dim = g.head_dim;
        out.ng_hist = super::session::NG_HIST as i64;
        out.ng_hc_dim = super::session::NG_HC_DIM as i64;
        out.idx_block = g.idx_block;
        out.page_size = g.idx_block;
        out.kv_q4_bytes_per_head = super::session::kv_q4_bytes_per_head(g.head_dim) as i64;
        out.memory_limit_bytes = self.plan.memory_limit_bytes;
        out.gdn_state = ss.gdn_state.cast();
        out.ple_hist = ss.ple_hist.cast();
        out.has_draft = 0;

        let owned = (ss.qsa_alloc.max(0) as usize).min(P5_MAX_QSA);
        out.n_qsa = owned as i32;
        for j in 0..owned {
            let st = &ss.qsa_states[ss.qsa_ord0.max(0) as usize + j];
            let mut q = P5Qsa::default();
            let kv_fmt = if st.kv_rht_fmt != 0 {
                st.kv_rht_fmt
            } else if st.kv_hybrid {
                3
            } else if st.kv_q4 {
                2
            } else if st.kv_int8 {
                1
            } else {
                0
            };
            if st.kv_rht_fmt == 4 {
                q.pools[0] = st.k_q4.cast();
                q.pools[1] = st.v_q4.cast();
                q.pools[2] = st.k_scale.cast();
                q.pools[3] = st.v_scale.cast();
            } else if st.kv_rht_fmt == 5 {
                q.pools[0] = st.k_q4.cast();
                q.pools[1] = st.v_q.cast();
                q.pools[2] = st.k_scale.cast();
                q.pools[3] = st.v_scale.cast();
            } else if st.kv_rht_fmt == 6 {
                q.pools[0] = st.k_q.cast();
                q.pools[1] = st.v_q.cast();
                q.pools[2] = st.k_scale.cast();
                q.pools[3] = st.v_scale.cast();
            } else if st.kv_hybrid {
                q.pools[0] = st.k_q.cast();
                q.pools[1] = st.v_q4.cast();
                q.pools[2] = st.k_scale.cast();
            } else if st.kv_q4 {
                q.pools[0] = st.k_q4.cast();
                q.pools[1] = st.v_q4.cast();
            } else if st.kv_int8 {
                q.pools[0] = st.k_q.cast();
                q.pools[1] = st.v_q.cast();
                q.pools[2] = st.k_scale.cast();
                q.pools[3] = st.v_scale.cast();
            } else {
                q.pools[0] = st.k_pool.cast();
                q.pools[1] = st.v_pool.cast();
            }
            q.pools[4] = st.idx_pooled.cast();
            q.idx_tail = st.idx_tail.cast();
            q.idx_dead = st.idx_dead.cast();
            q.idx_block_pos = st.idx_block_pos.cast();
            q.idx_pooled = st.idx_pooled.cast();
            q.max_cells = st.max_cells;
            q.n_pages = st.n_pages;
            q.n_slots = st.n_slots;
            q.idx_pooled_rows = st.idx_pooled_rows;
            q.kv_mode = st.kv_mode;
            q.kv_format = kv_fmt;
            q.kv_int8 = i32::from(st.kv_int8);
            q.kv_q4 = st.kv_q4_code();
            q.kv_hybrid = i32::from(st.kv_hybrid);
            q.kv_rot = i32::from(st.kv_rot);
            q.host_present = 0;
            q.map_ok = 0;
            q.ring_ok = i32::from(
                !st.page_table.is_null()
                    && if st.kv_rht_fmt != 0 {
                        !st.k_scale.is_null()
                            && !st.v_scale.is_null()
                            && !q.pools[0].is_null()
                            && !q.pools[1].is_null()
                    } else if st.kv_q4 {
                        !st.k_q4.is_null() && !st.v_q4.is_null()
                    } else if st.kv_int8 {
                        !st.k_q.is_null()
                            && !st.v_q.is_null()
                            && !st.k_scale.is_null()
                            && !st.v_scale.is_null()
                    } else {
                        !st.k_pool.is_null() && !st.v_pool.is_null()
                    },
            );
            q.chunk_host = std::ptr::null();
            q.chunk_shift = 0;
            out.qsa[j] = q;
        }
        Ok(out)
    }

    /// Build a pure-Rust [`super::conv_state::P5Device`] backed by `talus_hip::p5`.
    fn p5_device_standalone() -> super::conv_state::P5Device {
        use super::conv_state::{P5Device, P5Layout};
        use super::ffi::TkQwen4ExpServeCtx;
        use std::os::raw::c_char;

        unsafe extern "C" fn noop_layout(_: *mut TkQwen4ExpServeCtx, _: *mut P5Layout) -> i32 {
            -1
        }
        unsafe extern "C" fn noop_layout_slot(
            _: *mut TkQwen4ExpServeCtx,
            _: i32,
            _: *mut P5Layout,
        ) -> i32 {
            -1
        }
        unsafe extern "C" fn ok_residency(
            _: *mut TkQwen4ExpServeCtx,
            _: i32,
            _: i64,
            _: *mut c_char,
            _: usize,
        ) -> i32 {
            0
        }
        unsafe extern "C" fn ok_residency_slot(
            _: *mut TkQwen4ExpServeCtx,
            _: i32,
            _: i32,
            _: i64,
            _: *mut c_char,
            _: usize,
        ) -> i32 {
            0
        }
        unsafe extern "C" fn noop_ple(_: *mut TkQwen4ExpServeCtx, _: i32, _: i32) {}
        unsafe extern "C" fn noop_ple_slot(_: *mut TkQwen4ExpServeCtx, _: i32, _: i32, _: i32) {}

        P5Device {
            ctx: std::ptr::null_mut(),
            layout: noop_layout,
            copy: talus_hip::p5::p5_copy,
            sync: talus_hip::p5::p5_sync,
            kv_residency: ok_residency,
            set_ple_prev: noop_ple,
            lane: -1,
            layout_slot: noop_layout_slot,
            kv_residency_slot: ok_residency_slot,
            set_ple_prev_slot: noop_ple_slot,
        }
    }

    /// Compute the [`super::conv_state::file::SessionFileIdentity`] for `STRSESS\x01` files.
    pub fn session_file_identity(
        &self,
    ) -> Result<super::conv_state::file::SessionFileIdentity, String> {
        use super::conv_state::file::{
            session_config_fingerprint, session_model_fingerprint, SessionConfig,
            SessionFileIdentity, SessionModelFile, SessionRope,
        };
        let opts = &self.plan.opts;
        let mut files = Vec::new();
        if !opts.pack.is_empty() {
            files.push(SessionModelFile {
                role: "pack".to_string(),
                path: format!("{}/index.txt", opts.pack),
                optional: false,
            });
        }
        for (i, p) in opts.native_dense_gguf.iter().enumerate() {
            files.push(SessionModelFile {
                role: format!("native.{i}"),
                path: p.clone(),
                optional: false,
            });
        }
        if !opts.ple_gguf.is_empty() {
            files.push(SessionModelFile {
                role: "ple".to_string(),
                path: opts.ple_gguf.clone(),
                optional: true,
            });
        }
        let model = if files.is_empty() {
            0
        } else {
            session_model_fingerprint(&files, || {})?
        };
        let r = &self.plan.rope_cfg;
        let cfg = SessionConfig {
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            backend: "hip".to_string(),
            kv: if opts.kv.is_empty() {
                "f16".to_string()
            } else {
                opts.kv.clone()
            },
            max_context: opts.max_context,
            kv_resident: opts.kv_resident,
            mtp_window: opts.mtp_window,
            kv_rot: self.objects.main_session.opts.kv_int8_rotate,
            rope: SessionRope {
                ty: r.kind as i64,
                freq_base: r.freq_base,
                factor: r.factor,
                freq_scale: r.freq_scale(),
                orig_ctx: r.orig_ctx,
                ext_factor: r.ext_factor,
                attn_factor: r.attn_factor,
                beta_fast: r.beta_fast,
                beta_slow: r.beta_slow,
            },
            cvec: 0,
            switches: Vec::new(),
        };
        Ok(SessionFileIdentity {
            model,
            config: session_config_fingerprint(&cfg),
        })
    }

    /// Save `slot`'s full conversation state (GDN, PLE, QSA KV + tails/dead/block_pos, token IDs)
    /// to `path` in the wire-compatible `STRSESS\x01`/`STRSEND\x01` container format.
    pub fn save_session_file(
        &mut self,
        path: &str,
        slot: Option<usize>,
    ) -> Result<(usize, u64, f64), (super::conv_state::file::SessionError, bool, String)> {
        use super::conv_state::file::{
            session_file_write, SessionError, SessionStatus, SessionWriteOptions,
        };
        use super::conv_state::{snapshot_save, ConvView, KvReuse};
        let t0 = std::time::Instant::now();
        if path.is_empty() {
            return Err((SessionError::Invalid, false, "missing path".into()));
        }
        let live_ids: Vec<i32> = match slot {
            None => self.main_lane.live_ids.clone(),
            Some(idx) => self
                .batch_lanes
                .get(idx)
                .map(|l| l.live_ids.clone())
                .ok_or_else(|| {
                    (
                        SessionError::Invalid,
                        false,
                        format!("batch slot {idx} out of range"),
                    )
                })?,
        };
        if live_ids.is_empty() {
            return Err((
                SessionError::Invalid,
                false,
                "no complete session to save".into(),
            ));
        }
        self.sync_stream()
            .map_err(|e| (SessionError::Io, false, e))?;
        let lay = self
            .build_p5_layout(slot)
            .map_err(|e| (SessionError::Invalid, false, e))?;
        let id = self
            .session_file_identity()
            .map_err(|e| (SessionError::Io, false, e))?;
        let dev = Self::p5_device_standalone();
        let view = ConvView {
            ids: &live_ids,
            images: &[],
            checkpoints: &[],
            cvec: false,
        };
        let mut reused = 0usize;
        let saved = snapshot_save(&view, &lay, &dev, None, KvReuse::default(), &mut reused)
            .map_err(|e| (SessionError::Io, false, e))?;
        let mut st = SessionStatus::default();
        let bytes = session_file_write(
            path,
            &saved,
            None,
            &id,
            SessionWriteOptions::default(),
            &mut st,
        )
        .map_err(|e| (st.error, st.published, e))?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((live_ids.len(), bytes, ms))
    }

    /// Restore `slot`'s full conversation state from a `STRSESS\x01`/`STRSEND\x01` file at `path`.
    /// Updates `live_ids`, `ple_prev`, and `ple_token` on the target lane so the next `GEN`
    /// continues seamlessly without resetting the restored session.
    pub fn restore_session_file(
        &mut self,
        path: &str,
        slot: Option<usize>,
    ) -> Result<(usize, f64), (super::conv_state::file::SessionError, bool, String)> {
        use super::conv_state::file::{session_file_read, SessionError, SessionStatus};
        use super::conv_state::{session_read_limits, snapshot_restore, RestoreOutcome};
        let t0 = std::time::Instant::now();
        if path.is_empty() {
            return Err((SessionError::Invalid, false, "missing path".into()));
        }
        self.sync_stream()
            .map_err(|e| (SessionError::Io, false, e))?;
        let lay = self
            .build_p5_layout(slot)
            .map_err(|e| (SessionError::Invalid, false, e))?;
        let id = self
            .session_file_identity()
            .map_err(|e| (SessionError::Io, false, e))?;
        let max_ctx = self.plan.opts.max_context.max(1) as u64;
        let mut lim = session_read_limits(&lay, max_ctx, 64)
            .map_err(|e| (SessionError::Invalid, false, e))?;
        let mut st = SessionStatus::default();
        let (img, _file_bytes) = session_file_read(path, &id, &mut lim, &mut st)
            .map_err(|e| (st.error, st.published, e))?;
        let n_tokens = img.live.ids.len();
        if self.objects.kv_pool.active() {
            let lane_idx = match slot {
                None => 0,
                Some(idx) => idx + 1,
            };
            let need_cells = (n_tokens as i64) + 64;
            let ok = self
                .objects
                .kv_pool
                .reserve_lane(lane_idx, need_cells)
                .map_err(|e| (SessionError::Memory, false, e))?;
            if !ok {
                return Err((
                    SessionError::Memory,
                    false,
                    format!(
                        "KV pool full: the decoding lanes hold all {} cells of --kv-pool-tokens; try again when one finishes",
                        self.objects.kv_pool.pool_stats(0).0
                    ),
                ));
            }
        }
        let dev = Self::p5_device_standalone();
        let (outcome, err) = snapshot_restore(&img, &lay, &dev, None);
        if outcome != RestoreOutcome::Restored {
            let kind = match outcome {
                RestoreOutcome::Invalid => SessionError::Invalid,
                _ => SessionError::Io,
            };
            return Err((kind, false, err));
        }
        let n = img.live.ids.len();
        let ple_prev = [
            if n >= 2 { img.live.ids[n - 2] } else { -1 },
            if n >= 1 { img.live.ids[n - 1] } else { -1 },
        ];
        let ple_token = if n >= 1 { img.live.ids[n - 1] } else { -1 };
        match slot {
            None => {
                self.objects.main_session.ple_prev = ple_prev;
                self.objects.main_session.ple_token = ple_token;
                self.main_lane.live_ids = img.live.ids;
                self.main_lane.ple_prev = ple_prev;
                self.main_lane.ple_token = ple_token;
                self.main_lane.last_active = std::time::Instant::now();
            }
            Some(idx) => {
                if let Some(ss) = self.objects.batch_sessions.get_mut(idx) {
                    ss.ple_prev = ple_prev;
                    ss.ple_token = ple_token;
                }
                if let Some(lane) = self.batch_lanes.get_mut(idx) {
                    lane.live_ids = img.live.ids;
                    lane.ple_prev = ple_prev;
                    lane.ple_token = ple_token;
                    lane.last_active = std::time::Instant::now();
                }
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((n_tokens, ms))
    }

    /// Save an in-RAM [`super::conv_state::Checkpoint`] (GDN + PLE + QSA tails/dead/block_pos)
    /// for `slot`'s current `live_ids` so subsequent warm multi-turn requests can resume from it.
    pub fn save_lane_checkpoint(&mut self, slot: Option<usize>) -> Result<(), String> {
        self.save_lane_checkpoint_with_pred(slot, None)
    }

    /// Like [`Self::save_lane_checkpoint`], also recording the greedy first output token `pred`
    /// so repeated exact-prompt greedy requests skip prefill entirely.
    pub fn save_lane_checkpoint_with_pred(
        &mut self,
        slot: Option<usize>,
        pred: Option<i32>,
    ) -> Result<(), String> {
        let cap = self.plan.opts.prompt_cache.max(0) as usize;
        if cap == 0 {
            return Ok(());
        }
        let live_ids = match slot {
            None => self.main_lane.live_ids.clone(),
            Some(idx) => self
                .batch_lanes
                .get(idx)
                .map(|l| l.live_ids.clone())
                .ok_or_else(|| format!("standalone ckpt: batch slot {idx} out of range"))?,
        };
        if live_ids.is_empty() {
            return Ok(());
        }
        self.sync_stream()?;
        let lay = self.build_p5_layout(slot)?;
        let dev = Self::p5_device_standalone();
        let mut ckpt = super::conv_state::Checkpoint {
            ids: live_ids,
            ..Default::default()
        };
        super::conv_state::checkpoint_save(&mut ckpt, &dev, &lay)?;
        let gdn_dev = if !ckpt.gdn.is_empty() && !lay.gdn_state.is_null() {
            match talus_hip::DeviceBuf::<u8>::alloc(self.device, ckpt.gdn.len()) {
                Ok(db) => {
                    let rc = unsafe {
                        hip_sys::hipMemcpyAsync(
                            db.as_ptr().cast_mut().cast(),
                            lay.gdn_state.cast(),
                            ckpt.gdn.len(),
                            hip_sys::hipMemcpyDeviceToDevice,
                            self.stream.raw(),
                        )
                    };
                    if rc == hip_sys::hipSuccess {
                        let _ = self.sync_stream();
                        Some(std::sync::Arc::new(db))
                    } else {
                        None
                    }
                }
                Err(_) => None,
            }
        } else {
            None
        };
        let lane = match slot {
            None => &mut self.main_lane,
            Some(idx) => &mut self.batch_lanes[idx],
        };
        let ckpt_len = ckpt.ids.len();
        let mut keep_c = Vec::with_capacity(lane.checkpoints.len() + 1);
        let mut keep_p = Vec::with_capacity(lane.checkpoints.len() + 1);
        let mut keep_g = Vec::with_capacity(lane.checkpoints.len() + 1);
        let mut old_g = std::mem::take(&mut lane.checkpoint_gdn_dev);
        old_g.resize_with(lane.checkpoints.len(), || None);
        for ((i, c), gd) in lane.checkpoints.drain(..).enumerate().zip(old_g) {
            let p = lane.checkpoint_preds.get(i).copied().flatten();
            if c.ids.len() != ckpt_len {
                keep_c.push(c);
                keep_p.push(p);
                keep_g.push(gd);
            }
        }
        keep_c.push(ckpt);
        keep_p.push(pred);
        keep_g.push(gdn_dev);
        while keep_c.len() > cap {
            keep_c.remove(0);
            keep_p.remove(0);
            keep_g.remove(0);
        }
        lane.checkpoints = keep_c;
        lane.checkpoint_preds = keep_p;
        lane.checkpoint_gdn_dev = keep_g;
        if std::env::var("TALUS_CKPT_TRACE").ok().as_deref() == Some("1") {
            eprintln!(
                "[ckpt_trace] save slot={slot:?} len={ckpt_len} pred={pred:?} total_ckpts={}",
                lane.checkpoints.len()
            );
        }
        Ok(())
    }

    /// Reuse `slot`'s live prefix, restore an exact-match checkpoint with cached greedy token
    /// (when `is_greedy` is true), or restore the longest matching prefix checkpoint for `prompt`.
    pub fn prepare_lane_for_prompt_exact(
        &mut self,
        slot: Option<usize>,
        prompt: &[i64],
        is_greedy: bool,
    ) -> Result<(usize, Option<i32>), String> {
        if is_greedy {
            let own_exact = match slot {
                None => self.main_lane.exact_checkpoint_index(prompt),
                Some(idx) => self
                    .batch_lanes
                    .get(idx)
                    .ok_or_else(|| format!("standalone: batch slot {idx} out of range"))?
                    .exact_checkpoint_index(prompt),
            };
            // Cross-slot checkpoint lookup: if `slot`'s own lane missed, search sibling lanes
            // (`main_lane` + all `batch_lanes`) whose live KV still holds `ckpt.ids` intact.
            let found: Option<(Option<usize>, usize, i32)> = if let Some((ci, pred)) = own_exact {
                Some((slot, ci, pred))
            } else {
                let mut hit: Option<(Option<usize>, usize, i32)> = None;
                let n_batch = self.batch_lanes.len();
                let pool_active = self.objects.kv_pool.active();
                let dst_lane_idx = match slot {
                    None => 0,
                    Some(idx) => idx + 1,
                };
                let dst_ok = !pool_active
                    || self.objects.kv_pool.lane_held_cells(dst_lane_idx) >= prompt.len() as u64;
                if dst_ok {
                    for cand_idx in 0..=n_batch {
                        let cand_slot = if cand_idx == 0 {
                            None
                        } else {
                            Some(cand_idx - 1)
                        };
                        if cand_slot == slot {
                            continue;
                        }
                        let lane = match cand_slot {
                            None => &self.main_lane,
                            Some(i) => &self.batch_lanes[i],
                        };
                        if let Some((ci, pred)) = lane.exact_checkpoint_index(prompt) {
                            let ck = &lane.checkpoints[ci];
                            let n = ck.ids.len();
                            let live_matches =
                                lane.live_ids.len() >= n && lane.live_ids[..n] == ck.ids[..n];
                            let src_held = !pool_active
                                || self.objects.kv_pool.lane_held_cells(cand_idx) >= n as u64;
                            if live_matches && src_held {
                                hit = Some((cand_slot, ci, pred));
                                break;
                            }
                        }
                    }
                }
                hit
            };
            if let Some((src_slot, ci, pred)) = found {
                let lay = self.build_p5_layout(slot)?;
                let dev = Self::p5_device_standalone();
                let s_raw = self.stream.raw();
                // Cross-slot hit: copy live KV pages and QSA `idx_pooled` blocks D2D from `src_slot` -> `slot`.
                let mut cloned_for_dst: Option<(
                    super::conv_state::Checkpoint,
                    Option<std::sync::Arc<talus_hip::DeviceBuf<u8>>>,
                )> = None;
                if src_slot != slot {
                    let src_lane_idx = match src_slot {
                        None => 0,
                        Some(idx) => idx + 1,
                    };
                    let dst_lane_idx = match slot {
                        None => 0,
                        Some(idx) => idx + 1,
                    };
                    let n_tok = prompt.len();
                    let cfg = self.plan.model_cfg;
                    let n_kv = cfg.n_head_kv.max(1) as usize;
                    let hd = cfg.head_dim.max(1) as usize;
                    let page_size = self.plan.session_alloc_options().page_size.max(1) as usize;
                    let idx_block = cfg.idx_block.max(1) as usize;
                    let idx_dim = cfg.idx_key_dim.max(1) as usize;
                    let n_blocks = n_tok / idx_block;
                    let kv_q8_groups = hd / (super::session::KV_Q8_GROUP as usize);
                    let q4_row = super::session::kv_q4_bytes_per_head(cfg.head_dim) as usize;
                    let pool_active = self.objects.kv_pool.active();
                    let chunk_cells = if pool_active {
                        self.objects.kv_pool.chunk_cells().max(1) as usize
                    } else {
                        n_tok.max(1)
                    };
                    let src_tbl: Vec<i32> = if pool_active {
                        self.objects
                            .kv_pool
                            .lane_chunk_table(src_lane_idx)
                            .unwrap_or(&[])
                            .to_vec()
                    } else {
                        Vec::new()
                    };
                    let dst_tbl: Vec<i32> = if pool_active {
                        self.objects
                            .kv_pool
                            .lane_chunk_table(dst_lane_idx)
                            .unwrap_or(&[])
                            .to_vec()
                    } else {
                        Vec::new()
                    };
                    let src_ss = match src_slot {
                        None => &self.objects.main_session,
                        Some(idx) => &self.objects.batch_sessions[idx],
                    };
                    let dst_ss = match slot {
                        None => &self.objects.main_session,
                        Some(idx) => &self.objects.batch_sessions[idx],
                    };
                    let n_qsa = src_ss.qsa_states.len().min(dst_ss.qsa_states.len());
                    let mut kv_ok = true;
                    for qi in 0..n_qsa {
                        let ss_src = &src_ss.qsa_states[qi];
                        let ss_dst = &dst_ss.qsa_states[qi];
                        if n_blocks > 0
                            && !ss_src.idx_pooled.is_null()
                            && !ss_dst.idx_pooled.is_null()
                        {
                            let rc = unsafe {
                                hip_sys::hipMemcpyAsync(
                                    ss_dst.idx_pooled.cast(),
                                    ss_src.idx_pooled.cast(),
                                    n_blocks * idx_dim * 4,
                                    hip_sys::hipMemcpyDeviceToDevice,
                                    s_raw,
                                )
                            };
                            if rc != hip_sys::hipSuccess {
                                kv_ok = false;
                                break;
                            }
                        }
                        let n_chunks = n_tok.div_ceil(chunk_cells);
                        for ch in 0..n_chunks {
                            let tok_in_ch = (n_tok - ch * chunk_cells).min(chunk_cells);
                            let pages_in_ch = tok_in_ch.div_ceil(page_size);
                            let n_rows = pages_in_ch * n_kv * page_size;
                            let (src_row0, dst_row0) = if pool_active {
                                let Some(&spc) = src_tbl.get(ch) else {
                                    kv_ok = false;
                                    break;
                                };
                                let Some(&dpc) = dst_tbl.get(ch) else {
                                    kv_ok = false;
                                    break;
                                };
                                if spc < 0 || dpc < 0 {
                                    kv_ok = false;
                                    break;
                                }
                                (
                                    (spc as usize) * chunk_cells * n_kv,
                                    (dpc as usize) * chunk_cells * n_kv,
                                )
                            } else {
                                (ch * chunk_cells * n_kv, ch * chunk_cells * n_kv)
                            };
                            let cp = |dst_p: *mut u8, src_p: *const u8, row_bytes: usize| -> bool {
                                if dst_p.is_null() || src_p.is_null() {
                                    return true;
                                }
                                let rc = unsafe {
                                    hip_sys::hipMemcpyAsync(
                                        dst_p.add(dst_row0 * row_bytes).cast(),
                                        src_p.add(src_row0 * row_bytes).cast(),
                                        n_rows * row_bytes,
                                        hip_sys::hipMemcpyDeviceToDevice,
                                        s_raw,
                                    )
                                };
                                rc == hip_sys::hipSuccess
                            };
                            if ss_dst.kv_rht_fmt != 0 {
                                let (dk, sk, k_b) = if ss_dst.kv_rht_fmt == 6 {
                                    (ss_dst.k_q.cast(), ss_src.k_q.cast(), hd / 4)
                                } else {
                                    (ss_dst.k_q4, ss_src.k_q4, hd / 2)
                                };
                                let (dv, sv, v_b) = if ss_dst.kv_rht_fmt == 4 {
                                    (ss_dst.v_q4, ss_src.v_q4, hd / 2)
                                } else {
                                    (ss_dst.v_q.cast(), ss_src.v_q.cast(), hd / 4)
                                };
                                kv_ok &= cp(dk, sk, k_b);
                                kv_ok &= cp(dv, sv, v_b);
                                kv_ok &= cp(
                                    ss_dst.k_scale.cast(),
                                    ss_src.k_scale.cast(),
                                    kv_q8_groups * 2,
                                );
                                kv_ok &= cp(
                                    ss_dst.v_scale.cast(),
                                    ss_src.v_scale.cast(),
                                    kv_q8_groups * 2,
                                );
                            } else if ss_dst.kv_hybrid {
                                kv_ok &= cp(ss_dst.k_q.cast(), ss_src.k_q.cast(), hd);
                                kv_ok &= cp(
                                    ss_dst.k_scale.cast(),
                                    ss_src.k_scale.cast(),
                                    kv_q8_groups * 2,
                                );
                                kv_ok &= cp(ss_dst.v_q4, ss_src.v_q4, q4_row);
                            } else if ss_dst.kv_q4 {
                                kv_ok &= cp(ss_dst.k_q4, ss_src.k_q4, q4_row);
                                kv_ok &= cp(ss_dst.v_q4, ss_src.v_q4, q4_row);
                            } else if ss_dst.kv_int8 {
                                kv_ok &= cp(ss_dst.k_q.cast(), ss_src.k_q.cast(), hd);
                                kv_ok &= cp(ss_dst.v_q.cast(), ss_src.v_q.cast(), hd);
                                kv_ok &= cp(
                                    ss_dst.k_scale.cast(),
                                    ss_src.k_scale.cast(),
                                    kv_q8_groups * 2,
                                );
                                kv_ok &= cp(
                                    ss_dst.v_scale.cast(),
                                    ss_src.v_scale.cast(),
                                    kv_q8_groups * 2,
                                );
                            } else {
                                kv_ok &= cp(ss_dst.k_pool.cast(), ss_src.k_pool.cast(), hd * 2);
                                kv_ok &= cp(ss_dst.v_pool.cast(), ss_src.v_pool.cast(), hd * 2);
                            }
                            if !kv_ok {
                                break;
                            }
                        }
                        if !kv_ok {
                            break;
                        }
                    }
                    if !kv_ok {
                        return self
                            .prepare_lane_for_prompt(slot, prompt)
                            .map(|n| (n, None));
                    }
                    let src_lane = match src_slot {
                        None => &self.main_lane,
                        Some(idx) => &self.batch_lanes[idx],
                    };
                    cloned_for_dst = Some((
                        src_lane.checkpoints[ci].clone(),
                        src_lane.checkpoint_gdn_dev.get(ci).cloned().flatten(),
                    ));
                }
                let (ckpt_ids, n) = {
                    let lane = match src_slot {
                        None => &self.main_lane,
                        Some(idx) => &self.batch_lanes[idx],
                    };
                    let ckpt = &lane.checkpoints[ci];
                    if let Some(Some(gd)) = lane.checkpoint_gdn_dev.get(ci) {
                        let rc = unsafe {
                            hip_sys::hipMemcpyAsync(
                                lay.gdn_state.cast(),
                                gd.as_ptr().cast(),
                                gd.len(),
                                hip_sys::hipMemcpyDeviceToDevice,
                                s_raw,
                            )
                        };
                        if rc != hip_sys::hipSuccess {
                            super::conv_state::checkpoint_restore(ckpt, &dev, &lay)?;
                        } else {
                            let n_qsa = (lay.n_qsa as usize).min(lay.qsa.len());
                            let tail_b = if n_qsa > 0 {
                                ckpt.tails.len() / n_qsa
                            } else {
                                0
                            };
                            let dead_b = if n_qsa > 0 {
                                ckpt.dead.len() / n_qsa
                            } else {
                                0
                            };
                            let bp_b = if n_qsa > 0 {
                                ckpt.block_pos.len() / n_qsa
                            } else {
                                0
                            };
                            if !ckpt.ple.is_empty() && !lay.ple_hist.is_null() {
                                unsafe {
                                    let _ = hip_sys::hipMemcpyAsync(
                                        lay.ple_hist.cast(),
                                        ckpt.ple.as_ptr().cast(),
                                        ckpt.ple.len(),
                                        hip_sys::hipMemcpyHostToDevice,
                                        s_raw,
                                    );
                                }
                            }
                            for (j, st) in lay.qsa[..n_qsa].iter().enumerate() {
                                unsafe {
                                    if tail_b > 0 {
                                        let _ = hip_sys::hipMemcpyAsync(
                                            st.idx_tail.cast(),
                                            ckpt.tails[j * tail_b..].as_ptr().cast(),
                                            tail_b,
                                            hip_sys::hipMemcpyHostToDevice,
                                            s_raw,
                                        );
                                    }
                                    if dead_b > 0 {
                                        let _ = hip_sys::hipMemcpyAsync(
                                            st.idx_dead.cast(),
                                            ckpt.dead[j * dead_b..].as_ptr().cast(),
                                            dead_b,
                                            hip_sys::hipMemcpyHostToDevice,
                                            s_raw,
                                        );
                                    }
                                    if bp_b > 0 {
                                        let _ = hip_sys::hipMemcpyAsync(
                                            st.idx_block_pos.cast(),
                                            ckpt.block_pos[j * bp_b..].as_ptr().cast(),
                                            bp_b,
                                            hip_sys::hipMemcpyHostToDevice,
                                            s_raw,
                                        );
                                    }
                                    if !ckpt.ids.is_empty() && dead_b > 0 {
                                        let row = ckpt.ids.len() / lay.idx_block as usize;
                                        let dst =
                                            st.idx_pooled.add(row * lay.idx_key_dim as usize * 4);
                                        let _ = hip_sys::hipMemcpyAsync(
                                            dst.cast(),
                                            ckpt.dead[j * dead_b..].as_ptr().cast(),
                                            dead_b,
                                            hip_sys::hipMemcpyHostToDevice,
                                            s_raw,
                                        );
                                    }
                                }
                            }
                            let _ = self.sync_stream();
                        }
                    } else {
                        super::conv_state::checkpoint_restore(ckpt, &dev, &lay)?;
                    }
                    (ckpt.ids.clone(), ckpt.ids.len())
                };
                if let Some((ck_clone, gd_clone)) = cloned_for_dst {
                    let dst_lane = match slot {
                        None => &mut self.main_lane,
                        Some(idx) => &mut self.batch_lanes[idx],
                    };
                    dst_lane.checkpoints.clear();
                    dst_lane.checkpoint_preds.clear();
                    dst_lane.checkpoint_gdn_dev.clear();
                    dst_lane.checkpoints.push(ck_clone);
                    dst_lane.checkpoint_preds.push(Some(pred));
                    dst_lane.checkpoint_gdn_dev.push(gd_clone);
                }
                let ple_prev = [
                    if n >= 2 { ckpt_ids[n - 2] } else { -1 },
                    if n >= 1 { ckpt_ids[n - 1] } else { -1 },
                ];
                let ple_token = if n >= 1 { ckpt_ids[n - 1] } else { -1 };
                match slot {
                    None => {
                        self.objects.main_session.ple_prev = ple_prev;
                        self.objects.main_session.ple_token = ple_token;
                        self.main_lane.live_ids = ckpt_ids;
                        self.main_lane.ple_prev = ple_prev;
                        self.main_lane.ple_token = ple_token;
                    }
                    Some(idx) => {
                        self.objects.batch_sessions[idx].ple_prev = ple_prev;
                        self.objects.batch_sessions[idx].ple_token = ple_token;
                        self.batch_lanes[idx].live_ids = ckpt_ids;
                        self.batch_lanes[idx].ple_prev = ple_prev;
                        self.batch_lanes[idx].ple_token = ple_token;
                    }
                }
                return Ok((n, Some(pred)));
            }
        }
        self.prepare_lane_for_prompt(slot, prompt)
            .map(|n| (n, None))
    }

    /// Reuse `slot`'s live prefix or restore the longest matching in-RAM checkpoint for `prompt`.
    /// Falls back to resetting only `slot` and returning `0` when no prefix matches.
    pub fn prepare_lane_for_prompt(
        &mut self,
        slot: Option<usize>,
        prompt: &[i64],
    ) -> Result<usize, String> {
        let live_reuse = match slot {
            None => self.main_lane.reusable_prefix(prompt),
            Some(idx) => self
                .batch_lanes
                .get(idx)
                .ok_or_else(|| format!("standalone: batch slot {idx} out of range"))?
                .reusable_prefix(prompt),
        };
        if let Some(n) = live_reuse {
            if n < prompt.len() {
                return Ok(n);
            }
        }
        // Check in-RAM checkpoint chain for longest strict prefix of `prompt`.
        let ckpt_idx = match slot {
            None => self.main_lane.best_checkpoint_index(prompt),
            Some(idx) => self.batch_lanes[idx].best_checkpoint_index(prompt),
        };
        if std::env::var("TALUS_CKPT_TRACE").ok().as_deref() == Some("1") && prompt.len() >= 128 {
            let (live_len, ckpt_lens) = match slot {
                None => (
                    self.main_lane.live_ids.len(),
                    self.main_lane
                        .checkpoints
                        .iter()
                        .map(|c| c.ids.len())
                        .collect::<Vec<_>>(),
                ),
                Some(idx) => (
                    self.batch_lanes[idx].live_ids.len(),
                    self.batch_lanes[idx]
                        .checkpoints
                        .iter()
                        .map(|c| c.ids.len())
                        .collect::<Vec<_>>(),
                ),
            };
            eprintln!(
                "[ckpt_trace] prepare slot={slot:?} prompt_len={} live_len={live_len} live_reuse={live_reuse:?} ckpt_lens={ckpt_lens:?} hit={ckpt_idx:?}",
                prompt.len()
            );
        }
        if let Some(ci) = ckpt_idx {
            let lay = self.build_p5_layout(slot)?;
            let dev = Self::p5_device_standalone();
            let (ckpt_ids, n) = {
                let ckpt = match slot {
                    None => &self.main_lane.checkpoints[ci],
                    Some(idx) => &self.batch_lanes[idx].checkpoints[ci],
                };
                super::conv_state::checkpoint_restore(ckpt, &dev, &lay)?;
                (ckpt.ids.clone(), ckpt.ids.len())
            };
            let ple_prev = [
                if n >= 2 { ckpt_ids[n - 2] } else { -1 },
                if n >= 1 { ckpt_ids[n - 1] } else { -1 },
            ];
            let ple_token = if n >= 1 { ckpt_ids[n - 1] } else { -1 };
            match slot {
                None => {
                    self.objects.main_session.ple_prev = ple_prev;
                    self.objects.main_session.ple_token = ple_token;
                    self.main_lane.live_ids = ckpt_ids;
                    self.main_lane.ple_prev = ple_prev;
                    self.main_lane.ple_token = ple_token;
                }
                Some(idx) => {
                    self.objects.batch_sessions[idx].ple_prev = ple_prev;
                    self.objects.batch_sessions[idx].ple_token = ple_token;
                    self.batch_lanes[idx].live_ids = ckpt_ids;
                    self.batch_lanes[idx].ple_prev = ple_prev;
                    self.batch_lanes[idx].ple_token = ple_token;
                }
            }
            return Ok(n);
        }
        match slot {
            None => {
                self.reset_main_session()?;
            }
            Some(idx) => {
                self.reset_slot(idx)?;
            }
        }
        Ok(0)
    }

    /// Return a compact `CKPT` metadata summary for `slot` (`None` = main session).
    pub fn checkpoint_info_line(&self, slot: Option<usize>) -> Result<String, String> {
        let ss = match slot {
            None => &self.objects.main_session,
            Some(idx) => self
                .objects
                .batch_sessions
                .get(idx)
                .ok_or_else(|| format!("standalone: batch slot {idx} out of range"))?,
        };
        let live_len = match slot {
            None => self.main_lane.live_ids.len(),
            Some(idx) => self
                .batch_lanes
                .get(idx)
                .map(|l| l.live_ids.len())
                .unwrap_or(0),
        };
        Ok(format!(
            "CKPT_INFO slot={} live={} gdn_alloc={} qsa_alloc={} ple_token={} ple_prev={},{} mtp_bytes={}",
            slot.map(|i| i as isize).unwrap_or(-1),
            live_len,
            ss.gdn_alloc,
            ss.qsa_alloc,
            ss.ple_token,
            ss.ple_prev[0],
            ss.ple_prev[1],
            self.mtp_arena_bytes()
        ))
    }

    /// Reset a batch slot's device session state (`gdn_state`, `qsa_states`, `ple_hist`) and PLE history.
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        let stream = self.stream.raw().cast();
        let ss = self
            .objects
            .batch_sessions
            .get_mut(slot)
            .ok_or_else(|| format!("standalone: batch slot {slot} out of range"))?;
        // SAFETY: `stream` is live on `self.device`.
        unsafe {
            ss.zero_async(std::ptr::null(), stream);
        }
        ss.ple_prev = [-1, -1];
        ss.ple_token = -1;
        if let Some(lane) = self.batch_lanes.get_mut(slot) {
            lane.clear();
        }
        self.sync_stream()
    }

    fn sampler_params_of(
        cfg: &talus_spec::sampling::SampCfg,
        counter: u64,
    ) -> super::verify_mtp::SamplerParams {
        let greedy = cfg.is_greedy();
        super::verify_mtp::SamplerParams {
            top_k: cfg.top_k.max(0),
            top_p: cfg.top_p,
            min_p: cfg.min_p,
            temperature: if greedy { 0.0 } else { cfg.temp },
            min_keep: 1,
            penalty_last_n: 0,
            penalty_repeat: 1.0,
            penalty_freq: 0.0,
            penalty_present: 0.0,
            seed: if cfg.seed == 0 {
                talus_spec::sampling::Mt19937_64::DEFAULT_SEED
            } else {
                cfg.seed
            },
            counter,
            greedy,
            logit_bias: std::ptr::null(),
            gumbel: false,
        }
    }

    /// Sample row 0 of `head_logits` on the GPU using `tk_qwen4exp_p3_sample_tokens` (for sampled
    /// requests without penalties/bias), avoiding a 1 MB D2H copy + 248k-float CPU softmax.
    fn sample_head_logits_gpu_one(
        &mut self,
        cfg: &talus_spec::sampling::SampCfg,
        counter: u64,
    ) -> Result<i32, String> {
        let p3 = self
            .p3
            .ok_or_else(|| "standalone gpu sample: p3 not bound".to_string())?;
        let va = self
            .objects
            .verifier_arena
            .as_ref()
            .ok_or_else(|| "standalone gpu sample: verifier_arena not allocated".to_string())?;
        let head_logits = va.slot(57).cast::<f32>();
        let nv = self.plan.model_cfg.n_vocab.max(1) as i32;
        let sp = Self::sampler_params_of(cfg, counter);
        let cs = self.stream.raw().cast();
        let rc = unsafe {
            (p3.sample_tokens)(
                head_logits,
                1,
                nv,
                std::ptr::null(),
                0,
                (&sp as *const super::verify_mtp::SamplerParams).cast(),
                self.window_io.m_out.as_device_ptr(),
                cs,
            )
        };
        if rc != 0 {
            return Err(format!("standalone gpu sample_tokens failed (rc={rc})"));
        }
        self.sync_stream()?;
        Ok(unsafe { std::ptr::read_volatile(self.window_io.m_out.as_ptr()) })
    }

    /// Verify a `1 + drafts.len()` window on the GPU with exact speculative rejection sampling
    /// (`tk_qwen4exp_p3_sample_tokens_spec`), falling back to `sample_tokens` if `spec` declines.
    /// Returns `out[0..=drafts.len()]` where `out[i] == drafts[i]` iff draft `i` is accepted.
    fn sample_head_logits_gpu_spec(
        &mut self,
        cfg: &talus_spec::sampling::SampCfg,
        counter: u64,
        drafts: &[i32],
        hq: &[i32],
        n_q: usize,
    ) -> Result<Vec<i32>, String> {
        let p3 = self
            .p3
            .ok_or_else(|| "standalone gpu spec sample: p3 not bound".to_string())?;
        let t = 1 + drafts.len();
        if t > self.window_io.m_out.len() || t > super::verify_mtp::K_VERIFY_MAX_T {
            return Err(format!(
                "standalone gpu spec sample: window {t} exceeds m_out {}",
                self.window_io.m_out.len()
            ));
        }
        if self.d_spec_dtok.is_none() {
            self.d_spec_dtok = Some(
                DeviceBuf::<i32>::alloc(self.device, super::verify_mtp::K_VERIFY_MAX_T)
                    .map_err(|e| format!("standalone d_spec_dtok alloc: {e}"))?,
            );
        }
        if self.d_spec_qbuf.is_none() {
            self.d_spec_qbuf = Some(
                DeviceBuf::<i32>::alloc(
                    self.device,
                    super::verify_mtp::K_VERIFY_MAX_T * super::verify_mtp::K_SPEC_Q_STRIDE,
                )
                .map_err(|e| format!("standalone d_spec_qbuf alloc: {e}"))?,
            );
        }
        let va = self.objects.verifier_arena.as_ref().ok_or_else(|| {
            "standalone gpu spec sample: verifier_arena not allocated".to_string()
        })?;
        let head_logits = va.slot(57).cast::<f32>();
        let nv = self.plan.model_cfg.n_vocab.max(1) as i32;
        let sp = Self::sampler_params_of(cfg, counter);
        let cs = self.stream.raw();
        let d_dtok = self.d_spec_dtok.as_mut().unwrap().as_mut_ptr();
        let d_qbuf = self.d_spec_qbuf.as_mut().unwrap().as_mut_ptr();
        let nq_use = n_q
            .min(drafts.len())
            .min(hq.len() / super::verify_mtp::K_SPEC_Q_STRIDE);
        let mut judged = false;
        if !drafts.is_empty() {
            let rc1 = unsafe {
                hip_sys::hipMemcpyAsync(
                    d_dtok.cast(),
                    drafts.as_ptr().cast(),
                    drafts.len() * 4,
                    hip_sys::hipMemcpyHostToDevice,
                    cs,
                )
            };
            let rc2 = if nq_use > 0 {
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        d_qbuf.cast(),
                        hq.as_ptr().cast(),
                        nq_use * super::verify_mtp::K_SPEC_Q_STRIDE * 4,
                        hip_sys::hipMemcpyHostToDevice,
                        cs,
                    )
                }
            } else {
                hip_sys::hipSuccess
            };
            if rc1 == hip_sys::hipSuccess && rc2 == hip_sys::hipSuccess {
                let r = unsafe {
                    (p3.sample_tokens_spec)(
                        head_logits,
                        t as i32,
                        nv,
                        std::ptr::null(),
                        0,
                        (&sp as *const super::verify_mtp::SamplerParams).cast(),
                        d_dtok,
                        d_qbuf,
                        nq_use as i32,
                        self.window_io.m_out.as_device_ptr(),
                        cs.cast(),
                    )
                };
                if r < 0 {
                    return Err(format!("standalone gpu sample_tokens_spec failed (rc={r})"));
                }
                judged = r != 0;
            }
        }
        if !judged {
            let rc = unsafe {
                (p3.sample_tokens)(
                    head_logits,
                    t as i32,
                    nv,
                    std::ptr::null(),
                    0,
                    (&sp as *const super::verify_mtp::SamplerParams).cast(),
                    self.window_io.m_out.as_device_ptr(),
                    cs.cast(),
                )
            };
            if rc != 0 {
                return Err(format!("standalone gpu sample_tokens failed (rc={rc})"));
            }
        }
        self.sync_stream()?;
        let mut out = vec![0i32; t];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = unsafe { std::ptr::read_volatile(self.window_io.m_out.as_ptr().add(i)) };
        }
        Ok(out)
    }

    /// Read row `row` of `head_logits` into `logits_buf` and build its sparse target sampling
    /// distribution (`penalties -> top-k -> temperature -> min-p -> top-p`) for exact speculative
    /// rejection sampling (`talus_spec::ssamp::judge`).
    fn target_dist_from_head_logits_row(
        &self,
        row: usize,
        cfg: &talus_spec::sampling::SampCfg,
        recent: &[i32],
        bias: &[(i32, f32)],
        logits_buf: &mut Vec<f32>,
    ) -> Result<talus_spec::ssamp::SparseDist, String> {
        let va = self
            .objects
            .verifier_arena
            .as_ref()
            .ok_or_else(|| "standalone sample: verifier_arena not allocated".to_string())?;
        let head_logits = va.slot(57).cast::<f32>();
        let nv = self.plan.model_cfg.n_vocab.max(1) as usize;
        if logits_buf.len() != nv {
            logits_buf.resize(nv, 0.0);
        }
        let rc = unsafe {
            hip_sys::hipMemcpy(
                logits_buf.as_mut_ptr().cast(),
                head_logits.add(row * nv).cast(),
                nv * 4,
                hip_sys::hipMemcpyDeviceToHost,
            )
        };
        if rc != hip_sys::hipSuccess {
            return Err(format!(
                "standalone sample: logits D2H row {row} failed ({rc:?})"
            ));
        }
        for &(tok, b) in bias {
            if tok >= 0 && (tok as usize) < logits_buf.len() {
                logits_buf[tok as usize] += b;
            }
        }
        let mut ids = Vec::new();
        let mut p = Vec::new();
        talus_spec::sampling::make_dist_sparse(
            logits_buf, nv as i32, cfg, recent, &mut ids, &mut p,
        );
        Ok(talus_spec::ssamp::SparseDist { ids, p })
    }

    /// Read row `row` of `head_logits` from the verifier arena and sample one token with `cfg` + `bias`.
    fn sample_from_head_logits_row(
        &self,
        row: usize,
        cfg: &talus_spec::sampling::SampCfg,
        recent: &[i32],
        rng: &mut talus_spec::sampling::Mt19937_64,
        bias: &[(i32, f32)],
    ) -> Result<i32, String> {
        let va = self
            .objects
            .verifier_arena
            .as_ref()
            .ok_or_else(|| "standalone sample: verifier_arena not allocated".to_string())?;
        let head_logits = va.slot(57).cast::<f32>();
        let nv = self.plan.model_cfg.n_vocab.max(1) as usize;
        let mut logits = vec![0f32; nv];
        let rc = unsafe {
            hip_sys::hipMemcpy(
                logits.as_mut_ptr().cast(),
                head_logits.add(row * nv).cast(),
                nv * 4,
                hip_sys::hipMemcpyDeviceToHost,
            )
        };
        if rc != hip_sys::hipSuccess {
            return Err(format!(
                "standalone sample: logits D2H row {row} failed ({rc:?})"
            ));
        }
        for &(tok, b) in bias {
            if tok >= 0 && (tok as usize) < logits.len() {
                logits[tok as usize] += b;
            }
        }
        Ok(talus_spec::sampling::sample_from_logits(
            &logits, cfg, recent, rng,
        ))
    }

    /// Read row `row` of `head_logits` and sample one token constrained by `matcher` (`None` if no
    /// token can legally continue the JSON grammar).
    #[allow(clippy::too_many_arguments)]
    fn sample_from_head_logits_row_grammar(
        &self,
        row: usize,
        cfg: &talus_spec::sampling::SampCfg,
        recent: &[i32],
        rng: &mut talus_spec::sampling::Mt19937_64,
        bias: &[(i32, f32)],
        matcher: &talus_text::json_grammar::Matcher,
        scratch: &mut Vec<f32>,
    ) -> Result<Option<i32>, String> {
        let va = self
            .objects
            .verifier_arena
            .as_ref()
            .ok_or_else(|| "standalone sample: verifier_arena not allocated".to_string())?;
        let head_logits = va.slot(57).cast::<f32>();
        let nv = self.plan.model_cfg.n_vocab.max(1) as usize;
        let mut logits = vec![0f32; nv];
        let rc = unsafe {
            hip_sys::hipMemcpy(
                logits.as_mut_ptr().cast(),
                head_logits.add(row * nv).cast(),
                nv * 4,
                hip_sys::hipMemcpyDeviceToHost,
            )
        };
        if rc != hip_sys::hipSuccess {
            return Err(format!(
                "standalone sample: logits D2H row {row} failed ({rc:?})"
            ));
        }
        for &(tok, b) in bias {
            if tok >= 0 && (tok as usize) < logits.len() {
                logits[tok as usize] += b;
            }
        }
        let greedy = cfg.is_greedy() && !cfg.has_penalties(recent);
        Ok(crate::grammar::pick(
            matcher,
            &logits,
            greedy,
            scratch,
            |masked| talus_spec::sampling::sample_from_logits(masked, cfg, recent, rng),
        ))
    }

    /// Best tokenizer directory (`<pack>/tokenizer`) or GGUF path carrying `tokenizer.ggml.tokens`
    /// for lazy `GrammarCtx` construction.
    fn grammar_model_path(&self) -> Option<std::path::PathBuf> {
        if !self.plan.opts.pack.is_empty() {
            let tok_dir = std::path::Path::new(&self.plan.opts.pack).join("tokenizer");
            if tok_dir.join("vocab.json").exists() {
                return Some(tok_dir);
            }
        }
        for cand in [
            self.plan.opts.native_preset.as_str(),
            self.plan.opts.embd_gguf.as_str(),
            self.plan.opts.native_head_gguf.as_str(),
            self.plan.opts.ple_gguf.as_str(),
        ] {
            if !cand.is_empty() {
                return Some(std::path::PathBuf::from(cand));
            }
        }
        None
    }

    fn grammar_eos_ids(&self) -> Vec<i32> {
        if self.plan.opts.eos_ids.is_empty() {
            vec![248_044, 248_046]
        } else {
            self.plan.opts.eos_ids.iter().map(|&e| e as i32).collect()
        }
    }

    /// Read row 0 of `head_logits` from the verifier arena and sample one token with `cfg` + `bias`.
    fn sample_from_head_logits(
        &self,
        cfg: &talus_spec::sampling::SampCfg,
        recent: &[i32],
        rng: &mut talus_spec::sampling::Mt19937_64,
        bias: &[(i32, f32)],
    ) -> Result<i32, String> {
        self.sample_from_head_logits_row(0, cfg, recent, rng, bias)
    }

    /// Run a prompt + generation sequence on `slot` (`None` = main session, `Some(i)` = batch slot `i`)
    /// with full sampling, per-lane PLE isolation, and prefix/restore continuation.
    pub fn run_gen_request_slot_sampled(
        &mut self,
        slot: Option<usize>,
        max_new: i64,
        prompt: &[i64],
        max_t: i32,
        run_post: bool,
        samp: &talus_spec::sampling::SampCfg,
        bias: &[(i32, f32)],
        ignore_eos: bool,
    ) -> Result<Vec<i32>, String> {
        if prompt.is_empty() {
            return Err("GEN: prompt must not be empty".into());
        }
        // Check whether this lane already holds a live/restored prefix matching `prompt`.
        let reuse_len = match slot {
            None => self.main_lane.reusable_prefix(prompt),
            Some(idx) => self
                .batch_lanes
                .get(idx)
                .ok_or_else(|| format!("standalone: batch slot {idx} out of range"))?
                .reusable_prefix(prompt),
        };
        let start_pos = match reuse_len {
            Some(n) if n < prompt.len() => n,
            _ => {
                match slot {
                    None => self.reset_main_session()?,
                    Some(idx) => self.reset_slot(idx)?,
                }
                0
            }
        };
        if self.objects.kv_pool.active() {
            let need_cells = (prompt.len() as i64) + max_new.max(0) + 64;
            let lane_idx = match slot {
                None => 0,
                Some(idx) => idx + 1,
            };
            if !self.objects.kv_pool.reserve_lane(lane_idx, need_cells)? {
                return Err(format!(
                    "KV pool full: the decoding lanes hold all {} cells of --kv-pool-tokens; try again when one finishes",
                    self.objects.kv_pool.pool_stats(0).0
                ));
            }
        }
        let mut recent: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let mut rng = talus_spec::sampling::Mt19937_64::new(if samp.seed == 0 {
            talus_spec::sampling::Mt19937_64::DEFAULT_SEED
        } else {
            samp.seed
        });
        let need_host_sample = !samp.is_greedy() || samp.has_penalties(&recent) || !bias.is_empty();
        // Feed prompt tokens through the captured T=1 HIP graph (`self_commit = true`), which
        // atomically advances GDN conv history, GDN recurrent state, PLE history, and QSA KV/indexer.
        let mut last = 0i32;
        let mut pos = start_pos as i32;
        let prompt_rem: Vec<i32> = prompt[start_pos..].iter().map(|&t| t as i32).collect();
        for &tok in &prompt_rem {
            let _ = self.stage_ple_token_slot(slot, tok)?;
            last = self.forward_token_slot(slot, tok, pos, max_t, run_post)?;
            match slot {
                None => self.main_lane.live_ids.push(tok),
                Some(idx) => self.batch_lanes[idx].live_ids.push(tok),
            }
            pos += 1;
        }
        if need_host_sample {
            last = self.sample_from_head_logits(samp, &recent, &mut rng, bias)?;
        }
        let cap = max_new.max(0) as usize;
        let mut out = Vec::with_capacity(cap);
        if cap == 0 {
            self.touch_lane(slot);
            return Ok(out);
        }
        let is_eos =
            |t: i32| !ignore_eos && (t == 248_044 || t == 248_046 || samp.stop_tokens.contains(&t));
        out.push(last);
        recent.push(last);
        while out.len() < cap && !is_eos(last) {
            let _ = self.stage_ple_token_slot(slot, last)?;
            let greedy_next = self.forward_token_slot(slot, last, pos, max_t, run_post)?;
            match slot {
                None => self.main_lane.live_ids.push(last),
                Some(idx) => self.batch_lanes[idx].live_ids.push(last),
            }
            last = if need_host_sample || samp.has_penalties(&recent) {
                self.sample_from_head_logits(samp, &recent, &mut rng, bias)?
            } else {
                greedy_next
            };
            pos += 1;
            out.push(last);
            recent.push(last);
        }
        self.touch_lane(slot);
        Ok(out)
    }

    fn touch_lane(&mut self, slot: Option<usize>) {
        let now = std::time::Instant::now();
        match slot {
            None => self.main_lane.last_active = now,
            Some(idx) => {
                if let Some(l) = self.batch_lanes.get_mut(idx) {
                    l.last_active = now;
                }
            }
        }
    }

    /// Run a greedy prompt + generation sequence on `slot` (`None` = main session, `Some(i)` = batch slot `i`).
    pub fn run_gen_request_slot(
        &mut self,
        slot: Option<usize>,
        max_new: i64,
        prompt: &[i64],
        max_t: i32,
        run_post: bool,
    ) -> Result<Vec<i32>, String> {
        let greedy_cfg = talus_spec::sampling::SampCfg {
            temp: 0.0,
            ..Default::default()
        };
        self.run_gen_request_slot_sampled(
            slot,
            max_new,
            prompt,
            max_t,
            run_post,
            &greedy_cfg,
            &[],
            false,
        )
    }

    /// Execute a real non-serve CLI generation using `self.plan.opts` (`tokens`, `max_new`,
    /// `greedy`/`temperature`/`top_k`/`top_p`/`seed`), replacing the legacy boot probe.
    pub fn run_cli_generate(&mut self, max_t: i32) -> Result<Vec<i32>, String> {
        let prompt = self.plan.opts.tokens.clone();
        if prompt.is_empty() {
            return Err(
                "talus-qwen4exp: non-serve mode requires prompt tokens (--tokens)".to_string(),
            );
        }
        let max_new = self.plan.opts.max_new;
        let run_post = self.can_run_moe();
        let samp = talus_spec::sampling::SampCfg {
            temp: if self.plan.opts.greedy {
                0.0
            } else {
                self.plan.opts.temperature
            },
            top_p: self.plan.opts.top_p,
            top_k: self.plan.opts.top_k,
            min_p: 0.0,
            seed: self.plan.opts.seed,
            ..Default::default()
        };
        self.run_gen_request_slot_sampled(
            None,
            max_new,
            &prompt,
            max_t,
            run_post,
            &samp,
            &[],
            false,
        )
    }

    /// True if a Rust-owned [`super::weights::ple::PleTable`] is loaded for PLE block injection.
    pub fn ple_state_ready(&self) -> bool {
        self.objects.ple_table.is_some()
    }

    /// Reset the main session's n-gram PLE history (`prev = [-1, -1]`, `token = -1`).
    pub fn reset_ple_history(&mut self) {
        self.objects.main_session.ple_prev = [-1, -1];
        self.objects.main_session.ple_token = -1;
        self.main_lane.ple_prev = [-1, -1];
        self.main_lane.ple_token = -1;
    }

    /// True if MoE post-layer execution can run (either all experts resident OR hybrid cache + file source).
    pub fn can_run_moe(&self) -> bool {
        self.all_experts_resident()
            || (self.objects.expert_cache.is_some() && self.objects.file_source.is_some())
    }

    /// Gather `tokens.len()` 16-head n-gram PLE rows into `window_io.m_ple[..t * n_embd]` in one
    /// batch call and advance ONLY the target lane's `ple_prev` / `ple_token`.
    pub fn stage_ple_window_slot(
        &mut self,
        slot: Option<usize>,
        tokens: &[i32],
    ) -> Result<bool, String> {
        if tokens.is_empty() {
            return Ok(false);
        }
        let mut prev = match slot {
            None => self.objects.main_session.ple_prev,
            Some(idx) => {
                self.objects
                    .batch_sessions
                    .get(idx)
                    .ok_or_else(|| format!("standalone: batch slot {idx} out of range"))?
                    .ple_prev
            }
        };
        let t = tokens.len();
        let n_heads = super::weights::ple_reader::PLE_N_HEADS;
        let mut all_rows = vec![0u32; t * n_heads];
        for (i, &tok) in tokens.iter().enumerate() {
            let mut rows = [0u32; super::weights::ple_reader::PLE_N_HEADS];
            super::weights::ple::ngram_rows_one(tok, prev, &mut rows);
            all_rows[i * n_heads..(i + 1) * n_heads].copy_from_slice(&rows);
            prev = [prev[1], tok];
        }
        let gathered = if let Some(ple) = self.objects.ple_table.as_ref() {
            let n_embd = self.plan.model_cfg.n_embd.max(0) as usize;
            let need = t * n_embd;
            let out = self.window_io.m_ple.as_mut_slice();
            if out.len() < need {
                return Err(format!(
                    "standalone PLE window: m_ple len {} < {need}",
                    out.len()
                ));
            }
            ple.gather_batch(&all_rows, t, &mut out[..need])?;
            true
        } else {
            false
        };
        // NOTE: Do NOT advance `ple_prev`/`ple_token` here — speculative verify windows may
        // reject trailing drafts (`n_keep < tokens.len()`). Callers must call
        // `sync_lane_ple_prev_from_live_ids(slot)` once `live_ids` is extended with the
        // accepted prefix.
        Ok(gathered)
    }

    /// Synchronize `ple_prev` and `ple_token` on both `OwnedSession` and `LaneConvState` from the
    /// last two committed tokens of `live_ids` (used after every multi-token prefill/verify commit).
    pub fn sync_lane_ple_prev_from_live_ids(&mut self, slot: Option<usize>) {
        match slot {
            None => {
                let ids = &self.main_lane.live_ids;
                let n = ids.len();
                let prev = [
                    if n >= 2 { ids[n - 2] } else { -1 },
                    if n >= 1 { ids[n - 1] } else { -1 },
                ];
                let tok = if n >= 1 { ids[n - 1] } else { -1 };
                self.objects.main_session.ple_prev = prev;
                self.objects.main_session.ple_token = tok;
                self.main_lane.ple_prev = prev;
                self.main_lane.ple_token = tok;
            }
            Some(idx) => {
                if let (Some(lane), Some(ss)) = (
                    self.batch_lanes.get_mut(idx),
                    self.objects.batch_sessions.get_mut(idx),
                ) {
                    let ids = &lane.live_ids;
                    let n = ids.len();
                    let prev = [
                        if n >= 2 { ids[n - 2] } else { -1 },
                        if n >= 1 { ids[n - 1] } else { -1 },
                    ];
                    let tok = if n >= 1 { ids[n - 1] } else { -1 };
                    ss.ple_prev = prev;
                    ss.ple_token = tok;
                    lane.ple_prev = prev;
                    lane.ple_token = tok;
                }
            }
        }
    }

    /// Gather the 16-head n-gram PLE row for `(token, lane.ple_prev)` into `window_io.m_ple[..n_embd]`
    /// purely in Rust and advance ONLY the target lane's `ple_prev` / `ple_token` (never contaminating
    /// `main_session` when running a batch slot).
    pub fn stage_ple_token_slot(
        &mut self,
        slot: Option<usize>,
        token: i32,
    ) -> Result<bool, String> {
        let prev = match slot {
            None => self.objects.main_session.ple_prev,
            Some(idx) => {
                self.objects
                    .batch_sessions
                    .get(idx)
                    .ok_or_else(|| format!("standalone: batch slot {idx} out of range"))?
                    .ple_prev
            }
        };
        let next_prev = [prev[1], token];
        let gathered = if let Some(ple) = self.objects.ple_table.as_ref() {
            let n_embd = self.plan.model_cfg.n_embd.max(0) as usize;
            let out = self.window_io.m_ple.as_mut_slice();
            if out.len() < n_embd {
                return Err(format!(
                    "standalone PLE: m_ple len {} < n_embd {}",
                    out.len(),
                    n_embd
                ));
            }
            let mut rows = [0u32; super::weights::ple_reader::PLE_N_HEADS];
            super::weights::ple::ngram_rows_one(token, prev, &mut rows);
            ple.gather_batch(&rows, 1, &mut out[..n_embd])?;
            true
        } else {
            false
        };
        match slot {
            None => {
                self.objects.main_session.ple_prev = next_prev;
                self.objects.main_session.ple_token = token;
                self.main_lane.ple_prev = next_prev;
                self.main_lane.ple_token = token;
            }
            Some(idx) => {
                self.objects.batch_sessions[idx].ple_prev = next_prev;
                self.objects.batch_sessions[idx].ple_token = token;
                if let Some(lane) = self.batch_lanes.get_mut(idx) {
                    lane.ple_prev = next_prev;
                    lane.ple_token = token;
                }
            }
        }
        Ok(gathered)
    }

    /// Gather the 16-head n-gram PLE row for `(token, *prev)` into `window_io.m_ple[..n_embd]`
    /// on the main session and slide `*prev = [prev[1], token]`.
    pub fn stage_ple_token(&mut self, token: i32, prev: &mut [i32; 2]) -> Result<bool, String> {
        self.objects.main_session.ple_prev = *prev;
        let ok = self.stage_ple_token_slot(None, token)?;
        *prev = self.objects.main_session.ple_prev;
        Ok(ok)
    }

    /// Run a greedy prompt + generation sequence on the main session through [`Self::forward_token_slot`].
    pub fn run_gen_request(
        &mut self,
        max_new: i64,
        prompt: &[i64],
        max_t: i32,
        run_post: bool,
    ) -> Result<Vec<i32>, String> {
        self.run_gen_request_slot(None, max_new, prompt, max_t, run_post)
    }

    /// Run the standalone Rust stdio serve loop through the unified
    /// [`talus_sched::serve_batched_stdio`] driver (`BatchedEngineBackend`, Cut 3C step 3).
    pub fn serve_stdio(&mut self, max_t: i32) -> Result<(), String> {
        use std::sync::Arc;
        use talus_sched::batch::{serve_batched_stdio, LoopTimers, ServeStartup};
        use talus_sched::InputQueue;

        let cache_slots = self
            .objects
            .expert_cache
            .as_ref()
            .map(|c| c.slots)
            .unwrap_or(0);
        let cache_mib = self.expert_cache_device_bytes() >> 20;
        let vram_free_mib = super::weights::sys::available_memory_bytes()
            .map(|(a, _)| a >> 20)
            .unwrap_or(0);
        let max_ctx = self.plan.opts.max_context;
        let kv_name = if self.plan.opts.kv.is_empty() {
            "f16"
        } else {
            self.plan.opts.kv.as_str()
        };
        let mtp_max = if self.objects.mtp_arena.is_some() || super::dflash::is_active() {
            self.plan.opts.spec.max(0)
        } else {
            0
        };
        let lookup_on = i32::from(self.plan.opts.spec > 0 || max_t > 1);
        if self.plan.opts.vision && self.vision_encoder.is_none() {
            if let Some(mm) = std::env::var_os("TALUS_VISION_MM") {
                let max_rows = std::env::var("TALUS_VISION_MAX_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(16_384);
                match super::vision::NativeEncoder::open(std::path::Path::new(&mm), max_rows) {
                    Ok(enc) => {
                        eprintln!(
                            "talus-qwen4exp: standalone native vision tower: width {}, {} MiB on device",
                            super::vision::ImageEncoder::n_embd(&enc),
                            enc.device_bytes() >> 20,
                        );
                        // The tower's residency is a load-time fact: record it on the row
                        // cache so `VROW` goes on the wire from boot (and stays live on
                        // every row event), the way the C++ loop's did - without it the
                        // server's Vision row has no face, counters or tower clause.
                        self.vision_cache
                            .set_residency(enc.device_bytes(), enc.floor_claim());
                        self.vision_encoder = Some(enc);
                    }
                    Err(e) => {
                        eprintln!("talus-qwen4exp: standalone native vision open failed: {e}");
                    }
                }
            }
        }
        let n_batch = self.objects.batch_sessions.len();
        let sp_on = i32::from(std::env::var("TALUS_SLOT_PREFILL").ok().as_deref() != Some("0"));
        let batch_kv = if n_batch > 0 {
            format!(" batch_slots={n_batch} slot_prefill={sp_on}")
        } else {
            String::new()
        };
        let (pool_cells, _, _, _, _) = self.objects.kv_pool.pool_stats(n_batch.max(1));
        let pool_kv = if self.objects.kv_pool.active() {
            let pool_mib = self.objects.kv_pool.virtual_bytes() >> 20;
            format!(" kv_pool_tokens={pool_cells} kv_pool_mib={pool_mib}")
        } else {
            String::new()
        };
        // The full bucket line (weights incl. the pack arena, expert tier, MTP, DFlash,
        // per-lane sessions, live process figures): see [`Self::mem_report_line`].
        let mem_line = self.mem_report_line();
        let vis_kv = if self.vision_encoder.is_some() {
            " vision=1 vision_native=1"
        } else if self.plan.opts.vision {
            " vision=1"
        } else {
            ""
        };
        let grammar_kv = if self.grammar_model_path().is_some() {
            " grammar=json_schema"
        } else {
            ""
        };
        let info_line = format!(
            "INFO logit_bias=1 context={max_ctx} kv={kv_name} expert_slots={cache_slots} expert_cache_mib={cache_mib} spec={max_t} mtp_max={mtp_max} lookup={lookup_on} vram_free_mib={vram_free_mib} cache_evict=1{grammar_kv} verify_mib={}{}{}{} engine=standalone-rust\n{mem_line}",
            self.verifier_arena_bytes() >> 20,
            batch_kv,
            pool_kv,
            vis_kv,
        );
        let ready_body = format!("{max_ctx} stop");
        let startup = ServeStartup {
            info: &info_line,
            vrow: None,
            ready: &ready_body,
        };
        let trace = std::env::var("TALUS_FN_STANDALONE_TRACE").ok().as_deref() == Some("1");
        let n_slots = self.objects.batch_sessions.len().max(1);
        let mut adapter = StandaloneServeAdapter {
            rt: self,
            max_t,
            trace,
            batch: OwnedBatchState::new(n_slots),
            coalesce_until: None,
            coalesce_cap: None,
            grammar_ctx: None,
            grammar_scratch: Vec::new(),
        };
        let input = Arc::new(InputQueue::new());
        input.attach_stdin();
        let mut stdout = std::io::stdout();
        serve_batched_stdio(
            &mut adapter,
            &input,
            &mut stdout,
            &startup,
            LoopTimers::default(),
        )
        .map_err(|e| format!("serve_batched_stdio: {e}"))
    }

    /// Synchronize the runtime's primary HIP stream.
    pub fn sync_stream(&self) -> Result<(), String> {
        self.stream
            .synchronize()
            .map_err(|e| format!("standalone stream synchronize: {e}"))
    }

    /// Resolve stateless `tk_qwen4exp_p2_*` and `tk_qwen4exp_p3_*` GPU kernel launchers
    /// from the already loaded `RTLD_GLOBAL` kernel plugin.
    pub fn bind_stateless_launchers(&mut self) -> Result<(), String> {
        let p2 = P2Ffi::load().ok();
        let p3 = Fnp3Fns::load().map_err(|e| format!("bind P3 stateless launchers: {e}"))?;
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
                    c"tk_qwen4exp_p3_enable_native_defaults_raw".as_ptr(),
                )
            };
            if !sym.is_null() {
                let f: unsafe extern "C" fn() = unsafe { std::mem::transmute_copy(&sym) };
                unsafe { f() };
            }
        }
        if self.objects.ple_table.is_some() && self.ple_scratch.is_none() {
            extern "C" {
                fn dlsym(
                    handle: *mut std::ffi::c_void,
                    symbol: *const std::ffi::c_char,
                ) -> *mut std::ffi::c_void;
            }
            let sb_sym = unsafe {
                dlsym(
                    std::ptr::null_mut(),
                    c"tk_qwen4exp_p3_ple_scratch_bytes_raw".as_ptr(),
                )
            };
            if !sb_sym.is_null() {
                let sb_fn: unsafe extern "C" fn() -> i64 =
                    unsafe { std::mem::transmute_copy(&sb_sym) };
                let sb = unsafe { sb_fn() }.max(0);
                let hc_dim = (self.plan.model_cfg.hc.max(1) as u64)
                    * (self.plan.model_cfg.n_embd.max(0) as u64);
                let norm_bytes = hc_dim * 4;
                let total = (sb as u64).saturating_add(norm_bytes).saturating_add(256);
                let buf = DeviceBuf::<u8>::zeros(self.device, total as usize)
                    .map_err(|e| format!("standalone ple_scratch alloc: {e}"))?;
                self.ple_scratch = Some(buf);
                self.ple_scratch_bytes = sb;
            }
        }
        self.p2 = p2;
        self.p3 = Some(p3);
        // Initialize pure-Rust batched WMMA/hipBLASLt prefill workspace when `--prefill > 0`.
        if self.plan.opts.prefill_chunk > 0 && self.owned_prefill.is_none() {
            let max_chunk = (self.plan.opts.prefill_chunk as usize).clamp(
                super::prefill_owned::OWNED_PREFILL_MIN_CHUNK,
                super::prefill_owned::OWNED_PREFILL_MAX_CHUNK,
            );
            let max_cells = self.objects.main_session.max_cells.max(1024);
            match super::prefill_owned::OwnedPrefill::new(
                self.device,
                &self.plan.model_cfg,
                max_cells,
                max_chunk,
                self.stream.raw().cast(),
            ) {
                Ok(pf) => {
                    eprintln!(
                        "talus-qwen4exp: pure-Rust OwnedPrefill ready (max_chunk={})",
                        pf.max_chunk
                    );
                    self.owned_prefill = Some(pf);
                }
                Err(e) => {
                    eprintln!("talus-qwen4exp: OwnedPrefill unavailable ({e}); using decode-window prefill");
                }
            }
        }
        // Initialize pure-Rust DFlash2 block-diffusion drafter if `--dflash` / `TALUS_Q4_DFLASH` is set.
        let df_model = if let (Some(nh), Ok(Some(emb))) = (
            self.objects.weights.native_head.as_ref(),
            self.standalone_embed(),
        ) {
            Some(super::dflash::DfStandaloneModel {
                head_w: nh.weights as *const std::ffi::c_void,
                head_ty: nh.ty,
                n_vocab: self.plan.model_cfg.n_vocab,
                emb_ty: emb.ty,
                emb_table: emb.table,
                emb_row_bytes: emb.row_bytes,
                emb_n_embd: emb.n_embd,
                max_slots: self.objects.batch_sessions.len() + 1,
                stream: self.stream.raw(),
            })
        } else {
            None
        };
        unsafe {
            super::dflash::maybe_init_standalone(df_model);
            if super::dflash::is_active() {
                super::dflash::note_solo_mtp(std::ptr::dangling_mut::<std::ffi::c_void>());
            }
        }
        Ok(())
    }

    /// Return the last error string reported by the stateless P3 kernel launcher layer.
    pub fn p3_last_error(&self) -> String {
        let Some(p3) = self.p3.as_ref() else {
            return String::new();
        };
        let mut buf = [0u8; 512];
        // SAFETY: valid writable buffer and length.
        let n = unsafe { (p3.last_error)(buf.as_mut_ptr().cast(), buf.len()) };
        if n <= 0 {
            return String::new();
        }
        let end = (n as usize).min(buf.len());
        String::from_utf8_lossy(&buf[..end]).into_owned()
    }

    /// Query runtime feature flags reported by the stateless P3 kernel plugin.
    pub fn p3_runtime_flags(&self) -> Option<u64> {
        // SAFETY: pure query with no side effects.
        self.p3.as_ref().map(|p3| unsafe { (p3.runtime_flags)() })
    }

    /// Build [`TkP3HeadWeights`] directly from Rust-owned `Q4LoadedWeights` without calling
    /// into C++ `tk_qwen4exp_p3_head_weights`.
    pub fn build_head_weights(&self) -> Result<TkP3HeadWeights, String> {
        let wt = &self.objects.weights.table;
        let nd = self.objects.weights.native_dense.as_ref();
        let find_ref = |name: &str| {
            wt.find(name)
                .ok_or_else(|| format!("standalone: {name} is missing"))
        };
        let hc_q8_of = |name: &str| -> *const u8 {
            nd.and_then(|d| d.attach.get(name))
                .map(|a| a.hc_q8 as *const u8)
                .unwrap_or(std::ptr::null())
        };
        let hn = find_ref("output_hc_norm.weight")?;
        let hd = find_ref("output_hc_down.weight")?;
        let hu = find_ref("output_hc_up.weight")?;
        let forms_ok = hn.kind == WeightKind::F32
            && hd.kind == WeightKind::Bf16InF32
            && hu.kind == WeightKind::Bf16InF32;
        Ok(TkP3HeadWeights {
            norm: hn.data.cast(),
            down: hd.data.cast(),
            up: hu.data.cast(),
            q8_down: hc_q8_of("output_hc_down.weight"),
            q8_up: hc_q8_of("output_hc_up.weight"),
            forms_ok: i32::from(forms_ok),
        })
    }

    /// Build [`TkP3LayerWeights`] directly from Rust-owned `Q4LoadedWeights` without calling
    /// into C++ `tk_qwen4exp_p3_layer_weights`.
    pub fn build_layer_weights(
        &self,
        layer: i32,
        is_qsa: bool,
    ) -> Result<TkP3LayerWeights, String> {
        let wt = &self.objects.weights.table;
        let nd = self.objects.weights.native_dense.as_ref();
        let lname = |suffix: &str| format!("blk.{layer}.{suffix}");
        let need = |suffix: &str| {
            let name = lname(suffix);
            wt.find(&name)
                .ok_or_else(|| format!("standalone: {name} is missing"))
        };
        let need_native = |suffix: &str| -> Result<(i32, *const std::ffi::c_void), String> {
            let name = lname(suffix);
            let _ = need(suffix)?;
            let att = nd
                .and_then(|d| d.attach.get(&name))
                .filter(|a| a.native_data != 0)
                .ok_or_else(|| {
                    format!("standalone: {name} is not served natively (run with --native)")
                })?;
            Ok((att.native_type, att.native_data as *const std::ffi::c_void))
        };
        let hc_q8_of = |suffix: &str| -> *const u8 {
            let name = lname(suffix);
            nd.and_then(|d| d.attach.get(&name))
                .map(|a| a.hc_q8 as *const u8)
                .unwrap_or(std::ptr::null())
        };

        // SAFETY: all fields are pointers or integers; zero is a valid initial state.
        let mut o: TkP3LayerWeights = unsafe { std::mem::zeroed() };
        o.is_qsa = i32::from(is_qsa);
        for (h, pfx) in ["hc_attn_", "hc_ffn_"].iter().enumerate() {
            let ns = format!("{pfx}norm.weight");
            let ds = format!("{pfx}down.weight");
            let us = format!("{pfx}up.weight");
            let is = format!("{pfx}inject.weight");
            let n = need(&ns)?;
            let d = need(&ds)?;
            let u = need(&us)?;
            let i = need(&is)?;
            o.hc_norm[h] = n.data.cast();
            o.hc_down[h] = d.data.cast();
            o.hc_up[h] = u.data.cast();
            o.hc_inject[h] = i.data.cast();
            o.hc_q8_down[h] = hc_q8_of(&ds);
            o.hc_q8_up[h] = hc_q8_of(&us);
            o.hc_q8_inject[h] = hc_q8_of(&is);
        }

        if !is_qsa {
            let (qt, qd) = need_native("attn_qkv.weight")?;
            let (gt, gd) = need_native("attn_gate.weight")?;
            let (ot, od) = need_native("ssm_out.weight")?;
            o.qkv_type = qt;
            o.qkv = qd;
            o.gate_type = gt;
            o.gate = gd;
            o.out_type = ot;
            o.out = od;
            o.alpha = need("ssm_alpha.weight")?.data.cast();
            o.beta = need("ssm_beta.weight")?.data.cast();
            o.conv1d = need("ssm_conv1d.weight")?.data.cast();
            o.ssm_norm = need("ssm_norm.weight")?.data.cast();
            o.dt = need("ssm_dt.bias")?.data.cast();
            o.ssm_a = need("ssm_a")?.data.cast();
        } else {
            let (qt, qd) = need_native("attn_q.weight")?;
            let (kt, kd) = need_native("attn_k.weight")?;
            let (vt, vd) = need_native("attn_v.weight")?;
            let (ot, od) = need_native("attn_output.weight")?;
            o.idx_k = need("indexer.k_proj.weight")?.data.cast();
            o.idx_q = need("indexer.q_proj.weight")?.data.cast();
            o.q_type = qt;
            o.q = qd;
            o.k_type = kt;
            o.k = kd;
            o.v_type = vt;
            o.v = vd;
            o.o_type = ot;
            o.o = od;
            o.q_norm = need("attn_q_norm.weight")?.data.cast();
            o.k_norm = need("attn_k_norm.weight")?.data.cast();
            o.iq_norm = need("indexer.q_norm.weight")?.data.cast();
            o.ik_norm = need("indexer.k_norm.weight")?.data.cast();
        }

        o.router = wt
            .find(&lname("ffn_gate_inp.weight"))
            .map(|r| r.data.cast())
            .unwrap_or(std::ptr::null());
        let (sgt, sgd) = need_native("ffn_gate_shexp.weight")?;
        let (sut, sud) = need_native("ffn_up_shexp.weight")?;
        let (sdt, sdd) = need_native("ffn_down_shexp.weight")?;
        o.shexp_gate_inp = need("ffn_gate_inp_shexp.weight")?.data.cast();
        o.sg_type = sgt;
        o.sg = sgd;
        o.su_type = sut;
        o.su = sud;
        o.sd_type = sdt;
        o.sd = sdd;
        Ok(o)
    }

    /// Build [`TkP3LayerWeights`] for every layer in `self.plan.model_cfg`.
    pub fn build_all_layer_weights(&self) -> Result<Vec<TkP3LayerWeights>, String> {
        let n = self.plan.model_cfg.n_layers.max(0) as usize;
        let mut out = Vec::with_capacity(n);
        for l in 0..n {
            let is_qsa = self.plan.model_cfg.is_qsa_layer(l as i64);
            out.push(self.build_layer_weights(l as i32, is_qsa)?);
        }
        Ok(out)
    }

    /// Build [`TkP3QsaView`] directly from Rust-owned `main_session.qsa_states[qi]` without
    /// calling into C++ `tk_qwen4exp_p3_qsa_view`.
    pub fn build_qsa_view(&self, qi: usize) -> Result<TkP3QsaView, String> {
        let st = self
            .objects
            .main_session
            .qsa_states
            .get(qi)
            .ok_or_else(|| format!("standalone: qsa layer index {qi} out of range"))?;
        Ok(TkP3QsaView {
            idx_tail: st.idx_tail,
            idx_dead: st.idx_dead,
            idx_pooled: st.idx_pooled,
            idx_block_pos: st.idx_block_pos,
            cos_tab: st.cos_tab,
            sin_tab: st.sin_tab,
            max_cells: st.max_cells,
            kv_rot: i32::from(st.kv_rot),
            kv_hybrid: i32::from(st.kv_hybrid),
            kv_q4: st.kv_q4_code(),
            kv_int8: i32::from(st.kv_int8),
        })
    }

    /// Build [`TkP3WindowView`] directly from Rust-owned `OwnedVerifierArena`, `OwnedSession`,
    /// and `Q4LoadedWeights` without calling into C++ `tk_qwen4exp_p3_window_view`.
    pub fn build_window_view(&self, max_t: i32) -> Result<TkP3WindowView, String> {
        let va = self
            .objects
            .verifier_arena
            .as_ref()
            .ok_or("standalone: verifier arena not allocated")?;
        let ss = &self.objects.main_session;
        let c = &self.plan.model_cfg;
        // SAFETY: all fields are integers or raw pointers; zero is valid initial state.
        let mut v: TkP3WindowView = unsafe { std::mem::zeroed() };
        v.n_embd = c.n_embd;
        v.hc = c.hc;
        v.hc_lr = c.hc_lr;
        v.k = c.n_expert_used;
        v.conv_channels = c.ssm_conv_channels;
        v.value_dim = c.ssm_value_dim;
        v.v_heads = c.ssm_v_heads;
        v.k_heads = c.ssm_k_heads;
        v.state_size = c.ssm_state_size;
        v.d_conv = c.ssm_d_conv;
        v.n_head = c.n_head;
        v.head_dim = c.head_dim;
        v.n_head_kv = c.n_head_kv;
        v.idx_q_heads = c.idx_q_heads;
        v.idx_key_dim = c.idx_key_dim;
        v.n_expert = c.n_expert;
        v.n_ff = c.n_ff;
        v.n_layers = c.n_layers;
        v.n_vocab = c.n_vocab;
        v.idx_block = c.idx_block;
        v.n_rot = c.n_rot;
        v.step_count = super::session::K_STEP_COUNT as i64;
        v.step_pos = 0;
        v.ng_hist = super::session::NG_HIST as i64;
        v.ng_hc_dim = c.hc * c.n_embd;
        v.ng_n_embd = c.n_embd;
        v.max_t = i64::from(max_t);
        v.plan_i32 = self.plan_i32;
        v.max_blob = self.max_blob as i64;
        v.lb = 0;
        v.le = c.n_layers;
        v.gdn_ord0 = ss.gdn_ord0;
        v.n_qsa_layers = c.n_qsa_layers() as i64;
        v.staging_blobs = 16;
        v.gdn_floats = super::session::gdn_state_floats(c) as i64;
        v.eps = c.rms_eps as f32;
        let max_cells = ss
            .qsa_states
            .first()
            .map(|st| st.max_cells)
            .unwrap_or(self.plan.opts.max_context);
        v.max_blocks = max_cells / c.idx_block.max(1) + 2;
        v.cap = super::session::qsa_selection_width(16384, c.idx_top_k, c.idx_block);
        v.attn_scratch_floats =
            super::session::qsa_decode_attn_scratch_floats(v.cap, c.n_head) as i64;
        v.native_layout = i32::from(self.plan.is_native_pack());
        v.ple_ready = i32::from(self.objects.ple_table.is_some());
        if let Some(ps) = self.ple_scratch.as_ref() {
            v.ple_stage = 1;
            v.ple_scratch = ps.device_ptr() as *mut std::ffi::c_void;
            v.ple_block_scratch_bytes = self.ple_scratch_bytes;
        }
        v.cs = self.stream.raw().cast();
        if let Some(nh) = self.objects.weights.native_head.as_ref() {
            v.head_loaded = i32::from(nh.weights != 0);
            v.head_type = nh.ty;
            v.head_weights = nh.weights as *const std::ffi::c_void;
        }
        v.tok = va.slot(0).cast();
        v.step = va.slot(1).cast();
        v.pos = va.slot(2).cast();
        v.ple = va.slot(4).cast();
        v.emb = va.slot(5).cast();
        v.r = va.slot(6).cast();
        v.mixed = va.slot(7).cast();
        v.bo = va.slot(8).cast();
        v.inj = va.slot(9).cast();
        v.inj2 = va.slot(10).cast();
        v.lo = va.slot(11).cast();
        v.rs = va.slot(12).cast();
        v.xn = va.slot(13).cast();
        v.xq = va.slot(14).cast();
        v.sh_xq = va.slot(15).cast();
        v.xil = va.slot(16).cast();
        v.qkv_l = va.slot(17).cast();
        v.h_l = va.slot(18).cast();
        v.gate_l = va.slot(19).cast();
        v.beta_l = va.slot(20).cast();
        v.z = va.slot(21).cast();
        v.y = va.slot(22).cast();
        v.qfull = va.slot(24).cast();
        v.qcur = va.slot(25).cast();
        v.kcur = va.slot(26).cast();
        v.vcur = va.slot(27).cast();
        v.idx_raw_l = va.slot(28).cast();
        v.qidx = va.slot(29).cast();
        v.scores = va.slot(30).cast();
        v.sel = va.slot(31).cast();
        v.attn = va.slot(32).cast();
        v.attn32 = va.slot(33).cast();
        v.attn_scratch = va.slot(34).cast();
        v.tail_snap = va.slot(35).cast();
        v.logits = va.slot(36).cast();
        v.w = va.slot(37).cast();
        v.ids = va.slot(38).cast();
        v.shared = va.slot(39).cast();
        v.parts = va.slot(40).cast();
        v.hit_out = va.slot(41).cast();
        v.plan = va.slot(45).cast();
        v.staging = va.slot(46).cast();
        v.hit_xq = va.slot(47).cast();
        v.hit_xs = va.slot(48).cast();
        v.nat_xq = va.slot(49).cast();
        v.hit_scratch = va.slot(50);
        v.head_mixed = va.slot(51).cast();
        v.head_inj = va.slot(52).cast();
        v.sh_bf16 = va.slot(53).cast();
        v.sh_gate = va.slot(54).cast();
        v.sh_up = va.slot(55).cast();
        v.sh_g = va.slot(56).cast();
        v.head_logits = va.slot(57).cast();
        v.arg_scratch = va.slot(58).cast();
        v.one = va.slot(59).cast();
        v.hist_snap = va.slot(60).cast();
        v.ple_key = va.slot(61).cast();
        v.ple_val = va.slot(62).cast();
        v.gdn_state = ss.gdn_state;
        v.ple_hist = ss.ple_hist;
        v.m_tok = self.window_io.m_tok.as_device_ptr();
        v.m_step = self.window_io.m_step.as_device_ptr();
        v.m_pos = self.window_io.m_pos.as_device_ptr();
        v.m_ple = self.window_io.m_ple.as_device_ptr();
        v.m_out = self.window_io.m_out.as_device_ptr();
        v.m_flag = self.window_io.m_flag.as_device_ptr();
        v.m_flag_a = self.window_io.m_flag_a.as_device_ptr();
        v.m_flag_b = self.window_io.m_flag_b.as_device_ptr();
        v.m_seq = self.window_io.m_seq.as_device_ptr();
        v.m_nf = self.window_io.m_nf.as_device_ptr();
        v.m_plan_err = self.window_io.m_plan_err.as_device_ptr();
        v.m_plan = self.window_io.m_plan.as_device_ptr();
        v.m_x = self.window_io.m_x.as_device_ptr();
        v.m_ids = self.window_io.m_ids.as_device_ptr();
        v.m_w = self.window_io.m_w.as_device_ptr();
        v.m_ymiss = self.window_io.m_ymiss.as_device_ptr();
        if let Some(cache) = self.objects.expert_cache.as_ref() {
            v.cache_base = cache.base.cast();
            v.blob = cache.blob as i64;
            v.device_plan = i32::from(self.d_res.is_some());
        }
        if let Some(dr) = self.d_res.as_ref() {
            v.d_res = dr.device_ptr() as *const i32;
        }
        if let Some(so) = self.slot_off_d.as_ref() {
            v.slot_off_d = so.device_ptr() as *mut u64;
        }
        if let Some(q) = self.qcnt.as_ref() {
            v.qcnt = q.device_ptr() as *mut u32;
        }
        if let (Some(ss), Some(ef), Some(ej)) = (
            self.sh_stream.as_ref(),
            self.ev_fork.as_ref(),
            self.ev_join.as_ref(),
        ) {
            v.sh_cs = ss.raw().cast();
            v.ev_fork = ef.raw().cast();
            v.ev_join = ej.raw().cast();
            v.sh_fork_ready = 1;
        }
        if let Some(tsb) = self.batch_tail_snap.as_ref() {
            v.tail_snap_b = tsb.as_ptr().cast_mut();
        }
        if let Ok(Some(sp)) = self.standalone_ple() {
            let pw = &sp.weights;
            v.ple_key_bf16 = i32::from(!pw.key_bf16.is_null());
            v.ple_value_bf16 = i32::from(!pw.value_bf16.is_null());
            v.ple_key_native = i32::from(!pw.key_native_data.is_null() && pw.key_native_type >= 0);
            v.ple_w_key_bf16 = pw.key_bf16;
            v.ple_w_value_bf16 = pw.value_bf16;
            v.ple_w_key_native = pw.key_native_data;
            v.ple_w_key_native_type = pw.key_native_type;
        }
        v.n_slots = self.objects.batch_sessions.len() as i32;
        Ok(v)
    }

    /// Compute `(gdn_idx, qsa_idx)` ordinal maps across all layers of `self.plan.model_cfg`.
    pub fn layer_ordinals(&self) -> (Vec<i64>, Vec<i64>) {
        layer_ordinals_for(&self.plan.model_cfg)
    }

    /// Resolve a stateless [`StandaloneEmbed`] descriptor backed by `tk_q36_embed_rows`.
    pub fn standalone_embed(&self) -> Result<Option<StandaloneEmbed>, String> {
        let Some((ty, table, row_bytes, n_embd)) = self.embed_table_ptr() else {
            return Ok(None);
        };
        extern "C" {
            fn dlsym(
                handle: *mut std::ffi::c_void,
                symbol: *const std::ffi::c_char,
            ) -> *mut std::ffi::c_void;
        }
        let sym = unsafe { dlsym(std::ptr::null_mut(), c"tk_q36_embed_rows".as_ptr()) };
        if sym.is_null() {
            return Err("standalone runtime: missing symbol tk_q36_embed_rows".into());
        }
        Ok(Some(StandaloneEmbed {
            ty,
            table,
            row_bytes,
            n_embd,
            embed_rows_fn: unsafe { std::mem::transmute_copy(&sym) },
        }))
    }

    /// Resolve the stateless [`StandaloneQsa`] raw launchers backed by `qwen4exp_p3.cpp`
    /// for `slot` (`None` = `main_session`, `Some(i)` = `batch_sessions[i]`).
    pub fn standalone_qsa_for_slot(
        &self,
        slot: Option<usize>,
    ) -> Result<Option<StandaloneQsa>, String> {
        let ss = match slot {
            None => &self.objects.main_session,
            Some(idx) => self
                .objects
                .batch_sessions
                .get(idx)
                .ok_or_else(|| format!("standalone: batch slot {idx} out of range"))?,
        };
        if ss.qsa_states.is_empty() {
            return Ok(None);
        }
        extern "C" {
            fn dlsym(
                handle: *mut std::ffi::c_void,
                symbol: *const std::ffi::c_char,
            ) -> *mut std::ffi::c_void;
        }
        let load = |name: &[u8]| -> Result<*mut std::ffi::c_void, String> {
            let p = unsafe { dlsym(std::ptr::null_mut(), name.as_ptr().cast()) };
            if p.is_null() {
                let s = String::from_utf8_lossy(&name[..name.len().saturating_sub(1)]);
                return Err(format!("standalone runtime: missing symbol {s}"));
            }
            Ok(p)
        };
        let c = &self.plan.model_cfg;
        let page_size = self.plan.session_alloc_options().page_size.max(1) as i32;
        let layers = ss
            .qsa_states
            .iter()
            .map(|st| TkP3QsaRaw {
                n_head: c.n_head,
                n_head_kv: c.n_head_kv,
                head_dim: c.head_dim,
                n_rot: c.n_rot,
                idx_q_heads: c.idx_q_heads,
                idx_key_dim: c.idx_key_dim,
                idx_block: c.idx_block,
                idx_top_k: c.idx_top_k,
                max_cells: st.max_cells,
                n_pages: st.n_pages,
                page_size,
                kv_int8: i32::from(st.kv_int8),
                kv_q4: st.kv_q4_code(),
                kv_hybrid: i32::from(st.kv_hybrid),
                kv_rot: i32::from(st.kv_rot),
                pad0: 0,
                k_pool: st.k_pool,
                v_pool: st.v_pool,
                k_q: st.k_q,
                v_q: st.v_q,
                k_scale: st.k_scale,
                v_scale: st.v_scale,
                k_q4: st.k_q4,
                v_q4: st.v_q4,
                page_table: st.page_table,
                idx_tail: st.idx_tail,
                idx_dead: st.idx_dead,
                idx_pooled: st.idx_pooled,
                idx_block_pos: st.idx_block_pos,
            })
            .collect();
        let kv_p = load(b"tk_qwen4exp_p3_kv_append_raw\0")?;
        let ix_p = load(b"tk_qwen4exp_p3_indexer_append_raw\0")?;
        let bs_p = load(b"tk_qwen4exp_p3_qsa_block_scores_raw\0")?;
        let bt_p = load(b"tk_qwen4exp_p3_qsa_block_topk_raw\0")?;
        let at_p = load(b"tk_qwen4exp_p3_qsa_attn_raw\0")?;
        let ats_p = unsafe {
            dlsym(
                std::ptr::null_mut(),
                c"tk_qwen4exp_p3_qsa_attn_shared_raw".as_ptr(),
            )
        };
        let attn_shared_raw = if ats_p.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy(&ats_p) })
        };
        Ok(Some(StandaloneQsa {
            layers,
            kv_append_raw: unsafe { std::mem::transmute_copy(&kv_p) },
            indexer_append_raw: unsafe { std::mem::transmute_copy(&ix_p) },
            block_scores_raw: unsafe { std::mem::transmute_copy(&bs_p) },
            block_topk_raw: unsafe { std::mem::transmute_copy(&bt_p) },
            attn_raw: unsafe { std::mem::transmute_copy(&at_p) },
            attn_shared_raw,
        }))
    }

    /// Resolve the stateless [`StandaloneQsa`] raw launchers for the main session.
    pub fn standalone_qsa(&self) -> Result<Option<StandaloneQsa>, String> {
        self.standalone_qsa_for_slot(None)
    }

    /// Resolve the stateless [`StandaloneExperts`] raw launcher backed by `qwen4exp_p3.cpp`.
    pub fn standalone_experts(&self) -> Result<Option<StandaloneExperts>, String> {
        let Some(lay) = self.plan.native_experts.as_ref() else {
            return Ok(None);
        };
        extern "C" {
            fn dlsym(
                handle: *mut std::ffi::c_void,
                symbol: *const std::ffi::c_char,
            ) -> *mut std::ffi::c_void;
        }
        let sym = unsafe {
            dlsym(
                std::ptr::null_mut(),
                c"tk_qwen4exp_p3_expert_grouped_raw".as_ptr(),
            )
        };
        if sym.is_null() {
            return Err(
                "standalone runtime: missing symbol tk_qwen4exp_p3_expert_grouped_raw".into(),
            );
        }
        let layer_types = lay.rows.iter().map(|r| (r.gu_type, r.d_type)).collect();
        Ok(Some(StandaloneExperts {
            layer_types,
            n_embd: self.plan.model_cfg.n_embd,
            n_ff: self.plan.model_cfg.n_ff,
            expert_grouped_raw: unsafe { std::mem::transmute_copy(&sym) },
        }))
    }

    /// Resolve the stateless [`StandalonePle`] raw launcher backed by `qwen4exp_p3.cpp`.
    pub fn standalone_ple(&self) -> Result<Option<StandalonePle>, String> {
        let Some(ps) = self.ple_scratch.as_ref() else {
            return Ok(None);
        };
        if self.objects.ple_table.is_none() {
            return Ok(None);
        }
        extern "C" {
            fn dlsym(
                handle: *mut std::ffi::c_void,
                symbol: *const std::ffi::c_char,
            ) -> *mut std::ffi::c_void;
        }
        let sym = unsafe {
            dlsym(
                std::ptr::null_mut(),
                c"tk_qwen4exp_p3_ple_block_raw".as_ptr(),
            )
        };
        if sym.is_null() {
            return Err("standalone runtime: missing symbol tk_qwen4exp_p3_ple_block_raw".into());
        }
        let sym_batch = unsafe {
            dlsym(
                std::ptr::null_mut(),
                c"tk_qwen4exp_p3_ple_postops_batch_raw".as_ptr(),
            )
        };
        let ple_postops_batch_raw = if sym_batch.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy(&sym_batch) })
        };
        let sym_snap = unsafe {
            dlsym(
                std::ptr::null_mut(),
                c"tk_qwen4exp_p3_ple_postops_batch_snap_raw".as_ptr(),
            )
        };
        let ple_postops_batch_snap_raw = if sym_snap.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy(&sym_snap) })
        };
        let sym_proj = unsafe {
            dlsym(
                std::ptr::null_mut(),
                c"tk_qwen4exp_p3_ple_block_projected_raw".as_ptr(),
            )
        };
        let ple_block_projected_raw = if sym_proj.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy(&sym_proj) })
        };
        let weights = super::weights::ple::ple_wire(
            &self.objects.weights.table,
            self.objects.weights.native_dense.as_ref(),
            self.plan.opts.native_ple_key,
        )?;
        Ok(Some(StandalonePle {
            weights,
            scratch: ps.device_ptr() as *mut std::ffi::c_void,
            scratch_bytes: self.ple_scratch_bytes,
            ple_block_raw: unsafe { std::mem::transmute_copy(&sym) },
            ple_postops_batch_raw,
            ple_postops_batch_snap_raw,
            ple_block_projected_raw,
        }))
    }

    /// Bind a pure-Rust [`WindowRecorder`] directly to `slot` (`None` = main session,
    /// `Some(i)` = batch slot `i`).
    pub fn bind_window_recorder_for_slot(
        &self,
        slot: Option<usize>,
        max_t: i32,
    ) -> Result<WindowRecorder<'_>, String> {
        let p3 = self
            .p3
            .as_ref()
            .ok_or("standalone runtime: stateless P3 launchers not bound")?;
        self.bind_window_recorder_with_p3(p3, slot, max_t)
    }

    /// Build a [`WindowRecorder`] whose lifetime is tied only to `p3`, allowing callers to mutably
    /// borrow `self.objects.verifier_arena` during HIP graph capture.
    pub fn bind_window_recorder_with_p3<'a>(
        &self,
        p3: &'a Fnp3Fns,
        slot: Option<usize>,
        max_t: i32,
    ) -> Result<WindowRecorder<'a>, String> {
        let v = self.build_window_view_for_slot(slot, max_t)?;
        let layers = self.build_all_layer_weights()?;
        let head = self.build_head_weights()?;
        let embed = self.standalone_embed()?;
        let qsa_raw = self.standalone_qsa_for_slot(slot)?;
        let experts_raw = self.standalone_experts()?;
        let ple_raw = self.standalone_ple()?;
        let n_qsa = self.plan.model_cfg.n_qsa_layers();
        let mut qsa = Vec::with_capacity(n_qsa);
        for qi in 0..n_qsa {
            qsa.push(self.build_qsa_view_for_slot(slot, qi)?);
        }
        let (gdn_idx, qsa_idx) = self.layer_ordinals();
        // SAFETY: pure feature-flag query on the loaded kernel plugin.
        let mut rt = RtFlags::from_bits(unsafe { (p3.runtime_flags)() });
        // Standalone Rust runtime bypasses C++ `qwen4exp_engine_main` init; enable the stateless
        // native kernel fast paths so `WindowRecorder` never falls back to `v.wt`/`v.g`/`v.ss`.
        rt.native_router = true;
        rt.native_moe_combine = true;
        rt.shared_native_bf16 = true;
        rt.native_qsa = true;
        rt.native_rope = true;
        rt.gr_native_mmvf = true;
        let env = WindowEnv::from_env(&rt);
        Ok(WindowRecorder::bind_standalone(
            p3,
            v,
            layers,
            qsa,
            head,
            embed,
            qsa_raw,
            experts_raw,
            ple_raw,
            gdn_idx,
            qsa_idx,
            rt,
            env,
        ))
    }

    /// Bind a pure-Rust [`WindowRecorder`] directly to the main session's owned buffers.
    pub fn bind_window_recorder(&self, max_t: i32) -> Result<WindowRecorder<'_>, String> {
        self.bind_window_recorder_for_slot(None, max_t)
    }

    /// Return the device pointer to the Rust-owned native embedding table, if loaded.
    pub fn embed_table_ptr(&self) -> Option<(i32, *const std::ffi::c_void, usize, i64)> {
        let emb = self.objects.weights.native_embed.as_ref()?;
        let ptr = if emb.dev != 0 { emb.dev } else { emb.host };
        if ptr == 0 {
            return None;
        }
        Some((
            emb.ty,
            ptr as *const std::ffi::c_void,
            emb.row as usize,
            emb.n_embd,
        ))
    }

    /// Launch stateless `tk_q36_embed_rows` directly against the Rust-owned `NativeEmbedBuf`
    /// without touching C++ `WeightTable*` or global `g_embed`.
    ///
    /// # Safety
    /// `tok_dev` must hold `n_tok` valid token IDs on `self.device` and `out` must hold
    /// `n_tok * n_embd` floats on `self.device`.
    pub unsafe fn launch_embed_rows(
        &self,
        tok_dev: *const i32,
        n_tok: i64,
        out: *mut f32,
    ) -> Result<(), String> {
        type EmbedRowsFn = unsafe extern "C" fn(
            *mut std::ffi::c_void,
            i32,
            *const std::ffi::c_void,
            usize,
            *const i32,
            i64,
            i64,
            *mut f32,
            *mut std::ffi::c_void,
        ) -> i32;
        extern "C" {
            fn dlsym(
                handle: *mut std::ffi::c_void,
                symbol: *const std::ffi::c_char,
            ) -> *mut std::ffi::c_void;
        }
        let (ty, table, row_bytes, n_embd) = self
            .embed_table_ptr()
            .ok_or("standalone runtime: native_embed table not loaded")?;
        let sym = dlsym(std::ptr::null_mut(), c"tk_q36_embed_rows".as_ptr());
        if sym.is_null() {
            return Err("standalone runtime: missing symbol tk_q36_embed_rows".into());
        }
        let f: EmbedRowsFn = std::mem::transmute_copy(&sym);
        let rc = f(
            std::ptr::null_mut(),
            ty,
            table,
            row_bytes,
            tok_dev,
            n_tok,
            n_embd,
            out,
            self.stream.raw().cast(),
        );
        if rc != 0 {
            return Err(format!("tk_q36_embed_rows failed ({rc:?})"));
        }
        Ok(())
    }

    /// Launch a stateless GPU no-op kernel on this runtime's stream to verify end-to-end
    /// Rust -> HIP plugin dispatch without entering C++ `qwen4exp_engine_main`.
    pub fn launch_gpu_noop(&self) -> Result<(), String> {
        let p3 = self
            .p3
            .as_ref()
            .ok_or("standalone runtime: stateless P3 launchers not bound")?;
        // SAFETY: `self.stream.raw()` is a live HIP stream on `self.device`.
        let rc = unsafe { (p3.gpu_noop)(self.stream.raw().cast()) };
        if rc != 0 {
            let detail = self.p3_last_error();
            return Err(format!("p3 gpu_noop failed ({rc:?}): {detail}"));
        }
        Ok(())
    }

    /// Launch `tk_qwen4exp_p3_broadcast_streams` on this runtime's stream.
    ///
    /// # Safety
    /// `src` must hold at least `t * n_embd` floats and `dst` at least `t * hc * n_embd` floats
    /// on `self.device`.
    pub unsafe fn launch_broadcast_streams(
        &self,
        src: *const f32,
        dst: *mut f32,
        n_embd: i64,
        hc: i32,
        t: i32,
    ) -> Result<(), String> {
        let p3 = self
            .p3
            .as_ref()
            .ok_or("standalone runtime: stateless P3 launchers not bound")?;
        let rc = (p3.broadcast_streams)(src, dst, n_embd, hc, t, self.stream.raw().cast());
        if rc != 0 {
            return Err(format!(
                "p3 broadcast_streams failed ({rc:?}): {}",
                self.p3_last_error()
            ));
        }
        Ok(())
    }

    /// Launch `tk_qwen4exp_p3_rms_norm` on this runtime's stream.
    ///
    /// # Safety
    /// `x` must hold at least `rows * cols` floats and `w` at least `cols` floats on `self.device`.
    pub unsafe fn launch_rms_norm(
        &self,
        x: *mut f32,
        w: *const f32,
        cols: i32,
        rows: i32,
        eps: f32,
        in_place: i32,
    ) -> Result<(), String> {
        let p3 = self
            .p3
            .as_ref()
            .ok_or("standalone runtime: stateless P3 launchers not bound")?;
        let rc = (p3.rms_norm)(x, w, cols, rows, eps, in_place, self.stream.raw().cast());
        if rc != 0 {
            return Err(format!(
                "p3 rms_norm failed ({rc:?}): {}",
                self.p3_last_error()
            ));
        }
        Ok(())
    }

    /// Launch `tk_qwen4exp_p3_argmax_rows` on this runtime's stream.
    ///
    /// # Safety
    /// All device buffers must be valid and appropriately sized on `self.device`.
    pub unsafe fn launch_argmax_rows(
        &self,
        logits: *const f32,
        n_vocab: i32,
        rows: i32,
        scratch: *mut std::ffi::c_void,
        out_tokens: *mut i32,
    ) -> Result<(), String> {
        let p3 = self
            .p3
            .as_ref()
            .ok_or("standalone runtime: stateless P3 launchers not bound")?;
        let rc = (p3.argmax_rows)(
            logits,
            n_vocab,
            rows,
            scratch,
            out_tokens,
            self.stream.raw().cast(),
        );
        if rc != 0 {
            return Err(format!(
                "p3 argmax_rows failed ({rc:?}): {}",
                self.p3_last_error()
            ));
        }
        Ok(())
    }

    /// True if a Rust-owned MTP drafter arena is allocated.
    pub fn has_mtp(&self) -> bool {
        self.objects.mtp_arena.is_some()
    }

    /// Record a verify/decode window graph into the Rust-owned verifier [`talus_hip::GraphRegistry`].
    ///
    /// # Safety
    /// Same safety contract as [`super::verify_mtp::owned::OwnedVerifierArena::capture_window`].
    pub unsafe fn capture_verify_window<F>(
        &mut self,
        kind: i32,
        t: i32,
        body: F,
    ) -> Result<(), String>
    where
        F: FnOnce(),
    {
        let arena = self
            .objects
            .verifier_arena
            .as_mut()
            .ok_or("standalone runtime: verifier arena not allocated")?;
        arena.capture_window(kind, t, body)
    }

    /// Launch a previously captured verify/decode window graph.
    ///
    /// # Safety
    /// Same safety contract as [`super::verify_mtp::owned::OwnedVerifierArena::launch_window`].
    pub unsafe fn launch_verify_window(
        &self,
        kind: i32,
        t: i32,
        timeout_ms: u64,
    ) -> Result<(), String> {
        let arena = self
            .objects
            .verifier_arena
            .as_ref()
            .ok_or("standalone runtime: verifier arena not allocated")?;
        arena.launch_window(kind, t, timeout_ms)
    }

    /// Record an MTP draft round/step graph into the Rust-owned MTP [`talus_hip::GraphRegistry`].
    ///
    /// # Safety
    /// Same safety contract as [`super::verify_mtp::owned::OwnedMtpArena::capture_round`].
    pub unsafe fn capture_mtp_round<F>(&mut self, kind: i32, t: i32, body: F) -> Result<(), String>
    where
        F: FnOnce(),
    {
        let arena = self
            .objects
            .mtp_arena
            .as_mut()
            .ok_or("standalone runtime: mtp arena not allocated")?;
        arena.capture_round(kind, t, body)
    }

    /// Launch a previously captured MTP draft graph.
    ///
    /// # Safety
    /// Same safety contract as [`super::verify_mtp::owned::OwnedMtpArena::launch_round`].
    pub unsafe fn launch_mtp_round(
        &self,
        kind: i32,
        t: i32,
        timeout_ms: u64,
    ) -> Result<(), String> {
        let arena = self
            .objects
            .mtp_arena
            .as_ref()
            .ok_or("standalone runtime: mtp arena not allocated")?;
        arena.launch_round(kind, t, timeout_ms)
    }

    /// Total device memory directly owned by this runtime instance.
    pub fn total_owned_vram_bytes(&self) -> u64 {
        self.objects.total_owned_vram_bytes()
    }

    /// The VRAM expert tier's device bytes: the arena's high-water mark, or the
    /// uniform `slots * blob` sizing when no offset table was built.
    fn expert_cache_device_bytes(&self) -> u64 {
        self.objects
            .expert_cache
            .as_ref()
            .map(|c| c.mapped_bytes())
            .unwrap_or(0)
    }

    /// The engine's `MEM` line for the server's footprint buckets: the full category
    /// breakdown of the host memory this process holds.  The device-side buckets are
    /// load-time facts (the weight arena plus the native GGUF shards, the expert tier,
    /// the MTP and verifier arenas, the DFlash ledgers, the batch lanes' session
    /// machinery); KV rides the live `POOL` lines.  `fp_mib`, `file_bytes`, `gtt_mib`
    /// and `anon_mib` are the live process figures the server re-reads on every report,
    /// so the footprint headline tracks growth under load instead of freezing at the
    /// startup snapshot - the same wire shape `nemochonk` and `gemma4` emit.
    pub fn mem_report_line(&self) -> String {
        let w = &self.objects.weights;
        // The pack arena is the dense weight body itself; the native GGUF shards are
        // extra buffers loaded beside it (the tensors they serve are skipped from the
        // arena, so the two never double-count).
        let weights_bytes = w.arena.byte_len() as u64
            + w.native_dense.as_ref().map_or(0, |d| d.bytes as u64)
            + w.native_head.as_ref().map_or(0, |h| h.bytes as u64)
            + w.native_embed.as_ref().map_or(0, |e| e.bytes as u64);
        let (df_dev, df_host) = super::dflash::dflash_footprint_bytes();
        let (_, _, _, _, pool_kv_mib) = self
            .objects
            .kv_pool
            .pool_stats(self.objects.batch_sessions.len().max(1));
        // The batch lanes' per-session decode machinery (GDN/QSA state, PLE history):
        // scales with --batch, priced on its own line like the C++ engine's
        // `slot_session_mib`.  The KV pool's physical chunks are not in here - they
        // ride `POOL`.
        let slot_session: u64 = self
            .objects
            .batch_sessions
            .iter()
            .map(|s| s.used_bytes)
            .sum();
        let mf = talus_mem::probe::probe_mem_figures();
        mem_line_text(&MemLineFigures {
            weights: weights_bytes,
            expert_cache: self.expert_cache_device_bytes(),
            mtp: self.mtp_arena_bytes(),
            dflash: df_dev.saturating_add(df_host),
            kv: pool_kv_mib << 20,
            slots: slot_session,
            fp_mib: mf.fp_mib,
            file_bytes: mf.file_kib * 1024,
            gtt_mib: mf.gtt_kib >> 10,
            anon_mib: mf.anon_kib >> 10,
        })
    }

    /// Human-readable summary of the Rust-owned runtime allocations.
    pub fn summary(&self) -> String {
        let sess_mib = self.objects.total_session_bytes() >> 20;
        let ver_mib = self
            .objects
            .verifier_arena
            .as_ref()
            .map(|a| a.total_bytes >> 20)
            .unwrap_or(0);
        let mtp_mib = self
            .objects
            .mtp_arena
            .as_ref()
            .map(|a| a.total_bytes >> 20)
            .unwrap_or(0);
        let cache_slots = self
            .objects
            .expert_cache
            .as_ref()
            .map(|c| c.slots)
            .unwrap_or(0);
        format!(
            "standalone rust runtime: sessions={} MiB, verifier={} MiB, mtp={} MiB, expert_cache_slots={}, kv_pool_active={}, total_owned={} MiB, batch_slots={}",
            sess_mib,
            ver_mib,
            mtp_mib,
            cache_slots,
            self.objects.kv_pool.active(),
            self.total_owned_vram_bytes() >> 20,
            self.objects.batch_sessions.len(),
        )
    }
}

/// The measured figures behind [`StandaloneRuntime::mem_report_line`], split out so the
/// wire format is testable without a GPU.  Bytes throughout except the `*_mib` figures,
/// which carry the MiB units the server's status endpoint reads them in.
struct MemLineFigures {
    weights: u64,
    expert_cache: u64,
    mtp: u64,
    dflash: u64,
    kv: u64,
    slots: u64,
    fp_mib: u64,
    file_bytes: u64,
    gtt_mib: u64,
    anon_mib: u64,
}

/// Formats the engine's `MEM` footprint line from [`MemLineFigures`]. The key set and
/// units are the contract with `talus-server`'s status endpoint (`footprint_json`):
/// bucket keys it prices by name, `fp_mib`/`gtt_mib`/`anon_mib` in MiB, `file_bytes`
/// and the rest in bytes.
fn mem_line_text(f: &MemLineFigures) -> String {
    format!(
        "MEM weights={} expert_cache={} mtp={} dflash={} kv={} slots={} fp_mib={} file_bytes={} gtt_mib={} anon_mib={}",
        f.weights,
        f.expert_cache,
        f.mtp,
        f.dflash,
        f.kv,
        f.slots,
        f.fp_mib,
        f.file_bytes,
        f.gtt_mib,
        f.anon_mib,
    )
}

/// Compute `(gdn_idx, qsa_idx)` ordinal maps for a [`super::skeleton::Qwen4ExpModelConfig`].
pub fn layer_ordinals_for(cfg: &super::skeleton::Qwen4ExpModelConfig) -> (Vec<i64>, Vec<i64>) {
    let nl = cfg.n_layers.max(0) as usize;
    let mut gdn_idx = vec![-1i64; nl];
    let mut qsa_idx = vec![-1i64; nl];
    let (mut gi, mut qi) = (0i64, 0i64);
    for l in 0..nl {
        if cfg.is_qsa_layer(l as i64) {
            qsa_idx[l] = qi;
            qi += 1;
        } else {
            gdn_idx[l] = gi;
            gi += 1;
        }
    }
    (gdn_idx, qsa_idx)
}

/// Estimate the device bytes `StandaloneRuntime::boot` will allocate for `plan` + `sizes`
/// without touching GPU memory.
pub fn estimate_boot_bytes(plan: &Q4EnginePlan, sizes: &StandaloneSpecSizes) -> u64 {
    let sess_opts = plan.session_alloc_options();
    let main_bytes = super::session::session_bytes(
        &plan.model_cfg,
        &sess_opts,
        plan.opts.max_context,
        plan.model_cfg.n_expert_used,
        0,
        plan.model_cfg.n_layers,
    );
    let batch_bytes = main_bytes.saturating_mul(plan.opts.batch.max(0) as u64);
    let (_, ver_bytes) = plan
        .verifier_arena_spec(
            sizes.max_t,
            sizes.plan_i32,
            sizes.hit_grouped_scratch,
            sizes.native_expert_scratch,
            sizes.argmax_scratch,
        )
        .layout();
    let mtp_bytes = if plan.opts.mtp.is_empty() {
        0
    } else {
        plan.mtp_arena_spec(
            sizes.max_t,
            sizes.hit_grouped_scratch,
            sizes.argmax_scratch,
            sizes.top_scratch,
        )
        .layout()
        .1
    };
    let cache_bytes = if sizes.expert_cache_slots > 0 {
        let max_blob = plan
            .native_experts
            .as_ref()
            .map(|l| l.max_blob_bytes())
            .unwrap_or(0);
        max_blob.saturating_mul(sizes.expert_cache_slots as u64)
    } else {
        0
    };
    main_bytes
        .saturating_add(batch_bytes)
        .saturating_add(ver_bytes)
        .saturating_add(mtp_bytes)
        .saturating_add(cache_bytes)
}

/// Standalone-runtime port of `engine.rs::FnCopy`: adaptive long-span copy proposer with
/// `choose_len`, `wide_cap` + `adaptive_copy_window_cap`, bypass (`plan_next`), chaining
/// (`chain_after`), and post-verify acceptance/ramp tracking (`observe`).
pub struct StandaloneCopy {
    cp: talus_spec::copy::CopyProposer,
    enabled: bool,
    bypass: bool,
    chain: bool,
    row_cost: f64,
    min_gain: f64,
    next: Option<talus_spec::copy::CopyMatch>,
    next_toks: Vec<i32>,
    cur: Option<(talus_spec::copy::CopyMatch, usize, bool)>,
    out: Vec<i32>,
    base_rows: usize,
    wide_q: f64,
    mid_rows: usize,
    long_ok: bool,
    ramp: bool,
    adapt: bool,
    last_accepted_run: usize,
    reject_streak: u32,
}

impl StandaloneCopy {
    pub fn from_env() -> Self {
        let flag = |n: &str| talus_spec::copy::copy_env_f64(n).is_none_or(|v| v != 0.0);
        Self {
            cp: talus_spec::copy::CopyProposer::new(talus_spec::copy::copy_cfg_from_env()),
            enabled: talus_spec::copy::copy_enabled(),
            bypass: flag("BYPASS"),
            chain: flag("CHAIN"),
            row_cost: talus_spec::copy::copy_env_f64("ROWCOST")
                .unwrap_or(0.10)
                .max(0.0),
            min_gain: talus_spec::copy::copy_env_f64("GAIN").unwrap_or(0.03),
            next: None,
            next_toks: Vec::new(),
            cur: None,
            out: Vec::new(),
            base_rows: 8,
            wide_q: talus_spec::copy::copy_env_f64("WIDE_Q").unwrap_or(0.95),
            mid_rows: super::verify_mtp::K_COPY_MID_ROWS,
            long_ok: false,
            ramp: flag("WIDE_RAMP"),
            adapt: flag("ADAPT"),
            last_accepted_run: 0,
            reject_streak: 0,
        }
    }

    pub fn begin(&mut self, ids: &[i32]) {
        self.cp.sync(ids);
        self.cp.begin_request();
        self.next = None;
        self.next_toks.clear();
        self.cur = None;
        self.long_ok = false;
        self.last_accepted_run = 0;
        self.reject_streak = 0;
        let _ = self.cp.take_stats();
    }

    #[inline]
    pub fn push(&mut self, tok: i32) {
        if self.enabled {
            self.cp.push(tok);
        }
    }

    fn wide_cap(&self, m: &talus_spec::copy::CopyMatch, avail: usize, rows: usize) -> usize {
        let cap = if rows + avail <= self.base_rows || self.cp.accept_rate(m) >= self.wide_q {
            avail
        } else {
            avail.min(self.base_rows.saturating_sub(rows))
        };
        let cap = if self.ramp && !self.long_ok && rows + cap > self.mid_rows {
            cap.min(self.mid_rows.saturating_sub(rows))
        } else {
            cap
        };
        if self.adapt {
            let adapt_cap = talus_spec::copy::adaptive_copy_window_cap(
                m.len,
                m.resumed,
                self.base_rows,
                self.mid_rows,
                super::verify_mtp::K_VERIFY_MAX_T,
                self.last_accepted_run,
                self.reject_streak,
                self.long_ok,
                rows,
            );
            cap.min(adapt_cap)
        } else {
            cap
        }
    }

    pub fn plan_next<F: Fn(i32) -> bool>(&mut self, cap: i32, sampled: bool, is_eos: F) -> bool {
        self.next = None;
        if !self.enabled || !self.bypass || cap < 1 {
            return false;
        }
        let m = self
            .cp
            .propose(&[], cap as usize, sampled, sampled, is_eos, &mut self.out);
        if let Some(m) = m {
            let k = self.cp.choose_len(
                &m,
                self.wide_cap(&m, self.out.len(), 1),
                self.row_cost,
                self.min_gain,
            );
            if k > 0 {
                self.next_toks.clear();
                self.next_toks.extend_from_slice(&self.out[..k]);
                self.next = Some(m);
                return true;
            }
        }
        false
    }

    pub fn take_next(&mut self, max_len: usize, dst: &mut [i32]) -> usize {
        let Some(m) = self.next.take() else {
            return 0;
        };
        let n = self.next_toks.len().min(max_len).min(dst.len());
        if n == 0 {
            return 0;
        }
        dst[..n].copy_from_slice(&self.next_toks[..n]);
        self.cur = Some((m, n, false));
        n
    }

    pub fn chain_after<F: Fn(i32) -> bool>(
        &mut self,
        drafts: &[i32],
        cap: usize,
        sampled: bool,
        is_eos: F,
        cbuf: &mut [i32],
    ) -> usize {
        if !self.enabled || !self.chain || cap < 1 || drafts.is_empty() {
            return 0;
        }
        if drafts.iter().any(|&t| is_eos(t)) {
            return 0;
        }
        let cap = cap.min(cbuf.len());
        let Some(m) = self
            .cp
            .propose(drafts, cap, sampled, false, is_eos, &mut self.out)
        else {
            return 0;
        };
        let k = self.cp.choose_len(
            &m,
            self.wide_cap(&m, self.out.len(), 1 + drafts.len()),
            self.row_cost,
            self.min_gain,
        );
        if k == 0 {
            return 0;
        }
        cbuf[..k].copy_from_slice(&self.out[..k]);
        self.cur = Some((m, k, true));
        k
    }

    pub fn observe(&mut self, a: i32, t_mtp: i32) {
        self.long_ok = false;
        if let Some((m, k, chained)) = self.cur.take() {
            let mtp_rows = if chained { (t_mtp - 1).max(0) } else { 0 };
            let whole = a >= mtp_rows + k as i32;
            self.long_ok = whole && 1 + mtp_rows as usize + k >= self.mid_rows;
            if whole {
                self.reject_streak = 0;
                self.last_accepted_run = 1 + mtp_rows as usize + k;
            } else {
                self.reject_streak = self.reject_streak.saturating_add(1);
                let acc_win = 1 + a.max(0) as usize;
                self.last_accepted_run = acc_win.max(self.base_rows);
            }
            if chained {
                if a >= mtp_rows {
                    self.cp.observe(&m, k, (a - mtp_rows) as usize, true);
                }
            } else {
                self.cp.observe(&m, k, a.max(0) as usize, false);
            }
        } else {
            self.reject_streak = 0;
            self.last_accepted_run = 0;
        }
    }
}

fn parse_dflash_hq(df_hq: &[i32], nd: usize) -> Vec<talus_spec::ssamp::SparseDist> {
    const STRIDE: usize = super::verify_mtp::K_SPEC_Q_STRIDE;
    let mut out = Vec::with_capacity(nd);
    for i in 0..nd {
        let base = i * STRIDE;
        if base + STRIDE > df_hq.len() {
            out.push(talus_spec::ssamp::SparseDist::new());
            continue;
        }
        let mut pairs = Vec::with_capacity(16);
        for j in 0..64 {
            let id = df_hq[base + j];
            if id < 0 {
                break;
            }
            let w = f32::from_bits(df_hq[base + 64 + j] as u32) as f64;
            if w > 0.0 && w.is_finite() {
                pairs.push((id, w));
            }
        }
        out.push(talus_spec::ssamp::SparseDist::from_weights(pairs));
    }
    out
}

/// Pure-Rust owned state for one active cooperative prefill/decode lane (`main` or `batch slot i`).
pub struct OwnedBSlot {
    pub active: bool,
    pub stop_requested: bool,
    pub slot_id: Option<usize>,
    pub from_bprefill: bool,
    pub prompt: Vec<i32>,
    pub prompt_pos: usize,
    pub pos: i32,
    pub max_new: i64,
    pub produced: i64,
    pub last_tok: i32,
    pub first_emitted: bool,
    pub samp: talus_spec::sampling::SampCfg,
    pub bias: Vec<(i32, f32)>,
    pub ignore_eos: bool,
    pub rng: talus_spec::sampling::Mt19937_64,
    pub recent: Vec<i32>,
    pub lookup: talus_spec::PromptLookupDrafter,
    pub copy_proposer: StandaloneCopy,
    pub pending_drafts: Vec<i32>,
    pub pending_draft_hq: Vec<i32>,
    pub t0: std::time::Instant,
    pub pf_ms: f64,
    pub prefill_done_at: Option<std::time::Instant>,
    pub reused_tokens: usize,
    pub drafts_offered: u64,
    pub drafts_accepted: u64,
    pub exact_pred: Option<i32>,
    pub need_solo_exact_df: bool,
    pub pic_rows: Option<Vec<f32>>,
    pub pic_row_of: Vec<i64>,
    pub pic_mrope: Vec<i32>,
    pub grammar_matcher: Option<talus_text::json_grammar::Matcher>,
}

impl OwnedBSlot {
    pub fn inactive(slot_id: Option<usize>) -> Self {
        Self {
            active: false,
            stop_requested: false,
            slot_id,
            from_bprefill: false,
            prompt: Vec::new(),
            prompt_pos: 0,
            pos: 0,
            max_new: 0,
            produced: 0,
            last_tok: 0,
            first_emitted: false,
            samp: talus_spec::sampling::SampCfg::default(),
            bias: Vec::new(),
            ignore_eos: false,
            rng: talus_spec::sampling::Mt19937_64::new(
                talus_spec::sampling::Mt19937_64::DEFAULT_SEED,
            ),
            recent: Vec::new(),
            lookup: talus_spec::PromptLookupDrafter::new(),
            copy_proposer: StandaloneCopy::from_env(),
            pending_drafts: Vec::new(),
            pending_draft_hq: Vec::new(),
            t0: std::time::Instant::now(),
            pf_ms: 0.0,
            prefill_done_at: None,
            reused_tokens: 0,
            drafts_offered: 0,
            drafts_accepted: 0,
            exact_pred: None,
            need_solo_exact_df: false,
            pic_rows: None,
            pic_row_of: Vec::new(),
            pic_mrope: Vec::new(),
            grammar_matcher: None,
        }
    }

    pub fn is_prefilling(&self) -> bool {
        self.active && self.prompt_pos < self.prompt.len()
    }

    pub fn is_eos(&self, tok: i32) -> bool {
        !self.ignore_eos
            && (tok == 248_044 || tok == 248_046 || self.samp.stop_tokens.contains(&tok))
    }

    pub fn admit(
        &mut self,
        prompt: Vec<i32>,
        start_pos: usize,
        max_new: i64,
        samp: talus_spec::sampling::SampCfg,
        bias: Vec<(i32, f32)>,
        ignore_eos: bool,
    ) {
        self.active = true;
        self.stop_requested = false;
        self.prompt_pos = start_pos;
        self.pos = start_pos as i32;
        self.max_new = max_new.max(0);
        self.produced = 0;
        self.last_tok = 0;
        self.first_emitted = false;
        self.rng = talus_spec::sampling::Mt19937_64::new(if samp.seed == 0 {
            talus_spec::sampling::Mt19937_64::DEFAULT_SEED
        } else {
            samp.seed
        });
        self.recent = prompt.clone();
        self.lookup = talus_spec::PromptLookupDrafter::new();
        self.lookup.reset(&prompt);
        self.copy_proposer.begin(&prompt);
        self.pending_drafts.clear();
        self.pending_draft_hq.clear();
        self.prompt = prompt;
        self.samp = samp;
        self.bias = bias;
        self.ignore_eos = ignore_eos;
        self.t0 = std::time::Instant::now();
        self.pf_ms = 0.0;
        self.prefill_done_at = None;
        self.reused_tokens = start_pos;
        self.drafts_offered = 0;
        self.drafts_accepted = 0;
        self.exact_pred = None;
        self.need_solo_exact_df = false;
        self.pic_rows = None;
        self.pic_row_of.clear();
        self.pic_mrope.clear();
        self.grammar_matcher = None;
    }

    pub fn clear(&mut self) {
        self.active = false;
        self.stop_requested = false;
        self.prompt.clear();
        self.prompt_pos = 0;
        self.produced = 0;
        self.recent.clear();
        self.pending_drafts.clear();
        self.pending_draft_hq.clear();
        self.need_solo_exact_df = false;
        self.pic_rows = None;
        self.pic_row_of.clear();
        self.pic_mrope.clear();
        self.grammar_matcher = None;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QuantumKind {
    #[default]
    Other,
    Prefill,
    Decode,
}

/// Pure-Rust owned cooperative batch scheduler state (`main` + `Vec<OwnedBSlot>`), powered by
/// the shared `talus_sched` prefill cohort scheduler, proportional `DecodeInterleaver`, and
/// time-adaptive `LayerYieldPlanner`.
pub struct OwnedBatchState {
    pub main_slot: OwnedBSlot,
    pub slots: Vec<OwnedBSlot>,
    pub next_cursor: usize,
    pub interleaver: talus_sched::DecodeInterleaver,
    pub pf_sched: talus_sched::PrefillScheduler,
    pub yield_planner: talus_sched::LayerYieldPlanner,
    pub last_quantum: QuantumKind,
    pub last_quantum_fast_admit: bool,
    pub last_quantum_override_ms: Option<f64>,
}

impl OwnedBatchState {
    pub fn new(n_slots: usize) -> Self {
        let slots = (0..n_slots)
            .map(|i| OwnedBSlot::inactive(Some(i)))
            .collect();
        Self {
            main_slot: OwnedBSlot::inactive(None),
            slots,
            next_cursor: 0,
            interleaver: talus_sched::DecodeInterleaver::from_env(),
            pf_sched: talus_sched::PrefillScheduler::from_env(),
            yield_planner: talus_sched::LayerYieldPlanner::from_env(),
            last_quantum: QuantumKind::Other,
            last_quantum_fast_admit: false,
            last_quantum_override_ms: None,
        }
    }

    pub fn active_decoder_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.active && !s.is_prefilling() && s.first_emitted)
            .count()
    }

    pub fn has_active_decoder(&self) -> bool {
        self.active_decoder_count() > 0
    }

    pub fn has_active_prefiller(&self) -> bool {
        self.slots
            .iter()
            .any(|s| s.active && (s.is_prefilling() || !s.first_emitted))
    }

    pub fn has_ready_exact(&self) -> bool {
        self.slots.iter().any(|s| {
            s.active
                && !s.stop_requested
                && !s.first_emitted
                && !s.is_prefilling()
                && s.exact_pred.is_some()
        })
    }

    /// Collects pending prefill candidates across batch slots for [`talus_sched::PrefillScheduler`].
    pub fn prefill_candidates(
        &self,
        rt: &StandaloneRuntime,
    ) -> (Vec<talus_sched::PrefillCand>, usize, usize) {
        let pool_active = rt.objects.kv_pool.active();
        let kv_pool_tokens = if pool_active {
            rt.objects.kv_pool.pool_stats(0).0 as usize
        } else {
            0
        };
        let active_used_kv: usize = self
            .slots
            .iter()
            .filter(|s| s.active)
            .map(|s| s.pos.max(0) as usize)
            .sum();
        let cands = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.active && (s.is_prefilling() || !s.first_emitted))
            .map(|(i, s)| {
                let plen = s.prompt.len();
                let done = s.prompt_pos.min(plen);
                let rem = plen.saturating_sub(done);
                let tail_off = done.saturating_sub(s.reused_tokens.min(plen));
                let held = if pool_active {
                    rt.objects.kv_pool.lane_held_cells(i + 1) as usize
                } else {
                    plen
                };
                let kv_growth = plen.saturating_sub(held);
                talus_sched::PrefillCand {
                    slot: i,
                    rem,
                    done,
                    reuse: s.reused_tokens,
                    tail_off,
                    kv_growth,
                    wait_secs: s.t0.elapsed().as_secs_f64(),
                }
            })
            .collect();
        (cands, kv_pool_tokens, active_used_kv)
    }

    /// Selects the next prefill slot `(slot, is_fast_admit)` under the shared `talus_sched` policy
    /// (`Fair` default with `max_conc=2`, `Sjf`, or `Rr`) without advancing the RR cursor.
    pub fn peek_prefill_slot(&self, rt: &StandaloneRuntime) -> Option<(usize, bool)> {
        let (cands, kv_pool_tokens, active_used_kv) = self.prefill_candidates(rt);
        self.pf_sched.peek(&cands, kv_pool_tokens, active_used_kv)
    }

    pub fn should_interleave_decode(&self, has_fast_prefill: bool) -> bool {
        !self.main_slot.active
            && !self.has_ready_exact()
            && self.interleaver.should_run_decode(
                self.has_active_decoder(),
                self.has_active_prefiller(),
                has_fast_prefill,
            )
    }

    pub fn finish_quantum(&mut self, kind: QuantumKind, elapsed_ms: f64) {
        let fast = self.last_quantum_fast_admit;
        let override_ms = self.last_quantum_override_ms.take();
        self.last_quantum_fast_admit = false;
        if self.main_slot.active || !self.has_active_decoder() || !self.has_active_prefiller() {
            self.interleaver.clear_credit();
            return;
        }
        match kind {
            QuantumKind::Prefill => {
                let pf_ms = override_ms.unwrap_or(elapsed_ms);
                if pf_ms > 0.0 {
                    self.interleaver.on_prefill_work(pf_ms, fast, true);
                }
            }
            QuantumKind::Decode => {
                self.interleaver.on_decode_work(elapsed_ms);
            }
            QuantumKind::Other => {}
        }
    }

    /// Select the next active decoding batch slot round-robin.
    pub fn pick_next_active_decoder(&mut self) -> Option<Option<usize>> {
        let total = 1 + self.slots.len();
        for off in 0..total {
            let idx = (self.next_cursor + off) % total;
            if idx == 0 {
                continue;
            }
            let s = &self.slots[idx - 1];
            if s.active && !s.is_prefilling() && s.first_emitted {
                self.next_cursor = (idx + 1) % total;
                return Some(Some(idx - 1));
            }
        }
        None
    }

    pub fn has_active(&self) -> bool {
        self.main_slot.active || self.slots.iter().any(|s| s.active)
    }

    pub fn active_count(&self) -> usize {
        usize::from(self.main_slot.active) + self.slots.iter().filter(|s| s.active).count()
    }

    pub fn stop_main(&mut self) {
        if self.main_slot.active {
            self.main_slot.stop_requested = true;
        }
    }

    pub fn stop_slot(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            if s.active {
                s.stop_requested = true;
            }
        }
    }

    pub fn yield_cursor(&mut self) {
        let total = 1 + self.slots.len();
        if total > 0 {
            self.next_cursor = (self.next_cursor + 1) % total;
        }
    }

    /// Select the next active lane index (`None` = main, `Some(i)` = batch slot `i`) round-robin.
    pub fn pick_next_active(&mut self) -> Option<Option<usize>> {
        let total = 1 + self.slots.len();
        for off in 0..total {
            let idx = (self.next_cursor + off) % total;
            let active = if idx == 0 {
                self.main_slot.active
            } else {
                self.slots[idx - 1].active
            };
            if active {
                self.next_cursor = (idx + 1) % total;
                return Some(if idx == 0 { None } else { Some(idx - 1) });
            }
        }
        None
    }

    pub fn clear_all(&mut self) {
        self.main_slot.clear();
        for s in &mut self.slots {
            s.clear();
        }
    }
}

struct StandaloneServeAdapter<'a> {
    rt: &'a mut StandaloneRuntime,
    max_t: i32,
    trace: bool,
    batch: OwnedBatchState,
    coalesce_until: Option<std::time::Instant>,
    coalesce_cap: Option<std::time::Instant>,
    grammar_ctx: Option<crate::grammar::GrammarCtx>,
    grammar_scratch: Vec<f32>,
}

impl StandaloneServeAdapter<'_> {
    fn emit(out: &mut dyn std::io::Write, line: &str) -> std::io::Result<()> {
        writeln!(out, "{line}")?;
        out.flush()
    }

    /// Reserves `need_cells` for `target_lane`, evicting idle unpinned lanes in LRU order
    /// when the KV pool has insufficient free chunks. Returns `"KV pool full: ..."` on failure
    /// so `talus-server` maps it to HTTP 503 with `code: "kv_pool_full"` and `Retry-After`.
    fn reserve_lane_or_evict(
        &mut self,
        target_lane: usize,
        need_cells: i64,
        out: &mut dyn std::io::Write,
    ) -> Result<(), String> {
        if self
            .rt
            .objects
            .kv_pool
            .reserve_lane(target_lane, need_cells)?
        {
            return Ok(());
        }
        // Gather idle, unpinned, non-target lanes holding KV cells, oldest `last_active` first.
        let mut candidates: Vec<(std::time::Instant, usize)> = Vec::new();
        if target_lane != 0
            && !self.batch.main_slot.active
            && !self.rt.main_lane.pinned
            && self.rt.objects.kv_pool.lane_held_cells(0) > 0
        {
            candidates.push((self.rt.main_lane.last_active, 0));
        }
        for idx in 0..self.rt.batch_lanes.len() {
            let lane_idx = idx + 1;
            let active = self.batch.slots.get(idx).is_some_and(|s| s.active);
            if target_lane != lane_idx
                && !active
                && !self.rt.batch_lanes[idx].pinned
                && self.rt.objects.kv_pool.lane_held_cells(lane_idx) > 0
            {
                candidates.push((self.rt.batch_lanes[idx].last_active, lane_idx));
            }
        }
        candidates.sort_by_key(|&(t, _)| t);

        let mut reserved = false;
        for (_, cand_lane) in candidates {
            if self.rt.objects.kv_pool.shrink_lane(cand_lane, 0).is_ok() {
                if cand_lane == 0 {
                    let _ = self.rt.reset_main_session();
                } else {
                    let idx = cand_lane - 1;
                    let _ = self.rt.reset_slot(idx);
                    let _ = talus_sched::write_bevict_line(out, idx);
                }
                if self
                    .rt
                    .objects
                    .kv_pool
                    .reserve_lane(target_lane, need_cells)?
                {
                    reserved = true;
                    break;
                }
            }
        }
        if !reserved {
            return Err(format!(
                "KV pool full: the decoding lanes hold all {} cells of --kv-pool-tokens; try again when one finishes",
                self.rt.objects.kv_pool.pool_stats(0).0
            ));
        }
        Ok(())
    }

    fn admit_request(
        &mut self,
        slot: Option<usize>,
        max_new: i64,
        req: &super::cli::ParsedServeGenRequest,
        out: &mut dyn std::io::Write,
    ) -> Result<usize, String> {
        if req.ids.is_empty() {
            return Err("GEN: prompt must not be empty".into());
        }
        let samp = samp_cfg_from_req(req);
        let bias = parse_logit_bias_text(req.bias_text.as_deref());
        let grammar_matcher = if let Some(ref schema) = req.json_schema {
            let model_path = self.rt.grammar_model_path().ok_or_else(|| {
                "json_schema: no GGUF model path available for tokenizer".to_string()
            })?;
            let n_vocab = self.rt.plan.model_cfg.n_vocab.max(1) as usize;
            let eos = self.rt.grammar_eos_ids();
            crate::grammar::GrammarCtx::compile_lazy(
                &mut self.grammar_ctx,
                &model_path,
                n_vocab,
                &eos,
                Some(schema.as_str()),
            )?
        } else {
            None
        };
        let prompt_i32: Vec<i32> = req.ids.iter().map(|&t| t as i32).collect();
        let is_greedy = samp.is_greedy()
            && !samp.has_penalties(&prompt_i32)
            && bias.is_empty()
            && grammar_matcher.is_none();
        if self.rt.objects.kv_pool.active() {
            let need_cells = (req.ids.len() as i64) + max_new.max(0) + 64;
            let lane_idx = match slot {
                None => 0,
                Some(idx) => idx + 1,
            };
            self.reserve_lane_or_evict(lane_idx, need_cells, out)?;
        }
        let (start_pos, exact_pred) = if req.geni {
            match slot {
                None => self.rt.reset_main_session()?,
                Some(idx) => self.rt.reset_slot(idx)?,
            }
            (0, None)
        } else {
            let res = self
                .rt
                .prepare_lane_for_prompt_exact(slot, &req.ids, is_greedy)?;
            if res.0 == 0 {
                self.rt.set_lane_mrope_offset(slot, 0);
            }
            res
        };
        let bslot = match slot {
            None => &mut self.batch.main_slot,
            Some(idx) => self
                .batch
                .slots
                .get_mut(idx)
                .ok_or_else(|| format!("batch slot {idx} out of range"))?,
        };
        bslot.admit(
            prompt_i32,
            start_pos,
            max_new,
            samp,
            bias,
            req.req_ignore_eos,
        );
        bslot.grammar_matcher = grammar_matcher;
        bslot.exact_pred = exact_pred;
        bslot.from_bprefill = false;
        Ok(start_pos)
    }

    #[cfg(test)]
    fn format_done_line(
        slot: &OwnedBSlot,
        reason: talus_sched::FinishReason,
        prompt_ms: f64,
        decode_ms: f64,
    ) -> String {
        let mut buf = Vec::new();
        let _ = Self::write_done(slot, reason, prompt_ms, decode_ms, &mut buf);
        String::from_utf8(buf)
            .unwrap_or_default()
            .trim_end_matches('\n')
            .to_string()
    }

    fn write_done(
        slot: &OwnedBSlot,
        reason: talus_sched::FinishReason,
        prompt_ms: f64,
        decode_ms: f64,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        let prompt_total = slot.prompt.len();
        let cache_n = slot.reused_tokens.min(prompt_total);
        let prompt_new = prompt_total.saturating_sub(cache_n);
        match slot.slot_id {
            None => talus_sched::write_done_line(
                out,
                &talus_sched::DoneStats {
                    produced: slot.produced as i64,
                    prompt_tokens: prompt_total,
                    prompt_ms,
                    decode_ms,
                    finish: reason.as_str(),
                    accepted: slot.drafts_accepted as i64,
                    offered: slot.drafts_offered as i64,
                    reuse: cache_n,
                    fresh: prompt_new as i64,
                },
            ),
            Some(s) => {
                let draft = (slot.drafts_offered > 0).then_some(talus_sched::BatchDraftStats {
                    accepted: slot.drafts_accepted as usize,
                    offered: slot.drafts_offered as usize,
                });
                talus_sched::write_bdone_line(
                    out,
                    s,
                    slot.produced.max(0) as usize,
                    reason,
                    decode_ms,
                    draft,
                )
            }
        }
    }

    fn emit_done(
        slot: &OwnedBSlot,
        reason: talus_sched::FinishReason,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        let now = std::time::Instant::now();
        let pf_end = slot.prefill_done_at.unwrap_or(now);
        let prompt_ms = pf_end.saturating_duration_since(slot.t0).as_secs_f64() * 1000.0;
        let decode_ms = now.saturating_duration_since(pf_end).as_secs_f64() * 1000.0;
        Self::write_done(slot, reason, prompt_ms, decode_ms, out)
    }

    fn emit_tok(
        slot_id: Option<usize>,
        tok: i32,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        match slot_id {
            None => talus_sched::write_token_line(out, tok),
            Some(s) => talus_sched::write_bt_line(out, s, tok),
        }
    }

    fn emit_err(
        slot_id: Option<usize>,
        err: &str,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        match slot_id {
            None => talus_sched::write_slot_err_line(out, 0, false, err),
            Some(s) => talus_sched::write_slot_err_line(out, s, true, err),
        }
    }

    /// The reuse census of a fresh `BPREFILL` admission, before its first
    /// chunk's `BPP`: what the wire contract asks every engine to speak (the
    /// server divides only what crossed the window), so a checkpoint restore
    /// never reads as freshly consumed tokens.
    fn emit_bprefill_resume(
        slot: usize,
        reuse: usize,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        talus_sched::write_bpresume_line(out, slot, reuse)
    }

    fn emit_prefill_progress(
        bslot: &OwnedBSlot,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        let total = bslot.prompt.len();
        let done = bslot.prompt_pos.min(total);
        let reuse = bslot.reused_tokens.min(total);
        let new_done = done.saturating_sub(reuse);
        let ms = if bslot.pf_ms > 0.0 {
            bslot.pf_ms
        } else {
            bslot.t0.elapsed().as_secs_f64() * 1000.0
        };
        match bslot.slot_id {
            Some(s) if bslot.from_bprefill => {
                talus_sched::write_bpp_line(out, s, done, total, ms, reuse)
            }
            _ => talus_sched::write_pp_line(out, new_done as i64, total as i64, ms),
        }
    }

    fn emit_prefill_err(
        from_bprefill: bool,
        slot_id: Option<usize>,
        err: &str,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        match slot_id {
            Some(s) if from_bprefill => talus_sched::write_bp_err_line(out, s, err),
            _ => Self::emit_err(slot_id, err, out),
        }
    }

    fn emit_prefill_cancel(
        bslot: &OwnedBSlot,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        match bslot.slot_id {
            Some(s) if bslot.from_bprefill && !bslot.first_emitted => {
                let prompt_total = bslot.prompt.len();
                let cache_n = bslot.reused_tokens.min(prompt_total);
                let prompt_ms = bslot.t0.elapsed().as_secs_f64() * 1000.0;
                talus_sched::write_bpdone_line(
                    out,
                    s,
                    &talus_sched::BatchPrefillDoneStats {
                        prompt_tokens: prompt_total,
                        prefill_ms: prompt_ms,
                        decode_ms: 0.0,
                        finish: talus_sched::FinishReason::Cancel,
                        reuse: cache_n,
                        fresh: prompt_total.saturating_sub(cache_n),
                    },
                )?;
                talus_sched::write_bpadmit_line(out, s, false)
            }
            _ => Self::emit_done(bslot, talus_sched::FinishReason::Cancel, out),
        }
    }
}

fn samp_cfg_from_req(req: &super::cli::ParsedServeGenRequest) -> talus_spec::sampling::SampCfg {
    talus_spec::sampling::SampCfg {
        temp: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        repeat_penalty: req.penalty_repeat,
        frequency_penalty: req.penalty_freq,
        presence_penalty: req.penalty_present,
        repeat_last_n: req.penalty_last_n,
        seed: req.seed,
        ..Default::default()
    }
}

fn parse_logit_bias_text(bias_text: Option<&str>) -> Vec<(i32, f32)> {
    let Some(s) = bias_text else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for pair in s.split(',') {
        let mut it = pair.split(':');
        if let (Some(k), Some(v)) = (it.next(), it.next()) {
            if let (Ok(tok), Ok(b)) = (k.trim().parse::<i32>(), v.trim().parse::<f32>()) {
                if b.is_finite() {
                    out.push((tok, b));
                }
            }
        }
    }
    out
}

impl StandaloneServeAdapter<'_> {
    fn decode_geni_pictures(
        &mut self,
        req: &super::cli::ParsedServeGenRequest,
        frame: Option<&[u8]>,
    ) -> Result<Option<(Vec<f32>, Vec<i64>, Vec<i32>)>, String> {
        use super::vision::{ImageEncoder, PixelImage, RawImage};
        use super::vision_req::{build, place, PicRec};

        if !req.geni {
            return Ok(None);
        }
        let n_embd = self.rt.plan.model_cfg.n_embd;
        let pad_id = 248_056i64;
        if !req.emb_path.is_empty() && !req.pixels {
            let p = build(
                &req.emb_path,
                &req.ids,
                pad_id,
                n_embd,
                req.ids.len() as i64,
                &req.img_keys,
            )?;
            return Ok(Some((p.rows, p.row_of, p.mrope)));
        }
        if !req.pixels {
            return Ok(None);
        }
        let data = frame
            .filter(|b| !b.is_empty())
            .ok_or_else(|| "GENI: empty image frame".to_string())?;
        let enc =
            self.rt.vision_encoder.as_mut().ok_or_else(|| {
                "GENI: native vision tower not loaded (TALUS_VISION_MM)".to_string()
            })?;
        let mut all_rows: Vec<f32> = Vec::new();
        let mut rec_meta: Vec<(i64, i64, i64, i64)> = Vec::new();
        if req.raw {
            let sizes: Vec<usize> = req
                .img_bytes
                .as_deref()
                .unwrap_or("")
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| {
                    s.trim()
                        .parse::<usize>()
                        .map_err(|_| format!("GENI: bad img_bytes entry {s:?}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            if sizes.is_empty() {
                return Err("GENI: @raw requires img_bytes".into());
            }
            let preds: Vec<Option<(u32, u32)>> = req
                .img_px
                .as_deref()
                .unwrap_or("")
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| {
                    let mut it = s.split('x');
                    match (
                        it.next().and_then(|v| v.parse().ok()),
                        it.next().and_then(|v| v.parse().ok()),
                    ) {
                        (Some(w), Some(h)) => Some((w, h)),
                        _ => None,
                    }
                })
                .collect();
            let mut off = 0usize;
            for (i, sz) in sizes.iter().enumerate() {
                if off + sz > data.len() {
                    return Err("GENI: truncated @raw image frame".into());
                }
                let slice = &data[off..off + sz];
                off += sz;
                let key = req.img_keys.get(i).copied().unwrap_or(0);
                let (n, nx, ny, rows) = if key != 0 {
                    if let Some((n, nx, ny, m)) = self.rt.vision_cache.get(key) {
                        (n, nx, ny, m.to_vec())
                    } else {
                        let im = RawImage {
                            data: slice,
                            key,
                            predict: preds.get(i).copied().flatten(),
                        };
                        let (n, nx, ny, r) = enc.encode_one_raw_host(&im)?;
                        self.rt.vision_cache.put(key, n, nx, ny, &r);
                        (n, nx, ny, r)
                    }
                } else {
                    let im = RawImage {
                        data: slice,
                        key: 0,
                        predict: preds.get(i).copied().flatten(),
                    };
                    enc.encode_one_raw_host(&im)?
                };
                let roff = all_rows.len() as i64;
                all_rows.extend_from_slice(&rows);
                rec_meta.push((n, nx, ny, roff));
            }
        } else {
            let dims: Vec<(u32, u32)> = req
                .img_px
                .as_deref()
                .unwrap_or("")
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| {
                    let mut it = s.split('x');
                    match (
                        it.next().and_then(|v| v.parse().ok()),
                        it.next().and_then(|v| v.parse().ok()),
                    ) {
                        (Some(w), Some(h)) => Ok((w, h)),
                        _ => Err(format!("GENI: bad img_px entry {s:?}")),
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            if dims.is_empty() {
                return Err("GENI: @px requires img_px".into());
            }
            let mut off = 0usize;
            for (i, &(w, h)) in dims.iter().enumerate() {
                let sz = (w as usize) * (h as usize) * 3;
                if off + sz > data.len() {
                    return Err("GENI: truncated @px image frame".into());
                }
                let slice = &data[off..off + sz];
                off += sz;
                let key = req.img_keys.get(i).copied().unwrap_or(0);
                let (n, nx, ny, rows) = if key != 0 {
                    if let Some((n, nx, ny, m)) = self.rt.vision_cache.get(key) {
                        (n, nx, ny, m.to_vec())
                    } else {
                        let im = PixelImage {
                            w,
                            h,
                            rgb: slice,
                            key,
                        };
                        let (n, nx, ny, r) = enc.encode_one_host(&im)?;
                        self.rt.vision_cache.put(key, n, nx, ny, &r);
                        (n, nx, ny, r)
                    }
                } else {
                    let im = PixelImage {
                        w,
                        h,
                        rgb: slice,
                        key: 0,
                    };
                    enc.encode_one_host(&im)?
                };
                let roff = all_rows.len() as i64;
                all_rows.extend_from_slice(&rows);
                rec_meta.push((n, nx, ny, roff));
            }
        }
        let recs: Vec<PicRec<'_>> = rec_meta
            .iter()
            .map(|&(n, nx, ny, roff)| PicRec {
                n,
                nx,
                ny,
                off: roff,
                content: &[],
            })
            .collect();
        let (row_of, mrope, _keys) = place(
            &recs,
            &req.ids,
            pad_id,
            n_embd,
            req.ids.len() as i64,
            &req.img_keys,
            req.vid_pad,
            req.vid_frames,
            "image encoder",
        )?;
        Ok(Some((all_rows, row_of, mrope)))
    }
    /// Attempts one batched multi-slot decode step across all greedy-eligible active decoding
    /// batch slots. Returns `Ok(true)` if a batched decode step executed, `Ok(false)` otherwise.
    fn step_batched_decode_if_eligible(
        batch: &mut OwnedBatchState,
        rt: &mut StandaloneRuntime,
        max_t: i32,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<bool> {
        let run_post = rt.can_run_moe();
        let all_res = rt.all_experts_resident();
        let has_va = rt.objects.verifier_arena.is_some();
        // True batched multi-slot decode: when 2+ batch slots are ready to decode (greedy,
        // no main active, and either no prefill is active or the decode credit window is open),
        // step ALL of them in ONE forward pass so weights are read ONCE for all C slots.
        if all_res && run_post && has_va && !batch.main_slot.active {
            let mut dec_slots: Vec<usize> = Vec::new();
            {
                for (idx, s) in batch.slots.iter().enumerate() {
                    if s.active
                        && !s.is_prefilling()
                        && !s.stop_requested
                        && s.first_emitted
                        && s.exact_pred.is_none()
                        && s.samp.is_greedy()
                        && !s.samp.has_penalties(&s.recent)
                        && s.bias.is_empty()
                        && s.grammar_matcher.is_none()
                    {
                        dec_slots.push(idx);
                    }
                }
            }
            if dec_slots.len() >= 2 && (dec_slots.len() as i32) <= max_t {
                for &idx in &dec_slots {
                    batch.slots[idx].need_solo_exact_df = false;
                }
                let use_df_batch = super::dflash::use_for_batch_n(dec_slots.len())
                    && rt.plan.opts.spec > 0
                    && std::env::var("TALUS_FN_BATCH_NO_VERIFY").ok().as_deref() != Some("1");
                let use_mtp_batch = !use_df_batch
                    && rt.plan.opts.batch_mtp
                    && rt.mtp_weights.is_some()
                    && rt.mtp_drafter.is_some()
                    && rt.plan.opts.spec > 0
                    && std::env::var("TALUS_FN_BATCH_NO_VERIFY").ok().as_deref() != Some("1")
                    && std::env::var("TALUS_FN_BATCH_NO_MTP").ok().as_deref() != Some("1");
                if use_df_batch || use_mtp_batch {
                    let n_c = dec_slots.len();
                    let draft_cap = ((max_t as usize) / n_c).clamp(2, 8);
                    let want_d = draft_cap.saturating_sub(1);
                    let mut win_bufs: Vec<Vec<i32>> = Vec::with_capacity(n_c);
                    let mut win_pos: Vec<i32> = Vec::with_capacity(n_c);
                    let mut win_row0: Vec<usize> = Vec::with_capacity(n_c);
                    let mut total_rows = 0usize;
                    for &idx in &dec_slots {
                        let s = &batch.slots[idx];
                        let room_new = (s.max_new - s.produced).max(1) as usize;
                        let rem_t = (max_t as usize).saturating_sub(total_rows);
                        let cap_d = want_d
                            .min(room_new.saturating_sub(1))
                            .min(rem_t.saturating_sub(1));
                        let mut w = Vec::with_capacity(1 + cap_d);
                        w.push(s.last_tok);
                        let take = s.pending_drafts.len().min(cap_d);
                        w.extend_from_slice(&s.pending_drafts[..take]);
                        win_pos.push(s.pos);
                        win_row0.push(total_rows);
                        total_rows += w.len();
                        win_bufs.push(w);
                    }
                    let windows: Vec<(usize, &[i32], i32)> = dec_slots
                        .iter()
                        .enumerate()
                        .map(|(i, &idx)| (idx, win_bufs[i].as_slice(), win_pos[i]))
                        .collect();
                    let bprof = std::env::var("TALUS_BATCH_PROF").ok().as_deref() == Some("1");
                    let tb0 = std::time::Instant::now();
                    batch.last_quantum = QuantumKind::Decode;
                    match rt.forward_batch_slots_verify(&windows, max_t, true) {
                        Ok((preds, r_base)) => {
                            let tv_ms = if bprof {
                                tb0.elapsed().as_secs_f64() * 1000.0
                            } else {
                                0.0
                            };
                            let tc0 = if bprof {
                                std::time::Instant::now()
                            } else {
                                tb0
                            };
                            let n_embd = rt.plan.model_cfg.n_embd.max(1) as usize;
                            let mut still: Vec<(usize, usize, i32, i32)> = Vec::with_capacity(n_c);
                            let mut commit_items: Vec<(usize, usize, i32, i32)> =
                                Vec::with_capacity(n_c);
                            let mut commit_err: Option<String> = None;
                            let btrace =
                                std::env::var("TALUS_BATCH_TRACE").ok().as_deref() == Some("1");
                            if btrace {
                                eprintln!(
                                    "[btrace] step wins={:?} preds={:?} pos={:?}",
                                    win_bufs, preds, win_pos
                                );
                            }
                            for (i, &idx) in dec_slots.iter().enumerate() {
                                let row0 = win_row0[i];
                                let w = &win_bufs[i];
                                let mut keep = 1usize;
                                let mut done_reason: Option<&'static str> = None;
                                {
                                    let s = &batch.slots[idx];
                                    let max_emit = (s.max_new - s.produced).max(1) as usize;
                                    while keep < w.len() && keep < max_emit {
                                        let pred_prev = preds[row0 + keep - 1];
                                        if s.is_eos(pred_prev) {
                                            done_reason = Some("stop");
                                            break;
                                        }
                                        if pred_prev != w[keep] {
                                            break;
                                        }
                                        keep += 1;
                                    }
                                    let last_pred = preds[row0 + keep - 1];
                                    if done_reason.is_none() && s.is_eos(last_pred) {
                                        done_reason = Some("stop");
                                    } else if done_reason.is_none()
                                        && s.produced + keep as i64 >= s.max_new
                                    {
                                        done_reason = Some("length");
                                    }
                                }
                                commit_items.push((idx, row0, keep as i32, w.len() as i32));
                                for j in 0..keep {
                                    rt.batch_lanes[idx].live_ids.push(w[j]);
                                }
                                rt.sync_lane_ple_prev_from_live_ids(Some(idx));
                                let s = &mut batch.slots[idx];
                                s.pos += keep as i32;
                                s.produced += keep as i64;
                                if w.len() > 1 {
                                    s.drafts_offered += (w.len() - 1) as u64;
                                    s.drafts_accepted += keep.saturating_sub(1) as u64;
                                }
                                s.pending_drafts.clear();
                                for j in 0..keep {
                                    let t = preds[row0 + j];
                                    s.recent.push(t);
                                    s.lookup.push(t);
                                    s.copy_proposer.push(t);
                                    Self::emit_tok(Some(idx), t, out)?;
                                }
                                s.last_tok = preds[row0 + keep - 1];
                                if let Some(reason) = done_reason {
                                    let fin = match reason {
                                        "length" => talus_sched::FinishReason::Length,
                                        "cancel" => talus_sched::FinishReason::Cancel,
                                        "error" => talus_sched::FinishReason::Error,
                                        "nonfinite" => talus_sched::FinishReason::NonFinite,
                                        _ => talus_sched::FinishReason::Stop,
                                    };
                                    Self::emit_done(s, fin, out)?;
                                    s.clear();
                                    if let Some(d) = rt.mtp_drafter.as_mut() {
                                        d.reset_slot(idx);
                                    }
                                    rt.touch_lane(Some(idx));
                                } else {
                                    still.push((idx, row0, win_pos[i], keep as i32));
                                }
                            }
                            if let Err(e) = rt.commit_batch_slots(&commit_items, max_t) {
                                commit_err = Some(e);
                            }
                            if let Some(e) = commit_err {
                                return Err(std::io::Error::other(e));
                            }
                            let tc_ms = if bprof {
                                let _ = rt.sync_stream();
                                tc0.elapsed().as_secs_f64() * 1000.0
                            } else {
                                0.0
                            };
                            let td0 = if bprof {
                                std::time::Instant::now()
                            } else {
                                tb0
                            };
                            if !still.is_empty() && !r_base.is_null() {
                                let ns = still.len();
                                let next_cap = ((max_t as usize) / ns).clamp(2, 8);
                                let next_want = next_cap.saturating_sub(1) as i32;
                                let mut draft_bufs = vec![[0i32; 16]; ns];
                                if use_df_batch {
                                    let min_p = rt.plan.opts.spec_min_p as f32;
                                    let mut n_drafts = vec![0i32; ns];
                                    let mut reqs: Vec<super::verify_mtp::TkP4SlotDraftReq> =
                                        Vec::with_capacity(ns);
                                    for (k, &(idx, row0, pos0, keep_i32)) in
                                        still.iter().enumerate()
                                    {
                                        let max_d = next_want.min(
                                            (batch.slots[idx].max_new - batch.slots[idx].produced)
                                                .clamp(0, i64::from(next_want))
                                                as i32,
                                        );
                                        reqs.push(super::verify_mtp::TkP4SlotDraftReq {
                                            slot: idx as i32,
                                            slot_mtp: (idx + 2) as *mut std::ffi::c_void,
                                            r_rows: unsafe { r_base.add(row0 * n_embd) },
                                            tokens: unsafe { preds.as_ptr().add(row0) },
                                            p: i64::from(pos0),
                                            keep: keep_i32,
                                            max_drafts: max_d,
                                            min_p,
                                            drafts: draft_bufs[k].as_mut_ptr(),
                                            n_drafts: &mut n_drafts[k],
                                        });
                                    }
                                    let cs = rt.stream.raw().cast();
                                    match unsafe {
                                        super::dflash::draft_slots_batch(&reqs, n_embd as i64, cs)
                                    } {
                                        Ok(true) => {
                                            for (k, &(idx, _, _, _)) in still.iter().enumerate() {
                                                let nd = (n_drafts[k].max(0) as usize).min(15);
                                                if nd > 0 {
                                                    let s = &mut batch.slots[idx];
                                                    s.pending_drafts.clear();
                                                    s.pending_drafts
                                                        .extend_from_slice(&draft_bufs[k][..nd]);
                                                }
                                            }
                                        }
                                        Ok(false) => {}
                                        Err(e) => {
                                            eprintln!(
                                                "talus-qwen4exp: dflash::draft_slots_batch warn: {e}"
                                            );
                                        }
                                    }
                                } else if use_mtp_batch {
                                    let hc = rt.plan.model_cfg.hc.max(1) as usize;
                                    let hcn = hc * n_embd;
                                    let mtp_slots: Vec<(usize, i32, *const f32, i32)> = still
                                        .iter()
                                        .map(|&(idx, row0, pos0, keep_i32)| {
                                            let last_row =
                                                row0 + (keep_i32 as usize).saturating_sub(1);
                                            let anchor = preds[last_row];
                                            let r_ptr = unsafe { r_base.add(last_row * hcn) };
                                            let moff = rt.lane_mrope_offset(Some(idx));
                                            (idx, anchor, r_ptr, (pos0 + keep_i32 + moff).max(0))
                                        })
                                        .collect();
                                    let min_room = still
                                        .iter()
                                        .map(|&(idx, _, _, _)| {
                                            (batch.slots[idx].max_new - batch.slots[idx].produced)
                                                .clamp(0, i64::from(next_want))
                                                as usize
                                        })
                                        .min()
                                        .unwrap_or(0);
                                    let mtp_cap = std::env::var("TALUS_MTP_MAX_STEPS")
                                        .ok()
                                        .and_then(|v| v.parse::<usize>().ok())
                                        .unwrap_or(if ns <= 4 { 2 } else { 1 })
                                        .clamp(1, 7);
                                    let n_steps = (next_want as usize).min(min_room).min(mtp_cap);
                                    if n_steps > 0 {
                                        if let (Some(w), Some(d)) =
                                            (rt.mtp_weights.as_ref(), rt.mtp_drafter.as_mut())
                                        {
                                            match unsafe {
                                                d.draft_slots_batch(
                                                    w,
                                                    &mtp_slots,
                                                    n_steps,
                                                    &mut draft_bufs,
                                                )
                                            } {
                                                Ok(nd) if nd > 0 => {
                                                    for (k, &(idx, _, _, _)) in
                                                        still.iter().enumerate()
                                                    {
                                                        let s = &mut batch.slots[idx];
                                                        s.pending_drafts.clear();
                                                        s.pending_drafts.extend_from_slice(
                                                            &draft_bufs[k][..nd],
                                                        );
                                                    }
                                                }
                                                Ok(_) => {}
                                                Err(e) => {
                                                    eprintln!(
                                                        "talus-qwen4exp: mtp draft_slots_batch warn: {e}"
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if bprof {
                                let td_ms = td0.elapsed().as_secs_f64() * 1000.0;
                                eprintln!(
                                    "[batch_prof] c={n_c} total_t={total_rows} verify={tv_ms:.2}ms commit={tc_ms:.2}ms draft={td_ms:.2}ms"
                                );
                            }
                            return Ok(true);
                        }
                        Err(e) => {
                            eprintln!(
                                "talus-qwen4exp: forward_batch_slots_verify warn: {e}; falling back to 1-tok batch"
                            );
                        }
                    }
                }
                let toks: Vec<i32> = dec_slots
                    .iter()
                    .map(|&idx| batch.slots[idx].last_tok)
                    .collect();
                let poss: Vec<i32> = dec_slots.iter().map(|&idx| batch.slots[idx].pos).collect();
                batch.last_quantum = QuantumKind::Decode;
                match rt.forward_batch_slots(&dec_slots, &toks, &poss, max_t, true) {
                    Ok(preds) => {
                        for (i, &idx) in dec_slots.iter().enumerate() {
                            let in_tok = toks[i];
                            let next_tok = preds[i];
                            rt.batch_lanes[idx].live_ids.push(in_tok);
                            let s = &mut batch.slots[idx];
                            s.pos += 1;
                            s.produced += 1;
                            s.last_tok = next_tok;
                            s.recent.push(next_tok);
                            s.lookup.push(next_tok);
                            s.copy_proposer.push(next_tok);
                            Self::emit_tok(Some(idx), next_tok, out)?;
                            if s.is_eos(next_tok) || s.produced >= s.max_new {
                                let reason = if s.is_eos(next_tok) {
                                    talus_sched::FinishReason::Stop
                                } else {
                                    talus_sched::FinishReason::Length
                                };
                                Self::emit_done(s, reason, out)?;
                                s.clear();
                                rt.touch_lane(Some(idx));
                            }
                        }
                        return Ok(true);
                    }
                    Err(e) => {
                        eprintln!("talus-qwen4exp: forward_batch_slots warn: {e}; falling back to single-slot");
                    }
                }
            }
        }

        Ok(false)
    }

    /// Executes one single-slot cooperative decode step for `slot_id` (main or batch slot).
    fn step_single_slot_decode(
        batch: &mut OwnedBatchState,
        rt: &mut StandaloneRuntime,
        slot_id: Option<usize>,
        max_t: i32,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        let run_post = rt.can_run_moe();
        let all_res = rt.all_experts_resident();
        let has_va = rt.objects.verifier_arena.is_some();
        let spec_k = rt.plan.opts.spec.clamp(0, (max_t - 1).max(0)) as usize;
        let active_decoders = batch.active_decoder_count();
        let bslot = match slot_id {
            None => &mut batch.main_slot,
            Some(idx) => &mut batch.slots[idx],
        };
        // Cooperative decode quantum (DFlash2 pending drafts first, then prompt-lookup fallback).
        batch.last_quantum = QuantumKind::Decode;
        let need_host = !bslot.samp.is_greedy()
            || bslot.samp.has_penalties(&bslot.recent)
            || !bslot.bias.is_empty()
            || bslot.grammar_matcher.is_some();
        let room = (bslot.max_new - bslot.produced).max(0) as usize;
        let can_spec = spec_k > 0
            && room > 1
            && has_va
            && (!run_post || all_res)
            && bslot.grammar_matcher.is_none();
        let df_key = match slot_id {
            None => std::ptr::dangling_mut::<std::ffi::c_void>(),
            Some(idx) => (idx + 2) as *mut std::ffi::c_void,
        };
        let is_solo_slot = slot_id.is_none() || active_decoders <= 1;
        let use_df_here =
            super::dflash::is_active() && (is_solo_slot || super::dflash::use_for_batch_n(1));
        if use_df_here && is_solo_slot {
            super::dflash::note_solo_mtp(df_key);
        }
        let mut draft_buf = [0i32; super::verify_mtp::K_VERIFY_MAX_T];
        let sampled = !bslot.samp.is_greedy();
        let stop_toks = bslot.samp.stop_tokens.clone();
        let ignore_eos = bslot.ignore_eos;
        if bslot.need_solo_exact_df {
            bslot.need_solo_exact_df = false;
            if is_solo_slot && use_df_here && spec_k > 0 && room > 1 {
                let copy_cap = ((max_t - 1).max(0) as usize).min(room) as i32;
                let planned_copy = bslot.copy_proposer.plan_next(copy_cap, sampled, |t| {
                    !ignore_eos && (t == 248_044 || t == 248_046 || stop_toks.contains(&t))
                });
                let tau = if bslot.samp.is_greedy() {
                    0.0
                } else {
                    bslot.samp.temp.max(0.0)
                };
                unsafe {
                    super::dflash::set_sampling(df_key, tau, bslot.rng.next_u64() as u32);
                }
                let df_max = (super::dflash::solo_max_drafts() as usize)
                    .max(spec_k)
                    .min((max_t - 1).max(1) as usize)
                    .min(15);
                let k_want = if planned_copy {
                    1
                } else {
                    df_max.min(room) as i32
                };
                if k_want > 0 {
                    let mut df_out = [0i32; 16];
                    let mut df_hq = [0i32; 16 * super::verify_mtp::K_SPEC_Q_STRIDE];
                    let out_hq_ptr = if sampled {
                        df_hq.as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    };
                    let min_p = rt.plan.opts.spec_min_p as f32;
                    let cs = rt.stream.raw().cast();
                    if let Ok(Some(nd)) = unsafe {
                        super::dflash::draft_solo_exact(
                            df_key,
                            bslot.prompt.len() as i64,
                            bslot.last_tok,
                            k_want,
                            min_p,
                            &mut df_out,
                            None,
                            out_hq_ptr,
                            cs,
                        )
                    } {
                        if !planned_copy && nd > 0 {
                            bslot.pending_drafts.clear();
                            bslot
                                .pending_drafts
                                .extend_from_slice(&df_out[..nd as usize]);
                            bslot.pending_draft_hq.clear();
                            if sampled {
                                bslot.pending_draft_hq.extend_from_slice(
                                    &df_hq[..(nd as usize) * super::verify_mtp::K_SPEC_Q_STRIDE],
                                );
                            }
                        }
                    }
                }
            }
        }
        let (n_draft, t_mtp, active_hq, active_nq) = if can_spec {
            let max_draft = ((max_t - 1).max(0) as usize)
                .min(room - 1)
                .min(draft_buf.len());
            let k = spec_k.min(max_draft);
            let copy_n = bslot.copy_proposer.take_next(max_draft, &mut draft_buf);
            if copy_n > 0 {
                bslot.pending_drafts.clear();
                bslot.pending_draft_hq.clear();
                (copy_n, 1 + copy_n, Vec::new(), 0usize)
            } else if !bslot.pending_drafts.is_empty() {
                let n_df = bslot.pending_drafts.len().min(max_draft);
                draft_buf[..n_df].copy_from_slice(&bslot.pending_drafts[..n_df]);
                bslot.pending_drafts.clear();
                let mut df_hq = std::mem::take(&mut bslot.pending_draft_hq);
                let nq = (df_hq.len() / super::verify_mtp::K_SPEC_Q_STRIDE).min(n_df);
                df_hq.truncate(nq * super::verify_mtp::K_SPEC_Q_STRIDE);
                let chain_cap = max_draft.saturating_sub(n_df);
                let mut cbuf = [0i32; super::verify_mtp::K_VERIFY_MAX_T];
                let chain_n = if chain_cap > 0 {
                    bslot.copy_proposer.chain_after(
                        &draft_buf[..n_df],
                        chain_cap,
                        sampled,
                        |t| !ignore_eos && (t == 248_044 || t == 248_046 || stop_toks.contains(&t)),
                        &mut cbuf[..chain_cap],
                    )
                } else {
                    0
                };
                if chain_n > 0 {
                    draft_buf[n_df..n_df + chain_n].copy_from_slice(&cbuf[..chain_n]);
                }
                (n_df + chain_n, 1 + n_df, df_hq, nq)
            } else if !use_df_here && rt.mtp_drafter.is_none() {
                bslot.pending_draft_hq.clear();
                let n_lk = bslot.lookup.draft(k, &mut draft_buf[..k], 3);
                (n_lk, 1 + n_lk, Vec::new(), 0usize)
            } else {
                bslot.pending_draft_hq.clear();
                (0, 1, Vec::new(), 0usize)
            }
        } else {
            bslot.pending_drafts.clear();
            bslot.pending_draft_hq.clear();
            (0, 1, Vec::new(), 0usize)
        };
        if n_draft > 0 {
            let mut win = Vec::with_capacity(1 + n_draft);
            win.push(bslot.last_tok);
            win.extend_from_slice(&draft_buf[..n_draft]);
            let pos = bslot.pos;
            let res = rt
                .stage_ple_window_slot(slot_id, &win)
                .and_then(|_| rt.forward_window_slot(slot_id, &win, pos, max_t, run_post));
            match res {
                Ok(preds) => {
                    bslot.drafts_offered += n_draft as u64;
                    let mut accepted = 0usize;
                    let mut final_tok = preds[0];
                    let use_gpu_spec = need_host
                        && !bslot.samp.is_greedy()
                        && !bslot.samp.has_penalties(&bslot.recent)
                        && bslot.bias.is_empty()
                        && rt.p3.is_some();
                    if use_gpu_spec {
                        match rt.sample_head_logits_gpu_spec(
                            &bslot.samp,
                            pos as u64,
                            &draft_buf[..n_draft],
                            &active_hq,
                            active_nq,
                        ) {
                            Ok(gpu_out) => {
                                final_tok = gpu_out[0];
                                for i in 0..n_draft {
                                    if gpu_out[i] == draft_buf[i] {
                                        accepted += 1;
                                        final_tok = gpu_out[i + 1];
                                    } else {
                                        final_tok = gpu_out[i];
                                        break;
                                    }
                                }
                            }
                            Err(e) => {
                                Self::emit_err(slot_id, &e, out)?;
                                bslot.clear();
                                return Ok(());
                            }
                        }
                    } else if need_host {
                        // Exact lossless speculative rejection sampling (`talus_spec::ssamp::judge`):
                        // host fallback for requests with repeat/freq/presence penalties or logit bias.
                        let active_q = parse_dflash_hq(&active_hq, active_nq);
                        let mut sim_recent = bslot.recent.clone();
                        let mut logits_buf = Vec::new();
                        let empty_q = talus_spec::ssamp::SparseDist::new();
                        let mut sample_err: Option<String> = None;
                        for i in 0..n_draft {
                            match rt.target_dist_from_head_logits_row(
                                i,
                                &bslot.samp,
                                &sim_recent,
                                &bslot.bias,
                                &mut logits_buf,
                            ) {
                                Ok(p) => {
                                    let q = active_q.get(i).unwrap_or(&empty_q);
                                    match talus_spec::ssamp::judge(
                                        &p,
                                        q,
                                        draft_buf[i],
                                        &mut bslot.rng,
                                    ) {
                                        talus_spec::ssamp::Verdict::Accept => {
                                            accepted += 1;
                                            sim_recent.push(draft_buf[i]);
                                        }
                                        talus_spec::ssamp::Verdict::Reject(repl) => {
                                            final_tok = repl;
                                            break;
                                        }
                                    }
                                }
                                Err(e) => {
                                    sample_err = Some(e);
                                    break;
                                }
                            }
                        }
                        if sample_err.is_none() && accepted == n_draft {
                            match rt.target_dist_from_head_logits_row(
                                n_draft,
                                &bslot.samp,
                                &sim_recent,
                                &bslot.bias,
                                &mut logits_buf,
                            ) {
                                Ok(p_bonus) => final_tok = p_bonus.draw(&mut bslot.rng),
                                Err(e) => sample_err = Some(e),
                            }
                        }
                        if let Some(e) = sample_err {
                            Self::emit_err(slot_id, &e, out)?;
                            bslot.clear();
                            return Ok(());
                        }
                    } else {
                        for i in 0..n_draft {
                            if preds[i] == draft_buf[i] {
                                accepted += 1;
                                final_tok = preds[i + 1];
                            } else {
                                final_tok = preds[i];
                                break;
                            }
                        }
                    }
                    bslot.drafts_accepted += accepted as u64;
                    let n_keep = (accepted + 1) as i32;
                    if let Err(e) = rt.commit_window_slot(slot_id, win.len() as i32, n_keep, max_t)
                    {
                        Self::emit_err(slot_id, &e, out)?;
                        bslot.clear();
                        return Ok(());
                    }
                    match slot_id {
                        None => rt
                            .main_lane
                            .live_ids
                            .extend_from_slice(&win[..n_keep as usize]),
                        Some(idx) => rt.batch_lanes[idx]
                            .live_ids
                            .extend_from_slice(&win[..n_keep as usize]),
                    }
                    rt.sync_lane_ple_prev_from_live_ids(slot_id);
                    bslot.pos += n_keep;
                    // Emit accepted drafts + bonus/correction token.
                    let mut emitted_eos = false;
                    for &dt in &draft_buf[..accepted] {
                        Self::emit_tok(slot_id, dt, out)?;
                        bslot.produced += 1;
                        bslot.recent.push(dt);
                        bslot.lookup.push(dt);
                        bslot.copy_proposer.push(dt);
                        if bslot.is_eos(dt) || bslot.produced >= bslot.max_new {
                            emitted_eos = bslot.is_eos(dt);
                            break;
                        }
                    }
                    if !emitted_eos && bslot.produced < bslot.max_new {
                        Self::emit_tok(slot_id, final_tok, out)?;
                        bslot.produced += 1;
                        bslot.recent.push(final_tok);
                        bslot.lookup.push(final_tok);
                        bslot.copy_proposer.push(final_tok);
                        bslot.last_tok = final_tok;
                        emitted_eos = bslot.is_eos(final_tok);
                    }
                    bslot.copy_proposer.observe(accepted as i32, t_mtp as i32);
                    if emitted_eos || bslot.produced >= bslot.max_new {
                        let reason = if emitted_eos {
                            talus_sched::FinishReason::Stop
                        } else {
                            talus_sched::FinishReason::Length
                        };
                        Self::emit_done(bslot, reason, out)?;
                        bslot.clear();
                        if let Some(d) = rt.mtp_drafter.as_mut() {
                            d.reset_slot(slot_id.unwrap_or(0));
                        }
                        rt.touch_lane(slot_id);
                    } else {
                        let rem_after = (bslot.max_new - bslot.produced).max(0) as usize;
                        let copy_cap = ((max_t - 1).max(0) as usize).min(rem_after) as i32;
                        let planned_copy = bslot.copy_proposer.plan_next(copy_cap, sampled, |t| {
                            !ignore_eos && (t == 248_044 || t == 248_046 || stop_toks.contains(&t))
                        });
                        if use_df_here {
                            let df_max = (super::dflash::solo_max_drafts() as usize)
                                .max(spec_k)
                                .min((max_t - 1).max(1) as usize)
                                .min(15);
                            let k_want = if planned_copy {
                                1
                            } else {
                                df_max.min(rem_after) as i32
                            };
                            if k_want > 0 {
                                let mut df_out = [0i32; 16];
                                let mut df_hq = [0i32; 16 * super::verify_mtp::K_SPEC_Q_STRIDE];
                                let out_hq_ptr = if sampled {
                                    df_hq.as_mut_ptr()
                                } else {
                                    std::ptr::null_mut()
                                };
                                let min_p = rt.plan.opts.spec_min_p as f32;
                                let cs = rt.stream.raw().cast();
                                let toks_for_df = [&win[..accepted], &[final_tok]].concat();
                                if let Ok(Some(nd)) = unsafe {
                                    super::dflash::draft_solo(
                                        df_key,
                                        &toks_for_df,
                                        i64::from(pos),
                                        accepted as i32,
                                        k_want,
                                        min_p,
                                        &mut df_out,
                                        None,
                                        out_hq_ptr,
                                        cs,
                                    )
                                } {
                                    if !planned_copy && nd > 0 {
                                        bslot.pending_drafts.clear();
                                        bslot
                                            .pending_drafts
                                            .extend_from_slice(&df_out[..nd as usize]);
                                        bslot.pending_draft_hq.clear();
                                        if sampled {
                                            bslot.pending_draft_hq.extend_from_slice(
                                                &df_hq[..(nd as usize)
                                                    * super::verify_mtp::K_SPEC_Q_STRIDE],
                                            );
                                        }
                                    }
                                }
                            }
                        } else if !planned_copy && spec_k > 0 && has_va {
                            let moff = rt.lane_mrope_offset(slot_id);
                            let r_base = rt
                                .objects
                                .verifier_arena
                                .as_ref()
                                .map(|va| va.slot(6).cast::<f32>().cast_const())
                                .unwrap_or(std::ptr::null());
                            let hc = rt.plan.model_cfg.hc.max(1) as usize;
                            let n_embd = rt.plan.model_cfg.n_embd.max(1) as usize;
                            let n_steps = spec_k
                                .min(rem_after)
                                .min((max_t - 1).max(1) as usize)
                                .min(4);
                            if n_steps > 0 && !r_base.is_null() {
                                if let (Some(w), Some(d)) =
                                    (rt.mtp_weights.as_ref(), rt.mtp_drafter.as_mut())
                                {
                                    let r_ptr = unsafe { r_base.add(accepted * hc * n_embd) };
                                    let mtp_slot = slot_id.unwrap_or(0);
                                    let mtp_pos = (pos + n_keep + moff).max(0);
                                    let mut bufs = [[0i32; 16]];
                                    if let Ok(nd) = unsafe {
                                        d.draft_slots_batch(
                                            w,
                                            &[(mtp_slot, final_tok, r_ptr, mtp_pos)],
                                            n_steps,
                                            &mut bufs,
                                        )
                                    } {
                                        if nd > 0 {
                                            bslot.pending_drafts.clear();
                                            bslot.pending_drafts.extend_from_slice(&bufs[0][..nd]);
                                            bslot.pending_draft_hq.clear();
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Err(e) => {
                    Self::emit_err(slot_id, &e, out)?;
                    bslot.clear();
                }
            }
            return Ok(());
        }

        // Standard 1-token decode quantum (captured T=1 HIP graph replay).
        let in_tok = bslot.last_tok;
        let pos = bslot.pos;
        let step_res = rt
            .stage_ple_token_slot(slot_id, in_tok)
            .and_then(|_| rt.forward_token_slot(slot_id, in_tok, pos, max_t, run_post));
        match step_res {
            Ok(greedy_tok) => {
                match slot_id {
                    None => rt.main_lane.live_ids.push(in_tok),
                    Some(idx) => rt.batch_lanes[idx].live_ids.push(in_tok),
                }
                bslot.pos += 1;
                let (next_tok, grammar_stopped) = if let Some(ref m) = bslot.grammar_matcher {
                    let mut g_scratch = Vec::new();
                    match rt.sample_from_head_logits_row_grammar(
                        0,
                        &bslot.samp,
                        &bslot.recent,
                        &mut bslot.rng,
                        &bslot.bias,
                        m,
                        &mut g_scratch,
                    ) {
                        Ok(Some(t)) => (t, false),
                        Ok(None) => (248_046, true),
                        Err(e) => {
                            Self::emit_err(slot_id, &e, out)?;
                            bslot.clear();
                            return Ok(());
                        }
                    }
                } else if need_host {
                    let use_gpu_samp = !bslot.samp.is_greedy()
                        && !bslot.samp.has_penalties(&bslot.recent)
                        && bslot.bias.is_empty()
                        && rt.p3.is_some();
                    let sres = if use_gpu_samp {
                        rt.sample_head_logits_gpu_one(&bslot.samp, pos as u64)
                    } else {
                        rt.sample_from_head_logits(
                            &bslot.samp,
                            &bslot.recent,
                            &mut bslot.rng,
                            &bslot.bias,
                        )
                    };
                    match sres {
                        Ok(t) => (t, false),
                        Err(e) => {
                            Self::emit_err(slot_id, &e, out)?;
                            bslot.clear();
                            return Ok(());
                        }
                    }
                } else {
                    (greedy_tok, false)
                };
                if grammar_stopped {
                    Self::emit_done(bslot, talus_sched::FinishReason::Stop, out)?;
                    bslot.clear();
                    if let Some(d) = rt.mtp_drafter.as_mut() {
                        d.reset_slot(slot_id.unwrap_or(0));
                    }
                    rt.touch_lane(slot_id);
                    return Ok(());
                }
                if let Some(ref mut m) = bslot.grammar_matcher {
                    m.advance(next_tok as u32);
                }
                Self::emit_tok(slot_id, next_tok, out)?;
                bslot.produced += 1;
                bslot.last_tok = next_tok;
                bslot.recent.push(next_tok);
                bslot.lookup.push(next_tok);
                bslot.copy_proposer.push(next_tok);
                if bslot.is_eos(next_tok) || bslot.produced >= bslot.max_new {
                    let reason = if bslot.is_eos(next_tok) {
                        talus_sched::FinishReason::Stop
                    } else {
                        talus_sched::FinishReason::Length
                    };
                    Self::emit_done(bslot, reason, out)?;
                    bslot.clear();
                    if let Some(d) = rt.mtp_drafter.as_mut() {
                        d.reset_slot(slot_id.unwrap_or(0));
                    }
                    rt.touch_lane(slot_id);
                } else if bslot.grammar_matcher.is_none() {
                    let rem_after = (bslot.max_new - bslot.produced).max(0) as usize;
                    let copy_cap = ((max_t - 1).max(0) as usize).min(rem_after) as i32;
                    let planned_copy = bslot.copy_proposer.plan_next(copy_cap, sampled, |t| {
                        !ignore_eos && (t == 248_044 || t == 248_046 || stop_toks.contains(&t))
                    });
                    if use_df_here && spec_k > 0 {
                        let df_max = (super::dflash::solo_max_drafts() as usize)
                            .max(spec_k)
                            .min((max_t - 1).max(1) as usize)
                            .min(15);
                        let k_want = if planned_copy {
                            1
                        } else {
                            df_max.min(rem_after) as i32
                        };
                        if k_want > 0 {
                            let mut df_out = [0i32; 16];
                            let mut df_hq = [0i32; 16 * super::verify_mtp::K_SPEC_Q_STRIDE];
                            let out_hq_ptr = if sampled {
                                df_hq.as_mut_ptr()
                            } else {
                                std::ptr::null_mut()
                            };
                            let min_p = rt.plan.opts.spec_min_p as f32;
                            let cs = rt.stream.raw().cast();
                            let one_tok = [next_tok];
                            if let Ok(Some(nd)) = unsafe {
                                super::dflash::draft_solo(
                                    df_key,
                                    &one_tok,
                                    i64::from(pos),
                                    0,
                                    k_want,
                                    min_p,
                                    &mut df_out,
                                    None,
                                    out_hq_ptr,
                                    cs,
                                )
                            } {
                                if !planned_copy && nd > 0 {
                                    bslot.pending_drafts.clear();
                                    bslot
                                        .pending_drafts
                                        .extend_from_slice(&df_out[..nd as usize]);
                                    bslot.pending_draft_hq.clear();
                                    if sampled {
                                        bslot.pending_draft_hq.extend_from_slice(
                                            &df_hq[..(nd as usize)
                                                * super::verify_mtp::K_SPEC_Q_STRIDE],
                                        );
                                    }
                                }
                            }
                        }
                    } else if !planned_copy && spec_k > 0 && has_va {
                        let moff = rt.lane_mrope_offset(slot_id);
                        let r_base = rt
                            .objects
                            .verifier_arena
                            .as_ref()
                            .map(|va| va.slot(6).cast::<f32>().cast_const())
                            .unwrap_or(std::ptr::null());
                        let n_steps = spec_k
                            .min(rem_after)
                            .min((max_t - 1).max(1) as usize)
                            .min(4);
                        if n_steps > 0 && !r_base.is_null() {
                            if let (Some(w), Some(d)) =
                                (rt.mtp_weights.as_ref(), rt.mtp_drafter.as_mut())
                            {
                                let mtp_slot = slot_id.unwrap_or(0);
                                let mtp_pos = (pos + 1 + moff).max(0);
                                let mut bufs = [[0i32; 16]];
                                if let Ok(nd) = unsafe {
                                    d.draft_slots_batch(
                                        w,
                                        &[(mtp_slot, next_tok, r_base, mtp_pos)],
                                        n_steps,
                                        &mut bufs,
                                    )
                                } {
                                    if nd > 0 {
                                        bslot.pending_drafts.clear();
                                        bslot.pending_drafts.extend_from_slice(&bufs[0][..nd]);
                                        bslot.pending_draft_hq.clear();
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Err(e) => {
                Self::emit_err(slot_id, &e, out)?;
                bslot.clear();
            }
        }
        Ok(())
    }

    /// Runs one cooperative decode round across active batch decoders (batched multi-slot when
    /// 2+ greedy decoders are eligible, otherwise round-robin single-slot decode). Used both at
    /// chunk boundaries and inside intra-chunk layer yields from `OwnedPrefill`.
    fn step_decode_round(
        batch: &mut OwnedBatchState,
        rt: &mut StandaloneRuntime,
        max_t: i32,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<bool> {
        if Self::step_batched_decode_if_eligible(batch, rt, max_t, out)? {
            return Ok(true);
        }
        let Some(slot_id) = batch.pick_next_active_decoder() else {
            return Ok(false);
        };
        Self::step_single_slot_decode(batch, rt, slot_id, max_t, out)?;
        Ok(true)
    }
}

impl talus_sched::batch::BatchedEngineBackend for StandaloneServeAdapter<'_> {
    fn max_context(&self) -> usize {
        self.rt.plan.opts.max_context.max(0) as usize
    }

    fn n_slots(&self) -> usize {
        self.rt.objects.batch_sessions.len().max(1)
    }

    fn pool_report(&self) -> (u64, u64, u64, Vec<u64>, u64) {
        self.rt.objects.kv_pool.pool_stats(self.n_slots())
    }

    /// The full bucket line at the loop's cadence - not just the token count - so the
    /// live process figures (`fp_mib`, `file_bytes`, `gtt_mib`, `anon_mib`) keep track
    /// of the engine under load and the footprint headline never freezes at boot.  The
    /// server merges partial `MEM` lines, so re-sending the static buckets is cheap and
    /// keeps one report authoritative.
    fn emit_mem(&self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        writeln!(out, "{}", self.rt.mem_report_line())
    }

    fn total_tokens(&self) -> usize {
        let main = self.rt.main_lane.live_ids.len();
        let batch: usize = self.rt.batch_lanes.iter().map(|l| l.live_ids.len()).sum();
        main + batch
    }

    fn has_active_work(&self) -> bool {
        self.batch.has_active()
    }

    fn idle_evict_enabled(&self) -> bool {
        self.rt.plan.opts.kv_idle_evict_s > 0 && self.rt.objects.kv_pool.active()
    }

    fn note_cancel(&mut self, slot: usize, _out: &mut dyn std::io::Write) -> std::io::Result<()> {
        if slot == usize::MAX {
            self.batch.stop_main();
        } else {
            self.batch.stop_slot(slot);
        }
        Ok(())
    }

    fn note_stop(&mut self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        if self.batch.main_slot.active {
            Self::emit_done(
                &self.batch.main_slot,
                talus_sched::FinishReason::Cancel,
                out,
            )?;
            self.batch.main_slot.clear();
            self.rt.touch_lane(None);
        }
        Ok(())
    }

    fn batch_coalesce_wait(&self) -> std::time::Duration {
        let Some(until) = self.coalesce_until else {
            return std::time::Duration::ZERO;
        };
        if self.batch.main_slot.active {
            return std::time::Duration::ZERO;
        }
        let any_pending_prefill_or_first =
            self.batch.slots.iter().any(|s| {
                s.active && (s.is_prefilling() || !s.first_emitted || s.exact_pred.is_some())
            });
        if any_pending_prefill_or_first {
            return std::time::Duration::ZERO;
        }
        until.saturating_duration_since(std::time::Instant::now())
    }

    fn handle_command(
        &mut self,
        cmd: talus_sched::batch::SlotCommand<'_>,
        frame: Option<Vec<u8>>,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<bool> {
        use super::cli::{parse_bgen_header, parse_serve_bprefill_line, parse_serve_gen_line_v};
        use talus_sched::batch::SlotCommand;

        if self.trace {
            eprintln!("[standalone-srv] {cmd:?}");
        }
        match cmd {
            SlotCommand::Quit => return Ok(false),
            SlotCommand::Gen { is_img, rest } => {
                if is_img && !self.rt.plan.opts.vision {
                    Self::emit(out, "ERR vision not enabled (--vision)")?;
                    return Ok(true);
                }
                let line = format!("{} {rest}", if is_img { "GENI" } else { "GEN" });
                match parse_serve_gen_line_v(&line, 0.0, 0.0, self.rt.plan.opts.vision) {
                    Ok(req) => {
                        let pic = match self.decode_geni_pictures(&req, frame.as_deref()) {
                            Ok(p) => p,
                            Err(e) => {
                                Self::emit(out, &format!("ERR {e}"))?;
                                return Ok(true);
                            }
                        };
                        match self.admit_request(None, req.max_new, &req, out) {
                            Ok(reused) => {
                                if let Some((rows, row_of, mrope)) = pic {
                                    let n = req.ids.len();
                                    let moff = if n > 0 && mrope.len() >= n * 3 {
                                        mrope[(n - 1) * 3] - (n - 1) as i32
                                    } else {
                                        0
                                    };
                                    self.rt.set_lane_mrope_offset(None, moff);
                                    self.batch.main_slot.pic_rows = Some(rows);
                                    self.batch.main_slot.pic_row_of = row_of;
                                    self.batch.main_slot.pic_mrope = mrope;
                                }
                                if reused > 0 {
                                    talus_sched::write_resume_line(out, reused)?;
                                }
                            }
                            Err(e) => Self::emit(out, &format!("ERR {e}"))?,
                        }
                    }
                    Err(e) => Self::emit(out, &format!("ERR {e}"))?,
                }
            }
            SlotCommand::BGen { is_img, rest } => {
                let line = format!("{} {rest}", if is_img { "BGENI" } else { "BGEN" });
                match parse_bgen_header(&line) {
                    Some(Ok((slot, max_new, inner))) => {
                        if is_img && !self.rt.plan.opts.vision {
                            talus_sched::write_slot_err_line(
                                out,
                                slot,
                                true,
                                "vision not enabled (--vision)",
                            )?;
                            return Ok(true);
                        }
                        match parse_serve_gen_line_v(&inner, 0.0, 0.0, self.rt.plan.opts.vision) {
                            Ok(req) => {
                                let pic = match self.decode_geni_pictures(&req, frame.as_deref()) {
                                    Ok(p) => p,
                                    Err(e) => {
                                        talus_sched::write_slot_err_line(out, slot, true, &e)?;
                                        return Ok(true);
                                    }
                                };
                                match self.admit_request(Some(slot), max_new, &req, out) {
                                    Ok(_) => {
                                        if let Some((rows, row_of, mrope)) = pic {
                                            let n = req.ids.len();
                                            let moff = if n > 0 && mrope.len() >= n * 3 {
                                                mrope[(n - 1) * 3] - (n - 1) as i32
                                            } else {
                                                0
                                            };
                                            self.rt.set_lane_mrope_offset(Some(slot), moff);
                                            if let Some(s) = self.batch.slots.get_mut(slot) {
                                                s.pic_rows = Some(rows);
                                                s.pic_row_of = row_of;
                                                s.pic_mrope = mrope;
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        talus_sched::write_slot_err_line(out, slot, true, &e)?
                                    }
                                }
                            }
                            Err(e) => talus_sched::write_slot_err_line(out, slot, true, &e)?,
                        }
                    }
                    _ => Self::emit(out, "ERR BGEN: invalid header")?,
                }
            }
            SlotCommand::BPrefill(rest) => {
                let line = format!("BPREFILL {rest}");
                let n_slots = self.n_slots();
                match parse_serve_bprefill_line(&line, 0.0, 0.0, 0, false, n_slots) {
                    Ok(req) => {
                        if let Some(ds) = req.decode_share {
                            self.batch.interleaver.set_decode_share(ds);
                        }
                        match self.admit_request(
                            Some(req.slot),
                            req.gen.max_new.max(1),
                            &req.gen,
                            out,
                        ) {
                            Ok(_) => {
                                if let Some(s) = self.batch.slots.get_mut(req.slot) {
                                    s.from_bprefill = true;
                                    // BPRESUME <slot> <resume>: the census of
                                    // what the checkpoint brought in.  This
                                    // engine's BPP `done` counts cumulatively
                                    // from the restore position, so without
                                    // the census the server divides restored
                                    // tokens by the compute clock too and
                                    // reads a cache-hit prefill many times
                                    // above its real rate - with the ETA it
                                    // derives collapsing to zero mid-prompt.
                                    Self::emit_bprefill_resume(req.slot, s.reused_tokens, out)?;
                                }
                            }
                            Err(e) => talus_sched::write_bp_err_line(out, req.slot, &e)?,
                        }
                    }
                    Err((slot, e)) => match slot {
                        Some(s) => {
                            let msg = e
                                .strip_prefix(&format!("BPERR {s} "))
                                .or_else(|| e.strip_prefix("BPERR "))
                                .unwrap_or(&e);
                            talus_sched::write_bp_err_line(out, s, msg)?;
                        }
                        None => {
                            let msg = e.strip_prefix("ERR ").unwrap_or(&e);
                            talus_sched::write_slot_err_line(out, 0, false, msg)?;
                        }
                    },
                }
            }
            SlotCommand::Evict => {
                // On-demand idle-only cache eviction: evict every idle, unpinned lane even when
                // other requests are currently active. Never cancel active requests or evict pinned lanes.
                let pool_active = self.rt.objects.kv_pool.active();
                if !self.batch.main_slot.active && !self.rt.main_lane.pinned {
                    if pool_active && self.rt.objects.kv_pool.lane_held_cells(0) > 0 {
                        let _ = self.rt.objects.kv_pool.shrink_lane(0, 0);
                    }
                    let _ = self.rt.reset_main_session();
                }
                let n_batch = self.rt.batch_lanes.len();
                for idx in 0..n_batch {
                    let lane_idx = idx + 1;
                    let active = self.batch.slots.get(idx).is_some_and(|s| s.active);
                    if active || self.rt.batch_lanes[idx].pinned {
                        continue;
                    }
                    let held = pool_active && self.rt.objects.kv_pool.lane_held_cells(lane_idx) > 0;
                    let had_state = held
                        || !self.rt.batch_lanes[idx].live_ids.is_empty()
                        || !self.rt.batch_lanes[idx].checkpoints.is_empty();
                    if held {
                        let _ = self.rt.objects.kv_pool.shrink_lane(lane_idx, 0);
                    }
                    if had_state {
                        let _ = self.rt.reset_slot(idx);
                        talus_sched::write_bevict_line(out, idx)?;
                    }
                }
                talus_sched::write_evict_reply(out, false)?;
            }
            SlotCommand::Shrink {
                target_bytes,
                classes,
            } => {
                use talus_mem::pressure::{resolve_shrink_classes, trim_host_heap, ShedClass};
                use talus_mem::HostMemProbe;

                let want_classes = resolve_shrink_classes(classes);
                let mut freed = 0u64;
                let mut pool_changed = false;
                let mut mem_changed = false;
                let remaining = |freed: u64| -> u64 {
                    if target_bytes == 0 {
                        0
                    } else {
                        target_bytes.saturating_sub(freed)
                    }
                };

                for cls in want_classes {
                    if target_bytes > 0 && freed >= target_bytes {
                        break;
                    }
                    let rem = remaining(freed);
                    match cls {
                        ShedClass::DecodeGraphs => {
                            if let Some(va) = self.rt.objects.verifier_arena.as_mut() {
                                va.graphs.clear();
                            }
                            if let Some(ma) = self.rt.objects.mtp_arena.as_mut() {
                                ma.graphs.clear();
                            }
                        }
                        ShedClass::TransientArenas => {
                            freed = freed.saturating_add(trim_host_heap());
                        }
                        ShedClass::VisionCache => {
                            let cur = self.rt.vision_cache.stats().0;
                            let target_keep = if rem == 0 {
                                0
                            } else {
                                cur.saturating_sub(rem as usize)
                            };
                            let rel = self.rt.vision_cache.trim_to(target_keep) as u64;
                            if rel > 0 {
                                freed = freed.saturating_add(rel);
                                mem_changed = true;
                            }
                        }
                        ShedClass::PromptCacheRam => {
                            // Drop checkpoints on idle, unpinned lanes (oldest first).
                            let mut idle: Vec<(std::time::Instant, Option<usize>)> = Vec::new();
                            if !self.batch.main_slot.active
                                && !self.rt.main_lane.pinned
                                && !self.rt.main_lane.checkpoints.is_empty()
                            {
                                idle.push((self.rt.main_lane.last_active, None));
                            }
                            for idx in 0..self.rt.batch_lanes.len() {
                                let active = self.batch.slots.get(idx).is_some_and(|s| s.active);
                                if !active
                                    && !self.rt.batch_lanes[idx].pinned
                                    && !self.rt.batch_lanes[idx].checkpoints.is_empty()
                                {
                                    idle.push((self.rt.batch_lanes[idx].last_active, Some(idx)));
                                }
                            }
                            idle.sort_by_key(|&(t, _)| t);
                            for (_, lane_opt) in idle {
                                if target_bytes > 0 && freed >= target_bytes {
                                    break;
                                }
                                let ckpts = match lane_opt {
                                    None => &mut self.rt.main_lane.checkpoints,
                                    Some(idx) => &mut self.rt.batch_lanes[idx].checkpoints,
                                };
                                let bytes: u64 = ckpts.iter().map(|c| c.bytes() as u64).sum();
                                ckpts.clear();
                                if bytes > 0 {
                                    freed = freed.saturating_add(bytes);
                                    mem_changed = true;
                                }
                            }
                        }
                        ShedClass::KvPoolIdle => {
                            if self.rt.objects.kv_pool.active() {
                                let mut cands: Vec<(std::time::Instant, usize)> = Vec::new();
                                if !self.batch.main_slot.active && !self.rt.main_lane.pinned {
                                    cands.push((self.rt.main_lane.last_active, 0));
                                }
                                for idx in 0..self.rt.batch_lanes.len() {
                                    let active =
                                        self.batch.slots.get(idx).is_some_and(|s| s.active);
                                    if !active && !self.rt.batch_lanes[idx].pinned {
                                        cands.push((self.rt.batch_lanes[idx].last_active, idx + 1));
                                    }
                                }
                                cands.sort_by_key(|&(t, _)| t);
                                let idle_lru: Vec<usize> =
                                    cands.into_iter().map(|(_, lane)| lane).collect();
                                if let Ok((evicted, kv_freed)) =
                                    self.rt.objects.kv_pool.shrink_idle_lanes(&idle_lru, rem)
                                {
                                    for lane_idx in evicted {
                                        if lane_idx == 0 {
                                            let _ = self.rt.reset_main_session();
                                        } else {
                                            let idx = lane_idx - 1;
                                            let _ = self.rt.reset_slot(idx);
                                            talus_sched::write_bevict_line(out, idx)?;
                                        }
                                        pool_changed = true;
                                    }
                                    if kv_freed > 0 {
                                        freed = freed.saturating_add(kv_freed);
                                        pool_changed = true;
                                        mem_changed = true;
                                    }
                                }
                            }
                        }
                        ShedClass::ExpertCache => {
                            let rep = if let Some(cache) = self.rt.objects.expert_cache.as_mut() {
                                let want = if rem == 0 { u64::MAX } else { rem };
                                cache.evict_coldest(want)
                            } else {
                                Default::default()
                            };
                            if rep.slots > 0 {
                                let _ = self.rt.sync_expert_residency();
                            }
                            if rep.bytes > 0 {
                                freed = freed.saturating_add(rep.bytes);
                                mem_changed = true;
                            }
                        }
                        ShedClass::PromptSnapshots => {}
                    }
                }
                if mem_changed {
                    let _ = self.emit_mem(out);
                }
                if pool_changed {
                    let _ = self.emit_pool(out);
                }
                let avail = talus_mem::probe::LinuxProcMemProbe::new()
                    .mem_available_bytes()
                    .unwrap_or(0) as u64;
                talus_sched::telemetry::write_shrunk_line(out, freed, avail)?;
            }
            SlotCommand::Clear | SlotCommand::Reset => {
                self.batch.clear_all();
                match self.rt.reset_all_sessions() {
                    Ok(()) => Self::emit(out, "OK")?,
                    Err(e) => Self::emit(out, &format!("ERR {e}"))?,
                }
            }
            SlotCommand::Pin => {
                self.rt.main_lane.pinned = true;
                Self::emit(out, "OK")?;
            }
            SlotCommand::Unpin => {
                self.rt.main_lane.pinned = false;
                Self::emit(out, "OK")?;
            }
            SlotCommand::Stop => {
                self.batch.stop_main();
            }
            SlotCommand::BStop(slot) => match slot {
                Some(s) => self.batch.stop_slot(s),
                None => {
                    for i in 0..self.batch.slots.len() {
                        self.batch.stop_slot(i);
                    }
                }
            },
            SlotCommand::BShare(share) => {
                self.batch.interleaver.set_decode_share(share);
            }
            SlotCommand::BYield => {
                self.batch.yield_cursor();
            }
            SlotCommand::Save(path) => match self.rt.save_session_file(path, None) {
                Ok((tokens, bytes, ms)) => {
                    Self::emit(out, &format!("SAVED {tokens} {bytes} {ms:.1}"))?;
                }
                Err((kind, published, why)) => {
                    Self::emit(out, &talus_state::format_serr_line(kind, published, &why))?;
                }
            },
            SlotCommand::Restore(path) => match self.rt.restore_session_file(path, None) {
                Ok((tokens, ms)) => {
                    Self::emit(out, &format!("RESTORED {tokens} {ms:.1}"))?;
                }
                Err((kind, published, why)) => {
                    Self::emit(out, &talus_state::format_serr_line(kind, published, &why))?;
                }
            },
            SlotCommand::VGeom => {
                use super::vision::ImageEncoder;
                match self.rt.vision_encoder.as_ref().and_then(|e| e.geom()) {
                    Some((align, min_t, max_t)) => {
                        Self::emit(out, &format!("VGEOM {align} {min_t} {max_t}"))?;
                    }
                    None => Self::emit(out, "ERR VGEOM: this engine has no native tower")?,
                }
            }
            SlotCommand::Score(_) => {
                Self::emit(out, "ERR unsupported")?;
            }
            SlotCommand::Unknown(raw) => match self.rt.handle_serve_control_line(raw) {
                Ok(Some(reply)) => Self::emit(out, &reply)?,
                Ok(None) => {}
                Err(e) => Self::emit(out, &format!("ERR {e}"))?,
            },
        }
        Ok(true)
    }

    fn step_quantum(&mut self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        self.batch.last_quantum = QuantumKind::Other;
        let t0 = std::time::Instant::now();
        let res = (|| -> std::io::Result<()> {
            let max_t = self.max_t;
            let run_post = self.rt.can_run_moe();
            let all_res = self.rt.all_experts_resident();
            let has_va = self.rt.objects.verifier_arena.is_some();

            // Fast-flush ALL pending exact-hit batch admissions together before entering decode
            // so concurrent `BPREFILL`/`BGEN` bursts emit every slot's token 0 in ~1 ms and enter
            // full-concurrency batched decode on step 1 (matching `main`'s `slot_prefill_finish_batch`).
            if !self.batch.main_slot.active {
                let active_batch_slots = self.batch.slots.iter().filter(|s| s.active).count();
                if active_batch_slots >= 1 {
                    let mut flushed_any = false;
                    for s_idx in 0..self.batch.slots.len() {
                        let ready_exact = {
                            let b = &self.batch.slots[s_idx];
                            b.active
                                && !b.stop_requested
                                && !b.first_emitted
                                && !b.is_prefilling()
                                && b.exact_pred.is_some()
                        };
                        if !ready_exact {
                            continue;
                        }
                        let bslot = &mut self.batch.slots[s_idx];
                        let Some(tok) = bslot.exact_pred.take() else {
                            continue;
                        };
                        flushed_any = true;
                        bslot.last_tok = tok;
                        bslot.prefill_done_at = Some(std::time::Instant::now());
                        let prompt_ms = bslot
                            .prefill_done_at
                            .unwrap_or_else(std::time::Instant::now)
                            .saturating_duration_since(bslot.t0)
                            .as_secs_f64()
                            * 1000.0;
                        let prompt_total = bslot.prompt.len();
                        let cache_n = bslot.reused_tokens.min(prompt_total);
                        let prompt_new = prompt_total.saturating_sub(cache_n);
                        bslot.produced += 1;
                        bslot.first_emitted = true;
                        bslot.recent.push(tok);
                        bslot.lookup.push(tok);
                        bslot.copy_proposer.push(tok);
                        let finished_now = bslot.produced >= bslot.max_new || bslot.is_eos(tok);
                        let reason = if bslot.is_eos(tok) {
                            talus_sched::FinishReason::Stop
                        } else {
                            talus_sched::FinishReason::Length
                        };
                        let cont = !finished_now;
                        if bslot.from_bprefill {
                            talus_sched::write_bpt_line(out, s_idx, tok)?;
                            talus_sched::write_bpdone_line(
                                out,
                                s_idx,
                                &talus_sched::BatchPrefillDoneStats {
                                    prompt_tokens: prompt_total,
                                    prefill_ms: prompt_ms,
                                    decode_ms: 0.0,
                                    finish: reason,
                                    reuse: cache_n,
                                    fresh: prompt_new,
                                },
                            )?;
                            talus_sched::write_bpadmit_line(out, s_idx, cont)?;
                        } else {
                            talus_sched::write_token_line(out, tok)?;
                            talus_sched::write_done_line(
                                out,
                                &talus_sched::DoneStats {
                                    produced: 1,
                                    prompt_tokens: prompt_total,
                                    prompt_ms,
                                    decode_ms: 0.0,
                                    finish: reason.as_str(),
                                    accepted: 0,
                                    offered: 0,
                                    reuse: cache_n,
                                    fresh: prompt_new as i64,
                                },
                            )?;
                            talus_sched::write_badm_line(out, s_idx, cont)?;
                        }
                        if finished_now {
                            bslot.clear();
                            self.rt.touch_lane(Some(s_idx));
                        } else {
                            bslot.need_solo_exact_df = bslot.pic_rows.is_none();
                        }
                    }
                    if flushed_any {
                        let now = std::time::Instant::now();
                        let cap = *self
                            .coalesce_cap
                            .get_or_insert(now + std::time::Duration::from_millis(6));
                        self.coalesce_until =
                            Some((now + std::time::Duration::from_millis(3)).min(cap));
                        return Ok(());
                    }
                }
            }
            self.coalesce_until = None;
            self.coalesce_cap = None;

            // Pick candidate prefill slot under shared `talus_sched` policy (Fair/SJF/RR).
            let next_pf = if !self.batch.main_slot.active {
                self.batch.peek_prefill_slot(self.rt)
            } else {
                None
            };
            let has_fast_pf = next_pf.is_some_and(|(_, is_fast)| is_fast);
            let interleave_decode = self.batch.should_interleave_decode(has_fast_pf);
            if !self.batch.main_slot.active
                && (!self.batch.has_active_prefiller() || interleave_decode)
                && Self::step_batched_decode_if_eligible(&mut self.batch, self.rt, max_t, out)?
            {
                return Ok(());
            }

            // When `main_slot` is inactive and any batch slot still needs prefill/admission
            // (`is_prefilling() || !first_emitted`), give active decoders their `decode_share`
            // credit window between prefill chunks (or inside intra-chunk layer yields) instead of
            // starving them until the entire prompt completes. When running a prefill chunk,
            // dispatch via `talus_sched::PrefillScheduler` (`Fair` concurrent cohort / SJF / RR)
            // rather than lowest-slot-index FIFO.
            let dec_slot = if interleave_decode {
                self.batch.pick_next_active_decoder()
            } else {
                None
            };
            let pf_pick = if dec_slot.is_none() && !self.batch.main_slot.active {
                next_pf
            } else {
                None
            };
            let pf_slot = pf_pick.map(|(s, _)| Some(s));
            let Some(slot_id) = dec_slot
                .or(pf_slot)
                .or_else(|| self.batch.pick_next_active())
            else {
                return Ok(());
            };
            if let Some((s, is_fast)) = pf_pick {
                self.batch.pf_sched.note_dispatched(s, is_fast);
                self.batch.last_quantum_fast_admit = is_fast;
            }
            let spec_k = self.rt.plan.opts.spec.clamp(0, (max_t - 1).max(0)) as usize;
            let active_decoders_before = self.batch.active_decoder_count();
            let has_other_decoder = !self.batch.main_slot.active
                && self.batch.interleaver.decode_share() > 0.0
                && active_decoders_before > 0;
            let is_prefilling_slot = match slot_id {
                None => self.batch.main_slot.is_prefilling(),
                Some(idx) => self.batch.slots[idx].is_prefilling(),
            };
            let is_stop_requested = match slot_id {
                None => self.batch.main_slot.stop_requested,
                Some(idx) => self.batch.slots[idx].stop_requested,
            };
            if is_stop_requested {
                let bslot = match slot_id {
                    None => &mut self.batch.main_slot,
                    Some(idx) => &mut self.batch.slots[idx],
                };
                Self::emit_prefill_cancel(bslot, out)?;
                bslot.clear();
                self.rt.touch_lane(slot_id);
                return Ok(());
            }
            let no_graph = std::env::var("TALUS_FN_NO_GRAPH").ok().as_deref() == Some("1");
            // Cooperative chunked prefill quantum:
            //  - For remaining prompt >= 16 tokens with `OwnedPrefill` + all experts resident:
            //    full-width batched WMMA/hipBLASLt GEMM prefill with time-adaptive intra-chunk
            //    layer yields (`talus_sched::LayerYieldPlanner`).
            //  - For short prompts (< 16 tokens): 8-token decode window + `gdn_commit_layers`.
            // Exact-prompt greedy checkpoint hit: skip prefill entirely and emit the cached first token.
            let has_exact_ready = match slot_id {
                None => {
                    !self.batch.main_slot.first_emitted && !self.batch.main_slot.is_prefilling()
                }
                Some(idx) => {
                    let s = &self.batch.slots[idx];
                    !s.first_emitted && !s.is_prefilling()
                }
            };
            if has_exact_ready {
                let bslot = match slot_id {
                    None => &mut self.batch.main_slot,
                    Some(idx) => &mut self.batch.slots[idx],
                };
                if let Some(tok) = bslot.exact_pred.take() {
                    bslot.last_tok = tok;
                    bslot.prefill_done_at = Some(std::time::Instant::now());
                    let prompt_ms = bslot
                        .prefill_done_at
                        .unwrap_or_else(std::time::Instant::now)
                        .saturating_duration_since(bslot.t0)
                        .as_secs_f64()
                        * 1000.0;
                    let prompt_total = bslot.prompt.len();
                    let cache_n = bslot.reused_tokens.min(prompt_total);
                    let prompt_new = prompt_total.saturating_sub(cache_n);
                    bslot.produced += 1;
                    bslot.first_emitted = true;
                    bslot.recent.push(tok);
                    bslot.lookup.push(tok);
                    bslot.copy_proposer.push(tok);
                    let finished_now = bslot.produced >= bslot.max_new || bslot.is_eos(tok);
                    let reason = if bslot.is_eos(tok) {
                        talus_sched::FinishReason::Stop
                    } else {
                        talus_sched::FinishReason::Length
                    };
                    let cont = !finished_now;
                    match slot_id {
                        None => {
                            talus_sched::write_token_line(out, tok)?;
                            if finished_now {
                                Self::emit_done(bslot, reason, out)?;
                            }
                        }
                        Some(s) if bslot.from_bprefill => {
                            talus_sched::write_bpt_line(out, s, tok)?;
                            talus_sched::write_bpdone_line(
                                out,
                                s,
                                &talus_sched::BatchPrefillDoneStats {
                                    prompt_tokens: prompt_total,
                                    prefill_ms: prompt_ms,
                                    decode_ms: 0.0,
                                    finish: reason,
                                    reuse: cache_n,
                                    fresh: prompt_new,
                                },
                            )?;
                            talus_sched::write_bpadmit_line(out, s, cont)?;
                        }
                        Some(s) => {
                            talus_sched::write_token_line(out, tok)?;
                            talus_sched::write_done_line(
                                out,
                                &talus_sched::DoneStats {
                                    produced: 1,
                                    prompt_tokens: prompt_total,
                                    prompt_ms,
                                    decode_ms: 0.0,
                                    finish: reason.as_str(),
                                    accepted: 0,
                                    offered: 0,
                                    reuse: cache_n,
                                    fresh: prompt_new as i64,
                                },
                            )?;
                            talus_sched::write_badm_line(out, s, cont)?;
                        }
                    }
                    if finished_now {
                        bslot.clear();
                        self.rt.touch_lane(slot_id);
                    } else {
                        let is_solo_slot = slot_id.is_none() || active_decoders_before == 0;
                        let sampled = !bslot.samp.is_greedy();
                        let stop_toks = bslot.samp.stop_tokens.clone();
                        let ignore_eos = bslot.ignore_eos;
                        let copy_cap = ((max_t - 1).max(0) as usize)
                            .min((bslot.max_new - bslot.produced).max(0) as usize)
                            as i32;
                        let planned_copy = bslot.copy_proposer.plan_next(copy_cap, sampled, |t| {
                            !ignore_eos && (t == 248_044 || t == 248_046 || stop_toks.contains(&t))
                        });
                        if super::dflash::is_active() && spec_k > 0 && is_solo_slot {
                            let df_key = match slot_id {
                                None => std::ptr::dangling_mut::<std::ffi::c_void>(),
                                Some(idx) => (idx + 2) as *mut std::ffi::c_void,
                            };
                            super::dflash::note_solo_mtp(df_key);
                            let tau = if bslot.samp.is_greedy() {
                                0.0
                            } else {
                                bslot.samp.temp.max(0.0)
                            };
                            unsafe {
                                super::dflash::set_sampling(
                                    df_key,
                                    tau,
                                    bslot.rng.next_u64() as u32,
                                );
                            }
                            let df_max = (super::dflash::solo_max_drafts() as usize)
                                .max(spec_k)
                                .min((max_t - 1).max(1) as usize)
                                .min(15);
                            let k_want = if planned_copy {
                                1
                            } else {
                                df_max.min((bslot.max_new - bslot.produced).max(0) as usize) as i32
                            };
                            if k_want > 0 {
                                let mut df_out = [0i32; 16];
                                let mut df_hq = [0i32; 16 * super::verify_mtp::K_SPEC_Q_STRIDE];
                                let out_hq_ptr = if sampled {
                                    df_hq.as_mut_ptr()
                                } else {
                                    std::ptr::null_mut()
                                };
                                let min_p = self.rt.plan.opts.spec_min_p as f32;
                                let cs = self.rt.stream.raw().cast();
                                if let Ok(Some(nd)) = unsafe {
                                    super::dflash::draft_solo_exact(
                                        df_key,
                                        prompt_total as i64,
                                        tok,
                                        k_want,
                                        min_p,
                                        &mut df_out,
                                        None,
                                        out_hq_ptr,
                                        cs,
                                    )
                                } {
                                    if !planned_copy && nd > 0 {
                                        bslot.pending_drafts.clear();
                                        bslot
                                            .pending_drafts
                                            .extend_from_slice(&df_out[..nd as usize]);
                                        bslot.pending_draft_hq.clear();
                                        if sampled {
                                            bslot.pending_draft_hq.extend_from_slice(
                                                &df_hq[..(nd as usize)
                                                    * super::verify_mtp::K_SPEC_Q_STRIDE],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return Ok(());
                }
            }
            if is_prefilling_slot {
                self.batch.last_quantum = QuantumKind::Prefill;
                let (rem, prompt_len_total, prompt_pos, pos) = {
                    let b = match slot_id {
                        None => &self.batch.main_slot,
                        Some(idx) => &self.batch.slots[idx],
                    };
                    (
                        b.prompt.len() - b.prompt_pos,
                        b.prompt.len(),
                        b.prompt_pos,
                        b.pos,
                    )
                };
                let use_owned_pf = self.rt.owned_prefill.is_some()
                    && all_res
                    && rem >= super::prefill_owned::OWNED_PREFILL_MIN_CHUNK
                    && std::env::var("TALUS_FN_NO_OWNED_PREFILL").ok().as_deref() != Some("1");
                let chunk_cap = if use_owned_pf {
                    self.rt
                        .owned_prefill
                        .as_ref()
                        .map(|p| p.max_chunk)
                        .unwrap_or(super::prefill_owned::OWNED_PREFILL_MAX_CHUNK)
                } else {
                    max_t.clamp(1, 8) as usize
                };
                let end = (prompt_pos + chunk_cap).min(prompt_len_total);
                let chunk: Vec<i32> = {
                    let b = match slot_id {
                        None => &self.batch.main_slot,
                        Some(idx) => &self.batch.slots[idx],
                    };
                    b.prompt[prompt_pos..end].to_vec()
                };
                let is_last_chunk = end == prompt_len_total;
                let used_owned_pf;
                let chunk_t0 = std::time::Instant::now();
                let mut decode_in_chunk_ms = 0.0f64;
                let step_res = if use_owned_pf {
                    used_owned_pf = true;
                    let mut pf = self.rt.owned_prefill.take().unwrap();
                    let (pic_rows, pic_row_of, pic_mrope) = {
                        let b = match slot_id {
                            None => &mut self.batch.main_slot,
                            Some(idx) => &mut self.batch.slots[idx],
                        };
                        (
                            b.pic_rows.take(),
                            std::mem::take(&mut b.pic_row_of),
                            std::mem::take(&mut b.pic_mrope),
                        )
                    };
                    let mut yield_planner = std::mem::replace(
                        &mut self.batch.yield_planner,
                        talus_sched::LayerYieldPlanner::new(0.0),
                    );
                    let dec_share = self.batch.interleaver.decode_share();
                    let pic_arg = pic_rows
                        .as_deref()
                        .map(|r| (r, pic_row_of.as_slice(), pic_mrope.as_slice()));
                    let outcome = pf.run_chunk_with_pic_yield(
                        self.rt,
                        slot_id,
                        &chunk,
                        pos,
                        prompt_len_total as i64,
                        max_t,
                        is_last_chunk,
                        pic_arg,
                        &mut yield_planner,
                        has_other_decoder,
                        dec_share,
                        &mut |rt, timer| {
                            let ran0 = Self::step_decode_round(&mut self.batch, rt, max_t, out)
                                .map_err(|e| e.to_string())?;
                            let (pf_ms, dec0_ms) = timer.finish_first_decode_step();
                            if !ran0 {
                                return Ok((pf_ms, false));
                            }
                            decode_in_chunk_ms += dec0_ms;
                            let still_dec = self.batch.has_active_decoder();
                            self.batch
                                .interleaver
                                .on_prefill_work(pf_ms, false, still_dec);
                            self.batch.interleaver.on_decode_work(dec0_ms);
                            while self.batch.has_active_decoder()
                                && self.batch.interleaver.credit_ms() > 0.0
                            {
                                let td = std::time::Instant::now();
                                let ran = Self::step_decode_round(&mut self.batch, rt, max_t, out)
                                    .map_err(|e| e.to_string())?;
                                let dms = td.elapsed().as_secs_f64() * 1000.0;
                                decode_in_chunk_ms += dms;
                                if !ran {
                                    break;
                                }
                                self.batch.interleaver.on_decode_work(dms);
                            }
                            let keep = self.batch.has_active_decoder()
                                && self.batch.interleaver.decode_share() > 0.0;
                            Ok((pf_ms, keep))
                        },
                    );
                    self.batch.yield_planner = yield_planner;
                    {
                        let b = match slot_id {
                            None => &mut self.batch.main_slot,
                            Some(idx) => &mut self.batch.slots[idx],
                        };
                        b.pic_rows = pic_rows;
                        b.pic_row_of = pic_row_of;
                        b.pic_mrope = pic_mrope;
                    }
                    self.rt.owned_prefill = Some(pf);
                    outcome.map(|o| {
                        self.batch.last_quantum_override_ms = o.unyielded_tail_ms;
                        o.pred
                    })
                } else {
                    used_owned_pf = false;
                    let use_win = !no_graph && chunk.len() > 1 && has_va && (!run_post || all_res);
                    if use_win {
                        self.rt
                            .stage_ple_window_slot(slot_id, &chunk)
                            .and_then(|_| {
                                self.rt
                                    .forward_window_slot(slot_id, &chunk, pos, max_t, run_post)
                            })
                            .and_then(|preds| {
                                self.rt.commit_window_slot(
                                    slot_id,
                                    chunk.len() as i32,
                                    chunk.len() as i32,
                                    max_t,
                                )?;
                                Ok(*preds.last().unwrap_or(&0))
                            })
                    } else {
                        let mut last_pred = 0i32;
                        let mut p = pos;
                        let mut err = None;
                        for &tok in &chunk {
                            match self.rt.stage_ple_token_slot(slot_id, tok).and_then(|_| {
                                self.rt.forward_token_slot(slot_id, tok, p, max_t, run_post)
                            }) {
                                Ok(pred) => {
                                    last_pred = pred;
                                    p += 1;
                                }
                                Err(e) => {
                                    err = Some(e);
                                    break;
                                }
                            }
                        }
                        match err {
                            Some(e) => Err(e),
                            None => Ok(last_pred),
                        }
                    }
                };
                let bslot = match slot_id {
                    None => &mut self.batch.main_slot,
                    Some(idx) => &mut self.batch.slots[idx],
                };
                let chunk_pf_ms =
                    (chunk_t0.elapsed().as_secs_f64() * 1000.0 - decode_in_chunk_ms).max(0.0);
                match step_res {
                    Ok(pred) => {
                        bslot.pf_ms += chunk_pf_ms;
                        if !used_owned_pf && super::dflash::is_active() {
                            let cs = self.rt.stream.raw().cast();
                            let df_key = match slot_id {
                                None => std::ptr::dangling_mut::<std::ffi::c_void>(),
                                Some(idx) => (idx + 2) as *mut std::ffi::c_void,
                            };
                            if let Err(e) = unsafe {
                                super::dflash::prefill(
                                    df_key,
                                    chunk.len() as i64,
                                    i64::from(pos),
                                    bslot.prompt.len() as i64,
                                    cs,
                                )
                            } {
                                eprintln!("talus-qwen4exp: dflash::prefill warn: {e}");
                            }
                        }
                        match slot_id {
                            None => self.rt.main_lane.live_ids.extend_from_slice(&chunk),
                            Some(idx) => {
                                self.rt.batch_lanes[idx].live_ids.extend_from_slice(&chunk)
                            }
                        }
                        self.rt.sync_lane_ple_prev_from_live_ids(slot_id);
                        bslot.prompt_pos = end;
                        bslot.pos += chunk.len() as i32;
                        bslot.last_tok = pred;
                        Self::emit_prefill_progress(bslot, out)?;
                        if !bslot.is_prefilling() {
                            bslot.prefill_done_at = Some(std::time::Instant::now());
                            let want_ckpt = bslot.pic_rows.is_none()
                                && bslot.prompt.len() >= 16
                                && bslot.prompt.len() > bslot.reused_tokens + 16;
                            // Prompt finished: sample first token if non-greedy/biased/penalized/grammar.
                            let need_host = !bslot.samp.is_greedy()
                                || bslot.samp.has_penalties(&bslot.recent)
                                || !bslot.bias.is_empty()
                                || bslot.grammar_matcher.is_some();
                            if let Some(ref m) = bslot.grammar_matcher {
                                match self.rt.sample_from_head_logits_row_grammar(
                                    0,
                                    &bslot.samp,
                                    &bslot.recent,
                                    &mut bslot.rng,
                                    &bslot.bias,
                                    m,
                                    &mut self.grammar_scratch,
                                ) {
                                    Ok(Some(t)) => bslot.last_tok = t,
                                    Ok(None) => bslot.last_tok = 248_046,
                                    Err(e) => {
                                        Self::emit_prefill_err(
                                            bslot.from_bprefill,
                                            slot_id,
                                            &e,
                                            out,
                                        )?;
                                        bslot.clear();
                                        return Ok(());
                                    }
                                }
                            } else if need_host {
                                let use_gpu_samp = !bslot.samp.is_greedy()
                                    && !bslot.samp.has_penalties(&bslot.recent)
                                    && bslot.bias.is_empty()
                                    && self.rt.p3.is_some();
                                let sres = if use_gpu_samp {
                                    self.rt
                                        .sample_head_logits_gpu_one(&bslot.samp, bslot.pos as u64)
                                } else {
                                    self.rt.sample_from_head_logits(
                                        &bslot.samp,
                                        &bslot.recent,
                                        &mut bslot.rng,
                                        &bslot.bias,
                                    )
                                };
                                match sres {
                                    Ok(t) => bslot.last_tok = t,
                                    Err(e) => {
                                        Self::emit_prefill_err(
                                            bslot.from_bprefill,
                                            slot_id,
                                            &e,
                                            out,
                                        )?;
                                        bslot.clear();
                                        return Ok(());
                                    }
                                }
                            }
                            let prompt_ms = bslot
                                .prefill_done_at
                                .unwrap_or_else(std::time::Instant::now)
                                .saturating_duration_since(bslot.t0)
                                .as_secs_f64()
                                * 1000.0;
                            let prompt_total = bslot.prompt.len();
                            let cache_n = bslot.reused_tokens.min(prompt_total);
                            let prompt_new = prompt_total.saturating_sub(cache_n);
                            if bslot.max_new == 0 {
                                match slot_id {
                                    None => Self::emit_done(
                                        bslot,
                                        talus_sched::FinishReason::Length,
                                        out,
                                    )?,
                                    Some(s) if bslot.from_bprefill => {
                                        talus_sched::write_bpdone_line(
                                            out,
                                            s,
                                            &talus_sched::BatchPrefillDoneStats {
                                                prompt_tokens: prompt_total,
                                                prefill_ms: prompt_ms,
                                                decode_ms: 0.0,
                                                finish: talus_sched::FinishReason::Length,
                                                reuse: cache_n,
                                                fresh: prompt_new,
                                            },
                                        )?;
                                        talus_sched::write_bpadmit_line(out, s, false)?;
                                    }
                                    Some(s) => {
                                        talus_sched::write_done_line(
                                            out,
                                            &talus_sched::DoneStats {
                                                produced: 0,
                                                prompt_tokens: prompt_total,
                                                prompt_ms,
                                                decode_ms: 0.0,
                                                finish: talus_sched::FinishReason::Length.as_str(),
                                                accepted: 0,
                                                offered: 0,
                                                reuse: cache_n,
                                                fresh: prompt_new as i64,
                                            },
                                        )?;
                                        talus_sched::write_badm_line(out, s, false)?;
                                    }
                                }
                                if want_ckpt {
                                    if let Err(e) =
                                        self.rt.save_lane_checkpoint_with_pred(slot_id, Some(pred))
                                    {
                                        eprintln!("talus-qwen4exp: save_lane_checkpoint warn: {e}");
                                    }
                                }
                                bslot.clear();
                                self.rt.touch_lane(slot_id);
                                return Ok(());
                            }
                            let tok = bslot.last_tok;
                            if let Some(ref mut m) = bslot.grammar_matcher {
                                m.advance(tok as u32);
                            }
                            bslot.produced += 1;
                            bslot.first_emitted = true;
                            bslot.recent.push(tok);
                            bslot.lookup.push(tok);
                            bslot.copy_proposer.push(tok);
                            let finished_now = bslot.produced >= bslot.max_new || bslot.is_eos(tok);
                            let reason = if bslot.is_eos(tok) {
                                talus_sched::FinishReason::Stop
                            } else {
                                talus_sched::FinishReason::Length
                            };
                            let cont = !finished_now;
                            match slot_id {
                                None => {
                                    talus_sched::write_token_line(out, tok)?;
                                    if finished_now {
                                        Self::emit_done(bslot, reason, out)?;
                                    }
                                }
                                Some(s) if bslot.from_bprefill => {
                                    talus_sched::write_bpt_line(out, s, tok)?;
                                    talus_sched::write_bpdone_line(
                                        out,
                                        s,
                                        &talus_sched::BatchPrefillDoneStats {
                                            prompt_tokens: prompt_total,
                                            prefill_ms: prompt_ms,
                                            decode_ms: 0.0,
                                            finish: reason,
                                            reuse: cache_n,
                                            fresh: prompt_new,
                                        },
                                    )?;
                                    talus_sched::write_bpadmit_line(out, s, cont)?;
                                }
                                Some(s) => {
                                    talus_sched::write_token_line(out, tok)?;
                                    talus_sched::write_done_line(
                                        out,
                                        &talus_sched::DoneStats {
                                            produced: 1,
                                            prompt_tokens: prompt_total,
                                            prompt_ms,
                                            decode_ms: 0.0,
                                            finish: reason.as_str(),
                                            accepted: 0,
                                            offered: 0,
                                            reuse: cache_n,
                                            fresh: prompt_new as i64,
                                        },
                                    )?;
                                    talus_sched::write_badm_line(out, s, cont)?;
                                }
                            }
                            // Save an in-RAM checkpoint AFTER emitting token 0 so D2H checkpoint copy
                            // does not stall TTFT (lane state is identical before decode step 1).
                            if want_ckpt {
                                if let Err(e) =
                                    self.rt.save_lane_checkpoint_with_pred(slot_id, Some(pred))
                                {
                                    eprintln!("talus-qwen4exp: save_lane_checkpoint warn: {e}");
                                }
                            }
                            if finished_now {
                                bslot.clear();
                                self.rt.touch_lane(slot_id);
                            } else {
                                let is_solo_slot = slot_id.is_none() || active_decoders_before == 0;
                                let sampled = !bslot.samp.is_greedy();
                                let stop_toks = bslot.samp.stop_tokens.clone();
                                let ignore_eos = bslot.ignore_eos;
                                let copy_cap = ((max_t - 1).max(0) as usize)
                                    .min((bslot.max_new - bslot.produced).max(0) as usize)
                                    as i32;
                                let planned_copy =
                                    bslot.copy_proposer.plan_next(copy_cap, sampled, |t| {
                                        !ignore_eos
                                            && (t == 248_044
                                                || t == 248_046
                                                || stop_toks.contains(&t))
                                    });
                                if super::dflash::is_active()
                                    && spec_k > 0
                                    && is_solo_slot
                                    && bslot.grammar_matcher.is_none()
                                {
                                    let df_key = match slot_id {
                                        None => std::ptr::dangling_mut::<std::ffi::c_void>(),
                                        Some(idx) => (idx + 2) as *mut std::ffi::c_void,
                                    };
                                    super::dflash::note_solo_mtp(df_key);
                                    let tau = if bslot.samp.is_greedy() {
                                        0.0
                                    } else {
                                        bslot.samp.temp.max(0.0)
                                    };
                                    unsafe {
                                        super::dflash::set_sampling(
                                            df_key,
                                            tau,
                                            bslot.rng.next_u64() as u32,
                                        );
                                    }
                                    let df_max = (super::dflash::solo_max_drafts() as usize)
                                        .max(spec_k)
                                        .min((max_t - 1).max(1) as usize)
                                        .min(15);
                                    let k_want = if planned_copy {
                                        1
                                    } else {
                                        df_max.min((bslot.max_new - bslot.produced).max(0) as usize)
                                            as i32
                                    };
                                    if k_want > 0 {
                                        let mut df_out = [0i32; 16];
                                        let mut df_hq =
                                            [0i32; 16 * super::verify_mtp::K_SPEC_Q_STRIDE];
                                        let out_hq_ptr = if sampled {
                                            df_hq.as_mut_ptr()
                                        } else {
                                            std::ptr::null_mut()
                                        };
                                        let min_p = self.rt.plan.opts.spec_min_p as f32;
                                        let cs = self.rt.stream.raw().cast();
                                        match unsafe {
                                            super::dflash::draft_solo_after_prefill(
                                                df_key,
                                                i64::from(bslot.pos),
                                                tok,
                                                k_want,
                                                min_p,
                                                &mut df_out,
                                                None,
                                                out_hq_ptr,
                                                cs,
                                            )
                                        } {
                                            Ok(Some(nd)) => {
                                                if !planned_copy && nd > 0 {
                                                    bslot.pending_drafts.clear();
                                                    bslot
                                                        .pending_drafts
                                                        .extend_from_slice(&df_out[..nd as usize]);
                                                    bslot.pending_draft_hq.clear();
                                                    if sampled {
                                                        bslot.pending_draft_hq.extend_from_slice(
                                                        &df_hq[..(nd as usize)
                                                            * super::verify_mtp::K_SPEC_Q_STRIDE],
                                                    );
                                                    }
                                                }
                                                if is_solo_slot && bslot.pic_rows.is_none() {
                                                    unsafe {
                                                        super::dflash::exact_ring_save(
                                                            prompt_total as i64,
                                                        );
                                                    }
                                                }
                                            }
                                            Err(e) => {
                                                eprintln!(
                                                "talus-qwen4exp: dflash::draft_solo_after_prefill warn: {e}"
                                            );
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        Self::emit_prefill_err(bslot.from_bprefill, slot_id, &e, out)?;
                        bslot.clear();
                    }
                }
                return Ok(());
            }

            Self::step_single_slot_decode(&mut self.batch, self.rt, slot_id, max_t, out)
        })();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let kind = self.batch.last_quantum;
        self.batch.finish_quantum(kind, elapsed_ms);
        res
    }

    fn evict_idle(
        &mut self,
        now: std::time::Instant,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        let idle_s = self.rt.plan.opts.kv_idle_evict_s;
        if idle_s <= 0 || !self.rt.objects.kv_pool.active() {
            return Ok(());
        }
        let ttl = std::time::Duration::from_secs(idle_s as u64);
        // Check main lane (lane 0). Never evict a lane with an active in-flight request.
        if !self.batch.main_slot.active
            && !self.rt.main_lane.pinned
            && self.rt.objects.kv_pool.lane_held_cells(0) > 0
            && now.saturating_duration_since(self.rt.main_lane.last_active) >= ttl
        {
            if self.rt.objects.kv_pool.shrink_lane(0, 0).is_ok() {
                let _ = self.rt.reset_main_session();
            }
        }
        // Check batch slot lanes (lanes 1..=n_batch). Never evict an active slot.
        let n_batch = self.rt.batch_lanes.len();
        for idx in 0..n_batch {
            let lane_idx = idx + 1;
            let active = self.batch.slots.get(idx).is_some_and(|s| s.active);
            if !active
                && !self.rt.batch_lanes[idx].pinned
                && self.rt.objects.kv_pool.lane_held_cells(lane_idx) > 0
                && now.saturating_duration_since(self.rt.batch_lanes[idx].last_active) >= ttl
            {
                if self.rt.objects.kv_pool.shrink_lane(lane_idx, 0).is_ok() {
                    let _ = self.rt.reset_slot(idx);
                    talus_sched::write_bevict_line(out, idx)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4exp::cli_opts::{Q4CliOptions, RopeScalingConfig};
    use crate::qwen4exp::conv_state::file::{
        session_file_read, session_file_write, SessionFileIdentity, SessionReadLimits,
        SessionStatus, SessionWriteOptions,
    };
    use crate::qwen4exp::conv_state::{Checkpoint, SavedConversation};
    use crate::qwen4exp::skeleton::Qwen4ExpModelConfig;

    #[test]
    fn estimates_standalone_boot_bytes_without_gpu() {
        let mut opts = Q4CliOptions::default();
        opts.max_context = 8192;
        opts.batch = 2;
        let plan = Q4EnginePlan {
            opts,
            model_cfg: Qwen4ExpModelConfig::q4_lite(),
            rope_cfg: RopeScalingConfig::default(),
            memory_limit_bytes: 0,
            pack_index: None,
            native_experts: None,
        };
        let sizes = StandaloneSpecSizes::default();
        let total = estimate_boot_bytes(&plan, &sizes);
        assert!(total > (1 << 20));
        let err = StandaloneRuntime::boot_checked(DeviceId(0), plan, sizes, total - 1)
            .err()
            .expect("boot_checked must refuse when available < estimate");
        assert!(err.contains("exceeds available"));
    }

    #[test]
    fn layer_ordinals_match_q4_lite_topology() {
        let cfg = Qwen4ExpModelConfig::q4_lite();
        let (gdn, qsa) = layer_ordinals_for(&cfg);
        assert_eq!(gdn.len(), cfg.n_layers as usize);
        assert_eq!(qsa.len(), cfg.n_layers as usize);
        assert_eq!(gdn.iter().filter(|&&i| i >= 0).count(), 30);
        assert_eq!(qsa.iter().filter(|&&i| i >= 0).count(), 10);
    }

    #[test]
    fn mem_line_carries_every_bucket_the_server_prices() {
        // The key set and units are the contract with talus-server's footprint_json:
        // every bucket it names from the MEM line must ride here, `*_mib` in MiB and
        // the rest in bytes.  A key drifting away silently sinks that category into
        // `other` - exactly the accounting loss the C++ -> Rust port introduced.
        let line = mem_line_text(&MemLineFigures {
            weights: 16 << 30,
            expert_cache: 2 << 30,
            mtp: 3 << 20,
            dflash: 5 << 20,
            kv: 7 << 20,
            slots: 11 << 20,
            fp_mib: 40_000,
            file_bytes: 13 << 20,
            gtt_mib: 17 << 10,
            anon_mib: 19 << 10,
        });
        let mut keys = line
            .strip_prefix("MEM ")
            .expect("a MEM line")
            .split_whitespace()
            .map(|kv| kv.split_once('=').expect("k=v"))
            .collect::<Vec<_>>();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec![
                ("anon_mib", "19456"),
                ("dflash", "5242880"),
                ("expert_cache", "2147483648"),
                ("file_bytes", "13631488"),
                ("fp_mib", "40000"),
                ("gtt_mib", "17408"),
                ("kv", "7340032"),
                ("mtp", "3145728"),
                ("slots", "11534336"),
                ("weights", "17179869184"),
            ]
        );
    }

    #[test]
    fn lane_state_prefix_reuse_and_isolation() {
        let mut main = StandaloneLaneState::default();
        let mut slot0 = StandaloneLaneState::default();
        let mut slot1 = StandaloneLaneState::default();

        // Simulate restored state on main lane.
        main.live_ids = vec![10, 20, 30];
        main.ple_prev = [20, 30];
        main.ple_token = 30;

        // Extending prompt reuses prefix without reset; diverging prompt triggers reset.
        assert_eq!(main.reusable_prefix(&[10, 20, 30, 40, 50]), Some(3));
        assert_eq!(main.reusable_prefix(&[10, 20, 30]), Some(3));
        assert_eq!(main.reusable_prefix(&[10, 99, 30, 40]), None);
        assert_eq!(main.reusable_prefix(&[10, 20]), None);

        // Interleaved batch slots maintain independent PLE and live histories.
        slot0.live_ids = vec![100, 101];
        slot0.ple_prev = [100, 101];
        slot0.ple_token = 101;
        slot1.live_ids = vec![200, 201, 202];
        slot1.ple_prev = [201, 202];
        slot1.ple_token = 202;

        slot0.clear();
        assert!(slot0.live_ids.is_empty());
        assert_eq!(slot0.ple_prev, [-1, -1]);
        assert_eq!(main.live_ids, vec![10, 20, 30]);
        assert_eq!(main.ple_prev, [20, 30]);
        assert_eq!(slot1.live_ids, vec![200, 201, 202]);
        assert_eq!(slot1.ple_prev, [201, 202]);
    }

    #[test]
    fn strsess_v1_container_roundtrip_and_restore_continuation() {
        let cfg = Qwen4ExpModelConfig::q4_lite();
        let geom = [
            cfg.n_embd,
            cfg.n_layers,
            cfg.qsa_interval,
            cfg.ssm_state_size,
            cfg.ssm_k_heads,
            cfg.ssm_v_heads,
            cfg.ssm_d_conv,
            cfg.ssm_conv_channels,
            cfg.ssm_value_dim,
            cfg.n_head,
            cfg.n_head_kv,
            cfg.head_dim,
            cfg.idx_q_heads,
            cfg.idx_key_dim,
            cfg.hc,
            cfg.hc_lr,
            cfg.n_expert,
            cfg.n_ff,
        ];
        let saved = SavedConversation {
            geometry: geom,
            layer_lo: 0,
            layer_hi: cfg.n_layers,
            live: Checkpoint {
                ids: vec![1, 2, 3, 4],
                gdn: vec![0xAA; 64],
                ple: vec![0xBB; 32],
                tails: vec![0xCC; 16],
                dead: vec![0xDD; 8],
                block_pos: vec![0xEE; 8],
                ..Default::default()
            },
            checkpoints: Vec::new(),
            kv: Vec::new(),
            cvec: false,
        };
        let id = SessionFileIdentity {
            model: 0x1234_5678_9ABC_DEF0,
            config: 0x0FED_CBA9_8765_4321,
        };
        let path = format!(
            "/tmp/opencode/test_strsess_phase1_{}.bin",
            std::process::id()
        );
        let mut st = SessionStatus::default();
        let written = session_file_write(
            &path,
            &saved,
            None,
            &id,
            SessionWriteOptions::default(),
            &mut st,
        )
        .expect("STRSESS write must succeed");
        assert!(written > 16);

        // Verify exact STRSESS\x01 magic and STRSEND\x01 trailer on disk.
        let raw = std::fs::read(&path).expect("read written session file");
        assert_eq!(&raw[..8], b"STRSESS\x01");
        assert_eq!(&raw[raw.len() - 8..], b"STRSEND\x01");

        // Read back with matching limits and verify restore-then-continue prefix.
        let mut lim = SessionReadLimits {
            max_tokens: 1024,
            max_checkpoints: 16,
            max_kv_layers: 16,
            geometry: Some(geom),
            layer_range: Some((0, cfg.n_layers)),
            max_state_bytes: [64, 32, 16, 8, 8],
            max_kv_bytes: Vec::new(),
            max_file_bytes: 1 << 20,
            admit: None,
            progress: None,
        };
        let mut read_st = SessionStatus::default();
        let (loaded, _bytes) = session_file_read(&path, &id, &mut lim, &mut read_st)
            .expect("STRSESS read must succeed");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.live.ids, vec![1, 2, 3, 4]);
        assert_eq!(loaded.live.gdn, vec![0xAA; 64]);
        assert_eq!(loaded.live.ple, vec![0xBB; 32]);
        assert_eq!(loaded.live.tails, vec![0xCC; 16]);

        let mut lane = StandaloneLaneState::default();
        lane.live_ids = loaded.live.ids;
        lane.ple_prev = [3, 4];
        lane.ple_token = 4;
        assert_eq!(lane.reusable_prefix(&[1, 2, 3, 4, 5, 6]), Some(4));
    }

    #[test]
    fn lane_graph_kind_separates_lanes_and_modes() {
        let m_post = StandaloneRuntime::lane_graph_kind(None, true);
        let m_nopost = StandaloneRuntime::lane_graph_kind(None, false);
        let s0_post = StandaloneRuntime::lane_graph_kind(Some(0), true);
        let s1_post = StandaloneRuntime::lane_graph_kind(Some(1), true);
        let s0_nopost = StandaloneRuntime::lane_graph_kind(Some(0), false);
        assert_ne!(m_post, m_nopost);
        assert_ne!(m_post, s0_post);
        assert_ne!(s0_post, s1_post);
        assert_ne!(s0_post, s0_nopost);
    }

    #[test]
    fn owned_batch_state_interleaves_slots_and_handles_bstop_byield_bshare() {
        let mut batch = OwnedBatchState::new(3);
        assert!(!batch.has_active());
        let samp = talus_spec::sampling::SampCfg::default();
        batch.slots[0].admit(vec![1, 2, 3], 0, 10, samp.clone(), vec![], false);
        batch.slots[2].admit(vec![4, 5, 6, 7], 0, 10, samp.clone(), vec![], false);
        assert!(batch.has_active());
        assert_eq!(batch.active_count(), 2);

        // Round-robin alternates between slot 0 and slot 2.
        assert_eq!(batch.pick_next_active(), Some(Some(0)));
        assert_eq!(batch.pick_next_active(), Some(Some(2)));
        assert_eq!(batch.pick_next_active(), Some(Some(0)));

        // BStop marks slot 0 for stop without disturbing slot 2.
        batch.stop_slot(0);
        assert!(batch.slots[0].stop_requested);
        assert!(!batch.slots[2].stop_requested);
        batch.slots[0].clear();
        assert_eq!(batch.active_count(), 1);
        assert_eq!(batch.pick_next_active(), Some(Some(2)));

        // BYield advances cursor cleanly.
        batch.yield_cursor();
        assert_eq!(batch.pick_next_active(), Some(Some(2)));

        batch.clear_all();
        assert!(!batch.has_active());
    }

    #[test]
    fn owned_batch_state_interleaves_decode_during_prefill_by_decode_share() {
        let mut batch = OwnedBatchState::new(3);
        let samp = talus_spec::sampling::SampCfg::default();
        // Slot 0 already decoding; slot 1 prefilling.
        batch.slots[0].admit(vec![1, 2, 3], 0, 10, samp.clone(), vec![], false);
        batch.slots[0].prompt_pos = batch.slots[0].prompt.len();
        batch.slots[0].first_emitted = true;
        batch.slots[1].admit(vec![4; 4096], 0, 10, samp, vec![], false);

        assert!(batch.has_active_decoder());
        assert!(batch.has_active_prefiller());
        assert!(!batch.should_interleave_decode(false));

        // At default decode_share = 0.5, a 100 ms prefill chunk buys 100 ms of decode credit.
        batch.finish_quantum(QuantumKind::Prefill, 100.0);
        assert!((batch.interleaver.credit_ms() - 100.0).abs() < 1e-6);
        assert!(batch.should_interleave_decode(false));
        assert_eq!(batch.pick_next_active_decoder(), Some(Some(0)));

        // A 40 ms decode step leaves 60 ms credit; another 60 ms drains it to 0.
        batch.finish_quantum(QuantumKind::Decode, 40.0);
        assert!((batch.interleaver.credit_ms() - 60.0).abs() < 1e-6);
        assert!(batch.should_interleave_decode(false));
        batch.finish_quantum(QuantumKind::Decode, 60.0);
        assert_eq!(batch.interleaver.credit_ms(), 0.0);
        assert!(!batch.should_interleave_decode(false));

        // Large 1274 ms prefill chunk at share = 0.5 earns full 1274 ms credit (no 500 ms clamp).
        batch.finish_quantum(QuantumKind::Prefill, 1274.0);
        assert!((batch.interleaver.credit_ms() - 1274.0).abs() < 1e-6);
        batch.interleaver.clear_credit();

        // Lower share (0.2) gives 0.25x credit.
        batch.interleaver.set_decode_share(0.2);
        batch.finish_quantum(QuantumKind::Prefill, 100.0);
        assert!((batch.interleaver.credit_ms() - 25.0).abs() < 1e-6);

        // Credit is bounded by DEFAULT_MAX_CREDIT_MS.
        batch.interleaver.set_decode_share(1.0);
        batch.finish_quantum(QuantumKind::Prefill, 2000.0);
        assert!((batch.interleaver.credit_ms() - talus_sched::DEFAULT_MAX_CREDIT_MS).abs() < 1e-6);

        // Exact-hit admission preempts decode interleaving immediately.
        batch.slots[2].admit(
            vec![9, 8],
            0,
            10,
            talus_spec::sampling::SampCfg::default(),
            vec![],
            false,
        );
        batch.slots[2].prompt_pos = batch.slots[2].prompt.len();
        batch.slots[2].exact_pred = Some(42);
        assert!(!batch.should_interleave_decode(false));
        batch.slots[2].clear();

        // Fast-admit prefill also preempts decode interleaving.
        assert!(!batch.should_interleave_decode(true));

        // Opt-out (decode_share = 0.0) disables interleaving and clears credit.
        batch.interleaver.set_decode_share(0.0);
        batch.finish_quantum(QuantumKind::Prefill, 100.0);
        assert_eq!(batch.interleaver.credit_ms(), 0.0);
        assert!(!batch.should_interleave_decode(false));
    }

    #[test]
    fn bprefill_cancel_and_err_helpers_emit_bp_protocol() {
        let mut slot = OwnedBSlot::inactive(Some(2));
        let samp = talus_spec::sampling::SampCfg::default();
        slot.admit(vec![1, 2, 3, 4], 1, 10, samp, vec![], false);
        slot.from_bprefill = true;

        let mut buf = Vec::new();
        StandaloneServeAdapter::emit_prefill_cancel(&slot, &mut buf).unwrap();
        let text = String::from_utf8(buf).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(
            lines[0].starts_with("BPDONE 2 4 ") && lines[0].ends_with(" 0.0 cancel 1 3"),
            "unexpected BPDONE line: {}",
            lines[0]
        );
        assert_eq!(lines[0].split_whitespace().count(), 8);
        assert_eq!(lines[1], "BPADMIT 2 0");

        let mut err_buf = Vec::new();
        StandaloneServeAdapter::emit_prefill_err(true, Some(2), "boom", &mut err_buf).unwrap();
        assert_eq!(String::from_utf8(err_buf).unwrap(), "BPERR 2 boom\n");

        // After first_emitted, cancel falls back to BDONE with canonical `cancel` reason.
        slot.first_emitted = true;
        let mut post_buf = Vec::new();
        StandaloneServeAdapter::emit_prefill_cancel(&slot, &mut post_buf).unwrap();
        assert!(String::from_utf8(post_buf)
            .unwrap()
            .starts_with("BDONE 2 0 cancel "));
        // Non-bprefill error still emits BERR.
        let mut berr_buf = Vec::new();
        StandaloneServeAdapter::emit_prefill_err(false, Some(2), "boom", &mut berr_buf).unwrap();
        assert_eq!(String::from_utf8(berr_buf).unwrap(), "BERR 2 boom\n");
    }

    #[test]
    fn emit_prefill_progress_formats_pp_and_bpp() {
        let samp = talus_spec::sampling::SampCfg::default();

        // The BPREFILL admission census precedes every BPP: the server
        // subtracts it from BPP's cumulative `done`, so a checkpoint restore
        // never reads as freshly consumed tokens (an inflated live rate, and
        // an ETA derived from it, collapsing to zero mid-prompt).
        let mut rbuf = Vec::new();
        StandaloneServeAdapter::emit_bprefill_resume(2, 18_432, &mut rbuf).unwrap();
        assert_eq!(String::from_utf8(rbuf).unwrap(), "BPRESUME 2 18432\n");

        // Batch BPREFILL slot emits cumulative done (`BPP <slot> <done> <total> <ms> <tps>`).
        let mut bslot = OwnedBSlot::inactive(Some(2));
        bslot.admit(vec![1; 100], 20, 10, samp.clone(), vec![], false);
        bslot.from_bprefill = true;
        bslot.prompt_pos = 60;
        let mut buf = Vec::new();
        StandaloneServeAdapter::emit_prefill_progress(&bslot, &mut buf).unwrap();
        let line = String::from_utf8(buf).unwrap();
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(parts[0], "BPP");
        assert_eq!(parts[1], "2");
        assert_eq!(parts[2], "60");
        assert_eq!(parts[3], "100");
        assert_eq!(parts.len(), 6);

        // Main / non-BPREFILL lane emits new tokens read (`PP <new_done> <total> <ms> <tps>`).
        let mut main_slot = OwnedBSlot::inactive(None);
        main_slot.admit(vec![1; 100], 20, 10, samp, vec![], false);
        main_slot.prompt_pos = 60;
        let mut mbuf = Vec::new();
        StandaloneServeAdapter::emit_prefill_progress(&main_slot, &mut mbuf).unwrap();
        let mline = String::from_utf8(mbuf).unwrap();
        let mparts: Vec<&str> = mline.split_whitespace().collect();
        assert_eq!(mparts[0], "PP");
        assert_eq!(mparts[1], "40");
        assert_eq!(mparts[2], "100");
        assert_eq!(mparts.len(), 5);
    }

    #[test]
    fn speculative_prompt_lookup_proposes_and_verifies_window() {
        let mut slot = OwnedBSlot::inactive(None);
        let samp = talus_spec::sampling::SampCfg {
            temp: 0.0,
            ..Default::default()
        };
        // Repeating n-gram pattern: [10, 20, 30, 40, 50, 60, 10, 20, 30]
        slot.admit(
            vec![10, 20, 30, 40, 50, 60, 10, 20, 30],
            0,
            16,
            samp,
            vec![],
            false,
        );
        let mut buf = [0i32; 4];
        let n = slot.lookup.draft(3, &mut buf[..3], 3);
        assert_eq!(n, 3);
        assert_eq!(&buf[..3], &[40, 50, 60]);
    }

    #[test]
    fn done_and_bdone_wire_lines_match_server_field_order() {
        let mut main = OwnedBSlot::inactive(None);
        main.prompt = vec![1; 100];
        main.reused_tokens = 80;
        main.produced = 16;
        main.drafts_offered = 10;
        main.drafts_accepted = 7;
        let done = StandaloneServeAdapter::format_done_line(
            &main,
            talus_sched::FinishReason::Stop,
            12.5,
            45.0,
        );
        assert_eq!(done, "DONE 16 100 12.5 45.0 stop 7 10 80 0 0 0 0 0.0 20 0");

        let mut bslot = OwnedBSlot::inactive(Some(2));
        bslot.produced = 12;
        bslot.drafts_offered = 8;
        bslot.drafts_accepted = 5;
        let bdone = StandaloneServeAdapter::format_done_line(
            &bslot,
            talus_sched::FinishReason::Length,
            10.0,
            33.2,
        );
        assert_eq!(bdone, "BDONE 2 12 length 33.2 5 8");
    }

    #[test]
    fn parse_logit_bias_text_handles_valid_and_malformed_entries() {
        let bias = parse_logit_bias_text(Some("42:1.5, 99:-2.25, bad, 7:nan, 10:0.5"));
        assert_eq!(bias, vec![(42, 1.5), (99, -2.25), (10, 0.5)]);
        assert!(parse_logit_bias_text(None).is_empty());
    }
}
