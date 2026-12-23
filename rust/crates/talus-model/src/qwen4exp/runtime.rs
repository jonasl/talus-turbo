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
            plan_i32: 1024,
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
    pub fn stage_single_token(&mut self, token: i32, pos: i32, idx_top_k: i64, idx_block: i64) {
        self.m_tok.as_mut_slice()[0] = token;
        let n_kv = i64::from(pos) + 1;
        let n_bid = n_kv / idx_block.max(1);
        let width = super::session::qsa_selection_width(n_kv, idx_top_k, idx_block);
        let step = self.m_step.as_mut_slice();
        step[0] = pos;
        step[1] = n_kv as i32;
        step[2] = n_bid as i32;
        step[3] = width as i32;
        for p in self.m_pos.as_mut_slice().iter_mut() {
            *p = pos;
        }
        self.m_out.as_mut_slice()[0] = -1;
        self.m_nf.as_mut_slice()[0] = 0;
        self.m_plan_err.as_mut_slice()[0] = 0;
    }

    /// Stage `tokens.len()` tokens at consecutive positions `pos0..pos0 + t` into mapped I/O buffers
    /// for a multi-token verify/decode window (`t = 1..=max_t`).
    pub fn stage_window_tokens(
        &mut self,
        tokens: &[i32],
        pos0: i32,
        pos_stride: usize,
        idx_top_k: i64,
        idx_block: i64,
    ) {
        let t = tokens.len();
        let tok_s = self.m_tok.as_mut_slice();
        let step_s = self.m_step.as_mut_slice();
        let pos_s = self.m_pos.as_mut_slice();
        let out_s = self.m_out.as_mut_slice();
        for (i, &tok) in tokens.iter().enumerate() {
            let pos = pos0 + i as i32;
            tok_s[i] = tok;
            let n_kv = i64::from(pos) + 1;
            let n_bid = n_kv / idx_block.max(1);
            let width = super::session::qsa_selection_width(n_kv, idx_top_k, idx_block);
            let base = i * super::session::K_STEP_COUNT;
            step_s[base] = pos;
            step_s[base + 1] = n_kv as i32;
            step_s[base + 2] = n_bid as i32;
            step_s[base + 3] = width as i32;
            let pbase = i * pos_stride;
            if pbase + pos_stride <= pos_s.len() {
                pos_s[pbase..pbase + pos_stride].fill(pos);
            }
            out_s[i] = -1;
        }
        let _ = t;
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
    }

    /// Find an exact-match checkpoint with a cached greedy first token.
    pub fn exact_checkpoint_index(&self, prompt: &[i64]) -> Option<(usize, i32)> {
        for (i, ckpt) in self.checkpoints.iter().enumerate() {
            if ckpt.ids.len() != prompt.len() || ckpt.ids.is_empty() {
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

    /// Find the longest in-RAM checkpoint whose `ids` are a strict prefix of `prompt`.
    pub fn best_checkpoint_index(&self, prompt: &[i64]) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (i, ckpt) in self.checkpoints.iter().enumerate() {
            let n = ckpt.ids.len();
            if n == 0 || n >= prompt.len() {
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
        })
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
            return Err("standalone commit: missing tk_qwen4exp_p3_gdn_commit_layers_raw".into());
        }
        let f_commit: FnGdnCommitLayers = unsafe { std::mem::transmute_copy(&sym) };
        let c = &self.plan.model_cfg;
        let gdn_floats = super::session::gdn_state_floats(c) as i64;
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
        self.sync_stream()
    }

    /// Hybrid/offloaded expert miss servicing: ensures every expert ID in `ids` for `layer` is
    /// resident in `objects.expert_cache`, streaming any missing blobs from `objects.file_source`
    /// into round-robin cache slots and updating `d_res` on device.
    pub fn ensure_experts_for_layer(&mut self, layer: i64, ids: &[i32]) -> Result<usize, String> {
        let n_expert = self.plan.model_cfg.n_expert;
        let Some(cache) = self.objects.expert_cache.as_mut() else {
            return Err("standalone hybrid: expert_cache not allocated".into());
        };
        let Some(src) = self.objects.file_source.as_ref() else {
            return Err("standalone hybrid: file_source not open".into());
        };
        let total_slots = cache.slots.max(0) as usize;
        if total_slots == 0 {
            return Err("standalone hybrid: expert_cache has 0 slots".into());
        }
        let blob_bytes = self
            .plan
            .native_experts
            .as_ref()
            .and_then(|l| l.rows.get(layer as usize).map(|r| r.blob_bytes))
            .unwrap_or(cache.blob.max(0) as u64) as usize;
        let mut misses = 0usize;
        let cs = self.stream.raw();
        for &e in ids {
            if e < 0 || i64::from(e) >= n_expert {
                continue;
            }
            let flat = (layer * n_expert + i64::from(e)) as usize;
            if flat < cache.residency.len() && cache.residency[flat] >= 0 {
                continue;
            }
            let host_blob = src.blob(layer, i64::from(e));
            if host_blob.is_null() {
                return Err(format!(
                    "standalone hybrid: missing blob for layer {layer} expert {e}"
                ));
            }
            let victim_slot = (flat + misses) % total_slots;
            // Evict previous occupant of `victim_slot`, if any.
            for entry in cache.residency.iter_mut() {
                if *entry == victim_slot as i32 {
                    *entry = -1;
                }
            }
            let dst_off = cache
                .off
                .get(victim_slot)
                .copied()
                .unwrap_or((victim_slot as u64) * (cache.blob.max(0) as u64));
            let dst_ptr = unsafe { cache.base.add(dst_off as usize) };
            let rc = unsafe {
                hip_sys::hipMemcpyAsync(
                    dst_ptr.cast(),
                    host_blob.cast(),
                    blob_bytes,
                    hip_sys::hipMemcpyHostToDevice,
                    cs,
                )
            };
            if rc != hip_sys::hipSuccess {
                return Err(format!(
                    "standalone hybrid: H2D upload layer {layer} expert {e} failed ({rc:?})"
                ));
            }
            if flat < cache.residency.len() {
                cache.residency[flat] = victim_slot as i32;
            }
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
        let pos_stride = (self.plan.model_cfg.n_head
            + self.plan.model_cfg.n_head_kv
            + self.plan.model_cfg.idx_q_heads)
            .max(1) as usize;
        let sc = super::session::K_STEP_COUNT;
        let mt = self.window_io.m_tok.as_mut_slice();
        let ms = self.window_io.m_step.as_mut_slice();
        let mp = self.window_io.m_pos.as_mut_slice();
        for (i, (&tok, &pos)) in tokens.iter().zip(positions.iter()).enumerate() {
            mt[i] = tok;
            let n_kv = pos + 1;
            let n_bid = n_kv / self.plan.model_cfg.idx_block.max(1) as i32;
            let width = super::session::qsa_selection_width(
                i64::from(n_kv),
                self.plan.model_cfg.idx_top_k,
                self.plan.model_cfg.idx_block,
            ) as i32;
            ms[i * sc] = pos;
            ms[i * sc + 1] = n_kv;
            ms[i * sc + 2] = n_bid;
            ms[i * sc + 3] = width;
            for j in 0..pos_stride {
                mp[i * pos_stride + j] = pos;
            }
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
        let pos_stride = (self.plan.model_cfg.n_head
            + self.plan.model_cfg.n_head_kv
            + self.plan.model_cfg.idx_q_heads)
            .max(1) as usize;
        let sc = super::session::K_STEP_COUNT;
        let mt = self.window_io.m_tok.as_mut_slice();
        let ms = self.window_io.m_step.as_mut_slice();
        let mp = self.window_io.m_pos.as_mut_slice();
        let mut brow_i32 = Vec::with_capacity(total_t);
        let mut row = 0usize;
        for &(s, toks, pos0) in windows {
            for (j, &tok) in toks.iter().enumerate() {
                let pos = pos0 + j as i32;
                mt[row] = tok;
                let n_kv = pos + 1;
                let n_bid = n_kv / self.plan.model_cfg.idx_block.max(1) as i32;
                let width = super::session::qsa_selection_width(
                    i64::from(n_kv),
                    self.plan.model_cfg.idx_top_k,
                    self.plan.model_cfg.idx_block,
                ) as i32;
                ms[row * sc] = pos;
                ms[row * sc + 1] = n_kv;
                ms[row * sc + 2] = n_bid;
                ms[row * sc + 3] = width;
                for h in 0..pos_stride {
                    mp[row * pos_stride + h] = pos;
                }
                brow_i32.push(s as i32);
                row += 1;
            }
        }
        let use_graph = std::env::var("TALUS_FN_NO_GRAPH").ok().as_deref() != Some("1")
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
            }
        }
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
        super::dflash::note_ver_run(r_base);
        Ok((self.window_io.m_out.as_slice()[..total_t].to_vec(), r_base))
    }

    /// Commit `n_keep` accepted tokens across 1..=8 batch slots in ONE batched launch (2 GPU kernels
    /// total instead of `2 * n_slots` sequential launches), then restore each slot's `ple_hist`.
    pub fn commit_batch_slots(
        &mut self,
        items: &[(usize, usize, i32)],
        max_t: i32,
    ) -> Result<(), String> {
        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 || items.len() > 8 {
            for &(slot, row0, n_keep) in items {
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
            for &(slot, row0, n_keep) in items {
                self.commit_batch_slot(slot, row0, n_keep, max_t)?;
            }
            return Ok(());
        };
        let va =
            self.objects.verifier_arena.as_ref().ok_or_else(|| {
                "standalone batch commit: verifier_arena not allocated".to_string()
            })?;
        let mc = &self.plan.model_cfg;
        let ch = mc.ssm_conv_channels as usize;
        let hv = mc.ssm_v_heads as usize;
        let hk = mc.ssm_k_heads as usize;
        let gdn_floats = super::session::gdn_state_floats(mc) as i64;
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
        for (i, &(slot, row0, n_keep)) in items.iter().enumerate() {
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
        let hist_floats = (super::session::NG_HIST * super::session::NG_HC_DIM) as usize;
        if hist_floats > 0 {
            let snap_base = va.slot(60).cast::<f32>();
            for &(slot, row0, n_keep) in items {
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
        let hs = (super::session::NG_HIST * super::session::NG_HC_DIM) as usize;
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
        let pos_stride = (self.plan.model_cfg.n_head
            + self.plan.model_cfg.n_head_kv
            + self.plan.model_cfg.idx_q_heads)
            .max(1) as usize;
        self.window_io.stage_window_tokens(
            tokens,
            pos0,
            pos_stride,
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
        if !trace && !no_graph && (!run_post || all_res) && self.objects.verifier_arena.is_some() {
            self.window_io.stage_single_token(
                token,
                pos,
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
                let _ = self.ensure_experts_for_layer(l, &routed)?;
                rec.record_post(l, 0)?;
            }
            rec.record_head()?;
            self.sync_stream()?;
            return Ok(self.window_io.m_out.as_slice()[0]);
        }
        self.window_io.stage_single_token(
            token,
            pos,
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
            kv_q4: i32::from(st.kv_q4),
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
            let kv_fmt = if st.kv_hybrid {
                3
            } else if st.kv_q4 {
                2
            } else if st.kv_int8 {
                1
            } else {
                0
            };
            if st.kv_hybrid {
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
            q.kv_q4 = i32::from(st.kv_q4);
            q.kv_hybrid = i32::from(st.kv_hybrid);
            q.kv_rot = i32::from(st.kv_rot);
            q.host_present = 0;
            q.map_ok = 0;
            q.ring_ok = i32::from(
                !st.page_table.is_null()
                    && if st.kv_q4 {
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
                    format!("kv_pool reserve_lane({lane_idx}, {need_cells}) failed during restore"),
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
            let exact = match slot {
                None => self.main_lane.exact_checkpoint_index(prompt),
                Some(idx) => self
                    .batch_lanes
                    .get(idx)
                    .ok_or_else(|| format!("standalone: batch slot {idx} out of range"))?
                    .exact_checkpoint_index(prompt),
            };
            if let Some((ci, pred)) = exact {
                let lay = self.build_p5_layout(slot)?;
                let dev = Self::p5_device_standalone();
                let (ckpt_ids, n) = {
                    let lane = match slot {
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
                                self.stream.raw(),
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
                            let s_raw = self.stream.raw();
                            // Queue all tiny metadata H2D copies asynchronously on `self.stream`
                            // (avoids 41 synchronous `hipStreamSynchronize` calls per slot inside `p5_copy`).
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
                let saved_c = std::mem::take(&mut self.main_lane.checkpoints);
                let saved_p = std::mem::take(&mut self.main_lane.checkpoint_preds);
                self.reset_main_session()?;
                self.main_lane.checkpoints = saved_c;
                self.main_lane.checkpoint_preds = saved_p;
            }
            Some(idx) => {
                let saved_c = std::mem::take(&mut self.batch_lanes[idx].checkpoints);
                let saved_p = std::mem::take(&mut self.batch_lanes[idx].checkpoint_preds);
                self.reset_slot(idx)?;
                self.batch_lanes[idx].checkpoints = saved_c;
                self.batch_lanes[idx].checkpoint_preds = saved_p;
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
                    "standalone kv_pool reserve_lane({lane_idx}, {need_cells}) failed"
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
        let last_tok = *tokens.last().unwrap_or(&-1);
        match slot {
            None => {
                self.objects.main_session.ple_prev = prev;
                self.objects.main_session.ple_token = last_tok;
                self.main_lane.ple_prev = prev;
                self.main_lane.ple_token = last_tok;
            }
            Some(idx) => {
                self.objects.batch_sessions[idx].ple_prev = prev;
                self.objects.batch_sessions[idx].ple_token = last_tok;
                if let Some(lane) = self.batch_lanes.get_mut(idx) {
                    lane.ple_prev = prev;
                    lane.ple_token = last_tok;
                }
            }
        }
        Ok(gathered)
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
        let cache_mib = self
            .objects
            .expert_cache
            .as_ref()
            .map(|c| (c.slots.max(0) as u64).saturating_mul(c.blob.max(0) as u64) >> 20)
            .unwrap_or(0);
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
                        self.vision_encoder = Some(enc);
                    }
                    Err(e) => {
                        eprintln!("talus-qwen4exp: standalone native vision open failed: {e}");
                    }
                }
            }
        }
        let n_batch = self.objects.batch_sessions.len();
        let batch_kv = if n_batch > 0 {
            // Keep `slot_prefill=0` until DFlash2/MTP drafting is wired for `slot_id.is_some()`.
            // `batch_slots={n_batch}` still runs concurrent `BGEN` requests across all batch slots.
            format!(" batch_slots={n_batch} slot_prefill=0")
        } else {
            String::new()
        };
        let (pool_cells, _, _, _, pool_kv_mib) = self.objects.kv_pool.pool_stats(n_batch.max(1));
        let pool_kv = if self.objects.kv_pool.active() {
            let pool_mib = self.objects.kv_pool.virtual_bytes() >> 20;
            format!(" kv_pool_tokens={pool_cells} kv_pool_mib={pool_mib}")
        } else {
            String::new()
        };
        let cache_bytes = self
            .objects
            .expert_cache
            .as_ref()
            .map(|c| (c.slots.max(0) as u64).saturating_mul(c.blob.max(0) as u64))
            .unwrap_or(0);
        let mtp_bytes = self.mtp_arena_bytes();
        let (df_dev, _df_host) = super::dflash::dflash_footprint_bytes();
        let weights_bytes = self
            .objects
            .weights
            .native_dense
            .as_ref()
            .map(|d| d.bytes as u64)
            .unwrap_or(0)
            + self
                .objects
                .weights
                .native_head
                .as_ref()
                .map(|h| h.bytes as u64)
                .unwrap_or(0)
            + self
                .objects
                .weights
                .native_embed
                .as_ref()
                .map(|e| e.bytes as u64)
                .unwrap_or(0);
        let mem_line = format!(
            "MEM weights={weights_bytes} expert_cache={cache_bytes} mtp={mtp_bytes} dflash={df_dev} kv={}",
            pool_kv_mib << 20
        );
        let vis_kv = if self.vision_encoder.is_some() {
            " vision=1 vision_native=1"
        } else if self.plan.opts.vision {
            " vision=1"
        } else {
            ""
        };
        let info_line = format!(
            "INFO logit_bias=1 context={max_ctx} kv={kv_name} expert_slots={cache_slots} expert_cache_mib={cache_mib} spec={max_t} mtp_max={mtp_max} lookup={lookup_on} vram_free_mib={vram_free_mib} cache_evict=1{batch_kv}{pool_kv}{vis_kv} engine=standalone-rust\n{mem_line}"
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
                embed_rows_fn: emb.embed_rows_fn,
            })
        } else {
            None
        };
        unsafe {
            super::dflash::maybe_init_standalone(
                super::dflash::DfP3Ops {
                    g_mmvq: p3.mmvq,
                    g_quantize_q8_1: p3.quantize_q8_1,
                },
                df_model,
            );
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
            kv_q4: i32::from(st.kv_q4),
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
                kv_q4: i32::from(st.kv_q4),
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
        Ok(Some(StandaloneQsa {
            layers,
            kv_append_raw: unsafe { std::mem::transmute_copy(&kv_p) },
            indexer_append_raw: unsafe { std::mem::transmute_copy(&ix_p) },
            block_scores_raw: unsafe { std::mem::transmute_copy(&bs_p) },
            block_topk_raw: unsafe { std::mem::transmute_copy(&bt_p) },
            attn_raw: unsafe { std::mem::transmute_copy(&at_p) },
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
    pub copy_proposer: talus_spec::copy::CopyProposer,
    pub pending_drafts: Vec<i32>,
    pub t0: std::time::Instant,
    pub prefill_done_at: Option<std::time::Instant>,
    pub reused_tokens: usize,
    pub drafts_offered: u64,
    pub drafts_accepted: u64,
    pub exact_pred: Option<i32>,
    pub pic_rows: Option<Vec<f32>>,
    pub pic_row_of: Vec<i64>,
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
            copy_proposer: talus_spec::copy::CopyProposer::new(
                talus_spec::copy::copy_cfg_from_env(),
            ),
            pending_drafts: Vec::new(),
            t0: std::time::Instant::now(),
            prefill_done_at: None,
            reused_tokens: 0,
            drafts_offered: 0,
            drafts_accepted: 0,
            exact_pred: None,
            pic_rows: None,
            pic_row_of: Vec::new(),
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
        self.copy_proposer.sync(&prompt);
        self.copy_proposer.begin_request();
        self.pending_drafts.clear();
        self.prompt = prompt;
        self.samp = samp;
        self.bias = bias;
        self.ignore_eos = ignore_eos;
        self.t0 = std::time::Instant::now();
        self.prefill_done_at = None;
        self.reused_tokens = start_pos;
        self.drafts_offered = 0;
        self.drafts_accepted = 0;
        self.exact_pred = None;
        self.pic_rows = None;
        self.pic_row_of.clear();
    }

    pub fn clear(&mut self) {
        self.active = false;
        self.stop_requested = false;
        self.prompt.clear();
        self.prompt_pos = 0;
        self.produced = 0;
        self.recent.clear();
    }
}

/// Pure-Rust owned cooperative batch scheduler state (`main` + `Vec<OwnedBSlot>`), replacing C++
/// `BatchState` / `BslotFacts` (Phase 4 / Cut 3C).
pub struct OwnedBatchState {
    pub main_slot: OwnedBSlot,
    pub slots: Vec<OwnedBSlot>,
    pub next_cursor: usize,
    pub decode_share: f64,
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
            decode_share: 0.5,
        }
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
}

impl StandaloneServeAdapter<'_> {
    fn emit(out: &mut dyn std::io::Write, line: &str) -> std::io::Result<()> {
        writeln!(out, "{line}")?;
        out.flush()
    }

    fn admit_request(
        &mut self,
        slot: Option<usize>,
        max_new: i64,
        req: &super::cli::ParsedServeGenRequest,
    ) -> Result<usize, String> {
        if req.ids.is_empty() {
            return Err("GEN: prompt must not be empty".into());
        }
        let samp = samp_cfg_from_req(req);
        let bias = parse_logit_bias_text(req.bias_text.as_deref());
        let prompt_i32: Vec<i32> = req.ids.iter().map(|&t| t as i32).collect();
        let is_greedy = samp.is_greedy() && !samp.has_penalties(&prompt_i32) && bias.is_empty();
        let (start_pos, exact_pred) = self
            .rt
            .prepare_lane_for_prompt_exact(slot, &req.ids, is_greedy)?;
        if self.rt.objects.kv_pool.active() {
            let need_cells = (req.ids.len() as i64) + max_new.max(0) + 64;
            let lane_idx = match slot {
                None => 0,
                Some(idx) => idx + 1,
            };
            if !self.rt.objects.kv_pool.reserve_lane(lane_idx, need_cells)? {
                return Err(format!(
                    "kv_pool reserve_lane({lane_idx}, {need_cells}) failed"
                ));
            }
        }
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
        bslot.exact_pred = exact_pred;
        bslot.from_bprefill = false;
        Ok(start_pos)
    }

    fn format_done_line(slot: &OwnedBSlot, reason: &str, prompt_ms: f64, decode_ms: f64) -> String {
        let prompt_total = slot.prompt.len();
        let cache_n = slot.reused_tokens.min(prompt_total);
        let prompt_new = prompt_total.saturating_sub(cache_n);
        // Wire contract (talus-server/src/engine.rs:1322 & batch.rs:739):
        //   DONE  <predicted_n> <prompt_total> <prompt_ms> <decode_ms> <finish> <draft_accepted> <draft_offered> <cache_n> 0 0 0 0 0.0 <prompt_new>
        //   BDONE <slot> <produced> <finish> <decode_ms> <draft_accepted> <draft_offered>
        match slot.slot_id {
            None => format!(
                "DONE {} {} {prompt_ms:.1} {decode_ms:.1} {reason} {} {} {} 0 0 0 0 0.0 {}",
                slot.produced,
                prompt_total,
                slot.drafts_accepted,
                slot.drafts_offered,
                cache_n,
                prompt_new
            ),
            Some(s) => format!(
                "BDONE {s} {} {reason} {decode_ms:.1} {} {}",
                slot.produced, slot.drafts_accepted, slot.drafts_offered
            ),
        }
    }

    fn emit_done(
        slot: &OwnedBSlot,
        reason: &str,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        let now = std::time::Instant::now();
        let pf_end = slot.prefill_done_at.unwrap_or(now);
        let prompt_ms = pf_end.saturating_duration_since(slot.t0).as_secs_f64() * 1000.0;
        let decode_ms = now.saturating_duration_since(pf_end).as_secs_f64() * 1000.0;
        let line = Self::format_done_line(slot, reason, prompt_ms, decode_ms);
        Self::emit(out, &line)
    }

    fn emit_tok(
        slot_id: Option<usize>,
        tok: i32,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        match slot_id {
            None => Self::emit(out, &format!("T {tok}")),
            Some(s) => Self::emit(out, &format!("BT {s} {tok}")),
        }
    }

    fn emit_err(
        slot_id: Option<usize>,
        err: &str,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        match slot_id {
            None => Self::emit(out, &format!("ERR {err}")),
            Some(s) => Self::emit(out, &format!("BERR {s} {err}")),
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
    ) -> Result<Option<(Vec<f32>, Vec<i64>)>, String> {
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
            return Ok(Some((p.rows, p.row_of)));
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
        let (row_of, _mrope, _keys) = place(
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
        Ok(Some((all_rows, row_of)))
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
                        match self.admit_request(None, req.max_new, &req) {
                            Ok(reused) => {
                                if let Some((rows, row_of)) = pic {
                                    self.batch.main_slot.pic_rows = Some(rows);
                                    self.batch.main_slot.pic_row_of = row_of;
                                }
                                if reused > 0 {
                                    Self::emit(out, &format!("REUSE {reused}"))?;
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
                            Self::emit(out, &format!("BERR {slot} vision not enabled (--vision)"))?;
                            return Ok(true);
                        }
                        match parse_serve_gen_line_v(&inner, 0.0, 0.0, self.rt.plan.opts.vision) {
                            Ok(req) => {
                                let pic = match self.decode_geni_pictures(&req, frame.as_deref()) {
                                    Ok(p) => p,
                                    Err(e) => {
                                        Self::emit(out, &format!("BERR {slot} {e}"))?;
                                        return Ok(true);
                                    }
                                };
                                match self.admit_request(Some(slot), max_new, &req) {
                                    Ok(_) => {
                                        if let Some((rows, row_of)) = pic {
                                            if let Some(s) = self.batch.slots.get_mut(slot) {
                                                s.pic_rows = Some(rows);
                                                s.pic_row_of = row_of;
                                            }
                                        }
                                    }
                                    Err(e) => Self::emit(out, &format!("BERR {slot} {e}"))?,
                                }
                            }
                            Err(e) => Self::emit(out, &format!("BERR {slot} {e}"))?,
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
                        match self.admit_request(Some(req.slot), req.gen.max_new.max(1), &req.gen) {
                            Ok(_) => {
                                if let Some(s) = self.batch.slots.get_mut(req.slot) {
                                    s.from_bprefill = true;
                                }
                            }
                            Err(e) => Self::emit(out, &format!("BPERR {} {e}", req.slot))?,
                        }
                    }
                    Err((slot, e)) => match slot {
                        Some(s) if !e.starts_with("BPERR ") => {
                            Self::emit(out, &format!("BPERR {s} {e}"))?
                        }
                        Some(_) => Self::emit(out, &e)?,
                        None if e.starts_with("ERR ") => Self::emit(out, &e)?,
                        None => Self::emit(out, &format!("ERR {e}"))?,
                    },
                }
            }
            SlotCommand::Evict => {
                // On-demand idle-only cache eviction: never cancel active requests or evict pinned lanes.
                if self.batch.has_active()
                    || self.rt.main_lane.pinned
                    || self.rt.batch_lanes.iter().any(|l| l.pinned)
                {
                    Self::emit(out, "EVICT_BUSY")?;
                    return Ok(true);
                }
                let pool_active = self.rt.objects.kv_pool.active();
                if pool_active && self.rt.objects.kv_pool.lane_held_cells(0) > 0 {
                    let _ = self.rt.objects.kv_pool.shrink_lane(0, 0);
                }
                let _ = self.rt.reset_main_session();
                let n_batch = self.rt.batch_lanes.len();
                for idx in 0..n_batch {
                    let lane_idx = idx + 1;
                    let held = pool_active && self.rt.objects.kv_pool.lane_held_cells(lane_idx) > 0;
                    let had_state = held
                        || !self.rt.batch_lanes[idx].live_ids.is_empty()
                        || !self.rt.batch_lanes[idx].checkpoints.is_empty();
                    if held {
                        let _ = self.rt.objects.kv_pool.shrink_lane(lane_idx, 0);
                    }
                    if had_state {
                        let _ = self.rt.reset_slot(idx);
                        Self::emit(out, &format!("BEVICT {idx}"))?;
                    }
                }
                Self::emit(out, "EVICTED")?;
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
                if share.is_finite() {
                    self.batch.decode_share = share.clamp(0.0, 1.0);
                }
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
        let max_t = self.max_t;
        let run_post = self.rt.can_run_moe();
        let all_res = self.rt.all_experts_resident();
        let has_va = self.rt.objects.verifier_arena.is_some();

        // True batched multi-slot decode: when 2+ batch slots are ready to decode (greedy,
        // no prefill/stop/main active), step ALL of them in ONE forward pass so weights are
        // read ONCE for all C slots instead of C separate passes.
        if all_res && run_post && has_va && !self.batch.main_slot.active {
            let any_prefilling = self
                .batch
                .slots
                .iter()
                .any(|s| s.active && (s.is_prefilling() || !s.first_emitted));
            let mut dec_slots: Vec<usize> = Vec::new();
            if !any_prefilling {
                for (idx, s) in self.batch.slots.iter().enumerate() {
                    if s.active
                        && !s.is_prefilling()
                        && !s.stop_requested
                        && s.first_emitted
                        && s.exact_pred.is_none()
                        && s.samp.is_greedy()
                        && !s.samp.has_penalties(&s.recent)
                        && s.bias.is_empty()
                    {
                        dec_slots.push(idx);
                    }
                }
            }
            if dec_slots.len() >= 2 && (dec_slots.len() as i32) <= max_t {
                let use_df_batch = super::dflash::use_for_batch_n(dec_slots.len())
                    && self.rt.plan.opts.spec > 0
                    && std::env::var("TALUS_FN_BATCH_NO_VERIFY").ok().as_deref() != Some("1");
                let use_mtp_batch = !use_df_batch
                    && self.rt.plan.opts.batch_mtp
                    && self.rt.mtp_weights.is_some()
                    && self.rt.mtp_drafter.is_some()
                    && self.rt.plan.opts.spec > 0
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
                        let s = &self.batch.slots[idx];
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
                    match self.rt.forward_batch_slots_verify(&windows, max_t, true) {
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
                            let n_embd = self.rt.plan.model_cfg.n_embd.max(1) as usize;
                            let mut still: Vec<(usize, usize, i32, i32)> = Vec::with_capacity(n_c);
                            let mut commit_items: Vec<(usize, usize, i32)> =
                                Vec::with_capacity(n_c);
                            let mut commit_err: Option<String> = None;
                            for (i, &idx) in dec_slots.iter().enumerate() {
                                let row0 = win_row0[i];
                                let w = &win_bufs[i];
                                let mut keep = 1usize;
                                let mut done_reason: Option<&'static str> = None;
                                {
                                    let s = &self.batch.slots[idx];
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
                                commit_items.push((idx, row0, keep as i32));
                                for j in 0..keep {
                                    self.rt.batch_lanes[idx].live_ids.push(w[j]);
                                }
                                let s = &mut self.batch.slots[idx];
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
                                    Self::emit_done(s, reason, out)?;
                                    s.clear();
                                    if let Some(d) = self.rt.mtp_drafter.as_mut() {
                                        d.reset_slot(idx);
                                    }
                                    self.rt.touch_lane(Some(idx));
                                } else {
                                    still.push((idx, row0, win_pos[i], keep as i32));
                                }
                            }
                            if let Err(e) = self.rt.commit_batch_slots(&commit_items, max_t) {
                                commit_err = Some(e);
                            }
                            if let Some(e) = commit_err {
                                return Err(std::io::Error::other(e));
                            }
                            let tc_ms = if bprof {
                                let _ = self.rt.sync_stream();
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
                                    let min_p = self.rt.plan.opts.spec_min_p as f32;
                                    let mut n_drafts = vec![0i32; ns];
                                    let mut reqs: Vec<super::verify_mtp::TkP4SlotDraftReq> =
                                        Vec::with_capacity(ns);
                                    for (k, &(idx, row0, pos0, keep_i32)) in
                                        still.iter().enumerate()
                                    {
                                        let max_d = next_want.min(
                                            (self.batch.slots[idx].max_new
                                                - self.batch.slots[idx].produced)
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
                                    let cs = self.rt.stream.raw().cast();
                                    match unsafe {
                                        super::dflash::draft_slots_batch(&reqs, n_embd as i64, cs)
                                    } {
                                        Ok(true) => {
                                            for (k, &(idx, _, _, _)) in still.iter().enumerate() {
                                                let nd = (n_drafts[k].max(0) as usize).min(15);
                                                if nd > 0 {
                                                    let s = &mut self.batch.slots[idx];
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
                                    let hc = self.rt.plan.model_cfg.hc.max(1) as usize;
                                    let hcn = hc * n_embd;
                                    let mtp_slots: Vec<(usize, i32, *const f32, i32)> = still
                                        .iter()
                                        .map(|&(idx, row0, pos0, keep_i32)| {
                                            let last_row =
                                                row0 + (keep_i32 as usize).saturating_sub(1);
                                            let anchor = preds[last_row];
                                            let r_ptr = unsafe { r_base.add(last_row * hcn) };
                                            (idx, anchor, r_ptr, pos0 + keep_i32)
                                        })
                                        .collect();
                                    let min_room = still
                                        .iter()
                                        .map(|&(idx, _, _, _)| {
                                            (self.batch.slots[idx].max_new
                                                - self.batch.slots[idx].produced)
                                                .clamp(0, i64::from(next_want))
                                                as usize
                                        })
                                        .min()
                                        .unwrap_or(0);
                                    let mtp_cap = std::env::var("TALUS_MTP_MAX_STEPS")
                                        .ok()
                                        .and_then(|v| v.parse::<usize>().ok())
                                        .unwrap_or(if ns <= 3 { 2 } else { 1 })
                                        .clamp(1, 7);
                                    let n_steps = (next_want as usize).min(min_room).min(mtp_cap);
                                    if n_steps > 0 {
                                        if let (Some(w), Some(d)) = (
                                            self.rt.mtp_weights.as_ref(),
                                            self.rt.mtp_drafter.as_mut(),
                                        ) {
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
                                                        let s = &mut self.batch.slots[idx];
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
                            return Ok(());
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
                    .map(|&idx| self.batch.slots[idx].last_tok)
                    .collect();
                let poss: Vec<i32> = dec_slots
                    .iter()
                    .map(|&idx| self.batch.slots[idx].pos)
                    .collect();
                match self
                    .rt
                    .forward_batch_slots(&dec_slots, &toks, &poss, max_t, true)
                {
                    Ok(preds) => {
                        for (i, &idx) in dec_slots.iter().enumerate() {
                            let in_tok = toks[i];
                            let next_tok = preds[i];
                            self.rt.batch_lanes[idx].live_ids.push(in_tok);
                            let s = &mut self.batch.slots[idx];
                            s.pos += 1;
                            s.produced += 1;
                            s.last_tok = next_tok;
                            s.recent.push(next_tok);
                            s.lookup.push(next_tok);
                            s.copy_proposer.push(next_tok);
                            Self::emit_tok(Some(idx), next_tok, out)?;
                            if s.is_eos(next_tok) || s.produced >= s.max_new {
                                let reason = if s.is_eos(next_tok) { "stop" } else { "length" };
                                Self::emit_done(s, reason, out)?;
                                s.clear();
                                self.rt.touch_lane(Some(idx));
                            }
                        }
                        return Ok(());
                    }
                    Err(e) => {
                        eprintln!("talus-qwen4exp: forward_batch_slots warn: {e}; falling back to single-slot");
                    }
                }
            }
        }

        let Some(slot_id) = self.batch.pick_next_active() else {
            return Ok(());
        };
        let spec_k = self.rt.plan.opts.spec.clamp(0, (max_t - 1).max(0)) as usize;
        let active_batch_slots = self.batch.slots.iter().filter(|s| s.active).count();
        let bslot = match slot_id {
            None => &mut self.batch.main_slot,
            Some(idx) => &mut self.batch.slots[idx],
        };
        if bslot.stop_requested {
            Self::emit_done(bslot, "stop", out)?;
            bslot.clear();
            self.rt.touch_lane(slot_id);
            return Ok(());
        }
        let no_graph = std::env::var("TALUS_FN_NO_GRAPH").ok().as_deref() == Some("1");
        // Cooperative chunked prefill quantum:
        //  - For remaining prompt >= 16 tokens with `OwnedPrefill` + all experts resident:
        //    batched WMMA/hipBLASLt GEMM prefill (up to 512 tokens per quantum).
        //  - For short prompts (< 16 tokens): 8-token decode window + `gdn_commit_layers`.
        // Exact-prompt greedy checkpoint hit: skip prefill entirely and emit the cached first token.
        if !bslot.first_emitted && !bslot.is_prefilling() {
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
                let reason = if bslot.is_eos(tok) { "stop" } else { "length" };
                let cont = i32::from(!finished_now);
                match slot_id {
                    None => {
                        Self::emit(out, &format!("T {tok}"))?;
                        if finished_now {
                            Self::emit_done(bslot, reason, out)?;
                        }
                    }
                    Some(s) if bslot.from_bprefill => {
                        Self::emit(out, &format!("BPT {s} {tok}"))?;
                        Self::emit(
                            out,
                            &format!(
                                "BPDONE {s} {prompt_total} {prompt_ms:.1} 0.0 {reason} {cache_n}"
                            ),
                        )?;
                        Self::emit(out, &format!("BPADMIT {s} {cont}"))?;
                    }
                    Some(s) => {
                        Self::emit(out, &format!("T {tok}"))?;
                        Self::emit(
                            out,
                            &format!(
                                "DONE 1 {prompt_total} {prompt_ms:.1} 0.0 {reason} 0 0 {cache_n} 0 0 0 0 0.0 {prompt_new}"
                            ),
                        )?;
                        Self::emit(out, &format!("BADM {s} {cont}"))?;
                    }
                }
                if finished_now {
                    bslot.clear();
                    self.rt.touch_lane(slot_id);
                }
                return Ok(());
            }
        }
        if bslot.is_prefilling() {
            let rem = bslot.prompt.len() - bslot.prompt_pos;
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
            let end = (bslot.prompt_pos + chunk_cap).min(bslot.prompt.len());
            let chunk: Vec<i32> = bslot.prompt[bslot.prompt_pos..end].to_vec();
            let pos = bslot.pos;
            let is_last_chunk = end == bslot.prompt.len();
            let used_owned_pf;
            let step_res = if use_owned_pf {
                used_owned_pf = true;
                let mut pf = self.rt.owned_prefill.take().unwrap();
                let pic = bslot
                    .pic_rows
                    .as_deref()
                    .map(|r| (r, bslot.pic_row_of.as_slice()));
                let res = pf.run_chunk_with_pic(
                    self.rt,
                    slot_id,
                    &chunk,
                    pos,
                    bslot.prompt.len() as i64,
                    max_t,
                    is_last_chunk,
                    pic,
                );
                self.rt.owned_prefill = Some(pf);
                res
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
            match step_res {
                Ok(pred) => {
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
                        Some(idx) => self.rt.batch_lanes[idx].live_ids.extend_from_slice(&chunk),
                    }
                    bslot.prompt_pos = end;
                    bslot.pos += chunk.len() as i32;
                    bslot.last_tok = pred;
                    if !bslot.is_prefilling() {
                        bslot.prefill_done_at = Some(std::time::Instant::now());
                        let want_ckpt = bslot.prompt.len() >= 16
                            && bslot.prompt.len() > bslot.reused_tokens + 16;
                        // Prompt finished: sample first token if non-greedy/biased/penalized.
                        let need_host = !bslot.samp.is_greedy()
                            || bslot.samp.has_penalties(&bslot.recent)
                            || !bslot.bias.is_empty();
                        if need_host {
                            match self.rt.sample_from_head_logits(
                                &bslot.samp,
                                &bslot.recent,
                                &mut bslot.rng,
                                &bslot.bias,
                            ) {
                                Ok(t) => bslot.last_tok = t,
                                Err(e) => {
                                    Self::emit_err(slot_id, &e, out)?;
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
                                None => Self::emit_done(bslot, "length", out)?,
                                Some(s) if bslot.from_bprefill => {
                                    Self::emit(
                                        out,
                                        &format!(
                                            "BPDONE {s} {prompt_total} {prompt_ms:.1} 0.0 length {cache_n}"
                                        ),
                                    )?;
                                    Self::emit(out, &format!("BPADMIT {s} 0"))?;
                                }
                                Some(s) => {
                                    Self::emit(
                                        out,
                                        &format!(
                                            "DONE 0 {prompt_total} {prompt_ms:.1} 0.0 length 0 0 {cache_n} 0 0 0 0 0.0 {prompt_new}"
                                        ),
                                    )?;
                                    Self::emit(out, &format!("BADM {s} 0"))?;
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
                        bslot.produced += 1;
                        bslot.first_emitted = true;
                        bslot.recent.push(tok);
                        bslot.lookup.push(tok);
                        bslot.copy_proposer.push(tok);
                        let finished_now = bslot.produced >= bslot.max_new || bslot.is_eos(tok);
                        let reason = if bslot.is_eos(tok) { "stop" } else { "length" };
                        let cont = i32::from(!finished_now);
                        match slot_id {
                            None => {
                                Self::emit(out, &format!("T {tok}"))?;
                                if finished_now {
                                    Self::emit_done(bslot, reason, out)?;
                                }
                            }
                            Some(s) if bslot.from_bprefill => {
                                Self::emit(out, &format!("BPT {s} {tok}"))?;
                                Self::emit(
                                    out,
                                    &format!(
                                        "BPDONE {s} {prompt_total} {prompt_ms:.1} 0.0 {reason} {cache_n}"
                                    ),
                                )?;
                                Self::emit(out, &format!("BPADMIT {s} {cont}"))?;
                            }
                            Some(s) => {
                                Self::emit(out, &format!("T {tok}"))?;
                                Self::emit(
                                    out,
                                    &format!(
                                        "DONE 1 {prompt_total} {prompt_ms:.1} 0.0 {reason} 0 0 {cache_n} 0 0 0 0 0.0 {prompt_new}"
                                    ),
                                )?;
                                Self::emit(out, &format!("BADM {s} {cont}"))?;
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
                        } else if super::dflash::is_active() && spec_k > 0 {
                            let df_key = match slot_id {
                                None => std::ptr::dangling_mut::<std::ffi::c_void>(),
                                Some(idx) => (idx + 2) as *mut std::ffi::c_void,
                            };
                            let df_max = (super::dflash::solo_max_drafts() as usize)
                                .max(spec_k)
                                .min((max_t - 1).max(1) as usize)
                                .min(15);
                            let k_want =
                                df_max.min((bslot.max_new - bslot.produced).max(0) as usize) as i32;
                            if k_want > 0 {
                                let mut df_out = [0i32; 16];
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
                                        std::ptr::null_mut(),
                                        cs,
                                    )
                                } {
                                    Ok(Some(nd)) if nd > 0 => {
                                        bslot.pending_drafts.clear();
                                        bslot
                                            .pending_drafts
                                            .extend_from_slice(&df_out[..nd as usize]);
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
                Err(e) => {
                    Self::emit_err(slot_id, &e, out)?;
                    bslot.clear();
                }
            }
            return Ok(());
        }

        // Cooperative decode quantum (DFlash2 pending drafts first, then prompt-lookup fallback).
        let need_host = !bslot.samp.is_greedy()
            || bslot.samp.has_penalties(&bslot.recent)
            || !bslot.bias.is_empty();
        let room = (bslot.max_new - bslot.produced).max(0) as usize;
        let can_spec = spec_k > 0 && room > 1 && has_va && (!run_post || all_res);
        let df_key = match slot_id {
            None => std::ptr::dangling_mut::<std::ffi::c_void>(),
            Some(idx) => (idx + 2) as *mut std::ffi::c_void,
        };
        let is_solo_slot = slot_id.is_none() || active_batch_slots <= 1;
        let use_df_here =
            super::dflash::is_active() && (is_solo_slot || super::dflash::use_for_batch_n(1));
        if use_df_here {
            let tau = if bslot.samp.is_greedy() {
                0.0
            } else {
                bslot.samp.temp.max(0.0)
            };
            unsafe {
                super::dflash::set_sampling(df_key, tau, bslot.rng.next_u64() as u32);
            }
        }
        let mut draft_buf = [0i32; 16];
        let mut active_copy: Option<talus_spec::copy::CopyMatch> = None;
        let n_draft = if can_spec {
            let k = spec_k.min(room - 1).min(draft_buf.len());
            let copy_k = ((max_t - 1).max(0) as usize)
                .min(room - 1)
                .min(draft_buf.len());
            let sampled = !bslot.samp.is_greedy();
            let mut copy_vec = Vec::new();
            let stop_toks = bslot.samp.stop_tokens.clone();
            let ignore_eos = bslot.ignore_eos;
            let cm = if copy_k > 0 {
                bslot.copy_proposer.propose(
                    &[],
                    copy_k,
                    sampled,
                    sampled,
                    |t| !ignore_eos && (t == 248_044 || t == 248_046 || stop_toks.contains(&t)),
                    &mut copy_vec,
                )
            } else {
                None
            };
            if let Some(m) = cm {
                let take = copy_vec.len().min(copy_k);
                let min_take = if !bslot.pending_drafts.is_empty() {
                    std::env::var("TALUS_COPY_MIN_DF_OVERRIDE")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(12)
                } else {
                    4
                };
                if take >= min_take {
                    draft_buf[..take].copy_from_slice(&copy_vec[..take]);
                    bslot.pending_drafts.clear();
                    active_copy = Some(m);
                    take
                } else if !bslot.pending_drafts.is_empty() {
                    let take = bslot.pending_drafts.len().min(copy_k);
                    draft_buf[..take].copy_from_slice(&bslot.pending_drafts[..take]);
                    bslot.pending_drafts.clear();
                    take
                } else {
                    bslot.lookup.draft(k, &mut draft_buf[..k], 3)
                }
            } else if !bslot.pending_drafts.is_empty() {
                let take = bslot.pending_drafts.len().min(copy_k);
                draft_buf[..take].copy_from_slice(&bslot.pending_drafts[..take]);
                bslot.pending_drafts.clear();
                take
            } else {
                bslot.lookup.draft(k, &mut draft_buf[..k], 3)
            }
        } else {
            bslot.pending_drafts.clear();
            0
        };
        if n_draft > 0 {
            let mut win = Vec::with_capacity(1 + n_draft);
            win.push(bslot.last_tok);
            win.extend_from_slice(&draft_buf[..n_draft]);
            let pos = bslot.pos;
            let res = self.rt.stage_ple_window_slot(slot_id, &win).and_then(|_| {
                self.rt
                    .forward_window_slot(slot_id, &win, pos, max_t, run_post)
            });
            match res {
                Ok(preds) => {
                    bslot.drafts_offered += n_draft as u64;
                    let mut accepted = 0usize;
                    let mut final_tok = preds[0];
                    if need_host {
                        // Exact lossless speculative verification for sampled/penalized/biased requests:
                        // sample target token from row `i` of `head_logits` and accept `draft_buf[i]` iff equal.
                        let mut sim_recent = bslot.recent.clone();
                        let mut sample_err: Option<String> = None;
                        for i in 0..n_draft {
                            match self.rt.sample_from_head_logits_row(
                                i,
                                &bslot.samp,
                                &sim_recent,
                                &mut bslot.rng,
                                &bslot.bias,
                            ) {
                                Ok(target_tok) => {
                                    if target_tok == draft_buf[i] {
                                        accepted += 1;
                                        sim_recent.push(target_tok);
                                    } else {
                                        final_tok = target_tok;
                                        break;
                                    }
                                }
                                Err(e) => {
                                    sample_err = Some(e);
                                    break;
                                }
                            }
                        }
                        if sample_err.is_none() && accepted == n_draft {
                            match self.rt.sample_from_head_logits_row(
                                n_draft,
                                &bslot.samp,
                                &sim_recent,
                                &mut bslot.rng,
                                &bslot.bias,
                            ) {
                                Ok(bonus) => final_tok = bonus,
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
                    if let Err(e) =
                        self.rt
                            .commit_window_slot(slot_id, win.len() as i32, n_keep, max_t)
                    {
                        Self::emit_err(slot_id, &e, out)?;
                        bslot.clear();
                        return Ok(());
                    }
                    match slot_id {
                        None => self
                            .rt
                            .main_lane
                            .live_ids
                            .extend_from_slice(&win[..n_keep as usize]),
                        Some(idx) => self.rt.batch_lanes[idx]
                            .live_ids
                            .extend_from_slice(&win[..n_keep as usize]),
                    }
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
                    if let Some(m) = active_copy {
                        bslot.copy_proposer.observe(&m, n_draft, accepted, false);
                    }
                    if emitted_eos || bslot.produced >= bslot.max_new {
                        let reason = if emitted_eos { "stop" } else { "length" };
                        Self::emit_done(bslot, reason, out)?;
                        bslot.clear();
                        self.rt.touch_lane(slot_id);
                    } else if use_df_here && !(active_copy.is_some() && accepted == n_draft) {
                        let df_max = (super::dflash::solo_max_drafts() as usize)
                            .max(spec_k)
                            .min((max_t - 1).max(1) as usize)
                            .min(15);
                        let k_want =
                            df_max.min((bslot.max_new - bslot.produced).max(0) as usize) as i32;
                        if k_want > 0 {
                            let mut df_out = [0i32; 16];
                            let min_p = self.rt.plan.opts.spec_min_p as f32;
                            let cs = self.rt.stream.raw().cast();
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
                                    std::ptr::null_mut(),
                                    cs,
                                )
                            } {
                                if nd > 0 {
                                    bslot.pending_drafts.clear();
                                    bslot
                                        .pending_drafts
                                        .extend_from_slice(&df_out[..nd as usize]);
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
        let step_res = self.rt.stage_ple_token_slot(slot_id, in_tok).and_then(|_| {
            self.rt
                .forward_token_slot(slot_id, in_tok, pos, max_t, run_post)
        });
        match step_res {
            Ok(greedy_tok) => {
                match slot_id {
                    None => self.rt.main_lane.live_ids.push(in_tok),
                    Some(idx) => self.rt.batch_lanes[idx].live_ids.push(in_tok),
                }
                bslot.pos += 1;
                let next_tok = if need_host {
                    match self.rt.sample_from_head_logits(
                        &bslot.samp,
                        &bslot.recent,
                        &mut bslot.rng,
                        &bslot.bias,
                    ) {
                        Ok(t) => t,
                        Err(e) => {
                            Self::emit_err(slot_id, &e, out)?;
                            bslot.clear();
                            return Ok(());
                        }
                    }
                } else {
                    greedy_tok
                };
                Self::emit_tok(slot_id, next_tok, out)?;
                bslot.produced += 1;
                bslot.last_tok = next_tok;
                bslot.recent.push(next_tok);
                bslot.lookup.push(next_tok);
                bslot.copy_proposer.push(next_tok);
                if bslot.is_eos(next_tok) || bslot.produced >= bslot.max_new {
                    let reason = if bslot.is_eos(next_tok) {
                        "stop"
                    } else {
                        "length"
                    };
                    Self::emit_done(bslot, reason, out)?;
                    bslot.clear();
                    self.rt.touch_lane(slot_id);
                } else if use_df_here && spec_k > 0 {
                    let df_max = (super::dflash::solo_max_drafts() as usize)
                        .max(spec_k)
                        .min((max_t - 1).max(1) as usize)
                        .min(15);
                    let k_want =
                        df_max.min((bslot.max_new - bslot.produced).max(0) as usize) as i32;
                    if k_want > 0 {
                        let mut df_out = [0i32; 16];
                        let min_p = self.rt.plan.opts.spec_min_p as f32;
                        let cs = self.rt.stream.raw().cast();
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
                                std::ptr::null_mut(),
                                cs,
                            )
                        } {
                            if nd > 0 {
                                bslot.pending_drafts.clear();
                                bslot
                                    .pending_drafts
                                    .extend_from_slice(&df_out[..nd as usize]);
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
                    Self::emit(out, &format!("BEVICT {idx}"))?;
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
        let done = StandaloneServeAdapter::format_done_line(&main, "stop", 12.5, 45.0);
        assert_eq!(done, "DONE 16 100 12.5 45.0 stop 7 10 80 0 0 0 0 0.0 20");

        let mut bslot = OwnedBSlot::inactive(Some(2));
        bslot.produced = 12;
        bslot.drafts_offered = 8;
        bslot.drafts_accepted = 5;
        let bdone = StandaloneServeAdapter::format_done_line(&bslot, "length", 10.0, 33.2);
        assert_eq!(bdone, "BDONE 2 12 length 33.2 5 8");
    }

    #[test]
    fn parse_logit_bias_text_handles_valid_and_malformed_entries() {
        let bias = parse_logit_bias_text(Some("42:1.5, 99:-2.25, bad, 7:nan, 10:0.5"));
        assert_eq!(bias, vec![(42, 1.5), (99, -2.25), (10, 0.5)]);
        assert!(parse_logit_bias_text(None).is_empty());
    }
}
