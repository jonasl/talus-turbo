//! Step 3n: Rust-owned `qwen4exp` engine bootstrap plan (`Q4EnginePlan`).
//!
//! Consolidates the pre-allocation startup sequence from `qwen4exp_engine_main`
//! (`src/program/generate.cpp:2530-3965`) into a single validated Rust struct so
//! `run_qwen4exp_cli` owns configuration, model geometry, RoPE scaling, pack/expert
//! layout metadata, and arena skip-set planning ahead of GPU allocation (Step 3 -> 4).

use std::collections::HashSet;
use std::path::Path;

use talus_core_api::DeviceId;
use talus_hip::DeviceBuf;
use talus_mem::kv_vmm::{BindLayerIn, KvFormat, KvVmmPool, Shapes, StageInit};

use super::batch::BatchConfig;
use super::cli_opts::{
    apply_pre_gpu_env, apply_pre_gpu_host_setup, finalize_tokens_and_prefill_options,
    resolve_model_description, validate_expert_and_arena_options, validate_isa_and_pack,
    validate_kv_and_ple_options, validate_rope_sampling_and_context, CliOutcome, Q4CliOptions,
    RopeScalingConfig,
};
use super::ffi::{TkQwen4ExpGenInfo, TkQwen4ExpServeInfo};
use super::session::{OwnedSession, SessionAllocOptions};
use super::skeleton::{Qwen4ExpKvGdnState, Qwen4ExpModelConfig};
use super::verify_mtp::owned::{
    MtpArenaSpec, OwnedMtpArena, OwnedVerifierArena, VerifierArenaSpec,
};
use super::weights::native::{
    native_dense_load, native_embed_load, native_head_load, native_served_names, NativeDense,
    NativeEmbedBuf, NativeHeadBuf,
};
use super::weights::pack::{build_arena_skip_set, NativeExpertsLayout, PackIndex, WeightTable};
use super::weights::ple_reader::{PleIoOptions, PleTable};
use super::weights::source::{ExpertLayout, FileSource};

/// Penalty-history clamp mirrored from `kPenaltyWindowCap` (`src/program/generate.cpp:9111`).
pub const K_PENALTY_WINDOW_CAP: i32 = 4096;

/// Rust-owned device weights bundle allocated and loaded without `qwen4exp_engine_main` (Step 3o).
pub struct Q4LoadedWeights {
    pub arena: DeviceBuf<u8>,
    pub table: WeightTable,
    pub native_embed: Option<NativeEmbedBuf>,
    pub native_dense: Option<NativeDense>,
    pub native_head: Option<NativeHeadBuf>,
}

/// Backing byte source for `qwen4exp`'s [`talus_mem::SparseVmmExpertCache`]: reads expert blobs
/// either from `<pack>/experts.bin` via [`talus_mem::FileExpertSource`] (`pread` + `FADV_DONTNEED`
/// or `O_DIRECT`) or from a legacy `.strata` [`FileSource`].
pub enum Q4ExpertSource {
    ExpertsBin(talus_mem::FileExpertSource),
    Strata {
        src: Box<FileSource>,
        n_layers: usize,
        n_experts: usize,
        blob_bytes: usize,
    },
}

impl talus_mem::ExpertSource for Q4ExpertSource {
    fn n_layers(&self) -> usize {
        match self {
            Self::ExpertsBin(s) => s.n_layers(),
            Self::Strata { n_layers, .. } => *n_layers,
        }
    }

    fn n_experts(&self) -> usize {
        match self {
            Self::ExpertsBin(s) => s.n_experts(),
            Self::Strata { n_experts, .. } => *n_experts,
        }
    }

    fn blob_bytes(&self, layer: usize, expert: usize) -> usize {
        match self {
            Self::ExpertsBin(s) => s.blob_bytes(layer, expert),
            Self::Strata { blob_bytes, .. } => *blob_bytes,
        }
    }

    fn read_into(&mut self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<(), String> {
        match self {
            Self::ExpertsBin(s) => s.read_into(layer, expert, dst),
            Self::Strata {
                src, blob_bytes, ..
            } => {
                let bb = *blob_bytes;
                if dst.len() < bb {
                    return Err(format!("Q4ExpertSource: buffer {} < blob {bb}", dst.len()));
                }
                let ptr = src.blob(layer as i64, expert as i64);
                if ptr.is_null() {
                    return Err(format!("Q4ExpertSource: missing blob ({layer}, {expert})"));
                }
                // SAFETY: `FileSource::blob` points into the live mmap for at least `blob_bytes`.
                dst[..bb].copy_from_slice(unsafe { std::slice::from_raw_parts(ptr, bb) });
                Ok(())
            }
        }
    }
}

/// Rust-owned top-level engine objects container uniting weights, main session, batch-slot sessions,
/// elastic KV pool, PLE table, and unified sparse-VA VMM expert cache.
pub struct Q4EngineObjects {
    pub weights: Q4LoadedWeights,
    pub main_session: OwnedSession,
    pub batch_sessions: Vec<OwnedSession>,
    pub kv_pool: KvVmmPool,
    pub ple_table: Option<PleTable>,
    pub file_source: Option<FileSource>,
    pub expert_cache: Option<talus_mem::SparseVmmExpertCache>,
    pub expert_source: Option<Q4ExpertSource>,
    pub verifier_arena: Option<OwnedVerifierArena>,
    pub mtp_arena: Option<OwnedMtpArena>,
}

impl Q4EngineObjects {
    /// Total device bytes carved across `main_session` and all `batch_sessions`.
    pub fn total_session_bytes(&self) -> u64 {
        self.main_session.used_bytes
            + self
                .batch_sessions
                .iter()
                .map(|s| s.used_bytes)
                .sum::<u64>()
    }

    /// Total device bytes owned by this Rust engine bundle (sessions + speculative arenas + expert cache).
    pub fn total_owned_vram_bytes(&self) -> u64 {
        let ver = self
            .verifier_arena
            .as_ref()
            .map(|a| a.total_bytes)
            .unwrap_or(0);
        let mtp = self.mtp_arena.as_ref().map(|a| a.total_bytes).unwrap_or(0);
        let cache = self
            .expert_cache
            .as_ref()
            .map(|c| c.stats().mapped_bytes)
            .unwrap_or(0);
        self.total_session_bytes() + ver + mtp + cache
    }

    /// Allocates the unified [`talus_mem::SparseVmmExpertCache`] and [`Q4ExpertSource`] for all
    /// MoE layers in `plan` (backed by 2 MiB VMM chunks and host-mapped GPU residency guard).
    pub fn allocate_expert_cache(&mut self, plan: &Q4EnginePlan) -> Result<(), String> {
        let n_layers = plan.model_cfg.n_layers.max(0) as usize;
        let n_expert = plan.model_cfg.n_expert.max(0) as usize;
        let Some(lay) = plan.native_experts.as_ref() else {
            return Err("allocate_expert_cache: missing native_experts layout in plan".to_string());
        };
        if n_layers == 0 || n_expert == 0 || lay.rows.len() < n_layers {
            return Err("allocate_expert_cache: invalid layer/expert geometry".to_string());
        }
        let layer_specs: Vec<(usize, usize)> = (0..n_layers)
            .map(|l| (n_expert, lay.rows[l].blob_bytes as usize))
            .collect();
        let mut cfg = plan.opts.expert_cache_config.clone();
        // Honor legacy `plan.opts.expert_cache` if caller set it directly without CLI parser.
        if cfg.mode == talus_mem::ExpertCacheMode::Off && plan.opts.expert_cache != 0 {
            cfg.mode = if plan.opts.expert_cache < 0 {
                talus_mem::ExpertCacheMode::Auto
            } else {
                talus_mem::ExpertCacheMode::Slots(plan.opts.expert_cache as usize)
            };
        }
        let mut cache = talus_mem::SparseVmmExpertCache::open(cfg.clone(), &layer_specs)?;
        let _ = cache.init_gpu_guard_single(talus_core_api::DeviceId(0));

        let experts_bin = std::path::Path::new(&plan.opts.pack).join("experts.bin");
        let source = if experts_bin.is_file() {
            let layout: Vec<(u64, usize, usize)> = (0..n_layers)
                .map(|l| {
                    (
                        lay.rows[l].offset,
                        n_expert,
                        lay.rows[l].blob_bytes as usize,
                    )
                })
                .collect();
            Q4ExpertSource::ExpertsBin(talus_mem::FileExpertSource::open(
                &experts_bin,
                layout,
                cfg.io,
            )?)
        } else if let Some(src) = self.file_source.take() {
            if !src.mapped() {
                src.open(
                    &plan.opts.pack,
                    &plan.opts.native_preset,
                    n_layers as i64,
                    n_expert as i64,
                )?;
            }
            Q4ExpertSource::Strata {
                src: Box::new(src),
                n_layers,
                n_experts: n_expert,
                blob_bytes: lay.max_blob_bytes() as usize,
            }
        } else {
            return Err(
                "allocate_expert_cache: neither experts.bin nor .strata FileSource found".into(),
            );
        };
        self.expert_cache = Some(cache);
        self.expert_source = Some(source);
        Ok(())
    }

    /// Asynchronously zero `main_session` and all `batch_sessions` on `stream`.
    ///
    /// # Safety
    /// `r_init` must be null or a valid device pointer of `n_embd * hc` floats, and `stream`
    /// must be a valid HIP stream on the sessions' device.
    pub unsafe fn zero_sessions_async(&mut self, r_init: *const f32, stream: hip_sys::hipStream_t) {
        self.main_session.zero_async(r_init, stream);
        for sess in &mut self.batch_sessions {
            sess.zero_async(r_init, stream);
        }
    }

    /// Allocate Rust-owned [`OwnedVerifierArena`] and optional [`OwnedMtpArena`] on `device`
    /// using the validated plan specs (Cut 3B step 3 / Cut 3C step 2).
    pub fn allocate_spec_arenas(
        &mut self,
        plan: &Q4EnginePlan,
        device: DeviceId,
        stream: hip_sys::hipStream_t,
        max_t: i32,
        plan_i32: i64,
        hit_grouped_scratch: u64,
        native_expert_scratch: u64,
        argmax_scratch: u64,
        top_scratch: u64,
    ) -> Result<(), String> {
        let vspec = plan.verifier_arena_spec(
            max_t,
            plan_i32,
            hit_grouped_scratch,
            native_expert_scratch,
            argmax_scratch,
        );
        self.verifier_arena = Some(OwnedVerifierArena::alloc(device, &vspec, stream)?);
        if !plan.opts.mtp.is_empty() {
            let mspec =
                plan.mtp_arena_spec(max_t, hit_grouped_scratch, argmax_scratch, top_scratch);
            self.mtp_arena = Some(OwnedMtpArena::alloc(device, &mspec, stream)?);
        }
        Ok(())
    }

    /// Attach `main_session` and every `batch_session` to the Rust-owned [`KvVmmPool`] and wire
    /// the returned shared pool device pointers into each `CarvedQsaState`.
    pub fn attach_kv_pool(&mut self) -> Result<(), String> {
        if !self.kv_pool.active() {
            return Ok(());
        }
        let max_cells = self.main_session.max_cells;
        for sess in std::iter::once(&mut self.main_session).chain(self.batch_sessions.iter_mut()) {
            let ord0 = sess.qsa_ord0 as usize;
            let count = sess.qsa_alloc as usize;
            let ins: Vec<BindLayerIn> = (0..count)
                .map(|j| {
                    let st = &sess.qsa_states[ord0 + j];
                    BindLayerIn {
                        kv_mode: st.kv_mode,
                        page_table: st.page_table,
                        n_pages: st.n_pages,
                    }
                })
                .collect();
            let ss_key = (sess as *const OwnedSession) as usize;
            let outs = self
                .kv_pool
                .attach(ss_key, sess.qsa_ord0, max_cells, &ins)?;
            for (j, o) in outs.into_iter().enumerate() {
                let st = &mut sess.qsa_states[ord0 + j];
                st.k_pool = o.k_pool.cast();
                st.v_pool = o.v_pool.cast();
                st.k_q = o.k_q;
                st.v_q = o.v_q;
                st.k_scale = o.k_scale;
                st.v_scale = o.v_scale;
                st.k_q4 = o.k_q4;
                st.v_q4 = o.v_q4;
                st.kv_shared_vram = o.kv_shared_vram != 0;
            }
        }
        Ok(())
    }
}

/// Result of preparing a `qwen4exp` invocation in Rust.
#[derive(Debug)]
pub enum PrepareOutcome {
    /// Early exit flag (`--help`, `--version`, `--families`).
    EarlyFlag(CliOutcome),
    /// Fully validated startup plan ready for device loading.
    Ready(Box<Q4EnginePlan>),
}

/// Validated pre-GPU engine startup plan owned by Rust.
#[derive(Debug)]
pub struct Q4EnginePlan {
    pub opts: Q4CliOptions,
    pub model_cfg: Qwen4ExpModelConfig,
    pub rope_cfg: RopeScalingConfig,
    pub memory_limit_bytes: u64,
    pub pack_index: Option<PackIndex>,
    pub native_experts: Option<NativeExpertsLayout>,
    /// In-memory `dense.bin` synthesized directly from `--native` GGUF shards (GGUF-only mode).
    pub synth_dense_bytes: Option<Vec<u8>>,
}

impl Q4EnginePlan {
    /// Parse `argv`, apply pre-GPU environment & host/device flags, validate all
    /// CLI/option combinations, resolve GGUF model geometry and RoPE scaling, and
    /// preflight `<pack>/index.txt` + `<pack>/native_experts.txt`.
    pub fn prepare<S: AsRef<str>>(argv: &[S]) -> Result<PrepareOutcome, (i32, String)> {
        let mut opts = match Q4CliOptions::parse(argv)? {
            CliOutcome::Parsed(o) => o,
            other => return Ok(PrepareOutcome::EarlyFlag(other)),
        };
        apply_pre_gpu_env(&opts);
        validate_expert_and_arena_options(&opts)?;
        validate_kv_and_ple_options(&opts)?;
        finalize_tokens_and_prefill_options(&mut opts)?;
        validate_rope_sampling_and_context(&opts)?;
        let memory_limit_bytes = apply_pre_gpu_host_setup(&opts)?;
        let model_cfg = resolve_model_description(&opts)?;
        validate_isa_and_pack(&opts, &model_cfg)?;

        let (pack_index, native_experts, synth_dense_bytes) = if !opts.pack.is_empty() {
            let dir = Path::new(&opts.pack);
            let idx = if dir.join("index.txt").exists() {
                Some(PackIndex::open(&opts.pack).map_err(|e| (1, format!("pack index: {e}")))?)
            } else {
                None
            };
            let lay = if dir.join("native_experts.txt").exists() {
                Some(NativeExpertsLayout::open(&opts.pack).map_err(|e| (1, e))?)
            } else {
                None
            };
            (idx, lay, None)
        } else if !opts.native_preset.is_empty() {
            let paths = talus_gguf::gguf_split_paths(&opts.native_preset)
                .map_err(|e| (1, format!("{}: {e}", opts.native_preset)))?;
            let shard_strs: Vec<String> = paths
                .into_iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect();
            let synth = super::weights::gguf_synth::synthesize_from_gguf(
                &shard_strs,
                &model_cfg,
                opts.native_ple_key,
            )
            .map_err(|e| (1, e))?;
            if !opts.no_ple && opts.ple_gguf.is_empty() {
                if let Some(ref ple) = synth.ple_shard {
                    opts.ple_gguf = ple.clone();
                }
            }
            eprintln!(
                "talus-qwen4exp: synthesized in-memory pack from {} GGUF shard(s) ({} tensors, {} expert layers, {:.1} MiB dense)",
                shard_strs.len(),
                synth.index.rows.len(),
                synth.native_experts.rows.len(),
                synth.dense_bytes.len() as f64 / (1024.0 * 1024.0),
            );
            (
                Some(synth.index),
                Some(synth.native_experts),
                Some(synth.dense_bytes),
            )
        } else {
            (None, None, None)
        };

        let rope_cfg = RopeScalingConfig::resolve(&opts, "", 0.0, 0.0, 0.0)?;
        Ok(PrepareOutcome::Ready(Box::new(Self {
            opts: *opts,
            model_cfg,
            rope_cfg,
            memory_limit_bytes,
            pack_index,
            native_experts,
            synth_dense_bytes,
        })))
    }

    /// True when the pack carries `<pack>/native_experts.txt`.
    pub fn is_native_pack(&self) -> bool {
        self.native_experts.is_some()
    }

    /// Compute the canonical-arena skip set from optional native-dense served tensor names.
    pub fn arena_skip_set(&self, native_served: HashSet<String>) -> HashSet<String> {
        build_arena_skip_set(
            native_served,
            self.is_native_pack(),
            !self.opts.native_head_gguf.is_empty() || self.is_native_pack(),
            self.opts.keep_canonical,
        )
    }

    /// Compute canonical-arena pool bytes from the pre-parsed `index.txt`, if present.
    pub fn arena_pool_bytes(&self, skip: Option<&HashSet<String>>) -> Result<Option<u64>, String> {
        let Some(ref idx) = self.pack_index else {
            return Ok(None);
        };
        if self.synth_dense_bytes.is_some() || self.opts.pack.is_empty() {
            let mut tmp = idx.clone();
            let (pool, _) = tmp.place(skip);
            return Ok(Some(pool));
        }
        PackIndex::pool_bytes(&self.opts.pack, skip).map(Some)
    }

    /// Resolve all GGUF shard paths for `--native` via `talus_gguf::gguf_split_paths`.
    pub fn native_shards(&self) -> Result<Vec<String>, String> {
        if self.opts.native_preset.is_empty() {
            return Ok(Vec::new());
        }
        let paths = talus_gguf::gguf_split_paths(&self.opts.native_preset)
            .map_err(|e| format!("{}: {e}", self.opts.native_preset))?;
        Ok(paths
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect())
    }

    /// Resolve all GGUF shard paths for `--native-head-gguf`.
    pub fn native_head_shards(&self, model_shards: &[String]) -> Result<Vec<String>, String> {
        if self.opts.native_head_gguf.is_empty() {
            return Ok(if self.is_native_pack() {
                model_shards.to_vec()
            } else {
                Vec::new()
            });
        }
        if self.opts.native_head_gguf == self.opts.native_preset {
            return Ok(model_shards.to_vec());
        }
        let paths = talus_gguf::gguf_split_paths(&self.opts.native_head_gguf)
            .map_err(|e| format!("{}: {e}", self.opts.native_head_gguf))?;
        Ok(paths
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect())
    }

    /// Step 3o: allocate the canonical GPU weight arena via `talus_hip::DeviceBuf` and load
    /// `WeightTable` + optional `NativeEmbedBuf` / `NativeDense` / `NativeHeadBuf` in Rust.
    pub fn load_weights(&self, device: DeviceId) -> Result<Q4LoadedWeights, String> {
        let model_shards = self.native_shards()?;
        let dense_shards: Vec<String> = if !self.opts.native_dense_gguf.is_empty() {
            self.opts.native_dense_gguf.clone()
        } else if !self.opts.native_preset.is_empty() && !self.opts.keep_canonical {
            model_shards.clone()
        } else {
            Vec::new()
        };
        let native_served = if !self.opts.keep_canonical && !dense_shards.is_empty() {
            native_served_names(&dense_shards, self.opts.native_ple_key, &self.model_cfg)?
        } else {
            HashSet::new()
        };
        let skip = self.arena_skip_set(native_served);
        let skip_ref = if skip.is_empty() { None } else { Some(&skip) };
        let (pool_bytes, arena, table) = if let (Some(ref idx), Some(ref dense_bytes)) =
            (&self.pack_index, &self.synth_dense_bytes)
        {
            let mut tmp = idx.clone();
            let (pool_bytes, _) = tmp.place(skip_ref);
            let arena = DeviceBuf::<u8>::alloc(device, pool_bytes as usize)
                .map_err(|e| format!("weight arena hipMalloc({pool_bytes}): {e}"))?;
            let table = WeightTable::load_device_from_memory(
                idx,
                dense_bytes,
                arena.as_mut_ptr().cast(),
                pool_bytes,
                skip_ref,
            )?;
            (pool_bytes, arena, table)
        } else {
            let pool_bytes = PackIndex::pool_bytes(&self.opts.pack, skip_ref)?;
            let arena = DeviceBuf::<u8>::alloc(device, pool_bytes as usize)
                .map_err(|e| format!("weight arena hipMalloc({pool_bytes}): {e}"))?;
            let table = WeightTable::load_device(
                &self.opts.pack,
                arena.as_mut_ptr().cast(),
                pool_bytes,
                skip_ref,
            )?;
            (pool_bytes, arena, table)
        };
        let _ = pool_bytes;
        let native_embed = if self.is_native_pack() {
            let embd_shards = if self.opts.embd_gguf.is_empty() {
                model_shards.clone()
            } else {
                vec![self.opts.embd_gguf.clone()]
            };
            Some(native_embed_load(
                &embd_shards,
                self.model_cfg.n_embd,
                self.model_cfg.n_vocab,
            )?)
        } else {
            None
        };
        let native_dense = if !dense_shards.is_empty() {
            Some(native_dense_load(
                &dense_shards,
                &table,
                self.opts.native_ple_key,
                &self.model_cfg,
            )?)
        } else {
            None
        };
        let head_shards = self.native_head_shards(&model_shards)?;
        let native_head = if !head_shards.is_empty() {
            Some(native_head_load(
                &head_shards,
                self.model_cfg.n_embd,
                self.model_cfg.n_vocab,
            )?)
        } else {
            None
        };
        Ok(Q4LoadedWeights {
            arena,
            table,
            native_embed,
            native_dense,
            native_head,
        })
    }

    /// Step 3p: construct `PleIoOptions` from the validated CLI options (`generate.cpp:4160-4255`).
    pub fn ple_io_options(&self) -> PleIoOptions {
        let mmap = self.opts.ple_io == "mmap";
        let lock = self.opts.ple_io == "ram";
        let keepalive_off = std::env::var("STRATA_SSD_KEEPALIVE").ok().as_deref() == Some("0");
        let keepalive_ms = if !mmap && !lock && !keepalive_off {
            1000.0
        } else {
            0.0
        };
        PleIoOptions {
            mmap,
            lock,
            max_inflight: self.opts.ple_inflight.max(1) as u32,
            cache_rows: self.opts.ple_row_cache.max(0) as u64,
            io_thread: !self.opts.ple_sync_submit,
            keepalive_ms,
            keepalive_window_s: 300.0,
        }
    }

    /// Step 3p: open the Rust-owned `PleTable` directly when PLE is enabled.
    pub fn open_ple_table(&self) -> Result<Option<PleTable>, String> {
        if self.opts.no_ple || self.opts.ple_gguf.is_empty() {
            return Ok(None);
        }
        let table = PleTable::new(None, None);
        let io = self.ple_io_options();
        table.open(&self.opts.ple_gguf, &io)?;
        Ok(Some(table))
    }

    /// Step 3q: map `--kv` to canonical [`KvFormat`].
    pub fn kv_format(&self) -> KvFormat {
        match KvFormat::parse(&self.opts.kv).unwrap_or(KvFormat::F16) {
            KvFormat::Int8 => KvFormat::Int8,
            KvFormat::Q4 => KvFormat::Q4,
            KvFormat::Hybrid => KvFormat::Hybrid,
            KvFormat::RhtK4V4 => KvFormat::RhtK4V4,
            KvFormat::RhtK4V2 => KvFormat::RhtK4V2,
            KvFormat::RhtK2V2 => KvFormat::RhtK2V2,
            _ => KvFormat::F16,
        }
    }

    /// Step 3q: QSA KV pool layer shapes derived from the resolved `Qwen4ExpModelConfig`.
    pub fn kv_shapes(&self) -> Shapes {
        Shapes {
            n_head_kv: self.model_cfg.n_head_kv.max(1) as usize,
            page_size: self.model_cfg.idx_block.max(1) as usize,
            head_dim: self.model_cfg.head_dim.max(1) as usize,
        }
    }

    /// Step 3q: build `weights::source::ExpertLayout` directly from the Rust-parsed
    /// `NativeExpertsLayout` (no C++ `qwen4exp_r1::expert_layout()` callback needed).
    pub fn expert_layout(&self) -> Option<ExpertLayout> {
        let lay = self.native_experts.as_ref()?;
        let n = lay.rows.len();
        let mut out = ExpertLayout {
            native: true,
            n_layers: self.model_cfg.n_layers,
            n_expert: self.model_cfg.n_expert,
            fmt_up_off: Vec::with_capacity(n),
            fmt_down_off: Vec::with_capacity(n),
            fmt_bytes: Vec::with_capacity(n),
            fmt_gu_type: Vec::with_capacity(n),
            fmt_d_type: Vec::with_capacity(n),
            fmt_n_embd: vec![self.model_cfg.n_embd; n],
            fmt_n_ff: vec![self.model_cfg.n_ff; n],
            offset: Vec::with_capacity(n),
            bytes: Vec::with_capacity(n),
            gguf_off: Vec::with_capacity(3 * n),
            gguf_file: Vec::with_capacity(3 * n),
            max_blob: lay.max_blob_bytes(),
            total: 0,
            canonical_blob: 0,
        };
        let n_exp = self.model_cfg.n_expert.max(0) as u64;
        let n_embd = self.model_cfg.n_embd.max(0) as u64;
        let n_ff = self.model_cfg.n_ff.max(0) as u64;
        for r in &lay.rows {
            let (gu_be, gu_bb) =
                super::weights::native::block_geometry(r.gu_type as u32).unwrap_or((1, 1));
            let per_gu = (n_embd / gu_be) * gu_bb * n_ff;
            out.fmt_up_off.push(per_gu);
            out.fmt_down_off.push(per_gu * 2);
            out.fmt_bytes.push(r.blob_bytes);
            out.fmt_gu_type.push(r.gu_type);
            out.fmt_d_type.push(r.d_type);
            out.offset.push(r.offset);
            let layer_bytes = r.blob_bytes.saturating_mul(n_exp);
            out.bytes.push(r.blob_bytes);
            out.total = out.total.saturating_add(layer_bytes);
            out.gguf_off.push(r.gate_off);
            out.gguf_off.push(r.up_off);
            out.gguf_off.push(r.down_off);
            match r.shard.as_deref() {
                Some(s) if s.contains(',') => {
                    let mut it = s.splitn(3, ',');
                    out.gguf_file.push(it.next().unwrap_or("").to_string());
                    out.gguf_file.push(it.next().unwrap_or("").to_string());
                    out.gguf_file.push(it.next().unwrap_or("").to_string());
                }
                Some(s) => {
                    out.gguf_file.push(s.to_string());
                    out.gguf_file.push(s.to_string());
                    out.gguf_file.push(s.to_string());
                }
                None => {
                    out.gguf_file.push(String::new());
                    out.gguf_file.push(String::new());
                    out.gguf_file.push(String::new());
                }
            }
        }
        Some(out)
    }

    /// Step 3q: construct the Rust-owned `FileSource` from `expert_layout()`.
    pub fn new_file_source(&self) -> Option<FileSource> {
        self.expert_layout().map(|l| FileSource::new(l, None))
    }

    /// Step 3r: build the Rust `Qwen4ExpKvGdnState` layout from `Qwen4ExpModelConfig`.
    pub fn session_state_layout(&self) -> Qwen4ExpKvGdnState {
        Qwen4ExpKvGdnState::new(&self.model_cfg)
    }

    /// Cut 3C step 2: build [`SessionAllocOptions`] from the validated CLI options.
    pub fn session_alloc_options(&self) -> SessionAllocOptions {
        SessionAllocOptions {
            kv_format: self.kv_format(),
            kv_shared_vram: self.opts.kv_pool_tokens > 0 && self.opts.kv_resident <= 0,
            kv_elastic: self.opts.kv_grow && self.opts.kv_pool_tokens <= 0,
            kv_resident: self.opts.kv_resident,
            kv_int8_rotate: false,
            borrow_rope: false,
            page_size: self.model_cfg.idx_block.max(1),
        }
    }

    /// Cut 3B/3C: build a [`VerifierArenaSpec`] from the plan and runtime scratch sizes.
    pub fn verifier_arena_spec(
        &self,
        max_t: i32,
        plan_i32: i64,
        hit_grouped_scratch: u64,
        native_expert_scratch: u64,
        argmax_scratch: u64,
    ) -> VerifierArenaSpec {
        let max_blob = self
            .native_experts
            .as_ref()
            .map(|l| l.max_blob_bytes())
            .unwrap_or(0);
        let max_in = (self.model_cfg.n_embd as u64)
            .max(self.model_cfg.ssm_value_dim as u64)
            .max((self.model_cfg.n_head * self.model_cfg.head_dim) as u64)
            .max(self.model_cfg.n_ff as u64);
        let q8_1 = max_t.max(1) as u64 * (max_in / 32) * 36;
        // `native_q8_1_il_bytes(n_in, ncols)` uses `(n_in / 32) * cp(ncols) * (16*4 + 4)` bytes
        // with `cp(ncols) <= ncols + 1`; pad generously so `v.xil` (slot 16) can never overflow
        // into `v.qkv_l` (slot 17) at `T = 8..32` and `n_in = 4096..6144`.
        let q8_1_il = (max_t.max(1) as u64 + 2) * (max_in / 32) * 72;
        VerifierArenaSpec {
            cfg: self.model_cfg,
            max_t: max_t.max(1),
            max_cells: self.opts.max_context,
            max_blob,
            plan_i32,
            q8_1_bytes: q8_1,
            q8_1_il_bytes: q8_1_il,
            hit_grouped_scratch,
            native_expert_scratch,
            argmax_scratch,
        }
    }

    /// Cut 3B/3C: build an [`MtpArenaSpec`] from the plan and runtime scratch sizes.
    pub fn mtp_arena_spec(
        &self,
        max_t: i32,
        hit_grouped_scratch: u64,
        argmax_scratch: u64,
        top_scratch: u64,
    ) -> MtpArenaSpec {
        MtpArenaSpec {
            cfg: self.model_cfg,
            max_t: max_t.max(1),
            max_cells: self.opts.max_context,
            q8_1_bytes: (self.model_cfg.n_embd as u64 / 32) * 36,
            hit_grouped_scratch,
            argmax_scratch,
            top_scratch,
        }
    }

    /// Cut 3C step 2: allocate and initialize Rust-owned weights, main `OwnedSession`,
    /// optional `KvVmmPool`, `PleTable`, and `FileSource` without entering `qwen4exp_engine_main`.
    pub fn build_objects(&self, device: DeviceId) -> Result<Q4EngineObjects, String> {
        let weights = self.load_weights(device)?;
        let ple_table = self.open_ple_table()?;
        let file_source = self.new_file_source();
        let sess_opts = self.session_alloc_options();
        let main_session = OwnedSession::alloc(
            device,
            self.model_cfg,
            sess_opts,
            self.opts.max_context,
            self.model_cfg.n_expert_used,
            0,
            self.model_cfg.n_layers,
            None,
        )?;
        let shared_rope = main_session
            .qsa_states
            .first()
            .map(|st| (st.cos_tab, st.sin_tab));
        let mut batch_sessions = Vec::with_capacity(self.opts.batch.max(0) as usize);
        for _ in 0..self.opts.batch.max(0) {
            batch_sessions.push(OwnedSession::alloc(
                device,
                self.model_cfg,
                sess_opts,
                self.opts.max_context,
                self.model_cfg.n_expert_used,
                0,
                self.model_cfg.n_layers,
                shared_rope,
            )?);
        }
        let mut kv_pool = KvVmmPool::default();
        if self.opts.kv_pool_tokens > 0 && self.opts.kv_resident <= 0 {
            let n_qsa = self.model_cfg.n_qsa_layers();
            let stage = StageInit {
                device: device.0 as i32,
                qsa_ord0: 0,
                formats: vec![self.kv_format(); n_qsa],
            };
            kv_pool.init(
                self.kv_shapes(),
                &[stage],
                self.opts.kv_pool_tokens,
                self.opts.kv_grow,
            )?;
            if self.opts.kv_config.growth.retain_rows > 0 {
                kv_pool.set_retain_rows(self.opts.kv_config.growth.retain_rows);
            }
        }
        let mut objects = Q4EngineObjects {
            weights,
            main_session,
            batch_sessions,
            kv_pool,
            ple_table,
            file_source,
            expert_cache: None,
            expert_source: None,
            verifier_arena: None,
            mtp_arena: None,
        };
        objects.attach_kv_pool()?;
        Ok(objects)
    }

    /// Cut 3B/3C: construct `Q4EngineObjects` and immediately allocate the Rust-owned
    /// `OwnedVerifierArena` (and optional `OwnedMtpArena`) on `device`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_spec_arenas(
        &self,
        device: DeviceId,
        stream: hip_sys::hipStream_t,
        max_t: i32,
        plan_i32: i64,
        hit_grouped_scratch: u64,
        native_expert_scratch: u64,
        argmax_scratch: u64,
        top_scratch: u64,
    ) -> Result<Q4EngineObjects, String> {
        let mut objects = self.build_objects(device)?;
        objects.allocate_spec_arenas(
            self,
            device,
            stream,
            max_t,
            plan_i32,
            hit_grouped_scratch,
            native_expert_scratch,
            argmax_scratch,
            top_scratch,
        )?;
        Ok(objects)
    }

    /// Step 3s: estimated MTP drafter VRAM footprint (`verify_mtp::setup::mtp_footprint_bytes`).
    pub fn mtp_footprint_bytes(&self) -> u64 {
        if self.opts.mtp.is_empty() {
            0
        } else {
            super::verify_mtp::mtp_footprint_bytes()
        }
    }

    /// Step 3s: build `TkQwen4ExpServeInfo` directly from the Rust-owned plan + runtime flags
    /// (mirrors `serve_ctx.get_info` at `src/program/generate.cpp:13969-14010`).
    pub fn serve_info_template(
        &self,
        use_mtp: bool,
        slot_prefill: bool,
        overlap_active: bool,
    ) -> TkQwen4ExpServeInfo {
        let o = &self.opts;
        let mut eos_ids = [0i64; 16];
        let n_eos = o.eos_ids.len().min(16);
        eos_ids[..n_eos].copy_from_slice(&o.eos_ids[..n_eos]);
        let mce = std::env::var("STRATA_CACHE_MESSAGE_BOUNDARY")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(0);
        let batch_mtp = o.batch_mtp
            || std::env::var("STRATA_BATCH_MTP")
                .ok()
                .is_some_and(|v| !v.is_empty() && v != "0");
        let s_mtp = if o.mtp_max_t > 0 {
            o.mtp_max_t.min(o.spec)
        } else {
            o.spec
        };
        TkQwen4ExpServeInfo {
            n_vocab: self.model_cfg.n_vocab,
            n_layers: self.model_cfg.n_layers,
            n_expert: self.model_cfg.n_expert,
            max_context: o.max_context,
            spec: o.spec,
            mtp_max_t: s_mtp,
            use_mtp: i32::from(use_mtp),
            suffix_draft: o.suffix_draft,
            lookup_chain: o.lookup_chain,
            lookup_chain_min: o.lookup_chain_min,
            spec_min_p: o.spec_min_p,
            pcie_frac: o.pcie_frac,
            prompt_cache: o.prompt_cache,
            prompt_cache_every: o.prompt_cache_every,
            prompt_cache_root: o.prompt_cache_root,
            prompt_cache_tail: i32::from(o.prompt_cache_tail),
            turn_token: o.turn_token,
            tail_role_token: o.tail_role_token,
            short_read: o.short_read,
            message_checkpoint_env: i32::from(mce != 0),
            n_eos,
            eos_ids,
            kv_idle_evict_s: o.kv_idle_evict_s,
            vision_rows_mib: o.vision_rows_mib,
            batch: o.batch,
            batch_mtp: i32::from(batch_mtp),
            slot_prefill: i32::from(slot_prefill),
            prefill_chunk: o.prefill_chunk,
            overlap_active: i32::from(overlap_active),
        }
    }

    /// Step 3s: build `BatchConfig` directly from the Rust-owned plan (`batch.rs:644`).
    pub fn batch_config_template(
        &self,
        k_verify_max_t_base: i32,
        k_verify_max_t: i32,
        dflash_batch_max_c: i32,
    ) -> BatchConfig {
        let o = &self.opts;
        let batch_mtp = o.batch_mtp
            || std::env::var("STRATA_BATCH_MTP")
                .ok()
                .is_some_and(|v| !v.is_empty() && v != "0");
        BatchConfig {
            max_context: o.max_context,
            eos_ptr: o.eos_ids.as_ptr(),
            eos_n: o.eos_ids.len() as i64,
            spec_min_p: o.spec_min_p,
            mtp_max_t: i64::from(o.mtp_max_t),
            spec: o.spec,
            prompt_cache: i64::from(o.prompt_cache),
            adapt_every: i64::from(o.adapt_every),
            batch_mtp: i32::from(batch_mtp),
            dflash_batch_max_c,
            k_verify_max_t_base,
            k_penalty_window_cap: K_PENALTY_WINDOW_CAP,
            n_layers: self.model_cfg.n_layers as i32,
            k_verify_max_t,
        }
    }

    /// Build `TkQwen4ExpGenInfo` directly from the Rust-owned plan (replaces `gen_ctx.get_info`
    /// at `src/program/generate.cpp:23006-23030`).
    pub fn gen_info_template(&self) -> TkQwen4ExpGenInfo {
        let o = &self.opts;
        let mut eos_ids = [0i64; 16];
        let n_eos = o.eos_ids.len().min(16);
        eos_ids[..n_eos].copy_from_slice(&o.eos_ids[..n_eos]);
        let s_mtp = if o.mtp_max_t > 0 {
            o.mtp_max_t.min(o.spec)
        } else {
            o.spec
        };
        TkQwen4ExpGenInfo {
            n_vocab: self.model_cfg.n_vocab,
            n_layers: self.model_cfg.n_layers,
            n_expert: self.model_cfg.n_expert,
            max_context: o.max_context,
            max_new: o.max_new,
            prefill_chunk: o.prefill_chunk,
            prefill_until: o.prefill_until,
            native_pack: i32::from(self.is_native_pack()),
            spec: o.spec,
            mtp_max_t: s_mtp,
            use_mtp: i32::from(!o.mtp.is_empty() || !o.dflash.is_empty()),
            suffix_draft: o.suffix_draft,
            lookup_chain: o.lookup_chain,
            lookup_chain_min: o.lookup_chain_min,
            stop_eos: i32::from(o.stop_eos),
            spec_corrupt: o.spec_corrupt,
            spec_min_p: o.spec_min_p,
            n_prompt: o.tokens.len(),
            prompt_tokens: o.tokens.as_ptr(),
            n_eos,
            eos_ids,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepares_early_flags_and_arena_skip_set() {
        let out = Q4EnginePlan::prepare(&["talus", "--version"]).unwrap();
        assert!(matches!(
            out,
            PrepareOutcome::EarlyFlag(CliOutcome::Version)
        ));

        let out = Q4EnginePlan::prepare(&["talus", "--families"]).unwrap();
        assert!(matches!(
            out,
            PrepareOutcome::EarlyFlag(CliOutcome::Families)
        ));

        let err = Q4EnginePlan::prepare(&["talus", "--unknown-flag"]).unwrap_err();
        assert_eq!(err.0, 2);

        let mut served = HashSet::new();
        served.insert("blk.0.attn_qkv.weight".to_string());
        let plan = Q4EnginePlan {
            opts: Q4CliOptions::default(),
            model_cfg: Qwen4ExpModelConfig::default(),
            rope_cfg: RopeScalingConfig::default(),
            memory_limit_bytes: 0,
            pack_index: None,
            native_experts: None,
            synth_dense_bytes: None,
        };
        let skip = plan.arena_skip_set(served);
        assert!(skip.contains("blk.0.attn_qkv.weight"));
        assert!(!skip.contains("token_embd.weight"));
    }

    #[test]
    fn builds_ple_io_options_and_skips_when_disabled() {
        let mut plan = Q4EnginePlan {
            opts: Q4CliOptions::default(),
            model_cfg: Qwen4ExpModelConfig::default(),
            rope_cfg: RopeScalingConfig::default(),
            memory_limit_bytes: 0,
            pack_index: None,
            native_experts: None,
            synth_dense_bytes: None,
        };
        let d = plan.ple_io_options();
        assert!(!d.mmap && !d.lock && d.io_thread);
        assert_eq!(d.max_inflight, 256);

        plan.opts.ple_io = "mmap".to_string();
        plan.opts.ple_sync_submit = true;
        let m = plan.ple_io_options();
        assert!(m.mmap && !m.lock && !m.io_thread);
        assert_eq!(m.keepalive_ms, 0.0);

        plan.opts.ple_io = "ram".to_string();
        let r = plan.ple_io_options();
        assert!(!r.mmap && r.lock);
        assert_eq!(r.keepalive_ms, 0.0);

        plan.opts.no_ple = true;
        assert!(plan.open_ple_table().unwrap().is_none());
    }

    #[test]
    fn maps_kv_format_shapes_and_expert_layout() {
        let lay = NativeExpertsLayout::parse(
            "0 12 13 0 1900544 100 300 500\n\
             1 12 13 486539264 1900544 700 900 1100 shard-02.gguf\n",
        )
        .unwrap();
        let mut plan = Q4EnginePlan {
            opts: Q4CliOptions::default(),
            model_cfg: Qwen4ExpModelConfig::q4_lite(),
            rope_cfg: RopeScalingConfig::default(),
            memory_limit_bytes: 0,
            pack_index: None,
            native_experts: Some(lay),
            synth_dense_bytes: None,
        };
        assert_eq!(plan.kv_format(), KvFormat::F16);
        plan.opts.kv = "k8v4".to_string();
        assert_eq!(plan.kv_format(), KvFormat::Hybrid);
        plan.opts.kv = "q4_0".to_string();
        assert_eq!(plan.kv_format(), KvFormat::Q4);
        plan.opts.kv = "int8".to_string();
        assert_eq!(plan.kv_format(), KvFormat::Int8);

        let sh = plan.kv_shapes();
        assert_eq!(sh.n_head_kv, plan.model_cfg.n_head_kv as usize);
        assert_eq!(sh.head_dim, plan.model_cfg.head_dim as usize);

        let el = plan.expert_layout().unwrap();
        assert!(el.native);
        assert_eq!(el.fmt_gu_type, vec![12, 12]);
        assert_eq!(el.fmt_d_type, vec![13, 13]);
        // Q4_K (type 12): (2048 / 256) * 144 * 512 = 589824 bytes per gate/up expert
        assert_eq!(el.fmt_up_off, vec![589_824, 589_824]);
        assert_eq!(el.fmt_down_off, vec![1_179_648, 1_179_648]);
        assert_eq!(el.gguf_off, vec![100, 300, 500, 700, 900, 1100]);
        assert_eq!(
            el.gguf_file,
            vec!["", "", "", "shard-02.gguf", "shard-02.gguf", "shard-02.gguf"]
        );
        assert!(plan.new_file_source().is_some());
    }

    #[test]
    fn builds_session_layout_and_cache_plan_input() {
        let lay = NativeExpertsLayout::parse(
            "0 12 13 0 1900544 100 300 500\n\
             1 12 13 486539264 1900544 700 900 1100\n",
        )
        .unwrap();
        let mut plan = Q4EnginePlan {
            opts: Q4CliOptions::default(),
            model_cfg: Qwen4ExpModelConfig::q4_lite(),
            rope_cfg: RopeScalingConfig::default(),
            memory_limit_bytes: 0,
            pack_index: None,
            native_experts: Some(lay),
            synth_dense_bytes: None,
        };
        plan.opts.expert_cache = 256;
        let ss = plan.session_state_layout();
        assert_eq!(ss.gdn_states.len(), 30);
        assert_eq!(ss.qsa_states.len(), 10);
    }

    #[test]
    fn builds_serve_info_and_batch_config_templates() {
        let mut plan = Q4EnginePlan {
            opts: Q4CliOptions::default(),
            model_cfg: Qwen4ExpModelConfig::q4_lite(),
            rope_cfg: RopeScalingConfig::default(),
            memory_limit_bytes: 0,
            pack_index: None,
            native_experts: None,
            synth_dense_bytes: None,
        };
        plan.opts.batch = 8;
        plan.opts.batch_mtp = true;
        plan.opts.spec = 7;
        plan.opts.max_context = 131_072;
        assert_eq!(plan.mtp_footprint_bytes(), 0);

        let info = plan.serve_info_template(true, true, false);
        assert_eq!(info.n_layers, 40);
        assert_eq!(info.batch, 8);
        assert_eq!(info.batch_mtp, 1);
        assert_eq!(info.use_mtp, 1);
        assert_eq!(info.slot_prefill, 1);
        assert_eq!(info.overlap_active, 0);
        assert_eq!(info.mtp_max_t, 7);
        assert_eq!(info.n_eos, 2);

        plan.opts.mtp_max_t = 9;
        assert_eq!(plan.serve_info_template(true, true, false).mtp_max_t, 7);
        plan.opts.mtp_max_t = 0;

        let bc = plan.batch_config_template(8, 32, 0);
        assert_eq!(bc.n_layers, 40);
        assert_eq!(bc.max_context, 131_072);
        assert_eq!(bc.batch_mtp, 1);
        assert_eq!(bc.k_verify_max_t_base, 8);
        assert_eq!(bc.k_verify_max_t, 32);
        assert_eq!(bc.k_penalty_window_cap, 4096);

        plan.opts.tokens = vec![1, 2, 3];
        plan.opts.mtp = "/tmp/mtp".to_string();
        let gi = plan.gen_info_template();
        assert_eq!(gi.n_layers, 40);
        assert_eq!(gi.n_prompt, 3);
        assert_eq!(gi.use_mtp, 1);
        assert_eq!(gi.mtp_max_t, 7);
        assert_eq!(gi.n_eos, 2);
    }

    #[test]
    fn builds_session_alloc_options_for_pool_and_elastic_modes() {
        let mut plan = Q4EnginePlan {
            opts: Q4CliOptions::default(),
            model_cfg: Qwen4ExpModelConfig::q4_lite(),
            rope_cfg: RopeScalingConfig::default(),
            memory_limit_bytes: 0,
            pack_index: None,
            native_experts: None,
            synth_dense_bytes: None,
        };
        plan.opts.kv = "k8v4".to_string();
        plan.opts.kv_pool_tokens = 262_144;
        plan.opts.kv_grow = true;
        plan.opts.kv_resident = 0;
        let opts = plan.session_alloc_options();
        assert_eq!(opts.kv_format, KvFormat::Hybrid);
        assert!(opts.kv_shared_vram);
        assert!(!opts.kv_elastic);
        assert_eq!(opts.page_size, 4);

        plan.opts.kv = "q4_0".to_string();
        plan.opts.kv_pool_tokens = 0;
        let opts2 = plan.session_alloc_options();
        assert_eq!(opts2.kv_format, KvFormat::Q4);
        assert!(!opts2.kv_shared_vram);
        assert!(opts2.kv_elastic);

        let vspec = plan.verifier_arena_spec(8, 1024, 64 << 10, 128 << 10, 32 << 10);
        let (_, vtotal) = vspec.layout();
        assert!(vtotal > 0 && vtotal % 256 == 0);

        let mspec = plan.mtp_arena_spec(8, 64 << 10, 32 << 10, 16 << 10);
        let (_, mtotal) = mspec.layout();
        assert!(mtotal > 0 && mtotal % 256 == 0);
    }
}
