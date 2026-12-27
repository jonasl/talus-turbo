//! CLI option parser for `qwen4exp` (Step 3a of `docs/CPP_REMOVAL_PLAN.md`).
//!
//! Mirrors `Options` and the `argv` loop from `src/program/generate.cpp:430-799, 2642-3020`
//! so `run_qwen4exp_cli` can validate and own CLI configuration in Rust before instantiating
//! the engine directly (Step 3).

use super::cli::parse_i64_list;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolAffinity {
    All,
    Auto,
    PCores,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CliOutcome {
    Help,
    Version,
    Families,
    Parsed(Box<Q4CliOptions>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Q4CliOptions {
    pub pack: String,
    pub tokens: Vec<i64>,
    pub max_new: i64,
    pub max_context: i64,
    pub greedy: bool,
    pub seed: u64,
    pub top_k: i32,
    pub top_p: f32,
    pub temperature: f32,
    pub dump_logits: String,
    pub logits_stride: i64,
    pub ple_gguf: String,
    pub dump_model_description: bool,
    pub no_ple: bool,
    pub stream_token: bool,
    pub check_logits: bool,
    pub gr_fp32_activations: bool,
    pub gr_native_mmvf: bool,
    pub native_bf16: bool,
    pub native_bf16_extra: bool,
    pub native_ple_key: bool,
    pub native_moe_combine: bool,
    pub native_gdn: bool,
    pub native_flash_attn_short: bool,
    pub native_qsa_indexer: bool,
    pub native_qsa: bool,
    pub rope_scaling: String,
    pub rope_scale: f64,
    pub rope_freq_base: f64,
    pub rope_freq_scale: f64,
    pub yarn_orig_ctx: f64,
    pub yarn_ext_factor: f64,
    pub yarn_attn_factor: f64,
    pub yarn_beta_fast: f64,
    pub yarn_beta_slow: f64,
    pub native_rope: bool,
    pub native_ple_postops: bool,
    pub native_router: bool,
    pub cpu_oracle_q8_0: bool,
    pub native_head_gguf: String,
    pub native_dense_gguf: Vec<String>,
    pub native_preset: String,
    pub embd_gguf: String,
    pub ple_io: String,
    pub ple_io_explicit: bool,
    pub ple_row_cache: i64,
    pub ple_inflight: i32,
    pub ple_delay_us: f64,
    pub ple_sync_submit: bool,
    pub kv: String,
    pub kv_resident: i64,
    pub kv_grow: bool,
    pub kv_pool_tokens: i64,
    pub kv_idle_evict_s: i64,
    /// Unified KV configuration parsed via `talus_mem::parse_kv_arg`.
    pub kv_config: talus_mem::KvConfig,
    pub dump_residual: String,
    pub dump_mixed: String,
    pub dump_layers: String,
    pub dump_halves: String,
    pub dump_routing: String,
    pub no_capture: bool,
    pub no_pool: bool,
    pub sync_every_layer: bool,
    pub stage_timing: bool,
    pub graph_only: bool,
    pub gpu_only_full: bool,
    pub pool_workers: i32,
    pub pool_tasks: i32,
    pub pool_affinity: PoolAffinity,
    pub host_core: String,
    pub aux_cpus: String,
    pub no_host_worker: bool,
    pub coupled_draft: bool,
    pub mmap_experts: bool,
    pub shared_expert_arena: String,
    pub resident_cpu_experts: bool,
    pub resident_pin: bool,
    pub resident_headroom: u64,
    pub resident_soft: bool,
    pub resident_cpu_explicit: bool,
    pub resident_budget: u64,
    pub expert_cache: i32,
    pub expert_cache_remote: [i32; 3],
    pub expert_cache_remote_auto: [bool; 3],
    pub remote_expert_opt: bool,
    pub expert_cache_remote_placement: String,
    pub expert_cache_cpu_order: bool,
    pub expert_cache_per_layer: bool,
    /// Elastic VMM-backed expert cache allowing pressure-driven physical chunk unmapping (`--expert-evict`).
    pub expert_evict: bool,
    pub peer_device: i32,
    pub peer_reserve_mib: i32,
    pub peer_slots: i64,
    pub peer_adapt_swaps: i32,
    pub peer_prefill_rows: i64,
    pub no_ple_prefetch: bool,
    pub expert_profile: String,
    pub expert_profile_save: String,
    pub expert_profile_save_min: f64,
    pub no_hit_poke: bool,
    pub gpu_stages: bool,
    pub stats: bool,
    pub shared_late: bool,
    pub keep_canonical: bool,
    pub no_token_graph: bool,
    pub no_fused_gr: bool,
    pub no_fast_attn: bool,
    pub no_publish_kernel: bool,
    pub no_fused_gdn: bool,
    pub no_fast_select: bool,
    pub vram_reserve_mib: i32,
    pub vram_reserve_given: bool,
    pub vram_elastic: bool,
    pub vram_segment_mib: i64,
    pub vram_reserve_later_mib: i32,
    pub prefill_chunk: i64,
    pub prefill_auto: bool,
    pub prefill_auto_max: i64,
    pub prefill_auto_cap: i64,
    pub prefill_auto_bare: bool,
    pub no_split_rows: bool,
    pub no_prefill_borrow: bool,
    pub prefill_until: i64,
    pub dump_final_r: String,
    pub spec: i32,
    pub batch: i32,
    pub trim_stage_weights: bool,
    pub batch_groups: i32,
    pub batch_groups_set: bool,
    pub batch_groups_auto: bool,
    pub batch_mtp: bool,
    pub spec_oracle: String,
    pub spec_corrupt: i32,
    pub spec_follow: String,
    pub window_hashes: String,
    pub mtp: String,
    pub dflash: String,
    pub drafter: String,
    pub mtp_window: i64,
    pub pcie_frac: f64,
    pub pcie_mode: String,
    pub adapt_every: i32,
    pub adapt_decay: f32,
    pub adapt_min_gain: f32,
    pub adapt_async: i32,
    pub spec_min_p: f64,
    pub stop_eos: bool,
    pub eos_ids: Vec<i64>,
    pub spec_split: bool,
    pub layer_split: String,
    pub split_device: String,
    pub split_skip_if_fits: bool,
    pub serve: bool,
    pub vision: bool,
    pub vision_rows_mib: i32,
    pub adapt_swaps: i32,
    pub prompt_cache: i32,
    pub conversation_cache_mib: i64,
    pub conversation_cache_slots: i32,
    pub conversation_cache_min_free_mib: i64,
    pub conversation_cache_min_tokens: i64,
    /// Unified RAM+disk+async conversation cache config parsed via `talus_state::parse_conv_cache_arg`.
    pub conv_cache_config: talus_state::ConvCacheCliConfig,
    /// Unified MoE expert cache config parsed via `talus_mem::parse_expert_cache_arg`.
    pub expert_cache_config: talus_mem::ExpertCacheConfig,
    pub memory_limit_mib: i64,
    pub session_min_free_mib: i64,
    pub session_save_reclaim: bool,
    pub prompt_cache_every: i64,
    pub prompt_cache_tail: bool,
    pub prompt_cache_root: i64,
    pub turn_token: i64,
    pub tail_role_token: i64,
    pub short_read: i64,
    pub prefill_head_alias: bool,
    pub pipeline_windows: i32,
    pub suffix_draft: i32,
    pub mtp_max_t: i32,
    pub lookup_chain: i32,
    pub lookup_chain_min: i32,
    pub mtp_hnorm_stream: bool,
    pub mtp_q4: String,
    pub mtp_draft_vocab: String,
    pub cvec_files: Vec<(String, f32)>,
    pub cvec_first: i32,
    pub cvec_last: i32,
    pub cvec_mode: i32,
    pub cvec_single: i32,
    pub gpu_list: Option<String>,
}

impl Default for Q4CliOptions {
    fn default() -> Self {
        let coupled_draft = std::env::var("STRATA_COUPLED_DRAFT")
            .ok()
            .is_some_and(|v| v == "1");
        Self {
            pack: "pack/full".to_string(),
            tokens: Vec::new(),
            max_new: 16,
            max_context: 4096,
            greedy: true,
            seed: 0,
            top_k: 20,
            top_p: 0.95,
            temperature: 1.0,
            dump_logits: String::new(),
            logits_stride: 1,
            ple_gguf: String::new(),
            dump_model_description: false,
            no_ple: false,
            stream_token: false,
            check_logits: false,
            gr_fp32_activations: false,
            gr_native_mmvf: false,
            native_bf16: false,
            native_bf16_extra: false,
            native_ple_key: false,
            native_moe_combine: false,
            native_gdn: false,
            native_flash_attn_short: false,
            native_qsa_indexer: false,
            native_qsa: false,
            rope_scaling: String::new(),
            rope_scale: 0.0,
            rope_freq_base: 0.0,
            rope_freq_scale: 0.0,
            yarn_orig_ctx: 0.0,
            yarn_ext_factor: -1.0,
            yarn_attn_factor: 1.0,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            native_rope: false,
            native_ple_postops: false,
            native_router: false,
            cpu_oracle_q8_0: false,
            native_head_gguf: String::new(),
            native_dense_gguf: Vec::new(),
            native_preset: String::new(),
            embd_gguf: String::new(),
            ple_io: "direct".to_string(),
            ple_io_explicit: false,
            ple_row_cache: 1 << 20,
            ple_inflight: 256,
            ple_delay_us: 0.0,
            ple_sync_submit: false,
            kv: "fp16".to_string(),
            kv_resident: 0,
            kv_grow: false,
            kv_pool_tokens: 0,
            kv_idle_evict_s: 0,
            kv_config: talus_mem::KvConfig::default(),
            dump_residual: String::new(),
            dump_mixed: String::new(),
            dump_layers: String::new(),
            dump_halves: String::new(),
            dump_routing: String::new(),
            no_capture: false,
            no_pool: false,
            sync_every_layer: false,
            stage_timing: false,
            graph_only: false,
            gpu_only_full: false,
            pool_workers: 0,
            pool_tasks: 0,
            pool_affinity: PoolAffinity::All,
            host_core: String::new(),
            aux_cpus: String::new(),
            no_host_worker: false,
            coupled_draft,
            mmap_experts: false,
            shared_expert_arena: String::new(),
            resident_cpu_experts: false,
            resident_pin: false,
            resident_headroom: 8u64 << 30,
            resident_soft: false,
            resident_cpu_explicit: false,
            resident_budget: 0,
            expert_cache: 0,
            expert_cache_remote: [0; 3],
            expert_cache_remote_auto: [false; 3],
            remote_expert_opt: false,
            expert_cache_remote_placement: "stripe".to_string(),
            expert_cache_cpu_order: false,
            expert_cache_per_layer: false,
            expert_evict: false,
            peer_device: -1,
            peer_reserve_mib: 600,
            peer_slots: 0,
            peer_adapt_swaps: -1,
            peer_prefill_rows: -1,
            no_ple_prefetch: false,
            expert_profile: String::new(),
            expert_profile_save: String::new(),
            expert_profile_save_min: 10.0,
            no_hit_poke: false,
            gpu_stages: false,
            stats: false,
            shared_late: false,
            keep_canonical: false,
            no_token_graph: false,
            no_fused_gr: false,
            no_fast_attn: false,
            no_publish_kernel: false,
            no_fused_gdn: false,
            no_fast_select: false,
            vram_reserve_mib: 700,
            vram_reserve_given: false,
            vram_elastic: false,
            vram_segment_mib: 512,
            vram_reserve_later_mib: -1,
            prefill_chunk: 0,
            prefill_auto: false,
            prefill_auto_max: 8192,
            prefill_auto_cap: 0,
            prefill_auto_bare: false,
            no_split_rows: false,
            no_prefill_borrow: false,
            prefill_until: 0,
            dump_final_r: String::new(),
            spec: if cfg!(target_os = "macos") { 2 } else { 0 },
            batch: 0,
            trim_stage_weights: false,
            batch_groups: 1,
            batch_groups_set: false,
            batch_groups_auto: false,
            batch_mtp: false,
            spec_oracle: String::new(),
            spec_corrupt: 0,
            spec_follow: String::new(),
            window_hashes: String::new(),
            mtp: String::new(),
            dflash: String::new(),
            drafter: String::new(),
            mtp_window: 32768,
            pcie_frac: -1.0,
            pcie_mode: "auto".to_string(),
            adapt_every: 4,
            adapt_decay: 0.7,
            adapt_min_gain: 1.5,
            adapt_async: 0,
            spec_min_p: 0.0,
            stop_eos: false,
            eos_ids: vec![248044, 248046],
            spec_split: false,
            layer_split: String::new(),
            split_device: String::new(),
            split_skip_if_fits: false,
            serve: false,
            vision: false,
            vision_rows_mib: 256,
            adapt_swaps: 96,
            prompt_cache: 6,
            conversation_cache_mib: 0,
            conversation_cache_slots: 4,
            conversation_cache_min_free_mib: 2560,
            conversation_cache_min_tokens: 0,
            conv_cache_config: talus_state::ConvCacheCliConfig::from_env(),
            expert_cache_config: talus_mem::ExpertCacheConfig::from_env(),
            memory_limit_mib: -1,
            session_min_free_mib: 4096,
            session_save_reclaim: false,
            prompt_cache_every: 16384,
            prompt_cache_tail: false,
            prompt_cache_root: 2048,
            turn_token: 248045,
            tail_role_token: -1,
            short_read: 64,
            prefill_head_alias: false,
            pipeline_windows: -1,
            suffix_draft: 3,
            mtp_max_t: 0,
            lookup_chain: 0,
            lookup_chain_min: 3,
            mtp_hnorm_stream: false,
            mtp_q4: String::new(),
            mtp_draft_vocab: String::new(),
            cvec_files: Vec::new(),
            cvec_first: -1,
            cvec_last: -1,
            cvec_mode: 1,
            cvec_single: -1,
            gpu_list: None,
        }
    }
}

fn c_atoll(s: &str) -> i64 {
    let s = s.trim_start();
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return 0;
    }
    let val = digits.parse::<i64>().unwrap_or(0);
    if neg {
        val.saturating_neg()
    } else {
        val
    }
}

fn c_atof(s: &str) -> f64 {
    s.trim().parse::<f64>().unwrap_or(0.0)
}

impl Q4CliOptions {
    pub fn parse<S: AsRef<str>>(argv: &[S]) -> Result<CliOutcome, (i32, String)> {
        for a in argv.iter().skip(1).take(2) {
            let s = a.as_ref();
            if s == "--version" || s == "-V" {
                return Ok(CliOutcome::Version);
            }
            if s == "--families" {
                return Ok(CliOutcome::Families);
            }
        }

        let mut o = Self::default();
        let mut have_tokens = false;
        let mut have_logits_stride = false;
        let mut i = 1usize;

        let next = |idx: &mut usize, what: &str| -> Result<String, (i32, String)> {
            if *idx + 1 >= argv.len() {
                return Err((2, format!("{what} needs a value")));
            }
            *idx += 1;
            Ok(argv[*idx].as_ref().to_string())
        };

        let argv_owned: Vec<String> = argv.iter().map(|s| s.as_ref().to_string()).collect();
        while i < argv.len() {
            if talus_mem::parse_expert_cache_arg(
                "talus generate",
                &argv_owned,
                &mut i,
                &mut o.expert_cache_config,
            )
            .map_err(|e| (2, e))?
            {
                o.expert_cache = match o.expert_cache_config.mode {
                    talus_mem::ExpertCacheMode::Off => 0,
                    talus_mem::ExpertCacheMode::Auto => -1,
                    talus_mem::ExpertCacheMode::Slots(n) => n.min(i32::MAX as usize) as i32,
                };
                o.expert_evict = o.expert_cache_config.evict;
                if let Some(ref p) = o.expert_cache_config.profile {
                    o.expert_profile = p.clone();
                }
                i += 1;
                continue;
            }
            if talus_state::parse_conv_cache_arg(
                "talus generate",
                &argv_owned,
                &mut i,
                &mut o.conv_cache_config,
            )
            .map_err(|e| (2, e))?
            {
                o.conversation_cache_mib = o.conv_cache_config.ram_mib as i64;
                o.conversation_cache_slots = o.conv_cache_config.max_slots as i32;
                o.conversation_cache_min_free_mib = o.conv_cache_config.min_free_mib as i64;
                o.conversation_cache_min_tokens = o.conv_cache_config.min_tokens as i64;
                i += 1;
                continue;
            }
            if talus_mem::parse_kv_arg("talus generate", &argv_owned, &mut i, &mut o.kv_config)
                .map_err(|e| (2, e))?
            {
                if let Some(fmt) = o.kv_config.format {
                    o.kv = fmt.as_str().to_string();
                } else if o.kv_config.format_explicit {
                    o.kv = "fp32".to_string();
                }
                o.kv_resident = o.kv_config.resident_tokens;
                o.kv_grow = o.kv_config.elastic_grow();
                o.kv_pool_tokens = o.kv_config.pool_tokens as i64;
                o.kv_idle_evict_s = o.kv_config.idle_evict_s as i64;
                i += 1;
                continue;
            }
            let a = argv[i].as_ref();
            match a {
                "--help" | "-h" => return Ok(CliOutcome::Help),
                "--gpu" => {
                    o.gpu_list = Some(next(&mut i, "--gpu")?);
                }
                "--pack" => o.pack = next(&mut i, "--pack")?,
                "--tokens" => {
                    if have_tokens {
                        return Err((2, "supply one token input only".to_string()));
                    }
                    let v = next(&mut i, "--tokens")?;
                    o.tokens = parse_i64_list(&v).map_err(|e| (2, e))?;
                    have_tokens = true;
                }
                "--tokens-file" => {
                    if have_tokens {
                        return Err((2, "supply one token input only".to_string()));
                    }
                    let path = next(&mut i, "--tokens-file")?;
                    let text = std::fs::read_to_string(&path)
                        .map_err(|_| (2, "cannot open token file".to_string()))?;
                    if text.contains('\0') {
                        return Err((2, "malformed token file: NUL byte".to_string()));
                    }
                    o.tokens = parse_i64_list(&text)
                        .map_err(|e| (2, format!("malformed token file: {e}")))?;
                    have_tokens = true;
                }
                "--max-new" => o.max_new = c_atoll(&next(&mut i, "--max-new")?),
                "--max-context" => o.max_context = c_atoll(&next(&mut i, "--max-context")?),
                "--rope-scaling" => o.rope_scaling = next(&mut i, "--rope-scaling")?,
                "--rope-scale" => o.rope_scale = c_atof(&next(&mut i, "--rope-scale")?),
                "--rope-freq-base" => o.rope_freq_base = c_atof(&next(&mut i, "--rope-freq-base")?),
                "--rope-freq-scale" => {
                    o.rope_freq_scale = c_atof(&next(&mut i, "--rope-freq-scale")?)
                }
                "--yarn-orig-ctx" => o.yarn_orig_ctx = c_atof(&next(&mut i, "--yarn-orig-ctx")?),
                "--yarn-ext-factor" => {
                    o.yarn_ext_factor = c_atof(&next(&mut i, "--yarn-ext-factor")?)
                }
                "--yarn-attn-factor" => {
                    o.yarn_attn_factor = c_atof(&next(&mut i, "--yarn-attn-factor")?)
                }
                "--yarn-beta-fast" => o.yarn_beta_fast = c_atof(&next(&mut i, "--yarn-beta-fast")?),
                "--yarn-beta-slow" => o.yarn_beta_slow = c_atof(&next(&mut i, "--yarn-beta-slow")?),
                "--greedy" => o.greedy = true,
                "--seed" => {
                    o.seed = c_atoll(&next(&mut i, "--seed")?) as u64;
                    o.greedy = false;
                }
                "--top-k" => o.top_k = c_atoll(&next(&mut i, "--top-k")?) as i32,
                "--top-p" => o.top_p = c_atof(&next(&mut i, "--top-p")?) as f32,
                "--temperature" => o.temperature = c_atof(&next(&mut i, "--temperature")?) as f32,
                "--dump-logits" => o.dump_logits = next(&mut i, "--dump-logits")?,
                "--logits-stride" => {
                    if have_logits_stride {
                        return Err((2, "--logits-stride must be supplied only once".to_string()));
                    }
                    let v = next(&mut i, "--logits-stride")?;
                    let n = v
                        .parse::<i64>()
                        .ok()
                        .filter(|&n| n > 0 && v.bytes().all(|b| b.is_ascii_digit()));
                    let Some(stride) = n else {
                        return Err((
                            2,
                            "--logits-stride requires a positive decimal int64".to_string(),
                        ));
                    };
                    o.logits_stride = stride;
                    have_logits_stride = true;
                }
                "--dump-residual" => o.dump_residual = next(&mut i, "--dump-residual")?,
                "--dump-mixed" => o.dump_mixed = next(&mut i, "--dump-mixed")?,
                "--dump-layers" => o.dump_layers = next(&mut i, "--dump-layers")?,
                "--dump-halves" => o.dump_halves = next(&mut i, "--dump-halves")?,
                "--dump-routing" => o.dump_routing = next(&mut i, "--dump-routing")?,
                "--ple-gguf" => o.ple_gguf = next(&mut i, "--ple-gguf")?,
                "--no-ple" => o.no_ple = true,
                "--ple-io" => {
                    o.ple_io = next(&mut i, "--ple-io")?;
                    o.ple_io_explicit = true;
                }
                "--ple-row-cache" => o.ple_row_cache = c_atoll(&next(&mut i, "--ple-row-cache")?),
                "--ple-inflight" => {
                    o.ple_inflight = c_atoll(&next(&mut i, "--ple-inflight")?) as i32
                }
                "--ple-delay-us" => o.ple_delay_us = c_atof(&next(&mut i, "--ple-delay-us")?),
                "--ple-sync-submit" => o.ple_sync_submit = true,
                "--stream-token" => o.stream_token = true,
                "--check-logits" => o.check_logits = true,
                "--cpu-oracle-q8-0" => o.cpu_oracle_q8_0 = true,
                "--native" => o.native_preset = next(&mut i, "--native")?,
                "--dump-model-description" => o.dump_model_description = true,
                "--native-head-gguf" => o.native_head_gguf = next(&mut i, "--native-head-gguf")?,
                "--embd-gguf" => o.embd_gguf = next(&mut i, "--embd-gguf")?,
                "--native-dense-gguf" => o
                    .native_dense_gguf
                    .push(next(&mut i, "--native-dense-gguf")?),
                "--no-capture" => o.no_capture = true,
                "--no-pool" => o.no_pool = true,
                "--sync-every-layer" => o.sync_every_layer = true,
                "--stage-timing" => o.stage_timing = true,
                "--graph-only" => o.graph_only = true,
                "--gpu-only-full" => o.gpu_only_full = true,
                "--pool-workers" => {
                    o.pool_workers = c_atoll(&next(&mut i, "--pool-workers")?) as i32
                }
                "--pool-tasks" => {
                    let v = next(&mut i, "--pool-tasks")?;
                    let Ok(tasks) = v.parse::<i64>() else {
                        return Err((
                            2,
                            "talus generate: --pool-tasks expects an integer in 0..4096 (0 = automatic)".to_string(),
                        ));
                    };
                    if !(0..=4096).contains(&tasks) {
                        return Err((
                            2,
                            "talus generate: --pool-tasks expects an integer in 0..4096 (0 = automatic)".to_string(),
                        ));
                    }
                    o.pool_tasks = tasks as i32;
                }
                "--host-core" => {
                    let v = next(&mut i, "--host-core")?;
                    if v != "first" && v != "last" {
                        return Err((
                            2,
                            format!("talus generate: unknown --host-core value '{v}' (expected first or last)"),
                        ));
                    }
                    o.host_core = v;
                }
                "--aux-cpus" => {
                    o.aux_cpus = next(&mut i, "--aux-cpus")?;
                }
                "--pool-affinity" => {
                    let v = next(&mut i, "--pool-affinity")?;
                    o.pool_affinity = match v.as_str() {
                        "auto" => PoolAffinity::Auto,
                        "p-cores" | "pcores" => PoolAffinity::PCores,
                        "all" => PoolAffinity::All,
                        _ => {
                            return Err((
                                2,
                                format!("talus generate: unknown --pool-affinity value '{v}' (expected auto, p-cores, or all)"),
                            ));
                        }
                    };
                }
                "--no-host-worker" => o.no_host_worker = true,
                "--no-ple-prefetch" => o.no_ple_prefetch = true,
                "--coupled-draft" => o.coupled_draft = true,
                "--no-coupled-draft" => o.coupled_draft = false,
                "--expert-cache-device1" | "--expert-cache-device2" | "--expert-cache-device3" => {
                    let r = (a.as_bytes().last().copied().unwrap_or(b'1') - b'1') as usize;
                    let v = next(&mut i, a)?;
                    o.expert_cache_remote_auto[r] = v == "auto";
                    o.expert_cache_remote[r] = if v == "auto" {
                        i32::MAX
                    } else {
                        c_atoll(&v) as i32
                    };
                }
                "--prefill" => {
                    let v = next(&mut i, "--prefill")?;
                    o.prefill_auto = v == "auto" || v.starts_with("auto:");
                    let env_max = std::env::var("STRATA_PREFILL_AUTO_MAX").ok();
                    let want_max = if let Some(rest) = v.strip_prefix("auto:") {
                        c_atoll(rest)
                    } else if o.prefill_auto {
                        env_max.as_deref().map(c_atoll).unwrap_or(8192)
                    } else {
                        8192
                    };
                    o.prefill_auto_max = if want_max >= 32768 {
                        32768
                    } else if want_max >= 16384 {
                        16384
                    } else {
                        8192
                    };
                    o.prefill_chunk = if o.prefill_auto {
                        o.prefill_auto_max
                    } else {
                        c_atoll(&v)
                    };
                    let bare_auto = v == "auto" && !(o.prefill_auto && env_max.is_some());
                    o.prefill_auto_bare = bare_auto && o.prefill_auto;
                }
                "--no-split-rows" => o.no_split_rows = true,
                "--no-prefill-borrow" => o.no_prefill_borrow = true,
                "--vram-elastic" => o.vram_elastic = true,
                "--vram-segment-mib" => {
                    o.vram_segment_mib = c_atoll(&next(&mut i, "--vram-segment-mib")?)
                }
                "--prefill-until" => o.prefill_until = c_atoll(&next(&mut i, "--prefill-until")?),
                "--dump-final-r" => o.dump_final_r = next(&mut i, "--dump-final-r")?,
                "--spec" => o.spec = c_atoll(&next(&mut i, "--spec")?) as i32,
                "--batch" | "--slots" => o.batch = c_atoll(&next(&mut i, a)?) as i32,
                "--trim-stage-weights" => o.trim_stage_weights = true,
                "--batch-groups" => {
                    let bgv = next(&mut i, "--batch-groups")?;
                    o.batch_groups_set = true;
                    if bgv == "auto" {
                        o.batch_groups_auto = true;
                    } else {
                        o.batch_groups = c_atoll(&bgv) as i32;
                    }
                }
                "--batch-mtp" => o.batch_mtp = true,
                "--spec-oracle" => o.spec_oracle = next(&mut i, "--spec-oracle")?,
                "--spec-corrupt" => {
                    o.spec_corrupt = c_atoll(&next(&mut i, "--spec-corrupt")?) as i32
                }
                "--spec-follow" => o.spec_follow = next(&mut i, "--spec-follow")?,
                "--window-hashes" => o.window_hashes = next(&mut i, "--window-hashes")?,
                "--mtp" => o.mtp = next(&mut i, "--mtp")?,
                "--dflash" | "--dflash-gguf" => o.dflash = next(&mut i, a)?,
                "--drafter" => {
                    let v = next(&mut i, "--drafter")?;
                    if v != "auto" && v != "mtp" && v != "dflash" {
                        return Err((
                            2,
                            "talus generate: --drafter takes auto, mtp, or dflash".to_string(),
                        ));
                    }
                    o.drafter = v;
                }
                "--mtp-window" => o.mtp_window = c_atoll(&next(&mut i, "--mtp-window")?),
                "--pcie-frac" => o.pcie_frac = c_atof(&next(&mut i, "--pcie-frac")?),
                "--adapt-every" => o.adapt_every = c_atoll(&next(&mut i, "--adapt-every")?) as i32,
                "--adapt-decay" => o.adapt_decay = c_atof(&next(&mut i, "--adapt-decay")?) as f32,
                "--adapt-min-gain" => {
                    o.adapt_min_gain = c_atof(&next(&mut i, "--adapt-min-gain")?) as f32
                }
                "--adapt-async" => {
                    o.adapt_async = i32::from(c_atoll(&next(&mut i, "--adapt-async")?) != 0)
                }
                "--spec-min-p" => o.spec_min_p = c_atof(&next(&mut i, "--spec-min-p")?),
                "--stop-eos" => o.stop_eos = true,
                "--spec-split" => o.spec_split = true,
                "--no-spec-split" => o.spec_split = false,
                "--layer-split" => o.layer_split = next(&mut i, "--layer-split")?,
                "--split-device" => o.split_device = next(&mut i, "--split-device")?,
                "--split-skip-if-fits" => o.split_skip_if_fits = true,
                "--pcie-mode" => o.pcie_mode = next(&mut i, "--pcie-mode")?,
                "--serve" => o.serve = true,
                "--cpp-engine" | "--rust-engine" => {}
                "--fn-dump-compare" => {
                    let _ = next(&mut i, "--fn-dump-compare")?;
                    let _ = next(&mut i, "--fn-dump-compare")?;
                }
                "--vision" => o.vision = true,
                "--vision-rows-mib" => {
                    let pair = [a.to_string(), next(&mut i, "--vision-rows-mib")?];
                    let mut vcfg = talus_sched::VisionCacheConfig {
                        row_cache_mib: o.vision_rows_mib.max(0) as usize,
                    };
                    let mut j = 0usize;
                    talus_sched::parse_vision_cache_arg("talus-qwen4exp", &pair, &mut j, &mut vcfg)
                        .map_err(|e| (1, e))?;
                    o.vision_rows_mib = vcfg.row_cache_mib.min(i32::MAX as usize) as i32;
                }
                "--session-save-reclaim" => o.session_save_reclaim = true,
                "--prompt-cache" => {
                    o.prompt_cache = (c_atoll(&next(&mut i, "--prompt-cache")?) as i32).max(0)
                }
                "--conversation-cache-mib"
                | "--conversation-cache-slots"
                | "--conversation-cache-min-free-mib"
                | "--conversation-cache-min-tokens"
                | "--session-min-free-mib"
                | "--memory-limit-mib" => {
                    let v = next(&mut i, a)?;
                    let limit = if a == "--conversation-cache-slots"
                        || a == "--conversation-cache-min-tokens"
                    {
                        i64::from(i32::MAX)
                    } else {
                        i64::MAX / (1024 * 1024)
                    };
                    let Ok(number) = v.parse::<i64>() else {
                        return Err((2, format!("{a} needs a nonnegative integer within range")));
                    };
                    if number < 0 || number > limit {
                        return Err((2, format!("{a} needs a nonnegative integer within range")));
                    }
                    match a {
                        "--conversation-cache-mib" => o.conversation_cache_mib = number,
                        "--conversation-cache-min-free-mib" => {
                            o.conversation_cache_min_free_mib = number
                        }
                        "--conversation-cache-min-tokens" => {
                            o.conversation_cache_min_tokens = number
                        }
                        "--session-min-free-mib" => o.session_min_free_mib = number,
                        "--memory-limit-mib" => o.memory_limit_mib = number,
                        _ => o.conversation_cache_slots = number as i32,
                    }
                }
                "--prompt-cache-tail" => o.prompt_cache_tail = true,
                "--prompt-cache-every" => {
                    o.prompt_cache_every = c_atoll(&next(&mut i, "--prompt-cache-every")?).max(0)
                }
                "--prompt-cache-root" => {
                    o.prompt_cache_root = c_atoll(&next(&mut i, "--prompt-cache-root")?).max(0)
                }
                "--turn-token" => o.turn_token = c_atoll(&next(&mut i, "--turn-token")?),
                "--tail-role-token" => {
                    o.tail_role_token = c_atoll(&next(&mut i, "--tail-role-token")?)
                }
                "--short-read" => o.short_read = c_atoll(&next(&mut i, "--short-read")?).max(0),
                "--prefill-head-alias" => o.prefill_head_alias = true,
                "--pipeline-windows" => {
                    o.pipeline_windows =
                        (c_atoll(&next(&mut i, "--pipeline-windows")?) as i32).clamp(0, 2)
                }
                "--suffix-draft" => {
                    o.suffix_draft = (c_atoll(&next(&mut i, "--suffix-draft")?) as i32).max(0)
                }
                "--mtp-max-t" => {
                    o.mtp_max_t = (c_atoll(&next(&mut i, "--mtp-max-t")?) as i32).max(0)
                }
                "--lookup-chain" => {
                    o.lookup_chain = (c_atoll(&next(&mut i, "--lookup-chain")?) as i32).clamp(0, 7)
                }
                "--lookup-chain-min" => {
                    o.lookup_chain_min =
                        (c_atoll(&next(&mut i, "--lookup-chain-min")?) as i32).max(3)
                }
                "--mtp-hnorm" => {
                    let v = next(&mut i, "--mtp-hnorm")?;
                    if v != "pooled" && v != "stream" {
                        return Err((
                            2,
                            "talus generate: --mtp-hnorm takes pooled or stream".to_string(),
                        ));
                    }
                    o.mtp_hnorm_stream = v == "stream";
                }
                "--mtp-q4" => {
                    let v = next(&mut i, "--mtp-q4")?;
                    if v != "all" && v != "proj" && v != "head" {
                        return Err((
                            2,
                            "talus generate: --mtp-q4 takes all, proj or head".to_string(),
                        ));
                    }
                    o.mtp_q4 = v;
                }
                "--mtp-draft-vocab" => o.mtp_draft_vocab = next(&mut i, "--mtp-draft-vocab")?,
                "--control-vector" => {
                    o.cvec_files.push((next(&mut i, "--control-vector")?, 1.0));
                }
                "--control-vector-scaled" => {
                    let list = next(&mut i, "--control-vector-scaled")?;
                    for item in list.split(',') {
                        let Some(colon) = item.rfind(':') else {
                            return Err((
                                2,
                                format!(
                                    "--control-vector-scaled: expected FILE:SCALE, got '{item}'"
                                ),
                            ));
                        };
                        if colon == 0 {
                            return Err((
                                2,
                                format!(
                                    "--control-vector-scaled: expected FILE:SCALE, got '{item}'"
                                ),
                            ));
                        }
                        let scale_str = &item[colon + 1..];
                        let Ok(sc) = scale_str.parse::<f32>() else {
                            return Err((
                                2,
                                format!(
                                    "--control-vector-scaled: expected FILE:SCALE, got '{item}'"
                                ),
                            ));
                        };
                        o.cvec_files.push((item[..colon].to_string(), sc));
                    }
                }
                "--control-vector-layer-range" => {
                    o.cvec_first = c_atoll(&next(&mut i, "--control-vector-layer-range")?) as i32;
                    o.cvec_last = c_atoll(&next(&mut i, "--control-vector-layer-range")?) as i32;
                }
                "--cvec-mode" => {
                    let m = next(&mut i, "--cvec-mode")?;
                    o.cvec_mode = match m.as_str() {
                        "project" => 0,
                        "add" => 1,
                        _ => {
                            return Err((2, format!("--cvec-mode: add or project, got '{m}'")));
                        }
                    };
                }
                "--cvec-dir" => {
                    let d = next(&mut i, "--cvec-dir")?;
                    if d == "per-layer" {
                        o.cvec_single = -1;
                    } else if let Some(rest) = d.strip_prefix("single:") {
                        o.cvec_single = c_atoll(rest) as i32;
                    } else {
                        return Err((2, format!("--cvec-dir: per-layer or single:L, got '{d}'")));
                    }
                }
                "--eos-ids" => {
                    let v = next(&mut i, "--eos-ids")?;
                    o.eos_ids = parse_i64_list(&v).map_err(|e| (2, format!("--eos-ids: {e}")))?;
                    o.stop_eos = true;
                }
                "--adapt-swaps" => o.adapt_swaps = c_atoll(&next(&mut i, "--adapt-swaps")?) as i32,
                "--expert-cache-cpu-order" => o.expert_cache_cpu_order = true,
                "--expert-cache-per-layer" => o.expert_cache_per_layer = true,
                "--vram-reserve-mib" => {
                    o.vram_reserve_mib = c_atoll(&next(&mut i, "--vram-reserve-mib")?) as i32;
                    o.vram_reserve_given = true;
                }
                "--peer-device" => o.peer_device = c_atoll(&next(&mut i, "--peer-device")?) as i32,
                "--peer-reserve-mib" => {
                    o.peer_reserve_mib = c_atoll(&next(&mut i, "--peer-reserve-mib")?) as i32
                }
                "--peer-slots" => o.peer_slots = c_atoll(&next(&mut i, "--peer-slots")?),
                "--peer-adapt-swaps" => {
                    o.peer_adapt_swaps = c_atoll(&next(&mut i, "--peer-adapt-swaps")?) as i32
                }
                "--peer-prefill-rows" => {
                    o.peer_prefill_rows = c_atoll(&next(&mut i, "--peer-prefill-rows")?)
                }
                "--no-hit-poke" => o.no_hit_poke = true,
                "--expert-profile-save" => {
                    o.expert_profile_save = next(&mut i, "--expert-profile-save")?
                }
                "--expert-profile-save-every" => {
                    o.expert_profile_save_min =
                        c_atof(&next(&mut i, "--expert-profile-save-every")?)
                }
                "--gpu-stages" => o.gpu_stages = true,
                "--mmap-experts" => o.mmap_experts = true,
                "--shared-expert-arena" => {
                    o.shared_expert_arena = next(&mut i, "--shared-expert-arena")?
                }
                "--resident-cpu-experts" => {
                    o.resident_cpu_experts = true;
                    o.resident_cpu_explicit = true;
                }
                "--resident-experts" => {
                    o.mmap_experts = true;
                    o.resident_cpu_experts = true;
                    o.resident_pin = true;
                    o.resident_soft = true;
                    o.resident_headroom = 4u64 << 30;
                    if std::env::var("STRATA_RESIDENT_PIN").ok().as_deref() == Some("0") {
                        o.resident_pin = false;
                    }
                    if let Ok(v) = std::env::var("STRATA_RESIDENT_HEADROOM_GIB") {
                        let g = c_atof(&v);
                        if g >= 0.0 {
                            o.resident_headroom = (g * 1073741824.0) as u64;
                        }
                    }
                }
                "--resident-budget-gib" => {
                    let gib = c_atof(&next(&mut i, "--resident-budget-gib")?);
                    if !(gib > 0.0) {
                        return Err((
                            2,
                            "talus generate: --resident-budget-gib needs N > 0".to_string(),
                        ));
                    }
                    o.resident_budget = (gib * 1073741824.0) as u64;
                    o.mmap_experts = true;
                    o.resident_cpu_experts = true;
                    o.resident_pin = true;
                    o.resident_headroom = 4u64 << 30;
                    if std::env::var("STRATA_RESIDENT_PIN").ok().as_deref() == Some("0") {
                        o.resident_pin = false;
                    }
                    if let Ok(v) = std::env::var("STRATA_RESIDENT_HEADROOM_GIB") {
                        let g = c_atof(&v);
                        if g >= 0.0 {
                            o.resident_headroom = (g * 1073741824.0) as u64;
                        }
                    }
                }
                "--stats" => o.stats = true,
                "--shared-late" => o.shared_late = true,
                "--keep-canonical" => o.keep_canonical = true,
                "--no-token-graph" => o.no_token_graph = true,
                "--no-fused-gr" => o.no_fused_gr = true,
                "--no-fast-attn" => o.no_fast_attn = true,
                "--no-publish-kernel" => o.no_publish_kernel = true,
                "--no-fused-gdn" => o.no_fused_gdn = true,
                "--no-fast-select" => o.no_fast_select = true,
                unknown => {
                    return Err((2, format!("unknown argument: {unknown}")));
                }
            }
            i += 1;
        }

        Ok(CliOutcome::Parsed(Box::new(o)))
    }
}

/// Step 3b: pre-GPU environment setup mirrored from `generate.cpp:2562-2601` so `run_qwen4exp_cli`
/// applies it before `dlopen` and `run_with_rust_driver`.
pub fn apply_pre_gpu_env(o: &Q4CliOptions) {
    #[cfg(not(target_os = "windows"))]
    if std::env::var("STRATA_ARENA_MMAP").ok().as_deref() == Some("1")
        && std::env::var_os("GPU_PINNED_MIN_XFER_SIZE").is_none()
    {
        std::env::set_var("GPU_PINNED_MIN_XFER_SIZE", "1000000");
    }
    if std::env::var_os("CUDA_MODULE_LOADING").is_none() {
        std::env::set_var("CUDA_MODULE_LOADING", "EAGER");
    }
    if std::env::var("CUDA_LAUNCH_BLOCKING").ok().as_deref() == Some("1") {
        eprintln!(
            "warning: CUDA_LAUNCH_BLOCKING=1: the verify windows cannot run with blocking launches, so \
             the first one after a prompt hangs until the watchdog ends the engine (#1341). Unset it; \
             STRATA_PF_STEP_SYNC=1 narrows down a failing prompt step without it"
        );
    }
    if let Some(ref gpu_list) = o.gpu_list {
        std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        // Set HIP_VISIBLE_DEVICES on Linux (ROCm) and CUDA_VISIBLE_DEVICES as fallback.
        let envname = if cfg!(target_os = "linux") {
            "HIP_VISIBLE_DEVICES"
        } else {
            "CUDA_VISIBLE_DEVICES"
        };
        if let Ok(prev) = std::env::var(envname) {
            if !prev.is_empty() && prev != *gpu_list {
                eprintln!(
                    "warning: --gpu {gpu_list} overrides {envname}={prev} from the environment"
                );
            }
        }
        std::env::set_var(envname, gpu_list);
    }
}

/// Step 3c: resolve `--memory-limit-mib` (or `STRATA_MEMORY_LIMIT_MIB`, else `0` = none) into bytes.
pub fn resolve_memory_limit_bytes(o: &Q4CliOptions) -> Result<u64, (i32, String)> {
    let mib: i64 = if o.memory_limit_mib >= 0 {
        o.memory_limit_mib
    } else if let Ok(env) = std::env::var("STRATA_MEMORY_LIMIT_MIB") {
        if env.is_empty() {
            0
        } else {
            let max_mib = i64::MAX / (1024 * 1024);
            match env.parse::<i64>() {
                Ok(v) if (0..=max_mib).contains(&v) => v,
                _ => {
                    return Err((
                        2,
                        format!(
                            "STRATA_MEMORY_LIMIT_MIB needs a nonnegative integer within range (got \"{env}\")"
                        ),
                    ));
                }
            }
        }
    } else {
        0
    };
    Ok((mib as u64) << 20)
}

/// Parsed `--aux-cpus` / `STRATA_AUX_CPUS` specification (mirrors `strata::aux_cpus::Config`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AuxCpusConfig {
    pub on: bool,
    pub explicit_off: bool,
    pub use_list: bool,
    pub list: Vec<i32>,
}

/// `"24,26,30-31"` -> `Some(vec![24, 26, 30, 31])` (sorted, deduplicated). Matches `aux_cpus::parse_cpu_list`.
pub fn parse_cpu_list(text: &str) -> Option<Vec<i32>> {
    if text.is_empty() {
        return None;
    }
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    let parse_num = |idx: &mut usize| -> Option<i32> {
        if *idx >= bytes.len() || !bytes[*idx].is_ascii_digit() {
            return None;
        }
        let mut v: i64 = 0;
        while *idx < bytes.len() && bytes[*idx].is_ascii_digit() {
            v = v * 10 + i64::from(bytes[*idx] - b'0');
            if v > 100_000 {
                return None;
            }
            *idx += 1;
        }
        Some(v as i32)
    };
    loop {
        let lo = parse_num(&mut i)?;
        let hi = if i < bytes.len() && bytes[i] == b'-' {
            i += 1;
            let h = parse_num(&mut i)?;
            if h < lo {
                return None;
            }
            h
        } else {
            lo
        };
        for c in lo..=hi {
            out.push(c);
        }
        if i == bytes.len() {
            break;
        }
        if bytes[i] != b',' {
            return None;
        }
        i += 1;
    }
    out.sort_unstable();
    out.dedup();
    Some(out)
}

/// Parse `--aux-cpus` / `STRATA_AUX_CPUS` (`""`, `"off"`, `"auto"`, or CPU list).
pub fn parse_aux_cpus_spec(spec: &str) -> Result<AuxCpusConfig, String> {
    if spec.is_empty() {
        return Ok(AuxCpusConfig::default());
    }
    if spec == "off" {
        return Ok(AuxCpusConfig {
            explicit_off: true,
            ..Default::default()
        });
    }
    if spec == "auto" {
        return Ok(AuxCpusConfig {
            on: true,
            ..Default::default()
        });
    }
    let list = parse_cpu_list(spec).ok_or_else(|| {
        format!("--aux-cpus takes off, auto or a CPU list such as 24,26 or 24-27 (got '{spec}')")
    })?;
    Ok(AuxCpusConfig {
        on: true,
        use_list: true,
        list,
        ..Default::default()
    })
}

/// Step 3d: validate `--aux-cpus` / `STRATA_AUX_CPUS` and `--host-core` / `STRATA_HOST_CORE`.
pub fn validate_host_core_and_aux_cpus(o: &Q4CliOptions) -> Result<AuxCpusConfig, (i32, String)> {
    let ac = if !o.aux_cpus.is_empty() {
        o.aux_cpus.clone()
    } else {
        std::env::var("STRATA_AUX_CPUS").unwrap_or_default()
    };
    let cfg = parse_aux_cpus_spec(&ac)
        .map_err(|e| (2, format!("talus generate: STRATA_AUX_CPUS: {e}")))?;
    Ok(cfg)
}

/// RoPE scaling type (mirrors `strata::kernels::RopeScalingType`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RopeScalingType {
    #[default]
    None,
    Linear,
    YaRn,
}

/// Resolved RoPE scaling configuration (mirrors `strata::kernels::RopeScaling`).
#[derive(Debug, Clone, PartialEq)]
pub struct RopeScalingConfig {
    pub kind: RopeScalingType,
    pub factor: f64,
    pub freq_base: f64,
    pub orig_ctx: f64,
    pub freq_scale_in: f64,
    pub ext_factor: f64,
    pub attn_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

impl Default for RopeScalingConfig {
    fn default() -> Self {
        Self {
            kind: RopeScalingType::None,
            factor: 1.0,
            freq_base: 1e7,
            orig_ctx: 262_144.0,
            freq_scale_in: 0.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }
}

impl RopeScalingConfig {
    pub fn freq_scale(&self) -> f64 {
        if self.freq_scale_in > 0.0 {
            self.freq_scale_in
        } else {
            1.0 / self.factor
        }
    }

    pub fn mscale(&self) -> f64 {
        if self.kind == RopeScalingType::YaRn && self.ext_factor != 0.0 && self.factor > 1.0 {
            (0.1 * self.factor.ln() + 1.0) * self.attn_factor
        } else {
            self.attn_factor
        }
    }

    /// Resolve CLI flags over optional GGUF metadata keys (`generate.cpp:3792-3850`).
    pub fn resolve(
        o: &Q4CliOptions,
        gguf_type: &str,
        gguf_base: f64,
        gguf_factor: f64,
        gguf_orig_ctx: f64,
    ) -> Result<Self, (i32, String)> {
        let mut cfg = Self::default();
        if !o.rope_scaling.is_empty() {
            cfg.kind = match o.rope_scaling.as_str() {
                "linear" => RopeScalingType::Linear,
                "yarn" => RopeScalingType::YaRn,
                "none" => RopeScalingType::None,
                other => {
                    return Err((
                        2,
                        format!("talus generate: --rope-scaling must be none, linear or yarn (got '{other}')"),
                    ));
                }
            };
        } else if !gguf_type.is_empty() {
            cfg.kind = match gguf_type {
                "linear" => RopeScalingType::Linear,
                "yarn" => RopeScalingType::YaRn,
                "none" => RopeScalingType::None,
                other => {
                    return Err((
                        2,
                        format!(
                            "talus generate: {} carries rope.scaling.type '{other}' - none, linear or yarn only",
                            o.native_preset
                        ),
                    ));
                }
            };
        }
        if o.rope_scale > 0.0 {
            cfg.factor = o.rope_scale;
        } else if gguf_factor > 1.0 {
            cfg.factor = gguf_factor;
        }
        if o.rope_freq_base > 0.0 {
            cfg.freq_base = o.rope_freq_base;
        } else if gguf_base > 1.0 {
            cfg.freq_base = gguf_base;
        }
        if o.yarn_orig_ctx > 0.0 {
            cfg.orig_ctx = o.yarn_orig_ctx;
        } else if gguf_orig_ctx >= 1.0 {
            cfg.orig_ctx = gguf_orig_ctx;
        }
        cfg.freq_scale_in = o.rope_freq_scale;
        cfg.ext_factor = if o.yarn_ext_factor >= 0.0 {
            o.yarn_ext_factor
        } else if cfg.kind == RopeScalingType::YaRn {
            1.0
        } else {
            0.0
        };
        cfg.attn_factor = o.yarn_attn_factor;
        cfg.beta_fast = o.yarn_beta_fast;
        cfg.beta_slow = o.yarn_beta_slow;
        if cfg.kind == RopeScalingType::None {
            let base = cfg.freq_base;
            cfg = Self {
                freq_base: base,
                ..Self::default()
            };
        }
        if !cfg.factor.is_finite()
            || cfg.factor < 1.0
            || !cfg.freq_scale().is_finite()
            || cfg.freq_scale() <= 0.0
            || !cfg.freq_base.is_finite()
            || cfg.freq_base <= 1.0
        {
            return Err((
                2,
                format!(
                    "talus generate: invalid rope scaling configuration (factor {}, freq_scale {}, base {})",
                    cfg.factor,
                    cfg.freq_scale(),
                    cfg.freq_base
                ),
            ));
        }
        Ok(cfg)
    }
}

/// Step 3d: resolve model geometry from `--native` GGUF metadata (or reference defaults for canonical packs),
/// mirroring `resolve_model_description` (`src/program/generate.cpp:1877`).
pub fn resolve_model_description(
    o: &Q4CliOptions,
) -> Result<super::skeleton::Qwen4ExpModelConfig, (i32, String)> {
    if o.native_preset.is_empty() {
        return Ok(super::skeleton::Qwen4ExpModelConfig::default());
    }
    let path = std::path::Path::new(&o.native_preset);
    let file =
        talus_gguf::GgufFile::open(path).map_err(|e| (2, format!("{}: {e}", o.native_preset)))?;
    let arch = file.get_str("general.architecture");
    if let Some(a) = arch {
        if a != super::cli::ARCH_NAME && a != "qwen35moe" {
            return Err((
                2,
                format!(
                    "{}: unexpected architecture '{a}' (expected {})",
                    o.native_preset,
                    super::cli::ARCH_NAME
                ),
            ));
        }
    }
    let cfg = super::skeleton::Qwen4ExpModelConfig::from_gguf_file(&file);
    let prefix = arch.unwrap_or(super::cli::ARCH_NAME);
    let gguf_type = file
        .get_str(&format!("{prefix}.rope.scaling.type"))
        .unwrap_or("");
    let gguf_base = file
        .get_f64(&format!("{prefix}.rope.freq_base"))
        .unwrap_or(0.0);
    let gguf_factor = file
        .get_f64(&format!("{prefix}.rope.scaling.factor"))
        .unwrap_or(0.0);
    let gguf_orig_ctx = file
        .get_u64(&format!("{prefix}.rope.scaling.original_context_length"))
        .map(|v| v as f64)
        .unwrap_or(0.0);
    let _ = RopeScalingConfig::resolve(o, gguf_type, gguf_base, gguf_factor, gguf_orig_ctx)?;
    if !o.ple_gguf.is_empty() && o.ple_gguf != o.native_preset {
        let ple_path = std::path::Path::new(&o.ple_gguf);
        let _ = talus_gguf::GgufFile::open(ple_path)
            .map_err(|e| (2, format!("{}: {e}", o.ple_gguf)))?;
    }
    Ok(cfg)
}

/// Step 3e: validate expert-arena / resident-CPU / remote-cache option combinations
/// (mirrors `src/program/generate.cpp:3227-3242`).
pub fn validate_expert_and_arena_options(o: &Q4CliOptions) -> Result<(), (i32, String)> {
    if o.mmap_experts && !o.shared_expert_arena.is_empty() {
        return Err((
            2,
            "talus generate: --shared-expert-arena backs the resident arena and cannot be used with --mmap-experts".to_string(),
        ));
    }
    if o.resident_cpu_experts && (!o.mmap_experts || o.expert_profile.is_empty()) {
        return Err((
            2,
            "talus generate: --resident-cpu-experts requires --mmap-experts and a static --expert-profile".to_string(),
        ));
    }
    let remote_caches = o.expert_cache_remote.iter().any(|&c| c > 0);
    if o.resident_cpu_experts && remote_caches {
        return Err((
            2,
            "talus generate: --resident-cpu-experts does not support remote expert caches"
                .to_string(),
        ));
    }
    Ok(())
}

/// Step 3f: validate `--kv`, `--ple-io`, and `--pcie-mode` values.
pub fn validate_kv_and_ple_options(o: &Q4CliOptions) -> Result<(), (i32, String)> {
    if talus_core_api::KvFormat::parse(&o.kv).is_err() {
        return Err((
            2,
            format!(
                "talus generate: unknown --kv value '{}' (expected fp16, int8, q4_0, k8v4, rht_k4v4, rht_k4v2, or rht_k2v2)",
                o.kv
            ),
        ));
    }
    if !matches!(o.ple_io.as_str(), "direct" | "mmap" | "ram") {
        return Err((
            2,
            format!(
                "talus generate: unknown --ple-io value '{}' (expected direct, mmap, or ram)",
                o.ple_io
            ),
        ));
    }
    if !matches!(o.pcie_mode.as_str(), "auto" | "dma" | "kernel" | "direct") {
        return Err((
            2,
            format!(
                "talus generate: unknown --pcie-mode value '{}' (expected auto, dma, kernel, or direct)",
                o.pcie_mode
            ),
        ));
    }
    Ok(())
}

/// Step 3f: normalize `prefill_auto` / `STRATA_NO_PREFILL_BORROW` and validate `--tokens`
/// (mirrors `src/program/generate.cpp:3341-3364`).
pub fn finalize_tokens_and_prefill_options(o: &mut Q4CliOptions) -> Result<(), (i32, String)> {
    if std::env::var("STRATA_NO_PREFILL_BORROW")
        .ok()
        .is_some_and(|v| !v.is_empty() && v != "0")
    {
        o.no_prefill_borrow = true;
    }
    if o.prefill_auto && (o.no_prefill_borrow || o.expert_profile.is_empty()) {
        o.prefill_auto = false;
        o.prefill_chunk = if o.no_prefill_borrow && o.prefill_auto_max > 0 {
            o.prefill_auto_max
        } else {
            2048
        };
    }
    if o.tokens.is_empty() && o.serve {
        o.tokens = vec![248045];
        o.max_new = 1;
        o.stop_eos = true;
    }
    if o.tokens.is_empty() && o.dump_model_description {
        o.tokens = vec![0];
        o.max_new = 1;
    }
    if o.tokens.is_empty() {
        return Err((
            2,
            "talus generate: --tokens is required (this build has no tokenizer; pass --serve or --tokens)".to_string(),
        ));
    }
    Ok(())
}

/// Step 3g: validate RoPE scaling, sampling, remote-cache, and context/PLE bounds
/// (mirrors `src/program/generate.cpp:3498-3593`).
pub fn validate_rope_sampling_and_context(o: &Q4CliOptions) -> Result<(), (i32, String)> {
    if o.logits_stride > 1 && (o.max_new != 1 || o.dump_logits.is_empty()) {
        return Err((
            2,
            "talus generate: --logits-stride > 1 requires --max-new 1 and --dump-logits"
                .to_string(),
        ));
    }
    if o.no_ple && !o.ple_gguf.is_empty() {
        return Err((
            2,
            "talus generate: --no-ple and --ple-gguf are mutually exclusive".to_string(),
        ));
    }
    if o.native_ple_postops && o.no_ple {
        return Err((
            2,
            "talus generate: --native-ple-postops requires PLE enabled".to_string(),
        ));
    }
    if o.max_context > i64::from(i32::MAX) - 8 {
        return Err((
            2,
            "talus generate: --max-context must be below 2^31".to_string(),
        ));
    }
    if o.max_new <= 0
        || o.max_context <= 0
        || o.max_new > o.max_context
        || o.tokens.len() > (o.max_context - o.max_new) as usize
    {
        return Err((
            2,
            "talus generate: positive --max-new and --max-context must fit the prompt and generation"
                .to_string(),
        ));
    }
    if !matches!(o.rope_scaling.as_str(), "" | "none" | "linear" | "yarn") {
        return Err((
            2,
            format!(
                "talus generate: --rope-scaling must be none, linear or yarn (got '{}')",
                o.rope_scaling
            ),
        ));
    }
    for v in [
        o.rope_scale,
        o.rope_freq_base,
        o.rope_freq_scale,
        o.yarn_orig_ctx,
        o.yarn_ext_factor,
        o.yarn_attn_factor,
        o.yarn_beta_fast,
        o.yarn_beta_slow,
    ] {
        if !v.is_finite() {
            return Err((
                2,
                format!("talus generate: a rope scaling knob is not a finite number ({v})"),
            ));
        }
    }
    if o.rope_scale != 0.0 && o.rope_scale < 1.0 {
        return Err((
            2,
            format!(
                "talus generate: --rope-scale {} must be >= 1 (it extends the context, not shrinks it)",
                o.rope_scale
            ),
        ));
    }
    if o.rope_freq_base != 0.0 && o.rope_freq_base <= 1.0 {
        return Err((
            2,
            "talus generate: --rope-freq-base must be a base above 1 (0 = the model's)".to_string(),
        ));
    }
    if o.rope_freq_scale < 0.0
        || o.yarn_orig_ctx < 0.0
        || o.yarn_ext_factor < -1.0
        || o.yarn_attn_factor <= 0.0
        || o.yarn_beta_fast <= 0.0
        || o.yarn_beta_slow <= 0.0
    {
        return Err((
            2,
            "talus generate: invalid rope scaling knob (see usage: --yarn-ext-factor <0 = auto, --yarn-orig-ctx 0 = default, the rest positive)".to_string(),
        ));
    }
    if !o.temperature.is_finite()
        || o.temperature < 0.0
        || !o.top_p.is_finite()
        || o.top_p <= 0.0
        || o.top_p > 1.0
        || o.top_k < 0
        || o.expert_cache < -1
        || o.pool_workers < 0
        || o.expert_cache_remote.iter().any(|&s| s < 0)
        || (o.expert_cache_remote[1] > 0 && o.expert_cache_remote[0] == 0)
        || (o.expert_cache_remote[2] > 0 && o.expert_cache_remote[1] == 0)
    {
        return Err((
            2,
            "talus generate: invalid sampling or resource parameter".to_string(),
        ));
    }
    if o.peer_device >= 1 && (!o.layer_split.is_empty() || o.expert_cache_remote[0] > 0) {
        return Err((
            2,
            if !o.layer_split.is_empty() {
                "talus generate: --peer-device cannot be combined with --layer-split (use one or the other)".to_string()
            } else {
                "talus generate: --peer-device cannot be combined with --expert-cache-device1..3 (the peer tier already caches experts there)".to_string()
            },
        ));
    }
    if o.native_flash_attn_short && o.max_context > 256 {
        return Err((
            2,
            "talus generate: --native-flash-attn-short requires --max-context <=256".to_string(),
        ));
    }
    if o.native_flash_attn_short && (o.gpu_only_full || o.graph_only || o.gpu_stages) {
        return Err((
            2,
            "talus generate: --native-flash-attn-short requires the normal decode loop for status validation".to_string(),
        ));
    }
    let multi_gpu = !o.layer_split.is_empty() && o.split_device != "0";
    if multi_gpu && (o.gpu_only_full || o.gpu_stages) {
        return Err((
            2,
            "talus generate: --gpu-only-full and --gpu-stages replay the whole model through one session, which a layer split does not have; run them without --layer-split".to_string(),
        ));
    }
    if o.native_ple_key && (o.native_dense_gguf.is_empty() || o.no_ple) {
        return Err((
            2,
            "talus generate: --native-ple-key requires PLE and --native-dense-gguf".to_string(),
        ));
    }
    if o.cpu_oracle_q8_0 && (o.expert_cache != 0 || !o.expert_profile.is_empty()) {
        return Err((
            2,
            "talus generate: --cpu-oracle-q8-0 cannot be combined with --expert-cache or --expert-profile until the GPU expert contract matches".to_string(),
        ));
    }
    if !o.native_head_gguf.is_empty() && !o.stream_token {
        return Err((2, "--native-head-gguf requires --stream-token".to_string()));
    }
    Ok(())
}

/// Step 3i: check CPU ISA requirements (`AVX2 + FMA + F16C` on x86_64, mirroring `generate.cpp:3639-3647`),
/// log the resolved model description (`generate.cpp:3678-3683`), and verify `<pack>/index.txt` parses cleanly.
pub fn validate_isa_and_pack(
    o: &Q4CliOptions,
    cfg: &super::skeleton::Qwen4ExpModelConfig,
) -> Result<(), (i32, String)> {
    #[cfg(target_arch = "x86_64")]
    {
        let isa_floor = std::env::var("STRATA_ISA_FLOOR").unwrap_or_default();
        if isa_floor.is_empty()
            && !(std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c"))
        {
            return Err((
                2,
                "talus generate: this CPU does not support AVX2 with FMA and F16C, which this engine's CPU expert kernels need".to_string(),
            ));
        }
    }
    eprintln!(
        "talus generate: model qwen4exp: {} layers ({} gdn / {} qsa), n_embd {}, {} experts top-{}{}",
        cfg.n_layers,
        cfg.n_gdn_layers(),
        cfg.n_qsa_layers(),
        cfg.n_embd,
        cfg.n_expert,
        cfg.n_expert_used,
        if o.native_preset.is_empty() {
            " (reference description: the pack carries no GGUF)"
        } else {
            ""
        }
    );
    if !o.pack.is_empty() {
        let pack_dir = std::path::Path::new(&o.pack);
        if pack_dir.join("index.txt").exists() {
            super::weights::pack::PackIndex::open(&o.pack)
                .map_err(|e| (1, format!("talus generate: pack index: {e}")))?;
        }
        if pack_dir.join("native_experts.txt").exists() {
            let lay = super::weights::pack::NativeExpertsLayout::open(&o.pack)
                .map_err(|e| (1, format!("talus generate: {e}")))?;
            if lay.rows.len() as i64 != cfg.n_layers {
                return Err((
                    1,
                    format!(
                        "talus generate: native_experts.txt has {} layers, expected {}",
                        lay.rows.len(),
                        cfg.n_layers
                    ),
                ));
            }
            validate_native_pack_options(o)?;
        }
    }
    Ok(())
}

/// Step 3l: validate native (IQ) pack CLI requirements (`generate.cpp:3874-3880`).
pub fn validate_native_pack_options(o: &Q4CliOptions) -> Result<(), (i32, String)> {
    if o.native_preset.is_empty()
        || o.spec < 2
        || o.keep_canonical
        || (o.prefill_chunk <= 0 && o.tokens.len() > 1)
    {
        return Err((
            2,
            format!(
                "talus generate: {} is a native (IQ) pack: it needs --native SHARD1, --spec T (T >= 2) and --prefill CHUNK",
                o.pack
            ),
        ));
    }
    Ok(())
}

/// Step 3c/3d: apply pre-GPU host/device setup mirrored from `generate.cpp:2602-2623, 3082-3135`:
/// - validate `--aux-cpus` / `STRATA_AUX_CPUS`
/// - `talus_hip::apply_default_device_schedule_flags_all()` (blocking sync unless `*_HIP_SPIN=1`)
/// - `--memory-limit-mib` / `STRATA_MEMORY_LIMIT_MIB` validation + memory guard telemetry line
/// - warning when `--conversation-cache-mib > 0` is disabled by `--prompt-cache 0` or
///   `--conversation-cache-slots 0`
pub fn apply_pre_gpu_host_setup(o: &Q4CliOptions) -> Result<u64, (i32, String)> {
    let _ = validate_host_core_and_aux_cpus(o)?;
    let limit_bytes = resolve_memory_limit_bytes(o)?;
    if o.serve || limit_bytes > 0 {
        const GIB: f64 = 1073741824.0;
        match super::conv_state::memory::sample_host_memory(limit_bytes) {
            None => {
                eprintln!(
                    "talus generate: memory guard: the available RAM cannot be read; parking and session \
                     save/restore are refused"
                );
            }
            Some(mem) => {
                let mib_note = if limit_bytes > 0 {
                    format!(", --memory-limit-mib {}", limit_bytes >> 20)
                } else {
                    String::new()
                };
                eprintln!(
                    "talus generate: memory guard: limit {:.1} GiB (source: {}), current {:.1} GiB, \
                     reclaimable cache credited {:.1} GiB; available {:.1} GiB (MemAvailable {:.1} GiB{mib_note}), \
                     floor {} MiB",
                    mem.limit as f64 / GIB,
                    mem.source.name(),
                    mem.current as f64 / GIB,
                    mem.credit as f64 / GIB,
                    mem.available as f64 / GIB,
                    mem.mem_available as f64 / GIB,
                    o.conversation_cache_min_free_mib,
                );
            }
        }
    }
    if o.serve
        && o.conversation_cache_mib > 0
        && (o.prompt_cache == 0 || o.conversation_cache_slots == 0)
    {
        eprintln!(
            "talus serve: warning: conversation caching is disabled by {}",
            if o.prompt_cache == 0 {
                "--prompt-cache 0"
            } else {
                "--conversation-cache-slots 0"
            }
        );
    }
    talus_hip::apply_default_device_schedule_flags_all();
    Ok(limit_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_version_and_families() {
        assert_eq!(
            Q4CliOptions::parse(&["talus", "--version"]).unwrap(),
            CliOutcome::Version
        );
        assert_eq!(
            Q4CliOptions::parse(&["talus", "-V"]).unwrap(),
            CliOutcome::Version
        );
        assert_eq!(
            Q4CliOptions::parse(&["talus", "--families"]).unwrap(),
            CliOutcome::Families
        );
    }

    #[test]
    fn parses_slim_serve_flags() {
        let argv = [
            "talus",
            "--serve",
            "--native",
            "/tmp/model.gguf",
            "--pack",
            "/tmp/pack",
            "--max-context",
            "131072",
            "--kv-pool-tokens",
            "262144",
            "--kv-grow",
            "--kv-idle-evict",
            "30",
            "--batch",
            "8",
            "--batch-mtp",
            "--mtp",
            "/tmp/mtp",
            "--spec",
            "4",
            "--prefill",
            "auto:16384",
            "--vision",
            "--eos-ids",
            "248044,248046",
        ];
        let CliOutcome::Parsed(o) = Q4CliOptions::parse(&argv).unwrap() else {
            panic!("expected Parsed");
        };
        assert!(o.serve);
        assert_eq!(o.native_preset, "/tmp/model.gguf");
        assert_eq!(o.pack, "/tmp/pack");
        assert_eq!(o.max_context, 131072);
        assert_eq!(o.kv_pool_tokens, 262144);
        assert!(o.kv_grow);
        assert_eq!(o.kv_idle_evict_s, 30);
        assert_eq!(o.batch, 8);
        assert!(o.batch_mtp);
        assert_eq!(o.mtp, "/tmp/mtp");
        assert_eq!(o.spec, 4);
        assert!(o.prefill_auto);
        assert_eq!(o.prefill_auto_max, 16384);
        assert_eq!(o.prefill_chunk, 16384);
        assert!(o.vision);
        assert!(o.stop_eos);
        assert_eq!(o.eos_ids, vec![248044, 248046]);
    }

    #[test]
    fn parses_control_vector_scaled_windows_colon() {
        let argv = [
            "talus",
            "--control-vector-scaled",
            r"C:\vec\a.gguf:0.75,/tmp/b.gguf:-0.5",
        ];
        let CliOutcome::Parsed(o) = Q4CliOptions::parse(&argv).unwrap() else {
            panic!("expected Parsed");
        };
        assert_eq!(
            o.cvec_files,
            vec![
                (r"C:\vec\a.gguf".to_string(), 0.75),
                ("/tmp/b.gguf".to_string(), -0.5),
            ]
        );
    }

    #[test]
    fn rejects_unknown_flag() {
        let err = Q4CliOptions::parse(&["talus", "--max-neww", "16"]).unwrap_err();
        assert_eq!(err.0, 2);
        assert!(err.1.contains("unknown argument: --max-neww"));
    }

    #[test]
    fn resolves_explicit_memory_limit_bytes() {
        let CliOutcome::Parsed(o) =
            Q4CliOptions::parse(&["talus", "--memory-limit-mib", "4096"]).unwrap()
        else {
            panic!("expected Parsed");
        };
        assert_eq!(resolve_memory_limit_bytes(&o).unwrap(), 4096u64 << 20);
    }

    #[test]
    fn parses_cpu_list_and_aux_cpus_spec() {
        assert_eq!(parse_cpu_list("24,26,30-31,26"), Some(vec![24, 26, 30, 31]));
        assert_eq!(parse_cpu_list("31-30"), None);
        assert_eq!(parse_cpu_list(""), None);
        assert_eq!(parse_cpu_list("abc"), None);
        assert_eq!(
            parse_aux_cpus_spec("off").unwrap(),
            AuxCpusConfig {
                explicit_off: true,
                ..Default::default()
            }
        );
        assert_eq!(
            parse_aux_cpus_spec("auto").unwrap(),
            AuxCpusConfig {
                on: true,
                ..Default::default()
            }
        );
        assert_eq!(
            parse_aux_cpus_spec("4-6,2").unwrap(),
            AuxCpusConfig {
                on: true,
                use_list: true,
                list: vec![2, 4, 5, 6],
                ..Default::default()
            }
        );
        assert!(parse_aux_cpus_spec("bad-spec").is_err());
    }

    #[test]
    fn validates_expert_and_arena_combinations() {
        let CliOutcome::Parsed(mut o) = Q4CliOptions::parse(&["talus", "--mmap-experts"]).unwrap()
        else {
            panic!("expected Parsed");
        };
        o.shared_expert_arena = "/tmp/arena".to_string();
        assert!(validate_expert_and_arena_options(&o).is_err());

        let CliOutcome::Parsed(o2) =
            Q4CliOptions::parse(&["talus", "--resident-cpu-experts"]).unwrap()
        else {
            panic!("expected Parsed");
        };
        assert!(validate_expert_and_arena_options(&o2).is_err());

        let CliOutcome::Parsed(o3) = Q4CliOptions::parse(&[
            "talus",
            "--mmap-experts",
            "--resident-cpu-experts",
            "--expert-profile",
            "/tmp/prof.bin",
            "--expert-cache-device1",
            "100",
        ])
        .unwrap() else {
            panic!("expected Parsed");
        };
        assert!(validate_expert_and_arena_options(&o3).is_err());

        let CliOutcome::Parsed(o4) = Q4CliOptions::parse(&[
            "talus",
            "--mmap-experts",
            "--resident-cpu-experts",
            "--expert-profile",
            "/tmp/prof.bin",
        ])
        .unwrap() else {
            panic!("expected Parsed");
        };
        assert!(validate_expert_and_arena_options(&o4).is_ok());
    }

    #[test]
    fn validates_kv_ple_pcie_and_tokens() {
        let CliOutcome::Parsed(mut o) = Q4CliOptions::parse(&["talus", "--serve"]).unwrap() else {
            panic!("expected Parsed");
        };
        assert!(validate_kv_and_ple_options(&o).is_ok());
        assert!(finalize_tokens_and_prefill_options(&mut o).is_ok());
        assert_eq!(o.tokens, vec![248045]);
        assert!(o.stop_eos);

        o.kv = "badkv".to_string();
        assert!(validate_kv_and_ple_options(&o).is_err());
        for valid in ["rht_k4v4", "rht_k4v2", "rht_k2v2", "k8v4"] {
            o.kv = valid.to_string();
            assert!(validate_kv_and_ple_options(&o).is_ok());
        }
        o.ple_io = "badio".to_string();
        assert!(validate_kv_and_ple_options(&o).is_err());
        o.ple_io = "ram".to_string();
        o.pcie_mode = "badmode".to_string();
        assert!(validate_kv_and_ple_options(&o).is_err());
        o.pcie_mode = "direct".to_string();
        assert!(validate_kv_and_ple_options(&o).is_ok());

        let CliOutcome::Parsed(mut no_tok) = Q4CliOptions::parse(&["talus"]).unwrap() else {
            panic!("expected Parsed");
        };
        assert!(finalize_tokens_and_prefill_options(&mut no_tok).is_err());
    }

    #[test]
    fn validates_rope_sampling_and_context_bounds() {
        let CliOutcome::Parsed(mut o) = Q4CliOptions::parse(&["talus", "--serve"]).unwrap() else {
            panic!("expected Parsed");
        };
        finalize_tokens_and_prefill_options(&mut o).unwrap();
        assert!(validate_rope_sampling_and_context(&o).is_ok());

        o.rope_scaling = "bogus".to_string();
        assert!(validate_rope_sampling_and_context(&o).is_err());
        o.rope_scaling = "yarn".to_string();
        o.rope_scale = 0.5;
        assert!(validate_rope_sampling_and_context(&o).is_err());
        o.rope_scale = 2.0;
        o.top_p = 1.5;
        assert!(validate_rope_sampling_and_context(&o).is_err());
        o.top_p = 0.95;
        o.expert_cache_remote[1] = 16;
        assert!(validate_rope_sampling_and_context(&o).is_err());
        o.expert_cache_remote[0] = 16;
        assert!(validate_rope_sampling_and_context(&o).is_ok());
        o.peer_device = 1;
        assert!(validate_rope_sampling_and_context(&o).is_err());
        o.peer_device = -1;
        o.native_ple_key = true;
        assert!(validate_rope_sampling_and_context(&o).is_err());
        o.native_ple_key = false;
        o.cpu_oracle_q8_0 = true;
        o.expert_cache = 16;
        assert!(validate_rope_sampling_and_context(&o).is_err());
        o.expert_cache = 0;
        o.native_flash_attn_short = true;
        o.max_context = 128;
        o.graph_only = true;
        assert!(validate_rope_sampling_and_context(&o).is_err());
        o.graph_only = false;
        assert!(validate_rope_sampling_and_context(&o).is_ok());
    }

    #[test]
    fn resolves_rope_scaling_precedence() {
        let CliOutcome::Parsed(o) = Q4CliOptions::parse(&["talus", "--serve"]).unwrap() else {
            panic!("expected Parsed");
        };
        let from_gguf = RopeScalingConfig::resolve(&o, "yarn", 5e6, 4.0, 131_072.0).unwrap();
        assert_eq!(from_gguf.kind, RopeScalingType::YaRn);
        assert_eq!(from_gguf.factor, 4.0);
        assert_eq!(from_gguf.freq_base, 5e6);
        assert_eq!(from_gguf.orig_ctx, 131_072.0);
        assert_eq!(from_gguf.ext_factor, 1.0);

        let CliOutcome::Parsed(opt_out) = Q4CliOptions::parse(&[
            "talus",
            "--serve",
            "--rope-scaling",
            "none",
            "--rope-scale",
            "8.0",
        ])
        .unwrap() else {
            panic!("expected Parsed");
        };
        let none = RopeScalingConfig::resolve(&opt_out, "yarn", 5e6, 4.0, 131_072.0).unwrap();
        assert_eq!(none.kind, RopeScalingType::None);
        assert_eq!(none.factor, 1.0);
        assert_eq!(none.freq_base, 5e6);

        assert!(RopeScalingConfig::resolve(&o, "bogus", 0.0, 0.0, 0.0).is_err());
    }

    #[test]
    fn validates_native_pack_and_mscale() {
        let CliOutcome::Parsed(mut o) = Q4CliOptions::parse(&[
            "talus",
            "--serve",
            "--pack",
            "/tmp/p",
            "--native",
            "/tmp/m.gguf",
            "--spec",
            "4",
            "--prefill",
            "8192",
        ])
        .unwrap() else {
            panic!("expected Parsed");
        };
        assert!(validate_native_pack_options(&o).is_ok());
        o.spec = 1;
        assert!(validate_native_pack_options(&o).is_err());
        o.spec = 4;
        o.keep_canonical = true;
        assert!(validate_native_pack_options(&o).is_err());

        let yarn = RopeScalingConfig {
            kind: RopeScalingType::YaRn,
            factor: 4.0,
            ext_factor: 1.0,
            attn_factor: 1.0,
            ..Default::default()
        };
        assert!((yarn.mscale() - (0.1 * 4.0_f64.ln() + 1.0)).abs() < 1e-12);
        assert_eq!(RopeScalingConfig::default().mscale(), 1.0);
    }
}
