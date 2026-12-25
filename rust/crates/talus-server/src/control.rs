//! talus-tui support: a compact status snapshot and a small control endpoint.
//!
//! - `GET /v1/talus/status`: what the TUI's status screen shows, built from counters the server already keeps
//!   (no engine call, nothing per token). The TUI polls it every one to two seconds.
//! - `GET /v1/talus/presets`: which models have a run config in the control directory, and the current selection.
//! - `POST /v1/talus/apply`: switch the model and/or its tuning. Off unless the server runs with `--control-dir DIR`.
//!   The body names a model id and option choices from `talus-presets`; the server builds the new run config from
//!   `DIR/<model-id>.json` (installed by the operator) plus the catalog's edits, writes `DIR/active.json`, stops the
//!   engine and re-executes itself with `--config DIR/active.json`. A client can never send raw arguments or
//!   environment variables. Only from this computer unless the server has an API key.

use crate::engine::EngineError;
use crate::json::{unix_timestamp_secs, JsonValue};
use crate::server::ServiceState;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use talus_presets::{apply_edits, describe_edit, Bind, Selection, MIN_API_KEY_LEN};

/// The generated run config in the control directory.
pub const ACTIVE_CONFIG: &str = "active.json";
/// The last run config that started (the fallback when a new one fails to start).
pub const LAST_GOOD_CONFIG: &str = "last-good.json";
/// Why the last applied config failed to start (cleared by the next apply).
pub const LAST_ERROR: &str = "last-error.json";
/// Key of the TUI's selection record inside `active.json` (ignored by the run-config parser).
pub const SELECTION_KEY: &str = "_talus_tui";
/// How long a restart waits for running requests to finish.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(120);
/// Recent requests in the status snapshot.
const RECENT: usize = 20;

type RestartHook = Box<dyn Fn(&Path) + Send + Sync>;

pub struct ControlState {
    pub dir: Option<PathBuf>,
    pub restarting: AtomicBool,
    hook: Mutex<Option<RestartHook>>,
}

impl ControlState {
    pub fn new(dir: Option<PathBuf>) -> Self {
        Self {
            dir,
            restarting: AtomicBool::new(false),
            hook: Mutex::new(None),
        }
    }

    /// Replace the restart (engine shutdown + re-exec) with `f`, called with the new run config's path. For tests.
    pub fn set_restart_hook(&self, f: impl Fn(&Path) + Send + Sync + 'static) {
        *self.hook.lock().unwrap() = Some(Box::new(f));
    }
}

pub struct PostReply {
    pub code: u16,
    pub body: JsonValue,
    /// Restart with this run config once the reply is sent.
    pub restart: Option<PathBuf>,
}

fn error(code: u16, msg: impl Into<String>) -> PostReply {
    PostReply {
        code,
        body: JsonValue::obj(vec![(
            "error",
            JsonValue::obj(vec![
                ("type", JsonValue::from("invalid_request_error")),
                ("message", JsonValue::from(msg.into())),
            ]),
        )]),
        restart: None,
    }
}

/// `MemAvailable` and `MemTotal` in KiB from `/proc/meminfo` text.
pub fn parse_meminfo(text: &str) -> Option<(u64, u64)> {
    let field = |name: &str| -> Option<u64> {
        text.lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l[name.len()..].split_whitespace().next())
            .and_then(|v| v.parse().ok())
    };
    Some((field("MemAvailable:")?, field("MemTotal:")?))
}

/// What the vision path holds, as the engine and the server measured it. The
/// row-cache figures arrive on the engine's `VROW` wire line and are absent
/// until the engine reports one; the picture-cache count, its store kind,
/// and the disk footprint of a `files` store are the server's own.
fn vision_json(state: &ServiceState) -> JsonValue {
    let mut fields: Vec<(&str, JsonValue)> = Vec::new();
    fields.push(("encoder", JsonValue::from(state.vision.is_some())));
    if let Some(v) = state.vision.as_ref() {
        let (entries, cap) = v.cache_stats();
        fields.push(("picture_cache", JsonValue::from(entries as i64)));
        fields.push(("picture_cache_cap", JsonValue::from(cap as i64)));
        fields.push(("picture_store", JsonValue::from(v.picture_store())));
        if let Some(b) = v.cache_disk_bytes() {
            fields.push(("picture_bytes", JsonValue::from(b as i64)));
        }
        let (v_entries, v_cap) = v.video_cache_stats();
        fields.push(("video_cache", JsonValue::from(v_entries as i64)));
        fields.push(("video_cache_cap", JsonValue::from(v_cap as i64)));
        if let Some(b) = v.video_cache_bytes() {
            fields.push(("video_bytes", JsonValue::from(b)));
        }
        fields.push((
            "encoder_mode",
            JsonValue::from(if v.is_native() {
                "native"
            } else {
                "subprocess"
            }),
        ));
    }
    if let Some(r) = state.engine.vision_rowcache() {
        fields.push(("row_bytes", JsonValue::from(r.row_bytes as i64)));
        fields.push(("row_cap", JsonValue::from(r.row_cap as i64)));
        fields.push(("row_entries", JsonValue::from(r.entries as i64)));
        fields.push(("row_hits", JsonValue::from(r.hits as i64)));
        fields.push(("tower_bytes", JsonValue::from(r.tower_bytes as i64)));
        fields.push(("floor_bytes", JsonValue::from(r.floor_bytes as i64)));
    }
    JsonValue::obj(fields)
}

fn memory_json() -> JsonValue {
    match std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| parse_meminfo(&t))
    {
        Some((avail, total)) => {
            let gib = |kib: u64| ((kib as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0;
            JsonValue::obj(vec![
                ("available_gib", JsonValue::from(gib(avail))),
                ("total_gib", JsonValue::from(gib(total))),
            ])
        }
        None => JsonValue::Null,
    }
}

/// `VmRSS` in bytes from `/proc/<pid>/status` text.
pub fn parse_vm_rss(text: &str) -> Option<u64> {
    text.lines()
        .find(|l| l.starts_with("VmRSS:"))
        .and_then(|l| l["VmRSS:".len()..].split_whitespace().next())
        .and_then(|v| v.parse::<u64>().ok())
        .map(|kib| kib * 1024)
}

/// `RssAnon` in bytes from `/proc/<pid>/status` text: the private anonymous memory a kill
/// actually returns to `MemAvailable` (file-backed pages stay in the page cache either way).
pub fn parse_rss_anon(text: &str) -> Option<u64> {
    text.lines()
        .find(|l| l.starts_with("RssAnon:"))
        .and_then(|l| l["RssAnon:".len()..].split_whitespace().next())
        .and_then(|v| v.parse::<u64>().ok())
        .map(|kib| kib * 1024)
}

/// This server process's anonymous RSS in bytes.
fn self_rss_anon() -> Option<u64> {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|t| parse_rss_anon(&t))
}

/// Select the KV bucket without counting the same allocation through both MEM
/// and POOL. POOL is the live source in MiB; MEM `kv` and the already-converted
/// INFO fallback are bytes. This keeps the same allocation from being counted twice.
fn kv_bucket_bytes(live_kv_mib: Option<u64>, mem_kv_bytes: u64, info_kv_bytes: u64) -> u64 {
    const MIB: u64 = 1024 * 1024;
    match live_kv_mib {
        Some(m) => m * MIB,
        None if mem_kv_bytes > 0 => mem_kv_bytes,
        None => info_kv_bytes,
    }
}

/// Reconcile the measured process total with the live category buckets. The buckets are
/// a breakdown, not an independent measurement of the process: memory that no bucket
/// names (and the server's own RSS) belongs in `other_bytes`.
fn footprint_accounting(
    engine_fp: Option<u64>,
    server_anon: Option<u64>,
    bucket_sum: u64,
) -> (Option<u64>, Option<u64>) {
    let total = engine_fp
        .map(|e| e.saturating_add(server_anon.unwrap_or(0)))
        // Older engines may not report `fp_mib`; retain the live bucket sum as a
        // fallback rather than hiding an otherwise available footprint.
        .or_else(|| (bucket_sum > 0).then_some(bucket_sum));
    let other = total.map(|t| t.saturating_sub(bucket_sum));
    (total, other)
}

/// The instance's own memory footprint, for the Serving pane's Footprint line: what this
/// server + engine hold on the host, in bytes. `total_bytes` is the conservative measure -
/// the engine's self-reported VmRSS+GTT (its `INFO footprint_mib=`, else the MemAvailable
/// drop measured across its load) plus the server's anonymous RSS - an upper bound on what
/// killing the instance would return to `MemAvailable`. The bucket fields price it by
/// category (the engine's `MEM` line, the vision figures off `VROW` and the server's own
/// caches); `other_bytes` is the remainder, so the details always add up to the total.
fn footprint_json(state: &ServiceState) -> JsonValue {
    const MIB: u64 = 1048576;
    let engine_fp = state.engine.reported_footprint_mib().map(|m| m * MIB);
    let server_anon = self_rss_anon();
    let mut buckets: Vec<(&str, u64)> = Vec::new();
    let mut sum = 0u64;
    fn note<'a>(k: &'a str, v: u64, buckets: &mut Vec<(&'a str, u64)>, sum: &mut u64) {
        if v > 0 {
            buckets.push((k, v));
            *sum = sum.saturating_add(v);
        }
    }
    // Bucket keys carry the same `_bytes` suffix as the total and the process shares, so
    // every figure on the wire reads alike.  `mem` also carries the live `file_bytes=` figure
    // the files bucket below subtracts the named shards from.
    let mem = state.engine.mem_report();
    if let Some(m) = mem.as_ref() {
        for (src, dst) in [
            ("weights", "weights_bytes"),
            ("expert_cache", "expert_cache_bytes"),
            ("mtp", "mtp_bytes"),
            ("dflash", "dflash_bytes"),
            // Inkling2's DSpark/FEAG3 drafter is neither an MTP head nor a
            // DFlash model; keep it in its own bucket rather than mislabeling
            // it or leaving it in `other`.
            ("drafter", "drafter_bytes"),
            ("conv_cache", "conv_cache_bytes"),
            ("scratch", "scratch_bytes"),
            // gemma4's packed copies (QKV/gate-up slabs, K-padded downs, f16
            // twins) ride the MEM line; qwen4 prices them off INFO `packed_mib`
            // below (its MEM line has no such key), so the guard keeps both.
            ("packed", "packed_bytes"),
            // gemma4's per-slot KV share (every session but slot 0) rides MEM
            // `slots=`; qwen4 prices its slot machinery off INFO
            // `slot_session_mib` below (its MEM has no such key) — same
            // mutually-exclusive guard, one `slot_session_bytes` bucket.
            ("slots", "slot_session_bytes"),
        ] {
            note(dst, m.get(src), &mut buckets, &mut sum);
        }
    }
    // The C++ engine's INFO line carries the buckets Rust cannot price: the KV pool's resident
    // bytes and the MTP drafter's own VRAM hold. They fill in whatever the `MEM` line left at
    // zero (the Rust-side MTP capture only fires on the Rust loader path).
    let info_mib = |k: &'static str| {
        state
            .engine
            .info_value(k)
            .and_then(|v| v.parse::<u64>().ok())
            .map(|m| m * MIB)
    };
    // The KV pool's resident bytes normally ride the POOL line (emitted whenever
    // the pool changes), so the bucket tracks growth live.  Some Rust engines
    // also put a byte count in MEM `kv`; use it only when no POOL report exists,
    // otherwise the two representations could be counted twice.  The startup
    // INFO snapshot is the final fallback for older engines.
    let live_kv_mib = state.engine.kv_pool().and_then(|p| p.resident_mib);
    let mem_kv_bytes = mem.as_ref().map(|m| m.get("kv")).unwrap_or(0);
    note(
        "kv_bytes",
        kv_bucket_bytes(
            live_kv_mib,
            mem_kv_bytes,
            info_mib("kv_pool_mib").unwrap_or(0),
        ),
        &mut buckets,
        &mut sum,
    );
    if !buckets.iter().any(|&(k, _)| k == "mtp_bytes") {
        note(
            "mtp_bytes",
            info_mib("mtp_mib").unwrap_or(0),
            &mut buckets,
            &mut sum,
        );
    }
    // The host expert tier (FileExpertSource's resident complement): C++ prices it as
    // `arena_mib` - the mmap fallback's mapped bytes when experts are mmap'd, else the CPU
    // layout's total. It is weight memory like any other, just not in the VRAM cache.
    note(
        "experts_host_bytes",
        info_mib("arena_mib").unwrap_or(0),
        &mut buckets,
        &mut sum,
    );
    // The batch slot sessions' device bytes: per-lane decode machinery (RoPE tables, GDN
    // state, lane cells) that scales with --batch - it belongs to the footprint like any
    // other engine allocation.
    note(
        "slot_session_bytes",
        info_mib("slot_session_mib").unwrap_or(0),
        &mut buckets,
        &mut sum,
    );
    // The verifiers' window-buffer arenas (`verify_mib`): fixed engine-side device machinery every
    // slot shares - priced on its own line so it never masquerades as per-slot state.
    note(
        "verify_bytes",
        info_mib("verify_mib").unwrap_or(0),
        &mut buckets,
        &mut sum,
    );
    // The packed decode copies' extra device bytes (`packed_mib`): Q8_0 dense packs and Q6_K heads
    // that sit beside their source matrices for the fast decode path - named, not sunk into `other`.
    if !buckets.iter().any(|&(k, _)| k == "packed_bytes") {
        note(
            "packed_bytes",
            info_mib("packed_mib").unwrap_or(0),
            &mut buckets,
            &mut sum,
        );
    }
    // The HC-Q8 hyper-connection projections' extra device bytes (`hc_q8_mib`): Q8_0 copies of the
    // hyper-connection matrices the verify read consumes - named, not sunk into `other`.
    note(
        "hc_q8_bytes",
        info_mib("hc_q8_mib").unwrap_or(0),
        &mut buckets,
        &mut sum,
    );
    // The prompt path's own device buffers (`prefill_mib`): nonzero only when the prompt path allocates its
    // chunk/ring on top instead of lending expert-cache slots; when it borrows, those bytes are already
    // priced under expert_cache_bytes and this reads 0.
    note(
        "prefill_bytes",
        info_mib("prefill_mib").unwrap_or(0),
        &mut buckets,
        &mut sum,
    );
    // The PLE/n-gram table shard (`--ple-gguf`, engine-reported): the mmap'd model pages a
    // generic RssFile figure would otherwise swallow whole.
    let ple_mib = info_mib("ple_mib").unwrap_or(0);
    if ple_mib > 0 {
        note("ple_bytes", ple_mib, &mut buckets, &mut sum);
    }
    // The file-resident pages that belong to no named mmap bucket - libraries, other shards - get a
    // figure of their own instead of sinking into `other`: the engine's live RssFile (the MEM line's
    // `file_bytes=`, else the setup-time INFO figure) minus the PLE shard's resident share and, under
    // STRATA_ARENA_MMAP, the expert arena's mapped pages (already priced as experts_host).  An engine
    // without the new figures keeps the old behaviour: a generic one only when no PLE shard is named.
    let file_res = mem
        .as_ref()
        .map_or(0, |m| m.get("file_bytes"))
        .max(info_mib("file_mib").unwrap_or(0));
    if file_res > 0 {
        let mmap_arena = state
            .engine
            .info_value("mmap_arena")
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(0)
            != 0;
        note(
            "file_pages_bytes",
            files_bucket_bytes(
                file_res,
                ple_mib,
                info_mib("ple_resident_mib"),
                mmap_arena,
                info_mib("arena_mib").unwrap_or(0),
            ),
            &mut buckets,
            &mut sum,
        );
    }
    // Vision: what is allocated at this moment - the tower's device hold and the row cache's
    // live bytes ride on `VROW`; the server's own video frames it counts itself.
    if let Some(v) = state.engine.vision_rowcache() {
        note("vision_tower_bytes", v.tower_bytes, &mut buckets, &mut sum);
        note("vision_rows_bytes", v.row_bytes, &mut buckets, &mut sum);
    }
    if let Some(v) = state.vision.as_ref() {
        if let Some(b) = v.video_cache_bytes().filter(|&b| b > 0) {
            note("server_video_bytes", b as u64, &mut buckets, &mut sum);
        }
    }
    // Partition the residual for the tuning reader: what is left after every named allocation is two
    // runtime pools the engine measures process-wide, so neither needs a per-allocation counter.
    //   rocm-kernels = the engine's own GTT minus the device-side buckets - the GPU compute stack's
    //                  untracked hold (hipblaslt workspace, kernel scratch, ROCm device bores);
    //   runtime      = host RssAnon less the conversation cache - HIP's host context, stacks and
    //                  allocator arenas.  What remains in `other` is file-resident slack and the server.
    const DEVICE_KEYS: [&str; 13] = [
        "weights_bytes",
        "scratch_bytes",
        "expert_cache_bytes",
        "mtp_bytes",
        "drafter_bytes",
        "slot_session_bytes",
        "kv_bytes",
        "packed_bytes",
        "hc_q8_bytes",
        "verify_bytes",
        "dflash_bytes",
        "vision_tower_bytes",
        "vision_rows_bytes",
    ];
    let dev_sum: u64 = buckets
        .iter()
        .filter(|&&(k, _)| DEVICE_KEYS.contains(&k))
        .map(|&(_, v)| v)
        .sum();
    let gtt_bytes = mem
        .as_ref()
        .map(|m| m.get("gtt_mib") * MIB)
        .or_else(|| info_mib("gtt_mib"))
        .unwrap_or(0);
    let anon_bytes = mem
        .as_ref()
        .map(|m| m.get("anon_mib") * MIB)
        .or_else(|| info_mib("anon_mib"))
        .unwrap_or(0);
    let conv_bytes: u64 = buckets
        .iter()
        .find(|&&(k, _)| k == "conv_cache_bytes")
        .map(|&(_, v)| v)
        .unwrap_or(0);
    if gtt_bytes > dev_sum {
        note(
            "rocm_kernels_bytes",
            gtt_bytes - dev_sum,
            &mut buckets,
            &mut sum,
        );
    }
    if anon_bytes > conv_bytes {
        note(
            "runtime_bytes",
            anon_bytes - conv_bytes,
            &mut buckets,
            &mut sum,
        );
    }
    let mut fields: Vec<(&str, JsonValue)> = Vec::new();
    let opt = |v: Option<u64>| match v {
        Some(b) => JsonValue::from(b as i64),
        None => JsonValue::Null,
    };
    // Keep the measured process total as the headline. In particular, a live
    // bucket sum must not make the instance look smaller than its engine: any
    // unclassified engine memory remains visible in `other_bytes`.
    let (total, other) = footprint_accounting(engine_fp, server_anon, sum);
    fields.push(("total_bytes", opt(total)));
    fields.push(("engine_bytes", opt(engine_fp)));
    fields.push(("server_bytes", opt(server_anon)));
    for (k, v) in &buckets {
        fields.push((k, JsonValue::from(*v as i64)));
    }
    fields.push(("other_bytes", opt(other)));
    JsonValue::obj(fields)
}

/// The file-resident pages that belong to no named mmap bucket: the engine's RssFile figure minus
/// what the PLE shard and (under STRATA_ARENA_MMAP) the expert arena already price elsewhere.  An
/// engine without the `ple_resident_mib=` figure is assumed to hold the whole PLE shard resident -
/// the old `st_size` behaviour - so a partly-mapped table never double-counts into `files`.
fn files_bucket_bytes(
    file_res: u64,
    ple_mib: u64,
    ple_resident_mib: Option<u64>,
    mmap_arena: bool,
    arena_mib: u64,
) -> u64 {
    let ple_res = if ple_mib > 0 {
        ple_resident_mib.unwrap_or(ple_mib)
    } else {
        0
    };
    let arena_res = if mmap_arena { arena_mib } else { 0 };
    file_res.saturating_sub(ple_res).saturating_sub(arena_res)
}

fn rss_bytes(proc_dir: &str) -> JsonValue {
    std::fs::read_to_string(format!("/proc/{proc_dir}/status"))
        .ok()
        .and_then(|t| parse_vm_rss(&t))
        .map(JsonValue::from)
        .unwrap_or(JsonValue::Null)
}

fn selection_json(state: &ServiceState) -> JsonValue {
    state
        .config
        .raw_config
        .get(SELECTION_KEY)
        .cloned()
        .unwrap_or(JsonValue::Null)
}

/// The catalog id of the model being served: the TUI's record, else a catalog id equal to the model name.
fn current_model_id(state: &ServiceState) -> Option<String> {
    if let Some(id) = state
        .config
        .raw_config
        .get(SELECTION_KEY)
        .and_then(|s| s.get_str("model"))
    {
        return Some(id.to_string());
    }
    talus_presets::model(&state.config.model_name).map(|m| m.id.to_string())
}

fn key_from_env() -> bool {
    std::env::var("STRATA_API_KEY")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
}

fn last_error_json(state: &ServiceState) -> JsonValue {
    state
        .control
        .dir
        .as_ref()
        .and_then(|d| std::fs::read_to_string(d.join(LAST_ERROR)).ok())
        .and_then(|t| JsonValue::parse(&t).ok())
        .unwrap_or(JsonValue::Null)
}

/// After the server started serving: remember its run config as the fallback for a failed apply.
pub fn mark_good(cfg: &crate::config::ServerConfig) {
    let (Some(dir), Some(path)) = (cfg.control_dir.as_ref(), cfg.config_path.as_ref()) else {
        return;
    };
    if let Ok(text) = std::fs::read_to_string(path) {
        let _ = write_private(&dir.join(LAST_GOOD_CONFIG), &text);
    }
}

/// The server could not start with `cfg`. When that config is the control directory's `active.json` (written by an
/// apply) and a last good config exists, record the error, put the last good config back as `active.json` and
/// return it, so the server comes back with the previous settings instead of staying down.
pub fn recover_after_failed_start(
    cfg: &crate::config::ServerConfig,
    err: &str,
) -> Option<crate::config::ServerConfig> {
    let dir = cfg.control_dir.as_ref()?;
    let active = dir.join(ACTIVE_CONFIG);
    if cfg.config_path.as_deref() != Some(active.as_path()) {
        return None;
    }
    let good = std::fs::read_to_string(dir.join(LAST_GOOD_CONFIG)).ok()?;
    let failed_sel = cfg
        .raw_config
        .get(SELECTION_KEY)
        .cloned()
        .unwrap_or(JsonValue::Null);
    let record = JsonValue::obj(vec![
        ("error", JsonValue::from(err)),
        ("selection", failed_sel),
        ("at", JsonValue::from(unix_timestamp_secs())),
    ]);
    let _ = write_private(&dir.join(LAST_ERROR), &record.to_json_pretty());
    let _ = std::fs::rename(&active, dir.join("active.failed.json"));
    write_private(&active, &good).ok()?;
    eprintln!("[talus-server] control: the new settings did not start ({err}); back to the last good config");
    let argv: Vec<String> = std::env::args().skip(1).collect();
    crate::config::ServerConfig::parse_cli_args(exec_args(&argv, &active)).ok()
}

pub fn status_json(state: &ServiceState) -> JsonValue {
    // bench extensions: hash the small build files and start the energy sampler on the first status request
    let _ = state.fingerprint.start_hashing(false);
    state.energy.start();
    let (running, waiting) = state.queue_counts();
    let health = state.engine.health();
    let loaded = state.engine.is_loaded();
    let m = state.metrics.lock().unwrap();
    let in_use = if running > 0 {
        state.active_prompt_tokens.load(Ordering::Relaxed)
            + state.active_generated_tokens.load(Ordering::Relaxed)
    } else {
        m.last_prompt_tokens + m.last_generated_tokens
    };
    let recent: Vec<JsonValue> = m.history.iter().rev().take(RECENT).cloned().collect();
    let totals = JsonValue::obj(vec![
        ("requests", JsonValue::from(m.requests_total)),
        ("prompt_tokens", JsonValue::from(m.prompt_tokens_total)),
        ("reused", JsonValue::from(m.reused_tokens_total)),
        ("output_tokens", JsonValue::from(m.output_tokens_total)),
        ("prompt_ms", JsonValue::from(m.prompt_ms_total)),
        ("decode_ms", JsonValue::from(m.decode_ms_total)),
        ("drafts_offered", JsonValue::from(m.drafts_offered_total)),
        ("drafts_accepted", JsonValue::from(m.drafts_accepted_total)),
    ]);
    drop(m);
    let st = if state.control.restarting.load(Ordering::Relaxed) {
        "restarting"
    } else if health.down.is_some() {
        "down"
    } else if health.restarting {
        // not "restarting": that is talus-tui's own apply, which the TUI waits on
        "engine_restarting"
    } else if health.restart_pending {
        "crashed"
    } else if !loaded {
        "unloaded"
    } else if running > 0 {
        "generating"
    } else {
        "idle"
    };
    JsonValue::obj(vec![
        ("service", JsonValue::from("talus")),
        ("model", JsonValue::from(state.config.model_name.as_str())),
        (
            "preset",
            current_model_id(state)
                .map(JsonValue::from)
                .unwrap_or(JsonValue::Null),
        ),
        ("state", JsonValue::from(st)),
        ("loaded", JsonValue::from(loaded)),
        ("running", JsonValue::from(running)),
        ("queued", JsonValue::from(waiting)),
        (
            "uptime_s",
            JsonValue::from(state.started_instant.elapsed().as_secs()),
        ),
        (
            "context",
            JsonValue::obj(vec![
                ("max", JsonValue::from(state.reported_ctx())),
                ("in_use", JsonValue::from(in_use)),
            ]),
        ),
        ("memory", memory_json()),
        ("footprint", footprint_json(state)),
        ("vision", vision_json(state)),
        ("totals", totals),
        ("recent", JsonValue::Array(recent)),
        (
            "server",
            JsonValue::obj(vec![
                ("host", JsonValue::from(state.config.host.as_str())),
                ("port", JsonValue::from(state.config.port as u64)),
                ("api_key", JsonValue::from(state.config.api_key.is_some())),
                ("api_key_from_env", JsonValue::from(key_from_env())),
                ("rss_bytes", rss_bytes("self")),
            ]),
        ),
        (
            "control",
            JsonValue::obj(vec![
                ("enabled", JsonValue::from(state.control.dir.is_some())),
                ("selection", selection_json(state)),
                ("last_error", last_error_json(state)),
            ]),
        ),
        (
            "engine",
            JsonValue::obj(vec![
                ("health", state.engine_health_json(&health)),
                (
                    "pid",
                    state
                        .engine
                        .pid()
                        .map(JsonValue::from)
                        .unwrap_or(JsonValue::Null),
                ),
                (
                    "rss_bytes",
                    state
                        .engine
                        .pid()
                        .map(|p| rss_bytes(&p.to_string()))
                        .unwrap_or(JsonValue::Null),
                ),
            ]),
        ),
        (
            "build",
            state
                .fingerprint
                .to_json(&|k: &str| state.engine.info_value(k)),
        ),
        ("energy", state.energy.to_json()),
        (
            "cache_evict",
            JsonValue::from(state.engine.supports_cache_evict()),
        ),
        (
            "coresidency",
            match &state.coresidency {
                Some(coord) => coord.topology().to_json(),
                None => JsonValue::obj(vec![("enabled", JsonValue::Bool(false))]),
            },
        ),
    ])
}

/// The `--model` GGUF of the run config `DIR/<id>.json`, if it names one.
fn config_gguf(dir: &Path, id: &str) -> Option<PathBuf> {
    let text = std::fs::read_to_string(dir.join(format!("{id}.json"))).ok()?;
    let cfg = JsonValue::parse(&text).ok()?;
    let key = if cfg.contains_key("engine_args") && !cfg.contains_key("args") {
        "engine_args"
    } else {
        "args"
    };
    let args = string_array(cfg.get(key)).ok()?;
    let i = args.iter().position(|a| a == "--model")?;
    args.get(i + 1).map(PathBuf::from)
}

/// Choices of model `id` whose weights file (talus_presets::FILE_NEEDS) is not next to its GGUF:
/// (option, value, file).
fn missing_files(dir: &Path, id: &str) -> Vec<(&'static str, &'static str, PathBuf)> {
    let Some(g) = config_gguf(dir, id) else {
        return Vec::new();
    };
    talus_presets::FILE_NEEDS
        .iter()
        .filter(|(m, ..)| *m == id)
        .filter_map(|&(_, o, v, _)| {
            let f = talus_presets::needed_file(id, o, v, &g)?;
            (!f.is_file()).then_some((o, v, f))
        })
        .collect()
}

pub fn presets_json(state: &ServiceState) -> JsonValue {
    let dir = state.control.dir.as_deref();
    let models: Vec<JsonValue> = talus_presets::MODELS
        .iter()
        .map(|m| {
            let available = dir
                .map(|d| d.join(format!("{}.json", m.id)).is_file())
                .unwrap_or(false);
            // choices that need a weights file the model directory lacks ("weights not installed" in the TUI)
            let missing: Vec<JsonValue> = match dir {
                Some(d) if available => missing_files(d, m.id)
                    .into_iter()
                    .map(|(o, v, f)| {
                        JsonValue::obj(vec![
                            ("option", JsonValue::from(o)),
                            ("value", JsonValue::from(v)),
                            ("file", JsonValue::from(f.to_string_lossy().into_owned())),
                        ])
                    })
                    .collect(),
                _ => Vec::new(),
            };
            // The tuning catalog itself, so a client can render the switches without linking the
            // crate: every option with its choices and tradeoffs, plus what each Accuracy/Speed
            // level sets (the Accuracy-group options only — the TUI keeps the other groups when
            // you pick a level, and a client merging these maps does exactly the same).
            let options: Vec<JsonValue> = m
                .options
                .iter()
                .map(|o| {
                    JsonValue::obj(vec![
                        ("id", JsonValue::from(o.id)),
                        ("label", JsonValue::from(o.label)),
                        ("description", JsonValue::from(o.description)),
                        ("tradeoff", JsonValue::from(o.tradeoff)),
                        ("switch", JsonValue::from(o.switch)),
                        (
                            "group",
                            JsonValue::from(match o.group {
                                talus_presets::Group::Common => "common",
                                talus_presets::Group::Accuracy => "accuracy",
                                talus_presets::Group::Advanced => "advanced",
                            }),
                        ),
                        (
                            "quality",
                            JsonValue::from(match o.quality {
                                talus_presets::Quality::Exact => "exact",
                                talus_presets::Quality::Gated => "gated",
                                talus_presets::Quality::Reduced => "reduced",
                            }),
                        ),
                        ("default", JsonValue::from(o.default)),
                        (
                            "requires",
                            match o.requires {
                                None => JsonValue::Null,
                                Some((k, v)) => JsonValue::obj(vec![
                                    ("option", JsonValue::from(k)),
                                    ("value", JsonValue::from(v)),
                                ]),
                            },
                        ),
                        (
                            "choices",
                            JsonValue::Array(
                                o.choices
                                    .iter()
                                    .map(|c| {
                                        JsonValue::obj(vec![
                                            ("value", JsonValue::from(c.value)),
                                            ("label", JsonValue::from(c.label)),
                                        ])
                                    })
                                    .collect(),
                            ),
                        ),
                    ])
                })
                .collect();
            let levels: Vec<(&str, JsonValue)> = talus_presets::Level::ALL
                .into_iter()
                .map(|l| {
                    let sets = m
                        .level_selection(l)
                        .into_iter()
                        .filter(|(k, _)| {
                            m.option(k)
                                .map(|o| o.group == talus_presets::Group::Accuracy)
                                .unwrap_or(false)
                        })
                        .collect::<std::collections::BTreeMap<_, _>>();
                    (
                        l.id(),
                        JsonValue::Object(
                            sets.into_iter()
                                .map(|(k, v)| (k, JsonValue::from(v.as_str())))
                                .collect(),
                        ),
                    )
                })
                .collect();
            JsonValue::obj(vec![
                ("id", JsonValue::from(m.id)),
                ("name", JsonValue::from(m.name)),
                ("available", JsonValue::from(available)),
                ("missing", JsonValue::Array(missing)),
                ("options", JsonValue::Array(options)),
                ("levels", JsonValue::obj(levels)),
            ])
        })
        .collect();
    JsonValue::obj(vec![
        ("enabled", JsonValue::from(dir.is_some())),
        ("models", JsonValue::Array(models)),
        (
            "active",
            current_model_id(state)
                .map(JsonValue::from)
                .unwrap_or(JsonValue::Null),
        ),
        ("selection", selection_json(state)),
    ])
}

/// [`handle_get`] with the query string: `GET /v1/talus/status?hash=weights` also starts hashing the large weight
/// files (from this computer, or with an API key configured, as for apply); `&verify=1` reads files whose hash came
/// from the cache again.
pub fn handle_get_query(
    path: &str,
    query: &str,
    state: &ServiceState,
    peer_is_local: bool,
) -> (u16, JsonValue) {
    if path == "/v1/talus/status" && query.split('&').any(|q| q == "hash=weights") {
        if !peer_is_local && state.config.api_key.is_none() {
            return (
                403,
                error(
                    403,
                    "hashing is started only from this computer unless the server has an API key",
                )
                .body,
            );
        }
        if query.split('&').any(|q| q == "verify=1") {
            state.fingerprint.verify_cached();
        }
        let _ = state.fingerprint.start_hashing(true);
    }
    handle_get(path, state)
}

pub fn handle_get(path: &str, state: &ServiceState) -> (u16, JsonValue) {
    match path {
        "/v1/talus/status" => (200, status_json(state)),
        "/v1/talus/presets" => (200, presets_json(state)),
        _ => (
            404,
            JsonValue::obj(vec![(
                "error",
                JsonValue::obj(vec![("message", JsonValue::from("not found"))]),
            )]),
        ),
    }
}

fn parse_selection(body: &JsonValue) -> Result<Selection, String> {
    let mut sel = Selection::new();
    match body.get("choices") {
        None | Some(JsonValue::Null) => {}
        Some(JsonValue::Object(entries)) => {
            for (k, v) in entries {
                let v = v
                    .as_str()
                    .ok_or_else(|| format!("choice {k:?} must be a string"))?;
                sel.insert(k.clone(), v.to_string());
            }
        }
        Some(_) => return Err("choices must be an object".to_string()),
    }
    Ok(sel)
}

fn string_array(v: Option<&JsonValue>) -> Result<Vec<String>, String> {
    match v {
        None => Ok(Vec::new()),
        Some(JsonValue::Array(items)) => items
            .iter()
            .map(|i| {
                i.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| "args must be strings".to_string())
            })
            .collect(),
        Some(_) => Err("args must be an array".to_string()),
    }
}

/// Build the new run config. Returns (config, human-readable changes).
pub fn build_config(
    state: &ServiceState,
    dir: &Path,
    body: &JsonValue,
) -> Result<(JsonValue, Vec<String>), PostReply> {
    let id = body
        .get_str("model")
        .ok_or_else(|| error(400, "the body needs \"model\": a model id"))?;
    let spec =
        talus_presets::model(id).ok_or_else(|| error(400, format!("unknown model {id:?}")))?;
    let sel = parse_selection(body).map_err(|e| error(400, e))?;
    let edits = spec.edits(&sel).map_err(|e| error(400, e))?;
    // a non-default choice whose weights file is missing would only fall back inside the engine: refuse it here
    for (o, v, f) in missing_files(dir, id) {
        let chosen = sel.get(o).map(String::as_str);
        let default = spec.option(o).map(|x| x.default);
        if chosen == Some(v) && default != Some(v) {
            return Err(error(
                409,
                format!("weights not installed: {} (needed by {o}={v})", f.display()),
            ));
        }
    }

    let base_path = dir.join(format!("{id}.json"));
    let text = std::fs::read_to_string(&base_path).map_err(|_| {
        error(
            404,
            format!(
                "no run config for {id}: put one at {} (see docs/TUI.md)",
                base_path.display()
            ),
        )
    })?;
    let mut cfg = JsonValue::parse(&text)
        .ok()
        .filter(JsonValue::is_object)
        .ok_or_else(|| error(500, format!("{} is not a JSON object", base_path.display())))?;

    let args_key = if cfg.contains_key("engine_args") && !cfg.contains_key("args") {
        "engine_args"
    } else {
        "args"
    };
    let mut args = string_array(cfg.get(args_key)).map_err(|e| error(500, e))?;
    let mut env: Vec<(String, String)> = cfg
        .get("env")
        .and_then(JsonValue::as_object)
        .map(|o| {
            o.iter()
                .map(|(k, v)| {
                    let s = match v {
                        JsonValue::Str(s) => s.clone(),
                        other => other.to_json_string(),
                    };
                    (k.clone(), s)
                })
                .collect()
        })
        .unwrap_or_default();
    apply_edits(&mut args, &mut env, &edits);
    cfg.insert(
        args_key,
        JsonValue::Array(args.into_iter().map(JsonValue::from).collect()),
    );
    if !env.is_empty() {
        cfg.insert(
            "env",
            JsonValue::Object(
                env.into_iter()
                    .map(|(k, v)| (k, JsonValue::from(v)))
                    .collect(),
            ),
        );
    }

    // Server settings: bind, port, API key.
    let bind = match body.get_str("bind") {
        None => Bind::from_host(&state.config.host),
        Some(b) => Bind::parse(b).ok_or_else(|| error(400, "bind must be \"local\" or \"lan\""))?,
    };
    let host = match (body.get_str("bind"), bind) {
        // keep a custom host (e.g. a tailnet address) unless the client chose a bind
        (None, _) => state.config.host.clone(),
        (Some(_), b) => b.host().to_string(),
    };
    cfg.insert("host", host.as_str());
    cfg.insert("port", state.config.port as u64);
    let env_key = key_from_env();
    let mut has_key = env_key;
    match body.get_str("api_key") {
        Some(k) => {
            if env_key {
                return Err(error(
                    409,
                    "the API key comes from TALUS_API_KEY (or STRATA_API_KEY) in the service environment; change it there",
                ));
            }
            if k.trim().len() < MIN_API_KEY_LEN || k.chars().any(char::is_whitespace) {
                return Err(error(
                    400,
                    format!("an API key needs at least {MIN_API_KEY_LEN} characters and no spaces"),
                ));
            }
            cfg.insert("api_key", k.trim());
            has_key = true;
        }
        None => {
            if let Some(k) = state.config.raw_config.get_str("api_key") {
                cfg.insert("api_key", k);
                has_key = true;
            } else if state.config.api_key.is_some() && !env_key {
                // a key given with --api-key on the command line: re-exec drops that flag, so keep the key
                if let Some(k) = state.config.api_key.as_deref() {
                    cfg.insert("api_key", k);
                    has_key = true;
                }
            }
        }
    }
    if Bind::from_host(&host) == Bind::Lan && !has_key {
        return Err(error(
            400,
            "local network access needs an API key: set one, or keep \"This computer only\"",
        ));
    }
    cfg.insert("control_dir", dir.to_string_lossy().as_ref());

    let level = spec
        .level_of(&sel)
        .map(|l| l.id())
        .unwrap_or("custom")
        .to_string();
    let norm = spec.normalize(&sel);
    cfg.insert(
        SELECTION_KEY,
        JsonValue::obj(vec![
            ("model", JsonValue::from(id)),
            ("level", JsonValue::from(level)),
            (
                "choices",
                JsonValue::Object(
                    norm.iter()
                        .map(|(k, v)| (k.clone(), JsonValue::from(v.as_str())))
                        .collect(),
                ),
            ),
            ("bind", JsonValue::from(Bind::from_host(&host).id())),
            ("applied_at", JsonValue::from(unix_timestamp_secs())),
        ]),
    );

    let mut changes = Vec::new();
    if current_model_id(state).as_deref() != Some(id) {
        changes.push(format!(
            "model: {} -> {}",
            state.config.model_name, spec.name
        ));
    }
    changes.extend(edits.iter().map(describe_edit));
    if host != state.config.host {
        changes.push(format!("listen on {host}"));
    }
    if body.get_str("api_key").is_some() {
        changes.push("new API key".to_string());
    }
    Ok((cfg, changes))
}

fn write_private(path: &Path, text: &str) -> std::io::Result<()> {
    let tmp = path.with_extension("json.tmp");
    {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)
}

fn evict_post(state: &ServiceState, peer_is_local: bool) -> PostReply {
    // Eviction is available without --control-dir. As with the other local control operations,
    // a remote client needs the server's API key (enforced by the HTTP authentication layer).
    if !peer_is_local && state.config.api_key.is_none() {
        return error(
            403,
            "cache eviction is accepted only from this computer unless the server has an API key",
        );
    }
    // Try to take the write side of the quiescence gate. When idle, this blocks new requests
    // while eviction runs and allows clearing the server's vision cache files safely. When busy,
    // still ask the engine to evict every idle, unpinned lane/cache without touching active
    // requests or their vision files.
    let idle_guard = state.request_gate.try_write().ok();
    if state.control.restarting.load(Ordering::SeqCst) {
        return error(409, "a restart is already under way");
    }
    // Maintenance is activity too: in particular, do not let the idle unloader tear the engine
    // down immediately after a successful eviction.
    state.touch_activity();
    if !state.engine.is_loaded() {
        return error(503, "the engine is not loaded; eviction does not load it");
    }
    if !state.engine.supports_cache_evict() {
        return error(501, "this engine does not support on-demand cache eviction");
    }
    match state.engine.evict_cache() {
        Ok(true) => {
            state.touch_activity();
            // Only clear the server's SVE/combine files when the quiescence gate was acquired,
            // so in-flight requests never lose vision files they are currently using.
            if idle_guard.is_some() {
                if let Some(vision) = state.vision.as_ref() {
                    vision.clear_cache();
                }
            }
            PostReply {
                code: 200,
                body: JsonValue::obj(vec![("status", JsonValue::from("evicted"))]),
                restart: None,
            }
        }
        Ok(false) => error(
            409,
            "the engine is busy; active requests were not cancelled",
        ),
        Err(EngineError::Unsupported(message)) => error(501, message),
        Err(EngineError::EngineDied(message) | EngineError::EngineStarting(message)) => {
            error(503, message)
        }
        Err(e) => error(503, e.to_string()),
    }
}

pub fn handle_post(
    path: &str,
    body: &JsonValue,
    state: &ServiceState,
    peer_is_local: bool,
) -> PostReply {
    if path == "/v1/talus/evict" {
        return evict_post(state, peer_is_local);
    }
    if path != "/v1/talus/apply" {
        return error(404, "not found");
    }
    let Some(dir) = state.control.dir.clone() else {
        return error(
            403,
            "control is off: start talus-server with --control-dir DIR (see docs/TUI.md)",
        );
    };
    if !peer_is_local && state.config.api_key.is_none() {
        return error(
            403,
            "changes are accepted only from this computer unless the server has an API key",
        );
    }
    if state.control.restarting.load(Ordering::SeqCst) {
        return error(409, "a restart is already under way");
    }
    let (cfg, changes) = match build_config(state, &dir, body) {
        Ok(v) => v,
        Err(reply) => return reply,
    };
    let model = body.get_str("model").unwrap_or_default().to_string();
    let changes_json = JsonValue::Array(changes.into_iter().map(JsonValue::from).collect());
    if body.get_bool("dry_run") == Some(true) {
        return PostReply {
            code: 200,
            body: JsonValue::obj(vec![
                ("status", JsonValue::from("dry_run")),
                ("model", JsonValue::from(model)),
                ("changes", changes_json),
            ]),
            restart: None,
        };
    }
    let active = dir.join(ACTIVE_CONFIG);
    let _ = std::fs::remove_file(dir.join(LAST_ERROR));
    if let Err(e) = write_private(&active, &cfg.to_json_pretty()) {
        return error(500, format!("cannot write {}: {e}", active.display()));
    }
    state.control.restarting.store(true, Ordering::SeqCst);
    PostReply {
        code: 202,
        body: JsonValue::obj(vec![
            ("status", JsonValue::from("restarting")),
            ("model", JsonValue::from(model)),
            ("changes", changes_json),
        ]),
        restart: Some(active),
    }
}

/// The server's arguments for the re-exec: the run config replaced by `config`, and only the flags that are not
/// part of a run config kept (port, control directory, mock mode, idle unload, slot directory). Everything else
/// (host, key, model, engine flags, a positional config) is dropped: the new run config decides it.
pub fn exec_args(orig: &[String], config: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < orig.len() {
        let a = orig[i].as_str();
        match a {
            "--port" | "-p" | "--control-dir" | "--idle-unload" | "--slot-save-path"
            | "--session-dir" | "--web-port" => {
                if let Some(v) = orig.get(i + 1) {
                    out.push(a.to_string());
                    out.push(v.clone());
                }
                i += 2;
                continue;
            }
            "--mock"
            | "--fit-max-tokens"
            | "--no-fit-max-tokens"
            | "--adaptive-decode-share"
            | "--no-adaptive-decode-share"
            | "--no-web-chat" => out.push(a.to_string()),
            // flags with a value that the run config now decides (bare flags and positionals fall through)
            "--config"
            | "-c"
            | "--host"
            | "--model"
            | "--tokenizer"
            | "--chat-template"
            | "--model-name"
            | "--alias"
            | "--model-alias"
            | "--model-aliases"
            | "--api-key"
            | "--context"
            | "--ctx-size"
            | "--max-context"
            | "--engine"
            | "--mock-script"
            | "--script"
            | "--mtp-gguf"
            | "--mtp"
            | "--spec-draft-vocab"
            | "--draft-vocab"
            | "--ngram"
            | "--dflash-gguf"
            | "--spec"
            | "--native"
            | "--pack"
            | "--prefill"
            | "--kv-type"
            | "--kv-Auto"
            | "--expert-cache"
            | "--expert-slots"
            | "--resident-budget-gib" => {
                i += 2;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    out.push("--config".to_string());
    out.push(config.to_string_lossy().into_owned());
    out
}

/// Wait for running requests to finish, stop the engine, and replace this process with one serving `config`.
pub fn spawn_restart(state: Arc<ServiceState>, config: PathBuf) {
    std::thread::spawn(move || {
        // let the reply reach the client first
        std::thread::sleep(Duration::from_millis(300));
        let deadline = Instant::now() + DRAIN_TIMEOUT;
        while state.running_requests.load(Ordering::SeqCst) > 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(200));
        }
        if let Some(hook) = state.control.hook.lock().unwrap().as_ref() {
            hook(&config);
            return;
        }
        eprintln!(
            "[talus-server] control: restarting with {}",
            config.display()
        );
        let t0 = Instant::now();
        state.engine.shutdown();
        eprintln!(
            "[talus-server] control: engine stopped in {:.1} s",
            t0.elapsed().as_secs_f64()
        );
        exec_self(&config);
    });
}

/// This server's executable. When the binary was replaced while running (an upgrade), `/proc/self/exe` names the
/// deleted file ("<path> (deleted)"): use the new file at the same path, else argv[0].
pub fn exe_candidate(current: Option<PathBuf>, argv0: Option<String>) -> Option<PathBuf> {
    if let Some(p) = current {
        if p.exists() {
            return Some(p);
        }
        let s = p.to_string_lossy();
        if let Some(stripped) = s.strip_suffix(" (deleted)") {
            let q = PathBuf::from(stripped);
            if q.exists() {
                return Some(q);
            }
        }
    }
    argv0.map(PathBuf::from).filter(|p| p.exists())
}

fn own_exe() -> Option<PathBuf> {
    exe_candidate(std::env::current_exe().ok(), std::env::args().next())
}

#[cfg(unix)]
fn exec_self(config: &Path) {
    use std::os::unix::process::CommandExt;
    let orig: Vec<String> = std::env::args().skip(1).collect();
    let args = exec_args(&orig, config);
    match own_exe() {
        Some(exe) => {
            let err = std::process::Command::new(exe).args(&args).exec();
            eprintln!("[talus-server] control: re-exec failed: {err}");
        }
        None => eprintln!("[talus-server] control: cannot find own executable"),
    }
    // the engine is already stopped: exit so a supervisor (systemd) can start the server again
    std::process::exit(1);
}

#[cfg(not(unix))]
fn exec_self(_config: &Path) {
    eprintln!("[talus-server] control: restart needs a Unix system; exiting");
    std::process::exit(1);
}

#[cfg(test)]
mod tests {
    #[test]
    fn missing_weight_files() {
        let d = std::env::temp_dir().join(format!("talus-w4i-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let g = d.join("Q.gguf");
        std::fs::write(&g, b"x").unwrap();
        std::fs::write(
            d.join("qwen3.8-27b.json"),
            format!("{{\"args\": [\"--model\", \"{}\"]}}", g.display()),
        )
        .unwrap();
        let m: Vec<&str> = super::missing_files(&d, "qwen3.8-27b")
            .iter()
            .map(|x| x.0)
            .collect();
        assert_eq!(m, vec!["w4_prompt", "w4_fast"]);
        std::fs::write(d.join("Q.w4i"), b"x").unwrap();
        let m: Vec<&str> = super::missing_files(&d, "qwen3.8-27b")
            .iter()
            .map(|x| x.0)
            .collect();
        assert_eq!(m, vec!["w4_fast"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    use super::*;

    #[test]
    fn exe_after_upgrade() {
        let d = std::env::temp_dir().join(format!("talus-exe-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let bin = d.join("talus-server");
        std::fs::write(&bin, b"x").unwrap();
        let deleted = PathBuf::from(format!("{} (deleted)", bin.display()));
        assert_eq!(exe_candidate(Some(bin.clone()), None), Some(bin.clone()));
        assert_eq!(exe_candidate(Some(deleted), None), Some(bin.clone()));
        let gone = d.join("nope");
        assert_eq!(
            exe_candidate(Some(gone), Some(bin.to_string_lossy().into_owned())),
            Some(bin.clone())
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn vm_rss_parse() {
        let t = "Name:\ttalus-cli\nVmPeak:\t 9 kB\nVmRSS:\t  123456 kB\nRssAnon: 1 kB\n";
        assert_eq!(parse_vm_rss(t), Some(123456 * 1024));
        assert_eq!(parse_vm_rss("Name: x\n"), None);
        assert!(rss_bytes("self").as_i64().unwrap_or(0) > 0);
    }

    #[test]
    fn meminfo_parse() {
        let t = "MemTotal:       131072000 kB\nMemFree:  1 kB\nMemAvailable:   65536000 kB\n";
        assert_eq!(parse_meminfo(t), Some((65536000, 131072000)));
        assert_eq!(parse_meminfo("MemTotal: 5 kB\n"), None);
    }

    #[test]
    fn footprint_accounting_keeps_measured_total_and_remainder() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        let server = 114 * mib;
        let buckets = 64 * gib;
        let (total, other) = footprint_accounting(Some(66 * gib), Some(server), buckets);

        assert_eq!(total, Some(66 * gib + server));
        assert_eq!(other, Some(2 * gib + server));
        assert_eq!(buckets + other.unwrap(), total.unwrap());

        // Engines without an fp_mib report still get a useful live fallback.
        assert_eq!(
            footprint_accounting(None, None, buckets),
            (Some(buckets), Some(0))
        );
        assert_eq!(footprint_accounting(None, None, 0), (None, None));
    }

    #[test]
    fn kv_bucket_prefers_live_pool_and_uses_byte_mem_fallback() {
        const MIB: u64 = 1024 * 1024;
        assert_eq!(kv_bucket_bytes(Some(7), 99 * MIB, 3 * MIB), 7 * MIB);
        assert_eq!(kv_bucket_bytes(None, 99 * MIB, 3 * MIB), 99 * MIB);
        assert_eq!(kv_bucket_bytes(None, 0, 3 * MIB), 3 * MIB);
        assert_eq!(kv_bucket_bytes(None, 0, 0), 0);
        // A present zero POOL reading is meaningful for lazy KV and must not
        // resurrect a stale MEM/INFO value.
        assert_eq!(kv_bucket_bytes(Some(0), 99 * MIB, 3 * MIB), 0);
    }

    #[test]
    fn files_bucket_subtracts_named_shards() {
        let mib = 1048576u64;
        // The prod shape: RssFile is the PLE shard's resident share plus libraries.
        assert_eq!(
            files_bucket_bytes(10_400 * mib, 10_700 * mib, Some(10_350 * mib), false, 0),
            50 * mib
        );
        // No PLE figure from the engine: assume the whole shard resident, never double-count.
        assert_eq!(
            files_bucket_bytes(10_400 * mib, 10_700 * mib, None, false, 0),
            0
        );
        // No PLE shard at all: everything file-resident is unbucketed.
        assert_eq!(files_bucket_bytes(300 * mib, 0, None, false, 0), 300 * mib);
        // Under STRATA_ARENA_MMAP the arena's mapped pages already sit in experts_host.
        assert_eq!(
            files_bucket_bytes(1_200 * mib, 0, None, true, 900 * mib),
            300 * mib
        );
        // Saturating: a smaller-than-expected RssFile never wraps into a huge bucket.
        assert_eq!(
            files_bucket_bytes(mib, 10_700 * mib, Some(10_350 * mib), false, 0),
            0
        );
    }

    #[test]
    fn exec_args_keep_only_server_flags() {
        let orig: Vec<String> = [
            "--config",
            "old.json",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--api-key",
            "secret",
            "--control-dir",
            "/etc/talus",
            "--mock",
            "--max-context",
            "4096",
            "--no-mtp",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let got = exec_args(&orig, Path::new("/etc/talus/active.json"));
        assert_eq!(
            got,
            [
                "--port",
                "8000",
                "--control-dir",
                "/etc/talus",
                "--mock",
                "--config",
                "/etc/talus/active.json"
            ]
        );
        assert!(!got.iter().any(|a| a == "secret"));
    }

    #[test]
    fn adaptive_decode_share_flag_and_config() {
        let off = crate::config::ServerConfig::parse_cli_args(["--mock"]).unwrap();
        assert!(!off.adaptive_decode_share);

        let on = crate::config::ServerConfig::parse_cli_args(["--mock", "--adaptive-decode-share"])
            .unwrap();
        assert!(on.adaptive_decode_share);

        let json_on = crate::config::ServerConfig::from_json(
            &crate::json::JsonValue::parse(r#"{"adaptive_decode_share": true}"#).unwrap(),
        )
        .unwrap();
        assert!(json_on.adaptive_decode_share);

        let orig = vec![
            "--config".to_string(),
            "old.json".to_string(),
            "--adaptive-decode-share".to_string(),
        ];
        let got = exec_args(&orig, Path::new("new.json"));
        assert_eq!(got, ["--adaptive-decode-share", "--config", "new.json"]);
    }
}
