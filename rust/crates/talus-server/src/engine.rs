//! Engine trait, `EngineTimings`, `ScriptedMockEngine`, and `StdioSubprocessEngine`
//! implementing the Strata/Talus stdio engine protocol (`READY`, `GEN`, `PP`, `RESUME`, `T`, `DONE`, `STOP`, `QUIT`).

use crate::batch::{BatchClient, BatchSink, Leg, StdinSink};
use crate::json::JsonValue;
use crate::tokenizer::{ByteTokenizer, ID_IM_END};
use std::collections::HashMap;
use std::fmt;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub const POOL_FULL_PREFIX: &str = "KV pool full";
pub const POOL_RETRY_S: u64 = 10;

#[derive(Clone, Debug, PartialEq)]
pub enum EngineError {
    InvalidRequest(String),
    PoolFull(String),
    EngineDied(String),
    EngineStarting(String),
    NonFinite(String),
    /// The engine does not implement this feature (E1 logprobs / E2 scoring): the server answers 400 / 501.
    Unsupported(String),
    Cancelled,
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::InvalidRequest(s) => f.write_str(s),
            EngineError::PoolFull(s) => f.write_str(s),
            EngineError::EngineDied(s) => f.write_str(s),
            EngineError::EngineStarting(s) => f.write_str(s),
            EngineError::NonFinite(s) => f.write_str(s),
            EngineError::Unsupported(s) => f.write_str(s),
            EngineError::Cancelled => f.write_str("cancelled"),
        }
    }
}

pub fn engine_err_from_text(msg: &str) -> EngineError {
    if msg.starts_with(POOL_FULL_PREFIX) {
        EngineError::PoolFull(msg.to_string())
    } else {
        EngineError::InvalidRequest(msg.to_string())
    }
}

impl std::error::Error for EngineError {}

#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i64,
    pub min_p: f64,
    pub repeat_penalty: f64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub penalty_last_n: i64,
    pub seed: Option<i64>,
    pub stop: Vec<String>,
    pub ignore_eos: bool,
    pub cache_prompt: bool,
    pub checkpoint: bool,
    pub pin_prefix_tokens: Option<usize>,
    pub reasoning_budget_tokens: Option<i64>,
    pub reasoning_effort: Option<String>,
    pub enable_thinking: Option<bool>,
    /// E1: opt-in top-k logprobs per generated token (`GEN ... logprobs=K`); None = off (no GEN key at all).
    pub logprobs: Option<usize>,
    /// E6: compact JSON Schema (prepared by `talus_text::json_grammar::prepare`) the engine must constrain the
    /// output to; sent as the GEN key `json_schema=` only to engines that advertise `INFO grammar=json_schema`.
    pub json_schema: Option<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            penalty_last_n: 64,
            seed: None,
            stop: Vec::new(),
            ignore_eos: false,
            cache_prompt: true,
            checkpoint: true,
            pin_prefix_tokens: None,
            reasoning_budget_tokens: None,
            reasoning_effort: None,
            enable_thinking: None,
            logprobs: None,
            json_schema: None,
        }
    }
}

impl SamplingParams {
    /// Format GEN sampling key=value tokens matching `StrataEngine.sampling_keys` in `serve/server.py`.
    pub fn to_gen_keys(&self) -> String {
        let mut keys = String::new();
        if self.temperature > 0.0 {
            keys.push_str(&format!(" temperature={}", self.temperature));
        }
        if self.top_p < 1.0 {
            keys.push_str(&format!(" top_p={}", self.top_p));
        }
        if self.top_k >= 0 {
            let clamped = if (1..=64).contains(&self.top_k) {
                self.top_k
            } else {
                64
            };
            keys.push_str(&format!(" top_k={clamped}"));
        }
        if self.min_p > 0.0 && self.min_p <= 1.0 {
            keys.push_str(&format!(" min_p={}", self.min_p));
        }
        let rp_on = (self.repeat_penalty - 1.0).abs() > f64::EPSILON;
        let pf_on = self.frequency_penalty.abs() > f64::EPSILON;
        let pp_on = self.presence_penalty.abs() > f64::EPSILON;
        if rp_on {
            keys.push_str(&format!(" penalty_repeat={}", self.repeat_penalty));
        }
        if pf_on {
            keys.push_str(&format!(" penalty_freq={}", self.frequency_penalty));
        }
        if pp_on {
            keys.push_str(&format!(" penalty_present={}", self.presence_penalty));
        }
        if rp_on || pf_on || pp_on {
            let pln = if self.penalty_last_n > 0 {
                self.penalty_last_n
            } else {
                64
            };
            keys.push_str(&format!(" penalty_last_n={pln}"));
        }
        if let Some(budget) = self.reasoning_budget_tokens {
            keys.push_str(&format!(" max_thinking_tokens={budget}"));
        }
        if let Some(seed) = self.seed {
            if seed > 0 {
                keys.push_str(&format!(" seed={seed}"));
            }
        }
        if !self.checkpoint {
            keys.push_str(" ckpt=0");
        }
        if self.ignore_eos {
            keys.push_str(" ignore_eos=1");
        }
        if !self.cache_prompt {
            keys.push_str(" cache=0");
        }
        if let Some(pin) = self.pin_prefix_tokens {
            if pin > 0 {
                keys.push_str(&format!(" pin={pin}"));
            }
        }
        if let Some(k) = self.logprobs {
            keys.push_str(&format!(" logprobs={k}"));
        }
        if let Some(ref js) = self.json_schema {
            keys.push_str(" json_schema=");
            keys.push_str(&gen_value_encode(js));
        }
        keys
    }
}

/// A GEN key value carries no space (the line is space separated): `%` and the whitespace bytes are %-encoded.
pub fn gen_value_encode(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    for ch in v.chars() {
        match ch {
            '%' => out.push_str("%25"),
            ' ' => out.push_str("%20"),
            '\n' => out.push_str("%0A"),
            '\r' => out.push_str("%0D"),
            '\t' => out.push_str("%09"),
            c => out.push(c),
        }
    }
    out
}

fn parse_req_img_keys(req: &GenerateRequest) -> Option<Vec<u64>> {
    if req.embeddings.is_none() {
        return Some(Vec::new());
    }
    let raw = req.img_keys.as_deref()?;
    let mut out = Vec::new();
    for tok in raw.split(',') {
        let v = u64::from_str_radix(tok.trim(), 16).ok()?;
        out.push(v);
    }
    (!out.is_empty()).then_some(out)
}

#[derive(Clone, Debug, PartialEq)]
pub struct GenerateRequest {
    pub prompt_ids: Vec<u32>,
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_tokens: Vec<u32>,
    pub stop_strings: Vec<String>,
    /// vision (vision.rs): the SVE1 embeddings file for this request's pictures, the GENI argument
    /// that replaces the GEN verb; `None` = no pictures. The path must hold no space: the engine's
    /// protocol line is space-split.
    pub embeddings: Option<String>,
    /// the `img_keys=` value (#2228): each picture's key (16 hex), comma list, prompt order. Only
    /// sent with `embeddings`; without it the engine matches pictures by embedding hash instead.
    pub img_keys: Option<String>,
    /// the native tower's `@raw` form: the request's encoded pictures, one after another, written
    /// right behind the GENI line (framed by `lens`); `None` = the SVE-file path or no pictures.
    pub raw_frame: Option<Arc<Vec<u8>>>,
    /// the per-picture byte lengths of `raw_frame` (`img_bytes=`), prompt order.
    pub lens: Vec<u64>,
    /// the native tower's `img_px=`: this server's prediction of each picture's resized size,
    /// which the engine checks against what its tower prepared (drift = ERR, never a wrong
    /// picture).  Optional in the protocol; sent whenever the predictor knows.
    pub img_px: Option<String>,
    /// video (docs/VIDEO.md, V3): the video's conversation-cache key (`vid_keys=`),
    /// its frame count (`vid_frames=`), and the `<|video_pad|>` token id the
    /// spliced prompt carries (`vid_pad=`).  `None` = no video.  The video's
    /// frames ride the same `@raw` frame as pictures (each frame is one
    /// `img_bytes`/`img_px` entry), so the engine's temporal grouping is the only
    /// video-specific wire state.
    pub vid_keys: Option<String>,
    pub vid_frames: Option<i64>,
    pub vid_pad: Option<u32>,
}

/// E1: one generated token's logprob under the target model at temperature 1 (before sampling filters), and the
/// top-k alternatives in descending order. From the engine's `L <lp> <k> <id>:<lp>,...` line.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

impl TokenLogprob {
    /// Parse the part after `L `: `<lp> <k> <id>:<lp>,...` (`-` or nothing for an empty list).
    pub fn parse_l(rest: &str) -> Option<Self> {
        let mut f = rest.split_whitespace();
        let logprob = parse_lp(f.next()?)?;
        let _k = f.next();
        let top = parse_top(f.next().unwrap_or("-"))?;
        Some(Self { logprob, top })
    }

    pub fn to_line(&self) -> String {
        format!(
            "L {} {} {}",
            self.logprob,
            self.top.len(),
            format_top(&self.top)
        )
    }
}

/// E2: one teacher-forced continuation position (the distribution before that token).
#[derive(Clone, Debug, PartialEq)]
pub struct ScorePosition {
    pub id: u32,
    pub logprob: f32,
    pub rank: u32,
    pub entropy: f32,
    pub top: Vec<(u32, f32)>,
}

impl ScorePosition {
    /// Parse the part after `S `: `<id> <lp> <rank> <entropy> <k> <id>:<lp>,...`.
    pub fn parse_s(rest: &str) -> Option<Self> {
        let mut f = rest.split_whitespace();
        let id = f.next()?.parse().ok()?;
        let logprob = parse_lp(f.next()?)?;
        let rank = f.next()?.parse().ok()?;
        let entropy = parse_lp(f.next()?)?;
        let _k = f.next();
        let top = parse_top(f.next().unwrap_or("-"))?;
        Some(Self {
            id,
            logprob,
            rank,
            entropy,
            top,
        })
    }

    pub fn to_line(&self) -> String {
        format!(
            "S {} {} {} {} {} {}",
            self.id,
            self.logprob,
            self.rank,
            self.entropy,
            self.top.len(),
            format_top(&self.top)
        )
    }
}

/// E2 request as the engine sees it (`SCORE <top_k> <prompt ids>|<continuation ids>`).
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreRequest {
    pub prompt_ids: Vec<u32>,
    pub continuation_ids: Vec<u32>,
    pub top_k: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScoreResult {
    pub positions: Vec<ScorePosition>,
    pub prompt_ms: f64,
    pub total_ms: f64,
}

fn parse_lp(s: &str) -> Option<f32> {
    match s {
        "-inf" => Some(f32::NEG_INFINITY),
        "inf" => Some(f32::INFINITY),
        _ => s.parse::<f32>().ok(),
    }
}

fn parse_top(s: &str) -> Option<Vec<(u32, f32)>> {
    if s == "-" || s.is_empty() {
        return Some(Vec::new());
    }
    s.split(',')
        .filter(|e| !e.is_empty())
        .map(|e| {
            let (id, lp) = e.split_once(':')?;
            Some((id.parse().ok()?, parse_lp(lp)?))
        })
        .collect()
}

fn format_top(top: &[(u32, f32)]) -> String {
    if top.is_empty() {
        return "-".to_string();
    }
    top.iter()
        .map(|(id, lp)| format!("{id}:{lp}"))
        .collect::<Vec<_>>()
        .join(",")
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KvPoolMetrics {
    pub cells: i64,
    pub free: i64,
    pub main: i64,
    pub slots: Vec<i64>,
    /// The pool's resident bytes right now (MiB), as the trailing `mib=` of a POOL line -
    /// what the footprint's KV bucket reads live. None on lines without it.
    pub resident_mib: Option<u64>,
}

impl KvPoolMetrics {
    /// Parse `POOL <cells> <free> <main> <slot>,<slot>,... [mib=<N>]` (rest after `"POOL "`).
    /// The trailing figure is optional; a malformed one leaves the rest of the line intact.
    pub fn parse_pool_line(rest: &str) -> Option<Self> {
        let f: Vec<&str> = rest.split_whitespace().collect();
        if f.len() < 4 {
            return None;
        }
        let cells = f[0].parse::<i64>().ok()?;
        let free = f[1].parse::<i64>().ok()?;
        let main = f[2].parse::<i64>().ok()?;
        let slots = if f[3] == "-" {
            Vec::new()
        } else {
            f[3].split(',')
                .map(|x| x.parse::<i64>())
                .collect::<Result<Vec<_>, _>>()
                .ok()?
        };
        let resident_mib = f
            .get(4)
            .and_then(|t| t.strip_prefix("mib="))
            .and_then(|v| v.parse::<u64>().ok());
        Some(Self {
            cells,
            free,
            main,
            slots,
            resident_mib,
        })
    }

    pub fn to_json(&self) -> JsonValue {
        let mut fields = vec![
            ("cells", JsonValue::from(self.cells)),
            ("free", JsonValue::from(self.free)),
            ("main", JsonValue::from(self.main)),
            (
                "slots",
                JsonValue::Array(self.slots.iter().copied().map(JsonValue::from).collect()),
            ),
        ];
        if let Some(m) = self.resident_mib {
            fields.push(("resident_mib", JsonValue::from(m as i64)));
        }
        JsonValue::obj(fields)
    }
}

/// `MEM k=v ...`: the engine's per-category breakdown of the host memory it holds, in bytes
/// (`weights=`, `expert_cache=`, `mtp=`, `dflash=`; vision reports on `VROW`). Instance-level
/// like POOL and VROW: it routes no queue, and `/v1/talus/status`'s footprint object reads the
/// latest one. Unknown keys are kept so a newer engine can add buckets without a server change.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MemReport {
    pub fields: std::collections::BTreeMap<String, u64>,
}

impl MemReport {
    /// Parse `MEM k=v k=v ...` (everything after `"MEM "`); None when no pair parses.
    pub fn parse_mem_line(rest: &str) -> Option<Self> {
        let mut fields = std::collections::BTreeMap::new();
        for kv in rest.split_whitespace() {
            if let Some((k, v)) = kv.split_once('=') {
                if let Ok(n) = v.parse::<u64>() {
                    fields.insert(k.to_string(), n);
                }
            }
        }
        (!fields.is_empty()).then_some(Self { fields })
    }

    /// The bytes recorded under `key`, 0 when the engine did not report it.
    pub fn get(&self, key: &str) -> u64 {
        self.fields.get(key).copied().unwrap_or(0)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotTelemetry {
    pub slot_id: usize,
    pub is_processing: bool,
    pub status: String,
    pub n_prompt_tokens: usize,
    pub cache_n: usize,
    pub gen_tokens: usize,
    pub decode_tps: Option<f64>,
    pub prompt_tps: Option<f64>,
    /// Cells the slot's KV cache currently owns (`POOL` line's per-slot count),
    /// the same unit as the instance's KV bar, so the slot rows and the bar add
    /// up. None when the engine runs without `--kv-pool-tokens`.
    pub kv_cells: Option<usize>,
    /// Seconds until the in-flight prefill completes at its present rate,
    /// measured in this same pass as `gen_tokens` and `prompt_tps` so the bar's
    /// done/total/rate/eta come from one coherent sample rather than four
    /// clocks. None when not prefilling or before a first rate exists.
    pub prefill_eta_s: Option<f64>,
}

/// What the vision path holds in memory, as the engine last reported it on
/// `VROW <row_bytes> <row_cap> <entries> <hits> <tower_bytes> <floor_bytes>`.
/// Row-cache figures move with every picture admitted; the tower hold and the
/// pressure-floor claim it causes are fixed once the tower is loaded. All
/// bytes, and all measured engine-side: this is a copy, not a derivation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VisionRowReport {
    pub row_bytes: u64,
    pub row_cap: u64,
    pub entries: u64,
    pub hits: u64,
    pub tower_bytes: u64,
    pub floor_bytes: u64,
}

impl VisionRowReport {
    /// Parse the tail of a `VROW` line (everything after the prefix).
    pub fn parse_vrow_line(rest: &str) -> Option<Self> {
        let f: Vec<&str> = rest.split_whitespace().collect();
        let n = |i: usize| f.get(i).and_then(|x| x.parse::<u64>().ok());
        Some(Self {
            row_bytes: n(0)?,
            row_cap: n(1)?,
            entries: n(2)?,
            hits: n(3)?,
            tower_bytes: n(4)?,
            floor_bytes: n(5)?,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EngineTimings {
    pub slot: usize,
    pub cache_n: usize,
    pub prompt_n: usize,
    pub prompt_ms: f64,
    pub predicted_n: usize,
    pub predicted_ms: f64,
    pub draft_n: Option<usize>,
    pub draft_accepted: Option<usize>,
    /// Which token ended the run: the id a stop decision acted on,
    /// `None` when generation ended without one (length, pool,
    /// cancel). #1178's write-back needs exactly this identity.
    pub stop_token_id: Option<u32>,
    pub finish_reason: String,
    pub truncated: bool,
    /// Vision-tower encode cost in ms for this request, when the engine reported it
    /// (a `vision_ms=` token on its `DONE`). `None` for text-only requests.
    pub vision_ms: Option<f64>,
    /// The tower's own decode+resize part of `vision_ms` (a `vision_prep_ms=` tail token, or
    /// the third `VMS` field), `None` when the engine never split it or no picture entered the
    /// tower. `vision_ms - vision_prep_ms` is what an encoder fed already-resized pixels pays;
    /// the matched-comparison figure against engines that start from device-resized frames.
    pub vision_prep_ms: Option<f64>,
    /// The video's server-side frame-extraction share in ms (docs/VIDEO.md, V4):
    /// measured around `extract_frames_bytes` at intake, `Some(0.0)` when the
    /// whole-video frame cache hit spares the ffmpeg pass. `None` for requests
    /// without a video. Rides `usage.timings` the way `vision_prep_ms` carries
    /// the tower's own decode+resize share.
    pub video_extract_ms: Option<f64>,
}

/// Scan a whitespace-split protocol tail for a `key=<f64>` token (the `DONE` line's
/// optional trailing fields, which ride after the fixed ones and are order-free).
pub(crate) fn parse_tail_ms(f: &[&str], key: &str) -> Option<f64> {
    f.iter()
        .find_map(|t| t.strip_prefix(key))
        .and_then(|v| v.parse().ok())
}

impl Default for EngineTimings {
    fn default() -> Self {
        Self {
            slot: 0,
            cache_n: 0,
            prompt_n: 0,
            prompt_ms: 1.0,
            predicted_n: 0,
            predicted_ms: 1.0,
            draft_n: None,
            draft_accepted: None,
            finish_reason: "stop".to_string(),
            stop_token_id: None,
            truncated: false,
            vision_ms: None,
            vision_prep_ms: None,
            video_extract_ms: None,
        }
    }
}

impl EngineTimings {
    pub fn round1(v: f64) -> f64 {
        (v * 10.0).round() / 10.0
    }

    pub fn round3(v: f64) -> f64 {
        (v * 1000.0).round() / 1000.0
    }

    /// Format into the `timings` JSON object matching `request_timings` in `serve/server.py`.
    pub fn to_json(&self, prompt_tokens: usize, completion_tokens: usize) -> JsonValue {
        let reused = self.cache_n.min(prompt_tokens);
        let p_n = if self.prompt_n > 0 {
            self.prompt_n
        } else {
            prompt_tokens.saturating_sub(reused)
        };
        let p_ms = Self::round1(self.prompt_ms);
        let d_n = if completion_tokens > 0 {
            completion_tokens
        } else {
            self.predicted_n
        };
        let d_ms = Self::round1(self.predicted_ms);
        let p_per_tok = if p_n > 0 {
            Self::round3(p_ms / p_n as f64)
        } else {
            0.0
        };
        let p_per_sec = if p_n > 0 && p_ms > 0.0 {
            Self::round1(p_n as f64 * 1000.0 / p_ms)
        } else {
            0.0
        };
        let d_per_tok = if d_n > 0 {
            Self::round3(d_ms / d_n as f64)
        } else {
            0.0
        };
        let d_per_sec = if d_n > 0 && d_ms > 0.0 {
            Self::round1(d_n as f64 * 1000.0 / d_ms)
        } else {
            0.0
        };
        let mut obj = JsonValue::obj(vec![
            ("cache_n", JsonValue::from(reused)),
            ("prompt_n", JsonValue::from(p_n)),
            ("prompt_ms", JsonValue::from(p_ms)),
            ("prompt_per_token_ms", JsonValue::from(p_per_tok)),
            ("prompt_per_second", JsonValue::from(p_per_sec)),
            ("predicted_n", JsonValue::from(d_n)),
            ("predicted_ms", JsonValue::from(d_ms)),
            ("predicted_per_token_ms", JsonValue::from(d_per_tok)),
            ("predicted_per_second", JsonValue::from(d_per_sec)),
        ]);
        if let Some(draft_n) = self.draft_n {
            obj.insert("draft_n", JsonValue::from(draft_n));
            obj.insert(
                "draft_n_accepted",
                JsonValue::from(self.draft_accepted.unwrap_or(0)),
            );
        }
        if let Some(vision_ms) = self.vision_ms {
            obj.insert("vision_ms", JsonValue::from(Self::round1(vision_ms)));
        }
        if let Some(vision_prep_ms) = self.vision_prep_ms {
            obj.insert(
                "vision_prep_ms",
                JsonValue::from(Self::round1(vision_prep_ms)),
            );
        }
        if let Some(video_extract_ms) = self.video_extract_ms {
            obj.insert(
                "video_extract_ms",
                JsonValue::from(Self::round1(video_extract_ms)),
            );
        }
        obj
    }
}

/// Crash/restart bookkeeping an engine reports (`/health`, `/metrics`, `/v1/talus/status`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EngineHealth {
    /// Engine processes that exited on their own (not through unload/shutdown).
    pub crashes: u64,
    /// Automatic restarts after a crash.
    pub restarts: u64,
    /// Set when the crash-loop cap was hit: the engine stays down until `load` (POST /load) or a server restart.
    pub down: Option<String>,
    /// The last crash: exit status, time and the engine's last stderr lines.
    pub last_crash: Option<String>,
    /// Crashed (or on its way out) and not restarted yet: the supervisor restarts it shortly (within the cap).
    pub restart_pending: bool,
    /// An automatic restart is loading the model now.
    pub restarting: bool,
}

/// Core `Engine` trait for `talus-server`.
pub trait Engine: Send + Sync {
    fn max_context(&self) -> usize;

    fn is_loaded(&self) -> bool {
        true
    }

    fn total_slots(&self) -> usize {
        1
    }

    fn model_path(&self) -> Option<&str> {
        None
    }

    fn build_version(&self) -> Option<&str> {
        Some("0.1.44")
    }

    /// Process id of the engine child, if it runs in one (`/v1/talus/status` `engine.rss_bytes`).
    fn pid(&self) -> Option<u32> {
        None
    }

    /// A value from the engine's start-up `INFO key=value` lines.
    fn info_value(&self, _key: &str) -> Option<String> {
        None
    }

    /// Whether the engine advertises on-demand, idle-only cache eviction (`INFO cache_evict=1`).
    fn supports_cache_evict(&self) -> bool {
        self.info_value("cache_evict").is_some_and(|v| v == "1")
    }

    /// Evict idle KV/conversation/vision caches without unloading weights.
    ///
    /// `Ok(true)` means the engine replied `EVICTED`; `Ok(false)` means `EVICT_BUSY`.
    /// The default is unsupported, so engines remain read-only unless they opt in explicitly.
    fn evict_cache(&self) -> Result<bool, EngineError> {
        Err(EngineError::Unsupported(
            "this engine does not support on-demand cache eviction".to_string(),
        ))
    }

    /// Cooperative memory reclaim: sends `SHRINK <target_bytes> [classes]` to a running engine
    /// and returns the actual bytes freed from its `SHRUNK <freed> <avail>` reply (`Ok(0)` when
    /// unloaded, unsupported, or nothing shrinkable). Never starts an unloaded engine.
    fn shrink_cache(&self, _target_bytes: u64, _classes: &str) -> Result<u64, EngineError> {
        Ok(0)
    }

    fn load(&self) -> Result<(), EngineError> {
        Ok(())
    }

    /// Free the model's memory; the next request or `load` brings it back. Engines that cannot say so: the server
    /// answers `/unload` with 501 and refuses `idle_unload_seconds`.
    fn unload(&self) -> Result<(), EngineError> {
        Err(EngineError::Unsupported(
            "this engine cannot unload".to_string(),
        ))
    }

    /// `unload` really frees the engine (and `load` / the next request brings it back).
    fn supports_lifecycle(&self) -> bool {
        false
    }

    /// Crash/restart state. Engines without a process report the default (no crashes).
    fn health(&self) -> EngineHealth {
        EngineHealth::default()
    }

    /// Called every moment by the server's supervisor thread: notice a crash and restart right away (within the cap),
    /// so clients polling `/health` recover without sending a request. Blocks while the model loads.
    fn supervise(&self) {}

    /// A request is inside the engine right now (holding it; others queue behind). None = not tracked.
    fn in_flight(&self) -> Option<usize> {
        None
    }

    /// Optional shared counter of HTTP generation requests currently being parsed/served.
    /// When `> 1`, the engine knows a concurrent burst has already arrived before tokenization
    /// finishes and skips speculative `go_solo_first` / `pull_back` hand-overs.
    fn set_gen_in_flight(&self, _counter: Arc<std::sync::atomic::AtomicUsize>) {}

    /// The engine's last `POOL` line (`--kv-pool-tokens`), for `/metrics` `live.kv_pool`.
    fn kv_pool(&self) -> Option<KvPoolMetrics> {
        None
    }

    /// The engine's last `VROW` line: what the vision path holds in unified
    /// memory, for `/v1/talus/status`'s `vision` object.
    fn vision_rowcache(&self) -> Option<VisionRowReport> {
        None
    }

    /// The engine's last `MEM` line: its per-category host-memory breakdown in
    /// bytes, for `/v1/talus/status`'s `footprint` object.
    fn mem_report(&self) -> Option<MemReport> {
        None
    }

    /// The engine's self-reported conservative host footprint in MiB (VmRSS + GTT), from
    /// `INFO footprint_mib=`; None when the engine reported none and none was measured.
    fn reported_footprint_mib(&self) -> Option<u64> {
        None
    }

    /// Live telemetry per slot (`/slots`), including ongoing decode tok/s.
    fn slots_telemetry(&self) -> Vec<SlotTelemetry> {
        Vec::new()
    }

    /// Stop the engine for good and wait until it has exited (its memory is free), before the server replaces
    /// itself with a new run config (talus-tui's apply). The default does nothing.
    fn shutdown(&self) {}

    /// Generate tokens for `req`, invoking `on_progress(read_tokens, total_tokens)` during prompt read
    /// and `on_token(token_id)` for each generated token (returning `false` stops early).
    fn generate(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError>;

    /// E1: the engine emits per-token logprobs when a request sets `sampling.logprobs` (`INFO logprobs=1`).
    fn supports_logprobs(&self) -> bool {
        false
    }

    /// As [`Self::generate`], and `on_token` also gets the token's logprobs when the request asked for them (and the
    /// engine supports them); else None. The default delegates to `generate` (no logprobs).
    fn generate_with_logprobs(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        self.generate(req, cancel, &mut |t| on_token(t, None), on_progress)
    }

    /// E2: teacher-forced scoring (`SCORE`, `INFO score=1`).
    fn supports_score(&self) -> bool {
        false
    }

    fn score(&self, _req: &ScoreRequest) -> Result<ScoreResult, EngineError> {
        Err(EngineError::Unsupported(
            "scoring not supported by this engine".to_string(),
        ))
    }

    /// SenseNova-Decision single-pass structured inference (`DECIDE`, `INFO decision=1`).
    fn supports_decision(&self) -> bool {
        self.info_value("decision").as_deref() == Some("1")
    }

    fn decide(&self, _hdr_json: &str, _bin: &[u8]) -> Result<String, EngineError> {
        Err(EngineError::Unsupported(
            "decision inference not supported by this engine".to_string(),
        ))
    }

    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32>;

    fn detokenize(&self, ids: &[u32]) -> String;

    fn cancel(&self);

    fn save_slot(&self, _slot_id: usize, _path: &Path) -> Result<(usize, usize, f64), EngineError> {
        Err(EngineError::InvalidRequest(
            "slot save/restore is not supported by this engine".to_string(),
        ))
    }

    fn restore_slot(
        &self,
        _slot_id: usize,
        _path: &Path,
    ) -> Result<(usize, usize, f64), EngineError> {
        Err(EngineError::InvalidRequest(
            "slot save/restore is not supported by this engine".to_string(),
        ))
    }

    fn erase_slot(&self, _slot_id: usize) -> Result<usize, EngineError> {
        Ok(0)
    }

    /// `VGEOM` between requests: the native vision tower's geometry constants
    /// (align, min_tokens, max_tokens) for the server's own resize predictor.  Engines without
    /// the tower answer ERR; engines without the command at all never get here (the server asks
    /// only when the config says the tower is native).
    fn vgeom(&self) -> Result<(i64, i64, i64), EngineError> {
        Err(EngineError::InvalidRequest(
            "this engine does not answer VGEOM".to_string(),
        ))
    }

    /// E6: the engine constrains output to `SamplingParams::json_schema`. Engines that do not say so get a 400 for
    /// `response_format: json_schema` instead of an unconstrained answer.
    fn supports_json_schema(&self) -> bool {
        false
    }
}

/// Context slack reserved by the inference engines (`generate.cpp`, `qwen4exp`, `laguna`, `mimo`):
/// all engines reject `prompt_tokens + max_new + CTX_SLACK > max_context` (matching `CTX_SLACK = 8` in `serve/server.py`).
pub const CTX_SLACK: usize = 8;

#[derive(Clone, Debug)]
struct MockState {
    turn: usize,
    last_prompt: Vec<u32>,
    last_max_new: usize,
    /// Multi-conversation prefix cache history (snapshots of prompt and prompt+reply).
    cache_snapshots: Vec<Vec<u32>>,
    saved_slots: HashMap<PathBuf, Vec<u32>>,
}

/// Configurable in-process mock engine (`ScriptedMockEngine`) supporting:
/// - Multi-turn scripted token streams (each request gets the next script and the last repeats, as in `serve/server.py`)
/// - Tool-call responses (Qwen XML, JSON, and GLM `<arg_key>` formats)
/// - `<think>...</think>` reasoning responses
/// - Prompt cache hits (`cache_n` via prefix matching across cached conversation snapshots or explicit override)
/// - Echoed prompts (`echo_prompt`)
/// - `ignore_eos` (runs through `<|im_end|>` up to `max_tokens`)
/// - `cache_prompt: false` (forces `cache_n = 0`)
/// - Speculative draft counts (`draft_n`, `draft_accepted`)
/// - Full stdio engine protocol simulation (`run_stdio_loop`: `INFO`, `READY`, `GEN`, `PP`, `RESUME`, `T`, `DONE`, `STOP`, `QUIT`).
pub struct ScriptedMockEngine {
    tok: ByteTokenizer,
    max_context: AtomicUsize,
    loaded: AtomicBool,
    scripts: Mutex<Vec<Vec<u32>>>,
    raw_scripts: Mutex<Vec<String>>,
    echo_prompt: AtomicBool,
    fixed_cache_n: Mutex<Option<usize>>,
    fixed_drafts: Mutex<Option<(usize, usize)>>,
    delay: Duration,
    cancelled: AtomicBool,
    state: Mutex<MockState>,
    /// E1/E2 support advertised (`INFO logprobs=1 score=1`) and served with deterministic mock values.
    logprobs_on: AtomicBool,
    score_on: AtomicBool,
    /// E6 tests: advertise json_schema support, and the last schema a request carried.
    json_schema_ok: AtomicBool,
    last_json_schema: Mutex<Option<String>>,
    /// On-demand cache eviction test controls.
    cache_evict: AtomicBool,
    evict_busy: AtomicBool,
    evictions: AtomicUsize,
    /// Batch mode (`--batch` on the mock): the engine-side protocol responder, and the bus the
    /// admission/pump machinery reads - the same client code path the real engine uses.
    batch: Mutex<Option<Arc<MockBatch>>>,
    /// Test hooks for `--kv-pool-tokens` (`PoolFull`, `finish = "pool"`, `live.kv_pool`).
    next_error: Mutex<Option<(EngineError, bool)>>,
    forced_finish: Mutex<Option<String>>,
    kv_pool_metrics: Mutex<Option<KvPoolMetrics>>,
    /// What a scripted `VROW` line (or `set_vision_rowcache`) leaves behind,
    /// mirrored by the real engine's stdout router.
    vision_rowcache: Mutex<Option<VisionRowReport>>,
}

/// The mock's deterministic logprobs for generated step `step` (0-based) choosing `tok`: the token is the top-1.
pub fn mock_token_logprob(step: usize, tok: u32, k: usize) -> TokenLogprob {
    let lp = -0.05 * ((step % 7) as f32) - 0.01;
    let mut top = Vec::with_capacity(k);
    for j in 0..k {
        if j == 0 {
            top.push((tok, lp));
        } else {
            top.push((tok.wrapping_add(j as u32), lp - j as f32));
        }
    }
    TokenLogprob { logprob: lp, top }
}

impl Default for ScriptedMockEngine {
    fn default() -> Self {
        Self::new(ByteTokenizer::new())
    }
}

impl ScriptedMockEngine {
    pub fn new(tok: ByteTokenizer) -> Self {
        Self::with_tokenizer(
            tok,
            vec!["Thinking about it.</think>\n\nHello from the mock engine.".to_string()],
            32768,
        )
    }

    pub fn with_scripts(scripts: Vec<String>) -> Self {
        Self::with_tokenizer(ByteTokenizer::new(), scripts, 32768)
    }

    pub fn with_tokenizer(tok: ByteTokenizer, scripts: Vec<String>, max_context: usize) -> Self {
        let scripts = if scripts.is_empty() {
            vec!["Thinking about it.</think>\n\nHello from the mock engine.".to_string()]
        } else {
            scripts
        };
        let end = tok.encode("<|im_end|>", true);
        let encoded = scripts
            .iter()
            .map(|s| {
                let mut ids = tok.encode(s, true);
                ids.extend_from_slice(&end);
                ids
            })
            .collect();
        Self {
            tok,
            max_context: AtomicUsize::new(max_context),
            loaded: AtomicBool::new(true),
            scripts: Mutex::new(encoded),
            raw_scripts: Mutex::new(scripts),
            echo_prompt: AtomicBool::new(false),
            fixed_cache_n: Mutex::new(None),
            fixed_drafts: Mutex::new(None),
            delay: Duration::ZERO,
            cancelled: AtomicBool::new(false),
            state: Mutex::new(MockState {
                turn: 0,
                last_prompt: Vec::new(),
                last_max_new: 0,
                cache_snapshots: Vec::new(),
                saved_slots: HashMap::new(),
            }),
            logprobs_on: AtomicBool::new(false),
            score_on: AtomicBool::new(false),
            json_schema_ok: AtomicBool::new(false),
            last_json_schema: Mutex::new(None),
            cache_evict: AtomicBool::new(false),
            evict_busy: AtomicBool::new(false),
            evictions: AtomicUsize::new(0),
            batch: Mutex::new(None),
            next_error: Mutex::new(None),
            forced_finish: Mutex::new(None),
            kv_pool_metrics: Mutex::new(None),
            vision_rowcache: Mutex::new(None),
        }
    }

    /// Advertise and serve E1 logprobs (mock values, see [`mock_token_logprob`]).
    pub fn set_logprobs_support(&self, on: bool) {
        self.logprobs_on.store(on, Ordering::Relaxed);
    }

    /// Advertise and serve E2 scoring (mock values: position i = `mock_token_logprob(i, id, k)`).
    pub fn set_score_support(&self, on: bool) {
        self.score_on.store(on, Ordering::Relaxed);
    }

    pub fn set_json_schema_support(&self, on: bool) {
        self.json_schema_ok.store(on, Ordering::Relaxed);
    }

    /// Advertise and serve on-demand idle cache eviction in the in-process mock.
    pub fn set_cache_evict_support(&self, on: bool) {
        self.cache_evict.store(on, Ordering::Relaxed);
    }

    /// Force the mock's `EVICT_BUSY` reply for endpoint tests.
    pub fn set_evict_busy(&self, on: bool) {
        self.evict_busy.store(on, Ordering::Relaxed);
    }

    pub fn evictions(&self) -> usize {
        self.evictions.load(Ordering::Relaxed)
    }

    /// The `json_schema` of the last generate request (E6 tests).
    pub fn last_json_schema(&self) -> Option<String> {
        self.last_json_schema.lock().unwrap().clone()
    }

    pub fn set_max_context(&self, ctx: usize) {
        self.max_context.store(ctx.max(1), Ordering::Relaxed);
    }

    pub fn last_max_new(&self) -> usize {
        self.state.lock().unwrap().last_max_new
    }

    pub fn set_scripts(&self, scripts: Vec<String>) {
        let end = self.tok.encode("<|im_end|>", true);
        let encoded = scripts
            .iter()
            .map(|s| {
                let mut ids = self.tok.encode(s, true);
                ids.extend_from_slice(&end);
                ids
            })
            .collect();
        *self.scripts.lock().unwrap() = encoded;
        *self.raw_scripts.lock().unwrap() = scripts;
        self.state.lock().unwrap().turn = 0;
    }

    pub fn set_echo_prompt(&self, echo: bool) {
        self.echo_prompt.store(echo, Ordering::Relaxed);
    }

    pub fn set_fixed_cache_n(&self, cache_n: Option<usize>) {
        *self.fixed_cache_n.lock().unwrap() = cache_n;
    }

    pub fn set_fixed_drafts(&self, drafts: Option<(usize, usize)>) {
        *self.fixed_drafts.lock().unwrap() = drafts;
    }

    /// Return `err` on every subsequent generate call (or after emitting one token when `after_token` is true).
    pub fn set_next_error(&self, err: Option<EngineError>, after_token: bool) {
        *self.next_error.lock().unwrap() = err.map(|e| (e, after_token));
    }

    pub fn set_forced_finish(&self, finish: Option<String>) {
        *self.forced_finish.lock().unwrap() = finish;
    }

    pub fn set_kv_pool(&self, pool: Option<KvPoolMetrics>) {
        *self.kv_pool_metrics.lock().unwrap() = pool;
    }

    /// Seed what `/v1/talus/status`'s `vision` object reports, the way a real
    /// engine's `VROW` line would.
    pub fn set_vision_rowcache(&self, report: Option<VisionRowReport>) {
        *self.vision_rowcache.lock().unwrap() = report;
    }

    pub fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    pub fn last_prompt(&self) -> Vec<u32> {
        self.state.lock().unwrap().last_prompt.clone()
    }

    fn compute_reused(prompt_ids: &[u32], snapshots: &[Vec<u32>]) -> usize {
        if prompt_ids.len() <= 1 {
            return 0;
        }
        let max_reused = prompt_ids.len() - 1;
        let mut best = 0usize;
        for snap in snapshots {
            let common = prompt_ids
                .iter()
                .zip(snap.iter())
                .take_while(|(a, b)| a == b)
                .count();
            best = best.max(common.min(max_reused));
        }
        best
    }

    fn record_snapshot(state: &mut MockState, seq: Vec<u32>) {
        if seq.is_empty() {
            return;
        }
        if !state.cache_snapshots.iter().any(|s| s == &seq) {
            if state.cache_snapshots.len() >= 32 {
                state.cache_snapshots.remove(0);
            }
            state.cache_snapshots.push(seq);
        }
    }

    /// Run a Strata/Talus stdio engine protocol loop over `reader` and `writer`.
    /// Useful both for testing `StdioSubprocessEngine` and for running `talus-server --mock-stdio-worker`
    /// as the backend engine executable for `serve/server.py --engine strata`!
    pub fn run_stdio_loop<R: BufRead, W: Write>(
        &self,
        mut reader: R,
        mut writer: W,
    ) -> std::io::Result<()> {
        let ctx = self.max_context();
        writeln!(
            writer,
            "INFO version=0.1.44 arena_mib=1024 vram_free_mib=8192 slot_cache=1"
        )?;
        if self.logprobs_on.load(Ordering::Relaxed) || self.score_on.load(Ordering::Relaxed) {
            writeln!(
                writer,
                "INFO logprobs={} score={}",
                u8::from(self.logprobs_on.load(Ordering::Relaxed)),
                u8::from(self.score_on.load(Ordering::Relaxed))
            )?;
        }
        if self.cache_evict.load(Ordering::Relaxed) {
            writeln!(writer, "INFO cache_evict=1")?;
        }
        writeln!(writer, "READY {ctx} stop")?;
        writer.flush()?;

        let mut line = String::new();
        while reader.read_line(&mut line)? > 0 {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                line.clear();
                continue;
            }
            if trimmed == "QUIT" {
                break;
            }
            if trimmed == "STOP" {
                self.cancel();
                line.clear();
                continue;
            }
            if trimmed == "EVICT" {
                match self.evict_cache() {
                    Ok(true) => writeln!(writer, "EVICTED")?,
                    Ok(false) => writeln!(writer, "EVICT_BUSY")?,
                    Err(EngineError::Unsupported(message)) => {
                        writeln!(writer, "EVICT_UNSUPPORTED {message}")?
                    }
                    Err(e) => writeln!(writer, "ERR {e}")?,
                }
                writer.flush()?;
                line.clear();
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("SHRINK") {
                let target = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let freed = self.shrink_cache(target, "").unwrap_or(0);
                writeln!(writer, "SHRUNK {freed} 68719476736")?;
                writer.flush()?;
                line.clear();
                continue;
            }
            if trimmed == "CLEAR" {
                let n = self.erase_slot(0).unwrap_or(0);
                writeln!(writer, "CLEARED {n}")?;
                writer.flush()?;
                line.clear();
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("SAVE ") {
                let path = Path::new(rest.trim());
                match self.save_slot(0, path) {
                    Ok((n, _, _)) => writeln!(writer, "SAVED {n}")?,
                    Err(e) => writeln!(writer, "ERR {e}")?,
                }
                writer.flush()?;
                line.clear();
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("RESTORE ") {
                let path = Path::new(rest.trim());
                match self.restore_slot(0, path) {
                    Ok((n, _, _)) => writeln!(writer, "RESTORED {n}")?,
                    Err(e) => writeln!(writer, "ERR {e}")?,
                }
                writer.flush()?;
                line.clear();
                continue;
            }
            if trimmed.starts_with("SCORE ") {
                match parse_score_cmd(trimmed) {
                    Ok(req) => match self.score(&req) {
                        Ok(res) => {
                            for p in &res.positions {
                                writeln!(writer, "{}", p.to_line())?;
                            }
                            writeln!(
                                writer,
                                "DONE {} {} {:.1} {:.1} stop 0 0 0",
                                0,
                                req.prompt_ids.len() + req.continuation_ids.len(),
                                res.prompt_ms,
                                res.total_ms
                            )?;
                        }
                        Err(e) => writeln!(writer, "ERR {e}")?,
                    },
                    Err(e) => writeln!(writer, "ERR {e}")?,
                }
                writer.flush()?;
                line.clear();
                continue;
            }
            if trimmed.starts_with("VRAM") {
                writeln!(
                    writer,
                    "VRAM free_mib=8192 target_mib=700 released_mib=0 evicted=0"
                )?;
                writer.flush()?;
                line.clear();
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("GEN ") {
                // crash tests: TALUS_MOCK_CRASH_FILE=<path>: while that file exists, a GEN removes it and exits 3
                if let Some(f) = std::env::var_os("TALUS_MOCK_CRASH_FILE") {
                    if std::fs::remove_file(&f).is_ok() {
                        eprintln!("mock engine: simulated crash on GEN");
                        // one token first: a crash mid-request, not one before any answer (those are sent again)
                        writeln!(writer, "T 97")?;
                        writer.flush()?;
                        std::process::exit(3);
                    }
                }
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() < 2 {
                    writeln!(writer, "ERR malformed GEN command")?;
                    writer.flush()?;
                    line.clear();
                    continue;
                }
                let max_new_tokens = parts[0].parse::<usize>().unwrap_or(64);
                let mut sampling = SamplingParams::default();
                for &kv in &parts[1..parts.len() - 1] {
                    if let Some((k, v)) = kv.split_once('=') {
                        match k {
                            "temperature" => {
                                if let Ok(val) = v.parse() {
                                    sampling.temperature = val;
                                }
                            }
                            "top_p" => {
                                if let Ok(val) = v.parse() {
                                    sampling.top_p = val;
                                }
                            }
                            "top_k" => {
                                if let Ok(val) = v.parse() {
                                    sampling.top_k = val;
                                }
                            }
                            "min_p" => {
                                if let Ok(val) = v.parse() {
                                    sampling.min_p = val;
                                }
                            }
                            "penalty_repeat" => {
                                if let Ok(val) = v.parse() {
                                    sampling.repeat_penalty = val;
                                }
                            }
                            "penalty_freq" => {
                                if let Ok(val) = v.parse() {
                                    sampling.frequency_penalty = val;
                                }
                            }
                            "penalty_present" => {
                                if let Ok(val) = v.parse() {
                                    sampling.presence_penalty = val;
                                }
                            }
                            "penalty_last_n" => {
                                if let Ok(val) = v.parse() {
                                    sampling.penalty_last_n = val;
                                }
                            }
                            "seed" => sampling.seed = v.parse().ok(),
                            "ignore_eos" => sampling.ignore_eos = v == "1" || v == "true",
                            "cache" => sampling.cache_prompt = !(v == "0" || v == "false"),
                            "ckpt" => sampling.checkpoint = !(v == "0" || v == "false"),
                            "pin" => sampling.pin_prefix_tokens = v.parse().ok(),
                            "logprobs" => sampling.logprobs = v.parse().ok(),
                            _ => {}
                        }
                    }
                }
                let ids_str = parts[parts.len() - 1];
                let prompt_ids: Vec<u32> = ids_str
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| s.parse::<u32>().ok())
                    .collect();
                let req = GenerateRequest {
                    prompt_ids: prompt_ids.clone(),
                    max_new_tokens,
                    sampling,
                    stop_tokens: self.tok.stop_tokens.clone(),
                    stop_strings: Vec::new(),
                    embeddings: None,
                    img_keys: None,
                    raw_frame: None,
                    lens: Vec::new(),
                    img_px: None,
                    vid_keys: None,
                    vid_frames: None,
                    vid_pad: None,
                };
                let cancel = Arc::new(AtomicBool::new(false));
                let mut emitted_tokens = Vec::new();
                let res = self.generate_with_logprobs(
                    &req,
                    cancel,
                    &mut |tok_id, lp| {
                        emitted_tokens.push((tok_id, lp));
                        true
                    },
                    &mut |_read, _total| {},
                );
                match res {
                    Ok(timings) => {
                        if timings.cache_n > 0 {
                            writeln!(writer, "RESUME {}", timings.cache_n)?;
                        }
                        writeln!(
                            writer,
                            "PP {} {} {:.1} 1000.0",
                            timings.prompt_n,
                            prompt_ids.len(),
                            timings.prompt_ms
                        )?;
                        // A real engine streams its T lines as tokens land; this
                        // mock buffers and bursts.  The opt-in pace knob spreads
                        // them over wall clock so a live-telemetry test can sample
                        // a decoding window (default off: every existing run is
                        // untouched).
                        let pace_ms = std::env::var("TALUS_MOCK_TOKEN_PACE_MS")
                            .ok()
                            .and_then(|v| v.parse::<u64>().ok())
                            .unwrap_or(0);
                        for (tok_id, lp) in emitted_tokens {
                            if let Some(lp) = lp {
                                writeln!(writer, "{}", lp.to_line())?;
                            }
                            if pace_ms > 0 {
                                std::thread::sleep(std::time::Duration::from_millis(pace_ms));
                            }
                            writeln!(writer, "T {tok_id}")?;
                        }
                        let draft_acc = timings.draft_accepted.unwrap_or(0);
                        let draft_off = timings.draft_n.unwrap_or(0);
                        writeln!(
                            writer,
                            "DONE {} {} {:.1} {:.1} {} {} {} {} 0 0 0 0 0.0 {}",
                            timings.predicted_n,
                            prompt_ids.len(),
                            timings.prompt_ms,
                            timings.predicted_ms,
                            timings.finish_reason,
                            draft_acc,
                            draft_off,
                            timings.cache_n,
                            timings.prompt_n
                        )?;
                        writer.flush()?;
                    }
                    Err(e) => {
                        writeln!(writer, "ERR {e}")?;
                        writer.flush()?;
                    }
                }
            }
            line.clear();
        }
        Ok(())
    }
}

/// The mock's batch mode: a responder thread that speaks the engine side of the slot protocol
/// (`BGEN` answered on the control lines, the slot's own `BT`/`BDONE` window, `BSTOP` ending a
/// slot at its next line), and the bus the machinery reads - so a mock-hosted request runs
/// through the very admission/pump code the stdio engine uses.
pub(crate) struct MockBatch {
    pub(crate) bus: Arc<EngineBus>,
    feeder: Arc<BusFeeder>,
    tx: mpsc::Sender<String>,
    scripts: Arc<Mutex<std::collections::VecDeque<Vec<u32>>>>,
    pace_ms: Arc<AtomicU64>,
    refusals: Arc<AtomicUsize>,
    /// Pipelined groups the mock reports (`set_batch_groups`), for the picker's group rules.
    groups: Arc<AtomicUsize>,
    stopped: Arc<Mutex<std::collections::HashSet<usize>>>,
    /// Concurrent requests serialize on their admission, exactly as the real server's control
    /// handoff does: one `BGEN` answered on the control lines at a time.
    admit_lock: Arc<Mutex<()>>,
    /// How often the control lines have been taken (server.py's `ctl_epoch`): a request
    /// parked by a give-way (#656) watches it to know the requests waiting then went first.
    admit_epoch: AtomicU64,
    /// A `STOP` that lands on the control lines while a solo (`GEN`) leg streams: the leg's
    /// thread ends it at its next token with a `cancel`-finished `DONE`. `solo_gen` is the
    /// leg's number: the `STOP` an admission races out (a finished leg's) clears only its own
    /// leg's flag, never the running one's.
    solo_stop: Arc<AtomicBool>,
    solo_gen: Arc<AtomicUsize>,
    /// Whether the mock's engine keeps slot sessions cached (`INFO slot_cache=1`, the
    /// pull-back's precondition). On: the responder's slots do hold their conversations.
    slot_cache: AtomicBool,
    /// The slot a running leg was asked to stop its prompt read into (`BYIELD`); -1
    /// when nobody asked. The leg threads consume it at their next read boundary.
    yield_slot: Arc<AtomicIsize>,
    /// How quiet a mock leg goes before it asks to give way - the mock's stand-in for
    /// `YIELD_POLL`, so the give-way test does not run at the real engine's half second.
    yield_poll_ms: AtomicU64,
    /// Whether the mock engine takes `BYIELD` at all - off mirrors the real engine's
    /// gate refusing the park (`can` false): the line is consumed, no `YIELDED` comes.
    yield_takes: AtomicBool,
    /// The solo-if-idle policy (`set_parallel_solo`; off by default in the mock, where every
    /// existing batch test scripts its request straight into a slot).
    parallel_solo: Arc<AtomicBool>,
    /// The mock's control-line queue count, watched by a running solo leg and by the
    /// solo-if-idle decision - the real engine's `waiters` mirrored for the policy tests.
    waiters: Waiters,
}

impl ScriptedMockEngine {
    /// The solo-if-idle policy for the mock's batch mode (the real engine defaults it on; the
    /// mock defaults it off so slot tests stay about slots).
    pub fn set_parallel_solo(&self, on: bool) {
        if let Some(b) = self.batch.lock().unwrap().clone() {
            b.parallel_solo.store(on, Ordering::Relaxed);
        }
    }

    /// Put the mock in batch mode with `n` engine slots (idempotent). Scripts set afterwards are
    /// served one per `BGEN`.
    pub fn set_batch_slots(&self, n: usize) {
        let mut slot = self.batch.lock().unwrap();
        if slot.is_some() {
            return;
        }
        let (bus, feeder) = EngineBus::manual(n);
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new(MockBatch {
            bus,
            feeder: Arc::new(feeder),
            tx,
            scripts: Arc::new(Mutex::new(std::collections::VecDeque::new())),
            groups: Arc::new(AtomicUsize::new(1)),
            pace_ms: Arc::new(AtomicU64::new(0)),
            refusals: Arc::new(AtomicUsize::new(0)),
            stopped: Arc::new(Mutex::new(std::collections::HashSet::new())),
            admit_lock: Arc::new(Mutex::new(())),
            admit_epoch: AtomicU64::new(0),
            solo_stop: Arc::new(AtomicBool::new(false)),
            solo_gen: Arc::new(AtomicUsize::new(0)),
            slot_cache: AtomicBool::new(true),
            yield_slot: Arc::new(AtomicIsize::new(-1)),
            yield_poll_ms: AtomicU64::new(500),
            yield_takes: AtomicBool::new(true),
            parallel_solo: Arc::new(AtomicBool::new(false)),
            waiters: Waiters::default(),
        });
        let responder = shared.clone();
        thread::spawn(move || mock_batch_responder(rx, responder));
        *slot = Some(shared);
    }

    /// The pipelined group count the batch client should see (the engine's `INFO
    /// batch_groups=`), for the slot choice's group rules.
    pub fn set_batch_groups(&self, g: usize) {
        let slot = self.batch.lock().unwrap();
        if let Some(b) = slot.as_ref() {
            b.groups.store(g, Ordering::Relaxed);
        }
    }

    /// The token scripts the batch responder serves, one per `BGEN`.
    pub fn set_batch_scripts(&self, scripts: Vec<Vec<u32>>) {
        let Some(b) = self.batch.lock().unwrap().clone() else {
            return;
        };
        let mut q = b.scripts.lock().unwrap();
        q.clear();
        q.extend(scripts);
    }

    /// Pause between a slot's `BT` lines, so a test can `BSTOP` a running one.
    pub fn set_batch_pace_ms(&self, ms: u64) {
        if let Some(b) = self.batch.lock().unwrap().clone() {
            b.pace_ms.store(ms, Ordering::Relaxed);
        }
    }

    /// How quiet a leg goes before it asks to give way (#656), in ms - the mock's
    /// stand-in for `YIELD_POLL`, so a give-way test need not wait the real half second.
    pub fn set_yield_poll_ms(&self, ms: u64) {
        if let Some(b) = self.batch.lock().unwrap().clone() {
            b.yield_poll_ms.store(ms, Ordering::Relaxed);
        }
    }

    /// Whether the mock engine honours `BYIELD`; off it swallows the line the way the
    /// real engine's gate does, and the client's un-taken slot claim must come back.
    pub fn set_yield_takes(&self, takes: bool) {
        if let Some(b) = self.batch.lock().unwrap().clone() {
            b.yield_takes.store(takes, Ordering::Relaxed);
        }
    }

    /// The next `n` BGENs are refused (`ERR BGEN:`), exercising the park-and-retry path.
    pub fn seed_batch_refusals(&self, n: usize) {
        if let Some(b) = self.batch.lock().unwrap().clone() {
            b.refusals.store(n, Ordering::Relaxed);
        }
    }

    /// The mock's batch bus, for assertions about slot state.
    #[allow(dead_code)] // the cfg(test) slot tests are its only callers so far
    pub(crate) fn batch_bus(&self) -> Option<Arc<EngineBus>> {
        self.batch.lock().unwrap().as_ref().map(|b| b.bus.clone())
    }

    /// One request through the slot protocol: admit, then read the slot to its `BDONE`. The
    /// stop-token conventions match the solo path: the stop token is suppressed (the engine does
    /// emit it as a `BT`, and the slot ends there - the machinery then waits for the `BDONE`
    /// that follows in the same window, their #1869).
    fn generate_via_batch(
        &self,
        b: Arc<MockBatch>,
        req: &GenerateRequest,
        cancel: &Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        self.load()?;
        let keys = req.sampling.to_gen_keys();
        let sink = crate::batch::ScriptSink(b.tx.clone());
        let client = crate::batch::BatchClient {
            bus: &b.bus,
            sink: &sink,
            groups: b.groups.load(Ordering::Relaxed),
        };
        // The solo-if-idle mirror of `StdioSubprocessEngine::generate_with_logprobs`,
        // pull-back and all: register at the queue, take the mock's admission lock (its
        // `proc`), and run the leg on the control lines when the engine is alone - an
        // arrival's queueing evicts it; and a slot leg that finds the engine alone ends
        // its window with a `BSTOP` and continues on the control lines (server.py's
        // `_may_go_solo`) - and a read ahead of its first token stops at a chunk
        // boundary into a slot when a much shorter request waits (#656's `BYIELD`).
        let orig_prompt_len = req.prompt_ids.len();
        let mut reused_at_start: Option<usize> = None;
        let mut yield_prompt_ms = 0.0f64;
        let mut carry: Vec<EngineTimings> = Vec::new();
        let mut emitted_total = 0usize;
        let mut pulls = 0usize;
        let mut yields = 0usize;
        let mut slot_hint: Option<usize> = None;
        let mut prompt: Vec<u32> = req.prompt_ids.clone();
        let mut proc_guard: Option<std::sync::MutexGuard<'_, ()>> = None;
        let composed = |legs: &[EngineTimings], t: EngineTimings| match legs {
            [] => t,
            _ => compose_legs_all(legs, t),
        };
        loop {
            let left = req.max_new_tokens.saturating_sub(emitted_total);
            if b.parallel_solo.load(Ordering::Relaxed) && left > 1 && slot_hint.is_none() {
                let ticket = b.waiters.register(prompt.len());
                let mut guard = mock_take_admit(&b);
                drop(ticket);
                if b.bus.slots_idle() && b.waiters.count() == 0 {
                    let evict = || b.waiters.count() > 0;
                    match self.mock_solo_leg(
                        &b,
                        &sink,
                        req,
                        &prompt,
                        left,
                        &keys,
                        cancel,
                        &evict,
                        Some(&|| -> Option<usize> {
                            if !b.parallel_solo.load(Ordering::Relaxed)
                                || req.embeddings.is_some()
                                || yields >= YIELDS_MAX
                                || !b.waiters.shorter_waiting(prompt.len())
                            {
                                return None;
                            }
                            BatchClient {
                                bus: &b.bus,
                                sink: &sink,
                                groups: 1,
                            }
                            .try_pick(&prompt)
                        }),
                        on_token,
                        on_progress,
                    )? {
                        SoloOutcome::Done(t) => {
                            return Ok(composed(
                                &carry,
                                finalize_prompt_timings(
                                    t,
                                    orig_prompt_len,
                                    &mut reused_at_start,
                                    &mut yield_prompt_ms,
                                ),
                            ));
                        }
                        SoloOutcome::Yielded {
                            reserved,
                            read,
                            mut timings,
                        } => {
                            yields += 1;
                            if reused_at_start.is_none() {
                                reused_at_start = Some(timings.cache_n.min(orig_prompt_len));
                            }
                            yield_prompt_ms += timings.prompt_ms;
                            if cancel.load(Ordering::Relaxed) {
                                b.bus.release_done(reserved, held_prefix(&prompt, read));
                                timings.prompt_ms = yield_prompt_ms;
                                let cache_n = reused_at_start.unwrap_or(timings.cache_n);
                                timings.cache_n = cache_n;
                                timings.prompt_n = read.saturating_sub(cache_n);
                                return Ok(composed(&carry, timings));
                            }
                            // The re-take behind the shorter waiters, as the real
                            // engine's does.
                            std::mem::drop(guard);
                            let _t = re_take_turn(&b.waiters, &b.admit_epoch, cancel, prompt.len());
                            guard = mock_take_admit(&b);
                            drop(_t);
                            slot_hint = Some(reserved);
                        }
                        SoloOutcome::Evicted { emitted, timings } => {
                            let mut t = finalize_prompt_timings(
                                timings,
                                orig_prompt_len,
                                &mut reused_at_start,
                                &mut yield_prompt_ms,
                            );
                            if cancel.load(Ordering::Relaxed) {
                                return Ok(composed(&carry, t));
                            }
                            let spent = emitted.len();
                            if left.saturating_sub(spent) == 0 {
                                t.finish_reason = "length".to_string();
                                return Ok(composed(&carry, t));
                            }
                            carry.push(t);
                            emitted_total += spent;
                            prompt.extend(emitted);
                        }
                    }
                }
                // A promoted leg admits with the lock still held, as the real engine's
                // evicted leg keeps `proc` through its BGEN handshake.
                proc_guard = Some(guard);
            }
            let max_new = left;
            let csv = prompt
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let cmd = |slot: usize| format!("BGEN {slot} {max_new}{keys} {csv}");
            let is_stop = |t: u32| self.tok.is_stop_token(t) || req.stop_tokens.contains(&t);
            let leg = {
                // The mirror of `reserve_slot`: claim now if a slot is free, and
                // hand the mock's control lines back for the wait when none is
                // (#1603); the give-way question rides `admit` (#656).
                let mut admit_guard = proc_guard.take();
                if slot_hint.is_some() && admit_guard.is_none() {
                    admit_guard = Some(mock_take_admit(&b));
                }
                let r = client.admit(
                    &cmd,
                    None,
                    &prompt,
                    slot_hint.take(),
                    &mut || -> Result<usize, EngineError> {
                        let picker = BatchClient {
                            bus: &b.bus,
                            sink: &sink,
                            groups: 1,
                        };
                        if let Some(s) = picker.try_pick_imgs_for(None, &prompt, Some(&[])) {
                            if admit_guard.is_none() {
                                admit_guard = Some(mock_take_admit(&b));
                            }
                            return Ok(s);
                        }
                        admit_guard = None;
                        let mut waiter = b.bus.register_slot_wait();
                        let s = loop {
                            if let Some(s) =
                                picker.try_pick_imgs_for(Some(waiter.id()), &prompt, Some(&[]))
                            {
                                waiter.disarm();
                                break s;
                            }
                            if cancel.load(Ordering::Relaxed) {
                                return Err(EngineError::Cancelled);
                            }
                            b.bus.wait_slot_for(waiter.id(), crate::batch::CLAIM_WAIT);
                        };
                        admit_guard = Some(mock_take_admit(&b));
                        Ok(s)
                    },
                    Some(&|| {
                        b.parallel_solo.load(Ordering::Relaxed)
                            && req.embeddings.is_none()
                            && yields < YIELDS_MAX
                            && b.waiters.shorter_waiting(prompt.len())
                    }),
                    None,
                    cancel,
                    &mut |t, lp| {
                        if is_stop(t) && !req.sampling.ignore_eos {
                            false
                        } else {
                            on_token(t, lp)
                        }
                    },
                    on_progress,
                )?;
                r
            };
            if let Some(read) = leg.yielded {
                // The mock mirrors `generate_with_logprobs` here too: re-take the
                // lines behind the shorter waiters and finish the read in the slot.
                yields += 1;
                let leg_reused = leg.done_reused.unwrap_or(leg.reused).min(orig_prompt_len);
                if reused_at_start.is_none() {
                    reused_at_start = Some(leg_reused);
                }
                yield_prompt_ms += leg.prompt_ms;
                if cancel.load(Ordering::Relaxed) {
                    let cache_n = reused_at_start.unwrap_or(leg_reused);
                    return Ok(composed(
                        &carry,
                        EngineTimings {
                            slot: leg.slot,
                            cache_n,
                            prompt_n: read.saturating_sub(cache_n),
                            prompt_ms: yield_prompt_ms,
                            predicted_n: 0,
                            predicted_ms: 0.5,
                            draft_n: None,
                            draft_accepted: None,
                            vision_ms: leg.vision_ms,
                            vision_prep_ms: leg.vision_prep_ms,
                            video_extract_ms: None,
                            truncated: false,
                            finish_reason: "cancel".to_string(),
                            stop_token_id: leg.stop_token_id,
                        },
                    ));
                }
                let _t = re_take_turn(&b.waiters, &b.admit_epoch, cancel, prompt.len());
                proc_guard = Some(mock_take_admit(&b));
                drop(_t);
                slot_hint = Some(leg.slot);
                continue;
            }
            if leg.cancelled {
                // The consumer left during admission: the machinery already `BSTOP`ped
                // the slot (if it continued) and handed its lines to the router.
                return Ok(composed(
                    &carry,
                    finalize_prompt_timings(
                        EngineTimings {
                            slot: leg.slot,
                            cache_n: leg.reused,
                            prompt_n: leg.prompt_n,
                            prompt_ms: leg.prompt_ms,
                            predicted_n: 0,
                            predicted_ms: 0.5,
                            draft_n: None,
                            draft_accepted: None,
                            vision_ms: leg.vision_ms,
                            vision_prep_ms: leg.vision_prep_ms,
                            video_extract_ms: None,
                            truncated: false,
                            finish_reason: if leg.finish == "stop" {
                                "stop".to_string()
                            } else {
                                "cancel".to_string()
                            },
                            stop_token_id: leg.stop_token_id,
                        },
                        orig_prompt_len,
                        &mut reused_at_start,
                        &mut yield_prompt_ms,
                    ),
                ));
            }
            if !leg.cont {
                // The admission consumed the whole leg. Its token rides `on_token`
                // already - either yielded, or suppressed as a stop token, which then
                // does not count as predicted.
                return Ok(composed(
                    &carry,
                    finalize_prompt_timings(
                        EngineTimings {
                            slot: leg.slot,
                            cache_n: leg.reused,
                            prompt_n: leg.prompt_n,
                            prompt_ms: leg.prompt_ms,
                            predicted_n: leg
                                .admission
                                .into_iter()
                                .count()
                                .saturating_sub(if leg.finish == "stop" { 1 } else { 0 }),
                            predicted_ms: 0.5,
                            draft_n: None,
                            draft_accepted: None,
                            vision_ms: leg.vision_ms,
                            vision_prep_ms: leg.vision_prep_ms,
                            video_extract_ms: None,
                            truncated: leg.finish == "pool",
                            finish_reason: if leg.finish.is_empty() {
                                "length".to_string()
                            } else {
                                leg.finish
                            },
                            stop_token_id: leg.stop_token_id,
                        },
                        orig_prompt_len,
                        &mut reused_at_start,
                        &mut yield_prompt_ms,
                    ),
                ));
            }
            let emitted: Vec<u32> = leg.admission.into_iter().collect();
            let slot = leg.slot;
            let emitted_before = emitted_total;
            // The pull-back mirror of `pump_slot`'s predicate.
            let pullable = b.parallel_solo.load(Ordering::Relaxed)
                && req.embeddings.is_none()
                && b.slot_cache.load(Ordering::Relaxed)
                && pulls < SOLO_AGAIN_MAX;
            let pull_back: PullBack<'_> = if pullable {
                Some(Box::new(|em: &[u32]| {
                    req.max_new_tokens.saturating_sub(emitted_before + em.len())
                        >= SOLO_AGAIN_MIN_LEFT
                        && b.bus.only_busy_is(slot)
                        && b.waiters.count() == 0
                }))
            } else {
                None
            };
            let res = client.pump(
                leg.slot,
                &prompt,
                &emitted,
                cancel,
                &mut |t| {
                    if is_stop(t) && !req.sampling.ignore_eos {
                        false // suppressed, as the solo path suppresses it: the slot ends here
                    } else {
                        on_token(t, None)
                    }
                },
                pull_back.as_deref(),
            )?;
            // The engine's `produced` counts the stop token the solo path suppresses
            // (their #1869's slot end is that same token); a cancelled leg absorbs its
            // last tokens unreported.
            let suppressed = match res.finish.as_str() {
                "stop" | "abort" => 1,
                _ => 0,
            };
            let timings = finalize_prompt_timings(
                EngineTimings {
                    slot: leg.slot,
                    cache_n: leg.reused,
                    prompt_n: leg.prompt_n,
                    prompt_ms: leg.prompt_ms,
                    predicted_n: res.produced.saturating_sub(suppressed),
                    predicted_ms: res.decode_ms.max(0.5),
                    draft_n: None,
                    draft_accepted: None,
                    vision_ms: leg.vision_ms,
                    vision_prep_ms: leg.vision_prep_ms,
                    video_extract_ms: None,
                    truncated: res.finish == "pool",
                    finish_reason: if res.finish == "abort" {
                        "stop".to_string()
                    } else {
                        res.finish.clone()
                    },
                    stop_token_id: leg.stop_token_id,
                },
                orig_prompt_len,
                &mut reused_at_start,
                &mut yield_prompt_ms,
            );
            if res.pulled_back
                && res.finish == "cancel"
                && !cancel.load(Ordering::Relaxed)
                && emitted_before + res.emitted.len() < req.max_new_tokens
            {
                carry.push(timings);
                emitted_total += res.emitted.len();
                prompt.extend(res.emitted);
                pulls += 1;
                continue;
            }
            return Ok(composed(&carry, timings));
        }
    }

    /// One solo leg on the mock's control lines - the mirror of `generate_on` the batch mock
    /// needs while a real one would speak `GEN` on stdin. Same tokens, same `STOP` wiring and
    /// the same give-way predicate: an arrival behind the leg ends it with a `cancel`-finished
    /// `DONE`, and the emitted tokens ride back for the promotion.
    #[allow(clippy::too_many_arguments)]
    fn mock_solo_leg(
        &self,
        b: &Arc<MockBatch>,
        sink: &crate::batch::ScriptSink,
        req: &GenerateRequest,
        prompt: &[u32],
        max_new: usize,
        keys: &str,
        cancel: &Arc<AtomicBool>,
        evict: &dyn Fn() -> bool,
        yield_way: Option<&dyn Fn() -> Option<usize>>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<SoloOutcome, EngineError> {
        let csv = prompt
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        sink.send(&format!("GEN {max_new}{keys} {csv}"), None)?;
        let mut emitted: Vec<u32> = Vec::new();
        let mut stop_tok: Option<u32> = None;
        let mut stop_sent = false;
        let mut evicted = false;
        let mut reused = 0usize;
        let mut reserved: Option<usize> = None;
        let mut yielded: Option<usize> = None;
        let mut vms: Option<f64> = None; // `VMS <slot> <ms>`: tower cost spoken at intake
        let mut vprep: Option<f64> = None; // the third VMS field: the tower's decode+resize share of it
        loop {
            if cancel.load(Ordering::Relaxed) && !stop_sent {
                sink.send("STOP", None)?;
                stop_sent = true;
            }
            let poll = Duration::from_millis(b.yield_poll_ms.load(Ordering::Relaxed));
            let line = match b.bus.recv_ctl(Some(poll))? {
                BusLine::Line(line) => line,
                BusLine::TimedOut => {
                    // The mirror of `generate_on`'s quiet tick: the mock's own read
                    // goes silent between its paced chunks.
                    if reserved.is_none() && emitted.is_empty() && !stop_sent {
                        if let Some(s) = yield_way.as_ref().and_then(|f| f()) {
                            sink.send(&format!("BYIELD {s}"), None)?;
                            reserved = Some(s);
                        }
                    }
                    continue;
                }
                BusLine::Ended => {
                    return Err(EngineError::EngineDied("the mock engine ended".to_string()));
                }
            };
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("VROW ") {
                if let Some(m) = VisionRowReport::parse_vrow_line(rest) {
                    *self.vision_rowcache.lock().unwrap() = Some(m);
                }
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("POOL ") {
                if let Some(m) = KvPoolMetrics::parse_pool_line(rest) {
                    *self.kv_pool_metrics.lock().unwrap() = Some(m);
                }
                continue;
            }
            if let Some(rest) = trimmed
                .strip_prefix("RESUME ")
                .or_else(|| trimmed.strip_prefix("REUSE "))
            {
                reused = rest.trim().parse::<usize>().unwrap_or(0);
            } else if let Some(rest) = trimmed.strip_prefix("PP ") {
                let f: Vec<&str> = rest.split_whitespace().collect();
                if f.len() >= 2 {
                    let read = f[0].parse::<usize>().unwrap_or(0);
                    let total = f[1].parse::<usize>().unwrap_or(0);
                    on_progress(reused + read, total);
                }
                // The mirror of `generate_on`: a chunk boundary of a read with
                // nothing produced yet is where a shorter waiter stops it (#656).
                if reserved.is_none() && emitted.is_empty() && !stop_sent {
                    if let Some(s) = yield_way.as_ref().and_then(|f| f()) {
                        sink.send(&format!("BYIELD {s}"), None)?;
                        reserved = Some(s);
                    }
                }
            } else if let Some(rest) = trimmed.strip_prefix("YIELDED ") {
                // <slot> <tokens read>: the engine took the give-way, into the slot it names.
                let f: Vec<&str> = rest.split_whitespace().collect();
                reserved = f.first().and_then(|x| x.parse::<usize>().ok());
                yielded = f.get(1).and_then(|x| x.parse::<usize>().ok());
            } else if let Some(rest) = trimmed.strip_prefix("T ") {
                let Ok(tok) = rest.trim().parse::<u32>() else {
                    continue;
                };
                if (self.tok.is_stop_token(tok) || req.stop_tokens.contains(&tok))
                    && !req.sampling.ignore_eos
                {
                    stop_tok.get_or_insert(tok);
                    if !stop_sent {
                        sink.send("STOP", None)?;
                        stop_sent = true;
                    }
                } else if !stop_sent {
                    let keep = on_token(tok, None);
                    emitted.push(tok);
                    if !keep {
                        sink.send("STOP", None)?;
                        stop_sent = true;
                    } else if evict() {
                        sink.send("STOP", None)?;
                        evicted = true;
                        stop_sent = true;
                    }
                }
            } else if let Some(rest) = trimmed.strip_prefix("VMS ") {
                // <slot> <ms>: tower cost paid for this request at intake (re-intake
                // pays twice, so this sums); the control queue's copy is slot -1.
                if let Some(ms) = rest
                    .split_whitespace()
                    .nth(1)
                    .and_then(|x| x.parse::<f64>().ok())
                {
                    vms = Some(vms.unwrap_or(0.0) + ms);
                }
                // A third field, where the tower split its own encode, is the picture
                // preparation part of the total: what an encoder fed already-resized
                // pixels would not have paid.  It sums the same way, so hand-off legs
                // add their shares of both.
                if let Some(p) = rest
                    .split_whitespace()
                    .nth(2)
                    .and_then(|x| x.parse::<f64>().ok())
                {
                    vprep = Some(vprep.unwrap_or(0.0) + p);
                }
            } else if let Some(rest) = trimmed.strip_prefix("DONE ") {
                let f: Vec<&str> = rest.split_whitespace().collect();
                if f.len() < 5 {
                    return Err(EngineError::EngineDied(format!(
                        "malformed DONE line: {trimmed}"
                    )));
                }
                let predicted_n = f[0].parse::<usize>().unwrap_or(0);
                let prompt_tokens = f[1].parse::<usize>().unwrap_or(prompt.len());
                let prompt_ms = f[2].parse::<f64>().unwrap_or(0.0);
                let predicted_ms = f[3].parse::<f64>().unwrap_or(0.0);
                let finish = f[4].to_string();
                let handover = evicted && finish == "cancel" && !cancel.load(Ordering::Relaxed);
                let gave_way = reserved.is_some() && yielded.is_some();
                // The leg is over; whatever of its lines is still on the control queue is
                // someone else's reading of the engine's past.
                b.bus.drain_ctl();
                let cache_n = reused.min(prompt_tokens);
                let timings = EngineTimings {
                    slot: 0,
                    cache_n,
                    prompt_n: prompt_tokens.saturating_sub(cache_n),
                    prompt_ms,
                    predicted_n,
                    predicted_ms,
                    draft_n: None,
                    draft_accepted: None,
                    vision_ms: parse_tail_ms(&f, "vision_ms=").or(vms),
                    vision_prep_ms: parse_tail_ms(&f, "vision_prep_ms=").or(vprep),
                    video_extract_ms: None,
                    truncated: finish == "pool",
                    finish_reason: if stop_sent && finish == "cancel" {
                        if cancel.load(Ordering::Relaxed) {
                            "cancel".to_string()
                        } else {
                            "stop".to_string()
                        }
                    } else {
                        finish
                    },
                    stop_token_id: stop_tok,
                };
                if gave_way {
                    return Ok(SoloOutcome::Yielded {
                        reserved: reserved.unwrap(),
                        read: yielded.unwrap_or(0),
                        timings,
                    });
                }
                // Mirror of `generate_on`: a `BYIELD` the mock's engine ignored leaves a
                // claim on the reserved slot, and that claim goes back here.
                if let Some(s) = reserved {
                    b.bus.release_claim(s);
                }
                return if handover {
                    Ok(SoloOutcome::Evicted { emitted, timings })
                } else {
                    Ok(SoloOutcome::Done(timings))
                };
            } else if trimmed.starts_with("ERR") {
                if let Some(s) = reserved {
                    b.bus.release_claim(s);
                }
                return Err(EngineError::InvalidRequest(
                    trimmed.trim_start_matches("ERR").trim().to_string(),
                ));
            }
        }
    }
}

/// The mock's engine side of the slot protocol; see [`MockBatch`]. One thread reads commands, and
/// one per admitted slot plays out its `BT` window at the configured pace, ending at a stop token,
/// `max_new`, or a `BSTOP` - and always with its `BDONE`, as the engine does. A `GEN` leg streams
/// its `T` lines at the same pace, interruptible by `STOP` at its next token - the give-way end
/// of the solo-if-idle policy.
fn mock_batch_responder(rx: mpsc::Receiver<String>, b: Arc<MockBatch>) {
    let feeder = b.feeder.clone();
    while let Ok(cmd) = rx.recv() {
        let mut w = cmd.split_whitespace();
        match w.next().unwrap_or("") {
            "BGEN" | "BGENI" => {
                let slot = w.next().and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
                // The sampling keys start with a space, so `max_new` is its own word here.
                let max_new: usize = w.next().and_then(|x| x.parse().ok()).unwrap_or(usize::MAX);
                if b.refusals.load(Ordering::SeqCst) > 0 {
                    b.refusals.fetch_sub(1, Ordering::SeqCst);
                    feeder.push("ERR BGEN: no such free slot (--batch 2) or a bad max_new");
                    continue;
                }
                let toks = b
                    .scripts
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| vec![ID_IM_END]);
                let plen = 8usize;
                b.yield_slot.store(-1, Ordering::SeqCst);
                feeder.push(format!("PP {plen} {plen} 1.0"));
                // The read can stop here into this slot, for a much shorter waiting
                // request (#656) - at the leg's own pace, as the engine's boundary.
                let ms = b.pace_ms.load(Ordering::Relaxed);
                if ms > 0 {
                    thread::sleep(Duration::from_millis(ms));
                }
                if b.yield_slot.swap(-1, Ordering::SeqCst) >= 0 {
                    feeder.push(format!("YIELDED {slot} {}", plen / 2));
                    feeder.push(format!(
                        "DONE 0 {plen} 1.0 0.5 cancel 0 0 0 0 0 0 0 0.0 0 0"
                    ));
                    // The engine's `cont` needs a `length` finish: a parked read is 0.
                    feeder.push(format!("BADM {slot} 0"));
                    continue;
                }
                feeder.push(format!("T {}", toks.first().copied().unwrap_or(ID_IM_END)));
                let admitted_stop = toks.first() == Some(&ID_IM_END);
                if toks.len() <= 1 || max_new <= 1 {
                    // The prompt's read spent everything: the leg is done on the control lines.
                    let fin = if admitted_stop { "stop" } else { "length" };
                    feeder.push(format!("DONE 1 {plen} 1.0 0.5 {fin} 0 0 0 0 0 0 0 0.0 0 0"));
                    feeder.push(format!("BADM {slot} 0"));
                    continue;
                }
                feeder.push(format!(
                    "DONE 1 {plen} 1.0 0.5 length 0 0 0 0 0 0 0 0.0 0 0"
                ));
                feeder.push(format!("BADM {slot} 1"));
                let (feeder2, pace, stopped) =
                    (feeder.clone(), b.pace_ms.clone(), b.stopped.clone());
                thread::spawn(move || {
                    let mut produced = 1usize; // the engine's BDONE counts the admission's token
                    let mut fin = "length";
                    for &t in &toks[1..] {
                        if produced >= max_new {
                            break;
                        }
                        let ms = pace.load(Ordering::Relaxed);
                        if ms > 0 {
                            thread::sleep(Duration::from_millis(ms));
                        }
                        if stopped.lock().unwrap().remove(&slot) {
                            fin = "cancel";
                            break;
                        }
                        feeder2.push(format!("BT {slot} {t}"));
                        produced += 1;
                        if t == ID_IM_END {
                            fin = "stop";
                            break;
                        }
                    }
                    feeder2.push(format!("BDONE {slot} {produced} {fin} 1.0"));
                    // A BSTOP that landed after the window ends must not poison the next tenant.
                    stopped.lock().unwrap().remove(&slot);
                });
            }
            "BSTOP" => {
                if let Some(s) = w.next().and_then(|x| x.parse::<usize>().ok()) {
                    b.stopped.lock().unwrap().insert(s);
                }
            }
            "BYIELD" => {
                // The read's own request asks it to stop at its next boundary and
                // park the part read in the named slot (#656); the leg threads
                // answer it there. With `yield_takes` off the line is consumed
                // without effect - the real engine's gate refusing the park.
                if let Some(s) = w.next().and_then(|x| x.parse::<isize>().ok()) {
                    if b.yield_takes.load(Ordering::Relaxed) {
                        b.yield_slot.store(s, Ordering::SeqCst);
                    }
                }
            }
            "STOP" => {
                // A running solo leg takes it at its next token; the STOP of a leg that has
                // ended (an admission's, or a client racing its own DONE) is stamped for that
                // leg's generation and so dies with it.
                if b.solo_gen.load(Ordering::SeqCst) & 1 == 1 {
                    b.solo_stop.store(true, Ordering::SeqCst);
                }
            }
            "GEN" | "GENI" => {
                // The solo path, engine side: `PP`, then `T` lines at the pace, ending at a
                // stop token, `max_new`, or a `STOP` - always with its `DONE`.
                let max_new: usize = w.next().and_then(|x| x.parse().ok()).unwrap_or(usize::MAX);
                let toks = b
                    .scripts
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| vec![ID_IM_END]);
                let plen = 8usize;
                // The leg is open to a `STOP` from its first line on.
                b.solo_gen.fetch_add(1, Ordering::SeqCst);
                b.solo_stop.store(false, Ordering::SeqCst);
                b.yield_slot.store(-1, Ordering::SeqCst);
                let t0 = toks.first().copied().unwrap_or(ID_IM_END);
                if toks.len() <= 1 || max_new <= 1 {
                    // The whole leg rides the lines: no read is left to stop part-way.
                    feeder.push(format!("PP {plen} {plen} 1.0"));
                    feeder.push(format!("T {t0}"));
                    let fin = if t0 == ID_IM_END { "stop" } else { "length" };
                    b.solo_gen.fetch_add(1, Ordering::SeqCst);
                    feeder.push(format!("DONE 1 {plen} 1.0 0.5 {fin} 0 0 0 0 0 0 0 0.0 0 0"));
                    continue;
                }
                let (feeder2, pace, solo_stop, solo_gen, yield_slot) = (
                    feeder.clone(),
                    b.pace_ms.clone(),
                    b.solo_stop.clone(),
                    b.solo_gen.clone(),
                    b.yield_slot.clone(),
                );
                thread::spawn(move || {
                    let mut produced = 1usize;
                    let mut fin = "length";
                    // The engine reports a prompt read chunk by chunk; the give-way
                    // lands at one of those boundaries (#656), so the read is two
                    // reported chunks and the check sits after the last of them.
                    for step in 1..=2usize {
                        feeder2.push(format!("PP {} {plen} 1.0", step * 4));
                        let ms = pace.load(Ordering::Relaxed);
                        if ms > 0 {
                            thread::sleep(Duration::from_millis(ms));
                        }
                    }
                    let ys = yield_slot.swap(-1, Ordering::SeqCst);
                    if ys >= 0 {
                        // The part read parks in the asked-for slot; the engine's
                        // own read resumes from it when the request re-`BGEN`s.
                        solo_gen.fetch_add(1, Ordering::SeqCst);
                        solo_stop.store(false, Ordering::SeqCst);
                        feeder2.push(format!("YIELDED {ys} {}", plen / 2));
                        feeder2.push(format!(
                            "DONE 0 {plen} 1.0 0.5 cancel 0 0 0 0 0 0 0 0.0 0 0"
                        ));
                        return;
                    }
                    feeder2.push(format!("T {t0}"));
                    for &t in &toks[1..] {
                        if produced >= max_new {
                            break;
                        }
                        let ms = pace.load(Ordering::Relaxed);
                        if ms > 0 {
                            thread::sleep(Duration::from_millis(ms));
                        }
                        if solo_stop.swap(false, Ordering::SeqCst) {
                            fin = "cancel";
                            break;
                        }
                        feeder2.push(format!("T {t}"));
                        produced += 1;
                        if t == ID_IM_END {
                            fin = "stop";
                            break;
                        }
                    }
                    // The leg is closed: its own trailing `STOP`s (a client that raced its
                    // DONE) now fall outside its generation, and a STOP that lands before
                    // the next leg opens is ignored by it too.
                    solo_gen.fetch_add(1, Ordering::SeqCst);
                    solo_stop.store(false, Ordering::SeqCst);
                    feeder2.push(format!(
                        "DONE {produced} {plen} 1.0 0.5 {fin} 0 0 0 0 0 0 0 0.0 0 0"
                    ));
                });
            }
            // Anything else: the mock's admission legs answer inline, so there is nothing
            // mid-decode left to stop on the control lines.
            _ => {}
        }
    }
}

impl Engine for ScriptedMockEngine {
    fn max_context(&self) -> usize {
        self.max_context.load(Ordering::Relaxed)
    }

    fn is_loaded(&self) -> bool {
        self.loaded.load(Ordering::Relaxed)
    }

    fn load(&self) -> Result<(), EngineError> {
        self.loaded.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn unload(&self) -> Result<(), EngineError> {
        self.loaded.store(false, Ordering::Relaxed);
        Ok(())
    }

    fn supports_lifecycle(&self) -> bool {
        true
    }

    fn supports_json_schema(&self) -> bool {
        self.json_schema_ok.load(Ordering::Relaxed)
    }

    fn supports_cache_evict(&self) -> bool {
        self.cache_evict.load(Ordering::Relaxed)
    }

    fn evict_cache(&self) -> Result<bool, EngineError> {
        if !self.supports_cache_evict() {
            return Err(EngineError::Unsupported(
                "this engine does not support on-demand cache eviction".to_string(),
            ));
        }
        if self.evict_busy.load(Ordering::Relaxed) {
            return Ok(false);
        }
        self.state.lock().unwrap().cache_snapshots.clear();
        self.evictions.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    fn shrink_cache(&self, target_bytes: u64, _classes: &str) -> Result<u64, EngineError> {
        if self.evict_busy.load(Ordering::Relaxed) {
            return Ok(0);
        }
        let cap_mib = std::env::var("TALUS_MOCK_SHRINK_MIB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(256);
        let cap = cap_mib.saturating_mul(1024 * 1024);
        let freed = if target_bytes == 0 {
            cap
        } else {
            target_bytes.min(cap)
        };
        if freed > 0 {
            self.state.lock().unwrap().cache_snapshots.clear();
            self.evictions.fetch_add(1, Ordering::Relaxed);
        }
        Ok(freed)
    }

    fn kv_pool(&self) -> Option<KvPoolMetrics> {
        self.kv_pool_metrics.lock().unwrap().clone()
    }

    fn vision_rowcache(&self) -> Option<VisionRowReport> {
        self.vision_rowcache.lock().unwrap().clone()
    }

    fn generate(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        self.generate_with_logprobs(req, cancel, &mut |t, _| on_token(t), on_progress)
    }

    fn supports_logprobs(&self) -> bool {
        self.logprobs_on.load(Ordering::Relaxed)
    }

    fn supports_score(&self) -> bool {
        self.score_on.load(Ordering::Relaxed)
    }

    fn score(&self, req: &ScoreRequest) -> Result<ScoreResult, EngineError> {
        if !self.score_on.load(Ordering::Relaxed) {
            return Err(EngineError::Unsupported(
                "scoring not supported by this engine".to_string(),
            ));
        }
        let positions = req
            .continuation_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let t = mock_token_logprob(i, id, req.top_k);
                ScorePosition {
                    id,
                    logprob: t.logprob,
                    rank: 1,
                    entropy: 0.5,
                    top: t.top,
                }
            })
            .collect();
        Ok(ScoreResult {
            positions,
            prompt_ms: 1.0,
            total_ms: 1.0,
        })
    }

    fn generate_with_logprobs(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        let prompt_len = req.prompt_ids.len();
        let ctx = self.max_context();
        if prompt_len + req.max_new_tokens + CTX_SLACK > ctx {
            return Err(EngineError::InvalidRequest(format!(
                "prompt ({prompt_len} tokens) + max_new ({}) exceeds the context ({ctx})",
                req.max_new_tokens
            )));
        }
        // Bound the clone: an `if let` scrutinee's temporaries (here, the `self.batch`
        // MutexGuard) live to the end of the whole `if let` body, and the body runs the
        // request - which would serialize every concurrent request on the batch lock.
        let batch = self.batch.lock().unwrap().clone();
        if let Some(b) = batch {
            // The same eligibility the stdio engine applies: `L` lines carry no slot number,
            // so a request that wants logprobs stays on the control lines.
            if req.sampling.logprobs.is_none() {
                self.state.lock().unwrap().last_max_new = req.max_new_tokens;
                return self.generate_via_batch(b, req, &cancel, on_token, on_progress);
            }
        }
        let lp_k = req
            .sampling
            .logprobs
            .filter(|_| self.logprobs_on.load(Ordering::Relaxed));
        let lp_of = |step: usize, t: u32| lp_k.map(|k| mock_token_logprob(step, t, k));
        self.load()?;
        if let Some((err, after_token)) = self.next_error.lock().unwrap().clone() {
            if !after_token {
                return Err(err);
            }
        }
        self.cancelled.store(false, Ordering::Relaxed);
        let prompt_len = req.prompt_ids.len();

        let (script_tokens, reused) = {
            let scripts = self.scripts.lock().unwrap();
            let mut st = self.state.lock().unwrap();
            st.last_prompt = req.prompt_ids.clone();
            st.last_max_new = req.max_new_tokens;
            *self.last_json_schema.lock().unwrap() = req.sampling.json_schema.clone();

            let fixed = *self.fixed_cache_n.lock().unwrap();
            let reused = if !req.sampling.cache_prompt {
                0
            } else if let Some(c) = fixed {
                c.min(prompt_len.saturating_sub(1))
            } else {
                Self::compute_reused(&req.prompt_ids, &st.cache_snapshots)
            };

            let tokens = if self.echo_prompt.load(Ordering::Relaxed) {
                let mut t = req.prompt_ids.clone();
                t.push(ID_IM_END);
                t
            } else {
                let idx = st.turn.min(scripts.len().saturating_sub(1));
                if scripts.len() > 1 {
                    st.turn += 1;
                }
                scripts.get(idx).cloned().unwrap_or_else(|| vec![ID_IM_END])
            };
            (tokens, reused)
        };

        let prompt_n = prompt_len.saturating_sub(reused);
        let prompt_ms = ((prompt_n as f64) * 0.05).max(1.0);
        on_progress(prompt_len, prompt_len);

        let mut predicted_n = 0usize;
        let mut finish_reason = "length".to_string();
        let mut stop_tok: Option<u32> = None;
        let mut generated_ids: Vec<u32> = Vec::new();
        let t0 = Instant::now();

        if req.sampling.ignore_eos {
            // Strip stop tokens and repeat filler tokens until `max_new_tokens` is reached.
            let non_eos: Vec<u32> = script_tokens
                .iter()
                .copied()
                .filter(|&id| !self.tok.is_stop_token(id) && !req.stop_tokens.contains(&id))
                .collect();
            let filler = if non_eos.is_empty() {
                vec![u32::from(b'x')]
            } else {
                non_eos
            };
            for i in 0..req.max_new_tokens {
                if cancel.load(Ordering::Relaxed) || self.cancelled.load(Ordering::Relaxed) {
                    finish_reason = "cancel".to_string();
                    break;
                }
                if !self.delay.is_zero() {
                    thread::sleep(self.delay);
                }
                let tok_id = filler[i % filler.len()];
                predicted_n += 1;
                generated_ids.push(tok_id);
                if !on_token(tok_id, lp_of(predicted_n - 1, tok_id)) {
                    finish_reason = "stop".to_string();
                    break;
                }
                if let Some((err, true)) = self.next_error.lock().unwrap().clone() {
                    return Err(err);
                }
            }
        } else {
            for &tok_id in script_tokens.iter().take(req.max_new_tokens) {
                if cancel.load(Ordering::Relaxed) || self.cancelled.load(Ordering::Relaxed) {
                    finish_reason = "cancel".to_string();
                    break;
                }
                if !self.delay.is_zero() {
                    thread::sleep(self.delay);
                }
                if self.tok.is_stop_token(tok_id) || req.stop_tokens.contains(&tok_id) {
                    stop_tok = Some(tok_id);
                    finish_reason = "stop".to_string();
                    break;
                }
                predicted_n += 1;
                generated_ids.push(tok_id);
                if !on_token(tok_id, lp_of(predicted_n - 1, tok_id)) {
                    finish_reason = "stop".to_string();
                    break;
                }
                if let Some((err, true)) = self.next_error.lock().unwrap().clone() {
                    return Err(err);
                }
            }
        }

        if let Some(forced) = self.forced_finish.lock().unwrap().clone() {
            finish_reason = forced;
        }
        let truncated = finish_reason == "pool";

        if req.sampling.checkpoint {
            let mut st = self.state.lock().unwrap();
            // Save system-prompt boundary snapshot if `<|im_end|>\n` appears in prompt_ids
            if let Some(pos) = req.prompt_ids.iter().position(|&id| id == ID_IM_END) {
                let end_idx = (pos + 2).min(req.prompt_ids.len());
                Self::record_snapshot(&mut st, req.prompt_ids[..end_idx].to_vec());
            }
            if let Some(pin) = req.sampling.pin_prefix_tokens {
                if pin > 0 && pin <= req.prompt_ids.len() {
                    Self::record_snapshot(&mut st, req.prompt_ids[..pin].to_vec());
                }
            }
            Self::record_snapshot(&mut st, req.prompt_ids.clone());
            let mut full = req.prompt_ids.clone();
            full.extend_from_slice(&generated_ids);
            Self::record_snapshot(&mut st, full);
        }

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(1.0);
        let fixed_drafts = *self.fixed_drafts.lock().unwrap();
        let (draft_n, draft_accepted) = if let Some((dn, da)) = fixed_drafts {
            (Some(dn), Some(da))
        } else if predicted_n > 0 {
            let dn = (predicted_n / 2).max(1);
            let da = (dn * 2 / 3).max(1).min(dn);
            (Some(dn), Some(da))
        } else {
            (Some(0), Some(0))
        };

        Ok(EngineTimings {
            slot: 0,
            cache_n: reused,
            prompt_n,
            prompt_ms,
            predicted_n,
            predicted_ms: elapsed_ms,
            draft_n,
            draft_accepted,
            vision_ms: None,
            vision_prep_ms: None,
            video_extract_ms: None,
            finish_reason,
            truncated,
            stop_token_id: stop_tok,
        })
    }

    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.tok.encode(text, parse_special)
    }

    fn detokenize(&self, ids: &[u32]) -> String {
        self.tok.decode(ids)
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    fn save_slot(&self, _slot_id: usize, path: &Path) -> Result<(usize, usize, f64), EngineError> {
        let mut st = self.state.lock().unwrap();
        let tokens = st.last_prompt.clone();
        let count = tokens.len();
        let content: String = tokens
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(path, content.as_bytes())
            .map_err(|e| EngineError::InvalidRequest(format!("cannot save slot: {e}")))?;
        let n_written = content.len();
        st.saved_slots.insert(path.to_path_buf(), tokens);
        Ok((count, n_written, 1.0))
    }

    fn restore_slot(
        &self,
        _slot_id: usize,
        path: &Path,
    ) -> Result<(usize, usize, f64), EngineError> {
        let raw = std::fs::read_to_string(path).map_err(|_| {
            EngineError::InvalidRequest(format!(
                "no saved session named {:?}",
                path.file_name().unwrap_or_default()
            ))
        })?;
        let n_read = raw.len();
        let tokens: Vec<u32> = raw
            .trim()
            .split(',')
            .filter(|s| !s.is_empty())
            .filter_map(|s| s.parse::<u32>().ok())
            .collect();
        let count = tokens.len();
        let mut st = self.state.lock().unwrap();
        st.last_prompt = tokens.clone();
        Self::record_snapshot(&mut st, tokens);
        Ok((count, n_read, 1.0))
    }

    fn erase_slot(&self, _slot_id: usize) -> Result<usize, EngineError> {
        let mut st = self.state.lock().unwrap();
        let n = st.cache_snapshots.len();
        st.cache_snapshots.clear();
        st.last_prompt.clear();
        Ok(n)
    }
}

/// Parse `SCORE <top_k> <prompt ids>|<continuation ids>` (the mock engine's side of E2).
fn parse_score_cmd(line: &str) -> Result<ScoreRequest, String> {
    let rest = line
        .strip_prefix("SCORE ")
        .ok_or_else(|| "malformed SCORE command".to_string())?;
    let (k, ids) = rest
        .trim()
        .split_once(' ')
        .ok_or_else(|| "malformed SCORE command".to_string())?;
    let top_k = k
        .parse::<usize>()
        .map_err(|_| "malformed SCORE top_k".to_string())?;
    let (p, c) = ids
        .split_once('|')
        .ok_or_else(|| "malformed SCORE ids".to_string())?;
    let parse = |s: &str| -> Vec<u32> {
        s.split(',')
            .filter_map(|x| x.trim().parse::<u32>().ok())
            .collect()
    };
    Ok(ScoreRequest {
        prompt_ids: parse(p),
        continuation_ids: parse(c),
        top_k,
    })
}

/// Every engine line after `READY` reaches its consumer through here: a dedicated reader thread
/// drains stdout into `lines` so a request takes engine output off a queue instead of blocking on
/// the pipe itself (the mirror image of the engine's own stdin reader thread). `ended` poisons the
/// bus: `recv` still yields any buffered line and only then reports the close, which is how a
/// request reading a real pipe sees it - remaining output first, EOF last.
/// A line from the engine, or the end of the stream: what the bus receives deliver. The timed
/// variants add `TimedOut` so a caller can poll its own state meanwhile (a client that left, a
/// slot to steal back).
#[derive(Debug)]
pub(crate) enum BusLine {
    Line(String),
    Ended,
    TimedOut,
}

/// One engine slot's admission state as this server sees it - the Rust shape of
/// `serve/server.py`'s `slot_busy`/`slot_claims`/`slot_releasing`/`slot_held` bookkeeping, where a
/// busy flag with no owner is a leak and gets reaped (their issue #1603).
struct SlotState {
    busy: bool,
    /// A request owns this slot, through an admission or a slot pump.
    claimed: bool,
    /// While set, the slot's display cell stands down: the claim stands,
    /// ownership and the pull-back gates read it as before, but the slot pane
    /// shows idle.  A leg that ends its window before the engine answers -
    /// the immediate solo pull-back - sets it, so a claim that will hand the
    /// request to the solo path doesn't flash a cell for a request that
    /// never runs there.  `mark_slot_active` restores the cell once the leg
    /// commits; claims and releases clear it.
    suppressed: bool,
    /// Its consumer left: the router eats the slot's remaining lines and frees the slot at its
    /// BDONE - the inline version of the Python client's background BDONE wait.
    releasing: bool,
    /// What the releasing bookkeeping runs on: the conversation the consumer left (prompt + what
    /// it saw), and the `BT` tokens the engine fed after that. At BDONE the slot holds all of it
    /// but the last token.
    held_stream: Vec<u32>,
    tail: Vec<u32>,
    /// Their #1994: the engine refused a BGEN here; the slot stays out of the picks, busy and
    /// ownerless, until the park ages out.
    park_until: Option<Instant>,
    /// Their #1603: since when this busy flag has had no owner.
    orphan_since: Option<Instant>,
    /// What the slot's conversation holds: the prompt and every token fed, all but the last.
    held: Vec<u32>,
    /// Picture keys held in `held` (`Some([])` for text-only, `None` for untagged vision).
    held_imgs: Option<Vec<u64>>,
    releasing_imgs: Option<Vec<u64>>,
    /// The pick sequence at the last claim of this slot: the picker's "used longest ago" tiebreak.
    last_use: u64,
    /// True while a `BPREFILL` is running in this slot (for adaptive decode-share queueing).
    prefilling: bool,
    prompt_tokens: usize,
    gen_tokens: usize,
    prefill_started_at: Option<Instant>,
    /// Wall-clock anchor when this slot actually began computing fresh prefill tokens
    /// (excluding time spent waiting at `0` fresh tokens behind peer prefills in the queue).
    prefill_active_started_at: Option<Instant>,
    /// Tokens the checkpoint brought into the leg rather than streamed
    /// through it, as `BPRESUME`'s census speaks them.  They inflate a
    /// numerator but never cross the window they would be divided by:
    /// a 56%-hit leg reads 2.3x hardware that way, and a 96% one read
    /// the 98,436 t/s the pane watched a whole decode through.
    prefill_resume: usize,
    /// True once the active leg has reported its own reuse census (`BPRESUME`/`BPDONE`),
    /// so `slot_live_telemetry` reports the current request's reuse instead of the
    /// previous completed request's `held.len()`.
    prefill_resume_seen: bool,
    decode_started_at: Option<Instant>,
    /// The answer rate of this slot's last completed generation (`BDONE`), held
    /// until a fresh stream takes the slot. Rates are never derived from the
    /// engine's own per-chunk timings, which exclude the admission gaps.
    last_decode_tps: Option<f64>,
    /// The prefill gauge's final figure for the stream that last ran on this
    /// slot, sampled at the instant that stream left the prefill phase.  The
    /// decode rate's twin: the gauge has no live reading during the answer, so
    /// the field holds what the gauge last showed rather than letting the
    /// intake rate become something to remember.  A fresh stream's `BPADMIT`
    /// or `mark_slot_active` clears it; an idle slot never wears it.
    last_prompt_tps: Option<f64>,
    /// Monotonic claim generation: incremented on each claim so a waiter can
    /// detect if a slot was ever reclaimed under it.
    claim_gen: u64,
}

impl SlotState {
    /// What the prefill gauge reads: the tokens that crossed the window -
    /// `gen_tokens` less the census `BPRESUME` reported as checkpoint-
    /// brought rather than stream-fed - over wall clock.  One expression
    /// for the gauge's live branch and for the flip sites that retire it,
    /// so a held figure is exactly what the gauge last showed.  The
    /// elapsed gate keeps a sample taken before the clock has
    /// meaningfully run out of the noise it would otherwise read as
    /// thousands of t/s, and the subtraction is the engine's own law:
    /// its <tps> print divides (done - resume) for the same reason.
    fn prefill_sample(&self) -> Option<f64> {
        self.prefill_active_started_at
            .or(self.prefill_started_at)
            .and_then(|t| {
                let elapsed = t.elapsed().as_secs_f64();
                let fresh = self.gen_tokens.saturating_sub(self.prefill_resume);
                (elapsed > 0.05 && fresh > 0).then(|| (fresh as f64) / elapsed)
            })
    }

    fn is_free(&self) -> bool {
        !self.busy && !self.claimed && !self.releasing && self.park_until.is_none()
    }

    fn is_active_owner(&self) -> bool {
        self.busy || self.claimed || self.releasing
    }
}

/// The live figures of the solo leg in flight: the solo path streams its
/// tokens straight to the consumer and feeds no slot's wires, so its own
/// cell keeps the measurements the slot wires keep for a batch leg - and
/// `/slots` reports it on the first row without an active owner.  Display
/// only: nothing here is an ownership flag, so no gate reads it and every
/// gate a claim passed on remains passed.
struct SoloTelemetry {
    /// Tokens the read has consumed so far (PP lines, restore included).
    prompt_read: usize,
    /// What a checkpoint restored into the leg rather than it read
    /// (`RESUME`): the rate divides only what crossed the window, the
    /// engine's own law - a restore-inflated numerator reads as thousands
    /// of t/s.
    prompt_resume: usize,
    prefill_started_at: Option<Instant>,
    /// The instant the first token reached its consumer.
    decode_started_at: Option<Instant>,
    gen_tokens: usize,
    /// The prefill gauge's last accepted figure for this leg, refreshed on
    /// every PP line and sampled once more as the leg flips to decoding -
    /// the slot wires' `last_prompt_tps` on the solo wire.  The gauge has no
    /// live reading during the answer, so the field holds what it last showed
    /// rather than letting the intake rate become a dash to remember.  A
    /// sample the clock's gate rejects keeps the last accepted figure; a leg
    /// whose read never crossed a fresh token (a full cache hit) leaves it
    /// `None` for the 🚀 state instead.
    last_prefill_tps: Option<f64>,
}

impl SoloTelemetry {
    /// The slot prefill gauge's own law: wall clock since the read began
    /// over the tokens that crossed the window.
    fn prefill_rate(&self) -> Option<f64> {
        self.prefill_started_at.and_then(|t| {
            let elapsed = t.elapsed().as_secs_f64();
            let fresh = self.prompt_read.saturating_sub(self.prompt_resume);
            (elapsed > 0.05 && fresh > 0).then(|| (fresh as f64) / elapsed)
        })
    }

    /// Tokens delivered over the wall clock since the first one - the slot
    /// gauge's decode measurement, on the solo wire.
    fn decode_rate(&self) -> Option<f64> {
        self.decode_started_at.and_then(|t| {
            let elapsed = t.elapsed().as_secs_f64();
            (elapsed > 0.05 && self.gen_tokens > 0).then(|| (self.gen_tokens as f64) / elapsed)
        })
    }
}

struct BusInner {
    ctl: std::collections::VecDeque<String>,
    /// Per-slot queues and state, `nslots` long (empty when the engine runs no batch slots).
    q: Vec<std::collections::VecDeque<String>>,
    slot: Vec<SlotState>,
    nslots: usize,
    ended: bool,
    /// Counts slot claims, so `last_use` orders them without wall-clock ties.
    use_seq: u64,
    /// FIFO queue of waiters blocked on a free slot (`wait_seq` assigns tickets).
    wait_queue: std::collections::VecDeque<u64>,
    wait_seq: u64,
    /// The solo leg in flight's own telemetry cell (None when no solo leg
    /// runs): see [`SoloTelemetry`].
    solo: Option<SoloTelemetry>,
}

/// RAII ticket in `EngineBus`'s FIFO slot wait queue. Dropping without disarming
/// removes the ticket (e.g. on cancellation) and wakes the next waiter.
pub(crate) struct SlotWaiter<'a> {
    bus: &'a EngineBus,
    id: u64,
    done: bool,
}

impl SlotWaiter<'_> {
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn disarm(&mut self) {
        self.done = true;
    }
}

impl Drop for SlotWaiter<'_> {
    fn drop(&mut self) {
        if !self.done {
            self.bus.cancel_slot_wait(self.id);
        }
    }
}

/// Every engine line after `READY` reaches its consumer through here: a dedicated reader thread
/// drains stdout so a request takes engine output off a queue instead of blocking on the pipe
/// itself (the mirror image of the engine's own stdin reader thread). The thread also ROUTES: `BT`
/// and `BDONE` lines go to their batch slot's own queue - or, when a slot is releasing, are
/// swallowed right here to finish its conversation bookkeeping - and everything else to the
/// control queue. EOF poisons every queue: each drains first and only then reports the close,
/// which is how a request reading a real pipe sees it - remaining output first, EOF last.
pub(crate) struct EngineBus {
    inner: Mutex<BusInner>,
    signal: std::sync::Condvar,
    /// The stdout read error that ended the stream, if it was not a clean EOF; a receive hands it
    /// to the next consumer, the way an inline read would have raised it.
    read_err: Mutex<Option<String>>,
    orphan_slot_ns: AtomicU64,
    slot_park_ns: AtomicU64,
    /// Where the engine's unsolicited `POOL` lines (`--kv-pool-tokens`) land: shared with the
    /// engine, which reads it for `/metrics`. A `POOL` line routes no queue; a pump would else eat it.
    pool: Arc<Mutex<Option<KvPoolMetrics>>>,
    /// The same routing for the engine's unsolicited `VROW` line (`--vision`): what the
    /// vision path holds in unified memory, shared with the engine for its status payloads.
    vision: Arc<Mutex<Option<VisionRowReport>>>,
    /// The same routing for the engine's unsolicited `MEM` line: its per-category host-memory
    /// breakdown in bytes, shared with the engine for `/v1/talus/status`'s footprint object.
    mem: Arc<Mutex<Option<MemReport>>>,
}

/// Which queue a receive reads: the engine's control lines, or one batch slot's own lines.
#[derive(Clone, Copy)]
enum Sel {
    Ctl,
    Slot(usize),
}

impl EngineBus {
    /// Start the thread that owns the engine's stdout; it feeds the returned bus until EOF.
    /// `nslots` is the engine's `INFO batch_slots`: with none, every line is a control line.
    /// `pool` is the engine's side of the `POOL`-line routing (`--kv-pool-tokens`).
    pub(crate) fn spawn<R: std::io::Read + Send + 'static>(
        reader: BufReader<R>,
        nslots: usize,
        pool: Arc<Mutex<Option<KvPoolMetrics>>>,
        vision: Arc<Mutex<Option<VisionRowReport>>>,
        mem: Arc<Mutex<Option<MemReport>>>,
    ) -> Arc<EngineBus> {
        let bus = Arc::new(EngineBus::new_with_pool(nslots, pool, vision, mem));
        let feeding = Arc::clone(&bus);
        let result = thread::Builder::new()
            .name("talus-engine-stdout".to_string())
            .spawn(move || {
                let mut reader = reader;
                let mut line = String::new();
                loop {
                    line.clear();
                    // No bound: the engine prints only while a request runs, and a consumer that
                    // vanished takes the process down with its `quit_and_wait`.
                    match reader.read_line(&mut line) {
                        Ok(0) => break,
                        Ok(_) => feeding.route(std::mem::take(&mut line)),
                        Err(e) => {
                            *feeding.read_err.lock().unwrap() = Some(format!("{e}"));
                            break;
                        }
                    }
                }
                feeding.close();
            });
        if let Err(e) = result {
            *bus.read_err.lock().unwrap() = Some(format!("stdout reader thread: {e}"));
            bus.close();
        }
        bus
    }

    /// A bus fed by hand - what the mock engine's scripted responder and the bus tests use where
    /// a pipe would be.
    pub(crate) fn manual(nslots: usize) -> (Arc<EngineBus>, BusFeeder) {
        let bus = Arc::new(EngineBus::new_with_pool(
            nslots,
            Arc::new(Mutex::new(None)),
            Arc::new(Mutex::new(None)),
            Arc::new(Mutex::new(None)),
        ));
        let feeder = BusFeeder {
            bus: Arc::clone(&bus),
        };
        (bus, feeder)
    }

    fn new_with_pool(
        nslots: usize,
        pool: Arc<Mutex<Option<KvPoolMetrics>>>,
        vision: Arc<Mutex<Option<VisionRowReport>>>,
        mem: Arc<Mutex<Option<MemReport>>>,
    ) -> EngineBus {
        EngineBus {
            inner: Mutex::new(BusInner {
                ctl: std::collections::VecDeque::new(),
                q: (0..nslots).map(|_| Default::default()).collect(),
                slot: (0..nslots)
                    .map(|_| SlotState {
                        busy: false,
                        claimed: false,
                        suppressed: false,
                        releasing: false,
                        held_stream: Vec::new(),
                        tail: Vec::new(),
                        park_until: None,
                        orphan_since: None,
                        held: Vec::new(),
                        held_imgs: Some(Vec::new()),
                        releasing_imgs: Some(Vec::new()),
                        last_use: 0,
                        prefilling: false,
                        prompt_tokens: 0,
                        gen_tokens: 0,
                        prefill_started_at: None,
                        prefill_active_started_at: None,
                        prefill_resume: 0,
                        prefill_resume_seen: false,
                        decode_started_at: None,
                        last_decode_tps: None,
                        last_prompt_tps: None,
                        claim_gen: 0,
                    })
                    .collect(),
                nslots,
                ended: false,
                use_seq: 0,
                wait_queue: std::collections::VecDeque::new(),
                wait_seq: 0,
                solo: None,
            }),
            signal: std::sync::Condvar::new(),
            read_err: Mutex::new(None),
            orphan_slot_ns: AtomicU64::new(Duration::from_secs(3).as_nanos() as u64),
            slot_park_ns: AtomicU64::new(Duration::from_secs(2).as_nanos() as u64),
            pool,
            vision,
            mem,
        }
    }

    pub(crate) fn mark_slot_active(&self, slot: usize, prompt_tokens: usize) {
        let mut inner = self.inner.lock().unwrap();
        if let Some(st) = inner.slot.get_mut(slot) {
            st.busy = true;
            st.suppressed = false;
            st.prefilling = true;
            st.prompt_tokens = prompt_tokens;
            st.gen_tokens = 0;
            st.prefill_resume = 0;
            st.prefill_resume_seen = false;
            st.last_decode_tps = None;
            st.last_prompt_tps = None;
            st.prefill_started_at = Some(Instant::now());
            st.prefill_active_started_at = None;
            st.decode_started_at = None;
        }
    }

    /// The solo leg's cell arms when its read begins and dies with the leg
    /// (`SoloTelemetryGuard`); every writer here is the leg's own thread.
    pub(crate) fn solo_begin(&self) {
        self.inner.lock().unwrap().solo = Some(SoloTelemetry {
            prompt_read: 0,
            prompt_resume: 0,
            prefill_started_at: None,
            decode_started_at: None,
            gen_tokens: 0,
            last_prefill_tps: None,
        });
    }

    /// A checkpoint's census of what it brought into the leg (`RESUME`).  The
    /// count also raises `prompt_read`: a fully cached prompt emits no PP line
    /// at all, and without this the row would answer with zero prompt tokens -
    /// the 🚀 state's own comparison (`cache_n` against the prompt) could never
    /// see the reuse it exists to report.  The rate law still divides only what
    /// crossed the window, so a full restore reads as no fresh tokens.
    pub(crate) fn solo_resume(&self, restored: usize) {
        if let Some(solo) = self.inner.lock().unwrap().solo.as_mut() {
            solo.prompt_resume = restored;
            solo.prompt_read = solo.prompt_read.max(restored);
        }
    }

    /// A PP chunk of the read landed: `consumed` tokens consumed so far.  Like
    /// the batch wires' BPP refresh, every progress line renews the held figure
    /// (whatever the gauge last actually showed is what survives the flip to
    /// decoding, whenever it comes), and a sample the clock's gate rejects keeps
    /// the last accepted one rather than erasing it.
    pub(crate) fn solo_prompt(&self, consumed: usize) {
        if let Some(solo) = self.inner.lock().unwrap().solo.as_mut() {
            if consumed > solo.prompt_read {
                solo.prompt_read = consumed;
            }
            if solo.prefill_started_at.is_none() {
                solo.prefill_started_at = Some(Instant::now());
            }
            if let Some(rate) = solo.prefill_rate() {
                solo.last_prefill_tps = Some(rate);
            }
        }
    }

    /// The leg delivered a token to its consumer: the decode phase begins.  The
    /// flip samples the gauge once more, exactly as the slot wires' `BPT` does -
    /// a sample the gate rejects leaves the last PP line's figure standing.
    pub(crate) fn solo_token(&self) {
        if let Some(solo) = self.inner.lock().unwrap().solo.as_mut() {
            if solo.decode_started_at.is_none() {
                if solo.prefill_started_at.is_some() {
                    if let Some(rate) = solo.prefill_rate() {
                        solo.last_prefill_tps = Some(rate);
                    }
                }
                solo.decode_started_at = Some(Instant::now());
                solo.gen_tokens = 1;
            } else {
                solo.gen_tokens += 1;
            }
        }
    }

    /// The leg ended (done, yielded into a slot, evicted into one, or dead):
    /// its cell goes with it.
    pub(crate) fn solo_end(&self) {
        self.inner.lock().unwrap().solo = None;
    }

    pub(crate) fn slot_live_telemetry(&self) -> Vec<SlotTelemetry> {
        let inner = self.inner.lock().unwrap();
        let pool = self.pool.lock().unwrap();
        // The solo leg's cell answers for it while no row owns it: the first
        // row without an active owner wears its figures.  Display only - the
        // ownership flags stay untouched, so every gate a claim or a
        // pull-back passed on remains passed.
        let mut solo_row: Option<usize> = None;
        if inner.solo.is_some() {
            for s in 0..inner.nslots {
                if !inner.slot[s].is_active_owner() {
                    solo_row = Some(s);
                    break;
                }
            }
        }
        // An engine without batch slots - a solo-only run, whose INFO carries
        // no `batch_slots` - still answers for its leg: one display-only row,
        // the shape `/slots` renders however many rows its config likes.
        if inner.nslots == 0 {
            return match inner.solo.as_ref() {
                Some(sl) => vec![Self::solo_row(sl, 0)],
                None => Vec::new(),
            };
        }
        (0..inner.nslots)
            .map(|s| {
                let st = &inner.slot[s];
                let active = st.busy && (st.claimed || st.releasing) && !st.suppressed;
                if !active && solo_row == Some(s) {
                    // The row wears the solo leg's figures.  The leg's own
                    // `RESUME` census answers as its cache_n when it spoke one;
                    // otherwise this slot's held cells stand in, with the pool
                    // cells where it has them.
                    let mut row = Self::solo_row(inner.solo.as_ref().unwrap(), s);
                    if row.cache_n == 0 {
                        row.cache_n = st.held.len();
                    }
                    row.kv_cells = pool
                        .as_ref()
                        .and_then(|p| p.slots.get(s))
                        .map(|cells| (*cells).max(0) as usize);
                    return row;
                }
                let (status, live_decode, live_prompt, prefill_eta_s) = if active {
                    if st.prefilling {
                        // Tokens ingested (BPP's running total, restore included) over
                        // the wall clock since the prefill was handed to the engine.
                        let rate = st.prefill_sample();
                        let eta =
                            rate.map(|r| st.prompt_tokens.saturating_sub(st.gen_tokens) as f64 / r);
                        ("prefill", None, rate, eta)
                    } else {
                        let rate = st.decode_started_at.and_then(|t| {
                            let elapsed = t.elapsed().as_secs_f64();
                            (elapsed > 0.05 && st.gen_tokens > 0)
                                .then(|| (st.gen_tokens as f64) / elapsed)
                        });
                        ("decoding", rate, None, None)
                    }
                } else {
                    ("idle", None, None, None)
                };
                let kv_cells = pool
                    .as_ref()
                    .and_then(|p| p.slots.get(s))
                    .map(|cells| (*cells).max(0) as usize);
                let cache_n = if active && (st.prefilling || st.prefill_resume_seen) {
                    st.prefill_resume
                } else {
                    st.held.len()
                };
                SlotTelemetry {
                    slot_id: s,
                    is_processing: active,
                    status: status.to_string(),
                    n_prompt_tokens: st.prompt_tokens,
                    cache_n,
                    gen_tokens: st.gen_tokens,
                    // The last BDONE's rate bridges only the window where a
                    // stream has committed its answer but the slot is still
                    // held; an idle slot never wears its predecessor's rate.
                    decode_tps: live_decode.or(active.then_some(st.last_decode_tps).flatten()),
                    // The prefill gauge has no live reading while the stream
                    // answers, so the field falls back to what the gauge last
                    // showed for this stream: the pane shades it as history.
                    // The same active-window rule as the decode rate holds it
                    // through the wind-down and no further.
                    prompt_tps: live_prompt.or(active.then_some(st.last_prompt_tps).flatten()),
                    kv_cells,
                    prefill_eta_s,
                }
            })
            .collect()
    }

    /// The solo leg's row: its phase flip - reading until the first token
    /// reaches the consumer, decoding from there on, the same flip the slot
    /// wires make at the first BT - over its own live rates.  The prefill
    /// figure holds into the answer as history (the slot wires'
    /// `last_prompt_tps` rule), and the leg's own `RESUME` census answers as
    /// `cache_n`: a fully cached prompt emits no PP line, and the 🚀 state is
    /// read from exactly this comparison.
    fn solo_row(sl: &SoloTelemetry, slot_id: usize) -> SlotTelemetry {
        let (status, decode_tps, prompt_tps) = if sl.decode_started_at.is_some() {
            ("decoding", sl.decode_rate(), sl.last_prefill_tps)
        } else {
            ("prefill", None, sl.prefill_rate())
        };
        SlotTelemetry {
            slot_id,
            is_processing: true,
            status: status.to_string(),
            n_prompt_tokens: sl.prompt_read,
            cache_n: sl.prompt_resume,
            gen_tokens: sl.gen_tokens,
            decode_tps,
            prompt_tps,
            kv_cells: None,
            prefill_eta_s: None,
        }
    }

    /// Shorten the park and the reap (tests, so neither sleeps seconds; their Python original
    /// paces the same clock).
    #[allow(dead_code)] // the cfg(test) slot tests are its only callers so far
    pub(crate) fn set_slot_knobs(&self, orphan: Duration, park: Duration) {
        self.orphan_slot_ns
            .store(orphan.as_nanos() as u64, Ordering::Relaxed);
        self.slot_park_ns
            .store(park.as_nanos() as u64, Ordering::Relaxed);
    }

    /// Deliver one engine line to its queue, swallowing the releasing slots' own lines.
    fn route(&self, line: String) {
        if let Some(rest) = line.strip_prefix("VROW ") {
            // What the vision path holds in unified memory (`--vision`): row-cache
            // bytes/cap/entries/hits, the tower's device hold, and the pressure-floor
            // claim it causes. Instance-level like POOL: a VROW line routes no queue.
            if let Some(m) = VisionRowReport::parse_vrow_line(rest.trim_end_matches(['\r', '\n'])) {
                *self.vision.lock().unwrap() = Some(m);
            }
            return;
        }
        if let Some(rest) = line.strip_prefix("MEM ") {
            // The engine's per-category host-memory breakdown (bytes): instance-level like
            // POOL and VROW, a MEM line routes no queue; the status payload reads the latest.
            // Partial lines MERGE into the first report: the engine re-sends `conv_cache`
            // live as the parked cache moves, and must not wipe the setup buckets.
            if let Some(m) = MemReport::parse_mem_line(rest.trim_end_matches(['\r', '\n'])) {
                let mut slot = self.mem.lock().unwrap();
                match slot.as_mut() {
                    Some(prev) => prev.fields.extend(m.fields),
                    None => *slot = Some(m),
                }
            }
            return;
        }
        if let Some(rest) = line.strip_prefix("POOL ") {
            // The engine's unsolicited pool figures: they belong to the engine's `/metrics`
            // cell, not to a queue; the old pump read them off the same stream.
            if let Some(m) = KvPoolMetrics::parse_pool_line(rest.trim_end_matches(['\r', '\n'])) {
                *self.pool.lock().unwrap() = Some(m);
            }
            return;
        }
        if let Some(rest) = line.strip_prefix("BEVICT ") {
            // The engine evicted an idle cached slot (e.g. --kv-idle-evict): clear our held
            // prefix mirror if the slot is still idle so prefix routing stays in sync.
            if let Ok(s) = rest.trim().parse::<usize>() {
                let mut inner = self.inner.lock().unwrap();
                if let Some(st) = inner.slot.get_mut(s) {
                    if !st.busy && !st.claimed && !st.releasing && !st.prefilling {
                        st.held.clear();
                        st.held_imgs = Some(Vec::new());
                    }
                }
            }
            return;
        }
        if line.trim() == "EVICTED" {
            // The engine has discarded every idle, unpinned session and parked conversation.
            // Drop the server's prefix mirrors for idle slots only so active streams keep their
            // state intact.
            let mut inner = self.inner.lock().unwrap();
            for st in &mut inner.slot {
                if !st.busy && !st.claimed && !st.releasing && !st.prefilling {
                    st.held.clear();
                    st.held_imgs = Some(Vec::new());
                    st.held_stream.clear();
                    st.tail.clear();
                    st.releasing_imgs = Some(Vec::new());
                }
            }
        }
        let mut inner = self.inner.lock().unwrap();
        if inner.nslots > 0 {
            let head = line.split_whitespace().next().unwrap_or("");
            if matches!(
                head,
                "BT" | "BDONE"
                    | "BERR"
                    | "BPRESUME"
                    | "BPP"
                    | "BPT"
                    | "BPDONE"
                    | "BPADMIT"
                    | "BPERR"
                    | "VMS"
            ) {
                if let Some(s) = line
                    .split_whitespace()
                    .nth(1)
                    .and_then(|x| x.parse::<usize>().ok())
                {
                    if s < inner.nslots {
                        let st = &mut inner.slot[s];
                        if head == "BT" || head == "BPT" {
                            if st.prefilling {
                                if let Some(rate) = st.prefill_sample() {
                                    st.last_prompt_tps = Some(rate);
                                }
                            }
                            st.prefilling = false;
                            if st.decode_started_at.is_none() {
                                st.decode_started_at = Some(Instant::now());
                                st.gen_tokens = 1;
                            } else {
                                st.gen_tokens += 1;
                            }
                        } else if head == "BPP" || head == "BPADMIT" || head == "BPRESUME" {
                            // A resume returns to a stream that has already
                            // crossed prefill (`decode_started_at.is_some()`) -
                            // it decodes from restored context, and the engine
                            // writes BPP lines again only when the yield caught
                            // the prefill mid-flight.  By contrast, a fresh
                            // `BPREFILL` (`decode_started_at.is_none()`) emits
                            // `BPRESUME <slot> <resume>` before its first chunk
                            // finishes, so it must keep `st.prefilling = true`
                            // until `BPT`/`BPDONE` rather than flashing
                            // `decoding, 0` while chunk 1 is still running.
                            if head == "BPRESUME" {
                                // BPRESUME <slot> <resume>: the engine's
                                // own census of what the checkpoint
                                // brought in, kept so the gauge can
                                // divide only what the stream fed.
                                if let Some(resume) = line
                                    .split_whitespace()
                                    .nth(2)
                                    .and_then(|x| x.parse::<usize>().ok())
                                {
                                    st.prefill_resume = resume;
                                    st.prefill_resume_seen = true;
                                }
                                if st.decode_started_at.is_some() {
                                    if st.prefilling {
                                        // Same disease, rarer door: a sample the
                                        // clock's gate rejects must keep the last
                                        // accepted figure, not assign a None straight
                                        // over a held one.
                                        if let Some(rate) = st.prefill_sample() {
                                            st.last_prompt_tps = Some(rate);
                                        }
                                    }
                                    st.prefilling = false;
                                }
                            } else if head == "BPADMIT" {
                                st.prefilling = true;
                                st.decode_started_at = None;
                                // A fresh census.  The leg about to run
                                // speaks its own resume count a breath
                                // later, on its own BPRESUME, if it has
                                // one; a mid-flight re-entry re-learns
                                // the old count from its re-emission.
                                st.prefill_resume = 0;
                                st.prefill_resume_seen = false;
                                st.prefill_active_started_at = None;
                            } else {
                                st.prefilling = true;
                                st.decode_started_at = None;
                            }
                            if head == "BPP" {
                                let f: Vec<&str> = line.split_whitespace().collect();
                                // BPP <slot> <done> <total> <ms> <tps>: the progress
                                // counters only. The <tps> the engine prints spans the
                                // chunk's compute window (and excludes the admission
                                // and yield gaps), so it reads far above any real
                                // average; the telemetry answers with wall-clock
                                // tokens-done/elapsed instead.
                                if let (Some(done), Some(total)) = (
                                    f.get(2).and_then(|x| x.parse::<usize>().ok()),
                                    f.get(3).and_then(|x| x.parse::<usize>().ok()),
                                ) {
                                    let fresh = done.saturating_sub(st.prefill_resume);
                                    if fresh > 0 && st.prefill_active_started_at.is_none() {
                                        let now = Instant::now();
                                        let chunk_ms = f
                                            .get(4)
                                            .and_then(|x| x.parse::<f64>().ok())
                                            .filter(|v| v.is_finite() && *v > 0.0)
                                            .unwrap_or(0.0);
                                        let anchor = if chunk_ms > 0.0 {
                                            let chunk_start = now
                                                .checked_sub(Duration::from_secs_f64(
                                                    chunk_ms / 1000.0,
                                                ))
                                                .unwrap_or(now);
                                            match st.prefill_started_at {
                                                Some(s) if s > chunk_start => s,
                                                _ => chunk_start,
                                            }
                                        } else {
                                            st.prefill_started_at.unwrap_or(now)
                                        };
                                        st.prefill_active_started_at = Some(anchor);
                                    }
                                    st.gen_tokens = done;
                                    st.prompt_tokens = total;
                                    // The engine can speak a stream's
                                    // first token before its own progress
                                    // recount, so the phase's end is not
                                    // a reliable moment to read the
                                    // gauge.  Every progress line
                                    // refreshes the held figure instead:
                                    // whatever the gauge last actually
                                    // showed is what survives the
                                    // transition, whenever it comes.  A
                                    // sample the clock's own gate
                                    // rejects - a re-armed base, a
                                    // stalled stream - keeps the last
                                    // accepted figure rather than
                                    // erasing it.
                                    if let Some(rate) = st.prefill_sample() {
                                        st.last_prompt_tps = Some(rate);
                                    }
                                }
                            } else {
                                // BPADMIT: a fresh stream takes the slot, so
                                // nothing measured of the previous one may
                                // still show against it. The same branch for
                                // BPRESUME was the persistent dash: zeroing a
                                // resumed stream's produced count left the
                                // rate gate (`gen > 0`) shut until its first
                                // post-yield token, reading as `decoding, 0,
                                // -` under yield-heavy traffic.
                                if head == "BPADMIT" {
                                    st.gen_tokens = 0;
                                    st.last_decode_tps = None;
                                    // Not the prompt's: the arm of a
                                    // decoding leg re-admits its own
                                    // stream - the yield
                                    // choreography does this to long
                                    // answers of theirs - and a
                                    // re-entry is not a new owner.
                                    // The claim path zeroes a truly
                                    // new stream's hold before the
                                    // engine ever speaks, the
                                    // active-window gate keeps an
                                    // idle slot from wearing a
                                    // predecessor's rate, so this
                                    // line's only faithful work was
                                    // erasing a completed prefill
                                    // from the leg that measured it.
                                }
                            }
                            if st.prefill_started_at.is_none() {
                                st.prefill_started_at = Some(Instant::now());
                            }
                        } else if head == "BDONE" {
                            // BDONE <slot> <produced> <finish> <decode_ms>
                            // Ownership (`st.busy` / `st.claimed`) stays with the
                            // request until `release_done_imgs` (or `finish_release`
                            // when releasing) consumes the `BDONE` from `q[s]`.
                            if st.prefilling {
                                if let Some(rate) = st.prefill_sample() {
                                    st.last_prompt_tps = Some(rate);
                                }
                            }
                            st.prefilling = false;
                            // The held prefill figure and the census
                            // die with their stream.  A re-admit is not
                            // a new owner of the leg's history - that
                            // was 05f358b - but BDONE is the leg's
                            // funeral, and the next stream's claim
                            // arrives while the slot is still active:
                            // the column would inherit the predecessor
                            // across the gap nothing else clears.
                            st.last_prompt_tps = None;
                            st.prefill_resume = 0;
                            st.prefill_resume_seen = false;
                            let f: Vec<&str> = line.split_whitespace().collect();
                            let produced =
                                f.get(2).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
                            let dms = f.get(4).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
                            if dms > 0.0 && produced > 1 {
                                st.last_decode_tps = Some(produced as f64 * 1000.0 / dms);
                            }
                            st.prefill_started_at = None;
                            st.prefill_active_started_at = None;
                            st.decode_started_at = None;
                        } else if head == "BPDONE" {
                            // BPDONE <slot> <pf_n> <pf_ms> <dec_ms> <finish> <resume> <fresh>:
                            // the prefill committed and produced its first token. The
                            // <dec_ms> field is that single commit step, not a decode
                            // stream, so it says nothing about answer speed; and pf_ms
                            // is trusted only where our gauge fell silent, never
                            // over a sample that ran. Record the ground truth of
                            // the window's own census; ownership stays with
                            // `admit_slot_prefill` until
                            // `BPADMIT` settles the slot.
                            let f: Vec<&str> = line.split_whitespace().collect();
                            // BPDONE closes with the engine's own
                            // division of the leg: <resume> came with
                            // the checkpoint, <fresh> crossed the
                            // window.  Dividing the total read a 96%-
                            // hit restore at a replay-scale 98,436
                            // t/s the pane was obliged to believe; the
                            // census divides what actually travelled,
                            // as the host's own <tps> print does.
                            let total = f.get(2).and_then(|x| x.parse::<usize>().ok());
                            let bpdone_resume = f.get(6).and_then(|x| x.parse::<usize>().ok());
                            if let Some(resume) = bpdone_resume {
                                st.prefill_resume = resume;
                                st.prefill_resume_seen = true;
                            }
                            let fresh = match (
                                f.get(7).and_then(|x| x.parse::<usize>().ok()),
                                total,
                                bpdone_resume,
                            ) {
                                (Some(census), _, _) => Some(census),
                                (None, Some(n), Some(resume)) => Some(n.saturating_sub(resume)),
                                (None, Some(n), None) => Some(n),
                                _ => None,
                            };
                            let ground = match (fresh, f.get(3).and_then(|x| x.parse::<f64>().ok()))
                            {
                                // The commit line carries the engine's own
                                // figure for the window it is closing: to-
                                // kens over milliseconds, no clock of ours
                                // in it.  A checkpoint restore commits ato-
                                // mically, says nothing through the pro-
                                // gress lines, and leaves this the only
                                // measurement of a prefill that genuinely
                                // happened - which is why it was worth the
                                // old distrust of pf_ms entire: the sample
                                // answers wherever it ran, and this speaks
                                // only into the silence it left behind.
                                (Some(n), Some(ms)) if ms > 50.0 && n > 0 => {
                                    Some(n as f64 * 1000.0 / ms)
                                }
                                // A checkpoint restore measures no
                                // compute window at all - pf_ms is a
                                // sum over chunk steps, and the restore
                                // commits with none - so a reported
                                // zero asks our own admit-to-commit
                                // clock to divide the engine's count.
                                // It is the same clock the gauge would
                                // have ridden, over a window long
                                // enough for the pane to have watched
                                // the restore land.
                                (Some(n), Some(0.0)) if n > 0 => {
                                    st.prefill_started_at.and_then(|t| {
                                        let secs = t.elapsed().as_secs_f64();
                                        (secs > 0.05).then(|| n as f64 / secs)
                                    })
                                }
                                _ => None,
                            };
                            if st.prefilling {
                                if let Some(rate) = st.prefill_sample().or(ground) {
                                    st.last_prompt_tps = Some(rate);
                                }
                            // The restore path speaks its first token
                            // a breath before its commit line, so the
                            // phase has already flipped by the time
                            // the commit's figure could be trusted
                            // with it.  A hold the gauge never filled
                            // leaves room for the commit to fill it
                            // alone; a sample that ran keeps it.
                            } else if st.last_prompt_tps.is_none() {
                                if let Some(rate) = ground {
                                    st.last_prompt_tps = Some(rate);
                                }
                            }
                            st.prefilling = false;
                            if let Some(pf_n) = f.get(2).and_then(|x| x.parse::<usize>().ok()) {
                                st.prompt_tokens = pf_n;
                            }
                            st.prefill_started_at = None;
                            st.prefill_active_started_at = None;
                            // BPDONE says the prefill produced its first token:
                            // that token is the first of the answer stream, so
                            // arm the decode clock here. Leaving it unset made
                            // the slot read `decoding, 0, -` until the next BT
                            // re-armed it a moment later.
                            st.gen_tokens = 1;
                            st.decode_started_at = Some(Instant::now());
                        }

                        if inner.slot[s].releasing {
                            if head == "BT" {
                                if let Some(t) = line
                                    .split_whitespace()
                                    .nth(2)
                                    .and_then(|x| x.parse::<u32>().ok())
                                {
                                    inner.slot[s].tail.push(t);
                                }
                            } else if head == "BDONE" {
                                let nonfinite = line
                                    .split_whitespace()
                                    .nth(3)
                                    .is_some_and(|f| f == "nonfinite");
                                Self::finish_release(&mut inner, s, nonfinite);
                            }
                        } else {
                            inner.q[s].push_back(line);
                        }
                        self.signal.notify_all();
                        return;
                    }
                }
            }
        }
        inner.ctl.push_back(line);
        self.signal.notify_all();
    }

    /// A releasing slot reached its BDONE: the slot now holds the left conversation and every
    /// token after it, but the last one (the engine's cache keeps a prompt plus all but the final
    /// token); a `nonfinite` BDONE dropped it all (their #879).
    fn finish_release(inner: &mut BusInner, s: usize, nonfinite: bool) {
        let st = &mut inner.slot[s];
        let mut all = std::mem::take(&mut st.held_stream);
        let keep = !all.is_empty() && !nonfinite;
        all.extend(std::mem::take(&mut st.tail));
        if keep && all.len() > 1 {
            all.truncate(all.len() - 1);
            st.held_imgs = st.releasing_imgs.take();
        } else {
            all.clear();
            st.releasing_imgs = Some(Vec::new());
            st.held_imgs = Some(Vec::new());
        }
        st.held = all;
        st.releasing = false;
        st.busy = false;
        st.claimed = false;
        st.prefilling = false;
    }

    fn pop_sel(inner: &mut BusInner, sel: Sel) -> Option<String> {
        match sel {
            Sel::Ctl => inner.ctl.pop_front(),
            Sel::Slot(s) if s < inner.nslots => inner.q[s].pop_front(),
            Sel::Slot(_) => None,
        }
    }

    fn recv_from(
        &self,
        sel: Sel,
        expected_gen: Option<u64>,
        timeout: Option<Duration>,
    ) -> Result<BusLine, EngineError> {
        let mut guard = self.inner.lock().unwrap();
        let deadline = timeout.map(|d| Instant::now() + d);
        loop {
            if let Some(line) = Self::pop_sel(&mut guard, sel) {
                return Ok(BusLine::Line(line));
            }
            if let (Sel::Slot(s), Some(want_gen)) = (sel, expected_gen) {
                if let Some(st) = guard.slot.get(s) {
                    if st.claim_gen != want_gen {
                        let actual_gen = st.claim_gen;
                        eprintln!(
                            "[talus-server] slot {s} gen {want_gen}->{actual_gen} while waiting"
                        );
                        return Err(EngineError::InvalidRequest(format!(
                            "slot {s} generation changed while waiting ({want_gen}->{actual_gen})"
                        )));
                    }
                }
            }
            if guard.ended {
                return match self.read_err.lock().unwrap().as_ref() {
                    Some(e) => Err(EngineError::EngineDied(format!(
                        "engine stdout read failed: {e}"
                    ))),
                    None => Ok(BusLine::Ended),
                };
            }
            guard = match deadline {
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return Ok(BusLine::TimedOut);
                    }
                    self.signal.wait_timeout(guard, dl - now).unwrap().0
                }
                None => self.signal.wait(guard).unwrap(),
            };
        }
    }

    pub(crate) fn slot_gen(&self, slot: usize) -> u64 {
        self.inner
            .lock()
            .unwrap()
            .slot
            .get(slot)
            .map_or(0, |st| st.claim_gen)
    }

    /// The next control line, `TimedOut` after `None` of waiting (`None`: wait as long as it takes).
    pub(crate) fn recv_ctl(&self, timeout: Option<Duration>) -> Result<BusLine, EngineError> {
        self.recv_from(Sel::Ctl, None, timeout)
    }

    /// One slot's next line: `BT`/`BDONE` the router kept for it, waiting up to `timeout`.
    #[allow(dead_code)] // used directly by tests
    pub(crate) fn recv_slot(&self, slot: usize, timeout: Duration) -> Result<BusLine, EngineError> {
        self.recv_from(Sel::Slot(slot), None, Some(timeout))
    }

    /// One slot's next line guarded by its claim generation `expected_gen`.
    pub(crate) fn recv_slot_gen(
        &self,
        slot: usize,
        expected_gen: u64,
        timeout: Duration,
    ) -> Result<BusLine, EngineError> {
        self.recv_from(Sel::Slot(slot), Some(expected_gen), Some(timeout))
    }

    /// The next engine line, waiting while none has arrived. `Ok(None)` means stdout hit EOF and
    /// the queue drained - the engine is gone or going.
    pub(crate) fn recv(&self) -> Result<Option<String>, EngineError> {
        match self.recv_ctl(None)? {
            BusLine::Line(l) => Ok(Some(l)),
            BusLine::Ended => Ok(None),
            BusLine::TimedOut => unreachable!("an unbounded receive cannot time out"),
        }
    }

    /// Stdout closed: every queue reports `Ended` once it drained.
    fn close(&self) {
        self.inner.lock().unwrap().ended = true;
        self.signal.notify_all();
    }

    /// Empty the control-line queue. A solo leg ends at a line boundary, and the mock's token
    /// thread can have one line in flight when an eviction `STOP` lands; those few lines
    /// belong to the finished leg, and its promotion must not read them as its own.
    pub(crate) fn drain_ctl(&self) {
        self.inner.lock().unwrap().ctl.clear();
    }

    /// Empty one slot's queue - required before a `BGEN`, or the new request reads the lines its
    /// predecessor left behind.
    pub(crate) fn drain_slot(&self, slot: usize) {
        let mut guard = self.inner.lock().unwrap();
        if slot < guard.nslots {
            guard.q[slot].clear();
        }
    }

    /// The first free slot, claimed; `None` when all are busy. Frees on its way any parked
    /// refusal that aged out and any busy flag whose owner leaked - their #1603 gives such a flag
    /// `orphan_slot` of looking ownerless first, so a slot set moments before its owner registers
    /// is never taken.
    /// Whether no engine slot is claimed or decoding: the engine is alone enough for a
    /// request to take the solo path (`serve/server.py`'s `not any(self.slot_busy)` - a slot
    /// an admission holds counts as busy, which is what keeps a promoted leg and an arrival
    /// from both deciding the window is free).
    pub(crate) fn slots_idle(&self) -> bool {
        !self
            .inner
            .lock()
            .unwrap()
            .slot
            .iter()
            .any(|st| st.is_active_owner())
    }

    /// True when `slot` alone is busy: server.py's `sum(self.slot_busy) == 1`, read by
    /// the pull-back - the asking slot's window may end because nothing else is
    /// decoding beside it, and no admission is queued for the control lines.
    pub(crate) fn only_busy_is(&self, slot: usize) -> bool {
        let g = self.inner.lock().unwrap();
        g.slot.get(slot).is_some_and(|st| st.is_active_owner())
            && g.slot
                .iter()
                .enumerate()
                .all(|(i, st)| i == slot || !st.is_active_owner())
    }

    /// Stand the slot's display cell down while its claim lives.  Read only
    /// by the slot pane's telemetry: `slots_idle`, `only_busy_is`, and
    /// claiming all keep reading the ownership flags untouched, so the gate
    /// a pull-back passed on remains passed - only the picture changes.
    pub(crate) fn suppress_slot_display(&self, slot: usize) {
        if let Some(st) = self.inner.lock().unwrap().slot.get_mut(slot) {
            st.suppressed = true;
        }
    }

    /// Claim a slot chosen among the free ones by `pick`. The park sweep and the #1603
    /// orphan-age fallback are the machinery behind every claim, shared: `pick` sees
    /// the free slots - index, held conversation, and the claim-sequence stamp of their last
    /// use - plus which slots are busy and the total, and returns the index to take; None
    /// (or an unsuitable one) leaves the claim to the orphan path.
    #[allow(dead_code)] // called directly by unit tests
    pub(crate) fn claim_slot_with(
        &self,
        pick: impl FnOnce(&[(usize, &[u32], u64)], &[usize], usize) -> Option<usize>,
    ) -> Option<usize> {
        self.claim_slot_with_imgs(|free, busy, total| {
            let plain: Vec<(usize, &[u32], u64)> =
                free.iter().map(|(s, h, _, u)| (*s, *h, *u)).collect();
            pick(&plain, busy, total)
        })
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn claim_slot_with_imgs(
        &self,
        pick: impl FnOnce(&[(usize, &[u32], Option<&[u64]>, u64)], &[usize], usize) -> Option<usize>,
    ) -> Option<usize> {
        self.claim_slot_with_imgs_for(None, pick)
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn claim_slot_with_imgs_for(
        &self,
        waiter_id: Option<u64>,
        pick: impl FnOnce(&[(usize, &[u32], Option<&[u64]>, u64)], &[usize], usize) -> Option<usize>,
    ) -> Option<usize> {
        let mut guard = self.inner.lock().unwrap();
        let now = Instant::now();
        let orphan = Duration::from_nanos(self.orphan_slot_ns.load(Ordering::Relaxed));
        for st in guard.slot.iter_mut() {
            if let Some(d) = st.park_until {
                if now >= d {
                    st.park_until = None;
                    if !st.claimed && !st.releasing {
                        st.busy = false;
                    }
                }
            }
        }
        let allowed = match waiter_id {
            None => guard.wait_queue.is_empty(),
            Some(id) => guard.wait_queue.front() == Some(&id),
        };
        if !allowed {
            return None;
        }
        let choice = {
            let mut free: Vec<(usize, &[u32], Option<&[u64]>, u64)> = Vec::new();
            for (s, st) in guard.slot.iter().enumerate() {
                if st.is_free() {
                    free.push((s, st.held.as_slice(), st.held_imgs.as_deref(), st.last_use));
                }
            }
            if free.is_empty() {
                None
            } else {
                let busy: Vec<usize> = (0..guard.slot.len())
                    .filter(|s| !guard.slot[*s].is_free())
                    .collect();
                pick(&free, &busy, guard.slot.len())
                    .filter(|s| *s < guard.slot.len() && guard.slot[*s].is_free())
            }
        };
        if let Some(s) = choice {
            let seq = guard.use_seq + 1;
            guard.use_seq = seq;
            let st = &mut guard.slot[s];
            st.busy = true;
            st.claimed = true;
            st.suppressed = false;
            st.claim_gen += 1;
            st.orphan_since = None;
            st.last_use = seq;
            if let Some(id) = waiter_id {
                if guard.wait_queue.front() == Some(&id) {
                    guard.wait_queue.pop_front();
                    self.signal.notify_all();
                }
            }
            return Some(s);
        }
        let mut reaped = None;
        for (s, st) in guard.slot.iter_mut().enumerate() {
            if st.busy && !st.claimed && !st.releasing && st.park_until.is_none() {
                match st.orphan_since {
                    None => st.orphan_since = Some(now),
                    Some(t) if now.duration_since(t) >= orphan => {
                        reaped = Some(s);
                        break;
                    }
                    _ => {}
                }
            } else {
                st.orphan_since = None;
            }
        }
        if let Some(s) = reaped {
            eprintln!(
                "[talus-server] parallel: slot {s} was marked busy with no request \
                 using it; freed (issue #1603)"
            );
            let seq = guard.use_seq + 1;
            guard.use_seq = seq;
            let st = &mut guard.slot[s];
            st.busy = true;
            st.claimed = true;
            st.suppressed = false;
            st.claim_gen += 1;
            st.orphan_since = None;
            st.last_use = seq;
            if let Some(id) = waiter_id {
                if guard.wait_queue.front() == Some(&id) {
                    guard.wait_queue.pop_front();
                }
            }
            self.signal.notify_all();
            return Some(s);
        }
        None
    }

    pub(crate) fn register_slot_wait(&self) -> SlotWaiter<'_> {
        let mut guard = self.inner.lock().unwrap();
        guard.wait_seq += 1;
        let id = guard.wait_seq;
        guard.wait_queue.push_back(id);
        SlotWaiter {
            bus: self,
            id,
            done: false,
        }
    }

    fn cancel_slot_wait(&self, id: u64) {
        let mut guard = self.inner.lock().unwrap();
        let was_front = guard.wait_queue.front() == Some(&id);
        guard.wait_queue.retain(|&x| x != id);
        if was_front {
            self.signal.notify_all();
        }
    }

    /// Sleep up to `timeout` for a slot to come free (the claim loop's wait; the claim re-runs on
    /// wake and on deadline).
    #[allow(dead_code)] // used directly by tests
    pub(crate) fn wait_slot(&self, timeout: Duration) {
        let guard = self.inner.lock().unwrap();
        let _ = self.signal.wait_timeout(guard, timeout);
    }

    /// Wait up to `timeout` until this FIFO ticket reaches the head of `wait_queue` and
    /// a slot is free (or a parked/orphan slot is ready to be checked).
    pub(crate) fn wait_slot_for(&self, waiter_id: u64, timeout: Duration) {
        let mut guard = self.inner.lock().unwrap();
        let deadline = Instant::now() + timeout;
        loop {
            let now = Instant::now();
            let orphan = Duration::from_nanos(self.orphan_slot_ns.load(Ordering::Relaxed));
            let mut ready = false;
            let mut wake_at = deadline;
            for st in guard.slot.iter_mut() {
                if let Some(d) = st.park_until {
                    if now >= d {
                        st.park_until = None;
                        if !st.claimed && !st.releasing {
                            st.busy = false;
                        }
                    } else if d < wake_at {
                        wake_at = d;
                    }
                }
                if st.is_free()
                    || (st.busy
                        && !st.claimed
                        && !st.releasing
                        && st.park_until.is_none()
                        && st
                            .orphan_since
                            .is_some_and(|t| now.duration_since(t) >= orphan))
                {
                    ready = true;
                }
            }
            if guard.ended || (guard.wait_queue.front() == Some(&waiter_id) && ready) {
                return;
            }
            if now >= deadline {
                return;
            }
            guard = self.signal.wait_timeout(guard, wake_at - now).unwrap().0;
        }
    }

    /// The engine refused a BGEN (their #1994): keep the slot busy with no owner until the park
    /// ages out; the engine's view of it needs the moment to catch up.
    pub(crate) fn set_slot_prefilling(&self, slot: usize, on: bool) {
        let mut guard = self.inner.lock().unwrap();
        if let Some(st) = guard.slot.get_mut(slot) {
            st.prefilling = on;
        }
    }

    pub(crate) fn prefilling_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap()
            .slot
            .iter()
            .filter(|st| st.prefilling)
            .count()
    }

    #[allow(dead_code)]
    pub(crate) fn has_long_prefill_after(&self, min_elapsed: Duration) -> bool {
        self.inner.lock().unwrap().slot.iter().any(|st| {
            st.prefilling
                && st
                    .prefill_started_at
                    .is_some_and(|t| t.elapsed() >= min_elapsed)
        })
    }

    #[allow(dead_code)]
    pub(crate) fn has_long_prefill(&self) -> bool {
        self.has_long_prefill_after(Duration::from_secs(3))
    }

    pub(crate) fn unclaim_park(&self, slot: usize) {
        let mut guard = self.inner.lock().unwrap();
        if let Some(st) = guard.slot.get_mut(slot) {
            st.claimed = false;
            st.busy = true;
            st.suppressed = false;
            st.prefilling = false;
            st.park_until = Some(
                Instant::now() + Duration::from_nanos(self.slot_park_ns.load(Ordering::Relaxed)),
            );
            st.orphan_since = None;
        }
    }

    /// Give back a `try_pick` claim whose request never reached the slot at all - the
    /// engine ignored its `BYIELD` (#656), so the park never happened and the slot's
    /// held conversation stays exactly as it was.
    pub(crate) fn release_claim(&self, slot: usize) {
        let mut guard = self.inner.lock().unwrap();
        if let Some(st) = guard.slot.get_mut(slot) {
            st.busy = false;
            st.claimed = false;
            st.suppressed = false;
            st.prefilling = false;
        }
        self.signal.notify_all();
    }

    /// A slot whose BDONE its own request read: free, holding `held`.
    pub(crate) fn release_done(&self, slot: usize, held: Vec<u32>) {
        self.release_done_imgs(slot, held, Some(Vec::new()));
    }

    pub(crate) fn release_done_imgs(
        &self,
        slot: usize,
        held: Vec<u32>,
        held_imgs: Option<Vec<u64>>,
    ) {
        let mut guard = self.inner.lock().unwrap();
        if let Some(st) = guard.slot.get_mut(slot) {
            st.busy = false;
            st.claimed = false;
            st.suppressed = false;
            st.releasing = false;
            st.prefilling = false;
            st.park_until = None;
            st.orphan_since = None;
            st.held_stream.clear();
            st.tail.clear();
            st.releasing_imgs = Some(Vec::new());
            st.held_imgs = if held.is_empty() {
                Some(Vec::new())
            } else {
                held_imgs
            };
            st.held = held;
        }
        self.signal.notify_all();
    }

    /// A slot's consumer left (its `BSTOP` is the caller's to send): take over the bookkeeping.
    /// Any of its lines still queued are consumed here - with its BDONE among them the slot is
    /// free on the spot (`true`); otherwise the router frees it at the BDONE still to come.
    #[allow(dead_code)] // called directly by unit tests
    pub(crate) fn begin_release(&self, slot: usize, stream: Vec<u32>) -> bool {
        self.begin_release_imgs(slot, stream, Some(Vec::new()))
    }

    pub(crate) fn begin_release_imgs(
        &self,
        slot: usize,
        stream: Vec<u32>,
        held_imgs: Option<Vec<u64>>,
    ) -> bool {
        let mut guard = self.inner.lock().unwrap();
        if slot >= guard.nslots {
            return true;
        }
        let st = &mut guard.slot[slot];
        st.claimed = false;
        st.releasing = true;
        st.held_stream = stream;
        st.releasing_imgs = held_imgs;
        let mut done = None;
        while let Some(line) = guard.q[slot].pop_front() {
            let head = line.split_whitespace().next().unwrap_or("");
            if head == "BT" {
                if let Some(t) = line
                    .split_whitespace()
                    .nth(2)
                    .and_then(|x| x.parse::<u32>().ok())
                {
                    guard.slot[slot].tail.push(t);
                }
            } else if head == "BDONE" {
                done = Some(
                    line.split_whitespace()
                        .nth(3)
                        .is_some_and(|f| f == "nonfinite"),
                );
            }
        }
        match done {
            Some(nonfinite) => {
                Self::finish_release(&mut guard, slot, nonfinite);
                self.signal.notify_all();
                true
            }
            None => {
                self.signal.notify_all();
                false
            }
        }
    }

    /// What a slot's conversation holds, for the next turn's slot pick.
    #[allow(dead_code)] // the cfg(test) slot tests use it; stage-3's pick will too
    pub(crate) fn slot_held(&self, slot: usize) -> Vec<u32> {
        self.inner
            .lock()
            .unwrap()
            .slot
            .get(slot)
            .map(|st| st.held.clone())
            .unwrap_or_default()
    }
}

/// Hands engine lines to an [`EngineBus`] from outside: the mock engine's scripted responder, and
/// the bus's own tests, in place of a pipe.
pub(crate) struct BusFeeder {
    bus: Arc<EngineBus>,
}

impl BusFeeder {
    pub(crate) fn push(&self, line: impl Into<String>) {
        self.bus.route(line.into());
    }

    /// Stdout closed: every queue reports `Ended` once it drained.
    #[allow(dead_code)] // the cfg(test) bus tests close a hand-fed bus with it
    pub(crate) fn close(&self) {
        self.bus.close();
    }
}

struct SubprocessHandle {
    child: Child,
    stdin: Arc<Mutex<EngineStdin>>,
    /// The engine's post-READY lines, delivered by the thread [`EngineBus::spawn`] started.
    bus: Arc<EngineBus>,
    /// Keeps the engine's keeper thread alive (see [`spawn_kept`]); declared last, so it drops after `child`.
    _keeper: std::sync::mpsc::Sender<()>,
}

/// The engine's stdin; `close` sends EOF (the 27B serve loop has no QUIT command and ends at EOF).
pub(crate) struct EngineStdin(Option<ChildStdin>);

impl EngineStdin {
    fn close(&mut self) {
        self.0 = None;
    }

    fn open(&mut self) -> std::io::Result<&mut ChildStdin> {
        self.0
            .as_mut()
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::BrokenPipe))
    }
}

impl Write for EngineStdin {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.open()?.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.open()?.flush()
    }
}

/// Spawn `cmd` from a dedicated thread that lives as long as the returned sender. The child is started with
/// PR_SET_PDEATHSIG, which fires when the spawning THREAD exits, not the process: a respawn from a short-lived HTTP
/// connection thread got SIGTERM as soon as that request ended. The keeper thread ends when the sender is dropped,
/// which happens only after the child has been stopped and reaped (or when talus-server exits).
fn spawn_kept(mut cmd: Command) -> std::io::Result<(Child, std::sync::mpsc::Sender<()>)> {
    let (child_tx, child_rx) = std::sync::mpsc::channel();
    let (keep_tx, keep_rx) = std::sync::mpsc::channel::<()>();
    thread::Builder::new()
        .name("engine-keeper".to_string())
        .spawn(move || {
            let _ = child_tx.send(cmd.spawn());
            // blocks until the handle (and its sender) is dropped
            let _ = keep_rx.recv();
        })?;
    let child = child_rx
        .recv()
        .map_err(|_| std::io::Error::other("engine keeper thread ended before spawning"))??;
    Ok((child, keep_tx))
}

/// Requests waiting for the engine's control lines, counted the way `serve/server.py` counts
/// them: a request registers before it waits, and deregisters once the lines are its own. The
/// count is what makes phase-2 give-way work - a running solo leg watches it and hands the
/// window over (its STOP at a token) the moment someone queues behind it, and the admission
/// side reads the same count (plus the bus's slot states) to decide whether the engine is
/// alone enough to run a leg off the window at all. Entries carry prompt length for the
/// give-way rule a long read yields to (a waiting one at most half as long) - the count alone
/// is what the solo-if-idle decisions read today.
#[derive(Default)]
struct Waiters {
    inner: Mutex<std::collections::BTreeMap<u64, usize>>,
    seq: AtomicU64,
}

/// One registration. It deregisters on drop, so a `?` between the wait and the leg can no
/// more leak the ticket than a `return` can.
struct Waiter<'a> {
    reg: &'a Waiters,
    id: u64,
}

impl Waiters {
    /// Register an arrival of `plen` prompt tokens; deregisters with the returned guard.
    fn register(&self, plen: usize) -> Waiter<'_> {
        let id = self.seq.fetch_add(1, Ordering::Relaxed);
        self.inner.lock().unwrap().insert(id, plen);
        Waiter { reg: self, id }
    }

    /// How many wait there for the control lines now.
    fn count(&self) -> usize {
        self.inner.lock().unwrap().len()
    }

    /// #656: whether anyone waits with a prompt under half `plen` - worth a long read giving
    /// way at its next chunk boundary. (Kept here so the registry is the whole truth about
    /// who waits.)
    fn shorter_waiting(&self, plen: usize) -> bool {
        self.inner.lock().unwrap().values().any(|&l| l * 2 <= plen)
    }
}

impl Drop for Waiter<'_> {
    fn drop(&mut self) {
        self.reg.inner.lock().unwrap().remove(&self.id);
    }
}

/// The re-take after a give-way (#656; server.py's `after_epoch`): the request that
/// parked re-registers and waits out the requests that were waiting then - until another
/// admission has taken the control lines since the snapshot, or until no one else waits.
/// The returned ticket deregisters when the caller's re-take holds the lines.
fn re_take_turn<'w>(
    waiters: &'w Waiters,
    epoch: &AtomicU64,
    cancel: &AtomicBool,
    plen: usize,
) -> Waiter<'w> {
    let t0 = std::time::Instant::now();
    let ticket = waiters.register(plen);
    let seen = epoch.load(Ordering::SeqCst);
    while epoch.load(Ordering::SeqCst) == seen
        && waiters.count() > 1
        && !cancel.load(Ordering::Relaxed)
    {
        std::thread::sleep(Duration::from_millis(50));
    }
    // a long park says so, naming the waiter's own size: a queue that never drains looks
    // exactly like an engine that is merely busy until something prints.  STRATA_ADMIT_WARN_MS
    // moves the bar (0 names every admission) while chasing a stall.
    static ADMIT_WARN: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    let bar = *ADMIT_WARN.get_or_init(|| {
        std::env::var("STRATA_ADMIT_WARN_MS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map_or(Duration::from_secs(5), |ms| {
                Duration::from_secs_f64(ms / 1000.0)
            })
    });
    let waited = t0.elapsed();
    if waited > bar {
        eprintln!(
            "[talus-server] admit: a {}-token request waited {:.1} s for the control lines",
            plen,
            waited.as_secs_f64()
        );
    }
    ticket
}

/// A mock control-line take: counts the take like `lock_proc`, so a parked re-take can
/// see the lines move.
fn mock_take_admit(b: &MockBatch) -> std::sync::MutexGuard<'_, ()> {
    let guard = b.admit_lock.lock().unwrap();
    b.admit_epoch.fetch_add(1, Ordering::SeqCst);
    guard
}

/// How a control-line leg ended. `Evicted` is the solo-if-idle hand-over: the engine's `STOP`
/// went out at a token because an arrival queued behind the leg, and the request continues in
/// a batch slot with its prompt plus everything the consumer was given.
pub(crate) enum SoloOutcome {
    Done(EngineTimings),
    Evicted {
        emitted: Vec<u32>,
        timings: EngineTimings,
    },
    /// The read gave way (#656): it stopped at `read` tokens into the prompt and
    /// parked in `reserved` - a slot the claim still covers - and the same request
    /// continues the read there when it next holds the control lines. The engine's
    /// `DONE` figures ride along for a consumer that leaves before then.
    Yielded {
        reserved: usize,
        read: usize,
        timings: EngineTimings,
    },
}

/// How a slot leg ended. `PulledBack` is server.py's `_may_go_solo`: the slot found
/// itself alone - no other slot decoding, nobody waiting - ended its window on request,
/// and the request continues on the solo path with the engine's drafts. The leg's
/// tokens ride back for the next leg's prompt, as the eviction's do.
pub(crate) enum SlotOutcome {
    Done(EngineTimings),
    PulledBack {
        emitted: Vec<u32>,
        timings: EngineTimings,
    },
}

/// The pump's pull-back check, owned form (see `crate::batch::BatchClient::pump`).
type PullBack<'a> = Option<Box<dyn Fn(&[u32]) -> bool + 'a>>;

/// The `proc` guard: the engine's control lines, held for a handshake's duration.
type ProcGuard<'a> = std::sync::MutexGuard<'a, Option<SubprocessHandle>>;

/// What a parked slot holds after a give-way (#656): the part of the prompt the
/// engine read - so a later release records the truth about the slot's conversation.
fn held_prefix(prompt: &[u32], read: usize) -> Vec<u32> {
    prompt[..read.min(prompt.len())].to_vec()
}

/// How often one request may pull its slot leg back to the solo path (server.py's
/// `SOLO_AGAIN_MAX`).
const SOLO_AGAIN_MAX: usize = 2;
/// ... and only while this many tokens of the request are still unspent (server.py's
/// `SOLO_AGAIN_MIN_LEFT`): a short tail is not worth the hand-over's re-prompt.
const SOLO_AGAIN_MIN_LEFT: usize = 32;

fn solo_again_min_left(env: &[(String, String)]) -> usize {
    std::env::var("TALUS_SOLO_AGAIN_MIN_LEFT")
        .ok()
        .or_else(|| {
            env.iter()
                .rev()
                .find(|(k, _)| k == "TALUS_SOLO_AGAIN_MIN_LEFT")
                .map(|(_, v)| v.clone())
        })
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(SOLO_AGAIN_MIN_LEFT)
}

/// #656: how often one request's prompt read gives way to a waiting request with a
/// much shorter prompt (`BYIELD` -> `YIELDED`; serve/server.py's `YIELDS_MAX`).
const YIELDS_MAX: usize = 2;

/// #1869's carry over a run of legs: see `compose_legs` for the rule; folding it in
/// either direction agrees (sums, maxima, last-leg fields), so hand-over legs ride
/// back as one vector and compose the same either way.
fn compose_legs_all(legs: &[EngineTimings], last: EngineTimings) -> EngineTimings {
    legs.iter()
        .rev()
        .fold(last, |acc, leg| compose_legs(leg, acc))
}

/// #1869's composition: a request whose first leg ended in a hand-over reports one total -
/// the decode figures sum across legs, the prompt time is the bigger read's, and the prompt
/// reuse/read split (`cache_n`, `prompt_n`) stays the original request's (`first`) rather than
/// the re-admitted hand-over leg's (`last`, which sees the first leg's tokens as cached).
fn compose_legs(first: &EngineTimings, last: EngineTimings) -> EngineTimings {
    EngineTimings {
        cache_n: first.cache_n,
        prompt_n: first.prompt_n,
        prompt_ms: first.prompt_ms.max(last.prompt_ms),
        predicted_n: first.predicted_n + last.predicted_n,
        predicted_ms: first.predicted_ms + last.predicted_ms,
        // What the tower actually spent across legs - the engine emits it per DONE, so
        // a leg that re-encoded pays into the total; absent stays absent.
        vision_ms: match (first.vision_ms, last.vision_ms) {
            (Some(a), Some(b)) => Some(a + b),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        },
        // The prep share sums exactly as the total does: it is a part of it, and a leg
        // with no sighting of the split contributes no part while the other leg's stands.
        vision_prep_ms: match (first.vision_prep_ms, last.vision_prep_ms) {
            (Some(a), Some(b)) => Some(a + b),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        },
        ..last
    }
}

/// Fold `BYIELD` prefix-read time and initial reuse (`reused_at_start`) into the leg that
/// completes the prompt read, so resumed `BGEN` legs do not count tokens read earlier by this
/// same request as pre-existing `cache_n`.
fn finalize_prompt_timings(
    mut t: EngineTimings,
    orig_prompt_len: usize,
    reused_at_start: &mut Option<usize>,
    yield_prompt_ms: &mut f64,
) -> EngineTimings {
    if reused_at_start.is_none() {
        *reused_at_start = Some(t.cache_n.min(orig_prompt_len));
    }
    if *yield_prompt_ms > 0.0 {
        t.prompt_ms += *yield_prompt_ms;
        *yield_prompt_ms = 0.0;
        let cache_n = reused_at_start.unwrap_or(t.cache_n);
        t.cache_n = cache_n;
        t.prompt_n = orig_prompt_len.saturating_sub(cache_n);
    }
    t
}

/// Subprocess engine that spawns an external executable speaking the Strata/Talus stdio protocol:
/// `INFO ...`, `READY <ctx> [stop]`, `GEN <max_new> [keys] <ids>`, `PP`, `RESUME`, `T`, `DONE`, `STOP`, `QUIT`.
pub struct StdioSubprocessEngine {
    exe: PathBuf,
    args: Vec<String>,
    env: Vec<(String, String)>,
    cwd: Option<PathBuf>,
    log: Option<PathBuf>,
    default_ctx: usize,
    tok: ByteTokenizer,
    max_context: usize,
    stop_token: Option<u32>,
    build_version: Option<String>,
    info: std::sync::RwLock<HashMap<String, String>>,
    pool: Arc<Mutex<Option<KvPoolMetrics>>>,
    /// The engine's side of the `VROW`-line routing: what the vision path holds
    /// in unified memory, surfaced through `/v1/talus/status`.
    vision: Arc<Mutex<Option<VisionRowReport>>>,
    /// The engine's side of the `MEM`-line routing: its per-category host-memory
    /// breakdown in bytes, surfaced through `/v1/talus/status`'s footprint object.
    mem: Arc<Mutex<Option<MemReport>>>,
    /// The running engine process; None after `unload` until the next `load` or request.
    proc: Mutex<Option<SubprocessHandle>>,
    /// The running process's bus, held outside `proc` on purpose: a solo leg
    /// holds `proc` for its whole run, and `/slots` must answer while it does -
    /// that is exactly when the leg's own cell has something to say.  Refreshed
    /// by [`Self::install`] with every handle, so it never outlives the process
    /// it points at by more than a stale read of idle figures.
    live_bus: Mutex<Option<Arc<EngineBus>>>,
    /// Pid of the running process, 0 while unloaded.
    pid: std::sync::atomic::AtomicU32,
    /// The running process's stdin for `STOP` while a request holds `proc`.
    stdin_cancel: Mutex<Option<Arc<Mutex<EngineStdin>>>>,
    /// The engine's last stderr lines (filled by the stderr tee; read when it crashes).
    stderr_tail: Arc<Mutex<std::collections::VecDeque<String>>>,
    crash: Mutex<CrashState>,
    /// Requests inside the engine right now.
    busy: AtomicUsize,
    /// Requests waiting for the control lines, watched by a running solo leg and by the
    /// solo-if-idle decision (see [`Waiters`]).
    waiters: Waiters,
    /// How often `proc` has been taken (server.py's `ctl_epoch`): a request parked by a
    /// give-way (#656) watches it to know the requests waiting then went first.
    admit_epoch: AtomicU64,
    /// Whether a request that finds the engine alone runs on the solo path (`parallel_solo`).
    parallel_solo: AtomicBool,
    /// Optional HTTP-layer counter of active generation requests (incremented before tokenization).
    gen_in_flight: std::sync::OnceLock<Arc<AtomicUsize>>,
    /// Whether `STRATA_BATCH_DECODE_SHARE` adapts dynamically when other requests queue (`--adaptive-decode-share`).
    adaptive_decode_share: AtomicBool,
    base_decode_share: f64,
    queued_decode_share: f64,
}

/// Prefix of the error when the command could not be written: the engine never saw the request, so it can be sent again
/// to the restarted engine. (Later failures are not retried: the engine may have started generating.)
pub(crate) const STDIN_WRITE_FAILED: &str = "engine stdin write failed";
/// The pipe took the command and the engine exited at once without a word: it was killed just before, usually (seen on
/// Flash-Next, whose 91 threads take a moment to go). The client has seen nothing of this request, so it is sent once more.
/// A prompt that itself crashes the engine this fast must not reach the cap sooner for it: a death on the resend costs no
/// entry in the restart window (`free_restart`). An exit later than `RESEND_WINDOW` is an ordinary crash, with no resend.
pub(crate) const ENDED_BEFORE_ANSWERING: &str = "the engine process ended before answering";

pub(crate) const RESEND_WINDOW: Duration = Duration::from_secs(2);

/// serve/server.py's #481: how long the engine may stay silent from a request's
/// read before it is treated as hung.  The first line gets this plus the first
/// prompt chunk's own time; a PP line resets it to its chunk's time.  (The
/// reference reads this from the config's `engine_silence_s`; hardcoded here.)
pub(crate) const ENGINE_SILENCE_S: f64 = 300.0;
/// The largest prompt-read chunk the engine will take in one go (tokens).
pub(crate) const PP_CHUNK_MAX: f64 = 32768.0;
/// The slowest prompt-reading rate the first chunk is allowed to assume (tok/s).
pub(crate) const PP_FLOOR_TOK_S: f64 = 50.0;
/// A PP line's chunk is allowed this many times its own observed duration.
pub(crate) const PP_SLACK: f64 = 3.0;

fn never_reached_engine(err: Option<&EngineError>) -> bool {
    matches!(err, Some(EngineError::EngineDied(m))
        if m.starts_with(STDIN_WRITE_FAILED) || m == ENDED_BEFORE_ANSWERING)
}

/// Prefix of the error a request gets while the engine is down (the server answers 503 `engine_down`).
pub const ENGINE_DOWN: &str = "the engine is down";

/// At most this many automatic restarts within [`RESTART_WINDOW`]; one more crash and the engine stays down.
pub const MAX_RESTARTS: usize = 3;
pub const RESTART_WINDOW: Duration = Duration::from_secs(600);
/// Least time from a crash to its first restart, so a crash loop does not spend the whole cap in an instant.
pub const RESTART_DELAY: Duration = Duration::from_secs(2);
/// Exponential backoff across consecutive restarts within [`RESTART_WINDOW`].
const RESTART_BACKOFF: [Duration; 3] = [
    RESTART_DELAY,
    Duration::from_secs(10),
    Duration::from_secs(30),
];
/// Extra host `MemAvailable` headroom (MiB) required before restarting after a memory-pressure exit.
const MEMORY_PRESSURE_MARGIN_MIB: u64 = 2048;
/// Require at least this much `MemAvailable` (MiB) at `READY` before trusting a `MemAvailable` delta as a clean
/// engine footprint (below this, host memory pressure was active during startup).
const MIN_CLEAN_AFTER_AVAIL_MIB: u64 = 10_240;
/// Periodic re-log interval while `supervise()` is waiting on `MemAvailable` recovery.
const PRESSURE_WAIT_LOG_INTERVAL: Duration = Duration::from_secs(300);
/// Minimum interval between change-triggered pressure-wait log lines.
const PRESSURE_WAIT_LOG_MIN_GAP: Duration = Duration::from_secs(30);
/// Minimum `MemAvailable` delta (MiB) to log an early progress update while waiting to restart.
const PRESSURE_WAIT_LOG_DELTA_MIB: u64 = 1024;
/// Longest wait for a dying engine to finish exiting (its GPU memory is torn down before it can be waited for).
const EXIT_WAIT: Duration = Duration::from_secs(60);
/// Stderr lines kept for a crash report.
const STDERR_TAIL_LINES: usize = 20;

fn host_mem_available_mib() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let (avail_kib, _) = crate::control::parse_meminfo(&text)?;
    Some(avail_kib / 1024)
}

fn host_mem_total_mib() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let (_, total_kib) = crate::control::parse_meminfo(&text)?;
    Some(total_kib / 1024)
}

fn parse_info_footprint_mib(info: &HashMap<String, String>) -> Option<u64> {
    info.get("footprint_mib")?
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|&m| m > 0)
}

/// Cap a restart `MemAvailable` threshold below what is physically achievable on the host:
/// an idle Linux box keeps OS, kernel, and server overhead out of `MemAvailable`, so requiring
/// >85% of `MemTotal` (or leaving less than `MEMORY_PRESSURE_MARGIN_MIB` of OS headroom) can deadlock.
fn cap_required_avail_mib(req: u64, floor_min: u64, host_total_mib: Option<u64>) -> u64 {
    let Some(total) = host_total_mib.filter(|&t| t > 0) else {
        return req;
    };
    let ceiling = (total * 85 / 100)
        .min(total.saturating_sub(MEMORY_PRESSURE_MARGIN_MIB))
        .max(floor_min)
        .min(total);
    req.min(ceiling)
}

/// Strix Halo (`gfx1151`) has 8 MEC hardware compute queues shared across all
/// processes. ROCr opens 1 internal queue plus up to `GPU_MAX_HW_QUEUES` HIP
/// compute queues per priority level; defaulting to 2 (3 resident compute
/// queues) matches Talus's stream concurrency and prevents firmware queue
/// oversubscription / idle-spin stalls even with two co-resident servers.
const GFX1151_HW_COMPUTE_QUEUES: usize = 8;

/// Inspect a KFD sysfs root (normally `/sys/class/kfd/kfd`) and return
/// `Some(used_compute_queues)` when a `gfx1151` (`gfx_target_version 110501`)
/// topology node is present.
fn gfx1151_kfd_compute_queues_in_use(kfd_root: &Path) -> Option<usize> {
    let nodes_dir = kfd_root.join("topology").join("nodes");
    let mut is_gfx1151 = false;
    if let Ok(entries) = std::fs::read_dir(&nodes_dir) {
        for entry in entries.flatten() {
            let props = entry.path().join("properties");
            if let Ok(text) = std::fs::read_to_string(&props) {
                if text.lines().any(|l| {
                    let mut parts = l.split_whitespace();
                    matches!(
                        (parts.next(), parts.next()),
                        (Some("gfx_target_version"), Some("110501"))
                    )
                }) {
                    is_gfx1151 = true;
                    break;
                }
            }
        }
    }
    if !is_gfx1151 {
        return None;
    }

    let mut compute_queues = 0usize;
    let proc_dir = kfd_root.join("proc");
    if let Ok(procs) = std::fs::read_dir(&proc_dir) {
        for p in procs.flatten() {
            let qdir = p.path().join("queues");
            if let Ok(queues) = std::fs::read_dir(&qdir) {
                for q in queues.flatten() {
                    if let Ok(ty) = std::fs::read_to_string(q.path().join("type")) {
                        // KFD_QUEUE_TYPE_COMPUTE = 0 (type 1 is SDMA).
                        if ty.trim() == "0" {
                            compute_queues += 1;
                        }
                    }
                }
            }
        }
    }
    Some(compute_queues)
}

/// Choose a default `GPU_MAX_HW_QUEUES` for `gfx1151` given active KFD compute
/// queues. Returns `(gpu_max_hw_queues, oversubscribed)`.
fn choose_gfx1151_hw_queues(used_compute_queues: usize) -> (usize, bool) {
    let avail = GFX1151_HW_COMPUTE_QUEUES.saturating_sub(used_compute_queues);
    // ROCr opens 1 internal compute queue + `GPU_MAX_HW_QUEUES` HIP queues.
    if avail >= 3 {
        (2, false)
    } else if avail >= 2 {
        (1, false)
    } else {
        (1, true)
    }
}

/// Extract `(avail_mib, last_resort_limit_mib)` from a `talus-mem` last-resort exit line in `stderr_tail`.
fn parse_memory_pressure_crash(tail: &[String]) -> Option<(u64, u64)> {
    const MARKER: &str = "MEMORY PRESSURE: MemAvailable ";
    const LIMIT_MARKER: &str = " MiB < last-resort limit ";
    for line in tail.iter().rev() {
        let Some(idx) = line.find(MARKER) else {
            continue;
        };
        let rest = &line[idx + MARKER.len()..];
        let Some((avail_str, after_avail)) = rest.split_once(LIMIT_MARKER) else {
            continue;
        };
        let limit_str = after_avail.split_whitespace().next()?;
        if let (Ok(avail), Ok(limit)) = (
            avail_str.trim().parse::<u64>(),
            limit_str.trim().parse::<u64>(),
        ) {
            return Some((avail, limit));
        }
    }
    None
}

#[derive(Default)]
struct CrashState {
    crashes: u64,
    restarts_total: u64,
    /// When the automatic restarts within the window happened.
    restarts: std::collections::VecDeque<Instant>,
    /// The process crashed and has not been restarted yet.
    pending_restart: bool,
    crashed_at: Option<Instant>,
    /// An automatic restart is starting the engine.
    restarting: bool,
    /// Stopped for good (`shutdown`): nothing restarts it.
    stopped: bool,
    /// The engine died on a request's one resend: that request already paid for a restart, so the next is not counted
    /// against the cap.
    free_restart: bool,
    down: Option<String>,
    last_crash: Option<String>,
    /// Host `MemAvailable` (MiB) sampled right before the most recent engine start.
    last_start_avail_mib: Option<u64>,
    /// Engine self-reported host-backed footprint (MiB) from `INFO footprint_mib=...`.
    reported_footprint_mib: Option<u64>,
    /// Host `MemAvailable` drop (MiB) observed across a clean load (fallback when `INFO footprint_mib=` is absent).
    measured_footprint_mib: Option<u64>,
    /// When the last crash was a memory-pressure exit, gate automatic restarts until `MemAvailable` reaches this (MiB).
    min_avail_mib: Option<u64>,
    /// Timestamp and `MemAvailable` (MiB) of the last wait message while waiting for host memory to recover.
    pressure_wait_last_log: Option<(Instant, u64)>,
}

impl CrashState {
    fn restart_delay(&self) -> Duration {
        RESTART_BACKOFF[self.restarts.len().min(RESTART_BACKOFF.len() - 1)]
    }

    fn effective_footprint_mib(&self) -> Option<u64> {
        self.reported_footprint_mib.or(self.measured_footprint_mib)
    }

    fn required_avail_mib_with_total(
        &self,
        crash_avail_mib: u64,
        limit_mib: u64,
        pre_ready: bool,
        host_total_mib: Option<u64>,
    ) -> u64 {
        let floor_min = limit_mib.saturating_add(MEMORY_PRESSURE_MARGIN_MIB);
        let from_last_start = self.last_start_avail_mib.map(|start| {
            start
                .saturating_add(limit_mib.saturating_sub(crash_avail_mib))
                .saturating_add(MEMORY_PRESSURE_MARGIN_MIB)
        });
        let from_footprint = self
            .effective_footprint_mib()
            .map(|fp| fp.saturating_add(floor_min));
        let raw = if self.reported_footprint_mib.is_some() {
            from_footprint.unwrap_or(floor_min).max(floor_min)
        } else {
            match (pre_ready, from_footprint) {
                (false, Some(fp_need)) => fp_need.max(floor_min),
                _ => from_last_start
                    .into_iter()
                    .chain(from_footprint)
                    .fold(floor_min, u64::max),
            }
        };
        cap_required_avail_mib(raw, floor_min, host_total_mib)
    }

    fn record_memory_pressure_with_total(
        &mut self,
        crash_avail_mib: u64,
        limit_mib: u64,
        pre_ready: bool,
        host_total_mib: Option<u64>,
    ) {
        let floor_min = limit_mib.saturating_add(MEMORY_PRESSURE_MARGIN_MIB);
        let req = self.required_avail_mib_with_total(
            crash_avail_mib,
            limit_mib,
            pre_ready,
            host_total_mib,
        );
        let next = self.min_avail_mib.unwrap_or(0).max(req);
        self.min_avail_mib = Some(cap_required_avail_mib(next, floor_min, host_total_mib));
        self.pressure_wait_last_log = None;
    }

    fn should_log_pressure_wait(&mut self, avail_mib: u64) -> bool {
        let now = Instant::now();
        let emit = match self.pressure_wait_last_log {
            None => true,
            Some((last_at, last_avail)) => {
                let elapsed = now.saturating_duration_since(last_at);
                elapsed >= PRESSURE_WAIT_LOG_INTERVAL
                    || (elapsed >= PRESSURE_WAIT_LOG_MIN_GAP
                        && avail_mib.abs_diff(last_avail) >= PRESSURE_WAIT_LOG_DELTA_MIB)
            }
        };
        if emit {
            self.pressure_wait_last_log = Some((now, avail_mib));
        }
        emit
    }

    /// Crash-loop cap: with MAX_RESTARTS automatic restarts already used within RESTART_WINDOW, the engine stays down.
    /// Returns the reason once down.
    fn trip_if_over_cap(&mut self) -> Option<String> {
        if let Some(ref why) = self.down {
            return Some(why.clone());
        }
        if self.free_restart {
            return None;
        }
        let now = Instant::now();
        while self
            .restarts
            .front()
            .is_some_and(|t| now.duration_since(*t) > RESTART_WINDOW)
        {
            self.restarts.pop_front();
        }
        if self.restarts.len() < MAX_RESTARTS {
            return None;
        }
        let why = format!(
            "crashed again after {} restarts in {} min, not restarting (POST /load or a server restart tries again); \
             last crash: {}",
            self.restarts.len(),
            RESTART_WINDOW.as_secs() / 60,
            self.last_crash.as_deref().unwrap_or("?")
        );
        eprintln!("[talus-server] engine down: {why}");
        self.down = Some(why.clone());
        Some(why)
    }
}

/// Holds `busy` up for one request inside the engine.
struct BusyGuard<'a>(&'a AtomicUsize);

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Temporarily pauses `busy` while a request is parked waiting for a slot or `proc`
/// (not progressing), so `/metrics` `running` ("in engine") counts only requests
/// actively progressing and `waiting` counts those queued.
struct PauseBusyGuard<'a>(&'a AtomicUsize);

impl<'a> PauseBusyGuard<'a> {
    fn new(busy: &'a AtomicUsize) -> Self {
        busy.fetch_sub(1, Ordering::SeqCst);
        Self(busy)
    }
}

impl Drop for PauseBusyGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

/// Arms the solo leg's telemetry cell for as long as the leg runs: the cell
/// lives exactly as long as the leg does, whatever the leg ends on - done,
/// yielded into a slot, evicted into one, or dead.  The solo path feeds no
/// slot's wires, so without this its decode stays invisible to `/slots`
/// while tokens stream to its consumer.
struct SoloTelemetryGuard<'a>(&'a EngineBus);

impl<'a> SoloTelemetryGuard<'a> {
    fn new(bus: &'a EngineBus) -> Self {
        bus.solo_begin();
        Self(bus)
    }
}

impl Drop for SoloTelemetryGuard<'_> {
    fn drop(&mut self) {
        self.0.solo_end();
    }
}

/// What an engine announces before `READY`.
struct Ready {
    max_context: usize,
    stop_token: Option<u32>,
    info: HashMap<String, String>,
}

impl StdioSubprocessEngine {
    /// The solo-if-idle policy switch (`parallel_solo` in the run config, on unless told).
    pub fn set_parallel_solo(&self, on: bool) {
        self.parallel_solo.store(on, Ordering::Relaxed);
    }

    /// True when no other request is queued on the control lines or already in flight at the HTTP layer.
    fn solo_arrival_idle(&self) -> bool {
        self.waiters.count() == 0
            && self
                .gen_in_flight
                .get()
                .is_none_or(|c| c.load(Ordering::Acquire) <= 1)
    }

    /// Adaptive `STRATA_BATCH_DECODE_SHARE` switch (`--adaptive-decode-share`, off by default).
    pub fn set_adaptive_decode_share(&self, on: bool) {
        self.adaptive_decode_share.store(on, Ordering::Relaxed);
    }

    fn current_decode_share(&self) -> Option<f64> {
        self.current_decode_share_with(None)
    }

    fn current_decode_share_with(&self, bus: Option<&EngineBus>) -> Option<f64> {
        if !self.adaptive_decode_share.load(Ordering::Relaxed) {
            return None;
        }
        // Only step decode share down under genuine queue/prefill contention (waiters blocked
        // for a slot or 2+ concurrent prefills). A single background prefill with zero waiters
        // keeps `base_decode_share` (default 0.50), because the cooperative GPU-timed
        // `DecodeInterleaver` + `LayerYieldPlanner` already guarantees prefill gets `1 - share`.
        let queued = self.waiters.count() > 0 || bus.is_some_and(|b| b.prefilling_count() > 1);
        Some(if queued {
            self.queued_decode_share
        } else {
            self.base_decode_share
        })
    }

    /// Take `proc` the way Python takes the control lines: waiting is cancellable. With the
    /// solo-if-idle policy the wait can be long (a solo leg holds `proc` until it gives way
    /// or ends), and the waiting one may hang up at any point in it.
    fn lock_proc(
        &self,
        cancel: &AtomicBool,
    ) -> Result<std::sync::MutexGuard<'_, Option<SubprocessHandle>>, EngineError> {
        loop {
            match self.proc.try_lock() {
                Ok(guard) => {
                    self.admit_epoch.fetch_add(1, Ordering::SeqCst);
                    return Ok(guard);
                }
                Err(std::sync::TryLockError::WouldBlock) => {}
                // Poisoned (a leg panicked holding it - the old code unwrapped through that
                // too): take it the blocking way, which is what unwrap did.
                Err(std::sync::TryLockError::Poisoned(_)) => {
                    let guard = self.proc.lock().unwrap();
                    self.admit_epoch.fetch_add(1, Ordering::SeqCst);
                    return Ok(guard);
                }
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(EngineError::Cancelled);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// One control-line leg, `proc` taken on demand (the non-batch-engine path). The retry of
    /// a request the engine never saw rides with it.
    fn generate_solo(
        &self,
        slot: &mut std::sync::MutexGuard<'_, Option<SubprocessHandle>>,
        req: &GenerateRequest,
        cancel: &Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
        evict: Option<&dyn Fn() -> bool>,
    ) -> Result<SoloOutcome, EngineError> {
        let handle = self.running(slot)?;
        let mut res = self.generate_on(
            handle,
            req,
            &req.prompt_ids,
            req.max_new_tokens,
            cancel.clone(),
            on_token,
            on_progress,
            evict,
            None,
            crate::batch::YIELD_POLL,
        );
        self.settle_after_error(slot, res.as_ref().err());
        if never_reached_engine(res.as_ref().err()) {
            let handle = self.running(slot)?;
            res = self.generate_on(
                handle,
                req,
                &req.prompt_ids,
                req.max_new_tokens,
                cancel.clone(),
                on_token,
                on_progress,
                evict,
                None,
                crate::batch::YIELD_POLL,
            );
            self.after_resend(slot, res.as_ref().err());
        }
        res
    }

    pub fn spawn(
        exe: impl AsRef<Path>,
        args: &[String],
        env: &[(String, String)],
        default_ctx: usize,
    ) -> Result<Self, EngineError> {
        Self::spawn_with_cwd(exe, args, env, None, default_ctx)
    }

    pub fn spawn_with_cwd(
        exe: impl AsRef<Path>,
        args: &[String],
        env: &[(String, String)],
        cwd: Option<&Path>,
        default_ctx: usize,
    ) -> Result<Self, EngineError> {
        Self::spawn_with_log(exe, args, env, cwd, None, default_ctx)
    }

    /// As [`Self::spawn_with_cwd`], and with `log` set the engine's stderr is also appended to that file (the run
    /// config's `"log"`, talus#58). The file is opened for append (created if missing) before the engine starts; the
    /// stderr passthrough to talus-server's own stderr stays. A log that cannot be opened is a warning, not an error.
    pub fn spawn_with_log(
        exe: impl AsRef<Path>,
        args: &[String],
        env: &[(String, String)],
        cwd: Option<&Path>,
        log: Option<&Path>,
        default_ctx: usize,
    ) -> Result<Self, EngineError> {
        let exe_path = exe.as_ref().to_path_buf();
        let stderr_tail = Arc::new(Mutex::new(std::collections::VecDeque::new()));
        let pool = Arc::new(Mutex::new(None));
        let vision = Arc::new(Mutex::new(None));
        let mem = Arc::new(Mutex::new(None));
        let start_avail = host_mem_available_mib();
        let (handle, ready) = Self::start(
            &exe_path,
            args,
            env,
            cwd,
            log,
            default_ctx,
            &stderr_tail,
            &pool,
            &vision,
            &mem,
        )?;
        let after_avail = host_mem_available_mib();
        let reported_footprint_mib = parse_info_footprint_mib(&ready.info);
        let measured_footprint_mib = if reported_footprint_mib.is_none() {
            start_avail
                .zip(after_avail)
                .filter(|&(_, after)| after >= MIN_CLEAN_AFTER_AVAIL_MIB)
                .map(|(before, after)| before.saturating_sub(after))
                .filter(|&delta| delta >= 512)
        } else {
            None
        };
        let crash = CrashState {
            last_start_avail_mib: start_avail,
            reported_footprint_mib,
            measured_footprint_mib,
            ..Default::default()
        };
        let mut tok = ByteTokenizer::new();
        tok.stop_tokens = ready.stop_token.into_iter().collect();
        let base_decode_share = env
            .iter()
            .rev()
            .find(|(k, _)| k == "STRATA_BATCH_DECODE_SHARE" || k == "TALUS_BATCH_DECODE_SHARE")
            .map(|(_, v)| v.clone())
            .or_else(|| {
                std::env::var("STRATA_BATCH_DECODE_SHARE")
                    .or_else(|_| std::env::var("TALUS_BATCH_DECODE_SHARE"))
                    .ok()
            })
            .and_then(|v| v.trim().parse::<f64>().ok())
            .map(|v| v.max(0.0))
            .unwrap_or(0.5);
        let queued_decode_share = env
            .iter()
            .rev()
            .find(|(k, _)| k == "TALUS_QUEUED_DECODE_SHARE" || k == "STRATA_QUEUED_DECODE_SHARE")
            .map(|(_, v)| v.clone())
            .or_else(|| {
                std::env::var("TALUS_QUEUED_DECODE_SHARE")
                    .or_else(|_| std::env::var("STRATA_QUEUED_DECODE_SHARE"))
                    .ok()
            })
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, 1.0))
            .unwrap_or_else(|| base_decode_share.min(0.30));
        let engine = Self {
            exe: exe_path,
            args: args.to_vec(),
            env: env.to_vec(),
            cwd: cwd.map(|p| p.to_path_buf()),
            log: log.map(|p| p.to_path_buf()),
            default_ctx,
            tok,
            max_context: ready.max_context,
            stop_token: ready.stop_token,
            build_version: ready.info.get("version").cloned(),
            info: std::sync::RwLock::new(ready.info),
            pool,
            vision,
            mem,
            proc: Mutex::new(None),
            live_bus: Mutex::new(None),
            pid: std::sync::atomic::AtomicU32::new(0),
            stdin_cancel: Mutex::new(None),
            stderr_tail,
            crash: Mutex::new(crash),
            busy: AtomicUsize::new(0),
            waiters: Waiters::default(),
            admit_epoch: AtomicU64::new(0),
            parallel_solo: AtomicBool::new(true),
            gen_in_flight: std::sync::OnceLock::new(),
            adaptive_decode_share: AtomicBool::new(false),
            base_decode_share,
            queued_decode_share,
        };
        engine.install(&mut engine.proc.lock().unwrap(), handle);
        Ok(engine)
    }

    /// Start the engine process and read its `INFO` lines up to `READY`.
    #[allow(clippy::too_many_arguments)] // the engine's whole spawn surface, pool cell included
    fn start(
        exe_path: &Path,
        args: &[String],
        env: &[(String, String)],
        cwd: Option<&Path>,
        log: Option<&Path>,
        default_ctx: usize,
        stderr_tail: &Arc<Mutex<std::collections::VecDeque<String>>>,
        pool: &Arc<Mutex<Option<KvPoolMetrics>>>,
        vision: &Arc<Mutex<Option<VisionRowReport>>>,
        mem: &Arc<Mutex<Option<MemReport>>>,
    ) -> Result<(SubprocessHandle, Ready), EngineError> {
        let log_file = log.and_then(|p| match open_engine_log(p) {
            Ok(f) => Some(f),
            Err(e) => {
                eprintln!(
                    "[talus-server] warning: cannot open engine log {}: {e}; engine stderr goes to stderr only",
                    p.display()
                );
                None
            }
        });
        let mut cmd = Command::new(exe_path);
        cmd.args(args);
        if !args
            .iter()
            .any(|a| a == "--serve" || a == "--mock-stdio-worker")
        {
            cmd.arg("--serve");
        }
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        for (k, v) in env {
            cmd.env(k, v);
        }
        let is_mock = args.iter().any(|a| a == "--mock-stdio-worker");
        let explicit_hw_queues = env.iter().any(|(k, _)| k == "GPU_MAX_HW_QUEUES")
            || std::env::var_os("GPU_MAX_HW_QUEUES").is_some();
        if !is_mock && !explicit_hw_queues {
            if let Some(used) = gfx1151_kfd_compute_queues_in_use(Path::new("/sys/class/kfd/kfd")) {
                let (chosen, oversub) = choose_gfx1151_hw_queues(used);
                cmd.env("GPU_MAX_HW_QUEUES", chosen.to_string());
                if oversub {
                    eprintln!(
                        "[talus-server] warning: gfx1151 KFD compute queues {used}/{GFX1151_HW_COMPUTE_QUEUES} already in use; capping GPU_MAX_HW_QUEUES={chosen} (hardware queues may still oversubscribe)"
                    );
                } else {
                    eprintln!(
                        "[talus-server] gfx1151 KFD compute queues in use: {used}/{GFX1151_HW_COMPUTE_QUEUES} -> GPU_MAX_HW_QUEUES={chosen}"
                    );
                }
            }
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            // always piped: the tee keeps the last lines for a crash report (and copies to our stderr and the log)
            .stderr(Stdio::piped());
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            extern "C" {
                fn prctl(option: i32, arg2: usize, arg3: usize, arg4: usize, arg5: usize) -> i32;
            }
            const PR_SET_PDEATHSIG: i32 = 1;
            const SIGTERM: usize = 15;
            unsafe {
                cmd.pre_exec(|| {
                    let _ = prctl(PR_SET_PDEATHSIG, SIGTERM, 0, 0, 0);
                    Ok(())
                });
            }
        }

        let (mut child, keeper) = spawn_kept(cmd)
            .map_err(|e| EngineError::EngineDied(format!("failed to spawn {:?}: {e}", exe_path)))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| EngineError::EngineDied("missing child stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| EngineError::EngineDied("missing child stdout".to_string()))?;
        if let Some(stderr) = child.stderr.take() {
            stderr_tail.lock().unwrap().clear();
            tee_engine_stderr(stderr, log_file, Arc::clone(stderr_tail));
        }
        let mut reader = BufReader::new(stdout);

        let mut max_context = default_ctx.max(1);
        let mut stop_token = None;
        let mut info = HashMap::new();
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| EngineError::EngineDied(format!("reading engine stdout: {e}")))?;
            if n == 0 {
                let status = child
                    .wait()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|_| "unknown status".to_string());
                std::thread::sleep(Duration::from_millis(100));
                let tail: Vec<String> = stderr_tail.lock().unwrap().iter().cloned().collect();
                let detail = if tail.is_empty() {
                    "(none)".to_string()
                } else {
                    tail.join(" | ")
                };
                return Err(EngineError::EngineDied(format!(
                    "engine exited before READY ({status}); last stderr: {detail}"
                )));
            }
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("INFO ") {
                for kv in rest.split_whitespace() {
                    if let Some((k, v)) = kv.split_once('=') {
                        info.insert(k.to_string(), v.to_string());
                    }
                }
            } else if let Some(rest) = trimmed.strip_prefix("VROW ") {
                // The tower loads during engine init, so its `VROW` can land
                // before READY; a handshake that dropped it would leave the
                // residency claim invisible until the first picture moved.
                if let Some(m) = VisionRowReport::parse_vrow_line(rest) {
                    *vision.lock().unwrap() = Some(m);
                }
            } else if let Some(rest) = trimmed.strip_prefix("MEM ") {
                // The engine's setup prints its bucket breakdown before READY, the
                // same window: store it where the bus and the status payload read it.
                if let Some(m) = MemReport::parse_mem_line(rest) {
                    *mem.lock().unwrap() = Some(m);
                }
            } else if let Some(rest) = trimmed.strip_prefix("READY") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if let Some(first) = parts.first() {
                    if let Ok(ctx) = first.parse::<usize>() {
                        max_context = ctx;
                    }
                }
                if let Some(second) = parts.get(1) {
                    if let Ok(st) = second.parse::<u32>() {
                        stop_token = Some(st);
                    }
                }
                break;
            } else if let Some(rest) = trimmed.strip_prefix("ERR") {
                return Err(EngineError::EngineDied(rest.trim().to_string()));
            }
        }

        let nslots = info
            .get("batch_slots")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        Ok((
            SubprocessHandle {
                child,
                stdin: Arc::new(Mutex::new(EngineStdin(Some(stdin)))),
                bus: EngineBus::spawn(
                    reader,
                    nslots,
                    Arc::clone(pool),
                    Arc::clone(vision),
                    Arc::clone(mem),
                ),
                _keeper: keeper,
            },
            Ready {
                max_context,
                stop_token,
                info,
            },
        ))
    }

    /// Make `handle` the running process.
    fn install(&self, slot: &mut Option<SubprocessHandle>, handle: SubprocessHandle) {
        *self.stdin_cancel.lock().unwrap() = Some(handle.stdin.clone());
        self.pid.store(handle.child.id(), Ordering::SeqCst);
        // The telemetry path reads the bus from here, never through `proc`.
        *self.live_bus.lock().unwrap() = Some(handle.bus.clone());
        *slot = Some(handle);
    }

    /// The running process, started again first if it was unloaded. A restart must come back with the context and
    /// stop token it started with: the server sized its requests and tokenizer to them.
    fn running<'a>(
        &self,
        slot: &'a mut Option<SubprocessHandle>,
    ) -> Result<&'a mut SubprocessHandle, EngineError> {
        self.finish_exit_if_dying(slot);
        self.reap_if_crashed(slot);
        if slot.is_none() {
            let delay = {
                let mut c = self.crash.lock().unwrap();
                if let Some(ref why) = c.down {
                    return Err(EngineError::EngineDied(format!("{ENGINE_DOWN}: {why}")));
                }
                if !c.pending_restart {
                    Duration::ZERO
                } else {
                    if let Some(why) = c.trip_if_over_cap() {
                        return Err(EngineError::EngineDied(format!("{ENGINE_DOWN}: {why}")));
                    }
                    if let Some(need) = c.min_avail_mib {
                        if let Some(avail) = host_mem_available_mib().filter(|&a| a < need) {
                            return Err(EngineError::EngineDied(format!(
                                "insufficient_memory: waiting for host MemAvailable >= {need} MiB before restarting engine (now {avail} MiB)"
                            )));
                        }
                    }
                    let wait = c.restart_delay();
                    c.crashed_at
                        .map_or(Duration::ZERO, |t| wait.saturating_sub(t.elapsed()))
                }
            };
            std::thread::sleep(delay);
            let start_avail = host_mem_available_mib();
            let was_restart = {
                let mut c = self.crash.lock().unwrap();
                let was = c.pending_restart;
                c.last_start_avail_mib = start_avail;
                if was {
                    if !std::mem::take(&mut c.free_restart) {
                        c.restarts.push_back(Instant::now());
                    }
                    c.restarts_total += 1;
                    c.pending_restart = false;
                    c.restarting = true;
                    eprintln!(
                        "[talus-server] restarting the engine after a crash ({} of {} within {} min)",
                        c.restarts.len(),
                        MAX_RESTARTS,
                        RESTART_WINDOW.as_secs() / 60
                    );
                }
                was
            };
            let started = Self::start(
                &self.exe,
                &self.args,
                &self.env,
                self.cwd.as_deref(),
                self.log.as_deref(),
                self.default_ctx,
                &self.stderr_tail,
                &self.pool,
                &self.vision,
                &self.mem,
            )
            .and_then(|(mut handle, ready)| {
                if ready.max_context != self.max_context || ready.stop_token != self.stop_token {
                    stop_process(&mut handle, Duration::from_secs(15));
                    return Err(EngineError::EngineDied(format!(
                        "the engine came back with READY {} {:?}, it started with READY {} {:?}",
                        ready.max_context, ready.stop_token, self.max_context, self.stop_token
                    )));
                }
                let reported_fp = parse_info_footprint_mib(&ready.info);
                Ok((handle, reported_fp, ready.info))
            });
            {
                let after_avail = if started.is_ok() {
                    host_mem_available_mib()
                } else {
                    None
                };
                let tail: Vec<String> = if started.is_err() {
                    self.stderr_tail.lock().unwrap().iter().cloned().collect()
                } else {
                    Vec::new()
                };
                let mut c = self.crash.lock().unwrap();
                c.restarting = false;
                if let Ok((_, reported_fp, _)) = &started {
                    c.min_avail_mib = None;
                    c.pressure_wait_last_log = None;
                    if let Some(fp) = *reported_fp {
                        c.reported_footprint_mib = Some(fp);
                    } else if c.measured_footprint_mib.is_none() {
                        if let (Some(before), Some(after)) = (start_avail, after_avail) {
                            if after >= MIN_CLEAN_AFTER_AVAIL_MIB {
                                let delta = before.saturating_sub(after);
                                if delta >= 512 {
                                    c.measured_footprint_mib = Some(delta);
                                }
                            }
                        }
                    }
                } else if let (true, Err(e)) = (was_restart, started.as_ref()) {
                    // a restart that does not come up counts against the cap like a crash
                    eprintln!("[talus-server] engine restart failed: {e}");
                    c.last_crash = Some(format!("restart failed: {e}"));
                    c.pending_restart = true;
                    c.crashed_at = Some(Instant::now());
                    if let Some((avail, limit)) = parse_memory_pressure_crash(&tail) {
                        c.record_memory_pressure_with_total(
                            avail,
                            limit,
                            true,
                            host_mem_total_mib(),
                        );
                    }
                    let _ = c.trip_if_over_cap();
                }
            }
            let (handle, _, ready_info) = started?;
            *self.info.write().unwrap() = ready_info;
            self.install(slot, handle);
        }
        Ok(slot.as_mut().expect("installed above"))
    }

    /// Borrow an already-running process without the implicit start performed by [`Self::running`].
    /// Cache eviction is maintenance, not a load operation: an unloaded or down engine is an error.
    fn running_existing<'a>(
        &self,
        slot: &'a mut Option<SubprocessHandle>,
    ) -> Result<&'a mut SubprocessHandle, EngineError> {
        self.finish_exit_if_dying(slot);
        self.reap_if_crashed(slot);
        if slot.is_none() {
            return Err(EngineError::EngineDied(format!(
                "{ENGINE_DOWN}: engine is not loaded"
            )));
        }
        let crash = self.crash.lock().unwrap();
        if crash.down.is_some() || crash.pending_restart {
            return Err(EngineError::EngineDied(format!(
                "{ENGINE_DOWN}: {}",
                crash
                    .down
                    .clone()
                    .or_else(|| crash.last_crash.clone())
                    .unwrap_or_else(|| "engine is restarting".to_string())
            )));
        }
        drop(crash);
        Ok(slot.as_mut().expect("checked above"))
    }

    /// The process leader is gone and the rest of the process is being torn down: a killed engine shows this at once,
    /// but can only be waited for when its GPU memory is free, seconds later. Its stdin is already closed.
    fn dying(&self) -> bool {
        let pid = self.pid.load(Ordering::SeqCst);
        pid != 0
            && std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| {
                stat.rsplit(") ")
                    .next()
                    .is_some_and(|rest| rest.starts_with(['Z', 'X']))
            })
    }

    /// A request that finds the engine dying waits for its exit instead of writing to a dead pipe (it can then restart
    /// it and be served; it used to get a 500).
    fn finish_exit_if_dying(&self, slot: &mut Option<SubprocessHandle>) {
        if self.dying() {
            self.wait_for_exit(slot, EXIT_WAIT);
        }
    }

    fn wait_for_exit(&self, slot: &mut Option<SubprocessHandle>, limit: Duration) {
        let deadline = Instant::now() + limit;
        while let Some(h) = slot.as_mut() {
            if !matches!(h.child.try_wait(), Ok(None)) || Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// The engine process exited on its own: log it (exit status, last stderr lines), forget the handle, and mark it
    /// for a restart on the next request. A live process (or none) is left alone.
    fn reap_if_crashed(&self, slot: &mut Option<SubprocessHandle>) {
        let status = match slot.as_mut().map(|h| h.child.try_wait()) {
            Some(Ok(Some(st))) => st,
            _ => return,
        };
        let pid = slot.as_ref().map(|h| h.child.id()).unwrap_or(0);
        *slot = None;
        *self.stdin_cancel.lock().unwrap() = None;
        self.pid.store(0, Ordering::SeqCst);
        // noted before the pause below, so /health never reads "unloaded" in between
        self.crash.lock().unwrap().pending_restart = true;
        // the stderr tee may still be draining the pipe: give it a moment
        std::thread::sleep(Duration::from_millis(100));
        let tail: Vec<String> = self.stderr_tail.lock().unwrap().iter().cloned().collect();
        let report = format!(
            "engine pid {pid} exited ({status}) at unix {}; last stderr: {}",
            crate::json::unix_timestamp_secs(),
            if tail.is_empty() {
                "(none)".to_string()
            } else {
                tail.join(" | ")
            }
        );
        eprintln!("[talus-server] engine crash: {report}");
        let mut c = self.crash.lock().unwrap();
        c.crashes += 1;
        c.last_crash = Some(report);
        c.pending_restart = true;
        c.crashed_at = Some(Instant::now());
        if status.code() == Some(3) {
            if let Some((avail, limit)) = parse_memory_pressure_crash(&tail) {
                c.record_memory_pressure_with_total(avail, limit, false, host_mem_total_mib());
            }
        }
        let _ = c.trip_if_over_cap();
    }

    pub fn stop_token(&self) -> Option<u32> {
        self.stop_token
    }

    pub fn cwd(&self) -> Option<&Path> {
        self.cwd.as_deref()
    }

    pub fn info(&self) -> HashMap<String, String> {
        self.info.read().unwrap().clone()
    }

    /// Batch slots the engine will run (`INFO batch_slots=`, absent when the engine runs one request at a
    /// time): the number of conversations the `BGEN` protocol can hold open at once.
    pub fn batch_slots(&self) -> usize {
        self.info
            .read()
            .unwrap()
            .get("batch_slots")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    }

    /// Whether the engine keeps a finished slot's conversation cached (`INFO slot_cache=`), so a follow-up
    /// request can be re-admitted to it without re-prompting.
    pub fn slot_cache(&self) -> bool {
        self.info
            .read()
            .unwrap()
            .get("slot_cache")
            .map(|v| v == "1")
            .unwrap_or(false)
    }

    /// Whether the engine accepts `BPREFILL` directly into a batch slot (`INFO slot_prefill=1`).
    pub fn slot_prefill(&self) -> bool {
        self.info
            .read()
            .unwrap()
            .get("slot_prefill")
            .map(|v| v == "1")
            .unwrap_or(false)
    }

    /// Whether the engine accepts `BPREFILL` with vision payloads (`INFO slot_prefill_vision=1`).
    pub fn slot_prefill_vision(&self) -> bool {
        self.info
            .read()
            .unwrap()
            .get("slot_prefill_vision")
            .map(|v| v == "1")
            .unwrap_or(false)
    }

    /// Pipelined slot groups the engine resolved (`INFO batch_groups=`, 1 when there is no split):
    /// the slot order that spreads requests across groups, and whether a window spans a slot's group.
    pub fn batch_groups(&self) -> usize {
        self.info
            .read()
            .unwrap()
            .get("batch_groups")
            .and_then(|v| v.parse().ok())
            .filter(|g| *g > 0)
            .unwrap_or(1)
    }

    pub fn exe(&self) -> &Path {
        &self.exe
    }

    pub fn args(&self) -> &[String] {
        &self.args
    }

    pub fn env(&self) -> &[(String, String)] {
        &self.env
    }
}

impl StdioSubprocessEngine {
    fn decide_on(
        handle: &mut SubprocessHandle,
        hdr_json: &str,
        bin: &[u8],
    ) -> Result<String, EngineError> {
        let cmd = format!("DECIDE {} {}\n", hdr_json.len(), bin.len());
        {
            let mut stdin = handle.stdin.lock().unwrap();
            stdin
                .write_all(cmd.as_bytes())
                .and_then(|_| stdin.write_all(hdr_json.as_bytes()))
                .and_then(|_| stdin.write_all(bin))
                .and_then(|_| stdin.flush())
                .map_err(|e| EngineError::EngineDied(format!("{STDIN_WRITE_FAILED}: {e}")))?;
        }
        loop {
            let Some(line) = handle.bus.recv()? else {
                return Err(EngineError::EngineDied(
                    "the engine process ended unexpectedly".to_string(),
                ));
            };
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("DECIDE_OK ") {
                return Ok(rest.to_string());
            } else if let Some(msg) = trimmed.strip_prefix("ERR ") {
                return Err(engine_err_from_text(msg));
            }
        }
    }

    fn score_on(
        handle: &mut SubprocessHandle,
        req: &ScoreRequest,
    ) -> Result<ScoreResult, EngineError> {
        let csv = |ids: &[u32]| {
            ids.iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        let cmd = format!(
            "SCORE {} {}|{}\n",
            req.top_k,
            csv(&req.prompt_ids),
            csv(&req.continuation_ids)
        );
        {
            let mut stdin = handle.stdin.lock().unwrap();
            stdin
                .write_all(cmd.as_bytes())
                .and_then(|_| stdin.flush())
                .map_err(|e| EngineError::EngineDied(format!("{STDIN_WRITE_FAILED}: {e}")))?;
        }
        let mut positions = Vec::with_capacity(req.continuation_ids.len());
        loop {
            let Some(line) = handle.bus.recv()? else {
                return Err(EngineError::EngineDied(
                    "the engine process ended unexpectedly".to_string(),
                ));
            };
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("S ") {
                let p = ScorePosition::parse_s(rest).ok_or_else(|| {
                    EngineError::EngineDied(format!("malformed S line: {trimmed}"))
                })?;
                positions.push(p);
            } else if let Some(rest) = trimmed.strip_prefix("DONE ") {
                let f: Vec<&str> = rest.split_whitespace().collect();
                let prompt_ms = f.get(2).and_then(|x| x.parse().ok()).unwrap_or(0.0);
                let total_ms = f.get(3).and_then(|x| x.parse().ok()).unwrap_or(0.0);
                if f.get(4) == Some(&"nonfinite") {
                    return Err(EngineError::NonFinite(
                        "the engine encountered non-finite logits".to_string(),
                    ));
                }
                return Ok(ScoreResult {
                    positions,
                    prompt_ms,
                    total_ms,
                });
            } else if let Some(rest) = trimmed.strip_prefix("ERR") {
                return Err(engine_err_from_text(rest.trim()));
            }
            // progress lines (PP ...) and anything else are ignored
        }
    }

    /// The body a `GEN` or `BGEN` carries: the sampling keys, the native tower's framing keys
    /// and `@raw` frame, and the prompt's comma list. The engine rewrites a `BGEN` into a `GEN`
    /// with this body untouched, so both requests build it the same way.
    fn gen_body(
        &self,
        req: &GenerateRequest,
        prompt: &[u32],
    ) -> (String, Option<Arc<Vec<u8>>>, String) {
        self.gen_body_with_share(req, prompt, true)
    }

    fn gen_body_with_share(
        &self,
        req: &GenerateRequest,
        prompt: &[u32],
        include_decode_share: bool,
    ) -> (String, Option<Arc<Vec<u8>>>, String) {
        let csv_ids: String = prompt
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        // pictures: GENI's embeddings file is the first space-split token without an `=`, so it
        // goes after the sampling keys and before the ids (serve/server.py's head construction).
        // The native `@raw` form: the per-picture byte lengths frame the frame behind the line,
        // and the server's size predictions ride for the tower to check - both keys before the
        // emb-path token, which is the engine's own line order.
        let mut keys = req.sampling.to_gen_keys();
        if include_decode_share {
            if let Some(ds) = self.current_decode_share() {
                keys += &format!(" decode_share={ds:.3}");
            }
        }
        let mut frame = None;
        if let (Some(f), true) = (&req.raw_frame, req.embeddings.as_deref() == Some("@raw")) {
            keys += &format!(
                " img_bytes={}",
                req.lens
                    .iter()
                    .map(|l| l.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
            if let Some(px) = &req.img_px {
                keys += &format!(" img_px={px}");
            }
            // video (docs/VIDEO.md, V3): the temporal grouping the engine's M-RoPE
            // t-advance needs.  The frames themselves ride the `@raw` frame above.
            if let Some(vk) = &req.vid_keys {
                keys += &format!(" vid_keys={vk}");
                if let Some(vf) = &req.vid_frames {
                    keys += &format!(" vid_frames={vf}");
                }
                if let Some(vp) = &req.vid_pad {
                    keys += &format!(" vid_pad={vp}");
                }
            }
            frame = Some(f.clone());
        }
        (keys, frame, csv_ids)
    }

    // `evict` is the solo-if-idle hand-over predicate and `on_progress` the server's SSE
    // reporting: the arity is the whole protocol surface in one call.
    #[allow(clippy::too_many_arguments)]
    /// One control-line leg on the solo path. `evict` asks after each yielded token
    /// whether an arrival wants the leg out of the way; `yield_way` asks, at a reported
    /// chunk boundary of a read that has yet to produce a token, whether the leg should
    /// stop its prompt read into a slot it names (#656 - the engine answers `YIELDED`
    /// and the request re-admits there).
    fn generate_on(
        &self,
        handle: &mut SubprocessHandle,
        req: &GenerateRequest,
        prompt: &[u32],
        max_new: usize,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
        evict: Option<&dyn Fn() -> bool>,
        yield_way: Option<&dyn Fn() -> Option<usize>>,
        yield_poll: Duration,
    ) -> Result<SoloOutcome, EngineError> {
        let (keys, frame, csv_ids) = self.gen_body(req, prompt);
        let cmd = match &req.embeddings {
            Some(path) => match &req.img_keys {
                Some(k) => {
                    format!(
                        "GENI {}{} img_keys={} {} {}\n",
                        max_new, keys, k, path, csv_ids
                    )
                }
                None => format!("GENI {}{} {} {}\n", max_new, keys, path, csv_ids),
            },
            None => format!("GEN {}{} {}\n", max_new, keys, csv_ids),
        };
        {
            let mut stdin = handle.stdin.lock().unwrap();
            let wrote = match frame {
                // the frame follows the line at once, no newline between: the engine reads
                // exactly the img_bytes lengths, so control lines cannot hide in it
                Some(f) => stdin
                    .write_all(cmd.as_bytes())
                    .and_then(|_| stdin.write_all(&f)),
                None => stdin.write_all(cmd.as_bytes()),
            };
            wrote
                .and_then(|_| stdin.flush())
                .map_err(|e| EngineError::EngineDied(format!("{STDIN_WRITE_FAILED}: {e}")))?;
        }

        // The leg's own telemetry cell arms here and dies with the leg, on
        // every exit path this function has.
        let _solo_telemetry = SoloTelemetryGuard::new(&handle.bus);

        let mut reused = 0usize;
        let mut stop_tok: Option<u32> = None;
        let mut stop_sent = false;
        let mut evicted = false;
        let mut emitted: Vec<u32> = Vec::new();
        let mut pending_lp: Option<TokenLogprob> = None;
        let mut reserved: Option<usize> = None; // the slot asked to hold a part read
        let mut yielded: Option<usize> = None; // ... and the engine agreed (token count)
        let mut last_share = self.current_decode_share();

        // nothing from the engine for this request yet
        let mut answered = false;
        let written_at = Instant::now();
        // serve/server.py's #481: the engine may stay silent from here.  Until
        // the first line: the request's first prompt chunk at the slowest prompt
        // reading on top of silence_s; a PP line resets it to its own chunk's
        // time, a token line resets it to silence_s.
        let mut last_output = Instant::now();
        let mut read_to = 0usize;
        let mut allow_s: f64 =
            ENGINE_SILENCE_S + (prompt.len() as f64).min(PP_CHUNK_MAX) / PP_FLOOR_TOK_S;
        let mut vms: Option<f64> = None; // `VMS <slot> <ms>`: tower cost spoken at intake
        let mut vprep: Option<f64> = None; // the third VMS field: the tower's decode+resize share of it
        loop {
            if cancel.load(Ordering::Relaxed) && !stop_sent {
                if let Ok(mut stdin) = handle.stdin.lock() {
                    let _ = stdin.write_all(b"STOP\n");
                    let _ = stdin.flush();
                }
                stop_sent = true;
            }
            let line = match handle.bus.recv_ctl(Some(yield_poll))? {
                BusLine::Line(line) => line,
                BusLine::TimedOut => {
                    // serve/server.py's #481: if the engine has said nothing for
                    // `allow_s` seconds, treat it as hung and fail the request,
                    // rather than holding this connection thread (and its ConnSlot)
                    // forever.  `allow_s` is generous until the first line, and
                    // resets to each chunk's own time after that.
                    let silent_for = last_output.elapsed().as_secs_f64();
                    if silent_for > allow_s {
                        return Err(EngineError::EngineDied(format!(
                            "the engine said nothing for {silent_for:.0} s during the request"
                        )));
                    }
                    // The engine has been quiet. A real engine's chunked read reports
                    // nothing until it ends, so this quiet tick - server.py's `_control`
                    // heartbeat, the twin of its `on_quiet` - is where a waiting shorter
                    // request asks the read to stop into a slot (#656). The engine takes
                    // it at its next chunk boundary.
                    if emitted.is_empty() && !stop_sent {
                        if let Some(next) = self.current_decode_share() {
                            if last_share.is_none_or(|prev| (prev - next).abs() > 1e-6) {
                                if let Ok(mut stdin) = handle.stdin.lock() {
                                    let _ =
                                        stdin.write_all(format!("BSHARE {next:.3}\n").as_bytes());
                                    let _ = stdin.flush();
                                }
                                last_share = Some(next);
                            }
                        }
                    }
                    if reserved.is_none() && emitted.is_empty() && !stop_sent {
                        if let Some(s) = yield_way.as_ref().and_then(|f| f()) {
                            if let Ok(mut stdin) = handle.stdin.lock() {
                                let _ = stdin.write_all(format!("BYIELD {s}\n").as_bytes());
                                let _ = stdin.flush();
                            }
                            reserved = Some(s);
                        }
                    }
                    continue;
                }
                BusLine::Ended => {
                    // no word from the engine right after the write: it was on its way out when the command arrived
                    let resend = !answered && written_at.elapsed() <= RESEND_WINDOW;
                    return Err(EngineError::EngineDied(if resend {
                        ENDED_BEFORE_ANSWERING.to_string()
                    } else {
                        "the engine process ended unexpectedly".to_string()
                    }));
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            answered = true;
            last_output = Instant::now();
            if let Some(rest) = trimmed.strip_prefix("L ") {
                pending_lp = TokenLogprob::parse_l(rest);
            } else if let Some(rest) = trimmed
                .strip_prefix("RESUME ")
                .or_else(|| trimmed.strip_prefix("REUSE "))
            {
                reused = rest.trim().parse::<usize>().unwrap_or(0);
                handle.bus.solo_resume(reused);
            } else if let Some(rest) = trimmed.strip_prefix("PP ") {
                let f: Vec<&str> = rest.split_whitespace().collect();
                if f.len() >= 2 {
                    let read = f[0].parse::<usize>().unwrap_or(0);
                    let total = f[1].parse::<usize>().unwrap_or(0);
                    // serve/server.py's #481: a PP line resets the silence
                    // deadline to its own chunk's time (PP_SLACK x the last
                    // chunk's observed duration), so a slow prompt read is
                    // never cut off.
                    let chunk = read.saturating_sub(read_to);
                    read_to = read;
                    if let Some(rate) = f.get(3).and_then(|x| x.parse::<f64>().ok()) {
                        if rate > 0.0 && chunk > 0 {
                            allow_s = ENGINE_SILENCE_S.max(PP_SLACK * (chunk as f64) / rate);
                        }
                    }
                    on_progress(reused + read, total);
                    handle.bus.solo_prompt(reused + read);
                }
                if emitted.is_empty() && !stop_sent {
                    if let Some(next) = self.current_decode_share() {
                        if last_share.is_none_or(|prev| (prev - next).abs() > 1e-6) {
                            if let Ok(mut stdin) = handle.stdin.lock() {
                                let _ = stdin.write_all(format!("BSHARE {next:.3}\n").as_bytes());
                                let _ = stdin.flush();
                            }
                            last_share = Some(next);
                        }
                    }
                }
                // The engine's chunk boundary, and nothing of the read's produced
                // yet: a shorter request waiting makes the read stop here, into the
                // slot `yield_way` claims (server.py's #656). The engine refuses a
                // too-short remainder itself.
                if reserved.is_none() && emitted.is_empty() && !stop_sent {
                    if let Some(s) = yield_way.as_ref().and_then(|f| f()) {
                        if let Ok(mut stdin) = handle.stdin.lock() {
                            let _ = stdin.write_all(format!("BYIELD {s}\n").as_bytes());
                            let _ = stdin.flush();
                        }
                        reserved = Some(s);
                    }
                }
            } else if let Some(rest) = trimmed.strip_prefix("YIELDED ") {
                // <slot> <tokens read>: the engine took the give-way, into the slot it names.
                let f: Vec<&str> = rest.split_whitespace().collect();
                reserved = f.first().and_then(|x| x.parse::<usize>().ok());
                yielded = f.get(1).and_then(|x| x.parse::<usize>().ok());
            } else if let Some(rest) = trimmed.strip_prefix("T ") {
                let lp = pending_lp.take();
                if let Ok(tok_id) = rest.trim().parse::<u32>() {
                    if (self.tok.is_stop_token(tok_id) || req.stop_tokens.contains(&tok_id))
                        && !req.sampling.ignore_eos
                    {
                        stop_tok.get_or_insert(tok_id);
                        if !stop_sent {
                            if let Ok(mut stdin) = handle.stdin.lock() {
                                let _ = stdin.write_all(b"STOP\n");
                                let _ = stdin.flush();
                            }
                            stop_sent = true;
                        }
                    } else if !stop_sent {
                        // serve/server.py's order: the consumer sees the token, the queue-judge
                        // runs after it - an arrival evicts this leg from its next token on.
                        let keep = on_token(tok_id, lp);
                        emitted.push(tok_id);
                        handle.bus.solo_token();
                        if let Ok(mut stdin) = handle.stdin.lock() {
                            if !keep {
                                let _ = stdin.write_all(b"STOP\n");
                                let _ = stdin.flush();
                                stop_sent = true;
                            } else if evict.is_some_and(|p| p()) {
                                let _ = stdin.write_all(b"STOP\n");
                                let _ = stdin.flush();
                                evicted = true;
                                stop_sent = true;
                            }
                        }
                    }
                }
            } else if let Some(rest) = trimmed.strip_prefix("VMS ") {
                // <slot> <ms>: tower cost paid for this request at intake (re-intake
                // pays twice, so this sums); the control queue's copy is slot -1.
                if let Some(ms) = rest
                    .split_whitespace()
                    .nth(1)
                    .and_then(|x| x.parse::<f64>().ok())
                {
                    vms = Some(vms.unwrap_or(0.0) + ms);
                }
                // A third field, where the tower split its own encode, is the picture
                // preparation part of the total: what an encoder fed already-resized
                // pixels would not have paid.  It sums the same way, so hand-off legs
                // add their shares of both.
                if let Some(p) = rest
                    .split_whitespace()
                    .nth(2)
                    .and_then(|x| x.parse::<f64>().ok())
                {
                    vprep = Some(vprep.unwrap_or(0.0) + p);
                }
            } else if let Some(rest) = trimmed.strip_prefix("DONE ") {
                let f: Vec<&str> = rest.split_whitespace().collect();
                if f.len() < 5 {
                    return Err(EngineError::EngineDied(format!(
                        "malformed DONE line: {trimmed}"
                    )));
                }
                let predicted_n = f[0].parse::<usize>().unwrap_or(0);
                let prompt_tokens = f[1].parse::<usize>().unwrap_or(req.prompt_ids.len());
                let prompt_ms = f[2].parse::<f64>().unwrap_or(0.0);
                let predicted_ms = f[3].parse::<f64>().unwrap_or(0.0);
                let finish = f[4].to_string();
                if finish == "nonfinite" {
                    return Err(EngineError::NonFinite(
                        "the engine encountered non-finite logits".to_string(),
                    ));
                }
                let evict_handover =
                    evicted && finish == "cancel" && !cancel.load(Ordering::Relaxed);
                let (draft_accepted, draft_n, done_reused) = if f.len() >= 8 {
                    (
                        Some(f[5].parse::<usize>().unwrap_or(0)),
                        Some(f[6].parse::<usize>().unwrap_or(0)),
                        f[7].parse::<usize>().unwrap_or(reused),
                    )
                } else {
                    (None, None, reused)
                };
                let cache_n = done_reused.min(prompt_tokens);
                let prompt_n = prompt_tokens.saturating_sub(cache_n);
                let timings = EngineTimings {
                    slot: 0,
                    cache_n,
                    prompt_n,
                    prompt_ms,
                    predicted_n,
                    predicted_ms,
                    draft_n,
                    draft_accepted,
                    vision_ms: parse_tail_ms(&f, "vision_ms=").or(vms),
                    vision_prep_ms: parse_tail_ms(&f, "vision_prep_ms=").or(vprep),
                    video_extract_ms: None,
                    truncated: finish == "pool",
                    finish_reason: if stop_sent && finish == "cancel" {
                        if cancel.load(Ordering::Relaxed) {
                            "cancel".to_string()
                        } else {
                            "stop".to_string()
                        }
                    } else {
                        finish.clone()
                    },
                    stop_token_id: stop_tok,
                };
                if let (Some(s), Some(n)) = (reserved, yielded) {
                    return Ok(SoloOutcome::Yielded {
                        reserved: s,
                        read: n,
                        timings,
                    });
                }
                // The engine was asked to stop this read and never answered `YIELDED` -
                // its gate refused the park, or the read ended first - so the reserved
                // slot's claim goes back; nothing was parked in it (#656).
                if let Some(s) = reserved {
                    handle.bus.release_claim(s);
                }
                if evict_handover {
                    return Ok(SoloOutcome::Evicted { emitted, timings });
                }
                return Ok(SoloOutcome::Done(timings));
            } else if let Some(rest) = trimmed.strip_prefix("ERR") {
                // Same as the `DONE` arm: a refused read still owes an un-taken claim back.
                if let Some(s) = reserved {
                    handle.bus.release_claim(s);
                }
                return Err(engine_err_from_text(rest.trim()));
            }
        }
    }

    /// Whether a request can run on a batch slot: the engine has slots, and its features ride
    /// the slot wires. `L` (logprob) lines carry no slot number, so a request that wants them
    /// keeps the control lines to itself - the solo path, correct beside decoding slots because
    /// it holds `proc` for its whole exchange, which blocks every admission behind it.
    fn slot_eligible(&self, req: &GenerateRequest) -> bool {
        self.batch_slots() > 0 && req.sampling.logprobs.is_none()
    }

    /// The handshake of one slot leg: claim a slot, drain, `BGEN`/`BGENI`, read the answer on
    /// the control lines. The caller holds `proc` across it - the handshake IS the engine's
    /// control-line handoff - and by the time this returns the lines are free again, the slot
    /// (if it continued) decoding on its own.
    // Admitting takes the leg's own prompt and budget (`prompt`/`max_new`: a promoted solo
    // leg re-enters with what its first leg left), on top of the bus, sink and callbacks.
    #[allow(clippy::too_many_arguments)]
    fn admit_slot(
        &self,
        bus: &Arc<EngineBus>,
        sink: &StdinSink,
        req: &GenerateRequest,
        prompt: &[u32],
        max_new: usize,
        slot_hint: Option<usize>,
        reserve: &mut dyn FnMut() -> Result<usize, EngineError>,
        yield_way: Option<&dyn Fn() -> bool>,
        cancel: &Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Leg, EngineError> {
        let (keys, frame, csv) = self.gen_body(req, prompt);
        let cmd = |slot: usize| match (&req.embeddings, &req.img_keys) {
            (Some(path), Some(k)) => {
                format!("BGENI {slot} {max_new}{keys} img_keys={k} {path} {csv}")
            }
            (Some(path), None) => {
                format!("BGENI {slot} {max_new}{keys} {path} {csv}")
            }
            _ => format!("BGEN {slot} {max_new}{keys} {csv}"),
        };
        let client = BatchClient {
            bus,
            sink,
            groups: self.batch_groups(),
        };
        let mut stop_tok: Option<u32> = None;
        let is_stop = |t: u32| self.tok.is_stop_token(t) || req.stop_tokens.contains(&t);
        let req_imgs = parse_req_img_keys(req);
        let mut leg = client.admit_with_imgs(
            &cmd,
            frame.as_deref().map(|v| v.as_slice()),
            prompt,
            req_imgs.as_deref(),
            slot_hint,
            reserve,
            yield_way,
            Some(&|| self.current_decode_share()),
            cancel,
            &mut |t, lp| {
                if is_stop(t) && !req.sampling.ignore_eos {
                    stop_tok = Some(t);
                    false // the solo path suppresses the stop token too, and never yields it
                } else {
                    on_token(t, lp)
                }
            },
            on_progress,
        )?;
        leg.stop_token_id = stop_tok;
        Ok(leg)
    }

    #[allow(clippy::too_many_arguments)]
    fn admit_slot_prefill(
        &self,
        bus: &Arc<EngineBus>,
        sink: &StdinSink,
        req: &GenerateRequest,
        prompt: &[u32],
        max_new: usize,
        cancel: &Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Leg, EngineError> {
        // Compute `decode_share=` inside `cmd(slot)` *after* `admit_prefill_with_imgs` marks the
        // slot prefilling on `bus`, so concurrent `BPREFILL` arrivals stamp the queued share
        // (`0.300`) instead of clobbering the engine back to `base_decode_share` (`0.500`).
        let (keys, frame, csv) = self.gen_body_with_share(req, prompt, false);
        let cmd = |slot: usize| {
            let share_kv = self
                .current_decode_share_with(Some(bus))
                .map(|ds| format!(" decode_share={ds:.3}"))
                .unwrap_or_default();
            match (&req.embeddings, &req.img_keys) {
                (Some(path), Some(k)) => {
                    format!("BPREFILL {slot} {max_new}{keys}{share_kv} img_keys={k} {path} {csv}")
                }
                (Some(path), None) => {
                    format!("BPREFILL {slot} {max_new}{keys}{share_kv} {path} {csv}")
                }
                _ => format!("BPREFILL {slot} {max_new}{keys}{share_kv} {csv}"),
            }
        };
        let client = BatchClient {
            bus,
            sink,
            groups: self.batch_groups(),
        };
        let mut stop_tok: Option<u32> = None;
        let is_stop = |t: u32| self.tok.is_stop_token(t) || req.stop_tokens.contains(&t);
        let req_imgs = parse_req_img_keys(req);
        let mut leg = client.admit_prefill_with_imgs(
            &cmd,
            frame.as_deref().map(|v| v.as_slice()),
            prompt,
            req_imgs.as_deref(),
            &mut || self.reserve_slot_no_proc(bus, sink, prompt, req_imgs.as_deref(), cancel),
            Some(&|| self.current_decode_share_with(Some(bus))),
            cancel,
            &mut |t, lp| {
                if is_stop(t) && !req.sampling.ignore_eos {
                    stop_tok = Some(t);
                    false
                } else {
                    on_token(t, lp)
                }
            },
            on_progress,
        )?;
        leg.stop_token_id = stop_tok;
        Ok(leg)
    }

    /// Read the slot's leg to its `BDONE` and assemble the figures. The pump holds neither
    /// `proc` nor the control lines: the next request admits while this one streams.
    #[allow(clippy::too_many_arguments)]
    fn pump_slot(
        &self,
        bus: &Arc<EngineBus>,
        sink: &StdinSink,
        leg: Leg,
        req: &GenerateRequest,
        prompt: &[u32],
        emitted_before: usize,
        pulls: usize,
        pull_immediately: bool,
        cancel: &Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
    ) -> Result<SlotOutcome, EngineError> {
        let client = BatchClient {
            bus,
            sink,
            groups: self.batch_groups(),
        };
        let emitted: Vec<u32> = leg.admission.into_iter().collect();
        let mut stop_tok: Option<u32> = None;
        let is_stop = |t: u32| self.tok.is_stop_token(t) || req.stop_tokens.contains(&t);
        // server.py's `_may_go_solo`: a slot that finds itself alone ends its window and
        // lets the request continue on the solo path, where the MTP drafts run. Not for
        // pictures (the image is re-read into the slot's session), not past
        // SOLO_AGAIN_MAX pulls, not with a short tail of the request unspent, and only
        // while the engine keeps slot sessions cached (`INFO slot_cache=`).
        let slot = leg.slot;
        let pullable = self.parallel_solo.load(Ordering::Relaxed)
            && req.embeddings.is_none()
            && self.slot_cache()
            && pulls < SOLO_AGAIN_MAX;
        let min_left = solo_again_min_left(&self.env);
        let pull_back: PullBack<'_> = if pullable {
            Some(Box::new(move |em: &[u32]| {
                req.max_new_tokens.saturating_sub(emitted_before + em.len()) >= min_left
                    && bus.only_busy_is(slot)
                    && self.solo_arrival_idle()
            }))
        } else {
            None
        };
        let req_imgs = parse_req_img_keys(req);
        let res = client.pump_with_imgs_mode(
            leg.slot,
            prompt,
            req_imgs.as_deref(),
            &emitted,
            cancel,
            &mut |t| {
                if is_stop(t) && !req.sampling.ignore_eos {
                    stop_tok = Some(t);
                    false
                } else {
                    on_token(t, None)
                }
            },
            pull_back.as_deref(),
            pull_immediately,
        )?;
        let mut timings =
            self.slot_timings(&leg, res.produced, res.decode_ms, &res.finish, cancel)?;
        timings.draft_n = res.draft_n;
        timings.draft_accepted = res.draft_accepted;
        timings.stop_token_id = stop_tok;
        // The hand-over reads as one only if the engine ended the window the pull-back
        // asked for: a `cancel` the consumer did not cause, with the request unspent.
        if res.pulled_back
            && res.finish == "cancel"
            && !cancel.load(Ordering::Relaxed)
            && emitted_before + res.emitted.len() < req.max_new_tokens
        {
            return Ok(SlotOutcome::PulledBack {
                emitted: res.emitted,
                timings,
            });
        }
        Ok(SlotOutcome::Done(timings))
    }

    /// A slot leg's figures in the solo path's `EngineTimings` shape: the admission's `DONE`
    /// carries the prompt side (and its own decode time), the `BDONE` the rest. The engine's
    /// `produced` counts the stop token as the solo `DONE` does, and `BDONE` carries no draft
    /// counters, so a slot leg reports none.
    fn slot_timings(
        &self,
        leg: &Leg,
        produced: usize,
        decode_ms: f64,
        finish: &str,
        cancel: &Arc<AtomicBool>,
    ) -> Result<EngineTimings, EngineError> {
        if finish == "nonfinite" {
            return Err(EngineError::NonFinite(
                "the engine encountered non-finite logits".to_string(),
            ));
        }
        let cache_n = leg.done_reused.unwrap_or(leg.reused).min(leg.prompt_n);
        Ok(EngineTimings {
            slot: leg.slot,
            cache_n,
            prompt_n: leg.prompt_n.saturating_sub(cache_n),
            prompt_ms: leg.prompt_ms,
            predicted_n: produced,
            predicted_ms: leg.predicted_ms + decode_ms,
            draft_n: None,
            draft_accepted: None,
            vision_ms: leg.vision_ms,
            vision_prep_ms: leg.vision_prep_ms,
            video_extract_ms: None,
            truncated: finish == "pool",
            finish_reason: if finish == "cancel" || finish == "abort" {
                // The solo distinction: a request the client left reports `cancel`; one that
                // ended on its stop token reports `stop`.
                if cancel.load(Ordering::Relaxed) {
                    "cancel".to_string()
                } else {
                    "stop".to_string()
                }
            } else {
                finish.to_string()
            },
            stop_token_id: leg.stop_token_id,
        })
    }

    /// The resend's outcome: if the engine died again, that death costs no entry in the restart window.
    fn after_resend(&self, slot: &mut Option<SubprocessHandle>, err: Option<&EngineError>) {
        if matches!(err, Some(EngineError::EngineDied(_))) {
            self.crash.lock().unwrap().free_restart = true;
        }
        self.settle_after_error(slot, err);
        if slot.is_some() {
            // the process is alive (a bad reply, not a death): no later crash inherits the pass
            self.crash.lock().unwrap().free_restart = false;
        }
    }

    /// #656's decision for a solo read: give way at the next reported chunk
    /// boundary to a waiting request with at most half this prompt, into the slot
    /// this claims for the part read. The engine refuses a too-short remainder
    /// itself; the leg then simply runs on.
    fn solo_yields_to(
        &self,
        bus: &Arc<EngineBus>,
        sink: &StdinSink,
        req: &GenerateRequest,
        prompt: &[u32],
        yields: usize,
    ) -> Option<usize> {
        if !self.parallel_solo.load(Ordering::Relaxed)
            || req.embeddings.is_some()
            || yields >= YIELDS_MAX
            || !self.waiters.shorter_waiting(prompt.len())
        {
            return None;
        }
        BatchClient {
            bus,
            sink,
            groups: self.batch_groups(),
        }
        .try_pick(prompt)
    }

    /// #656's decision for an admission's read (`admit` asks at each `PP` line;
    /// its own latch keeps the answer a single `BYIELD`).
    fn admit_yields_to(&self, req: &GenerateRequest, prompt_len: usize, yields: usize) -> bool {
        self.parallel_solo.load(Ordering::Relaxed)
            && req.embeddings.is_none()
            && yields < YIELDS_MAX
            && self.waiters.shorter_waiting(prompt_len)
    }

    /// `admit`'s slot claim: an immediate `try_pick` first; with none free, `proc`
    /// hands itself back for the wait - server.py's #1603: a slot can hold a read
    /// that gave way, and it needs the control lines to go on, so waiting for a
    /// slot with them held is a deadlock - and the claim completes before the
    /// lines are retaken.
    fn reserve_slot<'a>(
        &'a self,
        bus: &Arc<EngineBus>,
        sink: &StdinSink,
        prompt: &[u32],
        prompt_imgs: Option<&[u64]>,
        cancel: &AtomicBool,
        slot: &mut Option<ProcGuard<'a>>,
    ) -> Result<usize, EngineError> {
        let picker = BatchClient {
            bus,
            sink,
            groups: self.batch_groups(),
        };
        if let Some(s) = picker.try_pick_imgs_for(None, prompt, prompt_imgs) {
            return Ok(s);
        }
        std::mem::drop(slot.take());
        let _pause = PauseBusyGuard::new(&self.busy);
        let mut waiter = bus.register_slot_wait();
        let s = loop {
            if let Some(s) = picker.try_pick_imgs_for(Some(waiter.id()), prompt, prompt_imgs) {
                waiter.disarm();
                break s;
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(EngineError::Cancelled);
            }
            bus.wait_slot_for(waiter.id(), crate::batch::CLAIM_WAIT);
        };
        match self.lock_proc(cancel) {
            Ok(g) => {
                *slot = Some(g);
                Ok(s)
            }
            Err(e) => {
                bus.release_claim(s);
                Err(e)
            }
        }
    }

    fn reserve_slot_no_proc(
        &self,
        bus: &Arc<EngineBus>,
        sink: &StdinSink,
        prompt: &[u32],
        prompt_imgs: Option<&[u64]>,
        cancel: &AtomicBool,
    ) -> Result<usize, EngineError> {
        let picker = BatchClient {
            bus,
            sink,
            groups: self.batch_groups(),
        };
        if let Some(s) = picker.try_pick_imgs_for(None, prompt, prompt_imgs) {
            return Ok(s);
        }
        let _pause = PauseBusyGuard::new(&self.busy);
        let mut waiter = bus.register_slot_wait();
        loop {
            if let Some(s) = picker.try_pick_imgs_for(Some(waiter.id()), prompt, prompt_imgs) {
                waiter.disarm();
                return Ok(s);
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(EngineError::Cancelled);
            }
            bus.wait_slot_for(waiter.id(), crate::batch::CLAIM_WAIT);
        }
    }

    /// A request failed with `EngineDied`: the engine usually just exited, but its stdout closes a moment before it
    /// can be waited for. Wait briefly, so the crash is recorded now and the next request restarts it.
    fn settle_after_error(&self, slot: &mut Option<SubprocessHandle>, err: Option<&EngineError>) {
        if !matches!(err, Some(EngineError::EngineDied(_))) {
            return;
        }
        let limit = if self.dying() || never_reached_engine(err) {
            EXIT_WAIT
        } else {
            Duration::from_secs(2)
        };
        self.wait_for_exit(slot, limit);
        self.reap_if_crashed(slot);
    }

    fn generate_with_logprobs_once(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        // Arrivals queue in the open, where a running solo leg can see them and give way.
        let _ticket = self.waiters.register(req.prompt_ids.len());
        let mut slot = Some(self.lock_proc(&cancel)?);
        drop(_ticket);
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        if !self.slot_eligible(req) {
            let outcome = self.generate_solo(
                slot.as_mut().unwrap(),
                req,
                &cancel,
                on_token,
                on_progress,
                None,
            )?;
            return match outcome {
                SoloOutcome::Done(t) => Ok(t),
                // No give-way predicate is wired here: neither hand-over can end a leg.
                SoloOutcome::Evicted { timings, .. } => Ok(timings),
                SoloOutcome::Yielded { timings, .. } => Ok(timings),
            };
        }
        // The handshake runs with `proc` held (the control lines are the engine's handoff); the
        // pump then runs without it, which is the whole point of the slot: the next request
        // admits while this one decodes.
        let mut bus;
        let mut sink;
        {
            let handle = self.running(slot.as_mut().unwrap())?;
            bus = handle.bus.clone();
            sink = StdinSink(handle.stdin.clone());
        }
        let solo_first_max = std::env::var("TALUS_SOLO_FIRST_MAX_TOKENS")
            .ok()
            .or_else(|| {
                self.env
                    .iter()
                    .rev()
                    .find(|(k, _)| k == "TALUS_SOLO_FIRST_MAX_TOKENS")
                    .map(|(_, v)| v.clone())
            })
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1024);
        let go_solo_first = self.parallel_solo.load(Ordering::Relaxed)
            && req.max_new_tokens > 1
            && req.prompt_ids.len() < solo_first_max
            && req.embeddings.is_none()
            && bus.slots_idle()
            && self.solo_arrival_idle();
        let use_slot_prefill = self.slot_prefill()
            && !go_solo_first
            && (req.embeddings.is_none() || self.slot_prefill_vision())
            && req.sampling.json_schema.is_none();
        if use_slot_prefill {
            drop(slot.take());
        }
        // serve/server.py's hand-overs. A request that finds the engine to itself
        // (every slot free, nobody waiting) takes the solo path - the fastest stream, no
        // batch window to pay for - and an arrival's very queueing evicts it into a slot
        // (its STOP goes out at the next token, and the leg continues as a BGEN of the
        // prompt plus what it produced). A slot leg that finds itself alone in turn ends
        // its window and pulls back to the solo path, where the MTP drafts live
        // (`_may_go_solo`). And a read that has yet to produce a token, asked by a
        // waiting request with at most half its prompt, stops at a chunk boundary into
        // a slot and goes on from there (#656's `BYIELD`). Each hand-over keeps the
        // consumer's stream whole; the generation legs ride back as one exchange
        // through #1869's carry rule, the give-way legs through the engine's own
        // resume of its read.
        let orig_prompt_len = req.prompt_ids.len();
        let mut reused_at_start: Option<usize> = None;
        let mut yield_prompt_ms = 0.0f64;
        let mut carry: Vec<EngineTimings> = Vec::new();
        let mut emitted_total = 0usize;
        let mut pulls = 0usize;
        let mut yields = 0usize; // #656: how often this request's read has given way
        let mut slot_hint: Option<usize> = None; // the slot a parked read waits in
        let mut prompt = req.prompt_ids.clone();
        let composed = |legs: &[EngineTimings], t: Result<EngineTimings, EngineError>| match t {
            Ok(last) if !legs.is_empty() => Ok(compose_legs_all(legs, last)),
            t => t,
        };
        loop {
            let left = req.max_new_tokens.saturating_sub(emitted_total);
            // A continuation leg (pulled back from a slot or resumed after BYIELD) must always
            // reuse its own slot/main KV prefix even when the outer request asked for cache_prompt=false;
            // otherwise the solo pull-back discards the slot's entire prefill and re-prefills from scratch.
            let cont_req: Option<GenerateRequest>;
            let leg_req: &GenerateRequest =
                if (pulls > 0 || yields > 0) && !req.sampling.cache_prompt {
                    let mut r = req.clone();
                    r.sampling.cache_prompt = true;
                    cont_req = Some(r);
                    cont_req.as_ref().unwrap()
                } else {
                    req
                };
            if slot.is_some()
                && self.parallel_solo.load(Ordering::Relaxed)
                && left > 1
                && slot_hint.is_none()
                && bus.slots_idle()
                && self.solo_arrival_idle()
            {
                let evict = || !self.solo_arrival_idle();
                let outcome = {
                    let handle = self.running(slot.as_mut().unwrap())?;
                    self.generate_on(
                        handle,
                        leg_req,
                        &prompt,
                        left,
                        cancel.clone(),
                        on_token,
                        on_progress,
                        Some(&evict),
                        Some(&|| self.solo_yields_to(&bus, &sink, leg_req, &prompt, yields)),
                        crate::batch::YIELD_POLL,
                    )
                };
                let outcome = match outcome {
                    Err(e) if never_reached_engine(Some(&e)) => {
                        self.settle_after_error(slot.as_mut().unwrap(), Some(&e));
                        let handle = self.running(slot.as_mut().unwrap())?;
                        self.generate_on(
                            handle,
                            leg_req,
                            &prompt,
                            left,
                            cancel.clone(),
                            on_token,
                            on_progress,
                            Some(&evict),
                            Some(&|| self.solo_yields_to(&bus, &sink, leg_req, &prompt, yields)),
                            crate::batch::YIELD_POLL,
                        )
                    }
                    other => other,
                };
                match outcome {
                    Ok(SoloOutcome::Done(t)) => {
                        return composed(
                            &carry,
                            Ok(finalize_prompt_timings(
                                t,
                                orig_prompt_len,
                                &mut reused_at_start,
                                &mut yield_prompt_ms,
                            )),
                        );
                    }
                    Ok(SoloOutcome::Yielded {
                        reserved,
                        read,
                        mut timings,
                    }) => {
                        eprintln!(
                            "[talus-server] solo read gave way at token {read} of {} into slot {reserved}",
                            prompt.len()
                        );
                        yields += 1;
                        if reused_at_start.is_none() {
                            reused_at_start = Some(timings.cache_n.min(orig_prompt_len));
                        }
                        yield_prompt_ms += timings.prompt_ms;
                        if cancel.load(Ordering::Relaxed) {
                            // Leaving: the parked slot goes back holding what the
                            // engine read, and the leg's own figures are all anyone
                            // has of the exchange.
                            bus.release_done(reserved, held_prefix(&prompt, read));
                            timings.prompt_ms = yield_prompt_ms;
                            let cache_n = reused_at_start.unwrap_or(timings.cache_n);
                            timings.cache_n = cache_n;
                            timings.prompt_n = read.saturating_sub(cache_n);
                            return composed(&carry, Ok(timings));
                        }
                        // serve/server.py's re-take after a give-way: the lines go
                        // back for the wait, and the request rejoins behind those
                        // already queued - the shorter ones it yielded to admit
                        // first - before the read goes on in its slot.
                        std::mem::drop(slot.take());
                        let _pause = PauseBusyGuard::new(&self.busy);
                        let _t =
                            re_take_turn(&self.waiters, &self.admit_epoch, &cancel, prompt.len());
                        slot = match self.lock_proc(&cancel) {
                            Ok(g) => Some(g),
                            Err(e) => {
                                bus.release_done(reserved, held_prefix(&prompt, read));
                                return Err(e);
                            }
                        };
                        drop(_t);
                        slot_hint = Some(reserved);
                    }
                    Ok(SoloOutcome::Evicted { emitted, timings }) => {
                        let mut t = finalize_prompt_timings(
                            timings,
                            orig_prompt_len,
                            &mut reused_at_start,
                            &mut yield_prompt_ms,
                        );
                        // Python's checks before a promotion: the consumer left, or the
                        // exchange ended on its own along with (or before) the hand-over.
                        if cancel.load(Ordering::Relaxed) {
                            return composed(&carry, Ok(t));
                        }
                        let spent = emitted.len();
                        if left.saturating_sub(spent) == 0 {
                            t.finish_reason = "length".to_string();
                            return composed(&carry, Ok(t));
                        }
                        carry.push(t);
                        emitted_total += spent;
                        prompt.extend(emitted);
                    }
                    Err(e) => {
                        self.settle_after_error(slot.as_mut().unwrap(), Some(&e));
                        return Err(e);
                    }
                }
                // The promoted leg continues into a slot with `proc` still held: Python
                // likewise keeps the control lines across the promotion's admission.
            }
            // A leg's own budget: the engine stops a slot at its line's `max_new`, so each
            // admission gets what the earlier legs left (serve/server.py's `left`).
            let max_new = req.max_new_tokens.saturating_sub(emitted_total);
            let leg = if slot.is_none() {
                let mut res = self.admit_slot_prefill(
                    &bus,
                    &sink,
                    req,
                    &prompt,
                    max_new,
                    &cancel,
                    on_token,
                    on_progress,
                );
                if never_reached_engine(res.as_ref().err()) {
                    let _pause = PauseBusyGuard::new(&self.busy);
                    let mut guard = self.lock_proc(&cancel)?;
                    drop(_pause);
                    self.settle_after_error(&mut guard, res.as_ref().err());
                    let handle = self.running(&mut guard)?;
                    bus = handle.bus.clone();
                    sink = StdinSink(handle.stdin.clone());
                    drop(guard);
                    res = self.admit_slot_prefill(
                        &bus,
                        &sink,
                        req,
                        &prompt,
                        max_new,
                        &cancel,
                        on_token,
                        on_progress,
                    );
                    let mut guard = self.proc.lock().unwrap();
                    self.after_resend(&mut guard, res.as_ref().err());
                }
                match res {
                    Ok(leg) => leg,
                    Err(e) => {
                        if matches!(e, EngineError::EngineDied(_)) {
                            let mut guard = self.proc.lock().unwrap();
                            self.settle_after_error(&mut guard, Some(&e));
                        }
                        return Err(e);
                    }
                }
            } else {
                let req_imgs = parse_req_img_keys(req);
                let mut res = self.admit_slot(
                    &bus,
                    &sink,
                    req,
                    &prompt,
                    max_new,
                    slot_hint.take(),
                    &mut || {
                        self.reserve_slot(
                            &bus,
                            &sink,
                            &prompt,
                            req_imgs.as_deref(),
                            &cancel,
                            &mut slot,
                        )
                    },
                    Some(&|| self.admit_yields_to(req, prompt.len(), yields)),
                    &cancel,
                    on_token,
                    on_progress,
                );
                if never_reached_engine(res.as_ref().err()) {
                    let handle = self.running(slot.as_mut().unwrap())?;
                    bus = handle.bus.clone();
                    sink = StdinSink(handle.stdin.clone());
                    res = self.admit_slot(
                        &bus,
                        &sink,
                        req,
                        &prompt,
                        max_new,
                        None,
                        &mut || {
                            self.reserve_slot(
                                &bus,
                                &sink,
                                &prompt,
                                req_imgs.as_deref(),
                                &cancel,
                                &mut slot,
                            )
                        },
                        Some(&|| self.admit_yields_to(req, prompt.len(), yields)),
                        &cancel,
                        on_token,
                        on_progress,
                    );
                    self.after_resend(slot.as_mut().unwrap(), res.as_ref().err());
                }
                match res {
                    Ok(leg) => leg,
                    Err(e) => {
                        self.settle_after_error(slot.as_mut().unwrap(), Some(&e));
                        return Err(e);
                    }
                }
            };
            if let Some(read) = leg.yielded {
                eprintln!(
                    "[talus-server] admission gave way at token {read} of {} into slot {}",
                    prompt.len(),
                    leg.slot
                );
                // The admission stopped its read into the slot it was building; the
                // claim rides over, and the request re-takes the lines behind the
                // shorter ones it yielded to - the same re-take as the solo leg's.
                yields += 1;
                let leg_reused = leg.done_reused.unwrap_or(leg.reused).min(orig_prompt_len);
                if reused_at_start.is_none() {
                    reused_at_start = Some(leg_reused);
                }
                yield_prompt_ms += leg.prompt_ms;
                if cancel.load(Ordering::Relaxed) {
                    // admit settled the parked slot on its way out.
                    let produced = leg.admission.into_iter().count();
                    let mut t = self.slot_timings(&leg, produced, 0.0, "cancel", &cancel)?;
                    t.prompt_ms = yield_prompt_ms;
                    let cache_n = reused_at_start.unwrap_or(t.cache_n);
                    t.cache_n = cache_n;
                    t.prompt_n = read.saturating_sub(cache_n);
                    return composed(&carry, Ok(t));
                }
                std::mem::drop(slot.take());
                let _pause = PauseBusyGuard::new(&self.busy);
                let _t = re_take_turn(&self.waiters, &self.admit_epoch, &cancel, prompt.len());
                slot = match self.lock_proc(&cancel) {
                    Ok(g) => Some(g),
                    Err(e) => {
                        bus.release_done(leg.slot, held_prefix(&prompt, read));
                        return Err(e);
                    }
                };
                drop(_t);
                slot_hint = Some(leg.slot);
                continue;
            }
            if leg.cancelled {
                let produced = leg.admission.into_iter().count();
                return composed(
                    &carry,
                    self.slot_timings(
                        &leg,
                        produced,
                        0.0,
                        if cancel.load(Ordering::Relaxed) {
                            "cancel"
                        } else {
                            "stop"
                        },
                        &cancel,
                    )
                    .map(|t| {
                        finalize_prompt_timings(
                            t,
                            orig_prompt_len,
                            &mut reused_at_start,
                            &mut yield_prompt_ms,
                        )
                    }),
                );
            }
            if !leg.cont {
                let produced = leg.admission.into_iter().count();
                let finish = leg.finish.clone();
                return composed(
                    &carry,
                    self.slot_timings(&leg, produced, 0.0, &finish, &cancel)
                        .map(|t| {
                            finalize_prompt_timings(
                                t,
                                orig_prompt_len,
                                &mut reused_at_start,
                                &mut yield_prompt_ms,
                            )
                        }),
                );
            }
            // Let the engine go: the pump reads only the slot's routed lines. (The
            // guard's drop releases `proc` right here - the next request admits
            // while this one streams.)
            let leg_slot = leg.slot;
            drop(slot.take());
            let res = self.pump_slot(
                &bus,
                &sink,
                leg,
                req,
                &prompt,
                emitted_total,
                pulls,
                use_slot_prefill,
                &cancel,
                on_token,
            );
            let res = match res {
                Ok(SlotOutcome::PulledBack { emitted, timings }) => {
                    eprintln!(
                        "[talus-server] slot {} pulled back to the solo path after {} tokens",
                        leg_slot,
                        emitted.len()
                    );
                    // The leg came back for the solo path's drafts. Re-run the policy
                    // above, which alone decides whether the solo path is still free - as
                    // Python's outer loop does on the pull-back's `break`.
                    carry.push(finalize_prompt_timings(
                        timings,
                        orig_prompt_len,
                        &mut reused_at_start,
                        &mut yield_prompt_ms,
                    ));
                    emitted_total += emitted.len();
                    prompt.extend(emitted);
                    pulls += 1;
                    let _pause = PauseBusyGuard::new(&self.busy);
                    slot = Some(self.lock_proc(&cancel)?);
                    drop(_pause);
                    continue;
                }
                other => composed(
                    &carry,
                    other.map(|o| {
                        finalize_prompt_timings(
                            match o {
                                SlotOutcome::Done(t) => t,
                                // Unreachable without the hand-over above; the types still allow it.
                                SlotOutcome::PulledBack { timings, .. } => timings,
                            },
                            orig_prompt_len,
                            &mut reused_at_start,
                            &mut yield_prompt_ms,
                        )
                    }),
                ),
            };
            if matches!(res.as_ref().err(), Some(EngineError::EngineDied(_))) {
                let mut slot = self.proc.lock().unwrap();
                self.settle_after_error(&mut slot, res.as_ref().err());
            }
            return res;
        }
    }
}

impl Engine for StdioSubprocessEngine {
    fn max_context(&self) -> usize {
        self.max_context
    }

    fn total_slots(&self) -> usize {
        self.batch_slots().max(1)
    }

    fn kv_pool(&self) -> Option<KvPoolMetrics> {
        self.pool.lock().unwrap().clone()
    }

    fn vision_rowcache(&self) -> Option<VisionRowReport> {
        self.vision.lock().unwrap().clone()
    }

    fn mem_report(&self) -> Option<MemReport> {
        self.mem.lock().unwrap().clone()
    }

    fn reported_footprint_mib(&self) -> Option<u64> {
        // The live MEM line's `fp_mib=` outranks the one-shot INFO snapshot: as KV, parking and
        // expert paging move under load the startup figure freezes while the buckets grow, and
        // a stale summary would let them exceed it. The INFO snapshot remains the fallback for
        // engines whose live reporter has not fired yet (or that never grew anything).
        if let Some(fp) = self
            .mem
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|m| m.fields.get("fp_mib"))
        {
            return Some(*fp);
        }
        let c = self.crash.lock().unwrap();
        c.effective_footprint_mib()
    }

    fn slots_telemetry(&self) -> Vec<SlotTelemetry> {
        // The bus is read from `live_bus`, never through `proc`: a solo leg
        // holds `proc` for its whole run, and `/slots` must answer while it
        // does - that is exactly when the leg's own cell has something to say.
        let bus = self.live_bus.lock().unwrap();
        match bus.as_ref() {
            Some(bus) => bus.slot_live_telemetry(),
            None => Vec::new(),
        }
    }

    fn shutdown(&self) {
        // engines that ignore QUIT while idle (GLM was seen to) are killed after a short grace; the GPU driver frees
        // their memory either way
        self.quit_and_wait(Duration::from_secs(15));
    }

    fn build_version(&self) -> Option<&str> {
        self.build_version.as_deref()
    }

    fn pid(&self) -> Option<u32> {
        Some(self.pid.load(Ordering::SeqCst)).filter(|&p| p != 0)
    }

    fn is_loaded(&self) -> bool {
        self.pid.load(Ordering::SeqCst) != 0
    }

    /// Start the engine if it is not running. Also the manual override after the crash-loop cap: it clears the
    /// "down" state and the restart window.
    fn load(&self) -> Result<(), EngineError> {
        let mut slot = self.proc.lock().unwrap();
        {
            let mut c = self.crash.lock().unwrap();
            c.min_avail_mib = None;
            c.pressure_wait_last_log = None;
            if c.down.take().is_some() {
                eprintln!(
                    "[talus-server] engine was down after a crash loop; POST /load starts it again"
                );
                c.restarts.clear();
                c.pending_restart = false;
            }
        }
        self.running(&mut slot).map(|_| ())
    }

    fn supervise(&self) {
        // a request or an unload holds the lock: it deals with a crash itself
        let Ok(mut slot) = self.proc.try_lock() else {
            return;
        };
        self.reap_if_crashed(&mut slot);
        let due = {
            let mut c = self.crash.lock().unwrap();
            if c.stopped {
                false
            } else {
                if c.down.is_some() {
                    if let Some(need) = c.min_avail_mib {
                        let cooled = c
                            .crashed_at
                            .is_none_or(|t| t.elapsed() >= RESTART_BACKOFF[2]);
                        if cooled {
                            if let Some(avail) = host_mem_available_mib() {
                                if avail >= need {
                                    eprintln!(
                                        "[talus-server] host MemAvailable recovered to {avail} MiB (>= {need} MiB); clearing memory-pressure down state to restart"
                                    );
                                    c.down = None;
                                    c.restarts.clear();
                                    c.pending_restart = true;
                                    c.pressure_wait_last_log = None;
                                } else if c.should_log_pressure_wait(avail) {
                                    eprintln!(
                                        "[talus-server] engine down after crash loop; waiting for MemAvailable >= {need} MiB to auto-restart (now {avail} MiB)"
                                    );
                                }
                            }
                        }
                    }
                }
                if !c.pending_restart || c.down.is_some() {
                    false
                } else if let Some(need) = c.min_avail_mib {
                    if let Some(avail) = host_mem_available_mib().filter(|&a| a < need) {
                        if c.should_log_pressure_wait(avail) {
                            eprintln!(
                                "[talus-server] waiting for MemAvailable >= {need} MiB before restarting after memory-pressure exit (now {avail} MiB)"
                            );
                        }
                        false
                    } else {
                        c.crashed_at
                            .is_none_or(|t| t.elapsed() >= c.restart_delay())
                    }
                } else {
                    c.crashed_at
                        .is_none_or(|t| t.elapsed() >= c.restart_delay())
                }
            }
        };
        if due {
            if let Err(e) = self.running(&mut slot) {
                eprintln!("[talus-server] engine not restarted: {e}");
            }
        }
    }

    fn health(&self) -> EngineHealth {
        // notice a crash while idle (the lock is free then); a busy engine is alive
        if let Ok(mut slot) = self.proc.try_lock() {
            self.reap_if_crashed(&mut slot);
        }
        let dying = self.dying();
        let c = self.crash.lock().unwrap();
        EngineHealth {
            crashes: c.crashes,
            restarts: c.restarts_total,
            down: c.down.clone(),
            last_crash: c.last_crash.clone(),
            restart_pending: (c.pending_restart || dying) && c.down.is_none(),
            restarting: c.restarting,
        }
    }

    fn in_flight(&self) -> Option<usize> {
        Some(self.busy.load(Ordering::SeqCst))
    }

    fn set_gen_in_flight(&self, counter: Arc<AtomicUsize>) {
        let _ = self.gen_in_flight.set(counter);
    }

    /// Stop the engine process (QUIT, then a kill after a grace period) and wait for it, so its GPU memory is free.
    /// Waits for a running request (it holds the process lock). The next request or `load` starts it again.
    fn unload(&self) -> Result<(), EngineError> {
        let mut slot = self.proc.lock().unwrap();
        self.reap_if_crashed(&mut slot);
        // a deliberate unload: no automatic restart is owed
        {
            let mut c = self.crash.lock().unwrap();
            c.pending_restart = false;
            c.free_restart = false;
        }
        if let Some(mut handle) = slot.take() {
            *self.stdin_cancel.lock().unwrap() = None;
            self.pid.store(0, Ordering::SeqCst);
            *self.pool.lock().unwrap() = None;
            stop_process(&mut handle, Duration::from_secs(15));
        }
        Ok(())
    }

    fn supports_lifecycle(&self) -> bool {
        true
    }

    fn info_value(&self, key: &str) -> Option<String> {
        self.info.read().unwrap().get(key).cloned()
    }

    fn supports_json_schema(&self) -> bool {
        self.info
            .read()
            .unwrap()
            .get("grammar")
            .is_some_and(|v| v.split(',').any(|g| g == "json_schema"))
    }

    fn evict_cache(&self) -> Result<bool, EngineError> {
        if !self.supports_cache_evict() {
            return Err(EngineError::Unsupported(
                "this engine does not advertise cache_evict=1".to_string(),
            ));
        }
        let mut slot = match self.proc.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::WouldBlock) => return Ok(false),
            Err(std::sync::TryLockError::Poisoned(_)) => self.proc.lock().unwrap(),
        };
        // Unlike generation, EVICT must never start an unloaded engine.
        let handle = self.running_existing(&mut slot)?;
        // Solo engines (nslots == 0) share the ctl queue with generation, so refuse while busy.
        // Batched engines route generation on per-slot queues; EVICT is safe while slots are active.
        let is_solo = handle.bus.inner.lock().unwrap().nslots == 0;
        if self.busy.load(Ordering::SeqCst) != 0 && is_solo {
            return Ok(false);
        }
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        handle.bus.drain_ctl();
        {
            let mut stdin = handle.stdin.lock().unwrap();
            stdin
                .write_all(b"EVICT\n")
                .and_then(|_| stdin.flush())
                .map_err(|e| EngineError::EngineDied(format!("EVICT write failed: {e}")))?;
        }
        let result = loop {
            match handle.bus.recv_ctl(Some(Duration::from_secs(30))) {
                Ok(BusLine::Line(line)) => {
                    let trimmed = line.trim();
                    let word = trimmed.split_whitespace().next().unwrap_or("");
                    match word {
                        "EVICTED" => break Ok(true),
                        "EVICT_BUSY" => break Ok(false),
                        "EVICT_UNSUPPORTED" => {
                            break Err(EngineError::Unsupported(
                                "this engine does not support on-demand cache eviction".to_string(),
                            ));
                        }
                        "ERR" => {
                            let why = trimmed.strip_prefix("ERR").unwrap_or("").trim();
                            break Err(EngineError::EngineDied(format!("EVICT failed: {why}")));
                        }
                        // MEM/VROW/POOL are routed separately; ignore unrelated control chatter.
                        _ => {}
                    }
                }
                Ok(BusLine::TimedOut) => {
                    break Err(EngineError::EngineDied(
                        "timed out waiting for EVICTED".to_string(),
                    ));
                }
                Ok(BusLine::Ended) => {
                    break Err(EngineError::EngineDied(
                        "engine exited during EVICT".to_string(),
                    ));
                }
                Err(e) => break Err(e),
            }
        };
        self.settle_after_error(&mut slot, result.as_ref().err());
        result
    }

    fn shrink_cache(&self, target_bytes: u64, classes: &str) -> Result<u64, EngineError> {
        // Cooperative shrink must never block on engine boot or wake an unloaded engine.
        let mut slot = match self.proc.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::WouldBlock) => return Ok(0),
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        };
        let handle = match self.running_existing(&mut slot) {
            Ok(h) => h,
            Err(_) => return Ok(0),
        };
        let is_solo = handle.bus.inner.lock().unwrap().nslots == 0;
        if self.busy.load(Ordering::SeqCst) != 0 && is_solo {
            return Ok(0);
        }
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        handle.bus.drain_ctl();
        {
            let mut stdin = handle.stdin.lock().unwrap();
            let line = if classes.trim().is_empty() {
                format!("SHRINK {target_bytes}\n")
            } else {
                format!("SHRINK {target_bytes} {}\n", classes.trim())
            };
            stdin
                .write_all(line.as_bytes())
                .and_then(|_| stdin.flush())
                .map_err(|e| EngineError::EngineDied(format!("SHRINK write failed: {e}")))?;
        }
        let deadline = Instant::now() + Duration::from_millis(2000);
        loop {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                return Ok(0);
            };
            match handle.bus.recv_ctl(Some(rem)) {
                Ok(BusLine::Line(line)) => {
                    let trimmed = line.trim();
                    let mut it = trimmed.split_whitespace();
                    match it.next().unwrap_or("") {
                        "SHRUNK" => {
                            let freed = it.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                            return Ok(freed);
                        }
                        "ERR" | "SERR" => return Ok(0),
                        _ => {}
                    }
                }
                Ok(BusLine::TimedOut) | Ok(BusLine::Ended) => return Ok(0),
                Err(_) => return Ok(0),
            }
        }
    }

    fn generate(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        self.generate_with_logprobs(req, cancel, &mut |t, _| on_token(t), on_progress)
    }

    fn supports_logprobs(&self) -> bool {
        self.info
            .read()
            .unwrap()
            .get("logprobs")
            .map(|v| v == "1")
            .unwrap_or(false)
    }

    fn supports_score(&self) -> bool {
        self.info
            .read()
            .unwrap()
            .get("score")
            .map(|v| v == "1")
            .unwrap_or(false)
    }

    fn score(&self, req: &ScoreRequest) -> Result<ScoreResult, EngineError> {
        if !self.supports_score() {
            return Err(EngineError::Unsupported(
                "scoring not supported by this engine".to_string(),
            ));
        }
        let mut slot = self.proc.lock().unwrap();
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        let handle = self.running(&mut slot)?;
        let mut res = Self::score_on(handle, req);
        self.settle_after_error(&mut slot, res.as_ref().err());
        if never_reached_engine(res.as_ref().err()) {
            let handle = self.running(&mut slot)?;
            res = Self::score_on(handle, req);
            self.after_resend(&mut slot, res.as_ref().err());
        }
        res
    }

    fn decide(&self, hdr_json: &str, bin: &[u8]) -> Result<String, EngineError> {
        if !self.supports_decision() {
            return Err(EngineError::Unsupported(
                "decision inference not supported by this engine".to_string(),
            ));
        }
        let mut slot = self.proc.lock().unwrap();
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        let handle = self.running(&mut slot)?;
        let mut res = Self::decide_on(handle, hdr_json, bin);
        self.settle_after_error(&mut slot, res.as_ref().err());
        if never_reached_engine(res.as_ref().err()) {
            let handle = self.running(&mut slot)?;
            res = Self::decide_on(handle, hdr_json, bin);
            self.after_resend(&mut slot, res.as_ref().err());
        }
        res
    }

    fn generate_with_logprobs(
        &self,
        req: &GenerateRequest,
        cancel: Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<EngineTimings, EngineError> {
        // #879: when the engine hits non-finite logits before emitting any token, it has
        // already armed `nan_flush` to drop its cached KV/recurrent state and read the next
        // prompt from token 0. Retry once transparently (matching serve/server.py).
        let mut emitted_any = false;
        let res = self.generate_with_logprobs_once(
            req,
            cancel.clone(),
            &mut |tok, lp| {
                emitted_any = true;
                on_token(tok, lp)
            },
            on_progress,
        );
        match res {
            Err(EngineError::NonFinite(_)) if !emitted_any && !cancel.load(Ordering::Relaxed) => {
                eprintln!(
                    "[talus-server] the engine's logits became non-finite before the first token (#879); it dropped its cached state: sending the request again once"
                );
                let retry = self.generate_with_logprobs_once(req, cancel, on_token, on_progress);
                if matches!(retry, Err(EngineError::NonFinite(_))) {
                    eprintln!(
                        "[talus-server] the engine's logits became non-finite again on the retry (#879): the request ends with an error"
                    );
                }
                retry
            }
            other => other,
        }
    }

    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.tok.encode(text, parse_special)
    }

    fn detokenize(&self, ids: &[u32]) -> String {
        self.tok.decode(ids)
    }

    fn cancel(&self) {
        let stdin = self.stdin_cancel.lock().ok().and_then(|s| s.clone());
        if let Some(stdin) = stdin {
            if let Ok(mut stdin) = stdin.lock() {
                let _ = stdin.write_all(b"STOP\n");
                let _ = stdin.flush();
            }
        }
    }

    fn save_slot(&self, _slot_id: usize, path: &Path) -> Result<(usize, usize, f64), EngineError> {
        if self.batch_slots() > 0 {
            return Err(EngineError::Unsupported(
                "slot save/restore is not available with parallel requests (--batch)".to_string(),
            ));
        }
        let mut slot = self.proc.lock().unwrap();
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        let handle = self.running(&mut slot)?;
        let cmd = format!("SAVE {}\n", path.display());
        {
            let mut stdin = handle.stdin.lock().unwrap();
            stdin
                .write_all(cmd.as_bytes())
                .and_then(|_| stdin.flush())
                .map_err(|e| EngineError::EngineDied(format!("SAVE write failed: {e}")))?;
        }
        let (n, bytes, ms) = read_session_reply_on(&mut || handle.bus.recv(), "SAVE", "SAVED")?;
        let written = bytes.unwrap_or_else(|| {
            std::fs::metadata(path)
                .map(|m| m.len() as usize)
                .unwrap_or(0)
        });
        Ok((n, written, ms.unwrap_or(1.0)))
    }

    fn restore_slot(
        &self,
        _slot_id: usize,
        path: &Path,
    ) -> Result<(usize, usize, f64), EngineError> {
        if self.batch_slots() > 0 {
            return Err(EngineError::Unsupported(
                "slot save/restore is not available with parallel requests (--batch)".to_string(),
            ));
        }
        let mut slot = self.proc.lock().unwrap();
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        let handle = self.running(&mut slot)?;
        let cmd = format!("RESTORE {}\n", path.display());
        {
            let mut stdin = handle.stdin.lock().unwrap();
            stdin
                .write_all(cmd.as_bytes())
                .and_then(|_| stdin.flush())
                .map_err(|e| EngineError::EngineDied(format!("RESTORE write failed: {e}")))?;
        }
        let (n, bytes, ms) =
            read_session_reply_on(&mut || handle.bus.recv(), "RESTORE", "RESTORED")?;
        let read_bytes = bytes.unwrap_or_else(|| {
            std::fs::metadata(path)
                .map(|m| m.len() as usize)
                .unwrap_or(0)
        });
        Ok((n, read_bytes, ms.unwrap_or(1.0)))
    }

    fn erase_slot(&self, _slot_id: usize) -> Result<usize, EngineError> {
        if self.batch_slots() > 0 {
            // Batched: the control lines are the bus's; drain first so our CLEARED is ours.
            let mut slot = self.proc.lock().unwrap();
            let handle = self.running(&mut slot)?;
            handle.bus.drain_ctl();
            {
                let mut stdin = handle.stdin.lock().unwrap();
                stdin
                    .write_all(b"CLEAR\n")
                    .and_then(|_| stdin.flush())
                    .map_err(|e| EngineError::EngineDied(format!("CLEAR write failed: {e}")))?;
            }
            let line = match handle.bus.recv_ctl(Some(Duration::from_secs(30)))? {
                BusLine::Line(l) => l,
                _ => return Ok(0),
            };
            return Ok(line
                .trim()
                .strip_prefix("CLEARED")
                .and_then(|r| r.trim().parse::<usize>().ok())
                .unwrap_or(0));
        }
        let mut slot = self.proc.lock().unwrap();
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        let handle = self.running(&mut slot)?;
        {
            let mut stdin = handle.stdin.lock().unwrap();
            stdin
                .write_all(b"CLEAR\n")
                .and_then(|_| stdin.flush())
                .map_err(|e| EngineError::EngineDied(format!("CLEAR write failed: {e}")))?;
        }
        // an unanswered CLEAR (EOF, or a word we do not know) reads as zero cleared, as the inline read did
        match handle.bus.recv()? {
            Some(line) => {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix("CLEARED") {
                    Ok(rest.trim().parse::<usize>().unwrap_or(0))
                } else {
                    Ok(0)
                }
            }
            None => Ok(0),
        }
    }

    fn vgeom(&self) -> Result<(i64, i64, i64), EngineError> {
        let mut slot = self.proc.lock().unwrap();
        self.busy.fetch_add(1, Ordering::SeqCst);
        let _busy = BusyGuard(&self.busy);
        let handle = self.running(&mut slot)?;
        {
            let mut stdin = handle.stdin.lock().unwrap();
            stdin
                .write_all(b"VGEOM\n")
                .and_then(|_| stdin.flush())
                .map_err(|e| EngineError::EngineDied(format!("VGEOM write failed: {e}")))?;
        }
        // progress lines can sit between the command and the answer; only VGEOM/ERR settle it
        loop {
            let Some(line) = handle.bus.recv()? else {
                return Err(EngineError::EngineDied(
                    "engine exited during VGEOM".to_string(),
                ));
            };
            let trimmed = line.trim();
            let mut f = trimmed.split_whitespace();
            match f.next().unwrap_or("") {
                "VGEOM" => {
                    let (Some(align), Some(min_t), Some(max_t)) = (
                        f.next().and_then(|x| x.parse().ok()),
                        f.next().and_then(|x| x.parse().ok()),
                        f.next().and_then(|x| x.parse().ok()),
                    ) else {
                        return Err(EngineError::InvalidRequest(format!(
                            "bad VGEOM answer: {trimmed}"
                        )));
                    };
                    return Ok((align, min_t, max_t));
                }
                "ERR" => return Err(EngineError::InvalidRequest(trimmed[3..].trim().to_string())),
                _ => continue,
            }
        }
    }
}

/// Read the engine's reply to `SAVE` / `RESTORE` (`ok` = `SAVED` / `RESTORED`, followed by the token count and
/// optionally the bytes and milliseconds). Engines with a session manager (Laguna, Flash-Next) print progress lines
/// first (`SESSION done total`, `SWAIT ...`) and answer failures with `SERR kind 0 why`; others answer `ERR why`.
/// `recv` yields engine lines, `Ok(None)` at their end.
fn read_session_reply_on(
    recv: &mut dyn FnMut() -> Result<Option<String>, EngineError>,
    cmd: &str,
    ok: &str,
) -> Result<(usize, Option<usize>, Option<f64>), EngineError> {
    loop {
        let Some(line) = recv()? else {
            return Err(EngineError::EngineDied(format!(
                "engine exited during {cmd}"
            )));
        };
        let trimmed = line.trim();
        let word = trimmed.split_whitespace().next().unwrap_or("");
        if word.is_empty() || word == "SESSION" || word == "SWAIT" {
            continue;
        }
        let rest = trimmed[word.len()..].trim();
        if word == ok {
            let mut f = rest.split_whitespace();
            let n = f.next().and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
            let bytes = f.next().and_then(|x| x.parse::<usize>().ok());
            let ms = f.next().and_then(|x| x.parse::<f64>().ok());
            return Ok((n, bytes, ms));
        }
        if word == "ERR" {
            return Err(EngineError::InvalidRequest(rest.to_string()));
        }
        if word == "SERR" {
            // `SERR <kind> <tokens> <why>`
            let mut f = rest.splitn(3, ' ');
            let kind = f.next().unwrap_or("io");
            let _ = f.next();
            let why = f.next().unwrap_or("").trim();
            return Err(EngineError::InvalidRequest(format!("{kind}: {why}")));
        }
        return Err(EngineError::EngineDied(format!(
            "unexpected {cmd} reply: {trimmed}"
        )));
    }
}

impl StdioSubprocessEngine {
    /// Send QUIT, wait up to `grace` for the engine to exit, then kill it. Idempotent.
    pub fn quit_and_wait(&self, grace: Duration) {
        if let Ok(mut slot) = self.proc.lock() {
            {
                let mut c = self.crash.lock().unwrap();
                c.stopped = true;
                c.pending_restart = false;
            }
            if let Some(mut handle) = slot.take() {
                self.pid.store(0, Ordering::SeqCst);
                stop_process(&mut handle, grace);
            }
        }
    }
}

/// Send QUIT, wait up to `grace` for the process to exit, then kill it and reap it.
fn stop_process(handle: &mut SubprocessHandle, grace: Duration) {
    if let Ok(mut stdin) = handle.stdin.lock() {
        let _ = stdin.write_all(b"QUIT\n");
        let _ = stdin.flush();
        // and EOF: the 27B serve loop has no QUIT command (it waited out the whole grace period, then the kill)
        stdin.close();
    }
    let deadline = Instant::now() + grace;
    loop {
        match handle.child.try_wait() {
            Ok(Some(_)) | Err(_) => return,
            Ok(None) if Instant::now() >= deadline => break,
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
        }
    }
    let _ = handle.child.kill();
    let _ = handle.child.wait();
}

/// Open the engine log for append, creating it (and its parent directory) if missing.
fn open_engine_log(path: &Path) -> std::io::Result<std::fs::File> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
}

/// Copy the engine's stderr to talus-server's stderr and to `log` until the engine closes it (exits). Write errors
/// on either side are ignored so the engine never blocks on a full stderr pipe.
fn tee_engine_stderr(
    mut src: std::process::ChildStderr,
    mut log: Option<std::fs::File>,
    tail: Arc<Mutex<std::collections::VecDeque<String>>>,
) {
    let spawned = thread::Builder::new()
        .name("engine-stderr".to_string())
        .spawn(move || {
            use std::io::Read;
            let mut buf = [0u8; 8192];
            let mut line: Vec<u8> = Vec::new();
            loop {
                match src.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if let Some(f) = log.as_mut() {
                            let _ = f.write_all(&buf[..n]);
                        }
                        let mut err = std::io::stderr().lock();
                        let _ = err.write_all(&buf[..n]);
                        let _ = err.flush();
                        drop(err);
                        for &b in &buf[..n] {
                            if b == b'\n' {
                                push_tail(&tail, &line);
                                line.clear();
                            } else if line.len() < 512 {
                                line.push(b);
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
            if !line.is_empty() {
                push_tail(&tail, &line);
            }
        });
    if let Err(e) = spawned {
        eprintln!("[talus-server] warning: cannot start the engine log thread: {e}");
    }
}

fn push_tail(tail: &Mutex<std::collections::VecDeque<String>>, line: &[u8]) {
    let text = String::from_utf8_lossy(line).trim_end().to_string();
    if text.is_empty() {
        return;
    }
    let mut t = tail.lock().unwrap();
    if t.len() == STDERR_TAIL_LINES {
        t.pop_front();
    }
    t.push_back(text);
}

impl Drop for StdioSubprocessEngine {
    fn drop(&mut self) {
        if let Some(handle) = self.proc.get_mut().ok().and_then(Option::as_mut) {
            if let Ok(mut stdin) = handle.stdin.lock() {
                let _ = stdin.write_all(b"QUIT\n");
                let _ = stdin.flush();
            }
            let _ = handle.child.kill();
            let _ = handle.child.wait();
        }
    }
}

#[cfg(test)]
mod engine_bus_tests {
    use super::{EngineBus, EngineError};
    use std::io::BufReader;

    #[test]
    fn evicted_clears_server_prefix_mirrors() {
        let (bus, feeder) = EngineBus::manual(1);
        {
            let mut inner = bus.inner.lock().unwrap();
            let st = &mut inner.slot[0];
            st.held = vec![4, 5, 6];
            st.held_imgs = Some(vec![11, 12]);
            st.held_stream = vec![7, 8];
            st.tail = vec![9];
            st.releasing_imgs = Some(vec![13]);
        }
        feeder.push("EVICTED\n");
        let inner = bus.inner.lock().unwrap();
        let st = &inner.slot[0];
        assert!(st.held.is_empty());
        assert_eq!(st.held_imgs, Some(Vec::new()));
        assert!(st.held_stream.is_empty());
        assert!(st.tail.is_empty());
        assert_eq!(st.releasing_imgs, Some(Vec::new()));
        assert_eq!(inner.ctl.front().map(String::as_str), Some("EVICTED\n"));
    }

    #[test]
    fn lines_arrive_in_order_and_eof_repeats() {
        let data = b"T 1\nT 2\nDONE 1 1 0 0 stop\n".to_vec();
        let bus = EngineBus::spawn(
            BufReader::new(std::io::Cursor::new(data)),
            0,
            std::sync::Arc::new(std::sync::Mutex::new(None)),
            std::sync::Arc::new(std::sync::Mutex::new(None)),
            std::sync::Arc::new(std::sync::Mutex::new(None)),
        );
        assert_eq!(bus.recv().unwrap().as_deref(), Some("T 1\n"));
        assert_eq!(bus.recv().unwrap().as_deref(), Some("T 2\n"));
        assert_eq!(bus.recv().unwrap().as_deref(), Some("DONE 1 1 0 0 stop\n"));
        assert_eq!(bus.recv().unwrap(), None);
        assert_eq!(bus.recv().unwrap(), None);
    }

    /// Hands out its bytes once, then fails every read: the engine pipe dying mid-stream.
    struct BreaksAfterFirstRead {
        data: Vec<u8>,
        delivered: bool,
    }

    impl std::io::Read for BreaksAfterFirstRead {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.delivered {
                return Err(std::io::Error::other("simulated pipe break"));
            }
            self.delivered = true;
            let n = buf.len().min(self.data.len());
            buf[..n].copy_from_slice(&self.data[..n]);
            Ok(n)
        }
    }

    #[test]
    /// Output the reader thread had already buffered is delivered before the failure it read after:
    /// a consumer sees the engine's last words, then the error, never the other way around.
    fn buffered_lines_precede_a_later_read_error() {
        let data = b"T 1\nT 2\n".to_vec();
        let inner = BreaksAfterFirstRead {
            data,
            delivered: false,
        };
        let bus = EngineBus::spawn(
            BufReader::new(inner),
            0,
            std::sync::Arc::new(std::sync::Mutex::new(None)),
            std::sync::Arc::new(std::sync::Mutex::new(None)),
            std::sync::Arc::new(std::sync::Mutex::new(None)),
        );
        assert_eq!(bus.recv().unwrap().as_deref(), Some("T 1\n"));
        assert_eq!(bus.recv().unwrap().as_deref(), Some("T 2\n"));
        assert!(matches!(bus.recv(), Err(EngineError::EngineDied(_))));
    }
}

#[cfg(test)]
mod solo_telemetry_tests {
    use super::EngineBus;
    use std::time::Duration;

    /// The solo leg's own cell answers for it while no slot owns a row: the
    /// first idle row wears its figures - prefill while reading, decoding once
    /// a token landed - and goes with the leg.  Display only: the ownership
    /// flags stay untouched, so every gate passed on remains passed.
    #[test]
    fn a_solo_leg_answers_its_own_cell_on_the_first_idle_row() {
        let (bus, _feeder) = EngineBus::manual(2);

        // Nothing runs: every row idle.
        assert!(bus.slot_live_telemetry().iter().all(|t| !t.is_processing));

        bus.solo_begin();
        bus.solo_prompt(64);
        std::thread::sleep(Duration::from_millis(120));

        // The first idle row wears the read: prefill with a live rate.
        let tele = bus.slot_live_telemetry();
        assert!(tele[0].is_processing);
        assert_eq!(tele[0].status, "prefill");
        assert!(tele[0].prompt_tps.is_some());
        assert!(!tele[1].is_processing);

        bus.solo_token();
        std::thread::sleep(Duration::from_millis(120));

        // A token landed: the row flips to decoding with a live rate, and the
        // prefill gauge's last figure holds into the answer as history - the
        // slot wires' `last_prompt_tps` rule on the solo wire.
        let tele = bus.slot_live_telemetry();
        assert_eq!(tele[0].status, "decoding");
        assert!(tele[0].decode_tps.is_some());
        assert!(tele[0].prompt_tps.is_some());

        bus.solo_end();

        // The leg ended: the cell goes with it.
        assert!(bus.slot_live_telemetry().iter().all(|t| !t.is_processing));
    }

    /// A fully cached prompt emits no PP line at all - there is nothing fresh
    /// to feed the engine - so no prefill rate ever exists for it.  The leg's
    /// own `RESUME` census answers as both the prompt count and `cache_n`, the
    /// comparison the 🚀 state reads, and it survives the flip to decoding.
    #[test]
    fn a_fully_cached_solo_leg_reports_its_reuse_instead_of_a_rate() {
        let (bus, _feeder) = EngineBus::manual(1);

        bus.solo_begin();
        bus.solo_resume(64);
        std::thread::sleep(Duration::from_millis(120));

        // The census answers before any token: prompt and cache agree, no rate.
        let tele = bus.slot_live_telemetry();
        assert!(tele[0].is_processing);
        assert_eq!(tele[0].status, "prefill");
        assert_eq!(tele[0].n_prompt_tokens, 64);
        assert_eq!(tele[0].cache_n, 64);
        assert!(tele[0].prompt_tps.is_none());

        bus.solo_token();
        std::thread::sleep(Duration::from_millis(120));

        // The flip keeps the state: decoding over a reuse-covered prompt still
        // answers with no prefill rate - the 🚀 case, not a dash of missing data.
        let tele = bus.slot_live_telemetry();
        assert_eq!(tele[0].status, "decoding");
        assert!(tele[0].decode_tps.is_some());
        assert!(tele[0].prompt_tps.is_none());
        assert_eq!(tele[0].n_prompt_tokens, 64);
        assert_eq!(tele[0].cache_n, 64);

        bus.solo_end();
    }

    /// An owned row keeps its own figures: the solo cell wears the next idle
    /// row, and never double-books a claimed one.
    #[test]
    fn a_solo_cell_wears_the_next_idle_row_when_one_is_owned() {
        let (bus, _feeder) = EngineBus::manual(2);
        bus.claim_slot_with(|free, _, _| free.first().map(|(s, _, _)| *s));
        bus.mark_slot_active(0, 100);

        bus.solo_begin();
        bus.solo_token();
        std::thread::sleep(Duration::from_millis(120));

        let tele = bus.slot_live_telemetry();
        // The owned row keeps its own figures.
        assert!(tele[0].is_processing);
        assert_eq!(tele[0].status, "prefill");
        // The solo cell wears the next idle row.
        assert_eq!(tele[1].status, "decoding");
        assert!(tele[1].decode_tps.is_some());
    }

    /// An engine with no batch slots - a solo-only run, whose INFO carries no
    /// `batch_slots` - still answers for its leg: one display-only row wears
    /// the cell's figures and goes with it.
    #[test]
    fn a_solo_only_engine_answers_with_one_row_of_its_own() {
        let (bus, _feeder) = EngineBus::manual(0);
        assert!(bus.slot_live_telemetry().is_empty());

        bus.solo_begin();
        bus.solo_prompt(64);
        std::thread::sleep(Duration::from_millis(120));

        let tele = bus.slot_live_telemetry();
        assert_eq!(tele.len(), 1);
        assert!(tele[0].is_processing);
        assert_eq!(tele[0].status, "prefill");
        assert!(tele[0].prompt_tps.is_some());
        assert_eq!(tele[0].n_prompt_tokens, 64);

        bus.solo_token();
        std::thread::sleep(Duration::from_millis(120));

        let tele = bus.slot_live_telemetry();
        assert_eq!(tele.len(), 1);
        assert_eq!(tele[0].status, "decoding");
        assert!(tele[0].decode_tps.is_some());

        bus.solo_end();
        assert!(bus.slot_live_telemetry().is_empty());
    }
}

#[cfg(test)]
mod session_reply_tests {
    use super::{read_session_reply_on, EngineError};

    /// A `recv` source scripted from engine output: one line per call, then EOF.
    fn line_source(script: &str) -> impl FnMut() -> Result<Option<String>, EngineError> {
        let mut lines = script.lines().map(str::to_string).collect::<Vec<_>>();
        lines.reverse();
        move || {
            let line = lines.pop();
            Ok(line)
        }
    }

    #[test]
    fn plain_reply() {
        assert_eq!(
            read_session_reply_on(&mut line_source("SAVED 120\n"), "SAVE", "SAVED").unwrap(),
            (120, None, None)
        );
    }

    #[test]
    fn progress_lines_are_skipped_and_fields_parsed() {
        // Laguna: SESSION progress, then `SAVED <tokens> <bytes> <ms>`; Flash-Next adds SWAIT.
        let mut recv = line_source(
            "SESSION 1 4\nSWAIT commit\nSESSION 4 4\n\nRESTORED 9024 441253888 113.3\n",
        );
        let (n, b, ms) = read_session_reply_on(&mut recv, "RESTORE", "RESTORED").unwrap();
        assert_eq!((n, b), (9024, Some(441253888)));
        assert!((ms.unwrap() - 113.3).abs() < 1e-9);
    }

    #[test]
    fn serr_and_err_are_request_errors() {
        let mut recv = line_source("SESSION 0 4\nSERR invalid 0 nothing to save\n");
        match read_session_reply_on(&mut recv, "SAVE", "SAVED") {
            Err(EngineError::InvalidRequest(m)) => assert_eq!(m, "invalid: nothing to save"),
            other => panic!("{other:?}"),
        }
        let mut recv = line_source("ERR no such file\n");
        match read_session_reply_on(&mut recv, "RESTORE", "RESTORED") {
            Err(EngineError::InvalidRequest(m)) => assert_eq!(m, "no such file"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn eof_and_garbage_are_engine_errors() {
        assert!(matches!(
            read_session_reply_on(&mut line_source("SESSION 1 2\n"), "SAVE", "SAVED"),
            Err(EngineError::EngineDied(_))
        ));
        assert!(matches!(
            read_session_reply_on(&mut line_source("T 5\n"), "SAVE", "SAVED"),
            Err(EngineError::EngineDied(_))
        ));
    }
}

#[cfg(test)]
mod solo_policy_tests {
    use super::{compose_legs, finalize_prompt_timings, parse_tail_ms, EngineTimings};

    fn leg(
        cache_n: usize,
        prompt_n: usize,
        prompt_ms: f64,
        predicted_n: usize,
        predicted_ms: f64,
        finish: &str,
    ) -> EngineTimings {
        EngineTimings {
            slot: 0,
            cache_n,
            prompt_n,
            prompt_ms,
            predicted_n,
            predicted_ms,
            draft_n: None,
            draft_accepted: None,
            vision_ms: None,
            vision_prep_ms: None,
            video_extract_ms: None,
            truncated: finish == "pool",
            finish_reason: finish.to_string(),
            stop_token_id: None,
        }
    }

    #[test]
    fn a_tower_cost_sums_over_the_legs_and_survives_tail_parsing() {
        // A hand-over re-intakes, so it pays the tower twice; a leg whose engine predates the
        // field contributes nothing, and a tail token on either leg is read by name.  The
        // prep share composes by the same rule, as the part of the total it is.
        let mut first = leg(4, 66, 41.0, 3, 90.0, "cancel");
        first.vision_ms = Some(120.0);
        let mut last = leg(69, 2, 1.5, 4, 20.0, "length");
        last.vision_ms = Some(180.0);
        assert_eq!(compose_legs(&first, last.clone()).vision_ms, Some(300.0));
        last.vision_ms = None;
        assert_eq!(compose_legs(&first, last.clone()).vision_ms, Some(120.0));
        assert_eq!(
            compose_legs(&first.clone(), last.clone()).vision_ms,
            Some(120.0)
        );
        first.vision_prep_ms = Some(20.0);
        last.vision_prep_ms = Some(30.0);
        last.vision_ms = Some(180.0);
        assert_eq!(
            compose_legs(&first, last.clone()).vision_prep_ms,
            Some(50.0)
        );
        assert_eq!(compose_legs(&first, last.clone()).vision_ms, Some(300.0));
        last.vision_prep_ms = None;
        assert_eq!(
            compose_legs(&first, last.clone()).vision_prep_ms,
            Some(20.0)
        );
        first.vision_prep_ms = None;
        assert_eq!(compose_legs(&first.clone(), last).vision_prep_ms, None);
        let f: Vec<&str> = "1 2 3.0 4.0 stop ... vision_ms=55.5 vision_prep_ms=7.2"
            .split_whitespace()
            .collect();
        assert_eq!(parse_tail_ms(&f, "vision_ms="), Some(55.5));
        assert_eq!(parse_tail_ms(&f, "vision_prep_ms="), Some(7.2));
        assert_eq!(parse_tail_ms(&f, "other="), None);
    }

    #[test]
    fn video_extract_ms_rides_the_timings_and_the_legs() {
        // V4 (docs/VIDEO.md): the video's server-side extraction share rides the
        // timings JSON the way `vision_prep_ms` carries the tower's share, and a
        // leg merge keeps the last leg's (extraction is per-request, not per-leg).
        let t = EngineTimings::default();
        assert!(t.to_json(10, 5).get_f64("video_extract_ms").is_none());
        let t = EngineTimings {
            video_extract_ms: Some(12.34),
            ..Default::default()
        };
        assert_eq!(
            t.to_json(10, 5).get_f64("video_extract_ms").unwrap_or(0.0),
            12.3
        );
        let first = leg(4, 66, 41.0, 3, 90.0, "cancel");
        let mut last = leg(69, 2, 1.5, 4, 20.0, "length");
        last.video_extract_ms = Some(7.0);
        assert_eq!(compose_legs(&first, last).video_extract_ms, Some(7.0));
    }

    #[test]
    fn a_handover_reports_one_total_across_the_legs() {
        // The decode figures sum, the prompt time is the bigger read's, the finish is the leg
        // that ended the exchange, and the prompt reuse/read split (`cache_n`/`prompt_n`) stays
        // the original request's rather than the re-admitted hand-over leg's.
        let first = leg(4, 66, 41.0, 3, 90.0, "cancel");
        let last = leg(69, 2, 1.5, 4, 20.0, "length");
        let t = compose_legs(&first, last);
        assert_eq!(t.prompt_ms, 41.0);
        assert_eq!(t.predicted_n, 7);
        assert_eq!(t.predicted_ms, 110.0);
        assert_eq!(t.cache_n, 4);
        assert_eq!(t.prompt_n, 66);
        assert_eq!(t.finish_reason, "length");
    }

    #[test]
    fn yield_legs_accumulate_prompt_ms_and_keep_initial_cache_n() {
        let orig_prompt_len = 65637;
        // Leg 1: solo prompt read reuses 100 tokens from an earlier turn, reads 16384 in 14s, then yields.
        let y1 = leg(100, 16284, 14000.0, 0, 0.0, "cancel");
        let mut reused_at_start = Some(y1.cache_n.min(orig_prompt_len));
        let mut yield_prompt_ms = y1.prompt_ms;

        // Leg 2: resumed BGEN reads next 16384 in 15s, then yields again.
        let y2 = leg(16384, 16384, 15000.0, 0, 0.0, "cancel");
        yield_prompt_ms += y2.prompt_ms;

        // Leg 3: resumed BGEN finishes remaining tokens in 27s and enters slot decode.
        let bgen_done = leg(32768, 32869, 27000.0, 128, 3000.0, "length");
        let t = finalize_prompt_timings(
            bgen_done,
            orig_prompt_len,
            &mut reused_at_start,
            &mut yield_prompt_ms,
        );
        assert_eq!(t.cache_n, 100);
        assert_eq!(t.prompt_n, 65537);
        assert_eq!(t.prompt_ms, 56000.0);
        assert_eq!(yield_prompt_ms, 0.0);

        // If leg 3 later pulls back to solo (which sees all 65637 + generated tokens cached),
        // compose_legs preserves the true initial split and total prompt_ms.
        let solo_tail = leg(65637 + 64, 1, 5.0, 64, 1200.0, "stop");
        let combined = compose_legs(&t, solo_tail);
        assert_eq!(combined.cache_n, 100);
        assert_eq!(combined.prompt_n, 65537);
        assert_eq!(combined.prompt_ms, 56000.0);
        assert_eq!(combined.predicted_n, 192);
        assert_eq!(combined.finish_reason, "stop");
    }

    #[test]
    fn the_queue_deregisters_even_when_the_leg_fails() {
        let w = super::Waiters::default();
        let t1 = w.register(100);
        assert_eq!(w.count(), 1);
        assert!(w.shorter_waiting(300));
        assert!(!w.shorter_waiting(150));
        drop(t1);
        assert_eq!(w.count(), 0);
        // A guard dropped by `?` unwinding is gone too - here by plain scope exit.
        let _ = std::panic::catch_unwind(|| {
            let _t2 = w.register(50);
            assert_eq!(w.count(), 1);
        });
        assert_eq!(w.count(), 0);
    }
}

#[cfg(test)]
mod vrow_tests {
    use super::{EngineBus, VisionRowReport};

    #[test]
    fn vrow_line_parses_six_numbers_or_nothing() {
        let v = VisionRowReport::parse_vrow_line("134217728 268435456 7 41 956301312 1610612736")
            .expect("a full VROW parses");
        assert_eq!(v.row_bytes, 134217728);
        assert_eq!(v.row_cap, 268435456);
        assert_eq!(v.entries, 7);
        assert_eq!(v.hits, 41);
        assert_eq!(v.tower_bytes, 956301312);
        assert_eq!(v.floor_bytes, 1610612736);
        // A short or malformed tail is not a partial report: a half-read line
        // would else publish zeroed claims as measurements.
        assert!(VisionRowReport::parse_vrow_line("1 2").is_none());
        assert!(VisionRowReport::parse_vrow_line("1 2 3 4 5 x").is_none());
    }

    #[test]
    fn vrow_lands_in_the_engines_copy_without_queueing() {
        let (bus, feeder) = EngineBus::manual(1);
        assert!(bus.vision.lock().unwrap().is_none());
        feeder.push("VROW 100 200 3 41 900 1200");
        let v = bus.vision.lock().unwrap().clone().expect("VROW stored");
        assert_eq!(v.row_bytes, 100);
        assert_eq!(v.tower_bytes, 900);
        assert_eq!(v.floor_bytes, 1200);
        // A bad line leaves the last good report standing, and the control
        // queue stays empty: a VROW routes no queue.
        feeder.push("VROW 1 2");
        assert_eq!(bus.vision.lock().unwrap().clone().unwrap().row_bytes, 100);
        assert_eq!(bus.inner.lock().unwrap().ctl.len(), 0);
    }

    #[test]
    fn mem_line_parses_pairs_and_lands_without_queueing() {
        use super::MemReport;
        let m = MemReport::parse_mem_line("weights=34359738368 drafter=123456789 mtp=1073741824")
            .expect("pairs parse");
        assert_eq!(m.get("weights"), 34359738368);
        assert_eq!(m.get("drafter"), 123456789);
        assert_eq!(m.get("mtp"), 1073741824);
        // Unparseable values are skipped; a line without a single pair is not a report.
        assert_eq!(
            MemReport::parse_mem_line("weights=x kv=5")
                .unwrap()
                .get("kv"),
            5
        );
        assert!(MemReport::parse_mem_line("nonsense").is_none());

        let (bus, feeder) = EngineBus::manual(1);
        assert!(bus.mem.lock().unwrap().is_none());
        feeder.push("MEM weights=100 expert_cache=7");
        let stored = bus.mem.lock().unwrap().clone().expect("MEM stored");
        assert_eq!(stored.get("weights"), 100);
        // A malformed line leaves the last good report standing, and no queue takes it.
        feeder.push("MEM broken");
        assert_eq!(bus.mem.lock().unwrap().clone().unwrap().get("weights"), 100);
        // A partial second MEM line MERGES into the report: the live `conv_cache` re-emission
        // must not wipe the setup buckets, and still routes no queue.
        feeder.push("MEM conv_cache=2048");
        let merged = bus.mem.lock().unwrap().clone().expect("merged MEM stored");
        assert_eq!(merged.get("weights"), 100);
        assert_eq!(merged.get("conv_cache"), 2048);
        assert_eq!(bus.inner.lock().unwrap().ctl.len(), 0);
    }

    #[test]
    fn long_prefill_triggers_adaptive_pressure_when_slot_runs_past_threshold() {
        use std::time::{Duration, Instant};

        let (bus, feeder) = EngineBus::manual(2);
        bus.mark_slot_active(0, 200_000);
        assert_eq!(bus.prefilling_count(), 1);
        assert!(!bus.has_long_prefill_after(Duration::from_secs(3)));

        {
            let mut inner = bus.inner.lock().unwrap();
            inner.slot[0].prefill_started_at = Some(Instant::now() - Duration::from_secs(4));
        }
        assert!(bus.has_long_prefill_after(Duration::from_secs(3)));

        // Once the slot finishes prefill (BPDONE), long-prefill pressure clears.
        feeder.push("BPDONE 0 200000 1000.0 5.0 length 0 200000");
        assert_eq!(bus.prefilling_count(), 0);
        assert!(!bus.has_long_prefill_after(Duration::from_secs(3)));
    }

    #[test]
    fn bpresume_keeps_prefill_status_during_bprefill_first_chunk() {
        let (bus, feeder) = EngineBus::manual(2);
        {
            let mut inner = bus.inner.lock().unwrap();
            inner.slot[0].claimed = true;
        }
        bus.mark_slot_active(0, 219_688);
        assert_eq!(bus.slot_live_telemetry()[0].status, "prefill");

        // BPREFILL emits `BPRESUME <slot> <resume>` before its first `BPP`:
        // the slot must stay in `prefill` rather than flashing `decoding`.
        feeder.push("BPRESUME 0 0");
        assert_eq!(bus.prefilling_count(), 1);
        assert_eq!(bus.slot_live_telemetry()[0].status, "prefill");

        // Once `BPT` / `BPDONE` arrives, it transitions to `decoding`.
        feeder.push("BPT 0 42");
        assert_eq!(bus.prefilling_count(), 0);
        assert_eq!(bus.slot_live_telemetry()[0].status, "decoding");
    }

    #[test]
    fn active_prefill_reports_current_resume_not_stale_held_and_excludes_queue_wait() {
        use std::time::{Duration, Instant};

        let (bus, feeder) = EngineBus::manual(2);
        {
            let mut inner = bus.inner.lock().unwrap();
            // Simulate a previous long conversation held on slot 0 (224K tokens).
            inner.slot[0].held = vec![1; 224_735];
            inner.slot[0].claimed = true;
        }
        // New cold 19,483-token prompt arrives on slot 0.
        bus.mark_slot_active(0, 19_483);
        feeder.push("BPRESUME 0 0");
        let tele = bus.slot_live_telemetry();
        // Must report current request's reuse (0), NOT previous held.len() (224,735),
        // so the TUI does not falsely show the 🚀 100%-cache-hit icon.
        assert_eq!(tele[0].cache_n, 0);
        assert_eq!(tele[0].prompt_tps, None);

        // Simulate waiting 30 minutes in the prefill queue before chunk 1 executes.
        {
            let mut inner = bus.inner.lock().unwrap();
            inner.slot[0].prefill_started_at = Some(Instant::now() - Duration::from_secs(1800));
        }
        // Chunk 1 finishes 2,048 fresh tokens in 3,000 ms (682.7 tok/s).
        feeder.push("BPP 0 2048 19483 3000.0 682.7");
        let tele = bus.slot_live_telemetry();
        let rate = tele[0].prompt_tps.expect("live prefill rate after chunk 1");
        assert!(
            rate > 500.0 && rate < 800.0,
            "rate should reflect active compute (~683 t/s), not 30m queue wait (~1 t/s): {rate}"
        );
    }
}

#[cfg(test)]
mod crash_recovery_tests {
    use super::{
        cap_required_avail_mib, parse_info_footprint_mib, parse_memory_pressure_crash, CrashState,
        MEMORY_PRESSURE_MARGIN_MIB, PRESSURE_WAIT_LOG_INTERVAL, RESTART_BACKOFF,
    };
    use std::collections::HashMap;
    use std::time::{Duration, Instant};

    #[test]
    fn parses_memory_pressure_exit_lines() {
        let legacy = vec![
            "unrelated stderr".to_string(),
            "talus-qwen4exp: MEMORY PRESSURE: MemAvailable 4456 MiB < last-resort limit 7936 MiB (floor 9984 MiB) after shedding and failing requests: exiting".to_string(),
        ];
        assert_eq!(parse_memory_pressure_crash(&legacy), Some((4456, 7936)));

        let startup = vec![
            "talus-qwen4exp: MEMORY PRESSURE: MemAvailable 5552 MiB < last-resort limit 7936 MiB (floor 9984 MiB) while idle or starting (no requests shed): exiting".to_string(),
        ];
        assert_eq!(parse_memory_pressure_crash(&startup), Some((5552, 7936)));

        let other = vec!["mock engine: simulated crash on GEN".to_string()];
        assert_eq!(parse_memory_pressure_crash(&other), None);
    }

    #[test]
    fn crash_backoff_scales_and_pressure_gate_ratchets() {
        let mut c = CrashState::default();
        assert_eq!(c.restart_delay(), RESTART_BACKOFF[0]);
        c.restarts.push_back(Instant::now());
        assert_eq!(c.restart_delay(), RESTART_BACKOFF[1]);
        c.restarts.push_back(Instant::now());
        assert_eq!(c.restart_delay(), RESTART_BACKOFF[2]);
        c.restarts.push_back(Instant::now());
        assert_eq!(c.restart_delay(), RESTART_BACKOFF[2]);

        c.measured_footprint_mib = Some(60_000);
        c.last_start_avail_mib = Some(112_123);
        // Post-READY exit with a measured footprint uses the footprint estimate rather than
        // attributing an unrelated host memory spike to the engine.
        c.record_memory_pressure_with_total(6514, 7936, false, None);
        assert_eq!(
            c.min_avail_mib,
            Some(60_000 + 7936 + MEMORY_PRESSURE_MARGIN_MIB)
        );

        // Pre-READY exit uses last_start_avail_mib and ratchets upward.
        c.last_start_avail_mib = Some(71_000);
        // From footprint: 60000 + 7936 + 2048 = 69984.
        // From last start: 71000 + (7936 - 4456) + 2048 = 76528 (wins).
        c.record_memory_pressure_with_total(4456, 7936, true, None);
        assert_eq!(
            c.min_avail_mib,
            Some(71_000 + (7936 - 4456) + MEMORY_PRESSURE_MARGIN_MIB)
        );
        // Never shrinks below an earlier recorded requirement.
        c.last_start_avail_mib = Some(64_000);
        c.record_memory_pressure_with_total(7500, 7936, true, None);
        assert_eq!(
            c.min_avail_mib,
            Some(71_000 + (7936 - 4456) + MEMORY_PRESSURE_MARGIN_MIB)
        );
    }

    #[test]
    fn reported_footprint_beats_external_spike_and_caps_at_host_total() {
        let mut info = HashMap::new();
        info.insert("footprint_mib".to_string(), "49392".to_string());
        assert_eq!(parse_info_footprint_mib(&info), Some(49_392));
        info.insert("footprint_mib".to_string(), "0".to_string());
        assert_eq!(parse_info_footprint_mib(&info), None);

        // Self-reported footprint prevents an external host spike during restart
        // from poisoning the restart gate, even on pre-READY exits.
        let mut c = CrashState {
            reported_footprint_mib: Some(49_392),
            measured_footprint_mib: Some(112_863),
            last_start_avail_mib: Some(113_560),
            ..Default::default()
        };
        c.record_memory_pressure_with_total(0, 7936, false, Some(128_084));
        assert_eq!(
            c.min_avail_mib,
            Some(49_392 + 7936 + MEMORY_PRESSURE_MARGIN_MIB)
        );
        c.record_memory_pressure_with_total(0, 7936, true, Some(128_084));
        assert_eq!(
            c.min_avail_mib,
            Some(49_392 + 7936 + MEMORY_PRESSURE_MARGIN_MIB)
        );

        // Without reported_footprint_mib, an unachievable MemAvailable gate
        // (e.g. from pre-READY external spikes) is capped below host MemTotal.
        let mut uncapped = CrashState {
            last_start_avail_mib: Some(113_560),
            ..Default::default()
        };
        uncapped.record_memory_pressure_with_total(0, 7936, true, Some(128_084));
        let expected_cap =
            cap_required_avail_mib(123_544, 7936 + MEMORY_PRESSURE_MARGIN_MIB, Some(128_084));
        assert_eq!(expected_cap, 128_084 * 85 / 100);
        assert_eq!(uncapped.min_avail_mib, Some(expected_cap));
    }

    #[test]
    fn pressure_wait_logging_relogs_on_change_or_interval() {
        let mut c = CrashState::default();
        assert!(c.should_log_pressure_wait(36_229));
        // Immediate repeat at similar MemAvailable is suppressed.
        assert!(!c.should_log_pressure_wait(36_500));

        // Large change after min gap triggers an update.
        c.pressure_wait_last_log = Some((Instant::now() - Duration::from_secs(35), 36_229));
        assert!(c.should_log_pressure_wait(112_000));

        // Time-based refresh after interval triggers even if MemAvailable barely moved.
        c.pressure_wait_last_log = Some((Instant::now() - PRESSURE_WAIT_LOG_INTERVAL, 112_000));
        assert!(c.should_log_pressure_wait(112_050));
    }

    #[test]
    fn gfx1151_kfd_queue_budget_counts_compute_only_and_respects_headroom() {
        assert_eq!(super::choose_gfx1151_hw_queues(0), (2, false));
        assert_eq!(super::choose_gfx1151_hw_queues(5), (2, false));
        assert_eq!(super::choose_gfx1151_hw_queues(6), (1, false));
        assert_eq!(super::choose_gfx1151_hw_queues(7), (1, true));
        assert_eq!(super::choose_gfx1151_hw_queues(8), (1, true));

        let tmp = std::env::temp_dir().join(format!("talus_kfd_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("topology/nodes/1")).unwrap();
        std::fs::write(
            tmp.join("topology/nodes/1/properties"),
            "simd_count 80\ngfx_target_version 110501\n",
        )
        .unwrap();
        // 3 compute queues (type 0) + 1 SDMA queue (type 1) across two processes.
        for (pid, qid, ty) in [
            (100, 0, "0\n"),
            (100, 1, "0\n"),
            (100, 2, "1\n"),
            (200, 0, "0\n"),
        ] {
            let dir = tmp.join(format!("proc/{pid}/queues/{qid}"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("type"), ty).unwrap();
        }
        assert_eq!(super::gfx1151_kfd_compute_queues_in_use(&tmp), Some(3));

        // Non-gfx1151 topology returns None.
        std::fs::write(
            tmp.join("topology/nodes/1/properties"),
            "simd_count 64\ngfx_target_version 120001\n",
        )
        .unwrap();
        assert_eq!(super::gfx1151_kfd_compute_queues_in_use(&tmp), None);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn stdio_engine_refreshes_info_on_restart() {
        use super::Engine;
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("talus_info_restart_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let marker = dir.join("restarted");
        let script = dir.join("fake_engine.sh");
        let body = format!(
            "#!/bin/sh\n\
             if [ ! -f \"{marker}\" ]; then\n\
               touch \"{marker}\"\n\
               echo \"INFO batch_slots=2 slot_prefill=1 slot_prefill_vision=1\"\n\
               echo \"READY 2048 2\"\n\
               exit 1\n\
             fi\n\
             echo \"INFO batch_slots=2 slot_prefill=0 slot_prefill_vision=0\"\n\
             echo \"READY 2048 2\"\n\
             while IFS= read -r line; do\n\
               case \"$line\" in\n\
                 QUIT) break ;;\n\
               esac\n\
             done\n",
            marker = marker.display(),
        );
        std::fs::write(&script, body).unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let engine = super::StdioSubprocessEngine::spawn(&script, &[], &[], 2048).unwrap();
        assert!(engine.slot_prefill());
        assert!(engine.slot_prefill_vision());

        // Wait for the first process to exit and be noticed, then trigger restart.
        for _ in 0..50 {
            if engine.health().crashes >= 1 || !engine.is_loaded() {
                break;
            }
            engine.supervise();
            std::thread::sleep(Duration::from_millis(20));
        }
        // Trigger restart via running() -> load().
        for _ in 0..200 {
            if engine.load().is_ok() && !engine.slot_prefill() {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(
            !engine.slot_prefill(),
            "slot_prefill must refresh to false after engine restart"
        );
        assert!(
            !engine.slot_prefill_vision(),
            "slot_prefill_vision must refresh to false after engine restart"
        );

        engine.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
