//! Run-config JSON loading and CLI flags (`serve/runconfig.py` + `serve/server.py` parity),
//! plus registry of deliberate feature drops / deferrals per Spec §5 (WP-1.4).
//!
//! Wave 2 S2.1: Unified config schema (§4.2) adds typed sections (kv, experts, cache, speculation,
//! vision, coresidency) that emit canonical engine args for qwen4exp, nemochonk, and gemma4.

use crate::engine::SamplingParams;
use crate::json::JsonValue;
use std::path::{Path, PathBuf};

/// Deliberately dropped features (WP-1.4):
/// - Windows job objects (`serve/winjob.py`) & keepawake (`serve/keepawake.py`)
/// - Multi-instance replica pool (`serve/replicas.py`)
/// - Diffusers / Stable Diffusion image generation (`serve/image.py`)
pub const DROPPED_FEATURES: &[(&str, &str)] = &[
    (
        "winjob",
        "Windows job-object lifecycle management (Linux/Strix Halo only)",
    ),
    ("keepawake", "Windows/macOS display/sleep inhibition"),
    ("replicas", "Multi-process replica poolrouter"),
    ("image", "Image generation /v1/images/generations endpoint"),
];

/// Explicitly deferred features (WP-1.4):
/// - MCP hub (`serve/mcphub.py`)
///
/// (Vision / multimodal landed: `vision.rs` drives `strata-vision` and GENI, run config `"vision"`.)
pub const DEFERRED_FEATURES: &[(&str, &str)] =
    &[("mcp_hub", "Model Context Protocol (MCP) tool server hub")];

/// Which in-scope engine a run config targets (Wave 2 S2.1, WORK_ORDER_PLAN.md §4.2). The typed
/// sections of [`UnifiedSections`] emit canonical engine args only for these engines; every other
/// family (`laguna`, `mimo`, `glm`, `qwen35`, ...) has no configs/weights in scope and keeps the
/// legacy `engine_args` passthrough untouched. Detection order: an explicit `"engine"` key, then
/// the GGUF architecture name in `"arch"`; anything else is [`EngineKind::Other`] (no emission).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EngineKind {
    #[default]
    Other,
    Qwen4Exp,
    NemoChonk,
    Gemma4,
    Inkling2,
}

impl EngineKind {
    /// Recognizes Tier-1 pure-Rust engines (`qwen4exp`, `nemochonk`, `gemma4`, `inkling2`) as well
    /// as known reference engine names (`qwen35`, `laguna`, `mimo`, `glm` -> `Other`). Returns
    /// `None` only on unrecognized/typoed strings.
    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "qwen4exp" => Some(Self::Qwen4Exp),
            "nemochonk" => Some(Self::NemoChonk),
            "gemma4" => Some(Self::Gemma4),
            "inkling2" | "inkling2_loop" | "neutrino2" => Some(Self::Inkling2),
            "qwen35" | "qwen35moe" | "laguna" | "mimo" | "mimo2" | "glm" | "glm4moe" | "glm5" => {
                Some(Self::Other)
            }
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Other => "other",
            Self::Qwen4Exp => "qwen4exp",
            Self::NemoChonk => "nemochonk",
            Self::Gemma4 => "gemma4",
            Self::Inkling2 => "inkling2",
        }
    }
}

/// Strict JSON object check shared by the section parsers.
fn require_object(v: &JsonValue, what: &str) -> Result<(), String> {
    if v.is_object() {
        Ok(())
    } else {
        Err(format!(
            "{what}: the \"{what}\" config key must be an object"
        ))
    }
}

/// A boolean key that must be JSON `true`/`false` when present (the file's house style: a word
/// like `"yes"` is refused, not coerced).
fn json_bool(v: &JsonValue, key: &str, what: &str) -> Result<Option<bool>, String> {
    match v.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(x) => x
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("{what}: \"{key}\" must be true or false")),
    }
}

/// A non-negative integer key (absent = `default`).
fn json_count(v: &JsonValue, key: &str, what: &str, default: i64) -> Result<i64, String> {
    match v.get(key).filter(|x| !x.is_null()) {
        None => Ok(default),
        Some(x) => {
            let n = x
                .as_i64()
                .filter(|n| *n >= 0)
                .ok_or_else(|| format!("{what}: \"{key}\" must be an integer >= 0"))?;
            Ok(n)
        }
    }
}

/// A string key that must be one of `allowed` when present (absent = `default`).
fn json_choice(
    v: &JsonValue,
    key: &str,
    what: &str,
    allowed: &[&str],
    default: &str,
) -> Result<String, String> {
    match v.get(key).filter(|x| !x.is_null()) {
        None => Ok(default.to_string()),
        Some(x) => {
            let s = x
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    format!("{what}: \"{key}\" must be one of {}", allowed.join(", "))
                })?;
            if allowed.contains(&s) {
                Ok(s.to_string())
            } else {
                Err(format!(
                    "{what}: \"{key}\" must be one of {} (got '{s}')",
                    allowed.join(", ")
                ))
            }
        }
    }
}

/// A path key: `null`/absent = `None`, a non-empty string = `Some`.
fn json_path(v: &JsonValue, key: &str, what: &str) -> Result<Option<PathBuf>, String> {
    match v.get(key).filter(|x| !x.is_null()) {
        None => Ok(None),
        Some(x) => {
            let s = x
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("{what}: \"{key}\" must be a path string or null"))?;
            Ok(Some(PathBuf::from(s)))
        }
    }
}

fn json_path_to_value(p: &Option<PathBuf>) -> JsonValue {
    match p {
        Some(p) => JsonValue::Str(p.display().to_string()),
        None => JsonValue::Null,
    }
}

/// `"kv"` section (§4.2): the engine's KV pool. Mirrors `talus-cli::config::KvConfig` (the
/// canonical schema of Wave 1 M1.1) - server-side because `talus-cli` depends on this crate, so
/// the direction does not allow importing it; both serialize to the same CLI flags.
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedKv {
    /// Total token rows of KV the engine holds (0 = uncapped / engine default).
    pub pool_tokens: i64,
    /// `true` -> `--kv-grow`; explicitly `false` -> `--no-kv-grow`.
    pub grow: bool,
    /// Whether `"grow"` was present in the JSON (only an explicit `false` emits `--no-kv-grow`).
    pub grow_given: bool,
    /// Idle eviction interval in seconds (0 = disabled).
    pub idle_evict_s: i64,
    /// KV format: "auto", "fp16", "int8", "q4_0", "k8v4", "rht_k4v4", "rht_k4v2", "rht_k2v2".
    pub format: String,
}

impl Default for UnifiedKv {
    fn default() -> Self {
        Self {
            pool_tokens: 0,
            grow: false,
            grow_given: false,
            idle_evict_s: 0,
            format: "auto".to_string(),
        }
    }
}

impl UnifiedKv {
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        require_object(v, "kv")?;
        let grow = json_bool(v, "grow", "kv")?;
        Ok(Self {
            pool_tokens: json_count(v, "pool_tokens", "kv", 0)?,
            grow: grow.unwrap_or(false),
            grow_given: grow.is_some(),
            idle_evict_s: json_count(v, "idle_evict_s", "kv", 0)?,
            format: json_choice(
                v,
                "format",
                "kv",
                talus_core_api::KvFormat::CONFIG_CHOICES,
                "auto",
            )?,
        })
    }

    pub fn to_json(&self) -> JsonValue {
        let mut grow = vec![("grow", JsonValue::Bool(self.grow))];
        if !self.grow_given {
            grow.clear();
        }
        JsonValue::obj(
            [
                vec![("pool_tokens", JsonValue::Int(self.pool_tokens))],
                grow,
                vec![("idle_evict_s", JsonValue::Int(self.idle_evict_s))],
                vec![("format", JsonValue::Str(self.format.clone()))],
            ]
            .into_iter()
            .flatten()
            .collect(),
        )
    }
}

/// `"experts"` section (§4.2): the MoE expert cache (qwen4exp only - nemochonk and gemma4 have
/// no expert-cache flags; their parsers ignore or refuse these, so emission is engine-gated).
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedExperts {
    /// Cache slots: "auto" or an integer count.
    pub cache_slots: String,
    /// Enable pressure eviction. No engine flag exists yet (`--expert-evict` lands with M2.1);
    /// the value is stored for that wiring and not emitted today.
    pub evict: bool,
    /// Memory-map cold experts from disk (`--mmap-experts` on qwen4exp).
    pub mmap_cold: bool,
    /// STRP profile name (None = default; `--expert-profile` on qwen4exp).
    pub profile: Option<String>,
}

impl Default for UnifiedExperts {
    fn default() -> Self {
        Self {
            cache_slots: "auto".to_string(),
            evict: false,
            mmap_cold: true,
            profile: None,
        }
    }
}

impl UnifiedExperts {
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        require_object(v, "experts")?;
        let slots = match v.get("cache_slots").filter(|x| !x.is_null()) {
            None => "auto".to_string(),
            Some(JsonValue::Int(n)) if *n >= 0 => n.to_string(),
            Some(x) => {
                let s = x
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        "experts: \"cache_slots\" must be \"auto\" or an integer count".to_string()
                    })?;
                if s == "auto" || s.parse::<i64>().is_ok_and(|n| n >= 0) {
                    s.to_string()
                } else {
                    return Err(
                        "experts: \"cache_slots\" must be \"auto\" or an integer count".to_string(),
                    );
                }
            }
        };
        Ok(Self {
            cache_slots: slots,
            evict: json_bool(v, "evict", "experts")?.unwrap_or(false),
            mmap_cold: json_bool(v, "mmap_cold", "experts")?.unwrap_or(true),
            profile: match v.get("profile").filter(|x| !x.is_null()) {
                None => None,
                Some(x) => Some(
                    x.as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| "experts: \"profile\" must be a string or null".to_string())?
                        .to_string(),
                ),
            },
        })
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("cache_slots", JsonValue::Str(self.cache_slots.clone())),
            ("evict", JsonValue::Bool(self.evict)),
            ("mmap_cold", JsonValue::Bool(self.mmap_cold)),
            (
                "profile",
                match &self.profile {
                    Some(p) => JsonValue::Str(p.clone()),
                    None => JsonValue::Null,
                },
            ),
        ])
    }
}

/// `"cache"` section (§4.2): the conversation/prompt cache tiers.
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedCache {
    /// Max conversations in the RAM tier (qwen4exp: `--conversation-cache-slots`).
    pub conversations: i64,
    /// RAM tier size in MiB (qwen4exp: `--conversation-cache-mib`).
    pub ram_mib: i64,
    /// Disk directory for parked sessions ("auto" = default; maps to the engine's
    /// `TALUS_PCACHE_DISK` environment, as for the legacy `prompt_cache_disk` key).
    pub disk_dir: String,
    /// Disk tier size in GiB (`TALUS_PCACHE_DISK_GIB`).
    pub disk_gib: i64,
    /// Enable async parking. No engine flag exists yet (M2.2 wires `AsyncParkWorker`); stored only.
    pub async_park: bool,
}

impl Default for UnifiedCache {
    fn default() -> Self {
        Self {
            conversations: 8,
            ram_mib: 1024,
            disk_dir: "auto".to_string(),
            disk_gib: 32,
            async_park: true,
        }
    }
}

impl UnifiedCache {
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        require_object(v, "cache")?;
        // `disk_dir` takes the legacy `prompt_cache_disk` spellings too: false = off, true/"auto" = auto.
        let disk_dir = match v.get("disk_dir").filter(|x| !x.is_null()) {
            None => "auto".to_string(),
            Some(JsonValue::Bool(false)) => "off".to_string(),
            Some(JsonValue::Bool(true)) => "auto".to_string(),
            Some(x) => x
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .ok_or_else(|| {
                    "cache: \"disk_dir\" must be a string, true, or false".to_string()
                })?,
        };
        Ok(Self {
            conversations: json_count(v, "conversations", "cache", 8)?,
            ram_mib: json_count(v, "ram_mib", "cache", 1024)?,
            disk_dir,
            disk_gib: json_count(v, "disk_gib", "cache", 32)?,
            async_park: json_bool(v, "async_park", "cache")?.unwrap_or(true),
        })
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("conversations", JsonValue::Int(self.conversations)),
            ("ram_mib", JsonValue::Int(self.ram_mib)),
            ("disk_dir", JsonValue::Str(self.disk_dir.clone())),
            ("disk_gib", JsonValue::Int(self.disk_gib)),
            ("async_park", JsonValue::Bool(self.async_park)),
        ])
    }
}

/// `"speculation"` section (§4.2): drafter selection and MTP/DFlash/ngram weights.
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedSpeculation {
    /// Drafter selection: "auto", "mtp", "dflash", "none".
    pub drafter: String,
    /// DFlash2 GGUF path (None = disabled).
    pub dflash_gguf: Option<PathBuf>,
    /// MTP draft depth (0 = disabled; `--mtp N` on nemochonk/gemma4 - qwen4exp has no depth flag).
    pub mtp: i64,
    /// MTP GGUF path (None = use the main model's MTP head). qwen4exp takes it as `--mtp PATH`.
    pub mtp_gguf: Option<PathBuf>,
    /// Draft vocabulary: a .bin path (qwen4exp/gemma4) or "full"/"en"/N (nemochonk).
    pub draft_vocab: Option<String>,
    /// Enable prompt lookup drafter. No engine flag exists on the three in-scope parsers yet;
    /// stored for the M2.x flag unification, not emitted today.
    pub prompt_lookup: bool,
}

impl Default for UnifiedSpeculation {
    fn default() -> Self {
        Self {
            drafter: "auto".to_string(),
            dflash_gguf: None,
            mtp: 0,
            mtp_gguf: None,
            draft_vocab: None,
            prompt_lookup: true,
        }
    }
}

impl UnifiedSpeculation {
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        require_object(v, "speculation")?;
        Ok(Self {
            drafter: json_choice(
                v,
                "drafter",
                "speculation",
                &["auto", "mtp", "dflash", "none"],
                "auto",
            )?,
            dflash_gguf: json_path(v, "dflash_gguf", "speculation")?,
            mtp: json_count(v, "mtp", "speculation", 0)?,
            mtp_gguf: json_path(v, "mtp_gguf", "speculation")?,
            draft_vocab: match v.get("draft_vocab").filter(|x| !x.is_null()) {
                None => None,
                Some(x) => Some(
                    x.as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            "speculation: \"draft_vocab\" must be a string or null".to_string()
                        })?
                        .to_string(),
                ),
            },
            prompt_lookup: json_bool(v, "prompt_lookup", "speculation")?.unwrap_or(true),
        })
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("drafter", JsonValue::Str(self.drafter.clone())),
            ("dflash_gguf", json_path_to_value(&self.dflash_gguf)),
            ("mtp", JsonValue::Int(self.mtp)),
            ("mtp_gguf", json_path_to_value(&self.mtp_gguf)),
            (
                "draft_vocab",
                match &self.draft_vocab {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
            ("prompt_lookup", JsonValue::Bool(self.prompt_lookup)),
        ])
    }
}

/// The unified `"vision"` section (§4.2): `{"mmproj": null|path, "row_cache_mib": N}`. The legacy
/// strata-vision / native-tower block (with `"exe"` or `"native"`) keeps its own parser in
/// `vision.rs`; this form adds the engine's row-cache budget and needs neither `exe` nor `mmproj`.
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedVision {
    /// MMProj GGUF path (None = no vision).
    pub mmproj: Option<PathBuf>,
    /// Row cache size in MiB (qwen4exp: `--vision-rows-mib`).
    pub row_cache_mib: i64,
}

impl Default for UnifiedVision {
    fn default() -> Self {
        Self {
            mmproj: None,
            row_cache_mib: 512,
        }
    }
}

impl UnifiedVision {
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        require_object(v, "vision")?;
        Ok(Self {
            mmproj: json_path(v, "mmproj", "vision")?,
            row_cache_mib: json_count(v, "row_cache_mib", "vision", 512)?,
        })
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("mmproj", json_path_to_value(&self.mmproj)),
            ("row_cache_mib", JsonValue::Int(self.row_cache_mib)),
        ])
    }
}

/// `"coresidency"` section (§4.2): same-box peer mesh policy (`crate::coresidency::Coordinator`).
/// Consumed by `ServiceState` to auto-discover peers and coordinate cooperative `SHRINK` calls;
/// not emitted as engine CLI args.
#[derive(Clone, Debug, PartialEq)]
pub struct UnifiedCoresidency {
    /// Enable co-residency peer mesh.
    pub enabled: bool,
    /// Priority: "normal", "high", "low".
    pub priority: String,
    /// Minimum headroom in GiB before admitting large prompts.
    pub min_headroom_gib: i64,
}

impl Default for UnifiedCoresidency {
    fn default() -> Self {
        Self {
            enabled: true,
            priority: "normal".to_string(),
            min_headroom_gib: 8,
        }
    }
}

impl UnifiedCoresidency {
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        require_object(v, "coresidency")?;
        Ok(Self {
            enabled: json_bool(v, "enabled", "coresidency")?.unwrap_or(true),
            priority: json_choice(
                v,
                "priority",
                "coresidency",
                &["normal", "high", "low"],
                "normal",
            )?,
            min_headroom_gib: json_count(v, "min_headroom_gib", "coresidency", 8)?,
        })
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("enabled", JsonValue::Bool(self.enabled)),
            ("priority", JsonValue::Str(self.priority.clone())),
            ("min_headroom_gib", JsonValue::Int(self.min_headroom_gib)),
        ])
    }
}

/// The typed sections of the unified run-config schema (§4.2). Each section is `None` when its
/// key is absent: legacy configs (no sections) emit exactly the args they always did, and an
/// explicit `engine_args`/`args` entry always wins over a section-emitted flag.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UnifiedSections {
    pub kv: Option<UnifiedKv>,
    pub experts: Option<UnifiedExperts>,
    pub cache: Option<UnifiedCache>,
    pub speculation: Option<UnifiedSpeculation>,
    pub vision: Option<UnifiedVision>,
    pub coresidency: Option<UnifiedCoresidency>,
}

impl UnifiedSections {
    /// The sections as JSON (round-trip of [`ServerConfig::from_json`]; also what the control
    /// endpoint writes back into `active.json`). Absent sections stay absent.
    pub fn to_json(&self) -> JsonValue {
        let mut entries: Vec<(&str, JsonValue)> = Vec::new();
        if let Some(k) = &self.kv {
            entries.push(("kv", k.to_json()));
        }
        if let Some(e) = &self.experts {
            entries.push(("experts", e.to_json()));
        }
        if let Some(c) = &self.cache {
            entries.push(("cache", c.to_json()));
        }
        if let Some(s) = &self.speculation {
            entries.push(("speculation", s.to_json()));
        }
        if let Some(v) = &self.vision {
            entries.push(("vision", v.to_json()));
        }
        if let Some(c) = &self.coresidency {
            entries.push(("coresidency", c.to_json()));
        }
        JsonValue::obj(entries)
    }

    fn from_json(val: &JsonValue) -> Result<Self, String> {
        Ok(Self {
            kv: val.get("kv").map(UnifiedKv::from_json).transpose()?,
            experts: val
                .get("experts")
                .map(UnifiedExperts::from_json)
                .transpose()?,
            cache: val.get("cache").map(UnifiedCache::from_json).transpose()?,
            speculation: val
                .get("speculation")
                .map(UnifiedSpeculation::from_json)
                .transpose()?,
            // The unified vision form is handled inline in `ServerConfig::from_json` (it shares the
            // `"vision"` key with the legacy block); only the other sections are parsed here.
            vision: None,
            coresidency: val
                .get("coresidency")
                .map(UnifiedCoresidency::from_json)
                .transpose()?,
        })
    }
}

/// Append `flag [value]` to engine args unless the flag is already there (the legacy
/// `engine_args` layer wins), mirroring how `--vision` and `--batch` are deduplicated.
fn push_engine_flag(args: &mut Vec<String>, flag: &str, value: Option<String>) {
    if args.iter().any(|a| a == flag) {
        return;
    }
    args.push(flag.to_string());
    if let Some(v) = value {
        args.push(v);
    }
}

/// Append an engine environment entry unless the config already set that key (explicit "env" wins).
fn push_engine_env(env: &mut Vec<(String, String)>, key: &str, value: String) {
    if value.is_empty() || env.iter().any(|(k, _)| k == key) {
        return;
    }
    env.push((key.to_string(), value));
}

impl ServerConfig {
    /// Emit canonical engine args from the typed §4.2 sections for the in-scope engines.
    /// Legacy `engine_args` always wins: flags already present are not duplicated or overridden.
    fn emit_unified_args(&mut self) {
        if self.engine_kind == EngineKind::Other {
            return; // no other models have configs/weights in scope (WORK_ORDER_PLAN §4.2)
        }

        // --- KV cache ---
        if let Some(kv) = &self.unified.kv {
            if kv.pool_tokens > 0 {
                push_engine_flag(
                    &mut self.engine_args,
                    "--kv-pool-tokens",
                    Some(kv.pool_tokens.to_string()),
                );
            }
            if kv.grow {
                push_engine_flag(&mut self.engine_args, "--kv-grow", None);
            } else if kv.grow_given {
                push_engine_flag(&mut self.engine_args, "--no-kv-grow", None);
            }
            if kv.idle_evict_s > 0 {
                push_engine_flag(
                    &mut self.engine_args,
                    "--kv-idle-evict",
                    Some(kv.idle_evict_s.to_string()),
                );
            }
            // --kv <format>: all four engines parse via `talus_mem::parse_kv_arg`.
            if kv.format != "auto" && kind_supports_kv_format(self.engine_kind) {
                push_engine_flag(&mut self.engine_args, "--kv", Some(kv.format.clone()));
            }
        }

        // --- Expert cache (all four Tier-1 MoE engines) ---
        if let Some(exp) = &self.unified.experts {
            if matches!(
                self.engine_kind,
                EngineKind::Qwen4Exp
                    | EngineKind::NemoChonk
                    | EngineKind::Gemma4
                    | EngineKind::Inkling2
            ) {
                push_engine_flag(
                    &mut self.engine_args,
                    "--expert-cache",
                    Some(exp.cache_slots.clone()),
                );
                if exp.mmap_cold && self.engine_kind == EngineKind::Qwen4Exp {
                    push_engine_flag(&mut self.engine_args, "--mmap-experts", None);
                }
                if exp.evict {
                    push_engine_flag(&mut self.engine_args, "--expert-evict", None);
                } else {
                    push_engine_flag(&mut self.engine_args, "--no-expert-evict", None);
                }
                if let Some(p) = &exp.profile {
                    push_engine_flag(&mut self.engine_args, "--expert-profile", Some(p.clone()));
                }
            }
        }

        // --- Conversation / prompt cache ---
        if let Some(cache) = &self.unified.cache {
            // All four primary engines parse --conversation-cache-* via
            // talus_state::parse_conv_cache_arg.
            if matches!(
                self.engine_kind,
                EngineKind::Qwen4Exp
                    | EngineKind::NemoChonk
                    | EngineKind::Gemma4
                    | EngineKind::Inkling2
            ) {
                if cache.conversations > 0 {
                    push_engine_flag(
                        &mut self.engine_args,
                        "--conversation-cache-slots",
                        Some(cache.conversations.to_string()),
                    );
                }
                if cache.ram_mib > 0 {
                    push_engine_flag(
                        &mut self.engine_args,
                        "--conversation-cache-mib",
                        Some(cache.ram_mib.to_string()),
                    );
                }
                if !cache.disk_dir.is_empty() {
                    push_engine_flag(
                        &mut self.engine_args,
                        "--conversation-cache-disk",
                        Some(cache.disk_dir.clone()),
                    );
                }
                if cache.disk_gib > 0 {
                    push_engine_flag(
                        &mut self.engine_args,
                        "--conversation-cache-disk-gib",
                        Some(cache.disk_gib.to_string()),
                    );
                }
                if cache.async_park {
                    push_engine_flag(&mut self.engine_args, "--conversation-cache-async", None);
                } else {
                    push_engine_flag(&mut self.engine_args, "--no-conversation-cache-async", None);
                }
            }
            push_engine_env(
                &mut self.engine_env,
                "TALUS_PCACHE_DISK",
                cache.disk_dir.clone(),
            );
            if cache.disk_gib > 0 {
                push_engine_env(
                    &mut self.engine_env,
                    "TALUS_PCACHE_DISK_GIB",
                    cache.disk_gib.to_string(),
                );
            }
        }

        // --- Speculation ---
        if let Some(spec) = &self.unified.speculation {
            match spec.drafter.as_str() {
                "mtp" | "dflash" => {
                    push_engine_flag(
                        &mut self.engine_args,
                        "--drafter",
                        Some(spec.drafter.clone()),
                    );
                }
                // --no-mtp: nemochonk and gemma4 parse it; qwen4exp does not.
                "none" if self.engine_kind != EngineKind::Qwen4Exp => {
                    push_engine_flag(&mut self.engine_args, "--no-mtp", None);
                }
                _ => {} // "auto" = engine default, no flag
            }
            if let Some(p) = &spec.dflash_gguf {
                push_engine_flag(
                    &mut self.engine_args,
                    "--dflash-gguf",
                    Some(p.display().to_string()),
                );
            }
            // MTP depth: nemochonk --mtp N / gemma4 --mtp N; qwen4exp has no depth flag.
            if spec.mtp > 0 && self.engine_kind != EngineKind::Qwen4Exp {
                push_engine_flag(&mut self.engine_args, "--mtp", Some(spec.mtp.to_string()));
            }
            // MTP GGUF: qwen4exp --mtp PATH; nemochonk/gemma4 --mtp-gguf PATH.
            if let Some(p) = &spec.mtp_gguf {
                let flag = if self.engine_kind == EngineKind::Qwen4Exp {
                    "--mtp"
                } else {
                    "--mtp-gguf"
                };
                push_engine_flag(&mut self.engine_args, flag, Some(p.display().to_string()));
            }
            // Draft vocab: qwen4exp --mtp-draft-vocab; nemochonk --mtp-draft-vocab (full/en/N only,
            // not a path); gemma4 --draft-vocab (talus-cli CliConfig).
            if let Some(v) = &spec.draft_vocab {
                match self.engine_kind {
                    EngineKind::Qwen4Exp => {
                        push_engine_flag(
                            &mut self.engine_args,
                            "--mtp-draft-vocab",
                            Some(v.clone()),
                        );
                    }
                    EngineKind::NemoChonk => {
                        // nemochonk's --mtp-draft-vocab parses full/en/N, not a file path.
                        if v == "full" || v == "en" || v.parse::<usize>().is_ok() {
                            push_engine_flag(
                                &mut self.engine_args,
                                "--mtp-draft-vocab",
                                Some(v.clone()),
                            );
                        }
                    }
                    EngineKind::Gemma4 => {
                        push_engine_flag(&mut self.engine_args, "--draft-vocab", Some(v.clone()));
                    }
                    EngineKind::Inkling2 | EngineKind::Other => {}
                }
            }
            // prompt_lookup: no engine flag yet on the three in-scope parsers; stored, not emitted.
        }

        // --- Vision (unified form) ---
        if let Some(v) = &self.unified.vision {
            if let Some(p) = &v.mmproj {
                // nemochonk and gemma4 take --mmproj PATH; qwen4exp reads TALUS_VISION_MM from the
                // engine environment (its native-tower convention, same as vision.rs's native path).
                match self.engine_kind {
                    EngineKind::Qwen4Exp => {
                        push_engine_env(
                            &mut self.engine_env,
                            "TALUS_VISION_MM",
                            p.display().to_string(),
                        );
                    }
                    _ => {
                        push_engine_flag(
                            &mut self.engine_args,
                            "--mmproj",
                            Some(p.display().to_string()),
                        );
                    }
                }
            }
            // row_cache_mib: unified --vision-rows-mib across all four Tier-1 VLM engines.
            if matches!(
                self.engine_kind,
                EngineKind::Qwen4Exp
                    | EngineKind::NemoChonk
                    | EngineKind::Gemma4
                    | EngineKind::Inkling2
            ) {
                push_engine_flag(
                    &mut self.engine_args,
                    "--vision-rows-mib",
                    Some(v.row_cache_mib.to_string()),
                );
            }
        }

        // --- Co-residency ---
        // No engine parses these keys yet (§5 peer registry is future work); stored on the config.
    }
}

fn kind_supports_kv_format(kind: EngineKind) -> bool {
    matches!(
        kind,
        EngineKind::Qwen4Exp | EngineKind::NemoChonk | EngineKind::Gemma4 | EngineKind::Inkling2
    )
}

/// Default cap on simultaneous HTTP connections. The engine runs one sequence at a time; this bounds the threads and
/// buffers that waiting clients (agents with parallel tool calls, the TUI, health checks) can hold.
pub const DEFAULT_MAX_CONNECTIONS: usize = 64;

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_name: String,
    pub model_aliases: Vec<String>,
    pub api_key: Option<String>,
    pub config_path: Option<PathBuf>,
    pub model_path: String,
    pub exe_path: Option<PathBuf>,
    pub cwd: Option<PathBuf>,
    pub log_path: Option<PathBuf>,
    /// Warm-up request before the port opens: prompt tokens; 0 = none. Config key `warmup_tokens`, env
    /// TALUS_WARMUP_TOKENS over it; default per model (see `default_warmup_tokens`).
    pub warmup_tokens: Option<usize>,
    pub tokenizer_path: Option<PathBuf>,
    pub chat_template_path: Option<PathBuf>,
    pub stop_tokens: Vec<String>,
    /// Response splitter's thought-channel markers; default Qwen's `<think>`/`</think>`.
    pub think_open: String,
    pub think_close: String,
    /// Armed streams start as content and arm reasoning only on encountering `think_open`.
    pub thinking_tagged: bool,
    pub max_context: usize,
    pub n_predict: i64,
    pub reasoning_effort: String,
    /// Accepted from older configs, not implemented: a warning at startup, no effect.
    pub reasoning_budget: usize,
    /// Rescue a tool call from unclosed reasoning. A call whose tags survive to the end of the
    /// turn is dispatched as a call rather than streaming out as thinking text; a budget stop
    /// (length or pool) declines the rescue, as the call would be incomplete.
    pub reasoning_recovery: bool,
    /// Repair a thought that ends on its own closer written as literal text
    /// (#1840/#1178, default off): reopen the thinking channel, refeed the
    /// closer as ordinary text, and hand the tokens back so the model keeps
    /// writing. Mid-pass swaps are capped at 64 per request; end-of-pass
    /// write-backs share the #1814 continuation budget.
    pub think_repair: bool,
    /// Read a bare `<function=` of a declared tool, or a call missing its `</tool_call>`, as the call (default on).
    pub tool_call_recovery: bool,
    /// Tighter `tool_call_recovery` (default off): a bare `<function=` only at the start of a line and outside code, a
    /// `<tool_call>` only outside code.
    pub tool_call_recovery_tight: bool,
    /// Shorten a `max_tokens` that exceeds the remaining context instead of rejecting with HTTP 400 (default `false`).
    pub fit_max_tokens: bool,
    pub anthropic_think_unasked: bool,
    pub sampling: SamplingParams,
    pub draft_max: usize,
    pub draft_p_min: f64,
    pub n_parallel: usize,
    pub kv_unified: bool,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub flash_attn: String,
    pub fit: String,
    pub ctx_shift: bool,
    /// Run a request that finds the engine to itself (no slot busy, nobody waiting) on the solo
    /// path - the fastest stream - rather than in a batch window; an arrival then drives the
    /// solo request into a slot (`serve/server.py`'s solo-if-idle give-way, their #1869 line of
    /// work). `false` keeps every eligible request in a slot from admission on (run config
    /// `"parallel_solo": false`, `--no-parallel-solo`).
    pub parallel_solo: bool,
    /// Adapt `STRATA_BATCH_DECODE_SHARE` dynamically while other requests are queued behind a
    /// prompt read (`--adaptive-decode-share`, `"adaptive_decode_share": true`). Default `false`
    /// keeps fixed `STRATA_BATCH_DECODE_SHARE` behavior.
    pub adaptive_decode_share: bool,
    pub slot_save_path: String,
    pub idle_unload_seconds: u64,
    pub mock_mode: bool,
    /// Test only: run a real (stub) engine on byte tokens when no tokenizer is configured (run config
    /// `"byte_tokenizer": true`). Without it a real engine needs the model's tokenizer.
    pub byte_tokenizer: bool,
    /// Most simultaneous HTTP connections (run config `"max_connections"`); more get a 503 at accept.
    pub max_connections: usize,
    pub mock_stdio_worker: bool,
    pub mock_scripts: Vec<String>,
    pub engine_args: Vec<String>,
    pub engine_env: Vec<(String, String)>,
    pub lib_dirs: Vec<String>,
    /// Vision / multimodal (run config `"vision"`, `vision.rs`): drives Strata's `strata-vision`
    /// encoder as a subprocess and feeds the engine GENI embeddings. `None` keeps the
    /// `image_url`-part 400 refusal; `Some` also adds `--vision` to `engine_args` when absent.
    pub vision: Option<crate::vision::VisionConfig>,
    /// talus-tui control directory (`--control-dir`): per-model run configs `<model-id>.json` and the generated
    /// `active.json`. `None` turns the control endpoint (`POST /v1/talus/apply`) off.
    pub control_dir: Option<PathBuf>,
    /// Which in-scope engine this config targets (run config `"engine"` / `"arch"`, §4.2). Drives
    /// which canonical flags [`ServerConfig::unified`] emits into `engine_args`.
    pub engine_kind: EngineKind,
    /// Typed sections of the unified schema (§4.2, Wave 2 S2.1): `kv`, `experts`, `cache`,
    /// `speculation`, `vision` (unified form), `coresidency`. Parsed from the run config and
    /// emitted as canonical engine args for the in-scope engines; an explicit `engine_args`
    /// entry always wins over a section-emitted flag.
    pub unified: UnifiedSections,
    /// The web UI's second HTTP listener (`--web-port`, run config `"web_port"`). Serves the embedded
    /// static UI and, for everything else, the same API as the main port in-process. `None` (the
    /// default) does not open it; bind failure at startup is fatal, like the main port's.
    pub web_port: Option<u16>,
    /// Generation endpoints are reachable from the web UI (`--no-web-chat`, run config
    /// `"web_chat": false`). Default `true`; `false` leaves the web port a monitor-and-control-only
    /// surface. The main port is never affected.
    pub web_chat: bool,
    pub raw_config: JsonValue,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let env_key = std::env::var("STRATA_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self {
            host: "127.0.0.1".to_string(),
            port: 8000,
            model_name: "qwen3.8-27b".to_string(),
            model_aliases: Vec::new(),
            api_key: env_key,
            config_path: None,
            model_path: String::new(),
            exe_path: None,
            cwd: None,
            log_path: None,
            warmup_tokens: None,
            tokenizer_path: None,
            chat_template_path: None,
            stop_tokens: Vec::new(),
            think_open: "<think>".to_string(),
            think_close: "</think>".to_string(),
            thinking_tagged: false,
            max_context: 32768,
            n_predict: 32768,
            reasoning_effort: "high".to_string(),
            reasoning_budget: 0,
            reasoning_recovery: true,
            think_repair: false,
            tool_call_recovery: true,
            tool_call_recovery_tight: false,
            fit_max_tokens: false,
            anthropic_think_unasked: false,
            sampling: SamplingParams::default(),
            draft_max: 0,
            draft_p_min: 0.75,
            n_parallel: 1,
            kv_unified: true,
            cache_type_k: "q8_0".to_string(),
            cache_type_v: "q8_0".to_string(),
            flash_attn: "on".to_string(),
            fit: "off".to_string(),
            ctx_shift: false,
            parallel_solo: true,
            adaptive_decode_share: false,
            slot_save_path: String::new(),
            idle_unload_seconds: 0,
            mock_mode: true,
            byte_tokenizer: false,
            max_connections: DEFAULT_MAX_CONNECTIONS,
            mock_stdio_worker: false,
            mock_scripts: Vec::new(),
            engine_args: Vec::new(),
            engine_env: Vec::new(),
            lib_dirs: Vec::new(),
            vision: None,
            control_dir: None,
            engine_kind: EngineKind::default(),
            unified: UnifiedSections::default(),
            web_port: None,
            web_chat: true,
            raw_config: JsonValue::empty_obj(),
        }
    }
}

/// Warm-up prompt size by model. Measured on the desktop, fresh server, first request: Flash-Next, GLM and
/// MiMo pay a first-use cost on it; 27B and Laguna gain nothing, so they load without one.
pub fn default_warmup_tokens(model_name: &str) -> usize {
    match model_name {
        "qwen3.8-flash-next" | "glm-5.3-flash" | "mimo-v2.6-flash" => WARMUP_TOKENS,
        _ => 0,
    }
}
/// 256 costs 1.4-2.1 s of load; 2048 costs 2.3-4.4 s and only GLM's first request gains more from it (-557 vs -440 ms).
pub const WARMUP_TOKENS: usize = 256;

pub fn default_model_name(arch: Option<&str>) -> &'static str {
    match arch.unwrap_or("") {
        "glm4_moe_lite" => "glm-4.8-flash",
        "laguna1" => "mimo-v2-pro",
        "qwen35moe" => "qwen3.8-35b-a3b",
        "qwen35" => "qwen3.8-27b",
        _ => "qwen3.8-27b",
    }
}

impl ServerConfig {
    pub fn from_json_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read config {}: {e}", path.display()))?;
        let val = JsonValue::parse(&text)
            .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
        let mut cfg = Self::from_json(&val)?;
        cfg.config_path = Some(path.to_path_buf());
        Ok(cfg)
    }

    pub fn from_json(val: &JsonValue) -> Result<Self, String> {
        if !val.is_object() {
            return Err("run config must be a JSON object".to_string());
        }
        let mut cfg = Self {
            raw_config: val.clone(),
            ..Self::default()
        };

        if let Some(h) = val.get_str("host").filter(|s| !s.trim().is_empty()) {
            cfg.host = h.trim().to_string();
        }
        if let Some(p) = val.get_u64("port") {
            if (1..=65535).contains(&p) {
                cfg.port = p as u16;
            }
        }
        if let Some(arch) = val.get_str("arch").filter(|s| !s.trim().is_empty()) {
            cfg.model_name = default_model_name(Some(arch.trim())).to_string();
        }
        // Engine detection for the unified sections (§4.2): an explicit "engine" key wins, then the
        // GGUF architecture name in "arch". Unknown engine names are refused (a typo must not silently
        // drop every typed section); an arch outside the three in-scope engines leaves emission off.
        if let Some(e) = val.get_str("engine").filter(|s| !s.trim().is_empty()) {
            cfg.engine_kind = EngineKind::from_name(e).ok_or_else(|| {
                format!(
                    "config \"engine\": unknown engine '{}' (expected qwen4exp, nemochonk, or gemma4)",
                    e.trim()
                )
            })?;
        } else if let Some(a) = val.get_str("arch").filter(|s| !s.trim().is_empty()) {
            cfg.engine_kind = EngineKind::from_name(a).unwrap_or(EngineKind::Other);
        }
        if let Some(m) = val.get_str("model_name").filter(|s| !s.trim().is_empty()) {
            cfg.model_name = m.trim().to_string();
        }
        if let Some(aliases) = val.get("model_aliases").or_else(|| val.get("aliases")) {
            if let Some(arr) = aliases.as_array() {
                for item in arr {
                    if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        if s != cfg.model_name && !cfg.model_aliases.iter().any(|a| a == s) {
                            cfg.model_aliases.push(s.to_string());
                        }
                    }
                }
            } else if let Some(s) = aliases.as_str() {
                for part in s.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty()
                        && trimmed != cfg.model_name
                        && !cfg.model_aliases.iter().any(|a| a == trimmed)
                    {
                        cfg.model_aliases.push(trimmed.to_string());
                    }
                }
            }
        }
        if let Some(mp) = val.get_str("model") {
            cfg.model_path = mp.to_string();
            if val.get_str("model_name").unwrap_or("").trim().is_empty()
                && val.get_str("arch").unwrap_or("").trim().is_empty()
                && !mp.is_empty()
            {
                if let Some(stem) = Path::new(mp).file_stem().and_then(|s| s.to_str()) {
                    cfg.model_name = stem.to_string();
                }
            }
        }
        if let Some(exe) = val.get_str("exe").filter(|s| !s.trim().is_empty()) {
            cfg.exe_path = Some(PathBuf::from(exe));
            cfg.mock_mode = false;
        }
        if let Some(cwd) = val.get_str("cwd").filter(|s| !s.trim().is_empty()) {
            cfg.cwd = Some(PathBuf::from(cwd));
        }
        if let Some(n) = val.get("warmup_tokens").and_then(|v| v.as_i64()) {
            cfg.warmup_tokens = Some(n.max(0) as usize);
        }
        if let Some(log) = val.get_str("log").filter(|s| !s.trim().is_empty()) {
            cfg.log_path = Some(PathBuf::from(log));
        }
        if let Some(tok) = val.get_str("tokenizer").filter(|s| !s.trim().is_empty()) {
            cfg.tokenizer_path = Some(PathBuf::from(tok));
        }
        if let Some(ct) = val
            .get_str("chat_template")
            .filter(|s| !s.trim().is_empty())
        {
            cfg.chat_template_path = Some(PathBuf::from(ct));
        }
        if let Some(stops) = val.get("stop_tokens").and_then(|v| v.as_array()) {
            for item in stops {
                if let Some(s) = item.as_str().filter(|s| !s.is_empty()) {
                    cfg.stop_tokens.push(s.to_string());
                }
            }
        }
        if let Some(t) = val.get_str("think_open").filter(|s| !s.trim().is_empty()) {
            cfg.think_open = t.to_string();
        }
        if let Some(t) = val.get_str("think_close").filter(|s| !s.trim().is_empty()) {
            cfg.think_close = t.to_string();
        }
        if let Some(t) = val.get_bool("thinking_tagged") {
            cfg.thinking_tagged = t;
        }
        if let Some(key) = val
            .get_str("api_key")
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.api_key = Some(key.to_string());
        }
        if let Some(c) = val
            .get_usize("context")
            .or_else(|| val.get_usize("ctx_size"))
            .or_else(|| val.get_usize("max_context"))
        {
            if c > 0 {
                cfg.max_context = c;
            }
        }
        if let Some(np) = val.get_i64("n_predict") {
            cfg.n_predict = np;
        }
        if let Some(re) = val
            .get_str("reasoning_effort")
            .filter(|s| !s.trim().is_empty())
        {
            cfg.reasoning_effort = re.trim().to_string();
        }
        if let Some(rb) = val
            .get_usize("reasoning_budget")
            .or_else(|| val.get_usize("reasoning_budget_tokens"))
        {
            cfg.reasoning_budget = rb;
        }
        // a value that is not a boolean ("false" as a string) used to be ignored, leaving the switch on
        for (key, slot) in [
            ("reasoning_recovery", &mut cfg.reasoning_recovery),
            ("think_repair", &mut cfg.think_repair),
            ("tool_call_recovery", &mut cfg.tool_call_recovery),
            (
                "tool_call_recovery_tight",
                &mut cfg.tool_call_recovery_tight,
            ),
        ] {
            if let Some(v) = val.get(key).filter(|v| !v.is_null()) {
                *slot = v
                    .as_bool()
                    .ok_or_else(|| format!("config \"{key}\" must be true or false"))?;
            }
        }
        // accepted for the old Python server's configs; this server has no such feature: say so
        if cfg.reasoning_budget > 0 {
            eprintln!(
                "[talus-server] warning: reasoning_budget_tokens is not implemented by this server and has no effect"
            );
        }
        if val
            .get("reasoning_loop_recovery")
            .is_some_and(JsonValue::is_truthy)
        {
            eprintln!(
                "[talus-server] warning: reasoning_loop_recovery is not implemented by this server and has no effect"
            );
        }
        if let Some(fmt) = val.get_bool("fit_max_tokens") {
            cfg.fit_max_tokens = fmt;
        }
        if let Some(at) = val.get_str("anthropic_thinking") {
            cfg.anthropic_think_unasked = at.trim().eq_ignore_ascii_case("auto");
        } else if let Some(at_b) = val.get_bool("anthropic_thinking") {
            cfg.anthropic_think_unasked = at_b;
        }
        if let Some(dm) = val.get_usize("draft_max") {
            cfg.draft_max = dm;
        }
        if let Some(dp) = val.get_f64("draft_p_min") {
            cfg.draft_p_min = dp;
        }
        if let Some(np) = val
            .get_usize("parallel")
            .or_else(|| val.get_usize("n_parallel"))
            .or_else(|| val.get_usize("batch"))
        {
            if np >= 1 {
                cfg.n_parallel = np;
            }
        }
        if let Some(ku) = val.get_bool("kv_unified") {
            cfg.kv_unified = ku;
        }
        if let Some(ck) = val.get_str("cache_type_k") {
            cfg.cache_type_k = ck.to_string();
        }
        if let Some(cv) = val.get_str("cache_type_v") {
            cfg.cache_type_v = cv.to_string();
        }
        if let Some(fa) = val.get_str("flash_attn") {
            cfg.flash_attn = fa.to_string();
        }
        if let Some(fit) = val.get_str("fit") {
            cfg.fit = fit.to_string();
        }
        if let Some(cs) = val.get_bool("ctx_shift") {
            cfg.ctx_shift = cs;
        }
        if let Some(ps) = val.get_bool("parallel_solo") {
            cfg.parallel_solo = ps;
        }
        if let Some(ads) = val.get_bool("adaptive_decode_share") {
            cfg.adaptive_decode_share = ads;
        }
        if let Some(sp) = val
            .get_str("slot_save_path")
            .or_else(|| val.get_str("session_dir"))
        {
            cfg.slot_save_path = sp.to_string();
        }
        if let Some(iu) = val
            .get_u64("idle_unload_seconds")
            .or_else(|| val.get_u64("idle_unload_s"))
        {
            cfg.idle_unload_seconds = iu;
        }

        // Sampling defaults from top-level or nested `sampling` object.
        let samp = val.get("sampling").unwrap_or(val);
        if let Some(t) = samp.get_f64("temperature") {
            cfg.sampling.temperature = t;
        }
        if let Some(tp) = samp.get_f64("top_p") {
            cfg.sampling.top_p = tp;
        }
        if let Some(tk) = samp.get_i64("top_k") {
            cfg.sampling.top_k = tk;
        }
        if let Some(mp) = samp.get_f64("min_p") {
            cfg.sampling.min_p = mp;
        }
        if let Some(rp) = samp.get_f64("repeat_penalty") {
            cfg.sampling.repeat_penalty = rp;
        }
        if let Some(pp) = samp.get_f64("presence_penalty") {
            cfg.sampling.presence_penalty = pp;
        }
        if let Some(fp) = samp.get_f64("frequency_penalty") {
            cfg.sampling.frequency_penalty = fp;
        }

        // Parse extra_args if present (matching serve/server.py _extra_arg)
        if let Some(extra) = val.get("extra_args").and_then(|v| v.as_array()) {
            let args: Vec<&str> = extra.iter().filter_map(|v| v.as_str()).collect();
            let mut i = 0;
            while i < args.len() {
                match args[i] {
                    "--draft-max" if i + 1 < args.len() => {
                        if let Ok(v) = args[i + 1].parse() {
                            cfg.draft_max = v;
                        }
                        i += 2;
                    }
                    "--draft-p-min" if i + 1 < args.len() => {
                        if let Ok(v) = args[i + 1].parse() {
                            cfg.draft_p_min = v;
                        }
                        i += 2;
                    }
                    "--parallel" | "-np" if i + 1 < args.len() => {
                        if let Ok(v) = args[i + 1].parse() {
                            cfg.n_parallel = v;
                        }
                        i += 2;
                    }
                    "--cache-type-k" | "-ctk" if i + 1 < args.len() => {
                        cfg.cache_type_k = args[i + 1].to_string();
                        i += 2;
                    }
                    "--cache-type-v" | "-ctv" if i + 1 < args.len() => {
                        cfg.cache_type_v = args[i + 1].to_string();
                        i += 2;
                    }
                    "--flash-attn" | "-fa" if i + 1 < args.len() => {
                        cfg.flash_attn = args[i + 1].to_string();
                        i += 2;
                    }
                    "--fit" if i + 1 < args.len() => {
                        cfg.fit = args[i + 1].to_string();
                        i += 2;
                    }
                    "--slot-save-path" if i + 1 < args.len() => {
                        cfg.slot_save_path = args[i + 1].to_string();
                        i += 2;
                    }
                    "--ctx-shift" => {
                        cfg.ctx_shift = true;
                        i += 1;
                    }
                    "--no-ctx-shift" => {
                        cfg.ctx_shift = false;
                        i += 1;
                    }
                    "--parallel-solo" => {
                        cfg.parallel_solo = true;
                        i += 1;
                    }
                    "--no-parallel-solo" => {
                        cfg.parallel_solo = false;
                        i += 1;
                    }
                    "--adaptive-decode-share" => {
                        cfg.adaptive_decode_share = true;
                        i += 1;
                    }
                    "--no-adaptive-decode-share" => {
                        cfg.adaptive_decode_share = false;
                        i += 1;
                    }
                    "--kv-unified" | "-kvu" => {
                        cfg.kv_unified = true;
                        i += 1;
                    }
                    _ => {
                        i += 1;
                    }
                }
            }
        }

        if let Some(cd) = val.get_str("control_dir").filter(|s| !s.trim().is_empty()) {
            cfg.control_dir = Some(PathBuf::from(cd.trim()));
        }
        // Both spellings of the web keys are accepted: the CLI flags are kebab-case
        // (--web-port, --no-web-chat), so a run config naturally grows "web-port" - and an
        // unknown key is dropped in silence, which would strand the UI off with no error.
        let web_port_key = val.get_u64("web_port").or_else(|| val.get_u64("web-port"));
        if let Some(wp) = web_port_key.and_then(|p| u16::try_from(p).ok()) {
            cfg.web_port = Some(wp);
        }
        let web_chat_key = val
            .get_bool("web_chat")
            .or_else(|| val.get_bool("web-chat"));
        if let Some(wc) = web_chat_key {
            cfg.web_chat = wc;
        }
        if val.get_bool("mock") == Some(true) {
            cfg.mock_mode = true;
        }
        if val.get_bool("byte_tokenizer") == Some(true) {
            cfg.byte_tokenizer = true;
        }
        if let Some(v) = val.get("max_connections").filter(|v| !v.is_null()) {
            cfg.max_connections = v
                .as_i64()
                .filter(|&n| n >= 1)
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| "max_connections: must be an integer >= 1".to_string())?;
        }
        if let Some(scripts) = val.get("mock_scripts").and_then(|v| v.as_array()) {
            for item in scripts {
                if let Some(s) = item.as_str() {
                    cfg.mock_scripts.push(s.to_string());
                }
            }
        }

        // Parse "args" or "engine_args" (matching serve/runconfig.py)
        if let Some(ea) = val
            .get("engine_args")
            .or_else(|| val.get("args"))
            .and_then(|v| v.as_array())
        {
            let raw_args: Vec<String> = ea
                .iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .collect();
            let mut i = 0;
            while i < raw_args.len() {
                match raw_args[i].as_str() {
                    "--reasoning-effort" if i + 1 < raw_args.len() => {
                        if val.get_str("reasoning_effort").is_none() {
                            cfg.reasoning_effort = raw_args[i + 1].clone();
                        }
                        i += 2;
                        continue;
                    }
                    "--max-context" | "--ctx" | "-c" if i + 1 < raw_args.len() => {
                        if let Ok(c) = raw_args[i + 1].parse::<usize>() {
                            if c > 0 {
                                cfg.max_context = c;
                            }
                        }
                        cfg.engine_args.push(raw_args[i].clone());
                        cfg.engine_args.push(raw_args[i + 1].clone());
                        i += 2;
                        continue;
                    }
                    "--model" | "-m" if i + 1 < raw_args.len() => {
                        if cfg.model_path.is_empty() {
                            cfg.model_path = raw_args[i + 1].clone();
                        }
                        cfg.engine_args.push(raw_args[i].clone());
                        cfg.engine_args.push(raw_args[i + 1].clone());
                        i += 2;
                        continue;
                    }
                    "--native" | "--pack" if i + 1 < raw_args.len() => {
                        if cfg.model_path.is_empty() {
                            cfg.model_path = raw_args[i + 1].clone();
                        }
                        cfg.engine_args.push(raw_args[i].clone());
                        cfg.engine_args.push(raw_args[i + 1].clone());
                        i += 2;
                        continue;
                    }
                    "--spec" if i + 1 < raw_args.len() => {
                        if let Ok(d) = raw_args[i + 1].parse::<usize>() {
                            if cfg.draft_max == 0 {
                                cfg.draft_max = d;
                            }
                        }
                        cfg.engine_args.push(raw_args[i].clone());
                        cfg.engine_args.push(raw_args[i + 1].clone());
                        i += 2;
                        continue;
                    }
                    "--batch" | "--slots" if i + 1 < raw_args.len() => {
                        if let Ok(n) = raw_args[i + 1].parse::<usize>() {
                            if n >= 1 {
                                cfg.n_parallel = n;
                            }
                        }
                        cfg.engine_args.push(raw_args[i].clone());
                        cfg.engine_args.push(raw_args[i + 1].clone());
                        i += 2;
                        continue;
                    }
                    _ => {
                        cfg.engine_args.push(raw_args[i].clone());
                        i += 1;
                    }
                }
            }
        }
        if cfg.n_parallel > 1
            && !cfg
                .engine_args
                .iter()
                .any(|a| a == "--batch" || a == "--slots")
        {
            cfg.engine_args.push("--batch".to_string());
            cfg.engine_args.push(cfg.n_parallel.to_string());
        }

        // Typed sections of the unified schema (§4.2), parsed strictly here; their emission into
        // engine args happens at the end (`emit_unified_args`) so an explicit `engine_args` entry
        // always wins. The unified "vision" form shares the `"vision"` key with the legacy block
        // and is parsed inline below (it must not be clobbered by this call).
        cfg.unified = UnifiedSections::from_json(val)?;

        // The optional "vision" block: either the strata-vision encoder subprocess, or "native":
        // true for the vision tower compiled into the engine's kernel library (vision.rs), or the
        // unified schema form (§4.2) `{"mmproj": null|path, "row_cache_mib": N}` - no encoder
        // binary, the engine loads the tower itself. Present = the engine must take GENI requests,
        // so `--vision` joins the args unless the config already carries it (mirrors
        // serve/server.py adding --vision for its Vision class).
        if let Some(vb) = val.get("vision") {
            if vb.get_str("exe").is_some() || vb.get_bool("native") == Some(true) {
                cfg.vision = Some(crate::vision::VisionConfig::from_json(vb)?);
                if !cfg.engine_args.iter().any(|a| a == "--vision") {
                    cfg.engine_args.push("--vision".to_string());
                }
            } else {
                cfg.unified.vision = Some(UnifiedVision::from_json(vb)?);
                // A unified block with weights arms vision; one that only budgets the row cache
                // (mmproj null) leaves the engine text-only, as no "vision" key was given.
                if cfg
                    .unified
                    .vision
                    .as_ref()
                    .is_some_and(|v| v.mmproj.is_some())
                    && !cfg.engine_args.iter().any(|a| a == "--vision")
                {
                    cfg.engine_args.push("--vision".to_string());
                }
            }
        }

        // Parse "env" object and "lib_dirs" array (matching serve/runconfig.py)
        if let Some(env_obj) = val.get("env").and_then(|v| v.as_object()) {
            for (k, v) in env_obj {
                let s = match v {
                    JsonValue::Str(s) => s.clone(),
                    other => other.to_json_string(),
                };
                cfg.engine_env.push((k.clone(), s));
            }
        }
        // The native vision tower (the "vision" block above): the tower reads its mmproj from
        // the engine's environment.  Both serve loops encode @raw pictures with it - the Rust
        // loop in-process, the C++ loop (which owns the batch slots) through the same
        // tk_vision calls - so nothing about native mode constrains --batch anymore.
        // After the config's own "env" so an explicit entry of either key wins, as for the
        // PCACHE keys below.
        if cfg.vision.as_ref().is_some_and(|v| v.native) {
            let mmproj = cfg
                .vision
                .as_ref()
                .map(|v| v.mmproj.display().to_string())
                .unwrap_or_default();
            // "max_rows" (optional): the engine's per-request image-row cap, under its own
            // environment name; unset keeps the engine's default.
            let max_rows = cfg
                .vision
                .as_ref()
                .and_then(|v| v.max_rows)
                .map(|n| n.to_string());
            for (k, v) in [
                ("TALUS_VISION_MM", mmproj),
                ("TALUS_FN_RUST_VISION", "1".to_string()),
                ("TALUS_VISION_MAX_ROWS", max_rows.unwrap_or_default()),
            ] {
                if !v.is_empty() && !cfg.engine_env.iter().any(|(ek, _)| ek == k) {
                    cfg.engine_env.push((k.to_string(), v));
                }
            }
        }
        // Disk tier of the prompt cache: run-config keys for the engine's TALUS_PCACHE_DISK* environment
        // ("prompt_cache_disk": "auto" | folder | false, "prompt_cache_disk_gib": N). An explicit "env" entry wins.
        let disk = match val.get("prompt_cache_disk") {
            Some(JsonValue::Str(s)) => Some(s.clone()),
            Some(JsonValue::Bool(true)) => Some("auto".to_string()),
            Some(JsonValue::Bool(false)) => Some("off".to_string()),
            _ => None,
        };
        let disk_gib = val
            .get("prompt_cache_disk_gib")
            .and_then(|v| v.as_f64())
            .map(|g| format!("{g}"));
        for (k, v) in [
            ("TALUS_PCACHE_DISK", disk),
            ("TALUS_PCACHE_DISK_GIB", disk_gib),
        ] {
            if let Some(v) = v {
                if !cfg.engine_env.iter().any(|(ek, _)| ek == k) {
                    cfg.engine_env.push((k.to_string(), v));
                }
            }
        }
        if let Some(libs) = val.get("lib_dirs").and_then(|v| v.as_array()) {
            for item in libs {
                if let Some(s) = item.as_str().filter(|s| !s.is_empty()) {
                    cfg.lib_dirs.push(s.to_string());
                }
            }
            if !cfg.lib_dirs.is_empty() {
                let joined = cfg.lib_dirs.join(":");
                let existing = cfg
                    .engine_env
                    .iter()
                    .find(|(k, _)| k == "LD_LIBRARY_PATH")
                    .map(|(_, v)| v.clone())
                    .or_else(|| std::env::var("LD_LIBRARY_PATH").ok());
                let full_ld = match existing.filter(|s| !s.is_empty()) {
                    Some(prev) => format!("{joined}:{prev}"),
                    None => joined,
                };
                if let Some(slot) = cfg
                    .engine_env
                    .iter_mut()
                    .find(|(k, _)| k == "LD_LIBRARY_PATH")
                {
                    slot.1 = full_ld;
                } else {
                    cfg.engine_env
                        .push(("LD_LIBRARY_PATH".to_string(), full_ld));
                }
            }
        }

        // Auto-detect engine kind from GGUF `general.architecture` if neither "engine" nor "arch"
        // was set explicitly in the JSON config.
        if cfg.engine_kind == EngineKind::Other
            && val.get_str("engine").is_none()
            && val.get_str("arch").is_none()
        {
            if let Some(gguf) = crate::gguf_meta::model_gguf(&cfg.engine_args, &cfg.model_path) {
                let resolved = if gguf.is_absolute() {
                    gguf
                } else if let Some(cwd) = cfg.cwd.as_deref() {
                    cwd.join(gguf)
                } else {
                    gguf
                };
                if let Some(arch) = crate::gguf_meta::general_architecture(&resolved) {
                    if let Some(kind) = EngineKind::from_name(&arch) {
                        cfg.engine_kind = kind;
                    }
                }
            }
        }

        // Last: the typed sections become canonical engine args for the in-scope engines; every
        // flag already present in `engine_args` (the legacy layer) wins over a section emission.
        cfg.emit_unified_args();

        Ok(cfg)
    }

    pub fn parse_cli_args<I, S>(args: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let argv: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
        let mut config_path: Option<PathBuf> = None;
        let mut host_override: Option<String> = None;
        let mut port_override: Option<u16> = None;
        let mut model_name_override: Option<String> = None;
        let mut model_aliases_override: Vec<String> = Vec::new();
        let mut api_key_override: Option<String> = None;
        let mut max_context_override: Option<usize> = None;
        let mut slot_save_override: Option<String> = None;
        let mut model_path_override: Option<String> = None;
        let mut tokenizer_override: Option<PathBuf> = None;
        let mut chat_template_override: Option<PathBuf> = None;
        let mut idle_unload_override: Option<u64> = None;
        let mut fit_max_tokens_override: Option<bool> = None;
        let mut adaptive_decode_share_override: Option<bool> = None;
        let mut mock_override: Option<bool> = None;
        let mut mock_stdio_worker = false;
        let mut mock_scripts_override: Vec<String> = Vec::new();
        let mut extra_engine_args: Vec<String> = Vec::new();
        let mut control_dir_override: Option<PathBuf> = None;
        let mut web_port_override: Option<u16> = None;
        let mut no_web_chat = false;

        let mut i = 0;
        while i < argv.len() {
            match argv[i].as_str() {
                "--config" | "-c" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--config requires a path")?;
                    config_path = Some(PathBuf::from(val));
                }
                "--host" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--host requires a value")?;
                    host_override = Some(val.clone());
                }
                "--port" | "-p" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--port requires a value")?;
                    let p: u16 = val
                        .parse()
                        .map_err(|_| format!("invalid --port value: {val}"))?;
                    port_override = Some(p);
                }
                "--model" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--model requires a path")?;
                    model_path_override = Some(val.clone());
                }
                "--tokenizer" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--tokenizer requires a path")?;
                    tokenizer_override = Some(PathBuf::from(val));
                }
                "--chat-template" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--chat-template requires a path")?;
                    chat_template_override = Some(PathBuf::from(val));
                }
                "--model-name" | "--alias" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--model-name requires a value")?;
                    if model_name_override.is_none() {
                        model_name_override = Some(val.clone());
                    } else {
                        model_aliases_override.push(val.clone());
                    }
                }
                "--model-alias" | "--model-aliases" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--model-alias requires a value")?;
                    for part in val.split(',') {
                        let trimmed = part.trim();
                        if !trimmed.is_empty() {
                            model_aliases_override.push(trimmed.to_string());
                        }
                    }
                }
                "--api-key" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--api-key requires a value")?;
                    let trimmed = val.trim().to_string();
                    if trimmed.is_empty() {
                        return Err("an API key was given but it is empty".to_string());
                    }
                    api_key_override = Some(trimmed);
                }
                "--context" | "--ctx-size" | "--max-context" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--context requires a value")?;
                    let c: usize = val
                        .parse()
                        .map_err(|_| format!("invalid --context value: {val}"))?;
                    max_context_override = Some(c);
                }
                "--idle-unload" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--idle-unload requires a value")?;
                    let secs: u64 = val
                        .parse()
                        .map_err(|_| format!("invalid --idle-unload value: {val}"))?;
                    idle_unload_override = Some(secs);
                }
                "--slot-save-path" | "--session-dir" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--slot-save-path requires a path")?;
                    slot_save_override = Some(val.clone());
                }
                "--engine" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--engine requires a value")?;
                    match val.as_str() {
                        "mock" => mock_override = Some(true),
                        "strata" => mock_override = Some(false),
                        other => {
                            // Treat a path to an engine executable as exe_path
                            if Path::new(other).exists() || other.contains('/') {
                                mock_override = Some(false);
                                extra_engine_args.insert(0, format!("__EXE__:{other}"));
                            } else {
                                return Err(format!("invalid --engine value: {other}"));
                            }
                        }
                    }
                }
                "--control-dir" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--control-dir requires a path")?;
                    control_dir_override = Some(PathBuf::from(val));
                }
                "--web-port" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--web-port requires a value")?;
                    let p: u16 = val
                        .parse()
                        .map_err(|_| format!("invalid --web-port value: {val}"))?;
                    web_port_override = Some(p);
                }
                "--no-web-chat" => {
                    no_web_chat = true;
                }
                "--fit-max-tokens" => {
                    fit_max_tokens_override = Some(true);
                }
                "--no-fit-max-tokens" => {
                    fit_max_tokens_override = Some(false);
                }
                "--adaptive-decode-share" => {
                    adaptive_decode_share_override = Some(true);
                }
                "--no-adaptive-decode-share" => {
                    adaptive_decode_share_override = Some(false);
                }
                "--mock" => {
                    mock_override = Some(true);
                }
                "--mock-stdio-worker" | "--serve" => {
                    mock_stdio_worker = true;
                }
                "--mock-script" | "--script" => {
                    i += 1;
                    let val = argv.get(i).ok_or("--script requires a value")?;
                    mock_scripts_override.push(val.clone());
                }
                flag @ ("--mtp-gguf"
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
                | "--kv-resident"
                | "--kv-pool-tokens"
                | "--kv-grow-policy"
                | "--kv-grow-step"
                | "--kv-grow-initial"
                | "--kv-retain-rows"
                | "--kv-idle-evict"
                | "--conversation-cache-mib"
                | "--conversation-cache-slots"
                | "--conversation-cache-min-tokens"
                | "--conversation-cache-min-free-mib"
                | "--conversation-cache-disk"
                | "--conversation-cache-disk-gib"
                | "--conversation-cache-disk-min-tokens"
                | "--batch"
                | "--slots"
                | "--batch-groups"
                | "--expert-cache"
                | "--expert-io"
                | "--expert-min-free-mib"
                | "--expert-min-slots"
                | "--expert-profile"
                | "--expert-slots"
                | "--resident-budget-gib") => {
                    i += 1;
                    let val = argv
                        .get(i)
                        .ok_or_else(|| format!("{flag} requires a value"))?;
                    extra_engine_args.push(flag.to_string());
                    extra_engine_args.push(val.clone());
                }
                flag @ ("--resident-experts"
                | "--mmap-experts"
                | "--no-mtp"
                | "--no-ngram"
                | "--pin-arena"
                | "--kv-grow"
                | "--no-kv-grow"
                | "--batch-mtp"
                | "--conversation-cache-async"
                | "--no-conversation-cache-async"
                | "--expert-evict"
                | "--no-expert-evict") => {
                    extra_engine_args.push(flag.to_string());
                }
                other if !other.starts_with('-') && config_path.is_none() => {
                    config_path = Some(PathBuf::from(other));
                }
                other => {
                    return Err(format!("unrecognized argument: {other}"));
                }
            }
            i += 1;
        }

        // With a control directory and no run config, serve what talus-tui applied last (`active.json`).
        if config_path.is_none() {
            if let Some(active) = control_dir_override
                .as_ref()
                .map(|d| d.join(crate::control::ACTIVE_CONFIG))
                .filter(|p| p.exists())
            {
                config_path = Some(active);
            }
        }

        let mut cfg = if let Some(ref p) = config_path {
            Self::from_json_file(p)?
        } else {
            Self::default()
        };

        if let Some(h) = host_override {
            cfg.host = h;
        }
        if let Some(p) = port_override {
            cfg.port = p;
        }
        if let Some(mp) = model_path_override {
            cfg.model_path = mp;
        }
        if let Some(tok) = tokenizer_override {
            cfg.tokenizer_path = Some(tok);
        }
        if let Some(ct) = chat_template_override {
            cfg.chat_template_path = Some(ct);
        }
        if let Some(iu) = idle_unload_override {
            cfg.idle_unload_seconds = iu;
        }
        if let Some(fmt) = fit_max_tokens_override {
            cfg.fit_max_tokens = fmt;
        }
        if let Some(ads) = adaptive_decode_share_override {
            cfg.adaptive_decode_share = ads;
        }
        if let Some(m) = model_name_override {
            cfg.model_name = m;
        }
        for alias in model_aliases_override {
            if alias != cfg.model_name && !cfg.model_aliases.contains(&alias) {
                cfg.model_aliases.push(alias);
            }
        }
        if api_key_override.is_some() {
            cfg.api_key = api_key_override;
        } else if let Ok(env_key) = std::env::var("STRATA_API_KEY") {
            let trimmed = env_key.trim().to_string();
            if trimmed.is_empty() {
                return Err("an API key was given but it is empty".to_string());
            }
            cfg.api_key = Some(trimmed);
        }
        if let Some(c) = max_context_override {
            cfg.max_context = c;
            // Also update or append --max-context in engine_args if engine_args is non-empty
            if !cfg.engine_args.is_empty() {
                let mut found = false;
                let mut idx = 0;
                while idx + 1 < cfg.engine_args.len() {
                    if matches!(
                        cfg.engine_args[idx].as_str(),
                        "--max-context" | "--ctx" | "-c"
                    ) {
                        cfg.engine_args[idx + 1] = c.to_string();
                        found = true;
                        break;
                    }
                    idx += 1;
                }
                if !found {
                    cfg.engine_args.push("--max-context".to_string());
                    cfg.engine_args.push(c.to_string());
                }
            }
        }
        if let Some(sp) = slot_save_override {
            cfg.slot_save_path = sp;
        }
        if let Some(m) = mock_override {
            cfg.mock_mode = m;
        }
        let mut idx = 0;
        while idx < extra_engine_args.len() {
            if let Some(exe) = extra_engine_args[idx].strip_prefix("__EXE__:") {
                cfg.exe_path = Some(PathBuf::from(exe));
                idx += 1;
            } else {
                if matches!(extra_engine_args[idx].as_str(), "--batch" | "--slots") {
                    if let Some(n) = extra_engine_args
                        .get(idx + 1)
                        .and_then(|v| v.parse::<usize>().ok())
                    {
                        if n >= 1 {
                            cfg.n_parallel = n;
                        }
                    }
                }
                cfg.engine_args.push(extra_engine_args[idx].clone());
                idx += 1;
            }
        }
        if !mock_scripts_override.is_empty() {
            cfg.mock_scripts = mock_scripts_override;
        }
        cfg.mock_stdio_worker = mock_stdio_worker;
        if control_dir_override.is_some() {
            cfg.control_dir = control_dir_override;
        }
        if web_port_override.is_some() {
            cfg.web_port = web_port_override;
        }
        if no_web_chat {
            cfg.web_chat = false;
        }
        Ok(cfg)
    }

    pub fn matches_model(&self, requested: Option<&str>) -> bool {
        let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
            return true;
        };
        if req == self.model_name || req == "default" {
            return true;
        }
        self.model_aliases.iter().any(|a| a == req)
    }

    pub fn all_model_names(&self) -> Vec<String> {
        let mut names = vec![self.model_name.clone()];
        for a in &self.model_aliases {
            if !names.contains(a) {
                names.push(a.clone());
            }
        }
        names
    }
}

#[cfg(test)]
mod web_key_tests {
    use super::*;

    fn cfg_for(json: &str) -> ServerConfig {
        let val = JsonValue::parse(json).expect("valid json");
        ServerConfig::from_json(&val).expect("parses")
    }

    #[test]
    fn run_config_accepts_both_web_key_spellings() {
        // The CLI flags are kebab-case, so "web-port" in a run config is the natural spelling -
        // and unknown keys are dropped silently, so it must parse or the UI strands itself off.
        let snake = cfg_for(r#"{"web_port": 8084, "web_chat": false}"#);
        assert_eq!(snake.web_port, Some(8084));
        assert!(!snake.web_chat);
        let kebab = cfg_for(r#"{"web-port": 8085, "web-chat": false}"#);
        assert_eq!(kebab.web_port, Some(8085));
        assert!(!kebab.web_chat);
        // Absent stays absent: the default server opens no web listener.
        let none = cfg_for("{}");
        assert_eq!(none.web_port, None);
        assert!(none.web_chat);
    }
}
