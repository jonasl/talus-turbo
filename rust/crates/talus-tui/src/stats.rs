//! The status snapshot from `GET /v1/talus/status`, and the numbers the status screen derives from it.

use serde_json::Value;
use talus_presets::Selection;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Request {
    pub slot: usize,
    pub prompt_tokens: u64,
    pub reused: u64,
    pub output_tokens: u64,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub ttft_ms: f64,
    /// The engine's measured time inside the vision path for this request
    /// (`vision_ms` on the `BPDONE` wire token), absent for text-only ones.
    pub vision_ms: f64,
    pub drafts: u64,
    pub accepted: u64,
    pub finish: String,
}

/// Physical ceilings for the rates the TUI renders, generous by design: a
/// figure past these means the timing it was derived from excludes part of
/// the request (a queue, park or checkpoint window the millisecond fields
/// never covered), so the rate is not shown rather than shown wrong. On this
/// APU a full cold prefill runs at ~1,500 t/s and MTP-boosted decode peaks
/// near 300 t/s.
// Two ceilings, two duties.  A DERIVED rate - history's token count
// divided by history's stored milliseconds, the Recent table's raw
// fields - is a claim about honest compute and stays bound to that
// story: the 261,111 t/s figure was a chunk window missing the
// queue that led to it, and no gauge ever showed it.  A MEASURED
// figure, the gauge's own last reading held across the phase
// boundary, answers to a different physics: a checkpoint restore
// recounts a whole cached conversation through the very progress
// lines the gauge divides, at replay speeds two orders of
// magnitude above compute.  Held verbatim, replay is what the gauge
// last showed; the wire's figures are the stream's own measurements
// by construction (the clearing and the active-window rule see to
// that), so a compute cap on them only strangles legitimate
// history.  The measured bound sits an order past any replay seen.
pub const MAX_PROMPT_TPS: f64 = 4_000.0;
pub const MAX_REPLAY_PROMPT_TPS: f64 = 500_000.0;
pub const MAX_DECODE_TPS: f64 = 1000.0;

impl Request {
    /// Answer (decode) speed in tokens per second, plausibility-filtered.
    pub fn decode_tps(&self) -> Option<f64> {
        (self.decode_ms > 0.0 && self.output_tokens > 1)
            .then(|| self.output_tokens as f64 * 1000.0 / self.decode_ms)
            .filter(|v| *v <= MAX_DECODE_TPS)
    }

    /// Prompt reading speed over the tokens actually read (reused tokens
    /// excluded), plausibility-filtered.
    pub fn prompt_tps(&self) -> Option<f64> {
        let fresh = self.prompt_tokens.saturating_sub(self.reused);
        (self.prompt_ms > 0.0 && fresh > 0)
            .then(|| fresh as f64 * 1000.0 / self.prompt_ms)
            .filter(|v| *v <= MAX_PROMPT_TPS)
    }

    pub fn acceptance(&self) -> Option<f64> {
        (self.drafts > 0).then(|| self.accepted as f64 / self.drafts as f64)
    }
}

/// What the vision path holds in unified memory. The row cache's pages and
/// the tower's residency are host-backed on the APU, so these are claims on
/// the same pool the KV cells and the OS `MemAvailable` figure draw from -
/// which is why the pane shows them beside the memory line and not in a
/// device corner. Every field is absent until its measurement exists: the
/// row and tower figures require the engine to report (`VROW`, emitted when
/// the tower loads), the picture counts a configured server-side encoder.
/// The picture cache spares an encode pass either way; `picture_store` says what
/// its entries physically are (`files` on disk, `ram` geometry) and
/// `picture_bytes` exists only where they cost disk.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VisionInfo {
    pub row_bytes: Option<u64>,
    pub row_cap: Option<u64>,
    pub row_entries: Option<u64>,
    pub row_hits: Option<u64>,
    pub tower_bytes: Option<u64>,
    pub floor_bytes: Option<u64>,
    pub picture_entries: Option<u64>,
    pub picture_cap: Option<u64>,
    /// `files` or `ram`: what the picture cache's entries physically are.
    pub picture_store: Option<String>,
    /// The cache directory's bytes; only a `files` store has them.
    pub picture_bytes: Option<u64>,
    /// The V4 whole-video frame cache's entries and cap, and its byte
    /// footprint (docs/VIDEO.md V5 observability).
    pub video_entries: Option<u64>,
    pub video_cap: Option<u64>,
    pub video_bytes: Option<u64>,
    /// Which encoder the server runs: `native` (the engine's own tower) or
    /// `subprocess` (a helper writing `.sve` files).
    pub encoder: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Totals {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub drafts_offered: u64,
    pub drafts_accepted: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AppliedSelection {
    pub model: String,
    pub level: String,
    pub choices: Selection,
    pub bind: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KvPoolSnapshot {
    pub cells: u64,
    pub free: u64,
    pub main: u64,
    pub slots: Vec<u64>,
}

impl KvPoolSnapshot {
    /// The cells the pool itself attributes to slot sessions, summed over its
    /// per-slot array - the same commit ledger the `allocated` gauge figure is
    /// read from, which is the ledger the gauge's bracket quotes.  `None`
    /// when the engine's POOL line carried no per-slot array at all:
    /// absence, not zero.
    pub fn held(&self) -> Option<u64> {
        (!self.slots.is_empty()).then(|| self.slots.iter().sum())
    }

    /// Allocated KV rows shown by the gauge.
    ///
    /// Newer engines put resident capacity in `main`/`slots`; older engines' `cells - free`
    /// figure is the compatibility fallback when there is no per-session ledger to read.  Do not
    /// clamp this value: an oversubscribed ledger is useful precisely because it exceeds `cells`.
    pub fn allocated(&self) -> u64 {
        if !self.slots.is_empty() || self.main > 0 {
            self.main.saturating_add(
                self.slots
                    .iter()
                    .fold(0u64, |sum, &n| sum.saturating_add(n)),
            )
        } else {
            self.cells.saturating_sub(self.free)
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SlotStatus {
    #[default]
    Idle,
    Prefill,
    Decoding,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotInfo {
    pub id: usize,
    pub name: String,
    pub status: SlotStatus,
    pub ctx_in_use: u64,
    pub ctx_max: u64,
    pub cache_reused: u64,
    pub prompt_tokens: u64,
    pub gen_tokens: u64,
    pub prompt_tps: Option<f64>,
    pub decode_tps: Option<f64>,
    /// The stream's reused tokens cover its whole prompt (`cache_n` against
    /// `prompt_tokens`): no fresh token ever crossed the window, so no prefill
    /// rate exists to show - the stats line answers with 🚀 instead of a dash.
    pub prefill_cached: bool,
    pub ttft_ms: Option<f64>,
    pub acceptance: Option<f64>,
    /// Seconds until the running prefill finishes, from the server's own
    /// coherent sample (done/total/rate measured together). None = no
    /// server-side estimate, which the bar shows as no ETA rather than a
    /// client-side division of numbers that never shared a clock.
    pub prefill_eta_s: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snapshot {
    pub model: String,
    /// Catalog id of the served model, when the server knows it.
    pub preset: Option<String>,
    pub state: String,
    pub loaded: bool,
    /// Whether the loaded engine advertises on-demand idle cache eviction.
    pub cache_evict: bool,
    pub running: u64,
    pub queued: u64,
    pub uptime_s: u64,
    pub ctx_max: u64,
    pub ctx_in_use: u64,
    pub kv_pool: Option<KvPoolSnapshot>,
    pub n_parallel: usize,
    pub slots: Vec<SlotInfo>,
    pub live_decode_tps: Option<f64>,
    pub live_prompt_tps: Option<f64>,
    pub mem_avail_gib: Option<f64>,
    pub mem_total_gib: Option<f64>,
    /// The instance's own memory footprint (status `footprint`), in bytes: the
    /// conservative total plus its per-category buckets. None against a server
    /// that does not report it.
    pub footprint: Option<FootprintInfo>,
    /// What the vision path holds in unified memory, as reported on the
    /// engine's `VROW` wire line and the server's own counts (status `vision`).
    /// Every field is absent until its measurement exists: no engine report
    /// before the tower loads, no picture cache until an encoder is configured.
    pub vision: Option<VisionInfo>,
    pub totals: Totals,
    /// Newest first.
    pub recent: Vec<Request>,
    pub host: String,
    pub port: u16,
    pub api_key: bool,
    pub api_key_from_env: bool,
    pub control_enabled: bool,
    pub selection: Option<AppliedSelection>,
    /// The last applied settings that failed to start (the server went back to the previous ones).
    pub last_error: Option<String>,
    /// Engine crashes and automatic restarts (status `engine.health`).
    pub engine_crashes: u64,
    pub engine_restarts: u64,
    /// Why the engine stays down (crash-loop cap); None while it may restart.
    pub engine_down: Option<String>,
}

/// The instance's own host-memory footprint, as the status `footprint` object reports it:
/// every figure in bytes, each absent until its measurement exists. `total_bytes` is what a
/// kill would (conservatively) return to `MemAvailable`; the buckets price it by category and
/// `other_bytes` is the remainder, so they add up to the total.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FootprintInfo {
    pub total_bytes: Option<u64>,
    pub engine_bytes: Option<u64>,
    pub server_bytes: Option<u64>,
    pub weights_bytes: Option<u64>,
    /// The engine's prefill scratch arena (gemma4: the named untracked device hold).
    pub scratch_bytes: Option<u64>,
    pub expert_cache_bytes: Option<u64>,
    pub experts_host_bytes: Option<u64>,
    pub slot_session_bytes: Option<u64>,
    /// The verifiers' window-buffer arenas (`verify_mib`): fixed engine-side device machinery
    /// every slot shares, priced on its own line.
    pub verify_bytes: Option<u64>,
    /// The packed decode copies' extra device bytes (`packed_mib`): Q8_0/Q6_K fast-decode copies.
    pub packed_bytes: Option<u64>,
    /// The HC-Q8 hyper-connection projections' extra device bytes (`hc_q8_mib`).
    pub hc_q8_bytes: Option<u64>,
    /// The prompt path's own device buffers (`prefill_mib`): 0 when it lends expert-cache slots.
    pub prefill_bytes: Option<u64>,
    /// The GPU compute stack's untracked device hold: engine GTT minus the device-side buckets.
    pub rocm_kernels_bytes: Option<u64>,
    /// Host runtime overhead: RssAnon less the conversation cache (HIP context, stacks, allocator).
    pub runtime_bytes: Option<u64>,
    pub file_pages_bytes: Option<u64>,
    pub ple_bytes: Option<u64>,
    pub conv_cache_bytes: Option<u64>,
    pub kv_bytes: Option<u64>,
    /// Generic speculative drafter (for example Inkling2's DSpark/FEAG3),
    /// separate from the MTP and DFlash families used by other engines.
    pub drafter_bytes: Option<u64>,
    pub mtp_bytes: Option<u64>,
    pub dflash_bytes: Option<u64>,
    pub vision_tower_bytes: Option<u64>,
    pub vision_rows_bytes: Option<u64>,
    pub server_video_bytes: Option<u64>,
    pub other_bytes: Option<u64>,
}

pub fn parse_footprint(v: &Value) -> Option<FootprintInfo> {
    Some(FootprintInfo {
        total_bytes: ou(v, "total_bytes"),
        engine_bytes: ou(v, "engine_bytes"),
        server_bytes: ou(v, "server_bytes"),
        weights_bytes: ou(v, "weights_bytes"),
        scratch_bytes: ou(v, "scratch_bytes"),
        expert_cache_bytes: ou(v, "expert_cache_bytes"),
        experts_host_bytes: ou(v, "experts_host_bytes"),
        slot_session_bytes: ou(v, "slot_session_bytes"),
        verify_bytes: ou(v, "verify_bytes"),
        packed_bytes: ou(v, "packed_bytes"),
        hc_q8_bytes: ou(v, "hc_q8_bytes"),
        prefill_bytes: ou(v, "prefill_bytes"),
        rocm_kernels_bytes: ou(v, "rocm_kernels_bytes"),
        runtime_bytes: ou(v, "runtime_bytes"),
        file_pages_bytes: ou(v, "file_pages_bytes"),
        ple_bytes: ou(v, "ple_bytes"),
        conv_cache_bytes: ou(v, "conv_cache_bytes"),
        kv_bytes: ou(v, "kv_bytes"),
        drafter_bytes: ou(v, "drafter_bytes"),
        mtp_bytes: ou(v, "mtp_bytes"),
        dflash_bytes: ou(v, "dflash_bytes"),
        vision_tower_bytes: ou(v, "vision_tower_bytes"),
        vision_rows_bytes: ou(v, "vision_rows_bytes"),
        server_video_bytes: ou(v, "server_video_bytes"),
        other_bytes: ou(v, "other_bytes"),
    })
}

fn u(v: &Value, k: &str) -> u64 {
    v.get(k).and_then(Value::as_u64).unwrap_or(0)
}

fn f(v: &Value, k: &str) -> f64 {
    v.get(k).and_then(Value::as_f64).unwrap_or(0.0)
}

/// Optional unsigned field: absent is absent, not zero. The vision surface
/// shows `-` for figures its reporter has not taken yet.
fn ou(v: &Value, k: &str) -> Option<u64> {
    v.get(k).and_then(Value::as_u64)
}

fn s(v: &Value, k: &str) -> String {
    v.get(k)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

pub fn parse_selection(v: &Value) -> Option<AppliedSelection> {
    let model = v.get("model")?.as_str()?.to_string();
    let choices = v
        .get("choices")
        .and_then(Value::as_object)
        .map(|o| {
            o.iter()
                .filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_string())))
                .collect()
        })
        .unwrap_or_default();
    Some(AppliedSelection {
        model,
        level: s(v, "level"),
        choices,
        bind: s(v, "bind"),
    })
}

pub fn parse_status(v: &Value) -> Snapshot {
    let null = Value::Null;
    let ctx = v.get("context").unwrap_or(&null);
    let mem = v.get("memory").unwrap_or(&null);
    let footprint = v.get("footprint").and_then(parse_footprint);
    let vision = v.get("vision").map(|vi| VisionInfo {
        row_bytes: ou(vi, "row_bytes"),
        row_cap: ou(vi, "row_cap"),
        row_entries: ou(vi, "row_entries"),
        row_hits: ou(vi, "row_hits"),
        tower_bytes: ou(vi, "tower_bytes"),
        floor_bytes: ou(vi, "floor_bytes"),
        picture_entries: ou(vi, "picture_cache"),
        picture_cap: ou(vi, "picture_cache_cap"),
        picture_store: vi
            .get("picture_store")
            .and_then(Value::as_str)
            .map(|x| x.to_string()),
        picture_bytes: ou(vi, "picture_bytes"),
        video_entries: ou(vi, "video_cache"),
        video_cap: ou(vi, "video_cache_cap"),
        video_bytes: ou(vi, "video_bytes"),
        encoder: vi
            .get("encoder_mode")
            .and_then(Value::as_str)
            .map(|x| x.to_string()),
    });
    let tot = v.get("totals").unwrap_or(&null);
    let srv = v.get("server").unwrap_or(&null);
    let ctl = v.get("control").unwrap_or(&null);
    let eh = v
        .get("engine")
        .and_then(|e| e.get("health"))
        .unwrap_or(&null);
    let kv_pool = v
        .get("kv_pool")
        .or_else(|| v.get("live").and_then(|l| l.get("kv_pool")))
        .map(|p| KvPoolSnapshot {
            cells: u(p, "cells"),
            free: u(p, "free"),
            main: u(p, "main"),
            slots: p
                .get("slots")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_u64).collect())
                .unwrap_or_default(),
        })
        .filter(|p| p.cells > 0);

    let slots_val = v.get("slots").and_then(Value::as_array);
    let n_slots = kv_pool
        .as_ref()
        .map(|p| p.slots.len())
        .or_else(|| slots_val.map(|a| a.len()))
        .unwrap_or(0);
    let n_slots = if n_slots == 0 { 1 } else { n_slots };

    let recent: Vec<Request> = v
        .get("recent")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .enumerate()
                .map(|(k, r)| {
                    let slot = r
                        .get("slot")
                        .and_then(Value::as_u64)
                        .map(|x| x as usize)
                        .unwrap_or_else(|| if n_slots > 1 { k % n_slots } else { 0 });
                    Request {
                        slot,
                        prompt_tokens: u(r, "prompt_tokens"),
                        reused: u(r, "reused"),
                        output_tokens: u(r, "output_tokens"),
                        prompt_ms: f(r, "prompt_ms"),
                        decode_ms: f(r, "decode_ms"),
                        ttft_ms: f(r, "ttft_ms"),
                        vision_ms: f(r, "vision_ms"),
                        drafts: u(r, "drafts"),
                        accepted: u(r, "accepted"),
                        finish: s(r, "finish"),
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let running = u(v, "running");
    let ctx_max = u(ctx, "max");
    let ctx_in_use = u(ctx, "in_use");

    let live_gen = v.get("live").map(|l| u(l, "generated")).unwrap_or(0);
    let live_prompt = v.get("live").map(|l| u(l, "prompt_tokens")).unwrap_or(0);
    let live_decode = v.get("live_decode_tps").and_then(Value::as_f64);
    let live_prompt_rate = v.get("live_prompt_tps").and_then(Value::as_f64);

    let active_slots = (running as usize).min(n_slots);
    let mut slots = Vec::with_capacity(n_slots);
    for i in 0..n_slots {
        let slot_obj = slots_val.and_then(|a| a.get(i));
        let is_processing = slot_obj
            .and_then(|sv| sv.get("is_processing"))
            .and_then(Value::as_bool)
            .unwrap_or(i < active_slots);

        let status = match slot_obj
            .and_then(|sv| sv.get("status"))
            .and_then(Value::as_str)
        {
            Some("decoding") => SlotStatus::Decoding,
            Some("prefill") => SlotStatus::Prefill,
            Some("idle") => SlotStatus::Idle,
            _ => {
                if is_processing {
                    if live_gen > 0 || live_prompt == 0 {
                        SlotStatus::Decoding
                    } else {
                        SlotStatus::Prefill
                    }
                } else {
                    SlotStatus::Idle
                }
            }
        };

        let slot_prompt = slot_obj
            .and_then(|sv| sv.get("n_prompt_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let slot_gen = slot_obj
            .and_then(|sv| sv.get("gen_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);

        // Context occupancy in the KV bar's own units: the slot's POOL cell
        // count first (server-measured, and the reason the slot rows add up
        // to the bar), then the pool snapshot from the status payload, and
        // only for a running slot the token count as a last leg. Idle slots
        // that own no cells report zero rather than a remembered figure.
        let kv_cells = slot_obj
            .and_then(|sv| sv.get("kv_cells"))
            .and_then(Value::as_u64)
            .filter(|c| *c > 0);
        let pool_cells = kv_pool
            .as_ref()
            .and_then(|p| p.slots.get(i).copied())
            .unwrap_or(0);
        let in_use = match kv_cells.or((pool_cells > 0).then_some(pool_cells)) {
            Some(cells) => cells,
            None if is_processing => slot_prompt,
            None => 0,
        };

        let last_req = recent.iter().find(|r| r.slot == i);
        let wire_decode = slot_obj
            .and_then(|sv| sv.get("decode_tps"))
            .and_then(Value::as_f64)
            .filter(|v| *v > 0.0 && *v <= MAX_DECODE_TPS);
        let wire_prompt = slot_obj
            .and_then(|sv| sv.get("prompt_tps"))
            .and_then(Value::as_f64)
            .filter(|v| *v > 0.0 && *v <= MAX_REPLAY_PROMPT_TPS);

        // A slot's rates are its own measurements and nothing else. The
        // server sends a figure either while the phase that measured it runs
        // - the pane's bold, current shading - or as the same stream's last
        // held figure after that phase ends - the dimmed, historical one,
        // which is how a prefill rate survives to be read during the answer
        // it produced.  Never a previous stream's (the claim, `BPADMIT`'s
        // clearing, and the active-window gate rule that out together), and
        // never against a slot that isn't processing at all: the sticky
        // 261,111 t/s figure was a history fallback read as current, the
        // 23,105 t/s decode was a prefill-commit step mistaken for a
        // stream, and both faults the server no longer commits still earn a
        // cap.  Per-request figures belong to the Recent table.
        let decode_tps = is_processing.then_some(wire_decode).flatten();
        let prompt_tps = is_processing.then_some(wire_prompt).flatten();
        // The live reused-token count for this stream (/slots' cache_n). When it
        // covers the whole prompt there were no fresh tokens to feed the engine,
        // so no prefill rate exists for the request's whole life - that state gets
        // the 🚀 glyph instead of a bare dash, the same rule the web pane reads
        // (app.js) from the same fields.
        let cache_n = slot_obj
            .and_then(|sv| sv.get("cache_n"))
            .and_then(Value::as_u64);
        let prefill_cached = is_processing
            && prompt_tps.is_none()
            && slot_prompt > 0
            && cache_n.is_some_and(|c| c >= slot_prompt);
        let prefill_eta_s = slot_obj
            .and_then(|sv| sv.get("prefill_eta_s"))
            .and_then(Value::as_f64)
            .filter(|s| *s >= 0.0);

        // The slot's latest MTP acceptance rate from its most recent speculative request
        let acceptance = recent
            .iter()
            .filter(|r| r.slot == i)
            .find_map(|r| r.acceptance())
            .or_else(|| {
                if is_processing {
                    recent.iter().find_map(|r| r.acceptance())
                } else {
                    None
                }
            });

        let ttft_ms = last_req
            .and_then(|r| (r.ttft_ms > 0.0).then_some(r.ttft_ms))
            .or_else(|| {
                if is_processing {
                    recent
                        .iter()
                        .find_map(|r| (r.ttft_ms > 0.0).then_some(r.ttft_ms))
                } else {
                    None
                }
            });

        let cache_reused = last_req.map(|r| r.reused).unwrap_or(0);
        let prompt_tokens = if is_processing && slot_prompt > 0 {
            slot_prompt
        } else {
            last_req
                .map(|r| r.prompt_tokens)
                .filter(|&p| p > 0)
                .or_else(|| (slot_prompt > 0).then_some(slot_prompt))
                .unwrap_or(in_use)
        };

        slots.push(SlotInfo {
            id: i,
            name: format!("Slot {:<2}", i),
            status,
            ctx_in_use: in_use,
            ctx_max,
            cache_reused,
            prompt_tokens,
            gen_tokens: slot_gen,
            prompt_tps,
            decode_tps,
            prefill_cached,
            ttft_ms,
            acceptance,
            prefill_eta_s,
        });
    }

    if let Some(p) = &kv_pool {
        slots.push(SlotInfo {
            id: n_slots,
            name: "Main   ".to_string(),
            status: SlotStatus::Idle,
            ctx_in_use: p.main,
            ctx_max,
            cache_reused: p.main,
            prompt_tokens: p.main,
            gen_tokens: 0,
            prompt_tps: None,
            decode_tps: None,
            prefill_cached: false,
            ttft_ms: None,
            acceptance: None,
            prefill_eta_s: None,
        });
    }

    let agg_decode_tps = live_decode.or_else(|| {
        let sum: f64 = slots
            .iter()
            .filter(|s| s.status == SlotStatus::Decoding)
            .filter_map(|s| s.decode_tps)
            .sum();
        (sum > 0.0).then_some(sum)
    });
    let agg_prompt_tps = live_prompt_rate.or_else(|| {
        let sum: f64 = slots
            .iter()
            .filter(|s| s.status == SlotStatus::Prefill)
            .filter_map(|s| s.prompt_tps)
            .sum();
        (sum > 0.0).then_some(sum)
    });

    let live_decode_tps = agg_decode_tps;
    let live_prompt_tps = agg_prompt_tps;

    Snapshot {
        model: s(v, "model"),
        preset: v.get("preset").and_then(Value::as_str).map(str::to_string),
        state: s(v, "state"),
        loaded: v.get("loaded").and_then(Value::as_bool).unwrap_or(false),
        cache_evict: v
            .get("cache_evict")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        running,
        queued: u(v, "queued"),
        uptime_s: u(v, "uptime_s"),
        ctx_max,
        ctx_in_use,
        kv_pool,
        n_parallel: n_slots,
        slots,
        live_decode_tps,
        live_prompt_tps,
        mem_avail_gib: mem.get("available_gib").and_then(Value::as_f64),
        mem_total_gib: mem.get("total_gib").and_then(Value::as_f64),
        footprint,
        vision,
        totals: Totals {
            requests: u(tot, "requests"),
            prompt_tokens: u(tot, "prompt_tokens"),
            output_tokens: u(tot, "output_tokens"),
            drafts_offered: u(tot, "drafts_offered"),
            drafts_accepted: u(tot, "drafts_accepted"),
        },
        recent,
        host: s(srv, "host"),
        port: u(srv, "port") as u16,
        api_key: srv.get("api_key").and_then(Value::as_bool).unwrap_or(false),
        api_key_from_env: srv
            .get("api_key_from_env")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        control_enabled: ctl.get("enabled").and_then(Value::as_bool).unwrap_or(false),
        selection: ctl.get("selection").and_then(parse_selection),
        last_error: ctl.get("last_error").and_then(|e| {
            let msg = e.get("error")?.as_str()?;
            let model = e
                .get("selection")
                .and_then(|s| s.get("model"))
                .and_then(Value::as_str)
                .and_then(talus_presets::model)
                .map(|m| m.name)
                .unwrap_or("the new settings");
            Some(format!("{model} did not start: {msg}"))
        }),
        engine_crashes: u(eh, "crashes"),
        engine_restarts: u(eh, "restarts"),
        engine_down: eh
            .get("down_reason")
            .and_then(Value::as_str)
            .map(str::to_string),
    }
}

/// Averages over the newest `n` requests.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    pub n: usize,
    /// Token-weighted answer speed (total output tokens / total decode time).
    pub decode_tps: Option<f64>,
    pub prompt_tps: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub acceptance: Option<f64>,
}

pub fn summarize(recent: &[Request], n: usize) -> Summary {
    let take: Vec<&Request> = recent.iter().take(n).collect();
    let (mut out, mut dms, mut fresh, mut pms, mut dr, mut acc) =
        (0u64, 0.0, 0u64, 0.0, 0u64, 0u64);
    let mut ttft = Vec::new();
    for r in &take {
        if r.decode_ms > 0.0 && r.output_tokens > 1 {
            out += r.output_tokens;
            dms += r.decode_ms;
        }
        let fr = r.prompt_tokens.saturating_sub(r.reused);
        if r.prompt_ms > 0.0 && fr > 0 {
            fresh += fr;
            pms += r.prompt_ms;
        }
        dr += r.drafts;
        acc += r.accepted;
        if r.ttft_ms > 0.0 {
            ttft.push(r.ttft_ms);
        }
    }
    Summary {
        n: take.len(),
        decode_tps: (dms > 0.0).then(|| out as f64 * 1000.0 / dms),
        prompt_tps: (pms > 0.0).then(|| fresh as f64 * 1000.0 / pms),
        ttft_ms: (!ttft.is_empty()).then(|| ttft.iter().sum::<f64>() / ttft.len() as f64),
        acceptance: (dr > 0).then(|| acc as f64 / dr as f64),
    }
}

pub fn fmt_uptime(s: u64) -> String {
    match s {
        0..=59 => format!("{s}s"),
        60..=3599 => format!("{}m {}s", s / 60, s % 60),
        3600..=86399 => format!("{}h {}m", s / 3600, (s % 3600) / 60),
        _ => format!("{}d {}h", s / 86400, (s % 86400) / 3600),
    }
}

/// 65536 -> "64K", 196608 -> "192K", 1234 -> "1,234".
pub fn fmt_tokens(n: u64) -> String {
    if n >= 1024 && n.is_multiple_of(1024) {
        return format!("{}K", n / 1024);
    }
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_and_summarize() {
        let v = json!({
            "model": "qwen3.8-27b", "preset": "qwen3.8-27b", "state": "idle", "loaded": true,
            "running": 0, "queued": 0, "uptime_s": 4000,
            "context": {"max": 65536, "in_use": 2000},
            "memory": {"available_gib": 66.5, "total_gib": 125.0},
            "totals": {"requests": 2, "prompt_tokens": 3000, "output_tokens": 300, "drafts_offered": 100, "drafts_accepted": 70},
            "recent": [
                {"prompt_tokens": 2000, "reused": 1000, "output_tokens": 200, "prompt_ms": 2500.0, "decode_ms": 4000.0, "ttft_ms": 2600.0, "drafts": 60, "accepted": 40, "finish": "stop"},
                {"prompt_tokens": 1000, "reused": 0, "output_tokens": 100, "prompt_ms": 2500.0, "decode_ms": 2000.0, "ttft_ms": 2550.0, "drafts": 40, "accepted": 30, "finish": "length"}
            ],
            "server": {"host": "127.0.0.1", "port": 8000, "api_key": false},
            "control": {"enabled": true, "selection": {"model": "qwen3.8-27b", "level": "balanced", "choices": {"context": "32768"}, "bind": "local"}}
        });
        let s = parse_status(&v);
        assert_eq!(s.ctx_max, 65536);
        assert_eq!(s.recent.len(), 2);
        assert_eq!(s.recent[0].decode_tps(), Some(50.0));
        assert_eq!(s.recent[0].prompt_tps(), Some(400.0));
        assert_eq!(s.recent[1].acceptance(), Some(0.75));
        let sel = s.selection.as_ref().unwrap();
        assert_eq!(
            sel.choices.get("context").map(String::as_str),
            Some("32768")
        );
        let sum = summarize(&s.recent, 10);
        assert_eq!(sum.n, 2);
        assert_eq!(sum.decode_tps, Some(50.0));
        assert_eq!(sum.prompt_tps, Some(400.0));
        assert_eq!(sum.acceptance, Some(0.7));
        assert_eq!(sum.ttft_ms, Some(2575.0));
        // missing fields don't panic
        let empty = parse_status(&json!({}));
        assert_eq!(summarize(&empty.recent, 10).decode_tps, None);
        assert_eq!(empty.slots.len(), 1);
        assert_eq!(empty.kv_pool, None);
        assert_eq!(empty.footprint, None);
    }

    #[test]
    fn parse_footprint_buckets() {
        let v = json!({
            "footprint": {
                "total_bytes": 59055804211u64, "engine_bytes": 58919862195u64, "server_bytes": 135942016u64,
                "weights_bytes": 34359738368u64, "expert_cache_bytes": 2147483648u64,
                "drafter_bytes": 123456789u64,
                "mtp_bytes": 1073741824u64, "dflash_bytes": 939524096u64,
                "vision_tower_bytes": 1254861760u64, "vision_rows_bytes": 33554432u64,
                "other_bytes": 18892102811u64
            }
        });
        let fp = parse_footprint(&v["footprint"]).expect("footprint parses");
        assert_eq!(fp.total_bytes, Some(59055804211));
        assert_eq!(fp.drafter_bytes, Some(123456789));
        assert_eq!(fp.dflash_bytes, Some(939524096));
        // the engine's and the server's shares add up to the total
        let sum = fp.engine_bytes.unwrap() + fp.server_bytes.unwrap();
        assert_eq!(sum, fp.total_bytes.unwrap());
        // A server without the object reports nothing at all (the snapshot keeps None);
        // an empty object still parses, into an all-absent line.
        assert!(parse_status(&json!({})).footprint.is_none());
        let bare = parse_footprint(&json!({})).expect("an empty object still parses");
        assert_eq!(bare.total_bytes, None);
    }

    #[test]
    fn parse_kv_pool_and_slots() {
        let v = json!({
            "model": "qwen3.8-flash", "state": "generating", "loaded": true, "running": 1,
            "context": {"max": 262144, "in_use": 32768},
            "kv_pool": {
                "cells": 786432, "free": 344064, "main": 0,
                "slots": [32768, 65536, 131072, 262144]
            },
            "live": {"generated": 50, "prompt_tokens": 1000},
            "slots": [
                {"id": 0, "is_processing": true, "state": 1, "decode_tps": 50.0},
                {"id": 1, "is_processing": false, "state": 0, "kv_cells": 65536, "prefill_eta_s": 12.5},
                {"id": 2, "is_processing": true, "status": "prefill", "prompt_tps": 1800.0,
                 "decode_tps": 40.0},
                {"id": 3, "is_processing": false, "state": 0, "prompt_tps": 900.0}
            ],
            "recent": [
                {"slot": 0, "prompt_tokens": 1000, "reused": 500, "output_tokens": 100, "prompt_ms": 1000.0, "decode_ms": 2000.0, "ttft_ms": 500.0, "drafts": 20, "accepted": 15, "finish": "stop"}
            ]
        });
        let s = parse_status(&v);
        assert!(s.kv_pool.is_some());
        let pool = s.kv_pool.unwrap();
        assert_eq!(pool.cells, 786432);
        assert_eq!(pool.free, 344064);
        assert_eq!(pool.slots.len(), 4);
        assert_eq!(s.n_parallel, 4);
        assert_eq!(s.slots.len(), 5);
        assert_eq!(s.slots[0].id, 0);
        assert_eq!(s.slots[0].status, SlotStatus::Decoding);
        assert_eq!(s.slots[0].ctx_in_use, 32768);
        assert_eq!(s.slots[0].cache_reused, 500);
        assert_eq!(s.slots[0].prompt_tokens, 1000);
        assert_eq!(s.slots[0].decode_tps, Some(50.0));
        assert_eq!(s.slots[0].acceptance, Some(0.75));
        assert_eq!(s.slots[1].status, SlotStatus::Idle);
        assert_eq!(s.slots[1].ctx_in_use, 65536);
        assert_eq!(s.slots[1].decode_tps, None);
        // A held figure outlives its phase - the prefill rate belongs to the
        // decoding row and the decode rate to the prefilling one, each read
        // dimmed - but a slot that is not processing sheds both.
        assert_eq!(s.slots[2].status, SlotStatus::Prefill);
        assert_eq!(s.slots[2].prompt_tps, Some(1800.0));
        assert_eq!(s.slots[2].decode_tps, Some(40.0));
        assert_eq!(s.slots[3].prompt_tps, None);
        // kv_cells is the KV bar's unit and wins the occupancy field; the
        // eta arrives as the server measured it, unparsed further.
        assert_eq!(s.slots[1].prefill_eta_s, Some(12.5));
        assert_eq!(s.slots[4].name, "Main   ");
    }

    #[test]
    fn kv_allocation_uses_the_session_ledger_without_hiding_overage() {
        let over = KvPoolSnapshot {
            cells: 100,
            free: 0,
            main: 60,
            slots: vec![80],
        };
        assert_eq!(over.allocated(), 140);

        let solo = KvPoolSnapshot {
            cells: 100,
            free: 40,
            main: 60,
            slots: Vec::new(),
        };
        assert_eq!(solo.allocated(), 60);

        // Older engines without a per-session ledger retain the cells/free fallback.
        let legacy = KvPoolSnapshot {
            cells: 100,
            free: 25,
            main: 0,
            slots: Vec::new(),
        };
        assert_eq!(legacy.allocated(), 75);
    }

    /// The 🚀 state: a processing stream whose reuse covers its whole prompt
    /// has no prefill rate for its life - `cache_n` against the prompt says so,
    /// where a partial reuse (or an idle slot) keeps the bare dash.
    #[test]
    fn parse_prefill_cached_when_reuse_covers_the_prompt() {
        let v = json!({
            "running": 2,
            "slots": [
                {"id": 0, "is_processing": true, "status": "decoding",
                 "n_prompt_tokens": 1000, "cache_n": 1000, "decode_tps": 40.0},
                {"id": 1, "is_processing": true, "status": "decoding",
                 "n_prompt_tokens": 1000, "cache_n": 480, "decode_tps": 40.0},
                {"id": 2, "is_processing": true, "status": "prefill",
                 "n_prompt_tokens": 1000, "cache_n": 0, "prompt_tps": 1800.0},
                {"id": 3, "is_processing": false,
                 "n_prompt_tokens": 1000, "cache_n": 1000}
            ]
        });
        let s = parse_status(&v);
        // Full reuse, decoding: the glyph's state.
        assert!(s.slots[0].prefill_cached);
        assert_eq!(s.slots[0].prompt_tps, None);
        // Partial reuse keeps the dash; a live rate outranks the glyph.
        assert!(!s.slots[1].prefill_cached);
        assert!(!s.slots[2].prefill_cached);
        // An idle slot never wears it.
        assert!(!s.slots[3].prefill_cached);
    }

    #[test]
    fn parse_vision_keeps_absent_measurements_absent() {
        // The engine reported its tower (row and tower figures arrive on the
        // `VROW` wire line), and the server its picture cache: each figure
        // travels with its own report, and one missing does not borrow
        // another's clock or default to zero.
        let v = json!({
            "vision": {
                "encoder": true,
                "picture_cache": 12, "picture_cache_cap": 64, "encoder_mode": "native",
                "row_bytes": 1048576, "row_cap": 268435456, "row_entries": 3, "row_hits": 41,
                "tower_bytes": 956301312, "floor_bytes": 1610612736,
                "picture_store": "ram",
                "video_cache": 3, "video_cache_cap": 64, "video_bytes": 3145728
            }
        });
        let vis = parse_status(&v).vision.expect("vision object parsed");
        assert_eq!(vis.row_bytes, Some(1048576));
        assert_eq!(vis.row_entries, Some(3));
        assert_eq!(vis.row_hits, Some(41));
        assert_eq!(vis.tower_bytes, Some(956301312));
        assert_eq!(vis.floor_bytes, Some(1610612736));
        assert_eq!(vis.picture_entries, Some(12));
        assert_eq!(vis.encoder.as_deref(), Some("native"));
        assert_eq!(vis.picture_store.as_deref(), Some("ram"));
        assert_eq!(vis.picture_bytes, None);
        // the V4 whole-video frame cache's size and occupation parse too
        assert_eq!(vis.video_entries, Some(3));
        assert_eq!(vis.video_cap, Some(64));
        assert_eq!(vis.video_bytes, Some(3145728));

        // A server with an encoder but no tower loaded yet: the picture
        // counts are real, the row-cache figures simply have not happened.
        let v =
            json!({ "vision": { "encoder": true, "picture_cache": 2, "picture_cache_cap": 64 } });
        let vis = parse_status(&v).vision.unwrap();
        assert_eq!(vis.picture_entries, Some(2));
        assert_eq!(vis.row_bytes, None);
        assert_eq!(vis.encoder, None);

        // And a server predating the key parses to no vision, quietly.
        assert!(parse_status(&json!({})).vision.is_none());
    }

    #[test]
    fn implausible_derived_rates_are_dropped() {
        // The field figures behind the two bad numbers: a 223,746-token prompt
        // timed at 857 ms (261,111 t/s - the engine's chunk window, missing the
        // 260 s of queue that led to it), and a 1,585-token answer timed at
        // 68.6 ms (23,105 t/s - the prefill's commit step, not a decode).
        let r = Request {
            slot: 1,
            prompt_tokens: 223_746,
            reused: 0,
            output_tokens: 1_585,
            prompt_ms: 857.0,
            decode_ms: 68.6,
            ttft_ms: 260_900.0,
            vision_ms: 0.0,
            drafts: 0,
            accepted: 0,
            finish: "stop".to_string(),
        };
        assert_eq!(r.prompt_tps(), None);
        assert_eq!(r.decode_tps(), None);
    }

    #[test]
    fn formatting() {
        assert_eq!(fmt_tokens(65536), "64K");
        assert_eq!(fmt_tokens(196608), "192K");
        assert_eq!(fmt_tokens(1234567), "1,234,567");
        assert_eq!(fmt_tokens(12), "12");
        assert_eq!(fmt_uptime(4000), "1h 6m");
        assert_eq!(fmt_uptime(59), "59s");
    }
}
