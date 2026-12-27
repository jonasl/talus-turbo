"use strict";

/*
 * Talus web UI — the monitor, in the browser.
 *
 * The numbers here are talus-tui's numbers: the snapshot is parsed from the same endpoints the TUI
 * reads (GET /v1/talus/status, merged with GET /metrics for the live KV pool and GET /slots for the
 * per-slot telemetry — the same merge talus-tui's fetch_snapshot does), and every figure follows
 * the same rules as rust/crates/talus-tui/src/stats.rs (parsing, plausibility caps) and
 * src/ui.rs (labels, gauges). When a number looks wrong, diff against those two files first.
 *
 * No build step, no dependencies: plain ES2022 served from the binary's embedded bundle
 * (rust/crates/talus-server/web/). Polls once per second; the bars animate via CSS transitions on
 * width, so slot rows and gauges are updated in place rather than rebuilt.
 */

const $ = (id) => document.getElementById(id);
const POLL_MS = 1000;
const SUMMARY_N = 10;
const KEY_STORE = "talus.webui.key";

// Plausibility ceilings, identical to talus-tui stats.rs: a figure past these means its timing
// excluded part of the request, so the rate is not shown rather than shown wrong.
const MAX_PROMPT_TPS = 4000;
const MAX_REPLAY_PROMPT_TPS = 500000;
const MAX_DECODE_TPS = 1000;

let apiKey = localStorage.getItem(KEY_STORE) || "";
let inflight = false;
let disconnected = null; // last connection error message, null while connected
let lastSnapshot = null; // most recent parsed status, for views that ask outside the render loop
let recentStamp = ""; // rebuild the table only when its data changed
let slotCells = []; // cached DOM of the slot rows, updated in place so bars animate
let slotShape = ""; // what the cached rows were built for
const eviction = { busy: false }; // on-demand cache eviction is independent of --control-dir

/* ---------------------------------------------------------------- API key */

function needKey() {
  banner("This server wants an API key. Set it below; it is kept in this browser only.");
  $("key-dialog").hidden = false;
  $("key-input").focus();
}

$("key-btn").onclick = () => {
  $("key-dialog").hidden = !$("key-dialog").hidden;
  if (!$("key-dialog").hidden) $("key-input").focus();
};
$("key-save").onclick = () => {
  const v = $("key-input").value.trim();
  if (v) localStorage.setItem(KEY_STORE, v);
  else localStorage.removeItem(KEY_STORE);
  apiKey = v;
  $("key-dialog").hidden = true;
  tick();
};
$("key-clear").onclick = () => {
  localStorage.removeItem(KEY_STORE);
  apiKey = "";
  $("key-input").value = "";
  $("key-dialog").hidden = true;
  tick();
};

function banner(msg) {
  const el = $("banner");
  if (!msg) {
    el.hidden = true;
    return;
  }
  el.textContent = msg;
  el.hidden = false;
}

/* ---------------------------------------------------------------- fetching */

async function api(path) {
  const headers = { Accept: "application/json" };
  if (apiKey) headers.Authorization = "Bearer " + apiKey;
  const res = await fetch(path, { headers, cache: "no-store" });
  if (res.status === 401) {
    needKey();
    throw new Error("the server wants an API key");
  }
  if (!res.ok) throw new Error("HTTP " + res.status + " on " + path);
  return res.json();
}

async function evictCaches() {
  if (eviction.busy) return;
  if (!window.confirm("Evict idle KV, conversation, and vision caches? Active requests are not cancelled; the model stays loaded.")) return;
  eviction.busy = true;
  $("evict-btn").disabled = true;
  $("evict-status").textContent = "Evicting…";
  const headers = { "Content-Type": "application/json", Accept: "application/json" };
  if (apiKey) headers.Authorization = "Bearer " + apiKey;
  try {
    const res = await fetch("/v1/talus/evict", { method: "POST", headers, body: "{}" });
    let json = null;
    try { json = await res.json(); } catch (_) {}
    if (res.status === 401) needKey();
    if (!res.ok) {
      const msg = json && json.error && (json.error.message || json.error);
      throw new Error(typeof msg === "string" ? msg : `HTTP ${res.status}`);
    }
    $("evict-status").textContent = "Idle caches evicted; model weights stay loaded.";
    tick();
  } catch (e) {
    $("evict-status").textContent = String((e && e.message) || e);
  } finally {
    eviction.busy = false;
    $("evict-btn").disabled = false;
  }
}

$("evict-btn").onclick = evictCaches;

// The TUI's merge (talus-tui main.rs fetch_snapshot): the status payload carries no KV pool, so
// /metrics supplies it and the live counters; /slots supplies the per-slot telemetry.
async function fetchSnapshot() {
  const v = await api("/v1/talus/status");
  try {
    const m = await api("/metrics");
    if (v.kv_pool === undefined && m.live && m.live.kv_pool) v.kv_pool = m.live.kv_pool;
    if (m.live !== undefined) v.live = m.live;
  } catch (_) {
    /* a monitor without the pool still shows the rest */
  }
  if (v.slots === undefined) {
    try {
      v.slots = await api("/slots");
    } catch (_) {
      v.slots = [];
    }
  }
  return parseStatus(v);
}

/* ---------------------------------------------------------------- parsing (mirrors stats.rs parse_status) */

const u64 = (v, k) => (typeof v[k] === "number" ? v[k] : 0);
const f64 = (v, k) => (typeof v[k] === "number" ? v[k] : 0);
const optU = (v, k) => (typeof v[k] === "number" ? v[k] : undefined);
const str = (v, k) => (typeof v[k] === "string" ? v[k] : "");

function reqTps(r, kind) {
  // Request::decode_tps / prompt_tps in stats.rs, caps included.
  if (kind === "decode") {
    return r.decode_ms > 0 && r.output_tokens > 1
      ? clip((r.output_tokens * 1000) / r.decode_ms, MAX_DECODE_TPS)
      : null;
  }
  const fresh = Math.max(0, r.prompt_tokens - r.reused);
  return r.prompt_ms > 0 && fresh > 0
    ? clip((fresh * 1000) / r.prompt_ms, MAX_PROMPT_TPS)
    : null;
}
const clip = (v, max) => (v <= max ? v : null);

// The first request with drafts to accept against, or undefined: the per-slot figure first, then
// (only while the slot runs) any request's — stats.rs' acceptance fallback.
function firstAcceptance(list) {
  const r = list.find((x) => x.drafts > 0);
  return r ? r.accepted / r.drafts : undefined;
}

function parseStatus(v) {
  const ctx = v.context || {};
  const mem = v.memory || {};
  const tot = v.totals || {};
  const srv = v.server || {};
  const ctl = v.control || {};
  const eh = (v.engine && v.engine.health) || {};

  // stats.rs: a pool with no cells counts as no pool at all (absence, not zero).
  const poolSrc = v.kv_pool ?? (v.live && v.live.kv_pool);
  let kvPool = null;
  if (poolSrc && typeof poolSrc === "object") {
    const p = {
      cells: u64(poolSrc, "cells"),
      free: u64(poolSrc, "free"),
      main: u64(poolSrc, "main"),
      slots: Array.isArray(poolSrc.slots)
        ? poolSrc.slots.filter((x) => typeof x === "number")
        : [],
    };
    if (p.cells > 0) kvPool = p;
  }
  if (!kvPool) return parseStatusNoPool(v, { ...baseFields(v), kv_pool: null });

  const slotsVal = Array.isArray(v.slots) ? v.slots : [];
  let nSlots = kvPool ? kvPool.slots.length : slotsVal.length;
  if (nSlots === 0) nSlots = 1;

  const recent = (Array.isArray(v.recent) ? v.recent : []).map((r, k) => ({
    slot:
      typeof r.slot === "number" ? r.slot : nSlots > 1 ? k % nSlots : 0,
    prompt_tokens: u64(r, "prompt_tokens"),
    reused: u64(r, "reused"),
    output_tokens: u64(r, "output_tokens"),
    prompt_ms: f64(r, "prompt_ms"),
    decode_ms: f64(r, "decode_ms"),
    ttft_ms: f64(r, "ttft_ms"),
    vision_ms: f64(r, "vision_ms"),
    drafts: u64(r, "drafts"),
    accepted: u64(r, "accepted"),
    finish: str(r, "finish"),
  }));

  const running = u64(v, "running");
  const ctxMax = u64(ctx, "max");
  const liveGen = v.live ? u64(v.live, "generated") : 0;
  const livePrompt = v.live ? u64(v.live, "prompt_tokens") : 0;

  const activeSlots = Math.min(running, nSlots);
  const slots = [];
  for (let i = 0; i < nSlots; i++) {
    const so = slotsVal[i] || {};
    const isProcessing =
      typeof so.is_processing === "boolean" ? so.is_processing : i < activeSlots;

    let status;
    switch (so.status) {
      case "decoding": status = "decoding"; break;
      case "prefill": status = "prefill"; break;
      case "idle": status = "idle"; break;
      default:
        status = !isProcessing ? "idle" : liveGen > 0 || livePrompt === 0 ? "decoding" : "prefill";
    }

    const slotPrompt = u64(so, "n_prompt_tokens");
    const slotGen = u64(so, "gen_tokens");

    // Context occupancy in the KV bar's units: the slot's POOL cell count first, then the pool
    // snapshot, and only for a running slot the token count as a last leg (stats.rs).
    const kvCells = optU(so, "kv_cells") > 0 ? optU(so, "kv_cells") : undefined;
    const poolCells = kvPool && kvPool.slots[i] > 0 ? kvPool.slots[i] : 0;
    let inUse;
    if (kvCells !== undefined) inUse = kvCells;
    else if (poolCells > 0) inUse = poolCells;
    else inUse = isProcessing ? slotPrompt : 0;

    const lastReq = recent.find((r) => r.slot === i);
    const wireDecode = so.decode_tps > 0 ? clip(so.decode_tps, MAX_DECODE_TPS) : null;
    const wirePrompt = so.prompt_tps > 0 ? clip(so.prompt_tps, MAX_REPLAY_PROMPT_TPS) : null;
    // The live reused-token count for this stream (/slots' cache_n). When it covers the whole
    // prompt there were no fresh tokens to feed the engine, so prefill_sample never fires and
    // the wire rate is honestly null for the request's whole life (engine.rs). That state gets
    // its own glyph instead of a bare dash.
    const liveCacheN = optU(so, "cache_n");
    const prefillCached =
      isProcessing && wirePrompt === null && slotPrompt > 0 && liveCacheN !== undefined && liveCacheN >= slotPrompt;
    // A slot's rates are its own measurements and nothing else: shown only while the phase that
    // measured it runs (stats.rs).
    const decodeTps = isProcessing ? wireDecode : null;
    const promptTps = isProcessing ? wirePrompt : null;
    const prefillEta = so.prefill_eta_s >= 0 ? so.prefill_eta_s : undefined;

    const acceptance =
      firstAcceptance(recent.filter((r) => r.slot === i)) ??
      (isProcessing ? firstAcceptance(recent) : undefined);

    let ttft = lastReq && lastReq.ttft_ms > 0 ? lastReq.ttft_ms : undefined;
    if (ttft === undefined && isProcessing) {
      const any = recent.find((r) => r.ttft_ms > 0);
      ttft = any ? any.ttft_ms : undefined;
    }

    const cacheReused = lastReq ? lastReq.reused : 0;
    let promptTokens;
    if (isProcessing && slotPrompt > 0) promptTokens = slotPrompt;
    else if (lastReq && lastReq.prompt_tokens > 0) promptTokens = lastReq.prompt_tokens;
    else if (slotPrompt > 0) promptTokens = slotPrompt;
    else promptTokens = inUse;

    slots.push({
      id: i,
      name: "Slot " + String(i).padEnd(2, " "),
      is_main: false,
      status,
      ctx_in_use: inUse,
      ctx_max: ctxMax,
      cache_reused: cacheReused,
      prompt_tokens: promptTokens,
      gen_tokens: slotGen,
      prompt_tps: promptTps ?? null,
      prefill_cached: prefillCached,
      decode_tps: decodeTps ?? null,
      ttft_ms: ttft ?? null,
      acceptance: acceptance !== undefined && !Number.isNaN(acceptance) ? acceptance : null,
      prefill_eta_s: prefillEta ?? null,
    });
  }

  if (kvPool) {
    // The Main row is the shared prefix cache's own line; its status stays idle like the TUI's
    // (ui.rs tells it apart by name), so it never counts as an active slot.
    slots.push({
      id: nSlots,
      name: "Main",
      is_main: true,
      status: "idle",
      ctx_in_use: kvPool.main,
      ctx_max: ctxMax,
      cache_reused: kvPool.main,
      prompt_tokens: kvPool.main,
      gen_tokens: 0,
      prompt_tps: null,
      prefill_cached: false,
      decode_tps: null,
      ttft_ms: null,
      acceptance: null,
      prefill_eta_s: null,
    });
  }

  const decodingSum = slots
    .filter((s) => s.status === "decoding")
    .reduce((a, s) => a + (s.decode_tps || 0), 0);
  const prefillingSum = slots
    .filter((s) => s.status === "prefill")
    .reduce((a, s) => a + (s.prompt_tps || 0), 0);

  const selection = ctl.selection
    ? {
        model: str(ctl.selection, "model"),
        level: str(ctl.selection, "level"),
        bind: str(ctl.selection, "bind"),
      }
    : null;
  const lastErrorRaw = ctl.last_error;
  const lastError =
    lastErrorRaw && typeof lastErrorRaw.error === "string"
      ? `${lastErrorRaw.selection?.model || "the new settings"} did not start: ${lastErrorRaw.error}`
      : null;

  return {
    ...baseFields(v),
    recent,
    vision: mapVision(v.vision),
    kv_pool: kvPool,
    n_parallel: nSlots,
    slots,
    live_decode_tps: v.live_decode_tps > 0 ? v.live_decode_tps : decodingSum > 0 ? decodingSum : null,
    live_prompt_tps: v.live_prompt_tps > 0 ? v.live_prompt_tps : prefillingSum > 0 ? prefillingSum : null,
    selection,
    last_error: lastError,
    engine_crashes: u64(eh, "crashes"),
    engine_restarts: u64(eh, "restarts"),
    engine_down: typeof eh.down_reason === "string" ? eh.down_reason : null,
  };
}

// The vision path's claim on unified memory, mapped once here (stats.rs parse_status): every
// figure is absent until its measurement exists.
function mapVision(vi) {
  return vi
    ? {
        row_bytes: optU(vi, "row_bytes"),
        row_cap: optU(vi, "row_cap"),
        row_entries: optU(vi, "row_entries"),
        row_hits: optU(vi, "row_hits"),
        tower_bytes: optU(vi, "tower_bytes"),
        floor_bytes: optU(vi, "floor_bytes"),
        picture_entries: optU(vi, "picture_cache"),
        picture_cap: optU(vi, "picture_cache_cap"),
        picture_store: typeof vi.picture_store === "string" ? vi.picture_store : undefined,
        picture_bytes: optU(vi, "picture_bytes"),
        video_entries: optU(vi, "video_cache"),
        video_cap: optU(vi, "video_cache_cap"),
        video_bytes: optU(vi, "video_bytes"),
        encoder: typeof vi.encoder_mode === "string" ? vi.encoder_mode : undefined,
      }
    : null;
}

// The instance's own footprint (status `footprint`): the conservative total and its
// per-category buckets, in bytes; every figure absent until the server reports it.
function mapFootprint(v) {
  const fp = v.footprint;
  if (!fp || typeof fp !== "object") return null;
  const g = (k) => (typeof fp[k] === "number" && fp[k] >= 0 ? fp[k] : null);
  return {
    total: g("total_bytes"), engine: g("engine_bytes"), server: g("server_bytes"),
    weights: g("weights_bytes"), scratch: g("scratch_bytes"), expert: g("expert_cache_bytes"), expertsHost: g("experts_host_bytes"),
    slots: g("slot_session_bytes"), verify: g("verify_bytes"), packed: g("packed_bytes"), files: g("file_pages_bytes"),
    hcQ8: g("hc_q8_bytes"), prefill: g("prefill_bytes"),
    rocmKernels: g("rocm_kernels_bytes"), runtime: g("runtime_bytes"),
    ple: g("ple_bytes"), convCache: g("conv_cache_bytes"),
    kv: g("kv_bytes"), drafter: g("drafter_bytes"), mtp: g("mtp_bytes"),
    dflash: g("dflash_bytes"), tower: g("vision_tower_bytes"), rows: g("vision_rows_bytes"),
    video: g("server_video_bytes"), other: g("other_bytes"),
  };
}

// Bytes as a short human label - `55G`, `1.2G`, `93M`; the TUI's ui.rs keeps the same law.
function humanBytes(b) {
  const GIB = 1073741824, MIB = 1048576;
  let val, unit;
  if (b >= GIB) { val = b / GIB; unit = "G"; }
  else if (b >= MIB) { val = b / MIB; unit = "M"; }
  else { val = Math.round((b + 1024) / 2048); unit = "K"; }
  const s = (val >= 10 ? val.toFixed(0) : val.toFixed(1)).replace(/\.0$/, "");
  return s + unit;
}

// The Footprint line's reading. The total is engine + server, and the buckets price the
// engine's share, so they nest under it in brackets - a flat list would read as if the
// buckets and `other` were siblings of engine summing past the total:
// `69G · server 14M · engine 68G [weights 2.7G, KV 80M, experts 20G, ..., other 19G]`.
// The Footprint summary: the total and the two processes' shares. The buckets that price the
// engine's share open one disclosure deeper (footprintBuckets), so the line itself stays short.
function footprintSummary(fp) {
  if (fp.total === null) return "not reported";
  const outer = [];
  if (fp.server !== null && fp.server > 0) outer.push(`server ${humanBytes(fp.server)}`);
  if (fp.engine !== null && fp.engine > 0) outer.push(`engine ${humanBytes(fp.engine)}`);
  return outer.length ? `${humanBytes(fp.total)} · ${outer.join(" · ")}` : humanBytes(fp.total);
}

// The engine's buckets, comma-joined; null when the server reported none of them.
function footprintBuckets(fp) {
  const inner = [];
  const noteIn = (label, b) => { if (b !== null && b > 0) inner.push(`${label} ${humanBytes(b)}`); };
  noteIn("weights", fp.weights);
  noteIn("scratch", fp.scratch);
  noteIn("KV", fp.kv);
  noteIn("slots", fp.slots);
  noteIn("verify", fp.verify);
  noteIn("packed", fp.packed);
  noteIn("hc-q8", fp.hcQ8);
  noteIn("prefill", fp.prefill);
  noteIn("rocm-kernels", fp.rocmKernels);
  noteIn("experts", fp.expertsHost);
  noteIn("expert-cache", fp.expert);
  noteIn("drafters", fp.drafter);
  noteIn("MTP", fp.mtp);
  noteIn("DFlash", fp.dflash);
  const vision = (fp.tower || 0) + (fp.rows || 0) + (fp.video || 0);
  if (vision > 0) inner.push(`vision ${humanBytes(vision)}`);
  noteIn("files", fp.files);
  noteIn("ple", fp.ple);
  noteIn("conv-cache", fp.convCache);
  noteIn("runtime", fp.runtime);
  noteIn("other", fp.other);
  return inner.length ? inner.join(", ") : null;
}

function baseFields(v) {
  const ctx = v.context || {};
  const mem = v.memory || {};
  const tot = v.totals || {};
  const srv = v.server || {};
  const ctl = v.control || {};
  return {
    model: str(v, "model"),
    preset: typeof v.preset === "string" ? v.preset : null,
    state: str(v, "state"),
    loaded: v.loaded === true,
    cache_evict: v.cache_evict === true,
    running: u64(v, "running"),
    queued: u64(v, "queued"),
    uptime_s: u64(v, "uptime_s"),
    ctx_max: u64(ctx, "max"),
    ctx_in_use: u64(ctx, "in_use"),
    mem_avail_gib: typeof mem.available_gib === "number" ? mem.available_gib : null,
    mem_total_gib: typeof mem.total_gib === "number" ? mem.total_gib : null,
    footprint: mapFootprint(v),
    vision: v.vision || null,
    totals: {
      requests: u64(tot, "requests"),
      prompt_tokens: u64(tot, "prompt_tokens"),
      output_tokens: u64(tot, "output_tokens"),
      drafts_offered: u64(tot, "drafts_offered"),
      drafts_accepted: u64(tot, "drafts_accepted"),
    },
    recent: [],
    host: str(srv, "host"),
    port: u64(srv, "port"),
    api_key: srv.api_key === true,
    control_enabled: ctl.enabled === true,
  };
}

// No KV pool (an unloaded engine, or a server that reports none): the slots fall back to what the
// status and /slots payloads alone can say. stats.rs runs the same parse with kv_pool = None.
function parseStatusNoPool(v, base) {
  const slotsVal = Array.isArray(v.slots) ? v.slots : [];
  const nSlots = Math.max(1, slotsVal.length);
  const running = u64(v, "running");
  const recent = (Array.isArray(v.recent) ? v.recent : []).map((r, k) => ({
    slot: typeof r.slot === "number" ? r.slot : nSlots > 1 ? k % nSlots : 0,
    prompt_tokens: u64(r, "prompt_tokens"),
    reused: u64(r, "reused"),
    output_tokens: u64(r, "output_tokens"),
    prompt_ms: f64(r, "prompt_ms"),
    decode_ms: f64(r, "decode_ms"),
    ttft_ms: f64(r, "ttft_ms"),
    vision_ms: f64(r, "vision_ms"),
    drafts: u64(r, "drafts"),
    accepted: u64(r, "accepted"),
    finish: str(r, "finish"),
  }));
  base.recent = recent;
  base.vision = mapVision(v.vision);
  const slots = [];
  for (let i = 0; i < nSlots; i++) {
    const so = slotsVal[i] || {};
    const isProcessing = typeof so.is_processing === "boolean" ? so.is_processing : i < running;
    slots.push({
      id: i,
      name: "Slot " + String(i).padEnd(2, " "),
      is_main: false,
      status: isProcessing ? (so.status === "prefill" ? "prefill" : "decoding") : "idle",
      ctx_in_use: isProcessing ? u64(so, "n_prompt_tokens") : 0,
      ctx_max: base.ctx_max,
      cache_reused: recent.find((r) => r.slot === i)?.reused ?? 0,
      prompt_tokens: u64(so, "n_prompt_tokens"),
      gen_tokens: u64(so, "gen_tokens"),
      prompt_tps: isProcessing && so.prompt_tps > 0 ? clip(so.prompt_tps, MAX_REPLAY_PROMPT_TPS) : null,
      decode_tps: isProcessing && so.decode_tps > 0 ? clip(so.decode_tps, MAX_DECODE_TPS) : null,
      ttft_ms: null,
      acceptance: null,
      prefill_eta_s: null,
    });
  }
  base.n_parallel = nSlots;
  base.slots = slots;
  base.live_decode_tps = null;
  base.live_prompt_tps = null;
  const ctl = v.control || {};
  base.selection = ctl.selection ? { model: str(ctl.selection, "model"), level: str(ctl.selection, "level"), bind: str(ctl.selection, "bind") } : null;
  const ler = ctl.last_error;
  base.last_error = ler && typeof ler.error === "string" ? `${ler.selection?.model || "the new settings"} did not start: ${ler.error}` : null;
  const eh = (v.engine && v.engine.health) || {};
  base.engine_crashes = u64(eh, "crashes");
  base.engine_restarts = u64(eh, "restarts");
  base.engine_down = typeof eh.down_reason === "string" ? eh.down_reason : null;
  return base;
}

// summarize() in stats.rs: token-weighted averages over the newest n requests.
function summarize(recent, n) {
  const take = recent.slice(0, n);
  let out = 0, dms = 0, fresh = 0, pms = 0, dr = 0, acc = 0;
  const ttfts = [];
  for (const r of take) {
    if (r.decode_ms > 0 && r.output_tokens > 1) {
      out += r.output_tokens;
      dms += r.decode_ms;
    }
    const fr = Math.max(0, r.prompt_tokens - r.reused);
    if (r.prompt_ms > 0 && fr > 0) {
      fresh += fr;
      pms += r.prompt_ms;
    }
    dr += r.drafts;
    acc += r.accepted;
    if (r.ttft_ms > 0) ttfts.push(r.ttft_ms);
  }
  return {
    n: take.length,
    decode_tps: dms > 0 ? (out * 1000) / dms : null,
    prompt_tps: pms > 0 ? (fresh * 1000) / pms : null,
    ttft_ms: ttfts.length ? ttfts.reduce((a, b) => a + b, 0) / ttfts.length : null,
    acceptance: dr > 0 ? acc / dr : null,
  };
}

/* ---------------------------------------------------------------- formatting (mirrors stats.rs / ui.rs) */

function fmtTokens(n) {
  if (n >= 1024 && n % 1024 === 0) return `${n / 1024}K`;
  return n.toLocaleString("en-US");
}

function fmtUptime(s) {
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
  return `${Math.floor(s / 86400)}d ${Math.floor((s % 86400) / 3600)}h`;
}

function bindLabel(host) {
  if (host === "127.0.0.1" || host === "localhost" || host === "::1") return "This computer only";
  if (host === "0.0.0.0") return "Local network (API key required)";
  return host;
}

function levelText(s) {
  if (!s.selection) return "Balanced (our tuned defaults)";
  switch (s.selection.level) {
    case "reference": return "Reference";
    case "balanced": return "Balanced (our tuned defaults)";
    case "fast": return "Fast";
    default: return "Custom";
  }
}

function stateText(s) {
  const busy = s.running > 0 || s.state === "generating" || s.slots.some((x) => x.status !== "idle");
  if (busy) return { text: "● busy", cls: "accent" };
  switch (s.state) {
    case "idle": return { text: "● idle", cls: "good" };
    case "restarting": return { text: "◌ restarting: serving pauses", cls: "warn" };
    case "unloaded": return { text: "○ unloaded", cls: "dim" };
    case "crashed": return { text: "✕ engine crashed: restarting shortly", cls: "warn" };
    case "engine_restarting": return { text: "◌ engine restarting after a crash", cls: "warn" };
    case "down": return { text: "✕ engine down (crash loop)", cls: "bad" };
    default: return { text: s.state || "?", cls: "dim" };
  }
}

// The vision gauge's face and brackets, clause by clause as ui.rs builds them: each appears only
// once its measurement exists.
function visionGauge(vi) {
  if (!vi) return null;
  const mib = (b) => b / (1024 * 1024);
  const gib = (b) => b / (1024 * 1024 * 1024);
  let ratio = null;
  let face = "";
  const bracket = [];
  if (vi.row_bytes !== undefined && vi.row_cap !== undefined) {
    const r = vi.row_cap > 0 ? Math.min(1, vi.row_bytes / vi.row_cap) : 0;
    ratio = r;
    face = `${mib(vi.row_bytes).toFixed(1)} of ${mib(vi.row_cap).toFixed(0)} MiB (${(r * 100).toFixed(1)}%)`;
    bracket.push(`${vi.row_entries ?? 0} kept`);
    bracket.push(`${vi.row_hits ?? 0} hits`);
  }
  if (vi.tower_bytes !== undefined && vi.floor_bytes !== undefined && vi.tower_bytes > 0) {
    bracket.push(`tower ${gib(vi.tower_bytes).toFixed(1)}/${gib(vi.floor_bytes).toFixed(1)}G`);
  }
  if (vi.picture_entries !== undefined && vi.picture_cap !== undefined) {
    const disk = vi.picture_bytes !== undefined ? ` ${gib(vi.picture_bytes).toFixed(1)}G` : "";
    const store = vi.picture_store ?? vi.encoder;
    if (store === "ram" || store === "native") bracket.push(`grid ${vi.picture_entries}/${vi.picture_cap}`);
    else if (store === "files" || store === "subprocess") bracket.push(`sve ${vi.picture_entries}/${vi.picture_cap}${disk}`);
    else bracket.push(`cache ${vi.picture_entries}/${vi.picture_cap}`);
  }
  if (vi.video_entries !== undefined && vi.video_cap !== undefined) {
    const vb = vi.video_bytes !== undefined ? ` ${mib(vi.video_bytes).toFixed(1)}M` : "";
    bracket.push(`vid ${vi.video_entries}/${vi.video_cap}${vb}`);
  }
  if (!face && !bracket.length) return null;
  const label = !bracket.length ? face : !face ? `[${bracket.join(" · ")}]` : `${face} [${bracket.join(" · ")}]`;
  return { ratio: ratio ?? 0, label };
}

/* ---------------------------------------------------------------- rendering */

function setText(el, text) {
  if (el.textContent !== text) el.textContent = text;
}

function setGauge(fillEl, faceEl, ratio, label, cls) {
  const w = `${Math.max(0, Math.min(1, ratio)) * 100}%`;
  if (fillEl.style.width !== w) fillEl.style.width = w;
  setText(faceEl, label);
  const want = `fill ${cls}`;
  if (fillEl.className !== want) fillEl.className = want;
}

function kvAllocated(p) {
  // Resident per-session capacity is the authoritative ledger when present.  The cells/free
  // calculation remains for older engines and for an empty solo ledger.  Never clamp the value:
  // an over-budget ledger must remain visible as over-budget.
  if (p.slots.length > 0 || p.main > 0) {
    return p.main + p.slots.reduce((sum, n) => sum + n, 0);
  }
  return Math.max(0, p.cells - p.free);
}

function render(s) {
  $("evict-btn").disabled = eviction.busy;
  const st = stateText(s);
  const pill = $("state-pill");
  setText(pill, st.text);
  const pillCls = `pill ${st.cls}`;
  if (pill.className !== pillCls) pill.className = pillCls;
  setText($("model-name"), s.preset || s.model);
  setText($("server-url"), `http://${s.host}:${s.port}`);

  // ---- Serving
  const modelEl = $("s-model");
  const modelName = s.preset || s.model;
  modelEl.innerHTML = "";
  const b = document.createElement("b");
  b.textContent = modelName;
  modelEl.append(b, document.createTextNode(`   ${st.text}   up ${fmtUptime(s.uptime_s)}`));

  const acc = $("s-accuracy");
  acc.innerHTML = "";
  acc.append(document.createTextNode(levelText(s)));
  if (s.last_error) {
    const w = document.createElement("span");
    w.className = "warn-text";
    w.textContent = `   last change failed: ${s.last_error}`;
    acc.append(w);
  }

  // The instance's own footprint in the Memory pane: the summary line - the conservative
  // total and the two processes' shares - with the engine's buckets wrapped beneath it.
  const fpRow = $("fp-row");
  if (s.footprint) {
    fpRow.hidden = false;
    setText($("fp-face"), footprintSummary(s.footprint));
    const buckets = footprintBuckets(s.footprint);
    const bd = $("fp-buckets");
    bd.hidden = !buckets;
    if (buckets) setText(bd, buckets);
  } else {
    fpRow.hidden = true;
  }

  // The memory bar in the KV idiom: used over total, with the configured
  // headroom ("keep at least N free") marked as a deep-red zone at the run's
  // right end - the fill crossing into it is the warning state.
  const memFill = $("mem-fill");
  const memReserve = $("mem-reserve");
  if (s.mem_avail_gib !== null && s.mem_total_gib !== null) {
    const floor = 8; // the preset catalog's min_free_gib is not in the browser; the TUI's fallback
    const total = s.mem_total_gib;
    const avail = s.mem_avail_gib;
    const used = Math.max(0, total - avail);
    const ratio = total > 0 ? Math.min(1, used / total) : 0;
    const cls = avail < floor ? "bad" : avail < floor + 4 ? "warn" : "good";
    setGauge(memFill, $("mem-face"), ratio, `${avail.toFixed(1)} GiB free of ${total.toFixed(0)} GiB   (keep at least ${floor} GiB free)`, cls);
    const rw = total > 0 ? `${Math.min(100, (floor / total) * 100)}%` : "0%";
    if (memReserve.style.width !== rw) memReserve.style.width = rw;
  } else {
    setGauge(memFill, $("mem-face"), 0, "not reported", "");
    memReserve.style.width = "0%";
  }

  const kvRow = $("kv-row");
  if (s.kv_pool) {
    kvRow.hidden = false;
    const p = s.kv_pool;
    const allocated = kvAllocated(p);
    const utilization = p.cells > 0 ? allocated / p.cells : 0;
    const ratio = Math.min(1, utilization);
    const held = p.slots.length ? `slots: ${fmtTokens(p.slots.reduce((a, x) => a + x, 0))}` : null;
    const main = p.main > 0 ? `main: ${fmtTokens(p.main)}` : null;
    const bracket = held && main ? ` [${held} · ${main}]` : held ? ` [${held}]` : main ? ` [${main}]` : "";
    setGauge($("kv-fill"), $("kv-face"), ratio, `${fmtTokens(allocated)} of ${fmtTokens(p.cells)} KV entries allocated (${(utilization * 100).toFixed(1)}%)${bracket}`, "accent");
  } else {
    kvRow.hidden = true;
  }

  const visRow = $("vision-row");
  const vg = visionGauge(s.vision);
  if (vg) {
    visRow.hidden = false;
    setGauge($("vision-fill"), $("vision-face"), vg.ratio, vg.label, "accent");
  } else {
    visRow.hidden = true;
  }

  setText($("s-server"), `${s.host}:${s.port} · ${bindLabel(s.host)} · ${s.api_key ? "API key required" : "no API key"}`);

  const busy = s.running > 0 || s.state === "generating" || s.slots.some((x) => x.status !== "idle");
  const activeSlots = s.slots.filter((x) => x.status !== "idle").length;
  let pVal = null, dVal = null, note;
  if (busy) {
    const pSum = s.slots.filter((x) => x.status === "prefill").reduce((a, x) => a + (x.prompt_tps || 0), 0);
    const dSum = s.slots.filter((x) => x.status === "decoding").reduce((a, x) => a + (x.decode_tps || 0), 0);
    pVal = pSum > 0 ? pSum : null;
    dVal = dSum > 0 ? dSum : null;
    note = activeSlots > 0 ? `   (${activeSlots} active)` : "   (no slot held)";
  } else {
    note = "   (idle)";
  }

  // The slot stats column's law in HTML: dim label, right-aligned figure inside a fixed cell,
  // dim unit - and the phase colors from those rows on the live figures: warm while prefill
  // runs, cool while decode runs, faded where no reading exists. Performance and the Speed
  // line below share these cells, so prefill and decode land in one pair of columns.
  const fld = (host, label, text, cls, unit, width) => {
    const l = document.createElement("span");
    l.className = "dim";
    l.textContent = label;
    const v = document.createElement("span");
    if (cls) v.className = cls;
    v.textContent = String(text).padStart(width ?? 6, " ");
    const u = document.createElement("span");
    u.className = "dim";
    u.textContent = unit;
    host.append(l, v, u);
  };
  const perfEl = $("s-perf");
  perfEl.innerHTML = "";
  fld(perfEl, "prefill ", pVal === null ? "-" : pVal.toFixed(0), pVal === null ? "dim" : "warn", " tok/s");
  perfEl.append(document.createTextNode("   "));
  fld(perfEl, "decode ", dVal === null ? "-" : dVal.toFixed(1), dVal === null ? "dim" : "accent", " tok/s");
  const nt = document.createElement("span");
  nt.className = "dim";
  nt.textContent = note;
  perfEl.append(nt);

  const busySlots = s.slots.filter((x) => x.status !== "idle").length;
  let reqTxt = `${fmtTokens(s.totals.requests)} served · ${s.running} in engine · ${s.queued} waiting`;
  if (busySlots !== s.running) reqTxt += ` (${busySlots} slots busy)`;
  const reqEl = $("s-requests");
  reqEl.innerHTML = "";
  reqEl.append(document.createTextNode(reqTxt));
  if (s.engine_crashes > 0) {
    const w = document.createElement("span");
    w.className = "warn-text";
    w.textContent = `   engine crashes ${s.engine_crashes} · restarts ${s.engine_restarts}`;
    reqEl.append(w);
  }
  if (s.engine_down) {
    const d = document.createElement("span");
    d.className = "bad-text";
    d.textContent = `   down: ${s.engine_down}`;
    reqEl.append(d);
  }

  // ---- Speed, last N: one line under Performance, its figures in the columns the live
  // rates above own. Averages are history, so every figure - sample or dash - wears the
  // slots pane's faded historical treatment; nothing on this line claims to be live.
  const sum = summarize(s.recent, SUMMARY_N);
  const spEl = $("s-speed");
  spEl.innerHTML = "";
  fld(spEl, "prefill ", sum.prompt_tps === null ? "-" : sum.prompt_tps.toFixed(0), "dim", " tok/s");
  spEl.append(document.createTextNode("   "));
  fld(spEl, "decode ", sum.decode_tps === null ? "-" : sum.decode_tps.toFixed(1), "dim", " tok/s");
  spEl.append(document.createTextNode("  "));
  fld(spEl, "1st ", sum.ttft_ms === null ? "-" : (sum.ttft_ms / 1000).toFixed(2), "dim", " s", 5);
  spEl.append(document.createTextNode("  "));
  fld(spEl, "MTP ", sum.acceptance === null ? "--%" : `${(sum.acceptance * 100).toFixed(0)}`.padStart(3, " ") + "%", "dim", "", 4);

  // ---- Slots
  renderSlots(s);

  // ---- Recent requests (rebuilt only when the data changed)
  const stamp = JSON.stringify(s.recent);
  if (stamp !== recentStamp) {
    recentStamp = stamp;
    renderRecent(s);
  }
}

function slotRowEls(isMain) {
  const root = document.createElement("div");
  root.className = "slotrow";
  const id = document.createElement("div");
  id.className = "slotid";
  const name = document.createElement("b");
  const status = document.createElement("span");
  status.className = "status dim";
  id.append(name, document.createTextNode("  "), status);
  const gauge = document.createElement("div");
  gauge.className = "gauge";
  const fill = document.createElement("div");
  fill.className = "fill";
  const face = document.createElement("span");
  face.className = "face mono";
  gauge.append(fill, face);
  const stats = document.createElement("div");
  stats.className = "slotstats";
  root.append(id, gauge, stats);
  return { root, name, status, fill, face, stats, isMain };
}

function renderSlots(s) {
  $("slots-title").textContent = `Slots (${s.n_parallel})`;
  const shape = s.slots.map((x) => x.name).join("|");
  if (shape !== slotShape) {
    slotShape = shape;
    const host = $("slot-rows");
    host.innerHTML = "";
    slotCells = s.slots.map((slot) => {
      const els = slotRowEls(slot.is_main);
      host.append(els.root);
      return els;
    });
  }
  for (let i = 0; i < s.slots.length; i++) {
    const slot = s.slots[i];
    const els = slotCells[i];
    if (!els) continue;
    setText(els.name, slot.name.trim());

    let statusText, statusCls, fillCls;
    if (els.isMain) {
      statusText = slot.ctx_in_use > 0 ? "● cached" : "● empty";
      statusCls = "dim";
      fillCls = "";
    } else {
      ({ statusText, statusCls } =
        slot.status === "decoding"
          ? { statusText: "● decoding", statusCls: "good" }
          : slot.status === "prefill"
            ? { statusText: "● prefill", statusCls: "warn" }
            : { statusText: "● idle", statusCls: "dim" });
      fillCls = slot.status === "decoding" ? "accent" : slot.status === "prefill" ? "warn" : "";
    }
    setText(els.status, statusText);
    if (els.status.className !== `status ${statusCls}`) els.status.className = `status ${statusCls}`;

    // The bar's face text follows the TUI's three shapes: prefill progress with ETA, decode
    // occupancy with cache hit, idle occupancy marked [cached] (ui.rs draw_status).
    let ratio = slot.ctx_max > 0 ? Math.min(1, slot.ctx_in_use / slot.ctx_max) : 0;
    let faceText;
    if (slot.status === "prefill" && !els.isMain) {
      const target = Math.max(slot.prompt_tokens, slot.ctx_in_use);
      const done = slot.gen_tokens;
      const pct = target > 0 ? Math.min(100, (done / target) * 100) : 0;
      ratio = target > 0 ? Math.min(1, done / target) : 0;
      const remaining = Math.max(0, target - done);
      let eta = slot.prefill_eta_s;
      if (eta === null && slot.prompt_tps > 0) eta = remaining / slot.prompt_tps;
      if (eta !== null && eta !== undefined && eta >= 1) {
        const etaStr = eta >= 60 ? `${Math.floor(eta / 60)}m ${Math.floor(eta % 60)}s left` : `${eta.toFixed(0)}s left`;
        faceText = `${fmtTokens(done)} of ${fmtTokens(target)} prefilled (${pct.toFixed(0)}%, ${etaStr})`;
      } else {
        faceText = `${fmtTokens(done)} of ${fmtTokens(target)} prefilled (${pct.toFixed(0)}%)`;
      }
    } else if (slot.status === "decoding" && !els.isMain) {
      faceText =
        slot.cache_reused > 0 && slot.prompt_tokens > 0
          ? `${fmtTokens(slot.ctx_in_use)} of ${fmtTokens(slot.ctx_max)} (${(ratio * 100).toFixed(0)}%) · ${Math.min(100, (slot.cache_reused / slot.prompt_tokens) * 100).toFixed(0)}% cache hit`
          : `${fmtTokens(slot.ctx_in_use)} of ${fmtTokens(slot.ctx_max)} (${(ratio * 100).toFixed(0)}%)`;
    } else {
      faceText =
        slot.ctx_in_use > 0
          ? `${fmtTokens(slot.ctx_in_use)} of ${fmtTokens(slot.ctx_max)} (${(ratio * 100).toFixed(0)}%) [cached]`
          : `0 of ${fmtTokens(slot.ctx_max)} (0%)`;
    }
    setGauge(els.fill, els.face, ratio, faceText, fillCls || "");

    if (els.isMain) {
      // The two leading spaces put the caption under the stat cells exactly like the TUI's, so
      // its "shared" starts where every slot row starts its prefill label.
      setText(els.stats, "  shared prompt prefix cache (reused across slots)");
      els.stats.className = "slotstats cap";
    } else {
      // The TUI's stats column (ui.rs draw_status), cell for cell: every figure is right-aligned
      // inside a fixed width and the server-side caps keep values inside it, so digits and dashes
      // never drag the unit labels after them. `white-space: pre` on .slotstats preserves the
      // padding inside the colored spans. Phase styling mirrors the TUI: the rate a phase owns is
      // bold while that phase runs, dim history otherwise; 1st/MTP go dim only when idle.
      const pad = (text, width) => String(text).padStart(width, " ");
      const pCell = slot.prefill_cached
        ? pad("🚀", 6)
        : slot.prompt_tps === null
          ? pad("-", 6)
          : pad(slot.prompt_tps.toFixed(0), 6);
      const dCell =
        slot.decode_tps === null ? pad("-", 6) : pad(slot.decode_tps.toFixed(1), 6);
      // The TUI drops to whole seconds past 99.95 s so the field stays five wide (ui.rs).
      let tCell;
      if (slot.ttft_ms === null) tCell = pad("-", 5);
      else {
        const secs = slot.ttft_ms / 1000;
        tCell = pad(secs < 100 ? secs.toFixed(2) : secs.toFixed(0), 5);
      }
      const mCell =
        slot.acceptance === null ? "--%" : `${pad((slot.acceptance * 100).toFixed(0), 3)}%`;
      const idle = slot.status === "idle";
      els.stats.className = "slotstats";
      els.stats.innerHTML = "";
      const field = (label, value, unit, cls) => {
        const l = document.createElement("span");
        l.textContent = label;
        const bb = document.createElement("b");
        bb.textContent = value;
        if (cls) bb.className = cls;
        else if (idle) bb.className = "dim";
        const u = document.createElement("span");
        u.textContent = unit;
        els.stats.append(l, bb, u);
      };
      field(
        "  prefill ",
        pCell,
        // The unit belongs to the field, not the figure: even under the 🚀 the cell reads
        // `t/s`, exactly as the TUI's stats line does (ui.rs draw_status), so both panes show
        // `prefill 🚀 t/s` and the decode column never hops between cached and fresh turns.
        " t/s",
        slot.status === "prefill" ? "warn" : "dim",
      );
      field("   decode ", dCell, " t/s", slot.status === "decoding" ? "accent" : "dim");
      field("  1st ", tCell, " s", "");
      field("   MTP ", mCell, "", "");
    }
  }
}

function renderRecent(s) {
  const body = $("recent-body");
  $("recent-title").textContent = s.recent.length
    ? "Recent requests, newest first"
    : "Recent requests (none yet)";
  body.innerHTML = "";
  if (!s.recent.length) {
    const tr = document.createElement("tr");
    tr.className = "empty-row";
    const td = document.createElement("td");
    td.colSpan = 10;
    td.textContent = "No requests yet. API calls will appear here automatically.";
    tr.append(td);
    body.append(tr);
    return;
  }
  for (const r of s.recent) {
    const pTps = reqTps(r, "prompt");
    const dTps = reqTps(r, "decode");
    const cells = [
      String(r.slot),
      fmtTokens(r.prompt_tokens),
      fmtTokens(r.reused),
      fmtTokens(r.output_tokens),
      pTps === null ? "-" : pTps.toFixed(0),
      dTps === null ? "-" : dTps.toFixed(1),
      r.ttft_ms > 0 ? `${(r.ttft_ms / 1000).toFixed(2)} s` : "-",
      r.vision_ms > 0 ? `${r.vision_ms.toFixed(0)} ms` : "-",
      r.drafts > 0 ? `${((r.accepted / r.drafts) * 100).toFixed(0)}%` : "-",
      r.finish || "-",
    ];
    const tr = document.createElement("tr");
    for (const c of cells) {
      const td = document.createElement("td");
      td.textContent = c;
      tr.append(td);
    }
    body.append(tr);
  }
}

/* ---------------------------------------------------------------- loop */

async function tick() {
  if (inflight) return;
  inflight = true;
  try {
    const s = await fetchSnapshot();
    lastSnapshot = s;
    if (disconnected !== null) {
      disconnected = null;
      banner(null);
    }
    render(s);
  } catch (e) {
    const msg = e && e.message === "the server wants an API key" ? null : String((e && e.message) || e);
    if (msg !== null && disconnected !== msg) {
      disconnected = msg;
      banner(`Cannot reach the server: ${msg} — retrying.`);
    } else if (msg === null) {
      /* needKey() already raised the banner */
    }
  } finally {
    inflight = false;
  }
}

setInterval(tick, POLL_MS);
tick();
/* ---------------------------------------------------------------- chat */

const CHAT_HINT =
  "Messages stay in this browser tab only — nothing is stored on the server. Sent to the loaded model through the same API as any client.";

const chat = {
  messages: [], // the conversation sent to the API: {role, content} pairs only
  abort: null, // AbortController while a reply streams
  disabled: false, // the server refuses chat here (--no-web-chat); stays until reload
};

$("tab-monitor").onclick = () => showView("monitor");
$("tab-chat").onclick = () => showView("chat");
$("tab-tune").onclick = () => showView("tune");

function showView(which) {
  $("view-monitor").hidden = which !== "monitor";
  $("view-chat").hidden = which !== "chat";
  $("view-tune").hidden = which !== "tune";
  for (const t of ["monitor", "chat", "tune"]) {
    $("tab-" + t).classList.toggle("active", t === which);
  }
  if (which === "chat") $("chat-input").focus();
  if (which === "tune") tuneRefresh(false);
}

function chatNote(text) {
  const p = document.createElement("p");
  p.className = "chat-note";
  p.textContent = text;
  $("chat-log").append(p);
  return p;
}

// A message bubble: the role label plus one body span (two for assistant replies that think first).
function chatBubble(role) {
  const msg = document.createElement("div");
  msg.className = "msg " + role;
  const who = document.createElement("span");
  who.className = "who";
  who.textContent = role === "user" ? "You" : role === "assistant" ? "Talus" : "Note";
  const body = document.createElement("span");
  msg.append(who, body);
  $("chat-log").append(msg);
  return { msg, body };
}

function nearBottom() {
  const log = $("chat-log");
  return log.scrollHeight - log.scrollTop - log.clientHeight < 90;
}

function scrollChat(force) {
  const log = $("chat-log");
  if (force || nearBottom()) log.scrollTop = log.scrollHeight;
}

function chatBusy(on) {
  $("chat-send").hidden = on;
  $("chat-stop").hidden = !on;
  $("chat-send").disabled = on || chat.disabled;
  $("chat-input").disabled = on || chat.disabled;
  $("chat-status").textContent = on ? "generating…" : "";
}

function chatError(text) {
  const { msg } = chatBubble("error");
  msg.querySelector(".who").remove();
  msg.append(document.createTextNode(text));
  scrollChat(true);
}

$("chat-composer").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const text = $("chat-input").value.trim();
  if (!text || chat.abort || chat.disabled) return;
  const hint = $("chat-hint");
  if (hint) hint.remove();

  const user = chatBubble("user");
  user.body.textContent = text;
  scrollChat(true);
  $("chat-input").value = "";
  chat.messages.push({ role: "user", content: text });

  const asst = chatBubble("assistant");
  let thinkEl = null;
  let reply = ""; // anything streamed so far; kept when a stream dies mid-reply
  chat.abort = new AbortController();
  chatBusy(true);

  // The exchange never reached the model: take both bubbles and the history entry back out, so
  // fixing the problem and sending again leaves one clean turn behind.
  const rollback = () => {
    user.msg.remove();
    asst.msg.remove();
    chat.messages.pop();
  };

  try {
    const headers = { "Content-Type": "application/json" };
    if (apiKey) headers.Authorization = "Bearer " + apiKey;
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers,
      body: JSON.stringify({ messages: chat.messages, stream: true }),
      signal: chat.abort.signal,
    });

    if (res.status === 401) {
      needKey();
      rollback();
      chatError("The server wants an API key — set it above, then send again.");
      return;
    }
    if (res.status === 403) {
      rollback();
      chat.disabled = true;
      chatBusy(false);
      chatError("Chat is disabled on this server (--no-web-chat). The monitor keeps working.");
      return;
    }
    if (!res.ok || !res.body) {
      let detail = "HTTP " + res.status;
      try {
        const j = await res.json();
        if (j && j.error && j.error.message) detail = j.error.message;
      } catch (_) {}
      rollback();
      chatError("The request failed: " + detail);
      return;
    }

    // SSE: one `data: {json}` per line, `[DONE]` at the end. Deltas carry either the thinking or
    // the answer text; both stream in as they are produced.
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let streamErr = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]") continue;
        let chunk;
        try {
          chunk = JSON.parse(payload);
        } catch (_) {
          continue;
        }
        if (chunk && chunk.error) {
          streamErr =
            (chunk.error && typeof chunk.error.message === "string" && chunk.error.message) ||
            (typeof chunk.error === "string" ? chunk.error : "stream error");
          continue;
        }
        const delta = chunk.choices && chunk.choices[0] && chunk.choices[0].delta;
        if (!delta) continue;
        if (typeof delta.reasoning_content === "string" && delta.reasoning_content) {
          if (!thinkEl) {
            thinkEl = document.createElement("div");
            thinkEl.className = "think";
            asst.msg.insertBefore(thinkEl, asst.body);
          }
          thinkEl.textContent += delta.reasoning_content;
        }
        if (typeof delta.content === "string" && delta.content) {
          reply += delta.content;
          asst.body.textContent = reply;
        }
        scrollChat(false);
      }
    }

    if (streamErr) {
      if (!reply && !thinkEl) {
        rollback();
        chatError("The request failed: " + streamErr);
        return;
      }
      chatError("The stream ended with an error: " + streamErr);
    }

    if (!reply) {
      // Nothing but thinking (or nothing at all): keep the bubble honest about it.
      if (!thinkEl) asst.msg.remove();
      else if (!asst.body.textContent) asst.body.textContent = "(no answer text — see the thinking above)";
    }
    chat.messages.push({ role: "assistant", content: reply });
  } catch (e) {
    const stopped = e && e.name === "AbortError";
    if (reply) {
      // The stream died (or was stopped) mid-reply: the partial answer stays on screen and in the
      // conversation, so the next turn still has its context.
      chat.messages.push({ role: "assistant", content: reply });
      chatNote(stopped ? "Stopped." : "The connection dropped — keeping the partial answer.");
    } else {
      rollback();
      if (!stopped) chatError("The request failed: " + String((e && e.message) || e));
    }
  } finally {
    chat.abort = null;
    chatBusy(false);
    $("chat-input").focus();
  }
});

$("chat-stop").onclick = () => {
  if (chat.abort) chat.abort.abort();
};

$("chat-clear").onclick = () => {
  if (chat.abort) return; // stop first: the stream owns the log right now
  chat.messages = [];
  const log = $("chat-log");
  log.innerHTML = "";
  chatNote(CHAT_HINT);
};

$("chat-input").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey) {
    ev.preventDefault();
    $("chat-composer").requestSubmit();
  }
});

/* ---------------------------------------------------------------- tune */

// The control plane (POST /v1/talus/apply) restarts the engine to change what it serves: model,
// Accuracy/Speed level and its options, and the bind. The catalog comes from
// GET /v1/talus/presets — never hardcoded here, so the UI follows whatever the server's build
// knows. A dry run previews the change list without touching anything; the real apply asks once.
const tune = {
  presets: null, // last /v1/talus/presets payload
  model: null, // catalog id being edited
  draft: {}, // option id -> value, what Apply would send as "choices"
  bind: "local",
  busy: false, // an apply/restart is under way; the form locks until the engine is back
  confirming: false,
  err: null, // last apply/preview failure, shown inside the form until the next edit
  preview: null, // last dry-run's change list
};

// Any user edit resets the confirm state and any stale error, then rebuilds.
function tuneTouch() {
  tune.confirming = false;
  tune.err = null;
  tune.preview = null;
  tuneRender();
}

// The server's error shape, or a generic line: never throw at the caller.
async function tunePost(body) {
  const headers = { "Content-Type": "application/json", Accept: "application/json" };
  if (apiKey) headers.Authorization = "Bearer " + apiKey;
  let res;
  try {
    res = await fetch("/v1/talus/apply", { method: "POST", headers, body: JSON.stringify(body) });
  } catch (e) {
    return { code: 0, message: String((e && e.message) || e), json: null };
  }
  let json = null;
  try {
    json = await res.json();
  } catch (_) {}
  if (res.status === 401) needKey();
  const msg = json && json.error && (json.error.message || json.error);
  return { code: res.status, message: typeof msg === "string" ? msg : "HTTP " + res.status, json };
}

const GROUP_TITLES = { common: "Everyday switches", accuracy: "Accuracy / Speed", advanced: "Memory savers" };
const QUALITY_LABEL = { exact: "same output", gated: "quality-gated", reduced: "may lower quality" };

function tuneModel() {
  return tune.presets && (tune.presets.models || []).find((m) => m.id === tune.model);
}

// Which level the draft currently matches, or null when it sits between levels ("custom"). This
// mirrors stats.rs/level_of: compare the non-default Accuracy-group choices against what each
// level sets — Balanced first, like the Rust side.
function tuneLevelOf(model, draft) {
  const optOf = (id) => (model.options || []).find((o) => o.id === id);
  const norm = (entries) =>
    JSON.stringify(
      Object.entries(entries)
        .filter(([k, v]) => {
          const o = optOf(k);
          return o && o.group === "accuracy" && v !== o.default;
        })
        .sort(),
    );
  const mine = norm(draft);
  for (const id of ["balanced", "reference", "fast"]) {
    if (mine === norm((model.levels || {})[id] || {})) return id;
  }
  return null;
}

function tuneSetLevel(model, levelId) {
  const sets = (model.levels || {})[levelId] || {};
  for (const [k, v] of Object.entries(sets)) tune.draft[k] = v;
  // Accuracy options left at their default drop out of the draft, so selections compare by meaning.
  for (const o of model.options || []) {
    if (o.group === "accuracy" && !(o.id in sets) && tune.draft[o.id] === o.default) delete tune.draft[o.id];
  }
}

function tuneRender() {
  const host = $("tune-body");
  const p = tune.presets;
  if (!p) return;
  if (!p.enabled) {
    host.innerHTML = "";
    const note = document.createElement("p");
    note.className = "chat-note";
    note.textContent =
      "The control plane is off: this server was started without --control-dir, so what it serves cannot be changed here. Ask the operator to restart it with a control directory (see docs/TUI.md).";
    host.append(note);
    return;
  }
  host.innerHTML = "";

  const model = tuneModel();
  if (!model) {
    host.append(Object.assign(document.createElement("p"), { className: "chat-note", textContent: "Unknown model selection." }));
    return;
  }

  // ---- what is being served now, and the last failure if any
  const sel = p.selection || {};
  const statusLine = document.createElement("p");
  statusLine.className = "tune-statusline";
  const activeName = (p.models || []).find((m) => m.id === p.active);
  statusLine.textContent = `Serving ${activeName ? activeName.name : p.active || "?"} now.`;
  host.append(statusLine);
  const lastError = lastSnapshot && lastSnapshot.last_error;
  if (lastError && lastError.error) {
    const err = document.createElement("p");
    err.className = "tune-lasterror";
    err.textContent = `Last change did not start (${lastError.selection ? lastError.selection.model : "?"}): ${lastError.error} — the server fell back to its last good settings.`;
    host.append(err);
  }

  // ---- model picker
  const form = document.createElement("div");
  form.className = "tune-form";
  const mkRow = (labelText, control) => {
    const row = document.createElement("div");
    row.className = "tune-row";
    const lab = document.createElement("label");
    lab.textContent = labelText;
    row.append(lab, control);
    return row;
  };
  const modelSel = document.createElement("select");
  for (const m of p.models || []) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.available ? m.name : `${m.name} (no run config)`;
    opt.disabled = !m.available;
    if (m.id === tune.model) opt.selected = true;
    modelSel.append(opt);
  }
  modelSel.onchange = () => {
    tune.model = modelSel.value;
    const m = tuneModel();
    tune.draft = { ...((p.selection && p.selection.choices) || {}) };
    // A fresh model starts from its own defaults, not the previous model's choices.
    if (!m || m.id !== (sel.model || p.active)) tune.draft = {};
    tuneTouch();
  };
  form.append(mkRow("Model", modelSel));

  // ---- level buttons
  const levelBar = document.createElement("div");
  levelBar.className = "levelbar";
  const current = tuneLevelOf(model, tune.draft);
  for (const [id, label] of [["reference", "Reference"], ["balanced", "Balanced"], ["fast", "Fast"]]) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "levelbtn" + (current === id ? " active" : "");
    b.textContent = label;
    b.title = id === "reference" ? "Exact reference numerics" : id === "fast" ? model.fastNote || "Balanced plus the quality-reducing opt-ins" : "Our tuned defaults (recommended)";
    b.onclick = () => {
      tuneSetLevel(model, id);
      tuneTouch();
    };
    levelBar.append(b);
  }
  const lvlNote = document.createElement("span");
  lvlNote.className = "cap";
  lvlNote.textContent = current ? "" : "custom — the options below sit between levels";
  levelBar.append(lvlNote);
  form.append(mkRow("Level", levelBar));

  // ---- the options, grouped
  const byGroup = { common: [], accuracy: [], advanced: [] };
  for (const o of model.options || []) (byGroup[o.group] || byGroup.common).push(o);
  for (const g of ["common", "accuracy", "advanced"]) {
    if (!byGroup[g].length) continue;
    const head = document.createElement("h3");
    head.className = "tune-group";
    head.textContent = GROUP_TITLES[g] || g;
    form.append(head);
    for (const o of byGroup[g]) {
      const value = tune.draft[o.id] ?? o.default;
      const reqMet = !o.requires || (tune.draft[o.requires.option] ?? (model.options.find((x) => x.id === o.requires.option) || {}).default) === o.requires.value;
      const row = document.createElement("div");
      row.className = "tune-row" + (reqMet ? "" : " dimrow");
      const lab = document.createElement("label");
      const name = document.createElement("b");
      name.textContent = o.label + " ";
      const badge = document.createElement("span");
      badge.className = "qbadge " + (o.quality === "reduced" ? "warn" : o.quality === "gated" ? "ok" : "dim2");
      badge.textContent = QUALITY_LABEL[o.quality] || o.quality;
      lab.append(name, badge);
      lab.title = `${o.description}\nTradeoff: ${o.tradeoff}\nSwitch: ${o.switch}`;
      const sel2 = document.createElement("select");
      for (const c of o.choices) {
        const opt = document.createElement("option");
        opt.value = c.value;
        opt.textContent = c.label;
        if (c.value === value) opt.selected = true;
        sel2.append(opt);
      }
      sel2.onchange = () => {
        tune.draft[o.id] = sel2.value;
        tuneTouch(); // re-derive the level badge and any requires-gating
      };
      const note = document.createElement("span");
      note.className = "cap";
      if (!reqMet) note.textContent = `needs ${o.requires.option} = ${o.requires.value}`;
      else if (value !== o.default) note.textContent = "changed from the default";
      row.append(lab, sel2, note);
      form.append(row);
    }
  }

  // ---- bind
  const bindSel = document.createElement("select");
  for (const [id, label] of [["local", "This computer only"], ["lan", "Local network (API key required)"]]) {
    const opt = document.createElement("option");
    opt.value = id;
    opt.textContent = label;
    if (id === tune.bind) opt.selected = true;
    bindSel.append(opt);
  }
  bindSel.onchange = () => {
    tune.bind = bindSel.value;
    tuneTouch();
  };
  form.append(mkRow("Listen on", bindSel));
  if (tune.bind === "lan" && !(lastSnapshot && lastSnapshot.api_key)) {
    const warn = document.createElement("p");
    warn.className = "tune-lasterror";
    warn.textContent = "Local network access needs an API key: set one from the TUI or keep this computer only.";
    form.append(warn);
  }

  // ---- actions
  const actions = document.createElement("div");
  actions.className = "composer-actions tune-actions";
  const switching = (sel.model || p.active) !== tune.model;
  const previewBtn = document.createElement("button");
  previewBtn.type = "button";
  previewBtn.textContent = "Preview changes";
  previewBtn.onclick = () => tuneAct(true);
  const applyBtn = document.createElement("button");
  applyBtn.type = "button";
  applyBtn.id = "tune-apply";
  applyBtn.textContent = tune.busy ? "Restarting…" : "Apply";
  applyBtn.disabled = tune.busy;
  applyBtn.onclick = () => {
    if (tune.confirming) tuneAct(false);
    else {
      // The confirm question outranks any stale result line from a preview or an earlier apply.
      tune.confirming = true;
      tune.preview = null;
      tune.err = null;
      tuneRender();
    }
  };
  actions.append(previewBtn, applyBtn);
  if (tune.confirming) {
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.className = "ghost";
    cancel.textContent = "cancel";
    cancel.onclick = () => tuneTouch();
    actions.append(cancel);
  }
  form.append(actions);

  const msg = document.createElement("p");
  msg.id = "tune-msg";
  msg.className = tune.err ? "tune-lasterror" : "chat-note";
  if (tune.err) {
    msg.textContent = tune.err;
  } else if (tune.preview) {
    msg.textContent = tune.preview;
  } else if (tune.confirming) {
    msg.textContent = switching
      ? `Apply to ${model.name}? Serving stops while it loads — this can take a few minutes.`
      : "Apply? Serving pauses briefly while the engine restarts.";
  }
  host.append(form, msg);
}

async function tuneAct(dryRun) {
  if (tune.busy) return;
  const model = tuneModel();
  if (!model) return;
  // The selection stamp before this apply: the server moves it when the new process is back.
  const beforeStamp = tune.presets && tune.presets.selection ? tune.presets.selection.applied_at : undefined;
  const body = { model: tune.model, choices: { ...tune.draft }, bind: tune.bind };
  if (dryRun) body.dry_run = true;
  tune.busy = !dryRun;
  tune.err = null;
  tune.preview = null;
  const msgEl = $("tune-msg");
  if (msgEl) msgEl.textContent = dryRun ? "Checking…" : "Applying…";
  const res = await tunePost(body);
  tune.busy = false;
  if (res.code === 0 || res.code >= 400) {
    tune.confirming = false;
    tune.err = res.message;
    tuneRender();
    return;
  }
  const json = res.json || {};
  const changes = Array.isArray(json.changes) ? json.changes : [];
  if (dryRun) {
    tune.err = null;
    tune.preview = changes.length ? "Changes: " + changes.join(" · ") : "Nothing to change — this is exactly what is being served.";
    tune.confirming = false;
    tuneRender();
    return;
  }
  // 202 restarting: apply already wrote the new run config (with a fresh `applied_at`) before the
  // re-exec, so the catalog tells us exactly when the new process is back: poll it until the
  // selection stamp moves. Downtime in between shows up as fetch failures in the monitor.
  tune.confirming = false;
  tune.preview = `Restarting with: ${changes.join(" · ") || tune.model} — this page reconnects by itself.`;
  tuneRender();
  waitForAppliedAt(beforeStamp);
}

// After an apply, poll the presets until the server reports a selection stamped after `before`
// (unix seconds). A failed start rolls back to the last good config and never stamps: give up
// after five minutes and let the Tune tab's last-error line tell the story.
function waitForAppliedAt(before) {
  const deadline = Date.now() + 5 * 60 * 1000;
  const iv = setInterval(async () => {
    if (Date.now() > deadline) {
      clearInterval(iv);
      if (!$("view-tune").hidden) {
        tune.err = "The server has not come back with the new settings — check the Monitor tab.";
        tuneRender();
      }
      return;
    }
    try {
      const p = await api("/v1/talus/presets");
      const at = p.selection && typeof p.selection.applied_at === "number" ? p.selection.applied_at : null;
      if (at !== null && (before === undefined || at > before)) {
        clearInterval(iv);
        tune.presets = p;
        const sel = p.selection || {};
        tune.model = sel.model || tune.model;
        tune.draft = { ...(sel.choices || {}) };
        tune.bind = sel.bind === "lan" ? "lan" : "local";
        tune.preview = null;
        tuneRender();
      }
    } catch (_) {
      /* the engine is mid-restart: the next tick tries again */
    }
  }, 2000);
}

function tuneRefresh(force) {
  api("/v1/talus/presets")
    .then((p) => {
      if (force || !tune.presets) {
        const sel = p.selection || {};
        tune.model = sel.model || p.active || (p.models || []).find((m) => m.available)?.id || null;
        tune.draft = { ...(sel.choices || {}) };
        // Without a TUI record, fall back to what the server actually listens on.
        tune.bind =
          sel.bind === "lan" ? "lan" : sel.bind === "local" ? "local" : lastSnapshot && lastSnapshot.host === "0.0.0.0" ? "lan" : "local";
      }
      tune.presets = p;
      tuneRender();
    })
    .catch(() => {
      const host = $("tune-body");
      if (host && !tune.presets) {
        host.innerHTML = "";
        const note = document.createElement("p");
        note.className = "chat-note";
        note.textContent = "Cannot load the tuning catalog — is the server reachable?";
        host.append(note);
      }
    });
}
