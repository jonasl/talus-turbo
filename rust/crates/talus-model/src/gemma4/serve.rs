//! stdio engine-protocol front end for Gemma 4 26B A4B.
//!
//! Speaks the serving line protocol of the laguna engine: `INFO …`/`READY
//! {ctx} stop` on start; `GEN {max_new} [k=v]… t1,t2,…` per request, answered
//! with `PP {done} {n} {ms} {tps}` progress, per-token `T {id}` and a
//! thirteen-field `DONE`; `STOP` interrupts a running turn (delivered by a
//! background stdin reader thread, polled between steps), `QUIT` ends the
//! session.  Tokenization and chat templating stay server-side; picture rows
//! (`GENI`) and tower geometry (`VGEOM`) arrive with the vision mmproj.

use std::io::{self, Write};
use std::sync::Arc;

use talus_core_api::Result;
use talus_sched::{
    apply_yield_decode_events, drain_layer_yield_decode, write_mem_line, write_vms_line,
    AdmitOutcome, BatchedEngineDriver, ClearOutcome, DecodeInterleaver, DecodeStepEvent,
    DriverSlot, DriverSlotPhase, EngineCore, FinishReason, FirstTokenOutcome, InputQueue,
    LayerYieldPlanner, PrefillChunkOutcome, PrefillError, SessionCommandOutcome, SlotId,
    SlotRequest, SlotRequestError,
};
use talus_spec::sampling::{sample_from_logits, Mt19937_64, SampCfg};
use talus_text::json_grammar::Matcher;

use crate::grammar::{self, GrammarCtx};

/// Sample one token from `logits`, optionally masked by a JSON-schema [`Matcher`].
/// Returns `None` if the grammar admits no valid continuation token.
fn sample_or_grammar(
    logits: &[f32],
    samp: &SampCfg,
    hist: &[i32],
    rng: &mut Mt19937_64,
    matcher: Option<&Matcher>,
) -> Option<i32> {
    if let Some(m) = matcher {
        let greedy = samp.is_greedy() && !samp.has_penalties(hist);
        let mut g_scratch = Vec::new();
        grammar::pick(m, logits, greedy, &mut g_scratch, |masked| {
            sample_from_logits(masked, samp, hist, rng)
        })
    } else {
        Some(sample_from_logits(logits, samp, hist, rng))
    }
}
use talus_spec::ssamp::{self, SparseDist};

use crate::gemma4::engine::{Gemma4Engine, Gemma4Options};
use crate::gemma4::weights::{TOK_CHANNEL_CLOSE, TOK_CHANNEL_OPEN, TOK_THOUGHT};

/// Writes one protocol line to stdout and flushes (serving is line-sync).
/// Sampling defaults per the release recipe (temp 1.0, top-p 0.95, top-k 64);
/// `TALUS_GEMMA4_TEMP`/`_TOP_P`/`_TOP_K` and per-GEN `temperature=`/`top_p=`/
/// `top_k=` keys override in that order.
fn default_samp() -> SampCfg {
    let mut cfg = SampCfg::default();
    if let Some(v) = std::env::var_os("TALUS_GEMMA4_TEMP")
        .and_then(|v| v.to_str().and_then(|s| s.parse::<f32>().ok()))
    {
        cfg.temp = v;
    }
    if let Some(v) = std::env::var_os("TALUS_GEMMA4_TOP_P")
        .and_then(|v| v.to_str().and_then(|s| s.parse::<f32>().ok()))
    {
        cfg.top_p = v;
    }
    if let Some(v) = std::env::var_os("TALUS_GEMMA4_TOP_K")
        .and_then(|v| v.to_str().and_then(|s| s.parse::<i32>().ok()))
    {
        cfg.top_k = v;
    }
    cfg
}

/// Whether `cfg` reduces every sample to a plain argmax over the raw logits:
/// greedy mode with no penalties.  MTP speculative rounds (P1) verify with an
/// exact-match greedy compare, so any context-dependent transform — penalties
/// depend on the emitted prefix, temperature adds RNG — falls back to the
/// sequential loop instead.
fn spec_sampler_ok(cfg: &SampCfg) -> bool {
    cfg.is_greedy() && !cfg.has_penalties(&[]) && cfg.min_p <= 0.0 // min_p is a filter, not greedy; keep the gate strict
}

/// Exact speculative sampling knobs for gemma4 (see [`talus_spec::ssamp`]):
/// `TALUS_GEMMA4_SSAMP=0` restores the plain loop for sampled requests, and
/// `TALUS_GEMMA4_QTEMP` scales the drafter temperature when building q.
pub const SSAMP_ENV: &str = "TALUS_GEMMA4_SSAMP";
/// `TALUS_GEMMA4_PREFIX_CONT=0` disables strict-prefix KV continuation
/// (warm follow-ups fall back to full re-prefill).
const PREFIX_CONT_ENV: &str = "TALUS_GEMMA4_PREFIX_CONT";

/// Returns the error text with `CoreError::InvalidArgument`'s Display prefix stripped for
/// KV-pool-full errors so `talus-server` matches `POOL_FULL_PREFIX`.
fn pool_full_reason(e: &talus_core_api::CoreError) -> Option<&str> {
    match e {
        talus_core_api::CoreError::InvalidArgument { reason }
            if talus_mem::is_kv_pool_full_reason(reason) =>
        {
            Some(reason.as_str())
        }
        _ => None,
    }
}

fn cont_enabled() -> bool {
    !std::env::var_os(PREFIX_CONT_ENV).is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"))
}

/// The sampling distribution over one logits row under the request's full
/// transforms — delegated to [`ssamp::sparse_dist_from_logits`].
pub fn ssamp_dist(
    logits: &[f32],
    cfg: &SampCfg,
    recent: &[i32],
    scratch: &mut [f32],
) -> SparseDist {
    ssamp::sparse_dist_from_logits(logits, cfg, recent, scratch)
}

/// One exact speculative sampling round's decision — delegated to
/// [`ssamp::decide_spec_round_timed`].
pub fn ssamp_decide(
    rows: &mut [f32],
    v_len: usize,
    cap: f32,
    drafts: &[i32],
    qs: &[SparseDist],
    cfg: &SampCfg,
    base_recent: &[i32],
    scratch: &mut [f32],
    rng: &mut Mt19937_64,
) -> (usize, i32) {
    let r = ssamp::decide_spec_round_timed(
        rows,
        v_len,
        cap,
        drafts,
        qs,
        cfg,
        base_recent,
        scratch,
        rng,
        false,
    );
    (r.0, r.1)
}

/// [`ssamp_decide`] with optional wall-ms accounting when
/// `TALUS_GEMMA4_SPEC_TIME` is set; output is identical either way.
pub fn ssamp_decide_timed(
    rows: &mut [f32],
    v_len: usize,
    cap: f32,
    drafts: &[i32],
    qs: &[SparseDist],
    cfg: &SampCfg,
    base_recent: &[i32],
    scratch: &mut [f32],
    rng: &mut Mt19937_64,
    timed: bool,
) -> (usize, i32, f64, f64) {
    let timed = timed && std::env::var_os("TALUS_GEMMA4_SPEC_TIME").is_some();
    ssamp::decide_spec_round_timed(
        rows,
        v_len,
        cap,
        drafts,
        qs,
        cfg,
        base_recent,
        scratch,
        rng,
        timed,
    )
}

/// Final softcap: `cap·tanh(x/cap)`; no-op when the checkpoint carries none
/// (monotone, so greedy sampling is unaffected — temperature sampling is not).
pub fn serve_softcap(logits: &mut [f32], cap: f32) {
    ssamp::softcap_inplace(logits, cap);
}

/// Serves the stdio protocol until `QUIT` or stdin EOF.
/// Thought-channel budget tracker for `max_thinking_tokens`.
///
/// Watches the *output* id stream: `<|channel>` opens a channel, the `thought`
/// label token is free, and after `budget` body tokens the tracker asks to
/// force `<channel|>` in place of the next sample. A natural close that arrives
/// first wins, a reopened channel re-arms, and a negative budget never fires.
/// Enforcement lives here because the server's stop matching is text-side and
/// never sees a token.
#[derive(Default)]
struct ThinkTracker {
    budget: i64,
    open: bool,
    used: i64,
    force: bool,
}

impl ThinkTracker {
    fn new(budget: i64) -> Self {
        Self {
            budget,
            ..Self::default()
        }
    }

    /// The channel-close token if the budget was spent on the previous step.
    /// The caller must feed the returned token to the engine in place of a
    /// sample, exactly as if it had been drawn.
    fn take_forced(&mut self) -> Option<i32> {
        if self.force {
            self.force = false;
            Some(TOK_CHANNEL_CLOSE)
        } else {
            None
        }
    }

    /// Advance the machine over one emitted token.
    fn observe(&mut self, tok: i32) {
        if tok == TOK_CHANNEL_OPEN {
            self.open = true;
            self.used = 0;
            return;
        }
        if !self.open {
            return;
        }
        if tok == TOK_CHANNEL_CLOSE {
            self.open = false;
        } else if tok == TOK_THOUGHT && self.used == 0 {
            // Channel label, not thought content; a zero budget asked for a
            // pre-closed channel, i.e. no thinking at all.
            if self.budget == 0 {
                self.force = true;
            }
        } else if self.budget >= 0 {
            self.used += 1;
            if self.used >= self.budget {
                self.force = true;
            }
        }
    }
}

/// The engine's `/proc/self/status` shares, in the units the server's MEM
/// line uses: `anon_mib=` (RssAnon), `file_bytes=` (RssFile) and `gtt_mib=`
/// (VmRSS — on this UMA part every device allocation is resident host memory,
/// so RSS is the honest GTT-side ceiling).  All zeros when unreadable.
fn proc_mem_kib() -> (u64, u64, u64) {
    let mf = talus_mem::probe::probe_mem_figures();
    (mf.anon_kib, mf.file_kib, mf.rss_kib)
}

/// `MEM k=v ...` + `POOL ... mib=`: the footprint buckets the server's status
/// endpoint prices.  Emitted at boot and again whenever a KV pool grew.
fn emit_mem_only(engine: &Gemma4Engine, out: &mut (impl Write + ?Sized)) -> io::Result<()> {
    let f = engine.mem_figures();
    let (anon_kib, mut file_kib, rss_kib) = proc_mem_kib();
    if engine.model.weights_are_mapped() {
        // The weights bucket already prices these pages (zero-copy residency);
        // reporting them as file-resident too would double-count.
        file_kib = 0;
    }
    let ec = engine.expert_cache_stats();
    write_mem_line(
        out,
        &[
            ("weights", f.weights as u64),
            ("expert_cache", ec.mapped_bytes),
            ("expert_reclaimable", ec.reclaimable_bytes),
            ("mtp", f.mtp as u64),
            ("packed", f.packed as u64),
            ("scratch", f.scratch as u64),
            ("conv_cache", engine.conv_cache_bytes() as u64),
            ("slots", engine.kv_slots_bytes() as u64),
            ("gtt_mib", rss_kib / 1024),
            ("anon_mib", anon_kib / 1024),
            ("file_bytes", file_kib * 1024),
        ],
    )
}

/// Solo stdio serving entry point — rides the same [`BatchedEngineDriver`]
/// pipeline as [`serve_batched`] with `n_slots = 1`.
pub fn serve(engine: &mut Gemma4Engine, eos_ids: &[i32]) -> Result<()> {
    let mtp = engine.mtp_ready();
    serve_batched(engine, eos_ids, 1, mtp)
}

/// Validates and encodes a `GENI`/`BGENI`/`BPREFILL` `@raw` frame into vision
/// spans stored on the slot so concurrent prefills never clobber each other.
fn encode_vision_spans(
    engine: &mut Gemma4Engine,
    keys: &str,
    lens: &str,
    px: Option<&str>,
    frame: Option<Vec<u8>>,
    prompt: &[i32],
) -> std::result::Result<(Vec<super::vision::PicSpan>, f64, f64, String), String> {
    let Some(frame) = frame else {
        return Err("a GENI request without its @raw frame".to_string());
    };
    let (pics, prep, tower, vrow_line) = {
        let Some(vision) = engine.vision_mut() else {
            return Err("this engine has no native tower (no mmproj loaded)".to_string());
        };
        let pics = vision.plan(keys, lens, px, &frame)?;
        let (prep, tower) = vision.last_phase_ms();
        let vrow_line = vision.vrow_line();
        (pics, prep, tower, vrow_line)
    };
    let need: usize = pics.iter().map(|p| p.n).sum();
    let have = prompt
        .iter()
        .filter(|&&t| t == super::vision::IMG_SOFT)
        .count();
    if have != need {
        return Err(format!(
            "the prompt carries {have} <|image|> rows for {} pictures ({need} expected)",
            pics.len()
        ));
    }
    Ok((super::vision::spans(pics), prep, tower, vrow_line))
}

/// P25 slot geometry: per-conversation global-ctx / SWA-ring rows.  Defaults
/// keep N slots inside the memory budget (full geometry is ~4.8 GiB at
/// `--max-context 40960`; a slot is ~1.7 GiB); `TALUS_GEMMA4_SLOT_CTX` /
/// `_SLOT_RING` override.
fn slot_geometry(max_ctx: usize) -> (usize, usize) {
    let ctx = std::env::var("TALUS_GEMMA4_SLOT_CTX")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or_else(|| max_ctx.min(8192))
        .max(1024);
    let ring = std::env::var("TALUS_GEMMA4_SLOT_RING")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or_else(|| crate::gemma4::engine::ring_cap().min(2048))
        .max((crate::gemma4::weights::SWA_WINDOW as usize).min(2048));
    (ctx, ring)
}

struct Gemma4SlotState {
    session: usize,
    ids: Vec<i32>,
    samp: SampCfg,
    think: ThinkTracker,
    matcher: Option<Matcher>,
    logits: Option<Vec<f32>>,
    pending: Option<i32>,
    seed_emitted: bool,
    in_mtp: bool,
    full_skip: bool,
    vision_spans: Option<Vec<super::vision::PicSpan>>,
    pending_vms: Option<(f64, f64, String)>,
}

struct Gemma4Core<'a> {
    engine: &'a mut Gemma4Engine,
    eos_ids: &'a [i32],
    n_slots: usize,
    solo_session: usize,
    ctx: usize,
    v_len: usize,
    cap: f32,
    chunk: usize,
    mtp: bool,
    evict_s: u64,
    stashed: Vec<Option<Vec<i32>>>,
    solo_cached: Vec<i32>,
    win_scratch: Vec<f32>,
    rng: Mt19937_64,
    grammar_ctx: Option<GrammarCtx>,
}

impl Gemma4Core<'_> {
    fn session_for(&self, id: SlotId) -> usize {
        match id {
            SlotId::Main => self.solo_session,
            SlotId::Batch(s) => s,
        }
    }

    fn step_one_slot(
        engine: &mut Gemma4Engine,
        slot: &mut DriverSlot<Gemma4SlotState>,
        eos_ids: &[i32],
        cap: f32,
        rng: &mut Mt19937_64,
    ) -> DecodeStepEvent {
        let rt = &mut slot.state;
        engine.activate(rt.session);
        let res: Result<(Vec<i32>, Option<FinishReason>)> = (|| {
            if rt.logits.is_none() {
                if engine.session_n_seen(rt.session) >= engine.session_row_cap(rt.session) {
                    return Ok((Vec::new(), Some(FinishReason::Length)));
                }
                let tok = rt.ids[rt.ids.len() - 1];
                let mut l = engine.decode(tok)?;
                serve_softcap(&mut l, cap);
                rt.logits = Some(l);
            }
            let next = match rt.think.take_forced() {
                Some(id) => id,
                None => {
                    let logits = rt.logits.as_ref().expect("logits cached above");
                    match sample_or_grammar(logits, &rt.samp, &rt.ids, rng, rt.matcher.as_ref()) {
                        Some(id) => id,
                        None => return Ok((Vec::new(), Some(FinishReason::Stop))),
                    }
                }
            };
            if eos_ids.contains(&next) {
                return Ok((Vec::new(), Some(FinishReason::Stop)));
            }
            if let Some(ref mut m) = rt.matcher {
                m.advance(next as u32);
            }
            rt.think.observe(next);
            rt.ids.push(next);
            let emitted_now = slot.emitted + 1;
            if emitted_now >= slot.max_new {
                return Ok((vec![next], Some(FinishReason::Length)));
            }
            if engine.session_n_seen(rt.session) >= engine.session_row_cap(rt.session) {
                return Ok((vec![next], Some(FinishReason::Length)));
            }
            let mut l = engine.decode(next)?;
            serve_softcap(&mut l, cap);
            rt.logits = Some(l);
            Ok((vec![next], None))
        })();
        match res {
            Ok((tokens, finish)) => DecodeStepEvent {
                id: slot.id,
                tokens,
                accepted_delta: 0,
                offered_delta: 0,
                finish,
            },
            Err(e) => {
                eprintln!("gemma4 serve: slot {:?} step failed: {e}", slot.id);
                DecodeStepEvent {
                    id: slot.id,
                    tokens: Vec::new(),
                    accepted_delta: 0,
                    offered_delta: 0,
                    finish: Some(FinishReason::Error),
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn window_pass(
        engine: &mut Gemma4Engine,
        batch_slots: &mut [Option<DriverSlot<Gemma4SlotState>>],
        actives: &[usize],
        eos_ids: &[i32],
        cap: f32,
        rng: &mut Mt19937_64,
        v_len: usize,
        scratch: &mut Vec<f32>,
    ) -> Vec<DecodeStepEvent> {
        let mut events = Vec::with_capacity(actives.len());
        let mut live_slots = Vec::with_capacity(actives.len());
        for &s in actives {
            let sess = batch_slots[s].as_ref().unwrap().state.session;
            if engine.session_n_seen(sess) >= engine.session_row_cap(sess) {
                events.push(DecodeStepEvent {
                    id: SlotId::Batch(s),
                    tokens: Vec::new(),
                    accepted_delta: 0,
                    offered_delta: 0,
                    finish: Some(FinishReason::Length),
                });
            } else {
                live_slots.push(s);
            }
        }
        if live_slots.is_empty() {
            return events;
        }
        let mut pend_corr: Vec<Option<i32>> = Vec::with_capacity(live_slots.len());
        let tokens: Vec<i32> = live_slots
            .iter()
            .map(|&s| {
                let rt = &batch_slots[s].as_ref().unwrap().state;
                match rt.pending {
                    Some(xn) if !rt.seed_emitted => {
                        pend_corr.push(Some(xn));
                        xn
                    }
                    _ => {
                        pend_corr.push(None);
                        *rt.ids.last().expect("active slot has tokens")
                    }
                }
            })
            .collect();
        let groups: Vec<(usize, usize)> = live_slots
            .iter()
            .enumerate()
            .map(|(b, &s)| (batch_slots[s].as_ref().unwrap().state.session, b))
            .collect();
        if let Err(e) = engine.decode_window(&tokens, &groups) {
            eprintln!("gemma4 serve: decode window failed: {e}");
            for &s in &live_slots {
                events.push(DecodeStepEvent {
                    id: SlotId::Batch(s),
                    tokens: Vec::new(),
                    accepted_delta: 0,
                    offered_delta: 0,
                    finish: Some(FinishReason::Error),
                });
            }
            return events;
        }
        let logits = engine.window_logits();
        for (b, &s) in live_slots.iter().enumerate() {
            let slot = batch_slots[s].as_mut().unwrap();
            let max_new = slot.max_new;
            let mut emitted_now = slot.emitted;
            let rt = &mut slot.state;
            let mut out_toks = Vec::with_capacity(2);
            if let Some(xn) = pend_corr[b] {
                rt.think.observe(xn);
                rt.ids.push(xn);
                emitted_now += 1;
                out_toks.push(xn);
                if emitted_now >= max_new {
                    events.push(DecodeStepEvent {
                        id: SlotId::Batch(s),
                        tokens: out_toks,
                        accepted_delta: 0,
                        offered_delta: 0,
                        finish: Some(FinishReason::Length),
                    });
                    continue;
                }
            }
            scratch.clear();
            scratch.extend_from_slice(&logits[b * v_len..(b + 1) * v_len]);
            serve_softcap(scratch, cap);
            let next = match rt.think.take_forced() {
                Some(id) => id,
                None => {
                    match sample_or_grammar(scratch, &rt.samp, &rt.ids, rng, rt.matcher.as_ref()) {
                        Some(id) => id,
                        None => {
                            events.push(DecodeStepEvent {
                                id: SlotId::Batch(s),
                                tokens: out_toks,
                                accepted_delta: 0,
                                offered_delta: 0,
                                finish: Some(FinishReason::Stop),
                            });
                            continue;
                        }
                    }
                }
            };
            if eos_ids.contains(&next) {
                events.push(DecodeStepEvent {
                    id: SlotId::Batch(s),
                    tokens: out_toks,
                    accepted_delta: 0,
                    offered_delta: 0,
                    finish: Some(FinishReason::Stop),
                });
                continue;
            }
            if let Some(ref mut m) = rt.matcher {
                m.advance(next as u32);
            }
            rt.think.observe(next);
            rt.ids.push(next);
            emitted_now += 1;
            out_toks.push(next);
            rt.pending = Some(next);
            rt.seed_emitted = true;
            let finish = (emitted_now >= max_new).then_some(FinishReason::Length);
            events.push(DecodeStepEvent {
                id: SlotId::Batch(s),
                tokens: out_toks,
                accepted_delta: 0,
                offered_delta: 0,
                finish,
            });
        }
        events
    }

    fn window_pass_mtp(
        engine: &mut Gemma4Engine,
        batch_slots: &mut [Option<DriverSlot<Gemma4SlotState>>],
        actives: &[usize],
        eos_ids: &[i32],
    ) -> Vec<DecodeStepEvent> {
        let mut events = Vec::new();
        let mut live = Vec::with_capacity(actives.len());
        let mut seeds: Vec<(usize, i32, Vec<i32>)> = Vec::with_capacity(actives.len());
        for &s in actives {
            let slot = batch_slots[s].as_mut().unwrap();
            let max_new = slot.max_new;
            let emitted_now = slot.emitted;
            let rt = &mut slot.state;
            let Some(seed) = rt.pending else {
                continue;
            };
            if rt.seed_emitted {
                rt.in_mtp = true;
                seeds.push((s, seed, Vec::new()));
                live.push(s);
                continue;
            }
            if eos_ids.contains(&seed) {
                events.push(DecodeStepEvent {
                    id: SlotId::Batch(s),
                    tokens: Vec::new(),
                    accepted_delta: 0,
                    offered_delta: 0,
                    finish: Some(FinishReason::Stop),
                });
                continue;
            }
            rt.think.observe(seed);
            rt.ids.push(seed);
            if emitted_now + 1 >= max_new
                || engine.session_n_seen(rt.session) >= engine.session_row_cap(rt.session)
            {
                events.push(DecodeStepEvent {
                    id: SlotId::Batch(s),
                    tokens: vec![seed],
                    accepted_delta: 0,
                    offered_delta: 0,
                    finish: Some(FinishReason::Length),
                });
                continue;
            }
            rt.in_mtp = true;
            seeds.push((s, seed, vec![seed]));
            live.push(s);
        }
        if live.is_empty() {
            return events;
        }
        let dcap: usize = std::env::var("TALUS_GEMMA4_WIN_DRAFT_CAP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX);
        let budgets: Vec<usize> = live
            .iter()
            .map(|&s| {
                let sess = batch_slots[s].as_ref().unwrap().state.session;
                let room = engine
                    .session_row_cap(sess)
                    .saturating_sub(engine.session_n_seen(sess) + 1);
                engine.mtp_budget_for(sess).min(room).min(dcap)
            })
            .collect();
        let d_max = budgets.iter().copied().max().unwrap_or(0);
        if d_max == 0 {
            return events;
        }
        let seed_pairs: Vec<(usize, i32)> = live
            .iter()
            .zip(seeds.iter())
            .map(|(&s, &(_, tok, _))| (batch_slots[s].as_ref().unwrap().state.session, tok))
            .collect();
        let drafts = match engine.mtp_draft_window(&seed_pairs, d_max) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("gemma4 serve: draft window failed: {e}");
                for &s in &live {
                    events.push(DecodeStepEvent {
                        id: SlotId::Batch(s),
                        tokens: Vec::new(),
                        accepted_delta: 0,
                        offered_delta: 0,
                        finish: Some(FinishReason::Error),
                    });
                }
                return events;
            }
        };
        let mut chains: Vec<(usize, Vec<i32>)> = Vec::with_capacity(live.len());
        for (j, &s) in live.iter().enumerate() {
            let sess = batch_slots[s].as_ref().unwrap().state.session;
            let mut chain = vec![seeds[j].1];
            chain.extend_from_slice(&drafts[j * d_max..j * d_max + budgets[j]]);
            chains.push((sess, chain));
        }
        let picks = match engine.mtp_verify_window(&chains) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("gemma4 serve: verify window failed: {e}");
                for &s in &live {
                    events.push(DecodeStepEvent {
                        id: SlotId::Batch(s),
                        tokens: Vec::new(),
                        accepted_delta: 0,
                        offered_delta: 0,
                        finish: Some(FinishReason::Error),
                    });
                }
                return events;
            }
        };
        let mut judged: Vec<(usize, usize, i32)> = Vec::with_capacity(live.len());
        for (j, &s) in live.iter().enumerate() {
            let chain_len = chains[j].1.len();
            let d_j = chain_len - 1;
            let off: usize = chains[..j].iter().map(|c| c.1.len()).sum();
            let picks_j = &picks[off..off + chain_len];
            let mut a = 0;
            while a < d_j && picks_j[a] == chains[j].1[1 + a] {
                a += 1;
            }
            let xn = picks_j[a];
            let slot = batch_slots[s].as_ref().unwrap();
            let budget = slot.max_new.saturating_sub(slot.emitted + seeds[j].2.len());
            let mut acc = a.min(budget);
            if let Some(k) = chains[j].1[1..1 + acc]
                .iter()
                .position(|&t| eos_ids.contains(&t))
            {
                acc = k;
            }
            judged.push((s, acc, xn));
        }
        if let Err(e) =
            engine.mtp_commit_window(&judged.iter().map(|&(_, a, _)| a).collect::<Vec<_>>())
        {
            eprintln!("gemma4 serve: commit window failed: {e}");
        }
        for (j, &(s, acc, xn)) in judged.iter().enumerate() {
            let slot = batch_slots[s].as_mut().unwrap();
            let max_new = slot.max_new;
            let mut out_toks = std::mem::take(&mut seeds[j].2);
            let rt = &mut slot.state;
            for i in 0..acc {
                let tok = chains[j].1[1 + i];
                rt.think.observe(tok);
                rt.ids.push(tok);
                out_toks.push(tok);
            }
            let finish = if eos_ids.contains(&xn) {
                Some(FinishReason::Stop)
            } else if slot.emitted + out_toks.len() >= max_new {
                Some(FinishReason::Length)
            } else {
                rt.pending = Some(xn);
                rt.seed_emitted = false;
                None
            };
            events.push(DecodeStepEvent {
                id: SlotId::Batch(s),
                tokens: out_toks,
                accepted_delta: acc,
                offered_delta: budgets[j],
                finish,
            });
        }
        events
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decode_round(
        engine: &mut Gemma4Engine,
        main_slot: Option<&mut DriverSlot<Gemma4SlotState>>,
        batch_slots: &mut [Option<DriverSlot<Gemma4SlotState>>],
        eos_ids: &[i32],
        cap: f32,
        v_len: usize,
        mtp: bool,
        rng: &mut Mt19937_64,
        win_scratch: &mut Vec<f32>,
    ) -> Vec<DecodeStepEvent> {
        const WIN_MAX: usize = crate::gemma4::engine::WINDOW_MAX_ROWS;
        let mut events = Vec::new();
        if let Some(m) = main_slot {
            if m.phase == DriverSlotPhase::Decoding {
                events.push(Self::step_one_slot(engine, m, eos_ids, cap, rng));
            }
        }
        let actives: Vec<usize> = (0..batch_slots.len())
            .filter(|&s| {
                batch_slots[s]
                    .as_ref()
                    .is_some_and(|st| st.phase == DriverSlotPhase::Decoding)
            })
            .collect();
        if actives.is_empty() {
            return events;
        }
        let mtp_go = mtp
            && engine.mtp_ready()
            && actives.len() <= WIN_MAX
            && actives.iter().all(|&s| {
                let rt = &batch_slots[s].as_ref().unwrap().state;
                rt.matcher.is_none()
                    && spec_sampler_ok(&rt.samp)
                    && (rt.pending.is_some() || rt.in_mtp)
            });
        if mtp_go {
            events.extend(Self::window_pass_mtp(
                engine,
                batch_slots,
                &actives,
                eos_ids,
            ));
        } else if actives.len() >= 2
            && actives.len() <= WIN_MAX
            && !std::env::var_os("TALUS_GEMMA4_NO_WINDOW").is_some_and(|v| v == "1")
        {
            events.extend(Self::window_pass(
                engine,
                batch_slots,
                &actives,
                eos_ids,
                cap,
                rng,
                v_len,
                win_scratch,
            ));
        } else {
            for &s in &actives {
                if let Some(slot) = batch_slots[s].as_mut() {
                    events.push(Self::step_one_slot(engine, slot, eos_ids, cap, rng));
                }
            }
        }
        events
    }
}

impl EngineCore for Gemma4Core<'_> {
    type SlotState = Gemma4SlotState;

    fn max_context(&self) -> usize {
        self.ctx
    }

    fn n_slots(&self) -> usize {
        self.n_slots
    }

    fn has_separate_main_slot(&self) -> bool {
        true
    }

    fn vision_enabled(&self) -> bool {
        self.engine.vision().is_some()
    }

    fn pool_report(&self) -> (u64, u64, u64, Vec<u64>, u64) {
        let kv_mib = self.engine.kv_primary_bytes() as u64 / 1048576;
        let p = self
            .engine
            .kv_ledger
            .pool_figures_from_ledger(Some(self.solo_session));
        (p.cells, p.free, p.main, p.slots, kv_mib)
    }

    fn total_tokens(&self) -> usize {
        self.engine.n_seen_total()
    }

    fn kv_pool_tokens(&self) -> usize {
        self.engine.shared_pool_tokens()
    }

    fn slot_kv_tokens(&self, id: SlotId) -> usize {
        self.engine.session_n_seen(self.session_for(id))
    }

    fn slot_kv_growth(&self, id: SlotId, prompt_len: usize) -> usize {
        let sess = self.session_for(id);
        prompt_len.saturating_sub(self.engine.session_row_cap(sess))
    }

    fn take_mem_dirty(&mut self) -> bool {
        self.engine.take_mem_dirty()
    }

    fn idle_evict_enabled(&self) -> bool {
        self.evict_s > 0
    }

    fn emit_mem(&self, out: &mut dyn Write) -> io::Result<()> {
        emit_mem_only(self.engine, out)
    }

    fn touch_slot(&mut self, id: SlotId) {
        self.engine.kv_ledger.touch(self.session_for(id));
    }

    fn admit_request(
        &mut self,
        id: SlotId,
        req: SlotRequest,
        frame: Option<Vec<u8>>,
        _busy_slots: &[bool],
    ) -> std::result::Result<AdmitOutcome<Self::SlotState>, SlotRequestError> {
        let is_bp = req.is_bprefill();
        let sess = self.session_for(id);
        let matcher = GrammarCtx::compile_lazy(
            &mut self.grammar_ctx,
            self.engine.model_path(),
            self.v_len,
            self.eos_ids,
            req.gen.json_schema.as_deref(),
        )
        .map_err(|e| SlotRequestError::new(req.slot, is_bp, e))?;

        let (vision_spans, pending_vms) = if req.is_vision() {
            let (Some(ks), Some(bs)) = (req.img_keys.as_deref(), req.img_bytes.as_deref()) else {
                return Err(SlotRequestError::new(
                    req.slot,
                    is_bp,
                    "vision request without img_keys/img_bytes",
                ));
            };
            let (spans, prep, tower, vrow) = encode_vision_spans(
                self.engine,
                ks,
                bs,
                req.img_px.as_deref(),
                frame,
                &req.gen.prompt_ids,
            )
            .map_err(|e| SlotRequestError::new(req.slot, is_bp, format!("vision: {e}")))?;
            (Some(spans), Some((prep, tower, vrow)))
        } else {
            (None, None)
        };

        self.engine
            .ensure_session(sess)
            .map_err(|e| SlotRequestError::new(req.slot, is_bp, e.to_string()))?;
        self.engine.activate(sess);
        let row_cap = self.engine.session_row_cap(sess);
        let prompt = req.gen.prompt_ids;
        if prompt.len() > row_cap {
            let err = talus_mem::kv_pool_full_err(format_args!(
                "prompt ({} tokens) exceeds session cap ({row_cap}); increase --kv-pool-tokens or TALUS_GEMMA4_SLOT_CTX",
                prompt.len()
            ));
            return Err(SlotRequestError::new(
                req.slot,
                is_bp,
                talus_mem::kv_pool_error_text(&err),
            ));
        }

        let seeded_ids = match id {
            SlotId::Main => std::mem::take(&mut self.solo_cached),
            SlotId::Batch(s) => match self.stashed[s].take() {
                Some(v) if !v.is_empty() => v,
                _ => self
                    .engine
                    .try_restore_parked_prefix(s, &prompt)
                    .ok()
                    .flatten()
                    .unwrap_or_default(),
            },
        };
        let reuse = if req.gen.use_cache && vision_spans.is_none() {
            prompt
                .iter()
                .zip(seeded_ids.iter())
                .take_while(|(a, b)| a == b)
                .count()
        } else {
            0
        };
        let full_skip =
            reuse == prompt.len() && seeded_ids.len() == prompt.len() && !prompt.is_empty();
        let start = if full_skip {
            prompt.len()
        } else {
            let cont = cont_enabled() && vision_spans.is_none();
            let want = if !cont {
                0
            } else if reuse >= prompt.len() {
                prompt.len().saturating_sub(1)
            } else {
                reuse
            };
            if cont && self.engine.try_truncate_to(want) {
                want
            } else {
                self.engine.reset();
                0
            }
        };

        let mut samp = default_samp();
        samp.temp = req.gen.temperature;
        samp.top_p = req.gen.top_p;
        if req.has_top_k {
            samp.top_k = req.gen.top_k;
        }
        samp.min_p = req.gen.min_p;
        if req.has_seed {
            samp.seed = req.gen.seed;
        }
        let think_budget = req.max_thinking_tokens.unwrap_or(-1);

        Ok(AdmitOutcome::Prefill {
            reuse: start,
            exact_tok: None,
            state: Gemma4SlotState {
                session: sess,
                ids: prompt[..start].to_vec(),
                samp,
                think: ThinkTracker::new(think_budget),
                matcher,
                logits: None,
                pending: None,
                seed_emitted: false,
                in_mtp: false,
                full_skip,
                vision_spans,
                pending_vms,
            },
        })
    }

    fn prefill_chunk(
        &mut self,
        slot: &mut DriverSlot<Self::SlotState>,
        siblings: &mut [Option<DriverSlot<Self::SlotState>>],
        is_fast_admit: bool,
        has_decoders: bool,
        interleaver: &mut DecodeInterleaver,
        yield_planner: &mut LayerYieldPlanner,
        out: &mut dyn Write,
    ) -> std::result::Result<PrefillChunkOutcome, PrefillError> {
        if let Some((prep, tower, vrow)) = slot.state.pending_vms.take() {
            let _ = writeln!(out, "{vrow}");
            let _ = out.flush();
            if tower >= 0.0 {
                let vslot = slot.id.batch_index().map_or(-1, |s| s as i32);
                let _ = write_vms_line(out, vslot, prep + tower, prep);
            }
        }
        let plen = slot.prompt.len();
        let sess = slot.state.session;
        let t_chunk = std::time::Instant::now();
        let mut decode_in_chunk_ms = 0.0f64;

        let (step_n, is_last, credit_ms) = if slot.state.full_skip || slot.remaining() == 0 {
            (0usize, true, None)
        } else {
            let step_n = self.chunk.min(slot.remaining());
            let beg = slot.prefill_pos;
            let end = beg + step_n;
            let is_last = end == plen;
            let chunk_toks = &slot.prompt[beg..end];
            if let Some(ref spans) = slot.state.vision_spans {
                self.engine.set_vision(spans.clone());
            }
            self.engine.activate(sess);
            let share_now = interleaver.decode_share();
            let eos_ids = self.eos_ids;
            let cap = self.cap;
            let v_len = self.v_len;
            let mtp = self.mtp;
            let rng = &mut self.rng;
            let win_scratch = &mut self.win_scratch;
            let stashed = &mut self.stashed;
            let allow_yield = has_decoders && !is_fast_admit && slot.id.batch_index().is_some();
            let res = self.engine.prefill_chunk_ex_yield(
                chunk_toks,
                is_last,
                yield_planner,
                allow_yield,
                share_now,
                &mut |eng, timer| {
                    let ev0 = Self::run_decode_round(
                        eng,
                        None,
                        siblings,
                        eos_ids,
                        cap,
                        v_len,
                        mtp,
                        rng,
                        win_scratch,
                    );
                    let ran0 = !ev0.is_empty();
                    let _ = apply_yield_decode_events(ev0, siblings, out, |done, fin| {
                        if let Some(idx) = done.id.batch_index() {
                            eng.kv_ledger.touch(idx);
                            if matches!(fin, FinishReason::Stop | FinishReason::Length) {
                                stashed[idx] = Some(done.state.ids);
                            }
                        }
                    });
                    let still_dec0 = siblings.iter().any(|o| {
                        o.as_ref()
                            .is_some_and(|s| s.phase == DriverSlotPhase::Decoding)
                    });
                    let (pf_ms, dec0_ms) = timer.finish_first_decode_step();
                    Ok(drain_layer_yield_decode(
                        interleaver,
                        pf_ms,
                        dec0_ms,
                        ran0,
                        still_dec0,
                        &mut decode_in_chunk_ms,
                        || {
                            let td = std::time::Instant::now();
                            let ev = Self::run_decode_round(
                                eng,
                                None,
                                siblings,
                                eos_ids,
                                cap,
                                v_len,
                                mtp,
                                rng,
                                win_scratch,
                            );
                            let ran = !ev.is_empty();
                            let _ = apply_yield_decode_events(ev, siblings, out, |done, fin| {
                                if let Some(idx) = done.id.batch_index() {
                                    eng.kv_ledger.touch(idx);
                                    if matches!(fin, FinishReason::Stop | FinishReason::Length) {
                                        stashed[idx] = Some(done.state.ids);
                                    }
                                }
                            });
                            let has_more = siblings.iter().any(|o| {
                                o.as_ref()
                                    .is_some_and(|s| s.phase == DriverSlotPhase::Decoding)
                            });
                            (ran, td.elapsed().as_secs_f64() * 1e3, has_more)
                        },
                    ))
                },
            );
            if slot.state.vision_spans.is_some() {
                self.engine.clear_vision();
            }
            let outcome = res.map_err(|e| {
                PrefillError::err(
                    pool_full_reason(&e)
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("pp {e}")),
                )
            })?;
            slot.state.ids.extend_from_slice(chunk_toks);
            (step_n, is_last, outcome.unyielded_tail_ms)
        };

        let compute_ms = (t_chunk.elapsed().as_secs_f64() * 1e3 - decode_in_chunk_ms).max(0.0);
        let first = if is_last {
            self.engine.activate(sess);
            let mut logits = self.engine.last_logits();
            serve_softcap(&mut logits, self.cap);
            let rt = &mut slot.state;
            let picked = sample_or_grammar(
                &logits,
                &rt.samp,
                &slot.prompt,
                &mut self.rng,
                rt.matcher.as_ref(),
            );
            match picked {
                None => Some(FirstTokenOutcome {
                    token: None,
                    hit_eos: false,
                    finish_override: None,
                }),
                Some(next) => {
                    let hit_eos = self.eos_ids.contains(&next);
                    if !hit_eos && slot.max_new > 0 {
                        if let Some(ref mut m) = rt.matcher {
                            m.advance(next as u32);
                        }
                        rt.think.observe(next);
                        rt.ids = slot.prompt.clone();
                        rt.ids.push(next);
                        rt.pending = Some(next);
                        rt.seed_emitted = true;
                    } else {
                        rt.ids = slot.prompt.clone();
                    }
                    Some(FirstTokenOutcome {
                        token: Some(next),
                        hit_eos,
                        finish_override: None,
                    })
                }
            }
        } else {
            None
        };

        Ok(PrefillChunkOutcome {
            consumed: step_n,
            compute_ms,
            credit_ms,
            done: is_last,
            first,
            lazy_reuse: None,
            dirty_mem: false,
        })
    }

    fn on_slot_finished(&mut self, slot: DriverSlot<Self::SlotState>, reason: FinishReason) {
        if matches!(reason, FinishReason::Stop | FinishReason::Length) {
            match slot.id {
                SlotId::Main => self.solo_cached = slot.state.ids,
                SlotId::Batch(s) => self.stashed[s] = Some(slot.state.ids),
            }
        }
    }

    fn decode_step(
        &mut self,
        main_slot: Option<&mut DriverSlot<Self::SlotState>>,
        batch_slots: &mut [Option<DriverSlot<Self::SlotState>>],
    ) -> (Vec<DecodeStepEvent>, f64) {
        let t0 = std::time::Instant::now();
        let events = Self::run_decode_round(
            self.engine,
            main_slot,
            batch_slots,
            self.eos_ids,
            self.cap,
            self.v_len,
            self.mtp,
            &mut self.rng,
            &mut self.win_scratch,
        );
        for ev in &events {
            self.engine.kv_ledger.touch(self.session_for(ev.id));
        }
        (events, t0.elapsed().as_secs_f64() * 1e3)
    }

    fn evict_idle(&mut self, now: std::time::Instant, busy: &[bool]) -> Vec<usize> {
        let mut mask = vec![false; self.engine.session_count()];
        for s in 0..self.n_slots {
            if busy.get(s).copied().unwrap_or(false) {
                mask[s] = true;
            }
        }
        for s in 0..self.n_slots {
            if !mask[s] && self.engine.kv_ledger.is_due_for_evict(s, now) {
                if let Some(ref toks) = self.stashed[s] {
                    let _ = self.engine.park_session_if_worthwhile(s, toks);
                }
            }
        }
        if self
            .engine
            .kv_ledger
            .is_due_for_evict(self.solo_session, now)
            && !self.solo_cached.is_empty()
        {
            let _ = self
                .engine
                .park_session_if_worthwhile(self.solo_session, &self.solo_cached);
        }
        let evicted = self.engine.evict_expired_idle(now, &mask);
        let mut slot_ev = Vec::new();
        for s in evicted {
            if s < self.n_slots {
                self.stashed[s] = None;
                slot_ev.push(s);
            } else if s == self.solo_session {
                self.solo_cached.clear();
            }
        }
        slot_ev
    }

    fn evict_now(&mut self, busy: &[bool]) -> (bool, Vec<usize>, Option<String>) {
        let mut mask = vec![false; self.engine.session_count()];
        for s in 0..self.n_slots {
            if busy.get(s).copied().unwrap_or(false) {
                mask[s] = true;
            }
        }
        let (any_busy, raw_ev) = self.engine.evict_now_idle(&mask);
        let mut evicted = Vec::new();
        for s in raw_ev {
            if s < self.n_slots {
                self.stashed[s] = None;
                evicted.push(s);
            } else if s == self.solo_session {
                self.solo_cached.clear();
            }
        }
        let _ = self.engine.shrink_conv_cache(0);
        (any_busy, evicted, None)
    }

    fn shrink(
        &mut self,
        target_bytes: u64,
        classes: &str,
        busy: &[bool],
    ) -> (u64, u64, Vec<usize>, Option<String>) {
        use talus_mem::pressure::{
            shrink_by_classes, trim_host_heap, ShedClass, ShrinkReport, ShrinkTarget,
        };

        struct Target<'a, 'e> {
            core: &'a mut Gemma4Core<'e>,
            busy: &'a [bool],
        }
        impl ShrinkTarget for Target<'_, '_> {
            fn shrink_class(&mut self, cls: ShedClass, rem: u64, out: &mut ShrinkReport) {
                match cls {
                    ShedClass::TransientArenas => {
                        if let Some(gc) = self.core.grammar_ctx.as_mut() {
                            out.freed_bytes = out
                                .freed_bytes
                                .saturating_add(gc.reclaim_bytes(rem as usize) as u64);
                        }
                        out.freed_bytes = out.freed_bytes.saturating_add(trim_host_heap());
                    }
                    ShedClass::VisionCache => {
                        if let Some(v) = self.core.engine.vision_mut() {
                            let f = v.reclaim_cache(rem as usize) as u64;
                            if f > 0 {
                                out.freed_bytes = out.freed_bytes.saturating_add(f);
                                out.vrow_line = Some(v.vrow_line());
                            }
                        }
                    }
                    ShedClass::PromptCacheRam => {
                        let rel = self.core.engine.shrink_conv_cache(rem as usize) as u64;
                        out.freed_bytes = out.freed_bytes.saturating_add(rel);
                    }
                    ShedClass::KvPoolIdle => {
                        let protected: Vec<usize> = (0..self.core.n_slots)
                            .filter(|&s| self.busy.get(s).copied().unwrap_or(false))
                            .collect();
                        let (ev, delta) =
                            self.core.engine.shrink_idle_sessions_lru(rem, &protected);
                        out.freed_bytes = out.freed_bytes.saturating_add(delta);
                        for s in ev {
                            if s < self.core.n_slots {
                                self.core.stashed[s] = None;
                                out.evicted_slots.push(s);
                            } else if s == self.core.solo_session {
                                self.core.solo_cached.clear();
                            }
                        }
                    }
                    ShedClass::ExpertCache => {
                        let rel = self.core.engine.shrink_expert_cache(rem);
                        out.freed_bytes = out.freed_bytes.saturating_add(rel);
                    }
                    ShedClass::DecodeGraphs | ShedClass::PromptSnapshots => {}
                }
            }
        }
        let rep = shrink_by_classes(target_bytes, classes, &mut Target { core: self, busy });
        (
            rep.freed_bytes,
            rep.avail_bytes,
            rep.evicted_slots,
            rep.vrow_line,
        )
    }

    fn clear_all(&mut self) -> ClearOutcome {
        for s in 0..self.engine.session_count() {
            self.engine.activate(s);
            self.engine.reset();
        }
        self.engine.activate(self.solo_session);
        self.solo_cached.clear();
        for x in self.stashed.iter_mut() {
            *x = None;
        }
        self.engine.clear_conv_cache();
        ClearOutcome {
            cleared_tokens: 0,
            reply_line: Some("CLEAR".to_string()),
        }
    }

    fn vgeom_line(&self) -> Option<String> {
        self.engine.vision().map(|v| {
            format!(
                "VGEOM {} {} {}",
                super::vision::ALIGN,
                v.soft_tokens(),
                v.soft_tokens()
            )
        })
    }

    fn save_slot(&mut self, path_s: &str) -> SessionCommandOutcome {
        if path_s.is_empty() {
            return SessionCommandOutcome::Error {
                wire_line: talus_state::format_serr_line(
                    talus_state::SessionError::Invalid,
                    false,
                    "missing path",
                ),
            };
        }
        let t0 = std::time::Instant::now();
        match self.engine.save_session_to_file(
            self.solo_session,
            &self.solo_cached,
            std::path::Path::new(path_s),
        ) {
            Ok((n_tok, bytes)) => SessionCommandOutcome::Saved {
                n_tokens: n_tok,
                bytes: bytes as u64,
                ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
            Err(e) => SessionCommandOutcome::Error {
                wire_line: talus_state::format_serr_line(
                    talus_state::SessionError::Io,
                    false,
                    &e.to_string(),
                ),
            },
        }
    }

    fn restore_slot(&mut self, path_s: &str) -> SessionCommandOutcome {
        if path_s.is_empty() {
            return SessionCommandOutcome::Error {
                wire_line: talus_state::format_serr_line(
                    talus_state::SessionError::Invalid,
                    false,
                    "missing path",
                ),
            };
        }
        let t0 = std::time::Instant::now();
        match self
            .engine
            .restore_session_from_file(self.solo_session, std::path::Path::new(path_s))
        {
            Ok((toks, bytes)) => {
                let n_tok = toks.len();
                self.solo_cached = toks;
                self.engine.kv_ledger.touch(self.solo_session);
                SessionCommandOutcome::Restored {
                    n_tokens: n_tok,
                    bytes: bytes as u64,
                    ms: t0.elapsed().as_secs_f64() * 1000.0,
                }
            }
            Err(e) => SessionCommandOutcome::Error {
                wire_line: talus_state::format_serr_line(
                    talus_state::SessionError::Invalid,
                    false,
                    &e.to_string(),
                ),
            },
        }
    }
}

pub fn serve_batched(
    engine: &mut Gemma4Engine,
    eos_ids: &[i32],
    n_slots: usize,
    mtp: bool,
) -> Result<()> {
    let v_len = engine.meta().n_vocab;
    let cap = engine.meta().logit_softcap;
    let ctx = engine.opts().max_ctx;
    let chunk = engine.opts().chunk;
    let (mut slot_ctx, slot_ring) = slot_geometry(ctx);
    let growth_cap = engine.opts().kv_growth_cap;
    if growth_cap >= 1024 && slot_ctx > growth_cap {
        eprintln!(
            "gemma4: clamping slot_ctx {slot_ctx} -> {growth_cap} to match per-session --kv-pool-tokens cap"
        );
        slot_ctx = growth_cap;
    }
    for _ in 1..n_slots {
        engine.add_session(slot_ctx, slot_ring)?;
    }
    let solo_session = engine.add_session(0, 0)?;
    let evict_s = engine.opts().kv_idle_evict_s;
    if engine.opts().kv_grow {
        engine.make_sessions_lazy(slot_ctx, slot_ring, solo_session)?;
        eprintln!(
            "gemma4: --kv-grow session KV lazy (slot 0 eager {slot_ctx}/{slot_ring}, rest stubs; solo full geometry); idle eviction {evict_s}s"
        );
    }
    if std::env::var_os("TALUS_GEMMA4_MEMDEBUG").is_some() {
        for (i, (sr, fr, b)) in engine.kv_debug().iter().enumerate() {
            eprintln!("gemma4-memdebug session {i}: swa_rows {sr} full_rows {fr} bytes {b}");
        }
    }

    let info_line = format!(
        "INFO engine=talus model=gemma4 vocab={v_len} chunk={chunk} kv={} kv_fmt={} kv_pool_mib={} batch_slots={n_slots} slot_cache=1 slot_prefill=1 slot_ctx={slot_ctx} slot_ring={slot_ring} grammar=json_schema load_s=0.0",
        engine.kv_bytes(),
        engine.kv_format_name(),
        engine.kv_bytes() as u64 / 1048576
    );
    let vrow_line = engine.vision().map(|v| v.vrow_line());
    let ready_body = format!("{ctx} stop");
    let startup = talus_sched::batch::ServeStartup {
        info: &info_line,
        vrow: vrow_line.as_deref(),
        ready: &ready_body,
    };

    let input = Arc::new(InputQueue::new());
    input.attach_stdin();

    let mut driver = BatchedEngineDriver::new(
        Gemma4Core {
            engine,
            eos_ids,
            n_slots,
            solo_session,
            ctx,
            v_len,
            cap,
            chunk,
            mtp,
            evict_s,
            stashed: (0..n_slots).map(|_| None).collect(),
            solo_cached: Vec::new(),
            win_scratch: vec![0f32; v_len],
            rng: Mt19937_64::new(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(42, |d| d.as_nanos() as u64),
            ),
            grammar_ctx: None,
        },
        Arc::clone(&input),
    );

    let out = io::stdout();
    let mut out = out.lock();
    talus_sched::batch::serve_batched_stdio(
        &mut driver,
        &input,
        &mut out,
        &startup,
        talus_sched::batch::LoopTimers::default(),
    )
    .map_err(|e| talus_core_api::CoreError::KernelError {
        code: -1,
        message: format!("gemma4 serve_batched_stdio: {e}"),
    })
}

/// Argument-parsing entry point (direct invocation / smoke tests).
pub fn serve_main(args: impl Iterator<Item = String>) -> Result<i32> {
    let argv: Vec<String> = args.collect();
    let mut opts = Gemma4Options::default();
    let mut kv_cfg = talus_mem::KvConfig::default();
    let mut conv_cfg = talus_state::ConvCacheCliConfig::from_env();
    let mut exp_cfg = talus_mem::ExpertCacheConfig::from_env();
    let mut vis_cfg = talus_sched::VisionCacheConfig::from_env();
    let mut i = 0;
    while i < argv.len() {
        if talus_mem::parse_kv_arg("talus-gemma4", &argv, &mut i, &mut kv_cfg)
            .map_err(|reason| talus_core_api::CoreError::InvalidArgument { reason })?
            || talus_state::parse_conv_cache_arg("talus-gemma4", &argv, &mut i, &mut conv_cfg)
                .map_err(|reason| talus_core_api::CoreError::InvalidArgument { reason })?
            || talus_mem::parse_expert_cache_arg("talus-gemma4", &argv, &mut i, &mut exp_cfg)
                .map_err(|reason| talus_core_api::CoreError::InvalidArgument { reason })?
            || talus_sched::parse_vision_cache_arg("talus-gemma4", &argv, &mut i, &mut vis_cfg)
                .map_err(|reason| talus_core_api::CoreError::InvalidArgument { reason })?
        {
            i += 1;
            continue;
        }
        let a = argv[i].as_str();
        let next = |i: &mut usize| -> String {
            *i += 1;
            argv.get(*i).cloned().unwrap_or_default()
        };
        match a {
            "--model" => opts.model_path = std::path::PathBuf::from(next(&mut i)),
            "--mtp" => opts.mtp_path = Some(std::path::PathBuf::from(next(&mut i))),
            "--ctx" | "--max-context" => {
                opts.max_ctx = next(&mut i).parse().unwrap_or(opts.max_ctx);
            }
            "--chunk" => opts.chunk = next(&mut i).parse().unwrap_or(opts.chunk),
            _ => {}
        }
        i += 1;
    }
    kv_cfg
        .validate_format(
            "talus-gemma4",
            &[
                talus_core_api::KvFormat::F16,
                talus_core_api::KvFormat::Int8,
                talus_core_api::KvFormat::Q4,
                talus_core_api::KvFormat::Hybrid,
                talus_core_api::KvFormat::RhtK4V4,
                talus_core_api::KvFormat::RhtK4V2,
                talus_core_api::KvFormat::RhtK2V2,
            ],
            true,
        )
        .map_err(|reason| talus_core_api::CoreError::InvalidArgument { reason })?;
    if kv_cfg.format_explicit {
        opts.kv_format = kv_cfg.format;
    }
    opts.kv_grow = kv_cfg.elastic_grow();
    opts.kv_idle_evict_s = kv_cfg.idle_evict_s;
    opts.kv_growth_cap = if kv_cfg.pool_tokens > 0 {
        opts.max_ctx.min(kv_cfg.pool_tokens)
    } else {
        0
    };
    if !kv_cfg.elastic_grow() {
        opts.kv_pool_rows = opts.max_ctx;
    }
    opts.kv_config = Some(kv_cfg);
    opts.conv_cache_config = Some(conv_cfg);
    opts.expert_cache_config = Some(exp_cfg);
    opts.vision_rows_mib = Some(vis_cfg.row_cache_mib);
    let mut engine = Gemma4Engine::new(opts)?;
    serve(&mut engine, &[1])?;
    Ok(0)
}

#[cfg(test)]
mod think_tracker_tests {
    use super::*;

    /// True once the tracker asks for a forced close, consuming the request.
    fn forced(t: &mut ThinkTracker) -> bool {
        t.take_forced() == Some(TOK_CHANNEL_CLOSE)
    }

    #[test]
    fn a_negative_budget_never_fires() {
        let mut t = ThinkTracker::new(-1);
        for tok in [TOK_CHANNEL_OPEN, TOK_THOUGHT, 500, 501, 502, 503] {
            t.observe(tok);
            assert!(!forced(&mut t));
        }
    }

    #[test]
    fn the_budget_closes_after_that_many_body_tokens() {
        let mut t = ThinkTracker::new(3);
        t.observe(TOK_CHANNEL_OPEN);
        t.observe(TOK_THOUGHT); // label is free
        for body in [500, 501] {
            t.observe(body);
            assert!(!forced(&mut t));
        }
        t.observe(502); // third body token spends the budget
        assert!(forced(&mut t));
        assert!(!forced(&mut t)); // and only once
    }

    #[test]
    fn a_natural_close_wins_first_and_tokens_outside_are_free() {
        let mut t = ThinkTracker::new(2);
        for tok in [
            TOK_CHANNEL_OPEN,
            TOK_THOUGHT,
            500,
            TOK_CHANNEL_CLOSE,
            501,
            502,
            503,
        ] {
            t.observe(tok);
            assert!(!forced(&mut t));
        }
    }

    #[test]
    fn a_zero_budget_pre_closes_the_channel() {
        let mut t = ThinkTracker::new(0);
        t.observe(TOK_CHANNEL_OPEN);
        t.observe(TOK_THOUGHT);
        assert!(forced(&mut t)); // empty thought, exactly the off-state prefill
    }

    #[test]
    fn a_reopened_channel_rearms_the_budget() {
        let mut t = ThinkTracker::new(1);
        t.observe(TOK_CHANNEL_OPEN);
        t.observe(TOK_THOUGHT);
        t.observe(500);
        assert!(forced(&mut t));
        t.observe(TOK_CHANNEL_CLOSE);
        t.observe(TOK_CHANNEL_OPEN);
        t.observe(TOK_THOUGHT);
        t.observe(501);
        assert!(forced(&mut t));
    }

    #[test]
    fn a_late_thought_word_counts_as_body_not_label() {
        let mut t = ThinkTracker::new(2);
        t.observe(TOK_CHANNEL_OPEN);
        t.observe(TOK_THOUGHT); // label position: free
        t.observe(500);
        t.observe(TOK_THOUGHT); // same id mid-thought: ordinary body now
        assert!(forced(&mut t));
    }
}
