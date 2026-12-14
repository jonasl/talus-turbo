//! stdio engine-protocol front end for Gemma 4 26B A4B.
//!
//! Speaks the serving line protocol of the laguna engine: `INFO …`/`READY
//! {ctx} stop` on start; `GEN {max_new} [k=v]… t1,t2,…` per request, answered
//! with `PP {done} {n} {ms} {tps}` progress, per-token `T {id}` and a
//! thirteen-field `DONE`; `STOP` interrupts a running turn (delivered by a
//! background stdin reader thread, polled between steps), `QUIT` ends the
//! session.  Tokenization and chat templating stay server-side; picture rows
//! (`GENI`) and tower geometry (`VGEOM`) arrive with the vision mmproj.

use std::collections::VecDeque;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use talus_core_api::Result;
use talus_spec::adraft::DraftLen;
use talus_spec::pause::AdaptivePausePolicy;
use talus_spec::sampling::{greedy_argmax, make_dist, sample_from_logits, Mt19937_64, SampCfg};
use talus_spec::ssamp::{self, SparseDist, Verdict};

use crate::gemma4::engine::{Gemma4Engine, Gemma4Options};
use crate::gemma4::weights::{TOK_CHANNEL_CLOSE, TOK_CHANNEL_OPEN, TOK_THOUGHT};

/// Writes one protocol line to stdout and flushes (serving is line-sync).
macro_rules! emit {
    ($out:expr, $($t:expr),*) => {{
        let _ = writeln!($out, $($t),*);
        let _ = $out.flush();
    }};
}

/// Input queue of the laguna pattern: one background stdin thread feeds the
/// command loop; `STOP` flips a flag the generator polls between steps.
struct InputQueue {
    mu: Mutex<QueueState>,
    cv: Condvar,
    stop: AtomicBool,
}

struct QueueState {
    lines: VecDeque<String>,
    eof: bool,
}

impl InputQueue {
    fn new() -> Self {
        Self {
            mu: Mutex::new(QueueState {
                lines: VecDeque::new(),
                eof: false,
            }),
            cv: Condvar::new(),
            stop: AtomicBool::new(false),
        }
    }

    /// Spawns the reader thread; `STOP` lines become the cancel flag.
    fn attach(self: &Arc<Self>) {
        let bg = Arc::clone(self);
        std::thread::spawn(move || {
            let stdin = io::stdin();
            for line_res in stdin.lock().lines() {
                match line_res {
                    Ok(mut line) => {
                        if line.ends_with('\r') {
                            line.pop();
                        }
                        if line == "STOP" {
                            bg.stop.store(true, Ordering::SeqCst);
                            continue;
                        }
                        let mut guard = bg.mu.lock().unwrap();
                        guard.lines.push_back(line);
                        bg.cv.notify_one();
                    }
                    Err(_) => break,
                }
            }
            bg.mu.lock().unwrap().eof = true;
            bg.cv.notify_one();
        });
    }

    fn next_line(&self) -> Option<String> {
        let mut guard = self.mu.lock().unwrap();
        loop {
            if let Some(line) = guard.lines.pop_front() {
                return Some(line);
            }
            if guard.eof {
                return None;
            }
            guard = self.cv.wait(guard).unwrap();
        }
    }
}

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
const QTEMP_ENV: &str = "TALUS_GEMMA4_QTEMP";
/// `TALUS_GEMMA4_PREFIX_CONT=0` disables strict-prefix KV continuation
/// (warm follow-ups fall back to full re-prefill).
const PREFIX_CONT_ENV: &str = "TALUS_GEMMA4_PREFIX_CONT";

fn cont_enabled() -> bool {
    !std::env::var_os(PREFIX_CONT_ENV).is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"))
}

/// The sampling distribution over one logits row under the request's full
/// transforms — the exact code path [`sample_from_logits`] uses (penalties →
/// top-k → temperature → min-p → top-p), as a sparse dist for
/// [`ssamp::judge`].  A degenerate collapse becomes the point mass at the
/// argmax, which is ssamp's exact rule for deterministic drafts.
pub fn ssamp_dist(
    logits: &[f32],
    cfg: &SampCfg,
    recent: &[i32],
    scratch: &mut [f32],
) -> SparseDist {
    let n = logits.len().min(scratch.len());
    debug_assert!(!scratch.is_empty());
    make_dist(&logits[..n], n as i32, cfg, recent, &mut scratch[..n]);
    let mut ids = Vec::new();
    let mut p = Vec::new();
    for (i, &v) in scratch[..n].iter().enumerate() {
        if v > 0.0 {
            ids.push(i as i32);
            p.push(v as f64);
        }
    }
    if ids.is_empty() {
        return SparseDist::one_hot(greedy_argmax(&logits[..n]));
    }
    let mut d = SparseDist::from_weights(ids.into_iter().zip(p));
    d.normalize();
    d
}

/// One exact speculative sampling round's decision — pure, so the statistical
/// tests drive it without an engine.  `rows` holds the verify window's target
/// logits (`[d+1 × v_len]`, raw head output); each row is softcapped in place
/// (with `cap`) just before its distribution is built — the judge stops at the
/// first rejection, so most rows never pay the cap pass.  `drafts[i]` was drawn
/// from `qs[i]`; `base_recent` is the penalty history including the round's seed
/// token.  Returns `(accepted, token)`: the leading drafts that survived the
/// judge, and the next position's token — the residual draw on a rejection, or
/// a fresh sample from the final row when every draft was kept.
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
    let r = ssamp_decide_timed(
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

/// [`ssamp_decide`] with optional wall-ms accounting of the two per-row host
/// phases: `cap` (the softcap tanh pass over the full vocab row) and `dist`
/// (`ssamp_dist`'s make_dist + sparse conversion).  Measured only when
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
    let d = drafts.len();
    debug_assert_eq!(qs.len(), d);
    debug_assert!(rows.len() >= (d + 1) * v_len && scratch.len() >= v_len);
    let timed = timed && std::env::var_os("TALUS_GEMMA4_SPEC_TIME").is_some();
    let mut ms_cap = 0f64;
    let mut ms_dist = 0f64;
    let mut recent = base_recent.to_vec();
    let mut acc = 0usize;
    for i in 0..d {
        let row = &mut rows[i * v_len..(i + 1) * v_len];
        let t0 = std::time::Instant::now();
        serve_softcap(row, cap);
        if timed {
            ms_cap += t0.elapsed().as_secs_f64() * 1e3;
        }
        let t1 = std::time::Instant::now();
        let p = ssamp_dist(row, cfg, &recent, scratch);
        if timed {
            ms_dist += t1.elapsed().as_secs_f64() * 1e3;
        }
        match ssamp::judge(&p, &qs[i], drafts[i], rng) {
            Verdict::Accept => {
                acc += 1;
                recent.push(drafts[i]);
            }
            Verdict::Reject(y) => return (acc, y, ms_cap, ms_dist),
        }
    }
    let row = &mut rows[d * v_len..(d + 1) * v_len];
    serve_softcap(row, cap);
    let bonus = sample_from_logits(row, cfg, &recent, rng);
    (acc, bonus, ms_cap, ms_dist)
}

/// Final softcap: `cap·tanh(x/cap)`; no-op when the checkpoint carries none
/// (monotone, so greedy sampling is unaffected — temperature sampling is not).
pub fn serve_softcap(logits: &mut [f32], cap: f32) {
    if cap > 0.0 {
        let inv = 1.0 / cap;
        for v in logits.iter_mut() {
            *v = cap * (*v * inv).tanh();
        }
    }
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

pub fn serve(engine: &mut Gemma4Engine, eos_ids: &[i32]) -> Result<()> {
    let v_len = engine.meta().n_vocab;
    let cap = engine.meta().logit_softcap;
    let ctx = engine.opts().max_ctx;
    let chunk = engine.opts().chunk;
    let mut rng = Mt19937_64::new(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(42, |d| d.as_nanos() as u64),
    );
    let mut cached: Vec<i32> = Vec::new();

    let out = io::stdout();
    let mut out = out.lock();
    emit!(
        out,
        "INFO engine=talus model=gemma4 vocab={v_len} chunk={chunk} kv={} load_s=0.0",
        engine.kv_bytes()
    );
    emit!(out, "READY {ctx} stop");

    let input = Arc::new(InputQueue::new());
    input.attach();

    while let Some(line) = input.next_line() {
        let trimmed = line.trim().to_owned();
        if trimmed.is_empty() {
            continue;
        }
        let mut it = trimmed.split_whitespace();
        match it.next().unwrap_or("") {
            "QUIT" => break,
            "CLEAR" | "RESET" => {
                engine.reset();
                cached.clear();
                emit!(out, "CLEAR");
                continue;
            }
            "GEN" | "GENI" => {}
            other => {
                emit!(out, "SERR badcmd 0 {other}");
                continue;
            }
        }
        let Some(max_new_str) = it.next() else {
            emit!(out, "SERR nogen 0 missing max_new");
            continue;
        };
        let Ok(max_new) = max_new_str.parse::<i64>() else {
            emit!(out, "SERR nogen 0 bad max_new");
            continue;
        };
        // Optional key=value knobs, then the final comma list of prompt tokens.
        // Per-request reset: `to_gen_keys` OMITS temperature when it is 0
        // (greedy), so a sticky `samp` let one sampled chat request poison
        // every following greedy one — they decoded sampled with MTP
        // speculation disabled.  Missing keys now mean the release defaults.
        let mut samp = default_samp();
        let mut think_budget = -1i64;
        let mut prompt: Vec<i32> = Vec::new();
        let mut keys_ok = true;
        for tok in it.by_ref() {
            if let Some((k, v)) = tok.split_once('=') {
                match k {
                    "temperature" => samp.temp = v.parse().unwrap_or(samp.temp),
                    "top_p" => samp.top_p = v.parse().unwrap_or(samp.top_p),
                    "top_k" => samp.top_k = v.parse().unwrap_or(samp.top_k),
                    "max_thinking_tokens" => think_budget = v.parse().unwrap_or(-1),
                    _ => {}
                }
                continue;
            }
            prompt = tok
                .split(',')
                .filter_map(|s| s.parse::<i32>().ok())
                .collect();
            if prompt.is_empty() {
                keys_ok = false;
            }
            break;
        }
        if !keys_ok || prompt.is_empty() {
            emit!(out, "SERR nogen 0 bad prompt");
            continue;
        }
        if trimmed.starts_with("GENI") {
            emit!(out, "SERR vision 0 mmproj pending"); // phase B
            continue;
        }

        let t0 = std::time::Instant::now();
        let reuse = prompt
            .iter()
            .zip(cached.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let mut finish = "stop";
        let mut pp_ok = true;
        // Engine state == exactly the `cached` token sequence (invariant of
        // this loop), so any new prompt can continue from its longest common
        // prefix: roll the KV state back to `reuse`, prefill only the tail.
        // Rows `[0, reuse)` are untouched by rollback, and attention is
        // causal, so the result equals a full re-prefill (modulo chunk-bound
        // ulp noise).  This covers conversation continuations (warm
        // follow-ups: same history + new turn), repeated prompts (leftover
        // generation rolled back — no mid-previous-answer rambling), and
        // first requests (`reuse == 0` degenerates to reset).  The old gate
        // re-prefilled everything but exact repeats.
        let full_skip = reuse == prompt.len() && cached.len() == prompt.len();
        if std::env::var_os("TALUS_GEMMA4_SERVE_LOG").is_some() {
            eprintln!(
                "gemma4 serve: reuse={reuse} cached={} prompt={} cont={}",
                cached.len(),
                prompt.len(),
                cont_enabled()
            );
        }
        if !full_skip {
            let cont = cont_enabled();
            // Empty tail (repeated prompt, leftover generation rolled back):
            // step one token back so the re-prefill leaves fresh logits at
            // the last prompt position — the KV row rewrite is idempotent.
            let start = if !cont {
                0
            } else if reuse >= prompt.len() {
                debug_assert!(!prompt.is_empty());
                reuse - 1
            } else {
                reuse
            };
            if cont {
                engine.truncate_to(start);
                cached.truncate(start);
            } else {
                // v1 kill switch: pre-P22 behavior — full reset + re-prefill.
                engine.reset();
                cached.clear();
            }
            let tail: Vec<i32> = prompt[start..].to_vec();
            let mut done = 0usize;
            while done < tail.len() {
                // Up to `chunk` per forward (clamped ≤ the runtime ring cap in
                // engine `new`): ragged-K matrices serve large counts via
                // column-chunked mmvq in `project` (P3).
                let take = chunk.min(tail.len() - done);
                if let Err(e) = engine.prefill_chunk(&tail[done..done + take]) {
                    emit!(out, "SERR pp {done} {e}");
                    pp_ok = false;
                    break;
                }
                done += take;
                let ms = t0.elapsed().as_secs_f64().max(1e-3) * 1e3;
                emit!(
                    out,
                    "PP {done} {} {:.0} {:.1}",
                    tail.len(),
                    ms,
                    f64::from(done as i32) * 1e3 / ms
                );
                if input.stop.swap(false, Ordering::SeqCst) {
                    finish = "cancel";
                    break;
                }
            }
            cached.extend_from_slice(&tail[..done]);
        }
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut gen = 0i64;
        let mut think = ThinkTracker::new(think_budget);
        let d0 = std::time::Instant::now();
        if pp_ok && !cached.is_empty() {
            let mut logits = engine.last_logits();
            serve_softcap(&mut logits, cap);
            // P1: MTP speculative rounds.  Greedy requests verify with exact
            // argmax matching (bitwise identical to the plain loop).  Sampled
            // requests (temp > 0) take exact speculative sampling
            // ([`talus_spec::ssamp`]): each chained draft is drawn from q and
            // judged against its row's full target distribution, reproducing
            // sequential sampling's law exactly.  TALUS_GEMMA4_SSAMP=0 falls
            // back to the plain loop for sampled requests.
            let greedy_spec = spec_sampler_ok(&samp);
            let ssamp_on = !samp.is_greedy() && ssamp::ssamp_enabled(SSAMP_ENV);
            let spec = engine.mtp_ready() && (greedy_spec || ssamp_on);
            let sampled_mode = spec && !samp.is_greedy();
            // Device head post-pass (EMBD+softcap on-device): the engine then
            // delivers draft/verify rows already capped, so the host must not
            // re-cap (decide gets cap 0 and the draw callback skips softcap).
            let dev_cap = sampled_mode && engine.dev_cap_enabled();
            if std::env::var_os("TALUS_GEMMA4_MTP_STATS").is_some() {
                eprintln!(
                    "gemma4 mtp: spec={spec} ready={} sampler_ok={} ssamp={sampled_mode} temp={} top_p={} top_k={} budget={}",
                    engine.mtp_ready(),
                    spec_sampler_ok(&samp),
                    samp.temp,
                    samp.top_p,
                    samp.top_k,
                    engine.mtp_draft_budget()
                );
            }
            let mut n_drafted = 0u64;
            let mut n_accepted = 0u64;
            let mut pos_acc = [0u64; 16];
            let mut n_rounds = 0u64;
            let mut max_d = 0usize;
            // Dense distribution scratch for ssamp's make_dist (one row at a time).
            let mut dist_scratch = vec![0f32; v_len];
            // MTP_STATS round decomposition: wall ms in the three engine calls
            // of a spec round (draft chain / verify / commit) plus plain-step
            // count, so round cost can be compared against a decode step.
            let mtp_stats = std::env::var_os("TALUS_GEMMA4_MTP_STATS").is_some();
            let mut ms_draft = 0f64;
            let mut ms_verify = 0f64;
            let mut ms_commit = 0f64;
            let mut ms_decide = 0f64;
            let mut ms_plain = 0f64;
            let mut n_plain = 0u64;
            // SPEC_TIME phase split of the two host-heavy spec phases: draft-side
            // softcap+q-build/draw vs decide-side softcap/dist.
            let spec_time = std::env::var_os("TALUS_GEMMA4_SPEC_TIME").is_some();
            let mut ms_qb = 0f64;
            let mut ms_dcap = 0f64;
            let mut ms_dec_cap = 0f64;
            let mut ms_dec_dist = 0f64;
            // P5: adaptive draft scheduling (shared talus-spec controllers,
            // acceptance-only — greedy output is invariant to D).  `DraftLen`
            // steps the chain depth on an EMA of the round acceptance rate;
            // `AdaptivePausePolicy` halts device drafting with exponential
            // backoff through pathological stretches.  Per-request state.
            // P14: default OFF — measured after P12/P13 (rope-advance lifted
            // deep-position acceptance to [76 53 33 22]), the EMA depth-step
            // reacts to cold streaks by shrinking D below the budget and the
            // pause policy collapses steps to plain decode: same-window chat
            // A/B 46.9/48.8 (adapt) vs 49.3/50.2 (fixed D).  Draft quality
            // is now healthy enough that paying the full budget every round
            // wins; TALUS_GEMMA4_MTP_ADAPT=1 re-enables the controllers for
            // short-answer-dominated workloads.
            let adapt = std::env::var("TALUS_GEMMA4_MTP_ADAPT")
                .map(|v| v != "0")
                .unwrap_or(false);
            let mtp_budget = engine.mtp_draft_budget();
            let mut dlen = DraftLen::new();
            dlen.init(mtp_budget as i32, adapt);
            // Pause-policy draft cost, calibrated for gemma4's spec rounds: a
            // D=4 round + verify measures ~1.7 plain-decode step equivalents
            // (MTP drafter blocks are cheap next to the 26B weight pass), so
            // the crate default of 0.40 (~2.5 equiv) paused through healthy
            // 60%+ acceptance stretches and cost ~20% throughput.  Measured
            // from contended wall times (67 ms round vs 38 ms step at D=4):
            // c ~= (67/38 - 1)/4 ~= 0.19.  TALUS_GEMMA4_MTP_PAUSE_COST
            // overrides; the value only gates scheduling, never output.
            let pause_cost: f32 = std::env::var("TALUS_GEMMA4_MTP_PAUSE_COST")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.19);
            // SpeedupRatio metric only: the crate default Combined also pauses
            // on `ema_accepted < 1.2` (accepted tokens/round), i.e. <30%
            // acceptance at D=4 — which fired through healthy stretches and,
            // with the doubling backoff, collapsed ~1/3 of steps to plain
            // decode even when the round speedup was >1.5.  At cost 0.19 the
            // speedup arm pauses below ~28% acceptance, a true pathology line.
            let mut pause = AdaptivePausePolicy::new(talus_spec::pause::DEFAULT_PAUSE_RATIO)
                .with_max_draft(mtp_budget as u32)
                .with_cost_per_draft(pause_cost)
                .with_metric(talus_spec::pause::AdaptivePauseMetric::SpeedupRatio);
            // A round's corrected/bonus token: already "sampled" (verified
            // against the target), so the next iteration consumes it instead
            // of sampling stale logits.
            let mut pending: Option<i32> = None;
            while gen < max_new {
                if input.stop.swap(false, Ordering::SeqCst) {
                    finish = "cancel";
                    break;
                }
                let next = match think.take_forced() {
                    Some(id) => id,
                    None => match pending.take() {
                        Some(id) => id,
                        None => sample_from_logits(&logits, &samp, &cached, &mut rng),
                    },
                };
                if eos_ids.contains(&next) {
                    finish = "eos";
                    break;
                }
                think.observe(next);
                cached.push(next);
                gen += 1;
                emit!(out, "T {next}");
                if gen >= max_new {
                    break;
                }
                let d = if spec && !(adapt && pause.is_paused()) {
                    dlen.choose().max(0) as usize
                } else {
                    0
                };
                if d == 0 {
                    // While paused, plain decode steps advance the cooldown
                    // (the policy counts decode steps, not spec rounds).
                    if adapt && pause.is_paused() {
                        let _ = pause.observe_round(0, 0);
                    }
                    let _t0 = std::time::Instant::now();
                    let mut l = engine.decode(next)?;
                    if mtp_stats {
                        ms_plain += _t0.elapsed().as_secs_f64() * 1e3;
                        n_plain += 1;
                    }
                    serve_softcap(&mut l, cap);
                    logits = l;
                    continue;
                }
                // ---- one spec round: seed + D chained drafts, one verify ----
                let _t0 = std::time::Instant::now();
                // Sampled mode: draw each chained draft from q in-chain (the
                // drafter conditions on the previous draft, so q must be built
                // and drawn per step — re-drawing after the fact would report a
                // q for a context the token was never drawn under).
                let mut qs: Vec<SparseDist> = Vec::with_capacity(d);
                let drafts = if sampled_mode {
                    let q_scale = ssamp::q_temp_scale_for(QTEMP_ENV);
                    let mut spq = samp.clone();
                    spq.temp *= q_scale;
                    let mut drafted: Vec<i32> = Vec::with_capacity(d);
                    engine.mtp_start_round_sampled(next, d, &mut |_, row| {
                        let t0 = std::time::Instant::now();
                        if !dev_cap {
                            serve_softcap(row, cap);
                        }
                        if spec_time {
                            ms_dcap += t0.elapsed().as_secs_f64() * 1e3;
                        }
                        // Penalty history = what sequential decoding would see:
                        // emitted tokens plus this round's drafts so far.
                        let mut recent = cached.clone();
                        recent.extend_from_slice(&drafted);
                        let t1 = std::time::Instant::now();
                        qs.push(ssamp_dist(row, &spq, &recent, &mut dist_scratch));
                        let t = ssamp::draft_from(qs.last().unwrap(), &mut rng);
                        if spec_time {
                            ms_qb += t1.elapsed().as_secs_f64() * 1e3;
                        }
                        drafted.push(t);
                        t
                    })?
                } else {
                    engine.mtp_start_round(next, d)?
                };
                if mtp_stats {
                    ms_draft += _t0.elapsed().as_secs_f64() * 1e3;
                }
                let _t1 = std::time::Instant::now();
                let mut batch = Vec::with_capacity(d + 1);
                batch.push(next);
                batch.extend_from_slice(&drafts);
                let (picks, mut rows) = engine.mtp_verify(&batch, sampled_mode)?;
                if mtp_stats {
                    ms_verify += _t1.elapsed().as_secs_f64() * 1e3;
                }
                // Decision: greedy exact match (row i's argmax validates
                // drafts[i]) or the judge against each row's full distribution.
                let mut a = 0usize;
                let xn_samp;
                if sampled_mode {
                    let _td = std::time::Instant::now();
                    let (acc_j, tok, dc, dd) = ssamp_decide_timed(
                        &mut rows,
                        v_len,
                        if dev_cap { 0.0 } else { cap },
                        &drafts,
                        &qs,
                        &samp,
                        &cached,
                        &mut dist_scratch,
                        &mut rng,
                        true,
                    );
                    a = acc_j;
                    xn_samp = tok;
                    ms_dec_cap += dc;
                    ms_dec_dist += dd;
                    if mtp_stats {
                        ms_decide += _td.elapsed().as_secs_f64() * 1e3;
                    }
                } else {
                    while a < d && picks[a] == drafts[a] {
                        a += 1;
                    }
                    xn_samp = -1; // unused in greedy mode
                }
                if std::env::var_os("TALUS_GEMMA4_MTP_STATS").is_some() {
                    for j in 0..a {
                        pos_acc[j] += 1;
                    }
                }
                let xn = if sampled_mode { xn_samp } else { picks[a] }; // correction (a < d) or bonus (a == d)
                                                                        // Truncations mirror the plain loop: an EOS draft is never
                                                                        // emitted, and the max_new budget caps emissions.
                let budget = (max_new - gen) as usize;
                let mut acc = a.min(budget);
                let eos_at = drafts[..acc].iter().position(|&t| eos_ids.contains(&t));
                if let Some(j) = eos_at {
                    acc = j;
                }
                for i in 0..acc {
                    think.observe(drafts[i]);
                    cached.push(drafts[i]);
                    gen += 1;
                    emit!(out, "T {}", drafts[i]);
                }
                let _t2 = std::time::Instant::now();
                engine.mtp_commit(acc)?;
                if mtp_stats {
                    ms_commit += _t2.elapsed().as_secs_f64() * 1e3;
                }
                n_drafted += d as u64;
                n_rounds += 1;
                max_d = max_d.max(d);
                n_accepted += acc as u64;
                if adapt {
                    // Raw match count `a` (pre-EOS/budget truncation): the
                    // drafter-quality signal both controllers should see.
                    dlen.observe(d as i32, a as i32);
                    let _ = pause.observe_round(d as u32, a as u32);
                }
                if eos_at.is_some() {
                    finish = "eos";
                    break;
                }
                if gen >= max_new {
                    break;
                }
                pending = Some(xn);
            }
            if spec && std::env::var_os("TALUS_GEMMA4_MTP_STATS").is_some() {
                let rate = if n_drafted > 0 {
                    100.0 * n_accepted as f64 / n_drafted as f64
                } else {
                    0.0
                };
                let per_pos: Vec<String> = pos_acc
                    .iter()
                    .take(max_d.max(1))
                    .map(|&c| format!("{:.0}%", 100.0 * c as f64 / n_rounds as f64))
                    .collect();
                eprintln!(
                    "gemma4 mtp: drafted {n_drafted} accepted {n_accepted} ({rate:.1}%) \
                     rounds {n_rounds} per-pos [{}]",
                    per_pos.join(" ")
                );
                let rounds_ms = ms_draft + ms_verify + ms_commit;
                eprintln!(
                    "gemma4 mtp: timing round_ms avg {:.1} (draft {:.1} verify {:.1} commit {:.1} decide {:.1}) \
                     plain {:.1} x{n_plain}",
                    if n_rounds > 0 { rounds_ms / n_rounds as f64 } else { 0.0 },
                    if n_rounds > 0 { ms_draft / n_rounds as f64 } else { 0.0 },
                    if n_rounds > 0 { ms_verify / n_rounds as f64 } else { 0.0 },
                    if n_rounds > 0 { ms_commit / n_rounds as f64 } else { 0.0 },
                    if n_rounds > 0 { ms_decide / n_rounds as f64 } else { 0.0 },
                    if n_plain > 0 { ms_plain / n_plain as f64 } else { 0.0 },
                );
                if adapt {
                    eprintln!(
                        "gemma4 mtp: adapt mean_d={:.2} pauses={} paused_rounds={}",
                        dlen.mean_draft_len(),
                        pause.pause_count,
                        pause.paused_rounds
                    );
                }
                if spec_time {
                    let r = n_rounds.max(1) as f64;
                    eprintln!(
                        "gemma4 mtp: phases per-round draft-qbuild {:.2} draft-cap {:.2} \
                         decide-cap {:.2} decide-dist {:.2}",
                        ms_qb / r,
                        ms_dcap / r,
                        ms_dec_cap / r,
                        ms_dec_dist / r,
                    );
                }
            }
            if finish == "stop" && gen >= max_new {
                finish = "length";
            }
        } else if finish == "stop" {
            finish = if pp_ok { "eos" } else { "error" };
        }
        let decode_ms = d0.elapsed().as_secs_f64() * 1e3;
        let n_read = cached.len();
        emit!(
            out,
            "DONE {gen} {n_read} {prompt_ms:.1} {decode_ms:.1} {finish} 0 0 0 0 0 0 0 0 {n_read}"
        );
    }
    Ok(())
}

/// Argument-parsing entry point (direct invocation / smoke tests).
pub fn serve_main(mut args: impl Iterator<Item = String>) -> Result<i32> {
    let mut opts = Gemma4Options::default();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => {
                opts.model_path = std::path::PathBuf::from(&args.next().unwrap_or_default())
            }
            "--mtp" => {
                opts.mtp_path = Some(std::path::PathBuf::from(&args.next().unwrap_or_default()))
            }
            "--ctx" => opts.max_ctx = args.next().unwrap_or_default().parse().unwrap_or_default(),
            "--chunk" => opts.chunk = args.next().unwrap_or_default().parse().unwrap_or_default(),
            _ => {}
        }
    }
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
