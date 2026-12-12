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
use talus_spec::sampling::{sample_from_logits, Mt19937_64, SampCfg};

use crate::gemma4::engine::{Gemma4Engine, Gemma4Options, MAX_CHUNK};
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
    let mut samp = default_samp();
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
        samp = default_samp();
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
        // The skip-the-prefill fast path is only sound when the engine state
        // is EXACTLY "this prompt, nothing after it": `cached` also carries
        // the previous request's GENERATED tokens, and reusing that state let
        // a repeated prompt continue mid-previous-generation (empty or
        // rambling output, varying with request history).  Any mismatch —
        // partial reuse OR leftover generation — re-prefills from scratch.
        if reuse < prompt.len() || cached.len() != prompt.len() {
            // v1 has no partial-rollback cursor: `engine.reset()` wipes the
            // whole KV state, so the re-prefill must cover the FULL prompt.
            // Skipping the `reuse`-length shared prefix — every chat prompt
            // shares the [BOS, <|turn>, user, \n] framing tokens — left the
            // engine context unframed for every non-first request (the model
            // saw a bare question fragment and answered meta/unframed).
            engine.reset();
            cached.clear();
            let tail: Vec<i32> = prompt.to_vec();
            let mut done = 0usize;
            while done < tail.len() {
                // Up to `chunk` (≤ MAX_CHUNK) per forward: ragged-K matrices
                // serve large counts via column-chunked mmvq in `project` (P3).
                let take = chunk.min(MAX_CHUNK).min(tail.len() - done);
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
            // P1: MTP speculative rounds.  Only for samplers that reduce to a
            // pure argmax — penalties are context-dependent and a batched
            // verify row would not reproduce sequential sampling, so any
            // penalty (or temperature) falls back to the plain loop below,
            // whose output greedy spec decoding must match bit-for-bit.
            let spec = engine.mtp_ready() && spec_sampler_ok(&samp);
            if std::env::var_os("TALUS_GEMMA4_MTP_STATS").is_some() {
                eprintln!(
                    "gemma4 mtp: spec={spec} ready={} sampler_ok={} temp={} top_p={} top_k={} budget={}",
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
            // MTP_STATS round decomposition: wall ms in the three engine calls
            // of a spec round (draft chain / verify / commit) plus plain-step
            // count, so round cost can be compared against a decode step.
            let mtp_stats = std::env::var_os("TALUS_GEMMA4_MTP_STATS").is_some();
            let mut ms_draft = 0f64;
            let mut ms_verify = 0f64;
            let mut ms_commit = 0f64;
            let mut ms_plain = 0f64;
            let mut n_plain = 0u64;
            // P5: adaptive draft scheduling (shared talus-spec controllers,
            // acceptance-only — greedy output is invariant to D).  `DraftLen`
            // steps the chain depth on an EMA of the round acceptance rate
            // (fixes the short-answer regime where a fixed D=4 pays verify +
            // 4 draft steps for ~0 accepts); `AdaptivePausePolicy` halts
            // device drafting entirely with exponential backoff through
            // pathological stretches.  Per-request state; TALUS_GEMMA4_-
            // MTP_ADAPT=0 restores the fixed budget exactly.
            let adapt = std::env::var("TALUS_GEMMA4_MTP_ADAPT")
                .map(|v| v != "0")
                .unwrap_or(true);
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
                let drafts = engine.mtp_start_round(next, d)?;
                if mtp_stats {
                    ms_draft += _t0.elapsed().as_secs_f64() * 1e3;
                }
                let _t1 = std::time::Instant::now();
                let mut batch = Vec::with_capacity(d + 1);
                batch.push(next);
                batch.extend_from_slice(&drafts);
                let picks = engine.mtp_verify(&batch)?;
                if mtp_stats {
                    ms_verify += _t1.elapsed().as_secs_f64() * 1e3;
                }
                // Greedy exact match: row i's argmax validates drafts[i].
                let mut a = 0usize;
                while a < d && picks[a] == drafts[a] {
                    a += 1;
                }
                if std::env::var_os("TALUS_GEMMA4_MTP_STATS").is_some() {
                    for (j, (&pk, &dt)) in picks.iter().zip(drafts.iter()).enumerate() {
                        if pk == dt {
                            pos_acc[j] += 1;
                        }
                    }
                }
                let xn = picks[a]; // correction (a < d) or bonus (a == d)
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
                    "gemma4 mtp: timing round_ms avg {:.1} (draft {:.1} verify {:.1} commit {:.1}) \
                     plain {:.1} x{n_plain}",
                    if n_rounds > 0 { rounds_ms / n_rounds as f64 } else { 0.0 },
                    if n_rounds > 0 { ms_draft / n_rounds as f64 } else { 0.0 },
                    if n_rounds > 0 { ms_verify / n_rounds as f64 } else { 0.0 },
                    if n_rounds > 0 { ms_commit / n_rounds as f64 } else { 0.0 },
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
