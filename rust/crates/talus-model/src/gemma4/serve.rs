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
use talus_spec::sampling::{sample_from_logits, Mt19937_64, SampCfg};

use crate::gemma4::engine::{Gemma4Engine, Gemma4Options, MAX_CHUNK};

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
        let mut prompt: Vec<i32> = Vec::new();
        let mut keys_ok = true;
        for tok in it.by_ref() {
            if let Some((k, v)) = tok.split_once('=') {
                match k {
                    "temperature" => samp.temp = v.parse().unwrap_or(samp.temp),
                    "top_p" => samp.top_p = v.parse().unwrap_or(samp.top_p),
                    "top_k" => samp.top_k = v.parse().unwrap_or(samp.top_k),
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
        if reuse < prompt.len() {
            cached.truncate(reuse);
            engine.reset();
            // v1 re-prefills from zero (no partial-rollback cursor).
            let tail: Vec<i32> = prompt[reuse..].to_vec();
            let mut done = 0usize;
            while done < tail.len() {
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
        let d0 = std::time::Instant::now();
        if pp_ok && !cached.is_empty() {
            let mut logits = engine.last_logits();
            serve_softcap(&mut logits, cap);
            while gen < max_new {
                if input.stop.swap(false, Ordering::SeqCst) {
                    finish = "cancel";
                    break;
                }
                let next = sample_from_logits(&logits, &samp, &cached, &mut rng);
                if eos_ids.contains(&next) {
                    finish = "eos";
                    break;
                }
                cached.push(next);
                gen += 1;
                emit!(out, "T {next}");
                if gen < max_new {
                    let mut l = engine.decode(next)?;
                    serve_softcap(&mut l, cap);
                    logits = l;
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
