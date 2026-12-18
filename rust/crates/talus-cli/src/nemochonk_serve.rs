//! NemoChonk CLI and stdio engine-protocol backend (`talus-cli --model <nemochonk.gguf> ...`).
//!
//! Stages 3–6:
//! - One-shot CLI generation (`--prompt` / `--tokens`, optional `--mtp-gguf` + `--spec`)
//! - Solo stdio serve protocol (`--serve`, `--batch 1`) via `talus_sched::serve_stdio`
//! - Multi-slot batched stdio serve protocol (`--serve --batch N`, `N = 2..=8`):
//!   `INFO ... batch_slots=N slot_cache=1`, `READY {ctx} stop`, live `MEM` / `POOL` gauges,
//!   lazy growing KV pool (`--kv-pool-tokens`, `--kv-grow`, `--kv-idle-evict` + `BEVICT`),
//!   exact hybrid GDP+MQA prefix caching, native 1-layer MoE MTP speculative decoding
//!   (`--mtp-gguf`, `--spec N`, `--batch-mtp`) for both greedy and sampled requests with
//!   bit-exact GDP recurrent state rollback on rejected drafts.

use std::collections::VecDeque;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use talus_model::nemochonk::{NemochonkEngine, NemochonkOptions, MAX_BATCH_SLOTS, MAX_VERIFY_ROWS};
use talus_sched::{
    parse_gen_line, serve_stdio, write_done_line, write_pp_line, write_resume_line,
    write_token_line, CancelToken, DoneStats, EngineProtocolBackend, GenCommand,
};
use talus_spec::sampling::{decide_sampled, sample_from_logits, Mt19937_64, SampCfg};

use crate::parse_ids_arg;

macro_rules! emit {
    ($out:expr, $($t:expr),*) => {{
        let _ = writeln!($out, $($t),*);
        let _ = $out.flush();
    }};
}

#[derive(Debug, Clone)]
struct NemochonkCli {
    model: PathBuf,
    max_context: usize,
    max_chunk: usize,
    batch: usize,
    kv_pool_tokens: usize,
    kv_grow: Option<bool>,
    kv_idle_evict_s: u64,
    mtp_gguf: Option<PathBuf>,
    mtp_depth: usize,
    batch_mtp: bool,
    serve: bool,
    tokens: Option<String>,
    prompt: Option<String>,
    max_new: usize,
    eos_ids: Vec<i32>,
    reasoning_effort: String,
}

fn parse_args(argv: &[String]) -> Result<NemochonkCli, String> {
    let mut model: Option<PathBuf> = None;
    let mut max_context: usize = 32768;
    let mut max_chunk: usize = 256;
    let mut batch: usize = 1;
    let mut kv_pool_tokens: usize = 0;
    let mut kv_grow: Option<bool> = None;
    let mut kv_idle_evict_s: u64 = 0;
    let mut mtp_gguf: Option<PathBuf> = None;
    let mut mtp_depth: Option<usize> = None;
    let mut batch_mtp = false;
    let mut no_mtp = false;
    let mut serve = false;
    let mut tokens: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut max_new: usize = 128;
    let mut eos_ids: Vec<i32> = Vec::new();
    let mut reasoning_effort = "low".to_string();

    let mut i = 1usize;
    while i < argv.len() {
        let a = argv[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            if *idx + 1 >= argv.len() {
                return Err(format!("talus-nemochonk: {flag} requires a value"));
            }
            *idx += 1;
            Ok(argv[*idx].clone())
        };
        match a {
            "serve" | "--serve" | "--engine-protocol" => {
                serve = true;
            }
            "--model" | "--native" | "--gguf" | "-m" => {
                model = Some(PathBuf::from(next(&mut i, a)?));
            }
            "--max-context" | "--ctx" => {
                let v = next(&mut i, a)?;
                if v != "auto" {
                    max_context = v
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| format!("talus-nemochonk: invalid integer for {a}: {v}"))?;
                }
            }
            "--chunk" | "--prefill" => {
                let v = next(&mut i, a)?;
                if v != "auto" {
                    max_chunk = v
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| format!("talus-nemochonk: invalid integer for {a}: {v}"))?;
                }
            }
            "--batch" | "--slots" => {
                let v = next(&mut i, a)?;
                batch = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("talus-nemochonk: invalid integer for {a}: {v}"))?
                    .clamp(1, MAX_BATCH_SLOTS);
            }
            "--kv-pool-tokens" => {
                let v = next(&mut i, a)?;
                kv_pool_tokens = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("talus-nemochonk: invalid integer for {a}: {v}"))?;
            }
            "--kv-grow" => {
                kv_grow = Some(true);
            }
            "--no-kv-grow" => {
                kv_grow = Some(false);
            }
            "--kv-idle-evict" => {
                let v = next(&mut i, a)?;
                kv_idle_evict_s = v
                    .trim()
                    .parse::<u64>()
                    .map_err(|_| format!("talus-nemochonk: invalid integer for {a}: {v}"))?;
            }
            "--mtp-gguf" => {
                mtp_gguf = Some(PathBuf::from(next(&mut i, a)?));
            }
            "--mtp" => {
                if i + 1 < argv.len() && !argv[i + 1].starts_with("--") {
                    let v = next(&mut i, a)?;
                    if v.ends_with(".gguf") {
                        mtp_gguf = Some(PathBuf::from(v));
                    } else if let Ok(n) = v.trim().parse::<usize>() {
                        mtp_depth = Some(n.clamp(0, 3));
                    }
                } else {
                    mtp_depth = Some(3);
                }
            }
            "--spec" | "--spec-draft-n-max" | "--mtp-n" => {
                let v = next(&mut i, a)?;
                let n = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("talus-nemochonk: invalid integer for {a}: {v}"))?;
                mtp_depth = Some(n.clamp(0, 3));
            }
            "--batch-mtp" => {
                batch_mtp = true;
            }
            "--no-mtp" => {
                no_mtp = true;
            }
            "--tokens" => {
                tokens = Some(next(&mut i, a)?);
            }
            "--prompt" | "-p" => {
                prompt = Some(next(&mut i, a)?);
            }
            "--n" | "--max-new" => {
                let v = next(&mut i, a)?;
                max_new = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("talus-nemochonk: invalid integer for {a}: {v}"))?;
            }
            "--reasoning-effort" => {
                reasoning_effort = next(&mut i, a)?;
            }
            "--eos-ids" => {
                let v = next(&mut i, a)?;
                eos_ids.clear();
                for part in v.split(',') {
                    let s = part.trim();
                    if !s.is_empty() {
                        eos_ids.push(
                            s.parse::<i32>()
                                .map_err(|_| format!("talus-nemochonk: invalid eos id {s}"))?,
                        );
                    }
                }
            }
            "--greedy" | "--no-graph" | "--no-warmup" => {}
            _ if serve && a.starts_with("--") => {
                if i + 1 < argv.len() && !argv[i + 1].starts_with("--") {
                    let val = &argv[i + 1];
                    eprintln!("talus-nemochonk: ignoring {a} {val} (not yet implemented)");
                    i += 1;
                } else {
                    eprintln!("talus-nemochonk: ignoring {a} (not yet implemented)");
                }
            }
            _ => {
                return Err(format!("talus-nemochonk: unknown argument: {a}"));
            }
        }
        i += 1;
    }

    let model = model.ok_or_else(|| "talus-nemochonk: --model PATH is required".to_string())?;
    let mtp_gguf = if no_mtp { None } else { mtp_gguf };
    let mtp_depth = if no_mtp || mtp_gguf.is_none() {
        0
    } else {
        mtp_depth.unwrap_or(3).clamp(0, 3)
    };
    Ok(NemochonkCli {
        model,
        max_context,
        max_chunk,
        batch,
        kv_pool_tokens,
        kv_grow,
        kv_idle_evict_s,
        mtp_gguf,
        mtp_depth,
        batch_mtp,
        serve,
        tokens,
        prompt,
        max_new,
        eos_ids,
        reasoning_effort,
    })
}

fn samp_from_cmd(cmd: &GenCommand) -> SampCfg {
    SampCfg {
        temp: cmd.temperature,
        top_p: cmd.top_p,
        top_k: cmd.top_k,
        min_p: cmd.min_p,
        repeat_penalty: cmd.penalty_repeat,
        frequency_penalty: cmd.penalty_freq,
        presence_penalty: cmd.penalty_present,
        repeat_last_n: cmd.penalty_last_n,
        seed: cmd.seed,
        ..SampCfg::default()
    }
}

fn proc_mem_kib() -> (u64, u64, u64) {
    let raw = match std::fs::read_to_string("/proc/self/status") {
        Ok(s) => s,
        Err(_) => return (0, 0, 0),
    };
    let mut anon = 0u64;
    let mut file = 0u64;
    let mut rss = 0u64;
    for line in raw.lines() {
        let parse_kb = |s: &str| -> u64 {
            s.split_whitespace()
                .nth(1)
                .and_then(|v| v.parse().ok())
                .unwrap_or(0)
        };
        if line.starts_with("RssAnon:") {
            anon = parse_kb(line);
        } else if line.starts_with("RssFile:") {
            file = parse_kb(line);
        } else if line.starts_with("VmRSS:") {
            rss = parse_kb(line);
        }
    }
    (anon, file, rss)
}

fn emit_mem_report(eng: &NemochonkEngine, out: &mut impl Write) {
    let (anon_kib, file_kib, rss_kib) = proc_mem_kib();
    emit!(
        out,
        "MEM weights={} mtp={} packed=0 scratch={} slots={} gtt_mib={} anon_mib={} file_bytes={}",
        eng.weights_bytes(),
        eng.mtp_bytes(),
        eng.scratch_bytes(),
        eng.kv_slots_bytes(),
        rss_kib / 1024,
        anon_kib / 1024,
        file_kib * 1024
    );
    let kv_mib = eng.kv_primary_bytes() as u64 / 1_048_576;
    let (cells, free, main, slots) = eng.kv_pool_figures();
    let slots_s = if slots.is_empty() {
        "-".to_string()
    } else {
        slots
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    emit!(out, "POOL {cells} {free} {main} {slots_s} mib={kv_mib}");
}

// ============================================================================
// Solo serve backend (`--batch 1`)
// ============================================================================

struct NemochonkBackend {
    eng: NemochonkEngine,
    eos_ids: Vec<i32>,
    mtp_depth: usize,
}

impl EngineProtocolBackend for NemochonkBackend {
    fn max_context(&self) -> i32 {
        self.eng.max_context() as i32
    }

    fn n_vocab(&self) -> i32 {
        self.eng.hp().n_vocab as i32
    }

    fn handle_gen(
        &mut self,
        cmd: &GenCommand,
        cancel: &CancelToken,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        run_solo_gen(
            &mut self.eng,
            &self.eos_ids,
            0,
            self.mtp_depth,
            cmd,
            cancel,
            out,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_solo_gen(
    eng: &mut NemochonkEngine,
    eos_ids: &[i32],
    session: usize,
    mtp_depth: usize,
    cmd: &GenCommand,
    cancel: &CancelToken,
    out: &mut dyn Write,
) -> io::Result<()> {
    let ids = &cmd.prompt_ids;
    let max_ctx = eng.session_cap_limit(session);
    if ids.is_empty() || ids.len() >= max_ctx || cmd.max_new <= 0 {
        let done = DoneStats {
            produced: 0,
            prompt_tokens: ids.len(),
            prompt_ms: 0.0,
            decode_ms: 0.0,
            finish: if ids.len() >= max_ctx {
                "length"
            } else {
                "stop"
            },
            accepted: 0,
            offered: 0,
            reuse: 0,
            fresh: 0,
        };
        return write_done_line(out, &done);
    }

    eng.activate(session);
    let reuse = match eng.prepare_prefix(session, ids, cmd.use_cache) {
        Ok(r) => r,
        Err(e) => {
            writeln!(out, "ERR {e}")?;
            return out.flush();
        }
    };
    if reuse > 0 {
        write_resume_line(out, reuse)?;
    }

    let tail = &ids[reuse..];
    let t_pp = Instant::now();
    let mut pp_io_err: Option<io::Error> = None;
    let prefill_res = eng.prefill(tail, |done, total| {
        let ms = t_pp.elapsed().as_secs_f64() * 1000.0;
        if let Err(e) = write_pp_line(out, done as i64, total as i64, ms) {
            pp_io_err = Some(e);
            return false;
        }
        !cancel.is_cancelled()
    });
    if let Some(e) = pp_io_err {
        return Err(e);
    }
    let completed = match prefill_res {
        Ok(c) => c,
        Err(e) => {
            writeln!(out, "ERR {e}")?;
            return out.flush();
        }
    };
    let prompt_ms = t_pp.elapsed().as_secs_f64() * 1000.0;
    if !completed || cancel.is_cancelled() {
        let done = DoneStats {
            produced: 0,
            prompt_tokens: ids.len(),
            prompt_ms,
            decode_ms: 0.0,
            finish: "cancel",
            accepted: 0,
            offered: 0,
            reuse,
            fresh: eng.session_pos(session).saturating_sub(reuse) as i64,
        };
        return write_done_line(out, &done);
    }

    if cmd.use_cache {
        let _ = eng.save_gdp_snapshot(session);
    }

    let samp = samp_from_cmd(cmd);
    let greedy = !cmd.needs_logits() || samp.is_greedy();
    let mut rng = Mt19937_64::new(cmd.seed);
    let mut hist: Vec<i32> = ids.clone();
    let n_vocab = eng.hp().n_vocab as i32;

    let t_dec = Instant::now();
    let max_new = cmd.max_new.max(0) as usize;
    let mut produced = 0usize;
    let mut accepted_total = 0i64;
    let mut offered_total = 0i64;
    let finish;

    let mut nx = match if greedy {
        eng.greedy_argmax()
    } else {
        eng.host_logits()
            .map(|l| sample_from_logits(l, &samp, &hist, &mut rng))
    } {
        Ok(t) => t,
        Err(e) => {
            writeln!(out, "ERR {e}")?;
            return out.flush();
        }
    };

    let use_mtp = eng.has_mtp() && mtp_depth > 0;

    if use_mtp {
        // Emit the first (prefill-sampled) token; it becomes the seed for round 0.
        write_token_line(out, nx)?;
        produced += 1;
        hist.push(nx);

        if !cmd.ignore_eos && eos_ids.contains(&nx) {
            finish = "stop";
        } else if produced >= max_new || eng.session_pos(session) + 1 >= max_ctx {
            finish = "length";
        } else {
            let mut seed = nx;
            loop {
                if cancel.is_cancelled() {
                    finish = "cancel";
                    break;
                }
                let room_ctx = max_ctx.saturating_sub(eng.session_pos(session) + 1);
                let room_gen = max_new.saturating_sub(produced);
                let d = mtp_depth.min(room_ctx).min(room_gen.saturating_sub(1));
                if d == 0 {
                    // Only 1 token left to emit — plain single step
                    if let Err(e) = eng.step(seed) {
                        writeln!(out, "ERR {e}")?;
                        return out.flush();
                    }
                    let tok = match if greedy {
                        eng.greedy_argmax()
                    } else {
                        eng.host_logits()
                            .map(|l| sample_from_logits(l, &samp, &hist, &mut rng))
                    } {
                        Ok(t) => t,
                        Err(e) => {
                            writeln!(out, "ERR {e}")?;
                            return out.flush();
                        }
                    };
                    write_token_line(out, tok)?;
                    produced += 1;
                    hist.push(tok);
                    finish = if !cmd.ignore_eos && eos_ids.contains(&tok) {
                        "stop"
                    } else {
                        "length"
                    };
                    break;
                }

                let drafts = match eng.mtp_draft_batch(&[session], &[seed], d) {
                    Ok(mut v) => v.remove(0),
                    Err(e) => {
                        writeln!(out, "ERR {e}")?;
                        return out.flush();
                    }
                };
                let mut window = Vec::with_capacity(1 + drafts.len());
                window.push(seed);
                window.extend_from_slice(&drafts);

                if let Err(e) = eng.verify_windows_batch(&[session], &[&window]) {
                    writeln!(out, "ERR {e}")?;
                    return out.flush();
                }

                let (n_acc, bonus) = if greedy {
                    let argmaxes = match eng.greedy_argmax_batch(window.len()) {
                        Ok(v) => v,
                        Err(e) => {
                            writeln!(out, "ERR {e}")?;
                            return out.flush();
                        }
                    };
                    let mut acc = 0usize;
                    while acc < drafts.len() && argmaxes[acc] == drafts[acc] {
                        hist.push(drafts[acc]);
                        acc += 1;
                    }
                    let b_tok = argmaxes[acc];
                    hist.push(b_tok);
                    (acc, b_tok)
                } else {
                    let logits = match eng.host_logits_range(0, window.len()) {
                        Ok(l) => l,
                        Err(e) => {
                            writeln!(out, "ERR {e}")?;
                            return out.flush();
                        }
                    };
                    let mut acc = 0usize;
                    let b_tok = decide_sampled(
                        logits,
                        n_vocab,
                        &drafts,
                        drafts.len(),
                        &samp,
                        &mut hist,
                        &mut rng,
                        &mut acc,
                        None,
                    );
                    (acc, b_tok)
                };

                offered_total += drafts.len() as i64;
                accepted_total += n_acc as i64;

                let k_commit = n_acc + 1;
                if let Err(e) = eng.commit_verify_batch(&[session], &[&window], &[k_commit]) {
                    writeln!(out, "ERR {e}")?;
                    return out.flush();
                }

                // Emit accepted drafts + bonus token, stopping immediately on EOS or budget.
                let mut hit_end: Option<&'static str> = None;
                for &tok in drafts[..n_acc].iter().chain(std::iter::once(&bonus)) {
                    write_token_line(out, tok)?;
                    produced += 1;
                    if !cmd.ignore_eos && eos_ids.contains(&tok) {
                        hit_end = Some("stop");
                        break;
                    }
                    if produced >= max_new || eng.session_pos(session) + 1 >= max_ctx {
                        hit_end = Some("length");
                        break;
                    }
                }
                if let Some(f) = hit_end {
                    finish = f;
                    break;
                }
                seed = bonus;
            }
        }
    } else {
        loop {
            write_token_line(out, nx)?;
            produced += 1;
            hist.push(nx);

            if !cmd.ignore_eos && eos_ids.contains(&nx) {
                finish = "stop";
                break;
            }
            if produced >= max_new {
                finish = "length";
                break;
            }
            if cancel.is_cancelled() {
                finish = "cancel";
                break;
            }
            if eng.session_pos(session) + 1 >= max_ctx {
                finish = "length";
                break;
            }
            if let Err(e) = eng.step(nx) {
                writeln!(out, "ERR {e}")?;
                return out.flush();
            }
            nx = match if greedy {
                eng.greedy_argmax()
            } else {
                eng.host_logits()
                    .map(|l| sample_from_logits(l, &samp, &hist, &mut rng))
            } {
                Ok(t) => t,
                Err(e) => {
                    writeln!(out, "ERR {e}")?;
                    return out.flush();
                }
            };
        }
    }

    if cmd.use_cache && finish != "cancel" {
        let _ = eng.save_gdp_snapshot(session);
    }

    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let fresh = tail.len();
    let pp_tps = if prompt_ms > 0.0 {
        (fresh as f64) * 1000.0 / prompt_ms
    } else {
        0.0
    };
    let dec_tps = if decode_ms > 0.0 {
        (produced as f64) * 1000.0 / decode_ms
    } else {
        0.0
    };
    eprintln!(
        "talus-nemochonk: solo prompt {} tok (reuse {reuse}, fresh {fresh}) in {:.1} ms ({:.1} tok/s), decode {} tok in {:.1} ms ({:.2} tok/s), mtp {accepted_total}/{offered_total}",
        ids.len(),
        prompt_ms,
        pp_tps,
        produced,
        decode_ms,
        dec_tps,
    );

    let done = DoneStats {
        produced: produced as i64,
        prompt_tokens: ids.len(),
        prompt_ms,
        decode_ms,
        finish,
        accepted: accepted_total,
        offered: offered_total,
        reuse,
        fresh: fresh as i64,
    };
    write_done_line(out, &done)
}

// ============================================================================
// Multi-slot batched serve loop (`--batch N`, N = 2..=8, with `--batch-mtp`)
// ============================================================================

enum WaitLine {
    Line(String),
    Timeout,
    Eof,
}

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

    fn attach(self: &Arc<Self>) {
        let bg = Arc::clone(self);
        std::thread::spawn(move || {
            let stdin = io::stdin();
            let mut reader = stdin.lock();
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        let trimmed = line.trim_end_matches(['\r', '\n']).to_string();
                        if trimmed == "STOP" {
                            bg.stop.store(true, Ordering::SeqCst);
                            continue;
                        }
                        let mut g = bg.mu.lock().unwrap();
                        g.lines.push_back(trimmed);
                        bg.cv.notify_one();
                    }
                    Err(_) => break,
                }
            }
            bg.mu.lock().unwrap().eof = true;
            bg.cv.notify_all();
        });
    }

    fn next_line(&self) -> Option<String> {
        let mut g = self.mu.lock().unwrap();
        loop {
            if let Some(l) = g.lines.pop_front() {
                return Some(l);
            }
            if g.eof {
                return None;
            }
            g = self.cv.wait(g).unwrap();
        }
    }

    fn next_line_timed(&self, dur: Duration) -> WaitLine {
        let mut g = self.mu.lock().unwrap();
        if let Some(l) = g.lines.pop_front() {
            return WaitLine::Line(l);
        }
        if g.eof {
            return WaitLine::Eof;
        }
        let (mut g, _) = self.cv.wait_timeout(g, dur).unwrap();
        if let Some(l) = g.lines.pop_front() {
            WaitLine::Line(l)
        } else if g.eof {
            WaitLine::Eof
        } else {
            WaitLine::Timeout
        }
    }

    fn try_next_line(&self) -> Option<String> {
        self.mu.lock().unwrap().lines.pop_front()
    }
}

struct BatchSlot {
    hist: Vec<i32>,
    last_tok: i32,
    samp: SampCfg,
    needs_logits: bool,
    rng: Mt19937_64,
    ignore_eos: bool,
    use_cache: bool,
    max_new: usize,
    emitted: usize,
    accepted: usize,
    offered: usize,
    cancelled: bool,
    t_dec: Instant,
}

fn serve_batched(
    eng: &mut NemochonkEngine,
    eos_ids: &[i32],
    n_slots: usize,
    mtp_depth: usize,
    batch_mtp: bool,
    load_s: f64,
) -> i32 {
    let solo_session = n_slots;
    let ctx = eng.session_cap_limit(0);
    let v_len = eng.hp().n_vocab;
    let chunk = eng.max_chunk();
    let kv_bytes = eng.kv_bytes();
    let kv_mib = kv_bytes / (1024 * 1024);
    let evict_s = eng.opts().kv_idle_evict_s;

    let stdout = io::stdout();
    let mut out = stdout.lock();
    emit!(
        out,
        "INFO engine=talus model=nemochonk vocab={v_len} chunk={chunk} kv={kv_bytes} kv_pool_mib={kv_mib} batch_slots={n_slots} slot_cache=1 load_s={load_s:.2}"
    );
    emit!(out, "READY {ctx} stop");
    emit_mem_report(eng, &mut out);
    let _ = eng.take_mem_dirty();

    let input = Arc::new(InputQueue::new());
    input.attach();

    let mut slots: Vec<Option<BatchSlot>> = (0..n_slots).map(|_| None).collect();
    let mut last_active: Vec<Instant> = (0..=n_slots).map(|_| Instant::now()).collect();
    let mut last_pool_n = usize::MAX;
    let mut last_pool_t = Instant::now() - Duration::from_secs(1);

    loop {
        let now_n = eng.total_pos();
        if eng.take_mem_dirty()
            || (now_n != last_pool_n && last_pool_t.elapsed() >= Duration::from_millis(200))
        {
            emit_mem_report(eng, &mut out);
            last_pool_n = now_n;
            last_pool_t = Instant::now();
        }

        let line = if slots.iter().any(|s| s.is_some()) {
            match input.try_next_line() {
                Some(l) => Some(l),
                None => {
                    for s in 0..n_slots {
                        if slots[s].as_ref().is_some_and(|rt| rt.cancelled) {
                            let rt = slots[s].take().unwrap();
                            let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                            emit!(out, "BDONE {s} {} cancel {ms:.1}", rt.emitted);
                        }
                    }

                    let actives: Vec<usize> =
                        (0..n_slots).filter(|&s| slots[s].is_some()).collect();
                    if actives.is_empty() {
                        continue;
                    }

                    // Determine whether packed --batch-mtp can run on this active set
                    let b = actives.len();
                    let d_cap = (MAX_VERIFY_ROWS / b).saturating_sub(1);
                    let d_batch = if eng.has_mtp() && mtp_depth > 0 && (batch_mtp || b == 1) {
                        let min_room = actives
                            .iter()
                            .map(|&s| {
                                let rt = slots[s].as_ref().unwrap();
                                let room_ctx = eng
                                    .session_cap_limit(s)
                                    .saturating_sub(eng.session_pos(s) + 1);
                                let room_gen = rt.max_new.saturating_sub(rt.emitted);
                                room_ctx.min(room_gen.saturating_sub(1))
                            })
                            .min()
                            .unwrap_or(0);
                        mtp_depth.min(d_cap).min(min_room)
                    } else {
                        0
                    };

                    if d_batch > 0 {
                        // Packed --batch-mtp round across all `b` active slots!
                        let seeds: Vec<i32> = actives
                            .iter()
                            .map(|&s| slots[s].as_ref().unwrap().last_tok)
                            .collect();
                        let drafts_vec = match eng.mtp_draft_batch(&actives, &seeds, d_batch) {
                            Ok(v) => v,
                            Err(e) => {
                                eprintln!("talus-nemochonk: mtp_draft_batch failed: {e}");
                                for &s in &actives {
                                    if let Some(rt) = slots[s].take() {
                                        let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                                        emit!(out, "BDONE {s} {} error {ms:.1}", rt.emitted);
                                    }
                                }
                                continue;
                            }
                        };

                        let wlen = 1 + d_batch;
                        let windows_owned: Vec<Vec<i32>> = (0..b)
                            .map(|bi| {
                                let mut w = Vec::with_capacity(wlen);
                                w.push(seeds[bi]);
                                w.extend_from_slice(&drafts_vec[bi]);
                                w
                            })
                            .collect();
                        let windows_ref: Vec<&[i32]> =
                            windows_owned.iter().map(Vec::as_slice).collect();

                        if let Err(e) = eng.verify_windows_batch(&actives, &windows_ref) {
                            eprintln!("talus-nemochonk: verify_windows_batch failed: {e}");
                            for &s in &actives {
                                if let Some(rt) = slots[s].take() {
                                    let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                                    emit!(out, "BDONE {s} {} error {ms:.1}", rt.emitted);
                                }
                            }
                            continue;
                        }

                        let all_greedy = actives.iter().all(|&s| {
                            let rt = slots[s].as_ref().unwrap();
                            !rt.needs_logits || rt.samp.is_greedy()
                        });

                        let mut k_commits = vec![1usize; b];
                        let mut outcomes: Vec<Result<(usize, i32), String>> = Vec::with_capacity(b);

                        if all_greedy {
                            match eng.greedy_argmax_batch(b * wlen) {
                                Ok(argmaxes) => {
                                    for (bi, &s) in actives.iter().enumerate() {
                                        let rt = slots[s].as_mut().unwrap();
                                        let base = bi * wlen;
                                        let mut acc = 0usize;
                                        while acc < d_batch
                                            && argmaxes[base + acc] == drafts_vec[bi][acc]
                                        {
                                            rt.hist.push(drafts_vec[bi][acc]);
                                            acc += 1;
                                        }
                                        let bonus = argmaxes[base + acc];
                                        rt.hist.push(bonus);
                                        k_commits[bi] = acc + 1;
                                        outcomes.push(Ok((acc, bonus)));
                                    }
                                }
                                Err(e) => {
                                    let msg = e.to_string();
                                    outcomes = vec![Err(msg); b];
                                }
                            }
                        } else {
                            let nv = v_len as i32;
                            for (bi, &s) in actives.iter().enumerate() {
                                let rt = slots[s].as_mut().unwrap();
                                match eng.host_logits_range(bi * wlen, wlen) {
                                    Ok(logits) => {
                                        if !rt.needs_logits || rt.samp.is_greedy() {
                                            let mut acc = 0usize;
                                            while acc < d_batch {
                                                let row = &logits[acc * v_len..(acc + 1) * v_len];
                                                let top = talus_spec::sampling::greedy_argmax(row);
                                                if top == drafts_vec[bi][acc] {
                                                    rt.hist.push(top);
                                                    acc += 1;
                                                } else {
                                                    rt.hist.push(top);
                                                    k_commits[bi] = acc + 1;
                                                    outcomes.push(Ok((acc, top)));
                                                    break;
                                                }
                                            }
                                            if outcomes.len() == bi {
                                                let row = &logits[acc * v_len..(acc + 1) * v_len];
                                                let bonus =
                                                    talus_spec::sampling::greedy_argmax(row);
                                                rt.hist.push(bonus);
                                                k_commits[bi] = acc + 1;
                                                outcomes.push(Ok((acc, bonus)));
                                            }
                                        } else {
                                            let mut acc = 0usize;
                                            let bonus = decide_sampled(
                                                logits,
                                                nv,
                                                &drafts_vec[bi],
                                                d_batch,
                                                &rt.samp,
                                                &mut rt.hist,
                                                &mut rt.rng,
                                                &mut acc,
                                                None,
                                            );
                                            k_commits[bi] = acc + 1;
                                            outcomes.push(Ok((acc, bonus)));
                                        }
                                    }
                                    Err(e) => outcomes.push(Err(e.to_string())),
                                }
                            }
                        }

                        if let Err(e) = eng.commit_verify_batch(&actives, &windows_ref, &k_commits)
                        {
                            eprintln!("talus-nemochonk: commit_verify_batch failed: {e}");
                            for &s in &actives {
                                if let Some(rt) = slots[s].take() {
                                    let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                                    emit!(out, "BDONE {s} {} error {ms:.1}", rt.emitted);
                                }
                            }
                            continue;
                        }

                        for (bi, &s) in actives.iter().enumerate() {
                            last_active[s] = Instant::now();
                            let mut finished: Option<&'static str> = None;
                            let emitted_now;
                            let dec_ms;
                            let save_snap;
                            let acc_tot;
                            let off_tot;
                            {
                                let rt = slots[s].as_mut().unwrap();
                                match &outcomes[bi] {
                                    Err(e) => {
                                        eprintln!("talus-nemochonk: slot {s} mtp error: {e}");
                                        finished = Some("error");
                                    }
                                    Ok((n_acc, bonus)) => {
                                        let (n_acc, bonus) = (*n_acc, *bonus);
                                        rt.offered += d_batch;
                                        rt.accepted += n_acc;
                                        for &tok in drafts_vec[bi][..n_acc]
                                            .iter()
                                            .chain(std::iter::once(&bonus))
                                        {
                                            emit!(out, "BT {s} {tok}");
                                            rt.emitted += 1;
                                            rt.last_tok = tok;
                                            if !rt.ignore_eos && eos_ids.contains(&tok) {
                                                finished = Some("stop");
                                                break;
                                            }
                                            if rt.emitted >= rt.max_new
                                                || eng.session_pos(s) + 1
                                                    >= eng.session_cap_limit(s)
                                            {
                                                finished = Some("length");
                                                break;
                                            }
                                        }
                                    }
                                }
                                emitted_now = rt.emitted;
                                dec_ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                                save_snap = rt.use_cache && finished.is_some_and(|f| f != "error");
                                acc_tot = rt.accepted;
                                off_tot = rt.offered;
                            }
                            if let Some(fin) = finished {
                                if save_snap {
                                    let _ = eng.save_gdp_snapshot(s);
                                }
                                slots[s] = None;
                                emit!(out, "BDONE {s} {emitted_now} {fin} {dec_ms:.1}");
                                let tps = if dec_ms > 0.0 {
                                    (emitted_now as f64) * 1000.0 / dec_ms
                                } else {
                                    0.0
                                };
                                eprintln!(
                                    "talus-nemochonk: slot {s} done ({fin}): {emitted_now} tok in {dec_ms:.1} ms ({tps:.2} tok/s), mtp {acc_tot}/{off_tot}"
                                );
                            }
                        }
                        continue;
                    }

                    // Plain packed decode_batch fallback (no MTP or 1 token remaining)
                    let step_toks: Vec<i32> = actives
                        .iter()
                        .map(|&s| slots[s].as_ref().unwrap().last_tok)
                        .collect();

                    if let Err(e) = eng.decode_batch(&actives, &step_toks) {
                        eprintln!("talus-nemochonk: decode_batch failed: {e}");
                        for &s in &actives {
                            if let Some(rt) = slots[s].take() {
                                let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                                emit!(out, "BDONE {s} {} error {ms:.1}", rt.emitted);
                            }
                        }
                        continue;
                    }

                    let all_greedy = actives.iter().all(|&s| {
                        let rt = slots[s].as_ref().unwrap();
                        !rt.needs_logits || rt.samp.is_greedy()
                    });

                    let next_toks: Vec<Result<i32, String>> = if all_greedy {
                        match eng.greedy_argmax_batch(actives.len()) {
                            Ok(v) => v.into_iter().map(Ok).collect(),
                            Err(e) => {
                                let msg = e.to_string();
                                vec![Err(msg); actives.len()]
                            }
                        }
                    } else {
                        actives
                            .iter()
                            .enumerate()
                            .map(|(bi, &s)| {
                                let rt = slots[s].as_mut().unwrap();
                                match eng.host_logits_row(bi) {
                                    Ok(logits) => {
                                        if !rt.needs_logits || rt.samp.is_greedy() {
                                            Ok(talus_spec::sampling::greedy_argmax(logits))
                                        } else {
                                            Ok(sample_from_logits(
                                                logits,
                                                &rt.samp,
                                                &rt.hist,
                                                &mut rt.rng,
                                            ))
                                        }
                                    }
                                    Err(e) => Err(e.to_string()),
                                }
                            })
                            .collect()
                    };

                    for (bi, &s) in actives.iter().enumerate() {
                        last_active[s] = Instant::now();
                        let mut finished: Option<&'static str> = None;
                        let emitted_now;
                        let dec_ms;
                        let save_snap;
                        {
                            let rt = slots[s].as_mut().unwrap();
                            match &next_toks[bi] {
                                Err(e) => {
                                    eprintln!("talus-nemochonk: slot {s} sample error: {e}");
                                    finished = Some("error");
                                }
                                Ok(tok) => {
                                    let tok = *tok;
                                    emit!(out, "BT {s} {tok}");
                                    rt.emitted += 1;
                                    rt.last_tok = tok;
                                    rt.hist.push(tok);
                                    if !rt.ignore_eos && eos_ids.contains(&tok) {
                                        finished = Some("stop");
                                    } else if rt.emitted >= rt.max_new
                                        || eng.session_pos(s) + 1 >= eng.session_cap_limit(s)
                                    {
                                        finished = Some("length");
                                    }
                                }
                            }
                            emitted_now = rt.emitted;
                            dec_ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                            save_snap = rt.use_cache && finished.is_some_and(|f| f != "error");
                        }
                        if let Some(fin) = finished {
                            if save_snap {
                                let _ = eng.save_gdp_snapshot(s);
                            }
                            slots[s] = None;
                            emit!(out, "BDONE {s} {emitted_now} {fin} {dec_ms:.1}");
                            let tps = if dec_ms > 0.0 {
                                (emitted_now as f64) * 1000.0 / dec_ms
                            } else {
                                0.0
                            };
                            eprintln!(
                                "talus-nemochonk: slot {s} done ({fin}): {emitted_now} tok in {dec_ms:.1} ms ({tps:.2} tok/s)"
                            );
                        }
                    }
                    continue;
                }
            }
        } else if evict_s > 0 {
            match input.next_line_timed(Duration::from_secs(1)) {
                WaitLine::Line(l) => Some(l),
                WaitLine::Eof => return 0,
                WaitLine::Timeout => {
                    for s in 0..n_slots {
                        if slots[s].is_none()
                            && last_active[s].elapsed().as_secs() >= evict_s
                            && eng.free_session(s)
                        {
                            emit!(out, "BEVICT {s}");
                            eprintln!("talus-nemochonk: idle eviction slot {s}");
                        }
                    }
                    if last_active[solo_session].elapsed().as_secs() >= evict_s
                        && eng.free_session(solo_session)
                    {
                        eprintln!("talus-nemochonk: idle eviction solo session");
                    }
                    None
                }
            }
        } else {
            match input.next_line() {
                Some(l) => Some(l),
                None => return 0,
            }
        };

        let Some(raw) = line else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let cmd_word = parts.next().unwrap_or("");
        match cmd_word {
            "QUIT" => return 0,
            "BSTOP" => {
                let s = parts
                    .next()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(usize::MAX);
                if let Some(rt) = slots.get_mut(s).and_then(|o| o.as_mut()) {
                    rt.cancelled = true;
                }
            }
            "BSHARE" | "BYIELD" => {}
            "CLEAR" | "RESET" => {
                for s in 0..n_slots {
                    if let Some(rt) = slots[s].take() {
                        let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                        emit!(out, "BDONE {s} {} cancel {ms:.1}", rt.emitted);
                    }
                    let _ = eng.reset_session(s);
                    emit!(out, "BEVICT {s}");
                }
                let _ = eng.reset_session(solo_session);
                emit!(out, "CLEAR");
            }
            "GEN" => {
                input.stop.store(false, Ordering::SeqCst);
                let Ok(gen_cmd) = parse_gen_line(trimmed) else {
                    emit!(out, "ERR bad GEN line");
                    continue;
                };
                last_active[solo_session] = Instant::now();
                let cancel = CancelToken::new();
                let _ = run_solo_gen(
                    eng,
                    eos_ids,
                    solo_session,
                    mtp_depth,
                    &gen_cmd,
                    &cancel,
                    &mut out,
                );
                last_active[solo_session] = Instant::now();
            }
            "BGEN" => {
                let Some(slot_str) = parts.next() else {
                    emit!(out, "ERR BGEN: missing slot");
                    continue;
                };
                let Ok(slot) = slot_str.parse::<usize>() else {
                    emit!(out, "ERR BGEN: invalid slot {slot_str}");
                    continue;
                };
                if slot >= n_slots {
                    emit!(out, "ERR BGEN: slot {slot} out of range");
                    continue;
                }
                if slots[slot].is_some() {
                    emit!(out, "ERR BGEN: slot {slot} busy");
                    continue;
                }
                let rest: Vec<&str> = parts.collect();
                let synthetic_gen = format!("GEN {}", rest.join(" "));
                let Ok(gen_cmd) = parse_gen_line(&synthetic_gen) else {
                    emit!(out, "ERR BGEN: malformed command");
                    continue;
                };
                let slot_cap = eng.session_cap_limit(slot);
                let plen = gen_cmd.prompt_ids.len();
                if plen == 0 || plen >= slot_cap {
                    emit!(out, "DONE 0 {plen} 0.0 0.0 length 0 0 0");
                    emit!(out, "BADM {slot} 0");
                    continue;
                }

                input.stop.store(false, Ordering::SeqCst);
                last_active[slot] = Instant::now();
                eng.activate(slot);
                let reuse = match eng.prepare_prefix(slot, &gen_cmd.prompt_ids, gen_cmd.use_cache) {
                    Ok(r) => r,
                    Err(e) => {
                        emit!(out, "ERR BGEN: {e}");
                        continue;
                    }
                };
                let tail = &gen_cmd.prompt_ids[reuse..];

                let t_pp = Instant::now();
                let prefill_ok = eng.prefill(tail, |done, total| {
                    let ms = t_pp.elapsed().as_secs_f64() * 1000.0;
                    let _ = write_pp_line(&mut out, done as i64, total as i64, ms);
                    !input.stop.load(Ordering::SeqCst)
                });
                let prompt_ms = t_pp.elapsed().as_secs_f64() * 1000.0;

                match prefill_ok {
                    Err(e) => {
                        emit!(out, "ERR BGEN: prefill failed: {e}");
                        continue;
                    }
                    Ok(false) => {
                        emit!(out, "DONE 0 {plen} {prompt_ms:.1} 0.0 cancel 0 0 {reuse}");
                        emit!(out, "BADM {slot} 0");
                        continue;
                    }
                    Ok(true) => {}
                }

                if gen_cmd.use_cache {
                    let _ = eng.save_gdp_snapshot(slot);
                }

                let samp = samp_from_cmd(&gen_cmd);
                let mut rng = Mt19937_64::new(gen_cmd.seed);
                let mut hist = gen_cmd.prompt_ids.clone();
                let needs_logits = gen_cmd.needs_logits();
                let first_res = if !needs_logits || samp.is_greedy() {
                    eng.greedy_argmax()
                } else {
                    eng.host_logits()
                        .map(|l| sample_from_logits(l, &samp, &hist, &mut rng))
                };
                let first_tok = match first_res {
                    Ok(t) => t,
                    Err(e) => {
                        emit!(out, "ERR BGEN: sample failed: {e}");
                        continue;
                    }
                };

                let max_new = gen_cmd.max_new.max(0) as usize;
                if max_new == 0 {
                    emit!(out, "DONE 0 {plen} {prompt_ms:.1} 0.0 length 0 0 {reuse}");
                    emit!(out, "BADM {slot} 0");
                    continue;
                }

                emit!(out, "T {first_tok}");
                hist.push(first_tok);
                let hit_eos = !gen_cmd.ignore_eos && eos_ids.contains(&first_tok);
                if hit_eos || max_new <= 1 || eng.session_pos(slot) + 1 >= slot_cap {
                    let fin = if hit_eos { "stop" } else { "length" };
                    emit!(out, "DONE 1 {plen} {prompt_ms:.1} 0.0 {fin} 0 0 {reuse}");
                    emit!(out, "BADM {slot} 0");
                    continue;
                }

                emit!(out, "DONE 1 {plen} {prompt_ms:.1} 0.0 length 0 0 {reuse}");
                emit!(out, "BADM {slot} 1");
                slots[slot] = Some(BatchSlot {
                    hist,
                    last_tok: first_tok,
                    samp,
                    needs_logits,
                    rng,
                    ignore_eos: gen_cmd.ignore_eos,
                    use_cache: gen_cmd.use_cache,
                    max_new,
                    emitted: 1,
                    accepted: 0,
                    offered: 0,
                    cancelled: false,
                    t_dec: Instant::now(),
                });
            }
            other => {
                emit!(out, "ERR unknown command: {other}");
            }
        }
    }
}

// ============================================================================
// One-shot CLI mode (supports optional --mtp-gguf + --spec N)
// ============================================================================

fn run_oneshot(cfg: &NemochonkCli, eng: &mut NemochonkEngine, eos_ids: &[i32]) -> i32 {
    let tok_opt = if cfg.prompt.is_some() {
        match talus_text::Tokenizer::from_gguf(&cfg.model) {
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("talus-nemochonk: failed to load GGUF tokenizer: {e}");
                return 1;
            }
        }
    } else {
        None
    };

    let prompt_ids: Vec<i32> = if let Some(ref ptext) = cfg.prompt {
        let tok = tok_opt.as_ref().unwrap();
        let effort = match cfg.reasoning_effort.trim() {
            "low" | "high" | "max" => cfg.reasoning_effort.trim(),
            _ => "low",
        };
        let rendered = format!(
            "<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS][INST]{ptext}[/INST]"
        );
        tok.encode(&rendered, true)
            .into_iter()
            .map(|id| id as i32)
            .collect()
    } else if let Some(ref spec) = cfg.tokens {
        match parse_ids_arg(spec) {
            Ok(v) if !v.is_empty() => v,
            Ok(_) => {
                eprintln!("talus-nemochonk: empty --tokens");
                return 1;
            }
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        }
    } else {
        eprintln!("talus-nemochonk: pass --serve, --prompt TEXT, or --tokens IDS");
        return 2;
    };

    if let Err(e) = eng.reset() {
        eprintln!("talus-nemochonk: reset failed: {e}");
        return 1;
    }

    let t_pp = Instant::now();
    if let Err(e) = eng.prefill(&prompt_ids, |_, _| true) {
        eprintln!("talus-nemochonk: prefill failed: {e}");
        return 1;
    }
    let pp_ms = t_pp.elapsed().as_secs_f64() * 1000.0;

    let t_dec = Instant::now();
    let mut gen_ids = Vec::with_capacity(cfg.max_new);
    let mut detok = tok_opt
        .as_ref()
        .map(|t| talus_text::Detokenizer::new(t, false));
    let mut stdout = io::stdout();
    let mut accepted = 0usize;
    let mut offered = 0usize;

    let mut emit_tok = |gen_ids: &mut Vec<i32>, tok: i32| {
        gen_ids.push(tok);
        if let Some(ref mut d) = detok {
            let piece = d.push(tok as u32);
            if !piece.is_empty() {
                let _ = write!(stdout, "{piece}");
                let _ = stdout.flush();
            }
        }
    };

    let first = match eng.greedy_argmax() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("talus-nemochonk: argmax failed: {e}");
            return 1;
        }
    };

    if cfg.max_new > 0 {
        emit_tok(&mut gen_ids, first);
        let mut seed = first;
        let use_mtp = eng.has_mtp() && cfg.mtp_depth > 0;
        while gen_ids.len() < cfg.max_new
            && !eos_ids.contains(&seed)
            && eng.pos() + 1 < eng.max_context()
        {
            if use_mtp {
                let room_ctx = eng.max_context().saturating_sub(eng.pos() + 1);
                let room_gen = cfg.max_new.saturating_sub(gen_ids.len());
                let d = cfg.mtp_depth.min(room_ctx).min(room_gen.saturating_sub(1));
                if d > 0 {
                    let drafts = match eng.mtp_draft_batch(&[0], &[seed], d) {
                        Ok(mut v) => v.remove(0),
                        Err(e) => {
                            eprintln!("talus-nemochonk: mtp_draft failed: {e}");
                            return 1;
                        }
                    };
                    let mut win = Vec::with_capacity(1 + drafts.len());
                    win.push(seed);
                    win.extend_from_slice(&drafts);
                    if let Err(e) = eng.verify_windows_batch(&[0], &[&win]) {
                        eprintln!("talus-nemochonk: verify failed: {e}");
                        return 1;
                    }
                    let argmaxes = match eng.greedy_argmax_batch(win.len()) {
                        Ok(v) => v,
                        Err(e) => {
                            eprintln!("talus-nemochonk: argmax failed: {e}");
                            return 1;
                        }
                    };
                    let mut acc = 0usize;
                    while acc < drafts.len() && argmaxes[acc] == drafts[acc] {
                        acc += 1;
                    }
                    let bonus = argmaxes[acc];
                    offered += drafts.len();
                    accepted += acc;
                    if let Err(e) = eng.commit_verify_batch(&[0], &[&win], &[acc + 1]) {
                        eprintln!("talus-nemochonk: commit failed: {e}");
                        return 1;
                    }
                    let mut done = false;
                    for &tok in drafts[..acc].iter().chain(std::iter::once(&bonus)) {
                        emit_tok(&mut gen_ids, tok);
                        seed = tok;
                        if eos_ids.contains(&tok) || gen_ids.len() >= cfg.max_new {
                            done = true;
                            break;
                        }
                    }
                    if done {
                        break;
                    }
                    continue;
                }
            }
            if let Err(e) = eng.step(seed) {
                eprintln!("talus-nemochonk: step failed: {e}");
                return 1;
            }
            let nx = match eng.greedy_argmax() {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("talus-nemochonk: argmax failed: {e}");
                    return 1;
                }
            };
            emit_tok(&mut gen_ids, nx);
            seed = nx;
        }
    }

    if let Some(ref mut d) = detok {
        let tail = d.finish();
        if !tail.is_empty() {
            let _ = write!(stdout, "{tail}");
        }
        let _ = writeln!(stdout);
        let _ = stdout.flush();
    } else {
        print!("gen:");
        for &id in &gen_ids {
            print!(" {id}");
        }
        println!();
    }

    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let pp_tps = if pp_ms > 0.0 {
        (prompt_ids.len() as f64) * 1000.0 / pp_ms
    } else {
        0.0
    };
    let dec_tps = if dec_ms > 0.0 {
        (gen_ids.len() as f64) * 1000.0 / dec_ms
    } else {
        0.0
    };
    let mtp_str = if offered > 0 {
        format!(
            ", mtp {accepted}/{offered} ({:.1}%)",
            100.0 * accepted as f64 / offered as f64
        )
    } else {
        String::new()
    };
    eprintln!(
        "talus-nemochonk: prompt {} tok in {:.1} ms ({:.1} tok/s), decode {} tok in {:.1} ms ({:.2} tok/s){mtp_str}",
        prompt_ids.len(),
        pp_ms,
        pp_tps,
        gen_ids.len(),
        dec_ms,
        dec_tps,
    );
    0
}

pub fn run(argv: &[String]) -> i32 {
    let cfg = match parse_args(argv) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let t0 = Instant::now();
    let n_sessions = if cfg.serve && cfg.batch > 1 {
        cfg.batch + 1
    } else {
        1
    };
    let kv_grow = cfg.kv_grow.unwrap_or(cfg.serve && cfg.batch > 1);
    let opt = NemochonkOptions {
        max_context: cfg.max_context,
        max_chunk: cfg.max_chunk,
        n_sessions,
        kv_pool_tokens: cfg.kv_pool_tokens,
        kv_grow,
        kv_idle_evict_s: cfg.kv_idle_evict_s,
        mtp_gguf: cfg.mtp_gguf.clone(),
        kernels_lib: None,
    };
    let mut eng = match NemochonkEngine::load(Path::new(&cfg.model), &opt) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("talus-nemochonk: {e}");
            return 1;
        }
    };
    let load_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "talus-nemochonk: loaded {} ({} layers = {} GDP + {} MQA, ctx={}, slot_cap={}, batch_slots={}, kv_grow={}, evict={}s, boot_kv={:.1} MiB, mtp={} d={} batch_mtp={}) in {:.2} s",
        cfg.model.display(),
        eng.hp().n_layer,
        eng.hp().n_gdp_layers(),
        eng.hp().n_mqa_layers(),
        eng.max_context(),
        eng.session_cap_limit(0),
        cfg.batch,
        kv_grow,
        cfg.kv_idle_evict_s,
        eng.kv_bytes() as f64 / (1024.0 * 1024.0),
        eng.has_mtp(),
        cfg.mtp_depth,
        cfg.batch_mtp,
        load_s,
    );

    let eos_ids = if cfg.eos_ids.is_empty() {
        vec![eng.hp().eos as i32]
    } else {
        cfg.eos_ids.clone()
    };

    if cfg.serve {
        if cfg.batch > 1 {
            serve_batched(
                &mut eng,
                &eos_ids,
                cfg.batch,
                cfg.mtp_depth,
                cfg.batch_mtp,
                load_s,
            )
        } else {
            let mut backend = NemochonkBackend {
                eng,
                eos_ids,
                mtp_depth: cfg.mtp_depth,
            };
            serve_stdio(&mut backend)
        }
    } else {
        run_oneshot(&cfg, &mut eng, &eos_ids)
    }
}
