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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use talus_core_api::Result;
use talus_sched::{
    write_badm_line, write_bdone_line, write_bevict_line, write_bp_err_line, write_bpadmit_line,
    write_bpdone_line, write_bpp_line, write_bpresume_line, write_bpt_line, write_bt_line,
    write_done_line, write_evict_reply, write_mem_line, write_pool_line, write_pp_line,
    write_resume_line, write_slot_err_line, write_token_line, BatchPrefillDoneStats, DoneStats,
    FinishReason, InputQueue,
};
use talus_spec::adraft::DraftLen;
use talus_spec::pause::AdaptivePausePolicy;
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
macro_rules! emit {
    ($out:expr, $($t:expr),*) => {{
        let _ = writeln!($out, $($t),*);
        let _ = $out.flush();
    }};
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

/// Returns the `KV pool full` message when an engine error carries it directly
/// (stripping `CoreError::InvalidArgument`'s Display prefix so `talus-server`
/// matches `POOL_FULL_PREFIX`).
fn pool_full_reason(e: &talus_core_api::CoreError) -> Option<&str> {
    match e {
        talus_core_api::CoreError::InvalidArgument { reason }
            if reason.starts_with("KV pool full") =>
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
    write_mem_line(
        out,
        &[
            ("weights", f.weights as u64),
            ("mtp", f.mtp as u64),
            ("packed", f.packed as u64),
            ("scratch", f.scratch as u64),
            ("slots", engine.kv_slots_bytes() as u64),
            ("gtt_mib", rss_kib / 1024),
            ("anon_mib", anon_kib / 1024),
            ("file_bytes", file_kib * 1024),
        ],
    )
}

fn emit_mem_report(engine: &mut Gemma4Engine, out: &mut (impl Write + ?Sized)) {
    let _ = emit_mem_only(engine, out);
    let kv_mib = engine.kv_primary_bytes() as u64 / 1048576;
    if std::env::var_os("TALUS_GEMMA4_MEMDEBUG").is_some() {
        eprintln!(
            "gemma4-memdebug MEM slots={} primary_mib={} total={}",
            engine.kv_slots_bytes(),
            kv_mib,
            engine.kv_bytes()
        );
    }
    let (cells, free, main, slots) = engine.kv_pool_figures();
    let _ = write_pool_line(out, cells, free, main, &slots, kv_mib);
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

    let mut grammar_ctx: Option<GrammarCtx> = None;

    let out = io::stdout();
    let mut out = out.lock();
    emit!(
        out,
        "INFO engine=talus model=gemma4 vocab={v_len} chunk={chunk} kv={} kv_fmt={} kv_pool_mib={} grammar=json_schema load_s=0.0",
        engine.kv_bytes(),
        engine.kv_format_name(),
        engine.kv_bytes() as u64 / 1048576
    );
    emit!(out, "READY {ctx} stop");
    emit_mem_report(engine, &mut out);
    // The tower's footprint belongs on the wire from boot, before any picture.
    if let Some(v) = engine.vision() {
        emit!(out, "{}", v.vrow_line());
    }

    let input = Arc::new(InputQueue::new());
    input.attach_stdin();

    while let Some((line, frame)) = input.next_line() {
        let trimmed = line.trim().to_owned();
        if trimmed.is_empty() {
            continue;
        }
        // A KV pool that grew during the previous request re-prices the
        // footprint's KV bucket (the boot INFO snapshot is stale by then).
        if engine.take_mem_dirty() {
            emit_mem_report(engine, &mut out);
        }
        let mut it = trimmed.split_whitespace();
        match it.next().unwrap_or("") {
            "QUIT" => break,
            "CLEAR" | "RESET" => {
                engine.reset();
                engine.clear_conv_cache();
                cached.clear();
                emit!(out, "CLEAR");
                continue;
            }
            "SAVE" => {
                let path_s = trimmed.strip_prefix("SAVE").unwrap_or("").trim();
                if path_s.is_empty() {
                    emit!(
                        out,
                        "{}",
                        talus_state::format_serr_line(
                            talus_state::SessionError::Invalid,
                            false,
                            "missing path"
                        )
                    );
                } else {
                    let t0 = std::time::Instant::now();
                    let cur_s = engine.cur_session();
                    match engine.save_session_to_file(cur_s, &cached, std::path::Path::new(path_s))
                    {
                        Ok((n_tok, bytes)) => {
                            let ms = t0.elapsed().as_secs_f64() * 1000.0;
                            emit!(
                                out,
                                "{}",
                                talus_state::format_saved_line(n_tok, bytes as u64, ms)
                            );
                        }
                        Err(e) => emit!(
                            out,
                            "{}",
                            talus_state::format_serr_line(
                                talus_state::SessionError::Io,
                                false,
                                &e.to_string()
                            )
                        ),
                    }
                }
                continue;
            }
            "RESTORE" => {
                let path_s = trimmed.strip_prefix("RESTORE").unwrap_or("").trim();
                if path_s.is_empty() {
                    emit!(
                        out,
                        "{}",
                        talus_state::format_serr_line(
                            talus_state::SessionError::Invalid,
                            false,
                            "missing path"
                        )
                    );
                } else {
                    let t0 = std::time::Instant::now();
                    let cur_s = engine.cur_session();
                    match engine.restore_session_from_file(cur_s, std::path::Path::new(path_s)) {
                        Ok((toks, bytes)) => {
                            let n_tok = toks.len();
                            cached = toks;
                            let ms = t0.elapsed().as_secs_f64() * 1000.0;
                            emit_mem_report(engine, &mut out);
                            emit!(
                                out,
                                "{}",
                                talus_state::format_restored_line(n_tok, bytes as u64, ms)
                            );
                        }
                        Err(e) => emit!(
                            out,
                            "{}",
                            talus_state::format_serr_line(
                                talus_state::SessionError::Invalid,
                                false,
                                &e.to_string()
                            )
                        ),
                    }
                }
                continue;
            }
            // P27: geometry handshake for the server's own predictor — align
            // and the soft-token budget (the v1 tower runs one fixed budget).
            "VGEOM" => {
                match engine.vision() {
                    Some(v) => emit!(
                        out,
                        "VGEOM {} {} {}",
                        super::vision::ALIGN,
                        v.soft_tokens(),
                        v.soft_tokens()
                    ),
                    None => emit!(out, "ERR VGEOM: this engine has no native tower"),
                }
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
        // P27: the GENI vision keys and the `@raw` marker (the ids follow it).
        let mut img_keys: Option<String> = None;
        let mut img_bytes: Option<String> = None;
        let mut img_px: Option<String> = None;
        let mut json_schema: Option<String> = None;
        for tok in it.by_ref() {
            if tok == "@raw" {
                continue; // the comma-list ids follow
            }
            if let Some((k, v)) = tok.split_once('=') {
                match k {
                    "temperature" => samp.temp = v.parse().unwrap_or(samp.temp),
                    "top_p" => samp.top_p = v.parse().unwrap_or(samp.top_p),
                    "top_k" => samp.top_k = v.parse().unwrap_or(samp.top_k),
                    "max_thinking_tokens" => think_budget = v.parse().unwrap_or(-1),
                    "img_keys" => img_keys = Some(v.to_owned()),
                    "img_bytes" => img_bytes = Some(v.to_owned()),
                    "img_px" => img_px = Some(v.to_owned()),
                    "json_schema" => json_schema = Some(talus_sched::gen_value_decode(v)),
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
            // P27: split the @raw frame, encode through the tower's row cache,
            // and arm the prefill injector.
            let (Some(ks), Some(bs)) = (img_keys.as_deref(), img_bytes.as_deref()) else {
                emit!(out, "SERR vision 0 GENI without img_keys/img_bytes");
                continue;
            };
            if let Err(e) = admit_vision(engine, ks, bs, img_px.as_deref(), frame, &prompt) {
                emit!(out, "SERR vision 0 {e}");
                continue;
            }
            // The tower cost of this request, spoken at intake (the server
            // sums legs and reports it as vision_ms / vision_prep_ms).
            if let Some((prep, tower)) = engine.vision().map(|v| v.last_phase_ms()) {
                if tower >= 0.0 {
                    emit!(out, "VMS -1 {:.1} {:.1}", prep + tower, prep);
                }
            }
        }

        let matcher = match GrammarCtx::compile_lazy(
            &mut grammar_ctx,
            engine.model_path(),
            v_len,
            eos_ids,
            json_schema.as_deref(),
        ) {
            Ok(m) => m,
            Err(e) => {
                engine.clear_vision();
                emit!(out, "ERR {e}");
                continue;
            }
        };

        let r = run_gen_leg(
            engine,
            &mut out,
            input.cancel_token().as_atomic(),
            eos_ids,
            cap,
            v_len,
            &mut rng,
            samp,
            think_budget,
            max_new,
            &prompt,
            &mut cached,
            chunk,
            matcher,
        );
        engine.clear_vision(); // prefill ran (or failed); decode never re-arms
        r?;
    }
    Ok(())
}

/// P27: the GENI/BGENI vision admission — splits the request's `@raw` frame by
/// `img_bytes`, encodes each picture through the tower's row cache (validating
/// the server's `img_px` predictions against the tower's actual grids), checks
/// the server-expanded prompt (`IMG_SOFT` count == summed rows), and arms the
/// engine's prefill injector.  Returns the (prep_ms, tower_ms) phase split of
/// the last encode for the VMS line.
fn admit_vision(
    engine: &mut Gemma4Engine,
    keys: &str,
    lens: &str,
    px: Option<&str>,
    frame: Option<Vec<u8>>,
    prompt: &[i32],
) -> std::result::Result<(f64, f64), String> {
    let Some(frame) = frame else {
        return Err("a GENI request without its @raw frame".to_string());
    };
    let pics = {
        let Some(vision) = engine.vision_mut() else {
            return Err("this engine has no native tower (no mmproj loaded)".to_string());
        };
        vision.plan(keys, lens, px, &frame)?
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
    engine.set_vision(super::vision::spans(pics));
    Ok(engine
        .vision()
        .map(|v| v.last_phase_ms())
        .unwrap_or((-1.0, -1.0)))
}

/// One complete GEN leg: prefix-KV continuation prefill (with `PP` progress),
/// the greedy-MTP / exact-ssamp decode loop (`T` per token) and the closing
/// thirteen-field `DONE`.  Pure extraction of the solo serve-loop body — both
/// the single-session [`serve`] path and the batched serves' dedicated solo
/// session (logprob requests ride solo) run their legs through here, so the
/// two can never drift.
#[allow(clippy::too_many_arguments)]
fn run_gen_leg(
    engine: &mut Gemma4Engine,
    out: &mut (impl Write + ?Sized),
    stop: &AtomicBool,
    eos_ids: &[i32],
    cap: f32,
    v_len: usize,
    rng: &mut Mt19937_64,
    samp: SampCfg,
    think_budget: i64,
    max_new: i64,
    prompt: &[i32],
    cached: &mut Vec<i32>,
    chunk: usize,
    mut matcher: Option<Matcher>,
) -> Result<()> {
    let t0 = std::time::Instant::now();
    let row_cap = engine.session_row_cap(engine.cur_session());
    if prompt.len() > row_cap {
        emit!(
            out,
            "ERR KV pool full: prompt ({} tokens) exceeds session cap ({row_cap}); increase --kv-pool-tokens or --max-context",
            prompt.len()
        );
        return Ok(());
    }
    let reuse = prompt
        .iter()
        .zip(cached.iter())
        .take_while(|(a, b)| a == b)
        .count();
    // Telemetry: the server prices `cache_n` off this line (and progress off
    // it), so a warm leg reports its reused prefix instead of looking cold.
    // The CONT=0 kill switch below resets and re-prefills everything, so the
    // reported reuse follows the same gate (zero when continuation is off).
    let cont_on = cont_enabled();
    let _ = write_resume_line(out, if cont_on { reuse } else { 0 });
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
        let start = if cont && engine.try_truncate_to(start) {
            cached.truncate(start);
            start
        } else {
            // Either kill switch off, or an SWA ring wrapped past the safe rewind window:
            // fall back to clean full re-prefill rather than reading evicted ring rows.
            engine.reset();
            cached.clear();
            0
        };
        let tail: Vec<i32> = prompt[start..].to_vec();
        let mut done = 0usize;
        while done < tail.len() {
            // Up to `chunk` per forward (clamped ≤ the runtime ring cap in
            // engine `new`): ragged-K matrices serve large counts via
            // column-chunked mmvq in `project` (P3).
            let take = chunk.min(tail.len() - done);
            if let Err(e) = engine.prefill_chunk(&tail[done..done + take]) {
                if let Some(reason) = pool_full_reason(&e) {
                    emit!(out, "ERR {reason}");
                } else {
                    emit!(out, "SERR pp {done} {e}");
                }
                pp_ok = false;
                break;
            }
            done += take;
            let ms = t0.elapsed().as_secs_f64().max(1e-3) * 1e3;
            let _ = write_pp_line(out, done as i64, prompt.len() as i64, ms);
            if stop.swap(false, Ordering::SeqCst) {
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
        let spec = engine.mtp_ready() && matcher.is_none() && (greedy_spec || ssamp_on);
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
        let mut pool_timer = talus_sched::PoolReportTimer::seeded(
            engine.n_seen_total(),
            std::time::Duration::from_millis(200),
        );
        while gen < max_new {
            if stop.swap(false, Ordering::SeqCst) {
                finish = "cancel";
                break;
            }
            let next = match think.take_forced() {
                Some(id) => id,
                None => match pending.take() {
                    Some(id) => id,
                    None => {
                        match sample_or_grammar(&logits, &samp, cached, rng, matcher.as_ref()) {
                            Some(id) => id,
                            None => {
                                finish = "stop";
                                break;
                            }
                        }
                    }
                },
            };
            if eos_ids.contains(&next) {
                finish = FinishReason::Stop.as_str();
                break;
            }
            if let Some(ref mut m) = matcher {
                m.advance(next as u32);
            }
            think.observe(next);
            cached.push(next);
            gen += 1;
            let _ = write_token_line(out, next);
            let n_now = engine.n_seen_total();
            if pool_timer.should_emit(engine.take_mem_dirty(), n_now) {
                emit_mem_report(engine, out);
                pool_timer.mark_emitted(n_now);
            }
            if gen >= max_new {
                break;
            }
            let room = engine
                .session_row_cap(engine.cur_session())
                .saturating_sub(engine.n_seen());
            if room == 0 {
                finish = "length";
                break;
            }
            let d = if spec && !(adapt && pause.is_paused()) {
                (dlen.choose().max(0) as usize).min(room - 1)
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
                    let t = ssamp::draft_from(qs.last().unwrap(), rng);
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
                    cached,
                    &mut dist_scratch,
                    rng,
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
                let _ = write_token_line(out, drafts[i]);
            }
            let n_now = engine.n_seen_total();
            if pool_timer.should_emit(engine.take_mem_dirty(), n_now) {
                emit_mem_report(engine, out);
                pool_timer.mark_emitted(n_now);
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
                finish = FinishReason::Stop.as_str();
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
        finish = if pp_ok {
            FinishReason::Stop.as_str()
        } else {
            FinishReason::Error.as_str()
        };
    }
    let decode_ms = d0.elapsed().as_secs_f64() * 1e3;
    let done_reuse = if cont_on { reuse } else { 0 };
    let _ = write_done_line(
        out,
        &DoneStats {
            produced: gen,
            prompt_tokens: prompt.len(),
            prompt_ms,
            decode_ms,
            finish,
            accepted: 0,
            offered: 0,
            reuse: done_reuse,
            fresh: prompt.len().saturating_sub(done_reuse) as i64,
        },
    );
    Ok(())
}

/// P25: one conversation riding a server batch slot (`--batch N` slot mode).
/// The engine session index equals the slot id (sessions are created in slot
/// order at boot), and `ids` holds exactly what the session's KV has committed
/// — the solo loop's state invariant, per slot.
struct BatchSlot {
    session: usize,
    ids: Vec<i32>,
    samp: SampCfg,
    think: ThinkTracker,
    max_new: i64,
    /// Tokens emitted so far, the admission token included (the `BDONE` count).
    emitted: usize,
    finish: &'static str,
    /// Capped logits of the position after the last committed token; `None`
    /// until the first decode step runs (the admission token is not decoded
    /// yet).
    logits: Option<Vec<f32>>,
    /// P25b: the next token to emit (set by the priming plain window); an MTP
    /// round consumes it as its chain seed.
    pending: Option<i32>,
    /// P25b: whether `pending` was already emitted on the wire — a priming
    /// window's sample is (emitted, pushed) before becoming pending, while an
    /// MTP round's correction token has not been emitted yet.  The seed emit
    /// path must skip the former or it duplicates a token.
    seed_emitted: bool,
    /// P25b: the slot has taken part in an MTP round — the scheduler keeps it
    /// in MTP mode across rounds even while `pending` is momentarily None.
    in_mtp: bool,
    cancelled: bool,
    t_dec: std::time::Instant,
    matcher: Option<Matcher>,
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

/// P25: admits one `BGEN` into its slot — the prompt read runs inline on the
/// control lines (`PP` progress), then the admission token goes out as `T`,
/// the figures as `DONE`, and `BADM {slot} 1` says the slot decodes on (its
/// tokens follow on the slot's own `BT`/`BDONE` wires).  Returns `false` when
/// the leg ended during admission (`BADM {slot} 0`: no `BDONE` will come —
/// the server settles the hold itself) or the read failed.
#[allow(clippy::too_many_arguments)]
fn admit_batch_slot(
    engine: &mut Gemma4Engine,
    out: &mut (impl Write + ?Sized),
    slot: usize,
    rt: &mut BatchSlot,
    prompt: &[i32],
    max_new: i64,
    stop: &AtomicBool,
    input: &InputQueue,
    eos_ids: &[i32],
    cap: f32,
    rng: &mut Mt19937_64,
    chunk: usize,
) -> bool {
    engine.activate(rt.session);
    let row_cap = engine.session_row_cap(rt.session);
    if prompt.len() > row_cap {
        emit!(
            out,
            "ERR KV pool full: slot {slot} prompt ({} tokens) exceeds session cap ({row_cap}); increase --kv-pool-tokens or TALUS_GEMMA4_SLOT_CTX",
            prompt.len()
        );
        return false;
    }
    let t0 = std::time::Instant::now();
    // Per-slot prefix continuation (the solo leg's P22 rule): roll this
    // session back to the longest common prefix with what it already holds
    // and prefill only the tail.  A fresh slot degenerates to reset.
    let reuse = prompt
        .iter()
        .zip(rt.ids.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let full_skip = reuse == prompt.len() && rt.ids.len() == prompt.len();
    let mut cancelled = false;
    if !full_skip {
        let cont = cont_enabled();
        let start = if !cont {
            0
        } else if reuse >= prompt.len() {
            prompt.len() - 1
        } else {
            reuse
        };
        let start = if cont && engine.try_truncate_to(start) {
            rt.ids.truncate(start);
            start
        } else {
            engine.reset();
            rt.ids.clear();
            0
        };
        let tail = &prompt[start..];
        let mut done = 0usize;
        while done < tail.len() {
            let take = chunk.min(tail.len() - done);
            if let Err(e) = engine.prefill_chunk(&tail[done..done + take]) {
                if let Some(reason) = pool_full_reason(&e) {
                    emit!(out, "ERR {reason}");
                } else {
                    emit!(out, "ERR pp {e}");
                }
                return false;
            }
            done += take;
            let ms = t0.elapsed().as_secs_f64().max(1e-3) * 1e3;
            let _ = write_pp_line(out, done as i64, prompt.len() as i64, ms);
            if stop.swap(false, Ordering::SeqCst) || input.take_slot_cancel(slot) {
                cancelled = true;
                break;
            }
        }
        rt.ids.extend_from_slice(&tail[..done]);
    }
    let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
    let n_read = rt.ids.len();
    if std::env::var_os("TALUS_GEMMA4_BATCH_LOG").is_some() {
        let cont = cont_enabled();
        eprintln!(
            "gemma4 batch: slot {slot} admit prompt={} reuse={reuse} read={n_read} cont={cont} prompt_ms={prompt_ms:.0}",
            prompt.len()
        );
    }
    let bgen_stats = |produced: i64, reason: FinishReason| DoneStats {
        produced,
        prompt_tokens: prompt.len(),
        prompt_ms,
        decode_ms: 0.0,
        finish: reason.as_str(),
        accepted: 0,
        offered: 0,
        reuse,
        fresh: prompt.len().saturating_sub(reuse) as i64,
    };
    if cancelled {
        let _ = write_done_line(out, &bgen_stats(0, FinishReason::Cancel));
        let _ = write_badm_line(out, slot, false);
        return false;
    }
    // Admission token: sample the prefill's last-row logits under the
    // request's full transforms (the solo loop's first iteration).
    let mut logits = engine.last_logits();
    serve_softcap(&mut logits, cap);
    let Some(next) = sample_or_grammar(&logits, &rt.samp, &rt.ids, rng, rt.matcher.as_ref()) else {
        rt.finish = FinishReason::Stop.as_str();
        let _ = write_done_line(out, &bgen_stats(0, FinishReason::Stop));
        let _ = write_badm_line(out, slot, false);
        return false;
    };
    if std::env::var_os("TALUS_GEMMA4_BATCH_LOG").is_some() {
        eprintln!(
            "gemma4 batch: slot {slot} admission tok={next} eos={} max_new={max_new}",
            eos_ids.contains(&next)
        );
    }
    if eos_ids.contains(&next) || max_new <= 0 {
        let reason = if max_new <= 0 {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };
        rt.finish = reason.as_str();
        let _ = write_done_line(out, &bgen_stats(0, reason));
        let _ = write_badm_line(out, slot, false);
        return false;
    }
    if let Some(ref mut m) = rt.matcher {
        m.advance(next as u32);
    }
    rt.think.observe(next);
    rt.ids.push(next);
    rt.emitted = 1;
    if std::env::var_os("TALUS_GEMMA4_BATCH_LOG").is_some() {
        eprintln!("gemma4 batch: slot {slot} wire: T/DONE/BADM cont=1 tok={next}");
    }
    let _ = write_token_line(out, next);
    let _ = write_done_line(out, &bgen_stats(1, FinishReason::Stop));
    let _ = write_badm_line(out, slot, true);
    rt.t_dec = std::time::Instant::now();
    true
}

/// P25: one plain decode step of a slot — advance a position (decoding the
/// last committed token when its logits are not cached yet), sample, emit
/// `BT`, and end the leg (`BDONE`) on EOS / budget / cancel.  Returns `false`
/// when the slot finished.  Plain sequential sampling is the reference law:
/// batched MTP windows land on top of this scheduler in P25b.
#[allow(clippy::too_many_arguments)]
fn step_batch_slot(
    engine: &mut Gemma4Engine,
    out: &mut (impl Write + ?Sized),
    slot: usize,
    rt: &mut BatchSlot,
    eos_ids: &[i32],
    cap: f32,
    rng: &mut Mt19937_64,
) -> bool {
    engine.activate(rt.session);
    let outcome = if rt.cancelled {
        Ok(Some(FinishReason::Cancel))
    } else {
        step_inner(engine, out, slot, rt, eos_ids, cap, rng)
    };
    match outcome {
        Ok(None) => true, // still decoding
        Ok(Some(finish)) => {
            rt.finish = finish.as_str();
            let decode_ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
            let _ = write_bdone_line(out, slot, rt.emitted, finish, decode_ms, None);
            false
        }
        Err(e) => {
            // A step failure must not take the process down: close the leg
            // with a BDONE so the slot frees (the server sees finish=error).
            eprintln!("gemma4 serve: slot {slot} step failed: {e}");
            rt.finish = FinishReason::Error.as_str();
            let decode_ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
            let _ = write_bdone_line(out, slot, rt.emitted, FinishReason::Error, decode_ms, None);
            false
        }
    }
}

/// The body of [`step_batch_slot`]: `Ok(None)` = still decoding, `Some(f)` =
/// finished with reason `f`, `Err(())` = engine error (leg closed as
/// "error" by the caller's BDONE path — reported here).
#[allow(clippy::too_many_arguments)]
fn step_inner(
    engine: &mut Gemma4Engine,
    out: &mut (impl Write + ?Sized),
    slot: usize,
    rt: &mut BatchSlot,
    eos_ids: &[i32],
    cap: f32,
    rng: &mut Mt19937_64,
) -> Result<Option<FinishReason>> {
    if rt.logits.is_none() {
        // The admission token was emitted but not yet decoded: its position's
        // logits come first.
        if engine.session_n_seen(rt.session) >= engine.session_row_cap(rt.session) {
            return Ok(Some(FinishReason::Length));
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
                None => return Ok(Some(FinishReason::Stop)),
            }
        }
    };
    if eos_ids.contains(&next) {
        return Ok(Some(FinishReason::Stop));
    }
    if let Some(ref mut m) = rt.matcher {
        m.advance(next as u32);
    }
    rt.think.observe(next);
    rt.ids.push(next);
    rt.emitted += 1;
    let _ = write_bt_line(out, slot, next);
    if std::env::var_os("TALUS_GEMMA4_BATCH_LOG").is_some() && rt.emitted as i64 >= rt.max_new {
        eprintln!(
            "gemma4 batch: BTSEQ {slot} {:?}",
            &rt.ids[rt.ids.len().saturating_sub(rt.emitted)..]
        );
    }
    if rt.emitted as i64 >= rt.max_new {
        return Ok(Some(FinishReason::Length));
    }
    if engine.session_n_seen(rt.session) >= engine.session_row_cap(rt.session) {
        return Ok(Some(FinishReason::Length));
    }
    let mut l = engine.decode(next)?;
    serve_softcap(&mut l, cap);
    rt.logits = Some(l);
    Ok(None)
}

/// P28: retire a finished slot.  A cleanly-finished leg (eos/length) stashes
/// its committed token log so the next admission to this slot rolls the still-
/// resident session KV back to the common prefix instead of re-prefilling from
/// zero (the repeat-prompt TTFT win); anything else (error/cancel — KV state
/// suspect) clears the stash.  The KV arena is per-slot and fixed, so stashing
/// costs a `Vec<i32>`, never an allocation of rows.
fn retire(slots: &mut [Option<BatchSlot>], stashed: &mut [Option<Vec<i32>>], s: usize) {
    if let Some(mut rt) = slots[s].take() {
        stashed[s] =
            (rt.finish == "stop" || rt.finish == "length").then(|| std::mem::take(&mut rt.ids));
    }
}

/// P25b: one packed decode window over `actives` — every active slot's last
/// committed token rides a single multi-row forward (GEMMs shared, attention
/// and KV stores per session), then each slot samples its row and emits its
/// `BT`/`BDONE`.  Finished slots are dropped from `slots` by the caller's
/// accounting here.
#[allow(clippy::too_many_arguments)]
fn window_pass(
    engine: &mut Gemma4Engine,
    out: &mut (impl Write + ?Sized),
    slots: &mut [Option<BatchSlot>],
    stashed: &mut [Option<Vec<i32>>],
    actives: &[usize],
    eos_ids: &[i32],
    cap: f32,
    rng: &mut Mt19937_64,
    v_len: usize,
    scratch: &mut Vec<f32>,
) {
    if std::env::var_os("TALUS_GEMMA4_BATCH_LOG").is_some() {
        static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let at = T0
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64();
        eprintln!("gemma4 batch: window pass t={} at={at:.2}s", actives.len());
    }
    // The token each row conditions on: an MTP slot's unemitted correction
    // token (not yet in KV) when one is pending, else its last committed id.
    // Conditioning `ids.last()` for a mid-MTP slot would re-run a token the
    // verify window already stored and silently drop the correction.
    let mut live_slots: Vec<usize> = Vec::with_capacity(actives.len());
    for &s in actives {
        let sess = slots[s].as_ref().unwrap().session;
        if engine.session_n_seen(sess) >= engine.session_row_cap(sess) {
            if let Some(rt) = slots[s].as_mut() {
                rt.finish = FinishReason::Length.as_str();
                let ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
                let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Length, ms, None);
            }
            retire(slots, stashed, s);
        } else {
            live_slots.push(s);
        }
    }
    let actives = live_slots.as_slice();
    if actives.is_empty() {
        return;
    }
    let mut pend_corr: Vec<Option<i32>> = Vec::with_capacity(actives.len());
    let tokens: Vec<i32> = actives
        .iter()
        .map(|&s| {
            let rt = slots[s].as_ref().unwrap();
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
    let groups: Vec<(usize, usize)> = actives
        .iter()
        .enumerate()
        .map(|(b, &s)| (slots[s].as_ref().unwrap().session, b))
        .collect();
    let w0 = std::time::Instant::now();
    if let Err(e) = engine.decode_window(&tokens, &groups) {
        eprintln!("gemma4 serve: decode window failed: {e}");
        for &s in actives {
            if let Some(rt) = slots[s].as_mut() {
                rt.finish = FinishReason::Error.as_str();
                let ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
                let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Error, ms, None);
            }
        }
        for &s in actives {
            retire(slots, stashed, s);
        }
        return;
    }
    if std::env::var_os("TALUS_GEMMA4_BATCH_LOG").is_some() {
        eprintln!(
            "gemma4 batch: window done t={} ms={:.1}",
            actives.len(),
            w0.elapsed().as_secs_f64() * 1e3
        );
    }
    let logits = engine.window_logits();
    for (b, &s) in actives.iter().enumerate() {
        let Some(rt) = slots[s].as_mut() else {
            continue;
        };
        // The MTP correction token rides ahead of this pass's sample: emit it
        // first (it is the slot's next wire token), then condition on it.
        if let Some(xn) = pend_corr[b] {
            rt.think.observe(xn);
            rt.ids.push(xn);
            rt.emitted += 1;
            let _ = write_bt_line(out, s, xn);
            if rt.emitted as i64 >= rt.max_new {
                rt.finish = FinishReason::Length.as_str();
                let ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
                let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Length, ms, None);
                retire(slots, stashed, s);
                continue;
            }
        }
        scratch.clear();
        scratch.extend_from_slice(&logits[b * v_len..(b + 1) * v_len]);
        serve_softcap(scratch, cap);
        let next = match rt.think.take_forced() {
            Some(id) => id,
            None => match sample_or_grammar(scratch, &rt.samp, &rt.ids, rng, rt.matcher.as_ref()) {
                Some(id) => id,
                None => {
                    rt.finish = FinishReason::Stop.as_str();
                    let ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
                    let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Stop, ms, None);
                    retire(slots, stashed, s);
                    continue;
                }
            },
        };
        if eos_ids.contains(&next) {
            rt.finish = FinishReason::Stop.as_str();
            let ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
            let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Stop, ms, None);
            retire(slots, stashed, s);
            continue;
        }
        if let Some(ref mut m) = rt.matcher {
            m.advance(next as u32);
        }
        rt.think.observe(next);
        rt.ids.push(next);
        rt.emitted += 1;
        let _ = write_bt_line(out, s, next);
        rt.pending = Some(next);
        rt.seed_emitted = true;
        if rt.emitted as i64 >= rt.max_new {
            rt.finish = FinishReason::Length.as_str();
            let ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
            let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Length, ms, None);
            retire(slots, stashed, s);
        }
    }
}

/// P25b: one packed MTP round over `actives` — every slot's chain
/// `[seed, drafts...]` rides a single draft window + verify window, then each
/// slot judges its own prefix, commits, and emits.  All slots must be greedy
/// (exact argmax judging) and primed (`pending` set by the plain window).
fn window_pass_mtp(
    engine: &mut Gemma4Engine,
    out: &mut (impl Write + ?Sized),
    slots: &mut [Option<BatchSlot>],
    stashed: &mut [Option<Vec<i32>>],
    actives: &[usize],
    eos_ids: &[i32],
) {
    if std::env::var_os("TALUS_GEMMA4_BATCH_LOG").is_some() {
        static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let at = T0
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64();
        eprintln!("gemma4 batch: mtp round s={} at={at:.2}s", actives.len());
    }
    // 1. Resolve seeds (forced wins; else the primed pending token) and emit
    //    them — mirroring the solo loop's `T {next}` before the round.
    let mut seeds: Vec<(usize, i32)> = Vec::with_capacity(actives.len());
    let mut live: Vec<usize> = Vec::with_capacity(actives.len());
    for &s in actives {
        let Some(rt) = slots[s].as_mut() else {
            continue;
        };
        let (seed, fresh) = match rt.think.take_forced() {
            Some(id) => {
                rt.pending = None; // a forced token supersedes any stale pending
                (id, true)
            }
            None => match rt.pending.take() {
                Some(id) => {
                    // Priming-window samples were already emitted/pushed; an
                    // MTP correction token has not been.  Only the latter is
                    // a fresh wire emission.
                    let fresh = !std::mem::take(&mut rt.seed_emitted);
                    (id, fresh)
                }
                None => {
                    // Unprimed: leave the slot for a plain pass next idle turn.
                    continue;
                }
            },
        };
        rt.in_mtp = true;
        if !fresh {
            // Already on the wire (and observed/pushed by the priming pass):
            // ride it as the chain seed without re-emitting.
            seeds.push((s, seed));
            live.push(s);
            continue;
        }
        if eos_ids.contains(&seed) {
            rt.finish = FinishReason::Stop.as_str();
            let ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
            let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Stop, ms, None);
            retire(slots, stashed, s);
            continue;
        }
        rt.think.observe(seed);
        rt.ids.push(seed);
        rt.emitted += 1;
        let _ = write_bt_line(out, s, seed);
        if rt.emitted as i64 >= rt.max_new {
            rt.finish = FinishReason::Length.as_str();
            let ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
            let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Length, ms, None);
            retire(slots, stashed, s);
            continue;
        }
        if engine.session_n_seen(rt.session) >= engine.session_row_cap(rt.session) {
            rt.finish = FinishReason::Length.as_str();
            let ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
            let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Length, ms, None);
            retire(slots, stashed, s);
            continue;
        }
        seeds.push((s, seed));
        live.push(s);
    }
    if live.is_empty() {
        return;
    }
    // 2. Per-slot draft budgets and the packed draft window.
    let budgets: Vec<usize> = live
        .iter()
        .map(|&s| {
            let sess = slots[s].as_ref().unwrap().session;
            let room = engine
                .session_row_cap(sess)
                .saturating_sub(engine.session_n_seen(sess) + 1);
            engine.mtp_budget_for(sess).min(room)
        })
        .collect();
    // P25b A/B knob: clamp chains shorter than the drafter's full depth —
    // verify rows grow linearly with D while acceptance saturates.
    let dcap: usize = std::env::var("TALUS_GEMMA4_WIN_DRAFT_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    let budgets: Vec<usize> = budgets.into_iter().map(|b| b.min(dcap)).collect();
    let d_max = budgets.iter().copied().max().unwrap_or(0);
    if d_max == 0 {
        // No drafting room anywhere: fall back to a priming-style plain pass.
        return;
    }
    let seed_pairs: Vec<(usize, i32)> = live
        .iter()
        .zip(seeds.iter())
        .map(|(&s, &(_, tok))| (slots[s].as_ref().unwrap().session, tok))
        .collect();
    if std::env::var_os("TALUS_GEMMA4_BATCH_LOG").is_some() {
        eprintln!("gemma4 batch: mtp draft s={} d_max={}", live.len(), d_max);
    }
    let rd0 = std::time::Instant::now();
    let drafts = match engine.mtp_draft_window(&seed_pairs, d_max) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("gemma4 serve: draft window failed: {e}");
            for &s in &live {
                if let Some(rt) = slots[s].as_mut() {
                    rt.finish = FinishReason::Error.as_str();
                    let ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
                    let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Error, ms, None);
                }
                retire(slots, stashed, s);
            }
            return;
        }
    };
    // 3. Chains + packed verify.
    let mut chains: Vec<(usize, Vec<i32>)> = Vec::with_capacity(live.len());
    for (j, &s) in live.iter().enumerate() {
        let sess = slots[s].as_ref().unwrap().session;
        let mut chain = vec![seeds[j].1];
        chain.extend_from_slice(&drafts[j * d_max..j * d_max + budgets[j]]);
        chains.push((sess, chain));
    }
    let rd1 = std::time::Instant::now();
    let rv0 = std::time::Instant::now();
    let picks = match engine.mtp_verify_window(&chains) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("gemma4 serve: verify window failed: {e}");
            for &s in &live {
                if let Some(rt) = slots[s].as_mut() {
                    rt.finish = FinishReason::Error.as_str();
                    let ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
                    let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Error, ms, None);
                }
                retire(slots, stashed, s);
            }
            return;
        }
    };
    if std::env::var_os("TALUS_GEMMA4_BATCH_LOG").is_some() {
        for (j, &s) in live.iter().enumerate() {
            eprintln!(
                "gemma4 batch: mtp chain {j} slot {s}: seed={} drafts={:?} picks={:?}",
                chains[j].1[0],
                &chains[j].1[1..],
                {
                    let off: usize = chains[..j].iter().map(|c| c.1.len()).sum();
                    &picks[off..off + chains[j].1.len()]
                },
            );
        }
    }
    let rv1 = std::time::Instant::now();
    if std::env::var_os("TALUS_GEMMA4_BATCH_LOG").is_some() {
        eprintln!(
            "gemma4 batch: mtp timed rows={} draft_ms={:.1} verify_ms={:.1}",
            chains.iter().map(|c| c.1.len()).sum::<usize>(),
            (rd1 - rd0).as_secs_f64() * 1e3,
            (rv1 - rv0).as_secs_f64() * 1e3
        );
    }
    // 4. Judge every chain (accs first — commit needs one entry per chain),
    //    then commit, then emit.
    let mut judged: Vec<(usize, usize, i32)> = Vec::with_capacity(live.len()); // (slot, acc, xn)
    for (j, &s) in live.iter().enumerate() {
        let chain_len = chains[j].1.len();
        let d_j = chain_len - 1;
        let off: usize = chains[..j].iter().map(|c| c.1.len()).sum();
        let picks_j = &picks[off..off + chain_len];
        let mut a = 0;
        // Row r's pick predicts the token after chain[r]: draft r+1 (=
        // chains[1+r]) is confirmed by picks[r] — the solo loop's exact rule.
        while a < d_j && picks_j[a] == chains[j].1[1 + a] {
            a += 1;
        }
        // Row r's pick confirms draft r+1; at a == d_j (all drafts matched)
        // picks_j[a] is the bonus/bonus-corrected next token — same rule as
        // the solo loop's `picks[a]` (rows 0..d all exist in the window).
        let xn = picks_j[a];
        let budget = (slots[s].as_ref().unwrap().max_new
            - slots[s].as_ref().unwrap().emitted as i64)
            .max(0) as usize;
        let mut acc = a.min(budget);
        if let Some(k) = chains[j].1[1..1 + acc]
            .iter()
            .position(|&t| eos_ids.contains(&t))
        {
            acc = k;
        }
        judged.push((s, acc, xn));
    }
    if std::env::var_os("TALUS_GEMMA4_BATCH_LOG").is_some() {
        eprintln!(
            "gemma4 batch: mtp commit acc={:?}",
            judged.iter().map(|&(_, a, _)| a).collect::<Vec<_>>()
        );
    }
    if let Err(e) = engine.mtp_commit_window(&judged.iter().map(|&(_, a, _)| a).collect::<Vec<_>>())
    {
        eprintln!("gemma4 serve: commit window failed: {e}");
    }
    for &(s, acc, xn) in &judged {
        let Some(rt) = slots[s].as_mut() else {
            continue;
        };
        let j = live.iter().position(|&x| x == s).unwrap();
        for i in 0..acc {
            let tok = chains[j].1[1 + i];
            rt.think.observe(tok);
            rt.ids.push(tok);
            rt.emitted += 1;
            let _ = write_bt_line(out, s, tok);
        }
        if std::env::var_os("TALUS_GEMMA4_BATCH_LOG").is_some() {
            eprintln!(
                "gemma4 batch: BTSEQ {s} {:?}",
                &rt.ids[rt.ids.len().saturating_sub(rt.emitted)..]
            );
        }
        if eos_ids.contains(&xn) {
            // The corrected/bonus token is EOS: never emitted, the leg ends.
            rt.finish = FinishReason::Stop.as_str();
            let ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
            let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Stop, ms, None);
            retire(slots, stashed, s);
            continue;
        }
        if rt.emitted as i64 >= rt.max_new {
            rt.finish = FinishReason::Length.as_str();
            let ms = rt.t_dec.elapsed().as_secs_f64() * 1e3;
            let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Length, ms, None);
            retire(slots, stashed, s);
            continue;
        }
        rt.pending = Some(xn);
        rt.seed_emitted = false; // the correction token has not hit the wire yet
    }
}

/// P25: batched multi-conversation serve.  The server claims slots and sends
/// `BGEN <slot> …` (admission inline on the control lines), then reads each
/// slot's run from its own `BT`/`BDONE` wires; `BSTOP <slot>` cancels one leg
/// (no ack — the slot is free at its `BDONE`).  Solo `GEN` legs (logprob
/// requests are not slot-eligible) run inline on a dedicated full-geometry
/// session through [`run_gen_leg`], pausing the slot decoders for their
/// duration.
struct Gemma4PendingPrefill {
    prompt: Vec<i32>,
    /// Committed prefix already resident in the session KV (tokens `0..start`).
    start: usize,
    /// Prefix reuse count reported in `BPRESUME` / `BPDONE`.
    reuse: usize,
    /// Full-skip flag when `reuse == prompt.len() && ids.len() == prompt.len()`.
    full_skip: bool,
    /// Offset within `prompt[start..]` already prefilled.
    tail_off: usize,
    samp: SampCfg,
    think: ThinkTracker,
    max_new: i64,
    t_pp: std::time::Instant,
    pf_ms: f64,
    cancelled: bool,
    matcher: Option<Matcher>,
}

#[allow(clippy::too_many_arguments)]
fn run_gemma4_decode_round(
    engine: &mut Gemma4Engine,
    slots: &mut [Option<BatchSlot>],
    stashed: &mut [Option<Vec<i32>>],
    pool_ctl: &mut talus_mem::kv_pool::SessionPoolController,
    out: &mut dyn Write,
    eos_ids: &[i32],
    cap: f32,
    v_len: usize,
    mtp: bool,
    rng: &mut Mt19937_64,
    win_scratch: &mut Vec<f32>,
) -> bool {
    const WIN_MAX: usize = crate::gemma4::engine::WINDOW_MAX_ROWS;
    let actives: Vec<usize> = (0..slots.len()).filter(|&s| slots[s].is_some()).collect();
    if actives.is_empty() {
        return false;
    }
    let mtp_go = mtp
        && engine.mtp_ready()
        && actives.len() <= WIN_MAX
        && actives.iter().all(|&s| {
            let rt = slots[s].as_ref().unwrap();
            rt.matcher.is_none() && spec_sampler_ok(&rt.samp) && (rt.pending.is_some() || rt.in_mtp)
        });
    if mtp_go {
        window_pass_mtp(engine, &mut *out, slots, stashed, &actives, eos_ids);
    } else if actives.len() >= 2
        && actives.len() <= WIN_MAX
        && !std::env::var_os("TALUS_GEMMA4_NO_WINDOW").is_some_and(|v| v == "1")
    {
        window_pass(
            engine,
            &mut *out,
            slots,
            stashed,
            &actives,
            eos_ids,
            cap,
            rng,
            v_len,
            win_scratch,
        );
    } else {
        for &s in &actives {
            let mut rt = slots[s].take().expect("active");
            if step_batch_slot(engine, &mut *out, s, &mut rt, eos_ids, cap, rng) {
                slots[s] = Some(rt);
            } else {
                stashed[s] = (rt.finish == "stop" || rt.finish == "length")
                    .then(|| std::mem::take(&mut rt.ids));
            }
        }
    }
    for &s in &actives {
        pool_ctl.touch(s);
    }
    true
}

struct Gemma4ServeBackend<'a> {
    engine: &'a mut Gemma4Engine,
    eos_ids: &'a [i32],
    input: Arc<InputQueue>,
    n_slots: usize,
    solo_session: usize,
    ctx: usize,
    v_len: usize,
    cap: f32,
    chunk: usize,
    mtp: bool,
    evict_s: u64,
    pool_ctl: talus_mem::kv_pool::SessionPoolController,
    slots: Vec<Option<BatchSlot>>,
    prefills: Vec<Option<Gemma4PendingPrefill>>,
    stashed: Vec<Option<Vec<i32>>>,
    solo_cached: Vec<i32>,
    win_scratch: Vec<f32>,
    rng: Mt19937_64,
    interleaver: talus_sched::DecodeInterleaver,
    pf_sched: talus_sched::PrefillScheduler,
    yield_planner: talus_sched::LayerYieldPlanner,
    grammar_ctx: Option<GrammarCtx>,
}

struct ParsedGemma4Req {
    slot: usize,
    max_new: i64,
    samp: SampCfg,
    think_budget: i64,
    decode_share: Option<f64>,
    img_keys: Option<String>,
    img_bytes: Option<String>,
    img_px: Option<String>,
    json_schema: Option<String>,
    prompt: Vec<i32>,
}

impl Gemma4ServeBackend<'_> {
    fn parse_request_kv(
        rest: &str,
        with_slot: bool,
    ) -> std::result::Result<ParsedGemma4Req, &'static str> {
        let mut it = rest.split_whitespace();
        let slot = if with_slot {
            it.next()
                .and_then(|v| v.parse::<usize>().ok())
                .ok_or("bad slot")?
        } else {
            usize::MAX
        };
        let max_new = it
            .next()
            .and_then(|v| v.parse::<i64>().ok())
            .ok_or("bad max_new")?;
        let mut samp = default_samp();
        let mut think_budget = -1i64;
        let mut decode_share = None;
        let mut img_keys: Option<String> = None;
        let mut img_bytes: Option<String> = None;
        let mut img_px: Option<String> = None;
        let mut json_schema: Option<String> = None;
        let mut prompt: Vec<i32> = Vec::new();
        for tok in it.by_ref() {
            if tok == "@raw" {
                continue;
            }
            if let Some((k, v)) = tok.split_once('=') {
                match k {
                    "temperature" => samp.temp = v.parse().unwrap_or(samp.temp),
                    "top_p" => samp.top_p = v.parse().unwrap_or(samp.top_p),
                    "top_k" => samp.top_k = v.parse().unwrap_or(samp.top_k),
                    "max_thinking_tokens" => think_budget = v.parse().unwrap_or(-1),
                    "decode_share" => {
                        if let Ok(fv) = v.parse::<f64>() {
                            if fv.is_finite() {
                                decode_share = Some(fv.clamp(0.0, 1.0));
                            }
                        }
                    }
                    "img_keys" => img_keys = Some(v.to_owned()),
                    "img_bytes" => img_bytes = Some(v.to_owned()),
                    "img_px" => img_px = Some(v.to_owned()),
                    "json_schema" => json_schema = Some(talus_sched::gen_value_decode(v)),
                    _ => {}
                }
                continue;
            }
            prompt = tok
                .split(',')
                .filter_map(|s| s.parse::<i32>().ok())
                .collect();
            break;
        }
        if prompt.is_empty() {
            return Err("bad prompt");
        }
        Ok(ParsedGemma4Req {
            slot,
            max_new,
            samp,
            think_budget,
            decode_share,
            img_keys,
            img_bytes,
            img_px,
            json_schema,
            prompt,
        })
    }

    fn drain_cancels(&mut self, out: &mut dyn Write) {
        for s in 0..self.n_slots {
            if self.slots[s].as_ref().is_some_and(|rt| rt.cancelled) {
                let mut rt = self.slots[s].take().expect("checked above");
                step_batch_slot(
                    self.engine,
                    &mut *out,
                    s,
                    &mut rt,
                    self.eos_ids,
                    self.cap,
                    &mut self.rng,
                );
            }
            if self.prefills[s].as_ref().is_some_and(|pf| pf.cancelled) {
                let pf = self.prefills[s].take().expect("checked above");
                let ms = pf.t_pp.elapsed().as_secs_f64() * 1e3;
                let plen = pf.prompt.len();
                let _ = write_bpdone_line(
                    out,
                    s,
                    &BatchPrefillDoneStats {
                        prompt_tokens: plen,
                        prefill_ms: ms,
                        decode_ms: 0.0,
                        finish: FinishReason::Cancel,
                        reuse: pf.reuse,
                        fresh: plen.saturating_sub(pf.reuse),
                    },
                );
                let _ = write_bpadmit_line(out, s, false);
            }
        }
    }
}

impl talus_sched::BatchedEngineBackend for Gemma4ServeBackend<'_> {
    fn max_context(&self) -> usize {
        self.ctx
    }

    fn n_slots(&self) -> usize {
        self.n_slots
    }

    fn pool_report(&self) -> (u64, u64, u64, Vec<u64>, u64) {
        let kv_mib = self.engine.kv_primary_bytes() as u64 / 1048576;
        let (cells, free, main, slots) = self.engine.kv_pool_figures();
        (cells, free, main, slots, kv_mib)
    }

    fn has_active_work(&self) -> bool {
        self.slots.iter().any(|s| s.is_some()) || self.prefills.iter().any(|p| p.is_some())
    }

    fn take_mem_dirty(&mut self) -> bool {
        self.engine.take_mem_dirty()
    }

    fn total_tokens(&self) -> usize {
        self.engine.n_seen_total()
    }

    fn idle_evict_enabled(&self) -> bool {
        self.evict_s > 0
    }

    fn emit_mem(&self, out: &mut dyn Write) -> io::Result<()> {
        emit_mem_only(self.engine, out)
    }

    fn note_cancel(&mut self, slot: usize, _out: &mut dyn Write) -> io::Result<()> {
        if let Some(rt) = self.slots.get_mut(slot).and_then(|o| o.as_mut()) {
            rt.cancelled = true;
        }
        if let Some(pf) = self.prefills.get_mut(slot).and_then(|o| o.as_mut()) {
            pf.cancelled = true;
        }
        Ok(())
    }

    fn evict_idle(&mut self, now: std::time::Instant, out: &mut dyn Write) -> io::Result<()> {
        for s in 0..self.n_slots {
            if self.slots[s].is_none()
                && self.prefills[s].is_none()
                && self.pool_ctl.is_due_for_evict(s, now)
            {
                if let Some(ref toks) = self.stashed[s] {
                    let _ = self.engine.park_session_if_worthwhile(s, toks);
                }
                if self.engine.free_session(s) {
                    self.pool_ctl.mark_freed(s);
                    self.stashed[s] = None;
                    let _ = write_bevict_line(out, s);
                    eprintln!("gemma4: idle eviction session {s}");
                }
            }
        }
        if self.pool_ctl.is_due_for_evict(self.solo_session, now) {
            if !self.solo_cached.is_empty() {
                let _ = self
                    .engine
                    .park_session_if_worthwhile(self.solo_session, &self.solo_cached);
            }
            if self.engine.free_session(self.solo_session) {
                self.pool_ctl.mark_freed(self.solo_session);
                self.solo_cached.clear();
                eprintln!("gemma4: idle eviction solo session");
            }
        }
        Ok(())
    }

    fn handle_command(
        &mut self,
        cmd: talus_sched::SlotCommand<'_>,
        frame: Option<Vec<u8>>,
        out: &mut dyn Write,
    ) -> io::Result<bool> {
        use talus_sched::SlotCommand;
        match cmd {
            SlotCommand::Quit => Ok(false),
            SlotCommand::Stop => Ok(true),
            SlotCommand::BStop(s_opt) => {
                if let Some(s) = s_opt {
                    self.note_cancel(s, out)?;
                }
                Ok(true)
            }
            SlotCommand::BShare(v) => {
                self.interleaver.set_decode_share(v);
                Ok(true)
            }
            SlotCommand::BYield => {
                if let Some(last) = self.pf_sched.last_rr_slot {
                    self.pf_sched.yield_from(last);
                }
                Ok(true)
            }
            SlotCommand::Evict => {
                for s in 0..self.n_slots {
                    if self.slots[s].is_none() && self.prefills[s].is_none() {
                        let had = self.stashed[s].is_some() || self.engine.session_n_seen(s) > 0;
                        if self.engine.free_session(s) || had {
                            self.pool_ctl.mark_freed(s);
                            self.stashed[s] = None;
                            let _ = write_bevict_line(out, s);
                        }
                    }
                }
                if !self.solo_cached.is_empty() || self.engine.session_n_seen(self.solo_session) > 0
                {
                    let _ = self.engine.free_session(self.solo_session);
                    self.pool_ctl.mark_freed(self.solo_session);
                    self.solo_cached.clear();
                }
                self.engine.clear_conv_cache();
                let _ = write_evict_reply(out, false);
                Ok(true)
            }
            SlotCommand::Shrink {
                target_bytes,
                classes,
            } => {
                use talus_mem::pressure::{resolve_shrink_classes, trim_host_heap, ShedClass};
                use talus_mem::HostMemProbe;

                let want_classes = resolve_shrink_classes(classes);
                let mut freed = 0u64;
                let mut pool_changed = false;
                let mut mem_changed = false;
                let remaining = |freed: u64| -> u64 {
                    if target_bytes == 0 {
                        0
                    } else {
                        target_bytes.saturating_sub(freed)
                    }
                };

                for cls in want_classes {
                    if target_bytes > 0 && freed >= target_bytes {
                        break;
                    }
                    let rem = remaining(freed);
                    match cls {
                        ShedClass::TransientArenas => {
                            freed = freed.saturating_add(trim_host_heap());
                        }
                        ShedClass::VisionCache => {
                            let (rel, vrow) = if let Some(v) = self.engine.vision_mut() {
                                let target_keep = if rem == 0 {
                                    0
                                } else {
                                    // Trim down by `rem` bytes from current cache footprint.
                                    let cur = v
                                        .vrow_line()
                                        .split_whitespace()
                                        .nth(1)
                                        .and_then(|s| s.parse::<usize>().ok())
                                        .unwrap_or(0);
                                    cur.saturating_sub(rem as usize)
                                };
                                let f = v.trim_cache(target_keep) as u64;
                                (f, if f > 0 { Some(v.vrow_line()) } else { None })
                            } else {
                                (0, None)
                            };
                            if let Some(line) = vrow {
                                emit!(out, "{line}");
                            }
                            if rel > 0 {
                                freed = freed.saturating_add(rel);
                                mem_changed = true;
                            }
                        }
                        ShedClass::PromptCacheRam => {
                            let rel = self.engine.shrink_conv_cache(rem as usize) as u64;
                            if rel > 0 {
                                freed = freed.saturating_add(rel);
                                mem_changed = true;
                            }
                        }
                        ShedClass::KvPoolIdle => {
                            for s in 0..self.n_slots {
                                if target_bytes > 0 && freed >= target_bytes {
                                    break;
                                }
                                if self.slots[s].is_none() && self.prefills[s].is_none() {
                                    let before = self.engine.kv_bytes() as u64;
                                    let had = self.stashed[s].is_some()
                                        || self.engine.session_n_seen(s) > 0;
                                    if self.engine.free_session(s) || had {
                                        let delta =
                                            before.saturating_sub(self.engine.kv_bytes() as u64);
                                        freed = freed.saturating_add(delta);
                                        self.pool_ctl.mark_freed(s);
                                        self.stashed[s] = None;
                                        let _ = write_bevict_line(out, s);
                                        pool_changed = true;
                                        mem_changed = true;
                                    }
                                }
                            }
                            if target_bytes == 0 || freed < target_bytes {
                                let before = self.engine.kv_bytes() as u64;
                                if !self.solo_cached.is_empty()
                                    || self.engine.session_n_seen(self.solo_session) > 0
                                {
                                    let _ = self.engine.free_session(self.solo_session);
                                    let delta =
                                        before.saturating_sub(self.engine.kv_bytes() as u64);
                                    freed = freed.saturating_add(delta);
                                    self.pool_ctl.mark_freed(self.solo_session);
                                    self.solo_cached.clear();
                                    pool_changed = true;
                                    mem_changed = true;
                                }
                            }
                        }
                        ShedClass::DecodeGraphs
                        | ShedClass::ExpertCache
                        | ShedClass::PromptSnapshots => {}
                    }
                }
                if mem_changed {
                    let _ = self.emit_mem(out);
                }
                if pool_changed {
                    let _ = self.emit_pool(out);
                }
                let avail = talus_mem::probe::LinuxProcMemProbe::new()
                    .mem_available_bytes()
                    .unwrap_or(0) as u64;
                talus_sched::telemetry::write_shrunk_line(out, freed, avail)?;
                Ok(true)
            }
            SlotCommand::Clear | SlotCommand::Reset => {
                for s in 0..self.n_slots {
                    if let Some(rt) = self.slots[s].as_mut() {
                        rt.cancelled = true;
                    }
                    if let Some(pf) = self.prefills[s].as_mut() {
                        pf.cancelled = true;
                    }
                }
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
                emit!(out, "CLEAR");
                Ok(true)
            }
            SlotCommand::Save(path_s) => {
                if path_s.is_empty() {
                    emit!(
                        out,
                        "{}",
                        talus_state::format_serr_line(
                            talus_state::SessionError::Invalid,
                            false,
                            "missing path"
                        )
                    );
                } else {
                    let t0 = std::time::Instant::now();
                    match self.engine.save_session_to_file(
                        self.solo_session,
                        &self.solo_cached,
                        std::path::Path::new(path_s),
                    ) {
                        Ok((n_tok, bytes)) => {
                            let ms = t0.elapsed().as_secs_f64() * 1000.0;
                            emit!(
                                out,
                                "{}",
                                talus_state::format_saved_line(n_tok, bytes as u64, ms)
                            );
                        }
                        Err(e) => emit!(
                            out,
                            "{}",
                            talus_state::format_serr_line(
                                talus_state::SessionError::Io,
                                false,
                                &e.to_string()
                            )
                        ),
                    }
                }
                Ok(true)
            }
            SlotCommand::Restore(path_s) => {
                if path_s.is_empty() {
                    emit!(
                        out,
                        "{}",
                        talus_state::format_serr_line(
                            talus_state::SessionError::Invalid,
                            false,
                            "missing path"
                        )
                    );
                } else {
                    let t0 = std::time::Instant::now();
                    match self
                        .engine
                        .restore_session_from_file(self.solo_session, std::path::Path::new(path_s))
                    {
                        Ok((toks, bytes)) => {
                            let n_tok = toks.len();
                            self.solo_cached = toks;
                            self.pool_ctl.touch(self.solo_session);
                            let ms = t0.elapsed().as_secs_f64() * 1000.0;
                            emit_mem_report(self.engine, &mut *out);
                            emit!(
                                out,
                                "{}",
                                talus_state::format_restored_line(n_tok, bytes as u64, ms)
                            );
                        }
                        Err(e) => emit!(
                            out,
                            "{}",
                            talus_state::format_serr_line(
                                talus_state::SessionError::Invalid,
                                false,
                                &e.to_string()
                            )
                        ),
                    }
                }
                Ok(true)
            }
            SlotCommand::VGeom => {
                match self.engine.vision() {
                    Some(v) => emit!(
                        out,
                        "VGEOM {} {} {}",
                        super::vision::ALIGN,
                        v.soft_tokens(),
                        v.soft_tokens()
                    ),
                    None => emit!(out, "ERR VGEOM: this engine has no native tower"),
                }
                Ok(true)
            }
            SlotCommand::BPrefill(rest) => {
                let req = match Self::parse_request_kv(rest, true) {
                    Ok(v) => v,
                    Err(msg) => {
                        let _ = write_slot_err_line(out, 0, false, &format!("BPREFILL: {msg}"));
                        return Ok(true);
                    }
                };
                let slot = req.slot;
                if let Some(share) = req.decode_share {
                    self.interleaver.set_decode_share(share);
                }
                if slot >= self.n_slots {
                    let _ = write_bp_err_line(out, slot, "slot out of range");
                    return Ok(true);
                }
                if self.slots[slot].is_some() || self.prefills[slot].is_some() {
                    let _ = write_bp_err_line(out, slot, "slot busy");
                    return Ok(true);
                }
                let matcher = match GrammarCtx::compile_lazy(
                    &mut self.grammar_ctx,
                    self.engine.model_path(),
                    self.v_len,
                    self.eos_ids,
                    req.json_schema.as_deref(),
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = write_bp_err_line(out, slot, &e);
                        return Ok(true);
                    }
                };
                if let Err(e) = self.engine.ensure_session(slot) {
                    let _ = write_bp_err_line(out, slot, &e.to_string());
                    return Ok(true);
                }
                self.engine.activate(slot);
                let row_cap = self.engine.session_row_cap(slot);
                let prompt = req.prompt;
                if prompt.len() > row_cap {
                    let _ = write_bp_err_line(
                        out,
                        slot,
                        &format!(
                            "KV pool full: slot {slot} prompt ({} tokens) exceeds session cap ({row_cap}); increase --kv-pool-tokens or TALUS_GEMMA4_SLOT_CTX",
                            prompt.len()
                        ),
                    );
                    return Ok(true);
                }
                self.pool_ctl.touch(slot);
                let seeded_ids = match self.stashed[slot].take() {
                    Some(v) if !v.is_empty() => v,
                    _ => self
                        .engine
                        .try_restore_parked_prefix(slot, &prompt)
                        .ok()
                        .flatten()
                        .unwrap_or_default(),
                };
                let reuse = prompt
                    .iter()
                    .zip(seeded_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                let full_skip = reuse == prompt.len() && seeded_ids.len() == prompt.len();
                let start = if full_skip {
                    prompt.len()
                } else {
                    let cont = cont_enabled();
                    let want = if !cont {
                        0
                    } else if reuse >= prompt.len() {
                        prompt.len() - 1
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
                self.input.clear_slot_cancel(slot);
                let _ = write_bpresume_line(out, slot, start);
                if start > 0 {
                    let _ = write_bpp_line(out, slot, start, prompt.len(), 0.0, start);
                }
                self.prefills[slot] = Some(Gemma4PendingPrefill {
                    prompt,
                    start,
                    reuse: start,
                    full_skip,
                    tail_off: 0,
                    samp: req.samp,
                    think: ThinkTracker::new(req.think_budget),
                    max_new: req.max_new,
                    t_pp: std::time::Instant::now(),
                    pf_ms: 0.0,
                    cancelled: false,
                    matcher,
                });
                Ok(true)
            }
            SlotCommand::BGen { is_img, rest } => {
                let req = match Self::parse_request_kv(rest, true) {
                    Ok(v) => v,
                    Err(msg) => {
                        emit!(out, "SERR nogen 0 {msg}");
                        return Ok(true);
                    }
                };
                let slot = req.slot;
                if let Some(share) = req.decode_share {
                    self.interleaver.set_decode_share(share);
                }
                let matcher = match GrammarCtx::compile_lazy(
                    &mut self.grammar_ctx,
                    self.engine.model_path(),
                    self.v_len,
                    self.eos_ids,
                    req.json_schema.as_deref(),
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        emit!(out, "ERR BGEN: {e}");
                        return Ok(true);
                    }
                };
                if is_img {
                    let (Some(ks), Some(bs)) = (req.img_keys.as_deref(), req.img_bytes.as_deref())
                    else {
                        emit!(out, "ERR vision 0 BGENI without img_keys/img_bytes");
                        return Ok(true);
                    };
                    match admit_vision(
                        self.engine,
                        ks,
                        bs,
                        req.img_px.as_deref(),
                        frame,
                        &req.prompt,
                    ) {
                        Ok((prep, tower)) => {
                            if let Some(v) = self.engine.vision() {
                                emit!(out, "{}", v.vrow_line());
                            }
                            if tower >= 0.0 {
                                emit!(out, "VMS -1 {:.1} {:.1}", prep + tower, prep);
                            }
                        }
                        Err(e) => {
                            emit!(out, "ERR vision 0 {e}");
                            return Ok(true);
                        }
                    }
                }
                if slot >= self.n_slots {
                    emit!(out, "ERR BGEN: slot {slot} out of range");
                    self.engine.clear_vision();
                    return Ok(true);
                }
                if self.slots[slot].is_some() || self.prefills[slot].is_some() {
                    emit!(out, "ERR BGEN: slot {slot} busy");
                    self.engine.clear_vision();
                    return Ok(true);
                }
                if let Err(e) = self.engine.ensure_session(slot) {
                    emit!(out, "ERR BGEN: {e}");
                    self.engine.clear_vision();
                    return Ok(true);
                }
                self.pool_ctl.touch(slot);
                let seeded_ids = match self.stashed[slot].take() {
                    Some(v) if !v.is_empty() => v,
                    _ => self
                        .engine
                        .try_restore_parked_prefix(slot, &req.prompt)
                        .ok()
                        .flatten()
                        .unwrap_or_default(),
                };
                let mut rt = BatchSlot {
                    session: slot,
                    ids: seeded_ids,
                    samp: req.samp,
                    think: ThinkTracker::new(req.think_budget),
                    max_new: req.max_new,
                    emitted: 0,
                    finish: "stop",
                    logits: None,
                    pending: None,
                    seed_emitted: false,
                    in_mtp: false,
                    cancelled: false,
                    t_dec: std::time::Instant::now(),
                    matcher,
                };
                self.input.clear_slot_cancel(slot);
                let cont = admit_batch_slot(
                    self.engine,
                    &mut *out,
                    slot,
                    &mut rt,
                    &req.prompt,
                    req.max_new,
                    self.input.cancel_token().as_atomic(),
                    &self.input,
                    self.eos_ids,
                    self.cap,
                    &mut self.rng,
                    self.chunk,
                );
                self.engine.clear_vision();
                if cont {
                    self.slots[slot] = Some(rt);
                } else if rt.finish == "stop" || rt.finish == "length" {
                    self.stashed[slot] = Some(rt.ids);
                }
                Ok(true)
            }
            SlotCommand::Gen { is_img, rest } => {
                let req = match Self::parse_request_kv(rest, false) {
                    Ok(v) => v,
                    Err(msg) => {
                        emit!(out, "SERR nogen 0 {msg}");
                        return Ok(true);
                    }
                };
                let matcher = match GrammarCtx::compile_lazy(
                    &mut self.grammar_ctx,
                    self.engine.model_path(),
                    self.v_len,
                    self.eos_ids,
                    req.json_schema.as_deref(),
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        emit!(out, "ERR {e}");
                        return Ok(true);
                    }
                };
                if is_img {
                    let (Some(ks), Some(bs)) = (req.img_keys.as_deref(), req.img_bytes.as_deref())
                    else {
                        emit!(out, "ERR vision 0 GENI without img_keys/img_bytes");
                        return Ok(true);
                    };
                    match admit_vision(
                        self.engine,
                        ks,
                        bs,
                        req.img_px.as_deref(),
                        frame,
                        &req.prompt,
                    ) {
                        Ok((prep, tower)) => {
                            if let Some(v) = self.engine.vision() {
                                emit!(out, "{}", v.vrow_line());
                            }
                            if tower >= 0.0 {
                                emit!(out, "VMS -1 {:.1} {:.1}", prep + tower, prep);
                            }
                        }
                        Err(e) => {
                            emit!(out, "ERR vision 0 {e}");
                            return Ok(true);
                        }
                    }
                }
                if let Err(e) = self.engine.ensure_session(self.solo_session) {
                    emit!(out, "ERR leg {e}");
                    self.engine.clear_vision();
                    return Ok(true);
                }
                self.engine.activate(self.solo_session);
                self.pool_ctl.touch(self.solo_session);
                let r = run_gen_leg(
                    self.engine,
                    &mut *out,
                    self.input.cancel_token().as_atomic(),
                    self.eos_ids,
                    self.cap,
                    self.v_len,
                    &mut self.rng,
                    req.samp,
                    req.think_budget,
                    req.max_new,
                    &req.prompt,
                    &mut self.solo_cached,
                    self.chunk,
                    matcher,
                );
                self.engine.clear_vision();
                if let Err(e) = r {
                    emit!(out, "ERR leg {e}");
                }
                Ok(true)
            }
            other => {
                let name = match other {
                    SlotCommand::Unknown(s) => s,
                    _ => "unknown",
                };
                emit!(out, "SERR badcmd 0 {name}");
                Ok(true)
            }
        }
    }

    fn step_quantum(&mut self, out: &mut dyn Write) -> io::Result<()> {
        self.drain_cancels(out);

        let has_decoders = self.slots.iter().any(|s| s.is_some());
        let pf_actives: Vec<usize> = (0..self.n_slots)
            .filter(|&s| self.prefills[s].is_some())
            .collect();

        let active_used_kv: usize = (0..self.n_slots)
            .filter(|&s| self.slots[s].is_some() || self.prefills[s].is_some())
            .map(|s| self.engine.session_n_seen(s))
            .sum();
        let pf_cands: Vec<talus_sched::PrefillCand> = pf_actives
            .iter()
            .map(|&s| {
                let pf = self.prefills[s].as_ref().unwrap();
                let plen = pf.prompt.len();
                let done = pf.start + pf.tail_off;
                let rem = plen.saturating_sub(done);
                let cap_rows = self.engine.session_row_cap(s);
                talus_sched::PrefillCand {
                    slot: s,
                    rem,
                    done,
                    reuse: pf.reuse,
                    tail_off: pf.tail_off,
                    kv_growth: plen.saturating_sub(cap_rows),
                    wait_secs: pf.t_pp.elapsed().as_secs_f64(),
                }
            })
            .collect();

        // Gemma4 enforces per-slot `session_row_cap` upfront on BPREFILL admission (and grows
        // per-slot global pools independently), so pass `kv_pool_tokens = 0` to avoid falsely
        // triggering the 65536-token shared-pool headroom guard on small `--max-context` configs.
        let next_pf = self.pf_sched.peek(&pf_cands, 0, active_used_kv);
        let has_fast_pf = next_pf.is_some_and(|(_, is_fast)| is_fast);
        let run_prefill_now = next_pf.is_some()
            && !self
                .interleaver
                .should_run_decode(has_decoders, true, has_fast_pf);

        if run_prefill_now {
            let (pick_s, is_fast_admit) = next_pf.unwrap();
            self.pf_sched.note_dispatched(pick_s, is_fast_admit);
            let mut pf = self.prefills[pick_s].take().unwrap();
            if pf.cancelled || self.input.take_slot_cancel(pick_s) {
                let ms = pf.t_pp.elapsed().as_secs_f64() * 1e3;
                let plen = pf.prompt.len();
                let _ = write_bpdone_line(
                    out,
                    pick_s,
                    &BatchPrefillDoneStats {
                        prompt_tokens: plen,
                        prefill_ms: ms,
                        decode_ms: 0.0,
                        finish: FinishReason::Cancel,
                        reuse: pf.reuse,
                        fresh: plen.saturating_sub(pf.reuse),
                    },
                );
                let _ = write_bpadmit_line(out, pick_s, false);
                return Ok(());
            }
            let plen = pf.prompt.len();
            let tail_len = plen.saturating_sub(pf.start);
            let t_chunk = std::time::Instant::now();
            let mut decode_in_chunk_ms = 0.0f64;

            let step_res: std::result::Result<bool, String> = if pf.full_skip || tail_len == 0 {
                Ok(true)
            } else {
                let step_n = self.chunk.min(tail_len - pf.tail_off);
                let beg = pf.start + pf.tail_off;
                let end = beg + step_n;
                let is_last = pf.tail_off + step_n == tail_len;
                let chunk_toks = &pf.prompt[beg..end];
                self.engine.activate(pick_s);
                let share_now = self.interleaver.decode_share();
                let r = self.engine.prefill_chunk_ex_yield(
                    chunk_toks,
                    is_last,
                    &mut self.yield_planner,
                    has_decoders && !is_fast_admit,
                    share_now,
                    &mut |eng, timer| {
                        let ran0 = run_gemma4_decode_round(
                            eng,
                            &mut self.slots,
                            &mut self.stashed,
                            &mut self.pool_ctl,
                            out,
                            self.eos_ids,
                            self.cap,
                            self.v_len,
                            self.mtp,
                            &mut self.rng,
                            &mut self.win_scratch,
                        );
                        let (pf_ms, dec0_ms) = timer.finish_first_decode_step();
                        if !ran0 {
                            return Ok((pf_ms, false));
                        }
                        decode_in_chunk_ms += dec0_ms;
                        let still_dec = self.slots.iter().any(|s| s.is_some());
                        self.interleaver.on_prefill_work(pf_ms, false, still_dec);
                        self.interleaver.on_decode_work(dec0_ms);
                        while self.slots.iter().any(|s| s.is_some())
                            && self.interleaver.credit_ms() > 0.0
                        {
                            let td = std::time::Instant::now();
                            let ran = run_gemma4_decode_round(
                                eng,
                                &mut self.slots,
                                &mut self.stashed,
                                &mut self.pool_ctl,
                                out,
                                self.eos_ids,
                                self.cap,
                                self.v_len,
                                self.mtp,
                                &mut self.rng,
                                &mut self.win_scratch,
                            );
                            let dms = td.elapsed().as_secs_f64() * 1e3;
                            decode_in_chunk_ms += dms;
                            if !ran {
                                break;
                            }
                            self.interleaver.on_decode_work(dms);
                        }
                        let keep = self.slots.iter().any(|s| s.is_some())
                            && self.interleaver.decode_share() > 0.0;
                        Ok((pf_ms, keep))
                    },
                );
                match r {
                    Ok(outcome) => {
                        pf.tail_off += step_n;
                        let step_ms =
                            (t_chunk.elapsed().as_secs_f64() * 1e3 - decode_in_chunk_ms).max(0.0);
                        pf.pf_ms += step_ms;
                        let _ = write_bpp_line(
                            out,
                            pick_s,
                            pf.start + pf.tail_off,
                            plen,
                            pf.pf_ms,
                            pf.start,
                        );
                        let still_dec = self.slots.iter().any(|s| s.is_some());
                        let credit_pf_ms = outcome.unyielded_tail_ms.unwrap_or(step_ms);
                        self.interleaver
                            .on_prefill_work(credit_pf_ms, is_fast_admit, still_dec);
                        Ok(is_last)
                    }
                    Err(e) => Err(pool_full_reason(&e)
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("pp {e}"))),
                }
            };
            self.pool_ctl.touch(pick_s);

            if pf.cancelled || self.input.take_slot_cancel(pick_s) {
                let ms = pf.t_pp.elapsed().as_secs_f64() * 1e3;
                let _ = write_bpdone_line(
                    out,
                    pick_s,
                    &BatchPrefillDoneStats {
                        prompt_tokens: plen,
                        prefill_ms: ms,
                        decode_ms: 0.0,
                        finish: FinishReason::Cancel,
                        reuse: pf.reuse,
                        fresh: plen.saturating_sub(pf.reuse),
                    },
                );
                let _ = write_bpadmit_line(out, pick_s, false);
                return Ok(());
            }

            match step_res {
                Err(e) => {
                    let _ = write_bp_err_line(out, pick_s, &e);
                }
                Ok(false) => {
                    self.prefills[pick_s] = Some(pf);
                }
                Ok(true) => {
                    let prompt_ms = if pf.pf_ms > 0.0 {
                        pf.pf_ms
                    } else {
                        pf.t_pp.elapsed().as_secs_f64() * 1e3
                    };
                    self.engine.activate(pick_s);
                    let mut logits = self.engine.last_logits();
                    serve_softcap(&mut logits, self.cap);
                    let mut matcher = pf.matcher;
                    let picked = sample_or_grammar(
                        &logits,
                        &pf.samp,
                        &pf.prompt,
                        &mut self.rng,
                        matcher.as_ref(),
                    );
                    let fresh = plen.saturating_sub(pf.reuse);
                    let Some(next) = picked else {
                        let _ = write_bpdone_line(
                            out,
                            pick_s,
                            &BatchPrefillDoneStats {
                                prompt_tokens: plen,
                                prefill_ms: prompt_ms,
                                decode_ms: 0.0,
                                finish: FinishReason::Stop,
                                reuse: pf.reuse,
                                fresh,
                            },
                        );
                        let _ = write_bpadmit_line(out, pick_s, false);
                        self.stashed[pick_s] = Some(pf.prompt);
                        return Ok(());
                    };
                    if self.eos_ids.contains(&next) || pf.max_new <= 0 {
                        let finish = if pf.max_new <= 0 {
                            FinishReason::Length
                        } else {
                            FinishReason::Stop
                        };
                        let _ = write_bpdone_line(
                            out,
                            pick_s,
                            &BatchPrefillDoneStats {
                                prompt_tokens: plen,
                                prefill_ms: prompt_ms,
                                decode_ms: 0.0,
                                finish,
                                reuse: pf.reuse,
                                fresh,
                            },
                        );
                        let _ = write_bpadmit_line(out, pick_s, false);
                        self.stashed[pick_s] = Some(pf.prompt);
                    } else {
                        if let Some(ref mut m) = matcher {
                            m.advance(next as u32);
                        }
                        let mut think = pf.think;
                        think.observe(next);
                        let mut ids = pf.prompt;
                        ids.push(next);
                        let _ = write_bpt_line(out, pick_s, next);
                        let finished_now = pf.max_new <= 1;
                        if finished_now {
                            let _ = write_bpdone_line(
                                out,
                                pick_s,
                                &BatchPrefillDoneStats {
                                    prompt_tokens: plen,
                                    prefill_ms: prompt_ms,
                                    decode_ms: 0.0,
                                    finish: FinishReason::Length,
                                    reuse: pf.reuse,
                                    fresh,
                                },
                            );
                            let _ = write_bpadmit_line(out, pick_s, false);
                            self.stashed[pick_s] = Some(ids);
                        } else {
                            let _ = write_bpdone_line(
                                out,
                                pick_s,
                                &BatchPrefillDoneStats {
                                    prompt_tokens: plen,
                                    prefill_ms: prompt_ms,
                                    decode_ms: 0.0,
                                    finish: FinishReason::Stop,
                                    reuse: pf.reuse,
                                    fresh,
                                },
                            );
                            let _ = write_bpadmit_line(out, pick_s, true);
                            self.slots[pick_s] = Some(BatchSlot {
                                session: pick_s,
                                ids,
                                samp: pf.samp,
                                think,
                                max_new: pf.max_new,
                                emitted: 1,
                                finish: "stop",
                                logits: None,
                                pending: None,
                                seed_emitted: false,
                                in_mtp: false,
                                cancelled: false,
                                t_dec: std::time::Instant::now(),
                                matcher,
                            });
                        }
                    }
                }
            }
            return Ok(());
        }

        if has_decoders {
            let td = std::time::Instant::now();
            if run_gemma4_decode_round(
                self.engine,
                &mut self.slots,
                &mut self.stashed,
                &mut self.pool_ctl,
                out,
                self.eos_ids,
                self.cap,
                self.v_len,
                self.mtp,
                &mut self.rng,
                &mut self.win_scratch,
            ) {
                let dms = td.elapsed().as_secs_f64() * 1e3;
                self.interleaver.on_decode_work(dms);
            }
        }
        Ok(())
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
    let pool_ctl = talus_mem::kv_pool::SessionPoolController::new(
        engine.opts().kv_growth_cap * engine.session_count(),
        evict_s,
        &vec![slot_ctx; engine.session_count()],
    );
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

    let mut backend = Gemma4ServeBackend {
        engine,
        eos_ids,
        input: Arc::clone(&input),
        n_slots,
        solo_session,
        ctx,
        v_len,
        cap,
        chunk,
        mtp,
        evict_s,
        pool_ctl,
        slots: (0..n_slots).map(|_| None).collect(),
        prefills: (0..n_slots).map(|_| None).collect(),
        stashed: (0..n_slots).map(|_| None).collect(),
        solo_cached: Vec::new(),
        win_scratch: vec![0f32; v_len],
        rng: Mt19937_64::new(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(42, |d| d.as_nanos() as u64),
        ),
        interleaver: talus_sched::DecodeInterleaver::from_env(),
        pf_sched: talus_sched::PrefillScheduler::from_env(),
        yield_planner: talus_sched::LayerYieldPlanner::from_env(),
        grammar_ctx: None,
    };

    let out = io::stdout();
    let mut out = out.lock();
    talus_sched::batch::serve_batched_stdio(
        &mut backend,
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
            "--kv" => {
                let v = args.next().unwrap_or_default();
                if matches!(v.trim().to_ascii_lowercase().as_str(), "fp32" | "f32") {
                    opts.kv_format = None;
                } else {
                    opts.kv_format =
                        Some(talus_core_api::KvFormat::parse(&v).map_err(|reason| {
                            talus_core_api::CoreError::InvalidArgument { reason }
                        })?);
                }
            }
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
