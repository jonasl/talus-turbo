//! Pure-Rust Inkling-2-Mini CLI & unified multi-slot stdio serving backend.
//!
//! Rides `talus_sched::batch::serve_batched_stdio` (`BatchedEngineBackend`), `PrefillScheduler`,
//! `DecodeInterleaver`, `talus_model::grammar::GrammarCtx`, and `talus_spec::sampling`.

use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use talus_mem::probe::{parse_meminfo, probe_mem_figures};
use talus_sched::{
    batch::{serve_batched_stdio, BatchedEngineBackend, LoopTimers, ServeStartup, SlotCommand},
    parse_gen_line, write_done_line, write_mem_line, write_pool_line, write_pp_line,
    write_resume_line, write_shrunk_line, write_token_line, DecodeInterleaver, DoneStats,
    InputQueue, PrefillCand, PrefillScheduler,
};
use talus_spec::sampling::{sample_from_logits, Mt19937_64, SampCfg};
use talus_spec::{copy_cfg_from_env, copy_enabled, CopyProposer};
use talus_text::json_grammar::Matcher;

use crate::grammar::{self, GrammarCtx};
use crate::inkling2::engine::{Inkling2Engine, Inkling2Options, MAX_BATCH_SLOTS};
use crate::inkling2::ffi::{TKI_KV_F16, TKI_KV_INT8};
use crate::inkling2::vision::Inkling2Vision;

#[derive(Debug, Clone)]
struct Inkling2Cli {
    model: PathBuf,
    max_context: usize,
    max_chunk: usize,
    batch: usize,
    kv_pool_tokens: usize,
    kv_grow: bool,
    kv_format: i32,
    kv_idle_evict_s: u64,
    mmproj: Option<PathBuf>,
    serve: bool,
    tokens: Option<String>,
    max_new: usize,
    eos_ids: Vec<i32>,
}

fn parse_args(argv: &[String]) -> Result<Inkling2Cli, String> {
    let mut model: Option<PathBuf> = None;
    let mut max_context: usize = 32768;
    let mut max_chunk: usize = 512;
    let mut batch: usize = 1;
    let mut kv_pool_tokens: usize = 0;
    let mut kv_grow: bool = true;
    let mut kv_format: i32 = TKI_KV_F16;
    let mut kv_idle_evict_s: u64 = 0;
    let mut mmproj: Option<PathBuf> = std::env::var_os("TALUS_VISION_MM")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let mut serve = false;
    let mut tokens: Option<String> = None;
    let mut max_new: usize = 128;
    let mut eos_ids: Vec<i32> = Vec::new();

    let mut i = 1usize;
    while i < argv.len() {
        let a = argv[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            if *idx + 1 >= argv.len() {
                return Err(format!("talus-inkling2: {flag} requires a value"));
            }
            *idx += 1;
            Ok(argv[*idx].clone())
        };
        match a {
            "serve" | "--serve" | "--engine-protocol" => serve = true,
            "--model" | "--native" | "--gguf" | "-m" => {
                model = Some(PathBuf::from(next(&mut i, a)?))
            }
            "--max-context" | "--ctx" => {
                let v = next(&mut i, a)?;
                if v != "auto" {
                    max_context = v
                        .trim()
                        .parse()
                        .map_err(|_| format!("talus-inkling2: invalid {a}: {v}"))?;
                }
            }
            "--chunk" | "--prefill" | "--ubatch" => {
                let v = next(&mut i, a)?;
                if v != "auto" {
                    max_chunk = v
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| format!("talus-inkling2: invalid {a}: {v}"))?
                        .clamp(16, 4096);
                }
            }
            "--batch" | "--slots" => {
                let v = next(&mut i, a)?;
                batch = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("talus-inkling2: invalid {a}: {v}"))?
                    .clamp(1, MAX_BATCH_SLOTS);
            }
            "--kv-pool-tokens" => {
                let v = next(&mut i, a)?;
                kv_pool_tokens = v
                    .trim()
                    .parse()
                    .map_err(|_| format!("talus-inkling2: invalid {a}: {v}"))?;
            }
            "--kv-grow" => kv_grow = true,
            "--no-kv-grow" => kv_grow = false,
            "--kv" => {
                let v = next(&mut i, a)?.trim().to_ascii_lowercase();
                kv_format = match v.as_str() {
                    "int8" | "q8" | "q8_0" => TKI_KV_INT8,
                    _ => TKI_KV_F16,
                };
            }
            "--kv-idle-evict" => {
                let v = next(&mut i, a)?;
                kv_idle_evict_s = v
                    .trim()
                    .parse()
                    .map_err(|_| format!("talus-inkling2: invalid {a}: {v}"))?;
            }
            "--mmproj" => {
                mmproj = Some(PathBuf::from(next(&mut i, a)?));
            }
            "--vision" => {}
            "--tokens" => tokens = Some(next(&mut i, a)?),
            "--max-new" | "-n" => {
                let v = next(&mut i, a)?;
                max_new = v
                    .trim()
                    .parse()
                    .map_err(|_| format!("talus-inkling2: invalid {a}: {v}"))?;
            }
            "--eos-ids" => {
                let v = next(&mut i, a)?;
                for part in v.split(',') {
                    if let Ok(id) = part.trim().parse::<i32>() {
                        eos_ids.push(id);
                    }
                }
            }
            // Ignore shared server/launcher flags gracefully
            "--adaptive-decode-share" | "--no-graph" | "--no-mtp" | "--no-spec" => {}
            "--vram-reserve-mib"
            | "--spec"
            | "--mtp"
            | "--mtp-gguf"
            | "--dflash"
            | "--dflash-gguf"
            | "--drafter"
            | "--conversation-cache-mib"
            | "--conversation-cache-slots"
            | "--conversation-cache-min-tokens" => {
                let _ = next(&mut i, a);
            }
            _ => {}
        }
        i += 1;
    }

    let model =
        model.ok_or_else(|| "talus-inkling2: --model <path.gguf> is required".to_string())?;
    Ok(Inkling2Cli {
        model,
        max_context,
        max_chunk,
        batch,
        kv_pool_tokens,
        kv_grow,
        kv_format,
        kv_idle_evict_s,
        mmproj,
        serve,
        tokens,
        max_new,
        eos_ids,
    })
}

fn sample_or_grammar(
    logits: &[f32],
    samp: &SampCfg,
    hist: &[i32],
    rng: &mut Mt19937_64,
    matcher: Option<&Matcher>,
) -> Option<i32> {
    if let Some(m) = matcher {
        let greedy = samp.is_greedy() && !samp.has_penalties(hist);
        let mut scratch = Vec::new();
        grammar::pick(m, logits, greedy, &mut scratch, |masked| {
            sample_from_logits(masked, samp, hist, rng)
        })
    } else {
        Some(sample_from_logits(logits, samp, hist, rng))
    }
}

struct ActiveSlot {
    is_batch: bool,
    is_prefill_only: bool,
    prompt: Vec<i32>,
    prefill_pos: usize,
    prefill_t0: Instant,
    admit_t0: Instant,
    decode_t0: Option<Instant>,
    max_new: usize,
    generated: Vec<i32>,
    next_tok: Option<i32>,
    samp: SampCfg,
    rng: Mt19937_64,
    ignore_eos: bool,
    eos_ids: Vec<i32>,
    matcher: Option<Matcher>,
    prefill_ms: f64,
    copy_proposer: Option<CopyProposer>,
    spec_accepted: i64,
    spec_offered: i64,
}

struct Inkling2Backend {
    eng: Inkling2Engine,
    eos_ids: Vec<i32>,
    grammar_ctx: Option<GrammarCtx>,
    vision: Option<Inkling2Vision>,
    slots: Vec<Option<ActiveSlot>>,
    pf_sched: PrefillScheduler,
    interleaver: DecodeInterleaver,
    mem_dirty: bool,
}

impl Inkling2Backend {
    fn new(
        eng: Inkling2Engine,
        eos_ids: Vec<i32>,
        grammar_ctx: Option<GrammarCtx>,
        vision: Option<Inkling2Vision>,
    ) -> Self {
        let n = eng.sessions.len();
        Self {
            eng,
            eos_ids,
            grammar_ctx,
            vision,
            slots: (0..n).map(|_| None).collect(),
            pf_sched: PrefillScheduler::from_env(),
            interleaver: DecodeInterleaver::from_env(),
            mem_dirty: true,
        }
    }

    fn active_mask(&self) -> Vec<bool> {
        self.slots.iter().map(Option::is_some).collect()
    }

    fn start_slot(
        &mut self,
        slot: usize,
        is_batch: bool,
        is_prefill_only: bool,
        cmd_rest: &str,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let line = if is_batch {
            // BGEN <slot> <max_new> [k=v...] <ids>
            format!("GEN {cmd_rest}")
        } else {
            format!("GEN {cmd_rest}")
        };
        let parsed = match parse_gen_line(&line) {
            Ok(g) => g,
            Err(e) => {
                if is_batch {
                    writeln!(out, "BERR {slot} {e}")?;
                } else {
                    writeln!(out, "ERR {e}")?;
                }
                return out.flush();
            }
        };
        if parsed.prompt_ids.is_empty() {
            if is_batch {
                writeln!(out, "BERR {slot} empty prompt")?;
            } else {
                writeln!(out, "ERR empty prompt")?;
            }
            return out.flush();
        }

        // Strict prefix reuse check (only safe if prompt extends seen_tokens without rewind,
        // since ShortConv-4 and SWA rings are causal/rolling).
        let reuse = {
            let seen = &self.eng.sessions[slot].seen_tokens;
            if !seen.is_empty()
                && parsed.prompt_ids.len() > seen.len()
                && parsed.prompt_ids[..seen.len()] == seen[..]
            {
                seen.len()
            } else {
                0
            }
        };
        if reuse == 0 {
            if let Err(e) = self.eng.reset_slot(slot) {
                if is_batch {
                    writeln!(out, "BERR {slot} {e}")?;
                } else {
                    writeln!(out, "ERR {e}")?;
                }
                return out.flush();
            }
        } else if is_batch {
            writeln!(out, "BRESUME {slot} {reuse}")?;
            out.flush()?;
        } else {
            write_resume_line(out, reuse)?;
        }

        let samp = SampCfg {
            temp: parsed.temperature,
            top_p: parsed.top_p,
            top_k: parsed.top_k,
            min_p: parsed.min_p,
            ..SampCfg::default()
        };
        let mut rng = Mt19937_64::default();
        rng.seed(parsed.seed);

        let matcher = if let Some(ref schema_json) = parsed.json_schema {
            match self.grammar_ctx.as_mut() {
                Some(gctx) => match gctx.matcher(schema_json) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        if is_batch {
                            writeln!(out, "BERR {slot} json_schema: {e}")?;
                        } else {
                            writeln!(out, "ERR json_schema: {e}")?;
                        }
                        return out.flush();
                    }
                },
                None => {
                    if is_batch {
                        writeln!(out, "BERR {slot} json_schema unavailable")?;
                    } else {
                        writeln!(out, "ERR json_schema unavailable")?;
                    }
                    return out.flush();
                }
            }
        } else {
            None
        };

        let copy_proposer = if copy_enabled() {
            let mut cp = CopyProposer::new(copy_cfg_from_env());
            cp.sync(&parsed.prompt_ids);
            cp.begin_request();
            Some(cp)
        } else {
            None
        };

        self.slots[slot] = Some(ActiveSlot {
            is_batch,
            is_prefill_only,
            prompt: parsed.prompt_ids,
            prefill_pos: reuse,
            prefill_t0: Instant::now(),
            admit_t0: Instant::now(),
            decode_t0: None,
            max_new: parsed.max_new.max(0) as usize,
            generated: Vec::new(),
            next_tok: None,
            samp,
            rng,
            ignore_eos: parsed.ignore_eos,
            eos_ids: self.eos_ids.clone(),
            matcher,
            prefill_ms: 0.0,
            copy_proposer,
            spec_accepted: 0,
            spec_offered: 0,
        });
        self.mem_dirty = true;
        Ok(())
    }

    fn finish_slot(
        &mut self,
        slot: usize,
        reason: &'static str,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        if let Some(st) = self.slots[slot].take() {
            let gen_n = st.generated.len();
            let gen_ms = st
                .decode_t0
                .map_or(0.0, |t0| t0.elapsed().as_secs_f64() * 1000.0);
            let p_tok = st.prompt.len();
            if st.is_prefill_only {
                writeln!(out, "BPDONE {slot} {p_tok} {:.1}", st.prefill_ms)?;
                out.flush()?;
            } else if st.is_batch {
                if st.spec_offered > 0 {
                    writeln!(
                        out,
                        "BDONE {slot} {gen_n} {reason} {gen_ms:.1} {} {}",
                        st.spec_accepted, st.spec_offered
                    )?;
                } else {
                    writeln!(out, "BDONE {slot} {gen_n} {reason} {gen_ms:.1}")?;
                }
                out.flush()?;
            } else {
                let stats = DoneStats {
                    produced: gen_n as i64,
                    prompt_tokens: p_tok,
                    prompt_ms: st.prefill_ms,
                    decode_ms: gen_ms,
                    finish: reason,
                    accepted: st.spec_accepted,
                    offered: st.spec_offered,
                    reuse: 0,
                    fresh: p_tok as i64,
                };
                write_done_line(out, &stats)?;
            }
            self.mem_dirty = true;
        }
        Ok(())
    }
}

impl BatchedEngineBackend for Inkling2Backend {
    fn max_context(&self) -> usize {
        self.eng.opts.max_ctx
    }

    fn n_slots(&self) -> usize {
        self.eng.sessions.len()
    }

    fn pool_report(&self) -> (u64, u64, u64, Vec<u64>, u64) {
        let cells = if self.eng.opts.kv_pool_tokens > 0 {
            self.eng.opts.kv_pool_tokens as u64
        } else {
            (self.eng.opts.max_ctx * self.eng.sessions.len()) as u64
        };
        let used: u64 = self.eng.sessions.iter().map(|s| s.n_seen as u64).sum();
        let free = cells.saturating_sub(used);
        let slots: Vec<u64> = self.eng.sessions.iter().map(|s| s.n_seen as u64).collect();
        let main = slots.first().copied().unwrap_or(0);
        let kv_mib = (self.eng.mem_figures().kv / (1024 * 1024)) as u64;
        (cells, free, main, slots, kv_mib)
    }

    fn has_active_work(&self) -> bool {
        self.slots.iter().any(Option::is_some)
    }

    fn handle_command(
        &mut self,
        cmd: SlotCommand<'_>,
        _frame: Option<Vec<u8>>,
        out: &mut dyn Write,
    ) -> io::Result<bool> {
        match cmd {
            SlotCommand::Quit => return Ok(false),
            SlotCommand::Stop => {
                self.finish_slot(0, "stop", out)?;
            }
            SlotCommand::BStop(Some(s)) => {
                if s < self.slots.len() {
                    self.finish_slot(s, "stop", out)?;
                }
            }
            SlotCommand::BStop(None) => {
                for s in 0..self.slots.len() {
                    self.finish_slot(s, "stop", out)?;
                }
            }
            SlotCommand::Clear | SlotCommand::Reset => {
                for s in 0..self.slots.len() {
                    self.slots[s] = None;
                    let _ = self.eng.reset_slot(s);
                }
                self.mem_dirty = true;
            }
            SlotCommand::Evict => {
                let mask = self.active_mask();
                let (evicted, _) = self.eng.shrink_idle(0, &mask);
                for s in evicted {
                    writeln!(out, "BEVICT {s}")?;
                }
                out.flush()?;
                self.mem_dirty = true;
            }
            SlotCommand::BShare(share) => {
                self.interleaver.set_decode_share(share);
            }
            SlotCommand::BYield => {}
            SlotCommand::VGeom => {
                if let Some(ref vis) = self.vision {
                    writeln!(out, "{}", vis.vgeom_line())?;
                } else {
                    writeln!(out, "VGEOM 0 0 0")?;
                }
                out.flush()?;
            }
            SlotCommand::Shrink { target_bytes, .. } => {
                self.eng.drop_graphs();
                let mut freed = 0usize;
                if let Some(ref mut vis) = self.vision {
                    let vf = vis.trim_cache((target_bytes as usize).saturating_sub(freed));
                    freed += vf;
                    if vf > 0 {
                        writeln!(out, "{}", vis.vrow_line())?;
                    }
                }
                let mask = self.active_mask();
                let rem = (target_bytes as usize).saturating_sub(freed);
                let (evicted, kv_freed) = self.eng.shrink_idle(rem, &mask);
                freed += kv_freed;
                for s in evicted {
                    writeln!(out, "BEVICT {s}")?;
                }
                let avail = std::fs::read_to_string("/proc/meminfo")
                    .ok()
                    .and_then(|s| parse_meminfo(&s))
                    .map_or(0, |m| m.mem_available_bytes as u64);
                write_shrunk_line(out, freed as u64, avail)?;
                self.mem_dirty = true;
            }
            SlotCommand::Pin => {
                for s in &mut self.eng.sessions {
                    s.pinned = true;
                }
            }
            SlotCommand::Unpin => {
                for s in &mut self.eng.sessions {
                    s.pinned = false;
                }
            }
            SlotCommand::Gen { rest, .. } => {
                self.start_slot(0, false, false, rest, out)?;
            }
            SlotCommand::BGen { rest, .. } => {
                if let Some((slot_str, after)) = rest.split_once(char::is_whitespace) {
                    if let Ok(slot) = slot_str.trim().parse::<usize>() {
                        if slot < self.slots.len() {
                            self.start_slot(slot, true, false, after.trim_start(), out)?;
                        } else {
                            writeln!(out, "BERR {slot} slot out of range")?;
                            out.flush()?;
                        }
                    }
                }
            }
            SlotCommand::BPrefill(rest) => {
                if let Some((slot_str, after)) = rest.split_once(char::is_whitespace) {
                    if let Ok(slot) = slot_str.trim().parse::<usize>() {
                        if slot < self.slots.len() {
                            self.start_slot(
                                slot,
                                true,
                                true,
                                &format!("0 {}", after.trim_start()),
                                out,
                            )?;
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(true)
    }

    fn step_quantum(&mut self, out: &mut dyn Write) -> io::Result<()> {
        let now = Instant::now();
        let has_dec = self
            .slots
            .iter()
            .any(|s| s.as_ref().is_some_and(|a| a.next_tok.is_some()));

        // Collect prefill candidates for shared PrefillScheduler (Fair / Sjf / Rr)
        let pf_cands: Vec<PrefillCand> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(idx, st)| {
                let a = st.as_ref()?;
                if a.prefill_pos < a.prompt.len() {
                    Some(PrefillCand {
                        slot: idx,
                        rem: a.prompt.len() - a.prefill_pos,
                        done: a.prefill_pos,
                        reuse: 0,
                        tail_off: a.prefill_pos,
                        kv_growth: a.prompt.len().saturating_sub(self.eng.sessions[idx].n_seen),
                        wait_secs: now.duration_since(a.admit_t0).as_secs_f64(),
                    })
                } else {
                    None
                }
            })
            .collect();

        let kv_pool_cap = if self.eng.opts.kv_pool_tokens > 0 {
            self.eng.opts.kv_pool_tokens
        } else {
            self.eng.opts.max_ctx * self.eng.sessions.len()
        };
        let active_kv = self.eng.total_kv_tokens();
        let has_fast_pf = self
            .pf_sched
            .peek(&pf_cands, kv_pool_cap, active_kv)
            .is_some_and(|(_, fast)| fast);
        let run_decode_first =
            self.interleaver
                .should_run_decode(has_dec, !pf_cands.is_empty(), has_fast_pf);

        // 1. Advance one prefill chunk selected by PrefillScheduler when not yielding to decode
        if !run_decode_first {
            if let Some((s, _fast)) = self.pf_sched.select(&pf_cands, kv_pool_cap, active_kv) {
                let chunk_t0 = Instant::now();
                let chunk_cap = self.eng.opts.max_chunk;
                let (slice, is_last, total_prompt) = {
                    let a = self.slots[s].as_ref().unwrap();
                    let end = (a.prefill_pos + chunk_cap).min(a.prompt.len());
                    (
                        a.prompt[a.prefill_pos..end].to_vec(),
                        end == a.prompt.len(),
                        a.prompt.len(),
                    )
                };
                let res = self.eng.prefill_chunk(s, &slice, is_last, None);
                self.interleaver.on_prefill_work(
                    chunk_t0.elapsed().as_secs_f64() * 1000.0,
                    has_dec,
                    false,
                );
                match res {
                    Ok(maybe_logits) => {
                        let a = self.slots[s].as_mut().unwrap();
                        a.prefill_pos += slice.len();
                        let ms = a.prefill_t0.elapsed().as_secs_f64() * 1000.0;
                        let tps = if ms > 0.0 {
                            (a.prefill_pos as f64) / (ms / 1000.0)
                        } else {
                            0.0
                        };
                        if a.is_batch {
                            writeln!(
                                out,
                                "BPP {s} {} {total_prompt} {ms:.1} {tps:.1}",
                                a.prefill_pos
                            )?;
                            out.flush()?;
                        } else {
                            write_pp_line(out, a.prefill_pos as i64, total_prompt as i64, ms)?;
                        }
                        if is_last {
                            a.prefill_ms = ms;
                            a.decode_t0 = Some(Instant::now());
                            if a.max_new == 0 {
                                self.finish_slot(s, "length", out)?;
                                return Ok(());
                            }
                            if let Some(logits) = maybe_logits {
                                let tok = sample_or_grammar(
                                    &logits,
                                    &a.samp,
                                    &a.generated,
                                    &mut a.rng,
                                    a.matcher.as_ref(),
                                );
                                match tok {
                                    None => {
                                        self.finish_slot(s, "stop", out)?;
                                    }
                                    Some(t) => {
                                        if !a.ignore_eos && a.eos_ids.contains(&t) {
                                            self.finish_slot(s, "stop", out)?;
                                        } else {
                                            if let Some(m) = a.matcher.as_mut() {
                                                let _ = m.advance(t as u32);
                                            }
                                            if let Some(cp) = a.copy_proposer.as_mut() {
                                                cp.push(t);
                                            }
                                            a.generated.push(t);
                                            if a.is_batch {
                                                writeln!(out, "BT {s} {t}")?;
                                                out.flush()?;
                                            } else {
                                                write_token_line(out, t)?;
                                            }
                                            if a.generated.len() >= a.max_new {
                                                self.finish_slot(s, "length", out)?;
                                            } else {
                                                a.next_tok = Some(t);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        let is_b = self.slots[s].as_ref().unwrap().is_batch;
                        self.slots[s] = None;
                        if is_b {
                            writeln!(out, "BERR {s} {e}")?;
                        } else {
                            writeln!(out, "ERR {e}")?;
                        }
                        out.flush()?;
                    }
                }
                return Ok(());
            }
        }

        // 2. Otherwise, run decode (with lossless CopyProposer multi-token verify when solo greedy,
        //    or batched graphed decode across all active decoding slots)
        let mut dec_slots = Vec::new();
        let mut dec_toks = Vec::new();
        for (s, st) in self.slots.iter().enumerate() {
            if let Some(a) = st {
                if let Some(t) = a.next_tok {
                    dec_slots.push(s);
                    dec_toks.push(t);
                }
            }
        }
        if dec_slots.is_empty() {
            return Ok(());
        }

        let dec_t0 = Instant::now();
        // Solo greedy lossless CopyProposer multi-token verify (zero extra drafter weight reads!)
        if dec_slots.len() == 1 {
            let s = dec_slots[0];
            let anchor = dec_toks[0];
            let mut drafts = Vec::new();
            let maybe_match = {
                let a = self.slots[s].as_ref().unwrap();
                let room = a
                    .max_new
                    .saturating_sub(a.generated.len())
                    .saturating_sub(1);
                let ctx_room = self
                    .eng
                    .opts
                    .max_ctx
                    .saturating_sub(self.eng.sessions[s].n_seen + 1);
                let max_d = room.min(ctx_room).min(MAX_BATCH_SLOTS - 1);
                if a.samp.is_greedy() && a.matcher.is_none() && max_d >= 2 {
                    a.copy_proposer.as_ref().and_then(|cp| {
                        cp.propose(
                            &[],
                            max_d,
                            false,
                            false,
                            |t| !a.ignore_eos && a.eos_ids.contains(&t),
                            &mut drafts,
                        )
                    })
                } else {
                    None
                }
            };
            if let Some(cm) = maybe_match.filter(|_| drafts.len() >= 2) {
                let pos0 = self.eng.sessions[s].n_seen;
                let mut window = Vec::with_capacity(1 + drafts.len());
                window.push(anchor);
                window.extend_from_slice(&drafts);
                if let Ok(snap) = self.eng.snapshot_sconv(s) {
                    if let Ok(logits_rows) = self.eng.verify_window(s, &window) {
                        let a = self.slots[s].as_mut().unwrap();
                        a.spec_offered += drafts.len() as i64;
                        let mut accepted = 0usize;
                        let mut emitted = Vec::new();
                        let mut stop_reason: Option<&'static str> = None;
                        for (i, row) in logits_rows.iter().enumerate() {
                            let tok = sample_from_logits(row, &a.samp, &a.generated, &mut a.rng);
                            if !a.ignore_eos && a.eos_ids.contains(&tok) {
                                stop_reason = Some("stop");
                                break;
                            }
                            emitted.push(tok);
                            a.generated.push(tok);
                            if let Some(cp) = a.copy_proposer.as_mut() {
                                cp.push(tok);
                            }
                            if a.generated.len() >= a.max_new {
                                stop_reason = Some("length");
                                break;
                            }
                            if i < drafts.len() && tok == drafts[i] {
                                accepted += 1;
                                a.spec_accepted += 1;
                            } else {
                                break;
                            }
                        }
                        if let Some(cp) = a.copy_proposer.as_mut() {
                            cp.observe(&cm, drafts.len(), accepted, true);
                        }
                        // Rewind ShortConv + KV cleanly if any draft was rejected
                        if accepted < drafts.len() {
                            let _ = self.eng.restore_sconv(s, &snap, pos0);
                            if !window[..=accepted].is_empty() {
                                let _ =
                                    self.eng.prefill_chunk(s, &window[..=accepted], false, None);
                            }
                        }
                        let is_b = a.is_batch;
                        for &t in &emitted {
                            if is_b {
                                writeln!(out, "BT {s} {t}")?;
                            } else {
                                write_token_line(out, t)?;
                            }
                        }
                        out.flush()?;
                        if let Some(reason) = stop_reason {
                            self.finish_slot(s, reason, out)?;
                        } else if let Some(&last_t) = emitted.last() {
                            self.slots[s].as_mut().unwrap().next_tok = Some(last_t);
                        }
                        self.interleaver
                            .on_decode_work(dec_t0.elapsed().as_secs_f64() * 1000.0);
                        return Ok(());
                    }
                }
            }
        }

        match self.eng.decode_slots(&dec_slots, &dec_toks) {
            Ok(logits_batch) => {
                let mut to_finish: Vec<(usize, &'static str)> = Vec::new();
                for (&s, logits) in dec_slots.iter().zip(logits_batch.iter()) {
                    let a = self.slots[s].as_mut().unwrap();
                    let tok = sample_or_grammar(
                        logits,
                        &a.samp,
                        &a.generated,
                        &mut a.rng,
                        a.matcher.as_ref(),
                    );
                    match tok {
                        None => to_finish.push((s, "stop")),
                        Some(t) => {
                            if !a.ignore_eos && a.eos_ids.contains(&t) {
                                to_finish.push((s, "stop"));
                            } else {
                                if let Some(m) = a.matcher.as_mut() {
                                    let _ = m.advance(t as u32);
                                }
                                if let Some(cp) = a.copy_proposer.as_mut() {
                                    cp.push(t);
                                }
                                a.generated.push(t);
                                if a.is_batch {
                                    writeln!(out, "BT {s} {t}")?;
                                } else {
                                    write_token_line(out, t)?;
                                }
                                if a.generated.len() >= a.max_new {
                                    to_finish.push((s, "length"));
                                } else {
                                    a.next_tok = Some(t);
                                }
                            }
                        }
                    }
                }
                out.flush()?;
                for (s, reason) in to_finish {
                    self.finish_slot(s, reason, out)?;
                }
            }
            Err(e) => {
                for &s in &dec_slots {
                    let is_b = self.slots[s].as_ref().is_some_and(|a| a.is_batch);
                    self.slots[s] = None;
                    if is_b {
                        writeln!(out, "BERR {s} {e}")?;
                    } else {
                        writeln!(out, "ERR {e}")?;
                    }
                }
                out.flush()?;
            }
        }
        self.interleaver
            .on_decode_work(dec_t0.elapsed().as_secs_f64() * 1000.0);
        Ok(())
    }

    fn evict_idle(&mut self, _now: Instant, out: &mut dyn Write) -> io::Result<()> {
        let mask = self.active_mask();
        let evicted = self.eng.evict_expired_idle(&mask);
        for s in evicted {
            writeln!(out, "BEVICT {s}")?;
            self.mem_dirty = true;
        }
        out.flush()
    }

    fn take_mem_dirty(&mut self) -> bool {
        std::mem::replace(&mut self.mem_dirty, false)
    }

    fn total_tokens(&self) -> usize {
        self.eng.total_kv_tokens()
    }

    fn idle_evict_enabled(&self) -> bool {
        self.eng.opts.kv_idle_evict_s > 0
    }

    fn note_cancel(&mut self, slot: usize, out: &mut dyn Write) -> io::Result<()> {
        if slot < self.slots.len() {
            self.finish_slot(slot, "stop", out)?;
        }
        Ok(())
    }

    fn note_stop(&mut self, out: &mut dyn Write) -> io::Result<()> {
        self.finish_slot(0, "stop", out)
    }

    fn emit_mem(&self, out: &mut dyn Write) -> io::Result<()> {
        let m = self.eng.mem_figures();
        let pf = probe_mem_figures();
        let to_mib = |b: usize| (b as u64) / (1024 * 1024);
        let fields = [
            ("weights", to_mib(m.weights)),
            ("kv", to_mib(m.kv)),
            ("scratch", to_mib(m.scratch)),
            ("fp", pf.fp_mib),
            ("rss_kib", pf.rss_kib),
            ("gtt_kib", pf.gtt_kib),
        ];
        write_mem_line(out, &fields)
    }

    fn emit_pool(&self, out: &mut dyn Write) -> io::Result<()> {
        let (cells, free, main, slots, kv_mib) = self.pool_report();
        write_pool_line(out, cells, free, main, &slots, kv_mib)
    }
}

/// CLI entrypoint for `talus-cli --model <inkling2.gguf> ...`.
pub fn run(argv: &[String], parse_ids: fn(&str) -> std::result::Result<Vec<i32>, String>) -> i32 {
    let cli = match parse_args(argv) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let opts = Inkling2Options {
        model_path: cli.model.clone(),
        max_ctx: cli.max_context,
        max_chunk: cli.max_chunk,
        batch_slots: cli.batch,
        kv_pool_tokens: cli.kv_pool_tokens,
        kv_grow: cli.kv_grow,
        kv_format: cli.kv_format,
        kv_idle_evict_s: cli.kv_idle_evict_s,
    };
    let eng = match Inkling2Engine::open(opts) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("talus-inkling2: open failed: {e}");
            return 1;
        }
    };
    let eos_ids = if cli.eos_ids.is_empty() {
        vec![eng.meta().eos_token_id]
    } else {
        cli.eos_ids.clone()
    };

    if cli.serve {
        let grammar_ctx = GrammarCtx::load(&cli.model, eng.meta().vocab_unpadded, &eos_ids).ok();
        let has_grammar = grammar_ctx.is_some();
        let vision = cli
            .mmproj
            .as_deref()
            .and_then(|p| Inkling2Vision::open(p, 512 * 1024 * 1024).ok());
        let vrow = vision.as_ref().map(Inkling2Vision::vrow_line);
        let kv_str = if cli.kv_format == TKI_KV_INT8 {
            "int8"
        } else {
            "f16"
        };
        let info = format!(
            "INFO engine=inkling2 arch={} visits={} batch_slots={} slot_cache=1 kv={} grammar={}",
            eng.meta().arch,
            eng.meta().n_visits,
            eng.sessions.len(),
            kv_str,
            if has_grammar { "json_schema" } else { "none" }
        );
        let ready = format!("{} stop", eng.opts.max_ctx);
        let mut backend = Inkling2Backend::new(eng, eos_ids, grammar_ctx, vision);
        let startup = ServeStartup {
            info: &info,
            vrow: vrow.as_deref(),
            ready: &ready,
        };
        let input = Arc::new(InputQueue::new());
        input.attach_stdin();
        let mut stdout = io::stdout().lock();
        if let Err(e) = serve_batched_stdio(
            &mut backend,
            &input,
            &mut stdout,
            &startup,
            LoopTimers::default(),
        ) {
            eprintln!("talus-inkling2: serve error: {e}");
            return 1;
        }
        return 0;
    }

    // One-shot --tokens generation mode
    let tok_str = match cli.tokens.as_deref() {
        Some(s) => s,
        None => {
            eprintln!("talus-inkling2: pass --serve or --tokens <id1,id2,...>");
            return 2;
        }
    };
    let prompt = match parse_ids(tok_str) {
        Ok(v) if !v.is_empty() => v,
        Ok(_) => {
            eprintln!("talus-inkling2: empty --tokens");
            return 2;
        }
        Err(e) => {
            eprintln!("talus-inkling2: {e}");
            return 2;
        }
    };
    let mut eng = eng;
    let t0 = Instant::now();
    let mut logits = Vec::new();
    let chunk = eng.opts.max_chunk;
    let mut pos = 0usize;
    while pos < prompt.len() {
        let end = (pos + chunk).min(prompt.len());
        let last = end == prompt.len();
        match eng.prefill_chunk(0, &prompt[pos..end], last, None) {
            Ok(Some(l)) => logits = l,
            Ok(None) => {}
            Err(e) => {
                eprintln!("talus-inkling2: prefill failed: {e}");
                return 1;
            }
        }
        pos = end;
    }
    let pf_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let samp = SampCfg {
        temp: 0.0,
        ..SampCfg::default()
    };
    let mut rng = Mt19937_64::default();
    rng.seed(0);
    let mut gen = Vec::new();
    let t_dec = Instant::now();
    for step in 0..cli.max_new {
        let tok = sample_from_logits(&logits, &samp, &gen, &mut rng);
        if eos_ids.contains(&tok) {
            break;
        }
        gen.push(tok);
        if step + 1 < cli.max_new {
            match eng.decode_slots(&[0], &[tok]) {
                Ok(mut v) => logits = v.remove(0),
                Err(e) => {
                    eprintln!("talus-inkling2: decode failed: {e}");
                    return 1;
                }
            }
        }
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let ids_str: Vec<String> = gen.iter().map(ToString::to_string).collect();
    println!("{}", ids_str.join(","));
    eprintln!(
        "inkling2: prompt={} ({:.1} ms, {:.1} tok/s), gen={} ({:.1} ms, {:.1} tok/s)",
        prompt.len(),
        pf_ms,
        prompt.len() as f64 / (pf_ms / 1000.0).max(1e-6),
        gen.len(),
        dec_ms,
        gen.len() as f64 / (dec_ms / 1000.0).max(1e-6)
    );
    0
}
