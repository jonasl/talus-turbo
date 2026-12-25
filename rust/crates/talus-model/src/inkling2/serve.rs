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
    parse_gen_line, write_badm_line, write_bdone_line, write_bevict_line, write_bpdone_line,
    write_bpp_line, write_bresume_line, write_bt_line, write_done_line, write_evict_reply,
    write_mem_line, write_pool_line, write_pp_line, write_resume_line, write_shrunk_line,
    write_slot_err_line, write_token_line, DecodeInterleaver, DoneStats, InputQueue, PrefillCand,
    PrefillScheduler,
};
use talus_spec::confpre::ConfPrefix;
use talus_spec::sampling::{sample_from_logits, Mt19937_64, SampCfg};
use talus_spec::{copy_cfg_from_env, copy_enabled, CopyProposer};
use talus_state::session_file::{format_restored_line, format_saved_line};
use talus_text::json_grammar::Matcher;

use crate::grammar::{self, GrammarCtx};
use crate::inkling2::engine::{
    Inkling2Engine, Inkling2Options, MAX_BATCH_SLOTS, MAX_VERIFY_TOKENS,
};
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
    conv_cache_mib: usize,
    conv_cache_slots: usize,
    dspark: Option<PathBuf>,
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
    let mut conv_cache_mib: usize = std::env::var("TALUS_CONV_CACHE_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let mut conv_cache_slots: usize = 4;
    let mut dspark: Option<PathBuf> = std::env::var_os("TALUS_DSPARK_GGUF")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let mut no_spec = false;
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
            "--conversation-cache-mib" => {
                let v = next(&mut i, a)?;
                conv_cache_mib = v
                    .trim()
                    .parse()
                    .map_err(|_| format!("talus-inkling2: invalid {a}: {v}"))?;
            }
            "--conversation-cache-slots" => {
                let v = next(&mut i, a)?;
                conv_cache_slots = v
                    .trim()
                    .parse()
                    .map_err(|_| format!("talus-inkling2: invalid {a}: {v}"))?;
            }
            "--dspark" | "--dspark-gguf" | "--draft" | "--drafter-weights" => {
                dspark = Some(PathBuf::from(next(&mut i, a)?));
            }
            "--dflash" | "--dflash-gguf" => {
                let p = PathBuf::from(next(&mut i, a)?);
                if crate::dspark::is_dspark_gguf(&p) || crate::inkling2::feag3::is_feag3_weights(&p)
                {
                    dspark = Some(p);
                }
            }
            "--no-spec" => no_spec = true,
            "--drafter" => {
                let v = next(&mut i, a)?;
                if v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("none") {
                    no_spec = true;
                }
            }
            // Ignore shared server/launcher flags gracefully
            "--adaptive-decode-share" | "--no-graph" | "--no-mtp" => {}
            "--vram-reserve-mib"
            | "--spec"
            | "--mtp"
            | "--mtp-gguf"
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
        conv_cache_mib,
        conv_cache_slots,
        dspark: if no_spec { None } else { dspark },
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
                return write_slot_err_line(out, slot, is_batch, &e);
            }
        };
        if parsed.prompt_ids.is_empty() {
            return write_slot_err_line(out, slot, is_batch, "empty prompt");
        }

        // Strict prefix reuse check (only safe if prompt extends seen_tokens without rewind,
        // since ShortConv-4 and SWA rings are causal/rolling). On mismatch, park the previous
        // conversation in the shared ConversationCache and attempt an exact parked prefix restore.
        let mut reuse = {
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
            let _ = self.eng.park_slot(slot);
            match self.eng.try_restore_parked(slot, &parsed.prompt_ids) {
                Ok(n) if n > 0 => {
                    reuse = n;
                    self.mem_dirty = true;
                }
                _ => {
                    if let Err(e) = self.eng.reset_slot(slot) {
                        return write_slot_err_line(out, slot, is_batch, &e.to_string());
                    }
                }
            }
        }
        if reuse > 0 {
            if is_batch {
                write_bresume_line(out, slot, reuse)?;
            } else {
                write_resume_line(out, reuse)?;
            }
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

        let mut prompt = parsed.prompt_ids;
        // For BPREFILL, prefill all but the final token so the subsequent BGEN with the same
        // prompt gets an exact (N-1) prefix hit and computes logits from the final 1 token
        // without triggering a ConversationCache park/reset/re-prefill.
        if is_prefill_only && prompt.len() > 1 {
            prompt.pop();
        }
        let max_new = if is_prefill_only {
            0
        } else {
            parsed.max_new.max(0) as usize
        };
        if is_prefill_only && reuse >= prompt.len() {
            write_bpdone_line(out, slot, prompt.len() + 1, 0.0)?;
            return Ok(());
        }

        self.slots[slot] = Some(ActiveSlot {
            is_batch,
            is_prefill_only,
            prompt,
            prefill_pos: reuse,
            prefill_t0: Instant::now(),
            admit_t0: Instant::now(),
            decode_t0: None,
            max_new,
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
                write_bpdone_line(out, slot, p_tok, st.prefill_ms)?;
            } else if st.is_batch {
                if st.spec_offered > 0 {
                    writeln!(
                        out,
                        "BDONE {slot} {gen_n} {reason} {gen_ms:.1} {} {}",
                        st.spec_accepted, st.spec_offered
                    )?;
                    out.flush()?;
                } else {
                    write_bdone_line(out, slot, gen_n, reason, gen_ms)?;
                }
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
                if self.has_active_work() {
                    write_evict_reply(out, true)?;
                } else {
                    let mask = self.active_mask();
                    let (evicted, _) = self.eng.shrink_idle(0, &mask);
                    for s in evicted {
                        write_bevict_line(out, s)?;
                    }
                    let _ = self.eng.conv_cache.clear();
                    if let Some(ref mut vis) = self.vision {
                        if vis.trim_cache(0) > 0 {
                            writeln!(out, "{}", vis.vrow_line())?;
                        }
                    }
                    write_evict_reply(out, false)?;
                    self.mem_dirty = true;
                }
            }
            SlotCommand::Save(path) => {
                let t0 = Instant::now();
                match self.eng.save_slot_file(0, std::path::Path::new(path)) {
                    Ok((n, bytes)) => {
                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                        writeln!(out, "{}", format_saved_line(n, bytes, ms))?;
                        out.flush()?;
                    }
                    Err(e) => {
                        write_slot_err_line(out, 0, false, &e.to_string())?;
                    }
                }
            }
            SlotCommand::Restore(path) => {
                let t0 = Instant::now();
                match self.eng.restore_slot_file(0, std::path::Path::new(path)) {
                    Ok((n, bytes)) => {
                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                        writeln!(out, "{}", format_restored_line(n, bytes, ms))?;
                        out.flush()?;
                        self.mem_dirty = true;
                    }
                    Err(e) => {
                        write_slot_err_line(out, 0, false, &e.to_string())?;
                    }
                }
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
                let rem_cc = (target_bytes as usize).saturating_sub(freed);
                if target_bytes == 0 || rem_cc > 0 {
                    freed += self.eng.conv_cache.evict_unpinned_bytes(rem_cc);
                }
                let mask = self.active_mask();
                let rem = (target_bytes as usize).saturating_sub(freed);
                if target_bytes == 0 || rem > 0 {
                    let (evicted, kv_freed) = self.eng.shrink_idle(rem, &mask);
                    freed += kv_freed;
                    for s in evicted {
                        write_bevict_line(out, s)?;
                    }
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
                        if a.is_prefill_only {
                            write_bpp_line(out, s, a.prefill_pos, total_prompt, ms)?;
                        } else {
                            write_pp_line(out, a.prefill_pos as i64, total_prompt as i64, ms)?;
                        }
                        if is_last {
                            a.prefill_ms = ms;
                            a.decode_t0 = Some(Instant::now());
                            if a.max_new == 0 {
                                if a.is_batch && !a.is_prefill_only {
                                    let stats = DoneStats {
                                        produced: 0,
                                        prompt_tokens: total_prompt,
                                        prompt_ms: ms,
                                        decode_ms: 0.0,
                                        finish: "length",
                                        accepted: 0,
                                        offered: 0,
                                        reuse: 0,
                                        fresh: total_prompt as i64,
                                    };
                                    write_done_line(out, &stats)?;
                                    write_badm_line(out, s, false)?;
                                    self.slots[s] = None;
                                    self.mem_dirty = true;
                                } else {
                                    self.finish_slot(s, "length", out)?;
                                }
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
                                        if a.is_batch {
                                            let stats = DoneStats {
                                                produced: 0,
                                                prompt_tokens: total_prompt,
                                                prompt_ms: ms,
                                                decode_ms: 0.0,
                                                finish: "stop",
                                                accepted: 0,
                                                offered: 0,
                                                reuse: 0,
                                                fresh: total_prompt as i64,
                                            };
                                            write_done_line(out, &stats)?;
                                            write_badm_line(out, s, false)?;
                                            self.slots[s] = None;
                                            self.mem_dirty = true;
                                        } else {
                                            self.finish_slot(s, "stop", out)?;
                                        }
                                    }
                                    Some(t) => {
                                        let hit_eos = !a.ignore_eos && a.eos_ids.contains(&t);
                                        if hit_eos {
                                            if a.is_batch {
                                                write_token_line(out, t)?;
                                                let stats = DoneStats {
                                                    produced: 1,
                                                    prompt_tokens: total_prompt,
                                                    prompt_ms: ms,
                                                    decode_ms: 0.0,
                                                    finish: "stop",
                                                    accepted: 0,
                                                    offered: 0,
                                                    reuse: 0,
                                                    fresh: total_prompt as i64,
                                                };
                                                write_done_line(out, &stats)?;
                                                write_badm_line(out, s, false)?;
                                                self.slots[s] = None;
                                                self.mem_dirty = true;
                                            } else {
                                                self.finish_slot(s, "stop", out)?;
                                            }
                                        } else {
                                            if let Some(m) = a.matcher.as_mut() {
                                                let _ = m.advance(t as u32);
                                            }
                                            if let Some(cp) = a.copy_proposer.as_mut() {
                                                cp.push(t);
                                            }
                                            a.generated.push(t);
                                            write_token_line(out, t)?;
                                            if a.is_batch {
                                                let cont = a.generated.len() < a.max_new;
                                                let stats = DoneStats {
                                                    produced: 1,
                                                    prompt_tokens: total_prompt,
                                                    prompt_ms: ms,
                                                    decode_ms: 0.0,
                                                    finish: "length",
                                                    accepted: 0,
                                                    offered: 0,
                                                    reuse: 0,
                                                    fresh: total_prompt as i64,
                                                };
                                                write_done_line(out, &stats)?;
                                                write_badm_line(out, s, cont)?;
                                                if cont {
                                                    a.next_tok = Some(t);
                                                } else {
                                                    self.slots[s] = None;
                                                    self.mem_dirty = true;
                                                }
                                            } else if a.generated.len() >= a.max_new {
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
        // Solo greedy lossless hybrid speculative verify: CopyProposer first (prompt/edit matches),
        // then generic DSpark Block-8 Recurrent Markov drafter when loaded.
        if dec_slots.len() == 1 {
            let s = dec_slots[0];
            let anchor = dec_toks[0];
            let pos0 = self.eng.sessions[s].n_seen;
            let mut drafts = Vec::new();
            let (max_d, greedy_ok, maybe_copy) = {
                let a = self.slots[s].as_ref().unwrap();
                let room = a
                    .max_new
                    .saturating_sub(a.generated.len())
                    .saturating_sub(1);
                let ctx_room = self.eng.opts.max_ctx.saturating_sub(pos0 + 1);
                let max_d = room.min(ctx_room).min(MAX_VERIFY_TOKENS - 1);
                let greedy_ok = a.samp.is_greedy() && a.matcher.is_none();
                let cm = if greedy_ok && max_d >= 2 {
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
                };
                (max_d.min(MAX_BATCH_SLOTS - 1), greedy_ok, cm)
            };
            let used_copy = maybe_copy.is_some() && drafts.len() >= 2;
            if !used_copy && greedy_ok && max_d >= 1 && self.eng.dspark.is_some() {
                if let Ok(Some((ds_ids, confs))) = self.eng.draft_dspark(s, anchor, pos0) {
                    let k = ds_ids.len().min(max_d);
                    let keep = ConfPrefix::from_env("INKLING2").keep(&confs, k, false);
                    drafts.clear();
                    drafts.extend(ds_ids.into_iter().take(keep));
                }
            }
            if !drafts.is_empty() {
                let mut window = Vec::with_capacity(1 + drafts.len());
                window.push(anchor);
                window.extend_from_slice(&drafts);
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
                    if used_copy {
                        if let (Some(cp), Some(cm)) = (a.copy_proposer.as_mut(), maybe_copy) {
                            cp.observe(&cm, drafts.len(), accepted, true);
                        }
                    } else if let Some(ref dr) = self.eng.dspark {
                        dr.record_outcome(s, accepted, drafts.len());
                    }
                    // O(1) on-GPU ShortConv-4 trace rollback + DSpark tap commit (zero re-prefill!).
                    let _ = self.eng.commit_verify(s, pos0, accepted + 1, window.len());
                    let is_b = a.is_batch;
                    for &t in &emitted {
                        if is_b {
                            write_bt_line(out, s, t)?;
                        } else {
                            write_token_line(out, t)?;
                        }
                    }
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
                                    write_bt_line(out, s, t)?;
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
            write_bevict_line(out, s)?;
            self.mem_dirty = true;
        }
        Ok(())
    }

    fn take_mem_dirty(&mut self) -> bool {
        std::mem::replace(&mut self.mem_dirty, false) || self.eng.conv_cache.take_dirty()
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
        // MEM category fields are bytes.  The process figures use the same
        // units as the other Rust engines: MiB for fp/gtt/anon and bytes for
        // file-backed pages.  In particular, do not send MiB under `weights`,
        // `kv`, `conv_cache`, or `scratch`: talus-server prices those fields as
        // bytes and would otherwise show a multi-GiB model as a few KiB.
        let fields = [
            ("weights", m.weights as u64),
            ("packed", m.packed as u64),
            ("drafter", m.drafter as u64),
            ("kv", m.kv as u64),
            ("conv_cache", m.conv_cache as u64),
            ("scratch", m.scratch as u64),
            ("fp_mib", pf.fp_mib),
            ("file_bytes", pf.file_kib.saturating_mul(1024)),
            ("gtt_mib", pf.gtt_kib >> 10),
            ("anon_mib", pf.anon_kib >> 10),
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
        conv_cache_mib: cli.conv_cache_mib,
        conv_cache_slots: cli.conv_cache_slots,
        dspark_path: cli.dspark.clone(),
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
            "INFO engine=inkling2 arch={} visits={} batch_slots={} slot_cache=1 kv={} dspark={} grammar={}",
            eng.meta().arch,
            eng.meta().n_visits,
            eng.sessions.len(),
            kv_str,
            if eng.dspark.is_some() { 1 } else { 0 },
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
    let mut spec_acc = 0usize;
    let mut spec_off = 0usize;
    let t_dec = Instant::now();
    if !logits.is_empty() && cli.max_new > 0 {
        let first = sample_from_logits(&logits, &samp, &gen, &mut rng);
        if !eos_ids.contains(&first) {
            gen.push(first);
        }
    }
    while gen.len() < cli.max_new && !gen.is_empty() {
        let anchor = *gen.last().unwrap();
        let pos0 = eng.sessions[0].n_seen;
        let room = cli.max_new - gen.len();
        let max_d = room
            .saturating_sub(1)
            .min(eng.opts.max_ctx.saturating_sub(pos0 + 1))
            .min(MAX_BATCH_SLOTS - 1);
        if eng.dspark.is_some() && max_d >= 1 {
            let (ds_ids, confs) = match eng.draft_dspark(0, anchor, pos0) {
                Ok(Some(v)) => v,
                Ok(None) => (Vec::new(), Vec::new()),
                Err(e) => {
                    eprintln!("talus-inkling2: dspark draft failed: {e}");
                    return 1;
                }
            };
            let k = ds_ids.len().min(max_d);
            let keep = ConfPrefix::from_env("INKLING2").keep(&confs, k, false);
            let drafts: Vec<i32> = ds_ids.into_iter().take(keep).collect();
            let mut window = Vec::with_capacity(1 + drafts.len());
            window.push(anchor);
            window.extend_from_slice(&drafts);
            let rows = match eng.verify_window(0, &window) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("talus-inkling2: verify failed: {e}");
                    return 1;
                }
            };
            spec_off += drafts.len();
            let mut accepted = 0usize;
            let mut stopped = false;
            for (i, lg) in rows.iter().enumerate() {
                let tok = sample_from_logits(lg, &samp, &gen, &mut rng);
                if eos_ids.contains(&tok) {
                    stopped = true;
                    break;
                }
                gen.push(tok);
                if gen.len() >= cli.max_new {
                    stopped = true;
                    break;
                }
                if i < drafts.len() && tok == drafts[i] {
                    accepted += 1;
                    spec_acc += 1;
                } else {
                    break;
                }
            }
            if let Some(ref dr) = eng.dspark {
                dr.record_outcome(0, accepted, drafts.len());
            }
            let _ = eng.commit_verify(0, pos0, accepted + 1, window.len());
            if stopped {
                break;
            }
        } else {
            let tok = match eng.decode_slots(&[0], &[anchor]) {
                Ok(v) => sample_from_logits(&v[0], &samp, &gen, &mut rng),
                Err(e) => {
                    eprintln!("talus-inkling2: decode failed: {e}");
                    return 1;
                }
            };
            if eos_ids.contains(&tok) {
                break;
            }
            gen.push(tok);
        }
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let ids_str: Vec<String> = gen.iter().map(ToString::to_string).collect();
    println!("{}", ids_str.join(","));
    if spec_off > 0 {
        eprintln!(
            "inkling2: dspark accepted {spec_acc}/{spec_off} ({:.1}%)",
            (spec_acc as f64) * 100.0 / (spec_off as f64)
        );
    }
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
