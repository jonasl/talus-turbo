//! Pure-Rust Inkling-2-Mini CLI & unified multi-slot stdio serving backend.
//!
//! Rides `talus_sched::batch::serve_batched_stdio` (`BatchedEngineBackend`), `PrefillScheduler`,
//! `DecodeInterleaver`, `talus_model::grammar::GrammarCtx`, and `talus_spec::sampling`.

use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use talus_core_api::KvFormat;
use talus_mem::probe::{parse_meminfo, probe_mem_figures};
use talus_sched::{
    batch::{serve_batched_stdio, BatchedEngineBackend, LoopTimers, ServeStartup, SlotCommand},
    parse_gen_line, write_badm_line, write_bdone_line, write_bevict_line, write_bp_err_line,
    write_bpadmit_line, write_bpdone_line, write_bpp_line, write_bpresume_line, write_bpt_line,
    write_bt_line, write_done_line, write_evict_reply, write_mem_line, write_pool_line,
    write_pp_line, write_resume_line, write_shrunk_line, write_slot_err_line, write_token_line,
    BatchDraftStats, BatchPrefillDoneStats, DecodeInterleaver, DoneStats, FinishReason, InputQueue,
    PrefillCand, PrefillScheduler,
};
use talus_spec::confpre::ConfPrefix;
use talus_spec::copy::{adaptive_copy_window_cap, copy_env_f64, CopyMatch};
use talus_spec::sampling::{
    decide_sparse_row, draw_dist_sparse, make_dist_sparse, sample_from_logits, Mt19937_64, SampCfg,
    SpecRowDecision,
};
use talus_spec::tree::SpecTree;
use talus_spec::{copy_cfg_from_env, copy_enabled, CopyProposer};
use talus_state::session_file::{
    format_restored_line, format_saved_line, format_serr_line, SessionError, SessionStatus,
};
use talus_text::json_grammar::{mask_has, Matcher};

use crate::grammar::{self, GrammarCtx};
use crate::inkling2::engine::{
    Inkling2Engine, Inkling2Options, MAX_BATCH_SLOTS, MAX_VERIFY_TOKENS,
};
use crate::inkling2::feag3::FEAG3_MAX_DRAFT_K;
use crate::inkling2::ffi::TKI_KV_F16;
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
    temp: f32,
    top_p: f32,
    top_k: i32,
    min_p: f32,
    seed: u64,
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
    let mut temp: f32 = 0.0;
    let mut top_p: f32 = 1.0;
    let mut top_k: i32 = 0;
    let mut min_p: f32 = 0.0;
    let mut seed: u64 = 0;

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
                let v = next(&mut i, a)?;
                let parsed = KvFormat::parse(&v).map_err(|e| format!("talus-inkling2: {e}"))?;
                kv_format = parsed.tki_abi_id().ok_or_else(|| {
                    format!(
                        "talus-inkling2: unsupported --kv format '{}' (expected fp16|int8|q4_0|rht_k4v4|rht_k4v2|rht_k2v2)",
                        parsed.as_str()
                    )
                })?;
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
            "--greedy" => temp = 0.0,
            "--temp" | "--temperature" => {
                let v = next(&mut i, a)?;
                temp = v
                    .trim()
                    .parse()
                    .map_err(|_| format!("talus-inkling2: invalid {a}: {v}"))?;
            }
            "--top-p" => {
                let v = next(&mut i, a)?;
                top_p = v
                    .trim()
                    .parse()
                    .map_err(|_| format!("talus-inkling2: invalid {a}: {v}"))?;
            }
            "--top-k" => {
                let v = next(&mut i, a)?;
                top_k = v
                    .trim()
                    .parse()
                    .map_err(|_| format!("talus-inkling2: invalid {a}: {v}"))?;
            }
            "--min-p" => {
                let v = next(&mut i, a)?;
                min_p = v
                    .trim()
                    .parse()
                    .map_err(|_| format!("talus-inkling2: invalid {a}: {v}"))?;
            }
            "--seed" => {
                let v = next(&mut i, a)?;
                seed = v
                    .trim()
                    .parse()
                    .map_err(|_| format!("talus-inkling2: invalid {a}: {v}"))?;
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
        temp,
        top_p,
        top_k,
        min_p,
        seed,
    })
}

fn protocol_error_text(msg: &str) -> &str {
    msg.strip_prefix("ERR ")
        .or_else(|| msg.strip_prefix("BERR "))
        .unwrap_or(msg)
}

fn write_start_error(
    out: &mut dyn Write,
    slot: usize,
    is_bprefill: bool,
    msg: &str,
) -> io::Result<()> {
    if is_bprefill {
        write_bp_err_line(out, slot, protocol_error_text(msg))
    } else {
        // BGEN is admitted on the control lines; its errors must be ERR, not a slot-routed BERR.
        write_slot_err_line(out, slot, false, protocol_error_text(msg))
    }
}

fn write_session_error(out: &mut dyn Write, status: SessionStatus, why: &str) -> io::Result<()> {
    writeln!(
        out,
        "{}",
        format_serr_line(status.error, status.published, why)
    )?;
    out.flush()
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

struct SpecVerifyOutcome {
    accepted: usize,
    emitted: Vec<i32>,
    stop_reason: Option<&'static str>,
}

/// Lossless speculative verification over `logits_rows` (`drafts.len() + 1` rows).
///
/// Supports greedy (`samp.is_greedy()`), exact lossless sampled rejection sampling
/// (`temperature > 0` via `make_dist_sparse` + `decide_sparse_row` with either full stochastic
/// proposal `q_draft` (`min(1, p/q)`, residual `max(0, p - q)`) or point-mass `q(draft) = 1`),
/// and optional JSON-schema grammar masking (`matcher`, advancing on each emitted token).
#[allow(clippy::too_many_arguments)]
fn verify_spec_rows(
    logits_rows: &[Vec<f32>],
    drafts: &[i32],
    q_draft: Option<&[Vec<(i32, f64)>]>,
    samp: &SampCfg,
    generated: &mut Vec<i32>,
    rng: &mut Mt19937_64,
    mut matcher: Option<&mut Matcher>,
    ignore_eos: bool,
    eos_ids: &[i32],
    max_new: usize,
) -> SpecVerifyOutcome {
    let is_sampled = !samp.is_greedy();
    let mut accepted = 0usize;
    let mut emitted = Vec::with_capacity(logits_rows.len());
    let mut stop_reason: Option<&'static str> = None;
    let mut idx = Vec::new();
    let mut probs = Vec::new();
    let mut masked = Vec::new();
    let vocab_len = logits_rows.first().map_or(0, Vec::len);
    let mut q_dense = if is_sampled && q_draft.is_some() {
        vec![0.0f64; vocab_len]
    } else {
        Vec::new()
    };

    for (i, row) in logits_rows.iter().enumerate() {
        let is_draft_row = i < drafts.len();
        let (tok_opt, row_accepted) = if is_draft_row && is_sampled {
            let q_row_opt = q_draft.and_then(|qr| qr.get(i));
            if let Some(qr) = q_row_opt {
                for &(tid, qp) in qr {
                    if let Some(slot) = q_dense.get_mut(tid as usize) {
                        *slot = qp;
                    }
                }
            }
            let res = {
                let q_lookup =
                    |tid: i32| -> f64 { q_dense.get(tid as usize).copied().unwrap_or(0.0) };
                let q_at: Option<&dyn Fn(i32) -> f64> = if q_row_opt.is_some() {
                    Some(&q_lookup)
                } else {
                    None
                };
                if let Some(m) = matcher.as_deref() {
                    let mask = m.mask();
                    masked.clear();
                    let mut any_allowed = false;
                    for (tid, &v) in row.iter().enumerate() {
                        if mask_has(&mask, tid) {
                            masked.push(v);
                            any_allowed = true;
                        } else {
                            masked.push(f32::NEG_INFINITY);
                        }
                    }
                    if !any_allowed {
                        (None, false)
                    } else {
                        make_dist_sparse(
                            &masked,
                            masked.len() as i32,
                            samp,
                            generated,
                            &mut idx,
                            &mut probs,
                        );
                        match decide_sparse_row(&idx, &mut probs, drafts[i], q_at, rng) {
                            SpecRowDecision::Accept
                                if drafts[i] >= 0 && mask_has(&mask, drafts[i] as usize) =>
                            {
                                (Some(drafts[i]), true)
                            }
                            SpecRowDecision::Reject(t) if t >= 0 && mask_has(&mask, t as usize) => {
                                (Some(t), false)
                            }
                            _ => (sample_or_grammar(row, samp, generated, rng, Some(m)), false),
                        }
                    }
                } else {
                    make_dist_sparse(row, row.len() as i32, samp, generated, &mut idx, &mut probs);
                    match decide_sparse_row(&idx, &mut probs, drafts[i], q_at, rng) {
                        SpecRowDecision::Accept => (Some(drafts[i]), true),
                        SpecRowDecision::Reject(t) => (Some(t), false),
                    }
                }
            };
            if let Some(qr) = q_row_opt {
                for &(tid, _) in qr {
                    if let Some(slot) = q_dense.get_mut(tid as usize) {
                        *slot = 0.0;
                    }
                }
            }
            res
        } else {
            let t_opt = sample_or_grammar(row, samp, generated, rng, matcher.as_deref());
            let acc = is_draft_row && t_opt == Some(drafts[i]);
            (t_opt, acc)
        };

        let Some(tok) = tok_opt else {
            stop_reason = Some("stop");
            break;
        };
        if !ignore_eos && eos_ids.contains(&tok) {
            stop_reason = Some("stop");
            break;
        }
        if let Some(m) = matcher.as_deref_mut() {
            let _ = m.advance(tok as u32);
        }
        emitted.push(tok);
        generated.push(tok);
        if generated.len() >= max_new {
            stop_reason = Some("length");
            break;
        }
        if row_accepted {
            accepted += 1;
        } else {
            break;
        }
    }

    SpecVerifyOutcome {
        accepted,
        emitted,
        stop_reason,
    }
}

/// Tree-mode configuration for native `FEAG3M01` sub-linear MoE speculative decoding.
#[derive(Clone, Copy, Debug)]
struct TreeSpecCfg {
    enabled_greedy: bool,
    enabled_sampled: bool,
    max_nodes: usize,
    branch_p2_thr: f32,
    dt_ms: f32,
}

impl TreeSpecCfg {
    fn from_env() -> Self {
        let parse_flag = |k: &str, default: bool| -> bool {
            std::env::var(k)
                .ok()
                .map(|v| {
                    !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false"))
                })
                .unwrap_or(default)
        };
        let enabled = parse_flag("TALUS_INKLING2_TREE", true);
        // On 128-expert MoE, linear Leviathan already achieves 1 - TV(p, q) at temp=1.0 while each
        // extra tree node adds ~5.4 ms of MoE weights; keep sampled tree opt-in via TREE_SAMPLED=1.
        let enabled_sampled = parse_flag("TALUS_INKLING2_TREE_SAMPLED", false);
        let max_nodes = std::env::var("TALUS_INKLING2_TREE_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(2, 16);
        let branch_p2_thr = std::env::var("TALUS_INKLING2_TREE_P2")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0 && *v < 1.0)
            .unwrap_or(0.30);
        let dt_ms = std::env::var("TALUS_INKLING2_TREE_DT")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(6.2);
        Self {
            enabled_greedy: enabled,
            enabled_sampled,
            max_nodes,
            branch_p2_thr,
            dt_ms,
        }
    }
}

struct TreeVerifyOutcome {
    accepted: usize,
    path_nodes: Vec<usize>,
    path_tokens: Vec<i32>,
    emitted: Vec<i32>,
    stop_reason: Option<&'static str>,
}

/// Lossless tree speculative verification over `logits_rows` (`tree.len()` rows) walking only
/// the winning root-to-leaf path so repetition penalties (`generated`) and JSON grammar masks
/// (`matcher`) remain 100% exact at every depth.
///
/// Supports greedy (`samp.is_greedy()`) and exact lossless hybrid Leviathan + residual
/// without-replacement multi-branch verification (`temperature > 0`).
#[allow(clippy::too_many_arguments)]
fn verify_tree_rows(
    logits_rows: &[Vec<f32>],
    tree: &SpecTree,
    q_rows: Option<&[Option<Vec<(i32, f64)>>]>,
    samp: &SampCfg,
    generated: &mut Vec<i32>,
    rng: &mut Mt19937_64,
    mut matcher: Option<&mut Matcher>,
    ignore_eos: bool,
    eos_ids: &[i32],
    max_new: usize,
) -> TreeVerifyOutcome {
    let is_sampled = !samp.is_greedy();
    let mut path_nodes = vec![0usize];
    let mut path_tokens = vec![tree.tokens[0]];
    let mut emitted = Vec::with_capacity(tree.len());
    let mut stop_reason: Option<&'static str> = None;
    let mut idx = Vec::new();
    let mut probs = Vec::new();
    let mut masked = Vec::new();
    let mut cur = 0usize;

    loop {
        let row = &logits_rows[cur];
        let cur_i32 = cur as i32;
        let children: Vec<usize> = ((cur + 1)..tree.len())
            .filter(|&c| tree.parent[c] == cur_i32)
            .collect();

        let (tok_opt, matched_child) = if !is_sampled || children.is_empty() {
            let t_opt = sample_or_grammar(row, samp, generated, rng, matcher.as_deref());
            let mc =
                t_opt.and_then(|tok| children.iter().copied().find(|&c| tree.tokens[c] == tok));
            (t_opt, mc)
        } else {
            // Build exact sparse target distribution `p` (with optional grammar mask + penalties).
            let any_allowed = if let Some(m) = matcher.as_deref() {
                let mask = m.mask();
                masked.clear();
                let mut ok = false;
                for (tid, &v) in row.iter().enumerate() {
                    if mask_has(&mask, tid) {
                        masked.push(v);
                        ok = true;
                    } else {
                        masked.push(f32::NEG_INFINITY);
                    }
                }
                if ok {
                    make_dist_sparse(
                        &masked,
                        masked.len() as i32,
                        samp,
                        generated,
                        &mut idx,
                        &mut probs,
                    );
                }
                ok
            } else {
                make_dist_sparse(row, row.len() as i32, samp, generated, &mut idx, &mut probs);
                true
            };
            if !any_allowed || idx.is_empty() {
                (None, None)
            } else {
                let mut start_child = 0usize;
                let mut accepted_child: Option<usize> = None;

                // Hybrid Leviathan test on primary child c0 when proposal `q_rows[cur]` is present.
                if let Some(Some(q_row)) = q_rows.and_then(|qr| qr.get(cur)) {
                    let c0 = children[0];
                    let d0 = tree.tokens[c0];
                    let q_d0 = q_row
                        .iter()
                        .find(|&&(id, _)| id == d0)
                        .map(|&(_, qp)| qp)
                        .unwrap_or(0.0);
                    if q_d0 > 0.0 {
                        let p_d0 = idx
                            .iter()
                            .position(|&id| id == d0)
                            .map(|k| probs[k])
                            .unwrap_or(0.0);
                        let accept_prob = if p_d0 >= q_d0 { 1.0 } else { p_d0 / q_d0 };
                        if accept_prob >= 1.0 || rng.uniform_01() < accept_prob {
                            accepted_child = Some(c0);
                        } else {
                            if q_row.len() <= 16 {
                                for (k, &id) in idx.iter().enumerate() {
                                    let qv = q_row
                                        .iter()
                                        .find(|&&(qid, _)| qid == id)
                                        .map(|&(_, qp)| qp)
                                        .unwrap_or(0.0);
                                    probs[k] = (probs[k] - qv).max(0.0);
                                }
                            } else {
                                let mut q_sorted = q_row.clone();
                                q_sorted.sort_unstable_by_key(|&(id, _)| id);
                                for (k, &id) in idx.iter().enumerate() {
                                    let qv = q_sorted
                                        .binary_search_by_key(&id, |&(qid, _)| qid)
                                        .map(|j| q_sorted[j].1)
                                        .unwrap_or(0.0);
                                    probs[k] = (probs[k] - qv).max(0.0);
                                }
                            }
                            start_child = 1;
                        }
                    }
                }

                // Exact without-replacement residual verification on backup sibling branches.
                if let Some(c) = accepted_child {
                    (Some(tree.tokens[c]), Some(c))
                } else {
                    let mut rem_sum: f64 = probs.iter().sum();
                    for &c in &children[start_child..] {
                        if rem_sum <= 0.0 {
                            break;
                        }
                        let c_tok = tree.tokens[c];
                        let mut p_c = 0.0f64;
                        let mut pos_c: Option<usize> = None;
                        for (k, &id) in idx.iter().enumerate() {
                            if id == c_tok {
                                p_c = probs[k];
                                pos_c = Some(k);
                                break;
                            }
                        }
                        if p_c <= 0.0 {
                            continue;
                        }
                        if p_c >= rem_sum || rng.uniform_01() * rem_sum < p_c {
                            accepted_child = Some(c);
                            break;
                        }
                        if let Some(k) = pos_c {
                            probs[k] = 0.0;
                        }
                        rem_sum = (rem_sum - p_c).max(0.0);
                    }
                    if let Some(c) = accepted_child {
                        (Some(tree.tokens[c]), Some(c))
                    } else {
                        let bonus = if rem_sum > 0.0 {
                            draw_dist_sparse(&idx, &probs, rem_sum, rng)
                        } else {
                            // Rebuild clean target distribution if residual vanished due to rounding.
                            sample_or_grammar(row, samp, generated, rng, matcher.as_deref())
                                .unwrap_or(idx[0])
                        };
                        (Some(bonus), None)
                    }
                }
            }
        };

        let Some(tok) = tok_opt else {
            stop_reason = Some("stop");
            break;
        };
        if !ignore_eos && eos_ids.contains(&tok) {
            stop_reason = Some("stop");
            break;
        }
        if let Some(m) = matcher.as_deref_mut() {
            let _ = m.advance(tok as u32);
        }
        emitted.push(tok);
        generated.push(tok);
        if generated.len() >= max_new {
            stop_reason = Some("length");
            break;
        }
        if let Some(next_node) = matched_child {
            path_nodes.push(next_node);
            path_tokens.push(tok);
            cur = next_node;
        } else {
            break;
        }
    }

    let accepted = path_nodes.len() - 1;
    TreeVerifyOutcome {
        accepted,
        path_nodes,
        path_tokens,
        emitted,
        stop_reason,
    }
}

/// Adaptive long-span prompt-copy proposer for Inkling-2 / Neutrino-2:
/// uses `choose_len` + `adaptive_copy_window_cap` (8 -> 16 -> 32) so verbatim edits scale up to
/// 32-token verify windows while short/uncertain matches clamp tightly, and chains copy matches
/// directly after `FEAG3M01` drafts across edit boundaries.
struct AdaptiveCopy {
    cp: CopyProposer,
    row_cost: f64,
    min_gain: f64,
    base_rows: usize,
    mid_rows: usize,
    wide_q: f64,
    chain: bool,
    long_ok: bool,
    last_accepted_run: usize,
    reject_streak: u32,
}

impl AdaptiveCopy {
    fn new(prompt_ids: &[i32]) -> Self {
        let flag = |n: &str| copy_env_f64(n).is_none_or(|v| v != 0.0);
        let mut cp = CopyProposer::new(copy_cfg_from_env());
        cp.sync(prompt_ids);
        cp.begin_request();
        Self {
            cp,
            // MoE verify marginal cost is sub-linear across m=8..32 (~3.5 ms/row on ~25 ms base -> 0.14).
            row_cost: copy_env_f64("ROWCOST").unwrap_or(0.14).max(0.0),
            min_gain: copy_env_f64("GAIN").unwrap_or(0.03),
            base_rows: 8,
            mid_rows: 16,
            wide_q: copy_env_f64("WIDE_Q").unwrap_or(0.92),
            chain: flag("CHAIN"),
            long_ok: false,
            last_accepted_run: 0,
            reject_streak: 0,
        }
    }

    #[inline]
    fn push(&mut self, tok: i32) {
        self.cp.push(tok);
    }

    fn wide_cap(&self, m: &CopyMatch, avail: usize, rows: usize) -> usize {
        let cap = if rows + avail <= self.base_rows || self.cp.accept_rate(m) >= self.wide_q {
            avail
        } else {
            avail.min(self.base_rows.saturating_sub(rows))
        };
        let cap = if !self.long_ok && rows + cap > self.mid_rows {
            cap.min(self.mid_rows.saturating_sub(rows))
        } else {
            cap
        };
        let adapt_cap = adaptive_copy_window_cap(
            m.len,
            m.resumed,
            self.base_rows,
            self.mid_rows,
            MAX_VERIFY_TOKENS,
            self.last_accepted_run,
            self.reject_streak,
            self.long_ok,
            rows,
        );
        cap.min(adapt_cap)
    }

    /// Propose standalone copy drafts (skipping neural drafter when a strong copy match hits).
    fn propose_standalone<F: Fn(i32) -> bool>(
        &self,
        cap: usize,
        is_sampled: bool,
        is_eos: F,
        out: &mut Vec<i32>,
    ) -> Option<CopyMatch> {
        if cap < 2 {
            return None;
        }
        let m = self.cp.propose(&[], cap, is_sampled, false, is_eos, out)?;
        let k = self.cp.choose_len(
            &m,
            self.wide_cap(&m, out.len(), 1),
            self.row_cost,
            self.min_gain,
        );
        if k >= 2 {
            out.truncate(k);
            Some(m)
        } else {
            out.clear();
            None
        }
    }

    /// Chain copy tokens immediately after `tail` (neural drafts) inside the same verify window.
    fn chain_after<F: Fn(i32) -> bool>(
        &self,
        tail: &[i32],
        cap: usize,
        is_eos: F,
        out: &mut Vec<i32>,
    ) -> Option<CopyMatch> {
        if !self.chain || cap < 2 || tail.is_empty() {
            return None;
        }
        let rows = 1 + tail.len();
        let m = self.cp.propose(tail, cap, false, false, is_eos, out)?;
        let k = self.cp.choose_len(
            &m,
            self.wide_cap(&m, out.len(), rows),
            self.row_cost,
            self.min_gain,
        );
        if k >= 2 {
            out.truncate(k);
            Some(m)
        } else {
            out.clear();
            None
        }
    }

    fn observe(&mut self, m: &CopyMatch, proposed: usize, accepted: usize, chain: bool) {
        self.cp.observe(m, proposed, accepted, chain);
        if proposed == 0 {
            return;
        }
        if accepted >= proposed {
            self.reject_streak = 0;
            self.last_accepted_run = self.last_accepted_run.max(accepted + 1);
            if accepted + 1 >= self.mid_rows {
                self.long_ok = true;
            }
        } else {
            self.reject_streak = self.reject_streak.saturating_add(1);
            self.last_accepted_run = accepted + 1;
            self.long_ok = false;
        }
    }
}

struct ActiveSlot {
    is_batch: bool,
    is_prefill_only: bool,
    prompt: Vec<i32>,
    prefill_pos: usize,
    reuse: usize,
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
    copy_proposer: Option<AdaptiveCopy>,
    spec_accepted: i64,
    spec_offered: i64,
}

fn done_stats_for(
    st: &ActiveSlot,
    prompt_ms: f64,
    decode_ms: f64,
    reason: FinishReason,
) -> DoneStats {
    let prompt_tokens = st.prompt.len();
    DoneStats {
        produced: st.generated.len() as i64,
        prompt_tokens,
        prompt_ms,
        decode_ms,
        finish: reason.as_str(),
        accepted: st.spec_accepted,
        offered: st.spec_offered,
        reuse: st.reuse,
        fresh: prompt_tokens.saturating_sub(st.reuse) as i64,
    }
}

struct Inkling2Backend {
    eng: Inkling2Engine,
    eos_ids: Vec<i32>,
    grammar_ctx: Option<GrammarCtx>,
    vision: Option<Inkling2Vision>,
    slots: Vec<Option<ActiveSlot>>,
    pf_sched: PrefillScheduler,
    interleaver: DecodeInterleaver,
    tree_cfg: TreeSpecCfg,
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
            tree_cfg: TreeSpecCfg::from_env(),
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
        // Both BGEN and BPREFILL carry the real generation budget.  In particular, BPREFILL must
        // not synthesize `GEN 0`: the shared parser rejects that, and the server expects the first
        // token and BPADMIT handshake from this command.
        let parsed = match parse_gen_line(&format!("GEN {cmd_rest}")) {
            Ok(g) => g,
            Err(e) => return write_start_error(out, slot, is_prefill_only, &e),
        };
        if parsed.prompt_ids.is_empty() {
            return write_start_error(out, slot, is_prefill_only, "empty prompt");
        }

        // Strict prefix reuse check (only safe if prompt extends seen_tokens without rewind,
        // since ShortConv-4 and SWA rings are causal/rolling). If `slot` misses, first check
        // all OTHER idle slots for a zero-copy O(1) slot swap (handles solo<->batch pull-backs
        // at 32K-128K with zero D2D copy and zero RAM overhead!), then fall back to ConversationCache.
        let mut reuse = if parsed.use_cache {
            let seen = &self.eng.sessions[slot].seen_tokens;
            if !seen.is_empty()
                && parsed.prompt_ids.len() > seen.len()
                && parsed.prompt_ids[..seen.len()] == seen[..]
            {
                seen.len()
            } else {
                0
            }
        } else {
            0
        };
        if parsed.use_cache && reuse == 0 {
            let mut best_other: Option<(usize, usize)> = None;
            for (other, active) in self.slots.iter().enumerate() {
                if other == slot || active.is_some() {
                    continue;
                }
                let seen = &self.eng.sessions[other].seen_tokens;
                if !seen.is_empty()
                    && parsed.prompt_ids.len() > seen.len()
                    && parsed.prompt_ids[..seen.len()] == seen[..]
                    && best_other.is_none_or(|(_, bl)| seen.len() > bl)
                {
                    best_other = Some((other, seen.len()));
                }
            }
            if let Some((other, len)) = best_other {
                self.eng.swap_slots(slot, other);
                reuse = len;
                self.mem_dirty = true;
            }
        }
        if reuse == 0 {
            let _ = self.eng.park_slot(slot);
            if parsed.use_cache {
                if let Ok(n) = self.eng.try_restore_parked(slot, &parsed.prompt_ids) {
                    if n > 0 {
                        reuse = n;
                        self.mem_dirty = true;
                    }
                }
            }
            if reuse == 0 {
                if let Err(e) = self.eng.reset_slot(slot) {
                    return write_start_error(out, slot, is_prefill_only, &e.to_string());
                }
            }
        }
        // A generation always needs at least one uncached token from which to sample logits.  Also
        // reject an inconsistent restored state rather than advancing from a position that does not
        // match the session's actual token count.
        if reuse >= parsed.prompt_ids.len()
            || (reuse > 0 && self.eng.sessions[slot].n_seen != reuse)
        {
            if let Err(e) = self.eng.reset_slot(slot) {
                return write_start_error(out, slot, is_prefill_only, &e.to_string());
            }
            reuse = 0;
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
                        return write_start_error(
                            out,
                            slot,
                            is_prefill_only,
                            &format!("json_schema: {e}"),
                        );
                    }
                },
                None => {
                    return write_start_error(
                        out,
                        slot,
                        is_prefill_only,
                        "json_schema unavailable",
                    );
                }
            }
        } else {
            None
        };

        let copy_proposer = if copy_enabled() {
            Some(AdaptiveCopy::new(&parsed.prompt_ids))
        } else {
            None
        };

        // BPREFILL uses the slot wire from the outset.  BGEN, in contrast, is admitted through the
        // control lines and therefore reports RESUME/PP/T/DONE/BADM there.
        if is_prefill_only {
            write_bpresume_line(out, slot, reuse)?;
            if reuse > 0 {
                write_bpp_line(out, slot, reuse, parsed.prompt_ids.len(), 0.0, reuse)?;
            }
        } else if reuse > 0 {
            write_resume_line(out, reuse)?;
        }

        let started = Instant::now();
        self.slots[slot] = Some(ActiveSlot {
            is_batch,
            is_prefill_only,
            prompt: parsed.prompt_ids,
            prefill_pos: reuse,
            reuse,
            admit_t0: started,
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

    /// Close a BPREFILL admission after its prefill (and optional first token) has been produced.
    /// A continuing leg switches from BPDONE/BPADMIT to the slot's BT/BDONE protocol.
    fn admit_bprefill(
        &mut self,
        slot: usize,
        finish: FinishReason,
        cont: bool,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let stats = {
            let a = self.slots[slot].as_ref().unwrap();
            BatchPrefillDoneStats {
                prompt_tokens: a.prompt.len(),
                prefill_ms: a.prefill_ms,
                decode_ms: 0.0,
                finish,
                reuse: a.reuse,
                fresh: a.prompt.len().saturating_sub(a.reuse),
            }
        };
        write_bpdone_line(out, slot, &stats)?;
        write_bpadmit_line(out, slot, cont)?;
        if cont {
            self.slots[slot].as_mut().unwrap().is_prefill_only = false;
        } else {
            self.slots[slot] = None;
            self.mem_dirty = true;
        }
        Ok(())
    }

    /// Close a BGEN admission on the control lines.  This is used when no first token can be
    /// produced, so no slot-level BDONE will follow.
    fn close_bgen_admission(
        &mut self,
        slot: usize,
        finish: FinishReason,
        prompt_ms: f64,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        let stats = {
            let a = self.slots[slot].as_ref().unwrap();
            done_stats_for(a, prompt_ms, 0.0, finish)
        };
        write_done_line(out, &stats)?;
        write_badm_line(out, slot, false)?;
        self.slots[slot] = None;
        self.mem_dirty = true;
        Ok(())
    }

    fn finish_slot(
        &mut self,
        slot: usize,
        reason: FinishReason,
        out: &mut dyn Write,
    ) -> io::Result<()> {
        if let Some(st) = self.slots[slot].take() {
            let gen_n = st.generated.len();
            let gen_ms = st
                .decode_t0
                .map_or(0.0, |t0| t0.elapsed().as_secs_f64() * 1000.0);
            let p_tok = st.prompt.len();
            if st.is_prefill_only {
                // A BPREFILL that ends before its first token still has to settle the server's
                // admission handshake.  No BDONE follows in this case.
                write_bpdone_line(
                    out,
                    slot,
                    &BatchPrefillDoneStats {
                        prompt_tokens: p_tok,
                        prefill_ms: st.prefill_ms,
                        decode_ms: 0.0,
                        finish: reason,
                        reuse: st.reuse,
                        fresh: p_tok.saturating_sub(st.reuse),
                    },
                )?;
                write_bpadmit_line(out, slot, false)?;
            } else if st.is_batch && st.decode_t0.is_none() {
                // BGEN is still on its control-line admission.  DONE + BADM 0 closes it without
                // leaving a slot leg for the server's pump to wait on.
                let stats = done_stats_for(&st, st.prefill_ms, gen_ms, reason);
                write_done_line(out, &stats)?;
                write_badm_line(out, slot, false)?;
            } else if st.is_batch {
                let draft = if st.spec_offered > 0 {
                    Some(BatchDraftStats {
                        accepted: st.spec_accepted.max(0) as usize,
                        offered: st.spec_offered as usize,
                    })
                } else {
                    None
                };
                write_bdone_line(out, slot, gen_n, reason, gen_ms, draft)?;
            } else {
                let stats = done_stats_for(&st, st.prefill_ms, gen_ms, reason);
                write_done_line(out, &stats)?;
            }
            self.mem_dirty = true;
        }
        Ok(())
    }

    /// Fail a slot using the protocol phase that owns it.  BPREFILL failures belong on BPERR,
    /// BGEN admission failures on the control-line ERR, and an already-admitted batch leg ends
    /// with BDONE so the server's pump cannot wait forever.
    fn fail_slot(&mut self, slot: usize, msg: &str, out: &mut dyn Write) -> io::Result<()> {
        let Some((is_bprefill, is_batch_admission, is_batch)) =
            self.slots[slot].as_ref().map(|st| {
                (
                    st.is_prefill_only,
                    st.is_batch && !st.is_prefill_only && st.decode_t0.is_none(),
                    st.is_batch,
                )
            })
        else {
            return write_slot_err_line(out, slot, false, msg);
        };
        if is_bprefill {
            self.slots[slot] = None;
            self.mem_dirty = true;
            write_bp_err_line(out, slot, msg)
        } else if is_batch_admission {
            self.slots[slot] = None;
            self.mem_dirty = true;
            write_slot_err_line(out, slot, false, msg)
        } else if is_batch {
            self.finish_slot(slot, FinishReason::Error, out)
        } else {
            self.slots[slot] = None;
            self.mem_dirty = true;
            write_slot_err_line(out, slot, false, msg)
        }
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
                self.finish_slot(0, FinishReason::Cancel, out)?;
            }
            SlotCommand::BStop(Some(s)) => {
                if s < self.slots.len() {
                    self.finish_slot(s, FinishReason::Cancel, out)?;
                }
            }
            SlotCommand::BStop(None) => {
                for s in 0..self.slots.len() {
                    self.finish_slot(s, FinishReason::Cancel, out)?;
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
                if path.is_empty() {
                    write_session_error(
                        out,
                        SessionStatus {
                            error: SessionError::Invalid,
                            published: false,
                            dir_flush_unsupported: false,
                        },
                        "missing path",
                    )?;
                } else {
                    let t0 = Instant::now();
                    match self.eng.save_slot_file(0, std::path::Path::new(path)) {
                        Ok((n, bytes)) => {
                            let ms = t0.elapsed().as_secs_f64() * 1000.0;
                            writeln!(out, "{}", format_saved_line(n, bytes, ms))?;
                            out.flush()?;
                        }
                        Err((status, why)) => write_session_error(out, status, &why)?,
                    }
                }
            }
            SlotCommand::Restore(path) => {
                if path.is_empty() {
                    write_session_error(
                        out,
                        SessionStatus {
                            error: SessionError::Invalid,
                            published: false,
                            dir_flush_unsupported: false,
                        },
                        "missing path",
                    )?;
                } else {
                    let t0 = Instant::now();
                    match self.eng.restore_slot_file(0, std::path::Path::new(path)) {
                        Ok((n, bytes)) => {
                            let ms = t0.elapsed().as_secs_f64() * 1000.0;
                            writeln!(out, "{}", format_restored_line(n, bytes, ms))?;
                            out.flush()?;
                            self.mem_dirty = true;
                        }
                        Err((status, why)) => write_session_error(out, status, &why)?,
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
                let Some((slot_str, after)) = rest.split_once(char::is_whitespace) else {
                    write_slot_err_line(out, 0, false, "BGEN: missing slot")?;
                    return Ok(true);
                };
                let Ok(slot) = slot_str.trim().parse::<usize>() else {
                    write_slot_err_line(out, 0, false, &format!("BGEN: invalid slot {slot_str}"))?;
                    return Ok(true);
                };
                if slot >= self.slots.len() {
                    write_slot_err_line(out, slot, false, &format!("slot {slot} out of range"))?;
                    return Ok(true);
                }
                if self.slots[slot].is_some() {
                    write_start_error(out, slot, false, "slot is busy")?;
                    return Ok(true);
                }
                self.start_slot(slot, true, false, after.trim_start(), out)?;
            }
            SlotCommand::BPrefill(rest) => {
                let mut parts = rest.split_whitespace();
                let Some(slot_str) = parts.next() else {
                    write_slot_err_line(out, 0, false, "BPREFILL: missing slot")?;
                    return Ok(true);
                };
                let Ok(slot) = slot_str.parse::<usize>() else {
                    write_slot_err_line(
                        out,
                        0,
                        false,
                        &format!("BPREFILL: invalid slot {slot_str}"),
                    )?;
                    return Ok(true);
                };
                if slot >= self.slots.len() {
                    write_bp_err_line(out, slot, &format!("slot {slot} out of range"))?;
                    return Ok(true);
                }
                if self.slots[slot].is_some() {
                    write_bp_err_line(out, slot, &format!("slot {slot} is busy"))?;
                    return Ok(true);
                }
                let after = rest
                    .split_once(char::is_whitespace)
                    .map(|(_, after)| after.trim_start())
                    .unwrap_or("");
                self.start_slot(slot, true, true, after, out)?;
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
                        reuse: a.reuse,
                        tail_off: a.prefill_pos.saturating_sub(a.reuse),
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
            if let Some((s, fast)) = self.pf_sched.select(&pf_cands, kv_pool_cap, active_kv) {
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
                let chunk_ms = chunk_t0.elapsed().as_secs_f64() * 1000.0;
                self.interleaver.on_prefill_work(chunk_ms, fast, has_dec);
                match res {
                    Ok(maybe_logits) => {
                        let a = self.slots[s].as_mut().unwrap();
                        a.prefill_pos += slice.len();
                        let ms = a.prefill_ms + chunk_ms;
                        a.prefill_ms = ms;
                        if a.is_prefill_only {
                            write_bpp_line(out, s, a.prefill_pos, total_prompt, ms, a.reuse)?;
                        } else {
                            // The server adds RESUME to PP's fresh-token count itself.
                            let fresh = a.prefill_pos.saturating_sub(a.reuse);
                            write_pp_line(out, fresh as i64, total_prompt as i64, ms)?;
                        }
                        if is_last {
                            a.prefill_ms = ms;
                            a.decode_t0 = Some(Instant::now());
                            if a.max_new == 0 {
                                if a.is_prefill_only {
                                    self.admit_bprefill(s, FinishReason::Length, false, out)?;
                                } else if a.is_batch {
                                    self.close_bgen_admission(s, FinishReason::Length, ms, out)?;
                                } else {
                                    self.finish_slot(s, FinishReason::Length, out)?;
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
                                        if a.is_prefill_only {
                                            self.admit_bprefill(s, FinishReason::Stop, false, out)?;
                                        } else if a.is_batch {
                                            self.close_bgen_admission(
                                                s,
                                                FinishReason::Stop,
                                                ms,
                                                out,
                                            )?;
                                        } else {
                                            self.finish_slot(s, FinishReason::Stop, out)?;
                                        }
                                    }
                                    Some(t) => {
                                        let hit_eos = !a.ignore_eos && a.eos_ids.contains(&t);
                                        if a.is_prefill_only {
                                            // BPREFILL's first token is part of the admission leg;
                                            // include it in the eventual BDONE count and grammar /
                                            // proposer history just like any other generated token.
                                            if let Some(m) = a.matcher.as_mut() {
                                                let _ = m.advance(t as u32);
                                            }
                                            if let Some(cp) = a.copy_proposer.as_mut() {
                                                cp.push(t);
                                            }
                                            a.generated.push(t);
                                            write_bpt_line(out, s, t)?;
                                            let cont = !hit_eos && a.generated.len() < a.max_new;
                                            if cont {
                                                a.next_tok = Some(t);
                                            }
                                            let finish = if hit_eos {
                                                FinishReason::Stop
                                            } else {
                                                FinishReason::Length
                                            };
                                            self.admit_bprefill(s, finish, cont, out)?;
                                        } else if hit_eos {
                                            if a.is_batch {
                                                write_token_line(out, t)?;
                                                let mut stats =
                                                    done_stats_for(a, ms, 0.0, FinishReason::Stop);
                                                stats.produced = 1;
                                                write_done_line(out, &stats)?;
                                                write_badm_line(out, s, false)?;
                                                self.slots[s] = None;
                                                self.mem_dirty = true;
                                            } else {
                                                self.finish_slot(s, FinishReason::Stop, out)?;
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
                                                let stats = done_stats_for(
                                                    a,
                                                    ms,
                                                    0.0,
                                                    FinishReason::Length,
                                                );
                                                write_done_line(out, &stats)?;
                                                write_badm_line(out, s, cont)?;
                                                if cont {
                                                    a.next_tok = Some(t);
                                                } else {
                                                    self.slots[s] = None;
                                                    self.mem_dirty = true;
                                                }
                                            } else if a.generated.len() >= a.max_new {
                                                self.finish_slot(s, FinishReason::Length, out)?;
                                            } else {
                                                a.next_tok = Some(t);
                                            }
                                        }
                                    }
                                }
                            } else if a.is_prefill_only {
                                self.admit_bprefill(s, FinishReason::Stop, false, out)?;
                            } else if a.is_batch {
                                self.close_bgen_admission(s, FinishReason::Stop, ms, out)?;
                            } else {
                                self.finish_slot(s, FinishReason::Stop, out)?;
                            }
                        }
                    }
                    Err(e) => {
                        self.fail_slot(s, &e.to_string(), out)?;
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
        // Solo lossless hybrid speculative verify (greedy, sampled temp > 0, and grammar-constrained):
        // Adaptive CopyProposer first (prompt/edit matches up to 32 tokens), then DSpark / FEAG3M01
        // (up to 11 online-gated tokens), plus FEAG3 -> CopyProposer chaining across edit boundaries!
        if dec_slots.len() == 1 {
            let s = dec_slots[0];
            let anchor = dec_toks[0];
            let pos0 = self.eng.sessions[s].n_seen;
            let mut drafts = Vec::new();
            let (max_copy_d, max_feag_d, is_sampled, maybe_copy) = {
                let a = self.slots[s].as_ref().unwrap();
                let room = a
                    .max_new
                    .saturating_sub(a.generated.len())
                    .saturating_sub(1);
                let ctx_room = self.eng.opts.max_ctx.saturating_sub(pos0 + 1);
                let max_copy_d = room.min(ctx_room).min(MAX_VERIFY_TOKENS - 1);
                let is_sampled = !a.samp.is_greedy();
                let cm = if max_copy_d >= 2 {
                    a.copy_proposer.as_ref().and_then(|cp| {
                        cp.propose_standalone(
                            max_copy_d,
                            is_sampled,
                            |t| !a.ignore_eos && a.eos_ids.contains(&t),
                            &mut drafts,
                        )
                    })
                } else {
                    None
                };
                (
                    max_copy_d,
                    max_copy_d.min(FEAG3_MAX_DRAFT_K),
                    is_sampled,
                    cm,
                )
            };
            let used_copy = maybe_copy.is_some() && drafts.len() >= 2;
            let mut feag_k = 0usize;
            let mut chain_copy: Option<(CopyMatch, usize)> = None;
            let mut q_draft_rows: Option<Vec<Vec<(i32, f64)>>> = None;
            let mut spec_tree: Option<SpecTree> = None;
            let mut tree_q_rows: Option<Vec<Option<Vec<(i32, f64)>>>> = None;
            let use_feag_tree = self.eng.dspark.as_ref().is_some_and(|d| d.is_feag3())
                && if is_sampled {
                    self.tree_cfg.enabled_sampled
                } else {
                    self.tree_cfg.enabled_greedy
                };
            if !used_copy && max_feag_d >= 1 && self.eng.dspark.is_some() {
                let mut used_sampled_feag = false;
                if is_sampled {
                    let a = self.slots[s].as_mut().unwrap();
                    let tree_cap = (max_copy_d + 1).min(self.tree_cfg.max_nodes);
                    if use_feag_tree && tree_cap >= 3 {
                        if let Ok(Some(st)) = self.eng.draft_feag_tree_sampled(
                            s,
                            anchor,
                            pos0,
                            tree_cap,
                            self.tree_cfg.branch_p2_thr,
                            &a.samp,
                            &mut a.rng,
                            a.matcher.as_ref(),
                            a.ignore_eos,
                            &a.eos_ids,
                        ) {
                            if st.tree.len() >= 2 {
                                if st.tree.is_chain() {
                                    drafts = st.tree.tokens[1..].to_vec();
                                    feag_k = drafts.len();
                                    let q_lin: Vec<Vec<(i32, f64)>> = st
                                        .q_rows
                                        .into_iter()
                                        .take(feag_k)
                                        .map(|o| o.unwrap_or_default())
                                        .collect();
                                    q_draft_rows = Some(q_lin);
                                } else {
                                    feag_k = st.tree.n_drafts();
                                    spec_tree = Some(st.tree);
                                    tree_q_rows = Some(st.q_rows);
                                }
                            }
                            used_sampled_feag = true;
                        }
                    } else if let Ok(Some(batch)) = self.eng.draft_dspark_sampled(
                        s,
                        anchor,
                        pos0,
                        max_feag_d,
                        &a.samp,
                        &mut a.rng,
                        a.matcher.as_ref(),
                        a.ignore_eos,
                        &a.eos_ids,
                    ) {
                        drafts = batch.ids;
                        feag_k = drafts.len();
                        q_draft_rows = Some(batch.q_rows);
                        used_sampled_feag = true;
                    }
                }
                if !used_sampled_feag {
                    let cp_rule = ConfPrefix::from_env("INKLING2");
                    let conf_thr = cp_rule.thr[usize::from(is_sampled)];
                    let (ign_eos, eos_ref) = {
                        let a = self.slots[s].as_ref().unwrap();
                        (a.ignore_eos, a.eos_ids.clone())
                    };
                    let tree_cap = (max_copy_d + 1).min(self.tree_cfg.max_nodes);
                    if !is_sampled && use_feag_tree && tree_cap >= 3 {
                        if let Ok(Some(tree)) = self.eng.draft_feag_tree_greedy(
                            s,
                            anchor,
                            pos0,
                            tree_cap,
                            conf_thr,
                            if conf_thr > 0.0 { 0.50 } else { 0.0 },
                            self.tree_cfg.branch_p2_thr,
                            self.tree_cfg.dt_ms,
                            ign_eos,
                            &eos_ref,
                        ) {
                            if tree.len() < 2 {
                                if let Some(ref dr) = self.eng.dspark {
                                    dr.record_outcome(s, 0, 1);
                                }
                            } else if tree.is_chain() {
                                drafts.clear();
                                drafts.extend_from_slice(&tree.tokens[1..]);
                                feag_k = drafts.len();
                            } else {
                                feag_k = tree.n_drafts();
                                spec_tree = Some(tree);
                            }
                        }
                    } else if let Ok(Some((ds_ids, confs))) = self.eng.draft_dspark(
                        s,
                        anchor,
                        pos0,
                        max_feag_d,
                        conf_thr,
                        if conf_thr > 0.0 { 0.50 } else { 0.0 },
                        ign_eos,
                        &eos_ref,
                    ) {
                        let k = ds_ids.len().min(max_feag_d);
                        let keep = cp_rule.keep(&confs, k, is_sampled);
                        // On MoE targets, m=2 verify costs ~1.45x plain m=1 decode; skip verify if
                        // the drafter itself reports <50% confidence on token 0 (and decay EMA).
                        let skip_low_conf = cp_rule.cuts(is_sampled)
                            && keep <= 1
                            && confs.first().copied().unwrap_or(1.0) < 0.50;
                        drafts.clear();
                        if skip_low_conf {
                            if let Some(ref dr) = self.eng.dspark {
                                dr.record_outcome(s, 0, 1);
                            }
                        } else {
                            drafts.extend(ds_ids.into_iter().take(keep));
                            feag_k = drafts.len();
                        }
                    }
                }
                // Greedy FEAG3 -> CopyProposer chaining: if neural drafts cross an edit boundary
                // back into verbatim prompt text, immediately extend the SAME verify window!
                if spec_tree.is_none() && !is_sampled && feag_k >= 1 && feag_k + 2 <= max_copy_d {
                    let mut chain_buf = Vec::new();
                    let cm = {
                        let a = self.slots[s].as_ref().unwrap();
                        a.copy_proposer.as_ref().and_then(|cp| {
                            cp.chain_after(
                                &drafts,
                                max_copy_d - feag_k,
                                |t| !a.ignore_eos && a.eos_ids.contains(&t),
                                &mut chain_buf,
                            )
                        })
                    };
                    if let Some(m) = cm {
                        let ck = chain_buf.len();
                        drafts.extend_from_slice(&chain_buf);
                        chain_copy = Some((m, ck));
                    }
                }
            }
            // Tree speculative verification path (only taken when root actually branched).
            if let Some(tree) = spec_tree {
                let any_root_ok = self.slots[s]
                    .as_ref()
                    .and_then(|a| a.matcher.as_ref())
                    .map(|m| {
                        let mask = m.mask();
                        (1..tree.len()).filter(|&c| tree.parent[c] == 0).any(|c| {
                            tree.tokens[c] >= 0 && mask_has(&mask, tree.tokens[c] as usize)
                        })
                    })
                    .unwrap_or(true);
                if any_root_ok {
                    if let Ok(logits_rows) = self.eng.verify_tree(s, &tree) {
                        let a = self.slots[s].as_mut().unwrap();
                        a.spec_offered += tree.n_drafts() as i64;
                        let outcome = verify_tree_rows(
                            &logits_rows,
                            &tree,
                            tree_q_rows.as_deref(),
                            &a.samp,
                            &mut a.generated,
                            &mut a.rng,
                            a.matcher.as_mut(),
                            a.ignore_eos,
                            &a.eos_ids,
                            a.max_new,
                        );
                        let accepted = outcome.accepted;
                        a.spec_accepted += accepted as i64;
                        if let Some(cp) = a.copy_proposer.as_mut() {
                            for &tok in &outcome.emitted {
                                cp.push(tok);
                            }
                        }
                        if let Some(ref dr) = self.eng.dspark {
                            let max_depth = tree.depth.iter().copied().max().unwrap_or(1) as usize;
                            dr.record_outcome(s, accepted, max_depth.max(1));
                        }
                        let _ = self.eng.commit_tree(
                            s,
                            pos0,
                            &outcome.path_nodes,
                            &outcome.path_tokens,
                        );
                        let is_b = a.is_batch;
                        for &t in &outcome.emitted {
                            if is_b {
                                write_bt_line(out, s, t)?;
                            } else {
                                write_token_line(out, t)?;
                            }
                        }
                        if let Some(reason) = outcome.stop_reason {
                            self.finish_slot(s, reason, out)?;
                        } else if let Some(&last_t) = outcome.emitted.last() {
                            self.slots[s].as_mut().unwrap().next_tok = Some(last_t);
                        }
                        self.interleaver
                            .on_decode_work(dec_t0.elapsed().as_secs_f64() * 1000.0);
                        return Ok(());
                    }
                }
            }
            // Fast-path grammar check: if the very first draft token is disallowed by the active
            // schema mask, skip speculative verify and run normal single-token decode directly.
            if !drafts.is_empty() {
                let first_ok = self.slots[s]
                    .as_ref()
                    .and_then(|a| a.matcher.as_ref())
                    .map(|m| drafts[0] >= 0 && mask_has(&m.mask(), drafts[0] as usize))
                    .unwrap_or(true);
                if !first_ok {
                    drafts.clear();
                }
            }
            if !drafts.is_empty() {
                let mut window = Vec::with_capacity(1 + drafts.len());
                window.push(anchor);
                window.extend_from_slice(&drafts);
                if let Ok(logits_rows) = self.eng.verify_window(s, &window) {
                    let a = self.slots[s].as_mut().unwrap();
                    a.spec_offered += drafts.len() as i64;
                    let outcome = verify_spec_rows(
                        &logits_rows,
                        &drafts,
                        q_draft_rows.as_deref(),
                        &a.samp,
                        &mut a.generated,
                        &mut a.rng,
                        a.matcher.as_mut(),
                        a.ignore_eos,
                        &a.eos_ids,
                        a.max_new,
                    );
                    let accepted = outcome.accepted;
                    a.spec_accepted += accepted as i64;
                    if let Some(cp) = a.copy_proposer.as_mut() {
                        for &tok in &outcome.emitted {
                            cp.push(tok);
                        }
                    }
                    if used_copy {
                        if let (Some(cp), Some(cm)) = (a.copy_proposer.as_mut(), maybe_copy) {
                            cp.observe(&cm, drafts.len(), accepted, false);
                        }
                    } else {
                        if let Some(ref dr) = self.eng.dspark {
                            if feag_k > 0 {
                                dr.record_outcome(s, accepted.min(feag_k), feag_k);
                            }
                        }
                        if let (Some(cp), Some((cm, ck))) = (a.copy_proposer.as_mut(), chain_copy) {
                            if accepted >= feag_k {
                                cp.observe(&cm, ck, accepted - feag_k, true);
                            }
                        }
                    }
                    // O(1) on-GPU ShortConv-4 trace rollback + DSpark/FEAG3 tap commit (zero re-prefill!).
                    let _ = self.eng.commit_verify(s, pos0, accepted + 1, window.len());
                    let is_b = a.is_batch;
                    for &t in &outcome.emitted {
                        if is_b {
                            write_bt_line(out, s, t)?;
                        } else {
                            write_token_line(out, t)?;
                        }
                    }
                    if let Some(reason) = outcome.stop_reason {
                        let fin = match reason {
                            "length" => FinishReason::Length,
                            "cancel" => FinishReason::Cancel,
                            "error" => FinishReason::Error,
                            "nonfinite" => FinishReason::NonFinite,
                            _ => FinishReason::Stop,
                        };
                        self.finish_slot(s, fin, out)?;
                    } else if let Some(&last_t) = outcome.emitted.last() {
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
                let mut to_finish: Vec<(usize, FinishReason)> = Vec::new();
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
                        None => to_finish.push((s, FinishReason::Stop)),
                        Some(t) => {
                            if !a.ignore_eos && a.eos_ids.contains(&t) {
                                to_finish.push((s, FinishReason::Stop));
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
                                    to_finish.push((s, FinishReason::Length));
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
                    self.fail_slot(s, &e.to_string(), out)?;
                }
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
            self.finish_slot(slot, FinishReason::Cancel, out)?;
        }
        Ok(())
    }

    fn note_stop(&mut self, out: &mut dyn Write) -> io::Result<()> {
        self.finish_slot(0, FinishReason::Cancel, out)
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
        let kv_str = KvFormat::from_tki_abi(cli.kv_format).as_str();
        let info = format!(
            "INFO engine=inkling2 arch={} visits={} batch_slots={} slot_cache=1 slot_prefill=1 kv={} dspark={} grammar={}",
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
        temp: cli.temp,
        top_p: cli.top_p,
        top_k: cli.top_k,
        min_p: cli.min_p,
        ..SampCfg::default()
    };
    let is_sampled = !samp.is_greedy();
    let mut rng = Mt19937_64::default();
    rng.seed(cli.seed);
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
    let prof_spec = std::env::var_os("TALUS_INKLING2_PROF").is_some();
    let tree_cfg = TreeSpecCfg::from_env();
    let use_feag_tree = eng.dspark.as_ref().is_some_and(|d| d.is_feag3())
        && if is_sampled {
            tree_cfg.enabled_sampled
        } else {
            tree_cfg.enabled_greedy
        };
    while gen.len() < cli.max_new && !gen.is_empty() {
        let anchor = *gen.last().unwrap();
        let pos0 = eng.sessions[0].n_seen;
        let room = cli.max_new - gen.len();
        let max_d_ctx = room
            .saturating_sub(1)
            .min(eng.opts.max_ctx.saturating_sub(pos0 + 1));
        let max_d = max_d_ctx.min(FEAG3_MAX_DRAFT_K);
        if eng.dspark.is_some() && max_d >= 1 {
            let td0 = Instant::now();
            let mut q_draft_rows: Option<Vec<Vec<(i32, f64)>>> = None;
            let mut spec_tree: Option<SpecTree> = None;
            let mut tree_q_rows: Option<Vec<Option<Vec<(i32, f64)>>>> = None;
            let tree_cap = (max_d_ctx + 1).min(tree_cfg.max_nodes);
            let (drafts, k, keep) = if is_sampled {
                if use_feag_tree && tree_cap >= 3 {
                    match eng.draft_feag_tree_sampled(
                        0,
                        anchor,
                        pos0,
                        tree_cap,
                        tree_cfg.branch_p2_thr,
                        &samp,
                        &mut rng,
                        None,
                        false,
                        &eos_ids,
                    ) {
                        Ok(Some(st)) if st.tree.len() >= 2 => {
                            let nd = st.tree.n_drafts();
                            if st.tree.is_chain() {
                                let d = st.tree.tokens[1..].to_vec();
                                q_draft_rows = Some(
                                    st.q_rows
                                        .into_iter()
                                        .take(nd)
                                        .map(|o| o.unwrap_or_default())
                                        .collect(),
                                );
                                (d, nd, nd)
                            } else {
                                spec_tree = Some(st.tree);
                                tree_q_rows = Some(st.q_rows);
                                (Vec::new(), nd, nd)
                            }
                        }
                        Ok(_) => (Vec::new(), 0, 0),
                        Err(e) => {
                            eprintln!("talus-inkling2: sampled feag3 tree draft failed: {e}");
                            return 1;
                        }
                    }
                } else {
                    match eng.draft_dspark_sampled(
                        0, anchor, pos0, max_d, &samp, &mut rng, None, false, &eos_ids,
                    ) {
                        Ok(Some(batch)) => {
                            let k = batch.ids.len();
                            q_draft_rows = Some(batch.q_rows);
                            (batch.ids, k, k)
                        }
                        Ok(None) => (Vec::new(), 0, 0),
                        Err(e) => {
                            eprintln!("talus-inkling2: sampled feag3 draft failed: {e}");
                            return 1;
                        }
                    }
                }
            } else {
                let cp_rule = ConfPrefix::from_env("INKLING2");
                let conf_thr = cp_rule.thr[0];
                if use_feag_tree && tree_cap >= 3 {
                    match eng.draft_feag_tree_greedy(
                        0,
                        anchor,
                        pos0,
                        tree_cap,
                        conf_thr,
                        if conf_thr > 0.0 { 0.50 } else { 0.0 },
                        tree_cfg.branch_p2_thr,
                        tree_cfg.dt_ms,
                        false,
                        &eos_ids,
                    ) {
                        Ok(Some(tree)) if tree.len() >= 2 => {
                            let nd = tree.n_drafts();
                            if tree.is_chain() {
                                (tree.tokens[1..].to_vec(), nd, nd)
                            } else {
                                spec_tree = Some(tree);
                                (Vec::new(), nd, nd)
                            }
                        }
                        Ok(_) => {
                            if let Some(ref dr) = eng.dspark {
                                dr.record_outcome(0, 0, 1);
                            }
                            (Vec::new(), 0, 0)
                        }
                        Err(e) => {
                            eprintln!("talus-inkling2: feag3 tree draft failed: {e}");
                            return 1;
                        }
                    }
                } else {
                    let (ds_ids, confs) = match eng.draft_dspark(
                        0,
                        anchor,
                        pos0,
                        max_d,
                        conf_thr,
                        if conf_thr > 0.0 { 0.50 } else { 0.0 },
                        false,
                        &eos_ids,
                    ) {
                        Ok(Some(v)) => v,
                        Ok(None) => (Vec::new(), Vec::new()),
                        Err(e) => {
                            eprintln!("talus-inkling2: dspark draft failed: {e}");
                            return 1;
                        }
                    };
                    let k = ds_ids.len().min(max_d);
                    let keep = cp_rule.keep(&confs, k, false);
                    let skip_low_conf = cp_rule.cuts(false)
                        && keep <= 1
                        && confs.first().copied().unwrap_or(1.0) < 0.50;
                    if skip_low_conf {
                        if let Some(ref dr) = eng.dspark {
                            dr.record_outcome(0, 0, 1);
                        }
                        (Vec::new(), k, 0)
                    } else {
                        (ds_ids.into_iter().take(keep).collect(), k, keep)
                    }
                }
            };
            let draft_ms = td0.elapsed().as_secs_f64() * 1000.0;
            if let Some(tree) = spec_tree {
                let tv0 = Instant::now();
                let rows = match eng.verify_tree(0, &tree) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("talus-inkling2: verify_tree failed: {e}");
                        return 1;
                    }
                };
                let verify_ms = tv0.elapsed().as_secs_f64() * 1000.0;
                spec_off += tree.n_drafts();
                let ts0 = Instant::now();
                let outcome = verify_tree_rows(
                    &rows,
                    &tree,
                    tree_q_rows.as_deref(),
                    &samp,
                    &mut gen,
                    &mut rng,
                    None,
                    false,
                    &eos_ids,
                    cli.max_new,
                );
                let samp_ms = ts0.elapsed().as_secs_f64() * 1000.0;
                spec_acc += outcome.accepted;
                let tc0 = Instant::now();
                if let Some(ref dr) = eng.dspark {
                    let max_depth = tree.depth.iter().copied().max().unwrap_or(1) as usize;
                    dr.record_outcome(0, outcome.accepted, max_depth.max(1));
                }
                let _ = eng.commit_tree(0, pos0, &outcome.path_nodes, &outcome.path_tokens);
                let commit_ms = tc0.elapsed().as_secs_f64() * 1000.0;
                if prof_spec {
                    let alt = outcome
                        .path_nodes
                        .iter()
                        .enumerate()
                        .any(|(i, &nd)| nd != i);
                    eprintln!(
                        "PROF tree: n={} alt={} acc={}/{} | draft={:.1}ms verify={:.1}ms samp={:.2}ms commit={:.1}ms",
                        tree.len(),
                        i32::from(alt),
                        outcome.accepted,
                        tree.n_drafts(),
                        draft_ms,
                        verify_ms,
                        samp_ms,
                        commit_ms
                    );
                }
                if outcome.stop_reason.is_some() {
                    break;
                }
                continue;
            }
            if drafts.is_empty() {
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
                continue;
            }
            let mut window = Vec::with_capacity(1 + drafts.len());
            window.push(anchor);
            window.extend_from_slice(&drafts);
            let tv0 = Instant::now();
            let rows = match eng.verify_window(0, &window) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("talus-inkling2: verify failed: {e}");
                    return 1;
                }
            };
            let verify_ms = tv0.elapsed().as_secs_f64() * 1000.0;
            spec_off += drafts.len();
            let ts0 = Instant::now();
            let outcome = verify_spec_rows(
                &rows,
                &drafts,
                q_draft_rows.as_deref(),
                &samp,
                &mut gen,
                &mut rng,
                None,
                false,
                &eos_ids,
                cli.max_new,
            );
            let samp_ms = ts0.elapsed().as_secs_f64() * 1000.0;
            spec_acc += outcome.accepted;
            let tc0 = Instant::now();
            if let Some(ref dr) = eng.dspark {
                dr.record_outcome(0, outcome.accepted, drafts.len());
            }
            let _ = eng.commit_verify(0, pos0, outcome.accepted + 1, window.len());
            let commit_ms = tc0.elapsed().as_secs_f64() * 1000.0;
            if prof_spec {
                eprintln!(
                    "PROF spec: k={} keep={} m={} acc={}/{} | draft={:.1}ms verify={:.1}ms samp={:.2}ms commit={:.1}ms",
                    k,
                    keep,
                    window.len(),
                    outcome.accepted,
                    drafts.len(),
                    draft_ms,
                    verify_ms,
                    samp_ms,
                    commit_ms
                );
            }
            if outcome.stop_reason.is_some() {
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

#[cfg(test)]
mod tests {
    use super::*;
    use talus_text::json_grammar::{compile, Vocab};

    #[test]
    fn verify_spec_rows_greedy_accept_reject_and_bonus() {
        let samp = SampCfg {
            temp: 0.0,
            ..SampCfg::default()
        };
        let mut rng = Mt19937_64::default();
        rng.seed(42);
        // 3 draft rows + 1 bonus row over 4-token vocab
        let rows = vec![
            vec![0.0, 5.0, 1.0, 0.0], // argmax 1 (matches draft 0)
            vec![0.0, 0.0, 6.0, 1.0], // argmax 2 (matches draft 1)
            vec![4.0, 0.0, 0.0, 1.0], // argmax 0 (mismatches draft 2 = 3)
            vec![0.0, 0.0, 0.0, 9.0], // bonus (not reached)
        ];
        let mut gen = Vec::new();
        let out = verify_spec_rows(
            &rows,
            &[1, 2, 3],
            None,
            &samp,
            &mut gen,
            &mut rng,
            None,
            false,
            &[99],
            16,
        );
        assert_eq!(out.accepted, 2);
        assert_eq!(out.emitted, vec![1, 2, 0]);
        assert_eq!(gen, vec![1, 2, 0]);
        assert_eq!(out.stop_reason, None);

        // Full accept emits all drafts + bonus token
        let rows_all = vec![
            vec![0.0, 5.0, 0.0, 0.0],
            vec![0.0, 0.0, 5.0, 0.0],
            vec![0.0, 0.0, 0.0, 5.0],
        ];
        let mut gen2 = Vec::new();
        let out2 = verify_spec_rows(
            &rows_all,
            &[1, 2],
            None,
            &samp,
            &mut gen2,
            &mut rng,
            None,
            false,
            &[99],
            16,
        );
        assert_eq!(out2.accepted, 2);
        assert_eq!(out2.emitted, vec![1, 2, 3]);
        assert_eq!(out2.stop_reason, None);
    }

    #[test]
    fn verify_spec_rows_sampled_is_lossless_marginal_distribution() {
        let samp = SampCfg {
            temp: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            ..SampCfg::default()
        };
        let row0 = vec![0.2f32, 1.4, -0.3, 0.7];
        let row1 = vec![0.0f32, 0.0, 0.0, 5.0];
        let rows = vec![row0.clone(), row1];

        // Exact softmax probabilities for row0
        let max_v = row0.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f64> = row0.iter().map(|&v| ((v - max_v) as f64).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        let target_p: Vec<f64> = exps.iter().map(|&e| e / sum_e).collect();

        // 1. Point-mass draft token 0 (non-argmax) must yield exact target distribution p.
        let mut counts = [0usize; 4];
        let n_trials = 20_000usize;
        let mut rng = Mt19937_64::default();
        rng.seed(12345);
        for _ in 0..n_trials {
            let mut gen = Vec::new();
            let out = verify_spec_rows(
                &rows,
                &[0],
                None,
                &samp,
                &mut gen,
                &mut rng,
                None,
                false,
                &[99],
                16,
            );
            assert!(!out.emitted.is_empty());
            counts[out.emitted[0] as usize] += 1;
        }
        for (tok, &tp) in target_p.iter().enumerate() {
            let emp = counts[tok] as f64 / n_trials as f64;
            assert!(
                (emp - tp).abs() < 0.015,
                "point-mass tok {tok}: empirical {emp:.4} vs target {tp:.4}"
            );
        }

        // 2. Stochastic shortlist proposal q (supported only on {0, 1, 2}, q(3)=0) must STILL
        //    yield exact target distribution p over all 4 tokens including out-of-shortlist tok 3!
        let q_shortlist = vec![vec![(0, 0.20), (1, 0.55), (2, 0.25)]];
        let mut counts_q = [0usize; 4];
        let mut total_acc = 0usize;
        for _ in 0..n_trials {
            let u = rng.uniform_01();
            let d = if u < 0.20 {
                0
            } else if u < 0.75 {
                1
            } else {
                2
            };
            let mut gen = Vec::new();
            let out = verify_spec_rows(
                &rows,
                &[d],
                Some(&q_shortlist),
                &samp,
                &mut gen,
                &mut rng,
                None,
                false,
                &[99],
                16,
            );
            total_acc += out.accepted;
            counts_q[out.emitted[0] as usize] += 1;
        }
        for (tok, &tp) in target_p.iter().enumerate() {
            let emp = counts_q[tok] as f64 / n_trials as f64;
            assert!(
                (emp - tp).abs() < 0.015,
                "shortlist-q tok {tok}: empirical {emp:.4} vs target {tp:.4}"
            );
        }
        let expected_acc = target_p[0].min(0.20) + target_p[1].min(0.55) + target_p[2].min(0.25);
        let emp_acc = total_acc as f64 / n_trials as f64;
        assert!(
            (emp_acc - expected_acc).abs() < 0.015,
            "acceptance {emp_acc:.4} vs theoretical sum_min {expected_acc:.4}"
        );
    }

    #[test]
    fn verify_spec_rows_grammar_masks_disallowed_draft_and_advances() {
        // Tiny JSON vocab: 0="{", 1="}", 2="\"a\"", 3=":", 4="1", 5=EOS, 6="BAD"
        let toks: [&[u8]; 7] = [b"{", b"}", b"\"a\"", b":", b"1", b"", b"BAD"];
        let vocab = Arc::new(Vocab::new(
            toks.len(),
            |id| {
                let i = id as usize;
                (i < toks.len() && i != 5).then(|| toks[i].to_vec())
            },
            &[5],
        ));
        let g = Arc::new(
            compile(r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}"#)
                .unwrap(),
        );
        let mut matcher = Matcher::new(g, vocab);
        let samp = SampCfg {
            temp: 1.0,
            top_p: 1.0,
            ..SampCfg::default()
        };
        let mut rng = Mt19937_64::default();
        rng.seed(7);

        // Row 0 favors "{" (0) strongly; Row 1 favors "BAD" (6) + "\"a\"" (2), draft proposes "BAD" (6)
        // Grammar must accept "{" (0), advance matcher, then reject "BAD" (6) and emit "\"a\"" (2).
        let rows = vec![
            vec![10.0, -5.0, -5.0, -5.0, -5.0, -5.0, 20.0], // 6 is disallowed; 0 is only legal start
            vec![-5.0, -5.0, 10.0, -5.0, -5.0, -5.0, 20.0], // 6 is disallowed; 2 is legal after "{"
            vec![0.0; 7],
        ];
        let mut gen = Vec::new();
        let out = verify_spec_rows(
            &rows,
            &[0, 6],
            None,
            &samp,
            &mut gen,
            &mut rng,
            Some(&mut matcher),
            false,
            &[5],
            16,
        );
        assert_eq!(out.accepted, 1);
        assert_eq!(out.emitted, vec![0, 2]);
        assert_eq!(out.stop_reason, None);
        // Matcher must have advanced past "{" and "\"a\"", so ":" (3) is now allowed.
        assert!(mask_has(&matcher.mask(), 3));
    }

    #[test]
    fn verify_tree_rows_greedy_alt_branch_and_sampled_hybrid_lossless() {
        // Tree: 0 (anchor=9) -> 1 (tok=0) -> 2 (tok=2)  AND  0 -> 3 (tok=1) -> 4 (tok=3)
        let tree = SpecTree::from_topological(
            vec![9, 0, 2, 1, 3],
            vec![-1, 0, 1, 0, 3],
            vec![1.0, 0.5, 0.4, 0.4, 0.35],
        );
        // Greedy: target picks alt branch 1 -> 3 -> bonus 4
        let rows_g = vec![
            vec![0.0, 9.0, 0.0, 0.0, 0.0], // node 0 -> 1 (matches node 3!)
            vec![9.0, 0.0, 0.0, 0.0, 0.0], // node 1 (not taken)
            vec![9.0, 0.0, 0.0, 0.0, 0.0], // node 2 (not taken)
            vec![0.0, 0.0, 0.0, 9.0, 0.0], // node 3 -> 3 (matches node 4!)
            vec![0.0, 0.0, 0.0, 0.0, 9.0], // node 4 -> bonus 4
        ];
        let mut gen = Vec::new();
        let mut rng = Mt19937_64::default();
        rng.seed(123);
        let out_g = verify_tree_rows(
            &rows_g,
            &tree,
            None,
            &SampCfg {
                temp: 0.0,
                ..SampCfg::default()
            },
            &mut gen,
            &mut rng,
            None,
            false,
            &[99],
            16,
        );
        assert_eq!(out_g.accepted, 2);
        assert_eq!(out_g.path_nodes, vec![0, 3, 4]);
        assert_eq!(out_g.path_tokens, vec![9, 1, 3]);
        assert_eq!(out_g.emitted, vec![1, 3, 4]);

        // Sampled hybrid Leviathan + deterministic backup d2: verify exact marginal target p!
        let target_logits = vec![0.0f32, 0.5877867, -0.22314355, -0.9162907]; // exp -> [1.0, 1.8, 0.8, 0.4] => [0.25, 0.45, 0.20, 0.10]
        let target_p = [0.25f64, 0.45, 0.20, 0.10];
        let q_probs = [0.50f64, 0.25, 0.15, 0.10];
        let q_row: Vec<(i32, f64)> = (0..4).map(|i| (i as i32, q_probs[i])).collect();
        let rows_s = vec![target_logits.clone(); 3];
        let q_rows = vec![Some(q_row), None, None];
        let samp = SampCfg {
            temp: 1.0,
            top_p: 1.0,
            ..SampCfg::default()
        };
        let n_trials = 60_000usize;
        let mut counts = [0usize; 4];
        let mut acc_n = 0usize;
        for _ in 0..n_trials {
            let u = rng.uniform_01();
            let d1 = if u < 0.50 {
                0
            } else if u < 0.75 {
                1
            } else if u < 0.90 {
                2
            } else {
                3
            };
            let d2 = if d1 == 0 { 1 } else { 0 };
            let t =
                SpecTree::from_topological(vec![9, d1, d2], vec![-1, 0, 0], vec![1.0, 0.5, 0.25]);
            let mut g = Vec::new();
            let out = verify_tree_rows(
                &rows_s,
                &t,
                Some(&q_rows),
                &samp,
                &mut g,
                &mut rng,
                None,
                false,
                &[99],
                16,
            );
            acc_n += out.accepted;
            counts[out.emitted[0] as usize] += 1;
        }
        for (tok, &tp) in target_p.iter().enumerate() {
            let emp = counts[tok] as f64 / n_trials as f64;
            assert!(
                (emp - tp).abs() < 0.01,
                "tree hybrid tok {tok}: empirical {emp:.4} vs target {tp:.4}"
            );
        }
        let emp_acc = acc_n as f64 / n_trials as f64;
        assert!(
            (emp_acc - 0.95).abs() < 0.01,
            "tree hybrid acceptance {emp_acc:.4} vs 0.9500"
        );
    }
}
