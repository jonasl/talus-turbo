//! Pure-Rust Inkling-2-Mini CLI & unified multi-slot stdio serving backend.
//!
//! Rides `talus_sched::batch::serve_batched_stdio` (`BatchedEngineBackend`), `PrefillScheduler`,
//! `DecodeInterleaver`, `talus_model::grammar::GrammarCtx`, and `talus_spec::sampling`.

use std::ffi::c_void;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use hip_sys::{hipStreamCreate, hipStreamDestroy, hipStream_t};
use talus_core_api::KvFormat;
use talus_mem::kv::{parse_kv_arg, KvConfig};
use talus_mem::probe::probe_mem_figures;
use talus_sched::write_mem_line;
use talus_sched::{
    apply_yield_decode_events,
    batch::{serve_batched_stdio, LoopTimers, ServeStartup},
    drain_layer_yield_decode, parse_img_px, AdmitOutcome, AsyncVisionWorker, BatchedEngineDriver,
    ClearOutcome, DecodeInterleaver, DecodeStepEvent, DriverSlot, DriverSlotPhase, EngineCore,
    FinishReason, FirstTokenOutcome, InputQueue, LayerYieldPlanner, PrefillChunkOutcome,
    PrefillError, SessionCommandOutcome, SlotId, SlotRequest, SlotRequestError, VisionPollOutcome,
};
use talus_spec::confpre::ConfPrefix;
use talus_spec::copy::{adaptive_copy_window_cap, copy_env_f64, CopyMatch};
use talus_spec::sampling::{
    decide_sparse_row, draw_dist_sparse, make_dist_sparse, sample_from_logits, Mt19937_64, SampCfg,
    SpecRowDecision,
};
use talus_spec::tree::SpecTree;
use talus_spec::{copy_cfg_from_env, copy_enabled, CopyProposer};
use talus_state::session_file::{format_serr_line, SessionError, SessionStatus};
use talus_text::json_grammar::{mask_has, Matcher};

use crate::grammar::{self, GrammarCtx};
use crate::inkling2::engine::{
    Inkling2Engine, Inkling2Options, MAX_BATCH_SLOTS, MAX_VERIFY_TOKENS,
};
use crate::inkling2::feag3::FEAG3_MAX_DRAFT_K;
use crate::inkling2::ffi::Tki;
use crate::inkling2::vision::{Inkling2Vision, Inkling2VisionPic};

#[derive(Debug, Clone)]
struct Inkling2Cli {
    model: PathBuf,
    max_context: usize,
    max_chunk: usize,
    batch: usize,
    kv_config: KvConfig,
    kv_format: i32,
    conv_cache_config: talus_state::ConvCacheCliConfig,
    expert_cache_config: talus_mem::ExpertCacheConfig,
    vision_cache_config: talus_sched::VisionCacheConfig,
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
    let mut kv_config = KvConfig::default();
    let mut conv_cache_config = talus_state::ConvCacheCliConfig::from_env();
    let mut expert_cache_config = talus_mem::ExpertCacheConfig::from_env();
    let mut vision_cache_config = talus_sched::VisionCacheConfig::from_env();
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
            _ if parse_kv_arg("talus-inkling2", argv, &mut i, &mut kv_config)? => {}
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
            _ if talus_state::parse_conv_cache_arg(
                "talus-inkling2",
                argv,
                &mut i,
                &mut conv_cache_config,
            )? => {}
            _ if talus_mem::parse_expert_cache_arg(
                "talus-inkling2",
                argv,
                &mut i,
                &mut expert_cache_config,
            )? => {}
            _ if talus_sched::parse_vision_cache_arg(
                "talus-inkling2",
                argv,
                &mut i,
                &mut vision_cache_config,
            )? => {}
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
            "--spec" | "--mtp" | "--mtp-gguf" | "--conversation-cache-min-tokens" => {
                let _ = next(&mut i, a);
            }
            _ => {}
        }
        i += 1;
    }

    let model =
        model.ok_or_else(|| "talus-inkling2: --model <path.gguf> is required".to_string())?;
    let kv_fmt_enum = kv_config.format_or(KvFormat::F16);
    kv_config.validate_format(
        "talus-inkling2",
        &[
            KvFormat::F16,
            KvFormat::Int8,
            KvFormat::Q4,
            KvFormat::RhtK4V4,
            KvFormat::RhtK4V2,
            KvFormat::RhtK2V2,
        ],
        false,
    )?;
    let kv_format = kv_fmt_enum.tki_abi_id().ok_or_else(|| {
        format!(
            "talus-inkling2: unsupported --kv format '{}'",
            kv_fmt_enum.as_str()
        )
    })?;
    Ok(Inkling2Cli {
        model,
        max_context,
        max_chunk,
        batch,
        kv_config,
        kv_format,
        conv_cache_config,
        expert_cache_config,
        vision_cache_config,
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

fn session_err_outcome(status: SessionStatus, why: &str) -> SessionCommandOutcome {
    SessionCommandOutcome::Error {
        wire_line: format_serr_line(status.error, status.published, why),
    }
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
    greedy_skip0: f32,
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
            .unwrap_or(10)
            .clamp(2, 16);
        let branch_p2_thr = std::env::var("TALUS_INKLING2_TREE_P2")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0 && *v < 1.0)
            .unwrap_or(0.25);
        let dt_ms = std::env::var("TALUS_INKLING2_TREE_DT")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(4.4);
        let greedy_skip0 = std::env::var("TALUS_FEAG_GREEDY_SKIP")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
            .unwrap_or(0.60);
        Self {
            enabled_greedy: enabled,
            enabled_sampled,
            max_nodes,
            branch_p2_thr,
            dt_ms,
            greedy_skip0,
        }
    }
}

struct VisionWorkerGpu {
    tki: Tki,
    blas: *mut c_void,
    stream: hipStream_t,
}

// Created, used, and dropped exclusively on the dedicated AsyncVisionWorker thread.
unsafe impl Send for VisionWorkerGpu {}

impl VisionWorkerGpu {
    fn open() -> Result<Self, String> {
        let tki = Tki::load().map_err(|e| e.to_string())?;
        let mut stream: hipStream_t = std::ptr::null_mut();
        let rc = unsafe { hipStreamCreate(&mut stream) };
        if !rc.is_success() {
            return Err(format!(
                "inkling2-vit hipStreamCreate failed: {}",
                hip_sys::error_string(rc)
            ));
        }
        let mut blas: *mut c_void = std::ptr::null_mut();
        let brc = unsafe { (tki.tki_blas_create)(&mut blas) };
        if brc != 0 {
            unsafe {
                let _ = hipStreamDestroy(stream);
            }
            return Err(format!("inkling2-vit tki_blas_create failed: {brc}"));
        }
        Ok(Self { tki, blas, stream })
    }
}

impl Drop for VisionWorkerGpu {
    fn drop(&mut self) {
        if !self.blas.is_null() {
            unsafe {
                let _ = (self.tki.tki_blas_destroy)(self.blas);
            }
        }
        if !self.stream.is_null() {
            unsafe {
                let _ = hipStreamDestroy(self.stream);
            }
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

type Inkling2VisionEncodeRes = Result<(Vec<Arc<Inkling2VisionPic>>, f64, f64, String), String>;

enum Inkling2VisionJob {
    Encode {
        slot: usize,
        img_keys: Option<String>,
        img_px: Option<String>,
        frame: Option<Vec<u8>>,
    },
    Clear {
        reply: Arc<(Mutex<Option<String>>, Condvar)>,
    },
    Trim {
        target_bytes: usize,
        reply: Arc<(Mutex<Option<(usize, String)>>, Condvar)>,
    },
}

struct Inkling2VisionDone {
    slot: usize,
    res: Inkling2VisionEncodeRes,
}

/// Dedicated background vision worker owning `Inkling2Vision` (backed by
/// `talus_sched::AsyncVisionWorker` so ViT encoding overlaps LLM prefill/decode
/// and cache clearing/trimming stays FIFO-serialized against in-flight encodes).
struct Inkling2VisionWorker {
    vgeom_line: String,
    inner: AsyncVisionWorker<Inkling2VisionJob, Inkling2VisionDone>,
}

impl Inkling2VisionWorker {
    fn spawn(mut vis: Inkling2Vision) -> Self {
        let vgeom_line = vis.vgeom_line();
        let inner = AsyncVisionWorker::spawn("talus-inkling2-vision", || {}, {
            let mut gpu: Option<VisionWorkerGpu> = None;
            move |job: Inkling2VisionJob| match job {
                Inkling2VisionJob::Clear { reply } => {
                    vis.cache.clear();
                    *reply.0.lock().unwrap() = Some(vis.vrow_line());
                    reply.1.notify_one();
                    None
                }
                Inkling2VisionJob::Trim {
                    target_bytes,
                    reply,
                } => {
                    let freed = vis.trim_cache(target_bytes);
                    *reply.0.lock().unwrap() = Some((freed, vis.vrow_line()));
                    reply.1.notify_one();
                    None
                }
                Inkling2VisionJob::Encode {
                    slot,
                    img_keys,
                    img_px,
                    frame,
                } => {
                    let res = (|| -> Inkling2VisionEncodeRes {
                        let t0 = Instant::now();
                        let Some(px_str) = img_px.as_deref() else {
                            return Err(
                                "inkling2 vision: @px RGB frame with img_px required".to_string()
                            );
                        };
                        let spec = parse_img_px(px_str)
                            .ok_or_else(|| format!("inkling2 vision: invalid img_px={px_str:?}"))?;
                        let data = frame
                            .as_deref()
                            .ok_or_else(|| "inkling2 vision: missing frame bytes".to_string())?;
                        if data.len() < spec.bytes {
                            return Err(format!(
                                "inkling2 vision: truncated frame ({} < {})",
                                data.len(),
                                spec.bytes
                            ));
                        }
                        let keys: Vec<&str> = img_keys
                            .as_deref()
                            .map(|s| s.split(',').collect())
                            .unwrap_or_default();
                        if gpu.is_none() {
                            gpu = Some(VisionWorkerGpu::open()?);
                        }
                        let g = gpu.as_ref().unwrap();
                        let prep_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let mut pics = Vec::with_capacity(spec.sizes.len());
                        let mut off = 0usize;
                        for (i, &(w, h)) in spec.sizes.iter().enumerate() {
                            let len = (w as usize) * (h as usize) * 3;
                            let slice = &data[off..off + len];
                            off += len;
                            let key = keys.get(i).copied().unwrap_or("");
                            let pic = vis
                                .encode_rgb(
                                    slice, w as usize, h as usize, key, &g.tki, g.blas, g.stream,
                                )
                                .map_err(|e| e.to_string())?;
                            pics.push(pic);
                        }
                        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        Ok((pics, total_ms, prep_ms, vis.vrow_line()))
                    })();
                    Some(Inkling2VisionDone { slot, res })
                }
            }
        });
        Self { vgeom_line, inner }
    }

    fn submit_async(
        &self,
        slot: usize,
        img_keys: Option<String>,
        img_px: Option<String>,
        frame: Option<Vec<u8>>,
    ) {
        self.inner.submit(Inkling2VisionJob::Encode {
            slot,
            img_keys,
            img_px,
            frame,
        });
    }

    fn try_take_done(&self) -> Option<Inkling2VisionDone> {
        self.inner.try_recv()
    }

    fn clear_sync(&self) -> String {
        let reply = Arc::new((Mutex::new(None), Condvar::new()));
        self.inner.submit(Inkling2VisionJob::Clear {
            reply: Arc::clone(&reply),
        });
        let (mu, cv) = &*reply;
        let mut g = mu.lock().unwrap();
        while g.is_none() {
            g = cv.wait(g).unwrap();
        }
        g.take().unwrap()
    }

    fn trim_sync(&self, target_bytes: usize) -> (usize, String) {
        let reply = Arc::new((Mutex::new(None), Condvar::new()));
        self.inner.submit(Inkling2VisionJob::Trim {
            target_bytes,
            reply: Arc::clone(&reply),
        });
        let (mu, cv) = &*reply;
        let mut g = mu.lock().unwrap();
        while g.is_none() {
            g = cv.wait(g).unwrap();
        }
        g.take().unwrap()
    }
}

struct PendingInkling2Vision {
    prompt_ids: Vec<i32>,
    use_cache: bool,
    state: Inkling2SlotState,
}

struct Inkling2SlotState {
    generated: Vec<i32>,
    next_tok: Option<i32>,
    samp: SampCfg,
    rng: Mt19937_64,
    ignore_eos: bool,
    eos_ids: Vec<i32>,
    matcher: Option<Matcher>,
    copy_proposer: Option<AdaptiveCopy>,
    vision_pics: Vec<Arc<Inkling2VisionPic>>,
    vision_row_off: usize,
}

struct Inkling2Core {
    eng: Inkling2Engine,
    model_path: PathBuf,
    eos_ids: Vec<i32>,
    grammar_ctx: Option<GrammarCtx>,
    tree_cfg: TreeSpecCfg,
    vision_worker: Option<Inkling2VisionWorker>,
    pending_vision: Vec<Option<PendingInkling2Vision>>,
    img_tok: Option<i32>,
    mem_dirty: bool,
}

impl Inkling2Core {
    fn new(
        eng: Inkling2Engine,
        model_path: PathBuf,
        eos_ids: Vec<i32>,
        vision_worker: Option<Inkling2VisionWorker>,
    ) -> Self {
        let n_slots = eng.sessions.len();
        let img_tok = std::env::var("TALUS_INKLING2_IMG_TOK")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok());
        Self {
            eng,
            model_path,
            eos_ids,
            grammar_ctx: None,
            tree_cfg: TreeSpecCfg::from_env(),
            vision_worker,
            pending_vision: (0..n_slots).map(|_| None).collect(),
            img_tok,
            mem_dirty: true,
        }
    }

    fn prepare_prefix_for_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        use_cache: bool,
        busy_slots: &[bool],
        allow_sibling_swap: bool,
    ) -> std::result::Result<usize, String> {
        let mut reuse = if use_cache {
            let seen = &self.eng.sessions[slot].seen_tokens;
            if !seen.is_empty()
                && prompt_ids.len() > seen.len()
                && prompt_ids[..seen.len()] == seen[..]
            {
                seen.len()
            } else {
                0
            }
        } else {
            0
        };
        if allow_sibling_swap && use_cache && reuse == 0 {
            let mut best_other: Option<(usize, usize)> = None;
            for (other, &active) in busy_slots.iter().enumerate() {
                if other == slot || active {
                    continue;
                }
                let seen = &self.eng.sessions[other].seen_tokens;
                if !seen.is_empty()
                    && prompt_ids.len() > seen.len()
                    && prompt_ids[..seen.len()] == seen[..]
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
            if use_cache {
                if let Ok(n) = self.eng.try_restore_parked(slot, prompt_ids) {
                    if n > 0 {
                        reuse = n;
                        self.mem_dirty = true;
                    }
                }
            }
            if reuse == 0 {
                self.eng.reset_slot(slot).map_err(|e| e.to_string())?;
            }
        }
        if reuse >= prompt_ids.len() || (reuse > 0 && self.eng.sessions[slot].n_seen != reuse) {
            self.eng.reset_slot(slot).map_err(|e| e.to_string())?;
            reuse = 0;
        }
        Ok(reuse)
    }
}

fn has_decoding_sibling(siblings: &[Option<DriverSlot<Inkling2SlotState>>]) -> bool {
    siblings.iter().any(|o| {
        o.as_ref()
            .is_some_and(|s| s.phase == DriverSlotPhase::Decoding && s.state.next_tok.is_some())
    })
}

fn run_inkling2_decode_round(
    eng: &mut Inkling2Engine,
    tree_cfg: TreeSpecCfg,
    batch_slots: &mut [Option<DriverSlot<Inkling2SlotState>>],
) -> (Vec<DecodeStepEvent>, f64) {
    let mut dec_slots: Vec<usize> = Vec::new();
    let mut dec_toks: Vec<i32> = Vec::new();
    for (s, st) in batch_slots.iter().enumerate() {
        if let Some(slot) = st {
            if slot.phase == DriverSlotPhase::Decoding {
                if let Some(t) = slot.state.next_tok {
                    dec_slots.push(s);
                    dec_toks.push(t);
                }
            }
        }
    }
    if dec_slots.is_empty() {
        return (Vec::new(), 0.0);
    }

    let dec_t0 = Instant::now();
    let mut events = Vec::new();

    // Solo lossless hybrid speculative verify (greedy, sampled temp > 0, and grammar-constrained):
    // Adaptive CopyProposer first (prompt/edit matches up to 32 tokens), then DSpark / FEAG3M01
    // (up to 11 online-gated tokens), plus FEAG3 -> CopyProposer chaining across edit boundaries!
    if dec_slots.len() == 1 {
        let s = dec_slots[0];
        let anchor = dec_toks[0];
        let pos0 = eng.sessions[s].n_seen;
        let mut drafts = Vec::new();
        let (max_copy_d, max_feag_d, is_sampled, maybe_copy) = {
            let slot = batch_slots[s].as_ref().unwrap();
            let a = &slot.state;
            let room = slot
                .max_new
                .saturating_sub(a.generated.len())
                .saturating_sub(1);
            let ctx_room = eng.opts.max_ctx.saturating_sub(pos0 + 1);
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
        let use_feag_tree = eng.dspark.as_ref().is_some_and(|d| d.is_feag3())
            && if is_sampled {
                tree_cfg.enabled_sampled
            } else {
                tree_cfg.enabled_greedy
            };
        if !used_copy && max_feag_d >= 1 && eng.dspark.is_some() {
            let mut used_sampled_feag = false;
            if is_sampled {
                let a = &mut batch_slots[s].as_mut().unwrap().state;
                let tree_cap = (max_copy_d + 1).min(tree_cfg.max_nodes);
                if use_feag_tree && tree_cap >= 3 {
                    if let Ok(Some(st)) = eng.draft_feag_tree_sampled(
                        s,
                        anchor,
                        pos0,
                        tree_cap,
                        tree_cfg.branch_p2_thr,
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
                } else if let Ok(Some(batch)) = eng.draft_dspark_sampled(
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
                    let a = &batch_slots[s].as_ref().unwrap().state;
                    (a.ignore_eos, a.eos_ids.clone())
                };
                let tree_cap = (max_copy_d + 1).min(tree_cfg.max_nodes);
                let skip0 = if conf_thr > 0.0 {
                    tree_cfg.greedy_skip0
                } else {
                    0.0
                };
                if !is_sampled && use_feag_tree && tree_cap >= 3 {
                    if let Ok(Some(tree)) = eng.draft_feag_tree_greedy(
                        s,
                        anchor,
                        pos0,
                        tree_cap,
                        conf_thr,
                        skip0,
                        tree_cfg.branch_p2_thr,
                        tree_cfg.dt_ms,
                        ign_eos,
                        &eos_ref,
                    ) {
                        if tree.len() < 2 {
                            if let Some(ref dr) = eng.dspark {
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
                } else if let Ok(Some((ds_ids, confs))) = eng.draft_dspark(
                    s, anchor, pos0, max_feag_d, conf_thr, skip0, ign_eos, &eos_ref,
                ) {
                    let k = ds_ids.len().min(max_feag_d);
                    let keep = cp_rule.keep(&confs, k, is_sampled);
                    let skip_low_conf = cp_rule.cuts(is_sampled)
                        && keep <= 1
                        && skip0 > 0.0
                        && confs.first().copied().unwrap_or(1.0) < skip0;
                    drafts.clear();
                    if skip_low_conf {
                        if let Some(ref dr) = eng.dspark {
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
                    let a = &batch_slots[s].as_ref().unwrap().state;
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
            let any_root_ok = batch_slots[s]
                .as_ref()
                .and_then(|slot| slot.state.matcher.as_ref())
                .map(|m| {
                    let mask = m.mask();
                    (1..tree.len())
                        .filter(|&c| tree.parent[c] == 0)
                        .any(|c| tree.tokens[c] >= 0 && mask_has(&mask, tree.tokens[c] as usize))
                })
                .unwrap_or(true);
            if any_root_ok {
                if let Ok(logits_rows) = eng.verify_tree(s, &tree) {
                    let slot = batch_slots[s].as_mut().unwrap();
                    let a = &mut slot.state;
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
                        slot.max_new,
                    );
                    let accepted = outcome.accepted;
                    if let Some(cp) = a.copy_proposer.as_mut() {
                        for &tok in &outcome.emitted {
                            cp.push(tok);
                        }
                    }
                    if let Some(ref dr) = eng.dspark {
                        let max_depth = tree.depth.iter().copied().max().unwrap_or(1) as usize;
                        dr.record_outcome(s, accepted, max_depth.max(1));
                    }
                    let _ = eng.commit_tree(s, pos0, &outcome.path_nodes, &outcome.path_tokens);
                    let finish = outcome.stop_reason.map(|reason| match reason {
                        "length" => FinishReason::Length,
                        "cancel" => FinishReason::Cancel,
                        "error" => FinishReason::Error,
                        "nonfinite" => FinishReason::NonFinite,
                        _ => FinishReason::Stop,
                    });
                    if finish.is_none() {
                        if let Some(&last_t) = outcome.emitted.last() {
                            a.next_tok = Some(last_t);
                        }
                    }
                    events.push(DecodeStepEvent {
                        id: SlotId::Batch(s),
                        tokens: outcome.emitted,
                        accepted_delta: accepted,
                        offered_delta: tree.n_drafts(),
                        finish,
                    });
                    return (events, dec_t0.elapsed().as_secs_f64() * 1000.0);
                }
            }
        }
        if !drafts.is_empty() {
            let first_ok = batch_slots[s]
                .as_ref()
                .and_then(|slot| slot.state.matcher.as_ref())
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
            if let Ok(logits_rows) = eng.verify_window(s, &window) {
                let slot = batch_slots[s].as_mut().unwrap();
                let max_new = slot.max_new;
                let a = &mut slot.state;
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
                    max_new,
                );
                let accepted = outcome.accepted;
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
                    if let Some(ref dr) = eng.dspark {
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
                let _ = eng.commit_verify(s, pos0, accepted + 1, window.len());
                let finish = outcome.stop_reason.map(|reason| match reason {
                    "length" => FinishReason::Length,
                    "cancel" => FinishReason::Cancel,
                    "error" => FinishReason::Error,
                    "nonfinite" => FinishReason::NonFinite,
                    _ => FinishReason::Stop,
                });
                if finish.is_none() {
                    if let Some(&last_t) = outcome.emitted.last() {
                        a.next_tok = Some(last_t);
                    }
                }
                events.push(DecodeStepEvent {
                    id: SlotId::Batch(s),
                    tokens: outcome.emitted,
                    accepted_delta: accepted,
                    offered_delta: drafts.len(),
                    finish,
                });
                return (events, dec_t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }

    match eng.decode_slots(&dec_slots, &dec_toks) {
        Ok(logits_batch) => {
            for (&s, logits) in dec_slots.iter().zip(logits_batch.iter()) {
                let slot = batch_slots[s].as_mut().unwrap();
                let max_new = slot.max_new;
                let a = &mut slot.state;
                let tok = sample_or_grammar(
                    logits,
                    &a.samp,
                    &a.generated,
                    &mut a.rng,
                    a.matcher.as_ref(),
                );
                match tok {
                    None => events.push(DecodeStepEvent {
                        id: SlotId::Batch(s),
                        tokens: Vec::new(),
                        accepted_delta: 0,
                        offered_delta: 0,
                        finish: Some(FinishReason::Stop),
                    }),
                    Some(t) => {
                        if !a.ignore_eos && a.eos_ids.contains(&t) {
                            events.push(DecodeStepEvent {
                                id: SlotId::Batch(s),
                                tokens: Vec::new(),
                                accepted_delta: 0,
                                offered_delta: 0,
                                finish: Some(FinishReason::Stop),
                            });
                        } else {
                            if let Some(m) = a.matcher.as_mut() {
                                let _ = m.advance(t as u32);
                            }
                            if let Some(cp) = a.copy_proposer.as_mut() {
                                cp.push(t);
                            }
                            a.generated.push(t);
                            let finish = if a.generated.len() >= max_new {
                                Some(FinishReason::Length)
                            } else {
                                a.next_tok = Some(t);
                                None
                            };
                            events.push(DecodeStepEvent {
                                id: SlotId::Batch(s),
                                tokens: vec![t],
                                accepted_delta: 0,
                                offered_delta: 0,
                                finish,
                            });
                        }
                    }
                }
            }
        }
        Err(_) => {
            for &s in &dec_slots {
                events.push(DecodeStepEvent {
                    id: SlotId::Batch(s),
                    tokens: Vec::new(),
                    accepted_delta: 0,
                    offered_delta: 0,
                    finish: Some(FinishReason::Error),
                });
            }
        }
    }
    (events, dec_t0.elapsed().as_secs_f64() * 1000.0)
}

impl EngineCore for Inkling2Core {
    type SlotState = Inkling2SlotState;

    fn max_context(&self) -> usize {
        self.eng.opts.max_ctx
    }

    fn n_slots(&self) -> usize {
        self.eng.sessions.len()
    }

    fn vision_enabled(&self) -> bool {
        self.vision_worker.is_some()
    }

    fn pool_report(&self) -> (u64, u64, u64, Vec<u64>, u64) {
        let p = self.eng.kv_ledger.pool_figures_from_ledger(None);
        let kv_mib = (self.eng.mem_figures().kv / (1024 * 1024)) as u64;
        (p.cells, p.free, p.main, p.slots, kv_mib)
    }

    fn total_tokens(&self) -> usize {
        self.eng.total_kv_tokens()
    }

    fn kv_pool_tokens(&self) -> usize {
        self.eng.kv_ledger.pool_tokens()
    }

    fn slot_kv_tokens(&self, id: SlotId) -> usize {
        id.batch_index()
            .and_then(|s| self.eng.sessions.get(s))
            .map_or(0, |s| s.n_seen)
    }

    fn take_mem_dirty(&mut self) -> bool {
        std::mem::replace(&mut self.mem_dirty, false) || self.eng.conv_cache.take_dirty()
    }

    fn idle_evict_enabled(&self) -> bool {
        self.eng.opts.kv_idle_evict_s > 0
    }

    fn emit_mem(&self, out: &mut dyn Write) -> io::Result<()> {
        let m = self.eng.mem_figures();
        let ec = self.eng.expert_cache_stats();
        let pf = probe_mem_figures();
        let fields = [
            ("weights", m.weights as u64),
            ("expert_cache", ec.mapped_bytes),
            ("expert_reclaimable", ec.reclaimable_bytes),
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

    fn admit_request(
        &mut self,
        id: SlotId,
        req: SlotRequest,
        frame: Option<Vec<u8>>,
        busy_slots: &[bool],
    ) -> std::result::Result<AdmitOutcome<Self::SlotState>, SlotRequestError> {
        let slot = id.batch_index().unwrap_or(0);
        let is_bp = req.is_bprefill();
        let is_vis = req.is_vision();
        let img_keys = req.img_keys;
        let img_px = req.img_px;
        let parsed = req.gen;
        if parsed.prompt_ids.is_empty() {
            return Err(SlotRequestError::new(Some(slot), is_bp, "empty prompt"));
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

        let matcher = match GrammarCtx::compile_lazy(
            &mut self.grammar_ctx,
            &self.model_path,
            self.eng.meta().vocab_unpadded,
            &self.eos_ids,
            parsed.json_schema.as_deref(),
        ) {
            Ok(m) => m,
            Err(e) => {
                return Err(SlotRequestError::new(Some(slot), is_bp, e));
            }
        };

        let copy_proposer = if copy_enabled() {
            Some(AdaptiveCopy::new(&parsed.prompt_ids))
        } else {
            None
        };

        let state = Inkling2SlotState {
            generated: Vec::new(),
            next_tok: None,
            samp,
            rng,
            ignore_eos: parsed.ignore_eos,
            eos_ids: self.eos_ids.clone(),
            matcher,
            copy_proposer,
            vision_pics: Vec::new(),
            vision_row_off: 0,
        };

        if is_vis {
            let Some(ref vw) = self.vision_worker else {
                return Err(SlotRequestError::new(
                    Some(slot),
                    is_bp,
                    "vision tower not loaded",
                ));
            };
            self.pending_vision[slot] = Some(PendingInkling2Vision {
                prompt_ids: parsed.prompt_ids,
                use_cache: parsed.use_cache,
                state,
            });
            vw.submit_async(slot, img_keys, img_px, frame);
            return Ok(AdmitOutcome::PendingVision {
                state: Inkling2SlotState {
                    generated: Vec::new(),
                    next_tok: None,
                    samp: SampCfg::default(),
                    rng: Mt19937_64::default(),
                    ignore_eos: parsed.ignore_eos,
                    eos_ids: self.eos_ids.clone(),
                    matcher: None,
                    copy_proposer: None,
                    vision_pics: Vec::new(),
                    vision_row_off: 0,
                },
            });
        }

        let reuse = self
            .prepare_prefix_for_slot(slot, &parsed.prompt_ids, parsed.use_cache, busy_slots, true)
            .map_err(|e| SlotRequestError::new(Some(slot), is_bp, e))?;

        Ok(AdmitOutcome::Prefill {
            reuse,
            exact_tok: None,
            state,
        })
    }

    fn poll_vision(&mut self) -> Vec<VisionPollOutcome<Self::SlotState>> {
        let mut out = Vec::new();
        let Some(vw) = self.vision_worker.as_ref() else {
            return out;
        };
        let mut ready_jobs = Vec::new();
        while let Some(done) = vw.try_take_done() {
            ready_jobs.push(done);
        }
        for done in ready_jobs {
            let Some(mut pv) = self.pending_vision[done.slot].take() else {
                continue;
            };
            match done.res {
                Err(error) => out.push(VisionPollOutcome::Failed {
                    slot: done.slot,
                    error,
                }),
                Ok((pics, vision_total_ms, vision_prep_ms, vrow_line)) => {
                    let reuse = match self.prepare_prefix_for_slot(
                        done.slot,
                        &pv.prompt_ids,
                        pv.use_cache,
                        &[],
                        false,
                    ) {
                        Ok(r) => r,
                        Err(error) => {
                            out.push(VisionPollOutcome::Failed {
                                slot: done.slot,
                                error,
                            });
                            continue;
                        }
                    };
                    if let Some(img_tok) = self.img_tok {
                        pv.state.vision_row_off = pv.prompt_ids[..reuse]
                            .iter()
                            .filter(|&&id| id == img_tok)
                            .count();
                    }
                    pv.state.vision_pics = pics;
                    out.push(VisionPollOutcome::Ready {
                        slot: done.slot,
                        vrow_line: Some(vrow_line),
                        vision_total_ms,
                        vision_prep_ms,
                        reuse,
                        exact_tok: None,
                        state: pv.state,
                    });
                }
            }
        }
        out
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
        let s = slot.id.batch_index().unwrap_or(0);
        let chunk_t0 = Instant::now();
        let chunk_cap = self.eng.opts.max_chunk;
        let end = (slot.prefill_pos + chunk_cap).min(slot.prompt.len());
        let slice = &slot.prompt[slot.prefill_pos..end];
        let is_last = end == slot.prompt.len();
        let dec_share = interleaver.decode_share();
        let mut decode_in_chunk_ms = 0.0f64;
        let tree_cfg = self.tree_cfg;
        let has_dec_now = has_decoders && !is_fast_admit;
        let mut on_yield =
            |eng: &mut Inkling2Engine, pf_ms: f64| -> talus_core_api::Result<(f64, bool)> {
                let (events0, dec0_ms) = run_inkling2_decode_round(eng, tree_cfg, siblings);
                let ran0 = !events0.is_empty();
                apply_yield_decode_events(events0, siblings, out, |_done, _reason| {}).map_err(
                    |e| talus_core_api::CoreError::IoError {
                        message: format!("stdout: {e}"),
                    },
                )?;
                let still_dec0 = has_decoding_sibling(siblings);
                let mut yield_err: Option<talus_core_api::CoreError> = None;
                let (_pf, keep) = drain_layer_yield_decode(
                    interleaver,
                    pf_ms,
                    dec0_ms,
                    ran0,
                    still_dec0,
                    &mut decode_in_chunk_ms,
                    || {
                        let (evs, dms) = run_inkling2_decode_round(eng, tree_cfg, siblings);
                        let ran = !evs.is_empty();
                        if let Err(e) =
                            apply_yield_decode_events(evs, siblings, out, |_done, _reason| {})
                        {
                            yield_err = Some(talus_core_api::CoreError::IoError {
                                message: format!("stdout: {e}"),
                            });
                            return (false, dms, false);
                        }
                        (ran, dms, has_decoding_sibling(siblings))
                    },
                );
                if let Some(e) = yield_err {
                    return Err(e);
                }
                Ok((0.0, keep))
            };
        let mut flat_rows: Vec<(usize, usize, usize)> = Vec::new(); // (local_idx, pic_idx, row_off)
        if let Some(img_tok) = self.img_tok {
            if !slot.state.vision_pics.is_empty() {
                let cur_row = slot.state.vision_row_off;
                let mut next_row = cur_row;
                let mut pic_idx = 0usize;
                let mut rem_skip = cur_row;
                while pic_idx < slot.state.vision_pics.len()
                    && rem_skip >= slot.state.vision_pics[pic_idx].n_rows
                {
                    rem_skip -= slot.state.vision_pics[pic_idx].n_rows;
                    pic_idx += 1;
                }
                let mut in_pic_off = rem_skip;
                for (li, &tok) in slice.iter().enumerate() {
                    if tok == img_tok && pic_idx < slot.state.vision_pics.len() {
                        let pic = &slot.state.vision_pics[pic_idx];
                        flat_rows.push((li, pic_idx, in_pic_off));
                        in_pic_off += 1;
                        next_row += 1;
                        if in_pic_off >= pic.n_rows {
                            in_pic_off = 0;
                            pic_idx += 1;
                        }
                    }
                }
                slot.state.vision_row_off = next_row;
            }
        }
        let vision_overrides: Vec<(usize, &[f32])> = flat_rows
            .iter()
            .map(|&(li, pi, ro)| {
                let pic = &slot.state.vision_pics[pi];
                let d = pic.hidden;
                (li, &pic.embeds[ro * d..(ro + 1) * d])
            })
            .collect();
        let outcome = self
            .eng
            .prefill_chunk_with_vision_yield(
                s,
                slice,
                &vision_overrides,
                is_last,
                None,
                yield_planner,
                has_dec_now,
                dec_share,
                has_dec_now.then_some(&mut on_yield),
            )
            .map_err(|e| PrefillError::err(e.to_string()))?;
        let chunk_ms = (chunk_t0.elapsed().as_secs_f64() * 1000.0 - decode_in_chunk_ms).max(0.0);
        let maybe_logits = outcome.logits;

        let first = if is_last {
            if slot.max_new == 0 {
                Some(FirstTokenOutcome {
                    token: None,
                    hit_eos: false,
                    finish_override: Some(FinishReason::Length),
                })
            } else if let Some(logits) = maybe_logits {
                let a = &mut slot.state;
                match sample_or_grammar(
                    &logits,
                    &a.samp,
                    &a.generated,
                    &mut a.rng,
                    a.matcher.as_ref(),
                ) {
                    None => Some(FirstTokenOutcome {
                        token: None,
                        hit_eos: false,
                        finish_override: None,
                    }),
                    Some(t) => {
                        let hit_eos = !a.ignore_eos && a.eos_ids.contains(&t);
                        if let Some(m) = a.matcher.as_mut() {
                            let _ = m.advance(t as u32);
                        }
                        if let Some(cp) = a.copy_proposer.as_mut() {
                            cp.push(t);
                        }
                        a.generated.push(t);
                        if !hit_eos && a.generated.len() < slot.max_new {
                            a.next_tok = Some(t);
                        }
                        Some(FirstTokenOutcome {
                            token: Some(t),
                            hit_eos,
                            finish_override: None,
                        })
                    }
                }
            } else {
                Some(FirstTokenOutcome {
                    token: None,
                    hit_eos: false,
                    finish_override: None,
                })
            }
        } else {
            None
        };

        Ok(PrefillChunkOutcome {
            consumed: slice.len(),
            compute_ms: chunk_ms,
            credit_ms: outcome.unyielded_tail_ms,
            done: is_last,
            first,
            lazy_reuse: None,
            dirty_mem: false,
        })
    }

    fn decode_step(
        &mut self,
        _main_slot: Option<&mut DriverSlot<Self::SlotState>>,
        batch_slots: &mut [Option<DriverSlot<Self::SlotState>>],
    ) -> (Vec<DecodeStepEvent>, f64) {
        run_inkling2_decode_round(&mut self.eng, self.tree_cfg, batch_slots)
    }

    fn evict_idle(&mut self, _now: Instant, busy: &[bool]) -> Vec<usize> {
        let evicted = self.eng.evict_expired_idle(busy);
        if !evicted.is_empty() {
            self.mem_dirty = true;
        }
        evicted
    }

    fn evict_now(&mut self, busy: &[bool]) -> (bool, Vec<usize>, Option<String>) {
        let (any_busy, evicted) = self.eng.evict_now_idle(busy);
        let vrow = if !any_busy {
            let _ = self.eng.conv_cache.evict_unpinned_bytes(0, true);
            self.vision_worker
                .as_ref()
                .map(Inkling2VisionWorker::clear_sync)
        } else {
            None
        };
        if !evicted.is_empty() || vrow.is_some() {
            self.mem_dirty = true;
        }
        (any_busy, evicted, vrow)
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

        struct Target<'a> {
            core: &'a mut Inkling2Core,
            busy: &'a [bool],
        }
        impl ShrinkTarget for Target<'_> {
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
                    ShedClass::DecodeGraphs => {
                        self.core.eng.drop_graphs();
                    }
                    ShedClass::VisionCache => {
                        if !self.busy.iter().any(|&b| b) {
                            if let Some(vw) = self.core.vision_worker.as_ref() {
                                let (vf, line) = vw.trim_sync(rem as usize);
                                out.freed_bytes = out.freed_bytes.saturating_add(vf as u64);
                                if vf > 0 {
                                    out.vrow_line = Some(line);
                                }
                            }
                        }
                    }
                    ShedClass::PromptCacheRam => {
                        let rel = self
                            .core
                            .eng
                            .conv_cache
                            .evict_unpinned_bytes(rem as usize, true)
                            as u64;
                        out.freed_bytes = out.freed_bytes.saturating_add(rel);
                    }
                    ShedClass::KvPoolIdle => {
                        let (ev, kv_freed) = self.core.eng.shrink_idle(rem as usize, self.busy);
                        out.freed_bytes = out.freed_bytes.saturating_add(kv_freed as u64);
                        out.evicted_slots.extend(ev);
                    }
                    ShedClass::ExpertCache => {
                        let rel = self.core.eng.shrink_expert_cache(rem);
                        out.freed_bytes = out.freed_bytes.saturating_add(rel);
                    }
                    ShedClass::PromptSnapshots => {}
                }
            }
        }
        let rep = shrink_by_classes(target_bytes, classes, &mut Target { core: self, busy });
        self.mem_dirty = true;
        (
            rep.freed_bytes,
            rep.avail_bytes,
            rep.evicted_slots,
            rep.vrow_line,
        )
    }

    fn clear_all(&mut self) -> ClearOutcome {
        for pv in &mut self.pending_vision {
            *pv = None;
        }
        for s in 0..self.eng.sessions.len() {
            let _ = self.eng.reset_slot(s);
        }
        self.mem_dirty = true;
        ClearOutcome {
            cleared_tokens: 0,
            reply_line: None,
        }
    }

    fn on_slot_finished(&mut self, slot: DriverSlot<Self::SlotState>, _reason: FinishReason) {
        if let Some(s) = slot.id.batch_index() {
            if let Some(pv) = self.pending_vision.get_mut(s) {
                *pv = None;
            }
        }
    }

    fn pin(&mut self) -> Option<String> {
        for s in &mut self.eng.sessions {
            s.pinned = true;
        }
        None
    }

    fn unpin(&mut self) -> Option<String> {
        for s in &mut self.eng.sessions {
            s.pinned = false;
        }
        None
    }

    fn vgeom_line(&self) -> Option<String> {
        Some(
            self.vision_worker
                .as_ref()
                .map_or_else(|| "VGEOM 0 0 0".to_string(), |vw| vw.vgeom_line.clone()),
        )
    }

    fn save_slot(&mut self, path: &str) -> SessionCommandOutcome {
        if path.is_empty() {
            return session_err_outcome(
                SessionStatus {
                    error: SessionError::Invalid,
                    published: false,
                    dir_flush_unsupported: false,
                },
                "missing path",
            );
        }
        let t0 = Instant::now();
        match self.eng.save_slot_file(0, std::path::Path::new(path)) {
            Ok((n_tokens, bytes)) => SessionCommandOutcome::Saved {
                n_tokens,
                bytes,
                ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
            Err((status, why)) => session_err_outcome(status, &why),
        }
    }

    fn restore_slot(&mut self, path: &str) -> SessionCommandOutcome {
        if path.is_empty() {
            return session_err_outcome(
                SessionStatus {
                    error: SessionError::Invalid,
                    published: false,
                    dir_flush_unsupported: false,
                },
                "missing path",
            );
        }
        let t0 = Instant::now();
        match self.eng.restore_slot_file(0, std::path::Path::new(path)) {
            Ok((n_tokens, bytes)) => {
                self.mem_dirty = true;
                SessionCommandOutcome::Restored {
                    n_tokens,
                    bytes,
                    ms: t0.elapsed().as_secs_f64() * 1000.0,
                }
            }
            Err((status, why)) => session_err_outcome(status, &why),
        }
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
        kv_pool_tokens: cli.kv_config.pool_tokens,
        kv_grow: cli.kv_config.elastic_grow(),
        kv_format: cli.kv_format,
        kv_idle_evict_s: cli.kv_config.idle_evict_s,
        kv_config: Some(cli.kv_config.clone()),
        conv_cache_mib: cli.conv_cache_config.ram_mib,
        conv_cache_slots: cli.conv_cache_config.max_slots,
        conv_cache_config: Some(cli.conv_cache_config.clone()),
        expert_cache_config: Some(cli.expert_cache_config.clone()),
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
        let vision = cli
            .mmproj
            .as_deref()
            .and_then(|p| Inkling2Vision::open(p, cli.vision_cache_config.row_cache_bytes()).ok());
        let vrow = vision.as_ref().map(Inkling2Vision::vrow_line);
        let vision_worker = vision.map(Inkling2VisionWorker::spawn);
        let kv_str = KvFormat::from_tki_abi(cli.kv_format).as_str();
        let info = format!(
            "INFO engine=inkling2 arch={} visits={} batch_slots={} slot_cache=1 slot_prefill=1 slot_prefill_vision={} kv={} dspark={} grammar=json_schema",
            eng.meta().arch,
            eng.meta().n_visits,
            eng.sessions.len(),
            usize::from(vision_worker.is_some()),
            kv_str,
            if eng.dspark.is_some() { 1 } else { 0 },
        );
        let ready = format!("{} stop", eng.opts.max_ctx);
        let input = Arc::new(InputQueue::new());
        let mut backend = BatchedEngineDriver::new(
            Inkling2Core::new(eng, cli.model.clone(), eos_ids, vision_worker),
            Arc::clone(&input),
        );
        let startup = ServeStartup {
            info: &info,
            vrow: vrow.as_deref(),
            ready: &ready,
        };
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
    let tok_owned;
    let tok_str = match cli.tokens.as_deref() {
        Some(s) if let Some(path) = s.strip_prefix('@') => {
            tok_owned = match std::fs::read_to_string(path) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("talus-inkling2: read {path}: {e}");
                    return 2;
                }
            };
            tok_owned.as_str()
        }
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
    if let Ok(dump_path) = std::env::var("TALUS_INKLING2_TEACHER_LOGITS") {
        let n_score: usize = std::env::var("TALUS_INKLING2_TEACHER_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64)
            .min(prompt.len().saturating_sub(1));
        let v_chunk: usize = std::env::var("TALUS_INKLING2_TEACHER_VERIFY")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);
        let prefix_len = prompt.len() - n_score;
        let chunk = eng.opts.max_chunk;
        let mut pos = 0usize;
        let mut first_logits = Vec::new();
        while pos < prefix_len {
            let end = (pos + chunk).min(prefix_len);
            let last = end == prefix_len;
            match eng.prefill_chunk(0, &prompt[pos..end], last, None) {
                Ok(Some(l)) => first_logits = l,
                Ok(None) => {}
                Err(e) => {
                    eprintln!("talus-inkling2: teacher prefill failed: {e}");
                    return 1;
                }
            }
            pos = end;
        }
        let mut all_rows: Vec<Vec<f32>> = Vec::with_capacity(n_score);
        if v_chunk <= 1 {
            all_rows.push(first_logits);
            for &tok in &prompt[prefix_len..prompt.len() - 1] {
                match eng.decode_slots(&[0], &[tok]) {
                    Ok(mut rows) => all_rows.push(rows.remove(0)),
                    Err(e) => {
                        eprintln!("talus-inkling2: teacher decode failed: {e}");
                        return 1;
                    }
                }
            }
        } else {
            all_rows.push(first_logits);
            let tail = &prompt[prefix_len..prompt.len() - 1];
            let mut off = 0usize;
            while off < tail.len() {
                let take = v_chunk.min(tail.len() - off);
                let slice = &tail[off..off + take];
                let pos0 = eng.sessions[0].n_seen;
                match eng.verify_window(0, slice) {
                    Ok(rows) => {
                        all_rows.extend(rows);
                        if let Err(e) = eng.commit_verify(0, pos0, slice.len(), slice.len()) {
                            eprintln!("talus-inkling2: teacher commit failed: {e}");
                            return 1;
                        }
                    }
                    Err(e) => {
                        eprintln!("talus-inkling2: teacher verify failed: {e}");
                        return 1;
                    }
                }
                off += take;
            }
        }
        let mut out_f = match std::fs::File::create(&dump_path) {
            Ok(f) => std::io::BufWriter::new(f),
            Err(e) => {
                eprintln!("talus-inkling2: create {dump_path}: {e}");
                return 1;
            }
        };
        let v_u = all_rows.first().map_or(0, Vec::len) as u32;
        let n_u = all_rows.len() as u32;
        use std::io::Write as _;
        let _ = out_f.write_all(&n_u.to_le_bytes());
        let _ = out_f.write_all(&v_u.to_le_bytes());
        for row in &all_rows {
            let bytes =
                unsafe { std::slice::from_raw_parts(row.as_ptr() as *const u8, row.len() * 4) };
            let _ = out_f.write_all(bytes);
        }
        let _ = out_f.flush();
        eprintln!(
            "talus-inkling2: dumped {n_u}x{v_u} teacher logits (prefix={prefix_len}, v_chunk={v_chunk}) to {dump_path}"
        );
        return 0;
    }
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
                let skip0 = if conf_thr > 0.0 {
                    tree_cfg.greedy_skip0
                } else {
                    0.0
                };
                if use_feag_tree && tree_cap >= 3 {
                    match eng.draft_feag_tree_greedy(
                        0,
                        anchor,
                        pos0,
                        tree_cap,
                        conf_thr,
                        skip0,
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
                    let (ds_ids, confs) = match eng
                        .draft_dspark(0, anchor, pos0, max_d, conf_thr, skip0, false, &eos_ids)
                    {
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
                        && skip0 > 0.0
                        && confs.first().copied().unwrap_or(1.0) < skip0;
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
