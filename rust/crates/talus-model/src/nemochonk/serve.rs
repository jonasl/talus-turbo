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

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::grammar::{self, GrammarCtx};
use crate::nemochonk::{
    NemochonkEngine, NemochonkOptions, NemochonkVision, PrefillI4Scope, TrunkQuant, IMG_END_TOK,
    IMG_TOK, MAX_BATCH_SLOTS, MAX_VERIFY_ROWS,
};
use crate::qwen4exp::spec::parse_logit_bias;
use talus_mem::kv_pool::SessionPoolController;
use talus_mem::probe::probe_mem_figures;
use talus_sched::{
    parse_gen_line, write_badm_line, write_bdone_line, write_bevict_line, write_bp_err_line,
    write_bpadmit_line, write_bpdone_line, write_bpp_line, write_bpresume_line, write_bpt_line,
    write_bt_line, write_done_line, write_evict_reply, write_mem_line, write_pool_line,
    write_pp_line, write_resume_line, write_slot_err_line, write_token_line, BatchDraftStats,
    BatchPrefillDoneStats, CancelToken, DecodeInterleaver, DoneStats, FinishReason, GenCommand,
    InputQueue, LayerYieldPlanner, PrefillCand, PrefillScheduler, SlotCommand,
};
use talus_spec::sampling::{sample_from_logits, Mt19937_64, SampCfg};
use talus_spec::service::SuffixDrafter;
use talus_spec::{copy_cfg_from_env, copy_enabled, CopyMatch, CopyProposer};
use talus_text::json_grammar::Matcher;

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
    kv_format: u32,
    kv_idle_evict_s: u64,
    mtp_gguf: Option<PathBuf>,
    mtp_depth: usize,
    mtp_draft_vocab: usize,
    mtp_draft_vocab_en: bool,
    spec_min_p: f32,
    mtp_window: usize,
    trunk_quant: TrunkQuant,
    prefill_i8: bool,
    prefill_i4_scope: PrefillI4Scope,
    mxfp4_i8: bool,
    npu_dir: Option<PathBuf>,
    dflash_path: Option<PathBuf>,
    drafter_mode: crate::dflash::DrafterMode,
    no_warmup: bool,
    batch_mtp: bool,
    vision: bool,
    mmproj: Option<PathBuf>,
    image: Option<PathBuf>,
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
    let mut max_chunk: usize = 2048;
    let mut batch: usize = 1;
    let mut kv_pool_tokens: usize = 0;
    let mut kv_grow: Option<bool> = None;
    let mut kv_format: u32 = 0;
    let mut kv_idle_evict_s: u64 = 0;
    let mut mtp_gguf: Option<PathBuf> = None;
    let mut mtp_depth: Option<usize> = None;
    let mut mtp_draft_vocab: usize = 49152;
    let mut mtp_draft_vocab_en: bool = true;
    let mut spec_min_p: f32 = 0.45;
    let mut mtp_window: usize = 2048;
    let mut trunk_quant = TrunkQuant::Off;
    let mut prefill_i8 = std::env::var("TALUS_NEMOCHONK_PF_I8")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"));
    let mut prefill_i4_scope = if let Ok(v) = std::env::var("TALUS_NEMOCHONK_PF_I4_SCOPE") {
        PrefillI4Scope::parse(&v).unwrap_or(PrefillI4Scope::Off)
    } else if let Ok(v) = std::env::var("TALUS_NEMOCHONK_PF_I4") {
        PrefillI4Scope::parse(&v).unwrap_or(PrefillI4Scope::Off)
    } else {
        PrefillI4Scope::Off
    };
    let mut mxfp4_i8 = std::env::var("TALUS_NEMOCHONK_MXFP4_I8")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"));
    let mut npu_dir: Option<PathBuf> = None;
    let mut no_warmup = false;
    let mut batch_mtp = false;
    let mut no_mtp = false;
    let mut vision = false;
    let mut mmproj: Option<PathBuf> = None;
    let mut image: Option<PathBuf> = None;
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
            "--kv" => {
                let v = next(&mut i, a)?;
                let parsed = talus_core_api::KvFormat::parse(&v)
                    .map_err(|e| format!("talus-nemochonk: {e}"))?;
                kv_format = parsed.tkn_abi_id().ok_or_else(|| {
                    format!(
                        "talus-nemochonk: unsupported --kv format {v} (fp16|int8|q4_0|k8v4|rht_k4v4|rht_k4v2|rht_k2v2)"
                    )
                })?;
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
                        mtp_depth = Some(n.clamp(0, 7));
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
                mtp_depth = Some(n.clamp(0, 7));
            }
            "--mtp-draft-vocab" => {
                let v = next(&mut i, a)?;
                if v.eq_ignore_ascii_case("full") || v == "0" {
                    mtp_draft_vocab = 0;
                    mtp_draft_vocab_en = false;
                } else if v.eq_ignore_ascii_case("en") {
                    mtp_draft_vocab = 49152;
                    mtp_draft_vocab_en = true;
                } else if let Some(rest) = v.strip_prefix("en:").or_else(|| v.strip_prefix("EN:")) {
                    mtp_draft_vocab = rest
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| format!("talus-nemochonk: invalid {a}: {v}"))?;
                    mtp_draft_vocab_en = true;
                } else {
                    mtp_draft_vocab = v
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| format!("talus-nemochonk: invalid {a}: {v}"))?;
                    mtp_draft_vocab_en = false;
                }
            }
            "--spec-min-p" => {
                let v = next(&mut i, a)?;
                spec_min_p = v
                    .trim()
                    .parse::<f32>()
                    .map_err(|_| format!("talus-nemochonk: invalid float for {a}: {v}"))?
                    .clamp(0.0, 1.0);
            }
            "--trunk-quant" => {
                let v = next(&mut i, a)?;
                trunk_quant = TrunkQuant::parse(&v).ok_or_else(|| {
                    format!("talus-nemochonk: invalid {a} {v:?} (expected off|ffn|balanced|fast)")
                })?;
            }
            "--prefill-i8" => {
                prefill_i8 = true;
            }
            "--no-prefill-i8" => {
                prefill_i8 = false;
            }
            "--prefill-i4" => {
                if !prefill_i4_scope.is_enabled() {
                    prefill_i4_scope = PrefillI4Scope::FfnAndLateGdp {
                        start_layer: PrefillI4Scope::DEFAULT_LATE_START,
                    };
                }
            }
            "--prefill-i4-scope" => {
                let v = next(&mut i, a)?;
                prefill_i4_scope = PrefillI4Scope::parse(&v).ok_or_else(|| {
                    format!(
                        "talus-nemochonk: invalid {a} {v:?} (expected off|ffn|safe|ffn+gdp:<N>|gdp|all)"
                    )
                })?;
            }
            "--no-prefill-i4" => {
                prefill_i4_scope = PrefillI4Scope::Off;
            }
            "--mxfp4-i8" => {
                mxfp4_i8 = true;
            }
            "--no-mxfp4-i8" => {
                mxfp4_i8 = false;
            }
            "--npu" => {
                npu_dir = Some(discover_npu_dir());
            }
            "--npu-dir" => {
                npu_dir = Some(PathBuf::from(next(&mut i, a)?));
            }
            "--batch-mtp" => {
                batch_mtp = true;
            }
            "--no-mtp" => {
                no_mtp = true;
            }
            "--dflash" | "--dflash-gguf" => {
                let _ = next(&mut i, a)?;
            }
            "--drafter" => {
                let _ = next(&mut i, a)?;
            }
            "--vision" => {
                vision = true;
            }
            "--mmproj" => {
                vision = true;
                mmproj = Some(PathBuf::from(next(&mut i, a)?));
            }
            "--image" => {
                vision = true;
                image = Some(PathBuf::from(next(&mut i, a)?));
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
            "--greedy" | "--no-graph" => {}
            "--no-warmup" => {
                no_warmup = true;
            }
            "--mtp-window" => {
                let v = next(&mut i, a)?;
                mtp_window = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("talus-nemochonk: invalid integer for {a}: {v}"))?;
            }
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
        mtp_depth.unwrap_or(3).clamp(0, 7)
    };
    if mmproj.is_none() {
        if let Ok(p) = std::env::var("TALUS_VISION_MM") {
            if !p.trim().is_empty() {
                mmproj = Some(PathBuf::from(p));
                vision = true;
            }
        }
    }
    let (dflash_str, drafter_mode) =
        crate::dflash::parse_drafter_cli(argv, "TALUS_NEMOCHONK_DFLASH")?;
    let dflash_path = dflash_str.map(PathBuf::from);
    Ok(NemochonkCli {
        model,
        max_context,
        max_chunk,
        batch,
        kv_pool_tokens,
        kv_grow,
        kv_format,
        kv_idle_evict_s,
        mtp_gguf,
        mtp_depth,
        mtp_draft_vocab,
        mtp_draft_vocab_en,
        spec_min_p,
        mtp_window,
        trunk_quant,
        prefill_i8,
        prefill_i4_scope,
        mxfp4_i8,
        npu_dir,
        dflash_path,
        drafter_mode,
        no_warmup,
        batch_mtp,
        vision,
        mmproj,
        image,
        serve,
        tokens,
        prompt,
        max_new,
        eos_ids,
        reasoning_effort,
    })
}

fn discover_npu_dir() -> PathBuf {
    if let Ok(d) = std::env::var("TALUS_NPU_DIR") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
        {
            let cand = root.join("tools").join("npu");
            if cand.join("talus_npu_nemochonk_aie2p.xclbin").is_file() {
                return cand;
            }
        }
    }
    PathBuf::from("tools/npu")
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

fn emit_mem_only(eng: &NemochonkEngine, out: &mut (impl Write + ?Sized)) {
    let mf = probe_mem_figures();
    let _ = write_mem_line(
        out,
        &[
            ("weights", eng.weights_bytes() as u64),
            ("mtp", eng.mtp_bytes() as u64),
            ("conv_cache", eng.conv_cache_bytes() as u64),
            ("fp_mib", mf.fp_mib),
            ("file_bytes", mf.file_kib.saturating_mul(1024)),
            ("gtt_mib", mf.gtt_kib >> 10),
            ("anon_mib", mf.anon_kib >> 10),
        ],
    );
}

fn emit_pool_only(
    eng: &NemochonkEngine,
    n_slots: usize,
    solo_session: usize,
    out: &mut (impl Write + ?Sized),
) {
    let kv_mib = eng.kv_bytes() as u64 / 1_048_576;
    let (cells, free, main, slots) = eng.kv_pool_figures(n_slots, solo_session);
    let _ = write_pool_line(out, cells, free, main, &slots, kv_mib);
}

fn emit_mem_report(
    eng: &NemochonkEngine,
    n_slots: usize,
    solo_session: usize,
    out: &mut (impl Write + ?Sized),
) {
    emit_mem_only(eng, out);
    emit_pool_only(eng, n_slots, solo_session, out);
}

/// Converts engine errors to the wire text expected by `talus-server`.
///
/// `CoreError::InvalidArgument` adds an `invalid argument:` prefix.  Pool-full errors must start
/// with `KV pool full` on the wire so the server selects its HTTP 503/`kv_pool_full` path.
fn engine_error_text(e: &talus_core_api::CoreError) -> String {
    match e {
        talus_core_api::CoreError::InvalidArgument { reason }
            if reason.starts_with("KV pool full") =>
        {
            reason.clone()
        }
        _ => e.to_string(),
    }
}

fn bgen_error_message(e: &talus_core_api::CoreError, context: &str) -> String {
    let msg = engine_error_text(e);
    if msg.starts_with("KV pool full") {
        // A hard ERR is intentional: `ERR BGEN:` is retried as a slot refusal by BatchClient.
        format!("ERR {msg}")
    } else {
        format!("ERR BGEN: {context}{msg}")
    }
}

fn bp_error_message_from_text(slot: usize, msg: String, context: &str) -> String {
    if msg.starts_with("KV pool full") {
        format!("BPERR {slot} {msg}")
    } else {
        format!("BPERR {slot} {context}{msg}")
    }
}

fn bp_error_message(slot: usize, e: &talus_core_api::CoreError, context: &str) -> String {
    bp_error_message_from_text(slot, engine_error_text(e), context)
}

/// Applies additive logit biases into `scratch` (cloning `logits` if needed) and selects a token
/// under optional `grammar` and `samp` settings.
fn pick_token_from_logits(
    logits: &[f32],
    samp: &SampCfg,
    greedy: bool,
    hist: &[i32],
    rng: &mut Mt19937_64,
    logit_bias: Option<&[f32]>,
    grammar: Option<&Matcher>,
    scratch: &mut Vec<f32>,
) -> Option<i32> {
    let biased: &[f32] = if let Some(bias) = logit_bias {
        scratch.clear();
        scratch.extend(
            logits
                .iter()
                .zip(bias.iter())
                .map(|(&l, &b)| if b != 0.0 { l + b } else { l }),
        );
        scratch.as_slice()
    } else {
        logits
    };
    if let Some(m) = grammar {
        let mut g_scratch = Vec::new();
        grammar::pick(m, biased, greedy, &mut g_scratch, |x| {
            sample_from_logits(x, samp, hist, rng)
        })
    } else if greedy {
        Some(talus_spec::sampling::greedy_argmax(biased))
    } else {
        Some(sample_from_logits(biased, samp, hist, rng))
    }
}

/// Adapter over `talus_sched::strip_vision_tokens` keeping existing tuple call sites concise.
fn strip_vision_tokens(tokens: &[&str]) -> (String, Option<String>, Option<String>, Option<f64>) {
    let m = talus_sched::strip_vision_tokens(tokens);
    (m.gen_line, m.img_keys, m.img_bytes, m.decode_share)
}

/// Encodes all pictures in a `GENI`/`BGENI`/`BPREFILL` `@raw` frame through `NemochonkVision`, checks
/// `[IMG]` count parity against `prompt_ids`, and returns `(all_rows, prep_ms, tower_ms)`.
fn encode_vision_frame_rows(
    vision: Option<&mut NemochonkVision>,
    img_keys: Option<&str>,
    img_bytes: Option<&str>,
    frame: Option<&[u8]>,
    prompt_ids: &[i32],
) -> Result<(Vec<f32>, f64, f64), String> {
    let vis = vision.ok_or_else(|| "this engine has no vision tower loaded".to_string())?;
    let slices = talus_sched::slice_raw_vision_frame(img_keys, img_bytes, frame)?;

    let mut all_rows: Vec<f32> = Vec::new();
    let mut total_rows = 0usize;
    let mut prep_ms = 0.0f64;
    let mut tower_ms = 0.0f64;
    for (key, slice) in slices {
        let (rows, n_rows, pm, tm) = vis.encode_cached(key, slice).map_err(|e| e.to_string())?;
        all_rows.extend_from_slice(&rows);
        total_rows += n_rows;
        prep_ms += pm;
        tower_ms += tm;
    }

    let prompt_imgs = prompt_ids.iter().filter(|&&id| id == IMG_TOK).count();
    if prompt_imgs != total_rows {
        return Err(format!(
            "vision row count mismatch: prompt has {prompt_imgs} [IMG] tokens, tower produced {total_rows}"
        ));
    }
    Ok((all_rows, prep_ms, tower_ms))
}

/// Online-calibrated speculative draft policy tuned for NemoChonk's 512-expert verify curve
/// (shared implementation in `talus_spec::HybridSpecPolicy`).
type NemochonkSpecPolicy = talus_spec::HybridSpecPolicy;

/// Metadata tracking how a round's drafts were produced so observations update the right proposer.
#[derive(Debug, Clone, Copy)]
enum DraftOrigin {
    MtpOnly,
    CopyBypass(CopyMatch),
    SuffixBypass {
        match_len: i32,
    },
    MtpChainCopy {
        mtp_len: usize,
        m: CopyMatch,
        chain_len: usize,
    },
    MtpChainSuffix {
        mtp_len: usize,
        match_len: i32,
        chain_len: usize,
    },
}

/// Proposes zero-cost drafts using `CopyProposer` (long spans up to `MAX_VERIFY_ROWS - 1 = 15`)
/// or `SuffixDrafter` (`min_match = 3`, `max_match = 64`) gated by `NemochonkSpecPolicy`.
fn propose_zero_cost_drafts(
    copy: Option<&CopyProposer>,
    suffix: &mut SuffixDrafter,
    policy: &NemochonkSpecPolicy,
    max_room: usize,
    sampled: bool,
    eos_ids: &[i32],
) -> Option<(Vec<i32>, DraftOrigin)> {
    if max_room < 2 {
        return None;
    }
    let cap = (MAX_VERIFY_ROWS - 1).min(max_room);
    // 1. Long-span CopyProposer (up to 15 draft tokens; require_resume on sampled requests).
    if let Some(cp) = copy {
        let mut cbuf = Vec::with_capacity(cap);
        if let Some(m) = cp.propose(
            &[],
            cap,
            sampled,
            sampled,
            |t| eos_ids.contains(&t),
            &mut cbuf,
        ) {
            let best_k = cp.choose_len(&m, cbuf.len(), 0.07, 0.03);
            if best_k >= 2 {
                cbuf.truncate(best_k);
                return Some((cbuf, DraftOrigin::CopyBypass(m)));
            }
        }
    }
    // 2. SuffixDrafter using REAL `suffix.last_match()` and calibrated NemoChonk verify costs.
    let mut sbuf = [0i32; MAX_VERIFY_ROWS];
    let n_suf = suffix.propose(cap as i32, &mut sbuf[..cap]) as usize;
    let mlen = suffix.last_match();
    if n_suf >= 2 {
        let best_k = policy.choose_suffix(n_suf, mlen, sampled);
        if best_k >= 2 {
            // Stop at EOS if present in suffix continuation
            let mut take = best_k;
            for (i, &t) in sbuf[..best_k].iter().enumerate() {
                if eos_ids.contains(&t) {
                    take = i + 1;
                    break;
                }
            }
            if take >= 2 {
                return Some((
                    sbuf[..take].to_vec(),
                    DraftOrigin::SuffixBypass { match_len: mlen },
                ));
            }
        }
    }
    None
}

/// Attempts to extend an MTP draft vector with a zero-cost `CopyProposer` or `SuffixDrafter` chain
/// up to `cap_total` total drafts (`<= MAX_VERIFY_ROWS - 1`).
fn try_chain_after_mtp(
    drafts: &mut Vec<i32>,
    copy: Option<&CopyProposer>,
    suffix: &mut SuffixDrafter,
    policy: &NemochonkSpecPolicy,
    cap_total: usize,
    sampled: bool,
    eos_ids: &[i32],
) -> DraftOrigin {
    let mtp_len = drafts.len();
    let cap_rem = cap_total.min(MAX_VERIFY_ROWS - 1).saturating_sub(mtp_len);
    if cap_rem == 0 || mtp_len == 0 || drafts.iter().any(|t| eos_ids.contains(t)) {
        return DraftOrigin::MtpOnly;
    }
    // 1. Try CopyProposer chain first (establishes resume anchor after a short edit!)
    if let Some(cp) = copy {
        let mut cbuf = Vec::with_capacity(cap_rem);
        if let Some(m) = cp.propose(
            drafts,
            cap_rem,
            sampled,
            false,
            |t| eos_ids.contains(&t),
            &mut cbuf,
        ) {
            let best_k = cp.choose_len(&m, cbuf.len(), 0.06, 0.03);
            if best_k > 0 {
                drafts.extend_from_slice(&cbuf[..best_k]);
                return DraftOrigin::MtpChainCopy {
                    mtp_len,
                    m,
                    chain_len: best_k,
                };
            }
        }
    }
    // 2. Try SuffixDrafter chain (`min_match = 4` greedy / `6` sampled)
    let mut cbuf = [0i32; MAX_VERIFY_ROWS];
    let min_m = if sampled { 6 } else { 4 };
    let (cn, mlen) = suffix.propose_chain(
        drafts,
        mtp_len as i32,
        cap_rem as i32,
        min_m,
        &mut cbuf[..cap_rem],
    );
    if cn > 0 {
        let best_k = policy.choose_chain(1 + mtp_len, cn as usize, mlen, sampled);
        if best_k > 0 {
            let mut take = best_k;
            for (i, &t) in cbuf[..best_k].iter().enumerate() {
                if eos_ids.contains(&t) {
                    take = i + 1;
                    break;
                }
            }
            if take > 0 {
                drafts.extend_from_slice(&cbuf[..take]);
                return DraftOrigin::MtpChainSuffix {
                    mtp_len,
                    match_len: mlen,
                    chain_len: take,
                };
            }
        }
    }
    DraftOrigin::MtpOnly
}

fn observe_draft_origin(
    origin: DraftOrigin,
    copy: &mut Option<CopyProposer>,
    policy: &mut NemochonkSpecPolicy,
    draft_len: usize,
    n_acc: usize,
    round_ms: f64,
) {
    match origin {
        DraftOrigin::MtpOnly => {
            policy.observe_mtp(n_acc, round_ms);
        }
        DraftOrigin::CopyBypass(cm) => {
            policy.observe_lookup(1 + draft_len, 0, 0, 0, round_ms);
            if let Some(ref mut cp) = copy {
                cp.observe(&cm, draft_len, n_acc, false);
            }
        }
        DraftOrigin::SuffixBypass { match_len } => {
            policy.observe_lookup(1 + draft_len, draft_len, n_acc, match_len, round_ms);
        }
        DraftOrigin::MtpChainCopy {
            mtp_len,
            m,
            chain_len,
        } => {
            if n_acc >= mtp_len {
                if let Some(ref mut cp) = copy {
                    cp.observe(&m, chain_len, n_acc - mtp_len, true);
                }
            }
        }
        DraftOrigin::MtpChainSuffix {
            mtp_len,
            match_len,
            chain_len,
        } => {
            if n_acc >= mtp_len {
                policy.observe_chain(chain_len, n_acc - mtp_len, match_len);
            }
        }
    }
}

fn batch_mtp_max_b_from_env() -> usize {
    std::env::var("TALUS_BATCH_MTP_MAX_B")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(4)
        .max(1)
}

use talus_sched::parse_img_key_list;

#[allow(clippy::too_many_arguments)]
fn run_solo_gen(
    eng: &mut NemochonkEngine,
    model_path: &Path,
    grammar_ctx: &mut Option<GrammarCtx>,
    eos_ids: &[i32],
    n_slots: usize,
    session: usize,
    mtp_depth: usize,
    cmd: &GenCommand,
    img_keys: &[String],
    vision_rows: Option<&[f32]>,
    cancel: &CancelToken,
    out: &mut dyn Write,
) -> io::Result<()> {
    let ids = &cmd.prompt_ids;
    let max_ctx = eng.session_cap_limit(session);
    let n_vocab = eng.hp().n_vocab;

    // Validate optional logit_bias & json_schema before spending prefill compute.
    let logit_bias: Option<Vec<f32>> = match cmd.logit_bias.as_deref() {
        Some(spec) if !spec.is_empty() => match parse_logit_bias(spec, n_vocab) {
            Ok(v) if !v.is_empty() => Some(v),
            Ok(_) => None,
            Err(e) => {
                writeln!(out, "ERR logit_bias: {e}")?;
                return out.flush();
            }
        },
        _ => None,
    };
    let mut matcher: Option<Matcher> = match GrammarCtx::compile_lazy(
        grammar_ctx,
        model_path,
        n_vocab,
        eos_ids,
        cmd.json_schema.as_deref(),
    ) {
        Ok(m) => m,
        Err(e) => {
            writeln!(out, "ERR {e}")?;
            return out.flush();
        }
    };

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

    let prev_spec_min_p = cmd.spec_min_p.map(|v| eng.set_spec_min_p(v));

    eng.activate(session);
    let reuse = match eng.prepare_prefix_with_imgs(session, ids, img_keys, cmd.use_cache) {
        Ok(r) => r,
        Err(e) => {
            if let Some(prev) = prev_spec_min_p {
                eng.set_spec_min_p(prev);
            }
            writeln!(out, "ERR {}", engine_error_text(&e))?;
            return out.flush();
        }
    };
    if let Some(rows) = vision_rows {
        let skip_rows = ids[..reuse].iter().filter(|&&id| id == IMG_TOK).count();
        let n_embd = eng.hp().n_embd;
        let off = skip_rows * n_embd;
        if off < rows.len() {
            if let Err(e) = eng.set_vision_rows(&rows[off..]) {
                if let Some(prev) = prev_spec_min_p {
                    eng.set_spec_min_p(prev);
                }
                writeln!(out, "ERR vision: {e}")?;
                return out.flush();
            }
        } else {
            eng.clear_vision_rows();
        }
    }
    if reuse > 0 {
        write_resume_line(out, reuse)?;
    }

    let tail = &ids[reuse..];
    let samp = samp_from_cmd(cmd);
    let greedy = !cmd.needs_logits() || samp.is_greedy();
    let needs_host_logits = logit_bias.is_some() || matcher.is_some();
    let can_cache_greedy = greedy && !samp.has_penalties(ids) && !needs_host_logits;
    let exact_cached_tok = if tail.is_empty() && can_cache_greedy {
        eng.take_exact_greedy_tok(session)
    } else {
        let _ = eng.take_exact_greedy_tok(session);
        None
    };

    let t_pp = Instant::now();
    let mut last_mem_emit = Instant::now() - Duration::from_secs(1);
    let mut pp_io_err: Option<io::Error> = None;
    let prefill_res = if exact_cached_tok.is_some() {
        Ok(true)
    } else if tail.is_empty() {
        eng.logits_from_pending_h(session).map(|()| true)
    } else {
        eng.prefill_with_engine(tail, |e, done, _total| {
            let ms = t_pp.elapsed().as_secs_f64() * 1000.0;
            if let Err(err) = write_pp_line(out, done as i64, ids.len() as i64, ms) {
                pp_io_err = Some(err);
                return false;
            }
            if e.take_mem_dirty() || last_mem_emit.elapsed() >= Duration::from_millis(200) {
                emit_mem_report(e, n_slots, session, out);
                last_mem_emit = Instant::now();
            }
            !cancel.is_cancelled()
        })
    };
    if let Some(e) = pp_io_err {
        if let Some(prev) = prev_spec_min_p {
            eng.set_spec_min_p(prev);
        }
        return Err(e);
    }
    let completed = match prefill_res {
        Ok(c) => c,
        Err(e) => {
            if let Some(prev) = prev_spec_min_p {
                eng.set_spec_min_p(prev);
            }
            writeln!(out, "ERR {}", engine_error_text(&e))?;
            return out.flush();
        }
    };
    let prompt_ms = t_pp.elapsed().as_secs_f64() * 1000.0;

    if !completed || cancel.is_cancelled() {
        emit_mem_report(eng, n_slots, session, out);
        let _ = eng.take_mem_dirty();
        if let Some(prev) = prev_spec_min_p {
            eng.set_spec_min_p(prev);
        }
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

    let mut rng = Mt19937_64::new(cmd.seed);
    let mut hist: Vec<i32> = ids.clone();
    let mut scratch: Vec<f32> = Vec::new();

    let t_dec = Instant::now();
    let max_new = cmd.max_new.max(0) as usize;
    let mut produced = 0usize;
    let mut accepted_total = 0i64;
    let mut offered_total = 0i64;
    let finish;

    let first_tok = if let Some(tok) = exact_cached_tok {
        Ok(Some(tok))
    } else if !needs_host_logits {
        eng.sample_row_gpu(0, &samp, &hist, &mut rng).map(Some)
    } else {
        eng.host_logits().map(|l| {
            pick_token_from_logits(
                l,
                &samp,
                greedy,
                &hist,
                &mut rng,
                logit_bias.as_deref(),
                matcher.as_ref(),
                &mut scratch,
            )
        })
    };
    let mut nx = match first_tok {
        Ok(Some(t)) => t,
        Ok(None) => {
            if cmd.use_cache && !tail.is_empty() {
                let _ = eng.save_gdp_snapshot_with_pred(session, None);
            }
            emit_mem_report(eng, n_slots, session, out);
            let _ = eng.take_mem_dirty();
            if let Some(prev) = prev_spec_min_p {
                eng.set_spec_min_p(prev);
            }
            let done = DoneStats {
                produced: 0,
                prompt_tokens: ids.len(),
                prompt_ms,
                decode_ms: 0.0,
                finish: "stop",
                accepted: 0,
                offered: 0,
                reuse,
                fresh: tail.len() as i64,
            };
            return write_done_line(out, &done);
        }
        Err(e) => {
            if let Some(prev) = prev_spec_min_p {
                eng.set_spec_min_p(prev);
            }
            writeln!(out, "ERR {}", engine_error_text(&e))?;
            return out.flush();
        }
    };

    // Reserve the upcoming decode capacity before emitting the first token.  If the shared pool
    // cannot hold it, refuse this request cleanly instead of failing an already-active stream
    // partway through generation.  A one-token/EOS request needs no decode reservation.
    let first_hit_eos = !cmd.ignore_eos && eos_ids.contains(&nx);
    let will_decode = max_new > 1 && !first_hit_eos && eng.session_pos(session) + 1 < max_ctx;
    if will_decode {
        let pre_need = (eng.session_pos(session) + max_new.min(4096) + 16).min(max_ctx);
        if let Err(e) = eng.ensure_kv_capacity(session, pre_need) {
            if let Some(prev) = prev_spec_min_p {
                eng.set_spec_min_p(prev);
            }
            writeln!(out, "ERR {}", engine_error_text(&e))?;
            return out.flush();
        }
    }

    let greedy_pred = can_cache_greedy.then_some(nx);
    // Constrained decoding (`json_schema`) and `logit_bias` decode one token per step without drafting
    // so the grammar/bias masks govern every target distribution cleanly.
    let use_mtp = ((eng.has_mtp() && mtp_depth > 0) || eng.has_dflash())
        && matcher.is_none()
        && logit_bias.is_none();

    if use_mtp {
        // Emit the first (prefill-sampled) token IMMEDIATELY before snapshotting GDP state or
        // indexing suffix/copy tables so TTFT pays zero host-snapshot or drafter-setup latency.
        write_token_line(out, nx)?;
        produced += 1;
        hist.push(nx);

        if cmd.use_cache && (!tail.is_empty() || greedy_pred.is_some()) {
            let _ = eng.save_gdp_snapshot_with_pred(session, greedy_pred);
        }
        emit_mem_report(eng, n_slots, session, out);
        let _ = eng.take_mem_dirty();
        last_mem_emit = Instant::now();

        // Hybrid CopyProposer (up to 15 tok) + SuffixDrafter (min_match=3, max_match=64) +
        // online-calibrated NemochonkSpecPolicy + MTP-with-chaining.
        let mut suffix = SuffixDrafter::new(3, 64, 65536);
        suffix.append_slice(ids);
        let mut copy = copy_enabled().then(|| {
            let mut c = CopyProposer::new(copy_cfg_from_env());
            c.extend(ids);
            c.begin_request();
            c
        });
        let mut policy = NemochonkSpecPolicy::nemochonk_default();
        suffix.append(nx);
        if let Some(ref mut cp) = copy {
            cp.push(nx);
        }

        if first_hit_eos {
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
                if eng.take_mem_dirty() || last_mem_emit.elapsed() >= Duration::from_millis(200) {
                    emit_mem_report(eng, n_slots, session, out);
                    last_mem_emit = Instant::now();
                }
                let room_ctx = max_ctx.saturating_sub(eng.session_pos(session) + 1);
                let room_gen = max_new.saturating_sub(produced);
                let d_max_room = room_ctx.min(room_gen.saturating_sub(1));
                let d = mtp_depth.min(d_max_room);
                if d == 0 {
                    // Only 1 token left to emit — plain single step
                    if let Err(e) = eng.step(seed) {
                        if let Some(prev) = prev_spec_min_p {
                            eng.set_spec_min_p(prev);
                        }
                        writeln!(out, "ERR {}", engine_error_text(&e))?;
                        return out.flush();
                    }
                    let tok = match eng.sample_row_gpu(0, &samp, &hist, &mut rng) {
                        Ok(t) => t,
                        Err(e) => {
                            if let Some(prev) = prev_spec_min_p {
                                eng.set_spec_min_p(prev);
                            }
                            writeln!(out, "ERR {}", engine_error_text(&e))?;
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

                let t_round = Instant::now();
                let mut df_draft_out: Option<crate::dflash::DFlashDraftOut> = None;
                let mut df_tree_opt: Option<talus_spec::SpecTree> = None;
                let (mut drafts, mtp_pos0_ready, draft_origin) = if let Some((dr, orig)) =
                    propose_zero_cost_drafts(
                        copy.as_ref(),
                        &mut suffix,
                        &policy,
                        d_max_room,
                        !greedy,
                        eos_ids,
                    ) {
                    (dr, false, orig)
                } else if eng.dflash_ready_for_slot(session) {
                    let df_cap = d_max_room.min(MAX_VERIFY_ROWS - 1);
                    if eng.dflash_tree_enabled() {
                        match eng.dflash_draft_tree_solo(session, seed, df_cap) {
                            Ok(tree) => {
                                let n_dr = tree.n_drafts();
                                df_tree_opt = Some(tree);
                                (Vec::with_capacity(n_dr), false, DraftOrigin::MtpOnly)
                            }
                            Err(e) => {
                                if let Some(prev) = prev_spec_min_p {
                                    eng.set_spec_min_p(prev);
                                }
                                writeln!(out, "ERR {}", engine_error_text(&e))?;
                                return out.flush();
                            }
                        }
                    } else {
                        let tau = if !greedy && samp.temp > 0.0 {
                            crate::dflash::effective_draft_tau(samp.temp, eng.dflash_is_causal())
                        } else {
                            0.0
                        };
                        let df_seed = if tau > 0.0 { rng.next_u64() as u32 } else { 0 };
                        let ctr = produced as u32;
                        match eng.dflash_draft_solo(session, seed, df_cap, tau, df_seed, ctr) {
                            Ok(out) => {
                                let toks = out.tokens.clone();
                                if out.has_q() {
                                    df_draft_out = Some(out);
                                }
                                (toks, false, DraftOrigin::MtpOnly)
                            }
                            Err(e) => {
                                if let Some(prev) = prev_spec_min_p {
                                    eng.set_spec_min_p(prev);
                                }
                                writeln!(out, "ERR {}", engine_error_text(&e))?;
                                return out.flush();
                            }
                        }
                    }
                } else if eng.has_mtp() && d > 0 {
                    match eng.mtp_draft_batch(&[session], &[seed], d) {
                        Ok(mut v) => {
                            let mut dr = v.remove(0);
                            let orig = try_chain_after_mtp(
                                &mut dr,
                                copy.as_ref(),
                                &mut suffix,
                                &policy,
                                d_max_room,
                                !greedy,
                                eos_ids,
                            );
                            (dr, true, orig)
                        }
                        Err(e) => {
                            if let Some(prev) = prev_spec_min_p {
                                eng.set_spec_min_p(prev);
                            }
                            writeln!(out, "ERR {}", engine_error_text(&e))?;
                            return out.flush();
                        }
                    }
                } else {
                    (Vec::new(), false, DraftOrigin::MtpOnly)
                };
                let (n_acc, bonus, offered_now) = if let Some(ref tree) = df_tree_opt {
                    if let Err(e) = eng.verify_tree_solo(session, tree) {
                        if let Some(prev) = prev_spec_min_p {
                            eng.set_spec_min_p(prev);
                        }
                        writeln!(out, "ERR {}", engine_error_text(&e))?;
                        return out.flush();
                    }
                    let outcome = if greedy {
                        match eng.decide_tree_greedy_gpu(tree) {
                            Ok(o) => {
                                for &tok in o.path_tokens.iter().skip(1) {
                                    hist.push(tok);
                                }
                                hist.push(o.bonus_token);
                                o
                            }
                            Err(e) => {
                                if let Some(prev) = prev_spec_min_p {
                                    eng.set_spec_min_p(prev);
                                }
                                writeln!(out, "ERR {}", engine_error_text(&e))?;
                                return out.flush();
                            }
                        }
                    } else {
                        match eng.decide_tree_sampled_gpu(tree, &samp, &mut hist, &mut rng) {
                            Ok(o) => o,
                            Err(e) => {
                                if let Some(prev) = prev_spec_min_p {
                                    eng.set_spec_min_p(prev);
                                }
                                writeln!(out, "ERR {}", engine_error_text(&e))?;
                                return out.flush();
                            }
                        }
                    };
                    if let Err(e) = eng.commit_verify_tree(session, tree, &outcome) {
                        if let Some(prev) = prev_spec_min_p {
                            eng.set_spec_min_p(prev);
                        }
                        writeln!(out, "ERR {}", engine_error_text(&e))?;
                        return out.flush();
                    }
                    drafts = outcome.path_tokens[1..].to_vec();
                    (outcome.accepted, outcome.bonus_token, tree.n_drafts())
                } else {
                    let mut window = Vec::with_capacity(1 + drafts.len());
                    window.push(seed);
                    window.extend_from_slice(&drafts);

                    if let Err(e) = eng.verify_windows_batch(&[session], &[&window]) {
                        if let Some(prev) = prev_spec_min_p {
                            eng.set_spec_min_p(prev);
                        }
                        writeln!(out, "ERR {}", engine_error_text(&e))?;
                        return out.flush();
                    }

                    let (n_acc, bonus) = if greedy {
                        let argmaxes = match eng.greedy_argmax_batch(window.len()) {
                            Ok(v) => v,
                            Err(e) => {
                                if let Some(prev) = prev_spec_min_p {
                                    eng.set_spec_min_p(prev);
                                }
                                writeln!(out, "ERR {}", engine_error_text(&e))?;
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
                        let q_closure = df_draft_out
                            .as_ref()
                            .map(|df| move |step: usize, tok: i32| df.q_prob(step, tok));
                        let q_ref: Option<&dyn Fn(usize, i32) -> f64> =
                            q_closure.as_ref().map(|f| f as &dyn Fn(usize, i32) -> f64);
                        match eng.decide_sampled_gpu_with_q(
                            0, &drafts, q_ref, &samp, &mut hist, &mut rng,
                        ) {
                            Ok(pair) => pair,
                            Err(e) => {
                                if let Some(prev) = prev_spec_min_p {
                                    eng.set_spec_min_p(prev);
                                }
                                writeln!(out, "ERR {}", engine_error_text(&e))?;
                                return out.flush();
                            }
                        }
                    };

                    let k_commit = n_acc + 1;
                    if let Err(e) = eng.commit_verify_batch_ex(
                        &[session],
                        &[&window],
                        &[k_commit],
                        mtp_pos0_ready,
                    ) {
                        if let Some(prev) = prev_spec_min_p {
                            eng.set_spec_min_p(prev);
                        }
                        writeln!(out, "ERR {}", engine_error_text(&e))?;
                        return out.flush();
                    }
                    (n_acc, bonus, drafts.len())
                };

                let round_ms = t_round.elapsed().as_secs_f64() * 1000.0;
                observe_draft_origin(
                    draft_origin,
                    &mut copy,
                    &mut policy,
                    offered_now,
                    n_acc,
                    round_ms,
                );

                offered_total += offered_now as i64;
                accepted_total += n_acc as i64;

                // Emit accepted drafts + bonus token, stopping immediately on EOS or budget.
                let mut hit_end: Option<&'static str> = None;
                for &tok in drafts[..n_acc].iter().chain(std::iter::once(&bonus)) {
                    write_token_line(out, tok)?;
                    produced += 1;
                    suffix.append(tok);
                    if let Some(ref mut cp) = copy {
                        cp.push(tok);
                    }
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
            if produced == 1 {
                if cmd.use_cache && (!tail.is_empty() || greedy_pred.is_some()) {
                    let _ = eng.save_gdp_snapshot_with_pred(session, greedy_pred);
                }
                emit_mem_report(eng, n_slots, session, out);
                let _ = eng.take_mem_dirty();
                last_mem_emit = Instant::now();
            }
            if let Some(ref mut m) = matcher {
                m.advance(nx as u32);
            }

            if first_hit_eos {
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
            if eng.take_mem_dirty() || last_mem_emit.elapsed() >= Duration::from_millis(200) {
                emit_mem_report(eng, n_slots, session, out);
                last_mem_emit = Instant::now();
            }
            if let Err(e) = eng.step(nx) {
                if let Some(prev) = prev_spec_min_p {
                    eng.set_spec_min_p(prev);
                }
                writeln!(out, "ERR {}", engine_error_text(&e))?;
                return out.flush();
            }
            let next_res = if !needs_host_logits {
                eng.sample_row_gpu(0, &samp, &hist, &mut rng).map(Some)
            } else {
                eng.host_logits().map(|l| {
                    pick_token_from_logits(
                        l,
                        &samp,
                        greedy,
                        &hist,
                        &mut rng,
                        logit_bias.as_deref(),
                        matcher.as_ref(),
                        &mut scratch,
                    )
                })
            };
            nx = match next_res {
                Ok(Some(t)) => t,
                Ok(None) => {
                    finish = "stop";
                    break;
                }
                Err(e) => {
                    if let Some(prev) = prev_spec_min_p {
                        eng.set_spec_min_p(prev);
                    }
                    writeln!(out, "ERR {}", engine_error_text(&e))?;
                    return out.flush();
                }
            };
        }
    }

    if let Some(prev) = prev_spec_min_p {
        eng.set_spec_min_p(prev);
    }
    if cmd.use_cache && finish != "cancel" {
        let _ = eng.save_gdp_snapshot(session);
    }
    emit_mem_report(eng, n_slots, session, out);
    let _ = eng.take_mem_dirty();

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

struct BatchSlot {
    hist: Vec<i32>,
    suffix: SuffixDrafter,
    copy: Option<CopyProposer>,
    policy: NemochonkSpecPolicy,
    last_tok: i32,
    samp: SampCfg,
    needs_logits: bool,
    logit_bias: Option<Vec<f32>>,
    matcher: Option<Matcher>,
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

/// Chunk-interleaved `BPREFILL` state for a slot so incoming prompts never stall active decoders.
struct PendingPrefill {
    prompt_ids: Vec<i32>,
    img_key_list: Vec<String>,
    reuse: usize,
    tail_off: usize,
    samp: SampCfg,
    needs_logits: bool,
    logit_bias: Option<Vec<f32>>,
    matcher: Option<Matcher>,
    rng: Mt19937_64,
    ignore_eos: bool,
    use_cache: bool,
    max_new: usize,
    t_pp: Instant,
    pf_ms: f64,
    vision_rows: Option<Vec<f32>>,
    vision_row_off: usize,
    cancelled: bool,
}

/// Staged `BPREFILL` request whose Pixtral vision frames are encoding asynchronously on `VisionWorker`.
struct PendingVisionPrefill {
    prompt_ids: Vec<i32>,
    img_key_list: Vec<String>,
    samp: SampCfg,
    needs_logits: bool,
    logit_bias: Option<Vec<f32>>,
    matcher: Option<Matcher>,
    rng: Mt19937_64,
    ignore_eos: bool,
    use_cache: bool,
    max_new: usize,
    t_req: Instant,
    cancelled: bool,
}

/// Sessions that pressure eviction must leave untouched.  A slot is protected while it has a
/// decode, prefill, or asynchronous vision job; `extra` covers a request between admission and
/// insertion into one of those vectors.
fn pressure_protected_sessions(
    slots: &[Option<BatchSlot>],
    prefills: &[Option<PendingPrefill>],
    pending_vision: &[Option<PendingVisionPrefill>],
    extra: &[usize],
) -> Vec<usize> {
    let mut protected = extra.to_vec();
    for (s, slot) in slots.iter().enumerate() {
        if slot.is_some() {
            protected.push(s);
        }
    }
    for (s, prefill) in prefills.iter().enumerate() {
        if prefill.is_some() {
            protected.push(s);
        }
    }
    for (s, pending) in pending_vision.iter().enumerate() {
        if pending.is_some() {
            protected.push(s);
        }
    }
    protected.sort_unstable();
    protected.dedup();
    protected
}

/// Mirrors engine-side pressure victims into the serve-loop pool ledger and wire protocol.
fn drain_pressure_evictions(
    eng: &mut NemochonkEngine,
    pool_ctl: &mut SessionPoolController,
    out: &mut dyn Write,
) {
    for s in eng.take_pressure_evictions() {
        pool_ctl.mark_freed(s);
        // The server ignores an out-of-range solo index in batched mode, while in solo mode this
        // clears the corresponding held-prefix mirror just like an explicit idle eviction.
        let _ = write_bevict_line(out, s);
        let _ = out.flush();
    }
}

type VisionEncodeResult = Result<(Vec<f32>, f64, f64, String), String>;
type VisionClearReply = Arc<(Mutex<Option<String>>, Condvar)>;

struct VisionJob {
    slot: Option<usize>,
    img_keys: Option<String>,
    img_bytes: Option<String>,
    frame: Option<Vec<u8>>,
    prompt_ids: Vec<i32>,
    reply: Option<Arc<(Mutex<Option<VisionEncodeResult>>, Condvar)>>,
    /// A clear job carries no image. Its reply is the post-clear `VROW` telemetry line.
    clear_reply: Option<VisionClearReply>,
}

struct VisionDone {
    slot: usize,
    res: VisionEncodeResult,
}

/// Dedicated background Pixtral vision worker thread owning `NemochonkVision` (backed by
/// `talus_sched::AsyncVisionWorker` so `vision batch x4` overlaps ViT encoding with LLM
/// prefill and decode without stalling the main loop).
struct VisionWorker {
    vgeom_line: String,
    inner: talus_sched::AsyncVisionWorker<VisionJob, VisionDone>,
}

impl VisionWorker {
    fn spawn(mut vis: NemochonkVision) -> Self {
        let vgeom_line = vis.vgeom_line();
        let inner = talus_sched::AsyncVisionWorker::spawn(
            "talus-nemochonk-vision",
            || {},
            move |mut job: VisionJob| {
                if let Some(reply) = job.clear_reply.take() {
                    // The clear runs on this same FIFO worker thread as encoding, so it cannot
                    // race a tower encode or discard a picture while another job is using it.
                    vis.clear_cache();
                    *reply.0.lock().unwrap() = Some(vis.vrow_line());
                    reply.1.notify_one();
                    return None;
                }
                let res = encode_vision_frame_rows(
                    Some(&mut vis),
                    job.img_keys.as_deref(),
                    job.img_bytes.as_deref(),
                    job.frame.as_deref(),
                    &job.prompt_ids,
                )
                .map(|(rows, prep, tower)| (rows, prep, tower, vis.vrow_line()));
                if let Some(reply) = job.reply {
                    let (rmu, rcv) = &*reply;
                    *rmu.lock().unwrap() = Some(res);
                    rcv.notify_one();
                    None
                } else {
                    job.slot.map(|slot| VisionDone { slot, res })
                }
            },
        );
        Self { vgeom_line, inner }
    }

    fn submit_async(
        &self,
        slot: usize,
        img_keys: Option<String>,
        img_bytes: Option<String>,
        frame: Option<Vec<u8>>,
        prompt_ids: Vec<i32>,
    ) {
        self.inner.submit(VisionJob {
            slot: Some(slot),
            img_keys,
            img_bytes,
            frame,
            prompt_ids,
            reply: None,
            clear_reply: None,
        });
    }

    fn try_take_done(&self) -> Option<VisionDone> {
        self.inner.try_recv()
    }

    fn encode_sync(
        &self,
        img_keys: Option<String>,
        img_bytes: Option<String>,
        frame: Option<Vec<u8>>,
        prompt_ids: Vec<i32>,
    ) -> VisionEncodeResult {
        let reply = Arc::new((Mutex::new(None), Condvar::new()));
        self.inner.submit(VisionJob {
            slot: None,
            img_keys,
            img_bytes,
            frame,
            prompt_ids,
            reply: Some(Arc::clone(&reply)),
            clear_reply: None,
        });
        let (rmu, rcv) = &*reply;
        let mut g = rmu.lock().unwrap();
        while g.is_none() {
            g = rcv.wait(g).unwrap();
        }
        g.take().unwrap()
    }

    /// Clear the engine-side picture-row cache on the vision worker and return its new `VROW`
    /// line. The loaded tower is not destroyed or reloaded.
    fn clear_sync(&self) -> String {
        let reply: VisionClearReply = Arc::new((Mutex::new(None), Condvar::new()));
        self.inner.submit(VisionJob {
            slot: None,
            img_keys: None,
            img_bytes: None,
            frame: None,
            prompt_ids: Vec::new(),
            reply: None,
            clear_reply: Some(Arc::clone(&reply)),
        });
        let (rmu, rcv) = &*reply;
        let mut g = rmu.lock().unwrap();
        while g.is_none() {
            g = rcv.wait(g).unwrap();
        }
        g.take().unwrap()
    }
}

#[allow(clippy::too_many_arguments)]
fn run_nemochonk_decode_round<W: Write + ?Sized>(
    eng: &mut NemochonkEngine,
    slots: &mut [Option<BatchSlot>],
    pool_ctl: &mut SessionPoolController,
    out: &mut W,
    eos_ids: &[i32],
    mtp_depth: usize,
    batch_mtp: bool,
    batch_mtp_max_b: usize,
    scratch: &mut Vec<f32>,
) -> bool {
    let actives: Vec<usize> = (0..slots.len()).filter(|&s| slots[s].is_some()).collect();
    if actives.is_empty() {
        return false;
    }
    let t_round = Instant::now();

    // Determine whether packed --batch-mtp can run on this active set
    let b = actives.len();
    let d_cap = (MAX_VERIFY_ROWS / b).saturating_sub(1);
    let any_constrained = actives.iter().any(|&s| {
        let rt = slots[s].as_ref().unwrap();
        rt.matcher.is_some() || rt.logit_bias.is_some()
    });
    let use_solo_dflash = b == 1 && !any_constrained && eng.dflash_ready_for_slot(actives[0]);
    let d_batch =
        if ((eng.has_mtp() && mtp_depth > 0 && (b == 1 || (batch_mtp && b <= batch_mtp_max_b)))
            || use_solo_dflash)
            && !any_constrained
        {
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
            // Scale MTP draft depth by batch size B to stay inside the MXFP4/Q8_0
            // bandwidth sweet spot (`B=1..2: d<=3`, `B=3..4: d<=2`, `B>=5: d<=1`).
            let b_depth_cap = if use_solo_dflash {
                d_cap
            } else {
                match b {
                    1 | 2 => mtp_depth,
                    3 | 4 => mtp_depth.min(2),
                    _ => mtp_depth.min(1),
                }
            };
            b_depth_cap.min(d_cap).min(min_room)
        } else {
            0
        };

    if d_batch > 0 {
        // Hybrid drafting: at B=1 allow full CopyProposer/SuffixDrafter bypass +
        // MTP chaining up to W=16; at B>=2 keep uniform per-slot draft lengths
        // so slot-independent HIP graphs stay tiny and hot (zero cold captures).
        let seeds: Vec<i32> = actives
            .iter()
            .map(|&s| slots[s].as_ref().unwrap().last_tok)
            .collect();
        let slot_lims: Vec<usize> = actives
            .iter()
            .map(|&s| {
                let rt = slots[s].as_ref().unwrap();
                let room_ctx = eng
                    .session_cap_limit(s)
                    .saturating_sub(eng.session_pos(s) + 1);
                let room_gen = rt.max_new.saturating_sub(rt.emitted);
                d_cap.min(room_ctx).min(room_gen.saturating_sub(1))
            })
            .collect();
        let mut lookup_all_ok = b == 1;
        let mut lookup_drafts: Vec<Vec<i32>> = Vec::with_capacity(b);
        let mut draft_origins: Vec<DraftOrigin> = Vec::with_capacity(b);
        if b == 1 {
            for (bi, &s) in actives.iter().enumerate() {
                let rt = slots[s].as_mut().unwrap();
                let sampled = rt.needs_logits && !rt.samp.is_greedy();
                if let Some((dr, orig)) = propose_zero_cost_drafts(
                    rt.copy.as_ref(),
                    &mut rt.suffix,
                    &rt.policy,
                    slot_lims[bi],
                    sampled,
                    eos_ids,
                ) {
                    lookup_drafts.push(dr);
                    draft_origins.push(orig);
                } else {
                    lookup_all_ok = false;
                    break;
                }
            }
        }
        let mut solo_df_out: Option<crate::dflash::DFlashDraftOut> = None;
        let mut solo_df_tree: Option<talus_spec::SpecTree> = None;
        let (mut drafts_vec, mtp_pos0_ready) = if lookup_all_ok && lookup_drafts.len() == b {
            (lookup_drafts, false)
        } else if use_solo_dflash && eng.dflash_tree_enabled() {
            draft_origins.clear();
            let s0 = actives[0];
            match eng.dflash_draft_tree_solo(s0, seeds[0], slot_lims[0]) {
                Ok(tree) => {
                    solo_df_tree = Some(tree);
                    draft_origins.push(DraftOrigin::MtpOnly);
                    (vec![Vec::new()], false)
                }
                Err(e) => {
                    eprintln!("talus-nemochonk: dflash_draft_tree_solo failed: {e}");
                    for &s in &actives {
                        if let Some(rt) = slots[s].take() {
                            let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                            let _ =
                                write_bdone_line(out, s, rt.emitted, FinishReason::Error, ms, None);
                        }
                    }
                    return true;
                }
            }
        } else if use_solo_dflash {
            draft_origins.clear();
            let s0 = actives[0];
            let (tau, df_seed, ctr) = {
                let rt = slots[s0].as_mut().unwrap();
                let sampled = rt.needs_logits && !rt.samp.is_greedy();
                let tau = if sampled && rt.samp.temp > 0.0 {
                    crate::dflash::effective_draft_tau(rt.samp.temp, eng.dflash_is_causal())
                } else {
                    0.0
                };
                let df_seed = if tau > 0.0 {
                    rt.rng.next_u64() as u32
                } else {
                    0
                };
                (tau, df_seed, rt.emitted as u32)
            };
            match eng.dflash_draft_solo(s0, seeds[0], slot_lims[0], tau, df_seed, ctr) {
                Ok(out) => {
                    let toks = out.tokens.clone();
                    if out.has_q() {
                        solo_df_out = Some(out);
                    }
                    draft_origins.push(DraftOrigin::MtpOnly);
                    (vec![toks], false)
                }
                Err(e) => {
                    eprintln!("talus-nemochonk: dflash_draft_solo failed: {e}");
                    for &s in &actives {
                        if let Some(rt) = slots[s].take() {
                            let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                            let _ =
                                write_bdone_line(out, s, rt.emitted, FinishReason::Error, ms, None);
                        }
                    }
                    return true;
                }
            }
        } else {
            draft_origins.clear();
            match eng.mtp_draft_batch(&actives, &seeds, d_batch) {
                Ok(mut v) => {
                    if b == 1 {
                        for (bi, &s) in actives.iter().enumerate() {
                            let rt = slots[s].as_mut().unwrap();
                            let sampled = rt.needs_logits && !rt.samp.is_greedy();
                            let orig = try_chain_after_mtp(
                                &mut v[bi],
                                rt.copy.as_ref(),
                                &mut rt.suffix,
                                &rt.policy,
                                slot_lims[bi],
                                sampled,
                                eos_ids,
                            );
                            draft_origins.push(orig);
                        }
                    } else {
                        for _ in 0..b {
                            draft_origins.push(DraftOrigin::MtpOnly);
                        }
                    }
                    (v, true)
                }
                Err(e) => {
                    eprintln!("talus-nemochonk: mtp_draft_batch failed: {e}");
                    for &s in &actives {
                        if let Some(rt) = slots[s].take() {
                            let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                            let _ =
                                write_bdone_line(out, s, rt.emitted, FinishReason::Error, ms, None);
                        }
                    }
                    return true;
                }
            }
        };

        let mut outcomes: Vec<Result<(usize, i32), String>> = Vec::with_capacity(b);
        let mut offered_counts: Vec<usize> = drafts_vec.iter().map(Vec::len).collect();

        if let Some(ref tree) = solo_df_tree {
            let s0 = actives[0];
            offered_counts[0] = tree.n_drafts();
            if let Err(e) = eng.verify_tree_solo(s0, tree) {
                eprintln!("talus-nemochonk: verify_tree_solo failed: {e}");
                for &s in &actives {
                    if let Some(rt) = slots[s].take() {
                        let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                        let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Error, ms, None);
                    }
                }
                return true;
            }
            let tree_res = {
                let rt = slots[s0].as_mut().unwrap();
                let greedy_0 = !rt.needs_logits || rt.samp.is_greedy();
                if greedy_0 {
                    eng.decide_tree_greedy_gpu(tree).inspect(|o| {
                        for &tok in o.path_tokens.iter().skip(1) {
                            rt.hist.push(tok);
                        }
                        rt.hist.push(o.bonus_token);
                    })
                } else {
                    eng.decide_tree_sampled_gpu(tree, &rt.samp, &mut rt.hist, &mut rt.rng)
                }
            };
            match tree_res {
                Ok(outcome) => {
                    if let Err(e) = eng.commit_verify_tree(s0, tree, &outcome) {
                        eprintln!("talus-nemochonk: commit_verify_tree failed: {e}");
                        for &s in &actives {
                            if let Some(rt) = slots[s].take() {
                                let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                                let _ = write_bdone_line(
                                    out,
                                    s,
                                    rt.emitted,
                                    FinishReason::Error,
                                    ms,
                                    None,
                                );
                            }
                        }
                        return true;
                    }
                    drafts_vec[0] = outcome.path_tokens[1..].to_vec();
                    outcomes.push(Ok((outcome.accepted, outcome.bonus_token)));
                }
                Err(e) => outcomes.push(Err(e.to_string())),
            }
        } else {
            let windows_owned: Vec<Vec<i32>> = (0..b)
                .map(|bi| {
                    let mut w = Vec::with_capacity(1 + drafts_vec[bi].len());
                    w.push(seeds[bi]);
                    w.extend_from_slice(&drafts_vec[bi]);
                    w
                })
                .collect();
            let windows_ref: Vec<&[i32]> = windows_owned.iter().map(Vec::as_slice).collect();
            let total_rows: usize = windows_owned.iter().map(Vec::len).sum();

            if let Err(e) = eng.verify_windows_batch(&actives, &windows_ref) {
                eprintln!("talus-nemochonk: verify_windows_batch failed: {e}");
                for &s in &actives {
                    if let Some(rt) = slots[s].take() {
                        let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                        let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Error, ms, None);
                    }
                }
                return true;
            }

            let all_greedy = actives.iter().all(|&s| {
                let rt = slots[s].as_ref().unwrap();
                !rt.needs_logits || rt.samp.is_greedy()
            });

            let mut k_commits = vec![1usize; b];

            if all_greedy {
                match eng.greedy_argmax_batch(total_rows) {
                    Ok(argmaxes) => {
                        let mut base = 0usize;
                        for (bi, &s) in actives.iter().enumerate() {
                            let rt = slots[s].as_mut().unwrap();
                            let d_bi = drafts_vec[bi].len();
                            let mut acc = 0usize;
                            while acc < d_bi && argmaxes[base + acc] == drafts_vec[bi][acc] {
                                rt.hist.push(drafts_vec[bi][acc]);
                                acc += 1;
                            }
                            let bonus = argmaxes[base + acc];
                            rt.hist.push(bonus);
                            k_commits[bi] = acc + 1;
                            outcomes.push(Ok((acc, bonus)));
                            base += 1 + d_bi;
                        }
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        outcomes = vec![Err(msg); b];
                    }
                }
            } else {
                let mut base = 0usize;
                for (bi, &s) in actives.iter().enumerate() {
                    let rt = slots[s].as_mut().unwrap();
                    let d_bi = drafts_vec[bi].len();
                    let wlen_bi = 1 + d_bi;
                    let greedy_bi = !rt.needs_logits || rt.samp.is_greedy();
                    if greedy_bi {
                        match eng.greedy_argmax_batch(base + wlen_bi) {
                            Ok(argmaxes) => {
                                let mut acc = 0usize;
                                while acc < d_bi && argmaxes[base + acc] == drafts_vec[bi][acc] {
                                    rt.hist.push(drafts_vec[bi][acc]);
                                    acc += 1;
                                }
                                let bonus = argmaxes[base + acc];
                                rt.hist.push(bonus);
                                k_commits[bi] = acc + 1;
                                outcomes.push(Ok((acc, bonus)));
                            }
                            Err(e) => outcomes.push(Err(e.to_string())),
                        }
                    } else {
                        let q_closure = if bi == 0 {
                            solo_df_out
                                .as_ref()
                                .map(|df| move |step: usize, tok: i32| df.q_prob(step, tok))
                        } else {
                            None
                        };
                        let q_ref: Option<&dyn Fn(usize, i32) -> f64> =
                            q_closure.as_ref().map(|f| f as &dyn Fn(usize, i32) -> f64);
                        match eng.decide_sampled_gpu_with_q(
                            base,
                            &drafts_vec[bi],
                            q_ref,
                            &rt.samp,
                            &mut rt.hist,
                            &mut rt.rng,
                        ) {
                            Ok((acc, bonus)) => {
                                k_commits[bi] = acc + 1;
                                outcomes.push(Ok((acc, bonus)));
                            }
                            Err(e) => outcomes.push(Err(e.to_string())),
                        }
                    }
                    base += wlen_bi;
                }
            }

            if let Err(e) =
                eng.commit_verify_batch_ex(&actives, &windows_ref, &k_commits, mtp_pos0_ready)
            {
                eprintln!("talus-nemochonk: commit_verify_batch failed: {e}");
                for &s in &actives {
                    if let Some(rt) = slots[s].take() {
                        let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                        let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Error, ms, None);
                    }
                }
                return true;
            }
        }

        let round_ms = t_round.elapsed().as_secs_f64() * 1000.0;
        for (bi, &s) in actives.iter().enumerate() {
            pool_ctl.touch(s);
            let mut finished: Option<FinishReason> = None;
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
                        finished = Some(if e.contains("nonfinite") {
                            FinishReason::NonFinite
                        } else {
                            FinishReason::Error
                        });
                    }
                    Ok((n_acc, bonus)) => {
                        let (n_acc, bonus) = (*n_acc, *bonus);
                        let orig = draft_origins
                            .get(bi)
                            .copied()
                            .unwrap_or(DraftOrigin::MtpOnly);
                        observe_draft_origin(
                            orig,
                            &mut rt.copy,
                            &mut rt.policy,
                            offered_counts[bi],
                            n_acc,
                            round_ms,
                        );
                        rt.offered += offered_counts[bi];
                        rt.accepted += n_acc;
                        for &tok in drafts_vec[bi][..n_acc]
                            .iter()
                            .chain(std::iter::once(&bonus))
                        {
                            let _ = write_bt_line(out, s, tok);
                            rt.emitted += 1;
                            rt.last_tok = tok;
                            rt.suffix.append(tok);
                            if let Some(ref mut cp) = rt.copy {
                                cp.push(tok);
                            }
                            if !rt.ignore_eos && eos_ids.contains(&tok) {
                                finished = Some(FinishReason::Stop);
                                break;
                            }
                            if rt.emitted >= rt.max_new
                                || eng.session_pos(s) + 1 >= eng.session_cap_limit(s)
                            {
                                finished = Some(FinishReason::Length);
                                break;
                            }
                        }
                    }
                }
                emitted_now = rt.emitted;
                dec_ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                save_snap = rt.use_cache
                    && finished
                        .is_some_and(|f| f != FinishReason::Error && f != FinishReason::NonFinite);
                acc_tot = rt.accepted;
                off_tot = rt.offered;
            }
            if let Some(fin) = finished {
                if fin == FinishReason::NonFinite {
                    let _ = eng.reset_session(s);
                } else if save_snap {
                    let _ = eng.save_gdp_snapshot(s);
                }
                slots[s] = None;
                let draft = (off_tot > 0).then_some(BatchDraftStats {
                    accepted: acc_tot,
                    offered: off_tot,
                });
                let _ = write_bdone_line(out, s, emitted_now, fin, dec_ms, draft);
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
        return true;
    }

    // Plain packed decode_batch fallback (no MTP or constrained decoding or 1 token remaining)
    let step_toks: Vec<i32> = actives
        .iter()
        .map(|&s| slots[s].as_ref().unwrap().last_tok)
        .collect();

    if let Err(e) = eng.decode_batch(&actives, &step_toks) {
        eprintln!("talus-nemochonk: decode_batch failed: {e}");
        for &s in &actives {
            if let Some(rt) = slots[s].take() {
                let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Error, ms, None);
            }
        }
        return true;
    }

    let all_greedy = actives.iter().all(|&s| {
        let rt = slots[s].as_ref().unwrap();
        (!rt.needs_logits || rt.samp.is_greedy()) && rt.logit_bias.is_none() && rt.matcher.is_none()
    });

    let next_toks: Vec<Result<Option<i32>, String>> = if all_greedy {
        match eng.greedy_argmax_batch(actives.len()) {
            Ok(v) => v.into_iter().map(|t| Ok(Some(t))).collect(),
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
                if rt.logit_bias.is_none() && rt.matcher.is_none() {
                    eng.sample_row_gpu(bi, &rt.samp, &rt.hist, &mut rt.rng)
                        .map(Some)
                        .map_err(|e| e.to_string())
                } else {
                    match eng.host_logits_row(bi) {
                        Ok(logits) => {
                            let greedy = !rt.needs_logits || rt.samp.is_greedy();
                            Ok(pick_token_from_logits(
                                logits,
                                &rt.samp,
                                greedy,
                                &rt.hist,
                                &mut rt.rng,
                                rt.logit_bias.as_deref(),
                                rt.matcher.as_ref(),
                                scratch,
                            ))
                        }
                        Err(e) => Err(e.to_string()),
                    }
                }
            })
            .collect()
    };

    for (bi, &s) in actives.iter().enumerate() {
        pool_ctl.touch(s);
        let mut finished: Option<FinishReason> = None;
        let emitted_now;
        let dec_ms;
        let save_snap;
        let acc_tot;
        let off_tot;
        {
            let rt = slots[s].as_mut().unwrap();
            match &next_toks[bi] {
                Err(e) => {
                    eprintln!("talus-nemochonk: slot {s} sample error: {e}");
                    finished = Some(if e.contains("nonfinite") {
                        FinishReason::NonFinite
                    } else {
                        FinishReason::Error
                    });
                }
                Ok(None) => {
                    finished = Some(FinishReason::Stop);
                }
                Ok(Some(tok)) => {
                    let tok = *tok;
                    let _ = write_bt_line(out, s, tok);
                    rt.emitted += 1;
                    rt.last_tok = tok;
                    rt.hist.push(tok);
                    rt.suffix.append(tok);
                    if let Some(ref mut cp) = rt.copy {
                        cp.push(tok);
                    }
                    if let Some(ref mut m) = rt.matcher {
                        m.advance(tok as u32);
                    }
                    if !rt.ignore_eos && eos_ids.contains(&tok) {
                        finished = Some(FinishReason::Stop);
                    } else if rt.emitted >= rt.max_new
                        || eng.session_pos(s) + 1 >= eng.session_cap_limit(s)
                    {
                        finished = Some(FinishReason::Length);
                    }
                }
            }
            emitted_now = rt.emitted;
            dec_ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
            save_snap = rt.use_cache
                && finished
                    .is_some_and(|f| f != FinishReason::Error && f != FinishReason::NonFinite);
            acc_tot = rt.accepted;
            off_tot = rt.offered;
        }
        if let Some(fin) = finished {
            if fin == FinishReason::NonFinite {
                let _ = eng.reset_session(s);
            } else if save_snap {
                let _ = eng.save_gdp_snapshot(s);
            }
            slots[s] = None;
            let draft = (off_tot > 0).then_some(BatchDraftStats {
                accepted: acc_tot,
                offered: off_tot,
            });
            let _ = write_bdone_line(out, s, emitted_now, fin, dec_ms, draft);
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
    true
}

struct NemochonkServeBackend<'a> {
    eng: &'a mut NemochonkEngine,
    model_path: &'a Path,
    eos_ids: &'a [i32],
    n_slots: usize,
    solo_session: usize,
    ctx: usize,
    mtp_depth: usize,
    batch_mtp: bool,
    batch_mtp_max_b: usize,
    evict_s: u64,
    grammar_ctx: Option<GrammarCtx>,
    scratch: Vec<f32>,
    vision_worker: Option<VisionWorker>,
    input: Arc<InputQueue>,
    slots: Vec<Option<BatchSlot>>,
    prefills: Vec<Option<PendingPrefill>>,
    pending_vision: Vec<Option<PendingVisionPrefill>>,
    interleaver: DecodeInterleaver,
    pf_sched: PrefillScheduler,
    yield_planner: LayerYieldPlanner,
    pool_ctl: SessionPoolController,
    pool_timer: talus_sched::PoolReportTimer,
}

impl talus_sched::BatchedEngineBackend for NemochonkServeBackend<'_> {
    fn max_context(&self) -> usize {
        self.ctx
    }

    fn n_slots(&self) -> usize {
        self.n_slots
    }

    fn pool_report(&self) -> (u64, u64, u64, Vec<u64>, u64) {
        let cells = self.eng.opts().kv_pool_tokens as u64;
        let used = self.eng.total_pos() as u64;
        let free = cells.saturating_sub(used);
        let main = if self.n_slots > 1 {
            self.eng.session_pos(self.solo_session) as u64
        } else {
            self.eng.session_pos(0) as u64
        };
        let slots: Vec<u64> = if self.n_slots > 1 {
            (0..self.n_slots)
                .map(|s| self.eng.session_pos(s) as u64)
                .collect()
        } else {
            Vec::new()
        };
        let kv_mib = (self.eng.kv_bytes() / (1024 * 1024)) as u64;
        (cells, free, main, slots, kv_mib)
    }

    fn has_active_work(&self) -> bool {
        self.slots.iter().any(|s| s.is_some()) || self.prefills.iter().any(|p| p.is_some())
    }

    fn async_poll_wait(&self) -> Option<Duration> {
        self.pending_vision
            .iter()
            .any(|p| p.is_some())
            .then_some(Duration::from_millis(2))
    }

    fn take_mem_dirty(&mut self) -> bool {
        self.eng.take_mem_dirty()
    }

    fn total_tokens(&self) -> usize {
        self.eng.total_pos()
    }

    fn idle_evict_enabled(&self) -> bool {
        self.evict_s > 0
    }

    fn emit_mem(&self, out: &mut dyn Write) -> io::Result<()> {
        emit_mem_only(self.eng, out);
        Ok(())
    }

    fn note_cancel(&mut self, slot: usize, _out: &mut dyn Write) -> io::Result<()> {
        if let Some(rt) = self.slots.get_mut(slot).and_then(|o| o.as_mut()) {
            rt.cancelled = true;
        }
        if let Some(pf) = self.prefills.get_mut(slot).and_then(|o| o.as_mut()) {
            pf.cancelled = true;
        }
        if let Some(pv) = self.pending_vision.get_mut(slot).and_then(|o| o.as_mut()) {
            pv.cancelled = true;
        }
        Ok(())
    }

    fn poll_async(&mut self, out: &mut dyn Write) -> io::Result<()> {
        let protected =
            pressure_protected_sessions(&self.slots, &self.prefills, &self.pending_vision, &[]);
        self.eng.set_pressure_eviction_protected(&protected);
        drain_pressure_evictions(self.eng, &mut self.pool_ctl, out);

        // Drain completed background Pixtral vision jobs before scheduling prefill/decode!
        if let Some(ref vw) = self.vision_worker {
            while let Some(done) = vw.try_take_done() {
                let Some(pv) = self.pending_vision[done.slot].take() else {
                    continue;
                };
                if pv.cancelled || self.input.take_slot_cancel(done.slot) {
                    let ms = pv.t_req.elapsed().as_secs_f64() * 1000.0;
                    let plen = pv.prompt_ids.len();
                    let _ = write_bpdone_line(
                        out,
                        done.slot,
                        &BatchPrefillDoneStats {
                            prompt_tokens: plen,
                            prefill_ms: ms,
                            decode_ms: 0.0,
                            finish: FinishReason::Cancel,
                            reuse: 0,
                            fresh: plen,
                        },
                    );
                    let _ = write_bpadmit_line(out, done.slot, false);
                    continue;
                }
                match done.res {
                    Err(e) => {
                        let _ = write_bp_err_line(out, done.slot, &format!("vision: {e}"));
                    }
                    Ok((rows, prep, tower, vrow_line)) => {
                        emit!(out, "{vrow_line}");
                        emit!(out, "VMS {} {:.1} {:.1}", done.slot, prep + tower, prep);
                        self.pool_ctl.touch(done.slot);
                        let protected = pressure_protected_sessions(
                            &self.slots,
                            &self.prefills,
                            &self.pending_vision,
                            &[done.slot],
                        );
                        self.eng.set_pressure_eviction_protected(&protected);
                        let reuse = match self.eng.prepare_prefix_with_imgs(
                            done.slot,
                            &pv.prompt_ids,
                            &pv.img_key_list,
                            pv.use_cache,
                        ) {
                            Ok(r) => r,
                            Err(e) => {
                                emit!(out, "{}", bp_error_message(done.slot, &e, ""));
                                continue;
                            }
                        };
                        let vision_row_off = pv.prompt_ids[..reuse]
                            .iter()
                            .filter(|&&id| id == IMG_TOK)
                            .count();
                        let _ = write_bpresume_line(out, done.slot, reuse);
                        if reuse > 0 {
                            let _ = write_bpp_line(
                                out,
                                done.slot,
                                reuse,
                                pv.prompt_ids.len(),
                                0.0,
                                reuse,
                            );
                        }
                        self.prefills[done.slot] = Some(PendingPrefill {
                            prompt_ids: pv.prompt_ids,
                            img_key_list: pv.img_key_list,
                            reuse,
                            tail_off: 0,
                            samp: pv.samp,
                            needs_logits: pv.needs_logits,
                            logit_bias: pv.logit_bias,
                            matcher: pv.matcher,
                            rng: pv.rng,
                            ignore_eos: pv.ignore_eos,
                            use_cache: pv.use_cache,
                            max_new: pv.max_new,
                            t_pp: Instant::now(),
                            pf_ms: 0.0,
                            vision_rows: Some(rows),
                            vision_row_off,
                            cancelled: false,
                        });
                    }
                }
            }
        }

        Ok(())
    }

    fn evict_idle(&mut self, now: Instant, out: &mut dyn Write) -> io::Result<()> {
        for s in 0..self.n_slots {
            if self.slots[s].is_none()
                && self.prefills[s].is_none()
                && self.pending_vision[s].is_none()
                && self.pool_ctl.is_due_for_evict(s, now)
                && self.eng.free_session(s)
            {
                self.pool_ctl.mark_freed(s);
                let _ = write_bevict_line(out, s);
                eprintln!("talus-nemochonk: idle eviction slot {s}");
            }
        }
        if self.pool_ctl.is_due_for_evict(self.solo_session, now)
            && self.eng.free_session(self.solo_session)
        {
            self.pool_ctl.mark_freed(self.solo_session);
            eprintln!("talus-nemochonk: idle eviction solo session");
        }
        Ok(())
    }

    fn handle_command(
        &mut self,
        cmd: SlotCommand<'_>,
        frame: Option<Vec<u8>>,
        out: &mut dyn Write,
    ) -> io::Result<bool> {
        let v_len = self.eng.hp().n_vocab;
        match cmd {
            SlotCommand::Quit => return Ok(false),
            SlotCommand::Unknown("PING") => emit!(out, "PONG"),
            SlotCommand::Unknown("WARMUP") => {
                if let Err(e) = self.eng.warmup_graphs(self.mtp_depth) {
                    emit!(out, "ERR WARMUP: {e}");
                } else {
                    emit!(out, "WARMED");
                }
            }
            SlotCommand::VGeom => match self.vision_worker.as_ref() {
                Some(v) => emit!(out, "{}", v.vgeom_line),
                None => emit!(out, "ERR VGEOM: this engine has no vision tower"),
            },
            SlotCommand::BStop(s_opt) => {
                let s = s_opt.unwrap_or(usize::MAX);
                if let Some(rt) = self.slots.get_mut(s).and_then(|o| o.as_mut()) {
                    rt.cancelled = true;
                }
                if let Some(pf) = self.prefills.get_mut(s).and_then(|o| o.as_mut()) {
                    pf.cancelled = true;
                }
                if let Some(pv) = self.pending_vision.get_mut(s).and_then(|o| o.as_mut()) {
                    pv.cancelled = true;
                }
            }
            SlotCommand::BShare(v) => {
                self.interleaver.set_decode_share(v);
            }
            SlotCommand::BYield => {}
            SlotCommand::Pin => {
                let n = self.eng.pin_session(self.solo_session);
                emit!(out, "PINNED {n}");
            }
            SlotCommand::Unpin => {
                self.eng.unpin_all();
                emit!(out, "UNPINNED");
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
                    let t0 = Instant::now();
                    match self
                        .eng
                        .save_session_to_file(self.solo_session, Path::new(path_s))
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
                    let t0 = Instant::now();
                    match self
                        .eng
                        .restore_session_from_file(self.solo_session, Path::new(path_s))
                    {
                        Ok((n_tok, bytes)) => {
                            let ms = t0.elapsed().as_secs_f64() * 1000.0;
                            emit_mem_report(self.eng, self.n_slots, self.solo_session, out);
                            let _ = self.eng.take_mem_dirty();
                            self.pool_timer.mark_emitted(self.eng.total_pos());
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
            }
            SlotCommand::Evict => {
                // EVICT is a cache-maintenance command, never a cancellation command. Evict every
                // idle, unpinned session and unpinned parked conversation even when other self.slots
                // are active. Active and pinned caches are left untouched.
                let busy = self.slots.iter().any(Option::is_some)
                    || self.prefills.iter().any(Option::is_some)
                    || self.pending_vision.iter().any(Option::is_some);
                let protected = pressure_protected_sessions(
                    &self.slots,
                    &self.prefills,
                    &self.pending_vision,
                    &[],
                );
                let freed = self.eng.evict_idle_caches(&protected);
                for &s in &freed {
                    self.pool_ctl.mark_freed(s);
                    let _ = write_bevict_line(out, s);
                }
                if !busy {
                    if let Some(vw) = self.vision_worker.as_ref() {
                        // This submits a FIFO job to the VisionWorker thread; the tower and its
                        // weights stay loaded while only the picture-row cache is cleared.
                        let vrow = vw.clear_sync();
                        emit!(out, "{vrow}");
                    }
                    self.eng.evict_vision_rows();
                }
                emit_mem_report(self.eng, self.n_slots, self.solo_session, out);
                let _ = self.eng.take_mem_dirty();
                self.pool_timer.mark_emitted(self.eng.total_pos());
                eprintln!("talus-nemochonk: on-demand cache eviction complete");
                let _ = write_evict_reply(out, false);
            }
            SlotCommand::Shrink {
                target_bytes,
                classes,
            } => {
                use talus_mem::pressure::{resolve_shrink_classes, trim_host_heap, ShedClass};
                use talus_mem::HostMemProbe;

                let want_classes = resolve_shrink_classes(classes);
                let mut freed = 0u64;
                let mut changed = false;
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
                            let vis_busy = self.pending_vision.iter().any(Option::is_some);
                            if !vis_busy {
                                if let Some(vw) = self.vision_worker.as_ref() {
                                    let vrow = vw.clear_sync();
                                    emit!(out, "{vrow}");
                                }
                                self.eng.evict_vision_rows();
                                changed = true;
                            }
                        }
                        ShedClass::PromptCacheRam => {
                            let rel = self.eng.shrink_conv_cache(rem as usize) as u64;
                            if rel > 0 {
                                freed = freed.saturating_add(rel);
                                changed = true;
                            }
                        }
                        ShedClass::KvPoolIdle => {
                            let protected = pressure_protected_sessions(
                                &self.slots,
                                &self.prefills,
                                &self.pending_vision,
                                &[],
                            );
                            let (evicted, kv_freed) =
                                self.eng.shrink_idle_sessions(&protected, rem);
                            for &s in &evicted {
                                self.pool_ctl.mark_freed(s);
                                let _ = write_bevict_line(out, s);
                            }
                            if kv_freed > 0 || !evicted.is_empty() {
                                freed = freed.saturating_add(kv_freed);
                                changed = true;
                            }
                        }
                        ShedClass::DecodeGraphs
                        | ShedClass::ExpertCache
                        | ShedClass::PromptSnapshots => {}
                    }
                }
                if changed {
                    emit_mem_report(self.eng, self.n_slots, self.solo_session, out);
                    let _ = self.eng.take_mem_dirty();
                    self.pool_timer.mark_emitted(self.eng.total_pos());
                }
                let avail = talus_mem::probe::LinuxProcMemProbe::new()
                    .mem_available_bytes()
                    .unwrap_or(0) as u64;
                talus_sched::telemetry::write_shrunk_line(out, freed, avail)?;
            }
            SlotCommand::Clear | SlotCommand::Reset => {
                let cleared_toks = self.eng.total_pos();
                for s in 0..self.n_slots {
                    if let Some(rt) = self.slots[s].take() {
                        let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                        let _ =
                            write_bdone_line(out, s, rt.emitted, FinishReason::Cancel, ms, None);
                    }
                    if let Some(pf) = self.prefills[s].take() {
                        let ms = pf.t_pp.elapsed().as_secs_f64() * 1000.0;
                        let plen = pf.prompt_ids.len();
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
                    let _ = self.eng.reset_session(s);
                    if self.n_slots > 1 {
                        let _ = write_bevict_line(out, s);
                    }
                }
                let _ = self.eng.reset_session(self.solo_session);
                self.eng.unpin_all();
                let _ = self.eng.clear_conv_cache();
                emit_mem_report(self.eng, self.n_slots, self.solo_session, out);
                let _ = self.eng.take_mem_dirty();
                self.pool_timer.mark_emitted(self.eng.total_pos());
                emit!(out, "CLEARED {cleared_toks}");
            }
            SlotCommand::BPrefill(rest_s) => {
                let mut parts = rest_s.split_whitespace();
                let Some(slot_str) = parts.next() else {
                    let _ = write_slot_err_line(out, 0, false, "BPREFILL: missing slot");
                    return Ok(true);
                };
                let Ok(slot) = slot_str.parse::<usize>() else {
                    let _ = write_slot_err_line(
                        out,
                        0,
                        false,
                        &format!("BPREFILL: invalid slot {slot_str}"),
                    );
                    return Ok(true);
                };
                if slot >= self.n_slots {
                    let _ = write_bp_err_line(out, slot, &format!("slot {slot} out of range"));
                    return Ok(true);
                }
                if self.slots[slot].is_some()
                    || self.prefills[slot].is_some()
                    || self.pending_vision[slot].is_some()
                {
                    let _ = write_bp_err_line(out, slot, &format!("slot {slot} is busy"));
                    return Ok(true);
                }
                let rest: Vec<&str> = parts.collect();
                let (synthetic_gen, img_keys, img_bytes, pf_decode_share) =
                    strip_vision_tokens(&rest);
                if let Some(ds) = pf_decode_share {
                    self.interleaver.set_decode_share(ds);
                }
                let is_img = img_keys.is_some() || img_bytes.is_some() || frame.is_some();
                let Ok(gen_cmd) = parse_gen_line(&synthetic_gen) else {
                    let _ = write_bp_err_line(out, slot, "malformed command");
                    return Ok(true);
                };
                let slot_cap = self.eng.session_cap_limit(slot);
                let plen = gen_cmd.prompt_ids.len();
                if plen == 0 || plen >= slot_cap {
                    let _ = write_bpresume_line(out, slot, 0);
                    let _ = write_bpdone_line(
                        out,
                        slot,
                        &BatchPrefillDoneStats {
                            prompt_tokens: plen,
                            prefill_ms: 0.0,
                            decode_ms: 0.0,
                            finish: FinishReason::Length,
                            reuse: 0,
                            fresh: plen,
                        },
                    );
                    let _ = write_bpadmit_line(out, slot, false);
                    return Ok(true);
                }

                let logit_bias: Option<Vec<f32>> = match gen_cmd.logit_bias.as_deref() {
                    Some(spec) if !spec.is_empty() => match parse_logit_bias(spec, v_len) {
                        Ok(v) if !v.is_empty() => Some(v),
                        Ok(_) => None,
                        Err(e) => {
                            let _ = write_bp_err_line(out, slot, &format!("logit_bias: {e}"));
                            return Ok(true);
                        }
                    },
                    _ => None,
                };
                let matcher: Option<Matcher> = match GrammarCtx::compile_lazy(
                    &mut self.grammar_ctx,
                    self.model_path,
                    v_len,
                    self.eos_ids,
                    gen_cmd.json_schema.as_deref(),
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = write_bp_err_line(out, slot, &e);
                        return Ok(true);
                    }
                };

                let img_key_list = parse_img_key_list(img_keys.as_deref());
                let samp = samp_from_cmd(&gen_cmd);
                let rng = Mt19937_64::new(gen_cmd.seed);
                let needs_logits = gen_cmd.needs_logits();
                let max_new = gen_cmd.max_new.max(0) as usize;
                if is_img {
                    let Some(ref vw) = self.vision_worker else {
                        let _ = write_bp_err_line(out, slot, "vision: vision tower not loaded");
                        return Ok(true);
                    };
                    self.input.clear_slot_cancel(slot);
                    let prompt_ids_bg = gen_cmd.prompt_ids.clone();
                    self.pending_vision[slot] = Some(PendingVisionPrefill {
                        prompt_ids: gen_cmd.prompt_ids,
                        img_key_list,
                        samp,
                        needs_logits,
                        logit_bias,
                        matcher,
                        rng,
                        ignore_eos: gen_cmd.ignore_eos,
                        use_cache: gen_cmd.use_cache,
                        max_new,
                        t_req: Instant::now(),
                        cancelled: false,
                    });
                    vw.submit_async(slot, img_keys, img_bytes, frame, prompt_ids_bg);
                    return Ok(true);
                }

                self.input.clear_slot_cancel(slot);
                self.pool_ctl.touch(slot);
                let protected = pressure_protected_sessions(
                    &self.slots,
                    &self.prefills,
                    &self.pending_vision,
                    &[slot],
                );
                self.eng.set_pressure_eviction_protected(&protected);
                let reuse = match self.eng.prepare_prefix_with_imgs(
                    slot,
                    &gen_cmd.prompt_ids,
                    &img_key_list,
                    gen_cmd.use_cache,
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        emit!(out, "{}", bp_error_message(slot, &e, ""));
                        return Ok(true);
                    }
                };
                let _ = write_bpresume_line(out, slot, reuse);
                if reuse > 0 {
                    let _ = write_bpp_line(out, slot, reuse, plen, 0.0, reuse);
                }
                self.prefills[slot] = Some(PendingPrefill {
                    prompt_ids: gen_cmd.prompt_ids,
                    img_key_list,
                    reuse,
                    tail_off: 0,
                    samp,
                    needs_logits,
                    logit_bias,
                    matcher,
                    rng,
                    ignore_eos: gen_cmd.ignore_eos,
                    use_cache: gen_cmd.use_cache,
                    max_new,
                    t_pp: Instant::now(),
                    pf_ms: 0.0,
                    vision_rows: None,
                    vision_row_off: 0,
                    cancelled: false,
                });
            }
            SlotCommand::Gen {
                is_img,
                rest: rest_s,
            } => {
                self.input.cancel_token().reset();
                let cmd_word = if is_img { "GENI" } else { "GEN" };
                let rest: Vec<&str> = rest_s.split_whitespace().collect();
                let (gen_str, img_keys, img_bytes, _) = if is_img {
                    strip_vision_tokens(&rest)
                } else {
                    (format!("GEN {rest_s}"), None, None, None)
                };
                let Ok(gen_cmd) = parse_gen_line(&gen_str) else {
                    emit!(out, "ERR bad {cmd_word} line");
                    return Ok(true);
                };
                let img_key_list = parse_img_key_list(img_keys.as_deref());
                let vision_rows = if is_img {
                    let Some(ref vw) = self.vision_worker else {
                        emit!(out, "ERR vision: vision tower not loaded");
                        return Ok(true);
                    };
                    match vw.encode_sync(img_keys, img_bytes, frame, gen_cmd.prompt_ids.clone()) {
                        Ok((rows, prep, tower, vrow_line)) => {
                            emit!(out, "{vrow_line}");
                            emit!(out, "VMS -1 {:.1} {:.1}", prep + tower, prep);
                            Some(rows)
                        }
                        Err(e) => {
                            emit!(out, "ERR vision: {e}");
                            return Ok(true);
                        }
                    }
                } else {
                    None
                };
                self.pool_ctl.touch(self.solo_session);
                let protected = pressure_protected_sessions(
                    &self.slots,
                    &self.prefills,
                    &self.pending_vision,
                    &[self.solo_session],
                );
                self.eng.set_pressure_eviction_protected(&protected);
                let _ = run_solo_gen(
                    self.eng,
                    self.model_path,
                    &mut self.grammar_ctx,
                    self.eos_ids,
                    self.n_slots,
                    self.solo_session,
                    self.mtp_depth,
                    &gen_cmd,
                    &img_key_list,
                    vision_rows.as_deref(),
                    self.input.cancel_token(),
                    out,
                );
                self.eng.clear_vision_rows();
                self.pool_ctl.touch(self.solo_session);
                self.pool_timer.mark_emitted(self.eng.total_pos());
            }
            SlotCommand::BGen {
                is_img,
                rest: rest_s,
            } => {
                let mut parts = rest_s.split_whitespace();
                let Some(slot_str) = parts.next() else {
                    emit!(out, "ERR BGEN: missing slot");
                    return Ok(true);
                };
                let Ok(slot) = slot_str.parse::<usize>() else {
                    emit!(out, "ERR BGEN: invalid slot {slot_str}");
                    return Ok(true);
                };
                if slot >= self.n_slots {
                    emit!(out, "ERR BGEN: slot {slot} out of range");
                    return Ok(true);
                }
                if self.slots[slot].is_some()
                    || self.prefills[slot].is_some()
                    || self.pending_vision[slot].is_some()
                {
                    emit!(out, "ERR BGEN: slot {slot} busy");
                    return Ok(true);
                }
                let rest: Vec<&str> = parts.collect();
                let (synthetic_gen, img_keys, img_bytes, _) = if is_img {
                    strip_vision_tokens(&rest)
                } else {
                    (format!("GEN {}", rest.join(" ")), None, None, None)
                };
                let Ok(gen_cmd) = parse_gen_line(&synthetic_gen) else {
                    emit!(out, "ERR BGEN: malformed command");
                    return Ok(true);
                };
                let slot_cap = self.eng.session_cap_limit(slot);
                let plen = gen_cmd.prompt_ids.len();
                if plen == 0 || plen >= slot_cap {
                    emit!(out, "DONE 0 {plen} 0.0 0.0 length 0 0 0");
                    let _ = write_badm_line(out, slot, false);
                    return Ok(true);
                }

                let logit_bias: Option<Vec<f32>> = match gen_cmd.logit_bias.as_deref() {
                    Some(spec) if !spec.is_empty() => match parse_logit_bias(spec, v_len) {
                        Ok(v) if !v.is_empty() => Some(v),
                        Ok(_) => None,
                        Err(e) => {
                            emit!(out, "ERR BGEN: logit_bias: {e}");
                            return Ok(true);
                        }
                    },
                    _ => None,
                };
                let mut matcher: Option<Matcher> = match GrammarCtx::compile_lazy(
                    &mut self.grammar_ctx,
                    self.model_path,
                    v_len,
                    self.eos_ids,
                    gen_cmd.json_schema.as_deref(),
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        emit!(out, "ERR BGEN: {e}");
                        return Ok(true);
                    }
                };

                let img_key_list = parse_img_key_list(img_keys.as_deref());
                let vision_rows = if is_img {
                    let Some(ref vw) = self.vision_worker else {
                        emit!(out, "ERR vision: vision tower not loaded");
                        return Ok(true);
                    };
                    match vw.encode_sync(img_keys, img_bytes, frame, gen_cmd.prompt_ids.clone()) {
                        Ok((rows, prep, tower, vrow_line)) => {
                            emit!(out, "{vrow_line}");
                            emit!(out, "VMS -1 {:.1} {:.1}", prep + tower, prep);
                            Some(rows)
                        }
                        Err(e) => {
                            emit!(out, "ERR vision: {e}");
                            return Ok(true);
                        }
                    }
                } else {
                    None
                };

                self.input.cancel_token().reset();
                self.pool_ctl.touch(slot);
                self.eng.activate(slot);
                let protected = pressure_protected_sessions(
                    &self.slots,
                    &self.prefills,
                    &self.pending_vision,
                    &[slot],
                );
                self.eng.set_pressure_eviction_protected(&protected);
                let reuse = match self.eng.prepare_prefix_with_imgs(
                    slot,
                    &gen_cmd.prompt_ids,
                    &img_key_list,
                    gen_cmd.use_cache,
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        self.eng.clear_vision_rows();
                        emit!(out, "{}", bgen_error_message(&e, ""));
                        return Ok(true);
                    }
                };
                if let Some(ref rows) = vision_rows {
                    let skip_rows = gen_cmd.prompt_ids[..reuse]
                        .iter()
                        .filter(|&&id| id == IMG_TOK)
                        .count();
                    let off = skip_rows * self.eng.hp().n_embd;
                    if off < rows.len() {
                        if let Err(e) = self.eng.set_vision_rows(&rows[off..]) {
                            emit!(out, "ERR vision: {e}");
                            return Ok(true);
                        }
                    } else {
                        self.eng.clear_vision_rows();
                    }
                }
                let tail = &gen_cmd.prompt_ids[reuse..];
                let samp = samp_from_cmd(&gen_cmd);
                let needs_logits = gen_cmd.needs_logits();
                let greedy = !needs_logits || samp.is_greedy();
                let can_cache_greedy = greedy
                    && !samp.has_penalties(&gen_cmd.prompt_ids)
                    && logit_bias.is_none()
                    && matcher.is_none();
                let exact_cached_tok = if tail.is_empty() && can_cache_greedy {
                    self.eng.take_exact_greedy_tok(slot)
                } else {
                    let _ = self.eng.take_exact_greedy_tok(slot);
                    None
                };

                let t_pp = Instant::now();
                let prefill_ok = if exact_cached_tok.is_some() {
                    Ok(true)
                } else if tail.is_empty() {
                    self.eng.logits_from_pending_h(slot).map(|()| true)
                } else {
                    self.eng.prefill_with_engine(tail, |e, done, _total| {
                        let ms = t_pp.elapsed().as_secs_f64() * 1000.0;
                        let _ =
                            write_pp_line(out, done as i64, gen_cmd.prompt_ids.len() as i64, ms);
                        if e.take_mem_dirty() || self.pool_timer.should_emit_interval(false) {
                            emit_mem_report(e, self.n_slots, self.solo_session, out);
                            self.pool_timer.mark_emitted(e.total_pos());
                        }
                        !self.input.cancel_token().is_cancelled()
                    })
                };
                self.eng.clear_vision_rows();
                let prompt_ms = t_pp.elapsed().as_secs_f64() * 1000.0;

                match prefill_ok {
                    Err(e) => {
                        emit_mem_report(self.eng, self.n_slots, self.solo_session, out);
                        let _ = self.eng.take_mem_dirty();
                        self.pool_timer.mark_emitted(self.eng.total_pos());
                        emit!(out, "{}", bgen_error_message(&e, "prefill failed: "));
                        return Ok(true);
                    }
                    Ok(false) => {
                        emit_mem_report(self.eng, self.n_slots, self.solo_session, out);
                        let _ = self.eng.take_mem_dirty();
                        self.pool_timer.mark_emitted(self.eng.total_pos());
                        emit!(out, "DONE 0 {plen} {prompt_ms:.1} 0.0 cancel 0 0 {reuse}");
                        let _ = write_badm_line(out, slot, false);
                        return Ok(true);
                    }
                    Ok(true) => {}
                }

                let mut rng = Mt19937_64::new(gen_cmd.seed);
                let mut hist = gen_cmd.prompt_ids.clone();
                let first_res = if let Some(tok) = exact_cached_tok {
                    Ok(Some(tok))
                } else if logit_bias.is_none() && matcher.is_none() {
                    self.eng.sample_row_gpu(0, &samp, &hist, &mut rng).map(Some)
                } else {
                    self.eng.host_logits().map(|l| {
                        pick_token_from_logits(
                            l,
                            &samp,
                            greedy,
                            &hist,
                            &mut rng,
                            logit_bias.as_deref(),
                            matcher.as_ref(),
                            &mut self.scratch,
                        )
                    })
                };
                let first_tok = match first_res {
                    Ok(Some(t)) => t,
                    Ok(None) => {
                        if gen_cmd.use_cache && !tail.is_empty() {
                            let _ = self.eng.save_gdp_snapshot_with_pred(slot, None);
                        }
                        emit_mem_report(self.eng, self.n_slots, self.solo_session, out);
                        let _ = self.eng.take_mem_dirty();
                        self.pool_timer.mark_emitted(self.eng.total_pos());
                        emit!(out, "DONE 0 {plen} {prompt_ms:.1} 0.0 stop 0 0 {reuse}");
                        let _ = write_badm_line(out, slot, false);
                        return Ok(true);
                    }
                    Err(e) => {
                        emit!(out, "{}", bgen_error_message(&e, "sample failed: "));
                        return Ok(true);
                    }
                };

                let greedy_pred = can_cache_greedy.then_some(first_tok);
                let max_new = gen_cmd.max_new.max(0) as usize;
                if max_new == 0 {
                    emit!(out, "DONE 0 {plen} {prompt_ms:.1} 0.0 length 0 0 {reuse}");
                    let _ = write_badm_line(out, slot, false);
                    if gen_cmd.use_cache && (!tail.is_empty() || greedy_pred.is_some()) {
                        let _ = self.eng.save_gdp_snapshot_with_pred(slot, greedy_pred);
                    }
                    emit_mem_report(self.eng, self.n_slots, self.solo_session, out);
                    let _ = self.eng.take_mem_dirty();
                    self.pool_timer.mark_emitted(self.eng.total_pos());
                    return Ok(true);
                }

                let hit_eos = !gen_cmd.ignore_eos && self.eos_ids.contains(&first_tok);
                let will_decode =
                    max_new > 1 && !hit_eos && self.eng.session_pos(slot) + 1 < slot_cap;
                if will_decode {
                    // Reserve before the first token or BADM admission is emitted.  A pool-full
                    // refusal therefore leaves no partially admitted BGEN request behind.
                    let pre_need =
                        (self.eng.session_pos(slot) + max_new.min(4096) + 16).min(slot_cap);
                    if let Err(e) = self.eng.ensure_kv_capacity(slot, pre_need) {
                        emit!(out, "{}", bgen_error_message(&e, ""));
                        return Ok(true);
                    }
                }

                emit!(out, "T {first_tok}");
                hist.push(first_tok);
                if let Some(ref mut m) = matcher {
                    m.advance(first_tok as u32);
                }
                if !will_decode {
                    let fin = if hit_eos { "stop" } else { "length" };
                    emit!(out, "DONE 1 {plen} {prompt_ms:.1} 0.0 {fin} 0 0 {reuse}");
                    let _ = write_badm_line(out, slot, false);
                    if gen_cmd.use_cache && (!tail.is_empty() || greedy_pred.is_some()) {
                        let _ = self.eng.save_gdp_snapshot_with_pred(slot, greedy_pred);
                    }
                    emit_mem_report(self.eng, self.n_slots, self.solo_session, out);
                    let _ = self.eng.take_mem_dirty();
                    self.pool_timer.mark_emitted(self.eng.total_pos());
                    return Ok(true);
                }

                emit!(out, "DONE 1 {plen} {prompt_ms:.1} 0.0 length 0 0 {reuse}");
                let _ = write_badm_line(out, slot, true);
                if gen_cmd.use_cache && (!tail.is_empty() || greedy_pred.is_some()) {
                    let _ = self.eng.save_gdp_snapshot_with_pred(slot, greedy_pred);
                }
                emit_mem_report(self.eng, self.n_slots, self.solo_session, out);
                let _ = self.eng.take_mem_dirty();
                self.pool_timer.mark_emitted(self.eng.total_pos());
                let mut suffix = SuffixDrafter::new(3, 64, 65536);
                suffix.append_slice(&hist);
                let copy = copy_enabled().then(|| {
                    let mut c = CopyProposer::new(copy_cfg_from_env());
                    c.extend(&hist[..hist.len() - 1]);
                    c.begin_request();
                    c.push(first_tok);
                    c
                });
                self.slots[slot] = Some(BatchSlot {
                    hist,
                    suffix,
                    copy,
                    policy: NemochonkSpecPolicy::nemochonk_default(),
                    last_tok: first_tok,
                    samp,
                    needs_logits,
                    logit_bias,
                    matcher,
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
                let name = match other {
                    SlotCommand::Unknown(s) => s,
                    _ => "unknown",
                };
                emit!(out, "ERR unknown command: {name}");
            }
        }
        Ok(true)
    }

    fn step_quantum(&mut self, out: &mut dyn Write) -> io::Result<()> {
        for s in 0..self.n_slots {
            let slot_cancelled = self.input.take_slot_cancel(s);
            if slot_cancelled {
                if let Some(rt) = self.slots[s].as_mut() {
                    rt.cancelled = true;
                }
                if let Some(pf) = self.prefills[s].as_mut() {
                    pf.cancelled = true;
                }
                if let Some(pv) = self.pending_vision[s].as_mut() {
                    pv.cancelled = true;
                }
            }
            if self.slots[s].as_ref().is_some_and(|rt| rt.cancelled) {
                let rt = self.slots[s].take().unwrap();
                let _ = self.eng.save_gdp_snapshot(s);
                let ms = rt.t_dec.elapsed().as_secs_f64() * 1000.0;
                let draft = (rt.offered > 0).then_some(BatchDraftStats {
                    accepted: rt.accepted,
                    offered: rt.offered,
                });
                let _ = write_bdone_line(out, s, rt.emitted, FinishReason::Cancel, ms, draft);
            }
            if self.prefills[s].as_ref().is_some_and(|pf| pf.cancelled) {
                let pf = self.prefills[s].take().unwrap();
                let ms = pf.t_pp.elapsed().as_secs_f64() * 1000.0;
                let plen = pf.prompt_ids.len();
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

        let actives: Vec<usize> = (0..self.n_slots)
            .filter(|&s| self.slots[s].is_some())
            .collect();
        let pf_actives: Vec<usize> = (0..self.n_slots)
            .filter(|&s| self.prefills[s].is_some())
            .collect();

        let active_used_kv: usize = (0..self.n_slots)
            .filter(|&s| self.slots[s].is_some() || self.prefills[s].is_some())
            .map(|s| self.eng.session_pos(s))
            .sum();
        let pf_cands: Vec<PrefillCand> = pf_actives
            .iter()
            .map(|&s| {
                let pf = self.prefills[s].as_ref().unwrap();
                let plen = pf.prompt_ids.len();
                let done = pf.reuse + pf.tail_off;
                let rem = plen.saturating_sub(done);
                let kv_growth = plen.saturating_sub(self.eng.session_cap_rows(s));
                PrefillCand {
                    slot: s,
                    rem,
                    done,
                    reuse: pf.reuse,
                    tail_off: pf.tail_off,
                    kv_growth,
                    wait_secs: pf.t_pp.elapsed().as_secs_f64(),
                }
            })
            .collect();
        let next_pf = self
            .pf_sched
            .peek(&pf_cands, self.eng.opts().kv_pool_tokens, active_used_kv);
        let has_fast_pf = next_pf.is_some_and(|(_, is_fast)| is_fast);

        // Interleave larger BPREFILL chunks with active decode steps according to `decode_share`.
        let run_prefill_now = next_pf.is_some()
            && !self
                .interleaver
                .should_run_decode(!actives.is_empty(), true, has_fast_pf);

        if run_prefill_now {
            let (pick_s, is_fast_admit) = next_pf.unwrap();
            self.pf_sched.note_dispatched(pick_s, is_fast_admit);
            let mut pf = self.prefills[pick_s].take().unwrap();
            if pf.cancelled || self.input.take_slot_cancel(pick_s) {
                let ms = pf.t_pp.elapsed().as_secs_f64() * 1000.0;
                let plen = pf.prompt_ids.len();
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
            let plen = pf.prompt_ids.len();
            // Lazy cross-slot prefix reuse: if this queued slot has not started yet
            // (`tail_off == 0`), re-check prefix caches right before its first chunk so
            // it immediately reuses shared system/repo prefixes populated by peers!
            if pf.tail_off == 0 && pf.use_cache && pf.reuse < plen {
                let protected = pressure_protected_sessions(
                    &self.slots,
                    &self.prefills,
                    &self.pending_vision,
                    &[pick_s],
                );
                self.eng.set_pressure_eviction_protected(&protected);
                if let Ok(new_reuse) = self.eng.prepare_prefix_with_imgs(
                    pick_s,
                    &pf.prompt_ids,
                    &pf.img_key_list,
                    true,
                ) {
                    if new_reuse > pf.reuse {
                        pf.reuse = new_reuse;
                        if pf.vision_rows.is_some() {
                            pf.vision_row_off = pf.prompt_ids[..new_reuse]
                                .iter()
                                .filter(|&&id| id == IMG_TOK)
                                .count();
                        }
                        let _ = write_bpresume_line(out, pick_s, new_reuse);
                        let _ = write_bpp_line(out, pick_s, new_reuse, plen, 0.0, new_reuse);
                    }
                }
            }
            let t_chunk = Instant::now();
            let tail_len = plen.saturating_sub(pf.reuse);
            let n_embd = self.eng.hp().n_embd;
            let protected = pressure_protected_sessions(
                &self.slots,
                &self.prefills,
                &self.pending_vision,
                &[pick_s],
            );
            self.eng.set_pressure_eviction_protected(&protected);

            let greedy_pf = !pf.needs_logits || pf.samp.is_greedy();
            let can_cache_greedy = greedy_pf
                && !pf.samp.has_penalties(&pf.prompt_ids)
                && pf.logit_bias.is_none()
                && pf.matcher.is_none();
            let exact_cached_tok = if tail_len == 0 && can_cache_greedy {
                self.eng.take_exact_greedy_tok(pick_s)
            } else {
                let _ = self.eng.take_exact_greedy_tok(pick_s);
                None
            };

            let step_res: Result<bool, String> = if exact_cached_tok.is_some() {
                Ok(true)
            } else if tail_len == 0 {
                self.eng
                    .logits_from_pending_h(pick_s)
                    .map(|()| true)
                    .map_err(|e| e.to_string())
            } else {
                let rem_now = tail_len.saturating_sub(pf.tail_off);
                let chunk = self.eng.max_chunk();
                let mut step_n = rem_now.min(chunk);
                // If a long prompt (>= 2048 tok) ends with `[/INST][THINK][/THINK]`
                // ([4, 34, 35], `enable_thinking=false`), stop right at `[/INST]`
                // (tail_len - 2) to snapshot for multi-turn warm cache hits (`c_warm`),
                // then admit the remaining 2 tokens immediately via `fast_pf_slot`.
                let pre_think_split = if tail_len >= 2048
                    && plen >= 3
                    && pf.prompt_ids[plen - 3] == 4
                    && pf.prompt_ids[plen - 2] == 34
                    && pf.prompt_ids[plen - 1] == 35
                {
                    Some(tail_len - 2)
                } else {
                    None
                };
                if let Some(split_at) = pre_think_split {
                    if pf.tail_off < split_at && pf.tail_off + step_n > split_at {
                        step_n = split_at - pf.tail_off;
                    }
                }
                let beg = pf.reuse + pf.tail_off;
                let end = beg + step_n;
                let is_last = pf.tail_off + step_n == tail_len;
                let chunk_toks = &pf.prompt_ids[beg..end];
                let n_img_in_chunk = chunk_toks.iter().filter(|&&id| id == IMG_TOK).count();
                let vis_res = if n_img_in_chunk > 0 {
                    if let Some(ref rows) = pf.vision_rows {
                        let r0 = pf.vision_row_off * n_embd;
                        let r1 = (pf.vision_row_off + n_img_in_chunk) * n_embd;
                        if r1 <= rows.len() {
                            self.eng
                                .set_vision_rows(&rows[r0..r1])
                                .map_err(|e| e.to_string())
                        } else {
                            Err("BPREFILL vision slice overflow".to_string())
                        }
                    } else {
                        Ok(())
                    }
                } else {
                    Ok(())
                };
                let remaining_after = tail_len.saturating_sub(pf.tail_off + step_n);
                let mtp_win = self.eng.opts().mtp_window;
                let skip_mtp = !is_last && mtp_win > 0 && remaining_after >= mtp_win;
                let mut decode_in_chunk_ms = 0.0f64;
                let has_dec_now = !actives.is_empty();
                let share_now = self.interleaver.decode_share();
                let r = vis_res.and_then(|()| {
                    self.eng
                        .prefill_one_chunk_ex_yield(
                            pick_s,
                            chunk_toks,
                            is_last,
                            skip_mtp,
                            &mut self.yield_planner,
                            has_dec_now && !is_fast_admit,
                            share_now,
                            &mut |eng, timer| {
                                let ran0 = run_nemochonk_decode_round(
                                    eng,
                                    &mut self.slots,
                                    &mut self.pool_ctl,
                                    out,
                                    self.eos_ids,
                                    self.mtp_depth,
                                    self.batch_mtp,
                                    self.batch_mtp_max_b,
                                    &mut self.scratch,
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
                                    let td = Instant::now();
                                    let ran = run_nemochonk_decode_round(
                                        eng,
                                        &mut self.slots,
                                        &mut self.pool_ctl,
                                        out,
                                        self.eos_ids,
                                        self.mtp_depth,
                                        self.batch_mtp,
                                        self.batch_mtp_max_b,
                                        &mut self.scratch,
                                    );
                                    let dms = td.elapsed().as_secs_f64() * 1000.0;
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
                        )
                        .map_err(|e| engine_error_text(&e))
                });
                self.eng.clear_vision_rows();
                if let Ok(outcome) = &r {
                    pf.vision_row_off += n_img_in_chunk;
                    pf.tail_off += step_n;
                    if pre_think_split == Some(pf.tail_off) {
                        let _ = self.eng.save_gdp_snapshot(pick_s);
                    }
                    let step_ms =
                        (t_chunk.elapsed().as_secs_f64() * 1000.0 - decode_in_chunk_ms).max(0.0);
                    pf.pf_ms += step_ms;
                    let _ = write_bpp_line(
                        out,
                        pick_s,
                        pf.reuse + pf.tail_off,
                        plen,
                        pf.pf_ms,
                        pf.reuse,
                    );
                    emit_mem_report(self.eng, self.n_slots, self.solo_session, out);
                    let _ = self.eng.take_mem_dirty();
                    self.pool_timer.mark_emitted(self.eng.total_pos());
                    let still_dec = self.slots.iter().any(|s| s.is_some());
                    let credit_pf_ms = outcome.unyielded_tail_ms.unwrap_or(step_ms);
                    self.interleaver
                        .on_prefill_work(credit_pf_ms, is_fast_admit, still_dec);
                }
                r.map(|_| is_last)
            };

            self.pool_ctl.touch(pick_s);

            if pf.cancelled || self.input.take_slot_cancel(pick_s) {
                let ms = pf.t_pp.elapsed().as_secs_f64() * 1000.0;
                let plen = pf.prompt_ids.len();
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
                    if e.contains("nonfinite") {
                        let prompt_ms = if pf.pf_ms > 0.0 {
                            pf.pf_ms
                        } else {
                            pf.t_pp.elapsed().as_secs_f64() * 1000.0
                        };
                        eprintln!("talus-nemochonk: slot {pick_s} {e}; flushing poisoned state");
                        let _ = self.eng.reset_session(pick_s);
                        let _ = write_bpdone_line(
                            out,
                            pick_s,
                            &BatchPrefillDoneStats {
                                prompt_tokens: plen,
                                prefill_ms: prompt_ms,
                                decode_ms: 0.0,
                                finish: FinishReason::NonFinite,
                                reuse: pf.reuse,
                                fresh: plen.saturating_sub(pf.reuse),
                            },
                        );
                        let _ = write_bpadmit_line(out, pick_s, false);
                    } else {
                        emit!(
                            out,
                            "{}",
                            bp_error_message_from_text(pick_s, e, "prefill failed: ",)
                        );
                    }
                }
                Ok(false) => {
                    self.prefills[pick_s] = Some(pf);
                }
                Ok(true) => {
                    let prompt_ms = if pf.pf_ms > 0.0 {
                        pf.pf_ms
                    } else {
                        pf.t_pp.elapsed().as_secs_f64() * 1000.0
                    };
                    let greedy = greedy_pf;
                    let first_res = if let Some(tok) = exact_cached_tok {
                        Ok(Some(tok))
                    } else if pf.logit_bias.is_none() && pf.matcher.is_none() {
                        self.eng
                            .sample_row_gpu(0, &pf.samp, &pf.prompt_ids, &mut pf.rng)
                            .map(Some)
                    } else {
                        self.eng.host_logits().and_then(|l| {
                            if l.iter().any(|v| v.is_nan()) {
                                Err(talus_core_api::CoreError::KernelError {
                                    code: -99,
                                    message: "nonfinite logits".to_string(),
                                })
                            } else {
                                Ok(pick_token_from_logits(
                                    l,
                                    &pf.samp,
                                    greedy,
                                    &pf.prompt_ids,
                                    &mut pf.rng,
                                    pf.logit_bias.as_deref(),
                                    pf.matcher.as_ref(),
                                    &mut self.scratch,
                                ))
                            }
                        })
                    };
                    match first_res {
                        Err(e) => {
                            let msg = engine_error_text(&e);
                            if msg.contains("nonfinite") {
                                eprintln!(
                                                "talus-nemochonk: slot {pick_s} {msg} after prefill; flushing poisoned state"
                                            );
                                let _ = self.eng.reset_session(pick_s);
                                let _ = write_bpdone_line(
                                    out,
                                    pick_s,
                                    &BatchPrefillDoneStats {
                                        prompt_tokens: plen,
                                        prefill_ms: prompt_ms,
                                        decode_ms: 0.0,
                                        finish: FinishReason::NonFinite,
                                        reuse: pf.reuse,
                                        fresh: plen.saturating_sub(pf.reuse),
                                    },
                                );
                                let _ = write_bpadmit_line(out, pick_s, false);
                            } else {
                                emit!(
                                    out,
                                    "{}",
                                    bp_error_message_from_text(pick_s, msg, "sample failed: ",)
                                );
                            }
                        }
                        Ok(None) => {
                            if tail_len > 0 {
                                let _ = self.eng.save_gdp_snapshot_with_pred(pick_s, None);
                            }
                            let _ = write_bpdone_line(
                                out,
                                pick_s,
                                &BatchPrefillDoneStats {
                                    prompt_tokens: plen,
                                    prefill_ms: prompt_ms,
                                    decode_ms: 0.0,
                                    finish: FinishReason::Stop,
                                    reuse: pf.reuse,
                                    fresh: plen.saturating_sub(pf.reuse),
                                },
                            );
                            let _ = write_bpadmit_line(out, pick_s, false);
                        }
                        Ok(Some(first_tok)) => {
                            let greedy_pred = can_cache_greedy.then_some(first_tok);
                            if pf.max_new == 0 {
                                let _ = write_bpdone_line(
                                    out,
                                    pick_s,
                                    &BatchPrefillDoneStats {
                                        prompt_tokens: plen,
                                        prefill_ms: prompt_ms,
                                        decode_ms: 0.0,
                                        finish: FinishReason::Length,
                                        reuse: pf.reuse,
                                        fresh: plen.saturating_sub(pf.reuse),
                                    },
                                );
                                let _ = write_bpadmit_line(out, pick_s, false);
                                if tail_len > 0 || greedy_pred.is_some() {
                                    let _ =
                                        self.eng.save_gdp_snapshot_with_pred(pick_s, greedy_pred);
                                }
                            } else {
                                let slot_cap = self.eng.session_cap_limit(pick_s);
                                let hit_eos = !pf.ignore_eos && self.eos_ids.contains(&first_tok);
                                let will_decode = pf.max_new > 1
                                    && !hit_eos
                                    && self.eng.session_pos(pick_s) + 1 < slot_cap;
                                if will_decode {
                                    // Reserve before BPT/BPADMIT, just as for BGEN.
                                    // A refusal drops this pending prefill without
                                    // disturbing any already-running decode slot.
                                    let pre_need =
                                        (self.eng.session_pos(pick_s) + pf.max_new.min(4096) + 16)
                                            .min(slot_cap);
                                    if let Err(e) = self.eng.ensure_kv_capacity(pick_s, pre_need) {
                                        emit!(
                                            out,
                                            "{}",
                                            bp_error_message(pick_s, &e, "prefill failed: ",)
                                        );
                                        return Ok(());
                                    }
                                }
                                let mut hist = pf.prompt_ids;
                                hist.push(first_tok);
                                if let Some(ref mut m) = pf.matcher {
                                    m.advance(first_tok as u32);
                                }
                                let _ = write_bpt_line(out, pick_s, first_tok);
                                let fresh = plen.saturating_sub(pf.reuse);
                                if !will_decode {
                                    let fin = if hit_eos {
                                        FinishReason::Stop
                                    } else {
                                        FinishReason::Length
                                    };
                                    let _ = write_bpdone_line(
                                        out,
                                        pick_s,
                                        &BatchPrefillDoneStats {
                                            prompt_tokens: plen,
                                            prefill_ms: prompt_ms,
                                            decode_ms: 0.0,
                                            finish: fin,
                                            reuse: pf.reuse,
                                            fresh,
                                        },
                                    );
                                    let _ = write_bpadmit_line(out, pick_s, false);
                                    if tail_len > 0 || greedy_pred.is_some() {
                                        let _ = self
                                            .eng
                                            .save_gdp_snapshot_with_pred(pick_s, greedy_pred);
                                    }
                                } else {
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
                                    let _ = write_bpadmit_line(out, pick_s, true);
                                    // Save GDP snapshot AFTER emitting BPT/BPADMIT so
                                    // client TTFT pays zero host-snapshot copy latency.
                                    if tail_len > 0 || greedy_pred.is_some() {
                                        let _ = self
                                            .eng
                                            .save_gdp_snapshot_with_pred(pick_s, greedy_pred);
                                    }
                                    let mut suffix = SuffixDrafter::new(3, 64, 65536);
                                    suffix.append_slice(&hist);
                                    let copy = copy_enabled().then(|| {
                                        let mut c = CopyProposer::new(copy_cfg_from_env());
                                        c.extend(&hist[..hist.len() - 1]);
                                        c.begin_request();
                                        c.push(first_tok);
                                        c
                                    });
                                    self.slots[pick_s] = Some(BatchSlot {
                                        hist,
                                        suffix,
                                        copy,
                                        policy: NemochonkSpecPolicy::nemochonk_default(),
                                        last_tok: first_tok,
                                        samp: pf.samp,
                                        needs_logits: pf.needs_logits,
                                        logit_bias: pf.logit_bias,
                                        matcher: pf.matcher,
                                        rng: pf.rng,
                                        ignore_eos: pf.ignore_eos,
                                        use_cache: pf.use_cache,
                                        max_new: pf.max_new,
                                        emitted: 1,
                                        accepted: 0,
                                        offered: 0,
                                        cancelled: false,
                                        t_dec: Instant::now(),
                                    });
                                }
                            }
                        }
                    }
                }
            }
            return Ok(());
        }

        if actives.is_empty() {
            return Ok(());
        }

        let t_dec_step = Instant::now();
        if run_nemochonk_decode_round(
            self.eng,
            &mut self.slots,
            &mut self.pool_ctl,
            out,
            self.eos_ids,
            self.mtp_depth,
            self.batch_mtp,
            self.batch_mtp_max_b,
            &mut self.scratch,
        ) {
            let dec_ms = t_dec_step.elapsed().as_secs_f64() * 1000.0;
            self.interleaver.on_decode_work(dec_ms);
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn serve_batched(
    eng: &mut NemochonkEngine,
    model_path: &Path,
    vision: Option<NemochonkVision>,
    eos_ids: &[i32],
    n_slots: usize,
    mtp_depth: usize,
    batch_mtp: bool,
    load_s: f64,
) -> i32 {
    let solo_session = if n_slots > 1 { n_slots } else { 0 };
    let ctx = eng.session_cap_limit(0);
    let v_len = eng.hp().n_vocab;
    let chunk = eng.max_chunk();
    let kv_bytes = eng.kv_bytes();
    let kv_mib = kv_bytes / (1024 * 1024);
    let kvfmt = super::kv_format_name(eng.opts().kv_format);
    let evict_s = eng.opts().kv_idle_evict_s;
    let boot_mf = probe_mem_figures();
    let batch_mtp_max_b = batch_mtp_max_b_from_env();

    let boot_vrow = vision.as_ref().map(|v| v.vrow_line());
    let vision_worker = vision.map(VisionWorker::spawn);

    let info_line = if n_slots > 1 {
        let vis_pf = if vision_worker.is_some() { 1 } else { 0 };
        format!(
            "INFO engine=talus model=nemochonk vocab={v_len} chunk={chunk} kvfmt={kvfmt} kv={kv_bytes} kv_pool_mib={kv_mib} footprint_mib={} batch_slots={n_slots} slot_cache=1 slot_prefill=1 slot_prefill_vision={vis_pf} cache_evict=1 grammar=json_schema load_s={load_s:.2}",
            boot_mf.fp_mib
        )
    } else {
        format!(
            "INFO engine=talus model=nemochonk vocab={v_len} chunk={chunk} kvfmt={kvfmt} kv={kv_bytes} kv_pool_mib={kv_mib} footprint_mib={} cache_evict=1 grammar=json_schema load_s={load_s:.2}",
            boot_mf.fp_mib
        )
    };
    let ready_body = format!("{ctx} stop");
    let startup = talus_sched::batch::ServeStartup {
        info: &info_line,
        vrow: boot_vrow.as_deref(),
        ready: &ready_body,
    };

    let input = Arc::new(InputQueue::new());
    input.attach_stdin();

    let pool_cap_limits = (0..eng.n_sessions())
        .map(|s| eng.session_cap_limit(s))
        .collect::<Vec<_>>();
    let pool_ctl = SessionPoolController::new(eng.opts().kv_pool_tokens, evict_s, &pool_cap_limits);

    let mut backend = NemochonkServeBackend {
        eng,
        model_path,
        eos_ids,
        n_slots,
        solo_session,
        ctx,
        mtp_depth,
        batch_mtp,
        batch_mtp_max_b,
        evict_s,
        grammar_ctx: None,
        scratch: Vec::new(),
        vision_worker,
        input: Arc::clone(&input),
        slots: (0..n_slots).map(|_| None).collect(),
        prefills: (0..n_slots).map(|_| None).collect(),
        pending_vision: (0..n_slots).map(|_| None).collect(),
        interleaver: DecodeInterleaver::from_env(),
        pf_sched: PrefillScheduler::from_env(),
        yield_planner: LayerYieldPlanner::from_env(),
        pool_ctl,
        pool_timer: talus_sched::PoolReportTimer::default_200ms(),
    };

    let stdout = io::stdout();
    let mut out = stdout.lock();
    if let Err(e) = talus_sched::batch::serve_batched_stdio(
        &mut backend,
        &input,
        &mut out,
        &startup,
        talus_sched::batch::LoopTimers::default(),
    ) {
        eprintln!("talus-nemochonk: serve_batched_stdio error: {e}");
        return 1;
    }
    0
}

// ============================================================================
// One-shot CLI mode (supports optional --mtp-gguf + --spec N)
// ============================================================================

fn run_oneshot(
    cfg: &NemochonkCli,
    eng: &mut NemochonkEngine,
    mut vision: Option<NemochonkVision>,
    eos_ids: &[i32],
    parse_ids: fn(&str) -> Result<Vec<i32>, String>,
) -> i32 {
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

    let mut prompt_ids: Vec<i32> = if let Some(ref ptext) = cfg.prompt {
        let tok = tok_opt.as_ref().unwrap();
        let effort = match cfg.reasoning_effort.trim() {
            "low" | "high" | "max" => cfg.reasoning_effort.trim(),
            _ => "low",
        };
        let body = if cfg.image.is_some() {
            format!("[IMG]{ptext}")
        } else {
            ptext.clone()
        };
        let rendered = format!(
            "<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS][INST]{body}[/INST]"
        );
        tok.encode(&rendered, true)
            .into_iter()
            .map(|id| id as i32)
            .collect()
    } else if let Some(ref spec) = cfg.tokens {
        match parse_ids(spec) {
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

    if let Some(ref img_path) = cfg.image {
        let Some(ref mut vis) = vision else {
            eprintln!(
                "talus-nemochonk: --image requires --mmproj (or mmproj-*.gguf next to --model)"
            );
            return 1;
        };
        let bytes = match std::fs::read(img_path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("talus-nemochonk: read {}: {e}", img_path.display());
                return 1;
            }
        };
        let (rows, n_rows, prep_ms, tower_ms) = match vis.encode_cached("cli", &bytes) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("talus-nemochonk: vision encode failed: {e}");
                return 1;
            }
        };
        eprintln!(
            "talus-nemochonk: encoded {} -> {n_rows} vision rows (prep {prep_ms:.1} ms, tower {tower_ms:.1} ms)",
            img_path.display()
        );
        let mut expanded = Vec::with_capacity(prompt_ids.len() + n_rows);
        for &id in &prompt_ids {
            if id == IMG_TOK {
                expanded.resize(expanded.len() + n_rows, IMG_TOK);
                expanded.push(IMG_END_TOK);
            } else {
                expanded.push(id);
            }
        }
        prompt_ids = expanded;
        if let Err(e) = eng.set_vision_rows(&rows) {
            eprintln!("talus-nemochonk: set_vision_rows failed: {e}");
            return 1;
        }
    }

    if let Err(e) = eng.reset() {
        eprintln!("talus-nemochonk: reset failed: {e}");
        return 1;
    }

    let t_pp = Instant::now();
    if let Err(e) = eng.prefill(&prompt_ids, |_, _| true) {
        eprintln!("talus-nemochonk: prefill failed: {e}");
        return 1;
    }
    eng.clear_vision_rows();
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

    let df_prof = std::env::var("TALUS_DFLASH_PROF").as_deref() == Ok("1");
    let mut prof_rounds = 0usize;
    let mut prof_draft_ms = 0.0f64;
    let mut prof_verify_ms = 0.0f64;
    let mut prof_argmax_ms = 0.0f64;
    let mut prof_commit_ms = 0.0f64;
    let mut prof_win_sum = 0usize;

    if cfg.max_new > 0 {
        emit_tok(&mut gen_ids, first);
        let mut seed = first;
        let use_mtp = (eng.has_mtp() && cfg.mtp_depth > 0) || eng.has_dflash();
        while gen_ids.len() < cfg.max_new
            && !eos_ids.contains(&seed)
            && eng.pos() + 1 < eng.max_context()
        {
            if use_mtp {
                let room_ctx = eng.max_context().saturating_sub(eng.pos() + 1);
                let room_gen = cfg.max_new.saturating_sub(gen_ids.len());
                let used_dflash = eng.dflash_ready_for_slot(0);
                let max_d = if used_dflash {
                    MAX_VERIFY_ROWS - 1
                } else {
                    cfg.mtp_depth
                };
                let d = max_d.min(room_ctx).min(room_gen.saturating_sub(1));
                if d > 0 {
                    let t_d0 = std::time::Instant::now();
                    if used_dflash && eng.dflash_tree_enabled() {
                        let tree = match eng.dflash_draft_tree_solo(0, seed, d) {
                            Ok(t) => t,
                            Err(e) => {
                                eprintln!("talus-nemochonk: dflash_draft_tree failed: {e}");
                                return 1;
                            }
                        };
                        let t_d1 = std::time::Instant::now();
                        if let Err(e) = eng.verify_tree_solo(0, &tree) {
                            eprintln!("talus-nemochonk: verify_tree failed: {e}");
                            return 1;
                        }
                        let t_v1 = std::time::Instant::now();
                        let outcome = match eng.decide_tree_greedy_gpu(&tree) {
                            Ok(o) => o,
                            Err(e) => {
                                eprintln!("talus-nemochonk: decide_tree failed: {e}");
                                return 1;
                            }
                        };
                        let t_a1 = std::time::Instant::now();
                        offered += tree.n_drafts();
                        accepted += outcome.accepted;
                        if let Err(e) = eng.commit_verify_tree(0, &tree, &outcome) {
                            eprintln!("talus-nemochonk: commit_tree failed: {e}");
                            return 1;
                        }
                        let t_c1 = std::time::Instant::now();
                        if df_prof {
                            prof_rounds += 1;
                            prof_win_sum += tree.len();
                            prof_draft_ms += (t_d1 - t_d0).as_secs_f64() * 1e3;
                            prof_verify_ms += (t_v1 - t_d1).as_secs_f64() * 1e3;
                            prof_argmax_ms += (t_a1 - t_v1).as_secs_f64() * 1e3;
                            prof_commit_ms += (t_c1 - t_a1).as_secs_f64() * 1e3;
                        }
                        let mut stop = false;
                        for &tok in outcome
                            .path_tokens
                            .iter()
                            .skip(1)
                            .chain(std::iter::once(&outcome.bonus_token))
                        {
                            emit_tok(&mut gen_ids, tok);
                            seed = tok;
                            if gen_ids.len() >= cfg.max_new || eos_ids.contains(&tok) {
                                stop = true;
                                break;
                            }
                        }
                        if stop {
                            break;
                        }
                        continue;
                    }
                    let drafts = if used_dflash {
                        match eng.dflash_draft_solo(0, seed, d, 0.0, 0, gen_ids.len() as u32) {
                            Ok(v) => v.tokens,
                            Err(e) => {
                                eprintln!("talus-nemochonk: dflash_draft failed: {e}");
                                return 1;
                            }
                        }
                    } else {
                        match eng.mtp_draft_batch(&[0], &[seed], d) {
                            Ok(mut v) => v.remove(0),
                            Err(e) => {
                                eprintln!("talus-nemochonk: mtp_draft failed: {e}");
                                return 1;
                            }
                        }
                    };
                    let t_d1 = std::time::Instant::now();
                    let mut win = Vec::with_capacity(1 + drafts.len());
                    win.push(seed);
                    win.extend_from_slice(&drafts);
                    if let Err(e) = eng.verify_windows_batch(&[0], &[&win]) {
                        eprintln!("talus-nemochonk: verify failed: {e}");
                        return 1;
                    }
                    let t_v1 = std::time::Instant::now();
                    let argmaxes = match eng.greedy_argmax_batch(win.len()) {
                        Ok(v) => v,
                        Err(e) => {
                            eprintln!("talus-nemochonk: argmax failed: {e}");
                            return 1;
                        }
                    };
                    let t_a1 = std::time::Instant::now();
                    let mut acc = 0usize;
                    while acc < drafts.len() && argmaxes[acc] == drafts[acc] {
                        acc += 1;
                    }
                    let bonus = argmaxes[acc];
                    offered += drafts.len();
                    accepted += acc;
                    if let Err(e) =
                        eng.commit_verify_batch_ex(&[0], &[&win], &[acc + 1], !used_dflash)
                    {
                        eprintln!("talus-nemochonk: commit failed: {e}");
                        return 1;
                    }
                    let t_c1 = std::time::Instant::now();
                    if df_prof {
                        prof_rounds += 1;
                        prof_win_sum += win.len();
                        prof_draft_ms += (t_d1 - t_d0).as_secs_f64() * 1e3;
                        prof_verify_ms += (t_v1 - t_d1).as_secs_f64() * 1e3;
                        prof_argmax_ms += (t_a1 - t_v1).as_secs_f64() * 1e3;
                        prof_commit_ms += (t_c1 - t_a1).as_secs_f64() * 1e3;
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

    if df_prof && prof_rounds > 0 {
        let r = prof_rounds as f64;
        eprintln!(
            "talus-dflash-prof: rounds={} tok_per_rd={:.2} avg_win={:.2} draft={:.2}ms/rd verify_launch={:.2}ms/rd verify+argmax={:.2}ms/rd commit={:.2}ms/rd",
            prof_rounds,
            gen_ids.len() as f64 / r,
            prof_win_sum as f64 / r,
            prof_draft_ms / r,
            prof_verify_ms / r,
            (prof_verify_ms + prof_argmax_ms) / r,
            prof_commit_ms / r,
        );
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
    if let Some(st) = eng.npu_stats() {
        eprintln!(
            "talus-nemochonk-npu: submits={} slices={} waits={} host_wait={:.1} ms npu_wait={:.1} ms",
            st.submits,
            st.slices_run,
            st.waits,
            st.host_wait_us_total / 1000.0,
            st.npu_wait_us_total / 1000.0,
        );
    }
    0
}

pub fn run(argv: &[String], parse_ids: fn(&str) -> Result<Vec<i32>, String>) -> i32 {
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
        kv_format: cfg.kv_format,
        kv_idle_evict_s: cfg.kv_idle_evict_s,
        mtp_gguf: cfg.mtp_gguf.clone(),
        mtp_draft_vocab: cfg.mtp_draft_vocab,
        mtp_draft_vocab_en: cfg.mtp_draft_vocab_en,
        spec_min_p: cfg.spec_min_p,
        mtp_window: cfg.mtp_window,
        trunk_quant: cfg.trunk_quant,
        prefill_i8: cfg.prefill_i8,
        prefill_i4_scope: cfg.prefill_i4_scope,
        mxfp4_i8: cfg.mxfp4_i8,
        npu_dir: cfg.npu_dir.clone(),
        dflash_path: cfg.dflash_path.clone(),
        drafter_mode: cfg.drafter_mode,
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

    // Load native Pixtral vision tower when --vision / --mmproj / --image / TALUS_VISION_MM is active
    let mmproj_path = cfg.mmproj.clone().or_else(|| {
        if !cfg.vision {
            return None;
        }
        let dir = cfg.model.parent()?;
        let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
            .ok()?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("mmproj") && n.ends_with(".gguf"))
            })
            .collect();
        found.sort();
        found.into_iter().next()
    });
    let vision = if let Some(ref mp) = mmproj_path {
        match NemochonkVision::load(eng.tkn(), mp, eng.hp().n_embd, 256 * 1024 * 1024) {
            Ok(v) => {
                eprintln!(
                    "talus-nemochonk: loaded vision {} (align={}, longest={}, max_tok={}, {:.2} GiB)",
                    mp.display(),
                    v.align,
                    v.longest_edge,
                    v.max_tokens,
                    v.weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                );
                Some(v)
            }
            Err(e) => {
                eprintln!("talus-nemochonk: {e}");
                return 1;
            }
        }
    } else {
        None
    };

    eprintln!(
        "talus-nemochonk: loaded {} ({} layers = {} GDP + {} MQA, ctx={}, slot_cap={}, batch_slots={}, kv={}, kv_grow={}, evict={}s, boot_kv={:.1} MiB, mtp={} d={} batch_mtp={}, vision={}) in {:.2} s",
        cfg.model.display(),
        eng.hp().n_layer,
        eng.hp().n_gdp_layers(),
        eng.hp().n_mqa_layers(),
        eng.max_context(),
        eng.session_cap_limit(0),
        cfg.batch,
        super::kv_format_name(cfg.kv_format),
        kv_grow,
        cfg.kv_idle_evict_s,
        eng.kv_bytes() as f64 / (1024.0 * 1024.0),
        eng.has_mtp(),
        cfg.mtp_depth,
        cfg.batch_mtp,
        vision.is_some(),
        load_s,
    );

    let eos_ids = if cfg.eos_ids.is_empty() {
        vec![eng.hp().eos as i32]
    } else {
        cfg.eos_ids.clone()
    };

    if cfg.serve {
        if !cfg.no_warmup {
            if let Err(e) = eng.warmup_graphs(cfg.mtp_depth) {
                eprintln!("talus-nemochonk: graph warmup skipped: {e}");
            }
        }
        serve_batched(
            &mut eng,
            &cfg.model,
            vision,
            &eos_ids,
            cfg.batch,
            cfg.mtp_depth,
            cfg.batch_mtp,
            load_s,
        )
    } else {
        run_oneshot(&cfg, &mut eng, vision, &eos_ids, parse_ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use talus_sched::{select_prefill_slot, PrefillSchedMode};

    #[test]
    fn strip_vision_tokens_extracts_decode_share() {
        let toks = [
            "64",
            "cache=1",
            "decode_share=0.200",
            "img_keys=abc",
            "@raw",
            "1,2,3",
        ];
        let (gen, ik, ib, ds) = strip_vision_tokens(&toks);
        assert_eq!(gen, "GEN 64 cache=1 1,2,3");
        assert_eq!(ik.as_deref(), Some("abc"));
        assert!(ib.is_none());
        assert_eq!(ds, Some(0.2));
    }

    #[test]
    fn pool_full_errors_keep_the_server_wire_prefix() {
        let err = talus_core_api::CoreError::InvalidArgument {
            reason: "KV pool full: session 2 needs 128 rows".to_string(),
        };
        assert_eq!(
            engine_error_text(&err),
            "KV pool full: session 2 needs 128 rows"
        );
        assert_eq!(
            bgen_error_message(&err, "prefill failed: "),
            "ERR KV pool full: session 2 needs 128 rows"
        );
        assert_eq!(
            bp_error_message(2, &err, "prefill failed: "),
            "BPERR 2 KV pool full: session 2 needs 128 rows"
        );
    }

    #[test]
    fn fair_prefill_sched_fast_tracks_short_and_rotates_long_with_kv_guard() {
        // 1. Short prompt (<=8192) or warm continuation (reuse>=4096, rem<=16384) preempts long
        //    in-progress cold prefills immediately (SJF order).
        let cands = vec![
            PrefillCand {
                slot: 0,
                rem: 80_000,
                done: 30_000,
                reuse: 0,
                tail_off: 30_000,
                kv_growth: 0,
                wait_secs: 20.0,
            },
            PrefillCand {
                slot: 1,
                rem: 5_777,
                done: 195_573,
                reuse: 195_573,
                tail_off: 0,
                kv_growth: 0,
                wait_secs: 1.0,
            },
            PrefillCand {
                slot: 4,
                rem: 4_369,
                done: 132_837,
                reuse: 132_837,
                tail_off: 0,
                kv_growth: 0,
                wait_secs: 0.5,
            },
        ];
        assert_eq!(
            select_prefill_slot(&cands, PrefillSchedMode::Fair, 2, Some(0), 768_000, 768_000),
            Some((4, false))
        );
        // Warm continuation up to 16K also fast-tracks ahead of 150K cold prefills.
        let warm_12k = vec![
            PrefillCand {
                slot: 6,
                rem: 96_000,
                done: 60_000,
                reuse: 0,
                tail_off: 60_000,
                kv_growth: 25_000,
                wait_secs: 120.0,
            },
            PrefillCand {
                slot: 1,
                rem: 12_000,
                done: 180_000,
                reuse: 180_000,
                tail_off: 0,
                kv_growth: 0,
                wait_secs: 2.0,
            },
        ];
        assert_eq!(
            select_prefill_slot(
                &warm_12k,
                PrefillSchedMode::Fair,
                2,
                Some(6),
                768_000,
                768_000
            ),
            Some((1, false))
        );

        // 2. Prefix bootstrap: before slot 0 hits 4096 tok, slot 0 keeps going so shared
        //    system-prompt checkpoints are saved before slot 1 enters the cohort.
        let boot = vec![
            PrefillCand {
                slot: 0,
                rem: 108_000,
                done: 2_048,
                reuse: 0,
                tail_off: 2_048,
                kv_growth: 108_000,
                wait_secs: 2.0,
            },
            PrefillCand {
                slot: 1,
                rem: 150_000,
                done: 0,
                reuse: 0,
                tail_off: 0,
                kv_growth: 148_000,
                wait_secs: 2.0,
            },
        ];
        assert_eq!(
            select_prefill_slot(&boot, PrefillSchedMode::Fair, 2, Some(0), 768_000, 2_048),
            Some((0, false))
        );

        // 3. Once slot 0 reaches 4096 tok and KV headroom suffices, slot 1 joins the cohort.
        let admit = vec![
            PrefillCand {
                slot: 0,
                rem: 106_000,
                done: 4_096,
                reuse: 0,
                tail_off: 4_096,
                kv_growth: 106_000,
                wait_secs: 4.0,
            },
            PrefillCand {
                slot: 1,
                rem: 150_000,
                done: 0,
                reuse: 0,
                tail_off: 0,
                kv_growth: 148_000,
                wait_secs: 4.0,
            },
        ];
        assert_eq!(
            select_prefill_slot(&admit, PrefillSchedMode::Fair, 2, Some(0), 768_000, 4_096),
            Some((1, false))
        );

        // 4. Active cohort rotates fairly in cyclic RR order (0 -> 1 -> 0).
        let cohort = vec![
            PrefillCand {
                slot: 0,
                rem: 100_000,
                done: 10_000,
                reuse: 0,
                tail_off: 10_000,
                kv_growth: 100_000,
                wait_secs: 10.0,
            },
            PrefillCand {
                slot: 1,
                rem: 140_000,
                done: 10_000,
                reuse: 0,
                tail_off: 10_000,
                kv_growth: 140_000,
                wait_secs: 10.0,
            },
            PrefillCand {
                slot: 2,
                rem: 160_000,
                done: 0,
                reuse: 0,
                tail_off: 0,
                kv_growth: 158_000,
                wait_secs: 10.0,
            },
        ];
        assert_eq!(
            select_prefill_slot(&cohort, PrefillSchedMode::Fair, 2, Some(0), 768_000, 20_000),
            Some((1, false))
        );
        assert_eq!(
            select_prefill_slot(&cohort, PrefillSchedMode::Fair, 2, Some(1), 768_000, 20_000),
            Some((0, false))
        );

        // 5. KV growth guard: refuses to admit a 2nd brand-new cold slot (`kv_growth > 0`) when
        //    cohort + cand + 64K > free_kv, BUT allows a slot whose KV buffer is already allocated
        //    (`kv_growth == 0`) since it allocates zero extra VRAM.
        assert_eq!(
            select_prefill_slot(&admit, PrefillSchedMode::Fair, 2, Some(0), 250_000, 4_096),
            Some((0, false))
        );
        let prealloc = vec![
            PrefillCand {
                slot: 6,
                rem: 96_000,
                done: 60_000,
                reuse: 0,
                tail_off: 60_000,
                kv_growth: 0,
                wait_secs: 60.0,
            },
            PrefillCand {
                slot: 2,
                rem: 19_483,
                done: 0,
                reuse: 0,
                tail_off: 0,
                kv_growth: 0, // slot 2 already grew to 262K on an earlier turn
                wait_secs: 5.0,
            },
            PrefillCand {
                slot: 7,
                rem: 165_000,
                done: 0,
                reuse: 0,
                tail_off: 0,
                kv_growth: 163_000, // brand-new cold buffer
                wait_secs: 5.0,
            },
        ];
        assert_eq!(
            select_prefill_slot(
                &prealloc,
                PrefillSchedMode::Fair,
                2,
                Some(6),
                768_000,
                768_000
            ),
            Some((2, false))
        );

        // 6. Wait-time aging prevents starvation of older longer waiting slots.
        let aged = vec![
            PrefillCand {
                slot: 0,
                rem: 80_000,
                done: 30_000,
                reuse: 0,
                tail_off: 30_000,
                kv_growth: 0,
                wait_secs: 30.0,
            },
            PrefillCand {
                slot: 1,
                rem: 160_000,
                done: 0,
                reuse: 0,
                tail_off: 0,
                kv_growth: 158_000,
                wait_secs: 0.5,
            },
            PrefillCand {
                slot: 2,
                rem: 190_000,
                done: 0,
                reuse: 0,
                tail_off: 0,
                kv_growth: 188_000,
                wait_secs: 60.0, // aged_rem = 190K - 61K = 129K < 159.5K
            },
        ];
        assert_eq!(
            select_prefill_slot(&aged, PrefillSchedMode::Fair, 2, Some(0), 768_000, 30_000),
            Some((2, false))
        );
    }
}
