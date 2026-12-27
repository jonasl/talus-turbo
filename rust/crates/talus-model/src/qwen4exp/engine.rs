//! CLI entry point for Flash-Next (`qwen4exp`) and `q4_lite` models.
//!
//! Handles `--fn-dump-compare`, early flags (`--help`/`--version`/`--families`), copy-verify window
//! widening, GGUF header inspection (PLE hash constants and `q4_lite` kernel library selection),
//! and dispatches directly into [`crate::qwen4exp::runtime::StandaloneRuntime`].

use std::sync::atomic::{AtomicBool, Ordering};

use crate::qwen4exp::cli::parse_fn_dump_compare_args;
use crate::qwen4exp::ffi::Qwen4ExpKernels;
use crate::qwen4exp::kld_flags::split_rust_only_flags;
use crate::qwen4exp::skeleton::LayerDumpHarness;
use crate::qwen4exp::verify_mtp::{K_COPY_VERIFY_DEFAULT, K_VERIFY_MAX_T};
use talus_spec::{copy_enabled, copy_env_f64};

static Q4_LITE_MODE: AtomicBool = AtomicBool::new(false);

/// With the copy proposer on and no explicit `--mtp-max-t`, widen `--spec S` to
/// `--spec W --mtp-max-t S` so copies can fill windows up to `TALUS_COPY_VERIFY` (default 32).
fn widen_verify_for_copy(argv: Vec<String>) -> Vec<String> {
    if !copy_enabled() || argv.iter().any(|a| a == "--mtp-max-t") {
        return argv;
    }
    let w = copy_env_f64("VERIFY")
        .map(|v| v as i64)
        .unwrap_or(K_COPY_VERIFY_DEFAULT as i64)
        .clamp(2, K_VERIFY_MAX_T as i64);
    let Some(i) = argv.iter().rposition(|a| a == "--spec") else {
        return argv;
    };
    let Some(s) = argv.get(i + 1).and_then(|v| v.trim().parse::<i64>().ok()) else {
        return argv;
    };
    if s < 2 || s >= w {
        return argv;
    }
    let mut out = argv;
    out[i + 1] = w.to_string();
    out.push("--mtp-max-t".into());
    out.push(s.to_string());
    out
}

/// Extracts the `--native` / `--model` / `--gguf` GGUF path from CLI arguments (if provided).
fn native_gguf_arg<S: AsRef<str>>(argv: &[S]) -> Option<String> {
    let mut i = 1usize;
    while i < argv.len() {
        let a = argv[i].as_ref();
        if matches!(a, "--native" | "--model" | "--gguf" | "-m") {
            if let Some(val) = argv.get(i + 1) {
                let s = val.as_ref();
                if !s.is_empty() {
                    return Some(s.to_string());
                }
            }
            i += 2;
            continue;
        }
        for prefix in ["--native=", "--model=", "--gguf="] {
            if let Some(rest) = a.strip_prefix(prefix) {
                if !rest.is_empty() {
                    return Some(rest.to_string());
                }
            }
        }
        i += 1;
    }
    None
}

fn handle_early_flag(outcome: &crate::qwen4exp::cli_opts::CliOutcome) -> i32 {
    use crate::qwen4exp::cli_opts::CliOutcome;
    match outcome {
        CliOutcome::Help => {
            println!("talus-qwen4exp: pure-Rust qwen4exp (Flash-Next / q4_lite) inference engine");
            println!("Usage: talus --pack <dir> [--native <gguf>...] [--serve | --tokens <ids> --max-new <n>] [options]");
            0
        }
        CliOutcome::Version => {
            println!(
                "talus-qwen4exp {} (standalone-rust)",
                env!("CARGO_PKG_VERSION")
            );
            0
        }
        CliOutcome::Families => {
            println!("qwen4exp (flash_next, q4_lite)");
            0
        }
        CliOutcome::Parsed(_) => 0,
    }
}

/// Entry point invoked by `talus-cli` when a Flash-Next (`qwen4exp`) model or `--pack` is specified.
pub fn run_qwen4exp_cli<S: AsRef<str>>(argv: &[S]) -> i32 {
    if let Some((lhs, rhs)) = parse_fn_dump_compare_args(argv) {
        match LayerDumpHarness::compare_dirs(std::path::Path::new(&lhs), std::path::Path::new(&rhs))
        {
            Ok(cmp) => {
                print!("{}", cmp.format_report());
                return if cmp.is_bitwise_identical() { 0 } else { 1 };
            }
            Err(e) => {
                eprintln!("talus-qwen4exp: --fn-dump-compare failed: {e}");
                return 2;
            }
        }
    }

    // Parse CLI / early flags first so `--help`, `--version`, and `--families` succeed without GPU or kernels.
    let (argv_clean, _kld_opts) = match split_rust_only_flags(argv) {
        Ok((a, o)) => (widen_verify_for_copy(a), o),
        Err(e) => {
            eprintln!("talus-qwen4exp: {e}");
            return 2;
        }
    };
    let prepared_plan = match crate::qwen4exp::builder::Q4EnginePlan::prepare(&argv_clean) {
        Ok(crate::qwen4exp::builder::PrepareOutcome::Ready(plan)) => *plan,
        Ok(crate::qwen4exp::builder::PrepareOutcome::EarlyFlag(flag)) => {
            return handle_early_flag(&flag);
        }
        Err((code, msg)) => {
            eprintln!("talus-qwen4exp: {msg}");
            return code;
        }
    };

    if argv_clean.iter().any(|a| a == "--serve") {
        let cfg =
            talus_mem::pressure::PressureConfig::from_env(talus_mem::DEFAULT_FLOOR_BYTES as u64);
        if cfg.hard_exit > 0 {
            let avail = cfg.probe_available();
            if avail != u64::MAX && avail < cfg.hard_exit {
                eprintln!(
                    "talus-qwen4exp: MEMORY PRESSURE: MemAvailable {} MiB < last-resort limit {} MiB (floor {} MiB) while idle or starting (no requests shed): exiting",
                    avail >> 20,
                    cfg.hard_exit >> 20,
                    cfg.floor >> 20,
                );
                return 3;
            }
        }
    }

    // Inspect `--native` / `--model` / `--gguf` GGUF header (mmap only, <1 ms) before dlopen so we:
    //  1. Load GGUF-sourced PLE hash constants into `weights::ple` (q4_lite uses 10M/head vs Flash-Next's 20M/head).
    //  2. Auto-select `libtalus_kernels_q4lite.so` when the GGUF matches `q4_lite` (2048/512/256/8).
    let mut kernels_lib_name = crate::qwen4exp::ffi::KERNELS_LIB_FLASH_NEXT;
    if let Some(gguf_path) = native_gguf_arg(&argv_clean) {
        if let Ok(file) = talus_gguf::GgufFile::open(&gguf_path) {
            if let Some(consts) = crate::qwen4exp::weights::PleHashConsts::from_gguf_file(&file) {
                crate::qwen4exp::weights::set_ple_hash_consts(consts);
            }
            let cfg = crate::qwen4exp::skeleton::Qwen4ExpModelConfig::from_gguf_file(&file);
            if cfg.is_q4_lite() {
                Q4_LITE_MODE.store(true, Ordering::Relaxed);
                kernels_lib_name = crate::qwen4exp::ffi::KERNELS_LIB_Q4_LITE;
                eprintln!(
                    "talus-qwen4exp: detected q4_lite GGUF (n_embd={}, n_ff={}, n_expert={}, k={}); loading {}",
                    cfg.n_embd, cfg.n_ff, cfg.n_expert, cfg.n_expert_used, kernels_lib_name
                );
            }
        }
    }

    if let Err(e) = Qwen4ExpKernels::dlopen_global(None, kernels_lib_name) {
        eprintln!("talus-qwen4exp: {e}");
        return 1;
    }
    if let Err(e) = crate::qwen4exp::dflash::configure_from_cli(&argv_clean) {
        eprintln!("talus-qwen4exp: {e}");
        return 2;
    }
    let avail = crate::qwen4exp::weights::sys::available_memory_bytes()
        .map(|(a, _)| a)
        .unwrap_or(u64::MAX);
    let sizes = crate::qwen4exp::runtime::StandaloneSpecSizes::default();
    match crate::qwen4exp::runtime::StandaloneRuntime::boot_checked(
        talus_core_api::DeviceId(0),
        prepared_plan,
        sizes,
        avail,
    ) {
        Ok(mut rt) => {
            if let Err(e) = rt.bind_stateless_launchers() {
                eprintln!("talus-qwen4exp: standalone bind launchers failed: {e}");
                return 1;
            }
            if let Err(e) = rt.launch_gpu_noop() {
                eprintln!("talus-qwen4exp: standalone gpu_noop failed: {e}");
                return 1;
            }
            let total_experts = rt.plan.model_cfg.n_layers * rt.plan.model_cfg.n_expert;
            let mode = rt.plan.opts.expert_cache_config.mode;
            let want_all_res = std::env::var("TALUS_FN_STANDALONE_ALL_RES").ok().as_deref()
                == Some("1")
                || (std::env::var("TALUS_FN_STANDALONE_ALL_RES").ok().as_deref() != Some("0")
                    && total_experts > 0
                    && matches!(
                        mode,
                        talus_mem::ExpertCacheMode::Off | talus_mem::ExpertCacheMode::Slots(_)
                    )
                    && (mode == talus_mem::ExpertCacheMode::Off
                        || i64::from(rt.plan.opts.expert_cache) >= total_experts));
            if want_all_res {
                match rt.populate_expert_cache_all() {
                    Ok(filled) => {
                        eprintln!(
                            "talus-qwen4exp: standalone populated {filled} sparse VMM expert slots"
                        );
                    }
                    Err(e) => {
                        eprintln!(
                            "talus-qwen4exp: standalone populate_expert_cache_all failed: {e}"
                        );
                        return 1;
                    }
                }
            } else if let Some(profile) = rt
                .plan
                .opts
                .expert_cache_config
                .profile
                .clone()
                .filter(|p| !p.is_empty())
            {
                match rt.populate_expert_cache_from_profile(&profile) {
                    Ok(filled) => {
                        eprintln!(
                            "talus-qwen4exp: seeded {filled} hot expert slots from {profile}"
                        );
                    }
                    Err(e) => {
                        eprintln!(
                            "talus-qwen4exp: WARN: expert profile seed failed ({e}); faulting on demand"
                        );
                    }
                }
            }
            if rt.plan.opts.serve {
                if let Err(e) = rt.serve_stdio(sizes.max_t) {
                    eprintln!("talus-qwen4exp: standalone serve_stdio failed: {e}");
                    return 1;
                }
                return 0;
            }
            match rt.run_cli_generate(sizes.max_t) {
                Ok(toks) => {
                    for t in &toks {
                        println!("{t}");
                    }
                    0
                }
                Err(e) => {
                    eprintln!("talus-qwen4exp: generation failed: {e}");
                    1
                }
            }
        }
        Err(e) => {
            eprintln!("talus-qwen4exp: standalone boot failed: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_early_flags_succeed_without_gpu() {
        assert_eq!(run_qwen4exp_cli(&["talus", "--help"]), 0);
        assert_eq!(run_qwen4exp_cli(&["talus", "--version"]), 0);
        assert_eq!(run_qwen4exp_cli(&["talus", "--families"]), 0);
    }

    #[test]
    fn widen_verify_for_copy_takes_the_widest_window() {
        if !copy_enabled() || copy_env_f64("VERIFY").is_some() {
            return; // the environment chose otherwise
        }
        let a: Vec<String> = ["talus", "--spec", "5"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let w = widen_verify_for_copy(a);
        assert_eq!(w, vec!["talus", "--spec", "32", "--mtp-max-t", "5"]);
        // an explicit --mtp-max-t, or a window already that wide: unchanged
        let b: Vec<String> = ["talus", "--spec", "32"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(widen_verify_for_copy(b.clone()), b);
    }
}
