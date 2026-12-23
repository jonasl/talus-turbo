//! Pure-Rust model & engine orchestrator for Flash-Next (`qwen4exp`), driving `libtalus_kernels.so`
//! via `tk_qwen4exp_rust_driver_t` and the fine-grained `tk_qwen4exp_serve_*` / `tk_qwen4exp_gen_*` C-ABI:
//! - Background stdin reader thread with immediate `STOP` interception (`tk_qwen4exp_request_stop`)
//!   and arbitrary-length line storage (supporting 60K–128K token `GEN` lines without truncation).
//! - Pure-Rust `--serve` protocol loop (`cb_run_serve_loop`) owning command dispatch, request validation,
//!   prompt cut & checkpoint boundary planning (`compute_prompt_cuts`), segmented prefill orchestration
//!   (short verify-window vs batched prefill), and speculative decode (`SuffixDrafter` + `DraftPolicy`).
//! - Pure-Rust single-request `generate` loop (`cb_run_generate_loop`) owning batched prefill, per-token
//!   conditioning/decode, and speculative verify/MTP decode.
//! - Keeps the legacy C++ loop selectable via `--cpp-engine` or `TALUS_FN_CPP=1`.

use core::ffi::{c_char, c_double, c_float, c_int, c_long, c_void};
use std::collections::VecDeque;
use std::ffi::{CStr, CString};
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::qwen4exp::cli::{classify_serve_line, parse_fn_dump_compare_args, ServeCommandKind};
use crate::qwen4exp::ffi::P5Kernels; // qwen4exp-p5
use crate::qwen4exp::ffi::{
    FnRequestStop, Qwen4ExpKernels, TkQwen4ExpGenCtx, TkQwen4ExpGenInfo, TkQwen4ExpReqSampling,
    TkQwen4ExpRustDriver, TkQwen4ExpServeCtx, TkQwen4ExpServeInfo,
};
use crate::qwen4exp::kld_flags::split_rust_only_flags; // qwen4exp-p5
use crate::qwen4exp::skeleton::{LayerDumpHarness, Qwen4ExpModelConfig, Qwen4ExpRustEngine};
use crate::qwen4exp::spec::{parse_logit_bias, DraftPolicy, SuffixDrafter};
use crate::qwen4exp::state::{compute_prompt_cuts, prompt_end_checkpoint};
use crate::qwen4exp::verify_mtp::{K_COPY_MID_ROWS, K_COPY_VERIFY_DEFAULT, K_VERIFY_MAX_T};
use talus_spec::{copy_cfg_from_env, copy_enabled, copy_env_f64, CopyMatch, CopyProposer}; // the widest verify window (16)

struct StdinShared {
    /// lines, each with the binary frame that followed it on stdin  D3b-2: GENI pixel form)
    queue: Mutex<(VecDeque<(String, Option<Vec<u8>>)>, bool)>,
    cv: Condvar,
    stop: AtomicBool,
    slot_cancels: [AtomicBool; talus_sched::MAX_TRACKED_SLOTS],
    request_stop_fn: FnRequestStop,
}

struct StdinReader {
    shared: Option<Arc<StdinShared>>,
    current_line: CString,
    // the frame that followed the current line (the @raw picture form): the C++ serve loop
    // picks it up through take_frame; held here so the bytes outlive the line they belong to
    current_frame: Option<Vec<u8>>,
}

impl StdinReader {
    fn new(_request_stop_fn: FnRequestStop) -> Self {
        Self {
            shared: None,
            current_line: CString::new("").unwrap(),
            current_frame: None,
        }
    }

    fn ensure_started(&mut self, request_stop_fn: FnRequestStop) -> Arc<StdinShared> {
        if let Some(ref s) = self.shared {
            return Arc::clone(s);
        }
        let shared = Arc::new(StdinShared {
            queue: Mutex::new((VecDeque::new(), false)),
            cv: Condvar::new(),
            stop: AtomicBool::new(false),
            slot_cancels: std::array::from_fn(|_| AtomicBool::new(false)),
            request_stop_fn,
        });
        let bg_shared = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("talus-qwen4exp-stdin".to_string())
            .spawn(move || {
                let stdin = std::io::stdin();
                let mut reader = std::io::BufReader::new(stdin.lock());
                let mut line = String::new();
                loop {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) => {
                            let mut g = bg_shared.queue.lock().unwrap();
                            g.1 = true;
                            bg_shared.cv.notify_all();
                            break;
                        }
                        Ok(_) => {
                            while line.ends_with('\n') || line.ends_with('\r') {
                                line.pop();
                            }
                            if matches!(classify_serve_line(&line), ServeCommandKind::Stop) {
                                bg_shared.stop.store(true, Ordering::Release);
                                unsafe {
                                    (bg_shared.request_stop_fn)();
                                }
                                continue;
                            }
                            if let Some(s) = talus_sched::parse_bstop_slot(&line) {
                                bg_shared.slot_cancels[s].store(true, Ordering::Release);
                                continue;
                            }
                            let is_quit =
                                matches!(classify_serve_line(&line), ServeCommandKind::Quit);
                            // D3b-2: a GENI pixel-form line is followed at once by exactly frame_len bytes: read them here,
                            // raw, so no byte of the frame is ever taken for a line (STOP / QUIT inside the pixels are data)
                            let frame =
                                match crate::qwen4exp::vision::read_frame(&line, &mut reader) {
                                    Ok(f) => f,
                                    Err(()) => {
                                        let mut g = bg_shared.queue.lock().unwrap();
                                        g.1 = true; // EOF inside a frame: the end of input
                                        bg_shared.cv.notify_all();
                                        break;
                                    }
                                };
                            let mut g = bg_shared.queue.lock().unwrap();
                            g.0.push_back((std::mem::take(&mut line), frame));
                            bg_shared.cv.notify_one();
                            if is_quit {
                                break;
                            }
                        }
                        Err(_) => {
                            let mut g = bg_shared.queue.lock().unwrap();
                            g.1 = true;
                            bg_shared.cv.notify_all();
                            break;
                        }
                    }
                }
            })
            .expect("failed to spawn talus-qwen4exp-stdin thread");
        self.shared = Some(Arc::clone(&shared));
        shared
    }

    fn next_line(
        &mut self,
        block: c_int,
        request_stop_fn: FnRequestStop,
    ) -> Option<(*const c_char, usize)> {
        let shared = self.ensure_started(request_stop_fn);
        let mut guard = shared.queue.lock().unwrap();
        if block == 1 {
            while guard.0.is_empty() && !guard.1 {
                guard = shared.cv.wait(guard).unwrap();
            }
        } else if block > 1 {
            let deadline = Instant::now() + std::time::Duration::from_millis(block as u64);
            while guard.0.is_empty() && !guard.1 {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                let (g, _) = shared.cv.wait_timeout(guard, rem).unwrap();
                guard = g;
            }
        }
        if let Some((s, frame)) = guard.0.pop_front() {
            drop(guard);
            self.current_frame = frame;
            let clean: Vec<u8> = s.into_bytes().into_iter().filter(|&b| b != 0).collect();
            let len = clean.len();
            self.current_line = unsafe { CString::from_vec_unchecked(clean) };
            Some((self.current_line.as_ptr(), len))
        } else if guard.1 {
            None
        } else {
            Some((std::ptr::null(), 0))
        }
    }

    /// The frame that followed the line `next_line` last returned (the @raw picture bytes);
    /// (null, 0) when that line had no frame.  Valid until the next `next_line` pops a pair.
    fn take_frame(&mut self) -> (*const u8, usize) {
        match self.current_frame.as_deref() {
            Some(v) if !v.is_empty() => (v.as_ptr(), v.len()),
            _ => (std::ptr::null(), 0),
        }
    }

    /// The next line and the binary frame that followed it (D3b-2: GENI pixel form), if any.
    /// When `timeout_ms > 0`, returns `Some(None)` on timeout, `None` on EOF, `Some(Some(...))` on a line.
    fn next_line_frame_timed(
        &mut self,
        timeout_ms: Option<u64>,
        request_stop_fn: FnRequestStop,
    ) -> Option<Option<(String, Option<Vec<u8>>)>> {
        let shared = self.ensure_started(request_stop_fn);
        let mut guard = shared.queue.lock().unwrap();
        match timeout_ms {
            None => {
                while guard.0.is_empty() && !guard.1 {
                    guard = shared.cv.wait(guard).unwrap();
                }
            }
            Some(ms) => {
                let deadline = Instant::now() + std::time::Duration::from_millis(ms);
                while guard.0.is_empty() && !guard.1 {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    let (g, _) = shared.cv.wait_timeout(guard, rem).unwrap();
                    guard = g;
                }
            }
        }
        if let Some(pair) = guard.0.pop_front() {
            Some(Some(pair))
        } else if guard.1 {
            None
        } else {
            Some(None)
        }
    }

    fn try_next_line_frame(
        &mut self,
        request_stop_fn: FnRequestStop,
    ) -> Option<Option<(String, Option<Vec<u8>>)>> {
        let shared = self.ensure_started(request_stop_fn);
        let mut guard = shared.queue.lock().unwrap();
        if let Some(pair) = guard.0.pop_front() {
            Some(Some(pair))
        } else if guard.1 {
            None
        } else {
            Some(None)
        }
    }

    fn take_slot_cancel(&self, slot: usize) -> bool {
        self.shared
            .as_ref()
            .and_then(|s| s.slot_cancels.get(slot))
            .is_some_and(|f| f.swap(false, Ordering::AcqRel))
    }

    fn clear_slot_cancel(&self, slot: usize) {
        if let Some(f) = self.shared.as_ref().and_then(|s| s.slot_cancels.get(slot)) {
            f.store(false, Ordering::Release);
        }
    }

    fn push_front_line_frame(&mut self, line: String, frame: Option<Vec<u8>>) {
        if let Some(ref shared) = self.shared {
            let mut guard = shared.queue.lock().unwrap();
            guard.0.push_front((line, frame));
        }
    }

    fn clear_stop(&self) {
        if let Some(ref s) = self.shared {
            s.stop.store(false, Ordering::Release);
        }
    }

    fn is_stopped(&self) -> bool {
        if let Some(ref s) = self.shared {
            s.stop.load(Ordering::Acquire)
        } else {
            false
        }
    }
}

/// the long-span copy proposer (`talus_spec::CopyProposer`, idea from gufo, MIT) in the Rust serve loop.
/// A copy of a long earlier stretch of the context either fills the next verify window on its own (the MTP then only
/// catches up and makes one draft: `Piece4VerifyMtp::draft_step_cap`) or extends the MTP's drafts in the same
/// window.  Drafting only: greedy output is unchanged, sampled output stays exact (a copy is a point-mass proposal).
/// `TALUS_COPY=0` turns it off; `TALUS_COPY_BYPASS=0` / `TALUS_COPY_CHAIN=0` turn off either use.
struct FnCopy {
    cp: CopyProposer,
    bypass: bool,
    chain: bool,
    /// a verify row's cost relative to a one-token step (`TALUS_COPY_ROWCOST`)
    row_cost: f64,
    /// the expected speedup a copy must promise (`TALUS_COPY_GAIN`)
    min_gain: f64,
    /// the next window's copy (decided before the MTP drafts for it)
    next: Option<CopyMatch>,
    next_toks: Vec<i32>,
    /// this window's copy: (match, rows, chained after the MTP's drafts)
    cur: Option<(CopyMatch, usize, bool)>,
    out: Vec<i32>,
    /// a copy window wider than `base_rows` (the release width, kVerifyMaxTBase = 8 rows) only where the
    /// copy's estimated per-token acceptance is at least `wide_q` (`TALUS_COPY_WIDE_Q`, default 0.95; faster edits, long-context decode unchanged): long verbatim
    /// stretches verify up to `TALUS_COPY_VERIFY` (16) rows at once, everything else keeps windows of <= 8 rows
    base_rows: usize,
    wide_q: f64,
    /// rows past `mid_rows` (16) only right after a copy window of at least `mid_rows` rows that was
    /// accepted whole, so a long copy earns them and a code-like run of short hits never pays for them
    /// (`TALUS_COPY_WIDE_RAMP=0`: no such bar).
    mid_rows: usize,
    long_ok: bool,
    ramp: bool,
    adapt: bool,
    last_accepted_run: usize,
    reject_streak: u32,
    /// `TALUS_COPY_LOG=1`: round time sums / counts by window size and kind (0 MTP, 1 copy, 2 MTP + copy)
    log: bool,
    tsum: [[f64; K_VERIFY_MAX_T + 1]; 3],
    tn: [[u32; K_VERIFY_MAX_T + 1]; 3],
}

impl FnCopy {
    fn from_env() -> Option<Self> {
        if !copy_enabled() {
            return None;
        }
        let flag = |n: &str| copy_env_f64(n).is_none_or(|v| v != 0.0);
        Some(Self {
            cp: CopyProposer::new(copy_cfg_from_env()),
            bypass: flag("BYPASS"),
            chain: flag("CHAIN"),
            row_cost: copy_env_f64("ROWCOST").unwrap_or(0.10).max(0.0),
            min_gain: copy_env_f64("GAIN").unwrap_or(0.03),
            next: None,
            next_toks: Vec::new(),
            cur: None,
            out: Vec::new(),
            base_rows: COPY_BASE_ROWS,
            wide_q: copy_env_f64("WIDE_Q").unwrap_or(0.95),
            mid_rows: K_COPY_MID_ROWS,
            long_ok: false,
            ramp: flag("WIDE_RAMP"),
            adapt: flag("ADAPT"),
            last_accepted_run: 0,
            reject_streak: 0,
            log: copy_env_f64("LOG").is_some_and(|v| v != 0.0),
            tsum: [[0.0; K_VERIFY_MAX_T + 1]; 3],
            tn: [[0; K_VERIFY_MAX_T + 1]; 3],
        })
    }

    fn time_round(&mut self, kind: usize, t: i32, ms: f64) {
        if self.log && (1..=K_VERIFY_MAX_T as i32).contains(&t) {
            self.tsum[kind][t as usize] += ms;
            self.tn[kind][t as usize] += 1;
        }
    }

    /// how many copied tokens a window that already holds `rows` rows may take - all `avail` (up to the
    /// verify window) when copies like `m` are accepted at >= `wide_q`, else only up to the release width.
    fn wide_cap(&self, m: &CopyMatch, avail: usize, rows: usize) -> usize {
        let cap = if rows + avail <= self.base_rows || self.cp.accept_rate(m) >= self.wide_q {
            avail
        } else {
            avail.min(self.base_rows.saturating_sub(rows))
        };
        let cap = if self.ramp && !self.long_ok && rows + cap > self.mid_rows {
            cap.min(self.mid_rows.saturating_sub(rows))
        } else {
            cap
        };
        if self.adapt {
            let adapt_cap = talus_spec::copy::adaptive_copy_window_cap(
                m.len,
                m.resumed,
                self.base_rows,
                self.mid_rows,
                K_VERIFY_MAX_T,
                self.last_accepted_run,
                self.reject_streak,
                self.long_ok,
                rows,
            );
            cap.min(adapt_cap)
        } else {
            cap
        }
    }

    /// A request starts with `ids` as its whole context.
    fn begin(&mut self, ids: &[i32]) {
        self.cp.sync(ids);
        self.cp.begin_request();
        self.next = None;
        self.cur = None;
        self.long_ok = false;
        self.last_accepted_run = 0;
        self.reject_streak = 0;
        let _ = self.cp.take_stats();
    }

    /// Decides the next window's copy (before its drafts are made); true when it has one.
    fn plan_next(&mut self, cap: i32, sampled: bool, eos: &[i64]) -> bool {
        self.next = None;
        if !self.bypass || cap < 1 {
            return false;
        }
        let m = self.cp.propose(
            &[],
            cap as usize,
            sampled,
            sampled,
            |t| eos.contains(&(t as i64)),
            &mut self.out,
        );
        if let Some(m) = m {
            let k = self.cp.choose_len(
                &m,
                self.wide_cap(&m, self.out.len(), 1),
                self.row_cost,
                self.min_gain,
            );
            if k > 0 {
                self.next_toks.clear();
                self.next_toks.extend_from_slice(&self.out[..k]);
                self.next = Some(m);
                return true;
            }
        }
        false
    }

    /// Extends the MTP's `drafts` with a copy of up to `cap` tokens into `cbuf`; returns how many.
    fn chain_after(
        &mut self,
        drafts: &[i32],
        cap: i32,
        sampled: bool,
        eos: &[i64],
        cbuf: &mut [i32],
    ) -> i32 {
        if !self.chain || cap < 1 || drafts.is_empty() {
            return 0;
        }
        if eos.iter().any(|&e| drafts.contains(&(e as i32))) {
            return 0;
        }
        let cap = (cap as usize).min(cbuf.len());
        let Some(m) = self.cp.propose(
            drafts,
            cap,
            sampled,
            false,
            |t| eos.contains(&(t as i64)),
            &mut self.out,
        ) else {
            return 0;
        };
        // the MTP rows come first: their drafts are paid for already, so only the copy's own rows are priced
        let k = self.cp.choose_len(
            &m,
            self.wide_cap(&m, self.out.len(), 1 + drafts.len()),
            self.row_cost,
            self.min_gain,
        );
        if k == 0 {
            return 0;
        }
        cbuf[..k].copy_from_slice(&self.out[..k]);
        self.cur = Some((m, k, true));
        k as i32
    }

    /// Records the verdict on this window's copy (`a` drafts accepted, `t_mtp - 1` of them the MTP's).
    fn observe(&mut self, a: i32, t_mtp: i32) {
        self.long_ok = false;
        if let Some((m, k, chained)) = self.cur.take() {
            let mtp_rows = if chained { (t_mtp - 1).max(0) } else { 0 };
            // the window's rows: the verify row, the MTP's drafts (chained), the copy
            let whole = a >= mtp_rows + k as i32;
            self.long_ok = whole && 1 + mtp_rows as usize + k >= self.mid_rows;
            if whole {
                self.reject_streak = 0;
                self.last_accepted_run = 1 + mtp_rows as usize + k;
            } else {
                self.reject_streak = self.reject_streak.saturating_add(1);
                let acc_win = 1 + a.max(0) as usize;
                self.last_accepted_run = acc_win.max(self.base_rows);
            }
            if chained {
                if a >= mtp_rows {
                    self.cp.observe(&m, k, (a - mtp_rows) as usize, true);
                }
            } else {
                self.cp.observe(&m, k, a.max(0) as usize, false);
            }
        } else {
            self.reject_streak = 0;
            self.last_accepted_run = 0;
        }
    }

    fn report(&mut self) {
        if self.log {
            for (kind, name) in ["mtp", "copy", "mtp+copy"].iter().enumerate() {
                let cells: Vec<String> = (1..=K_VERIFY_MAX_T)
                    .filter(|&t| self.tn[kind][t] > 0)
                    .map(|t| {
                        format!(
                            "t{t} {:.1}ms x{}",
                            self.tsum[kind][t] / self.tn[kind][t] as f64,
                            self.tn[kind][t]
                        )
                    })
                    .collect();
                if !cells.is_empty() {
                    eprintln!("talus copy: rounds {name}: {}", cells.join(", "));
                }
            }
            self.tsum = [[0.0; K_VERIFY_MAX_T + 1]; 3];
            self.tn = [[0; K_VERIFY_MAX_T + 1]; 3];
        }
        let s = self.cp.take_stats();
        if s.windows + s.chain_windows > 0 {
            eprintln!(
                "talus copy: {} windows, {} of {} copied drafts accepted; chained after the MTP: {} windows, {} of {}",
                s.windows, s.accepted, s.proposed, s.chain_windows, s.chain_accepted, s.chain_proposed
            );
        }
    }
}

/// The release verify width (kVerifyMaxTBase, 8 rows): MTP / lookup windows and every copy window below the
/// high-confidence bar stay within it.
const COPY_BASE_ROWS: usize = 8;

/// copies fill verify windows of up to `TALUS_COPY_VERIFY`  default 32, the verify kernels'
/// kVerifyMaxT; 8 = the rc-copy release) tokens.  The C++ option parser widens `--spec S` to S + 2 for prompt lookup;
/// with the copy proposer on and no `--mtp-max-t`, the window becomes `--spec W --mtp-max-t S` instead (the MTP keeps
/// its S-token windows, the suffix drafter / draft policy their release width; only copies use rows past S + 2).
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

struct SpecState {
    suffix_draft: i32,
    lookup_chain: i32,
    lookup_chain_min: i32,
    sfx: SuffixDrafter,
    policy: DraftPolicy,
}

impl SpecState {
    fn new(
        max_t: i32,
        suffix_draft: i32,
        lookup_chain: i32,
        lookup_chain_min: i32,
        capacity_tokens: usize,
    ) -> Self {
        let min_match = if suffix_draft > 0 {
            suffix_draft
        } else {
            lookup_chain_min
        };
        Self {
            suffix_draft,
            lookup_chain,
            lookup_chain_min,
            sfx: SuffixDrafter::new(min_match, 64, capacity_tokens.max(1024)),
            policy: DraftPolicy::new(max_t, 0.05),
        }
    }
}

pub struct Qwen4ExpDriverState {
    stdin_reader: StdinReader,
    request_stop_fn: FnRequestStop,
    kernels: Qwen4ExpKernels,
    spec: Option<SpecState>,
    pub plan: Option<crate::qwen4exp::builder::Q4EnginePlan>,
    pub rust_engine: Qwen4ExpRustEngine,
}

impl Qwen4ExpDriverState {
    pub fn new(kernels: Qwen4ExpKernels) -> Self {
        Self::new_with_config(kernels, Qwen4ExpModelConfig::default())
    }

    pub fn new_with_config(kernels: Qwen4ExpKernels, model_cfg: Qwen4ExpModelConfig) -> Self {
        let mut rust_engine = Qwen4ExpRustEngine::new(model_cfg, Some(kernels));
        rust_engine.seam.rust_data_plane = true;
        // qwen4exp-p3 hook: the decode window graphs are recorded by Rust (decode.rs)
        if let Err(e) = rust_engine.piece3_decode.install_window_recorder() {
            eprintln!("talus-qwen4exp: qwen4exp-p3 window recorder not installed: {e}");
        }
        // qwen4exp-p4 hook: every Verifier::run / commit and MtpDrafter::draft / prefill to the Rust plane
        if let Err(e) = crate::qwen4exp::verify_mtp::Piece4VerifyMtp::install_plane(&kernels) {
            eprintln!("talus-qwen4exp: {e}");
        }
        Self {
            stdin_reader: StdinReader::new(kernels.request_stop),
            request_stop_fn: kernels.request_stop,
            kernels,
            spec: None,
            plan: None,
            rust_engine,
        }
    }

    pub fn build_c_driver(&mut self) -> TkQwen4ExpRustDriver {
        TkQwen4ExpRustDriver {
            user_data: (self as *mut Self).cast::<c_void>(),
            next_line: Some(cb_next_line),
            clear_stop: Some(cb_clear_stop),
            is_stopped: Some(cb_is_stopped),
            parse_logit_bias: Some(cb_parse_logit_bias),
            plan_prompt_cuts: Some(cb_plan_prompt_cuts),
            init_spec: Some(cb_init_spec),
            reset_request_spec: Some(cb_reset_request_spec),
            plan_decode_window: Some(cb_plan_decode_window),
            append_emitted_token: Some(cb_append_emitted_token),
            observe_decode_round: Some(cb_observe_decode_round),
            run_serve_loop: Some(cb_run_serve_loop),
            run_generate_loop: Some(cb_run_generate_loop),
            take_frame: Some(cb_take_frame),
            push_front_line: Some(cb_push_front_line),
        }
    }
}

unsafe extern "C" fn cb_next_line(
    user_data: *mut c_void,
    block: c_int,
    out_ptr: *mut *const c_char,
    out_len: *mut usize,
) -> c_int {
    let state = &mut *user_data.cast::<Qwen4ExpDriverState>();
    let req_stop = state.request_stop_fn;
    match state.stdin_reader.next_line(block, req_stop) {
        Some((ptr, len)) => {
            if ptr.is_null() {
                0
            } else {
                if !out_ptr.is_null() {
                    *out_ptr = ptr;
                }
                if !out_len.is_null() {
                    *out_len = len;
                }
                1
            }
        }
        None => -1,
    }
}

/// Hands the C++ serve loop the binary frame that followed the line cb_next_line last
/// returned (the @raw picture bytes); null + 0 when that line carried none.
unsafe extern "C" fn cb_take_frame(user_data: *mut c_void, len_out: *mut c_long) -> *const u8 {
    let state = &mut *user_data.cast::<Qwen4ExpDriverState>();
    let (ptr, len) = state.stdin_reader.take_frame();
    if !len_out.is_null() {
        *len_out = len as c_long;
    }
    ptr
}

unsafe extern "C" fn cb_push_front_line(
    user_data: *mut c_void,
    line: *const c_char,
    frame: *const u8,
    frame_len: c_long,
) {
    if line.is_null() {
        return;
    }
    let state = &mut *user_data.cast::<Qwen4ExpDriverState>();
    let line_s = CStr::from_ptr(line).to_string_lossy().into_owned();
    let frame_opt = if !frame.is_null() && frame_len > 0 {
        Some(std::slice::from_raw_parts(frame, frame_len as usize).to_vec())
    } else {
        None
    };
    state.stdin_reader.push_front_line_frame(line_s, frame_opt);
}

unsafe extern "C" fn cb_clear_stop(user_data: *mut c_void) {
    let state = &mut *user_data.cast::<Qwen4ExpDriverState>();
    state.stdin_reader.clear_stop();
}

unsafe extern "C" fn cb_is_stopped(user_data: *mut c_void) -> c_int {
    let state = &mut *user_data.cast::<Qwen4ExpDriverState>();
    if state.stdin_reader.is_stopped() {
        1
    } else {
        0
    }
}

unsafe extern "C" fn cb_parse_logit_bias(
    _user_data: *mut c_void,
    text: *const c_char,
    vocab: c_int,
    out_bias: *mut c_float,
    out_err: *mut c_char,
    err_cap: usize,
) -> c_int {
    let s = if text.is_null() {
        ""
    } else {
        match CStr::from_ptr(text).to_str() {
            Ok(v) => v,
            Err(_) => {
                write_err_buf(
                    out_err,
                    err_cap,
                    "bad logit_bias (expected id:bias,id:bias)",
                );
                return 0;
            }
        }
    };
    let vocab_usize = vocab.max(0) as usize;
    match parse_logit_bias(s, vocab_usize) {
        Ok(vec) => {
            if !out_bias.is_null() && vocab_usize > 0 {
                let dst = std::slice::from_raw_parts_mut(out_bias, vocab_usize);
                if vec.is_empty() {
                    dst.fill(0.0);
                } else {
                    dst.copy_from_slice(&vec[..vocab_usize]);
                }
            }
            1
        }
        Err(msg) => {
            write_err_buf(out_err, err_cap, &msg);
            0
        }
    }
}

unsafe fn write_err_buf(out_err: *mut c_char, err_cap: usize, msg: &str) {
    if out_err.is_null() || err_cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let copy_len = bytes.len().min(err_cap - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_err.cast::<u8>(), copy_len);
    *out_err.add(copy_len) = 0;
}

unsafe extern "C" fn cb_plan_prompt_cuts(
    _user_data: *mut c_void,
    ids: *const i64,
    n_ids: usize,
    resume: i64,
    read_from: i64,
    resumed_from0: c_int,
    reread_to: i64,
    prompt_cache: c_int,
    turn_token: i64,
    tail_role_token: i64,
    prompt_cache_root: i64,
    req_ckpt: c_int,
    multi_gpu: c_int,
    message_checkpoint_env: c_int,
    pin_at: i64,
    out_turn_at: *mut i64,
    out_root_at: *mut i64,
    out_message_at: *mut i64,
    out_cuts: *mut i64,
    out_n_cuts: *mut usize,
) -> c_int {
    let slice = if ids.is_null() || n_ids == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ids, n_ids)
    };
    let plan = compute_prompt_cuts(
        slice,
        resume,
        read_from,
        resumed_from0 != 0,
        reread_to,
        prompt_cache,
        turn_token,
        tail_role_token,
        prompt_cache_root,
        req_ckpt != 0,
        multi_gpu != 0,
        message_checkpoint_env != 0,
        pin_at,
    );
    if !out_turn_at.is_null() {
        *out_turn_at = plan.turn_at;
    }
    if !out_root_at.is_null() {
        *out_root_at = plan.root_at;
    }
    if !out_message_at.is_null() {
        *out_message_at = plan.message_at;
    }
    let n_cuts = plan.cuts.len().min(6);
    if !out_cuts.is_null() && n_cuts > 0 {
        std::ptr::copy_nonoverlapping(plan.cuts.as_ptr(), out_cuts, n_cuts);
    }
    if !out_n_cuts.is_null() {
        *out_n_cuts = n_cuts;
    }
    1
}

unsafe extern "C" fn cb_init_spec(
    user_data: *mut c_void,
    max_t: c_int,
    suffix_draft: c_int,
    lookup_chain: c_int,
    lookup_chain_min: c_int,
    capacity_tokens: usize,
) {
    let state = &mut *user_data.cast::<Qwen4ExpDriverState>();
    state.spec = Some(SpecState::new(
        max_t,
        suffix_draft,
        lookup_chain,
        lookup_chain_min,
        capacity_tokens,
    ));
}

unsafe extern "C" fn cb_reset_request_spec(
    user_data: *mut c_void,
    prompt_ids: *const i64,
    n_prompt: usize,
    produced_ids: *const i64,
    n_produced: usize,
) {
    let state = &mut *user_data.cast::<Qwen4ExpDriverState>();
    let Some(ref mut spec) = state.spec else {
        return;
    };
    if !prompt_ids.is_null() && n_prompt > 0 {
        let p_slice = std::slice::from_raw_parts(prompt_ids, n_prompt);
        spec.sfx.sync_prefix_i64(p_slice);
    } else {
        spec.sfx.reset();
    }
    if !produced_ids.is_null() && n_produced > 0 {
        let prod_slice = std::slice::from_raw_parts(produced_ids, n_produced);
        for &tok in prod_slice {
            spec.sfx.append(tok as i32);
        }
    }
}

unsafe extern "C" fn cb_plan_decode_window(
    user_data: *mut c_void,
    first_window: c_int,
    use_mtp: c_int,
    initial_t: c_int,
    s_mtp: c_int,
    max_s: c_int,
    room: c_int,
    allow_chain: c_int,
    spec_min_p: c_double,
    chain_fixed: c_int,
    drafts: *const i32,
    dprob: *const c_float,
    out_t: *mut c_int,
    out_t_mtp: *mut c_int,
    out_from_sfx: *mut c_int,
    out_sfx_match: *mut c_int,
    out_chain_n: *mut c_int,
    out_chain_match: *mut c_int,
    out_sbuf: *mut i32,
    out_cbuf: *mut i32,
) -> c_int {
    let state = &mut *user_data.cast::<Qwen4ExpDriverState>();
    let Some(ref mut spec) = state.spec else {
        return 0;
    };

    let is_first = first_window != 0;
    let mtp_on = use_mtp != 0;
    let mut t = initial_t;

    let drafts_len = (s_mtp.max(max_s).max(1) as usize).saturating_sub(1);
    let drafts_slice: &[i32] = if drafts.is_null() || drafts_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(drafts, drafts_len)
    };
    let dprob_slice: &[f32] = if dprob.is_null() || drafts_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(dprob, drafts_len)
    };

    if mtp_on && spec_min_p > 0.0 {
        let cap = s_mtp.min(room);
        t = 1;
        while t < cap
            && ((t - 1) as usize) < dprob_slice.len()
            && (dprob_slice[(t - 1) as usize] as f64) >= spec_min_p
        {
            t += 1;
        }
    }
    if is_first {
        t = 1;
    }

    let sbuf_cap = (max_s.max(1) as usize).saturating_sub(1);
    let sbuf_slice: &mut [i32] = if out_sbuf.is_null() || sbuf_cap == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(out_sbuf, sbuf_cap)
    };
    let cbuf_slice: &mut [i32] = if out_cbuf.is_null() || sbuf_cap == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(out_cbuf, sbuf_cap)
    };

    let mut from_sfx = false;
    let mut sfx_match = 0i32;
    let max_lookup = max_s.min(room) - 1;
    if spec.suffix_draft > 0 && !is_first && max_lookup > 0 {
        let k = spec.sfx.propose(max_lookup, sbuf_slice);
        sfx_match = spec.sfx.last_match();
        let mtp_agrees = !mtp_on
            || (!sbuf_slice.is_empty()
                && !drafts_slice.is_empty()
                && sbuf_slice[0] == drafts_slice[0]);
        if k > 0 && mtp_agrees {
            let pk = spec.policy.choose(t, k, sfx_match);
            if pk.lookup {
                t = pk.t;
                from_sfx = true;
            }
        }
    }

    let mut chain_n = 0i32;
    let mut cm = 0i32;
    let chain_cap = max_s.min(room) - t;
    if allow_chain != 0 && spec.lookup_chain > 0 && !is_first && !from_sfx && chain_cap > 0 {
        let ask_k = spec.lookup_chain.min(chain_cap);
        let (cn, m) = spec.sfx.propose_chain(
            drafts_slice,
            t - 1,
            ask_k,
            spec.lookup_chain_min,
            cbuf_slice,
        );
        chain_n = cn;
        cm = m;
        if chain_n > 0 && chain_fixed == 0 {
            let mut p_mtp = 1.0f64;
            for i in 0..((t - 1).max(0) as usize).min(dprob_slice.len()) {
                p_mtp *= dprob_slice[i] as f64;
            }
            chain_n = spec.policy.chain(t, p_mtp, chain_n, cm);
        }
    }

    let t_mtp = t;
    t += chain_n;

    if !out_t.is_null() {
        *out_t = t;
    }
    if !out_t_mtp.is_null() {
        *out_t_mtp = t_mtp;
    }
    if !out_from_sfx.is_null() {
        *out_from_sfx = if from_sfx { 1 } else { 0 };
    }
    if !out_sfx_match.is_null() {
        *out_sfx_match = sfx_match;
    }
    if !out_chain_n.is_null() {
        *out_chain_n = chain_n;
    }
    if !out_chain_match.is_null() {
        *out_chain_match = cm;
    }
    1
}

unsafe extern "C" fn cb_append_emitted_token(user_data: *mut c_void, token: i32) {
    let state = &mut *user_data.cast::<Qwen4ExpDriverState>();
    if let Some(ref mut spec) = state.spec {
        spec.sfx.append(token);
    }
}

unsafe extern "C" fn cb_observe_decode_round(
    user_data: *mut c_void,
    timed_round: c_int,
    eos: c_int,
    from_sfx: c_int,
    t: c_int,
    t_mtp: c_int,
    chain_n: c_int,
    accepted: c_int,
    sfx_match: c_int,
    chain_match: c_int,
    round_ms: c_double,
) {
    if timed_round == 0 || eos != 0 {
        return;
    }
    let state = &mut *user_data.cast::<Qwen4ExpDriverState>();
    let Some(ref mut spec) = state.spec else {
        return;
    };
    if chain_n == 0 {
        spec.policy
            .observe(from_sfx != 0, t, accepted, sfx_match, round_ms);
    } else {
        spec.policy
            .observe_chain(t_mtp, chain_n, accepted, chain_match, round_ms);
    }
}

/// Step 2d mutators: the native forwarders when the ops table is up, the raw exports before it. Both write the
/// same C++ state, so mixed use mid-run is inert; the helpers keep every call site to one line either way.
fn serve_set_busy(k: &Qwen4ExpKernels, _ctx: *mut TkQwen4ExpServeCtx, busy: c_int) {
    if let Some(ops) = crate::qwen4exp::batch::shared_ops(k.raw_handle()) {
        ops.set_busy_full(busy);
    }
}

fn serve_set_decode_share(k: &Qwen4ExpKernels, _ctx: *mut TkQwen4ExpServeCtx, share: f64) {
    if let Some(ops) = crate::qwen4exp::batch::shared_ops(k.raw_handle()) {
        ops.set_decode_share(share);
    }
}

fn serve_get_decode_share(k: &Qwen4ExpKernels, _ctx: *mut TkQwen4ExpServeCtx) -> f64 {
    crate::qwen4exp::batch::shared_ops(k.raw_handle())
        .map(|ops| ops.get_decode_share())
        .unwrap_or(0.0)
}

fn serve_set_admit(
    k: &Qwen4ExpKernels,
    _ctx: *mut TkQwen4ExpServeCtx,
    slot: c_int,
    max_new: i64,
) -> bool {
    crate::qwen4exp::batch::shared_ops(k.raw_handle())
        .map(|ops| ops.set_admit_full(slot, max_new))
        .unwrap_or(false)
}

/// Step 2k: main-session checkpoint_at natively via ConvServe::checkpoint_at + pin when ConvServe is up,
/// else the C++ closure.
#[allow(clippy::too_many_arguments)]
fn serve_checkpoint_at(
    _k: &Qwen4ExpKernels,
    _ctx: *mut TkQwen4ExpServeCtx,
    conv: Option<&mut crate::qwen4exp::conv_state::serve::ConvServe>,
    ids: &[i64],
    pos: i64,
    as_tail: i32,
    is_pin: i32,
    turn_at: i64,
) -> i32 {
    let Some(cs) = conv else {
        println!("ERR saving a conversation checkpoint failed: Rust conversation state absent");
        let _ = std::io::stdout().flush();
        return -1;
    };
    if let Err(why) = cs.checkpoint_at(ids, pos, as_tail != 0) {
        println!("ERR saving a conversation checkpoint failed{why}");
        let _ = std::io::stdout().flush();
        return -1;
    }
    if is_pin != 0 && !cs.pin(pos) {
        eprintln!("talus serve: pin={pos}: its checkpoint was not kept");
    }
    let _ = turn_at;
    1
}

/// Step 2j: batch_active under batch_mu via `BatchView`.
fn serve_batch_active(k: &Qwen4ExpKernels, _ctx: *mut TkQwen4ExpServeCtx) -> bool {
    let Some(ops) = crate::qwen4exp::batch::shared_ops(k.raw_handle()) else {
        return false;
    };
    let Ok(Some(view)) = (unsafe { crate::qwen4exp::batch::BatchView::open(k.raw_handle()) })
    else {
        return false;
    };
    let _g = unsafe { crate::qwen4exp::batch::MuGuard::new(ops) };
    (0..view.n_slots()).any(|i| view.slot_active(i))
}

/// Step 2j: batch_stop under batch_mu via `BatchView`.
fn serve_batch_stop(k: &Qwen4ExpKernels, _ctx: *mut TkQwen4ExpServeCtx, slot: c_int) {
    let Some(ops) = crate::qwen4exp::batch::shared_ops(k.raw_handle()) else {
        return;
    };
    let Ok(Some(view)) = (unsafe { crate::qwen4exp::batch::BatchView::open(k.raw_handle()) })
    else {
        return;
    };
    if slot >= 0 && (slot as usize) < view.n_slots() {
        let _g = unsafe { crate::qwen4exp::batch::MuGuard::new(ops) };
        view.slot_write_bool_at(slot as usize, view.facts().off_stop, true);
    }
}

/// Step 2f-B4: the cancel export runs natively (finish.rs under a batch_mu guard) when the forwarders are up,
/// else the C++ closure - same critical section, same state writes either way.
fn serve_slot_prefill_cancel(
    k: &Qwen4ExpKernels,
    _ctx: *mut TkQwen4ExpServeCtx,
    slot: c_int,
    reason: *const std::ffi::c_char,
    pf_ms: f64,
    reached: i64,
    vision_ms: f64,
    vprep: f64,
) {
    let Some(ops) = crate::qwen4exp::batch::shared_ops(k.raw_handle()) else {
        return;
    };
    let Ok(Some(view)) = (unsafe { crate::qwen4exp::batch::BatchView::open(k.raw_handle()) })
    else {
        return;
    };
    let dev = unsafe { ops.dev() };
    unsafe {
        crate::qwen4exp::finish::slot_prefill_cancel(
            ops, &view, &dev, slot, reason, pf_ms, reached, vision_ms, vprep,
        );
    }
}

/// Step 2f-B2: the finish export runs natively in Rust (`finish::slot_prefill_finish`).
fn serve_slot_prefill_finish(
    k: &Qwen4ExpKernels,
    _ctx: *mut TkQwen4ExpServeCtx,
    slot: c_int,
    pf_ms: f64,
    vision_ms: f64,
    vision_prep_ms: f64,
    batch_cfg: Option<crate::qwen4exp::batch::BatchConfig>,
) -> c_int {
    let Some(ops) = crate::qwen4exp::batch::shared_ops(k.raw_handle()) else {
        return -1;
    };
    let Ok(Some(view)) = (unsafe { crate::qwen4exp::batch::BatchView::open(k.raw_handle()) })
    else {
        return -1;
    };
    let dev = unsafe { ops.dev() };
    let cfg = batch_cfg.unwrap_or_else(|| ops.config());
    unsafe {
        crate::qwen4exp::finish::slot_prefill_finish(
            ops,
            &view,
            &dev,
            &cfg,
            slot,
            pf_ms,
            vision_ms,
            vision_prep_ms,
        )
    }
}

struct BusyGuard<'a> {
    k: &'a Qwen4ExpKernels,
    ctx: *mut TkQwen4ExpServeCtx,
}

impl<'a> BusyGuard<'a> {
    unsafe fn new(k: &'a Qwen4ExpKernels, ctx: *mut TkQwen4ExpServeCtx) -> Self {
        serve_set_busy(k, ctx, 1);
        Self { k, ctx }
    }
}

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        serve_set_busy(self.k, self.ctx, 0);
    }
}

/// TALUS_FN_COSTDEPTH (default ON; =0 = the per-draft --spec-min-p rule; see talus_spec::costdepth).
/// Tables: FN verify ms by rows 1..=5 at 2K and 32K from the development laptop's traces of 2026-11-02.
static Q4_LITE_MODE: AtomicBool = AtomicBool::new(false);

fn fn_costdepth() -> Option<&'static talus_spec::CostDepth> {
    static CD: std::sync::OnceLock<Option<talus_spec::CostDepth>> = std::sync::OnceLock::new();
    CD.get_or_init(|| {
        let (near, far): (&[f64], &[f64]) = if Q4_LITE_MODE.load(Ordering::Relaxed) {
            (
                &[16.0, 18.2, 20.4, 22.6, 24.8, 27.0, 29.2],
                &[17.5, 19.8, 22.1, 24.4, 26.7, 29.0, 31.3],
            )
        } else {
            (
                &[32.4, 36.8, 40.8, 44.8, 49.8],
                &[34.3, 38.5, 43.8, 46.7, 53.1],
            )
        };
        let gamma = if crate::qwen4exp::dflash::is_dflash_only() {
            1.0
        } else {
            1.5
        };
        let cd = talus_spec::CostDepth::from_env_with("FN", near, far, true, gamma, 1, 0.0);
        if let Some(c) = cd.as_ref() {
            eprintln!("qwen4exp: MTP windows: {}", c.describe());
        }
        cd
    })
    .as_ref()
}

fn plan_window_rust(
    spec: &mut SpecState,
    first_window: bool,
    use_mtp: bool,
    initial_t: i32,
    s_mtp: i32,
    max_s: i32,
    room: i32,
    allow_chain: bool,
    spec_min_p: f64,
    chain_fixed: bool,
    drafts: &[i32],
    dprob: &[f32],
    sbuf: &mut [i32],
    cbuf: &mut [i32],
    depth: i64,
) -> (i32, i32, bool, i32, i32, i32) {
    let mut t = initial_t;
    if use_mtp && crate::qwen4exp::dflash::last_round_was_dflash() {
        // DFlash2 already selects its calibrated verification width via Dflash2Policy.
        let cap = s_mtp.min(room).max(1);
        let n = ((cap - 1).max(0) as usize).min(dprob.len());
        let made = dprob[..n].iter().take_while(|q| **q > 0.0).count();
        t = 1 + made as i32;
    } else if let (true, Some(cd)) = (use_mtp, fn_costdepth()) {
        // the MTP window from the cost table (the drafts made so far and their probabilities)
        let cap = s_mtp.min(room).max(1);
        let n = ((cap - 1).max(0) as usize).min(dprob.len());
        let made = dprob[..n].iter().take_while(|q| **q > 0.0).count();
        t = 1 + cd.keep(&dprob[..made], made, depth as f64) as i32;
    } else if use_mtp && spec_min_p > 0.0 {
        let cap = s_mtp.min(room);
        t = 1;
        while t < cap
            && ((t - 1) as usize) < dprob.len()
            && (dprob[(t - 1) as usize] as f64) >= spec_min_p
        {
            t += 1;
        }
    }
    if first_window {
        t = 1;
    }

    let mut from_sfx = false;
    let mut sfx_match = 0i32;
    let max_lookup = max_s.min(room) - 1;
    if spec.suffix_draft > 0 && !first_window && max_lookup > 0 {
        let k = spec.sfx.propose(max_lookup, sbuf);
        sfx_match = spec.sfx.last_match();
        let mtp_agrees =
            !use_mtp || (!sbuf.is_empty() && !drafts.is_empty() && sbuf[0] == drafts[0]);
        if k > 0 && mtp_agrees {
            let pk = spec.policy.choose(t, k, sfx_match);
            if pk.lookup {
                t = pk.t;
                from_sfx = true;
            }
        }
    }

    let mut chain_n = 0i32;
    let mut cm = 0i32;
    let chain_cap = max_s.min(room) - t;
    if allow_chain && spec.lookup_chain > 0 && !first_window && !from_sfx && chain_cap > 0 {
        let ask_k = spec.lookup_chain.min(chain_cap);
        let (cn, m) = spec
            .sfx
            .propose_chain(drafts, t - 1, ask_k, spec.lookup_chain_min, cbuf);
        chain_n = cn;
        cm = m;
        if chain_n > 0 && !chain_fixed {
            let mut p_mtp = 1.0f64;
            for &pr in dprob.iter().take((t - 1).max(0) as usize) {
                p_mtp *= pr as f64;
            }
            chain_n = spec.policy.chain(t, p_mtp, chain_n, cm);
        }
    }

    let t_mtp = t;
    t += chain_n;
    (t, t_mtp, from_sfx, sfx_match, chain_n, cm)
}

/// S12-v: the GENI entries (optional symbols).
#[derive(Clone, Copy)]
struct VisionFfi {
    info: unsafe extern "C" fn(*mut TkQwen4ExpServeCtx, *mut i64) -> c_int,
    #[allow(clippy::type_complexity)]
    set_images: unsafe extern "C" fn(
        *mut TkQwen4ExpServeCtx,
        *const i32,
        i64,
        *const f32,
        *const i64,
        i64,
        *const i64,
        *const u64,
        i64,
    ) -> c_int,
}

impl VisionFfi {
    fn load() -> Option<Self> {
        unsafe {
            use crate::qwen4exp::ffi::load_sym_from as l;
            let n = std::ptr::null_mut();
            Some(Self {
                info: l(n, "tk_qwen4exp_serve_vision_info").ok()?,
                set_images: l(n, "tk_qwen4exp_serve_set_images").ok()?,
            })
        }
    }
}

struct PreparedPic {
    start: i64,
    n: i64,
    rows: std::sync::Arc<crate::qwen4exp::vision::MappedRows>,
}

struct PreparedVision {
    mrope: Vec<i32>,
    row_of: Vec<i64>,
    keys: Vec<crate::qwen4exp::vision_req::PicKey>,
    pics: Vec<PreparedPic>,
    sve_rows: Vec<f32>,
    sve_ranges: Vec<(i64, i64, usize, usize)>,
    prep_elapsed: std::time::Duration,
    /// The tower's own decode+resize time (ms) for this request's encodes, split out of
    /// `prep_elapsed` by `tk_vision_last_phase_ms`; `None` when no picture entered the tower
    /// (a row-cache hit, an SVE file, or a library predating the symbol).
    prep_phase_ms: Option<f64>,
}

type VisionHitEntry = (
    i64,
    i64,
    i64,
    u64,
    std::sync::Arc<crate::qwen4exp::vision::MappedRows>,
);

enum VisionWorkItem {
    Raw {
        key: u64,
        offset: usize,
        len: usize,
        predict: Option<(u32, u32)>,
    },
    Px {
        key: u64,
        offset: usize,
        w: u32,
        h: u32,
    },
}

struct VisionJob {
    slot: Option<usize>,
    frame: Vec<u8>,
    items: Vec<(usize, VisionWorkItem)>,
}

struct VisionJobResult {
    slot: Option<usize>,
    encoded: Result<Vec<(usize, VisionHitEntry)>, String>,
    /// Sum of the tower's own prep-phase (decode+resize) times across the job's encodes, `None`
    /// when none reported a split - the third `VMS` field's source.
    prep_ms: Option<f64>,
}

struct VisionWorker {
    inner: talus_sched::AsyncVisionWorker<VisionJob, VisionJobResult>,
    max_rows: i64,
    geom: Option<(i64, i64, i64)>,
}

impl VisionWorker {
    fn start(mut encoder: Box<dyn crate::qwen4exp::vision::ImageEncoder>) -> Self {
        let max_rows = encoder.max_rows();
        let geom = encoder.geom();
        let inner = talus_sched::AsyncVisionWorker::spawn(
            "talus-vision",
            || {
                // Ensure this worker thread has an active HIP device context for hipHostMallocMapped.
                unsafe {
                    let _ = hip_sys::hipSetDevice(0);
                }
            },
            move |job: VisionJob| {
                let mut out = Vec::with_capacity(job.items.len());
                let mut err_out: Option<String> = None;
                let mut prep_ms: Option<f64> = None;
                for (idx, item) in job.items {
                    let res = match item {
                        VisionWorkItem::Raw {
                            key,
                            offset,
                            len,
                            predict,
                        } => {
                            let raw = crate::qwen4exp::vision::RawImage {
                                data: &job.frame[offset..offset + len],
                                key,
                                predict,
                            };
                            encoder
                                .encode_one_raw_mapped(&raw)
                                .map(|(n, nx, ny, mr)| (idx, (n, nx, ny, key, mr)))
                        }
                        VisionWorkItem::Px { key, offset, w, h } => {
                            let len = w as usize * h as usize * 3;
                            let px = crate::qwen4exp::vision::PixelImage {
                                w,
                                h,
                                rgb: &job.frame[offset..offset + len],
                                key,
                            };
                            encoder
                                .encode_one_mapped(&px)
                                .map(|(n, nx, ny, mr)| (idx, (n, nx, ny, key, mr)))
                        }
                    };
                    match res {
                        Ok(entry) => {
                            out.push(entry);
                            if let Some(p) = encoder.last_prep_ms() {
                                prep_ms = Some(prep_ms.unwrap_or(0.0) + p);
                            }
                        }
                        Err(e) => {
                            err_out = Some(e);
                            break;
                        }
                    }
                }
                let encoded = match err_out {
                    Some(e) => Err(e),
                    None => Ok(out),
                };
                Some(VisionJobResult {
                    slot: job.slot,
                    encoded,
                    prep_ms,
                })
            },
        );
        Self {
            inner,
            max_rows,
            geom,
        }
    }

    fn enqueue(&self, job: VisionJob) -> Result<(), String> {
        self.inner.submit(job);
        Ok(())
    }

    fn try_recv(&self) -> Option<VisionJobResult> {
        self.inner.try_recv()
    }

    fn run_sync(
        &self,
        frame: Vec<u8>,
        items: Vec<(usize, VisionWorkItem)>,
    ) -> Result<(Vec<(usize, VisionHitEntry)>, Option<f64>), String> {
        self.enqueue(VisionJob {
            slot: None,
            frame,
            items,
        })?;
        match self.inner.recv() {
            Some(res) => match res.encoded {
                Ok(encs) => Ok((encs, res.prep_ms)),
                Err(e) => Err(e),
            },
            None => Err("vision worker stopped".to_string()),
        }
    }
}

enum VisionPlan {
    Ready(Vec<VisionHitEntry>),
    NeedEncode {
        hits: Vec<Option<VisionHitEntry>>,
        misses: Vec<(usize, VisionWorkItem)>,
    },
}

fn plan_pixel_vision(
    parsed: &crate::qwen4exp::cli::ParsedServeGenRequest,
    frame: Option<&[u8]>,
    vision_worker: Option<&VisionWorker>,
    vision_note: Option<&str>,
    vision_rows: &mut crate::qwen4exp::vision::VisionRowCache,
) -> Result<VisionPlan, String> {
    let lens = parsed
        .img_bytes
        .as_deref()
        .and_then(crate::qwen4exp::vision::parse_img_bytes);
    let spec = parsed
        .img_px
        .as_deref()
        .and_then(crate::qwen4exp::vision::parse_img_px);
    let (n_pics, frame_bytes) = if parsed.raw {
        match &lens {
            Some(l) => (l.len(), l.iter().sum::<u64>() as usize),
            None => return Err("img_bytes: expected <n>,... for the raw form (@raw)".to_string()),
        }
    } else {
        match &spec {
            Some(s) => (s.sizes.len(), s.bytes),
            None => return Err("img_px: expected <w>x<h>,... for the pixel form (@px)".to_string()),
        }
    };
    let Some(frame) = frame else {
        return Err("img_px: the pixel frame is missing".to_string());
    };
    if frame_bytes > crate::qwen4exp::vision::MAX_FRAME_BYTES || frame.len() != frame_bytes {
        return Err(format!(
            "the pixel frame is {} bytes; at most {} are accepted",
            frame_bytes,
            crate::qwen4exp::vision::MAX_FRAME_BYTES
        ));
    }
    if parsed.img_keys.len() != n_pics {
        return Err("img_keys: one key per picture is required with the pixel form".to_string());
    }
    if vision_worker.is_none() {
        return Err(vision_note
            .unwrap_or("this engine has no image encoder")
            .to_string());
    }
    let mut hits: Vec<Option<VisionHitEntry>> = vec![None; n_pics];
    let mut misses: Vec<(usize, VisionWorkItem)> = Vec::new();
    if parsed.raw {
        let lens = lens.unwrap();
        let mut at = 0usize;
        for (i, &len) in lens.iter().enumerate() {
            let s = at;
            at += len as usize;
            let key = parsed.img_keys[i];
            if let Some((n, nx, ny, mr)) = vision_rows.get(key) {
                hits[i] = Some((n, nx, ny, key, mr));
            } else {
                misses.push((
                    i,
                    VisionWorkItem::Raw {
                        key,
                        offset: s,
                        len: len as usize,
                        predict: spec.as_ref().and_then(|sp| sp.sizes.get(i)).copied(),
                    },
                ));
            }
        }
    } else {
        let spec = spec.unwrap();
        let mut at = 0usize;
        for (i, &(w, h)) in spec.sizes.iter().enumerate() {
            let len = w as usize * h as usize * 3;
            let key = parsed.img_keys[i];
            if let Some((n, nx, ny, mr)) = vision_rows.get(key) {
                hits[i] = Some((n, nx, ny, key, mr));
            } else {
                misses.push((
                    i,
                    VisionWorkItem::Px {
                        key,
                        offset: at,
                        w,
                        h,
                    },
                ));
            }
            at += len;
        }
    }
    if misses.is_empty() {
        let ready: Vec<VisionHitEntry> = hits.into_iter().map(|h| h.unwrap()).collect();
        Ok(VisionPlan::Ready(ready))
    } else {
        Ok(VisionPlan::NeedEncode { hits, misses })
    }
}

fn finish_pixel_vision(
    parsed: &crate::qwen4exp::cli::ParsedServeGenRequest,
    host_pics: Vec<VisionHitEntry>,
    max_rows: i64,
    vinfo: [i64; 4],
    prep_elapsed: std::time::Duration,
    prep_phase_ms: Option<f64>,
) -> Result<PreparedVision, String> {
    let total: i64 = host_pics.iter().map(|p| p.0).sum();
    if total > max_rows {
        return Err(format!(
            "the pictures need {total} rows; the image encoder takes at most {max_rows} per \
             request (every picture counts, cached ones included) - retrying the same pictures \
             cannot succeed: send fewer or smaller pictures, start a fresh conversation so older \
             pictures stop riding along, or raise the cap (\"max_rows\" in talus-server's vision \
             config, or TALUS_VISION_MAX_ROWS in the engine's environment)"
        ));
    }
    if let Some(bad) = host_pics
        .iter()
        .position(|&(n, nx, ny, ..)| n < 1 || nx < 1 || ny < 1 || n != nx * ny)
    {
        return Err(format!(
            "the image encoder returned a bad grid for image {}",
            bad + 1
        ));
    }
    let recs: Vec<crate::qwen4exp::vision_req::PicRec> = host_pics
        .iter()
        .map(|&(n, nx, ny, ..)| crate::qwen4exp::vision_req::PicRec {
            n,
            nx,
            ny,
            off: 0,
            content: &[],
        })
        .collect();
    let (row_of, mrope, keys) = crate::qwen4exp::vision_req::place(
        &recs,
        &parsed.ids,
        vinfo[1],
        vinfo[2],
        vinfo[3],
        &parsed.img_keys,
        parsed.vid_pad,
        parsed.vid_frames,
        "image encoder",
    )?;
    let pics = keys
        .iter()
        .zip(host_pics)
        .map(|(k, (n, _, _, _key, rows))| PreparedPic {
            start: k.start,
            n,
            rows,
        })
        .collect();
    Ok(PreparedVision {
        mrope,
        row_of,
        keys,
        pics,
        sve_rows: Vec::new(),
        sve_ranges: Vec::new(),
        prep_elapsed,
        prep_phase_ms,
    })
}

fn prepare_request_vision(
    parsed: &crate::qwen4exp::cli::ParsedServeGenRequest,
    frame: Option<&[u8]>,
    vision_worker: Option<&VisionWorker>,
    vision_note: Option<&str>,
    vision_rows: &mut crate::qwen4exp::vision::VisionRowCache,
    vinfo: [i64; 4],
) -> Result<PreparedVision, String> {
    let vms_t0 = Instant::now();
    if parsed.pixels {
        // The tower's prep-phase split, carried out of the encode when one ran (None for a
        // row-cache hit or an @px-only request: nothing entered the tower to measure).
        let mut prep_phase: Option<f64> = None;
        let host_pics =
            match plan_pixel_vision(parsed, frame, vision_worker, vision_note, vision_rows)? {
                VisionPlan::Ready(ready) => ready,
                VisionPlan::NeedEncode { mut hits, misses } => {
                    let worker = vision_worker.expect("plan_pixel_vision checked vision_worker");
                    let (encs, phase_ms) = worker.run_sync(frame.unwrap().to_vec(), misses)?;
                    for (idx, entry) in encs {
                        vision_rows.put_mapped(
                            entry.3,
                            entry.0,
                            entry.1,
                            entry.2,
                            std::sync::Arc::clone(&entry.4),
                        );
                        hits[idx] = Some(entry);
                    }
                    prep_phase = phase_ms;
                    hits.into_iter().map(|h| h.unwrap()).collect()
                }
            };
        let max_rows = vision_worker.map(|w| w.max_rows).unwrap_or(0);
        finish_pixel_vision(
            parsed,
            host_pics,
            max_rows,
            vinfo,
            vms_t0.elapsed(),
            prep_phase,
        )
    } else {
        let pc = crate::qwen4exp::vision_req::build(
            &parsed.emb_path,
            &parsed.ids,
            vinfo[1],
            vinfo[2],
            vinfo[3],
            &parsed.img_keys,
        )?;
        let n_embd = vinfo[2].max(1) as usize;
        let mut sve_ranges = Vec::with_capacity(pc.keys.len());
        for k in &pc.keys {
            let start = k.start as usize;
            let mut n = 0usize;
            while start + n < pc.row_of.len() && pc.row_of[start + n] >= 0 {
                n += 1;
            }
            let off = pc.row_of.get(start).copied().unwrap_or(0).max(0) as usize;
            sve_ranges.push((k.start, n as i64, off, n * n_embd));
        }
        Ok(PreparedVision {
            mrope: pc.mrope,
            row_of: pc.row_of,
            keys: pc.keys,
            pics: Vec::new(),
            sve_rows: pc.rows,
            sve_ranges,
            prep_elapsed: vms_t0.elapsed(),
            prep_phase_ms: None,
        })
    }
}

fn materialize_request_vision(
    prep: &PreparedVision,
    read_from: i64,
    vms_slot: i32,
    n_embd: i64,
) -> Result<
    (
        Option<crate::qwen4exp::vision::UploadedPictures>,
        Option<f64>,
        Option<f64>,
    ),
    String,
> {
    let has_pics = !prep.pics.is_empty() || !prep.sve_ranges.is_empty();
    if !has_pics {
        return Ok((None, None, None));
    }
    let t_up0 = Instant::now();
    let uploaded = if !prep.pics.is_empty() {
        let mut sources: Vec<(i64, i64, crate::qwen4exp::vision::PictureSource<'_>)> = Vec::new();
        for p in &prep.pics {
            if p.start + p.n <= read_from {
                continue;
            }
            sources.push((
                p.start,
                p.n,
                crate::qwen4exp::vision::PictureSource::Mapped(&p.rows),
            ));
        }
        if sources.is_empty() {
            None
        } else {
            Some(crate::qwen4exp::vision::upload_mapped_pictures(
                &sources, n_embd,
            )?)
        }
    } else {
        let mut slices: Vec<(i64, i64, &[f32])> = Vec::new();
        for &(start, n, off, cnt) in &prep.sve_ranges {
            if start + n <= read_from {
                continue;
            }
            slices.push((start, n, &prep.sve_rows[off..off + cnt]));
        }
        if slices.is_empty() {
            None
        } else {
            Some(crate::qwen4exp::vision::upload_device_pictures(
                &slices, n_embd,
            )?)
        }
    };
    let vms_ms = (prep.prep_elapsed + t_up0.elapsed()).as_secs_f64() * 1000.0;
    // `VMS <slot> <ms> [<prep_ms>]`: the third field rides only when the tower split its own
    // encode (a @raw sighting); the total never moves, so every old parser keeps its number.
    match prep.prep_phase_ms {
        Some(vprep_ms) => println!("VMS {vms_slot} {vms_ms:.1} {vprep_ms:.1}"),
        None => println!("VMS {vms_slot} {vms_ms:.1}"),
    }
    let _ = std::io::stdout().flush();
    Ok((uploaded, Some(vms_ms), prep.prep_phase_ms))
}

struct SlotPrefillState {
    ids: Vec<i64>,
    cuts: Vec<i64>,
    cut_idx: usize,
    turn_at: i64,
    root_at: i64,
    message_at: i64,
    pin_at: i64,
    req_ckpt: bool,
    req_short_read: i64,
    max_new: i64,
    pcie_frac: f64,
    resume: i64,
    resumed_checkpoint: i64,
    read_at: i64,
    reached: i64,
    next_check: i64,
    tail_saved: bool,
    pf_ms: f64,
    vision_ms: Option<f64>,
    /// The tower-reported prep part of `vision_ms` when the split was known; both ride the
    /// `serve_slot_prefill_finish` call to the engine's BPDONE tail tokens.
    vision_prep_ms: Option<f64>,
    uploaded: Option<crate::qwen4exp::vision::UploadedPictures>,
    img_keys: Vec<crate::qwen4exp::conv_state::serve::P5ImgKey>,
}

struct PendingVisionSlot {
    parsed: crate::qwen4exp::cli::ParsedServeBprefillRequest,
    hits: Vec<Option<VisionHitEntry>>,
    vms_t0: Instant,
    cancelled: bool,
}

/// Rebuildable-cache shedder for `qwen4exp` serve loop (`vision_rows`, parked/idle KV state, host heap).
struct Qwen4ExpShed<'a> {
    vision_rows: &'a mut crate::qwen4exp::vision::VisionRowCache,
    conv_serve: Option<&'a mut crate::qwen4exp::conv_state::serve::ConvServe>,
    pre_command: crate::qwen4exp::ffi::FnServePreCommand,
    ctx: *mut TkQwen4ExpServeCtx,
    allow_cpp_evict: bool,
}

impl talus_mem::pressure::Shed for Qwen4ExpShed<'_> {
    fn shed(&mut self, class: talus_mem::pressure::ShedClass) -> u64 {
        use talus_mem::pressure::ShedClass;
        match class {
            ShedClass::DecodeGraphs => 0,
            ShedClass::TransientArenas => talus_mem::pressure::trim_host_heap(),
            ShedClass::PromptCacheRam => {
                let mut freed = self.vision_rows.clear() as u64;
                if let Some(conv) = self.conv_serve.as_deref_mut() {
                    let rb = conv.conversations.retained_bytes();
                    if rb > 0 {
                        drop(conv.conversations.take_reuse());
                        freed += rb as u64;
                    }
                    let cb = conv.conversations.bytes();
                    conv.conversations.clear();
                    freed += cb as u64;
                } else if self.allow_cpp_evict && !self.ctx.is_null() {
                    let before = talus_mem::pressure::global()
                        .map(|p| p.available())
                        .unwrap_or(0);
                    let _ = unsafe { (self.pre_command)(self.ctx, std::ptr::null(), 2) };
                    let after = talus_mem::pressure::global()
                        .map(|p| p.available())
                        .unwrap_or(0);
                    freed = freed.saturating_add(after.saturating_sub(before));
                }
                freed
            }
            ShedClass::PromptSnapshots => {
                if !self.allow_cpp_evict {
                    return 0;
                }
                if let Some(conv) = self.conv_serve.as_deref_mut() {
                    let mut freed = 0u64;
                    conv.checks.retain(|c| {
                        if c.pinned {
                            true
                        } else {
                            freed += c.bytes() as u64;
                            false
                        }
                    });
                    if freed > 0 {
                        conv.live_ok = false;
                        conv.live.clear();
                        conv.live_imgs.clear();
                    }
                    freed
                } else {
                    0
                }
            }
        }
    }
}

struct BatchRuntime<'a> {
    k: &'a Qwen4ExpKernels,
    conv_serve: Option<&'a mut crate::qwen4exp::conv_state::serve::ConvServe>,
    ctx: *mut TkQwen4ExpServeCtx,
    info: &'a TkQwen4ExpServeInfo,
    stdin_reader: &'a mut StdinReader,
    request_stop_fn: FnRequestStop,
    vision_worker: Option<&'a VisionWorker>,
    vision_note: Option<&'a str>,
    vision_rows: &'a mut crate::qwen4exp::vision::VisionRowCache,
    vinfo: [i64; 4],
    vision: bool,
    slot_pf: &'a mut Vec<Option<SlotPrefillState>>,
    pending_vision: &'a mut Vec<Option<PendingVisionSlot>>,
    state_sizes: crate::qwen4exp::ffi::TkQwen4ExpConvStateSizes,
    batch_cfg: Option<crate::qwen4exp::batch::BatchConfig>,
    fatal: bool,
}

impl<'a> BatchRuntime<'a> {
    fn any_prefilling(&self) -> bool {
        self.slot_pf.iter().any(|s| s.is_some())
    }

    fn any_vision_pending(&self) -> bool {
        self.pending_vision.iter().any(|s| s.is_some())
    }

    unsafe fn admit_slot_prefill(
        &mut self,
        parsed: crate::qwen4exp::cli::ParsedServeBprefillRequest,
        prep: Option<PreparedVision>,
    ) -> bool {
        let slot = parsed.slot;
        self.stdin_reader.clear_slot_cancel(slot);
        if let Some(share) = parsed.decode_share {
            serve_set_decode_share(self.k, self.ctx, share);
        }
        let (mrope_ptr, cells, ks, kh) = if let Some(ref p) = prep {
            let (ks, kh): (Vec<i64>, Vec<u64>) = p.keys.iter().map(|x| (x.start, x.hash)).unzip();
            (p.mrope.as_ptr(), self.vinfo[3], ks, kh)
        } else {
            (std::ptr::null(), 0, Vec::new(), Vec::new())
        };

        let mut resume = 0i64;
        let mut pin_at = -1i64;
        let mut resumed_checkpoint = 0i64;
        // Step 2f-B5b: pure-Rust slot_prefill_begin via `begin.rs` (ConvServe is mandatory since Cut 2A).
        let k = self.k;
        let rc = match (
            crate::qwen4exp::batch::shared_ops(k.raw_handle()),
            unsafe { crate::qwen4exp::batch::BatchView::open(k.raw_handle()) },
            self.conv_serve.as_deref_mut(),
        ) {
            (Some(ops), Ok(Some(view)), Some(conv)) => {
                let dev = unsafe { ops.dev() };
                let cfg = self.batch_cfg.unwrap_or_else(|| ops.config());
                unsafe {
                    crate::qwen4exp::begin::slot_prefill_begin(
                        ops,
                        &view,
                        &dev,
                        &cfg,
                        Some(conv),
                        slot as c_int,
                        parsed.gen.max_new,
                        &parsed.gen.ids,
                        parsed.gen.req_cvec != 0,
                        parsed.gen.req_ckpt != 0,
                        parsed.gen.req_ignore_eos,
                        parsed.gen.req_cache,
                        parsed.gen.req_pin,
                        parsed.short_read,
                        parsed.gen.temperature,
                        parsed.gen.top_p,
                        parsed.gen.top_k,
                        parsed.gen.min_p,
                        parsed.gen.penalty_last_n,
                        parsed.gen.penalty_repeat,
                        parsed.gen.penalty_freq,
                        parsed.gen.penalty_present,
                        parsed.gen.seed,
                        mrope_ptr,
                        cells,
                        if ks.is_empty() {
                            std::ptr::null()
                        } else {
                            ks.as_ptr()
                        },
                        if kh.is_empty() {
                            std::ptr::null()
                        } else {
                            kh.as_ptr()
                        },
                        ks.len() as i64,
                        std::ptr::addr_of_mut!(resume),
                        std::ptr::addr_of_mut!(pin_at),
                        std::ptr::addr_of_mut!(resumed_checkpoint),
                    )
                }
            }
            _ => -1,
        };
        if rc <= 0 {
            return false;
        }

        let (uploaded, vision_ms, vision_prep_ms) = if let Some(ref p) = prep {
            match materialize_request_vision(p, resume, slot as i32, self.vinfo[2]) {
                Ok((up, vms, vprep)) => (up, vms, vprep),
                Err(e) => {
                    println!("BPERR {slot} {e}");
                    let _ = std::io::stdout().flush();
                    let rsn = CString::new("error").unwrap();
                    serve_slot_prefill_cancel(
                        self.k,
                        self.ctx,
                        slot as c_int,
                        rsn.as_ptr(),
                        0.0,
                        resume,
                        -1.0,
                        -1.0,
                    );
                    return false;
                }
            }
        } else {
            (None, None, None)
        };

        println!("BPRESUME {slot} {resume}");
        let _ = std::io::stdout().flush();

        let cut_plan = compute_prompt_cuts(
            &parsed.gen.ids,
            resume,
            resume,
            false,
            -1,
            self.info.prompt_cache,
            self.info.turn_token,
            self.info.tail_role_token,
            self.info.prompt_cache_root,
            parsed.gen.req_ckpt != 0,
            false,
            self.info.message_checkpoint_env != 0,
            pin_at,
        );
        let next_check = if parsed.gen.req_ckpt == 0 {
            i64::MAX
        } else {
            resume + self.info.prompt_cache_every
        };
        let img_keys = ks
            .iter()
            .zip(kh.iter())
            .map(|(&start, &hash)| crate::qwen4exp::conv_state::serve::P5ImgKey { start, hash })
            .collect();
        self.slot_pf[slot] = Some(SlotPrefillState {
            ids: parsed.gen.ids,
            cuts: cut_plan.cuts,
            cut_idx: 0,
            turn_at: cut_plan.turn_at,
            root_at: cut_plan.root_at,
            message_at: cut_plan.message_at,
            pin_at,
            req_ckpt: parsed.gen.req_ckpt != 0,
            req_short_read: parsed.short_read,
            max_new: parsed.gen.max_new,
            pcie_frac: parsed.gen.pcie_frac,
            resume,
            resumed_checkpoint,
            read_at: resume,
            reached: resume,
            next_check,
            tail_saved: parsed.gen.req_ckpt == 0,
            pf_ms: 0.0,
            vision_ms,
            vision_prep_ms,
            uploaded,
            img_keys,
        });
        true
    }

    unsafe fn poll_vision_done(&mut self) {
        while let Some(res) = self.vision_worker.and_then(|w| w.try_recv()) {
            let Some(slot) = res.slot else {
                continue;
            };
            let Some(pending) = self.pending_vision.get_mut(slot).and_then(|p| p.take()) else {
                continue;
            };
            let mut hits = pending.hits;
            let mut err_msg: Option<String> = None;
            let prep_ms = res.prep_ms;
            match res.encoded {
                Ok(encs) => {
                    for (idx, entry) in encs {
                        self.vision_rows.put_mapped(
                            entry.3,
                            entry.0,
                            entry.1,
                            entry.2,
                            std::sync::Arc::clone(&entry.4),
                        );
                        hits[idx] = Some(entry);
                    }
                }
                Err(e) => err_msg = Some(e),
            }
            if pending.cancelled || self.stdin_reader.take_slot_cancel(slot) {
                println!("BPERR {slot} cancelled");
                let _ = std::io::stdout().flush();
                continue;
            }
            if let Some(e) = err_msg {
                println!("BPERR {slot} {e}");
                let _ = std::io::stdout().flush();
                continue;
            }
            let ready: Vec<VisionHitEntry> = hits.into_iter().map(|h| h.unwrap()).collect();
            let max_rows = self.vision_worker.map(|w| w.max_rows).unwrap_or(0);
            match finish_pixel_vision(
                &pending.parsed.gen,
                ready,
                max_rows,
                self.vinfo,
                pending.vms_t0.elapsed(),
                prep_ms,
            ) {
                Ok(prep) => {
                    let _ = self.admit_slot_prefill(pending.parsed, Some(prep));
                }
                Err(e) => {
                    println!("BPERR {slot} {e}");
                    let _ = std::io::stdout().flush();
                }
            }
        }
    }

    unsafe fn start_slot_prefill(&mut self, line: &str, frame: Option<Vec<u8>>) -> bool {
        let n_slots = self.info.batch.max(0) as usize;
        let parsed = match crate::qwen4exp::cli::parse_serve_bprefill_line(
            line,
            self.info.pcie_frac,
            self.info.spec_min_p,
            self.info.short_read,
            self.vision,
            n_slots,
        ) {
            Ok(p) => p,
            Err((_, msg)) => {
                println!("{msg}");
                let _ = std::io::stdout().flush();
                return false;
            }
        };
        let slot = parsed.slot;
        if self.info.slot_prefill == 0 {
            println!("BPERR {slot} slot_prefill is disabled");
            let _ = std::io::stdout().flush();
            return false;
        }
        let n = parsed.gen.ids.len() as i64;
        if n + parsed.gen.max_new + 8 > self.info.max_context {
            println!(
                "BPERR {slot} prompt ({n} tokens) + max_new ({}) exceeds max_context ({})",
                parsed.gen.max_new, self.info.max_context
            );
            let _ = std::io::stdout().flush();
            return false;
        }
        if parsed
            .gen
            .ids
            .iter()
            .any(|&t| t < 0 || t >= self.info.n_vocab)
        {
            println!("BPERR {slot} a token id is outside the vocabulary");
            let _ = std::io::stdout().flush();
            return false;
        }
        let allow_cpp_evict = !self.any_prefilling()
            && !self.any_vision_pending()
            && !serve_batch_active(self.k, self.ctx);
        let mut shed = Qwen4ExpShed {
            vision_rows: self.vision_rows,
            conv_serve: None,
            pre_command: self.k.serve_pre_command,
            ctx: self.ctx,
            allow_cpp_evict,
        };
        if let Err(e) = talus_mem::pressure::admit(&mut shed) {
            println!("BPERR {slot} {e}");
            let _ = std::io::stdout().flush();
            return false;
        }

        if parsed.gen.geni && parsed.gen.pixels {
            let vms_t0 = Instant::now();
            match plan_pixel_vision(
                &parsed.gen,
                frame.as_deref(),
                self.vision_worker,
                self.vision_note,
                self.vision_rows,
            ) {
                Ok(VisionPlan::Ready(ready)) => {
                    let max_rows = self.vision_worker.map(|w| w.max_rows).unwrap_or(0);
                    match finish_pixel_vision(
                        &parsed.gen,
                        ready,
                        max_rows,
                        self.vinfo,
                        vms_t0.elapsed(),
                        None,
                    ) {
                        Ok(prep) => return self.admit_slot_prefill(parsed, Some(prep)),
                        Err(e) => {
                            println!("BPERR {slot} {e}");
                            let _ = std::io::stdout().flush();
                            return false;
                        }
                    }
                }
                Ok(VisionPlan::NeedEncode { hits, misses }) => {
                    let Some(worker) = self.vision_worker else {
                        println!(
                            "BPERR {slot} {}",
                            self.vision_note
                                .unwrap_or("this engine has no image encoder")
                        );
                        let _ = std::io::stdout().flush();
                        return false;
                    };
                    if let Some(share) = parsed.decode_share {
                        serve_set_decode_share(self.k, self.ctx, share);
                    }
                    if let Err(e) = worker.enqueue(VisionJob {
                        slot: Some(slot),
                        frame: frame.unwrap_or_default(),
                        items: misses,
                    }) {
                        println!("BPERR {slot} {e}");
                        let _ = std::io::stdout().flush();
                        return false;
                    }
                    self.pending_vision[slot] = Some(PendingVisionSlot {
                        parsed,
                        hits,
                        vms_t0,
                        cancelled: false,
                    });
                    return true;
                }
                Err(e) => {
                    println!("BPERR {slot} {e}");
                    let _ = std::io::stdout().flush();
                    return false;
                }
            }
        }

        let prep = if parsed.gen.geni {
            match prepare_request_vision(
                &parsed.gen,
                frame.as_deref(),
                self.vision_worker,
                self.vision_note,
                self.vision_rows,
                self.vinfo,
            ) {
                Ok(p) => Some(p),
                Err(e) => {
                    println!("BPERR {slot} {e}");
                    let _ = std::io::stdout().flush();
                    return false;
                }
            }
        } else {
            None
        };
        self.admit_slot_prefill(parsed, prep)
    }

    unsafe fn cancel_slot_prefill(&mut self, slot: usize, reason: &str) {
        let Some(sl) = self.slot_pf.get_mut(slot).and_then(|s| s.take()) else {
            return;
        };
        let c_reason = CString::new(reason).unwrap_or_else(|_| CString::new("cancel").unwrap());
        serve_slot_prefill_cancel(
            self.k,
            self.ctx,
            slot as c_int,
            c_reason.as_ptr(),
            sl.pf_ms,
            sl.reached,
            sl.vision_ms.unwrap_or(-1.0),
            sl.vision_prep_ms.unwrap_or(-1.0),
        );
    }

    /// Step 2j: checkpoint_slot_at natively via ConvServe::slot_checkpoint under batch_mu when shared_ops +
    /// conv_serve are up, else the C++ closure.
    unsafe fn serve_slot_checkpoint_at(
        &mut self,
        slot: usize,
        pos: i64,
        as_tail: i32,
        is_pin: i32,
    ) -> i32 {
        match (
            crate::qwen4exp::batch::shared_ops(self.k.raw_handle()),
            self.conv_serve.as_deref_mut(),
            self.slot_pf.get(slot).and_then(|s| s.as_ref()),
        ) {
            (Some(ops), Some(conv), Some(sl)) => {
                let saved = {
                    let _g = crate::qwen4exp::batch::MuGuard::new(ops);
                    conv.slot_checkpoint(
                        slot as i32 + 1,
                        sl.ids.as_ptr(),
                        sl.ids.len(),
                        sl.img_keys.as_ptr(),
                        sl.img_keys.len(),
                        pos,
                        as_tail != 0,
                        is_pin != 0,
                    )
                };
                if saved.is_err() {
                    println!("BPERR {slot} saving slot checkpoint failed");
                    let _ = std::io::stdout().flush();
                    ops.slot_mark_failed(slot as c_int);
                    return -1;
                }
                1
            }
            _ => (self.k.serve_slot_checkpoint_at)(self.ctx, slot as c_int, pos, as_tail, is_pin),
        }
    }

    unsafe fn finish_slot_prefill(&mut self, slot: usize) -> bool {
        let Some(sl) = self.slot_pf.get_mut(slot).and_then(|s| s.take()) else {
            return true;
        };
        let end_at = if sl.read_at >= sl.ids.len() as i64 {
            -1
        } else {
            prompt_end_checkpoint(
                sl.ids.len() as i64,
                sl.turn_at,
                sl.root_at,
                sl.message_at,
                sl.pin_at,
                self.info.prompt_cache,
                sl.req_ckpt,
                sl.req_short_read,
                sl.resumed_checkpoint,
            )
        };
        if end_at > 0 && self.serve_slot_checkpoint_at(slot, end_at, 0, 0) < 0 {
            let rsn = CString::new("error").unwrap();
            serve_slot_prefill_cancel(
                self.k,
                self.ctx,
                slot as c_int,
                rsn.as_ptr(),
                sl.pf_ms,
                sl.reached,
                sl.vision_ms.unwrap_or(-1.0),
                sl.vision_prep_ms.unwrap_or(-1.0),
            );
            return false;
        }
        let rc = serve_slot_prefill_finish(
            self.k,
            self.ctx,
            slot as c_int,
            sl.pf_ms,
            sl.vision_ms.unwrap_or(-1.0),
            sl.vision_prep_ms.unwrap_or(-1.0),
            self.batch_cfg,
        );
        drop(sl);
        rc >= 0
    }

    unsafe fn step_slot_prefill(&mut self) -> bool {
        let _ = talus_mem::pressure::check_mid_request(&mut talus_mem::pressure::NoShed);
        self.poll_vision_done();
        // Exact-prompt resend fast path: any slot that already resumed at `pf_n` (`rem == 0`) finishes immediately
        // without running any prefill chunk or verify pass.
        for b in 0..self.slot_pf.len() {
            let ready_exact = self.slot_pf[b]
                .as_ref()
                .is_some_and(|sl| sl.read_at >= sl.ids.len() as i64);
            if ready_exact {
                return self.finish_slot_prefill(b);
            }
        }
        // Fast path: fuse short-tail text prefill (1..8 remaining tokens, including the final token)
        // across one or more ready slots into a single batched verify window + batched MTP admission.
        if let Some(finish_batch) = self.k.serve_slot_prefill_finish_batch {
            let mut batch_slots = [0 as c_int; 8];
            let mut batch_pf_ms = [0.0 as c_double; 8];
            let mut batch_vms = [-1.0 as c_double; 8];
            let mut batch_vprep = [-1.0 as c_double; 8];
            let mut n_batch = 0usize;
            let mut total_rows = 0i64;
            let mut single_rem = 0i64;
            for (b, s_opt) in self.slot_pf.iter_mut().enumerate() {
                let Some(sl) = s_opt.as_mut() else {
                    continue;
                };
                if sl.uploaded.is_some() {
                    continue;
                }
                let pf_n = sl.ids.len() as i64;
                while sl.cut_idx < sl.cuts.len() && sl.cuts[sl.cut_idx] <= sl.read_at {
                    sl.cut_idx += 1;
                }
                let rem = pf_n - sl.read_at;
                if !(1..=8).contains(&rem) {
                    continue;
                }
                // Ensure no intermediate cut or checkpoint falls in (read_at, pf_n - 1].
                if sl.cut_idx < sl.cuts.len() && sl.cuts[sl.cut_idx] < pf_n - 1 {
                    continue;
                }
                let needs_cut_ckpt = [sl.turn_at, sl.root_at, sl.message_at, sl.pin_at]
                    .iter()
                    .any(|&c| c > sl.read_at && c < pf_n);
                if needs_cut_ckpt {
                    continue;
                }
                let end_at = prompt_end_checkpoint(
                    pf_n,
                    sl.turn_at,
                    sl.root_at,
                    sl.message_at,
                    sl.pin_at,
                    self.info.prompt_cache,
                    sl.req_ckpt,
                    sl.req_short_read,
                    sl.resumed_checkpoint,
                );
                if end_at > 0 {
                    continue;
                }
                if total_rows + rem > 16 || n_batch >= 8 {
                    continue;
                }
                batch_slots[n_batch] = b as c_int;
                batch_pf_ms[n_batch] = sl.pf_ms;
                batch_vms[n_batch] = sl.vision_ms.unwrap_or(-1.0);
                batch_vprep[n_batch] = sl.vision_prep_ms.unwrap_or(-1.0);
                single_rem = rem;
                total_rows += rem;
                n_batch += 1;
            }
            if n_batch >= 2 || (n_batch == 1 && single_rem >= 2) {
                for &s in &batch_slots[..n_batch] {
                    let _ = self.slot_pf[s as usize].take();
                }
                // Step 2f-B3: the Rust transcription when the forwarders are up, else the C++ closure.
                let fallback = || {
                    finish_batch(
                        self.ctx,
                        batch_slots.as_ptr(),
                        n_batch as c_int,
                        batch_pf_ms.as_ptr(),
                        batch_vms.as_ptr(),
                        batch_vprep.as_ptr(),
                    )
                };
                let rc = match crate::qwen4exp::batch::shared_ops(self.k.raw_handle()) {
                    Some(ops) => match unsafe {
                        crate::qwen4exp::batch::BatchView::open(self.k.raw_handle())
                    } {
                        // SAFETY: dev/cfg resolve from the same handle; a pending batch region falls back.
                        Ok(Some(view)) => {
                            let dev = unsafe { ops.dev() };
                            let cfg = self.batch_cfg.unwrap_or_else(|| ops.config());
                            unsafe {
                                crate::qwen4exp::finish::slot_prefill_finish_batch(
                                    ops,
                                    &view,
                                    &dev,
                                    &cfg,
                                    &batch_slots[..n_batch],
                                    &batch_pf_ms[..n_batch],
                                    &batch_vms[..n_batch],
                                    &batch_vprep[..n_batch],
                                )
                            }
                        }
                        Err(_) | Ok(None) => fallback(),
                    },
                    None => fallback(),
                };
                return rc >= 0;
            }
        }
        for b in 0..self.slot_pf.len() {
            if self.slot_pf[b].is_some() && self.stdin_reader.take_slot_cancel(b) {
                self.cancel_slot_prefill(b, "cancel");
            }
        }
        let (prefill_mode, prefill_conc) = if std::env::var_os("TALUS_PREFILL_SCHED").is_some() {
            talus_sched::prefill_sched_from_env()
        } else {
            (talus_sched::PrefillSchedMode::Sjf, 1)
        };
        let cands: Vec<talus_sched::PrefillCand> = self
            .slot_pf
            .iter()
            .enumerate()
            .filter_map(|(b, s_opt)| {
                let sl = s_opt.as_ref()?;
                let read = sl.read_at.max(0) as usize;
                let rem = (sl.ids.len() as i64 - 1 - sl.read_at).max(0) as usize;
                Some(talus_sched::PrefillCand {
                    slot: b,
                    rem,
                    done: read,
                    reuse: read,
                    tail_off: read,
                    kv_growth: 0,
                    wait_secs: 0.0,
                })
            })
            .collect();
        let Some((p_slot, _fast)) =
            talus_sched::select_prefill_slot(&cands, prefill_mode, prefill_conc, None, 0, 0)
        else {
            return true;
        };
        let prefill_final_head_env =
            std::env::var("TALUS_PREFILL_FINAL_HEAD").map_or(true, |v| v != "0");
        let row_hash = std::env::var_os("TALUS_FN_ROWHASH").is_some();
        let max_fuse = (self.info.spec.max(self.info.mtp_max_t).min(8) - 1).max(0) as i64;
        let (at, mut to, pf_n, pcie_frac, dev_pics, mut use_prefill_head, arm_turn_at, fallback_to) = {
            let sl = self.slot_pf[p_slot].as_mut().unwrap();
            let pf_n = sl.ids.len() as i64;
            while sl.cut_idx < sl.cuts.len() && sl.cuts[sl.cut_idx] <= sl.read_at {
                sl.cut_idx += 1;
            }
            if sl.read_at >= pf_n - 1 || sl.cut_idx >= sl.cuts.len() {
                return self.finish_slot_prefill(p_slot);
            }
            let at = sl.read_at;
            let rem_total = pf_n - at;
            let remaining_cuts = &sl.cuts[sl.cut_idx..];
            let can_store_in_pass =
                self.conv_serve.is_some() || self.k.serve_slot_store_prebuilt_checkpoint.is_some();
            let single_pass_cuts_ok = (remaining_cuts.len() == 1
                && remaining_cuts[0] == pf_n - 1
                && sl.turn_at <= at
                && sl.root_at <= at
                && sl.message_at <= at
                && sl.pin_at <= at)
                || (remaining_cuts.len() == 2
                    && remaining_cuts[0] == sl.turn_at
                    && remaining_cuts[1] == pf_n - 1
                    && sl.turn_at > at
                    && sl.turn_at < pf_n
                    && (sl.root_at <= at || sl.root_at == sl.turn_at)
                    && (sl.message_at <= at || sl.message_at == sl.turn_at)
                    && sl.pin_at <= at
                    && can_store_in_pass);
            let end_ckpt_planned = prompt_end_checkpoint(
                pf_n,
                sl.turn_at,
                sl.root_at,
                sl.message_at,
                sl.pin_at,
                self.info.prompt_cache,
                sl.req_ckpt,
                sl.req_short_read,
                sl.resumed_checkpoint,
            );
            let use_pf_head = prefill_final_head_env
                && single_pass_cuts_ok
                && end_ckpt_planned <= 0
                && sl.max_new >= 1
                && !row_hash
                && rem_total > max_fuse + 1
                && rem_total > sl.req_short_read
                && std::env::var_os("STRATA_LOGPOS").is_none()
                && std::env::var_os("STRATA_CKPT_REREAD").is_none()
                && std::env::var_os("STRATA_DUMP_FIRST_LOGITS").is_none();
            let cut_to = sl.cuts[sl.cut_idx];
            let to = if use_pf_head { pf_n } else { cut_to };
            let arm_turn = if use_pf_head && sl.turn_at > at && sl.turn_at < pf_n {
                Some(sl.turn_at)
            } else {
                None
            };
            (
                at,
                to,
                pf_n,
                sl.pcie_frac,
                sl.uploaded.as_ref().map(|u| u.device_pictures()),
                use_pf_head,
                arm_turn,
                cut_to,
            )
        };

        let mut armed_in_pass = false;
        if let Some(turn_at) = arm_turn_at {
            let sz = self.state_sizes;
            if sz.gdn_bytes > 0 && sz.qsa_layers > 0 {
                armed_in_pass = crate::qwen4exp::prefill::arm_in_pass_ckpt(
                    turn_at,
                    sz.gdn_bytes as usize,
                    sz.ple_bytes as usize,
                    sz.qsa_layers as usize,
                    sz.qsa_tail_bytes as usize,
                    sz.qsa_dead_bytes as usize,
                    sz.qsa_block_pos_bytes as usize,
                );
            }
            if !armed_in_pass {
                use_prefill_head = false;
                to = fallback_to;
            }
        }

        struct DevPicGuard;
        impl Drop for DevPicGuard {
            fn drop(&mut self) {
                crate::qwen4exp::picture::set_device_pictures(None);
            }
        }
        crate::qwen4exp::picture::set_device_pictures(dev_pics);
        let _dp_guard = DevPicGuard;

        let short_burst_waiting = self.slot_pf.iter().enumerate().any(|(b, s_opt)| {
            b != p_slot
                && s_opt
                    .as_ref()
                    .is_some_and(|sl| (sl.ids.len() as i64 - 1 - sl.read_at).max(0) <= 2048)
        });
        let cur_is_short = (pf_n - 1 - at).max(0) <= 2048;
        let suppress_overlap = short_burst_waiting && cur_is_short;
        let eff_overlap = if suppress_overlap {
            0
        } else {
            self.info.overlap_active
        };

        let mut read_at_out = at;
        let mut status = 0i32;
        let rt_ptr: *mut BatchRuntime<'a> = self;
        if use_prefill_head {
            crate::qwen4exp::prefill::set_prefill_final_row(true);
        }
        // Step 2i-b: the Rust transcription runs native when the forwarders and BatchView are up (no ConvServe
        // needed - the closure never touches conversations), else the C++ closure.
        let rc = match crate::qwen4exp::batch::shared_ops(self.k.raw_handle()) {
            Some(ops) => {
                match unsafe { crate::qwen4exp::batch::BatchView::open(self.k.raw_handle()) } {
                    Ok(Some(view)) => {
                        let dev = unsafe { ops.dev() };
                        let cfg = self.batch_cfg.unwrap_or_else(|| ops.config());
                        // read_at is dead on the caller side (the success path re-derives sl.read_at = to); kept in
                        // the tuple for protocol symmetry with the C export.
                        let (nrc, nst, _nra) = unsafe {
                            self.slot_prefill_step_native(
                                ops,
                                &view,
                                &dev,
                                &cfg,
                                p_slot,
                                at,
                                to,
                                pcie_frac,
                                eff_overlap,
                            )
                        };
                        status = nst;
                        nrc
                    }
                    _ => (self.k.serve_slot_prefill_step)(
                        self.ctx,
                        p_slot as c_int,
                        at,
                        to,
                        pcie_frac,
                        eff_overlap,
                        cb_slot_on_chunk,
                        rt_ptr.cast(),
                        &mut read_at_out,
                        &mut status,
                    ),
                }
            }
            None => (self.k.serve_slot_prefill_step)(
                self.ctx,
                p_slot as c_int,
                at,
                to,
                pcie_frac,
                eff_overlap,
                cb_slot_on_chunk,
                rt_ptr.cast(),
                &mut read_at_out,
                &mut status,
            ),
        };
        if use_prefill_head {
            crate::qwen4exp::prefill::set_prefill_final_row(false);
        }
        drop(_dp_guard);
        if armed_in_pass {
            let mut store_failed = false;
            let (sl_ids, sl_img_keys) = self.slot_pf[p_slot]
                .as_ref()
                .map(|sl| (sl.ids.clone(), sl.img_keys.clone()))
                .unwrap_or_default();
            let prompt_cache = self.info.prompt_cache;
            let conv_opt = self.conv_serve.as_deref_mut();
            let ctx = self.ctx;
            let store_cb = self.k.serve_slot_store_prebuilt_checkpoint;
            let consumed = crate::qwen4exp::prefill::consume_in_pass_ckpt(
                |ck_pos, gdn, ple, tails, dead, bpos| -> i32 {
                    if let Some(conv) = conv_opt {
                        if prompt_cache <= 0 || ck_pos < 1 || ck_pos > sl_ids.len() as i64 {
                            return 1;
                        }
                        if conv.store_prebuilt_lane(
                            p_slot as i32 + 1,
                            sl_ids.as_ptr(),
                            sl_ids.len(),
                            sl_img_keys.as_ptr(),
                            sl_img_keys.len(),
                            ck_pos,
                            false,
                            gdn.as_ptr(),
                            gdn.len(),
                            ple.as_ptr(),
                            ple.len(),
                            tails.as_ptr(),
                            tails.len(),
                            dead.as_ptr(),
                            dead.len(),
                            bpos.as_ptr(),
                            bpos.len(),
                        ) {
                            1
                        } else {
                            -1
                        }
                    } else if let Some(store_fn) = store_cb {
                        store_fn(
                            ctx,
                            p_slot as c_int,
                            ck_pos,
                            0,
                            gdn.as_ptr(),
                            gdn.len(),
                            ple.as_ptr(),
                            ple.len(),
                            tails.as_ptr(),
                            tails.len(),
                            dead.as_ptr(),
                            dead.len(),
                            bpos.as_ptr(),
                            bpos.len(),
                        )
                    } else {
                        -1
                    }
                },
            );
            if consumed.is_none() {
                crate::qwen4exp::prefill::clear_in_pass_ckpt();
            } else if consumed.is_some_and(|v| v < 0) {
                store_failed = true;
            }
            if store_failed {
                return false;
            }
        }
        if self.fatal || rc < 0 || status == -2 {
            return false;
        }
        if status == 1 || self.stdin_reader.take_slot_cancel(p_slot) {
            self.cancel_slot_prefill(p_slot, "cancel");
            return true;
        }
        if status == 2 {
            if !suppress_overlap
                && self.info.overlap_active == 0
                && serve_get_decode_share(self.k, self.ctx) > 0.0
                && serve_batch_active(self.k, self.ctx)
                && crate::qwen4exp::batch::drive_step(self.k.raw_handle()) < 0
            {
                return false;
            }
            return true;
        }
        if status < 0 {
            self.slot_pf[p_slot] = None;
            return true;
        }

        let (hit_cut, as_tail, is_pin, finished_now) = {
            let sl = self.slot_pf[p_slot].as_mut().unwrap();
            sl.read_at = to;
            let hit_cut = !use_prefill_head
                && (to == sl.turn_at || to == sl.root_at || to == sl.message_at || to == sl.pin_at);
            let as_tail =
                to == sl.message_at && to != sl.turn_at && to != sl.root_at && to != sl.pin_at;
            let is_pin = to == sl.pin_at;
            (hit_cut, as_tail, is_pin, sl.read_at >= pf_n - 1)
        };
        if hit_cut
            && self.serve_slot_checkpoint_at(p_slot, to, i32::from(as_tail), i32::from(is_pin)) < 0
        {
            self.slot_pf[p_slot] = None;
            return true;
        }
        if finished_now {
            return self.finish_slot_prefill(p_slot);
        }
        if !suppress_overlap
            && self.info.overlap_active == 0
            && serve_get_decode_share(self.k, self.ctx) > 0.0
            && serve_batch_active(self.k, self.ctx)
            && crate::qwen4exp::batch::drive_step(self.k.raw_handle()) < 0
        {
            return false;
        }
        true
    }
}

unsafe extern "C" fn cb_slot_on_chunk(
    user_data: *mut c_void,
    slot: c_int,
    done: i64,
    chunk_ms: c_double,
    out_err: *mut c_char,
    err_cap: usize,
) -> c_int {
    let rt = &mut *user_data.cast::<BatchRuntime<'_>>();
    let p_slot = slot as usize;
    let write_err = |msg: &str| {
        if !out_err.is_null() && err_cap > 0 {
            let bytes = msg.as_bytes();
            let copy = bytes.len().min(err_cap - 1);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_err.cast::<u8>(), copy);
            *out_err.add(copy) = 0;
        }
    };

    let (pf_n, periodic_ckpt, tail_ckpt) = {
        let Some(sl) = rt.slot_pf[p_slot].as_mut() else {
            return 1;
        };
        sl.pf_ms += chunk_ms;
        sl.reached = done;
        sl.read_at = done;
        let pf_n = sl.ids.len() as i64;
        let tps = if sl.pf_ms > 0.0 {
            1000.0 * (done - sl.resume) as f64 / sl.pf_ms
        } else {
            0.0
        };
        println!("BPP {p_slot} {done} {pf_n} {:.0} {tps:.1}", sl.pf_ms);
        let _ = std::io::stdout().flush();

        let periodic_ckpt = sl.req_ckpt && rt.info.prompt_cache_every > 0 && done >= sl.next_check;
        let tail_ckpt = sl.req_ckpt
            && rt.info.prompt_cache_tail != 0
            && rt.info.prompt_cache > 0
            && rt.info.prompt_cache_every > 0
            && pf_n - done > sl.req_short_read.max(1)
            && pf_n - done <= rt.info.prefill_chunk.max(1)
            && !sl.tail_saved;
        if periodic_ckpt {
            sl.next_check = done + rt.info.prompt_cache_every;
        }
        if tail_ckpt {
            sl.tail_saved = true;
        }
        (pf_n, periodic_ckpt, tail_ckpt)
    };

    if (periodic_ckpt || tail_ckpt)
        && rt.serve_slot_checkpoint_at(
            slot as usize,
            done,
            i32::from(tail_ckpt && !periodic_ckpt),
            0,
        ) < 0
    {
        write_err("saving slot checkpoint failed");
        return -1;
    }

    let mut stopped = false;
    while let Some(Some((in_line, in_frame))) =
        rt.stdin_reader.try_next_line_frame(rt.request_stop_fn)
    {
        if let Some(rest) = in_line.strip_prefix("BSTOP ") {
            if let Ok(b) = rest.trim().parse::<usize>() {
                if b == p_slot {
                    stopped = true;
                } else if rt.pending_vision.get(b).is_some_and(|s| s.is_some()) {
                    if let Some(p) = rt.pending_vision[b].as_mut() {
                        p.cancelled = true;
                    }
                } else if rt.slot_pf.get(b).is_some_and(|s| s.is_some()) {
                    rt.cancel_slot_prefill(b, "cancel");
                } else {
                    serve_batch_stop(rt.k, rt.ctx, b as c_int);
                }
            }
        } else if let Some(rest) = in_line.strip_prefix("BSHARE ") {
            let share = rest.trim().parse::<f64>().unwrap_or(0.0).max(0.0);
            serve_set_decode_share(rt.k, rt.ctx, share);
        } else if in_line.starts_with("BPREFILL ") {
            rt.start_slot_prefill(&in_line, in_frame);
        } else {
            rt.stdin_reader.push_front_line_frame(in_line, in_frame);
            break;
        }
    }
    rt.poll_vision_done();
    if stopped {
        return 0;
    }

    let cur_rem = (pf_n - 1 - done).max(0);
    for (b, s_opt) in rt.slot_pf.iter().enumerate() {
        if b == p_slot {
            continue;
        }
        if let Some(sb) = s_opt.as_ref() {
            let rem_b = (sb.ids.len() as i64 - 1 - sb.read_at).max(0);
            if rem_b < cur_rem {
                return 2;
            }
        }
    }

    if rt.info.overlap_active == 0 {
        let share = serve_get_decode_share(rt.k, rt.ctx);
        if share > 0.0 && serve_batch_active(rt.k, rt.ctx) {
            let budget_ms = share * chunk_ms;
            let td = Instant::now();
            loop {
                if crate::qwen4exp::batch::drive_step(rt.k.raw_handle()) < 0 {
                    rt.fatal = true;
                    write_err("a batch window failed");
                    return -1;
                }
                if !serve_batch_active(rt.k, rt.ctx)
                    || td.elapsed().as_secs_f64() * 1000.0 >= budget_ms
                {
                    break;
                }
            }
        }
    }

    1
}

/// Step 2i-b: what the chunk trampoline needs beyond its user pointer. Lives on the native fn's stack -
/// slot_run_batch calls the trampoline synchronously, so the raw pointers never outlive the call.
struct SlotTrampCtx {
    rt: *mut c_void,
    slot: c_int,
}

/// The NoHeadSampling guard around the use_slot_win loop (generate.cpp's struct of the same name): head sampling
/// goes off for the window run and back on unconditionally at the end.
struct HsGuard<'a> {
    ops: &'a crate::qwen4exp::batch::BatchOps,
}

impl Drop for HsGuard<'_> {
    fn drop(&mut self) {
        self.ops.ver_head_sampling(true);
    }
}

/// Step 2i-b: the chunk trampoline slot_run_batch installs. Mirrors generate.cpp's slot_prefill_step chunk hook
/// (MTP coupling, final-R capture, ple_prev/progress) and then hands the wire callback straight through - its rc
/// protocol (1 continue / 0 stopped / 2 preempted / <0 failed with err) is the trampoline contract already.
/// Deviation: the C++ hook checks the overlap-worker error before this body runs (the shim does it first), so on
/// that fatal path the last chunk's coupling is skipped - state only, no wire observability.
unsafe extern "C" fn cb_slot_chunk_tramp(
    user_data: *mut c_void,
    r_rows: *const f32,
    t: i64,
    p0: i64,
    ms: c_double,
    out_err: *mut c_char,
    err_cap: usize,
) -> c_int {
    let ctx = &*user_data.cast::<SlotTrampCtx>();
    // SAFETY: the native fn keeps the BatchRuntime alive across the synchronous slot_run_batch call.
    let rt = &mut *(ctx.rt.cast::<BatchRuntime<'_>>());
    let Some(ops) = crate::qwen4exp::batch::shared_ops(rt.k.raw_handle()) else {
        return -1;
    };
    let write_err = |msg: &str| {
        if !out_err.is_null() && err_cap > 0 {
            let bytes = msg.as_bytes();
            let copy = bytes.len().min(err_cap - 1);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_err.cast::<u8>(), copy);
            *out_err.add(copy) = 0;
        }
    };
    let p_slot = ctx.slot as usize;
    let Some(sl) = rt.slot_pf[p_slot].as_ref() else {
        write_err("slot prefill state missing");
        return -1;
    };
    let pf_n = sl.ids.len() as i64;
    let cfg = rt.batch_cfg.unwrap_or_else(|| ops.config());
    let batch_mtp = cfg.batch_mtp != 0;
    let coupled = match ops.slot_coupled(ctx.slot) {
        Ok(c) => c,
        Err(e) => {
            write_err(&e);
            return -1;
        }
    };
    let t_mtp = t.clamp(0, (pf_n - 1 - p0).max(0));
    let t_pass = if batch_mtp && !coupled {
        t.max(0)
    } else {
        t_mtp
    };
    let mut nxt = vec![0i32; t_pass.max(0) as usize];
    for i in 0..t_mtp {
        // The last cell can reach pf_n only when the segment ends at the request end, where the draft hint is moot.
        nxt[i as usize] = sl.ids.get((p0 + i + 1) as usize).copied().unwrap_or(0) as i32;
    }
    if batch_mtp && t_pass > 0 {
        let mut err = [0u8; 512];
        // why is captured-and-ignored by the C++ closure too; null keeps the forwarder honest.
        let mut why: *const c_char = std::ptr::null();
        let rc = ops.slot_draft_kv(
            ctx.slot,
            r_rows,
            nxt.as_ptr(),
            t_pass,
            p0,
            err.as_mut_ptr().cast(),
            err.len(),
            &mut why,
        );
        if rc < 0 {
            // SAFETY: the forwarder NUL-terminated the buffer (or left it zeroed).
            let msg = std::ffi::CStr::from_ptr(err.as_ptr().cast())
                .to_string_lossy()
                .into_owned();
            write_err(&msg);
            return -1;
        }
        if rc == 0 {
            if let Err(e) = ops.mtp_prefill(ctx.slot, r_rows, &nxt, t_pass, p0) {
                write_err(&e);
                return -1;
            }
        }
    }
    if p0 + t == pf_n {
        let dev = ops.dev();
        if !ops.slot_final_r_capture(ctx.slot, r_rows, dev.r_stride, t - 1) {
            write_err("slot prefill: final R copy failed");
            return -1;
        }
    }
    let done = p0 + t;
    let id_at = |i: i64| -> i32 {
        if i >= 0 {
            sl.ids.get(i as usize).copied().unwrap_or(0) as i32
        } else {
            -1
        }
    };
    ops.slot_ple_prev(
        ctx.slot,
        if done >= 2 { id_at(done - 2) } else { -1 },
        if done >= 1 { id_at(done - 1) } else { -1 },
    );
    ops.slot_progress(ctx.slot, done, done);
    cb_slot_on_chunk(ctx.rt, ctx.slot, done, ms, out_err, err_cap)
}

impl<'a> BatchRuntime<'a> {
    /// Step 2i-b: the native transcription of generate.cpp's slot_prefill_step closure (:17310-17539). Returns
    /// (rc, status, read_at) with the C++ export's exact protocol so the caller's exit handling is unchanged.
    #[allow(clippy::too_many_arguments)]
    unsafe fn slot_prefill_step_native(
        &mut self,
        ops: &'static crate::qwen4exp::batch::BatchOps,
        view: &crate::qwen4exp::batch::BatchView,
        dev: &crate::qwen4exp::batch::BatchDev,
        cfg: &crate::qwen4exp::batch::BatchConfig,
        p_slot: usize,
        at: i64,
        to: i64,
        pcie_frac: f64,
        eff_overlap: c_int,
    ) -> (c_int, c_int, i64) {
        if !view.slot_read_bool_at(p_slot, view.facts().off_prefilling) {
            return (-1, -1, at);
        }
        // The C++ closure's prev_busy exchange + guard store-back (the sp.run branch double-sets inside its own
        // guard - same final state).
        let prev_busy = ops.progress_busy(1);
        let out = self.slot_prefill_step_body(
            ops,
            view,
            dev,
            cfg,
            p_slot,
            at,
            to,
            pcie_frac,
            eff_overlap,
        );
        ops.progress_busy(i32::from(prev_busy));
        out
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn slot_prefill_step_body(
        &mut self,
        ops: &'static crate::qwen4exp::batch::BatchOps,
        view: &crate::qwen4exp::batch::BatchView,
        dev: &crate::qwen4exp::batch::BatchDev,
        cfg: &crate::qwen4exp::batch::BatchConfig,
        p_slot: usize,
        at: i64,
        to: i64,
        pcie_frac: f64,
        eff_overlap: c_int,
    ) -> (c_int, c_int, i64) {
        let slot = p_slot as c_int;
        let rt_raw: *mut BatchRuntime<'_> = self;
        let rt_ptr: *mut c_void = rt_raw.cast();
        let (win_cap, has_uploaded) = match self.slot_pf[p_slot].as_ref() {
            Some(sl) => (sl.req_short_read, sl.uploaded.is_some()),
            None => return (-1, -1, at),
        };
        // Vision mrope preamble (the export no-ops for text-only engines). The BPERR texts differ per branch; the
        // uploaded flag stands in for C++'s pf_imgs.empty() (begin sets both together).
        if !ops.slot_mrope_prepare(slot) {
            let msg = if has_uploaded {
                format!("BPERR {slot} copying slot mrope to bank 0 failed")
            } else {
                format!("BPERR {slot} resetting mrope identity failed")
            };
            println!("{msg}");
            let _ = std::io::stdout().flush();
            return (0, -1, at);
        }
        if ops.cvec_loaded() {
            ops.cvec_set(view.slot_read_bool_at(p_slot, view.facts().off_pf_want_cvec));
        }
        let ids: Vec<i64> = self.slot_pf[p_slot]
            .as_ref()
            .map(|sl| sl.ids.clone())
            .unwrap_or_default();
        let id_at = |i: i64| -> i32 {
            if i >= 0 {
                ids.get(i as usize).copied().unwrap_or(0) as i32
            } else {
                -1
            }
        };
        // use_slot_win: no picture cells in the segment, a real span, within the short-read window cap and no
        // forced re-read. The C++ reads pf_ids[q+t+1] unconditionally (UB on the unreachable pf_n tail); the safe
        // read with a 0 fallback differs there only.
        let has_pic = ops.slot_pic_scan(slot, at, to);
        let use_win = !has_pic
            && to > at
            && (to - at) <= win_cap
            && std::env::var_os("STRATA_CKPT_REREAD").is_none();
        let t_start = Instant::now();
        if use_win {
            let _hs = HsGuard { ops };
            ops.ver_head_sampling(false);
            let _ = ops.set_history(std::ptr::null(), 0);
            ops.apply_pending(false);
            let pool: crate::qwen4exp::batch::PoolMultiFn = Some(std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(*mut c_void, *const f32, *const i32, i64, i64, *mut f32, i64),
            >(dev.win_pool_fn));
            let kvt = cfg.k_verify_max_t_base.max(1) as usize;
            let mut q = at;
            let mut ok = true;
            let mut rerr = String::new();
            while q < to {
                let t = (to - q).min(kvt as i64) as usize;
                let s_arr = vec![slot; t];
                let mut tok = vec![0i32; t];
                let mut pos = vec![0i64; t];
                let mut nxt = vec![0i32; t];
                let mut outw = vec![0i32; t];
                for i in 0..t {
                    tok[i] = ids.get((q + i as i64) as usize).copied().unwrap_or(0) as i32;
                    pos[i] = q + i as i64;
                    nxt[i] = ids.get((q + i as i64 + 1) as usize).copied().unwrap_or(0) as i32;
                }
                ops.slot_win_reset();
                let run_rc =
                    ops.run_slot_rows(&s_arr, &tok, &pos, pool, dev.win_pool_user, &mut outw);
                let mut werr = [0u8; 512];
                let failed = ops.slot_win_failed(&mut werr);
                if run_rc.is_err() || failed {
                    // C++: the latched drive failure's message wins when present.
                    rerr = match (run_rc, failed && werr[0] != 0) {
                        (_, true) => {
                            // SAFETY: slot_win_failed NUL-terminated the buffer when it set a message.
                            std::ffi::CStr::from_ptr(werr.as_ptr().cast())
                                .to_string_lossy()
                                .into_owned()
                        }
                        (Err(e), false) => e,
                        (Ok(()), false) => "batch window failed".to_string(),
                    };
                    ok = false;
                    break;
                }
                if let Err(e) = ops.commit_slots() {
                    rerr = e;
                    ok = false;
                    break;
                }
                // NOTE: no coupled check here - the C++ closure prefills unconditionally under batch_mtp.
                if cfg.batch_mtp != 0 {
                    if let Err(e) = ops.mtp_prefill(slot, ops.final_r(), &nxt, t as i64, q) {
                        rerr = e;
                        ok = false;
                        break;
                    }
                }
                q += t as i64;
                ops.slot_progress(slot, q, q);
                if let Some(slm) = self.slot_pf[p_slot].as_mut() {
                    slm.reached = q;
                    slm.read_at = q;
                }
            }
            if ok && ops.wait_commit().is_err() {
                ok = false;
                rerr = "commit wait failed".to_string();
            }
            let mut stopped = false;
            let mut preempted = false;
            if ok {
                ops.slot_ple_prev(
                    slot,
                    if to >= 2 { id_at(to - 2) } else { -1 },
                    if to >= 1 { id_at(to - 1) } else { -1 },
                );
                let ms = t_start.elapsed().as_secs_f64() * 1000.0;
                let mut cerr = [0u8; 512];
                let rc =
                    cb_slot_on_chunk(rt_ptr, slot, to, ms, cerr.as_mut_ptr().cast(), cerr.len());
                if rc == 0 {
                    stopped = true;
                } else if rc == 2 {
                    preempted = true;
                } else if rc < 0 {
                    // SAFETY: cb_slot_on_chunk NUL-terminated err when it wrote one.
                    ok = false;
                    rerr = if cerr[0] != 0 {
                        std::ffi::CStr::from_ptr(cerr.as_ptr().cast())
                            .to_string_lossy()
                            .into_owned()
                    } else {
                        "slot chunk callback failed".to_string()
                    };
                }
            }
            if stopped {
                return (
                    1,
                    1,
                    self.slot_pf[p_slot]
                        .as_ref()
                        .map(|sl| sl.read_at)
                        .unwrap_or(at),
                );
            }
            if preempted {
                return (
                    1,
                    2,
                    self.slot_pf[p_slot]
                        .as_ref()
                        .map(|sl| sl.read_at)
                        .unwrap_or(at),
                );
            }
            if !ok {
                println!("BPERR {slot} {rerr}");
                let _ = std::io::stdout().flush();
                ops.slot_mark_failed(slot);
                return (0, -1, at);
            }
            return (1, 0, to);
        }
        // The sp.run branch: session switch + hook shim + overlap worker + yield guard all live in the export;
        // the trampoline carries this side's per-chunk work.
        let mut tctx = SlotTrampCtx { rt: rt_ptr, slot };
        let tramp_user = (&mut tctx) as *mut SlotTrampCtx as *mut c_void;
        let mut err_buf = [0u8; 512];
        let mut out_stop: c_int = -1;
        let rc = ops.slot_run_batch(
            slot,
            at,
            to,
            eff_overlap,
            pcie_frac,
            Some(cb_slot_chunk_tramp),
            tramp_user,
            err_buf.as_mut_ptr().cast(),
            err_buf.len(),
            &mut out_stop,
        );
        if rc == -1 {
            return (
                -1,
                -2,
                self.slot_pf[p_slot]
                    .as_ref()
                    .map(|sl| sl.read_at)
                    .unwrap_or(at),
            );
        }
        if rc == 0 {
            // SAFETY: the forwarder NUL-terminated the buffer (or left it zeroed).
            let msg = std::ffi::CStr::from_ptr(err_buf.as_ptr().cast())
                .to_string_lossy()
                .into_owned();
            println!("BPERR {slot} {msg}");
            let _ = std::io::stdout().flush();
            ops.slot_mark_failed(slot);
            return (0, -1, at);
        }
        match out_stop {
            1 => (
                1,
                1,
                self.slot_pf[p_slot]
                    .as_ref()
                    .map(|sl| sl.read_at)
                    .unwrap_or(at),
            ),
            2 => (
                1,
                2,
                self.slot_pf[p_slot]
                    .as_ref()
                    .map(|sl| sl.read_at)
                    .unwrap_or(at),
            ),
            _ => (1, 0, to),
        }
    }
}
unsafe extern "C" fn cb_run_serve_loop(
    user_data: *mut c_void,
    ctx: *mut TkQwen4ExpServeCtx,
) -> c_int {
    let state = &mut *user_data.cast::<Qwen4ExpDriverState>();
    let k = state.kernels;
    let mut cpp_info = TkQwen4ExpServeInfo::default();
    (k.serve_get_info)(ctx, &mut cpp_info);
    // Step 3w: Q4EnginePlan owns static ServeInfo assembly; retain only runtime-computed flags
    // (and probed/clamped values) from C++ until engine construction moves fully into Rust.
    let info = if let Some(ref plan) = state.plan {
        let mut i = plan.serve_info_template(
            cpp_info.use_mtp != 0,
            cpp_info.slot_prefill != 0,
            cpp_info.overlap_active != 0,
        );
        i.spec = cpp_info.spec;
        i.mtp_max_t = cpp_info.mtp_max_t;
        i.pcie_frac = cpp_info.pcie_frac;
        i.prefill_chunk = cpp_info.prefill_chunk;
        i
    } else {
        cpp_info
    };
    let rust_batch_cfg = state.plan.as_ref().and_then(|plan| {
        crate::qwen4exp::batch::shared_ops(k.raw_handle()).map(|ops| {
            let c = ops.config();
            plan.batch_config_template(
                c.k_verify_max_t_base,
                c.k_verify_max_t,
                c.dflash_batch_max_c,
            )
        })
    });
    // S12-v: GENI (--vision) in this loop: optional entries (a library without them keeps refusing GENI here,
    // and generate.cpp only hands --vision engines over with TALUS_FN_RUST_VISION=1)
    let vis = VisionFfi::load();
    let mut vinfo = [0i64; 4];
    let vision = match vis {
        Some(v) => (v.info)(ctx, vinfo.as_mut_ptr()) == 1 && vinfo[0] != 0,
        None => false,
    };
    let mut req_pictures: Option<crate::qwen4exp::vision_req::Pictures> = None;
    // D3b-2: the in-process image encoder (TALUS_VISION_MOCK=<dir> = the test encoder;
    // TALUS_VISION_MM=<mmproj> = the native vision tower compiled into libtalus_kernels.so)
    let mut encoder: Option<Box<dyn crate::qwen4exp::vision::ImageEncoder>> = None;
    // why the encoder is absent, when the absence is a loaded-but-refused native tower
    let mut vision_note: Option<String> = None;
    // pressure-floor bump for the native tower's device bytes (unified memory: they are host pages)
    let mut vision_floor_bump: u64 = 0;
    // the native tower's resident bytes, reported to the row cache for `VROW`
    let mut vision_tower_bytes: u64 = 0;
    if vision {
        if let Some(dir) = std::env::var_os("TALUS_VISION_MOCK") {
            encoder = Some(Box::new(crate::qwen4exp::vision::MockEncoder::new(
                std::path::PathBuf::from(dir),
                vinfo[2],
                std::env::var("TALUS_VISION_MOCK_MAX_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(16384),
            )));
        } else if let Some(mm) = std::env::var_os("TALUS_VISION_MM") {
            match crate::qwen4exp::vision::NativeEncoder::open(
                std::path::Path::new(&mm),
                std::env::var("TALUS_VISION_MAX_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(16384),
            ) {
                Ok(enc) => {
                    vision_tower_bytes = enc.device_bytes();
                    vision_floor_bump = enc.floor_claim();
                    eprintln!(
                        "talus-qwen4exp: native vision tower: width {}, {} MiB on device (pressure floor +{} MiB)",
                        crate::qwen4exp::vision::ImageEncoder::n_embd(&enc),
                        enc.device_bytes() >> 20,
                        vision_floor_bump >> 20
                    );
                    encoder = Some(Box::new(enc));
                }
                Err(e) => {
                    eprintln!("talus-qwen4exp: {e}; pixel requests will say so");
                    vision_note = Some(format!("{e}: pixel requests refused"));
                }
            }
        }
        if let Some(e) = encoder.as_ref() {
            if e.n_embd() != vinfo[2] {
                eprintln!(
                    "talus-qwen4exp: the image encoder's width {} is not the model's {}: pixel requests refused",
                    e.n_embd(),
                    vinfo[2]
                );
                encoder = None;
            }
        }
    }
    let vision_worker = encoder.map(VisionWorker::start);
    let mut vision_rows = crate::qwen4exp::vision::VisionRowCache::new(
        (info.vision_rows_mib.max(0) as usize).saturating_mul(1048576),
    );
    // The tower's residency is a load-time fact; the row cache reports it, and
    // its own footprint, on `VROW` for the server's memory-facing surfaces.
    vision_rows.set_residency(vision_tower_bytes, vision_floor_bump);
    let _ = state.rust_engine.piece1_weights.sync_from_ctx(&k, ctx);
    let _ = state
        .rust_engine
        .piece5_conv_state
        .query_state_sizes(&k, ctx);
    // The server's Serving-pane footprint line: the per-category host bytes this engine holds.
    // Vision already reports on `VROW`; what is not named here (the KV pool, conversation
    // checkpoints) lands in the server's residual "other". Emitted once at setup: the buckets
    // it names are load-time facts, and the row cache keeps itself current on `VROW`.
    {
        let pw = &state.rust_engine.piece1_weights;
        let snap = &pw.snapshot;
        let weights = crate::qwen4exp::weights::hooks::pack_pool_bytes_recorded().saturating_add(
            snap.weights
                .as_ref()
                .map_or(0, |w| w.arena_bytes)
                .saturating_add(snap.native.as_ref().map_or(0, |n| n.bytes))
                .saturating_add(snap.head.as_ref().map_or(0, |h| h.bytes))
                .saturating_add(snap.embed.as_ref().map_or(0, |e| e.bytes)),
        );
        let (df_dev, df_host) = crate::qwen4exp::dflash::dflash_footprint_bytes();
        println!(
            "MEM weights={weights} expert_cache={} mtp={} dflash={}",
            pw.expert_cache.cache_bytes,
            crate::qwen4exp::verify_mtp::mtp_footprint_bytes(),
            df_dev.saturating_add(df_host)
        );
        let _ = std::io::stdout().flush();
    }
    // ---- qwen4exp-p5: the conversation state (checkpoints, parking, SAVE/RESTORE, the batch slots' chains)
    // is Rust-owned (conv_state.rs); mandatory since Cut 2A removed the C++ conversation implementation files.
    if let Err(e) = state.rust_engine.piece5_conv_state.attach_serve(ctx) {
        eprintln!("talus-qwen4exp: fatal: failed to attach Rust conversation state: {e}");
        return 1;
    }

    // with copies on, the verify window is 32  ; widen_verify_for_copy) but the suffix drafter / draft policy keep
    // their release width (the MTP's windows + 2): only copies fill the extra rows
    let copy_on_here = copy_enabled();
    let sfx_spec = if copy_on_here && info.lookup_chain == 0 && info.mtp_max_t >= 2 {
        info.spec.min(info.mtp_max_t + 2)
    } else {
        info.spec
    };
    if state.spec.is_none() {
        state.spec = Some(SpecState::new(
            sfx_spec,
            info.suffix_draft,
            info.lookup_chain,
            info.lookup_chain_min,
            (info.max_context.max(1024) as usize) + 4096,
        ));
    }

    let eos_slice = &info.eos_ids[..info.n_eos.min(16)];
    let chain_fixed = std::env::var_os("STRATA_LOOKUP_CHAIN_FIXED").is_some();
    let mut copy = FnCopy::from_env();
    if copy.is_some() {
        eprintln!(
            "talus copy: long-span copy drafts on (verify window {}, MTP windows {}; TALUS_COPY=0 turns them off)",
            info.spec, info.mtp_max_t
        );
    }

    // #40  ): the shared memory-pressure guard at the common 8 GiB floor; a GEN that arrives while the host is
    // under it fails with `ERR insufficient_memory` and the loop keeps serving (TransientArenas = host-heap trim; the
    // expert cache / checkpoints are not shed here).  Option C: with the native vision tower loaded,
    // its device bytes are host pages on the Halo and its encode needs host working set, so the floor
    // rises by the tower's claim (the MiMo load-time-floor precedent, sized by measurement not guesswork).
    let pressure = talus_mem::pressure::install(
        talus_mem::pressure::PressureConfig::from_env(
            talus_mem::DEFAULT_FLOOR_BYTES as u64 + vision_floor_bump,
        ),
        "talus-qwen4exp",
    );
    if let Some((avail, _)) = pressure.below_hard_exit() {
        pressure.exit_on_pressure(avail);
    }

    let mut slot_pf: Vec<Option<SlotPrefillState>> =
        (0..info.batch.max(0) as usize).map(|_| None).collect();
    let mut pending_vision: Vec<Option<PendingVisionSlot>> =
        (0..info.batch.max(0) as usize).map(|_| None).collect();
    let mut last_active = Instant::now();
    let mut idle_evicted = false;
    loop {
        let req_stop = state.request_stop_fn;
        let any_pf = slot_pf.iter().any(|s| s.is_some());
        let any_vp = pending_vision.iter().any(|s| s.is_some());
        let batch_active = info.batch > 0 && serve_batch_active(&k, ctx);
        let (mut line, frame) = if any_pf || any_vp || batch_active {
            idle_evicted = false;
            match state.stdin_reader.try_next_line_frame(req_stop) {
                None => break,
                Some(None) => {
                    let mut rt = BatchRuntime {
                        k: &k,
                        ctx,
                        info: &info,
                        stdin_reader: &mut state.stdin_reader,
                        request_stop_fn: req_stop,
                        vision_worker: vision_worker.as_ref(),
                        vision_note: vision_note.as_deref(),
                        vision_rows: &mut vision_rows,
                        vinfo,
                        vision,
                        slot_pf: &mut slot_pf,
                        pending_vision: &mut pending_vision,
                        state_sizes: state.rust_engine.piece5_conv_state.state_sizes,
                        batch_cfg: rust_batch_cfg,
                        conv_serve: state.rust_engine.piece5_conv_state.serve.as_deref_mut(),
                        fatal: false,
                    };
                    for b in 0..info.batch.max(0) as usize {
                        if rt.stdin_reader.take_slot_cancel(b) {
                            if rt.pending_vision.get(b).is_some_and(|s| s.is_some()) {
                                if let Some(p) = rt.pending_vision[b].as_mut() {
                                    p.cancelled = true;
                                }
                            } else if rt.slot_pf.get(b).is_some_and(|s| s.is_some()) {
                                rt.cancel_slot_prefill(b, "cancel");
                            } else {
                                serve_batch_stop(rt.k, rt.ctx, b as c_int);
                            }
                        }
                    }
                    rt.poll_vision_done();
                    if rt.any_vision_pending() && !batch_active {
                        // Let queued vision encodes finish on an uncontended GPU before
                        // starting GPU-heavy LLM prefill (prevents ViT/prefill thrashing
                        // during concurrent multi-image arrivals).
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    } else if rt.any_prefilling() {
                        if !rt.step_slot_prefill() {
                            return 1;
                        }
                    } else if batch_active {
                        if crate::qwen4exp::batch::drive_step(k.raw_handle()) < 0 {
                            return 1;
                        }
                    }
                    last_active = Instant::now();
                    continue;
                }
                Some(Some(pair)) => pair,
            }
        } else {
            let timeout_ms = (info.kv_idle_evict_s > 0).then_some(1000u64);
            match state
                .stdin_reader
                .next_line_frame_timed(timeout_ms, req_stop)
            {
                None => break,
                Some(None) => {
                    if info.kv_idle_evict_s > 0
                        && !idle_evicted
                        && last_active.elapsed().as_secs() >= info.kv_idle_evict_s as u64
                    {
                        // Step 2h-b: native idle-evict when up, else the C++ closure (is_quit == 2 ignores the line).
                        let fb = || unsafe { (k.serve_pre_command)(ctx, std::ptr::null(), 2) };
                        let rc = match crate::qwen4exp::batch::shared_ops(k.raw_handle()) {
                            Some(ops) => {
                                match state.rust_engine.piece5_conv_state.serve.as_deref_mut() {
                                    Some(conv) => unsafe {
                                        crate::qwen4exp::command::pre_command(ops, conv, "", 2)
                                    },
                                    None => fb(),
                                }
                            }
                            None => fb(),
                        };
                        if rc < 0 {
                            return 1;
                        }
                        idle_evicted = true;
                    }
                    continue;
                }
                Some(Some(pair)) => pair,
            }
        };
        last_active = Instant::now();
        idle_evicted = false;

        if info.batch > 0 {
            match talus_sched::parse_slot_command(&line) {
                talus_sched::SlotCommand::BStop(Some(b)) => {
                    if pending_vision.get(b).is_some_and(|s| s.is_some()) {
                        if let Some(p) = pending_vision[b].as_mut() {
                            p.cancelled = true;
                        }
                    } else if slot_pf.get(b).is_some_and(|s| s.is_some()) {
                        let mut rt = BatchRuntime {
                            k: &k,
                            ctx,
                            info: &info,
                            stdin_reader: &mut state.stdin_reader,
                            request_stop_fn: req_stop,
                            vision_worker: vision_worker.as_ref(),
                            vision_note: vision_note.as_deref(),
                            vision_rows: &mut vision_rows,
                            vinfo,
                            vision,
                            slot_pf: &mut slot_pf,
                            pending_vision: &mut pending_vision,
                            state_sizes: state.rust_engine.piece5_conv_state.state_sizes,
                            batch_cfg: rust_batch_cfg,
                            conv_serve: state.rust_engine.piece5_conv_state.serve.as_deref_mut(),
                            fatal: false,
                        };
                        rt.cancel_slot_prefill(b, "cancel");
                    } else {
                        serve_batch_stop(&k, ctx, b as c_int);
                    }
                    continue;
                }
                talus_sched::SlotCommand::BStop(None) => continue,
                talus_sched::SlotCommand::BShare(share) => {
                    serve_set_decode_share(&k, ctx, share);
                    continue;
                }
                talus_sched::SlotCommand::BYield => continue,
                talus_sched::SlotCommand::BPrefill(_) => {
                    let mut rt = BatchRuntime {
                        k: &k,
                        ctx,
                        info: &info,
                        stdin_reader: &mut state.stdin_reader,
                        request_stop_fn: req_stop,
                        vision_worker: vision_worker.as_ref(),
                        vision_note: vision_note.as_deref(),
                        vision_rows: &mut vision_rows,
                        vinfo,
                        vision,
                        slot_pf: &mut slot_pf,
                        pending_vision: &mut pending_vision,
                        state_sizes: state.rust_engine.piece5_conv_state.state_sizes,
                        batch_cfg: rust_batch_cfg,
                        conv_serve: state.rust_engine.piece5_conv_state.serve.as_deref_mut(),
                        fatal: false,
                    };
                    rt.start_slot_prefill(&line, frame);
                    continue;
                }
                _ => {}
            }
            while slot_pf.iter().any(|s| s.is_some()) || pending_vision.iter().any(|s| s.is_some())
            {
                let mut rt = BatchRuntime {
                    k: &k,
                    ctx,
                    info: &info,
                    stdin_reader: &mut state.stdin_reader,
                    request_stop_fn: req_stop,
                    vision_worker: vision_worker.as_ref(),
                    vision_note: vision_note.as_deref(),
                    vision_rows: &mut vision_rows,
                    vinfo,
                    vision,
                    slot_pf: &mut slot_pf,
                    pending_vision: &mut pending_vision,
                    state_sizes: state.rust_engine.piece5_conv_state.state_sizes,
                    batch_cfg: rust_batch_cfg,
                    conv_serve: state.rust_engine.piece5_conv_state.serve.as_deref_mut(),
                    fatal: false,
                };
                rt.poll_vision_done();
                if rt.any_prefilling() {
                    if !rt.step_slot_prefill() {
                        return 1;
                    }
                } else if serve_batch_active(&k, ctx) {
                    if crate::qwen4exp::batch::drive_step(k.raw_handle()) < 0 {
                        return 1;
                    }
                } else if rt.any_vision_pending() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }

        let is_quit = line == "QUIT";
        // `VGEOM`: the geometry constants for a server's own predictor, answered before
        // the C++ pre-dispatch because it is a Rust-loop-only command (@raw mode)
        if line == "VGEOM" {
            let reply = match vision_worker.as_ref().and_then(|w| w.geom) {
                Some((align, min_t, max_t)) => format!("VGEOM {align} {min_t} {max_t}"),
                None => "ERR VGEOM: this engine has no native tower".to_string(),
            };
            println!("{reply}");
            let _ = std::io::stdout().flush();
            continue;
        }
        let bgen_admit = if let Some(res) = crate::qwen4exp::cli::parse_bgen_header(&line) {
            match res {
                Ok((slot, max_new, rewritten)) if info.batch > 0 && slot < info.batch as usize => {
                    line = rewritten;
                    Some((slot, max_new))
                }
                _ => {
                    println!(
                        "ERR BGEN: no such free slot (--batch {}) or a bad max_new",
                        info.batch
                    );
                    let _ = std::io::stdout().flush();
                    continue;
                }
            }
        } else {
            None
        };
        let c_line = CString::new(
            line.as_bytes()
                .iter()
                .copied()
                .filter(|&b| b != 0)
                .collect::<Vec<u8>>(),
        )
        .unwrap();
        // Step 2h-b: native pre_command when the forwarders + ConvServe are up, else the C++ closure. The session
        // branch (SAVE/RESTORE) and the evict clear are Rust-owned; no BatchView is needed here. The shed's borrow
        // of serve is not yet live at this point in the loop, so the reborrow below is disjoint.
        let fb =
            || unsafe { (k.serve_pre_command)(ctx, c_line.as_ptr(), if is_quit { 1 } else { 0 }) };
        let pre_rc = match crate::qwen4exp::batch::shared_ops(k.raw_handle()) {
            Some(ops) => match state.rust_engine.piece5_conv_state.serve.as_deref_mut() {
                Some(conv) => unsafe {
                    crate::qwen4exp::command::pre_command(
                        ops,
                        conv,
                        &line,
                        if is_quit { 1 } else { 0 },
                    )
                },
                None => fb(),
            },
            None => fb(),
        };
        if pre_rc < 0 {
            return 1;
        }
        if is_quit {
            break;
        }
        if pre_rc == 0 {
            continue;
        }

        struct AdmitGuard<'a> {
            k: &'a Qwen4ExpKernels,
            ctx: *mut TkQwen4ExpServeCtx,
            armed: bool,
            _p: std::marker::PhantomData<&'a ()>,
        }
        impl Drop for AdmitGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    serve_set_admit(self.k, self.ctx, -1, 0);
                }
            }
        }
        let mut _admit_guard = AdmitGuard {
            k: &k,
            ctx,
            armed: false,
            _p: std::marker::PhantomData,
        };
        if let Some((slot, max_new)) = bgen_admit {
            if !serve_set_admit(&k, ctx, slot as c_int, max_new) {
                println!(
                    "ERR BGEN: no such free slot (--batch {}) or a bad max_new",
                    info.batch
                );
                let _ = std::io::stdout().flush();
                continue;
            }
            _admit_guard.armed = true;
        }

        let _busy = BusyGuard::new(&k, ctx);

        let parsed = match crate::qwen4exp::cli::parse_serve_gen_line_v(
            &line,
            info.pcie_frac,
            info.spec_min_p,
            vision,
        ) {
            Ok(p) => p,
            Err(err_line) => {
                println!("{err_line}");
                let _ = std::io::stdout().flush();
                continue;
            }
        };
        if std::env::var_os("TALUS_FN_VISION_SAY").is_some() && line.starts_with("GENI ") {
            // which branch a GENI line takes is the first question when the pixel form misfires
            eprintln!(
                "talus-qwen4exp: GENI parse: vision={vision} geni={} pixels={} emb={:?} frame={}B",
                parsed.geni,
                parsed.pixels,
                parsed.emb_path,
                frame.as_ref().map_or(0, |f| f.len())
            );
        }

        let mut req_bias: Vec<f32> = Vec::new();
        if let Some(ref btxt) = parsed.bias_text {
            match parse_logit_bias(btxt, info.n_vocab.max(0) as usize) {
                Ok(v) => req_bias = v,
                Err(e) => {
                    println!("ERR logit_bias: {e}");
                    let _ = std::io::stdout().flush();
                    continue;
                }
            }
        }

        // D3b-2: whatever ends this request, device pictures are cleared and buffers freed
        struct PicGuard(Option<crate::qwen4exp::vision::UploadedPictures>);
        impl Drop for PicGuard {
            fn drop(&mut self) {
                crate::qwen4exp::picture::set_device_pictures(None);
                self.0.take();
            }
        }
        let mut _pic_guard = PicGuard(None);
        let mut prepared_vision: Option<PreparedVision> = None;
        if vision {
            let v = vis.expect("vision implies the entries");
            let conv = state.rust_engine.piece5_conv_state.serve.as_deref_mut();
            if let Some(cs) = conv {
                cs.req_imgs.clear();
            }
            req_pictures = None;
            let clear_imgs = || {
                let _ = (v.set_images)(
                    ctx,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                );
            };
            if parsed.geni {
                match prepare_request_vision(
                    &parsed,
                    frame.as_deref(),
                    vision_worker.as_ref(),
                    vision_note.as_deref(),
                    &mut vision_rows,
                    vinfo,
                ) {
                    Ok(prep) => {
                        let (ks, kh): (Vec<i64>, Vec<u64>) =
                            prep.keys.iter().map(|k| (k.start, k.hash)).unzip();
                        let rows_ptr = if parsed.pixels {
                            std::ptr::null()
                        } else {
                            prep.sve_rows.as_ptr()
                        };
                        let rc = (v.set_images)(
                            ctx,
                            prep.mrope.as_ptr(),
                            vinfo[3],
                            rows_ptr,
                            prep.row_of.as_ptr(),
                            prep.row_of.len() as i64,
                            ks.as_ptr(),
                            kh.as_ptr(),
                            ks.len() as i64,
                        );
                        if rc != 1 {
                            clear_imgs();
                            println!("ERR the image position upload failed");
                            let _ = std::io::stdout().flush();
                            continue;
                        }
                        if std::env::var_os("TALUS_FN_P2_SAY").is_some()
                            || std::env::var_os("TALUS_FN_VISION_SAY").is_some()
                        {
                            eprintln!(
                                "talus-qwen4exp: rust serve loop: GENI{}, {} picture(s) prepared",
                                if parsed.pixels { " pixels" } else { "" },
                                prep.keys.len()
                            );
                        }
                        if let Some(cs) = state.rust_engine.piece5_conv_state.serve.as_deref_mut() {
                            cs.req_imgs = prep
                                .keys
                                .iter()
                                .map(|k| crate::qwen4exp::conv_state::ImageKey {
                                    start: k.start,
                                    hash: k.hash,
                                })
                                .collect();
                        }
                        req_pictures = Some(crate::qwen4exp::vision_req::Pictures {
                            rows: Vec::new(),
                            row_of: prep.row_of.clone(),
                            mrope: Vec::new(),
                            keys: prep.keys.clone(),
                        });
                        if parsed.pixels {
                            prepared_vision = Some(prep);
                        }
                    }
                    Err(e) => {
                        clear_imgs();
                        println!("ERR {e}");
                        let _ = std::io::stdout().flush();
                        continue;
                    }
                }
            } else if (v.set_images)(
                ctx,
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
            ) != 1
            {
                println!("ERR the image position upload failed");
                let _ = std::io::stdout().flush();
                continue;
            }
        }

        let n_prompt = parsed.ids.len() as i64;
        if n_prompt + parsed.max_new + 8 > info.max_context {
            println!(
                "ERR prompt ({} tokens) + max_new ({}) exceeds the context ({})",
                n_prompt, parsed.max_new, info.max_context
            );
            let _ = std::io::stdout().flush();
            continue;
        }
        if parsed.ids.iter().any(|&t| t < 0 || t >= info.n_vocab) {
            println!("ERR a token id is outside the vocabulary");
            let _ = std::io::stdout().flush();
            continue;
        }
        // The parked-cache figure moves with every command (park, resume, pressure shed):
        // report it whenever it changed, so the server's footprint bucket tracks live.
        if let Some(conv) = state.rust_engine.piece5_conv_state.serve.as_ref() {
            conv.report_parked();
        }
        // #40: shed rebuildable caches and refuse just this request when the host is under the MemAvailable floor
        let mut shed = Qwen4ExpShed {
            vision_rows: &mut vision_rows,
            conv_serve: state.rust_engine.piece5_conv_state.serve.as_deref_mut(),
            pre_command: k.serve_pre_command,
            ctx,
            allow_cpp_evict: !any_pf && !any_vp && !batch_active,
        };
        if let Err(e) = talus_mem::pressure::admit(&mut shed) {
            println!("{}", talus_mem::pressure::err_line(&e.to_string()));
            let _ = std::io::stdout().flush();
            continue;
        }

        let r0 = Instant::now();
        let sampling = TkQwen4ExpReqSampling {
            temperature: parsed.temperature,
            top_p: parsed.top_p,
            top_k: parsed.top_k,
            min_p: parsed.min_p,
            penalty_last_n: parsed.penalty_last_n,
            penalty_repeat: parsed.penalty_repeat,
            penalty_freq: parsed.penalty_freq,
            penalty_present: parsed.penalty_present,
            seed: parsed.seed,
            pcie_frac: parsed.pcie_frac,
            spec_min_p: parsed.spec_min_p,
            aux_cpus: parsed.aux_cpus,
            ignore_eos: i32::from(parsed.req_ignore_eos),
        };

        let mut resume = 0i64;
        let mut read_from = 0i64;
        let mut resumed_from0 = 0i32;
        let mut reread_to = -1i64;
        let mut pin_at = -1i64;
        let mut resumed_checkpoint = 0i64;

        // Step 2g-b: pure-Rust begin_request via `request.rs` (ConvServe is mandatory since Cut 2A).
        let begin_rc = match (
            crate::qwen4exp::batch::shared_ops(k.raw_handle()),
            unsafe { crate::qwen4exp::batch::BatchView::open(k.raw_handle()) },
            state.rust_engine.piece5_conv_state.serve.as_deref_mut(),
        ) {
            (Some(ops), Ok(Some(view)), Some(conv)) => {
                let dev = unsafe { ops.dev() };
                let cfg = rust_batch_cfg.unwrap_or_else(|| ops.config());
                unsafe {
                    crate::qwen4exp::request::begin_request(
                        ops,
                        &view,
                        &dev,
                        &cfg,
                        conv,
                        i64::from(info.batch),
                        info.prompt_cache_every,
                        &parsed.ids,
                        parsed.req_cache,
                        parsed.req_ckpt != 0,
                        parsed.req_pin,
                        parsed.req_cvec != 0,
                        &sampling,
                        &req_bias,
                        std::ptr::addr_of_mut!(resume),
                        std::ptr::addr_of_mut!(read_from),
                        std::ptr::addr_of_mut!(resumed_from0),
                        std::ptr::addr_of_mut!(reread_to),
                        std::ptr::addr_of_mut!(pin_at),
                        std::ptr::addr_of_mut!(resumed_checkpoint),
                    )
                }
            }
            _ => -1,
        };
        if begin_rc < 0 {
            return 1;
        }
        if begin_rc == 0 {
            continue;
        }

        if let Some(ref prep) = prepared_vision {
            match materialize_request_vision(prep, read_from, -1, vinfo[2]) {
                Ok((up_opt, _, _)) => {
                    if let Some(up) = up_opt {
                        crate::qwen4exp::picture::set_device_pictures(Some(up.device_pictures()));
                        _pic_guard.0 = Some(up);
                    }
                }
                Err(e) => {
                    println!("ERR {e}");
                    let _ = std::io::stdout().flush();
                    return 1;
                }
            }
        }

        let cut_plan = compute_prompt_cuts(
            &parsed.ids,
            resume,
            read_from,
            resumed_from0 != 0,
            reread_to,
            info.prompt_cache,
            info.turn_token,
            info.tail_role_token,
            info.prompt_cache_root,
            parsed.req_ckpt != 0,
            false,
            info.message_checkpoint_env != 0,
            pin_at,
        );

        let mut at = read_from;
        let mut cancelled = false;
        let mut nf_hit = false;
        let mut tail_fused = 0usize;
        let mut prefill_head_done = false;
        let mut prefill_head_tok = 0i32;
        let mut in_pass_ckpt_pending = false;
        let solo_tail_fuse = std::env::var("TALUS_SOLO_TAIL_FUSE").map_or(true, |v| v != "0");
        let prefill_final_head_env =
            std::env::var("TALUS_PREFILL_FINAL_HEAD").map_or(true, |v| v != "0");
        let row_hash = std::env::var_os("TALUS_FN_ROWHASH").is_some();
        let max_fuse = (info.spec.max(info.mtp_max_t).min(8) - 1).max(0) as i64;
        let end_ckpt_planned = prompt_end_checkpoint(
            parsed.ids.len() as i64,
            cut_plan.turn_at,
            cut_plan.root_at,
            cut_plan.message_at,
            pin_at,
            info.prompt_cache,
            parsed.req_ckpt != 0,
            info.short_read,
            resumed_checkpoint,
        );

        for (ci, &to) in cut_plan.cuts.iter().enumerate() {
            if to <= at {
                continue;
            }
            let _ = talus_mem::pressure::check_mid_request(&mut talus_mem::pressure::NoShed);
            // Single-pass prefill + in-pass turn checkpoint + final-row LM head:
            // eliminates the second 40-layer verify pass before token 0 on chat/code/edit/c_warm/pp2k.
            let rem_total = n_prompt - at;
            let remaining_cuts = &cut_plan.cuts[ci..];
            let can_store_in_pass = state.rust_engine.piece5_conv_state.serve.is_some()
                || k.serve_store_prebuilt_checkpoint.is_some();
            let single_pass_cuts_ok = (remaining_cuts.len() == 1
                && remaining_cuts[0] == n_prompt - 1
                && cut_plan.turn_at <= at
                && cut_plan.root_at <= at
                && cut_plan.message_at <= at
                && pin_at <= at)
                || (remaining_cuts.len() == 2
                    && remaining_cuts[0] == cut_plan.turn_at
                    && remaining_cuts[1] == n_prompt - 1
                    && cut_plan.turn_at > at
                    && cut_plan.turn_at < n_prompt
                    && (cut_plan.root_at <= at || cut_plan.root_at == cut_plan.turn_at)
                    && (cut_plan.message_at <= at || cut_plan.message_at == cut_plan.turn_at)
                    && pin_at <= at
                    && can_store_in_pass);
            let take_ops = crate::qwen4exp::batch::shared_ops(k.raw_handle());
            if let Some(ops) = take_ops.filter(|_| {
                prefill_final_head_env
                    && single_pass_cuts_ok
                    && end_ckpt_planned <= 0
                    && parsed.max_new >= 1
                    && !row_hash
                    && rem_total > max_fuse + 1
                    && rem_total > info.short_read
                    && std::env::var_os("STRATA_LOGPOS").is_none()
                    && std::env::var_os("STRATA_CKPT_REREAD").is_none()
                    && std::env::var_os("STRATA_DUMP_FIRST_LOGITS").is_none()
            }) {
                let mut armed_in_pass = false;
                if cut_plan.turn_at > at && cut_plan.turn_at < n_prompt {
                    let sizes_opt =
                        if let Some(cs) = state.rust_engine.piece5_conv_state.serve.as_deref() {
                            cs.in_pass_ckpt_sizes().ok()
                        } else {
                            let sz = state.rust_engine.piece5_conv_state.state_sizes;
                            if sz.gdn_bytes > 0 && sz.qsa_layers > 0 {
                                Some((
                                    sz.gdn_bytes as usize,
                                    sz.ple_bytes as usize,
                                    sz.qsa_layers as usize,
                                    sz.qsa_tail_bytes as usize,
                                    sz.qsa_dead_bytes as usize,
                                    sz.qsa_block_pos_bytes as usize,
                                ))
                            } else {
                                None
                            }
                        };
                    if let Some((gdn_b, ple_b, qsa_l, tail_b, dead_b, bpos_b)) = sizes_opt {
                        armed_in_pass = crate::qwen4exp::prefill::arm_in_pass_ckpt(
                            cut_plan.turn_at,
                            gdn_b,
                            ple_b,
                            qsa_l,
                            tail_b,
                            dead_b,
                            bpos_b,
                        );
                    }
                }
                if !(cut_plan.turn_at > at && cut_plan.turn_at < n_prompt) || armed_in_pass {
                    let mut seg_nf = 0i32;
                    let mut seg_cancel = 0i32;
                    crate::qwen4exp::prefill::set_prefill_final_row(true);
                    crate::qwen4exp::dflash::set_solo_prefill(true);
                    let seg_rc = match crate::qwen4exp::batch::shared_ops(k.raw_handle()) {
                        Some(ops) => {
                            ops.prefill_segment(at, n_prompt, 0, &mut seg_nf, &mut seg_cancel)
                        }
                        None => -1,
                    };
                    crate::qwen4exp::dflash::set_solo_prefill(false);
                    crate::qwen4exp::prefill::set_prefill_final_row(false);
                    if seg_rc < 0 {
                        if armed_in_pass {
                            crate::qwen4exp::prefill::clear_in_pass_ckpt();
                        }
                        return 1;
                    }
                    if seg_nf != 0 {
                        nf_hit = true;
                    }
                    if seg_rc == 0 || seg_cancel != 0 {
                        if armed_in_pass {
                            crate::qwen4exp::prefill::clear_in_pass_ckpt();
                        }
                        cancelled = true;
                        break;
                    }
                    // Single-pass path: emit PP line after the entire segment completes.
                    let ms = r0.elapsed().as_secs_f64() * 1000.0;
                    let done = n_prompt - read_from;
                    let tps = if ms > 0.0 {
                        (done as f64) / (ms / 1000.0)
                    } else {
                        0.0
                    };
                    println!("PP {} {} {:.0} {:.1}", done, n_prompt, ms, tps);
                    let _ = std::io::stdout().flush();
                    in_pass_ckpt_pending = armed_in_pass;
                    let mut head_nf = 0i32;
                    let head_rc = ops.take_prefill_head(&mut prefill_head_tok, &mut head_nf);
                    if head_rc > 0 {
                        if head_nf != 0 {
                            if in_pass_ckpt_pending {
                                crate::qwen4exp::prefill::clear_in_pass_ckpt();
                                in_pass_ckpt_pending = false;
                            }
                            nf_hit = true;
                            cancelled = true;
                        } else {
                            prefill_head_done = true;
                        }
                    }
                    break;
                }
            }
            // generate.cpp windows_ok: picture rows need the batched path
            let has_pic = req_pictures.as_ref().is_some_and(|pc| {
                (at..to).any(|i| pc.row_of.get(i as usize).is_some_and(|&r| r >= 0))
            });
            // Fuse a short final non-checkpoint tail (1..=7 tokens) with the last prompt token into
            // the first decode verify window (`T = rem + 1`) — saves one full verify pass on TTFT.
            let is_last_cut = ci + 1 == cut_plan.cuts.len() && to == n_prompt - 1;
            let is_ckpt_cut = to == cut_plan.turn_at
                || to == cut_plan.root_at
                || to == cut_plan.message_at
                || to == pin_at;
            let rem = to - at;
            if solo_tail_fuse
                && is_last_cut
                && !is_ckpt_cut
                && end_ckpt_planned <= 0
                && !has_pic
                && (1..=max_fuse).contains(&rem)
                && parsed.max_new >= 1
                && !row_hash
                && std::env::var_os("STRATA_LOGPOS").is_none()
                && std::env::var_os("STRATA_CKPT_REREAD").is_none()
            {
                tail_fused = rem as usize;
                break;
            }
            let use_win = if to - at <= info.short_read && !has_pic {
                1
            } else {
                0
            };
            let mut seg_nf = 0i32;
            let mut seg_cancel = 0i32;
            crate::qwen4exp::dflash::set_solo_prefill(true);
            let seg_rc = match crate::qwen4exp::batch::shared_ops(k.raw_handle()) {
                Some(ops) => ops.prefill_segment(at, to, use_win, &mut seg_nf, &mut seg_cancel),
                None => -1,
            };
            crate::qwen4exp::dflash::set_solo_prefill(false);
            if seg_rc < 0 {
                return 1;
            }
            if seg_nf != 0 {
                nf_hit = true;
            }
            if seg_rc == 0 || seg_cancel != 0 {
                cancelled = true;
                break;
            }
            // PP line reports progress relative to where reading started (to - read_from),
            // and the server adds leg.reused to get cumulative progress for TUI/webUI.
            let ms = r0.elapsed().as_secs_f64() * 1000.0;
            let done = to - read_from;
            let tps = if ms > 0.0 {
                (done as f64) / (ms / 1000.0)
            } else {
                0.0
            };
            println!("PP {} {} {:.0} {:.1}", done, n_prompt, ms, tps);
            let _ = std::io::stdout().flush();
            at = to;
            if to == cut_plan.turn_at
                || to == cut_plan.root_at
                || to == cut_plan.message_at
                || to == pin_at
            {
                let as_tail = if to == cut_plan.message_at
                    && to != cut_plan.turn_at
                    && to != cut_plan.root_at
                    && to != pin_at
                {
                    1
                } else {
                    0
                };
                let is_pin = if to == pin_at { 1 } else { 0 };
                if serve_checkpoint_at(
                    &k,
                    ctx,
                    state.rust_engine.piece5_conv_state.serve.as_deref_mut(),
                    &parsed.ids,
                    to,
                    as_tail,
                    is_pin,
                    cut_plan.turn_at,
                ) < 0
                {
                    return 1;
                }
            }
        }

        let exact_solo_hit = !cancelled
            && resume == n_prompt
            && read_from == n_prompt
            && k.serve_exact_end_sample.is_some();

        // talus#60: the prompt end, when no checkpoint of this request is near it (a raw prompt)
        if !cancelled && !exact_solo_hit && !prefill_head_done {
            let end_at = prompt_end_checkpoint(
                parsed.ids.len() as i64,
                cut_plan.turn_at,
                cut_plan.root_at,
                cut_plan.message_at,
                pin_at,
                info.prompt_cache,
                parsed.req_ckpt != 0,
                info.short_read,
                resumed_checkpoint,
            );
            if end_at > 0
                && serve_checkpoint_at(
                    &k,
                    ctx,
                    state.rust_engine.piece5_conv_state.serve.as_deref_mut(),
                    &parsed.ids,
                    end_at,
                    0,
                    0,
                    cut_plan.turn_at,
                ) < 0
            {
                return 1;
            }
        }

        if !exact_solo_hit {
            let pf_rc = match crate::qwen4exp::batch::shared_ops(k.raw_handle()) {
                Some(ops) => {
                    let mut err_buf = [0u8; 512];
                    let rc = ops.prefill_finish_now(&mut err_buf);
                    if rc < 0 {
                        let msg =
                            std::ffi::CStr::from_ptr(err_buf.as_ptr().cast()).to_string_lossy();
                        println!("ERR {msg}");
                        let _ = std::io::stdout().flush();
                    }
                    rc
                }
                None => -1,
            };
            if pf_rc < 0 {
                return 1;
            }
        }

        let prompt_ms = if exact_solo_hit {
            0.0
        } else {
            r0.elapsed().as_secs_f64() * 1000.0
        };
        println!("REUSED {resume}");
        let _ = std::io::stdout().flush();

        let s_cap = info.spec.max(info.mtp_max_t).max(1) as usize;
        let mut drafts = vec![0i32; s_cap];
        let mut dprob = vec![0.0f32; s_cap];
        let mut window = vec![0i32; s_cap];
        let mut outv = vec![0i32; s_cap];
        let mut sbuf = vec![0i32; s_cap];
        let mut cbuf = vec![0i32; s_cap];

        let sfx_on = info.suffix_draft > 0 || info.lookup_chain > 0;
        if let Some(ref mut spec) = state.spec {
            if sfx_on {
                spec.sfx.sync_prefix_i64(&parsed.ids);
            }
        }
        let sampled = parsed.temperature > 0.0;
        if let Some(fc) = copy.as_mut() {
            let ids: Vec<i32> = parsed.ids.iter().map(|&t| t as i32).collect();
            fc.begin(&ids);
        }

        let mut p = n_prompt - 1 - (tail_fused as i64);
        let mut x = parsed.ids[p as usize] as i32;
        let mut first_window = true;
        let mut produced_n = 0i64;
        let mut rounds = 0i64;
        let mut sfx_windows = 0i64;
        let mut sfx_drafts = 0i64;
        let mut sfx_ok = 0i64;
        let mut chain_windows = 0i64;
        let mut chain_drafts = 0i64;
        let mut chain_ok = 0i64;
        let mut draft_offered = 0i64;
        let mut draft_accepted = 0i64;
        let mut dec_windows = 0i64;

        let mut consumed: Vec<i32> =
            Vec::with_capacity((n_prompt + parsed.max_new + info.spec as i64).max(16) as usize);
        for &id in &parsed.ids[..(p as usize)] {
            consumed.push(id as i32);
        }

        let mut finish = if cancelled {
            if nf_hit {
                "nonfinite"
            } else {
                "cancel"
            }
        } else {
            "length"
        };

        let d0 = Instant::now();
        let use_mtp = info.use_mtp != 0;
        let fn_trace = std::env::var_os("TALUS_FN_SPEC_TRACE").is_some();
        let mut fn_tr_line: Option<String> = None;
        let clamp_last = std::env::var("TALUS_FN_CLAMP_LAST").map_or(true, |v| v != "0");
        let mut exact_done = false;

        if exact_solo_hit && parsed.max_new >= 1 {
            let sample_fn = k.serve_exact_end_sample.unwrap();
            let mut first_tok = 0i32;
            let mut mtp_ready = 0i32;
            if sample_fn(ctx, n_prompt, &mut first_tok, &mut mtp_ready) < 0 {
                return 1;
            }
            consumed.push(parsed.ids[(n_prompt - 1) as usize] as i32);
            println!("T {first_tok}");
            let _ = std::io::stdout().flush();
            produced_n = 1;
            rounds = 1;
            if sfx_on {
                if let Some(ref mut spec) = state.spec {
                    spec.sfx.append(first_tok);
                }
            }
            if let Some(fc) = copy.as_mut() {
                fc.cp.push(first_tok);
            }
            let eos = !parsed.req_ignore_eos && eos_slice.contains(&(first_tok as i64));
            if eos {
                finish = "stop";
                exact_done = true;
            } else if produced_n >= parsed.max_new || n_prompt >= info.max_context {
                finish = "length";
                exact_done = true;
            } else {
                let mut step_cap = 0;
                if let Some(fc) = copy.as_mut() {
                    let cap = (info.spec - 1).min((info.max_context - n_prompt) as i32 - 1);
                    if fc.plan_next(cap, sampled, eos_slice) {
                        step_cap = 1;
                    }
                }
                state.rust_engine.piece4_verify_mtp.draft_step_cap = step_cap;
                if state.rust_engine.piece4_verify_mtp.serve_draft_exact_solo(
                    &k,
                    ctx,
                    n_prompt,
                    first_tok,
                    mtp_ready != 0,
                    parsed.spec_min_p,
                    &mut drafts,
                    &mut dprob,
                ) < 0
                {
                    return 1;
                }
                dec_windows += 1;
                p = n_prompt;
                x = first_tok;
                first_window = false;
            }
        } else if prefill_head_done && !cancelled && parsed.max_new >= 1 {
            let first_tok = prefill_head_tok;
            consumed.push(parsed.ids[(n_prompt - 1) as usize] as i32);
            println!("T {first_tok}");
            let _ = std::io::stdout().flush();
            if in_pass_ckpt_pending {
                in_pass_ckpt_pending = false;
                let store_res = crate::qwen4exp::prefill::consume_in_pass_ckpt(
                    |ck_pos, gdn, ple, tails, dead, bpos| -> i32 {
                        if let Some(cs) = state.rust_engine.piece5_conv_state.serve.as_deref_mut() {
                            let ck = crate::qwen4exp::conv_state::Checkpoint {
                                gdn: gdn.to_vec(),
                                ple: ple.to_vec(),
                                tails: tails.to_vec(),
                                dead: dead.to_vec(),
                                block_pos: bpos.to_vec(),
                                ..Default::default()
                            };
                            if cs
                                .store_prebuilt_checkpoint(&parsed.ids, ck_pos, false, ck)
                                .is_err()
                            {
                                -1
                            } else {
                                1
                            }
                        } else if let Some(store_fn) = k.serve_store_prebuilt_checkpoint {
                            store_fn(
                                ctx,
                                ck_pos,
                                0,
                                gdn.as_ptr(),
                                gdn.len(),
                                ple.as_ptr(),
                                ple.len(),
                                tails.as_ptr(),
                                tails.len(),
                                dead.as_ptr(),
                                dead.len(),
                                bpos.as_ptr(),
                                bpos.len(),
                            )
                        } else {
                            1
                        }
                    },
                );
                if store_res.is_some_and(|rc| rc < 0) {
                    return 1;
                }
            }
            produced_n = 1;
            rounds = 1;
            if sfx_on {
                if let Some(ref mut spec) = state.spec {
                    spec.sfx.append(first_tok);
                }
            }
            if let Some(fc) = copy.as_mut() {
                fc.cp.push(first_tok);
            }
            let eos = !parsed.req_ignore_eos && eos_slice.contains(&(first_tok as i64));
            if eos {
                finish = "stop";
                exact_done = true;
            } else if produced_n >= parsed.max_new || n_prompt >= info.max_context {
                finish = "length";
                exact_done = true;
            } else {
                let mut step_cap = 0;
                if let Some(fc) = copy.as_mut() {
                    let cap = (info.spec - 1).min((info.max_context - n_prompt) as i32 - 1);
                    if fc.plan_next(cap, sampled, eos_slice) {
                        step_cap = 1;
                    }
                }
                state.rust_engine.piece4_verify_mtp.draft_step_cap = step_cap;
                if state
                    .rust_engine
                    .piece4_verify_mtp
                    .serve_draft_after_prefill_head(
                        &k,
                        ctx,
                        n_prompt,
                        first_tok,
                        parsed.spec_min_p,
                        &mut drafts,
                        &mut dprob,
                    )
                    < 0
                {
                    return 1;
                }
                if parsed.req_ckpt != 0 && req_pictures.is_none() {
                    if let Some(save_fn) = k.serve_exact_end_save {
                        let first_tok_greedy = i32::from(
                            !sampled && req_bias.is_empty() && parsed.penalty_last_n == 0,
                        );
                        let used_df = crate::qwen4exp::dflash::last_round_was_dflash();
                        let saved = save_fn(
                            ctx,
                            0,
                            n_prompt,
                            first_tok,
                            first_tok_greedy,
                            i32::from(!used_df),
                        );
                        if saved > 0 && used_df {
                            crate::qwen4exp::dflash::exact_ring_save(n_prompt);
                        }
                    }
                }
                dec_windows += 1;
                p = n_prompt;
                x = first_tok;
                first_window = false;
            }
        }
        if in_pass_ckpt_pending {
            crate::qwen4exp::prefill::clear_in_pass_ckpt();
        }

        while !cancelled && !exact_done && produced_n < parsed.max_new {
            let fused_first = first_window && tail_fused > 0;
            let eff_mtp_max_t = if use_mtp && crate::qwen4exp::dflash::last_round_was_dflash() {
                info.mtp_max_t
                    .max(1 + crate::qwen4exp::dflash::solo_max_drafts())
                    .min(info.spec)
            } else {
                info.mtp_max_t
            };
            let initial_t = if use_mtp { eff_mtp_max_t } else { 1 };
            // a copy decided at the end of the last window fills this one
            let copy_next = if fused_first {
                None
            } else {
                copy.as_mut().and_then(|fc| fc.next.take().map(|m| (m, fc)))
            };
            let (mut t, mut t_mtp, from_sfx, sfx_match, mut chain_n, mut cm) = if fused_first {
                ((tail_fused + 1) as i32, 1, false, 0, 0, 0)
            } else if let Some((m, fc)) = copy_next {
                let n = fc.next_toks.len().min(sbuf.len());
                sbuf[..n].copy_from_slice(&fc.next_toks[..n]);
                fc.cur = Some((m, n, false));
                let t = 1 + n as i32;
                (t, t, true, m.len as i32, 0, 0)
            } else if let Some(ref mut spec) = state.spec {
                let room = (info.max_context - p).min(info.spec as i64) as i32;
                plan_window_rust(
                    spec,
                    first_window,
                    use_mtp,
                    initial_t,
                    eff_mtp_max_t,
                    sfx_spec,
                    room,
                    info.lookup_chain > 0,
                    parsed.spec_min_p,
                    chain_fixed,
                    &drafts,
                    &dprob,
                    &mut sbuf,
                    &mut cbuf,
                    p,
                )
            } else {
                (1, 1, false, 0, 0, 0)
            };
            // or a copy extends the MTP's drafts in this window
            if let Some(fc) = copy.as_mut() {
                if use_mtp && !first_window && !from_sfx && chain_n == 0 && t >= 2 {
                    let room_c = (info.max_context - p) as i32 - t;
                    let cap = (info.spec - t).min(room_c);
                    let n = fc.chain_after(
                        &drafts[..(t - 1) as usize],
                        cap,
                        sampled,
                        eos_slice,
                        &mut cbuf,
                    );
                    if n > 0 {
                        chain_n = n;
                        cm = fc.cur.map_or(0, |c| c.0.len as i32);
                        t += n;
                    }
                }
            }
            // the last window stops at max_new. Rows past it would enter `consumed` and the recurrent
            // state without being emitted, so the live session stops being a prefix of the follow-up prompt.
            let remaining = (parsed.max_new - produced_n).min(i32::MAX as i64) as i32;
            if !fused_first && clamp_last && t > remaining {
                t = remaining;
                t_mtp = t_mtp.min(t);
                chain_n = t - t_mtp;
                if let Some(fc) = copy.as_mut() {
                    if let Some(c) = fc.cur.as_mut() {
                        c.1 = c.1.min(if c.2 { chain_n } else { t - 1 } as usize);
                    }
                }
            }
            let copy_round = copy.as_ref().is_some_and(|fc| fc.cur.is_some());
            let copy_kind = if !copy_round {
                0
            } else if from_sfx {
                1
            } else {
                2
            };

            let timed_round = !first_window;
            let round0 = Instant::now();
            if p + (t as i64) > info.max_context {
                break;
            }
            if fused_first {
                for i in 0..=(tail_fused) {
                    window[i] = parsed.ids[(p as usize) + i] as i32;
                }
            } else {
                window[0] = x;
                for i in 1..(t_mtp as usize) {
                    window[i] = if from_sfx { sbuf[i - 1] } else { drafts[i - 1] };
                }
                for i in 0..(chain_n as usize) {
                    window[(t_mtp as usize) + i] = cbuf[i];
                }
            }

            let tr_v0 = Instant::now();
            if state.rust_engine.piece4_verify_mtp.serve_verify(
                &k, ctx, t, t_mtp, from_sfx, p, &window, &consumed, &mut outv,
            ) < 0
            // qwen4exp-p4 hook
            {
                return 1;
            }

            if first_window {
                // ---- qwen4exp-p5: STRATA_DUMP_FIRST_LOGITS (kld_flags.rs) ----
                let n_vocab = info.n_vocab.max(0) as usize;
                let logit_row = if fused_first { tail_fused as i32 } else { 0 };
                let re = &mut state.rust_engine;
                re.piece6_kld_flags
                    .first_logits
                    .write(true, n_vocab, |row| {
                        re.piece4_verify_mtp
                            .serve_copy_logits(&k, ctx, logit_row, row)
                            != 0
                    });
            }

            let tr_vms = tr_v0.elapsed().as_secs_f64() * 1000.0;
            let mut a = 0i32;
            if fused_first {
                a = tail_fused as i32;
                let first_tok = outv[tail_fused];
                for i in 0..tail_fused {
                    outv[i] = parsed.ids[(p as usize) + 1 + i] as i32;
                }
                outv[tail_fused] = first_tok;
            } else {
                while a < t - 1 && window[(a + 1) as usize] == outv[a as usize] {
                    a += 1;
                }
            }
            // TALUS_FN_ROWHASH=1 prints an FNV-1a hash of each accepted row's logits by decode position,
            // so two arms can compare logits bitwise. Test only.
            if row_hash {
                let mut row = vec![0f32; info.n_vocab.max(0) as usize];
                for i in 0..=a {
                    let ok = state
                        .rust_engine
                        .piece4_verify_mtp
                        .serve_copy_logits(&k, ctx, i, &mut row)
                        != 0;
                    let mut h = 0xcbf29ce484222325u64;
                    for v in &row {
                        h = (h ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3);
                    }
                    eprintln!(
                        "talus fnrow: pos {} t {t} row {i} ok {ok} hash {h:016x}",
                        produced_n + i64::from(i)
                    );
                }
            }
            // TALUS_FN_SPEC_TRACE=1 prints one `fntr` line per window to stderr (rows t, MTP rows t_mtp,
            // suffix / copy flags, accepted a, position, verify / draft / round ms, the MTP drafts' probabilities and
            // whether each MTP draft matched the target's pick: m = matched up to the window's rows, x = past them)
            if fn_trace {
                let nd = (info.mtp_max_t - 1).max(0) as usize;
                let mut line = format!(
                    "fntr t {t} tm {t_mtp} sfx {} ch {chain_n} cp {} a {a} p {p} s {} vms {tr_vms:.3}",
                    u8::from(from_sfx),
                    u8::from(copy_round),
                    u8::from(sampled)
                );
                line.push_str(" dp");
                for q in dprob.iter().take(nd) {
                    line.push_str(&format!(" {q:.4}"));
                }
                // the MTP drafts' match pattern against this window's picks (valid up to the first mismatch only:
                // later picks condition on an accepted prefix), for the replay of longer windows from short ones
                line.push_str(" mm ");
                for i in 0..nd {
                    let c = if i + 1 < t_mtp as usize && !from_sfx {
                        if window[i + 1] == outv[i] {
                            'm'
                        } else {
                            'r'
                        }
                    } else {
                        '.'
                    };
                    line.push(c);
                }
                fn_tr_line = Some(line);
            }
            if from_sfx {
                sfx_windows += 1;
                sfx_drafts += (t - 1) as i64;
                sfx_ok += a as i64;
            }
            if chain_n > 0 {
                chain_windows += 1;
                chain_drafts += chain_n as i64;
                chain_ok += (a - (t_mtp - 1)).max(0) as i64;
            }
            if let Some(fc) = copy.as_mut() {
                fc.observe(a, t_mtp);
            }

            let mut win_nf = 0i32;
            let commit_rc = state.rust_engine.piece4_verify_mtp.serve_commit(
                &k,
                ctx,
                a + 1,
                rounds,
                first_window,
                &mut win_nf,
            ); // qwen4exp-p4 hook
            if commit_rc < 0 {
                return 1;
            }
            if win_nf != 0 || commit_rc == 0 {
                nf_hit = true;
                finish = "nonfinite";
                break;
            }

            for i in 0..=(a as usize) {
                consumed.push(window[i]);
            }
            if !fused_first {
                draft_offered += (t - 1) as i64;
                draft_accepted += a as i64;
            }
            let was_first_window = first_window;
            first_window = false;

            let emit_from = if fused_first { tail_fused } else { 0 };
            let mut eos = false;
            for i in emit_from..=(a as usize) {
                if produced_n >= parsed.max_new || eos {
                    break;
                }
                let tok = outv[i];
                println!("T {tok}");
                produced_n += 1;
                if sfx_on {
                    if let Some(ref mut spec) = state.spec {
                        spec.sfx.append(tok);
                    }
                }
                if let Some(fc) = copy.as_mut() {
                    fc.cp.push(tok);
                }
                if !parsed.req_ignore_eos && eos_slice.contains(&(tok as i64)) {
                    eos = true;
                }
            }
            let _ = std::io::stdout().flush();
            rounds += 1;

            let need_draft = if !eos && produced_n < parsed.max_new {
                1
            } else {
                0
            };
            // decide the next window's copy now; with one, the MTP only catches up (and makes one draft)
            let mut step_cap = 0;
            if let Some(fc) = copy.as_mut() {
                let p_next = p + (a + 1) as i64;
                let cap = (info.spec - 1).min((info.max_context - p_next) as i32 - 1);
                if need_draft != 0 && fc.plan_next(cap, sampled, eos_slice) {
                    step_cap = 1;
                }
            }
            state.rust_engine.piece4_verify_mtp.draft_step_cap = step_cap;
            if state.rust_engine.piece4_verify_mtp.serve_draft(
                &k,
                ctx,
                t,
                a,
                p,
                need_draft != 0,
                parsed.spec_min_p,
                &outv,
                &consumed,
                &mut drafts,
                &mut dprob,
            ) < 0
            // qwen4exp-p4 hook
            {
                return 1;
            }
            if was_first_window
                && !exact_solo_hit
                && !eos
                && need_draft != 0
                && parsed.req_ckpt != 0
                && !nf_hit
                && req_pictures.is_none()
                && !row_hash
                && std::env::var_os("STRATA_DUMP_FIRST_LOGITS").is_none()
            {
                if let Some(save_fn) = k.serve_exact_end_save {
                    let logit_row = if fused_first { tail_fused as i32 } else { 0 };
                    let first_tok_greedy =
                        i32::from(!sampled && req_bias.is_empty() && parsed.penalty_last_n == 0);
                    let used_df = crate::qwen4exp::dflash::last_round_was_dflash();
                    let saved = save_fn(
                        ctx,
                        logit_row,
                        n_prompt,
                        outv[emit_from],
                        first_tok_greedy,
                        i32::from(!used_df),
                    );
                    if saved > 0 && used_df {
                        crate::qwen4exp::dflash::exact_ring_save(n_prompt);
                    }
                }
            }
            dec_windows += 1;

            let round_ms = round0.elapsed().as_secs_f64() * 1000.0;
            if let Some(line) = fn_tr_line.take() {
                eprintln!(
                    "{line} dms {:.3} rms {round_ms:.3} first {}",
                    tr_v0.elapsed().as_secs_f64() * 1000.0 - tr_vms,
                    u8::from(!timed_round)
                );
            }
            if let Some(fc) = copy.as_mut() {
                if timed_round && !eos {
                    fc.time_round(copy_kind, t, round_ms);
                }
            }
            if timed_round && !eos && !copy_round {
                if let Some(ref mut spec) = state.spec {
                    if chain_n == 0 {
                        spec.policy.observe(from_sfx, t, a, sfx_match, round_ms);
                    } else {
                        spec.policy.observe_chain(t_mtp, chain_n, a, cm, round_ms);
                    }
                }
            }

            if eos {
                finish = "stop";
                break;
            }
            if state.stdin_reader.is_stopped() {
                finish = "cancel";
                break;
            }
            x = outv[a as usize];
            p += (a + 1) as i64;
        }

        let decode_ms = d0.elapsed().as_secs_f64() * 1000.0;
        if let Some(fc) = copy.as_mut() {
            fc.report();
        }
        if std::env::var_os("TALUS_FN_WARM_TRACE").is_some() {
            eprintln!(
                "talus fnwarm: end n_prompt {n_prompt} produced {produced_n} consumed {} (no-overshoot value {}) windows {dec_windows} finish {finish}",
                consumed.len(),
                n_prompt - 1 + produced_n
            );
        }
        let finish_rc = match crate::qwen4exp::batch::shared_ops(k.raw_handle()) {
            Some(ops) => match unsafe { crate::qwen4exp::batch::BatchView::open(k.raw_handle()) } {
                Ok(Some(view)) => match state.rust_engine.piece5_conv_state.serve.as_deref_mut() {
                    Some(conv) => {
                        let cfg = rust_batch_cfg.unwrap_or_else(|| ops.config());
                        unsafe {
                            crate::qwen4exp::request::finish_request(
                                ops,
                                &view,
                                &cfg,
                                conv,
                                &parsed.ids,
                                cancelled,
                                nf_hit,
                                parsed.req_ckpt != 0,
                                produced_n,
                                n_prompt,
                                resume,
                                prompt_ms,
                                decode_ms,
                                finish,
                                draft_accepted,
                                draft_offered,
                                sfx_windows,
                                sfx_ok,
                                sfx_drafts,
                                chain_windows,
                                chain_ok,
                                chain_drafts,
                                dec_windows,
                                &consumed,
                                !cancelled && !nf_hit,
                                at,
                                info.lookup_chain,
                            )
                        }
                    }
                    None => -1,
                },
                _ => -1,
            },
            None => -1,
        };
        if finish_rc < 0 {
            return 1;
        }
        _admit_guard.armed = false;
    }

    if let Some(ops) = crate::qwen4exp::batch::shared_ops(k.raw_handle()) {
        ops.save_profile(c"exit");
    }
    0
}

unsafe extern "C" fn cb_run_generate_loop(
    user_data: *mut c_void,
    ctx: *mut TkQwen4ExpGenCtx,
) -> c_int {
    let state = &mut *user_data.cast::<Qwen4ExpDriverState>();
    let k = state.kernels;
    let info = match state.plan.as_ref() {
        Some(plan) => plan.gen_info_template(),
        None => {
            let mut cpp_info = TkQwen4ExpGenInfo::default();
            (k.gen_get_info)(ctx, &mut cpp_info);
            cpp_info
        }
    };

    let prompt_slice: &[i64] = if info.prompt_tokens.is_null() || info.n_prompt == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(info.prompt_tokens, info.n_prompt)
    };
    let n_prompt = prompt_slice.len() as i64;
    let eos_slice = &info.eos_ids[..info.n_eos.min(16)];

    let mut pos_start = 0i64;
    let mut tok = if !prompt_slice.is_empty() {
        prompt_slice[0]
    } else {
        0
    };
    let mut prefill_ms = 0.0f64;
    let mut total_ms = 0.0f64;
    let mut ttft_ms = 0.0f64;

    // ---- qwen4exp-p5: --dump-logits / --kld-in are owned by kld_flags.rs ----
    let p5k = P5Kernels::resolve().ok();
    if let Err(e) = state.rust_engine.piece6_kld_flags.gen_begin(
        p5k.as_ref(),
        ctx,
        info.n_vocab,
        n_prompt,
        info.max_new,
    ) {
        eprintln!("{e}");
        return 1;
    }

    if (k.gen_prefill_batched)(ctx, &mut pos_start, &mut tok, &mut prefill_ms) < 0 {
        return 1;
    }

    let mut produced: Vec<i64> = Vec::with_capacity(info.max_new.max(0) as usize);
    let mut spec_pos = 0i64;
    let mut pos = pos_start;

    loop {
        if info.native_pack != 0 {
            spec_pos = pos;
            break;
        }
        if pos >= info.max_context {
            eprintln!("talus generate: ran out of context at position {pos}");
            return 2;
        }
        let mut next = 0i32;
        let mut step_ms = 0.0f64;
        if (k.gen_step_token)(ctx, pos, tok, &mut next, &mut step_ms, &mut ttft_ms) < 0 {
            return 1;
        }
        // ---- qwen4exp-p5 ----
        if let Err(e) = state
            .rust_engine
            .piece6_kld_flags
            .gen_after_step(p5k.as_ref(), ctx, pos)
        {
            eprintln!("{e}");
            return 1;
        }
        if pos >= n_prompt - 1 {
            total_ms += step_ms;
            produced.push(next as i64);
        } else {
            prefill_ms += step_ms;
        }
        if (produced.len() as i64) >= info.max_new {
            break;
        }
        if info.stop_eos != 0 && pos >= n_prompt - 1 && eos_slice.contains(&(next as i64)) {
            break;
        }
        tok = if pos + 1 < n_prompt {
            prompt_slice[(pos + 1) as usize]
        } else {
            next as i64
        };
        if info.spec > 0 && pos >= n_prompt - 1 {
            spec_pos = pos + 1;
            break;
        }
        pos += 1;
    }

    let ended =
        info.stop_eos != 0 && !produced.is_empty() && eos_slice.contains(produced.last().unwrap());

    if spec_pos > 0 && (produced.len() as i64) < info.max_new && !ended {
        let s_cap = info.spec.max(1) as usize;
        let mut drafts = vec![0i32; s_cap];
        let mut dprob = vec![1.0f32; s_cap];
        let mut window = vec![0i32; s_cap];
        let mut outv = vec![0i32; s_cap];
        let mut sbuf = vec![0i32; s_cap];
        let mut cbuf = vec![0i32; s_cap];
        let mut window_hist = vec![0i64; s_cap + 1];
        let mut accepted_hist = vec![0i64; s_cap];

        let mut first_window_i = 0i32;
        let mut max_new = info.max_new;
        let mut p = spec_pos;
        let mut x = tok as i32;

        let init_rc = (k.gen_spec_init)(
            ctx,
            spec_pos,
            x,
            &mut first_window_i,
            &mut max_new,
            drafts.as_mut_ptr(),
            dprob.as_mut_ptr(),
        );
        if init_rc == -2 {
            return 2;
        }
        if init_rc < 0 {
            return 1;
        }
        let mut first_window = first_window_i != 0;

        let mut spec_state = SpecState::new(
            info.spec,
            info.suffix_draft,
            info.lookup_chain,
            info.lookup_chain_min,
            (info.max_context.max(1024) as usize) + 4096,
        );
        let sfx_on = info.suffix_draft > 0 || info.lookup_chain > 0;
        if sfx_on {
            spec_state.sfx.reset();
            for &id in prompt_slice {
                spec_state.sfx.append(id as i32);
            }
            for &id in &produced {
                spec_state.sfx.append(id as i32);
            }
        }

        let use_mtp = info.use_mtp != 0;
        let s_mtp = info.mtp_max_t;
        let chain_fixed = std::env::var_os("STRATA_LOOKUP_CHAIN_FIXED").is_some();

        let mut rounds = 0i64;
        let mut drafts_total = 0i64;
        let mut drafts_ok = 0i64;
        let mut corrupt_counter = 0i64;
        let mut sfx_windows = 0i64;
        let mut sfx_drafts = 0i64;
        let mut sfx_ok = 0i64;
        let mut chain_windows = 0i64;
        let mut chain_drafts = 0i64;
        let mut chain_ok = 0i64;

        while (produced.len() as i64) < max_new {
            let t0 = Instant::now();
            let eff_s_mtp = if use_mtp && crate::qwen4exp::dflash::last_round_was_dflash() {
                s_mtp
                    .max(1 + crate::qwen4exp::dflash::solo_max_drafts())
                    .min(info.spec)
            } else {
                s_mtp
            };
            let room = (info.max_context - p).min(info.spec as i64) as i32;
            let (t, t_mtp, from_sfx, sfx_match, chain_n, cm) = plan_window_rust(
                &mut spec_state,
                first_window,
                use_mtp,
                eff_s_mtp,
                eff_s_mtp,
                info.spec,
                room,
                info.lookup_chain > 0 && use_mtp,
                info.spec_min_p,
                chain_fixed,
                &drafts,
                &dprob,
                &mut sbuf,
                &mut cbuf,
                p,
            );

            let timed_round = !first_window;
            window_hist[t as usize] += 1;
            if p + (t as i64) > info.max_context {
                eprintln!("talus generate: ran out of context at position {p}");
                return 2;
            }
            window[0] = x;
            for i in 1..(t as usize) {
                let mut d = if from_sfx {
                    sbuf[i - 1]
                } else if use_mtp {
                    drafts[i - 1]
                } else {
                    0
                };
                if (i as i32) >= t_mtp {
                    d = cbuf[i - (t_mtp as usize)];
                }
                if info.spec_corrupt > 0 {
                    corrupt_counter += 1;
                    if corrupt_counter % (info.spec_corrupt as i64) == 0 {
                        d = (d + 1) % (info.n_vocab as i32);
                    }
                }
                window[i] = d;
            }

            if state
                .rust_engine
                .piece4_verify_mtp
                .gen_verify(&k, ctx, t, t_mtp, from_sfx, p, &window, &mut outv)
                < 0
            // qwen4exp-p4 hook
            {
                return 1;
            }

            let mut a = 0i32;
            while a < t - 1 && window[(a + 1) as usize] == outv[a as usize] {
                a += 1;
            }
            if first_window {
                first_window = false;
                // ---- qwen4exp-p5: STRATA_DUMP_FIRST_LOGITS (kld_flags.rs) ----
                let n_vocab = info.n_vocab.max(0) as usize;
                let re = &mut state.rust_engine;
                re.piece6_kld_flags
                    .first_logits
                    .write(false, n_vocab, |row| {
                        re.piece4_verify_mtp.gen_copy_logits(&k, ctx, 0, row) != 0
                    });
            }

            if state
                .rust_engine
                .piece4_verify_mtp
                .gen_commit(&k, ctx, a + 1, rounds)
                < 0
            {
                // qwen4exp-p4 hook
                return 1;
            }
            rounds += 1;
            drafts_total += (t - 1) as i64;
            drafts_ok += a as i64;
            accepted_hist[a as usize] += 1;
            if from_sfx {
                sfx_windows += 1;
                sfx_drafts += (t - 1) as i64;
                sfx_ok += a as i64;
            }
            if chain_n > 0 {
                chain_windows += 1;
                chain_drafts += chain_n as i64;
                chain_ok += (a - (t_mtp - 1)).max(0) as i64;
            }

            let mut eos = false;
            for i in 0..=(a as usize) {
                if (produced.len() as i64) >= max_new || eos {
                    break;
                }
                let tok_out = outv[i];
                produced.push(tok_out as i64);
                if sfx_on {
                    spec_state.sfx.append(tok_out);
                }
                if info.stop_eos != 0 && eos_slice.contains(&(tok_out as i64)) {
                    eos = true;
                }
            }
            if eos {
                if state.rust_engine.piece4_verify_mtp.gen_join_adapt(&k, ctx) < 0 {
                    // qwen4exp-p4 hook
                    return 1;
                }
                total_ms += t0.elapsed().as_secs_f64() * 1000.0;
                break;
            }

            let need_draft = if (produced.len() as i64) < max_new {
                1
            } else {
                0
            };
            if state.rust_engine.piece4_verify_mtp.gen_draft(
                &k,
                ctx,
                t,
                a,
                p,
                need_draft != 0,
                info.spec_min_p,
                &outv,
                &mut drafts,
                &mut dprob,
            ) < 0
            // qwen4exp-p4 hook
            {
                return 1;
            }
            x = outv[a as usize];
            p += (a + 1) as i64;
            let round_ms = t0.elapsed().as_secs_f64() * 1000.0;
            total_ms += round_ms;
            if timed_round {
                if chain_n == 0 {
                    spec_state
                        .policy
                        .observe(from_sfx, t, a, sfx_match, round_ms);
                } else {
                    spec_state
                        .policy
                        .observe_chain(t_mtp, chain_n, a, cm, round_ms);
                }
            }
            if rounds % 64 == 0 {
                eprintln!(
                    "talus generate: position {}, {} tokens, {} rounds",
                    p,
                    produced.len(),
                    rounds
                );
            }
        }

        crate::qwen4exp::dflash::log_burst_stats();
        if (k.gen_spec_finish)(
            ctx,
            rounds,
            drafts_ok,
            drafts_total,
            sfx_windows,
            sfx_ok,
            sfx_drafts,
            chain_windows,
            chain_ok,
            chain_drafts,
            window_hist.as_ptr(),
            window_hist.len(),
            accepted_hist.as_ptr(),
            accepted_hist.len(),
        ) < 0
        {
            return 1;
        }
    }

    // ---- qwen4exp-p5 ----
    if let Err(e) = state.rust_engine.piece6_kld_flags.gen_finish() {
        eprintln!("{e}");
        return 1;
    }
    if (k.gen_finish)(
        ctx,
        produced.as_ptr(),
        produced.len(),
        total_ms,
        prefill_ms,
        ttft_ms,
    ) < 0
    {
        return 1;
    }
    state.rust_engine.piece6_kld_flags.gen_report();
    0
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
    crate::qwen4exp::conv_memory_hook::set_memory_limit_bytes(prepared_plan.memory_limit_bytes);
    let mut sizes = crate::qwen4exp::runtime::StandaloneSpecSizes::default();
    if prepared_plan.opts.expert_cache > 0 {
        sizes.expert_cache_slots = i64::from(prepared_plan.opts.expert_cache);
    }
    let avail = crate::qwen4exp::weights::sys::available_memory_bytes()
        .map(|(a, _)| a)
        .unwrap_or(u64::MAX);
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
            let want_all_res = std::env::var("TALUS_FN_STANDALONE_ALL_RES").ok().as_deref()
                == Some("1")
                || (std::env::var("TALUS_FN_STANDALONE_ALL_RES").ok().as_deref() != Some("0")
                    && i64::from(rt.plan.opts.expert_cache) >= total_experts
                    && total_experts > 0);
            if want_all_res {
                match rt.populate_expert_cache_all() {
                    Ok(filled) => {
                        eprintln!(
                            "talus-qwen4exp: standalone populated {filled} expert cache slots"
                        );
                    }
                    Err(e) => {
                        eprintln!(
                            "talus-qwen4exp: standalone populate_expert_cache_all failed: {e}"
                        );
                        return 1;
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
mod rd_draft_tests {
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

    #[test]
    fn rows_past_mid_need_a_whole_wide_window_first() {
        let Some(mut fc) = FnCopy::from_env() else {
            return;
        };
        fc.ramp = true;
        fc.wide_q = 0.9;
        let m = CopyMatch {
            start: 0,
            len: 60,
            resumed: false,
        };
        // fresh: at most mid_rows, also behind MTP rows
        assert_eq!(fc.wide_cap(&m, 31, 1), fc.mid_rows - 1);
        assert_eq!(fc.wide_cap(&m, 31, 6), fc.mid_rows - 6);
        // a whole mid_rows window opens the next one
        fc.cur = Some((m, fc.mid_rows - 1, false));
        fc.observe(fc.mid_rows as i32 - 1, 0);
        assert!(fc.long_ok);
        assert_eq!(fc.wide_cap(&m, 31, 1), 31);
        // one rejected draft closes it
        fc.cur = Some((m, 31, false));
        fc.observe(30, 0);
        assert!(!fc.long_ok);
        assert_eq!(fc.wide_cap(&m, 31, 1), fc.mid_rows - 1);
        // a short whole window does not open it
        fc.cur = Some((m, 7, false));
        fc.observe(7, 0);
        assert!(!fc.long_ok);
        // a chained window counts its MTP rows; its copy must be whole
        fc.cur = Some((m, 11, true));
        fc.observe(15, 5);
        assert!(fc.long_ok);
        fc.cur = Some((m, 11, true));
        fc.observe(14, 5);
        assert!(!fc.long_ok);
        // a window without a copy closes it
        fc.long_ok = true;
        fc.observe(3, 4);
        assert!(!fc.long_ok);
    }

    #[test]
    fn wide_copy_windows_need_high_confidence() {
        let Some(mut fc) = FnCopy::from_env() else {
            return;
        };
        fc.wide_q = 0.9;
        fc.base_rows = 8;
        // a long fresh match: prior acceptance 0.97 -> the whole copy (15 drafts) may fill a 16-row window
        let long = CopyMatch {
            start: 0,
            len: 60,
            resumed: false,
        };
        assert_eq!(fc.wide_cap(&long, 15, 1), 15);
        // a resumed match: prior 0.85 < 0.9 -> at most the release width (8 rows: 7 drafts after row 0)
        let resumed = CopyMatch {
            start: 0,
            len: 5,
            resumed: true,
        };
        assert_eq!(fc.wide_cap(&resumed, 15, 1), 7);
        // chained after 4 MTP rows: 4 more rows at most
        assert_eq!(fc.wide_cap(&resumed, 11, 4), 4);
        // a copy that fits the release width is never cut
        assert_eq!(fc.wide_cap(&resumed, 5, 1), 5);
    }

    #[test]
    fn adaptive_copy_verify_ramps_on_short_matches_and_backs_off_on_rejections() {
        let Some(mut fc) = FnCopy::from_env() else {
            return;
        };
        fc.wide_q = 0.9;
        fc.base_rows = 8;
        fc.adapt = true;
        // Short fresh match (len=14): starts at base_rows+2=10 total (9 drafts), not 16
        let short = CopyMatch {
            start: 0,
            len: 14,
            resumed: false,
        };
        assert_eq!(fc.wide_cap(&short, 15, 1), 9);
        // Partial rejection on a 15-draft copy (only 9 accepted -> 10 total): next clamps to 9 drafts
        let long = CopyMatch {
            start: 0,
            len: 60,
            resumed: false,
        };
        fc.cur = Some((long, 15, false));
        fc.observe(9, 0);
        assert_eq!(fc.reject_streak, 1);
        assert_eq!(fc.wide_cap(&long, 15, 1), 9);
        // Second consecutive partial rejection backs off to base_rows=8 (7 drafts)
        fc.cur = Some((long, 9, false));
        fc.observe(4, 0);
        assert_eq!(fc.reject_streak, 2);
        assert_eq!(fc.wide_cap(&long, 15, 1), 7);
        // Whole acceptance clears rejection streak
        fc.cur = Some((long, 7, false));
        fc.observe(7, 0);
        assert_eq!(fc.reject_streak, 0);
        assert_eq!(fc.wide_cap(&long, 15, 1), 15);
    }

    #[test]
    fn qwen4exp_shed_clears_vision_rows() {
        use talus_mem::pressure::{Shed, ShedClass};
        unsafe extern "C" fn noop_pre(
            _: *mut TkQwen4ExpServeCtx,
            _: *const c_char,
            _: c_int,
        ) -> c_int {
            0
        }
        let mut vrows = crate::qwen4exp::vision::VisionRowCache::new(64);
        vrows.put(42, 1, 1, 1, &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(vrows.stats().0, 16);
        let mut shed = Qwen4ExpShed {
            vision_rows: &mut vrows,
            conv_serve: None,
            pre_command: noop_pre,
            ctx: std::ptr::null_mut(),
            allow_cpp_evict: false,
        };
        assert_eq!(shed.shed(ShedClass::DecodeGraphs), 0);
        assert_eq!(shed.shed(ShedClass::PromptCacheRam), 16);
        assert_eq!(vrows.stats().0, 0);
    }
}
