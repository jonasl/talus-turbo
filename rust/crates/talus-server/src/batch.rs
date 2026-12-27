//! The batch-slot client: a request admitted into one of the engine's `--batch` slots rather
//! than owning its control lines. This is the Rust shape of `serve/server.py`'s
//! `generate_batched`: `BGEN` into a free slot, the admission answered on the control lines
//! (`DONE` + `BADM`), the run read from the slot's own `BT`/`BDONE` lines off the bus.
//!
//! Two invariants from the engine's line discipline ([`crate::engine::EngineBus`] routes its
//! output): the slot queue is drained before a `BGEN` is sent, and a `BSTOP` has no ack - the
//! slot is free only at its `BDONE`, so a consumer that leaves marks the slot releasing and the
//! router finishes the bookkeeping when the lines arrive.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::engine::{
    BusLine, EngineBus, EngineError, EngineStdin, TokenLogprob, ENDED_BEFORE_ANSWERING,
    RESEND_WINDOW, STDIN_WRITE_FAILED,
};

/// Something engine commands can be written to: the real engine's stdin, or a mock's script
/// channel. A frame is the `@raw` picture bytes: they follow the line at once, no newline
/// between, exactly as the solo path writes them.
pub(crate) trait BatchSink: Send + Sync {
    fn send(&self, line: &str, frame: Option<&[u8]>) -> Result<(), EngineError>;
}

/// The real engine's stdin.
#[allow(dead_code)] // the solo/slot choice that uses it lands with the admission wiring
pub(crate) struct StdinSink(pub(crate) Arc<Mutex<EngineStdin>>);

impl BatchSink for StdinSink {
    fn send(&self, line: &str, frame: Option<&[u8]>) -> Result<(), EngineError> {
        let mut stdin = self.0.lock().unwrap();
        stdin
            .write_all(line.as_bytes())
            .and_then(|_| stdin.write_all(b"\n"))
            .and_then(|_| match frame {
                Some(f) => stdin.write_all(f),
                None => Ok(()),
            })
            .and_then(|_| stdin.flush())
            .map_err(|e| EngineError::EngineDied(format!("{STDIN_WRITE_FAILED}: {e}")))
    }
}

/// A mock engine's command channel: one command per message, no frames.
pub(crate) struct ScriptSink(pub(crate) mpsc::Sender<String>);

impl BatchSink for ScriptSink {
    fn send(&self, line: &str, _frame: Option<&[u8]>) -> Result<(), EngineError> {
        self.0.send(line.to_string()).map_err(|_| {
            EngineError::EngineDied("the mock engine's command channel closed".to_string())
        })
    }
}

/// What an admission produced: the engine read the prompt and answered `BADM`.
#[derive(Debug, Default)]
pub(crate) struct Leg {
    pub(crate) slot: usize,
    /// `false`: everything finished in the admission (`max_new` was spent on the token the
    /// prompt's read produced) - the slot is done, no slot lines follow.
    pub(crate) cont: bool,
    /// The admission's own token. The slot's run starts here, and the slot's `BDONE` counts it.
    pub(crate) admission: Option<u32>,
    pub(crate) admission_lp: Option<TokenLogprob>,
    pub(crate) reused: usize,
    pub(crate) prompt_n: usize,
    pub(crate) prompt_ms: f64,
    pub(crate) predicted_ms: f64,
    /// The `DONE` line's own reuse count (its eighth field), which the engine's conversation
    /// cache reports for the leg; `None` on an engine that does not send it, where `reused`
    /// (the `RESUME` line) is the figure - the same fallback the solo path applies.
    pub(crate) done_reused: Option<usize>,
    /// Vision-tower encode ms the leg's `DONE`/`BPDONE` carried (`vision_ms=` tail token),
    /// `None` when no tower ran for the leg or the engine predates the field.
    pub(crate) vision_ms: Option<f64>,
    /// The tower's decode+resize part of `vision_ms` (the third `VMS` field, mirrored by a
    /// `vision_prep_ms=` tail token), `None` when the engine never split it.
    pub(crate) vision_prep_ms: Option<f64>,
    /// The finish word of the admission's `DONE` line (`stop`/`length`/`cancel`/`nonfinite`/empty).
    /// The token id a stop decision acted on for this leg; `None` when the
    /// leg ended for another reason. Mirrors `EngineTimings::stop_token_id`.
    pub(crate) stop_token_id: Option<u32>,
    pub(crate) finish: String,
    /// The prompt read gave way (`BYIELD` -> `YIELDED`, server.py's #656): the engine
    /// stopped the read at this many tokens and keeps the part read in the slot - which
    /// stays claimed for the request coming back to finish the read.
    pub(crate) yielded: Option<usize>,
    /// The request was cancelled before its admission ended: the `STOP` went out, and a slot
    /// that continued was `BSTOP`ped and released here.
    pub(crate) cancelled: bool,
}

/// A slot leg's end, from its `BDONE` - or, when the consumer left, the last numbers it has.
/// The borrowed form of the engine's pull-back check (see `PullBack` in `engine`).
type PullBackRef<'a> = Option<&'a dyn Fn(&[u32]) -> bool>;

#[derive(Debug)]
pub(crate) struct Pumped {
    pub(crate) produced: usize,
    pub(crate) finish: String,
    pub(crate) decode_ms: f64,
    pub(crate) draft_accepted: Option<usize>,
    pub(crate) draft_n: Option<usize>,
    /// The pump sent a `BSTOP` on the caller's pull-back request, not the consumer's:
    /// the caller decides whether the `cancel` it then reads is that hand-over.
    pub(crate) pulled_back: bool,
    /// Every token of the leg - the admission's own and the `BT`s - for a hand-over's
    /// continuation prompt.
    pub(crate) emitted: Vec<u32>,
}

/// How often one request tries another slot after the engine refused a BGEN (server.py's #1994).
const BGEN_REFUSALS_MAX: usize = 6;
/// How long the control queue may stay quiet before a cancelled admission's `STOP` goes out
/// (server.py's 0.5 s poll).
const CTL_POLL: Duration = Duration::from_millis(500);
/// How often a leg asks a silent engine's read to give way to a shorter waiting request
/// (#656): a real engine's chunked read reports nothing until it ends, so server.py's
/// `_control` quiet tick - half a second of silence - is the give-way's only signal there.
pub(crate) const YIELD_POLL: Duration = Duration::from_millis(500);
/// The slot queue's heartbeat cadence while pumping, when to check for a cancel (server.py's 10 s).
const SLOT_TICK: Duration = Duration::from_secs(10);
/// The wait for a leaving slot's `BDONE` right behind its stop token (server.py's #1869).
const BDONE_AFTER_EOS: Duration = Duration::from_secs(2);
/// A slot that never frees is a hung engine, but the claim loop reaps leaked busy flags on its
/// own way (server.py's 1 s re-check).
pub(crate) const CLAIM_WAIT: Duration = Duration::from_secs(1);

/// The admission/pump state machine over one engine's bus. The caller owns the engine's control
/// lines: it holds them across `admit` (which sends on them and reads them), and gives them up
/// before `pump` - a slot decodes without them, and a waiting request that kept them would
/// deadlock the admission of the one slot it waits for (server.py's ENGINE_REVIEW finding 1).
pub(crate) struct BatchClient<'a> {
    pub(crate) bus: &'a EngineBus,
    pub(crate) sink: &'a dyn BatchSink,
    /// The engine's pipelined slot groups (`INFO batch_groups=`, 1 without): drives the slot
    /// choice's group economics, as upstream's picker weighs them.
    pub(crate) groups: usize,
}

impl<'a> BatchClient<'a> {
    /// Send a `BGEN`/`BGENI` into a free slot and read its admission: the engine runs the prompt
    /// read as a one-token `GEN` on the control lines, answering `PP` progress, the admission's
    /// `T` token, its `DONE` figures, and `BADM` - `cont` says whether the slot decodes on. An
    /// `ERR BGEN:` is the engine's momentary view, not the request's fault: the slot is parked
    /// and another tried, up to `BGEN_REFUSALS_MAX` times before the request fails. `cmd(slot)`
    /// builds the whole command line for the slot picked; `prompt` is the conversation's head,
    /// kept for a leaving slot's bookkeeping.
    #[allow(clippy::too_many_arguments)] // the handshake's full hand: claim, hint, give-way, share, both sinks
    pub(crate) fn admit(
        &self,
        cmd: &dyn Fn(usize) -> String,
        frame: Option<&[u8]>,
        prompt: &[u32],
        slot_hint: Option<usize>,
        reserve: &mut dyn FnMut() -> Result<usize, EngineError>,
        yield_way: Option<&dyn Fn() -> bool>,
        share_update: Option<&dyn Fn() -> Option<f64>>,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Leg, EngineError> {
        self.admit_with_imgs(
            cmd,
            frame,
            prompt,
            Some(&[]),
            slot_hint,
            reserve,
            yield_way,
            share_update,
            cancel,
            on_token,
            on_progress,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_with_imgs(
        &self,
        cmd: &dyn Fn(usize) -> String,
        frame: Option<&[u8]>,
        prompt: &[u32],
        prompt_imgs: Option<&[u64]>,
        slot_hint: Option<usize>,
        reserve: &mut dyn FnMut() -> Result<usize, EngineError>,
        yield_way: Option<&dyn Fn() -> bool>,
        share_update: Option<&dyn Fn() -> Option<f64>>,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Leg, EngineError> {
        let mut refused = 0usize;
        // A read that gave way (#656) comes back to the slot it parked in: the caller
        // hands that slot here, and the claim (this side's busy mark) never dropped.
        let mut hint = slot_hint;
        'outer: loop {
            let slot = match hint.take() {
                Some(h) => h,
                None => reserve()?,
            };
            // Required before the send: otherwise the new request reads what its predecessor
            // left in the queue.
            self.bus.drain_slot(slot);
            self.bus.mark_slot_active(slot, prompt.len());
            let mut last_share = share_update.and_then(|f| f());
            let line = cmd(slot);
            self.sink.send(&line, frame)?;
            let written_at = Instant::now();
            let mut answered = false;
            let mut leg = Leg {
                stop_token_id: None,
                slot,
                ..Default::default()
            };
            let mut pending_lp: Option<TokenLogprob> = None;
            let mut stop_sent = false;
            let mut aborted = false; // on_token false: STOP goes out, the leg is read to its end
            let mut asked = false; // one `BYIELD` per admission, as server.py's `ask` latch
            loop {
                if (cancel.load(Ordering::Relaxed) || aborted) && !stop_sent {
                    self.sink.send("STOP", None)?;
                    stop_sent = true;
                }
                match self.bus.recv_ctl(Some(CTL_POLL))? {
                    BusLine::TimedOut => {
                        if (cancel.load(Ordering::Relaxed) || aborted) && !stop_sent {
                            self.sink.send("STOP", None)?;
                            stop_sent = true;
                        }
                        if leg.admission.is_none() && !stop_sent {
                            if let Some(next) = share_update.and_then(|f| f()) {
                                if last_share.is_none_or(|prev| (prev - next).abs() > 1e-6) {
                                    self.sink.send(&format!("BSHARE {next:.3}"), None)?;
                                    last_share = Some(next);
                                }
                            }
                        }
                        // The same quiet tick as `generate_on`'s: the real engine's read
                        // says nothing while it runs its chunks (#656).
                        if !asked && leg.admission.is_none() && yield_way.is_some_and(|f| f()) {
                            self.sink.send(&format!("BYIELD {slot}"), None)?;
                            asked = true;
                        }
                    }
                    BusLine::Ended => {
                        // The solo path's rule, kept: a death right behind the write means the
                        // engine never saw the request, and the caller sends it once more.
                        let resend = !answered && written_at.elapsed() <= RESEND_WINDOW;
                        return Err(EngineError::EngineDied(if resend {
                            ENDED_BEFORE_ANSWERING.to_string()
                        } else {
                            "the engine process ended unexpectedly".to_string()
                        }));
                    }
                    BusLine::Line(raw) => {
                        let trimmed = raw.trim();
                        answered = true;
                        if let Some(rest) = trimmed.strip_prefix("T ") {
                            if let Ok(tok) = rest.trim().parse::<u32>() {
                                let lp = pending_lp.take();
                                leg.admission = Some(tok);
                                leg.admission_lp = lp.clone();
                                if !on_token(tok, lp) {
                                    aborted = true;
                                }
                            }
                        } else if let Some(rest) = trimmed.strip_prefix("L ") {
                            pending_lp = TokenLogprob::parse_l(rest);
                        } else if let Some(rest) = trimmed.strip_prefix("RESUME ") {
                            leg.reused = rest.trim().parse::<usize>().unwrap_or(0);
                        } else if let Some(rest) = trimmed.strip_prefix("PP ") {
                            let f: Vec<&str> = rest.split_whitespace().collect();
                            if let (Some(read), Some(total)) = (
                                f.first().and_then(|x| x.parse::<usize>().ok()),
                                f.get(1).and_then(|x| x.parse::<usize>().ok()),
                            ) {
                                on_progress(leg.reused + read, total);
                            }
                            // A read still ahead of its first token, and a shorter
                            // request waiting: the chunk boundary just reported is
                            // where the read stops, into this slot (server.py's #656).
                            if leg.admission.is_none() && !stop_sent {
                                if let Some(next) = share_update.and_then(|f| f()) {
                                    if last_share.is_none_or(|prev| (prev - next).abs() > 1e-6) {
                                        self.sink.send(&format!("BSHARE {next:.3}"), None)?;
                                        last_share = Some(next);
                                    }
                                }
                            }
                            if !asked && leg.admission.is_none() && yield_way.is_some_and(|f| f()) {
                                self.sink.send(&format!("BYIELD {slot}"), None)?;
                                asked = true;
                            }
                        } else if let Some(rest) = trimmed.strip_prefix("YIELDED ") {
                            // <slot> <tokens read>: the engine took the give-way.
                            let f: Vec<&str> = rest.split_whitespace().collect();
                            leg.yielded = f.get(1).and_then(|x| x.parse::<usize>().ok());
                        } else if let Some(rest) = trimmed.strip_prefix("VMS ") {
                            // <slot> <ms>: the tower cost this slot's request paid at intake,
                            // spoken before the read's own lines. Sum across legs' re-intakes.
                            if let Some(ms) = rest
                                .split_whitespace()
                                .nth(1)
                                .and_then(|x| x.parse::<f64>().ok())
                            {
                                leg.vision_ms = Some(leg.vision_ms.unwrap_or(0.0) + ms);
                            }
                            // The optional third field is the tower's decode+resize share.
                            if let Some(p) = rest
                                .split_whitespace()
                                .nth(2)
                                .and_then(|x| x.parse::<f64>().ok())
                            {
                                leg.vision_prep_ms = Some(leg.vision_prep_ms.unwrap_or(0.0) + p);
                            }
                        } else if let Some(rest) = trimmed.strip_prefix("DONE ") {
                            let f: Vec<&str> = rest.split_whitespace().collect();
                            leg.prompt_n =
                                f.get(1).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
                            leg.prompt_ms =
                                f.get(2).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
                            leg.predicted_ms =
                                f.get(3).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
                            leg.finish = f.get(4).unwrap_or(&"").to_string();
                            leg.done_reused = f.get(7).and_then(|x| x.parse::<usize>().ok());
                            leg.vision_ms =
                                crate::engine::parse_tail_ms(&f, "vision_ms=").or(leg.vision_ms);
                            leg.vision_prep_ms =
                                crate::engine::parse_tail_ms(&f, "vision_prep_ms=")
                                    .or(leg.vision_prep_ms);
                        } else if let Some(rest) = trimmed.strip_prefix("BADM ") {
                            let f: Vec<&str> = rest.split_whitespace().collect();
                            leg.cont = f.get(1).is_some_and(|x| *x == "1");
                            if (cancel.load(Ordering::Relaxed) || aborted) && leg.cont {
                                // Their finally: a continuing slot its engine just agreed to,
                                // for a request nobody waits for - BSTOP it and let the router
                                // finish what the lines say.
                                if !stop_sent {
                                    self.sink.send(&format!("BSTOP {slot}"), None)?;
                                }
                                let mut stream = prompt.to_vec();
                                stream.extend(leg.admission.iter().copied());
                                self.bus.begin_release_imgs(
                                    slot,
                                    stream,
                                    prompt_imgs.map(|v| v.to_vec()),
                                );
                                leg.cancelled = true;
                            }
                            if !leg.cont {
                                match leg.yielded {
                                    // The part read waits in the slot: the claim rides to
                                    // the re-admission, unless the request is leaving -
                                    // then the hold settles as what the engine has.
                                    Some(_) if !cancel.load(Ordering::Relaxed) => {}
                                    Some(n) => self.bus.release_done_imgs(
                                        slot,
                                        prompt[..n.min(prompt.len())].to_vec(),
                                        prompt_imgs.map(|v| v.to_vec()),
                                    ),
                                    None => {
                                        // The whole leg rode the admission: no `BDONE` will
                                        // come to free the slot, so the hold is settled here
                                        // - prompt plus the admission's token, but the last.
                                        self.bus.release_done_imgs(
                                            slot,
                                            slot_holds(
                                                prompt,
                                                leg.admission.as_slice(),
                                                &leg.finish,
                                            ),
                                            prompt_imgs.map(|v| v.to_vec()),
                                        );
                                    }
                                }
                            }
                            return Ok(leg);
                        } else if let Some(rest) = trimmed.strip_prefix("ERR") {
                            let why = rest.trim();
                            if why.starts_with("BGEN:")
                                && refused < BGEN_REFUSALS_MAX
                                && !cancel.load(Ordering::Relaxed)
                                && !aborted
                            {
                                self.bus.unclaim_park(slot);
                                refused += 1;
                                continue 'outer;
                            }
                            // The engine refused it and is idle: no DONE follows, and no slot
                            // was taken (their #1059).
                            self.bus.release_done(slot, Vec::new());
                            return Err(crate::engine::engine_err_from_text(why));
                        }
                        // INFO/WARN lines interleave; none of them answers an admission.
                    }
                }
            }
        }
    }

    /// Send a `BPREFILL` directly into a free slot without holding the engine's control lines:
    /// every reply (`BPRESUME`, `BPP`, `BPT`, `BPDONE`, `BPADMIT`, `BPERR`) arrives on the slot's
    /// own queue so multiple prompt prefills can register and interleave concurrently.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // called directly by unit tests
    pub(crate) fn admit_prefill(
        &self,
        cmd: &dyn Fn(usize) -> String,
        prompt: &[u32],
        reserve: &mut dyn FnMut() -> Result<usize, EngineError>,
        share_update: Option<&dyn Fn() -> Option<f64>>,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Leg, EngineError> {
        self.admit_prefill_with_imgs(
            cmd,
            None,
            prompt,
            Some(&[]),
            reserve,
            share_update,
            cancel,
            on_token,
            on_progress,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit_prefill_with_imgs(
        &self,
        cmd: &dyn Fn(usize) -> String,
        frame: Option<&[u8]>,
        prompt: &[u32],
        prompt_imgs: Option<&[u64]>,
        reserve: &mut dyn FnMut() -> Result<usize, EngineError>,
        share_update: Option<&dyn Fn() -> Option<f64>>,
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32, Option<TokenLogprob>) -> bool,
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Leg, EngineError> {
        let mut refused = 0usize;
        'outer: loop {
            let slot = reserve()?;
            let gen = self.bus.slot_gen(slot);
            self.bus.drain_slot(slot);
            self.bus.mark_slot_active(slot, prompt.len());
            self.bus.set_slot_prefilling(slot, true);
            let mut last_share = share_update.and_then(|f| f());
            let line = cmd(slot);
            if let Err(e) = self.sink.send(&line, frame) {
                self.bus.set_slot_prefilling(slot, false);
                self.bus.release_done(slot, Vec::new());
                return Err(e);
            }
            // If a sibling slot entered prefill while we were building/sending `BPREFILL`,
            // emit `BSHARE` immediately so our `BPREFILL` cannot leave the engine stuck at the
            // unqueued `base_decode_share` during a simultaneous burst.
            if let Some(next) = share_update.and_then(|f| f()) {
                if last_share.is_none_or(|prev| (prev - next).abs() > 1e-6) {
                    let _ = self.sink.send(&format!("BSHARE {next:.3}"), None);
                    last_share = Some(next);
                }
            }
            let written_at = Instant::now();
            let mut answered = false;
            let mut leg = Leg {
                stop_token_id: None,
                slot,
                ..Default::default()
            };
            let mut stop_sent = false;
            let mut aborted = false;
            loop {
                if (cancel.load(Ordering::Relaxed) || aborted) && !stop_sent {
                    if let Err(e) = self.sink.send(&format!("BSTOP {slot}"), None) {
                        self.bus.set_slot_prefilling(slot, false);
                        self.bus.release_done(slot, Vec::new());
                        return Err(e);
                    }
                    stop_sent = true;
                }
                match self.bus.recv_slot_gen(slot, gen, CTL_POLL)? {
                    BusLine::TimedOut => {
                        if (cancel.load(Ordering::Relaxed) || aborted) && !stop_sent {
                            if let Err(e) = self.sink.send(&format!("BSTOP {slot}"), None) {
                                self.bus.set_slot_prefilling(slot, false);
                                self.bus.release_done(slot, Vec::new());
                                return Err(e);
                            }
                            stop_sent = true;
                        }
                        if leg.admission.is_none() && !stop_sent {
                            if let Some(next) = share_update.and_then(|f| f()) {
                                if last_share.is_none_or(|prev| (prev - next).abs() > 1e-6) {
                                    let _ = self.sink.send(&format!("BSHARE {next:.3}"), None);
                                    last_share = Some(next);
                                }
                            }
                        }
                    }
                    BusLine::Ended => {
                        self.bus.set_slot_prefilling(slot, false);
                        self.bus.release_done(slot, Vec::new());
                        let resend = !answered && written_at.elapsed() <= RESEND_WINDOW;
                        return Err(EngineError::EngineDied(if resend {
                            ENDED_BEFORE_ANSWERING.to_string()
                        } else {
                            "the engine process ended unexpectedly".to_string()
                        }));
                    }
                    BusLine::Line(raw) => {
                        let trimmed = raw.trim();
                        answered = true;
                        if let Some(rest) = trimmed.strip_prefix("BPRESUME ") {
                            let f: Vec<&str> = rest.split_whitespace().collect();
                            leg.reused =
                                f.get(1).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
                        } else if let Some(rest) = trimmed.strip_prefix("BPP ") {
                            let f: Vec<&str> = rest.split_whitespace().collect();
                            if let (Some(done), Some(total)) = (
                                f.get(1).and_then(|x| x.parse::<usize>().ok()),
                                f.get(2).and_then(|x| x.parse::<usize>().ok()),
                            ) {
                                on_progress(done, total);
                            }
                            if leg.admission.is_none() && !stop_sent {
                                if let Some(next) = share_update.and_then(|f| f()) {
                                    if last_share.is_none_or(|prev| (prev - next).abs() > 1e-6) {
                                        let _ = self.sink.send(&format!("BSHARE {next:.3}"), None);
                                        last_share = Some(next);
                                    }
                                }
                            }
                        } else if let Some(rest) = trimmed.strip_prefix("BPT ") {
                            let f: Vec<&str> = rest.split_whitespace().collect();
                            if let Some(tok) = f.get(1).and_then(|x| x.parse::<u32>().ok()) {
                                leg.admission = Some(tok);
                                if !on_token(tok, None) {
                                    aborted = true;
                                }
                            }
                        } else if let Some(rest) = trimmed.strip_prefix("VMS ") {
                            let f: Vec<&str> = rest.split_whitespace().collect();
                            if let Some(ms) = f.get(1).and_then(|x| x.parse::<f64>().ok()) {
                                leg.vision_ms = Some(leg.vision_ms.unwrap_or(0.0) + ms);
                            }
                            // The optional third field is the tower's decode+resize share.
                            if let Some(p) = f.get(2).and_then(|x| x.parse::<f64>().ok()) {
                                leg.vision_prep_ms = Some(leg.vision_prep_ms.unwrap_or(0.0) + p);
                            }
                        } else if let Some(rest) = trimmed.strip_prefix("BPDONE ") {
                            let f: Vec<&str> = rest.split_whitespace().collect();
                            leg.prompt_n =
                                f.get(1).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
                            leg.prompt_ms =
                                f.get(2).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
                            leg.predicted_ms =
                                f.get(3).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
                            leg.finish = f.get(4).unwrap_or(&"").to_string();
                            leg.done_reused = f.get(5).and_then(|x| x.parse::<usize>().ok());
                            leg.vision_ms =
                                crate::engine::parse_tail_ms(&f, "vision_ms=").or(leg.vision_ms);
                            leg.vision_prep_ms =
                                crate::engine::parse_tail_ms(&f, "vision_prep_ms=")
                                    .or(leg.vision_prep_ms);
                        } else if let Some(rest) = trimmed.strip_prefix("BPADMIT ") {
                            self.bus.set_slot_prefilling(slot, false);
                            if let Some(next) = share_update.and_then(|f| f()) {
                                if last_share.is_none_or(|prev| (prev - next).abs() > 1e-6) {
                                    let _ = self.sink.send(&format!("BSHARE {next:.3}"), None);
                                }
                            }
                            let f: Vec<&str> = rest.split_whitespace().collect();
                            leg.cont = f.get(1).is_some_and(|x| *x == "1");
                            if (cancel.load(Ordering::Relaxed) || aborted) && leg.cont {
                                if !stop_sent {
                                    self.sink.send(&format!("BSTOP {slot}"), None)?;
                                }
                                let mut stream = prompt.to_vec();
                                stream.extend(leg.admission.iter().copied());
                                self.bus.begin_release_imgs(
                                    slot,
                                    stream,
                                    prompt_imgs.map(|v| v.to_vec()),
                                );
                                leg.cancelled = true;
                            }
                            if !leg.cont {
                                self.bus.release_done_imgs(
                                    slot,
                                    slot_holds(prompt, leg.admission.as_slice(), &leg.finish),
                                    prompt_imgs.map(|v| v.to_vec()),
                                );
                            }
                            return Ok(leg);
                        } else if let Some(rest) = trimmed.strip_prefix("BPERR ") {
                            self.bus.set_slot_prefilling(slot, false);
                            let why = rest
                                .split_once(' ')
                                .map(|(_, msg)| msg.trim())
                                .unwrap_or(rest.trim());
                            if (why.contains("is busy") || why.contains("is already busy"))
                                && refused < BGEN_REFUSALS_MAX
                                && !cancel.load(Ordering::Relaxed)
                                && !aborted
                            {
                                self.bus.unclaim_park(slot);
                                refused += 1;
                                continue 'outer;
                            }
                            self.bus.release_done(slot, Vec::new());
                            return Err(crate::engine::engine_err_from_text(why));
                        } else if let Some(rest) = trimmed.strip_prefix("BERR ") {
                            self.bus.set_slot_prefilling(slot, false);
                            let why = rest
                                .split_once(' ')
                                .map(|(_, msg)| msg.trim())
                                .unwrap_or(rest.trim());
                            self.bus.release_done(slot, Vec::new());
                            return Err(crate::engine::engine_err_from_text(why));
                        } else if let Some(rest) = trimmed.strip_prefix("BDONE ") {
                            // Defensive: if an engine ends a BPREFILL slot with BDONE instead of
                            // BPDONE+BPADMIT (e.g. an older binary on prefill cancel), release the
                            // slot immediately instead of deadlocking forever.
                            self.bus.set_slot_prefilling(slot, false);
                            let f: Vec<&str> = rest.split_whitespace().collect();
                            leg.finish = f.get(2).unwrap_or(&"stop").to_string();
                            leg.cont = false;
                            self.bus.release_done(slot, Vec::new());
                            if cancel.load(Ordering::Relaxed) || aborted {
                                leg.cancelled = true;
                                return Ok(leg);
                            }
                            return Err(EngineError::InvalidRequest(format!(
                                "slot {slot} ended with BDONE before BPADMIT ({})",
                                leg.finish
                            )));
                        }
                    }
                }
            }
        }
    }

    /// Read a slot's own lines to its `BDONE`. `emitted` is what the engine has so far - the
    /// admission's token first, then the `BT` tokens; the slot's `BDONE` counts all of it. A
    /// set `cancel` sends `BSTOP` once and absorbs the rest until the `BDONE` (there is no ack,
    /// and the slot is free only at its `BDONE`); an `on_token` false stops the yielding here
    /// and reads for the `BDONE` up to `BDONE_AFTER_EOS` - the engine prints it in the same
    /// window as the stop token (their #1869) - falling back to releasing-inline when it does
    /// not come.
    /// `pull_back`, checked after every accepted `BT`, answers whether the slot should
    /// hand its leg back to the solo path (server.py's `_may_go_solo`): the pump then
    /// ends the window with a `BSTOP` - a `cancel` the consumer did not cause - and
    /// reports `pulled_back` with the leg's full token stream.
    pub(crate) fn pump(
        &self,
        slot: usize,
        prompt: &[u32],
        emitted: &[u32],
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
        pull_back: PullBackRef<'_>,
    ) -> Result<Pumped, EngineError> {
        self.pump_with_imgs(
            slot,
            prompt,
            Some(&[]),
            emitted,
            cancel,
            on_token,
            pull_back,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pump_with_imgs(
        &self,
        slot: usize,
        prompt: &[u32],
        prompt_imgs: Option<&[u64]>,
        emitted: &[u32],
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
        pull_back: PullBackRef<'_>,
    ) -> Result<Pumped, EngineError> {
        self.pump_with_imgs_mode(
            slot,
            prompt,
            prompt_imgs,
            emitted,
            cancel,
            on_token,
            pull_back,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pump_with_imgs_mode(
        &self,
        slot: usize,
        prompt: &[u32],
        prompt_imgs: Option<&[u64]>,
        emitted: &[u32],
        cancel: &AtomicBool,
        on_token: &mut dyn FnMut(u32) -> bool,
        pull_back: PullBackRef<'_>,
        pull_immediately: bool,
    ) -> Result<Pumped, EngineError> {
        let gen = self.bus.slot_gen(slot);
        let mut stop_sent = false;
        let mut pulled_back = false;
        let mut emitted: Vec<u32> = emitted.to_vec();
        if pull_immediately
            && !emitted.is_empty()
            && pull_back.as_ref().is_some_and(|f| f(&emitted))
        {
            // The window ends before the engine's next answer: the claim has
            // done its admission work, and the request continues down the
            // solo path.  A busy cell would flash the slot pane with a
            // request that never runs on this slot, so the cell stands down
            // for the claim's remaining seconds - ownership untouched, the
            // pull-back's own gate having just passed on it.
            self.bus.suppress_slot_display(slot);
            self.sink.send(&format!("BSTOP {slot}"), None)?;
            pulled_back = true;
        }
        loop {
            match self.bus.recv_slot_gen(slot, gen, SLOT_TICK)? {
                BusLine::TimedOut => {
                    if cancel.load(Ordering::Relaxed) && !stop_sent {
                        self.sink.send(&format!("BSTOP {slot}"), None)?;
                        stop_sent = true;
                    }
                }
                BusLine::Ended => return Err(engine_gone()),
                BusLine::Line(raw) => {
                    let trimmed = raw.trim();
                    if let Some(rest) = trimmed.strip_prefix("BT ") {
                        let mut f = rest.split_whitespace();
                        let (Some(_), Some(tok)) = (
                            f.next().and_then(|x| x.parse::<usize>().ok()),
                            f.next().and_then(|x| x.parse::<u32>().ok()),
                        ) else {
                            continue;
                        };
                        emitted.push(tok);
                        if cancel.load(Ordering::Relaxed) {
                            if !stop_sent {
                                self.sink.send(&format!("BSTOP {slot}"), None)?;
                                stop_sent = true;
                            }
                            continue; // counted, not yielded: absorb until the BDONE
                        }
                        if !on_token(tok) {
                            if !stop_sent {
                                self.sink.send(&format!("BSTOP {slot}"), None)?;
                            }
                            return self.leave_slot(slot, prompt, prompt_imgs, &emitted, "abort");
                        }
                        if !stop_sent
                            && !pulled_back
                            && pull_back.as_ref().is_some_and(|f| f(&emitted))
                        {
                            // Alone now: end the window so the leg can continue with the
                            // solo path's drafts (server.py's `_may_go_solo`).
                            self.sink.send(&format!("BSTOP {slot}"), None)?;
                            pulled_back = true;
                        }
                    } else if let Some(rest) = trimmed.strip_prefix("BDONE ") {
                        // `BDONE <slot> <produced> <finish> <decode_ms> [<draft_accepted> <draft_offered>]`
                        let f: Vec<&str> = rest.split_whitespace().collect();
                        let produced = f.get(1).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
                        let finish = f.get(2).unwrap_or(&"").to_string();
                        let decode_ms = f.get(3).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
                        let draft_accepted = f.get(4).and_then(|x| x.parse::<usize>().ok());
                        let draft_n = f
                            .get(5)
                            .and_then(|x| x.parse::<usize>().ok())
                            .filter(|&n| n > 0);
                        self.bus.release_done_imgs(
                            slot,
                            slot_holds(prompt, &emitted, &finish),
                            prompt_imgs.map(|v| v.to_vec()),
                        );
                        return Ok(Pumped {
                            produced,
                            finish,
                            decode_ms,
                            draft_accepted: draft_n.and(draft_accepted),
                            draft_n,
                            pulled_back,
                            emitted,
                        });
                    }
                    // INFO/WARN interleaving is not a slot's answer either.
                }
            }
        }
    }

    /// A consumer left mid-slot (its `BSTOP` was the caller's to send): read briefly for the
    /// `BDONE` that usually follows in the same window, take its figures, and free the slot with
    /// the conversation it holds; otherwise hand the slot to the router, which frees it at its
    /// own BDONE exactly as it swallows any other releasing slot's lines.
    fn leave_slot(
        &self,
        slot: usize,
        prompt: &[u32],
        prompt_imgs: Option<&[u64]>,
        emitted: &[u32],
        why: &str,
    ) -> Result<Pumped, EngineError> {
        let gen = self.bus.slot_gen(slot);
        let mut tail = emitted.to_vec();
        let deadline = Instant::now() + BDONE_AFTER_EOS;
        loop {
            let left = deadline
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(1));
            match self.bus.recv_slot_gen(slot, gen, left)? {
                BusLine::TimedOut => break,
                BusLine::Ended => break, // the engine is gone; a restart rebuilds the slots anyway
                BusLine::Line(raw) => {
                    let trimmed = raw.trim();
                    if let Some(rest) = trimmed.strip_prefix("BT ") {
                        let mut f = rest.split_whitespace();
                        let _ = f.next();
                        if let Some(t) = f.next().and_then(|x| x.parse::<u32>().ok()) {
                            tail.push(t);
                        }
                        continue;
                    }
                    if let Some(rest) = trimmed.strip_prefix("BDONE ") {
                        let f: Vec<&str> = rest.split_whitespace().collect();
                        let produced = f.get(1).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
                        let finish = f.get(2).copied().unwrap_or("").to_string();
                        let decode_ms = f.get(3).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
                        let draft_accepted = f.get(4).and_then(|x| x.parse::<usize>().ok());
                        let draft_n = f
                            .get(5)
                            .and_then(|x| x.parse::<usize>().ok())
                            .filter(|&n| n > 0);
                        self.bus.release_done_imgs(
                            slot,
                            slot_holds(prompt, &tail, &finish),
                            prompt_imgs.map(|v| v.to_vec()),
                        );
                        return Ok(Pumped {
                            produced,
                            finish,
                            decode_ms,
                            draft_accepted: draft_n.and(draft_accepted),
                            draft_n,
                            pulled_back: false,
                            emitted: tail,
                        });
                    }
                }
            }
        }
        let mut stream = prompt.to_vec();
        stream.extend(tail.iter().copied());
        self.bus
            .begin_release_imgs(slot, stream, prompt_imgs.map(|v| v.to_vec()));
        Ok(Pumped {
            produced: emitted.len(),
            finish: why.to_string(),
            decode_ms: 0.0,
            draft_accepted: None,
            draft_n: None,
            pulled_back: false,
            emitted: emitted.to_vec(),
        })
    }

    /// The first free slot, waiting for one. Their #1603: a busy flag with no owner is a leak,
    /// and the claim loop is where such a flag gets reaped - a frozen flag otherwise waits
    /// forever on a slot nothing will free.
    /// The one-shot claim of `pick_slot`'s wait: the free slot holding the prompt's
    /// start, or the oldest free one - or none, with a slot nobody is waiting for still
    /// a possibility. The waiting is the caller's (`admit`'s `reserve`), so it can hand
    /// the control lines back while it lasts (server.py's #1603).
    pub(crate) fn try_pick(&self, prompt: &[u32]) -> Option<usize> {
        self.try_pick_imgs(prompt, Some(&[]))
    }

    pub(crate) fn try_pick_imgs(
        &self,
        prompt: &[u32],
        prompt_imgs: Option<&[u64]>,
    ) -> Option<usize> {
        self.try_pick_imgs_for(None, prompt, prompt_imgs)
    }

    pub(crate) fn try_pick_imgs_for(
        &self,
        waiter_id: Option<u64>,
        prompt: &[u32],
        prompt_imgs: Option<&[u64]>,
    ) -> Option<usize> {
        self.bus
            .claim_slot_with_imgs_for(waiter_id, |free, busy, total| {
                let gs = if self.groups > 1 && total.is_multiple_of(self.groups) {
                    total / self.groups
                } else {
                    0
                };
                pick_slot_index_with_imgs(free, busy, total, self.groups, gs, prompt, prompt_imgs)
            })
    }
}

/// The port of `serve/server.py`'s slot choice: `free` is the free slots (index, held
/// conversation, last-use stamp) in index order, `busy` the busy indices, `total` the slot
/// count. `slot_groups`/`slot_gs` carry upstream's `slot_groups`/`slot_gs`: the group count,
/// and the pipeline stride when the engine actually steps a group's slots in one window -
/// `slot_gs == 0` means groups the engine does not pipeline (what `talus-server` always passes
/// today, since it learns groups only from `INFO batch_groups=`, which reports pipelined ones).
/// It is pure so the group-mode rules - which a non-grouped engine never exercises - stay
/// unit-testable.
///
/// Three regimes, as upstream. Pipelined groups: the conversation a pipelined slot holds is
/// not a conversation cache, so prefix scoring gives way to window economics - fill a hole
/// below a busy slot of the same group (it costs no extra row), then spread over the groups in
/// stage-first order. Non-pipelined groups keep prefix scoring but demand a prefix worth
/// unbalancing the groups for (512 tokens), then spread by fewest-busy-group. No groups at
/// all: any held prefix wins, else the free slot that holds nothing, oldest use first - so the
/// conversations other slots hold stay for their next turns.
pub(crate) type FreeSlot<'a> = (usize, &'a [u32], Option<&'a [u64]>, u64);

#[allow(dead_code)] // called directly by unit tests
pub(crate) fn pick_slot_index(
    free: &[(usize, &[u32], u64)],
    busy: &[usize],
    total: usize,
    slot_groups: usize,
    slot_gs: usize,
    prompt: &[u32],
) -> Option<usize> {
    let with_imgs: Vec<FreeSlot<'_>> = free
        .iter()
        .map(|(b, h, u)| (*b, *h, Some(&[][..]), *u))
        .collect();
    pick_slot_index_with_imgs(
        &with_imgs,
        busy,
        total,
        slot_groups,
        slot_gs,
        prompt,
        Some(&[]),
    )
}

pub(crate) fn pick_slot_index_with_imgs(
    free: &[FreeSlot<'_>],
    busy: &[usize],
    total: usize,
    slot_groups: usize,
    slot_gs: usize,
    prompt: &[u32],
    prompt_imgs: Option<&[u64]>,
) -> Option<usize> {
    if free.is_empty() {
        return None;
    }
    // A group count that does not divide the slot count is no grouping at all, as upstream's
    // start-up check demands; `stride` then degenerates and the branch flag says non-pipelined.
    let groups = if slot_groups > 1 && total.is_multiple_of(slot_groups) {
        slot_groups
    } else {
        1
    };
    let stride = total / groups;
    let pipelined = groups > 1 && slot_gs > 0;
    // The order that spreads across the pipeline's groups first: all of stage 0, then stage 1:
    // 0, gs, 2gs.., then 1, gs+1, ... For one group this is just the natural order.
    let order: Vec<usize> = if groups > 1 {
        (0..stride)
            .flat_map(|t| (0..groups).map(move |g| g * stride + t))
            .collect()
    } else {
        (0..total).collect()
    };
    let in_order = |b: usize| order.iter().position(|x| *x == b).unwrap_or(usize::MAX);
    let free: Vec<FreeSlot<'_>> = {
        let mut f: Vec<FreeSlot<'_>> = free.to_vec();
        f.sort_by_key(|(b, _, _, _)| in_order(*b));
        f
    };
    if pipelined {
        // A pipelined group's window spans its slots up to its last busy one, so a free slot
        // below a busy one of its group costs no extra row.
        let fills_hole = |b: usize| {
            let g0 = b - b % stride;
            (b + 1..g0 + stride).any(|x| busy.contains(&x))
        };
        return free
            .iter()
            .min_by_key(|(b, _, _, _)| (usize::from(!fills_hole(*b)), in_order(*b)))
            .map(|(b, _, _, _)| *b);
    }
    let held_prefix = |h: &[u32], h_imgs: Option<&[u64]>| -> usize {
        let Some(req_imgs) = prompt_imgs else {
            return 0;
        };
        let Some(slot_imgs) = h_imgs else {
            return 0;
        };
        if h.is_empty() || prompt.len() < 2 {
            return 0;
        }
        if h.len() < prompt.len()
            && prompt[..h.len()] == *h
            && req_imgs.len() >= slot_imgs.len()
            && req_imgs[..slot_imgs.len()] == *slot_imgs
        {
            return h.len();
        }
        // Longer held sequence (e.g. a completed turn + reply in this slot) can roll back to an
        // in-slot checkpoint when it shares a substantial prompt prefix, preserving both KV reuse
        // and captured batch HIP graph affinity.
        if h.len() > prompt.len() && req_imgs == slot_imgs {
            let lcp = h
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if lcp >= 16 {
                return lcp.min(prompt.len() - 1);
            }
        }
        0
    };
    let best = free
        .iter()
        .max_by_key(|(b, held, held_imgs, _)| {
            (
                held_prefix(held, *held_imgs),
                std::cmp::Reverse(in_order(*b)),
            )
        })
        .copied()
        .expect("free is not empty");
    if held_prefix(best.1, best.2) >= if groups > 1 { 512 } else { 1 } {
        return Some(best.0);
    }
    let busy_in = |b: usize| -> usize {
        if groups <= 1 {
            return 0;
        }
        let g = b / stride;
        busy.iter().filter(|x| **x / stride == g).count()
    };
    free.iter()
        .min_by_key(|(b, held, _, used)| {
            (
                busy_in(*b),
                usize::from(!held.is_empty()),
                if held.is_empty() { *b as u64 } else { *used },
            )
        })
        .map(|(b, _, _, _)| *b)
}

/// What a slot holds after feeding `emitted` on top of `prompt`: all of it but the last token
/// (the engine's cache keeps a prompt plus all but the final token) - and nothing at all on a
/// `nonfinite` BDONE, which dropped the slot's state (their #879).
fn slot_holds(prompt: &[u32], emitted: &[u32], finish: &str) -> Vec<u32> {
    if prompt.is_empty() || finish == "nonfinite" {
        return Vec::new();
    }
    let mut all = prompt.to_vec();
    all.extend(emitted.iter().copied());
    all.pop();
    all
}

fn engine_gone() -> EngineError {
    EngineError::EngineDied("the engine process ended unexpectedly".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Engine, EngineTimings, GenerateRequest, ScriptedMockEngine};
    use crate::tokenizer::{ByteTokenizer, ID_IM_END};

    fn request(max_new: usize) -> GenerateRequest {
        GenerateRequest {
            prompt_ids: (100..116u32).collect(),
            max_new_tokens: max_new,
            sampling: crate::engine::SamplingParams::default(),
            stop_tokens: Vec::new(),
            stop_strings: Vec::new(),
            embeddings: None,
            img_keys: None,
            raw_frame: None,
            lens: Vec::new(),
            img_px: None,
            vid_keys: None,
            vid_frames: None,
            vid_pad: None,
        }
    }

    /// A request with `plen` prompt tokens - enough of a difference from the stock
    /// 16 for the give-way rule (`lens[shorter] * 2 <= longer`) to want one.
    fn request_len(max_new: usize, plen: usize) -> GenerateRequest {
        GenerateRequest {
            prompt_ids: (100..(100 + plen as u32)).collect(),
            ..request(max_new)
        }
    }

    fn mock(n: usize) -> ScriptedMockEngine {
        let m = ScriptedMockEngine::new(ByteTokenizer::default());
        m.set_batch_slots(n);
        m
    }

    fn run(m: &ScriptedMockEngine, max_new: usize) -> (Vec<u32>, EngineTimings) {
        run_req(m, request(max_new))
    }

    fn run_req(m: &ScriptedMockEngine, req: GenerateRequest) -> (Vec<u32>, EngineTimings) {
        let mut toks = Vec::new();
        let timings = m
            .generate(
                &req,
                Arc::new(AtomicBool::new(false)),
                &mut |t| {
                    toks.push(t);
                    true
                },
                &mut |_, _| {},
            )
            .expect("the batch request completes");
        (toks, timings)
    }

    /// A plain claim of any free slot: the picker with no preference, for tests that only
    /// want to know a slot was released.
    fn take_free(bus: &crate::engine::EngineBus) -> Option<usize> {
        bus.claim_slot_with(|free, _, _| free.first().map(|(s, _, _)| *s))
    }

    fn held(m: &ScriptedMockEngine, slot: usize) -> Vec<u32> {
        m.batch_bus().unwrap().slot_held(slot)
    }

    #[test]
    fn admit_happy_path_runs_the_slot_to_its_bdone() {
        let m = mock(2);
        m.set_batch_scripts(vec![vec![10, 11, 12, 13]]);
        let (toks, t) = run(&m, 4);
        assert_eq!(toks, vec![10, 11, 12, 13]);
        assert_eq!(t.finish_reason, "length");
        assert_eq!(t.predicted_n, 4);
        // The slot keeps the conversation but the last token - the engine's cache rule.
        assert_eq!(held(&m, 0).len(), request(4).prompt_ids.len() + 3);
        // Free again for the next request.
        assert_eq!(take_free(&m.batch_bus().unwrap()), Some(0));
    }

    #[test]
    fn slot_stop_token_is_suppressed_and_the_slot_holds_it_not() {
        let m = mock(2);
        m.set_batch_scripts(vec![vec![10, 11, ID_IM_END]]);
        let (toks, t) = run(&m, 8);
        assert_eq!(toks, vec![10, 11]); // the stop token rides `BDONE`, never the stream
        assert_eq!(t.finish_reason, "stop");
        assert_eq!(t.predicted_n, 2);
        assert_eq!(held(&m, 0).len(), request(8).prompt_ids.len() + 2);
        assert_eq!(take_free(&m.batch_bus().unwrap()), Some(0));
    }

    #[test]
    fn cont_zero_admission_frees_the_slot_itself() {
        let m = mock(2);
        m.set_batch_scripts(vec![vec![ID_IM_END]]);
        let (toks, t) = run(&m, 4);
        assert!(toks.is_empty()); // a stop admission is suppressed on the way in
        assert_eq!(t.finish_reason, "stop");
        assert_eq!(t.predicted_n, 0);
        // prompt + one token, less the last: the prompt is what the slot still holds.
        assert_eq!(held(&m, 0), request(4).prompt_ids);
        assert_eq!(take_free(&m.batch_bus().unwrap()), Some(0));
    }

    #[test]
    fn bgen_refusal_parks_the_slot_and_retries_another() {
        let m = mock(2);
        m.batch_bus().unwrap().set_slot_knobs(
            std::time::Duration::from_secs(3),
            std::time::Duration::from_millis(20),
        );
        m.seed_batch_refusals(1);
        m.set_batch_scripts(vec![vec![10, 11, ID_IM_END]]);
        let (toks, t) = run(&m, 8);
        assert_eq!(toks, vec![10, 11]);
        assert_eq!(t.finish_reason, "stop");
        // The refusal parked slot 0; the retry ran on slot 1, and slot 0 holds nothing.
        assert_eq!(held(&m, 1).len(), request(8).prompt_ids.len() + 2);
        assert!(held(&m, 0).is_empty());
    }

    #[test]
    fn consumer_abort_hands_the_slot_to_the_router_and_reports_cancel() {
        let m = mock(2);
        m.set_batch_pace_ms(30);
        m.set_batch_scripts(vec![vec![10, 11, 12, 13, 14, 15, 16]]);
        let mut toks = Vec::new();
        let t = m
            .generate(
                &request(20),
                Arc::new(AtomicBool::new(false)),
                &mut |t| {
                    toks.push(t);
                    t != 11 // yield 10 and 11, then leave - the pump `BSTOP`s and lets go
                },
                &mut |_, _| {},
            )
            .expect("the aborted request still ends in a BDONE");
        assert_eq!(toks, vec![10, 11]);
        assert_eq!(t.finish_reason, "cancel");
        // Freed without ever reading the slot's remaining lines: the router took them.
        assert_eq!(take_free(&m.batch_bus().unwrap()), Some(0));
    }

    #[test]
    fn router_finishes_a_releasing_slot_at_its_bdone() {
        let (bus, feeder) = EngineBus::manual(1);
        assert_eq!(take_free(&bus), Some(0));
        // The consumer left with 1,2,3 seen; the engine is still feeding the slot.
        assert!(!bus.begin_release(0, vec![1, 2, 3]));
        feeder.push("BT 0 4");
        assert!(
            bus.slot_held(0).is_empty(),
            "held only settles at the BDONE"
        );
        feeder.push("BDONE 0 4 stop 1.0");
        // 1,2,3 carried over, 4 swallowed from the wire, less the last one.
        assert_eq!(bus.slot_held(0), vec![1, 2, 3]);
        assert_eq!(take_free(&bus), Some(0));
    }

    #[test]
    fn router_drops_everything_on_a_nonfinite_bdone() {
        let (bus, feeder) = EngineBus::manual(1);
        assert_eq!(take_free(&bus), Some(0));
        assert!(!bus.begin_release(0, vec![1, 2]));
        feeder.push("BT 0 3");
        feeder.push("BDONE 0 3 nonfinite 1.0");
        assert!(bus.slot_held(0).is_empty()); // their #879: the slot's state is gone
        assert_eq!(take_free(&bus), Some(0));
    }

    #[test]
    fn a_resume_keeps_the_stream_its_own_counters() {
        // BYIELD hands the slot to another conversation, but the parked
        // stream is still the same stream: what it produced by the yield
        // is still what it produced. When the resume branch cleared the
        // produced count, every re-admission read `decoding, 0, -` until
        // its first post-yield token, and re-arming the decode clock made
        // the next sample divide the whole stream's tokens by the seconds
        // since its return.
        let (bus, feeder) = EngineBus::manual(1);
        assert_eq!(take_free(&bus), Some(0));
        bus.mark_slot_active(0, 120);
        for _ in 0..5 {
            feeder.push("BT 0 11");
        }
        std::thread::sleep(std::time::Duration::from_millis(80));
        let tele = bus.slot_live_telemetry();
        assert_eq!(tele[0].status, "decoding");
        assert!(
            tele[0].decode_tps.is_some(),
            "a decoding stream shows a rate"
        );
        let produced = tele[0].gen_tokens;
        feeder.push("BPRESUME 0");
        std::thread::sleep(std::time::Duration::from_millis(80));
        let tele = bus.slot_live_telemetry();
        assert_eq!(
            tele[0].status, "decoding",
            "a resume does not claim prefill"
        );
        assert_eq!(
            tele[0].gen_tokens, produced,
            "the produced count survives the yield"
        );
        assert!(
            tele[0].decode_tps.is_some(),
            "and so does its rate, never a dash"
        );
    }

    #[test]
    fn a_prefill_rate_holds_its_last_figure_into_the_decode_phase() {
        // The intake rate died at the first token: through the whole answer
        // the column read a dash, and what the prefill ran at became
        // something to remember.  It now holds its final figure the way the
        // decode rate does - shaded as history by the pane's own rule - and
        // goes when the stream does.
        let (bus, feeder) = EngineBus::manual(1);
        assert_eq!(take_free(&bus), Some(0));
        bus.mark_slot_active(0, 600);
        feeder.push("BPP 0 400 600 12 4000");
        std::thread::sleep(std::time::Duration::from_millis(80));
        let tele = bus.slot_live_telemetry();
        assert_eq!(tele[0].status, "prefill");
        assert!(
            tele[0].prompt_tps.is_some(),
            "the gauge runs live while the prefill does"
        );

        // The first token closes the prefill window; the figure does not.
        feeder.push("BT 0 10");
        let tele = bus.slot_live_telemetry();
        assert_eq!(tele[0].status, "decoding");
        assert!(
            tele[0].prompt_tps.is_some(),
            "the prefill rate outlives its own window, never a dash"
        );

        // The hold belongs to the stream that measured it: idle sheds it,
        // and a fresh stream would have found it cleared at BPADMIT anyway.
        feeder.push("BDONE 0 40 stop 1000.0");
        bus.release_done(0, vec![10]);
        assert_eq!(bus.slot_live_telemetry()[0].prompt_tps, None);
    }

    #[test]
    fn a_yield_re_admit_during_the_answer_keeps_the_prefill_figure() {
        // A long answer is yield-choreographed: the leg departs and
        // re-enters the engine under `BPADMIT`, and the re-entry
        // once cleared the held prefill figure it followed - the
        // wipe that outlived every earlier fix because no synthetic
        // replay emitted a decode-side admit, and the in-process
        // wire never crossed a terminal where one could be watched.
        // The re-admit rightly restarts the answer's count and
        // clock; the prompt's measurement is not up for re-adoption.
        let (bus, feeder) = EngineBus::manual(1);
        assert_eq!(take_free(&bus), Some(0));
        bus.mark_slot_active(0, 600);
        feeder.push("BPP 0 400 600 12 4000");
        std::thread::sleep(std::time::Duration::from_millis(80));
        feeder.push("BPT 0 10");
        let held = bus.slot_live_telemetry()[0].prompt_tps;
        assert!(held.is_some(), "the flip stamps the figure once");

        // The same leg re-enters: a fresh answer window, the same
        // completed prefill behind it.
        feeder.push("BPADMIT 0 0");
        feeder.push("BT 0 11");
        let tele = bus.slot_live_telemetry();
        assert_eq!(tele[0].status, "decoding");
        assert_eq!(
            tele[0].prompt_tps, held,
            "a re-admit of the leg is not a new owner of its history"
        );
    }

    #[test]
    fn a_silent_restore_holds_its_wall_window_after_an_early_flip() {
        // The real restore wire speaks `BPT` a breath before `BPDONE`,
        // so the phase is over - with the gauge still silent and
        // pf_ms a measured nothing - before the commit line arrives.
        // The hold must still materialise: the engine's count over
        // the admit-to-commit wall, its zero window speaking for a
        // restore that timed no chunks.
        let (bus, feeder) = EngineBus::manual(1);
        assert_eq!(take_free(&bus), Some(0));
        bus.mark_slot_active(0, 170_000);
        std::thread::sleep(std::time::Duration::from_millis(120));
        feeder.push("BPT 0 712");
        feeder.push("BPDONE 0 170000 0.0 0.0 stop 0 170000");
        let tele = bus.slot_live_telemetry();
        assert_eq!(tele[0].status, "decoding");
        let held = tele[0]
            .prompt_tps
            .expect("the commit fills a hold the token line left empty");
        assert!(
            held > 100_000.0,
            "a sub-second 170K restore reads replay-fast"
        );
    }

    #[test]
    fn the_gauge_divides_only_the_tokens_that_crossed_the_window() {
        // A cache-hit leg is recounted into existence: BPRESUME's
        // census says how many tokens the checkpoint brought in rather
        // than the stream streamed, and they never traverse the window
        // the old numerator divided them by.  The fleet lived by that
        // fiction - 2.3x hardware on a 56%-hit leg, 25x on a 96% one,
        // the 98,436 t/s the pane held all the way through a decode -
        // while the engine's own <tps> print had been subtracting the
        // resume for years.
        let (bus, feeder) = EngineBus::manual(1);
        assert_eq!(take_free(&bus), Some(0));
        bus.mark_slot_active(0, 4000);
        feeder.push("BPRESUME 0 3900");
        std::thread::sleep(std::time::Duration::from_millis(80));
        feeder.push("BPP 0 4000 4000 90 4000");
        let tele = bus.slot_live_telemetry();
        assert_eq!(tele[0].status, "prefill");
        let rate = tele[0]
            .prompt_tps
            .expect("the gauge runs on the fresh count");
        assert!(
            rate < 2_600.0,
            "100 fresh tokens, not 4000 recounted: {rate}"
        );
        assert!(
            rate > 300.0,
            "and a real numerator, not a starved one: {rate}"
        );
    }

    #[test]
    fn the_commit_census_rates_the_window_not_the_headstart() {
        // The commit closes with the engine's own division of the leg:
        // <resume> rode in with the checkpoint, <fresh> crossed the
        // window.  A restore's total divided by its wall is how a
        // 176K-token leg commits at 1.5M t/s on the wire and a pane
        // with replay latitude is obliged to print it as history.
        let (bus, feeder) = EngineBus::manual(1);
        assert_eq!(take_free(&bus), Some(0));
        bus.mark_slot_active(0, 176_000);
        std::thread::sleep(std::time::Duration::from_millis(120));
        feeder.push("BPT 0 712");
        feeder.push("BPDONE 0 176000 0.0 0.0 stop 169000 7000");
        let tele = bus.slot_live_telemetry();
        assert_eq!(tele[0].status, "decoding");
        let held = tele[0].prompt_tps.expect("the census fills the hold");
        assert!(
            held < 250_000.0,
            "7000 fresh over ~0.12s, not 176000: {held}"
        );
        assert!(
            held > 15_000.0,
            "genuinely fresh, not a zeroed column: {held}"
        );
    }

    #[test]
    fn the_stream_end_boundary_forgets_what_the_re_admit_may_keep() {
        // A re-admit is not a new owner of the held figure - that was
        // 05f358b - but BDONE is the leg's funeral, and the boundary
        // cannot stop at the mercy.  The next stream's claim arrives
        // while the slot is still active on the wire; without a grave
        // marker here, its column would wear the predecessor through
        // the gap, which is what the BPADMIT wipe this replaced had
        // been doing by brute force, legs of their own included.
        let (bus, feeder) = EngineBus::manual(1);
        assert_eq!(take_free(&bus), Some(0));
        bus.mark_slot_active(0, 600);
        feeder.push("BPP 0 400 600 12 4000");
        std::thread::sleep(std::time::Duration::from_millis(80));
        feeder.push("BPT 0 10");
        assert!(
            bus.slot_live_telemetry()[0].prompt_tps.is_some(),
            "stamped once"
        );
        feeder.push("BDONE 0 12 stop 500.0");
        let tele = bus.slot_live_telemetry();
        assert_eq!(tele[0].status, "decoding");
        assert_eq!(
            tele[0].prompt_tps, None,
            "BDONE is where a held figure's owner actually dies"
        );
    }

    #[test]
    fn a_restore_prefill_holds_the_engine_own_commit_figure() {
        // A checkpoint restore commits atomically: no progress line ever
        // speaks, our clock gauge never runs, and a hold built solely from
        // samples denies a prefill that genuinely happened - the dash that
        // outlived every other fix, riding on every cache-warm turn there
        // was.  The commit line itself carries the engine's measurement,
        // tokens over its own milliseconds, and that figure is as
        // server-side single-measurement as any gauge's.
        let (bus, feeder) = EngineBus::manual(1);
        assert_eq!(take_free(&bus), Some(0));
        bus.mark_slot_active(0, 120_000);
        feeder.push("BPDONE 0 120000 900.5 0.0 stop 0 120000");
        let tele = bus.slot_live_telemetry();
        assert_eq!(tele[0].status, "decoding");
        let held = tele[0]
            .prompt_tps
            .expect("the commit's own figure survives into the answer");
        assert!(
            (held - 120_000.0 * 1000.0 / 900.5).abs() < 1e-6,
            "held at the engine's figure, not a recomputation"
        );
    }

    #[test]
    fn a_decoding_leg_does_not_rewrite_its_own_prefill_history() {
        // The held rate is a measurement of a finished phase, so the
        // figure freezes when the phase does: a number that changes is
        // being measured now, and nothing prefill-shaped runs during
        // an answer.  The flip sites once filled the hold on every
        // token line, which turned the held figure into a live divide
        // of decode tokens by the stale prefill clock - a second
        // decode rate wearing prefill's clothes, seen live as
        // `prefill 28 t/s` chasing `decode 28.3 t/s` down a row.
        let (bus, feeder) = EngineBus::manual(1);
        assert_eq!(take_free(&bus), Some(0));
        bus.mark_slot_active(0, 600);
        feeder.push("BPP 0 400 600 12 4000");
        std::thread::sleep(std::time::Duration::from_millis(80));

        // A first token without a commit line leaves the prefill clock
        // armed; the hold freezes at the flip all the same.
        feeder.push("BPT 0 10");
        let held = bus.slot_live_telemetry()[0].prompt_tps;
        assert!(held.is_some(), "the flip stamps the figure once");

        // Later tokens belong to the answer.  They may not touch it.
        std::thread::sleep(std::time::Duration::from_millis(200));
        feeder.push("BT 0 11");
        feeder.push("BT 0 12");
        let tele = bus.slot_live_telemetry();
        assert_eq!(tele[0].status, "decoding");
        assert_eq!(
            tele[0].prompt_tps, held,
            "a held prefill figure is history, not a live gauge"
        );
    }

    #[test]
    fn logprobs_requests_stay_off_the_slots() {
        // The mock gates like the stdio engine: `L` lines carry no slot number, so a request
        // that wants them never admits - and a batch script left waiting proves no slot ran.
        let m = mock(2);
        m.set_batch_scripts(vec![vec![10, 11, ID_IM_END]]);
        let mut req = request(8);
        req.sampling.logprobs = Some(3);
        let (toks, _) = run_req(&m, req);
        assert!(!toks.is_empty(), "the solo mock path answered it");
        assert!(held(&m, 0).is_empty() && held(&m, 1).is_empty());
    }

    #[test]
    fn eof_poisons_after_the_queues_drain() {
        let (bus, feeder) = EngineBus::manual(1);
        feeder.push("DONE 1 4 2.0 1.0 stop 0 0 0 0 0 0 0 0.0 0 0");
        feeder.close();
        assert!(matches!(
            bus.recv_ctl(Some(std::time::Duration::from_millis(50))),
            Ok(BusLine::Line(_))
        ));
        assert!(matches!(
            bus.recv_ctl(Some(std::time::Duration::from_millis(50))),
            Ok(BusLine::Ended)
        ));
    }

    #[test]
    fn slot_picker_distinguishes_image_keys_when_tokens_match() {
        let free = [
            (0usize, &[1u32, 2, 3][..], Some(&[0xaaaau64][..]), 1u64),
            (1usize, &[1u32, 2, 3][..], Some(&[0xbbbbu64][..]), 2u64),
            (2usize, &[][..], Some(&[][..]), 0u64),
        ];
        // Matches slot 1's image key even though slot 0 has identical tokens and older stamp.
        assert_eq!(
            pick_slot_index_with_imgs(&free, &[], 3, 1, 0, &[1, 2, 3, 4], Some(&[0xbbbb])),
            Some(1)
        );
        // Multi-turn extension adding a second image keeps slot 0's prefix match.
        assert_eq!(
            pick_slot_index_with_imgs(&free, &[], 3, 1, 0, &[1, 2, 3, 4], Some(&[0xaaaa, 0xcccc])),
            Some(0)
        );
        // Different image key with identical tokens must not reuse slot 0 or 1; picks empty slot 2.
        assert_eq!(
            pick_slot_index_with_imgs(&free, &[], 3, 1, 0, &[1, 2, 3, 4], Some(&[0xdddd])),
            Some(2)
        );
        // Text-only request must not reuse an image-holding slot even if tokens match.
        assert_eq!(
            pick_slot_index_with_imgs(&free, &[], 3, 1, 0, &[1, 2, 3, 4], Some(&[])),
            Some(2)
        );
        // Untagged vision request (`None`) never matches any slot by prefix.
        assert_eq!(
            pick_slot_index_with_imgs(&free, &[], 3, 1, 0, &[1, 2, 3, 4], None),
            Some(2)
        );
    }

    #[test]
    fn bus_tracks_and_clears_held_image_keys() {
        let (bus, feeder) = EngineBus::manual(2);
        assert_eq!(
            bus.claim_slot_with_imgs(|free, _, _| free.first().map(|(s, _, _, _)| *s)),
            Some(0)
        );
        bus.release_done_imgs(0, vec![10, 11, 12], Some(vec![0x1234]));
        // Only slot 0 matches key 0x1234; key 0x5678 skips slot 0 and picks free slot 1.
        let pick = |imgs: Option<&[u64]>| {
            bus.claim_slot_with_imgs(|free, busy, total| {
                pick_slot_index_with_imgs(free, busy, total, 1, 0, &[10, 11, 12, 13], imgs)
            })
        };
        assert_eq!(pick(Some(&[0x5678])), Some(1));
        assert_eq!(pick(Some(&[0x1234])), Some(0));
        // Aborting slot 0 carries held_imgs through begin_release_imgs -> BDONE -> finish_release.
        assert!(!bus.begin_release_imgs(0, vec![10, 11, 12], Some(vec![0x1234])));
        feeder.push("BT 0 13");
        feeder.push("BDONE 0 4 stop 1.0");
        assert_eq!(pick(Some(&[0x1234])), Some(0));
        // nonfinite BDONE drops both held tokens and held_imgs.
        assert!(!bus.begin_release_imgs(0, vec![10, 11, 12], Some(vec![0x1234])));
        feeder.push("BDONE 0 1 nonfinite 1.0");
        assert_eq!(pick(Some(&[0x1234])), Some(0));
        assert!(bus.slot_held(0).is_empty());
    }

    #[test]
    fn the_slot_choice_takes_the_held_conversation_prefix() {
        let empty = Vec::<u32>::new();
        let ha = vec![7u32, 8, 9];
        let free = vec![(0usize, empty.as_slice(), 1u64), (1, ha.as_slice(), 2)];
        // A held start of the prompt wins, whatever else the slots hold.
        assert_eq!(
            pick_slot_index(&free, &[], 2, 1, 0, &[7, 8, 9, 10]),
            Some(1)
        );
        // A hold equal to the prompt is not a prefix (the engine reads nothing then - their
        // rule, kept): the empty slot gets the request instead.
        assert_eq!(pick_slot_index(&free, &[], 2, 1, 0, &[7, 8, 9]), Some(0));
        // No prefix: prefer the slot that holds nothing, then the one used longest ago.
        let h5 = vec![5u32];
        let h9 = vec![9u32];
        let free = vec![
            (0usize, h5.as_slice(), 9u64),
            (1, h9.as_slice(), 3),
            (2, empty.as_slice(), 7),
        ];
        assert_eq!(pick_slot_index(&free, &[], 3, 1, 0, &[7, 7]), Some(2));
        let free = vec![(0usize, h5.as_slice(), 9u64), (1, h9.as_slice(), 3)];
        assert_eq!(pick_slot_index(&free, &[], 2, 1, 0, &[7, 7]), Some(1));
        // Among empty slots, prefer the lowest slot index (e.g. slot 0 after reset/nonfinite)
        // instead of waking up an untouched lazy slot.
        let free = vec![(0usize, empty.as_slice(), 5u64), (1, empty.as_slice(), 0)];
        assert_eq!(pick_slot_index(&free, &[], 2, 1, 0, &[7, 7]), Some(0));
        assert_eq!(pick_slot_index(&[], &[], 2, 1, 0, &[7, 7]), None);
        // A longer held sequence (previous turn + reply) sharing a >=16-token prefix reuses the
        // same slot so in-slot checkpoints and captured batch HIP graphs stay hot.
        let p20: Vec<u32> = (100..120).collect();
        let mut h_long = p20.clone();
        h_long.extend(200..260);
        let free = vec![(0usize, h_long.as_slice(), 5u64), (1, empty.as_slice(), 1)];
        assert_eq!(pick_slot_index(&free, &[], 2, 1, 0, &p20), Some(0));
    }

    #[test]
    fn the_slot_choice_follows_the_pipeline_group_rules() {
        let empty = Vec::<u32>::new();
        fn slot(idx: usize, held: &[u32]) -> (usize, &[u32], u64) {
            (idx, held, 0)
        }
        // Pipelined groups (total 4, groups 2): a free slot under a busy one of its group
        // joins the busy slot's window for free - the hole beats the spread order.
        let f = vec![slot(0, &empty), slot(1, &empty), slot(2, &empty)];
        assert_eq!(pick_slot_index(&f, &[3], 4, 2, 2, &[1]), Some(2));
        // No holes: spread stage-first (order 0, 2, 1, 3).
        let f = vec![slot(1, &empty), slot(2, &empty), slot(3, &empty)];
        assert_eq!(pick_slot_index(&f, &[0], 4, 2, 2, &[1]), Some(2));
        // Pipelined holds are no conversation cache: a perfect prefix loses to group economics.
        let ha = vec![1u32, 2];
        let f = vec![slot(1, &ha), slot(2, &empty)];
        assert_eq!(pick_slot_index(&f, &[0, 3], 4, 2, 2, &[1, 2, 3]), Some(2));
        // Non-pipelined groups demand a 512-token prefix before unbalancing the groups: 4 lose.
        let f = vec![slot(0, &ha), slot(2, &empty)];
        assert_eq!(pick_slot_index(&f, &[1, 3], 4, 2, 0, &[1, 2, 3]), Some(2));
        // ... and take the prefix when it is worth it.
        let long = (0..512u32).collect::<Vec<_>>();
        let prompt = (0..600u32).collect::<Vec<_>>();
        let f = vec![(1usize, long.as_slice(), 0u64), (2, empty.as_slice(), 1)];
        assert_eq!(pick_slot_index(&f, &[0, 3], 4, 2, 0, &prompt), Some(1));
        // A group count that does not divide the slots is no grouping at all.
        let f = vec![slot(0, &ha), slot(1, &empty)];
        assert_eq!(pick_slot_index(&f, &[], 2, 3, 1, &[1, 2, 3]), Some(0));
    }

    #[test]
    fn the_next_turn_lands_on_the_slot_that_holds_the_conversation() {
        let m = mock(2);
        m.set_batch_scripts(vec![vec![10, 11], vec![20, 21], vec![30, 31]]);
        // Two conversations, first turns: the second goes to the slot still empty, not the
        // one holding the other conversation.
        let (a1, _) = run(&m, 2); // slot 0: prompt 100..116 plus 10, 11 (minus the last held)
        let mut req_b = request(2);
        req_b.prompt_ids = (200u32..216).collect();
        run_req(&m, req_b.clone()); // slot 1: it was the one holding nothing
        let held_0 = held(&m, 0);
        let held_1 = held(&m, 1);
        // Conversation A's next turn: its prompt must admit on slot 0, the slot holding it.
        let mut turn2 = request(2);
        turn2.prompt_ids = (100u32..116)
            .chain(a1.iter().copied())
            .chain([999])
            .collect();
        let (_, _) = run_req(&m, turn2);
        assert!(
            held(&m, 0).starts_with(&held_0[..5]) && held(&m, 0).len() > held_0.len(),
            "A's slot absorbed the turn: held grew from {held_0:?}"
        );
        assert_eq!(
            held(&m, 1),
            held_1,
            "the other slot's conversation stayed put"
        );
        assert_eq!(
            held(&m, 0).last().copied(),
            Some(30),
            "the turn's own leg rode A's slot"
        );
    }

    // The solo-if-idle policy (`parallel_solo`): a request that finds the engine to itself
    // runs on the control lines, and an arrival's very queueing evicts it into a slot. These
    // drive the mock's mirrored policy; the wire behaviour they pin is the real engine's.

    #[test]
    fn parallel_solo_runs_an_undisturbed_leg_on_the_control_lines() {
        let m = mock(2);
        m.set_parallel_solo(true);
        m.set_batch_scripts(vec![vec![200, 201, ID_IM_END]]);
        let (toks, t) = run(&m, 10);
        // The leg ended on its stop token with no eviction and no second leg: nothing rode a
        // slot, and the finish is the leg's own. The stop token itself is suppressed, as any
        // leg that ends on one (the batch window does the same).
        assert_eq!(toks, vec![200, 201]);
        assert_eq!(t.finish_reason, "stop");
    }

    #[test]
    fn an_arrival_evicts_a_solo_leg_and_it_continues_in_a_slot() {
        let m = std::sync::Arc::new(mock(2));
        m.set_parallel_solo(true);
        // A paced leg gives the test a real mid-stream window; the scripts are long and the
        // budget generous so the arrival lands (and the promotion leg still ends on
        // `length`) even when a full test suite keeps the box busy.
        m.set_batch_pace_ms(20);
        // Script order on the mock's wire: A's `GEN` leg, A's promoted `BGEN`, B's `BGEN`.
        let a1: Vec<u32> = (200..230).collect();
        let a2: Vec<u32> = (230..240).chain(std::iter::once(ID_IM_END)).collect();
        m.set_batch_scripts(vec![a1.clone(), a2.clone(), vec![300, 301, 302, ID_IM_END]]);
        let seen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let a = {
            let m = m.clone();
            let seen = seen.clone();
            std::thread::spawn(move || {
                let mut toks = Vec::new();
                let t = m
                    .generate(
                        &request(28),
                        Arc::new(AtomicBool::new(false)),
                        &mut |x| {
                            toks.push(x);
                            seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            true
                        },
                        &mut |_, _| {},
                    )
                    .expect("the evicted request completes");
                (toks, t)
            })
        };
        // Wait for A genuinely mid-read - its second token is on the wire - rather than
        // trusting a sleep: B's queueing alone is the eviction trigger.
        let parked = std::time::Instant::now();
        while seen.load(std::sync::atomic::Ordering::SeqCst) < 2
            && parked.elapsed() < std::time::Duration::from_millis(300)
        {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let b_start = std::time::Instant::now();
        let (b_toks, _) = run(&m, 4);
        let b_elapsed = b_start.elapsed();
        let (a_toks, a) = a.join().expect("A's thread lands");

        // The promotion rode A's grown prompt (ids plus what the solo leg emitted), so no
        // token doubled: the stream is A's script from its start through the emitted point,
        // then the slot window's - contiguous, since the promotion continued the exchange.
        // Where the legs met is timing's choice, not the test's; the scripts are disjoint
        // ranges, so the consumer's stream shows the split exactly.
        let cut = match a_toks.iter().position(|&t| t == 230) {
            Some(c) => c,
            None => panic!("no 230; stream={a_toks:?} finish={}", a.finish_reason),
        };
        assert_eq!(&a_toks[..cut], &a1[..cut], "the solo leg's emitted tokens");
        assert_eq!(
            &a_toks[cut..],
            &a2[..a2.len() - 1],
            "the promoted leg continues the script"
        );
        // The promoted leg's window ends on a stop token, and its budget covers it: the
        // exchange's finish is that stop - never the hand-over's `cancel`, never a stray.
        assert_eq!(a.finish_reason, "stop");
        assert_eq!(b_toks, vec![300, 301, 302]); // the window's stop token is suppressed
                                                 // Had A not given way, B's admission could not have been answered before A's whole
                                                 // leg drained (its `proc`-equivalent rides the promotion).
        assert!(
            b_elapsed < std::time::Duration::from_millis(500),
            "the solo leg did not give way: B waited {b_elapsed:?}"
        );
    }

    #[test]
    fn a_slot_left_alone_pulls_its_leg_back_to_the_solo_path() {
        let m = std::sync::Arc::new(mock(2));
        m.set_parallel_solo(true);
        m.set_batch_pace_ms(20);
        // Script order on the wire: A's evicted `GEN`, A's promoted `BGEN` (which the
        // pull-back ends with a `BSTOP` once B's slot frees), B's short `BGEN`, then
        // A's pull-back `GEN` - which finishes the exchange on the control lines.
        let a1: Vec<u32> = (200..230).collect();
        let a2: Vec<u32> = (250..280).collect();
        let a3: Vec<u32> = vec![400, 401, 402, ID_IM_END];
        m.set_batch_scripts(vec![
            a1.clone(),
            a2.clone(),
            vec![300, 301, 302],
            a3.clone(),
        ]);
        let seen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let a = {
            let m = m.clone();
            let seen = seen.clone();
            std::thread::spawn(move || {
                let mut toks = Vec::new();
                let t = m
                    .generate(
                        &request(60),
                        Arc::new(AtomicBool::new(false)),
                        &mut |x| {
                            toks.push(x);
                            seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            true
                        },
                        &mut |_, _| {},
                    )
                    .expect("the pulled-back request completes");
                (toks, t)
            })
        };
        let parked = std::time::Instant::now();
        while seen.load(std::sync::atomic::Ordering::SeqCst) < 2
            && parked.elapsed() < std::time::Duration::from_millis(300)
        {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // B is the company A keeps in slots - and then leaves. Its leg is short, so
        // A's slot is on its own well before A's window could end on its own.
        let (b_toks, _) = run(&m, 4);
        let (a_toks, a) = a.join().expect("A's thread lands");

        // The hand-over point is timing's choice, not the test's; the third script is a
        // disjoint range, so the consumer's stream shows exactly where the pull-back
        // cut the slot window short.
        let back = match a_toks.iter().position(|&t| t == 400) {
            Some(c) => c,
            None => panic!("no pull-back: stream={a_toks:?} finish={}", a.finish_reason),
        };
        // Where the eviction cut the solo leg is timing's choice (as in the eviction
        // test), so the slot leg runs on a disjoint range; its own contiguity is what
        // the pull-back must preserve.
        assert_eq!(&a_toks[..2], &[200, 201], "the solo leg's tokens");
        let m0 = match a_toks.iter().position(|&t| t == 250) {
            Some(p) => p,
            None => panic!("no slot leg; stream={a_toks:?}"),
        };
        assert!(
            m0 >= 2,
            "the slot leg ran before the solo leg ended: {a_toks:?}"
        );
        assert!(back > m0, "the slot leg produced nothing to continue");
        assert!(
            back - m0 < a2.len(),
            "the slot window ended on its script, not the pull-back: {a_toks:?}"
        );
        for w in a_toks[m0..back].windows(2) {
            if w[1] != w[0] + 1 {
                panic!("slot leg not contiguous at {w:?}; stream={a_toks:?}");
            }
        }
        assert_eq!(
            &a_toks[back..back + 3],
            &[400, 401, 402],
            "the pull-back leg"
        );
        // The exchange ends with the pull-back leg, on the control lines: its stop
        // token - suppressed, as ever - is the stream's last word.
        assert_eq!(a.finish_reason, "stop");
        assert_eq!(
            &a_toks[..],
            &a_toks[..back + 3],
            "nothing after the stop token"
        );
        assert_eq!(b_toks, vec![300, 301, 302]);
    }

    #[test]
    fn a_shorter_arrival_parks_a_long_read_and_reopens_it_in_a_slot() {
        let m = std::sync::Arc::new(mock(2));
        m.set_parallel_solo(true);
        m.set_batch_pace_ms(20);
        m.set_yield_poll_ms(5);
        // Script order on the wire: A's solo leg - whose tokens never reach the
        // consumer, the read parks before its first token - then the two slot
        // admissions: the short request's, and A's continuation in the slot its
        // read parked in. (Which reaches the mock's wire first is the mock's
        // unfair mutex's choice; correctness is the same either way, so the
        // assertions below only pin the pairing.)
        m.set_batch_scripts(vec![
            vec![200, 201, 202],
            vec![300, 301, 302, ID_IM_END],
            vec![500, 501, 502, ID_IM_END],
            // A's continuation re-routed to the solo path when it finds its slot alone
            // (the pull-back): the same tokens, through the next script.
            vec![502, ID_IM_END],
        ]);
        let pps = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let a = {
            let m = m.clone();
            let pps = pps.clone();
            std::thread::spawn(move || {
                let mut toks = Vec::new();
                let t = m
                    .generate(
                        &request_len(60, 40),
                        Arc::new(AtomicBool::new(false)),
                        &mut |x| {
                            toks.push(x);
                            true
                        },
                        &mut |_, _| {
                            pps.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        },
                    )
                    .expect("the parked request completes");
                (toks, t)
            })
        };
        // A reads on the control lines; once its first chunk is reported, B
        // arrives - a prompt under half A's - and A gives way at the next one.
        let parked = std::time::Instant::now();
        while pps.load(std::sync::atomic::Ordering::SeqCst) < 1
            && parked.elapsed() < std::time::Duration::from_millis(500)
        {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let (b_toks, _) = run(&m, 8);
        let (a_toks, a) = a.join().expect("A's thread lands");

        // The pinned facts: the parked leg emitted nothing, both requests finish
        // whole in the slot protocol, and the exchange leaves no claim behind.
        assert!(
            !a_toks.iter().any(|t| *t >= 200 && *t < 300),
            "the parked read emitted its tokens: {a_toks:?}"
        );
        let park_reopened = a_toks.first() == Some(&500);
        assert!(
            park_reopened || a_toks.first() == Some(&300),
            "no slot leg after the park: {a_toks:?} finish={}",
            a.finish_reason
        );
        let (want_a, want_b): (&[u32], &[u32]) = if park_reopened {
            (&[500, 501, 502], &[300, 301, 302])
        } else {
            (&[300, 301, 302], &[500, 501, 502])
        };
        assert_eq!(&a_toks[..], want_a, "A's continuation");
        assert_eq!(&b_toks[..], want_b, "the short request");
        assert_eq!(a.finish_reason, "stop");
        let bus = m.batch_bus().expect("the mock's batch bus");
        assert!(bus.slots_idle(), "a claim leaked past the hand-over");
    }

    #[test]
    fn a_dropped_byield_gives_its_slot_claim_back() {
        // The engine can swallow a `BYIELD` - its gate refuses the park, or the read
        // ends first - and answer plain `DONE`. The reserved slot was never a park
        // then, and its claim must go back (#656), or the slot pool shrinks for good.
        let m = std::sync::Arc::new(mock(2));
        m.set_parallel_solo(true);
        m.set_batch_pace_ms(20);
        m.set_yield_poll_ms(5);
        m.set_yield_takes(false);
        let t0 = std::time::Instant::now();
        // Scripts as in the parked test: A's solo leg, then the two slot admissions
        // in wire order, then the pull-back's re-send. With `BYIELD` swallowed, A
        // emits its first token on the solo path before the hand-over evicts it.
        m.set_batch_scripts(vec![
            vec![200, 201, 202],
            vec![300, 301, 302, ID_IM_END],
            vec![500, 501, 502, ID_IM_END],
            vec![302, ID_IM_END],
        ]);
        let pps = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let a = {
            let m = m.clone();
            let pps = pps.clone();
            std::thread::spawn(move || {
                let mut toks = Vec::new();
                let t = m
                    .generate(
                        &request_len(60, 40),
                        Arc::new(AtomicBool::new(false)),
                        &mut |x| {
                            toks.push(x);
                            true
                        },
                        &mut |_, _| {
                            pps.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        },
                    )
                    .expect("the swallowed request completes");
                (toks, t)
            })
        };
        let started = std::time::Instant::now();
        while pps.load(std::sync::atomic::Ordering::SeqCst) < 1
            && started.elapsed() < std::time::Duration::from_millis(500)
        {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let (b_toks, _) = run(&m, 8);
        let (a_toks, a) = a.join().expect("A's thread lands");

        // A kept its solo token, both requests finish whole through the slot
        // protocol - one riding the 300s script, the other the 500s - and the
        // un-taken claim left no busy flag behind.
        assert_eq!(a_toks.first(), Some(&200), "A's solo token: {a_toks:?}");
        let (x, y): (Vec<u32>, Vec<u32>) = (vec![300, 301, 302], vec![500, 501, 502]);
        let tail = &a_toks[1..];
        assert!(
            (tail == x && b_toks == y) || (tail == y && b_toks == x),
            "the two requests did not split the slot scripts: A {a_toks:?} vs B {b_toks:?}"
        );
        assert_eq!(a.finish_reason, "stop");
        let bus = m.batch_bus().expect("the mock's batch bus");
        // The orphan reaper is the tell: with the claim given back, all three legs
        // land at the mock's pace; with it leaked, the last claim waits out the
        // 3 s orphan timeout (issue #1603) before the slots are idle again.
        assert!(
            t0.elapsed() < std::time::Duration::from_secs(2),
            "the exchange stalled {:?} - the claim was not given back",
            t0.elapsed()
        );
        assert!(bus.slots_idle(), "a swallowed BYIELD leaked its slot claim");
    }

    #[test]
    fn admit_emits_bshare_when_share_update_changes() {
        use std::sync::atomic::AtomicUsize;
        let (bus, feeder) = EngineBus::manual(1);
        let (tx, rx) = mpsc::channel::<String>();
        let sink = ScriptSink(tx);
        let client = BatchClient {
            bus: &bus,
            sink: &sink,
            groups: 1,
        };
        let share_state = Arc::new(AtomicUsize::new(0));
        let share_state_feed = share_state.clone();
        std::thread::spawn(move || {
            let cmd = rx.recv().unwrap();
            assert!(cmd.starts_with("BGEN 0 "));
            share_state_feed.store(1, Ordering::SeqCst);
            feeder.push("PP 4096 8192 100.0 40960.0");
            let bshare = rx.recv().unwrap();
            assert_eq!(bshare, "BSHARE 0.200");
            feeder.push("T 42");
            feeder.push("DONE 1 10.0 1.0 stop 0 0 0");
            feeder.push("BADM 0 0");
        });
        let cancel = AtomicBool::new(false);
        let mut toks = Vec::new();
        let leg = client
            .admit(
                &|s| format!("BGEN {s} 4 1,2,3"),
                None,
                &[1, 2, 3],
                Some(0),
                &mut || Ok(0),
                None,
                Some(&|| {
                    Some(if share_state.load(Ordering::SeqCst) > 0 {
                        0.2
                    } else {
                        0.5
                    })
                }),
                &cancel,
                &mut |t, _| {
                    toks.push(t);
                    true
                },
                &mut |_, _| {},
            )
            .unwrap();
        assert_eq!(toks, vec![42]);
        assert!(!leg.cont);
    }

    #[test]
    fn admit_prefill_interleaves_two_slots_and_reports_timings() {
        let (bus, feeder) = EngineBus::manual(2);
        let (tx, rx) = mpsc::channel::<String>();
        let sink = ScriptSink(tx);
        let prompt_a: Vec<u32> = (10..30).collect();
        let prompt_b: Vec<u32> = (40..50).collect();

        std::thread::spawn(move || {
            let mut cmds = [rx.recv().unwrap(), rx.recv().unwrap()];
            cmds.sort();
            assert!(cmds[0].starts_with("BPREFILL 0 "));
            assert!(cmds[1].starts_with("BPREFILL 1 "));

            feeder.push("BPRESUME 0 4");
            feeder.push("BPP 0 12 20 50.0 160.0");
            feeder.push("BPRESUME 1 0");
            feeder.push("BPP 1 9 10 20.0 450.0");
            feeder.push("BPT 1 77");
            feeder.push("BPDONE 1 10 25.0 3.0 length 0 10");
            feeder.push("BPADMIT 1 1");
            feeder.push("BT 1 78");
            feeder.push("BDONE 1 2 stop 5.0");

            feeder.push("BPP 0 19 20 100.0 150.0");
            feeder.push("BPT 0 88");
            feeder.push("BPDONE 0 20 110.0 4.0 length 4 16");
            feeder.push("BPADMIT 0 0");
        });

        let a = {
            let bus = bus.clone();
            let sink = ScriptSink(sink.0.clone());
            let prompt_a = prompt_a.clone();
            std::thread::spawn(move || {
                let client = BatchClient {
                    bus: &bus,
                    sink: &sink,
                    groups: 1,
                };
                let cancel = AtomicBool::new(false);
                let mut toks = Vec::new();
                let mut prog = Vec::new();
                let leg = client
                    .admit_prefill(
                        &|s| format!("BPREFILL {s} 1 10,11"),
                        &prompt_a,
                        &mut || Ok(0),
                        None,
                        &cancel,
                        &mut |t, _| {
                            toks.push(t);
                            true
                        },
                        &mut |d, tot| prog.push((d, tot)),
                    )
                    .unwrap();
                (leg, toks, prog)
            })
        };

        let b = {
            let bus = bus.clone();
            let sink = ScriptSink(sink.0.clone());
            let prompt_b = prompt_b.clone();
            std::thread::spawn(move || {
                let client = BatchClient {
                    bus: &bus,
                    sink: &sink,
                    groups: 1,
                };
                let cancel = AtomicBool::new(false);
                let mut toks = Vec::new();
                let leg = client
                    .admit_prefill(
                        &|s| format!("BPREFILL {s} 4 40,41"),
                        &prompt_b,
                        &mut || Ok(1),
                        None,
                        &cancel,
                        &mut |t, _| {
                            toks.push(t);
                            true
                        },
                        &mut |_, _| {},
                    )
                    .unwrap();
                assert!(leg.cont);
                let initial_toks = toks.clone();
                let pumped = client
                    .pump(
                        1,
                        &prompt_b,
                        &initial_toks,
                        &cancel,
                        &mut |t| {
                            toks.push(t);
                            true
                        },
                        None,
                    )
                    .unwrap();
                (leg, pumped, toks)
            })
        };

        let (leg_a, toks_a, prog_a) = a.join().unwrap();
        let (leg_b, pumped_b, toks_b) = b.join().unwrap();
        assert_eq!(toks_a, vec![88]);
        assert_eq!(leg_a.reused, 4);
        assert_eq!(leg_a.prompt_n, 20);
        assert_eq!(leg_a.done_reused, Some(4));
        assert_eq!(prog_a, vec![(12, 20), (19, 20)]);
        assert!(!leg_a.cont);

        assert_eq!(toks_b, vec![77, 78]);
        assert_eq!(leg_b.prompt_n, 10);
        assert_eq!(pumped_b.produced, 2);
        assert_eq!(pumped_b.finish, "stop");
        assert!(bus.slots_idle());
    }

    #[test]
    fn admit_prefill_handles_bshare_and_cancel() {
        use std::sync::atomic::AtomicUsize;
        let (bus, feeder) = EngineBus::manual(1);
        let (tx, rx) = mpsc::channel::<String>();
        let sink = ScriptSink(tx);
        let client = BatchClient {
            bus: &bus,
            sink: &sink,
            groups: 1,
        };
        let share_state = Arc::new(AtomicUsize::new(0));
        let share_state_feed = share_state.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_feed = cancel.clone();
        std::thread::spawn(move || {
            let cmd = rx.recv().unwrap();
            assert!(cmd.starts_with("BPREFILL 0 "));
            feeder.push("BPRESUME 0 0");
            share_state_feed.store(1, Ordering::SeqCst);
            feeder.push("BPP 0 4096 8192 100.0 40960.0");
            let bshare = rx.recv().unwrap();
            assert_eq!(bshare, "BSHARE 0.200");
            cancel_feed.store(true, Ordering::Relaxed);
            let bstop = rx.recv().unwrap();
            assert_eq!(bstop, "BSTOP 0");
            feeder.push("BPDONE 0 8192 120.0 0.0 cancel 0 4096");
            feeder.push("BPADMIT 0 0");
        });
        let leg = client
            .admit_prefill(
                &|s| format!("BPREFILL {s} 4 1,2,3"),
                &[1, 2, 3],
                &mut || Ok(0),
                Some(&|| {
                    Some(if share_state.load(Ordering::SeqCst) > 0 {
                        0.2
                    } else {
                        0.5
                    })
                }),
                &cancel,
                &mut |_, _| true,
                &mut |_, _| {},
            )
            .unwrap();
        assert_eq!(leg.finish, "cancel");
        assert!(!leg.cont);
        assert!(bus.slots_idle());
    }

    #[test]
    fn admit_prefill_concurrent_burst_stamps_queued_share_and_restores_on_admit() {
        let (bus, feeder) = EngineBus::manual(2);
        let (tx, rx) = mpsc::channel::<String>();
        let sink = ScriptSink(tx);
        let client = BatchClient {
            bus: &bus,
            sink: &sink,
            groups: 1,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let share_fn = || Some(if bus.prefilling_count() > 1 { 0.3 } else { 0.5 });
        // Case 1: Slot 0 starts alone (`last_share=0.500`), then Slot 1 enters prefill while
        // Slot 0 is building/sending `BPREFILL 0`; Slot 0 must emit `BSHARE 0.300` immediately
        // after `BPREFILL 0`, and restore `BSHARE 0.500` when Slot 0 finishes (`BPADMIT`).
        let feeder_th = std::thread::spawn(move || {
            let cmd = rx.recv().unwrap();
            assert!(cmd.starts_with("BPREFILL 0 "));
            let burst_share = rx.recv().unwrap();
            assert_eq!(burst_share, "BSHARE 0.300");
            feeder.push("BPRESUME 0 0");
            feeder.push("BPT 0 42");
            feeder.push("BPDONE 0 16 10.0 0.0 stop 0 16");
            feeder.push("BPADMIT 0 0");
            let restored = rx.recv().unwrap();
            assert_eq!(restored, "BSHARE 0.500");
        });
        let leg = client
            .admit_prefill(
                &|s| {
                    // Sibling enters prefill concurrently before `BPREFILL 0` hits stdin.
                    bus.mark_slot_active(1, 16);
                    bus.set_slot_prefilling(1, true);
                    format!("BPREFILL {s} 4 decode_share=0.500 1,2,3")
                },
                &[1, 2, 3],
                &mut || Ok(0),
                Some(&share_fn),
                &cancel,
                &mut |_, _| true,
                &mut |_, _| {},
            )
            .unwrap();
        feeder_th.join().unwrap();
        assert_eq!(leg.admission, Some(42));
        bus.set_slot_prefilling(1, false);
        bus.release_done(1, Vec::new());
        assert!(bus.slots_idle());
    }

    #[test]
    fn admit_prefill_sends_bstop_immediately_during_fast_bpp() {
        let (bus, feeder) = EngineBus::manual(1);
        let (tx, rx) = mpsc::channel::<String>();
        let sink = ScriptSink(tx);
        let client = BatchClient {
            bus: &bus,
            sink: &sink,
            groups: 1,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_feed = cancel.clone();
        std::thread::spawn(move || {
            let cmd = rx.recv().unwrap();
            assert!(cmd.starts_with("BPREFILL 0 "));
            feeder.push("BPRESUME 0 0");
            // Cancel immediately, then stream BPP faster than CTL_POLL (500 ms).
            // BSTOP 0 must still fire immediately on the very next loop iteration.
            cancel_feed.store(true, Ordering::Relaxed);
            for i in 1..=20 {
                feeder.push(format!("BPP 0 {} 20000 50.0 10000.0", i * 500));
                std::thread::sleep(Duration::from_millis(10));
            }
            let bstop = rx
                .recv_timeout(Duration::from_millis(200))
                .expect("BSTOP 0 must be sent without waiting for CTL_POLL timeout");
            assert_eq!(bstop, "BSTOP 0");
            feeder.push("BPDONE 0 20000 200.0 0.0 cancel 0 10000");
            feeder.push("BPADMIT 0 0");
        });
        let leg = client
            .admit_prefill(
                &|s| format!("BPREFILL {s} 4 1,2,3"),
                &[1, 2, 3],
                &mut || Ok(0),
                None,
                &cancel,
                &mut |_, _| true,
                &mut |_, _| {},
            )
            .unwrap();
        assert_eq!(leg.finish, "cancel");
        assert!(!leg.cont);
        assert!(bus.slots_idle());
    }

    #[test]
    fn admit_prefill_with_imgs_parses_vms_and_tracks_held_imgs() {
        let (bus, feeder) = EngineBus::manual(2);
        let (tx, rx) = mpsc::channel::<String>();
        let sink = ScriptSink(tx);
        let client = BatchClient {
            bus: &bus,
            sink: &sink,
            groups: 1,
        };
        let prompt = vec![10u32, 11, 12];
        let img_keys = [0xabcd1234u64];
        std::thread::spawn(move || {
            let cmd = rx.recv().unwrap();
            assert!(cmd.starts_with("BPREFILL 0 4 img_keys=abcd1234 @raw 10,11,12"));
            feeder.push("VMS 0 12.5 2.5");
            feeder.push("BPRESUME 0 0");
            feeder.push("BPP 0 2 3 15.0 133.3");
            feeder.push("BPT 0 99");
            feeder.push("BPDONE 0 3 20.0 2.0 length 0 3 vision_ms=12.5 vision_prep_ms=2.5");
            feeder.push("BPADMIT 0 1");
            feeder.push("BT 0 100");
            feeder.push("BDONE 0 2 stop 4.0");
        });
        let cancel = AtomicBool::new(false);
        let mut toks = Vec::new();
        let leg = client
            .admit_prefill_with_imgs(
                &|s| format!("BPREFILL {s} 4 img_keys=abcd1234 @raw 10,11,12"),
                Some(b"rawbytes"),
                &prompt,
                Some(&img_keys),
                &mut || Ok(0),
                None,
                &cancel,
                &mut |t, _| {
                    toks.push(t);
                    true
                },
                &mut |_, _| {},
            )
            .unwrap();
        assert_eq!(leg.vision_ms, Some(12.5));
        assert_eq!(leg.vision_prep_ms, Some(2.5));
        assert!(leg.cont);
        let initial = toks.clone();
        let pumped = client
            .pump_with_imgs(
                0,
                &prompt,
                Some(&img_keys),
                &initial,
                &cancel,
                &mut |t| {
                    toks.push(t);
                    true
                },
                None,
            )
            .unwrap();
        assert_eq!(toks, vec![99, 100]);
        assert_eq!(pumped.finish, "stop");
        // Next turn with matching img_keys picks slot 0; different key picks slot 1.
        assert_eq!(
            client.try_pick_imgs(&[10, 11, 12, 99, 101], Some(&[0xdeadbeef])),
            Some(1)
        );
        assert_eq!(
            client.try_pick_imgs(&[10, 11, 12, 99, 101], Some(&[0xabcd1234])),
            Some(0)
        );
    }

    #[test]
    fn admit_prefill_handles_berr_and_early_bdone_without_hanging() {
        // BERR routed to slot queue fails the admission cleanly.
        let (bus, feeder) = EngineBus::manual(2);
        let (tx, rx) = mpsc::channel::<String>();
        let sink = ScriptSink(tx);
        let client = BatchClient {
            bus: &bus,
            sink: &sink,
            groups: 1,
        };
        let cancel = AtomicBool::new(false);
        std::thread::spawn(move || {
            let _ = rx.recv().unwrap();
            feeder.push("BERR 0 prefill chunk failed");
        });
        let err = client
            .admit_prefill(
                &|s| format!("BPREFILL {s} 4 1,2,3"),
                &[1, 2, 3],
                &mut || Ok(0),
                None,
                &cancel,
                &mut |_, _| true,
                &mut |_, _| {},
            )
            .unwrap_err();
        assert!(format!("{err}").contains("prefill chunk failed"));
        assert!(bus.slots_idle());

        // Early BDONE while cancelled releases slot and returns cancelled leg.
        let (bus, feeder) = EngineBus::manual(2);
        let (tx, rx) = mpsc::channel::<String>();
        let sink = ScriptSink(tx);
        let client = BatchClient {
            bus: &bus,
            sink: &sink,
            groups: 1,
        };
        let cancel = AtomicBool::new(true);
        std::thread::spawn(move || {
            let _ = rx.recv().unwrap();
            let bstop = rx.recv_timeout(Duration::from_millis(200)).unwrap();
            assert_eq!(bstop, "BSTOP 0");
            feeder.push("BDONE 0 0 stop 0.0 0 0");
        });
        let leg = client
            .admit_prefill(
                &|s| format!("BPREFILL {s} 4 1,2,3"),
                &[1, 2, 3],
                &mut || Ok(0),
                None,
                &cancel,
                &mut |_, _| true,
                &mut |_, _| {},
            )
            .unwrap();
        assert!(leg.cancelled);
        assert!(!leg.cont);
        assert_eq!(leg.finish, "stop");
        assert!(bus.slots_idle());

        // Unexpected BDONE without cancel releases slot and returns an error.
        let (bus, feeder) = EngineBus::manual(2);
        let (tx, rx) = mpsc::channel::<String>();
        let sink = ScriptSink(tx);
        let client = BatchClient {
            bus: &bus,
            sink: &sink,
            groups: 1,
        };
        let cancel = AtomicBool::new(false);
        std::thread::spawn(move || {
            let _ = rx.recv().unwrap();
            feeder.push("BDONE 0 0 stop 0.0 0 0");
        });
        let err = client
            .admit_prefill(
                &|s| format!("BPREFILL {s} 4 1,2,3"),
                &[1, 2, 3],
                &mut || Ok(0),
                None,
                &cancel,
                &mut |_, _| true,
                &mut |_, _| {},
            )
            .unwrap_err();
        assert!(format!("{err}").contains("BDONE before BPADMIT"));
        assert!(bus.slots_idle());
    }

    #[test]
    fn bpdone_and_bdone_keep_slot_claimed_until_owner_consumes_them() {
        let (bus, feeder) = EngineBus::manual(2);
        // Slot 0 claimed by request A; slot 1 claimed by request B.
        assert_eq!(take_free(&bus), Some(0));
        bus.mark_slot_active(0, 16);
        assert_eq!(take_free(&bus), Some(1));
        bus.mark_slot_active(1, 16);

        // Request A finishes prefill (`BPT` + `BPDONE`) before reading `BPADMIT` from q[0]:
        // slot 0 is still owned by request A, so a concurrent claimer cannot steal it,
        // `slots_idle()` stays false, and `only_busy_is(1)` stays false.
        feeder.push("BPT 0 77");
        feeder.push("BPDONE 0 16 10.0 1.0 length 0 16");
        assert!(!bus.slots_idle());
        assert!(!bus.only_busy_is(1));
        assert_eq!(take_free(&bus), None);

        // Same after `BPADMIT 0 1` -> `BT` -> `BDONE`: slot 0 remains claimed until
        // request A pops `BDONE` and calls `release_done`.
        feeder.push("BPADMIT 0 1");
        feeder.push("BT 0 78");
        feeder.push("BDONE 0 2 stop 2.0");
        assert!(!bus.slots_idle());
        assert!(!bus.only_busy_is(1));
        assert_eq!(take_free(&bus), None);

        bus.release_done(0, vec![1, 2, 3]);
        assert!(bus.only_busy_is(1));
        assert_eq!(take_free(&bus), Some(0));
    }

    #[test]
    fn a_suppressed_claim_stays_out_of_the_slot_display_and_keeps_ownership() {
        let (bus, _feeder) = EngineBus::manual(2);
        assert_eq!(take_free(&bus), Some(0));
        bus.mark_slot_active(0, 24);
        assert_eq!(bus.slot_live_telemetry()[0].status, "prefill");

        // The pull-back's wind-down: the cell stands down while the leg ends
        // its window, so the pane shows no flash of a request leaving.
        bus.suppress_slot_display(0);
        assert_eq!(bus.slot_live_telemetry()[0].status, "idle");

        // Ownership is untouched: the gates and the claimer read the claim
        // exactly as before, so nothing else can take the slot mid-wind-down -
        // the claimer walks past the hidden slot zero to the free one.
        assert!(!bus.slots_idle());
        assert!(bus.only_busy_is(0));
        assert_eq!(take_free(&bus), Some(1));
        assert_eq!(take_free(&bus), None);

        // A leg that commits puts the cell back on duty.
        bus.mark_slot_active(0, 24);
        assert_eq!(bus.slot_live_telemetry()[0].status, "prefill");
    }

    #[test]
    fn concurrent_admit_prefill_cannot_lose_bpt_or_bpadmit_on_bpdone() {
        let (bus, feeder) = EngineBus::manual(1);
        let (tx, rx) = mpsc::channel::<String>();
        let sink = ScriptSink(tx);
        let prompt = vec![10u32, 11, 12];
        let b_waiting = Arc::new(AtomicBool::new(false));
        let b_waiting_engine = b_waiting.clone();

        std::thread::spawn(move || {
            let cmd_a = rx.recv().unwrap();
            assert!(cmd_a.starts_with("BPREFILL 0 "));
            // Wait until B is parked in `wait_slot` so BPDONE's notify_all wakes B.
            let deadline = Instant::now() + Duration::from_secs(2);
            while !b_waiting_engine.load(Ordering::SeqCst) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            feeder.push("BPRESUME 0 0");
            feeder.push("BPP 0 2 3 10.0 200.0");
            feeder.push("BPT 0 77");
            feeder.push("BPDONE 0 3 15.0 2.0 length 0 3");
            // Simulate batch-MTP draft_first / stdout flush gap between BPDONE and BPADMIT.
            std::thread::sleep(Duration::from_millis(30));
            feeder.push("BPADMIT 0 0");

            let cmd_b = rx
                .recv_timeout(Duration::from_secs(2))
                .expect("B sends BPREFILL 0");
            assert!(cmd_b.starts_with("BPREFILL 0 "));
            feeder.push("BPRESUME 0 0");
            feeder.push("BPT 0 88");
            feeder.push("BPDONE 0 3 15.0 2.0 length 0 3");
            feeder.push("BPADMIT 0 0");
        });

        let a = {
            let bus = bus.clone();
            let sink = ScriptSink(sink.0.clone());
            let prompt = prompt.clone();
            std::thread::spawn(move || {
                let client = BatchClient {
                    bus: &bus,
                    sink: &sink,
                    groups: 1,
                };
                let cancel = AtomicBool::new(false);
                let mut toks = Vec::new();
                let leg = client
                    .admit_prefill(
                        &|s| format!("BPREFILL {s} 1 10,11,12"),
                        &prompt,
                        &mut || loop {
                            if let Some(s) = client.try_pick(&prompt) {
                                return Ok(s);
                            }
                            bus.wait_slot(Duration::from_millis(20));
                        },
                        None,
                        &cancel,
                        &mut |t, _| {
                            toks.push(t);
                            true
                        },
                        &mut |_, _| {},
                    )
                    .unwrap();
                (leg, toks)
            })
        };

        // Let A claim slot 0 and send its BPREFILL first.
        while bus.slots_idle() {
            std::thread::sleep(Duration::from_millis(1));
        }

        let b = {
            let bus = bus.clone();
            let sink = ScriptSink(sink.0.clone());
            let prompt = prompt.clone();
            std::thread::spawn(move || {
                let client = BatchClient {
                    bus: &bus,
                    sink: &sink,
                    groups: 1,
                };
                let cancel = AtomicBool::new(false);
                let mut toks = Vec::new();
                let leg = client
                    .admit_prefill(
                        &|s| format!("BPREFILL {s} 1 10,11,12"),
                        &prompt,
                        &mut || {
                            b_waiting.store(true, Ordering::SeqCst);
                            loop {
                                if let Some(s) = client.try_pick(&prompt) {
                                    return Ok(s);
                                }
                                bus.wait_slot(Duration::from_millis(20));
                            }
                        },
                        None,
                        &cancel,
                        &mut |t, _| {
                            toks.push(t);
                            true
                        },
                        &mut |_, _| {},
                    )
                    .unwrap();
                (leg, toks)
            })
        };

        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let ra = a.join().unwrap();
            let rb = b.join().unwrap();
            let _ = done_tx.send((ra, rb));
        });
        let ((leg_a, toks_a), (leg_b, toks_b)) = done_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("neither request wedged");
        assert!(!leg_a.cont);
        assert!(!leg_b.cont);
        assert_eq!(toks_a, vec![77]);
        assert_eq!(toks_b, vec![88]);
        assert!(bus.slots_idle());
    }

    #[test]
    fn concurrent_pump_cannot_lose_bdone_to_wait_slot_claimer() {
        let (bus, feeder) = EngineBus::manual(1);
        let (tx, rx) = mpsc::channel::<String>();
        let sink = ScriptSink(tx);
        let prompt = vec![10u32, 11, 12];
        let b_waiting = Arc::new(AtomicBool::new(false));
        let b_waiting_engine = b_waiting.clone();

        std::thread::spawn(move || {
            let cmd_a = rx.recv().unwrap();
            assert!(cmd_a.starts_with("BPREFILL 0 "));
            feeder.push("BPRESUME 0 0");
            feeder.push("BPT 0 77");
            feeder.push("BPDONE 0 3 10.0 1.0 length 0 3");
            feeder.push("BPADMIT 0 1");

            let deadline = Instant::now() + Duration::from_secs(2);
            while !b_waiting_engine.load(Ordering::SeqCst) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            feeder.push("BT 0 78");
            feeder.push("BDONE 0 2 stop 2.0");

            let cmd_b = rx
                .recv_timeout(Duration::from_secs(2))
                .expect("B sends BPREFILL 0");
            assert!(cmd_b.starts_with("BPREFILL 0 "));
            feeder.push("BPRESUME 0 0");
            feeder.push("BPT 0 88");
            feeder.push("BPDONE 0 3 10.0 1.0 length 0 3");
            feeder.push("BPADMIT 0 0");
        });

        let a = {
            let bus = bus.clone();
            let sink = ScriptSink(sink.0.clone());
            let prompt = prompt.clone();
            std::thread::spawn(move || {
                let client = BatchClient {
                    bus: &bus,
                    sink: &sink,
                    groups: 1,
                };
                let cancel = AtomicBool::new(false);
                let mut toks = Vec::new();
                let leg = client
                    .admit_prefill(
                        &|s| format!("BPREFILL {s} 4 10,11,12"),
                        &prompt,
                        &mut || Ok(client.try_pick(&prompt).unwrap()),
                        None,
                        &cancel,
                        &mut |t, _| {
                            toks.push(t);
                            true
                        },
                        &mut |_, _| {},
                    )
                    .unwrap();
                assert!(leg.cont);
                let init = toks.clone();
                let pumped = client
                    .pump(
                        leg.slot,
                        &prompt,
                        &init,
                        &cancel,
                        &mut |t| {
                            toks.push(t);
                            true
                        },
                        None,
                    )
                    .unwrap();
                (pumped, toks)
            })
        };

        while bus.slots_idle() {
            std::thread::sleep(Duration::from_millis(1));
        }

        let b = {
            let bus = bus.clone();
            let sink = ScriptSink(sink.0.clone());
            let prompt = prompt.clone();
            std::thread::spawn(move || {
                let client = BatchClient {
                    bus: &bus,
                    sink: &sink,
                    groups: 1,
                };
                let cancel = AtomicBool::new(false);
                let mut toks = Vec::new();
                let leg = client
                    .admit_prefill(
                        &|s| format!("BPREFILL {s} 1 10,11,12"),
                        &prompt,
                        &mut || {
                            b_waiting.store(true, Ordering::SeqCst);
                            loop {
                                if let Some(s) = client.try_pick(&prompt) {
                                    return Ok(s);
                                }
                                bus.wait_slot(Duration::from_millis(20));
                            }
                        },
                        None,
                        &cancel,
                        &mut |t, _| {
                            toks.push(t);
                            true
                        },
                        &mut |_, _| {},
                    )
                    .unwrap();
                (leg, toks)
            })
        };

        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let ra = a.join().unwrap();
            let rb = b.join().unwrap();
            let _ = done_tx.send((ra, rb));
        });
        let ((pumped_a, toks_a), (leg_b, toks_b)) = done_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("neither request wedged");
        assert_eq!(pumped_a.finish, "stop");
        assert_eq!(toks_a, vec![77, 78]);
        assert!(!leg_b.cont);
        assert_eq!(toks_b, vec![88]);
        assert!(bus.slots_idle());
    }

    #[test]
    fn recv_slot_gen_errors_instead_of_hanging_on_foreign_claim() {
        let (bus, _feeder) = EngineBus::manual(1);
        assert_eq!(take_free(&bus), Some(0));
        let stale_gen = bus.slot_gen(0);
        // Simulate a foreign release + reclaim advancing slot 0's generation.
        bus.release_done(0, Vec::new());
        assert_eq!(take_free(&bus), Some(0));
        let err = bus
            .recv_slot_gen(0, stale_gen, Duration::from_secs(5))
            .unwrap_err();
        assert!(err.to_string().contains("generation changed"));
    }

    #[test]
    fn drain_ctl_preserves_slot_zero_queue() {
        let (bus, feeder) = EngineBus::manual(1);
        feeder.push("DONE 1 1 1.0 1.0 stop");
        feeder.push("BT 0 42");
        bus.drain_ctl();
        assert!(matches!(
            bus.recv_ctl(Some(Duration::from_millis(10))),
            Ok(BusLine::TimedOut)
        ));
        match bus.recv_slot(0, Duration::from_millis(10)).unwrap() {
            BusLine::Line(l) => assert_eq!(l.trim(), "BT 0 42"),
            other => panic!("expected BT 0 42 on slot 0, got {other:?}"),
        }
    }

    #[test]
    fn fifo_slot_waiters_claim_in_arrival_order_and_skip_cancelled_head() {
        let (bus, _feeder) = EngineBus::manual(1);
        // Slot 0 is occupied.
        assert_eq!(take_free(&bus), Some(0));

        // Register three waiters in FIFO order: w1, w2, w3.
        let mut w1 = bus.register_slot_wait();
        let w2 = bus.register_slot_wait();
        let mut w3 = bus.register_slot_wait();

        // While waiters are queued, unqueued claims and non-head waiters cannot jump ahead.
        assert_eq!(take_free(&bus), None);

        bus.release_done(0, Vec::new());
        assert_eq!(take_free(&bus), None);
        assert_eq!(
            bus.claim_slot_with_imgs_for(Some(w2.id()), |free, _, _| {
                free.first().map(|(s, _, _, _)| *s)
            }),
            None
        );
        assert_eq!(
            bus.claim_slot_with_imgs_for(Some(w3.id()), |free, _, _| {
                free.first().map(|(s, _, _, _)| *s)
            }),
            None
        );

        // Head waiter w1 claims slot 0.
        assert_eq!(
            bus.claim_slot_with_imgs_for(Some(w1.id()), |free, _, _| {
                free.first().map(|(s, _, _, _)| *s)
            }),
            Some(0)
        );
        w1.disarm();

        // Cancel w2 while w1 holds slot 0; w3 becomes the new head.
        drop(w2);
        bus.release_done(0, Vec::new());

        assert_eq!(take_free(&bus), None);
        assert_eq!(
            bus.claim_slot_with_imgs_for(Some(w3.id()), |free, _, _| {
                free.first().map(|(s, _, _, _)| *s)
            }),
            Some(0)
        );
        w3.disarm();

        bus.release_done(0, Vec::new());
        assert_eq!(take_free(&bus), Some(0));
    }
}
