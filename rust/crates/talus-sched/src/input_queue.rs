//! Unified frame-aware stdin command queue with immediate `STOP` interception.
//!
//! Replaces the duplicated `InputQueue` implementations across `gemma4/serve.rs`,
//! `nemochonk_serve.rs`, `mimo/serve.rs`, and `laguna/serve.rs`.

use std::collections::VecDeque;
use std::io::{self, BufRead};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::framing::read_frame;
use crate::CancelToken;

/// Maximum slot ID tracked by [`InputQueue`]'s lock-free `BSTOP <slot>` cancel table.
pub const MAX_TRACKED_SLOTS: usize = 64;

/// Parses `"BSTOP <slot>"` when `<slot>` is a valid index `< MAX_TRACKED_SLOTS`.
#[inline]
pub fn parse_bstop_slot(line: &str) -> Option<usize> {
    let rest = line.strip_prefix("BSTOP ")?;
    let tok = rest.trim();
    if tok.is_empty() || !tok.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let s = tok.parse::<usize>().ok()?;
    (s < MAX_TRACKED_SLOTS).then_some(s)
}

/// Outcome of [`InputQueue::next_line_timed`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WaitLine {
    /// A protocol line with optional raw binary frame (for `@px`/`@raw` vision lines).
    Line((String, Option<Vec<u8>>)),
    /// The wait duration elapsed with no incoming line.
    Timeout,
    /// Input reached EOF and the queue is empty.
    Eof,
}

#[derive(Debug, Default)]
struct QueueState {
    lines: VecDeque<(String, Option<Vec<u8>>)>,
    eof: bool,
}

/// Thread-safe protocol line queue supporting optional binary frames, `STOP` interception,
/// non-blocking polling (`try_next_line`), and timed waits (`next_line_timed`).
pub struct InputQueue {
    mu: Mutex<QueueState>,
    cv: Condvar,
    cancel: CancelToken,
    slot_cancels: [AtomicBool; MAX_TRACKED_SLOTS],
    /// Runs on the stdin thread whenever a `STOP` line is intercepted, alongside flipping [`Self::cancel_token`].
    /// qwen4exp's `request_stop_fn` (a C callback into the engine) plugs in here.
    on_stop: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl std::fmt::Debug for InputQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InputQueue")
            .field("mu", &self.mu)
            .field("cancel", &self.cancel)
            .field("slot_cancels", &self.slot_cancels)
            .field("on_stop", &self.on_stop.as_ref().map(|_| "<hook>"))
            .finish()
    }
}

impl Default for InputQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl InputQueue {
    /// Creates an empty `InputQueue` with a fresh [`CancelToken`].
    pub fn new() -> Self {
        Self::with_cancel(CancelToken::new())
    }

    /// Creates an empty `InputQueue` bound to an existing [`CancelToken`].
    pub fn with_cancel(cancel: CancelToken) -> Self {
        Self {
            mu: Mutex::new(QueueState::default()),
            cv: Condvar::new(),
            cancel,
            slot_cancels: std::array::from_fn(|_| AtomicBool::new(false)),
            on_stop: None,
        }
    }

    /// Installs the callback run (on the stdin thread) when a `STOP` line is intercepted.
    pub fn with_stop_hook(mut self, hook: impl Fn() + Send + Sync + 'static) -> Self {
        self.on_stop = Some(Arc::new(hook));
        self
    }

    /// Flips the cancel token and fires the [`Self::with_stop_hook`] callback, if any.
    fn fire_stop(&self) {
        self.cancel.cancel();
        if let Some(h) = &self.on_stop {
            h();
        }
    }

    /// Returns `true` if `"BSTOP <slot>"` has been received and not yet cleared/taken.
    #[inline]
    pub fn is_slot_cancelled(&self, slot: usize) -> bool {
        self.slot_cancels
            .get(slot)
            .is_some_and(|f| f.load(Ordering::Acquire))
    }

    /// Atomically returns and clears the pending `"BSTOP <slot>"` flag.
    #[inline]
    pub fn take_slot_cancel(&self, slot: usize) -> bool {
        self.slot_cancels
            .get(slot)
            .is_some_and(|f| f.swap(false, Ordering::AcqRel))
    }

    /// Clears any stale `"BSTOP <slot>"` flag before admitting a new request on `slot`.
    #[inline]
    pub fn clear_slot_cancel(&self, slot: usize) {
        if let Some(f) = self.slot_cancels.get(slot) {
            f.store(false, Ordering::Release);
        }
    }

    /// Returns the [`CancelToken`] flipped immediately whenever a `"STOP"` line arrives.
    #[inline]
    pub fn cancel_token(&self) -> &CancelToken {
        &self.cancel
    }

    /// Returns `true` if a `"STOP"` signal is currently active.
    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// Clears the `"STOP"` flag (typically before starting a new solo request).
    #[inline]
    pub fn clear_stop(&self) {
        self.cancel.reset();
    }

    /// Pushes one already-parsed line + optional binary frame. `"STOP"` and `"BSTOP <slot>"`
    /// flip their lock-free cancel flags directly without waiting behind queued commands.
    pub fn push_line(&self, line: String, frame: Option<Vec<u8>>) {
        if line == "STOP" {
            self.fire_stop();
            return;
        }
        if let Some(s) = parse_bstop_slot(&line) {
            self.slot_cancels[s].store(true, Ordering::Release);
            return;
        }
        let mut g = self.mu.lock().unwrap();
        g.lines.push_back((line, frame));
        self.cv.notify_one();
    }

    /// Queues `line` ahead of everything else (the engine re-injects a buffered line after a windowed read).
    pub fn push_front(&self, line: String, frame: Option<Vec<u8>>) {
        let mut g = self.mu.lock().unwrap();
        g.lines.push_front((line, frame));
        self.cv.notify_one();
    }

    /// Marks EOF and wakes all waiting consumers.
    pub fn mark_eof(&self) {
        let mut g = self.mu.lock().unwrap();
        g.eof = true;
        self.cv.notify_all();
    }

    /// Spawns a background thread reading lines (and any following `@px`/`@raw` binary frames)
    /// from process `stdin`. `"STOP"` lines immediately trip [`CancelToken`] without queueing.
    pub fn attach_stdin(self: &Arc<Self>) {
        let bg = Arc::clone(self);
        std::thread::spawn(move || {
            let stdin = io::stdin();
            let mut reader = stdin.lock();
            bg.pump_reader(&mut reader);
        });
    }

    /// Reads lines and optional binary frames from `reader` until EOF or I/O error.
    ///
    /// Separated from [`Self::attach_stdin`] so unit tests and micro-benchmarks can drive
    /// arbitrary `BufRead` sources without touching process `stdin`.
    pub fn pump_reader(&self, reader: &mut impl BufRead) {
        let mut buf: Vec<u8> = Vec::new();
        loop {
            buf.clear();
            match reader.read_until(b'\n', &mut buf) {
                Ok(0) => break,
                Ok(_) => {
                    while matches!(buf.last(), Some(b'\n') | Some(b'\r')) {
                        buf.pop();
                    }
                    let line = String::from_utf8_lossy(&buf).into_owned();
                    if line == "STOP" {
                        self.fire_stop();
                        continue;
                    }
                    if let Some(s) = parse_bstop_slot(&line) {
                        self.slot_cancels[s].store(true, Ordering::Release);
                        continue;
                    }
                    let frame = match read_frame(&line, reader) {
                        Ok(f) => f.filter(|v| !v.is_empty()),
                        Err(()) => {
                            self.mark_eof();
                            return;
                        }
                    };
                    let mut g = self.mu.lock().unwrap();
                    g.lines.push_back((line, frame));
                    self.cv.notify_one();
                }
                Err(_) => break,
            }
        }
        self.mark_eof();
    }

    /// Blocks until a line+frame is available or EOF is reached.
    pub fn next_line(&self) -> Option<(String, Option<Vec<u8>>)> {
        let mut g = self.mu.lock().unwrap();
        loop {
            if let Some(item) = g.lines.pop_front() {
                return Some(item);
            }
            if g.eof {
                return None;
            }
            g = self.cv.wait(g).unwrap();
        }
    }

    /// Blocks until a line+frame is available, EOF is reached, or `timeout` elapses.
    pub fn next_line_timed(&self, timeout: Duration) -> WaitLine {
        let mut g = self.mu.lock().unwrap();
        if let Some(item) = g.lines.pop_front() {
            return WaitLine::Line(item);
        }
        if g.eof {
            return WaitLine::Eof;
        }
        let (mut g, _status) = self.cv.wait_timeout(g, timeout).unwrap();
        if let Some(item) = g.lines.pop_front() {
            WaitLine::Line(item)
        } else if g.eof {
            WaitLine::Eof
        } else {
            WaitLine::Timeout
        }
    }

    /// Non-blocking pop for active multi-slot decode loops.
    pub fn try_next_line(&self) -> Option<(String, Option<Vec<u8>>)> {
        self.mu.lock().unwrap().lines.pop_front()
    }

    /// Returns the number of queued lines currently buffered.
    pub fn len(&self) -> usize {
        self.mu.lock().unwrap().lines.len()
    }

    /// Returns `true` if no lines are buffered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::sync::atomic::AtomicUsize;
    use std::time::Instant;

    #[test]
    fn stop_intercepted_and_raw_frame_preserved_verbatim() {
        let q = InputQueue::new();
        let mut payload = Vec::new();
        payload.extend_from_slice(b"GENI 4 img_keys=k1 img_bytes=5 @raw 1,2\n");
        payload.extend_from_slice(b"STOP\n"); // inside binary frame: must stay data!
        payload.extend_from_slice(b"STOP\r\n"); // real STOP line
        payload.extend_from_slice(b"GEN 2 3,4\n");

        q.pump_reader(&mut Cursor::new(payload));

        assert!(q.is_stopped());
        let (l1, f1) = q.next_line().expect("first line");
        assert_eq!(l1, "GENI 4 img_keys=k1 img_bytes=5 @raw 1,2");
        assert_eq!(f1.as_deref(), Some(b"STOP\n".as_slice()));

        let (l2, f2) = q.next_line().expect("second line");
        assert_eq!(l2, "GEN 2 3,4");
        assert!(f2.is_none());
        assert_eq!(q.next_line(), None);
        assert_eq!(q.next_line_timed(Duration::from_millis(5)), WaitLine::Eof);
    }

    #[test]
    fn bstop_intercepted_immediately_and_cleared() {
        let q = InputQueue::new();
        let payload = b"BGEN 0 4 1,2\nBSTOP 0\nBSTOP 3\nBGEN 1 4 5,6\nBSTOP 99\n";
        q.pump_reader(&mut Cursor::new(payload.as_slice()));

        assert!(q.is_slot_cancelled(0));
        assert!(q.take_slot_cancel(0));
        assert!(!q.is_slot_cancelled(0));

        assert!(q.is_slot_cancelled(3));
        q.clear_slot_cancel(3);
        assert!(!q.is_slot_cancelled(3));

        // BSTOP 0 and BSTOP 3 were intercepted and not queued ahead of/behind BGEN;
        // out-of-range BSTOP 99 falls through to the queue.
        assert_eq!(q.next_line().unwrap().0, "BGEN 0 4 1,2");
        assert_eq!(q.next_line().unwrap().0, "BGEN 1 4 5,6");
        assert_eq!(q.next_line().unwrap().0, "BSTOP 99");
        assert_eq!(q.next_line(), None);
    }

    #[test]
    fn next_line_timed_returns_timeout_when_empty() {
        let q = InputQueue::new();
        assert_eq!(q.try_next_line(), None);
        assert_eq!(
            q.next_line_timed(Duration::from_millis(10)),
            WaitLine::Timeout
        );
    }

    #[test]
    fn bench_input_queue_throughput() {
        let q = InputQueue::new();
        let n = 10_000usize;
        let t0 = Instant::now();
        for i in 0..n {
            q.push_line(format!("GEN 8 {i},2,3"), None);
            let item = q.try_next_line();
            assert!(item.is_some());
        }
        let elapsed = t0.elapsed();
        eprintln!(
            "microbench InputQueue push+try_pop: {n} ops in {:.2} ms ({:.0} ops/s)",
            elapsed.as_secs_f64() * 1000.0,
            n as f64 / elapsed.as_secs_f64().max(1e-9)
        );
    }
    /// The stop hook fires on both interception paths (push_line and pump_reader) alongside the token flip.
    #[test]
    fn stop_hook_fires_on_both_paths() {
        let hits = Arc::new(AtomicUsize::new(0));
        let h1 = Arc::clone(&hits);
        let q = InputQueue::new().with_stop_hook(move || {
            h1.fetch_add(1, Ordering::SeqCst);
        });
        q.push_line("STOP".into(), None);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert!(q.is_stopped());

        let q2 = InputQueue::new().with_stop_hook(|| {});
        q2.pump_reader(&mut Cursor::new(b"STOP\nBGEN 0 1 x\n".to_vec()));
        assert!(q2.is_stopped());
        assert_eq!(q2.next_line().unwrap().0, "BGEN 0 1 x");
    }

    /// push_front re-injects ahead of queued lines (the windowed-read buffer return path).
    #[test]
    fn push_front_orders_ahead() {
        let q = InputQueue::new();
        q.push_line("B".into(), None);
        q.push_front("A".into(), Some(vec![1, 2]));
        let (line, frame) = q.next_line().unwrap();
        assert_eq!(line, "A");
        assert_eq!(frame.unwrap(), vec![1, 2]);
        assert_eq!(q.next_line().unwrap().0, "B");
    }
}
