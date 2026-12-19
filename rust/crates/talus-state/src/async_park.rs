//! Shared condvar-driven background parking worker (`AsyncParkWorker`).
//!
//! Pure-Rust replacement for the `bg_park` worker inside `src/program/generate.cpp`,
//! usable by any engine that wants to offload host snapshot assembly/copying off the serve loop.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type ParkJob = Box<dyn FnOnce() -> Result<(), String> + Send>;

#[derive(Default)]
struct State {
    queue: VecDeque<ParkJob>,
    active: bool,
    stop: bool,
    last_error: Option<String>,
    completed: u64,
}

/// Background single-threaded worker executing conversation parking jobs in FIFO order.
pub struct AsyncParkWorker {
    inner: Arc<(Mutex<State>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl Default for AsyncParkWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl AsyncParkWorker {
    /// Creates an idle worker (thread is spawned lazily on [`Self::ensure_started`] or [`Self::submit`]).
    pub fn new() -> Self {
        Self {
            inner: Arc::new((Mutex::new(State::default()), Condvar::new())),
            handle: None,
        }
    }

    /// Spawns the background thread if it is not already running.
    pub fn ensure_started(&mut self) {
        if self.handle.is_some() {
            return;
        }
        let inner = Arc::clone(&self.inner);
        let handle = thread::Builder::new()
            .name("talus-async-park".to_string())
            .spawn(move || {
                let (mu, cv) = &*inner;
                loop {
                    let job = {
                        let mut st = mu.lock().unwrap();
                        while st.queue.is_empty() && !st.stop {
                            st = cv.wait(st).unwrap();
                        }
                        if st.queue.is_empty() && st.stop {
                            break;
                        }
                        st.active = true;
                        st.queue.pop_front()
                    };
                    if let Some(job) = job {
                        let res = job();
                        let mut st = mu.lock().unwrap();
                        st.active = false;
                        st.completed += 1;
                        if let Err(e) = res {
                            st.last_error = Some(e);
                        }
                        cv.notify_all();
                    }
                }
            })
            .expect("spawn talus-async-park");
        self.handle = Some(handle);
    }

    /// Enqueues a parking job to run asynchronously in FIFO order.
    pub fn submit(&mut self, job: impl FnOnce() -> Result<(), String> + Send + 'static) {
        self.ensure_started();
        let (mu, cv) = &*self.inner;
        let mut st = mu.lock().unwrap();
        st.queue.push_back(Box::new(job));
        cv.notify_one();
    }

    /// Blocks until every queued and active job has completed.
    pub fn flush(&self) {
        let (mu, cv) = &*self.inner;
        let mut st = mu.lock().unwrap();
        while st.active || !st.queue.is_empty() {
            st = cv.wait(st).unwrap();
        }
    }

    /// Takes and clears the most recent job error, if any.
    pub fn take_last_error(&self) -> Option<String> {
        let (mu, _) = &*self.inner;
        mu.lock().unwrap().last_error.take()
    }

    /// Number of completed jobs since creation.
    pub fn completed(&self) -> u64 {
        let (mu, _) = &*self.inner;
        mu.lock().unwrap().completed
    }

    /// True if a job is currently executing or queued.
    pub fn is_busy(&self) -> bool {
        let (mu, _) = &*self.inner;
        let st = mu.lock().unwrap();
        st.active || !st.queue.is_empty()
    }
}

impl Drop for AsyncParkWorker {
    fn drop(&mut self) {
        let (mu, cv) = &*self.inner;
        {
            let mut st = mu.lock().unwrap();
            st.stop = true;
            cv.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn executes_fifo_flushes_and_reports_errors() {
        let mut w = AsyncParkWorker::new();
        let order = Arc::new(Mutex::new(Vec::new()));
        let counter = Arc::new(AtomicUsize::new(0));
        for i in 0..4usize {
            let o = Arc::clone(&order);
            let c = Arc::clone(&counter);
            w.submit(move || {
                o.lock().unwrap().push(i);
                c.fetch_add(1, Ordering::Relaxed);
                if i == 2 {
                    Err("simulated park failure".into())
                } else {
                    Ok(())
                }
            });
        }
        w.flush();
        assert!(!w.is_busy());
        assert_eq!(w.completed(), 4);
        assert_eq!(counter.load(Ordering::Relaxed), 4);
        assert_eq!(*order.lock().unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(
            w.take_last_error().as_deref(),
            Some("simulated park failure")
        );
        assert_eq!(w.take_last_error(), None);
    }
}
