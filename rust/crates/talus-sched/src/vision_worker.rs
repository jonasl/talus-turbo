//! Shared single-threaded FIFO background vision worker (`AsyncVisionWorker`).
//!
//! Replaces the duplicated thread/condvar/channel worker plumbing in
//! `nemochonk::serve::VisionWorker` (and the removed legacy `qwen4exp::engine::VisionWorker`).

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

struct QueueState<J, R> {
    jobs: VecDeque<J>,
    done: VecDeque<R>,
    shutdown: bool,
}

/// Dedicated background worker thread executing vision-encode jobs in FIFO order.
pub struct AsyncVisionWorker<J, R> {
    state: Arc<(Mutex<QueueState<J, R>>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl<J: Send + 'static, R: Send + 'static> AsyncVisionWorker<J, R> {
    /// Spawns a named background worker thread.
    ///
    /// - `on_init` runs once on the worker thread before the job loop (e.g. `hipSetDevice(0)`).
    /// - `handle` executes each job; returning `Some(result)` enqueues it for [`Self::try_recv`]
    ///   or [`Self::recv`], while `None` lets jobs handle their own reply channel (sync calls).
    pub fn spawn<I, F>(name: &str, on_init: I, mut handle: F) -> Self
    where
        I: FnOnce() + Send + 'static,
        F: FnMut(J) -> Option<R> + Send + 'static,
    {
        let state = Arc::new((
            Mutex::new(QueueState {
                jobs: VecDeque::new(),
                done: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let st_bg = Arc::clone(&state);
        let thread = thread::Builder::new()
            .name(name.to_string())
            .spawn(move || {
                on_init();
                let (mu, cv) = &*st_bg;
                loop {
                    let job = {
                        let mut g = mu.lock().unwrap();
                        while g.jobs.is_empty() && !g.shutdown {
                            g = cv.wait(g).unwrap();
                        }
                        if g.shutdown && g.jobs.is_empty() {
                            break;
                        }
                        g.jobs.pop_front()
                    };
                    let Some(job) = job else { continue };
                    if let Some(res) = handle(job) {
                        let mut g = mu.lock().unwrap();
                        g.done.push_back(res);
                        cv.notify_all();
                    }
                }
            })
            .expect("spawn AsyncVisionWorker thread");
        Self {
            state,
            thread: Some(thread),
        }
    }

    /// Enqueues a job for asynchronous execution on the worker thread.
    pub fn submit(&self, job: J) {
        let (mu, cv) = &*self.state;
        mu.lock().unwrap().jobs.push_back(job);
        cv.notify_one();
    }

    /// Non-blocking pop of the oldest completed result, if any.
    pub fn try_recv(&self) -> Option<R> {
        self.state.0.lock().unwrap().done.pop_front()
    }

    /// Blocks until a completed result arrives or the worker shuts down.
    pub fn recv(&self) -> Option<R> {
        let (mu, cv) = &*self.state;
        let mut g = mu.lock().unwrap();
        while g.done.is_empty() && !g.shutdown {
            g = cv.wait(g).unwrap();
        }
        g.done.pop_front()
    }
}

impl<J, R> Drop for AsyncVisionWorker<J, R> {
    fn drop(&mut self) {
        {
            let (mu, cv) = &*self.state;
            mu.lock().unwrap().shutdown = true;
            cv.notify_all();
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_worker_fifo_async_and_inline_reply() {
        let w: AsyncVisionWorker<i32, i32> = AsyncVisionWorker::spawn(
            "test-vw",
            || {},
            |x| if x >= 0 { Some(x * 2) } else { None },
        );
        w.submit(3);
        w.submit(-1);
        w.submit(5);
        assert_eq!(w.recv(), Some(6));
        assert_eq!(w.recv(), Some(10));
        assert_eq!(w.try_recv(), None);
    }
}
