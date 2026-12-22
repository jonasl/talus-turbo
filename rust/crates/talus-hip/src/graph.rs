//! Safe Rust port of `src/core/graph.cpp` (`CapturedGraph` and `GraphRegistry`) built on
//! `talus-hip`'s existing [`Stream`], [`Event`], [`Graph`], and [`GraphExec`] wrappers.
//!
//! Cut 3B step 3: gives `Verifier`, `MtpDrafter`, and `OwnedSession` a drop-in Rust graph
//! capture/replay registry with bounded `hipEventQuery` waits and zero-node capture rejection.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use hip_sys::{
    hipErrorNotReady, hipEventCreateWithFlags, hipEventDestroy, hipEventDisableTiming,
    hipEventQuery, hipEventRecord, hipEvent_t, hipGetLastError, hipGraphDestroy,
    hipGraphExecDestroy, hipGraphExec_t, hipGraphGetNodes, hipGraphInstantiate, hipGraphLaunch,
    hipGraph_t, hipStreamBeginCapture, hipStreamCaptureModeThreadLocal, hipStreamEndCapture,
    hipStream_t, hipSuccess,
};

/// A single captured HIP graph, its instantiated executable, and a reusable completion event.
///
/// Mirrors `strata::core::CapturedGraph` (`src/core/graph.cpp`):
/// - rejects empty captures (0 nodes),
/// - records a non-timing completion event after every launch so `wait_ms` can poll with
///   `hipEventQuery` without blocking or losing driver flushes,
/// - destroys `exec`, then `graph`, then `done` on drop (`reset`).
pub struct CapturedGraph {
    graph: hipGraph_t,
    exec: hipGraphExec_t,
    done: hipEvent_t,
    nodes: usize,
}

// SAFETY: handles are destroyed exclusively in `Drop` / `reset` and only launched by the owner.
unsafe impl Send for CapturedGraph {}

impl Default for CapturedGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl CapturedGraph {
    pub const fn new() -> Self {
        Self {
            graph: std::ptr::null_mut(),
            exec: std::ptr::null_mut(),
            done: std::ptr::null_mut(),
            nodes: 0,
        }
    }

    pub fn is_recorded(&self) -> bool {
        !self.exec.is_null()
    }

    pub fn node_count(&self) -> usize {
        self.nodes
    }

    /// Release executable, graph, and event handles in C++-matching order.
    pub fn reset(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                let _ = hipGraphExecDestroy(self.exec);
                self.exec = std::ptr::null_mut();
            }
            if !self.graph.is_null() {
                let _ = hipGraphDestroy(self.graph);
                self.graph = std::ptr::null_mut();
            }
            if !self.done.is_null() {
                let _ = hipEventDestroy(self.done);
                self.done = std::ptr::null_mut();
            }
        }
        self.nodes = 0;
    }

    /// Begin thread-local stream capture on `stream`.
    ///
    /// # Safety
    /// `stream` must be a valid non-null HIP stream owned by the caller.
    pub unsafe fn begin(&mut self, stream: hipStream_t) -> Result<(), String> {
        if !self.graph.is_null() || !self.exec.is_null() {
            return Err("begin: this CapturedGraph is already recorded".into());
        }
        let e = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
        if e != hipSuccess {
            return Err(format!(
                "hipStreamBeginCapture: {}",
                hip_sys::error_string(e)
            ));
        }
        Ok(())
    }

    /// End capture, verify non-zero nodes, instantiate executable, and allocate completion event.
    ///
    /// # Safety
    /// `stream` must be the same stream passed to [`Self::begin`].
    pub unsafe fn end(&mut self, stream: hipStream_t) -> Result<(), String> {
        let e = hipStreamEndCapture(stream, &mut self.graph);
        if e != hipSuccess {
            self.graph = std::ptr::null_mut();
            return Err(format!("hipStreamEndCapture: {}", hip_sys::error_string(e)));
        }
        let mut nodes = 0usize;
        let e = hipGraphGetNodes(self.graph, std::ptr::null_mut(), &mut nodes);
        if e != hipSuccess {
            self.reset();
            return Err(format!("hipGraphGetNodes: {}", hip_sys::error_string(e)));
        }
        if nodes == 0 {
            self.reset();
            return Err("end: the capture recorded ZERO nodes - the body launched nothing".into());
        }
        self.nodes = nodes;
        let e = hipGraphInstantiate(
            &mut self.exec,
            self.graph,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        );
        if e != hipSuccess {
            self.reset();
            return Err(format!("hipGraphInstantiate: {}", hip_sys::error_string(e)));
        }
        let e = hipEventCreateWithFlags(&mut self.done, hipEventDisableTiming);
        if e != hipSuccess {
            self.reset();
            return Err(format!(
                "hipEventCreateWithFlags: {}",
                hip_sys::error_string(e)
            ));
        }
        Ok(())
    }

    /// Launch the executable graph on `stream` and record its completion event.
    ///
    /// # Safety
    /// `stream` must be a valid HIP stream on the same device as the captured graph.
    pub unsafe fn launch(&self, stream: hipStream_t) -> Result<(), String> {
        if self.exec.is_null() {
            return Err("launch: not recorded".into());
        }
        let e = hipGraphLaunch(self.exec, stream);
        if e != hipSuccess {
            return Err(format!("hipGraphLaunch: {}", hip_sys::error_string(e)));
        }
        let e = hipEventRecord(self.done, stream);
        if e != hipSuccess {
            return Err(format!("hipEventRecord: {}", hip_sys::error_string(e)));
        }
        Ok(())
    }

    /// Bounded non-blocking poll using `hipEventQuery` (mirrors `CapturedGraph::wait_ms`).
    pub fn wait_ms(&self, timeout_ms: u64) -> bool {
        if self.done.is_null() {
            return false;
        }
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            let q = unsafe { hipEventQuery(self.done) };
            if q == hipSuccess {
                return true;
            }
            if q != hipErrorNotReady {
                return false;
            }
            if Instant::now() >= deadline {
                return false;
            }
            for _ in 0..64 {
                std::hint::spin_loop();
            }
        }
    }
}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        self.reset();
    }
}

/// Registry of captured graphs keyed by `(kind, n_tokens)` (mirrors `strata::core::GraphRegistry`).
pub struct GraphRegistry {
    stream: hipStream_t,
    graphs: HashMap<(i32, i32), CapturedGraph>,
    captures: usize,
}

// SAFETY: same ownership contract as `CapturedGraph`.
unsafe impl Send for GraphRegistry {}

impl GraphRegistry {
    pub fn new(stream: hipStream_t) -> Self {
        Self {
            stream,
            graphs: HashMap::new(),
            captures: 0,
        }
    }

    pub fn captures(&self) -> usize {
        self.captures
    }

    pub fn len(&self) -> usize {
        self.graphs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.graphs.is_empty()
    }

    pub fn find(&self, kind: i32, n_tokens: i32) -> Option<&CapturedGraph> {
        self.graphs.get(&(kind, n_tokens))
    }

    /// Record `(kind, n_tokens)` if absent by capturing `body()` on `self.stream`.
    ///
    /// # Safety
    /// `self.stream` must be a valid non-null HIP stream and `body` must only enqueue
    /// capture-safe operations onto that stream.
    pub unsafe fn record<F>(&mut self, kind: i32, n_tokens: i32, body: F) -> Result<(), String>
    where
        F: FnOnce(),
    {
        if self.graphs.contains_key(&(kind, n_tokens)) {
            return Ok(());
        }
        let mut g = CapturedGraph::new();
        g.begin(self.stream)?;
        body();
        let body_err = hipGetLastError();
        if body_err != hipSuccess {
            let mut junk: hipGraph_t = std::ptr::null_mut();
            let _ = hipStreamEndCapture(self.stream, &mut junk);
            if !junk.is_null() {
                let _ = hipGraphDestroy(junk);
            }
            return Err(format!(
                "the capture body left a HIP error: {}",
                hip_sys::error_string(body_err)
            ));
        }
        g.end(self.stream)?;
        self.graphs.insert((kind, n_tokens), g);
        self.captures += 1;
        Ok(())
    }

    /// Launch a recorded graph and wait up to `timeout_ms` milliseconds via `hipEventQuery`.
    ///
    /// # Safety
    /// Same safety contract as [`CapturedGraph::launch`].
    pub unsafe fn launch(&self, kind: i32, n_tokens: i32, timeout_ms: u64) -> Result<(), String> {
        let g = self
            .find(kind, n_tokens)
            .ok_or_else(|| format!("launch: no graph recorded for kind={kind} n={n_tokens}"))?;
        g.launch(self.stream)?;
        if !g.wait_ms(timeout_ms) {
            return Err("launch: timed out waiting for the graph to complete".into());
        }
        Ok(())
    }

    pub fn clear(&mut self) {
        self.graphs.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_captured_graph_and_registry_state() {
        let g = CapturedGraph::new();
        assert!(!g.is_recorded());
        assert_eq!(g.node_count(), 0);
        assert!(!g.wait_ms(1));

        let reg = GraphRegistry::new(std::ptr::null_mut());
        assert!(reg.is_empty());
        assert_eq!(reg.captures(), 0);
        assert!(reg.find(0, 1).is_none());
    }
}
