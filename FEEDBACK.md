## Verdict

**Block the C++-removal completion claim.** The large C++ files are deleted, but the default `StandaloneRuntime` path does not yet satisfy the original plan’s behavioral requirements. This was a static review of `4085b48` against `bc91175:docs/CPP_REMOVAL_PLAN.md`; no files were changed.

### Cut status

| Cut | Status |
|---|---|
| **2A** | **Not complete on the default path.** Per-lane `ConvServe` code exists, but `StandaloneRuntime` does not use it. Checkpoint compatibility and per-slot state handling are broken. |
| **2B** | Source removal is present and Rust `KvVmmPool` exists, but the serve adapter reports zero pool state and disables idle eviction. The required GPU cycle was not run. |
| **2C** | **Incomplete.** `src/core/weights.cpp` and `src/program/qwen4exp_p1.cpp` remain and are actively called. Legacy switches remain. |
| **3A** | **Incomplete.** P2/P3 still contain C++ object-facing wrappers, and `standalone_services.cpp` retains global CUDA scratch and legacy stubs. |
| **3B** | **Incomplete.** Rust arenas/graph APIs exist, but the default runtime does not use graph replay or execute MTP/DFlash2. Parity gates are unrun. |
| **3C** | **Incomplete.** There is no owned `BSlot`/`batch_step()` backend; the non-serve CLI is a probe, the legacy fallback lacks required symbols, and the plugin split is absent. |

## Blocking findings for the worker

### 1. P0: the default non-serve CLI does not generate the requested response

`rust/crates/talus-model/src/qwen4exp/engine.rs:5593-5600,5669-5694` boots `StandaloneRuntime`, then, for every non-`--serve` invocation, calls only:

```rust
rt.forward_token_full(1, 0, sizes.max_t, run_post)
```

It does not use the parsed prompt, `max_new`, or generation options; it prints a diagnostic and exits successfully. This is not the Cut 3C requirement to instantiate the real Rust engine directly.

The same branch rejects `PrepareOutcome::EarlyFlag` at `engine.rs:5611-5614`, so early-flag handling must be audited as well (`builder.rs:230-234`).

**Required action:** restore a real generation path, handle early flags explicitly, and add CLI smoke tests that verify prompt tokens and requested output length—not just successful boot.

### 2. P0: Cut 3C batching is a synchronous adapter stub, not a Rust batch engine

The only production `BatchedEngineBackend` implementation is `StandaloneServeAdapter` in `runtime.rs:2230-2430`:

- `has_active_work()` always returns `false` (`:2249-2251`).
- `idle_evict_enabled()` returns `false` (`:2253-2255`).
- `step_quantum()` and `evict_idle()` are no-ops (`:2420-2429`).
- Commands run complete requests synchronously; image flags and frames are ignored (`:2257-2261,2273-2274,2308-2309`).
- `Pin`/`Unpin`, `Stop`, `BStop`, `BShare`, and `BYield` are effectively no-ops (`:2387-2395`).

Because `has_active_work()` is false, the unified loop at `rust/crates/talus-sched/src/batch.rs:475-492` never advances cooperative work. It blocks for the next command instead of interleaving prefill/decode.

Additionally, `rust/crates/talus-model/src/qwen4exp/batch.rs:1-8,98-134,3013-3069` still describes and reads C++ `BatchState` through `tk_qwen4exp_batch_state` and `tk_qwen4exp_bslot_facts`; there is no owned `BSlot` vector. `builder.rs:49-60` allocates sessions but not the required batch scheduling state.

**Required action:** implement the owned `BSlot` vector and a real cooperative `BatchedEngineBackend`; do not mark Cut 3C complete based on `StandaloneServeAdapter`.

### 3. P0: checkpoints are incompatible and restore is erased by the next request

The default runtime uses a private `TLSCKP01` header (`runtime.rs:144-195`) and saves only GDN/PLE data (`:869-1000`). It does not write the original `STRSESS\x01` container or the full checkpoint payload.

The repository already has the intended implementation:

- `talus-state/src/session_file.rs:1-21`: `STRSESS\x01`/`STRSEND\x01` framing and unified wire contract.
- `conv_state/file.rs:1099-1111`: checkpoint IDs, images, GDN, PLE, QSA tails/dead/block positions, and LRU state.
- `conv_state/serve.rs:2112-2137,2293-2317`: `SAVED`/`RESTORED`/`SERR` handling using the shared session-file implementation.

The default path instead returns `OK` and uses the private format at `runtime.rs:720-736`. It also restores only the main session. The next `GEN` calls `run_gen_request_slot(None, ...)`, which invokes `reset_all_sessions()` at `runtime.rs:1052-1058`, erasing the restored state.

**Required action:** route the default runtime through the full Rust conversation/session implementation, or port the complete compatible format and snapshot state. Add a cross-compatibility test against an original C++ `STRSESS` file and a restore-then-continue test.

### 4. P1: batch-slot PLE state is contaminated and not fully maintained

`stage_ple_token()` always updates `objects.main_session` (`runtime.rs:1112-1131`), even when called for a batch slot. `run_gen_request_slot()`:

- resets the target slot on every request (`:1052-1055`);
- resets **all** sessions for a main request (`:1056-1058`);
- initializes a local PLE history rather than loading the target slot’s history (`:1071`);
- writes only `batch_sessions[idx].ple_prev` at the end, not the complete per-slot PLE state (`:1092-1094`).

Thus batch requests mutate main-session metadata, while slot metadata is incomplete. This also prevents the required interleaved/parked conversation behavior.

**Required action:** make PLE and conversation state explicitly per lane, and test two interleaved slots with distinct prompts and PLE histories.

### 5. P1: remaining C++ is still active, and the plugin split is absent

CMake still builds:

- `src/core/weights.cpp` and `src/core/layout.cpp` at `CMakeLists.txt:357-358`;
- P3, P1, P2, and `qwen4exp_standalone_services.cpp` at `CMakeLists.txt:1781-1785`.

This is not merely dead source:

- `src/program/qwen4exp_p1.cpp:22-77` performs GGUF architecture checks, host packing, and HC scratch setup.
- `rust/crates/talus-model/src/qwen4exp/weights/native.rs:421,527,669,760,822` calls those services.
- `src/program/qwen4exp_standalone_services.cpp:57-113` retains global CUDA scratch arrays and `NativeDense` helpers; `:115-158` retains legacy stubs.
- `src/program/qwen4exp_p2.cpp:125-178` and `qwen4exp_p3.cpp:55-161,191-250` still contain runtime, weight, `Verifier`/`SessionState`, and recorder-facing C++ wrappers rather than only stateless launchers.

The plugin split required by Cut 3C is also missing: CMake defines one `talus_kernels` target with geometry-specific output names (`CMakeLists.txt:1805-1816`), and `ffi.rs:675-678` still loads `libtalus_kernels.so`/`libtalus_kernels_q4lite.so`. No `libtalus_qwen4_flashnext.so` or `libtalus_qwen4_q4lite.so` was found.

**Required action:** port the active host helpers to Rust first, then remove the C++ targets. Leave only stateless kernel launchers, create the two geometry plugins, and update the loader. Do not simply delete the remaining files while they are still required for boot.

The legacy fallback is not a validation escape hatch: `engine.rs:5593-5597` retains `TALUS_FN_LEGACY_CPP`, while `ffi.rs:838-859` requires `tk_qwen4exp_run_with_rust_driver` and other `generate.cpp` symbols. The inspected plugin exports none of the checked legacy symbols, and the source no longer defines them.

### 6. P1: Cut 2B/3B runtime behavior and performance gates are not met

- `runtime.rs:2239-2247` reports zero pool occupancy/free/main/slot usage; `total_tokens()` also retains the trait default of zero.
- Idle eviction is disabled and its callback is a no-op (`runtime.rs:2253-2255,2424-2429`).
- `serve_stdio()` hardcodes `mtp_max=0 lookup=0` (`runtime.rs:1173-1175`), despite allocated MTP arenas.
- `capture_verify_window`, `launch_verify_window`, `capture_mtp_round`, and `launch_mtp_round` have definitions at `runtime.rs:2040-2106` but no call sites.
- `decode.rs:1016-1019` forcibly sets `env.qfuse=false`.

**Potential performance regressions, not measured results:** every token rebuilds recorder/weight views and ends with `sync_stream()` (`runtime.rs:492-500,529-687,1804-1851`), and prompt/decode run token-by-token (`runtime.rs:1074-1090`). This likely loses graph replay and adds substantial host synchronization overhead. QFUSE disabling is another candidate regression, but it should be benchmarked rather than assumed.

## Validation status

I did **not** run CI, builds, GPU parity, or benchmarks. The current plan’s completion claim cites CI at `db4d502`, but later commits include `b7e7243`, `d3482d9`, `c0a7afe`, and `92aa563`; that is not final-tree validation. The host also reported approximately **46 GiB available**, below the original plan’s 50 GiB pre-load threshold, so I did not attempt the GPU gates.

Before completion, require:

1. `./rust/ci.sh` and `python3 tools/check_claims.py check` on the final tree.
2. Builds for both Flash-Next and q4_lite.
3. Cold-load greedy parity and the original `T=1`, verify-window `T=2..16`, MTP, DFlash2, hybrid, vision, and `chatdepth.py` gates.
4. Multi-turn C++/Rust `SAVE`/`RESTORE` cross-compatibility.
5. Interleaved `batch > 1` prefill/decode with parking and idle eviction.
6. The `--kv-grow --kv-idle-evict 5 --kv-pool-tokens 786432` allocation/grow/evict/re-admit cycle.
7. A final benchmark comparison; the current static performance concerns remain unquantified.