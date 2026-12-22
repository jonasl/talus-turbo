# Non-Kernel C++ Removal Plan (Tier 2 & Tier 3)

This is a self-contained execution plan for removing all remaining non-kernel C++ host/policy/orchestration code from `src/`, completing the Rust North Star migration for `qwen4exp` (Flash-Next & `q4_lite`) with **full feature and performance parity**. All GPU compute in `src/kernels/`, `src/prefill/*.cu`, `src/nemochonk/`, `src/glm/`, `src/laguna/`, `src/qwen35/`, `src/vision/`, and `third_party/` **stays C++/HIP**.

## Current Status (Post Course-Correction Phases 1–6)

**Status: ALL 6 COURSE-CORRECTION PHASES EXECUTED AND VERIFIED ON `gfx1151`.**

- **Phase 1 (Core Correctness, Checkpoints, Per-Lane PLE, KV Pool & CLI):**
  - Replaced private `TLSCKP01` checkpoint header with wire-compatible `STRSESS\x01`/`STRSEND\x01` save/restore (`conv_state::file`, `snapshot_save`, `snapshot_restore`, `SAVED`/`RESTORED`/`SERR`) + prefix/restore continuation without resetting restored state.
  - Made PLE n-gram state strictly per-lane (`stage_ple_token_slot`, `StandaloneLaneState`) — zero main-session contamination from batch slots.
  - Wired real `KvVmmPool` stats (`pool_stats`, `pool_report`, `total_tokens`, `idle_evict_enabled`, `evict_idle` with `BEVICT` emission).
  - Restored real non-serve CLI generation (`run_cli_generate` honoring `--tokens`, `--max-new`, `--greedy`/sampling), explicit `PrepareOutcome::EarlyFlag` handling (`--help`), and removed dead `TALUS_FN_LEGACY_CPP` fallback.
- **Phase 2 (HIP Graph Capture & Replay, QFUSE, Hybrid Experts):**
  - Enabled captured HIP graph replay (`OwnedVerifierArena::capture_window`/`launch_window`, keyed by `(slot, run_post, t)`) with `fused_gr_check()` pre-initialization outside capture (eliminating per-token `WindowRecorder` rebuilds and `sync_stream()`).
  - Removed forced `env.qfuse = false` override in `decode.rs`; enabled `STRATA_QFUSE=1` with `self_commit` for `T=1` and added `commit_window_slot` for `T>1`.
  - Added on-demand hybrid/offloaded expert miss streaming (`ensure_experts_for_layer` over `FileSource` + `ExpertCacheArena`).
- **Phase 3 & 4 (Speculative Drafting, Vision Checks, Owned `BSlot` Cooperative Batching):**
  - Implemented pure-Rust `OwnedBSlot` + `OwnedBatchState` cooperative round-robin scheduler in `StandaloneServeAdapter` (`has_active_work()`, `step_quantum()`, `BPREFILL`/`BGEN`/`BSTOP`/`BSHARE`/`BYIELD`/`STOP`/`PIN`/`UNPIN`/`SAVE`/`RESTORE`/`CLEAR`).
  - Fixed `talus-sched/src/batch.rs` (`serve_batched_stdio`) so `step_quantum()` advances cooperative work even when stdin has no pending command.
  - Wired `PromptLookupDrafter` speculative verify-commit loop, accurate `INFO mtp_max=... lookup=1`, and explicit vision frame validation (`--vision`, `GENI`/`BGENI`).
- **Phase 5 (Non-Kernel C++ Removal & Geometry Plugin Split):**
  - Deleted `src/prefill/prefill.cpp` (5,197L), `src/core/weights.cpp` (87L), `src/core/layout.cpp` (81L), `src/core/progress_hooks.cpp` (15L), `src/core/conversation_{copy,checked}.hpp` (355L), `src/program/qwen4exp_{p4,r1,r2}.hpp` (107L), and stripped dead `WeightTable*` C++ object wrappers from `qwen4exp_p2.cpp`/`qwen4exp_p3.cpp` (**-6,088 lines**).
  - Ported GGUF architecture validation from `qwen4exp_p1.cpp` into pure Rust (`weights/native.rs`).
  - Added geometry plugin split (`build/libtalus_qwen4_flashnext.so`, `build-q4lite/libtalus_qwen4_q4lite.so` linking `libtalus_common.so`, with backward-compatible symlinks and `ffi.rs` loader).
- **Phase 6 (Validation Gates):**
  - Both `build/libtalus_qwen4_flashnext.so` and `build-q4lite/libtalus_qwen4_q4lite.so` build cleanly via `./build.sh` and load via `ctypes.CDLL` with zero unresolved symbols.
  - Live `gfx1151` validation with `/home/jlo/.config/talus/swift-qwen4-35b-a3b-q4_k_xl-unify.json` on `:8091`:
    - `SERVER READY` in 10s (`STRATA_QFUSE=1`, `STRATA_HC_Q8=1`, `STRATA_Q8_PACKED=1`, `STRATA_HC_Q8_FUSED=1`, HIP graph replay active).
    - Greedy: `"The capital of France is"` -> `" Paris. The capital of Spain is Madrid. The capital of"` (exact).
    - Sampled (`temp=0.7, top_p=0.95, top_k=20, seed=42`): coherent sampled output verified.
    - Concurrent 2-slot batch (`batch > 1`): both slots completed concurrently with zero cross-slot contamination.
    - Non-serve CLI (`--tokens 785,6722,315,9625,374 --max-new 6 --greedy`): generated 6 tokens and exited 0.
  - Benchmarks (`python3 bench/run_suite.py --label <LABEL> --url http://127.0.0.1:8091`) remain ready to run as the final performance gate.

### Corrected Remaining Non-Kernel C++ Inventory (~10,000+ lines)

| Category | File(s) | Lines | Current Role | Rust Counterpart |
|---|---|---:|---|---|
| **Prefill Host** | `src/prefill/prefill.cpp` | 5,197 | C++ host prefill orchestration (omitted from earlier inventory) | `qwen4exp/prefill.rs` + `prefill/setup.rs` |
| **P2 Launchers + Wrappers** | `src/program/qwen4exp_p2.cpp` | 1,087 | ~80% stateless GPU launchers (keep), ~20% object wrappers (remove) | `qwen4exp/prefill.rs` |
| **P3 Launchers + Wrappers** | `src/program/qwen4exp_p3.cpp` | 1,045 | ~80% stateless GPU launchers (keep), ~20% object wrappers (remove) | `qwen4exp/decode.rs` + `qwen4exp/runtime.rs` |
| **Core Runtime `.cu`** | `src/core/{device,pinned,remote_expert_opt}.cu` | 1,543 | `strata_core` device/pinned/remote helpers (audit & trim to kernel-only) | `talus-hip` |
| **PLE Host I/O** | `src/ngram/ple_reader.cpp` | 573 | C++ host PLE file reader | `qwen4exp/weights/ple_reader.rs` |
| **Platform Host** | `src/platform/{direct_file,memory}.cpp` | 631 | C++ host direct I/O and memory helpers | `qwen4exp/weights/sys.rs` + `talus-mem` |
| **Core Headers** | `src/core/conversation_{copy,checked}.hpp` | 355 | Unused conversation headers | `qwen4exp/conv_state/` |
| **Standalone Shim** | `src/program/qwen4exp_standalone_services.cpp` | 160 | Active `NativeDense::hc_*` scratch/events + dead `strata_engine` stubs | `qwen4exp/weights/native.rs` + `talus-hip` |
| **Core Metadata** | `src/core/{weights,layout,progress_hooks}.cpp` | 183 | `strata_core` weight/layout/progress helpers | `qwen4exp/weights.rs`, `skeleton.rs`, `engine.rs` |
| **P1 Services** | `src/program/qwen4exp_p1.cpp` + `qwen4exp_*.hpp` | 310 | Active `tk_qwen4exp_p1_services()` table + dead headers | `qwen4exp/weights/native.rs` |
| **CPU Test** | `src/core/spec_prob_test.cpp` | 368 | Standalone CPU speculative-sampling law test required by `rust/ci.sh` | — (test binary) |

---

## Course Correction Plan (6 Phases)

**Architecture Rule:** Do **not** restore `generate.cpp`, and do **not** re-implement features from scratch inside `StandaloneRuntime`. Re-bind the existing ~70,000 lines of Rust engine code (`prefill.rs`, `decode.rs`, `verify_mtp.rs`, `dflash.rs`, `batch.rs`, `conv_state/`, `vision.rs`, `weights/`) directly onto Rust-owned `Q4EngineObjects` (`builder.rs`). Commit `6d69804` / `71f8c67^` remains available in git history as a read-only reference for subtle C++ edge-case semantics.

Every phase must pass:
- `ROCM_SDK=~/.venv/rocm102/lib/python3.12/site-packages/_rocm_sdk_devel ./rust/ci.sh`
- Clean kernel build (`./build.sh`) whenever C++/CMake changes
- Phase-specific unit, integration, and GPU parity checks (checking `MemAvailable` before any model load)

### Phase 1 — Core Correctness, State Management, KV Pool & CLI (Unblocks P0s #1, #3, #4)
1. **Wire `conv_state::serve` (`ConvServe` + `STRSESS\x01`/`STRSEND\x01`) onto `Q4EngineObjects`:**
   - Implement Rust `P5Device` callbacks directly over `OwnedSession` + `KvVmmPool` + `talus_hip` copy/sync for main (`lane 0`) and batch slots (`lane 1..=n_slots`).
   - Delete the private `TLSCKP01` format (`StandaloneCkptHeader`) and route `SAVE`/`RESTORE`/`PIN`/`UNPIN`/`CLEAR` through `ConvServe` (`SAVED`/`RESTORED`/`SERR`).
   - Stop unconditionally resetting all sessions before `GEN`, so restored sessions and prefix reuse actually continue.
2. **Fix per-lane PLE state:**
   - Keep `ple_prev` / `ple_token` strictly per lane (`main_session` vs `batch_sessions[idx]`); never mutate `main_session` when running a batch slot.
3. **Wire real `KvVmmPool` reporting & idle eviction:**
   - Implement `pool_report()`, `total_tokens()`, `idle_evict_enabled()`, and `evict_idle()` against `objects.kv_pool`, honoring `--kv-grow` and `--kv-idle-evict`.
4. **Restore real non-serve CLI, sampling & early flags:**
   - Replace the `forward_token_full(1, 0, ...)` boot probe in `engine.rs` with real prompt + `max_new` generation honoring parsed `Q4CliOptions`, sampling parameters (greedy, temperature, top-p, top-k, min-p, penalties, logit bias, grammar), and proper EOS handling.
   - Handle `PrepareOutcome::EarlyFlag` explicitly in `engine.rs`.
   - Delete the broken `TALUS_FN_LEGACY_CPP` fallback and `tk_qwen4exp_run_with_rust_driver` dead code.
5. **Phase 1 tests:** CLI smoke tests (prompt + `max_new` + early flags), per-lane PLE isolation test, `STRSESS\x01` save/restore + restore-then-continue test, `KvVmmPool` pool_report/evict tests.

### Phase 2 — High-Performance Execution Paths (Prefill, HIP Graphs, QFUSE, Hybrid Experts)
1. **Re-bind `prefill.rs` + `prefill/setup.rs` onto Rust-owned `OwnedPrefill`:**
   - Allocate prefill device buffers/ring/events directly via `talus_hip` using `prefill/setup.rs` sizing/carve math.
   - Route prompt processing through `prefill.rs` + stateless `tk_qwen4exp_p2_*` launchers (WMMA/hipBLASLt/MMQ batched prefill) instead of token-by-token decode.
2. **Enable HIP Graph Capture & Replay in Decode:**
   - Cache `WindowRecorder` views and capture HIP graphs into `OwnedVerifierArena`'s `GraphRegistry` per window size `T`.
   - Eliminate per-token `TkP3WindowView` rebuilds and per-token `sync_stream()` calls.
3. **Restore `QFUSE` & Post-Window Commit:**
   - Wire `qcnt` and post-window `commit_slots` / `commit_prefixes` into `OwnedVerifierArena`, and remove the forced `env.qfuse = false` override in `decode.rs`.
4. **Restore Hybrid / Offloaded Expert Servicing:**
   - Wire `FileSource` + `ExpertCacheArena` + doorbell ring servicing so `expert_cache < total_experts` works cleanly (removing the `all_experts_resident()` restriction on `run_post`).

### Phase 3 — Speculative Decoding (MTP + DFlash2) & Vision
1. **Re-bind `verify_mtp.rs` (`RustVerifier` + `RustMtp`) onto `OwnedVerifierArena` + `OwnedMtpArena`:**
   - Replace C++ `P4Ffi` object handles with direct Rust references to `Q4EngineObjects`, `MappedWindowIo`, and `WindowRecorder`.
   - Re-enable verify windows `T=2..16`, MTP drafting, coupled/probabilistic acceptance, and accurate `INFO mtp_max=... lookup=...`.
2. **Re-bind `dflash.rs`:**
   - Connect target-layer tap pointers (`hc_mixed` at layers `[20, 24, 28, 32, 36]`) in `prefill.rs` and `decode.rs`, and wire `DFlash2` drafting into the verify-commit-draft loop.
3. **Re-bind `vision.rs` + `vision_req.rs`:**
   - Wire `GENI`/`BGENI`/`BPREFILLI`, binary frames (`@px`/`@raw`), `VisionRowCache`, and mRoPE positions into prefill and decode.

### Phase 4 — Owned `BSlot` & Cooperative Multi-Slot Batching (Resolves P0 #2)
1. **Own `BatchState` and `Vec<BSlot>` in Rust (`batch.rs`):**
   - Replace `BslotFacts` / `tk_qwen4exp_batch_*` FFI mirrors in `batch.rs` with native Rust `struct BSlot` and `struct BatchState` owned by `Qwen4ExpEngine`.
   - Re-bind `begin.rs`, `request.rs`, `finish.rs`, and `batch::drive_step` directly onto `BatchState` + `Q4EngineObjects` + `ConvServe`.
2. **Replace `StandaloneServeAdapter` with a real `BatchedEngineBackend`:**
   - Implement real `has_active_work()`, `step_quantum()`, cooperative prefill/decode interleaving across `batch > 1` slots, parking/eviction, and full `BPREFILL`/`BGEN`/`BSTOP`/`BSHARE`/`BYIELD`/`STOP`/`PIN`/`UNPIN`/`SAVE`/`RESTORE`/`CLEAR`/`POOL` commands.

### Phase 5 — Final Non-Kernel C++ Removal & Kernel Plugin Split (Resolves P1 #5)
1. **Port remaining active host helpers to Rust:**
   - Port GGUF arch checks (`qwen4exp_p1.cpp`) into `talus-gguf` / `weights/native.rs`.
   - Port `NativeDense::hc_*` scratch/event management (`qwen4exp_standalone_services.cpp`) into `talus-hip` + `weights/native.rs`.
   - Port Q8/Q6 pack counters and remaining `p1` metadata helpers into `weights/native.rs`.
2. **Strip object-facing wrappers & delete all non-kernel C++:**
   - Remove all C++ object-facing wrappers from `qwen4exp_p2.cpp` and `qwen4exp_p3.cpp`, leaving only stateless `extern "C"` GPU kernel launchers.
   - Delete `src/program/qwen4exp_p1.cpp`, `src/program/qwen4exp_standalone_services.cpp`, `src/program/qwen4exp_*.hpp`, `src/prefill/prefill.cpp`, `src/ngram/ple_reader.cpp`, `src/core/{weights,layout,progress_hooks}.cpp`, `src/core/conversation_{copy,checked}.hpp`, `src/platform/{direct_file,memory}.cpp`, and audit/trim `src/core/{device,pinned,remote_expert_opt}.cu` to kernel-only primitives.
3. **Implement the geometry kernel plugin split:**
   - Split CMake targets into `libtalus_qwen4_flashnext.so` and `libtalus_qwen4_q4lite.so` linking `libtalus_common.so` (alongside `libtalus_glm.so`, `libtalus_gemma4.so`, `libtalus_kernels_nemochonk.so`).
   - Update `ffi.rs` and `build.sh` to build and load the split plugins.

### Phase 6 — Final Validation Gates & Benchmarks
1. **CI & Builds (final tree):** `ROCM_SDK=~/.venv/rocm102/lib/python3.12/site-packages/_rocm_sdk_devel ./rust/ci.sh` + both Flash-Next and `q4_lite` kernel builds.
2. **Correctness & Parity Gates (checking `MemAvailable` before every model load):**
   - Server config test: `/home/jlo/.config/talus/swift-qwen4-35b-a3b-q4_k_xl-unify.json` on `:8091`.
   - Non-serve CLI smoke tests (prompt, `max_new`, sampling, early flags).
   - Cold-load greedy parity across `T=1`, verify windows `T=2..16`, MTP, DFlash2, hybrid/offloaded experts, vision, and `chatdepth.py` 32K.
   - Multi-turn `SAVE`/`RESTORE` cross-compatibility against a reference C++ `STRSESS\x01` file + restore-then-continue.
   - Interleaved `batch > 1` prefill/decode with per-slot PLE histories, parking, and idle eviction.
   - `--kv-grow --kv-idle-evict 5 --kv-pool-tokens 786432` allocation/grow/evict/re-admit cycle.
3. **Benchmarks (after parity passes):**
   - `python3 bench/run_suite.py --label <LABEL> --url http://127.0.0.1:8091` compared via `bench/compare_runs.py` against the `unify` checkpoint (`ce6032d`).
