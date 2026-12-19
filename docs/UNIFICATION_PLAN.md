# Engine Unification Plan (Rust North Star)

This document captures the plan for consolidating duplicated host/policy code across our three primary engines—**Qwen4 (`qwen4exp`, including Flash-Next)**, **NemoChonk (`nemochonk`)**, and **Gemma 4 (`gemma4`)** (and reusing shared pieces in `qwen35`, `laguna`, `mimo`, and `glm` where they fit)—while migrating remaining C++ host/policy paths to Rust and retiring duplicate C++ code.

## North Star Architecture

Every engine except `qwen4exp` already runs its host and policy layer in Rust and only calls C++/HIP kernels. `qwen4exp` is the outlier because its port from the Strata fork ancestor stopped midway and left an **inverted** ownership model (`src/program/generate.cpp` still owns process lifetime and `batch > 0` state, calling back into Rust `p1`–`p5` hooks).

Target boundary:
- **Rust owns all policy, state, and orchestration:** scheduler, batching, `BPREFILL` interleaving, KV pool allocation/chunking/eviction policy, conversation parking and session files, RAM admission and pressure shedding, speculative decoding/sampling/grammar, vision/NPU job orchestration, CLI, and `MEM`/`POOL`/error wire protocol.
- **C++/HIP keeps only compute:** `src/kernels/**` (launch-only GPU kernels and minimal thin ABI shims for HIP/VMM/NPU/ViT device ops). No policy decisions, no schedulers, no LRU caches, no file formats, and no duplicate fallback branches.

## Remaining C++ Host/Policy Inventory (`qwen4exp`)

| C++ surface | Status | Rust counterpart |
|---|---|---|
| `src/core/conversation_{file,memory,snapshot,state}.cpp` | Duplicate policy: active for `qwen4exp` `batch > 0` and when `TALUS_FN_CONV_CPP=1` / `TALUS_FN_P5=0`. | `talus-state::{conv_cache,session_file,async_park}` + `qwen4exp/conv_state/` (currently only enabled when `info.batch <= 0`). |
| `src/program/generate.cpp` | Inverted owner: still owns `batch > 0` (`bs[]`, `serve_batch_step`), `bg_park`, `OverlapWorker`, and C++ A/B fallback arms (`TALUS_FN_RUST=0`, `TALUS_FN_P1=0`..`P5=0`). | Partial in `qwen4exp/{engine,weights,prefill,decode,verify_mtp,conv_state}.rs`; `batch > 0` scheduler not ported yet. |
| `src/core/kv_pool.cpp`, `src/core/kv_chunks.cpp`, `src/core/vmm.cpp` | C++-only paging and VMM pool bookkeeping. | `talus-mem::kv_pool` (`KvChunkMap`, `SessionPoolController`, Phase 3); HIP/VMM thin wrappers remain until `qwen4exp` `batch > 0` switches. |
| `src/core/verify.cpp`, `src/core/mtp.cpp` | Duplicate fallback behind `TALUS_FN_P4=0` / `TALUS_P4_CPP=1` and non-standard configs. | `qwen4exp/verify_mtp.rs`. |
| `src/core/expert_source.cpp`, `expert_cache.cpp`, `native_{dense,head}.cpp`, `weights.cpp` | Duplicate fallback behind `TALUS_FN_P1=0` and multi-GPU paths. | `qwen4exp/weights/*.rs`. |
| `src/core/session.cpp`, `layer.cpp`, `layout.cpp`, `graph.cpp` | Device-state/layout glue tied to C++ `SessionState`. | Shrinks to launch-only descriptors once Rust owns `SessionState` and `KvPool`. |
| `src/program/qwen4exp_{p1..p5,r1,r2,r2v}.cpp` | Transition bridges between Rust hooks and C++. | Retire once Rust calls launch-only kernel ABIs directly. |

## Phased Plan

### Phase 1 — Shared Rust Foundation & Low-Risk Cleanup
1. **Dependency layering:** Remove unused `talus-model` dependency from `talus-sched/Cargo.toml` so `talus-model` can depend directly on `talus-sched` without cycles.
2. **Protocol framing in `talus-sched::framing`:** Move `MAX_FRAME_BYTES`, `parse_img_px`, `parse_img_bytes`, `frame_len`, and `read_frame` out of `qwen4exp/vision.rs` into `talus-sched::framing`, re-exporting from `qwen4exp/vision.rs` for compatibility.
3. **Unified `InputQueue` in `talus-sched::input_queue`:** Frame-aware, `STOP`-intercepting background stdin queue with `next_line`, `try_next_line`, `next_line_timed`, and `WaitLine`. Replace duplicated `struct InputQueue` definitions in `gemma4/serve.rs`, `nemochonk_serve.rs`, `mimo/serve.rs`, and `laguna/serve.rs`.
4. **Unified memory probing & telemetry:** Extend `talus-mem::probe` with `ProcMemFigures` / `probe_mem_figures()` (VmRSS, RssFile, RssAnon, amdgpu DRM GTT, KFD APU VRAM). Add `talus-sched::telemetry` (`emit_mem_line`, `emit_pool_line`, `format_pool_slots`). Replace `nemochonk_serve.rs`'s duplicated `/proc` parser and unify `MEM`/`POOL` formatting in `nemochonk_serve.rs` and `gemma4/serve.rs`.
5. **Consolidate `DevBuf` into `talus-hip::DevBuf`:** Replace duplicated `struct DevBuf` definitions in `gemma4/engine.rs`, `nemochonk/ffi.rs`, and `talus-state/src/q36_disk.rs`.

### Phase 2 — Unified Rust Conversation Parking & Session Files (`talus-state`)
1. **Shared conversation parking cache (`talus-state::conv_cache`):** LRU cache with byte budget, slot cap, `min_tokens`, pinning, `KvReuse` hook, `mem_dirty` tracking, `Shed` integration with `talus-mem::pressure`, and physical RAM-floor admission policy (`memory_admit` + eviction loop).
2. **Shared session container format & wire contract (`talus-state::session_file`):** Versioned `STRSESS\x01`-compatible header/trailer framing with FNV-1a hashes, `O_DIRECT` + buffered fallback, atomic temp-file publish, `SessionError`, `SessionStatus`, and unified `SAVED` / `RESTORED` / `SERR <kind> <published> <msg>` protocol line formatters.
3. **Shared async background parking worker (`talus-state::async_park`):** Condvar-driven worker thread so parking offloads host copy/staging without blocking the serving loop, with `flush` and graceful shutdown on drop.
4. **Engine migration:**
   - `nemochonk`: replace ad-hoc `Vec<ParkedConversation>`, `NCHK0001` format, and `ERR SAVE:`/`ERR RESTORE:` lines with `talus-state::conv_cache` + `talus-state::session_file` (adding RAM-floor admission and slot cap, and wiring `talus-mem::pressure::Shed`).
   - `gemma4`: add real `talus-state::conv_cache` conversation parking and `SAVE`/`RESTORE` support (preserving resident-KV `stashed` continuation as a fast path, while parking evicted conversations so idle eviction no longer forces full reprefill).
   - `qwen4exp/conv_state`: reuse shared `SessionError`, `SessionStatus`, wire formatting, and RAM-admission primitives from `talus-state` while preserving byte-for-byte `STRSESS\x01` compatibility.
5. **C++ deletion gate (completed in Phase 4):** Delete `src/core/conversation_{file,memory,snapshot,state}.cpp`, `conversation_{checked,copy}.hpp`, `bg_park` in `generate.cpp`, and `TALUS_FN_CONV_CPP` / `TALUS_FN_P5=0` once `qwen4exp` `batch > 0` runs on `talus-state`.

### Phase 3 — Unified Rust KV Pool Manager & Paging (`talus-mem::kv_pool`)
1. **Pure-Rust `KvChunkMap`:** Exact port of `src/core/kv_chunks.cpp` (lowest-chunk-first free stack, trash chunk sentinel, `reserve` with atomic failure, `shrink`, `swap`, `steal`, `give_back`, retain/unmap hysteresis, and monotonic `version`).
2. **Unified `SessionPoolController`:** Shared `per_session_kv_cap`, `kv_growth_cap` planning and warnings, lazy-session state machine (`lazy`, `mark_allocated`, `mark_freed`, `last_active`, `due_for_idle_evict`), and `PoolFigures` / `POOL` reporting.
3. **Engine migration:** Wire `SessionPoolController` into `nemochonk/engine.rs` and `gemma4/engine.rs` (plus `nemochonk_serve.rs` and `gemma4/serve.rs` idle eviction sweeps).
4. **C++ deletion gate (completed in Phase 4):** Once `qwen4exp` `batch > 0` binds directly to Rust `KvChunkMap` + thin `talus-hip` VMM ops, delete `src/core/kv_chunks.cpp` and `src/core/kv_pool.cpp`.

### Phase 4 — Unified Rust Multi-Slot Scheduler & Retire `generate.cpp`
1. **Completed:** Extracted `PrefillSchedMode`, `PrefillCand`, `prefill_sched_from_env`, `select_prefill_slot` (Fair/SJF/RR, fast-track, aging, KV-growth guard), `SlotCommand` / `parse_slot_command`, and `BatchedEngineBackend` into `talus-sched::batch`.
2. **Completed:** Migrated `nemochonk_serve.rs`, `gemma4/serve.rs`, and `qwen4exp/engine.rs` (`batch > 0` command dispatch) onto `talus_sched::parse_slot_command`; migrated `nemochonk_serve.rs` off its private copy of `select_prefill_slot`; moved `grammar.rs` into `talus-model::grammar` (re-exported in `talus-cli/src/grammar.rs`); wired `SessionPoolController` idle-eviction tracking into `nemochonk_serve.rs` and `gemma4/serve.rs`.
3. **Remaining (gated on GPU parity run):**
   - Port `qwen4exp` `batch > 0` callbacks (`tk_qwen4exp_serve_batch_active`, `tk_qwen4exp_serve_batch_step`, `tk_qwen4exp_serve_batch_stop`, `tk_qwen4exp_serve_slot_prefill_*`, and `bg_park` in `src/program/generate.cpp:23020-23140`) onto `BatchedEngineBackend`, `talus-state`, and `talus-mem::kv_pool::KvChunkMap`.
   - Move `nemochonk_serve.rs` into `talus-model::nemochonk::serve` once both engines run inside the unified `BatchedEngineBackend` driver loop.
   - Delete `src/core/conversation_*.cpp`, `src/core/kv_pool.cpp`, `src/core/kv_chunks.cpp`, and `bg_park`.

### Phase 5 — Shared Vision, Spec/Sampling & C++ Fallback Deletion
1. Extract `VisionWorker`, `VisionRowCache`, and `GENI`/`BGENI` token parsing into a shared module (`qwen4exp`, `nemochonk`, and future `gemma4` tower).
2. Fold `nemochonk`'s `NemochonkSpecPolicy` and `gemma4`'s `ssamp` helpers into `talus-spec`, and move shared grammar/mask plumbing into `talus-model::grammar`.
3. Align `talus-core-api` traits (`ModelAdapter`, `PrefixCache`, `DeviceDrafter`, `SpecController`) with the real serving contract.
4. Gate and delete remaining C++ fallback flags (`TALUS_FN_P1=0`..`P4=0`, `TALUS_P4_CPP=1`, `TALUS_FN_RUST=0`, `TALUS_FN_R2=0`, `TALUS_FN_R2V=0`), `src/program/generate.cpp`, and `qwen4exp_p*.cpp` bridges.

## Gemma4 Merge-Readiness Findings (`~/Documents/GEMMA_MERGE_CHONK.md`)

`gemma4` is already merged into `main`, so there is no pending merge conflict—however, the review identified concrete P0 correctness and P1 policy/integration gaps that belong directly in this unification plan (so fixes land in shared components once rather than being patched per engine):

### P0 — Gemma4 Correctness Fixes (fix before release sign-off)
1. **Prefix rollback after SWA ring wrap (`gemma4/engine.rs:truncate_to`):** resetting `next`, `stored`, and `mirror_upto` does not restore evicted ring rows, and `mirror_upto = min(old, c)` does not prove FP32 or FP16 mirror validity. Restore affected rows or fall back to full re-prefill when rollback cannot be proven safe; invalidate/resync affected FP16 mirrors together. Add wrap-then-rewind-vs-cold-prefill regression test.
2. **Solo MTP save/growth ordering (`gemma4/engine.rs:mtp_verify`):** `mtp_save_regions(t)` runs before `forward` can grow global pools (`ensure_pool_rows(t)`), risking mismatched save/restore geometries. Grow before saving, matching packed verification.
3. **MTP commit FP16 mirror rollback (`gemma4/engine.rs:mtp_commit` / `mtp_commit_window`):** neither updates `mirror_upto`, so WMMA attention can skip repairing rows after rewinding past a speculative tail. Restore or invalidate/resync mirrors on commit and add deep-MTP + ring-wrap + WMMA rollback tests.
4. **Deep single-slot packed MTP session selection (`gemma4/engine.rs:attn_layer`):** WMMA prefill branch reads `self.sessions[self.cur]` instead of the explicit chain session, risking cross-session KV reads in release builds when another session was active last. Make every attention path session-explicit (or activate and validate the chain session before entering WMMA).

### P1 — Robustness, Policy & Integration (mapped to shared Phase 3–5 work)
5. **Failure-atomic pool growth (`gemma4/engine.rs:ensure_pool_rows_for`):** allocate all replacement K/V/mirror buffers first, then commit pointers and metadata together (preserving old state on error and setting `mem_dirty`). Add tests for growth across `forward`/`decode_window`/`mtp_verify_window`, exact-fit, `KV pool full` without silent wrapping, and allocation failure. *(Phase 3/4)*
6. **Reconcile effective context and KV-budget semantics:** align `Gemma4Options::max_ctx`, the engine pool floor, `READY`, batched `slot_ctx`, `--kv-pool-tokens` (currently per-session global-layer cap excluding fixed SWA rings and FP16 mirrors), and `--no-kv-grow` (currently lazy allocation only). Enforce prompt + generation against the actual session/slot cap. *(Phase 3/4 — `SessionPoolController`)*
7. **Fix `POOL` slot mapping and live telemetry (`gemma4::kv_pool_figures`):** match NemoChonk's fixed-slot convention (`slots[0..n_slots]` indexed by slot ID with zero for lazy slots, `main = solo_session`), refresh solo `POOL` on live token progress instead of only `mem_dirty`, and reset all batch sessions on batched `CLEAR`/`RESET`. Validate `/v1/talus/status`, `/slots`, and `talus-tui`. *(Phase 4 — `talus-sched::telemetry` + `SessionPoolController`)*
8. **Per-session idle eviction:** `gemma4` (and `nemochonk`) currently run the idle-eviction sweep only when no batch slot is active, so one long-running slot blocks evicting idle siblings. Run per-session `SessionPoolController::is_due_for_evict` sweeps when sibling slots are active, or explicitly document global-idle-only semantics. *(Phase 4 — `BatchedEngineBackend::evict_idle`)*
9. **Align CLI flags with server:** accept `--slots` as an alias for `--batch` (or reject loudly) so server/engine mode cannot silently diverge; align `--mmproj` / `--vision` with `TALUS_VISION_MM` / server native config. *(Phase 4/5 — shared CLI)*

### Additional Gemma4 Cleanup Notes
- **Global-layer distinct K/V is intentional:** kernels honor non-null V pools; remove/clarify stale `V ≡ K` comments without altering allocation.
- **Docs to update after code fixes:** `docs/ARCHITECTURE.md` (Gemma4 drafter and native vision status), `docs/MODELS.md` (Gemma4 now supports in-process parking + unified `STRSESS` `SAVE`/`RESTORE`; note `KV pool full` vs decode-at-cap `length`), and `docs/ENGINE-BRINGUP.md` (correct P8 mirror-rewind, P22 ring-safety, and P38 eager/lazy statements).

## Verification Strategy (Phases 1–3)

Because model test instances cannot be co-hosted in available memory on this box, Phases 1–3 are verified via:
- CPU unit tests covering framing, `InputQueue` (`STOP` interception, binary frames, timeouts, EOF), `DevBuf` empty/RAII invariants, `ProcMemFigures` parsing, `ConversationCache` (LRU, byte/slot caps, pinning, RAM-floor admission, shedding), `session_file` (round-trip, corruption/hash detection, atomic publish, format strings), `AsyncParkWorker` (ordering, flush, error propagation, drop), `KvChunkMap` (full contract parity with `kv_chunks.cpp`), and `SessionPoolController` (cap math, lazy lifecycle, idle eviction).
- Targeted CPU micro-benchmarks (implemented as ignored/explicit or timed tests in `talus-state`, `talus-mem`, and `talus-sched`) measuring `KvChunkMap` reserve/shrink/swap/steal/give_back latency, `ConversationCache` LRU churn, `session_file` checksum + write/read throughput, and `InputQueue` push/pop throughput.
- Workspace gates: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `cargo deny check licenses`, and `python3 tools/check_claims.py check`.

## Deprecation Gates (Before Deleting Any C++ Path in Phases 4–5)

1. Bitwise/numerical parity between C++ and Rust paths on deterministic greedy decode, multi-turn resume, `SAVE`/`RESTORE` cross-compatibility, and `batch > 1` interleaved prefill/decode.
2. Throughput and latency parity on `gfx1151` (prefill, decode, TTFT, async park stall time).
3. Memory-safety parity under `MemAvailable` pressure (`insufficient_memory`, `Shed`, `kv_idle_evict`).
4. Explicit deprecation cycle for any externally referenced `TALUS_FN_*=0` flag, then remove flag and dead C++ together.
