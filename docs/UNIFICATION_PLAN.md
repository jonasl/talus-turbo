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
| `src/core/kv_pool.cpp`, `src/core/vmm.cpp` | C++-only paging and VMM pool bookkeeping; `kv_chunks.cpp` and its test hook are removed. | `talus-mem::kv_pool` (`KvChunkMap`, `SessionPoolController`, Phase 3); HIP/VMM thin wrappers remain until `qwen4exp` `batch > 0` switches. |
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
1. **Pure-Rust `KvChunkMap`:** Exact port of the former C++ implementation (lowest-chunk-first free stack, trash chunk sentinel, `reserve` with atomic failure, `shrink`, `swap`, `steal`, `give_back`, retain/unmap hysteresis, and monotonic `version`).
2. **Unified `SessionPoolController`:** Shared `per_session_kv_cap`, `kv_growth_cap` planning and warnings, lazy-session state machine (`lazy`, `mark_allocated`, `mark_freed`, `last_active`, `due_for_idle_evict`), and `PoolFigures` / `POOL` reporting.
3. **Engine migration:** Wire `SessionPoolController` into `nemochonk/engine.rs` and `gemma4/engine.rs` (plus `nemochonk_serve.rs` and `gemma4/serve.rs` idle eviction sweeps).
4. **C++ deletion gate:** `src/core/kv_chunks.cpp` and its standalone test hook are removed; `src/core/kv_pool.cpp` remains until `qwen4exp` `batch > 0` binds directly to Rust `KvChunkMap` + thin `talus-hip` VMM ops.

### Phase 4 — Unified Rust Multi-Slot Scheduler & Retire `generate.cpp`
1. **Completed:** Extracted `PrefillSchedMode`, `PrefillCand`, `prefill_sched_from_env`, `select_prefill_slot` (Fair/SJF/RR, fast-track, aging, KV-growth guard), `SlotCommand` / `parse_slot_command`, `BatchedEngineBackend`, `PoolReportTimer`, and `IdleEvictTimer` into `talus-sched::batch`.
2. **Completed:** Migrated `nemochonk::serve`, `gemma4::serve`, and `qwen4exp::engine` (`batch > 0` command dispatch, immediate `BSTOP <slot>` interception via `talus_sched::parse_bstop_slot`, and `talus_sched::select_prefill_slot` in `step_slot_prefill`) onto shared `talus-sched` primitives; moved `grammar.rs` into `talus-model::grammar`; wired `SessionPoolController` active-loop per-session idle eviction into `nemochonk::serve` and `gemma4::serve`.
3. **Completed:** Moved `nemochonk_serve.rs` into `talus-model::nemochonk::serve` (thin shim left in `talus-cli/src/nemochonk_serve.rs`, matching `gemma4`, `mimo`, and `laguna`).
4. **Completed:** End-to-end mid-prefill cancellation (`PeerDisconnectGuard` in `talus-server`, immediate `BSTOP`/`STOP` checks in `admit`/`admit_prefill`, and lock-free `BSTOP <slot>` interception in `InputQueue` + `qwen4exp::StdinReader`).
5. **Completed (live Rust hooks into `qwen4exp` `batch > 0`):** `KvChunkMap` (`talus_mem::kv_pool`), `sample_host_memory` (`conv_state::memory`), and `BgParker` (`talus_state::AsyncParkWorker`, C++ duplicate thread removed).
6. **Completed benchmark gate (pre-merge `unify`):** Verified live on `gfx1151` across `qwen4`, `gemma4`, and `nemochonk` with zero errors/crashes (see `docs/RESULTS.md` / `bench/results/unify_*`).
7. **Remaining (tracked in [CPP_REMOVAL_PLAN.md](CPP_REMOVAL_PLAN.md)):** Cut 2A–3C covering `conversation_{file,state,snapshot}.cpp`, `kv_pool.cpp`, C++ weight/cache loaders, `verify.cpp`, `mtp.cpp`, `expert_source.cpp`, `layer.cpp`, `session.cpp`, `qwen4exp_p*.cpp`, and `generate.cpp`.

### Phase 5 — Kernel Plugin Split, Shared Vision/Spec & C++ Fallback Deletion
1. **Completed plugin splits (all built in parallel by default `./build.sh`):**
   - `build-common/libtalus_common.so`: truly shared leaf primitives (`native_mmvq`, `native_bf16`, `dequant_bf16`, `iq_kernels`, `rdna_mmvq`, `talus_rowpad`), zero external `strata::` deps.
   - `build/libtalus_kernels.so`: shared runtime + Flash-Next / `qwen35` / `laguna` / `mimo` / `strata_mmq` / `strata_prefill`.
   - `build/libtalus_glm.so`: standalone GLM-5.3-Flash plugin (auto-loaded by `glm/ffi.rs` with fallback).
   - `build/libtalus_gemma4.so`: standalone `gufo-gemma4` + `gemma4v` plugin (auto-loaded by `talus-kernels-sys` with fallback).
   - `build-q4lite/libtalus_kernels_q4lite.so`: links `libtalus_common.so`; excludes unused `laguna`, `glm`, `gufo-gemma4`, and `gemma4v`.
   - `build-nemochonk/libtalus_kernels_nemochonk.so`: standalone NemoChonk plugin.
2. **Completed:** Shared `GENI`/`BGENI`/`BPREFILL` token stripping, `parse_img_key_list`, `@raw` frame slicing (`talus-sched::framing`), and `AsyncVisionWorker<J, R>` (`talus-sched::vision_worker`, adopted by both `nemochonk` and `qwen4exp`).
3. **Completed:** Extracted online-calibrated `HybridSpecPolicy` into `talus-spec::spec_policy`, sparse-dist speculative round helpers (`softcap_inplace`, `sparse_dist_from_logits`, `decide_spec_round_timed`) into `talus-spec::ssamp`, shared grammar/mask plumbing in `talus-model::grammar`, and shared `STRSESS\x01` constants/error taxonomy/errno mapping in `talus-state::session_file` (reused by `qwen4exp/conv_state/file.rs`).
4. **Completed (`LayerKind::Gdp`):** Added `LayerKind::Gdp` to `talus-core-api` (`CONTRACT_VERSION = 0`).
5. **Tier 1 C++ fallback cleanup completed:** Removed `BgParker`'s duplicate C++ worker thread, removed `TALUS_FN_P1=0` and `TALUS_FN_R1=0` disable switches, and added deprecation warnings for remaining legacy A/B toggles (`TALUS_FN_RUST=0`, `TALUS_FN_P2..P5=0`, `TALUS_FN_R2=0`, `TALUS_FN_R2V=0`, `TALUS_FN_CONV_CPP=1`, `TALUS_P4_CPP=1`).
6. **Follow-up plans (ready for next sessions):**
   - Cross-engine Rust reuse: [RUST_REUSE_PLAN.md](RUST_REUSE_PLAN.md)
   - Tier 2 & Tier 3 non-kernel C++ removal: [CPP_REMOVAL_PLAN.md](CPP_REMOVAL_PLAN.md)

## Gemma4 Merge-Readiness Findings (`~/Documents/GEMMA_MERGE_CHONK.md`)

`gemma4` is already merged into `main`, so there is no pending merge conflict—however, the review identified concrete P0 correctness and P1 policy/integration gaps that belong directly in this unification plan (so fixes land in shared components once rather than being patched per engine):

### P0 — Gemma4 Correctness Fixes (fix before release sign-off)
1. **Prefix rollback after SWA ring wrap (`gemma4/engine.rs:try_truncate_to`):** **FIXED** — checks `is_swa_truncate_safe(stored, rows, swa_window, target)` across all SWA layers, resets & falls back to full re-prefill in `gemma4/serve.rs` if wrapped past the safe window, and invalidates FP16 mirrors when rewinding wrapped pools (GPU wrap-vs-cold parity test pending).
2. **Solo MTP save/growth ordering (`gemma4/engine.rs:mtp_verify`):** **FIXED** — calls `ensure_pool_rows_for(self.cur, t)` before `mtp_save_regions(t)`, matching packed verification.
3. **MTP commit FP16 mirror rollback (`gemma4/engine.rs:mtp_commit` / `mtp_commit_window`):** **FIXED** — rewinds `mirror_upto` to `min(c)` (or `0` when the verify window wrapped a pool) so WMMA always resyncs repaired rows (GPU deep-MTP + ring-wrap + WMMA test pending).
4. **Deep single-slot packed MTP session selection (`gemma4/engine.rs:attn_layer`):** **FIXED** — WMMA prefill branch reads `groups[0].0` explicitly instead of `self.cur`, with a release-active assertion.

### P1 — Robustness, Policy & Integration (mapped to shared Phase 3–5 work)
5. **Failure-atomic pool growth (`gemma4/engine.rs:ensure_pool_rows_for`):** **FIXED** — validates fit across all global layers, stages all replacement K/V/mirror buffers and D2D copies first, then commits pointers and `rows` together (setting `mem_dirty`). Allocation-failure/cap-boundary GPU tests pending.
6. **Reconcile effective context and KV-budget semantics:** **FIXED (`slot_ctx` cap alignment)** — `serve_batched` clamps `slot_ctx` to per-session `kv_growth_cap` (when `>= 1024`), logging when clamped; `--kv-pool-tokens` splits across sessions via `SessionPoolController` / `per_session_kv_cap` and `check_global_pool_fit` rejects overflow with `KV pool full`.
7. **Fix `POOL` slot mapping and live telemetry (`gemma4::kv_pool_figures`):** **FIXED** — matches NemoChonk's fixed-slot convention (`slots[0..n_slots]` indexed by slot ID with zero for lazy slots, `main = solo_session`), batched `CLEAR`/`RESET` resets every session, and solo `run_gen` refreshes `POOL` live (200 ms throttled). Remaining: validate `/v1/talus/status`, `/slots`, and `talus-tui`.
8. **Per-session idle eviction:** **FIXED** — both `gemma4/serve.rs` and `nemochonk_serve.rs` now run per-session `SessionPoolController::is_due_for_evict` sweeps on a 1 s cadence even while sibling batch slots remain active.
9. **Align CLI flags with server:** **FIXED** — `talus-cli` accepts `--slots` as an alias for `--batch`, parses `--mmproj`/`--vision`, and forwards `cfg.mmproj` into `Gemma4Options::mmproj_path` (warning if `--vision` lacks `--mmproj` / `TALUS_VISION_MM`).

### Additional Gemma4 Cleanup Notes
- **Global-layer distinct K/V is intentional:** **DONE** — corrected stale `V ≡ K` note in `docs/ENGINE-BRINGUP.md` without altering allocation.
- **Docs updated:** **DONE** — updated `docs/ARCHITECTURE.md`, `docs/MODELS.md`, and `docs/ENGINE-BRINGUP.md` (P8 mirror-rewind, P22 ring-safety, and P38 fixed-slot `POOL` / live refresh / active-loop eviction).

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
