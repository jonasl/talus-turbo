# Non-Kernel C++ Removal Plan (Tier 2 & Tier 3)

This is a self-contained execution plan for removing the remaining non-kernel C++ host/policy/orchestration code from `src/program/` and `src/core/`, completing the Rust North Star migration for `qwen4exp` (Flash-Next & `q4_lite`). All GPU compute in `src/kernels/`, `src/prefill/`, `src/nemochonk/`, `src/vision/`, and `third_party/` **stays C++/HIP**.

## Baseline (End of `unify` Branch)

### Already Completed in Tier 1 & Hook Migrations
- `src/core/kv_chunks.cpp`: delegates live to Rust `talus_mem::kv_pool::KvChunkMap` (`tk_kv_chunks_register_hooks`, `rust/crates/talus-model/src/qwen4exp/kv_chunks_hook.rs`).
- `src/core/conversation_memory.cpp`: `sample_host_memory()` delegates live to Rust `qwen4exp::conv_state::memory` (`tk_conv_memory_register_hooks`, `rust/crates/talus-model/src/qwen4exp/conv_memory_hook.rs`).
- `BgParker` (`src/program/generate.cpp:9283-9467`): duplicate C++ `std::thread`/`std::mutex`/`std::condition_variable` worker **removed**; delegates live to Rust `talus_state::AsyncParkWorker` (`tk_async_park_register_hooks`, `rust/crates/talus-model/src/qwen4exp/async_park_hook.rs`).
- `TALUS_FN_P1=0` (`src/program/qwen4exp_p1.cpp`) and `TALUS_FN_R1=0` (`src/program/qwen4exp_r1.cpp`) disable toggles **removed**.
- Legacy A/B toggles (`TALUS_FN_RUST=0`, `TALUS_FN_P2..P5=0`, `TALUS_FN_R2=0`, `TALUS_FN_R2V=0`, `TALUS_FN_CONV_CPP=1`, `TALUS_P4_CPP=1`) emit deprecation warnings in `rust/crates/talus-model/src/qwen4exp/engine.rs`.
- Kernel plugin split completed: `libtalus_common.so` (`50M`), `libtalus_kernels.so` (`57M`), `libtalus_glm.so` (`12M`), `libtalus_gemma4.so` (`2.9M`), `libtalus_kernels_q4lite.so` (`57M`), `libtalus_kernels_nemochonk.so` (`1.6M`).

### Remaining Non-Kernel C++ Inventory (~49,000 lines)

| Tier | File(s) | Lines | Current Role | Rust Counterpart |
|---|---|---:|---|---|
| **2A** | `src/core/conversation_file.cpp` | 1,256 | `STRSESS\x01` I/O for `batch > 0` | `qwen4exp/conv_state/file.rs` + `talus-state::session_file` |
| **2A** | `src/core/conversation_state.cpp` | 527 | `ConversationCache` for `batch > 0` | `qwen4exp/conv_state.rs` + `talus-state::conv_cache` |
| **2A** | `src/core/conversation_snapshot.cpp` | 449 | Snapshot capture/restore/validate | `qwen4exp/conv_state.rs` (snapshot fns) |
| **2A** | `src/core/conversation_memory.cpp` | 331 | Unregistered fallback for standalone C++ tests | `qwen4exp/conv_state/memory.rs` + `talus-mem::probe` |
| **2A** | `src/core/kv_chunks.cpp` | 224 | Unregistered fallback for `kv_chunks_test` | `talus-mem::kv_pool::KvChunkMap` |
| **2A** | `src/program/qwen4exp_p5.cpp` | 209 | P5 bridge + pinned copy staging | `talus-hip` + `qwen4exp/conv_state/` |
| **2B** | `src/core/kv_pool.cpp` | 648 | HIP VMM map/unmap/arena + `KvChunkMap` owner | `talus-hip` (VMM ops) + `talus-mem::kv_pool` |
| **2C** | `src/core/expert_cache.cpp` | 779 | C++ expert slot cache | `qwen4exp/weights/*.rs` |
| **2C** | `src/core/native_dense.cpp` | 568 | C++ dense weight loader | `qwen4exp/weights/native.rs` |
| **2C** | `src/core/weights.cpp` | 516 | C++ weight table loader | `qwen4exp/weights.rs` |
| **2C** | `src/core/native_head.cpp` | 216 | C++ head/embed loader | `qwen4exp/weights/native.rs` |
| **3A** | `src/program/qwen4exp_r2v.cpp` | 852 | Layout check + R2V bridge (`TALUS_FN_R2V_CHECK`) | `qwen4exp/verify_mtp/setup.rs` |
| **3A** | `src/program/qwen4exp_r2.cpp` | 273 | Prefill setup bridge | `qwen4exp/prefill/setup.rs` |
| **3A** | `src/program/qwen4exp_r1.cpp` | 148 | Expert/PLE source bridge | `qwen4exp/weights/` |
| **3A** | `src/program/qwen4exp_p1.cpp` | 639 | Weight-table hook bridge | `qwen4exp/weights/hooks.rs` |
| **3A** | `src/program/qwen4exp_p2.cpp` | 1,093 | Prompt-path launch wrapper bridge | `qwen4exp/prefill.rs` |
| **3A** | `src/program/qwen4exp_p3.cpp` | 899 | Decode window recorder bridge | `qwen4exp/decode.rs` |
| **3A** | `src/program/qwen4exp_p4.cpp` | 1,222 | Verifier/MTP bridge | `qwen4exp/verify_mtp.rs` |
| **3B** | `src/core/verify.cpp` | 4,478 | C++ `Verifier` state/capture/window orchestration | `qwen4exp/verify_mtp.rs` |
| **3B** | `src/core/mtp.cpp` | 2,859 | C++ `MtpDrafter` state/capture | `qwen4exp/verify_mtp.rs` |
| **3B** | `src/core/expert_source.cpp` | 5,341 | Multi-source/disk/remote expert loader | `qwen4exp/weights/` |
| **3B** | `src/core/layer.cpp` | 1,512 | C++ composed layer execution | `qwen4exp/prefill.rs` + `decode.rs` |
| **3B** | `src/core/session.cpp` | 994 | C++ `SessionState` device buffers | `qwen4exp/skeleton.rs` |
| **3B** | `src/core/graph.cpp` | 146 | C++ HIP graph helper | `talus-hip::graph` |
| **3B** | `src/core/layout.cpp` | 81 | C++ tensor layout helper | `qwen4exp/skeleton.rs` |
| **3C** | `src/program/generate.cpp` | 23,647 | Inverted owner: `qwen4exp_engine_main`, `bs[]`, `batch_step()`, `slot_prefill_*` | `qwen4exp/engine.rs` + new `qwen4exp/batch.rs` |

*(Also check: `src/core/kv_chunks.cpp` and `conversation_memory.cpp` remain in `CMakeLists.txt` solely because standalone `tests/core/kv_chunks_test.cpp` and `tests/core/conversation_memory_test.cpp` link them without a Rust host.)*

## Execution Strategy (Strict Incremental Cuts)

Every cut must compile cleanly via `ROCM_SDK=... ./build.sh`, pass `cargo test --workspace`, pass `cargo clippy --workspace --all-targets -- -D warnings`, and pass its parity gate on `gfx1151` before starting the next cut.

### Cut 2A — Move `qwen4exp` `batch > 0` Conversation State to Rust (`~3,000 lines`)
1. Extend `rust/crates/talus-model/src/qwen4exp/conv_state/serve.rs` (`P5Hooks` / `Piece5ConvState`) so `ConversationCache` and `Checkpoint` chains are keyed per session (`lane = 0` main, `lane = 1..=n_slots` batch slots), rather than assuming a single live conversation.
2. In `src/program/generate.cpp`, replace all direct `conversations.*` calls in:
   - `park_slot_cached` (~line 11794)
   - `BPREFILL` `best`/`take`/`put` (~lines 15238–15257)
   - `BGEN` `best`/`take`/`put` (~lines 16889–16909)
   - `CLEAR`/`RESET` (~lines 11545, 13524, 13665, 15143, 16819, 17934, 18210)
   with calls through `p5_hooks` (using the `slot` parameter).
3. Remove the `info.batch <= 0` guard in `rust/crates/talus-model/src/qwen4exp/engine.rs:2842`.
4. Move the 8 MiB double-buffered pinned copy helper (`P5PinnedStage` in `src/program/qwen4exp_p5.cpp`) into `talus-hip`.
5. Port `tests/core/conversation_*_test.cpp` cases into `talus-state` / `qwen4exp::conv_state::tests`, then delete:
   - `src/core/conversation_file.cpp`
   - `src/core/conversation_state.cpp`
   - `src/core/conversation_snapshot.cpp`
   - `src/core/conversation_memory.cpp` (plus `conversation_memory_hooks.h`)
   - `src/core/kv_chunks.cpp` (after moving `kv_chunks_test.cpp` checks to `talus-mem::kv_pool`, already covered)
   - `src/program/qwen4exp_p5.cpp`
   - `BgParker` synchronous fallback in `generate.cpp`.
- **Parity gate:** Multi-turn `SAVE`/`RESTORE` cross-compatibility test, `batch > 1` interleaved prefill/decode with parking/eviction enabled, and `bench/run_suite.py --label unify_qwen4`.

### Cut 2B — Move `src/core/kv_pool.cpp` VMM Allocator to `talus-hip` (`~648 lines`)
1. Expose thin HIP VMM primitives in `rust/crates/hip-sys` and `rust/crates/talus-hip::vmm` (`hipMemCreate`, `hipMemAddressReserve`, `hipMemMap`, `hipMemSetAccess`, `hipMemUnmap`, `hipMemRelease`, granularity query).
2. Implement `KvVmmPool` in `talus-mem::kv_pool` pairing `KvChunkMap` (already pure Rust) with `talus-hip::vmm` mappings and `retain_chunks` hysteresis.
3. Keep a minimal C struct of device pointers passed to QSA/GDN launch wrappers (no policy, no mutexes, no free stacks in C++).
4. Remove `src/core/kv_pool.cpp` from `CMakeLists.txt` and delete it.
- **Parity gate:** `--kv-grow --kv-idle-evict 5 --kv-pool-tokens 786432` allocation/grow/evict/re-admit cycle on `gfx1151` checking `POOL` counts and `MemAvailable`.

### Cut 2C — Retire C++ Weight/Cache Loaders (`~2,079 lines`)
1. Audit every remaining reference in `src/program/generate.cpp` and `src/core/` to `expert_cache.cpp`, `native_dense.cpp`, `native_head.cpp`, and `weights.cpp`.
2. Remove the deprecated `TALUS_FN_RUST=0` and `--cpp-engine` CLI paths in `rust/crates/talus-model/src/qwen4exp/cli.rs` and `engine.rs` (and update `use_cpp_engine` tests).
3. Move any still-needed multi-GPU tensor upload helper into `qwen4exp/weights/native.rs`.
4. Delete `src/core/expert_cache.cpp`, `src/core/native_dense.cpp`, `src/core/native_head.cpp`, `src/core/weights.cpp`, and `src/program/qwen4exp_p1.cpp`.
- **Parity gate:** `qwen4exp` cold load + greedy token match vs reference + `bench/run_suite.py`.

### Cut 3A — Strip C++ Bridge & Scratch-Check Code (`~1,273 lines`)
1. Delete `TALUS_FN_R2V_CHECK` scratch-object comparison helpers (`g_bypass`, `check_on`, `alloc_size`, `dev_bytes_equal`) from `src/program/qwen4exp_r2v.cpp`.
2. Remove `TALUS_FN_P2=0`, `TALUS_FN_P3=0`, `TALUS_FN_P4=0`, `TALUS_P4_CPP=1`, `TALUS_FN_R2=0`, `TALUS_FN_R2V=0`, `TALUS_FN_CONV_CPP=1` from both Rust and C++.
3. Delete `qwen4exp_r1.cpp` and `qwen4exp_r2.cpp` once Rust owns their objects directly (after Cut 3B).

### Cut 3B — Pure-Rust `Verifier`, `MtpDrafter`, `SessionState`, and `ExpertSource` (`~15,400 lines`)
1. **Extract launch-only C ABI shims:** Keep only stateless kernel launchers (`extern "C" tk_qwen4exp_*_launch(...)`) in `src/program/talus_qwen4exp_kernels.cpp` (or split into `build/libtalus_qwen4_flashnext.so` / `build-q4lite/libtalus_qwen4_q4lite.so` linking `libtalus_common.so`).
2. **Rust `SessionState` (`qwen4exp/skeleton.rs`):** Allocate `GdnLayerState`, `QsaLayerState`, `PleStateLayout`, and scratch arenas directly via `talus_hip::DevBuf` (replacing `src/core/session.cpp`, `layer.cpp`, `layout.cpp`, `graph.cpp`).
3. **Rust `Verifier` & `MtpDrafter` (`qwen4exp/verify_mtp.rs`):** Replace C++ `Verifier` (`verify.cpp`) and `MtpDrafter` (`mtp.cpp`) with direct Rust HIP graph capture (`talus_hip::graph`) over the stateless kernel launchers.
4. **Rust `ExpertSource` (`qwen4exp/weights/`):** Retire `src/core/expert_source.cpp` once disk/mmap/remote expert loading lives solely in Rust (keeping CPU pool execution in `strata_kernels_cpu` only if still needed).
- **Parity gate:** Bitwise greedy decode parity across `T = 1`, verify windows `T = 2..16`, MTP, DFlash2, hybrid mode, vision, and `chatdepth.py` 32K.

### Cut 3C — Replace `src/program/generate.cpp` with Pure-Rust `qwen4exp::batch` (`~23,647 lines`)
1. Create `rust/crates/talus-model/src/qwen4exp/batch.rs` owning `bs[]` (`BSlot` vector of Rust `SessionState` + token logs + samplers + `SlotPrefillState`), `batch_step()`, `slot_prefill_begin/step/finish/cancel`, `PostEmitWorker`, and `OverlapWorker`.
2. Implement `talus_sched::BatchedEngineBackend` for `Qwen4ExpEngine` (running inside the unified `serve_batched_stdio` loop from `docs/RUST_REUSE_PLAN.md` Workstream R1).
3. Flip `talus-cli` `qwen4exp` entrypoint (`run_qwen4exp_cli`) to instantiate `Qwen4ExpEngine` directly without calling `qwen4exp_engine_main`.
4. Delete `src/program/generate.cpp` and `src/program/qwen4exp_p{2,3,4}.cpp` + `qwen4exp_r2v.cpp`, leaving only stateless GPU kernel launchers in `CMakeLists.txt`.
5. At this point, also split Flash-Next (`qwen4_flashnext`) and `q4_lite` (`qwen4_q4lite`) into tiny pure-kernel `.so` plugins alongside `libtalus_common.so`, `libtalus_glm.so`, `libtalus_gemma4.so`, and `libtalus_nemochonk.so`.

## Recommended Verification Per Cut
- `ROCM_SDK=~/.venv/rocm102/lib/python3.12/site-packages/_rocm_sdk_devel ./build.sh`
- `cd rust && cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace && cargo deny check licenses && cargo build --release -p talus-cli -p talus-server`
- Sequential GPU runs (checking `MemAvailable >= 50 GiB` before each load): `bench/run_suite.py --label unify_qwen4 --url http://127.0.0.1:8081` compared via `bench/compare_runs.py` against the `unify` checkpoint (`ce6032d`).
