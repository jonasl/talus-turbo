# Cross-Engine Rust Code Reuse Plan

This is a self-contained execution plan for consolidating the remaining duplicated Rust host/serving/policy code across Talus engines (`qwen4exp`, `nemochonk`, `gemma4`, `qwen35`, `laguna`, `mimo`, and `glm`). An agent can start directly from this document without re-surveying the codebase.

## Baseline (End of `unify` Branch)

Already shared and live-verified across engines:
- `talus-sched::framing`: `MAX_FRAME_BYTES`, `parse_img_px`, `parse_img_bytes`, `frame_len`, `read_frame`, `VisionLineMeta`, `strip_vision_tokens`, `parse_img_key_list`, `slice_raw_vision_frame`.
- `talus-sched::input_queue`: frame-aware `InputQueue`, `WaitLine`, `STOP` + lock-free `BSTOP <slot>` interception (`parse_bstop_slot`, `MAX_TRACKED_SLOTS = 64`).
- `talus-sched::batch`: `PrefillSchedMode`, `PrefillCand`, `prefill_sched_from_env`, `select_prefill_slot`, `SlotCommand`, `parse_slot_command`, `BatchedEngineBackend`, `PoolReportTimer`, `IdleEvictTimer`.
- `talus-sched::telemetry`: `format_pool_slots`, `write_mem_line`, `write_pool_line`.
- `talus-sched::vision_worker`: generic single-threaded FIFO `AsyncVisionWorker<J, R>`.
- `talus-state::{conv_cache, session_file, async_park}`: `ConversationCache<P>`, `STRSESS\x01` constants/error taxonomy/container I/O, `AsyncParkWorker`.
- `talus-mem::{probe, kv_pool}`: `ProcMemFigures`/`probe_mem_figures`, `KvChunkMap`, `per_session_kv_cap`, `kv_pool_cap_warning`, `SessionPoolController`.
- `talus-spec::{spec_policy, ssamp}`: `HybridSpecPolicy`, `softcap_inplace`, `sparse_dist_from_logits`, `decide_spec_round_timed`.
- `talus-hip::dev_buf`: untyped RAII `DevBuf`.
- `talus-model::grammar`: `GrammarCtx` + `pick` (re-exported in `talus-cli/src/grammar.rs`).
- `talus-core-api`: `LayerKind::Gdp` added (`CONTRACT_VERSION = 0`).
- `talus-server`: `PeerDisconnectGuard` (150 ms non-blocking `MSG_PEEK | MSG_DONTWAIT`) + top-of-loop `BSTOP`/`STOP` checks in `admit()` / `admit_prefill()`.
- Kernel libs: `build-common/libtalus_common.so`, `build/libtalus_kernels.so`, `build/libtalus_glm.so`, `build/libtalus_gemma4.so`, `build-q4lite/libtalus_kernels_q4lite.so`, `build-nemochonk/libtalus_kernels_nemochonk.so`.

All Rust model serve loops now live in `rust/crates/talus-model/src/<engine>/serve.rs` (except `qwen4exp`'s loop in `qwen4exp/engine.rs`).

## Workstreams (Execute in Order)

### Workstream R1 — Unified `BatchedEngineBackend` Driver Loop (`nemochonk` + `gemma4`)
- **Goal:** Eliminate the two ~500-line hand-rolled stdio event loops in `rust/crates/talus-model/src/nemochonk/serve.rs` (`serve_batched`) and `rust/crates/talus-model/src/gemma4/serve.rs` (`serve_batched`).
- **Target location:** `rust/crates/talus-sched/src/batch.rs` — add `pub fn serve_batched_stdio<B: BatchedEngineBackend>(backend: &mut B, input: &Arc<InputQueue>, out: &mut dyn Write) -> std::io::Result<()>`.
- **Loop contract (preserve exact wire protocol):**
  1. Emit `INFO`, `READY`, optional `VROW`, initial `MEM`/`POOL`.
  2. Each iteration:
     - Drain async work (`backend.poll_async(out)` — new defaulted trait method for `nemochonk` vision completions).
     - Refresh `MEM`/`POOL` via `PoolReportTimer::default_200ms()` (`backend.take_mem_dirty()`, `backend.total_tokens()`).
     - Run per-session idle eviction via `IdleEvictTimer::default_1s()` **even while sibling slots remain active** (`backend.evict_idle(now, out)`).
     - Check `input.take_slot_cancel(slot)` for all slots `0..backend.n_slots()`.
     - Poll `input.try_next_line()` when `backend.has_active_work()`, else `input.next_line_timed(Duration::from_secs(1))` when `backend.idle_evict_enabled()`, else `input.next_line()`.
     - Dispatch parsed `SlotCommand` through `backend.handle_command(cmd, frame, out)`.
     - Call `backend.step_quantum(out)` when idle of commands and active work exists.
- **Verification:** Add a mock-backend unit test in `talus-sched::batch::tests` covering `BPREFILL`, `BSTOP` mid-prefill, `BSHARE`, `PoolReportTimer`, `IdleEvictTimer` while a sibling slot stays active, and `QUIT`. Then migrate `gemma4::serve` first, followed by `nemochonk::serve`.

### Workstream R2 — Interleaved `BPREFILL` for `gemma4`
- **Goal:** Upgrade `gemma4::serve` from inline `BGEN` admission to cooperative chunked `BPREFILL` using `talus_sched::select_prefill_slot` (matching `nemochonk` and `qwen4exp`).
- **Current code:** `rust/crates/talus-model/src/gemma4/serve.rs` (`admit_batch_slot`, `serve_batched`).
- **Steps:**
  1. Add `PendingPrefill` state (prompt ids, `reuse`, `tail_off`, `samp`, `max_new`, `t_pp`, `pf_ms`, `cancelled`).
  2. Split `admit_batch_slot` into `begin_prefill` (cap check, prefix `try_truncate_to`, `BPRESUME`), `step_prefill_chunk` (one `engine.prefill_chunk`, emit `BPP`, check `input.take_slot_cancel`), and `finish_prefill` (sample first token, emit `BPT`/`BPDONE`/`BPADMIT`).
  3. Select the next slot with `talus_sched::select_prefill_slot` (`Fair` default, `TALUS_PREFILL_SCHED` override) and advertise `slot_prefill=1` in `gemma4`'s `INFO` line only after `BPREFILL` passes live GPU tests.
  4. Keep `gemma4` `slot_cache=1` decision explicit: `solo_session` and `slots[s]` keep separate KV caches, so only advertise `slot_cache=1` if `pull_back` avoids re-prefill or is benchmarked faster.
- **Verification:** Concurrent long+short prompt test on `:8085`, mid-`BPREFILL` `BSTOP`, and `bench/run_suite.py --label unify_gemma4`.

### Workstream R3 — Shared `GrammarCtx` Adoption (`gemma4` + `qwen35`/`laguna`/`mimo`)
- **Goal:** Enable structured JSON schema decoding uniformly across all Rust-served engines.
- **Current state:** `rust/crates/talus-model/src/grammar.rs` holds `GrammarCtx` and `pick`; currently adopted by `nemochonk::serve`.
- **Steps:**
  1. Audit `gemma4::serve::GenParams` / `BGen` parser to accept `json_schema=` via `talus_sched::parse_gen_line`.
  2. Lazy-load `GrammarCtx::load(model_path, n_vocab, eos_ids)` on first schema request (no boot cost).
  3. Apply mask in both solo and batched `gemma4` sampling before `sample_from_logits`; advertise `grammar=json_schema` in `gemma4`'s `INFO` line once verified.
  4. Optionally extend to `laguna::serve` and `mimo::serve`.
- **Verification:** `talus-server` `tests/json_schema.rs` + one live schema request on `:8085`.

### Workstream R4 — Unify `qwen4exp/conv_state` with `talus-state`
- **Goal:** Retire the duplicate `ConversationCache` and `STRSESS\x01` reader/writer inside `rust/crates/talus-model/src/qwen4exp/conv_state.rs` and `conv_state/file.rs`.
- **Current state:** `qwen4exp/conv_state/file.rs` already reuses `SessionError`, `SessionStatus`, `SESSION_MAGIC`, `SESSION_END`, `SESSION_VERSION`, `SESSION_HEADER_BYTES`, `SESSION_TRAILER_BYTES`, and `SessionError::from_io_error` from `talus-state::session_file`. However, `qwen4exp/conv_state.rs` still defines its own `ConversationCache` (~1,800 lines total with checkpoint helpers), and `file.rs` still implements its own `O_DIRECT` + `pread`/`pwrite` streaming engine.
- **Steps:**
  1. Lift `O_DIRECT` aligned buffer + streaming checksum writer/reader from `qwen4exp/conv_state/file.rs` into `talus-state::session_file` behind a `#[cfg(unix)]` feature/module (`write_container_streaming`, `read_container_streaming`).
  2. Add optional `KvReuse` / `drop_superseded` hooks to `talus-state::conv_cache::ConversationCache<P>` so `qwen4exp`'s `SavedConversation` plugs in as `P` without losing byte-for-byte retention semantics.
  3. Keep `qwen4exp::conv_state::file` as a thin payload encoder/decoder over `talus-state::session_file`.
- **Verification:** `cargo test -p talus-state -p talus-model --lib qwen4exp::conv_state` plus cross-save/restore parity test against an existing `STRSESS\x01` file.

### Workstream R5 — Unified `VisionRowCache` & `ImageEncoder` Trait
- **Goal:** Share LRU row caching, `VROW` emission, and `GENI`/`BGENI`/`BPREFILL` image validation across `qwen4exp`, `nemochonk`, and `gemma4`.
- **Current state:**
  - `AsyncVisionWorker<J, R>` is already shared (`talus-sched::vision_worker`).
  - `strip_vision_tokens`, `parse_img_key_list`, `slice_raw_vision_frame` are already shared (`talus-sched::framing`).
  - `qwen4exp::vision::VisionRowCache` is coupled to `MappedRows`; `nemochonk` keeps its own cache inside `NemochonkVision`; `gemma4::vision` keeps its own 256-row cache.
- **Steps:**
  1. Define a generic `LruRowCache<V: RowBuf>` in `talus-sched::vision_worker` (or `talus-state`) tracking `bytes`, `cap`, `entries`, `hits`, `tower_bytes`, `floor_bytes`, and `format_vrow_line()`.
  2. Implement `RowBuf` for `qwen4exp`'s `Arc<MappedRows>`, `nemochonk`'s `Vec<f32>`, and `gemma4`'s pooled row buffer.
  3. Unify `VROW` and `VMS` line formatting into `talus-sched::telemetry` (`write_vrow_line`, `write_vms_line`).
  4. Replace `qwen4exp/vision.rs`'s private `read_frame` re-export and `qwen4exp/cli.rs`'s `parse_img_keys` helper with `talus_sched::framing` directly where types match.

### Workstream R6 — Eliminate Remaining Minor Duplications
1. **`DevBuf` wrappers:** `rust/crates/talus-model/src/gemma4/engine.rs:303` and `rust/crates/talus-state/src/q36_disk.rs:355` wrap `talus_hip::DevBuf` with thin `.dev`/`.nbytes` field adapters. Migrate call sites directly to `talus_hip::DevBuf` methods (`as_mut_ptr`, `nbytes`, `offset_f32`, `as_f32_slice`) and delete both wrappers.
2. **Memory probing:** Migrate `gemma4/serve.rs`'s `proc_mem_kib()` onto `talus_mem::probe::probe_mem_figures()` (matching `nemochonk::serve`).
3. **Standalone `nemochonk` CLI:** Move `NemochonkCli` arg parsing in `rust/crates/talus-model/src/nemochonk/serve.rs` into `talus-cli` (or share `CliConfig` fields) so `talus-model` has no CLI parsing code.
4. **Shared `InputQueue` in `qwen4exp`:** Replace `qwen4exp::engine::StdinReader` (`rust/crates/talus-model/src/qwen4exp/engine.rs:43`) with `talus_sched::InputQueue` (it already reuses `parse_bstop_slot` and `MAX_TRACKED_SLOTS`; the only extra hook needed is an optional `on_stop` callback for `request_stop_fn` and `push_front`).
5. **Single-folder `.so` discovery (`talus-setup`, `talus-server/fingerprint.rs`, `install.sh`):** Document and standardize `TALUS_KERNELS_PREBUILT=<dir>` as the canonical multi-plugin lookup path alongside `TALUS_KERNELS_LIB` for pinned builds; update `scripts/release/build-in-container.sh` when release builds switch from monolithic `libtalus_kernels.so` to plugin builds.

### Workstream R7 — Align `talus-core-api` Traits with Live Engines
- Audit `ModelAdapter`, `PrefixCache`, `DeviceDrafter`, and `SpecController` in `rust/crates/talus-core-api/src/lib.rs:1017-1090`.
- Add non-breaking extension traits (or bump `CONTRACT_VERSION` intentionally when ready):
  - `MultiSlotEngine` / `BatchedEngineBackend` alignment for `nemochonk`, `gemma4`, and `qwen4exp`.
  - `SessionPersistence` trait covering `save_session`, `restore_session`, `park_session`, and `STRSESS` fingerprints.
  - Ensure `LayerKind` covers every shipped engine (`Gdp` is already added).

## Verification Gates for Every Workstream
1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets -- -D warnings`
3. `cargo test --workspace`
4. `cargo deny check licenses`
5. `cargo build --release -p talus-cli -p talus-server`
6. Run `bench/run_suite.py` sequentially (one server at a time; check `MemAvailable >= 50 GiB` before each load) for affected engines and compare with `bench/compare_runs.py`.
