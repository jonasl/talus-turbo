# Talus Pure-Rust Engine Unification Plan (`next` — Post-`4b8ad7b`)

**Baseline:** `main` @ `4b8ad7b` (`sched,gemma4,nemochonk: unify batched serve loop and add gemma4 BPREFILL + layer yield`)  
**Priority Engines:** Pure-Rust **`qwen4exp`**, **`nemochonk`**, **`gemma4`** (Strix Halo `gfx1151` unified LPDDR5X).  
**Out-of-Focus Engines:** `laguna`, `mimo`, `glm`, `qwen35` remain compilable and preserved as reference code without being primary migration targets (weights/configs not locally staged).  
**North Star:** Maximize real code reuse while preserving or improving peak GPU performance, strict numerical correctness, and architectural elegance.

---

## 0. Audit Summary of Prior `unify-rust` (`69692ec`) vs `main` (`4b8ad7b`)

`main` (`b097734..4b8ad7b`) already solved the core scheduler unification cleanly without a heavy dynamic-dispatch god-trait: `qwen4exp`, `nemochonk`, and `gemma4` all ride `talus_sched::batch::serve_batched_stdio` (`BatchedEngineBackend`) and share `PrefillScheduler`, `DecodeInterleaver`, `LayerYieldPlanner` (HIP-event-timed intra-chunk layer yielding), and `InputQueue`, while preserving zero-overhead engine-specific GPU hot paths. `main` also deleted ~9.1K LOC of dead C++-bridge code in `qwen4exp`.

From `unify-rust` (`b097734..69692ec`), we selectively salvage and fix only the genuinely clean pieces and redesign the rest properly:

- **Salvage directly:** `ShedClass::{VisionCache, ExpertCache, KvPoolIdle}` (`talus-mem/src/pressure.rs`), `LruRowCache<K, V: RowBuf>` (`talus-sched/src/vision_worker.rs`).
- **Salvage & fix:**
  - `talus-sched/src/telemetry.rs` + vision cache migrations (fix double-`\n` wire bug in `gemma4`/`nemochonk` `vrow_line()`, use `Arc<VisionPic>`, expose `trim_cache`).
  - `gemma4` thin `DevBuf` wrapper removal (re-applied cleanly on top of `4b8ad7b`).
  - `SlotCommand::Shrink` (typed/validated shed-class filter).
  - `talus-server/src/config.rs` unified JSON config schema (generalized beyond 3 hardcoded engines + GGUF arch auto-detection).
  - Co-residency peer mesh (fix 6 concrete bugs: dropped `retake_lock` fd, dropped `\n` on `WouldBlock`, unbounded listener `read_line`, boot panics, full-target over-shrinking + 50 ms GPU shrink timeout, duplicate JSON parser; wire real `EngineBus::shrink` + admission trigger + `gen_in_flight` busy state).
  - Legacy non-Strix-Halo flag pruning (prune dead backing fields alongside parser arms after auditing live configs).
- **Discard & redesign:**
  - `EngineCore` (`&mut dyn Any` mixins) & dead `talus-cli/src/config.rs` structs (superseded by `main`'s composable `BatchedEngineBackend` architecture).
  - `talus-mem::kv_pool_mgr::KvPoolManager` (bypassed `KvVmmPool::flush_retained`/`shrink_lane`, never unmapped VMM pages, clobbered active/pinned lanes).
  - `ExpertCacheArena::evict_coldest` (only flipped residency indices inside a monolithic `hipMalloc` buffer, freeing 0 physical bytes, broke `open_sized`/`per_layer`, bypassed by `qwen4exp::ensure_experts_for_layer`).
  - `ConversationCache::drop_superseded` (ignored `img_keys`, unsound for irreversible GDN/GDP recurrent states).
  - Split-build `.so` discovery changes until `talus-kernels-sys::LibTalusKernels::load` stops requiring non-common symbols (e.g. `tk_q36_*`) unconditionally.

---

## Phase 0 — Clean Harvest, Bug Fixes, Split-`.so` ABI Fix & `qwen4exp` Dead-Code Sweep

1. **Shed classes & wire protocol primitives:**
   - Extend `talus-mem::pressure::ShedClass` with `VisionCache`, `ExpertCache`, `KvPoolIdle` (`SHED_ORDER` = 7 classes).
   - Add `SlotCommand::Shrink` to `talus-sched::batch`.
   - Add `format_vrow_line` (no trailing `\n`), `write_vrow_line`, `write_vms_line`, `write_shrunk_line` to `talus-sched::telemetry`.
2. **Unified vision row cache (`LruRowCache`):**
   - Add `LruRowCache<K, V: RowBuf>` to `talus-sched::vision_worker`.
   - Migrate `qwen4exp/vision.rs`, `nemochonk/vision.rs`, and `gemma4/vision.rs` onto `LruRowCache` + `format_vrow_line`/`write_vrow_line` (zero double-newline wire bug; `Arc<VisionPic>` in `gemma4`; `trim_cache(target_bytes) -> usize` exposed on all three).
3. **`gemma4` `DevBuf` cleanup:**
   - Remove the thin local `DevBuf` wrapper in `gemma4/engine.rs` and use `talus_hip::DevBuf` directly across `gemma4/{engine,weights,mtp}.rs`.
4. **Fix split-build kernel loading & standardize discovery:**
   - Audit `talus-kernels-sys::LibTalusKernels::load` so engine-specific symbols outside `libtalus_kernels_common.so` are optional rather than fatal when loading `libtalus_kernels_<engine>.so` (e.g. `gemma4`).
   - Standardize split-build `.so` discovery in `talus-server/src/fingerprint.rs` and `talus-setup/src/checks.rs` once split loading actually works.
5. **Finish pruning dead C++-bridge code in `qwen4exp`:**
   - Extract live POD types/constants still imported by `StandaloneRuntime`/`builder.rs`/`prefill_owned.rs`/`mtp_standalone.rs`, and delete unreachable C++-bridge modules (`Piece2Prefill`, `Piece3Decode`, `Piece4VerifyMtp`, `Piece5ConvState`, `BatchOps`, `conv_state/serve.rs`, `weights/hooks.rs`, etc.) — targeting 15K–25K LOC eliminated with zero behavioral change.
6. **Gate:** `./rust/ci.sh` + svelte GPU smoke tests (`MemAvailable` checked, PID-scoped cleanup).

---

## Phase 1 — True Cross-Engine DFlash2 Unification (`qwen4exp` → `talus-model::dflash`)

*Priority performance & reuse win: eliminates `qwen4exp/dflash.rs` (~5K LOC) and upgrades `qwen4exp` with adaptive Tree-DFlash2, `q_i` rejection sampling, and mapped Q2 shortlist already in `talus-model/src/dflash.rs`.*

1. **Extend `talus-model/src/dflash.rs::DFlashEngine`:**
   - Add per-slot K/V ring snapshot save/restore (`save_slot_ring`, `restore_slot_ring`, `slot_ring_bytes`) with roundtrip tests.
   - Add batched multi-slot drafting (`draft_batch`, up to 4 slots per weight pass, matching `qwen4exp`'s tiled Q8_1 multi-slot MMVQ path).
   - Keep zero-overhead device tap write paths (`pf_tap_buf` / `ver_tap_buf`).
2. **Migrate `qwen4exp` onto `DFlashEngine`:**
   - Own `Option<DFlashEngine>` inside `StandaloneRuntime` (replacing global statics in `qwen4exp/dflash.rs`).
   - Wire `prefill_owned.rs` and `runtime.rs` to `DFlashEngine`.
   - Delete `qwen4exp/dflash.rs` once greedy parity and throughput match or exceed baseline.
3. **Gate:** Bit-exact greedy parity + acceptance-rate & tok/s benchmark on `qwen4exp` (solo + batched) and `nemochonk` against `main` baseline.

---

## Phase 2 — Serve-Layer Consolidation, Universal `GrammarCtx` & Unified Config

1. **Shared request parser (`talus-sched`):**
   - Extract one canonical `ParsedGenRequest` parser for `GEN`/`GENI`/`BGEN`/`BGENI`/`BPREFILL` key-value parameters (`temperature`, `top_p`, `top_k`, `min_p`, `seed`, `max_thinking_tokens`, `decode_share`, `json_schema`, `logit_bias`, `img_keys`/`img_bytes`/`img_px`, prompt IDs) used by `qwen4exp`, `nemochonk`, and `gemma4`.
   - Centralize wire-line emitters (`BPRESUME`, `BPP`, `BPDONE`, `BPADMIT`, `BPERR`, `BEVICT`) in `talus-sched::telemetry`.
2. **Universal `GrammarCtx` (`json_schema=`):**
   - Wire `talus-model::grammar::GrammarCtx` into `qwen4exp` and `gemma4` (matching `nemochonk`) so all three Tier-1 engines advertise and support `grammar=json_schema`.
3. **Unified server config schema & legacy flag pruning:**
   - Land generalized `UnifiedSections` in `talus-server/src/config.rs` (all engine names supported + GGUF arch auto-detection, legacy `engine_args` override preserved, zero duplicate dead config module in `talus-cli`).
   - Prune obsolete non-Strix-Halo flags and their dead struct fields in `qwen4exp/cli_opts.rs` cleanly.
   - Extract genuinely shared host-side MTP policy/verification helpers into `talus-spec::mtp` where `qwen4exp`, `nemochonk`, and `gemma4` overlap without hurting HIP-graph capture.
4. **Gate:** `./rust/ci.sh` + `talus-server` config/json_schema tests + live svelte `json_schema` check across `qwen4exp`, `nemochonk`, `gemma4`.

---

## Phase 3 — Real Physical Memory Reclamation (`SHRINK`), VMM Expert Cache & Conversation Parking

*Every `ShedClass` must reclaim real physical LPDDR5X memory on Strix Halo UMA — no fake byte accounting.*

1. **Real KV pool reclamation (`talus-mem`):**
   - Add `KvVmmPool::shrink_idle_lanes(&mut self, idle_lru: &[usize], target_bytes: u64)` calling `self.flush_retained()` first, then `self.shrink_lane(lane, 0)` on verified-idle unpinned lanes in LRU order, returning `(evicted_lanes, exact_unmapped_bytes)`.
   - Pair `SessionPoolController` idle eviction in `nemochonk`/`gemma4` with real per-session `DevBuf` deallocation/shrink reporting exact freed bytes.
2. **VMM-backed `ExpertCacheArena` (`talus-mem::expert_cache`):**
   - Lift `ExpertCacheArena` out of `qwen4exp/weights/cache.rs` and add `talus_hip::vmm::VmmRange` backing (2 MiB granularity chunks at a fixed virtual base address so captured HIP graphs stay valid).
   - Implement real `evict_coldest(target_bytes) -> EvictReport` that unmaps cold unpinned 2 MiB VMM chunks (`vmm.unmap` + `free_chunk`) and unifies `qwen4exp::ensure_experts_for_layer` to fault chunks back on demand from `FileSource`/mmap. Default baseline stays non-evicting unless `--expert-evict` or `SHRINK` fires.
3. **Conversation parking & aligned `STRSESS\x01` I/O (`talus-state`):**
   - Wire `talus_state::ConversationCache` + `AsyncParkWorker` cleanly into `qwen4exp::StandaloneRuntime`.
   - Lift `qwen4exp/conv_state/file.rs`'s `O_DIRECT`/mmap streaming container I/O into `talus-state::session_file` for cross-engine sharing.
4. **Central cheapest-first `SHRINK` handler in `qwen4exp`, `nemochonk`, `gemma4`:**
   - Reclaim in `SHED_ORDER`: (1) decode graphs / transient arenas + `malloc_trim(0)`, (2) `LruRowCache::trim_to`, (3) `ConversationCache` park/drop oldest unpinned, (4) idle KV unmap (`KvVmmPool` / `SessionPoolController`), (5) VMM expert cache cold unmap.
   - Emit truthful `SHRUNK <freed_bytes> <mem_avail_bytes>` + `BEVICT`/`VROW`/`MEM`/`POOL`.
5. **Gate:** Unit tests for VMM unmap/remap + svelte live `SHRINK` RSS-drop & bit-exact continuation test on `qwen4exp`, `nemochonk`, `gemma4`.

---

## Phase 4 — End-to-End Same-Box Co-Residency Peer Mesh

1. **Hardened peer mesh (`talus-server::coresidency`):**
   - Reuse `crate::json::JsonValue` (no duplicate hand-rolled JSON parser).
   - Fix all 6 bugs from `unify-rust`: persistent `Mutex<File>` flock lease on heal, `\n` included in RPC write buffer, poll-bounded listener reads, non-panicking `Result`-based startup with `/tmp/opencode/talus-peers-$UID` fallback, remaining-byte target subtraction per donor, and separated 50 ms `peer_stats` probe vs 300–500 ms `budget_request` shrink timeout.
2. **Real server wiring:**
   - Wire `EngineBus::shrink(target_bytes, classes)` into `ShrinkHook` (mirroring `EngineBus::evict`).
   - Drive `set_busy` from `ServiceState::gen_in_flight` and report `shrinkable` byte estimates in `peer_stats`.
   - Trigger `request_budget` automatically before large prompt admission / on `MEM` headroom pressure (`min_headroom_gib`).
   - Surface topology + reclaimed counters in `/v1/talus/status` and Prometheus metrics.
3. **Two-tier verification:**
   - **Tier 1:** Multi-process `--mock-stdio-worker` integration tests (`tests/coresidency.rs`) with `TALUS_PEERS_DIR` + `TALUS_MEM_PRESSURE_SIM_MIB`.
   - **Tier 2:** Live 2-server svelte GPU co-residency test (`MemAvailable >= 16 GiB` spare headroom, PID-scoped `trap` cleanup) verifying real `BUDGET_REQUEST → SHRINK → SHRUNK (>0 bytes) → RELEASED`, HTTP 200 on requester, and coherent continuation on donor.
   - **Final Sequential Performance Gate:** Clean idle-GPU benchmark run (`bench/run_suite.py` + `bench/compare_runs.py`) for `qwen4exp`, `nemochonk`, and `gemma4` against `main` baselines.
