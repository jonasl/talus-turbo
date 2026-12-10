# Qwen4-35B-A3B Support Plan (`q4_lite`)

This document records the architecture assessment, options evaluated, and
implementation plan for supporting **Qwen4-35B-A3B** in Talus Turbo on AMD
Strix Halo (`gfx1151`, 128 GB unified memory, XDNA2 NPU).

## 1. Model Geometry (`q4_lite` vs. `flash_next`)

Qwen4-35B-A3B uses the same `qwen4exp` architecture as Qwen3.8-Flash-Next
(hybrid Gated Delta Net + Quasi-Sparse Attention with indexer, 4-stream
hyper-connections, PLE n-gram lookup table, routed + shared MoE, MTP
drafter, and a 27-layer `qwen3vl_merger` vision tower) at a smaller shape
(`q4_lite`):

| Property | Qwen3.8-Flash-Next (`flash_next`) | Qwen4-35B-A3B (`q4_lite`) |
| --- | ---: | ---: |
| `n_embd` | 2,560 | 2,048 |
| Trunk layers (`n_layers`) | 48 (36 GDN + 12 QSA) | 40 (30 GDN + 10 QSA) |
| In-file MTP (`n_mtp_layers`) | 0 | 1 (`blk.40` in published GGUFs) |
| Attention heads (`n_head : n_head_kv`) | 24 : 2 (`G = 12`) | 16 : 2 (`G = 8`) |
| `head_dim` / `n_rot` / indexer | 256 / 64 / 4x128 (block 4, top-k 2048) | Same |
| GDN `ssm_v_heads` / `value_dim` / `conv_ch` | 48 / 6,144 / 10,240 | 32 / 4,096 / 8,192 |
| Hyper-connections (`hc` / `hc_lr`) | 4 / 320 | 4 / 256 |
| MoE (`n_expert` / `top_k` / `n_ff` / `n_ff_shexp`) | 512 / 10 / 640 / 640 | 256 / 8 / 512 / 512 |
| Vocabulary size | 248,320 | 248,320 |
| Native context | 262,144+ | 1,048,576 (1M) |
| KV cache (10 QSA layers) | 12 QSA layers | 10,560 B/tok (`int8`), 20,480 B/tok (`fp16`) |
| Tokenizer pre-tokenizer | `qwen35` | `qwen4` (`qwen35` regex + `ignore_merges = true`) |
| Reasoning effort levels | `xhigh`, `high`, `medium`, `low`, `none` | `xhigh`, `high`, `low`, `off` (default `high`) |

## 2. Upstream Strata Inventory

Upstream Strata (`Niko1221/Strata`, `0.1.44.1` -> `0.1.75.2`) ships two
separate engines for Qwen4-35B-A3B:

1. **Standalone `strata-q4-lite` (`engine/src/q4lite/`)** for Strata's own
   `.strata` v1.1/1.2 QAT packs (`Compact`, `Balanced`, `Ultra`) using
   custom FWHT-128 rotated `S_K` mixed-bit codecs (`S1.5`, `S2_K..S6_K`,
   `S2_E8P`, `S8_K`) and an in-engine Ling32 vision encoder.
2. **Existing `qwen4exp` engine built with `-DSTRATA_GEOMETRY=q4_lite`**
   for standard GGUFs (Unsloth `UD-IQ3_XXS`, `UD-IQ4_XS`, `UD-Q4_K_XL`,
   `UD-Q5_K_XL`, `UD-Q6_K_XL`, `UD-Q8_K_XL` and community derivatives),
   paired with `qwen4_split_gguf.py`, updated `iq_pack.py`,
   `mtp_qwen4_rt.py`, and `KQD256` fused tensor-core down-projection
   kernels for 256-multiple `n_ff = 512`.

Both engines share the same tokenizer and chat-template dialect changes:
`qwen4` pre-tokenizer (`qwen35` regex with `ignore_merges = true`),
effort-level mapping (`medium -> high`, `max -> xhigh`,
`off/none -> enable_thinking=false` with no conflicting keys), stop tokens
`<|im_end|>` (`248046`) and `<|endoftext|>` (`248044`), and the standard
Qwen3-coder XML tool-call format.

## 3. Options Evaluated

### Option 1: Port Standalone `strata-q4-lite` (`.strata` Packs)

Runs Strata's prebuilt Scale-QAT `.strata` packs from
`strata-engine/Qwen4-35B-A3B-Strata` (`Compact` 11.49 GB at avg 2.13 bpw,
`Balanced` 22.64 GB at avg 4.85 bpw, `Ultra` 28.08 GB at avg 6.21 bpw),
plus `PLE-Q4`/`PLE-Q8_0.gguf`, `MTP.strata`, `Vision.strata`, and optional
`Loop.safetensors`.

- **Pros**:
  - Zero local GGUF conversion/packing for official `.strata` files.
  - Native `MTP.strata`, `Vision.strata`, and `Loop.safetensors` support.
  - Upstream HIP path already includes gfx11/gfx12 WMMA GDN scan and int8
    prefill.
- **Cons**:
  - Separate C++/HIP engine codebase (`q4lite` + `ling32` + `sk_codecs` +
    `zstd-dec`) with no code reuse from Talus Turbo's Rust host.
  - **Not a stepping stone** to GGUF support (only tokenizer/server dialect
    work overlaps).
  - Loses Talus Turbo's Strix Halo optimizations: no XDNA2 NPU prefill
    offload, no `--batch-mtp`, no Talus on-disk/RAM conversation cache, no
    `OverlapWorker`, and different serve protocol conventions
    (`image=<path>`, `BGEN`/`BCO` instead of `GENI @raw`/`BPREFILL`).
  - Locked to Strata's proprietary `.strata` packs rather than the open
    GGUF ecosystem (Unsloth quants and future community fine-tunes).

### Option 2: Full Native GGUF `q4_lite` Support in Talus Turbo (Chosen)

Extends Talus Turbo's existing `qwen4exp` engine (`talus-cli`,
`talus-server`, `libtalus_kernels`) to support `-DSTRATA_GEOMETRY=q4_lite`
(built as a sibling `libtalus_kernels_q4lite.so` auto-selected by
`talus-cli` from GGUF metadata, leaving `libtalus_kernels.so` unchanged
for Qwen3.8-Flash-Next).

- **Pros**:
  - Full reuse of Talus Turbo's Strix Halo stack: Rust host (`talus-cli`),
    `talus-server`, `talus-tui`, pressure-gated restarts, `--batch`,
    `--batch-mtp`, `OverlapWorker`, `--conversation-cache-mib`, native
    `tk_vision`, `hipBLASLt` tuning, `v_perm_b32` LUT16 decode/prefill,
    and `gr_down_v3` spill fixes.
  - **XDNA2 NPU prefill ready**: `tools/npu/` and `src/npu/prefill_npu.cpp`
    already ship and register `K = 2048` instruction binaries
    (`insts_{64,512,1024,2048,4096}x2048x1024.bin`).
  - Supports the full Unsloth GGUF quant lineup (`UD-IQ3_XXS`, `UD-IQ4_XS`,
    `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`, `UD-Q8_K_XL`) and future
    community/fine-tuned GGUF releases with one unified engine.
  - Single-file-per-quant evaluation: shard 2 (`IQ4_NL` PLE, 11.52 GB) is
    byte-identical across `UD-IQ3_XXS`, `UD-IQ4_XS`, and `UD-Q4_K_XL`.
- **Cons**:
  - Requires local GGUF preparation (`qwen4_split_gguf.py` +
    `iq_pack.py --compat-bf16` + `mtp_qwen4_rt.py` + uniform `40x256`
    expert profile).
  - Does not directly read `.strata` S_K expert containers.
  - Requires parameterizing hardcoded `flash_next` constants in C++/HIP
    prefill kernels and `rust/crates/talus-model/src/qwen4exp/`.

## 4. Quantization Notes & Primary Target (`UD-IQ4_XS`)

Our primary evaluation target is **Unsloth `UD-IQ4_XS`** (20.5 GB shard 1 +
11.52 GB `IQ4_NL` PLE shard 2 + 0.90 GB `mmproj-BF16.gguf` + 2.0 GB
`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`), while supporting the rest of the
Unsloth lineup (`UD-IQ3_XXS`, `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`,
`UD-Q8_K_XL`) for head-to-head evaluation on Strix Halo:

- **`IQ4_XS` vs. `IQ3_XXS` on `gfx1151`**:
  - `IQ3_XXS` (98 B / 256 weights, 3.06 bpw) uses a 256-entry `uint32` LDS
    codebook (`iq3xxs_grid`, 1 KiB) with sign-bit unpacking on every block.
  - `IQ4_XS` (136 B / 256 weights, 4.25 bpw) uses a register-resident
    16-entry LUT (`v_perm_b32`, zero LDS codebook), avoiding LDS lookup
    pressure during prefill.
  - On decode, dense `Q8_0` trunk weights, the `Q6_K` LM head, and MTP
    weights are identical across quants, so bandwidth savings from 3-bit
    routed experts are diluted relative to raw expert size.
- **In-file `blk.40` MTP vs standalone `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`:**
  - Unsloth's standalone `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` can lag behind
    updated quant shard uploads (for example, the Dec-5 standalone MTP
    sidecar has materially different `F32` norm and attention weights from
    the Dec-7 `UD-Q4_K_XL` shard 1). Running a trunk against an MTP pack
    extracted from an earlier checkpoint degrades speculative acceptance.
  - Because Unsloth bundles all 30 `blk.40.*` MTP tensors directly inside
    shard 1 (`*-00001-of-00002.gguf`, stored in `Q5_K`/`BF16`/`F32`),
    always prefer extracting `mtp/rt` directly from shard 1 via
    `tools/mtp_qwen4_rt.py` (which re-encodes non-`Q8_0` tensors) so the
    drafter is guaranteed to match the trunk checkpoint being served.
- **`n_ff = 512` K-quant down projections (`KQD256`)**:
  - Unlike Flash-Next (`n_ff = 640`), Qwen4-35B-A3B has `n_ff = 512` (a
    multiple of 256), so Unsloth uses K-quants for expert `down`
    projections: `UD-IQ4_XS` uses `IQ4_XS` gate/up + `Q4_K` down in all
    40 layers; `UD-Q4_K_XL` uses `Q4_K`/`Q5_K` gate/up + `Q5_K`/`Q6_K`
    down; `UD-Q5_K_XL` uses `Q5_K`/`Q6_K` gate/up + `Q6_K` down.
  - Porting upstream's `KQD256` (`Q4_K`/`Q5_K`/`Q6_K` down) support into
    `src/prefill/moe_fused_iq.cu` is therefore required so `UD-IQ4_XS`,
    `UD-Q4_K_XL`, and `UD-Q5_K_XL` stay on the fused WMMA prefill path
    instead of falling back to slower dp4a/MMQ kernels.

## 5. Decision

Implement **Option 2** (full native GGUF `q4_lite` support in Talus Turbo),
including upstream's `KQD256` `Q4_K`/`Q5_K`/`Q6_K` down-projection prefill
support in `src/prefill/moe_fused_iq.cu`, with `UD-IQ4_XS` as the primary
target and full support for the other Unsloth GGUF quants.

## 6. Implementation Phases

1. **Phase 1 — Tokenizer & Server Qwen4 Dialect**:
   - Add `qwen4` pre-tokenizer (`qwen35` regex + `ignore_merges = true`) in
     `rust/crates/talus-text/src/tokenizer.rs` and `tools/strata_tokenizer.py`.
   - Add Qwen4 chat-template dialect detection and effort mapping
     (`xhigh`/`high`/`low`/`off`, `medium -> high`, `max -> xhigh`,
     `off/none -> enable_thinking=false` without conflicting keys),
     `<|endoftext|>` stop handling, and recommended thinking/non-thinking
     sampling defaults in `rust/crates/talus-server/`.
2. **Phase 2 — Packing & Preparation Tooling (`tools/`)**:
   - Port `tools/qwen4_split_gguf.py` (byte-exact 40-layer trunk view +
     merged-tensor splitting for `attn_qkv_gate`, `ssm_beta_alpha`, and
     `hc_*_down_inject`).
   - Update `tools/iq_pack.py` for `q4_lite` merged tensors and excluding
     `blk.40` from `native_experts.txt`.
   - Port `tools/mtp_qwen4_rt.py` (converts either the standalone
     Unsloth MTP sidecar or in-file `blk.40` tensors directly from
     quantized GGUF shards — re-encoding non-`Q8_0` weights like `Q5_K`
     so the runtime MTP pack stays matched to updated model checkpoints),
     `tools/qwen4_neutral_profile.py` (uniform `40x256` STRP expert
     profile), and `tools/qwen4_vision_strata_to_gguf.py`.
3. **Phase 3 — C++/HIP `q4_lite` Geometry, `KQD256`, Decode/Prefill Kernels, and NPU**:
   - Port `cmake/strata_geometry.cmake`,
     `include/strata/core/geometries/{flash_next,q4_lite}.hpp`,
     `include/strata/core/geometry_checks.hpp`, and `family_layout.hpp`
     (`nextn_predict_layers` for `qwen4exp`).
   - Port upstream `q4_lite` kernel fixes (`qsa_pattn.cu`, `fused_gr.cu`,
     `qsa_query_rows.hpp` + `src/prefill/kernels.cu`) and `KQD256`
     `Q4_K`/`Q5_K`/`Q6_K` down-projection support in
     `src/prefill/moe_fused_iq.cu`.
   - Add `gfx1151` `q4_lite` fast kernels: single-launch persistent
     `dp4a` Q8_0 HC mixer `gr_q8_fused_kernel<T>` for `T = 1..16`
     (`STRATA_HC_Q8_FUSED`, default ON for `N=2048, HC=4, LR=256`, with
     integrated `STRATA_QFUSE` `q8_mixed` write across batch windows up
     to 16 rows and across all three MTP HC mixers via `MtpDrafter::make_hc_q8`),
     `SplitLds<13>` (`Q5_K`) and `SplitLds<14>` (`Q6_K`)
     multi-token LDS split expert decode/verify kernels (`iq_kernels.cu`),
     `Q8_0` `native_mmvq_w32_multi` and `STRATA_LFUSE` (`n <= 16`) for
     wide batch shared-expert fusion alongside `rdna_q80_wmma` gating
     (`ncols >= 9`, `n_out >= 1024`), single-launch batched
     `qsa_block_topk` across batch rows,
     zero-spill single-`R` K-quant (`Q4_K`/`Q5_K`/`Q6_K`) FP16-WMMA
     `BM=128` MoE prefill decoders (`moe_w16.cu`) with `kMaxBatch = 256`,
     2-block `kernel_hcdown_260` (`wmma_gemm.cu`), coalesced
     `gr16_upmix_64x64_kernel` with FP32 `mixed` write elision on
     `half == 0` (`src/prefill/kernels.cu`), and `+64`-padded `mixed_h`
     activation stride (`SetMixedHStride` in `prefill_npu.cpp`) to avoid
     2K-row power-of-two L2 set conflicts during GDN/QSA prefill GEMMs.
   - Parameterize hardcoded `2560`/`640`/`320`/`10240`/`G=12` constants
     in `src/prefill/` (`moe_fused.cu`, `moe_fused_iq.cu`, `moe_w16.cu`,
     `moe_mmq.cu`, `talus_kernels_prefill.cu`) and
     `src/kernels/cuda/fnp_qsa_tile_attn.cu` via `kCompiledGeometry`.
   - Wire `q4_lite` `K = 2048` projections into `src/npu/prefill_npu.cpp`
     (reusing the 32-CU LLM xclbin with default slices `qkv=1, z=1, q=2`,
     strided `mixed_h` staging, and single-call packed `2x512=1024`
     shared-expert prefill).
   - Build sibling `libtalus_kernels_q4lite.so` in `build.sh` alongside
     unchanged `libtalus_kernels.so`.
4. **Phase 4 — Rust Host Dynamic Geometry, Batching, & Speculative Decoding**:
   - Replace hardcoded Flash-Next dimension constants in
     `rust/crates/talus-model/src/qwen4exp/` (including `picture.rs` for
     `n_embd = 2048`) with `ModelGeometry` values and calibrate
     `q4_lite` `fn_costdepth` tables in `engine.rs`.
   - Auto-select `libtalus_kernels_q4lite.so` in `qwen4exp/ffi.rs` when
     `q4_lite` metadata is detected.
   - Widen multi-slot batch verification (`TALUS_BATCH_MAX_T`, up to
     `kVerifyMaxT = 32`), enable batch shape bucketing
     (`TALUS_BATCH_PAD_BUCKET=1`), route short `BPREFILL` segments
     through the verify window path and fuse multi-slot short-tail
     admissions (`tk_qwen4exp_serve_slot_prefill_finish_batch`), raise
     `MtpDrafter` `batch_round_exec_` cache capacity to `512`, batch
     multi-slot GDN/QSA commits (`gdn_commit_layers` +
     `native_qsa_indexer_append_steps_layers` in
     `Verifier::capture_commit_batch`), track HTTP-layer `gen_in_flight`
     in `talus-server` so concurrent bursts bypass `go_solo_first`
     false-starts, preserve `cache_prompt = true` on `talus-server`
     continuation legs, reuse slots holding longer shared-prefix
     sequences (`pick_slot_index_with_imgs`) to keep in-slot checkpoints
     and captured batch HIP graphs hot, and wire `--dflash <gguf>`
     (alias `--dflash-gguf`, env `TALUS_Q4_DFLASH`) and hybrid
     `--mtp <rt-dir> --dflash <gguf>` routing (`--drafter auto|mtp|dflash`,
     `qwen4exp/dflash.rs`).
   - Add `gfx1151` KFD hardware compute queue budgeting in `talus-server`
     (`rust/crates/talus-server/src/engine.rs`): inspect
     `/sys/class/kfd/kfd/topology/nodes/*/properties` and
     `/sys/class/kfd/kfd/proc/*/queues/*/type` before spawning the worker
     and default `GPU_MAX_HW_QUEUES=2` (3 resident compute queues out of
     8, or `1` when `<= 2` remain free) unless explicitly configured.
5. **Phase 5 — Pack Construction, Config, and Evaluation**:
   - Pack downloaded Unsloth GGUFs (`UD-IQ4_XS` primary, plus comparison
     quants), create a production-ready config derived from
     `turbo-rustloop-npu-tuned-kv.json`, and run correctness and speed
     evaluations on Strix Halo (`gfx1151`).

## Speculative Drafting: MTP, DFlash2, and Hybrid Mode

`qwen4exp` supports three speculative drafting modes controlled directly by
CLI flags on `talus-cli`:

| Flags | Mode | Behavior |
| --- | --- | --- |
| `--mtp <rt-dir>` | **MTP only** | Autoregressive in-file `blk.40` MTP layer (quantized via `tools/mtp_qwen4_rt.py`), using `--mtp-draft-vocab` (e.g. `data/draft_vocab_en.bin`) and `--mtp-q4 proj`. |
| `--dflash <file.gguf>` (or `--dflash-gguf`) | **DFlash2 only** | Standalone 5-layer block-diffusion DFlash2 drafter without loading MTP weights or MTP K/V rings (`MtpDrafter::load_dflash_stub`), saving roughly 5 GiB of VRAM in `--batch 8` configs and auto-defaulting `--spec 8` if omitted. |
| `--mtp <rt-dir> --dflash <file.gguf>` | **Hybrid (`--drafter auto`)** | Loads both drafters and routes each regime automatically: all solo requests (both greedy and sampled, up to `TALUS_HYBRID_DFLASH_MAX_DEPTH`) use tiled DFlash2 (`B=8` base with burst-gated `B=16`), while multi-slot batches (`C >= 2`, default `TALUS_HYBRID_BATCH_DFLASH_MAX_C=0`) stay cleanly on low-latency batched MTP without mid-wave drafter switching. Solo Hybrid prompts skip unused token-by-token MTP prefill and skip layer-39 MoE FFN once prompts reach `1024` tokens, while `BPREFILL` injects DFlash2 KV rings via `dflash::prefill_from_pf` if batch DFlash2 is opted in. |

Overrides:
- `--drafter auto|mtp|dflash` (or `STRATA_DRAFTER=auto|mtp|dflash`) forces a
  single drafter without removing paths from a config.
- `TALUS_HYBRID_DFLASH_MAX_DEPTH` (default `262144`) sets the solo context-depth
  threshold above which Hybrid falls back to MTP.
- `TALUS_HYBRID_SAMPLED_DFLASH=0` (default `1`) routes solo sampled requests
  (`temperature > 0`) to MTP instead of DFlash2's exact coupled sampler
  (`select_chain_q`).
- `TALUS_HYBRID_BATCH_DFLASH_MAX_C` (default `0`) sets the maximum active batch
  concurrency routed to batched DFlash2 in Hybrid mode (`0` keeps all multi-slot
  batches on batched MTP, avoiding mid-wave drafter switches as slots admit or
  finish; setting `2` opts into 2-slot batched DFlash2 with widened per-slot
  caps and `{3, 4, 5, max_room}` pad buckets). Legacy boolean
  `TALUS_HYBRID_BATCH_DFLASH=0/1` remains accepted as a fallback.
- `TALUS_Q4_DFLASH=<file.gguf>` remains accepted as an environment fallback
  when `--dflash` is omitted.
- `TALUS_DFLASH_MAX_DRAFTS` (default `7` for solo DFlash2, capped by the
  drafter block size minus one) controls the base `B=8` solo draft ceiling so
  solo DFlash2 can propose full `B=8` blocks even under `--spec 7`.
- `TALUS_DFLASH_BURST_B16=0` (default `1`) disables burst-gated dynamic `B=16`
  solo drafting; `TALUS_DFLASH_BURST_THRESH` (default `6`, `2` for
  unconditional `B=16`) sets the accepted-token threshold from the prior round
  that triggers a 16-slot block-diffusion burst (`TALUS_DFLASH_BURST_STATS=1`
  logs burst counts).
- `TALUS_GDN_WMMA_CHUNK=0` (default `1` for `HV <= 40` / `q4_lite`) disables
  the RDNA 3.5 FP16-WMMA chunked WY-transform GDN prefill path
  (`gdn_chunk_prep_fast_kernel` + `gdn_chunk_scan128_norm_wmma_kernel`).
- `TALUS_FUSE_ROUTE_PLAN=0` (default `1`) disables the fused `route_topk<256,8>`
  + `resident_plan<128>` kernel (`router_topk_plan_256k8_kernel`).
- `TALUS_BF16_W32=0` (default `1` on HIP) disables the zero-LDS wave32 BF16
  GEMV kernel for `1..8` verify rows; `TALUS_BF16_W32_FAST=0` (default `1`)
  disables its four-way unrolled `uint4` weight prefetch path
  (`bf16_f32_w32_fast_kernel`); `TALUS_GDN_COMMIT_BATCH=0` (default `1`)
  reverts batched 30-layer GDN commit (`gdn_commit_layers`) under
  `STRATA_GDN_SPLIT=1` back to per-layer replay launches;
  `TALUS_MMVQ_IL_WIDE=0` (default `1`) disables `R=1` interleaved `Q6_K`
  LM-head dispatch for `5..8` columns; `TALUS_MMVQ_QKV_FUSE=0` (default `1`)
  disables `native_mmvq_w32_multi` fusion of GDN `attn_qkv`/`attn_gate` and
  QSA `attn_q`/`attn_k`/`attn_v`.
- `TALUS_KV_GROW_RETAIN_CHUNKS` (default `16`, `0` disables) bounds how many
  freed `--kv-grow` VRAM chunks stay mapped warm across shrink/grow cycles
  before idle eviction flushes them; `TALUS_ASYNC_PARK=0` (default `1`)
  disables background conversation parking via detached `KvPool` chunks and
  GPU-staged GDN snapshots; `TALUS_CONV_DIRECT_COPY=1` (default `0`)
  bypasses the 16 MiB parallel-staged pinned copy path in conversation
  snapshot transfers.

### Where to Get a Trunk-Matched DFlash2 Checkpoint

Use the Apache-2.0 Q4_K_M GGUF conversion of `RadixArk/Qwen4-35B-A3B-Dflash2`
published in [`gufo-org/Qwen4-35B-A3B-DFlash2-GGUF`](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF),
which is built for the Dec-7 `Qwen/Qwen4-35B-A3B` (`unsloth/Qwen4-35B-A3B-GGUF`)
trunk:

```bash
hf download gufo-org/Qwen4-35B-A3B-DFlash2-GGUF \
  Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --local-dir /path/to/Qwen4-35B-A3B-GGUF/dflash2
```

- **File**: `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (240 MB, Apache-2.0)
- **Expected SHA-256**: `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`
- **Alternative upstream checkpoint**: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
  (Apache-2.0, BF16 safetensors) is a long-context fine-tune of the same
  RadixArk architecture (`5L, d=2048, ff=6144, H=16:2, B=8, causal=true,
  target_layer_ids=[19,23,27,31,35]`) and is drop-in compatible once
  converted to GGUF (`Q4_K_M` or `BF16`) with the same metadata layout.

### Ensuring Trunk & Drafter Compatibility

1. **Trunk revision match**: Both the packed trunk (`qwen4-35b-a3b-*-trunk40.gguf`)
   and any MTP runtime directory (`rt-dec7`, extracted via
   `tools/mtp_qwen4_rt.py` from the same `00001-of-00002.gguf` shard) must come
   from the same `unsloth/Qwen4-35B-A3B-GGUF` revision as the DFlash2 target
   (`Qwen/Qwen4-35B-A3B`). Mixing an earlier MTP shard with the Dec-7 trunk
   collapses MTP acceptance.
2. **Required DFlash2 GGUF metadata** (validated on load by `qwen4exp/dflash.rs`):
   - `general.architecture = "dflash"`
   - `dflash.block_count = 5`, `dflash.embedding_length = 2048`,
     `dflash.feed_forward_length = 6144`, `dflash.attention.head_count = 16`,
     `dflash.attention.head_count_kv = 2`, `dflash.attention.key_length = 128`
   - `dflash.block_size = 8`, `dflash.attention.causal = true`,
     `dflash.attention.sliding_window = 2048`, `dflash.conv_group_size = 16`
   - `dflash.target_feature = "hc_mixed"` and
     `dflash.target_layers = [20, 24, 28, 32, 36]` (the 1-based layer inputs
     corresponding to SGLang `target_layer_ids = [19, 23, 27, 31, 35]`)
   - `tokenizer.ggml.mask_token_id = 248077` (`<|MASK|>`)
3. **Full-vocab head isolation in Hybrid mode**: Even when `--mtp-draft-vocab`
   restricts MTP to a 40K English subset (`data/draft_vocab_en.bin`), DFlash2
   reads the full 248,320-token target `output.weight` via
   `tk_qwen4exp_p4_mtp_full_head_info`, quantizes a draft-only 16-row tiled
   2-bit shortlist copy (`~159 MiB`) for RDNA 3.5 INT8 WMMA projection
   (`k_gemv_q2_head_wmma`), and rescores the top-32 shortlist candidates
   against the exact `Q6_K`/`Q8_0` target output weights inside
   `tk_q36_dflash_top16_batched`.

### DFlash2 `gfx1151` Acceleration

- **16-row coalesced tiled WMMA GEMMs (`src/qwen35/q36_dflash.cu`)**: Repacks
  DFlash2 `Q4_K` and `Q6_K` weights once at load time into 16-row coalesced
  tiles (`pack_q4k_tile16` / `pack_q6k_tile16`), fuses `wq+wk(+wv)` and
  `w_gate+w_up` into single multi-output launches (`gemv_tiled_multi`), uses
  half-LDS `k_gemv_q4k_tiled_lds` for wide projections and 8-wave
  `k_gemv_q4k_tiled_splitk` / branchless vectorized `q6_unpack4` for narrow
  projections, and supports `ncols = 1..32` across both injection and drafting.
- **FP16 KV rings & fused sublayer epilogues**: Stores DFlash2 K/V rings in
  FP16 (`kv_store_f16`), runs RDNA 3.5 F16 WMMA causal block attention with
  fused `Q8_1` output (`block_attn_f16_q8`), fuses side-1 dynamic conv +
  residual add + RMSNorm + `Q8_1` (`conv_add_norm_q8`), and compacts verify-tap
  injection to 6 coalesced launches (`quant_taps5_q8` -> tiled `fc.weight` ->
  `rms_rows_q8` -> grouped `wk`/`wv` -> `inject_kv_scatter_f16`).
- **Prefix + special-token Q2 shortlist head & 2-stage radix top-K**: Builds a
  16-row tiled 2-bit shortlist copy of the full 248,320-token target head and
  scores the leading `98,304` BPE merges plus trailing `288` special tokens
  (`98,592` rows, `TALUS_DFLASH_PREFIX=1` default) with automatic fallback to
  the full 248,320-row head whenever recent anchors fall outside the prefix.
  Selection uses a 2-stage radix histogram (`k_tk_gmax` + `k_tk_select_rescore`)
  followed by 32-warp parallel exact `Q6_K`/`Q8_0` rescoring of the top-32
  candidates.
- **Batched injection, burst `B=16` drafting & HIP graph capture
  (`qwen4exp/dflash.rs`)**: Captures solo `inject_from` (`keep = 1..=16`),
  solo `B=8` and `B=16` draft (greedy/sampled, subset/full) HIP graphs using
  templated `k_dfa_wmma_f16_part<16, 2>` / `k_dfa_wmma_merge_q8<16>` and
  `block_mask`-aware dynamic conv kernels (`k_dyn_conv`, `k_conv_add_norm`),
  and multi-slot batched draft (`ng = 2..4`) HIP graphs, packing multi-slot
  verify taps into one weight pass (`inject_from_batch`).
- **Calibrated adaptive width (`Dflash2Policy`)**: Online 14-bin acceptance
  calibration + long-run rate maximization across 16 verify-width slots (with
  calibrated `VERIFY_ONE_MS[1..=16]`, `DRAFT_SOLO_B16_MS`, and fast `0.15`
  running-rate EMA) selects the optimal verification width directly from
  DFlash2's selector scores (using a strict stopping rule without lookahead on
  sampled requests so the target output distribution stays exact), unlocking
  full `B=8` blocks (`TALUS_DFLASH_MAX_DRAFTS=7`) and burst-gated `B=16`
  windows (`TALUS_DFLASH_BURST_B16=1`, `TALUS_DFLASH_BURST_THRESH=6`).

### TTFT & Short-Prompt Serving Fast Paths (`q4_lite`)

Four default-on serving and prefill optimizations minimize TTFT across cold
short prompts, multi-turn continuations, and repeated/parallel prompt bursts:

- **Exact-prompt resend checkpoints (`TALUS_EXACT_RESEND=1`, default on)**:
  After flushing the first generated token, caches the post-prompt running
  state, raw pre-sampling FP32 logits, final residual row (`final_R`), and solo
  DFlash2 KV ring snapshot (keyed on exact prompt length `L == n`, never strict
  prefixes). Exact resends skip both prefill and the initial 40-layer verify
  pass (`prompt_n=0`, `prompt_ms=0.0`), emitting token 0 directly via
  `Verifier::sample_host_logits` (greedy or exact Philox sampling). In batch
  mode, `shared_ptr<ExactEndCache>` is shared across slots on bursts whose KV
  prefix `0..n` is intact (`TALUS_EXACT_RESEND=0` disables).
- **Single-pass solo prefill with in-pass checkpoint capture & final-row LM
  head (`TALUS_PREFILL_FINAL_HEAD=1`, default on)**: On solo prompts that
  finish in a single prefill segment (`--short-read < rem <= 3072`), runs the
  LM head and sampler directly on the final prefill residual row
  (`Verifier::run_head_from_R`), eliminating the second 40-layer verify pass
  before token 0. When a turn-boundary checkpoint (`turn_at`) falls inside the
  segment, PLE, GDN, and QSA indexer state is captured in-pass via async D2H
  DMA into persistent `hipHostMalloc` pinned buffers on the prefill stream and
  committed to the conversation cache after flushing token 0 (zero TTFT copy
  penalty). Solo DFlash2 then drafts directly from the already-tapped prefill
  KV ring (`dflash::draft_solo_after_prefill`).
- **High-occupancy small-`T` (`1 <= T <= 128`) WMMA prefill fast path
  (`TALUS_PF_SMALL_T=1`, default on)**: Replaces low-CU-occupancy `BN=256`
  grids and untuned small-`M` hipBLASLt fallbacks on short prompts with
  high-occupancy 4-wave split-K WMMA kernels (`kernel_q8_small` for Q8_0
  `N <= 2048`, `kernel_bf16_small` with fused `hc_down + hc_inject` and
  multi-`M` `blockIdx.y` tiling, and `kernel_bf16_narrow` for `N < 16`) using
  `BN=16/32` tiles and 1-step register prefetch to saturate all 40 CUs on
  `gfx1151`.
- **Clean Hybrid batch routing (`TALUS_HYBRID_BATCH_DFLASH_MAX_C=0`, default
  in Hybrid mode)**: Keeps all multi-slot batches (`C >= 2`) cleanly on batched
  MTP (`rt-dec7`) without mid-wave drafter switches or graph recaptures as
  slots admit and finish, while solo (`C = 1`) uses tiled DFlash2 `B=8/16`.
  Setting `TALUS_HYBRID_BATCH_DFLASH_MAX_C=2` opts into 2-slot batched DFlash2
  with widened per-slot caps and `{3, 4, 5, max_room}` pad buckets (using
  `dflash::prefill_from_pf` in `BPREFILL`). Solo Hybrid prompts skip unused
  token-by-token MTP prefill at all prompt lengths.
- **RDNA 3.5 FP16-WMMA chunked GDN prefill (`TALUS_GDN_WMMA_CHUNK=1`, default
  for `HV <= 40`)**: Replaces the scalar sequential GDN prefill scan on
  `q4_lite` with a 64-token chunked WY-transform pipeline in
  `src/prefill/kernels.cu` (`gdn_chunk_prep_fast_kernel` + 16-wave 1-block/head
  `gdn_chunk_scan128_norm_wmma_kernel` with fused RMSNorm + SiLU(`z`) into
  `y16`, zero VGPR spill).
- **Verify-window decode kernel & PLE optimizations**: Pre-launches RAM/mmap
  PLE gathers before `cudaGraphLaunch` to eliminate host-wait stalls on layer 0,
  fuses `(256, 8)` MoE `route_topk` + `resident_plan` in LDS
  (`TALUS_FUSE_ROUTE_PLAN=1`, `router_topk_plan_256k8_kernel`, eliminating 40
  launches and 40 global `ids` round-trips per window), uses four-way unrolled `uint4` prefetch wave32 BF16 GEMV (`TALUS_BF16_W32=1`,
  `TALUS_BF16_W32_FAST=1`, `bf16_f32_w32_fast_kernel`), batches all 30 GDN
  commit layers into two launches under `STRATA_GDN_SPLIT=1`
  (`TALUS_GDN_COMMIT_BATCH=1`, `gdn_step_commit_layers_kernel` +
  `gdn_conv_commit_layers_kernel`), extends `R=1` interleaved `Q6_K` LM-head
  dispatch (`IlQ6K`) to `5..8` columns (`TALUS_MMVQ_IL_WIDE=1`), reduces
  `gdn_state_replay_kernel<32>` register pressure (`kPrefG`) for concurrent
  DFlash2 overlap, and fuses GDN `attn_qkv + attn_gate` and QSA
  `attn_q + attn_k + attn_v` through `native_mmvq_w32_multi`
  (`TALUS_MMVQ_QKV_FUSE=1`, cutting 50 MMVQ launches per verify window
  bit-exactly).
- **2K MoE `BM=128` threshold (`src/prefill/moe_w16.cu`)**: Lowers the
  automatic `BM=128` switch from `mean >= 64` to `mean >= 32` routed rows per
  expert so 2K-token prompts avoid splitting hot experts into multiple `BM=64`
  weight-reading tiles under Zipf routing.

### Bounded Memory Architecture: `KvPool` (`--kv-grow`) & Async `ConversationCache`

On unified-memory Strix Halo systems that also run editors, containers, browsers,
or secondary GPU workloads, leaving prompt/KV caches to grow per slot or per
conversation silently consumes system RAM as sessions accumulate. Talus instead
enforces hard, explicit upper bounds across both active VRAM and parked host
state:

1. **Fixed-ceiling elastic VRAM pool (`src/core/kv_pool.cpp`,
   `src/core/kv_chunks.cpp`)**: All active lanes (solo `ss` plus `--batch`
   slots) share one `KvPool` bounded by `--kv-pool-tokens` and managed in
   4096-cell chunks (`kChunkShift = 10`) mapped through per-lane GPU
   `page_table` entries (`KvChunkMap`). With `--kv-grow`, `KvPool` reserves
   virtual address space via `VmmRange` and maps physical VRAM pages only for
   chunks currently held by active lanes, retaining a small bounded warm
   hysteresis cache (`TALUS_KV_GROW_RETAIN_CHUNKS`, default `16` chunks) across
   long-to-short transitions and flushing it back to the OS on allocation
   pressure or `--kv-idle-evict`.
2. **Budget-capped host conversation cache with physical-RAM admission
   (`include/strata/core/conversation_cache.hpp`,
   `include/strata/core/conversation_memory.hpp`,
   `include/strata/core/conversation_buffer.hpp`)**: Switching away from a long
   conversation parks it into segmented 16 MiB host buffers (`ConversationBuffer`
   with `resize_uninit` so GPU D2H transfers avoid redundant zero-filling) under
   a strict byte ceiling (`--conversation-cache-mib`, LRU eviction via
   `ConversationCache::make_room`) and an OS-level headroom floor
   (`conversation_memory_admit` checking host `MemAvailable` against
   `--conversation-cache-min-free-mib` and `--memory-limit-mib`).
3. **Zero-copy chunk detachment & background parking (`TALUS_ASYNC_PARK=1`,
   `src/core/conversation_snapshot.cpp`, `src/core/conversation_state.cpp`,
   `src/core/conversation_copy.hpp`, `src/program/generate.cpp`)**: On a full
   session switch, `park_current` moves the existing checkpoint vector in O(1),
   copies only the small session-owned indexer/draft state synchronously,
   stages `ss.gdn_state` via a fast GPU D2D copy into a pre-allocated device
   buffer, detaches the outgoing `KvPool` VRAM chunks via
   `KvPool::steal_chunks`, re-reserves `ss` for the incoming prompt, and hands
   the detached K/V chunks and staged GDN state to a persistent pre-warmed
   `BgParker` worker thread (reusing its `copy_stream` and 16 MiB double-buffered
   pinned staging + 4-thread `ConvPinnedStage::CopyPool`). `BgParker::flush`
   always joins and commits on the main thread before any cache lookup,
   eviction, clear, or shutdown, preserving exact single-threaded cache
   semantics while removing synchronous parking from the incoming prompt's TTFT.

## GPU-Only vs. Hybrid GPU+NPU Prefill on `q4_lite`

Unlike **Qwen3.8-Flash-Next (`flash_next`)**, where XDNA2 NPU prefill offload
delivers strong prompt speedups, **GPU-only prefill (leaving `TALUS_NPU_DIR`
unset) is the recommended default for Qwen4-35B-A3B (`q4_lite`)** on a
dedicated Strix Halo GPU — matching `gufo`'s GPU-only design for this model.
See [`docs/NPU.md`](NPU.md#when-to-use-npu-offloading-and-when-not-to) for the
full cross-model guide.

### Why GPU-Only Prefill Wins on `q4_lite`

1. **Narrower trunk & shorter GPU shadow**: `q4_lite` has narrower projections
   (`n_embd=2048`, `qkv=8192`, `z=4096`, `q=8192`, `shexp=512`) and half as
   many routed experts (`256` top-8 `n_ff=512`) as `flash_next` (`n_embd=2560`,
   `512` top-10 `n_ff=640`). Once GPU prefill kernels cover `q4_lite`'s exact
   shapes — `BK=64` FP16/Q8_0 WMMA down to `N=512, T=16` (`strata_pf_gemm_q8_ld`
   / `strata_pf_gemm_f16_ld`), dedicated `N=1` BF16 dot product
   (`strata_pf_bf16_dot1`) for `ffn_gate_inp_shexp`, fused
   `moe16_write_norm_rs`, `STRATA_PF_W16_MIN=1`, and solo layer-39 FFN pruning
   — the GPU completes each layer too quickly for NPU `v8bfp16ebs8` staging,
   XRT submission, and output decoding to pay for themselves.
2. **APU package power & fabric contention**: On Strix Halo, `gfx1151` and
   XDNA2 share one SoC PPT/STAPM power budget and unified LPDDR5X fabric.
   Ablations on `q4_lite` showed:
   - Enabling `qkv`/`z`/`q` NPU slices (`1/1/2`) regresses both `gdn` and
     `qsa proj` vs. GPU-only because splitting already-narrow matrices reduces
     GPU wave occupancy while adding staging and sync barriers.
   - Enabling `TALUS_NPU_SHEXP=1` alone reduces the `router+shared` GPU phase,
     but concurrent NPU execution slows GPU `qsa proj` and `gemm gate/up`
     through shared APU power/fabric contention, erasing the isolated gain.
   - Enabling `TALUS_NPU_VISION=1` causes heavy APU power throttling on both
     ViT latency and concurrent text decode; keep `TALUS_NPU_VISION=0`.
3. **Co-tenancy on `/dev/accel/accel0`**: When another server (such as a
   production Flash-Next instance) already holds an active `amdxdna` hardware
   context, sharing the NPU introduces severe dispatch jitter and prefill
   slowdowns, while GPU-only `q4_lite` stays fast and predictable.

### When NPU Offloading Can Still Be Useful on `q4_lite`

The `K=2048` NPU infrastructure remains in place because it can still help when
the `gfx1151` GPU itself is **contended**:

- **Heavy concurrent decode + long-prefill overlap**: With `OverlapWorker` and
  `TALUS_PREFILL_YIELD_LAYERS`, submitting a layer's projection to the NPU
  immediately before yielding the GPU to `batch_step()` lets the NPU continue
  advancing long-context prefill while the GPU serves latency-sensitive decode.
- **Externally shared GPU workstations**: When `gfx1151` is simultaneously busy
  with rendering, video/image generation, or a second GPU-heavy workload, XDNA2
  provides an independent matrix engine on the same unified memory.
- If enabling `TALUS_NPU_DIR` on a dedicated single-instance `q4_lite` host
  under GPU contention, start with `shexp`-only (`TALUS_NPU_SHEXP=1`,
  `TALUS_NPU_QKV_SLICES=0`, `TALUS_NPU_Z_SLICES=0`, `TALUS_NPU_Q_SLICES=0`,
  `TALUS_NPU_VISION=0`, `TALUS_NPU_SPEC=0`) and verify end-to-end ITL and TTFT
  against the GPU-only baseline.

### Choosing a Drafting Mode (Operator Guidance)

Which drafter mode to run is an operator trade-off based on concurrency,
sampling temperature, context length, and VRAM budget:

| Workload profile | Recommended mode | Key flags | Trade-offs |
| --- | --- | --- | --- |
| **General & variable multi-agent coding (1–8 agents, solo bursts + parallel subagents)** | **Hybrid** (`--drafter auto`) | `--mtp <rt-dir> --dflash <dflash.gguf> --drafter auto --spec 7 --spec-min-p 0.75 --mtp-q4 proj --mtp-window 2048 --mtp-draft-vocab data/draft_vocab_en.bin --short-read 24 --batch 8 --batch-mtp` | Accelerates all solo turns (greedy, sampled, and deep context) and `C <= 2` multi-slot batches (`TALUS_HYBRID_BATCH_DFLASH_MAX_C=2`) with fast tiled DFlash2 while keeping higher-concurrency batches (`C = 3..8`) on low-latency batched MTP. Skips unused solo MTP prefill at all prompt lengths (and layer-39 MoE FFN once prompts reach `1024` tokens), injects DFlash2 KV on `BPREFILL`, and combines exact-prompt resend checkpoints, single-pass final-row LM head prefill, async background conversation parking (`TALUS_ASYNC_PARK=1`), and the `T <= 128` WMMA prefill fast path by default. |
| **Pure high-concurrency batch serving (`C = 4..8` continuously, no solo turns)** | **MTP only** | `--mtp <rt-dir> --spec 7 --spec-min-p 0.75 --mtp-q4 proj --mtp-window 2048 --mtp-draft-vocab data/draft_vocab_en.bin --short-read 24 --batch 8 --batch-mtp` | Avoids loading the ~400 MiB DFlash2 GGUF + Q2 shortlist head when solo drafting is never exercised. Lower acceptance on solo code/chat than Hybrid/DFlash2. |
| **VRAM-constrained / co-resident models / single-user coding** | **DFlash2 only** | `--dflash <dflash.gguf> --short-read 24 --batch 8 --batch-mtp` (omit `--mtp`) | Uses `MtpDrafter::load_dflash_stub` (no MTP weights or per-slot MTP K/V rings), freeing ~5 GiB of VRAM in `--batch 8` setups, requires only a single 240 MB GGUF (no `mtp_qwen4_rt.py` extraction), and delivers top solo throughput. Lower multi-slot batch throughput than MTP at `C = 4..8`. |

#### Recommended Serving Knobs for `q4_lite`

- **Drafting, prefill, & batching**: `--drafter auto --batch 8 --batch-mtp --spec 7 --spec-min-p 0.75 --mtp-q4 proj --mtp-window 2048 --short-read 24` (paired with default-on `TALUS_EXACT_RESEND=1`, `TALUS_PREFILL_FINAL_HEAD=1`, `TALUS_HYBRID_BATCH_DFLASH_MAX_C=2`, `TALUS_PF_SMALL_T=1`, `TALUS_DFLASH_MAX_DRAFTS=7`, `TALUS_BF16_W32=1`, `TALUS_MMVQ_IL_WIDE=1`, `TALUS_MMVQ_QKV_FUSE=1`, `TALUS_ASYNC_PARK=1`, `TALUS_KV_GROW_RETAIN_CHUNKS=16`, solo short-tail fusion, `TALUS_BATCH_MAX_T=16`, `TALUS_SOLO_AGAIN_MIN_LEFT=96`, and `TALUS_NPU_DIR` unset on dedicated GPU hosts).
- **Kernel & prefill flags**: `STRATA_QFUSE=1`, `STRATA_HC_Q8=1`, `STRATA_HC_Q8_FUSED=1`, `STRATA_PF_W16=1`, `STRATA_PF_W16_MIN=1`, `STRATA_PF_DM16=1`, `STRATA_PF_HCDOWN=1`, `STRATA_PREFILL_STREAM_MIN=32`, `STRATA_Q8_PACKED=1`, `STRATA_MMVQ_IL_HIP=1`, `STRATA_FNP_TILE_ATTN=0`, `STRATA_VIT_LT=0`.
- **When to override `--drafter` or fast paths**: Use `--drafter mtp` (or `STRATA_DRAFTER=mtp`) to force MTP-only without editing model paths, `TALUS_HYBRID_BATCH_DFLASH_MAX_C=0` to keep `C = 2` on batched MTP, `TALUS_HYBRID_SAMPLED_DFLASH=0` if a specific sampled workload prefers MTP over DFlash2's coupled sampler, or `=0` on `TALUS_EXACT_RESEND` / `TALUS_PREFILL_FINAL_HEAD` / `TALUS_PF_SMALL_T` to disable individual fast paths for A/B debugging.
