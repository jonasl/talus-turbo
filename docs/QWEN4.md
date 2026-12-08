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
     and captured batch HIP graphs hot, and wire opt-in DFlash2 drafting
     via `TALUS_Q4_DFLASH` (`qwen4exp/dflash.rs`, default off in favor
     of runtime MTP).
5. **Phase 5 — Pack Construction, Config, and Evaluation**:
   - Pack downloaded Unsloth GGUFs (`UD-IQ4_XS` primary, plus comparison
     quants), create a production-ready config derived from
     `turbo-rustloop-npu-tuned-kv.json`, and run correctness and speed
     evaluations on Strix Halo (`gfx1151`).
