# Mistral 5 Nano / NemoChonk Engine (`nemochonk`)

This document describes the native `nemochonk` architecture implementation in
Talus Turbo for AMD Strix Halo (`gfx1151` GPU + `aie2p` XDNA 2 NPU, 128 GB
unified LPDDR5X memory).

## 1. Architecture Overview & Model Geometry

NemoChonk (`NemoChonk-Nano-95B-A7B-Preview-GGUF`, `general.architecture =
"nemochonk"`) is a 40-layer hybrid recurrent/attention Mixture-of-Experts model
with 3-stream Wide-Residual hyper-connections, latent-space `MXFP4` routed
experts, an external 1-layer MoE Multi-Token Prediction (MTP) drafter, and a
30-layer Pixtral vision tower:

| Property | NemoChonk-Nano-95B-A7B (`nemochonk`) |
| --- | ---: |
| Hidden dimension (`n_embd`) | 3,072 |
| Trunk layers (`n_layer`) | 40 (32 GDP + 8 NoPE MQA) |
| Feed-forward layout | 4 dense FFN (`blk.0, 1, 38, 39`, `n_ff = 12,288`) + 28 latent MoE + 8 mixer-only layers |
| Wide-Residual hyper-connections (`hc_mult`) | 3 static streams (`[T][3][3,072]`) |
| Recurrent mixer (GDP, 32 layers) | Depthwise conv1d (`k = 4`, `16,896` channels) + SiLU, rectangular state `S[24][64][128]`, `r = 3` Householder updates/token, Mamba2 output gate + per-head RMSNorm |
| Attention mixer (NoPE MQA + DSA, 8 layers) | `16 Q : 1 KV`, `head_dim = 256` (NoPE), DSA Lightning Indexer (`4 x 128`, `top_k = 2,048`) |
| Latent MoE (28 trunk layers + `blk.40` MTP) | `512` routed `MXFP4` experts (`top_k = 10`, latent dim `1,024`, `n_ff_exp = 768`, `relu_clamp_sqr`) + `1` shared expert (`3,072 -> 4,096 -> 3,072`) |
| External MTP head (`blk.40`) | 1-layer NoPE MQA + latent MoE (`mtp-*-MXFP4_MOE.gguf`), shares trunk `token_embd` and `output` |
| Vision tower (`mmproj-*-BF16.gguf`) | 30-layer Pixtral ViT (`align = 28`, `longest = 1,540`, `max_tok = 3,079`, `proj_dim = 3,072`) |
| Vocabulary / Context | `131,072` tokens / `131,072` native context |
| Weight footprint (`MXFP4_MOE` GGUF) | `49.70 GiB` trunk (`49.17 GiB` with `--trunk-quant ffn`), `1.66 GiB` MTP, `3.14 GiB` Pixtral BF16 |

## 2. Host & Kernel Separation

The `nemochonk` backend stays decoupled from the `qwen4exp` kernel library:

- **Shared kernel library**: Built standalone as
  `build-nemochonk/libtalus_kernels_nemochonk.so` (C ABI v20, declared in
  `include/talus_nemochonk_kernels.h`) via
  `BUILD=build-nemochonk STRATA_GEOMETRY=nemochonk BUILD_Q4LITE=0 ./build.sh`
  and dynamically loaded (`dlopen`/`dlsym`) by `talus-model::nemochonk::ffi`.
- **Kernel sources (`src/nemochonk/`)**:
  - `nemochonk_kernels.cu`: Wide-Residual HC fusions (`tkn_hc_read_norm_q8`,
    `tkn_hc_write_read_norm_q8`), `Q8_0`/`Q4_0`/`Q5_0`/`Q6_0` Wave32 `sudot4`
    decode/verify (including single-pass `TN = 16` `LAUNCH_MATVEC` and
    `k_q8_0_q8_1_wmma` gated to `T >= 32, n_out >= 16` for cold-DRAM bandwidth
    across `T = 8..16` verify/batch windows and narrow `alpha`/`beta` prefill
    projections), exact FP32 `hipBLASLt` prefill GEMM (`tkn_lt::gemm_f32` in
    `tkn_f32_matvec` for `T >= 32` MoE router projections), `hipBLASLt` BF16
    prefill (`T >= 64`) with shared `cur_bf16` activations
    (`tkn_dequant_q8_1_to_bf16`, `tkn_linear_bf16_x`), on-the-fly GPU
    requantizer (`tkn_requant_q8_0`), parallel 256-thread block-reduced
    sigmoid router (`k_router`), fused MoE combine + RMSNorm + `Q8_1`, and
    2-stage split-16 GPU top-128 logits extraction (`tkn_topk_logits_rows`).
  - `nemochonk_mxfp4.cu`: Routed `MXFP4` grouped expert kernels — `sudot4`
    decode/verify (`tkn_mxfp4_up_relu2_q8`, `tkn_mxfp4_ids_matvec_q8`),
    `moe_w16`-style 32-token Wave32 BF16 WMMA prefill (`T >= 32`), and
    64-token single-pass Wave32 BF16 WMMA prefill (`T >= 1536`, keeping
    `up` at `16 KiB` LDS / `down` at `26.2 KiB` LDS so `chunk = 2048` reads
    expert weights once).
  - `nemochonk_gdp.cu`: Causal depthwise `conv1d + SiLU`, register-resident
    `128x64` GDP decode/batch/snapshot kernels (plus slot-independent `_view`
    variants reading `tkn_slot_view_t` device pointers), fused Mamba2 gate +
    RMSNorm + `Q8_1`, and Chunked WY + Wave32 FP16 WMMA GDP prefill (`T >= 32`,
    with coalesced `float4`/`float2` loads and LDS-staged `uint4` stores in
    `k_gdp_wy_prep`).
  - `nemochonk_attn.cu`: FP16 and quantized (`int8`/`q4_0`/`k8v4`) KV store
    and attention (direct, graph-safe `pos_d`, and slot-independent `_view`
    variants via `tkn_slot_view_t`), Split-K FlashDecoding (`T <= 16`) for both
    dense and sparse DSA HIP graphs (`tkn_idx_scores_view`, `tkn_idx_topk_view`,
    `tkn_mqa_attn_dense_view`, `tkn_mqa_attn_sparse_view`, `pos_d` variants, and
    the 8 format-aware `_fmt` entries backed by `k_kv_store_fmt`,
    `k_mqa_attn_d256_split_p1_fmt` (with a separate `g_mqa_split_prefill`
    scratch buffer so `g_mqa_split` pointers baked into captured graphs are
    never freed), and `k_mqa_attn_d256_wmma_fmt` for `T >= 16` prefill), Wave32
    FP16 WMMA NoPE MQA
    FlashAttention for both dense causal and sparse DSA prefill (`T >= 16`),
    64-query tiled FP16 WMMA DSA Lightning Indexer scoring
    (`k_idx_scores_wmma_q64` for `T >= 64`, `k_idx_scores_wmma` for `16 <= T < 64`,
    and vectorized persistent `k_idx_scores_{host,posd,view}_4x128` for decode),
    32-CTA parallel split-K 11-bit radix top-K (`k_topk_split_*` for deep-context
    `T <= 16` batch/graph decode), 2-pass 11-bit LDS histogram top-K
    (`k_idx_topk_11bit` for deep-context prefill), and 4-pass LDS radix top-K
    selection (`k_idx_topk`).
  - `nemochonk_vision.cu`: Native Pixtral 30-layer ViT encoder running on a
    dedicated BF16 `hipBLASLt` runner (`runner_vision()`) and low-priority
    non-blocking HIP stream with persistent `PixtralScratch` (zero per-image
    `hipMalloc`/`hipFree`), BF16-native zero-roundtrip kernels
    (`k_vit_rms_norm_bf16`, `k_pixtral_rope_qkv_bf16_to_hnd`,
    `k_swiglu_interleaved_bf16`, `k_add_bf16_to_f32`), contiguous fused
    `QKV` (`[3*D, D]`) and `gate+up` (`[2*FF, D]`) GEMMs, Wave32 BF16 WMMA
    FlashAttention (`k_vit_flash_attn_bf16_wmma`, `BM=128`, `BN=64`, `HD=128`,
    register-resident `Q`, pre-tiled `V^T`, `exp2f` online softmax, direct
    `[N][H][128]` output eliminating materialized `scores`/`prob` buffers),
    optional load-time `BF16 -> Q8_0` ViT requantization (`TALUS_VISION_Q8=1`),
    and in-process image decoding and resizing.
  - `nemochonk_npu.cu`: XDNA 2 (`aie2p`) hybrid prefill bridge reusing
    `src/npu/npu_gemm.cpp` (`dlopen` on `libxrt_coreutil.so.2`, zero build-time
    XRT dependency) and `src/npu/npu_stage.cu`.
- **Rust host (`rust/crates/talus-model/src/nemochonk/`, `rust/crates/talus-cli/src/nemochonk_serve.rs`)**:
  - Auto-dispatches from `general.architecture == "nemochonk"` in `talus-cli`.
  - Owns weight loading (`weights.rs`), dynamic load-time GPU trunk/MTP
    requantization, MTP loader (`mtp.rs`), Pixtral LRU row cache (`vision.rs`),
    multi-slot sessions, slot-independent HIP graph cache, prefix/parked
    caches, background `VisionWorker` thread, and the full stdio serve protocol
    (`nemochonk_serve.rs`).

## 3. GPU & NPU Optimizations

### 3.1 Dynamic Load-Time GPU Trunk Requantization (`--trunk-quant`)

Published `MXFP4_MOE` GGUFs store routed experts in `MXFP4` while keeping trunk
linear projections in `Q8_0`. `NemochonkWeights::load` and
`NemochonkMtpWeights::load` support streaming on-the-fly GPU requantization
(`tkn_requant_q8_0`) into `Q4_0`, `Q5_0`, or `Q6_0` without modifying files on
disk:

- `off` (CLI default): Keeps all `Q8_0` trunk weights untouched.
- `ffn` (recommended for coding): Requantizes dense FFN (`ffn_up`/`ffn_down`),
  shared experts (`up_shexp`/`down_shexp`), and MoE latent projections
  (`latent_down`/`latent_up`) to `Q4_0`, while keeping all GDP/MQA mixers,
  `token_embd`, `output.weight`, `ssm_alpha`/`ssm_beta`, `indexer.*`, and
  `F32` norms/routers/HC weights untouched.
- `balanced`: Adds `Q5_0` mixers + `eh_proj` and `Q6_0` `output.weight`.
- `fast`: Adds `Q4_0` mixers + `eh_proj` and `Q6_0` `output.weight`.

### 3.2 Prefill Acceleration (GPU WMMA + XDNA 2 NPU Overlap)

- **BF16 `hipBLASLt` trunk & vision GEMMs (`T >= 64`)**: Dequantizes `Q8_0`,
  `Q4_0`, `Q5_0`, `Q6_0` weights to BF16 and dispatches tuned
  `HIP_R_16BF -> HIP_R_16BF` (`HIPBLAS_COMPUTE_32F`) GEMMs via
  `nemochonk_lt.hpp`, converting `cur_q8` once per layer into a shared
  `cur_bf16` activation buffer (`tkn_dequant_q8_1_to_bf16` +
  `tkn_linear_bf16_x`) reused across sibling GDP (`wq`/`wk`/`wv`/`wg`), MQA
  (`wq`/`wk`/`wv`/`idx_k`), and MoE (`latent_down`/`up_shexp`) projections.
- **Opt-in zero-extra-VRAM W8A8 (`iu8` WMMA) dense trunk prefill
  (`--prefill-i8` / `TALUS_NEMOCHONK_PF_I8=1`)**: Independent of
  `--trunk-quant` (override with `--no-prefill-i8`). Bypasses BF16 activation
  dequantization and `hipBLASLt` for `T >= 64` (`n_out >= 128`,
  `n_in % 64 == 0`), dispatching `k_i8_prefill_lds` (`128x128` Wave32
  `v_wmma_i32_16x16x16_iu8_w32`, double-buffered 36 KiB LDS, VOPD-pairable
  `0x4B400000` float-bias conversion) directly over native `Q8_0`,
  `Q8_0_PACKED`, `Q4_0`, `Q5_0`, and `Q6_0` weights against `Q8_1` activations
  with zero extra VRAM and bit-exact parity against the `sudot4` reference.
- **Opt-in Hadamard-rotated W4A4 (`iu4` WMMA) dense trunk prefill
  (`--prefill-i4`, `--prefill-i4-scope off|ffn|safe|ffn+gdp:<N>|gdp|all`,
  `TALUS_NEMOCHONK_PF_I4`, `TALUS_NEMOCHONK_PF_I4_SCOPE`)**: Default off,
  independent of `--trunk-quant` and `--prefill-i8` (override with
  `--no-prefill-i4`). Applies a deterministic 256-point Sylvester
  Walsh-Hadamard transform with `64`-element scale groups (`WG=64`, `AG=64`)
  and best-of-4 MSE clip search (`{1.0, 0.9, 0.8, 0.7}`) on the fly into a
  reusable ~20 MiB scratch buffer and dispatches `k_w4_gemm` (`128x128` Wave32
  `v_wmma_i32_16x16x16_iu4_w32`) via `tkn_linear_q8_i4` for `T >= 64`
  (`n_out >= 128`, `n_in % 256 == 0`). Bare `--prefill-i4` defaults to `safe`
  (`ffn+gdp:20`), running MLPs and late-half GDP mixers (`layer >= 20`) on
  `iu4` while keeping early GDP mixers (`0..19`) and all 8 MQA attention mixers
  on exact `iu8` (when `--prefill-i8` is set) or BF16 to protect exact
  token/string copying. Decode/verify never use it.
- **Wave32 BF16 WMMA grouped `MXFP4` routed MoE (`T >= 32`, default `--prefill 2048`)**:
  `256` rows/CTA (`32` rows/wave across 8 waves), pure-VALU bit-exact e2m1
  nibble decode (`0xC8643210u`, zero LDS LUT bank conflicts), split `lo`/`hi`
  half decoding to keep VGPRs spill-free, direct 5-word aligned L1 loads on
  `up` with fused `relu_clamp_sqr` + `Q8_1` output, coalesced 68-byte LDS
  staging on `down`, and a dedicated 64-token single-pass tile (`T >= 1536`)
  that amortizes all `512` routed experts in one pass at `--prefill 2048`.
- **Opt-in exact `iu8` WMMA grouped `MXFP4` routed MoE prefill
  (`--mxfp4-i8` / `TALUS_NEMOCHONK_MXFP4_I8=1`)**: Independent of
  `--trunk-quant` and `--prefill-i8` (override with `--no-mxfp4-i8`). Maps
  `MXFP4` e2m1*2 nibbles directly to exact signed integers in `{-12..+12}` and
  multiplies against `Q8_1` activations on `v_wmma_i32_16x16x16_iu8_w32`
  (`k_mxfp4_grouped_i8_up_relu2_q8<32|64>` and `k_mxfp4_grouped_i8_down<32|64>`),
  eliminating BF16 weight/activation conversion, halving `s_x` LDS usage (so
  all 4 K-blocks fit in one sync on the 64-token tile), and achieving exact
  `MXFP4 x Q8_1` parity with zero extra VRAM.
- **Trailing-window MTP prefill (`--mtp-window 2048`)**: On long prompts
  exceeding `--mtp-window` tokens (`0` = full), early prefill chunks skip the
  `blk.40` 512-expert MTP catch-up pass while keeping `pending_h`,
  `mtp_vision_cursor`, and per-session `mtp_kv_start` synchronized so MTP KV
  starts cleanly at relative position `0` for the final window (with zero
  effect on trunk outputs).
- **Chunked WY + Wave32 FP16 WMMA GDP prefill (`T >= 32`)**: Groups `r = 3`
  Householder updates into `C = 16`-token (`L = 48` micro-step) chunks. Phase 1
  (`k_gdp_wy_prep`) runs all `(T / 16) * H` chunks in parallel using coalesced
  `float4`/`float2` loads, warp-level L2 normalization, WMMA Gram matrices,
  3-block `16x16` in-LDS unit lower-triangular inversion `(I + A)^{-1}`, and
  LDS-staged coalesced `uint4` writes for `P_intra`, `W`, and `U`. Phase 2
  (`k_gdp_wy_scan`) keeps the FP32 state `S[64][128]` resident in registers
  across chunks and updates outputs and state via FP16 WMMA (`T % 16` tails
  fall back to `k_gdp_step_128x64`).
- **Wave32 FP16 WMMA NoPE MQA FlashAttention & DSA Indexer (`T >= 16`)**:
  `k_mqa_attn_d256_wmma` maps all 16 Q heads of a token directly onto one
  `16x16` WMMA row tile, sharing each 32-key KV tile across all 16 heads for
  both dense causal and sparse DSA (`topk_idx`) attention with Wave32 DPP
  online softmax. `k_idx_scores_wmma_q64` (`T >= 64`, falling back to 16-query
  `k_idx_scores_wmma` for `16 <= T < 64`) tiles 64 queries by 64 keys per CTA so
  all 64 queries share one LDS load of `k_idx_cache` and evaluate all 4 indexer
  heads via FP16 WMMA; deep-context top-K (`n_kv >= 8192`) uses 32-CTA parallel
  split-K 11-bit radix selection (`k_topk_split_*`) for `T <= 16` decode/batch
  and 2-pass 11-bit LDS histogram selection (`k_idx_topk_11bit`) for prefill.
- **Opt-in XDNA 2 NPU Hybrid Prefill (`--npu`, `TALUS_NPU_DIR`)**:
  Uses a dedicated 8-CU xclbin (`tools/npu/talus_npu_nemochonk_aie2p.xclbin`,
  built by `tools/npu/build_nemochonk_xclbin.sh` for `K in {3072, 4096}`,
  `N = 1024`, `M in {256, 512, 1024, 2048}`). Weight slices are pre-encoded
  once at startup into `v8bfp16ebs8` BOs from `Q8_0`/`Q4_0`/`Q5_0`/`Q6_0`/BF16
  GPU weights and overlapped behind GPU prefill shadows (configurable via
  `TALUS_NPU_NEMOCHONK_OPS`, default `shexp,wg,wv,mqa_q`):
  - **MoE shared experts (`shexp`, 28 layers)**: `up_shexp` (`3072 -> 4096`)
    overlapped behind GPU `mxfp4_up`; chained `tkn_npu_chain_relu2_submit` +
    `down_shexp` (`4096 -> 3072`) overlapped behind GPU `mxfp4_down` and
    accumulated directly into the MoE output.
  - **GDP mixers (`wv,wg`, 32 layers)**: `wv` (`3072 -> 4608`) overlapped
    behind `wq + wk + alpha + beta`; `wg` (`3072 -> 1536`) reuses the already
    encoded `a_3072` tile buffer (`tkn_npu_submit_reuse_a`) behind
    `conv_silu + gdp_step`.
  - **MQA mixers (`mqa_q`, 8 layers)**: `wq` (`3072 -> 4096`) overlapped behind
    `wk + wv + kv_store + indexer`.
  - Decode stays GPU-only to preserve shared LPDDR5X bandwidth and HIP graph
    capture.

### 3.3 Decode, Speculative Execution & Serving

- **Slot-Independent HIP Graph Capture (`B = 1..=8`, Dense & Sparse DSA)**:
  Captures solo `T = 1`, verify windows (`W = 2..=16` at `B = 1` pre-warmed at
  boot, uniform windows at `B = 2..=8`), batched decode `B = 2..=8`, and
  ping-pong (`mtp_h_in <-> mtp_h_out`) single-step MTP drafting (even/odd steps
  pre-warmed at boot with zero inter-step D2D copies, including
  `argmax`/`argmax_prob`) into `graph_cache` across both dense (`pos < 2048`)
  and sparse DSA (`pos >= 2048`, keyed by `sparse_mask`) regimes. All
  `B = 1..=8` graphs indirect per-slot GDP/KV/indexer pointers, `pos`, and
  `ld_scores` through an uploaded `tkn_slot_view_t[0..B]` array (plus dynamic
  GDP pointer tables for `B > 1` `decode_batch`) so a single captured graph per
  `(B, kind, sparse_mask, wlens)` serves every slot combination `0..7` and
  every `--kv-grow` KV capacity with zero per-slot cold captures or grow
  invalidations, paired with realloc-free pre-sized scratch (`chunk <= 4096`),
  single-pass `k_idx_scores_4x128_t4` verify indexing (`2 <= T <= 4`), and
  event-synchronized `sh_stream` shared-expert overlap.
- **Multi-Tier Speculative Decoding & Chaining**:
  1. Long-span `CopyProposer` (`talus_spec`, up to `W = 16` / 15 drafts) for
     code edits and repeated spans (`B = 1`).
  2. `SuffixDrafter` (`min_match = 3`, `max_match = 64`, `64K` token table,
     using real `last_match()`) gated by an online-calibrated
     `NemochonkSpecPolicy` tracking measured MTP and per-width verify latency
     (`B = 1`).
  3. Graphed 1-layer MoE MTP (`--mtp-gguf`, `--spec 3`, `--batch-mtp`) with
     zero-cost `CopyProposer`/`SuffixDrafter` chaining after MTP drafts at
     `B = 1` (up to `W = 16`), confidence early-stop (`--spec-min-p 0.45`),
     compact English/code/special draft head (`--mtp-draft-vocab en:49152`),
     batch concurrency cap `TALUS_BATCH_MTP_MAX_B` (default `4`, scaling draft
     depth by batch size: `B <= 2` uses up to `d = 3`, `B = 3..4` uses up to
     `d = 2`, `B >= 5` uses `d = 1` with uniform per-slot window lengths while
     skipping `blk.40` MTP catch-up on plain `decode_batch` steps above the
     cap), and bit-exact per-token GDP conv+SSM state snapshots
     (`tkn_gdp_*_snaps_view`).
- **GPU Top-128 Sampling & Speculative Verification (`temperature > 0`)**:
  `tkn_topk_logits_rows` extracts exact sorted top-128 `(id, logit)` pairs plus
  exact full-vocab `(max, sum_exp)` in a 2-stage split-16 kernel, eliminating
  full `131,072`-element FP32 logit D2H copies for standard `temperature` /
  `top_k` / `top_p` / `min_p` requests (with automatic exact fallback to full
  host logits whenever penalties, `logit_bias`, `json_schema`, or flat tail
  distributions require it).
- **Async Pixtral Vision Worker & Continuous Batching**:
  - Dedicated background `VisionWorker` thread owning `NemochonkVision` on its
    own low-priority non-blocking HIP stream and isolated `hipBLASLt`
    `runner_vision()`, so `BPREFILL` vision intake (`INFO slot_prefill=1
    slot_prefill_vision=1`) overlaps Pixtral ViT encoding with LLM prefill and
    decode without blocking active decoders; optional `TALUS_VISION_Q8=1`
    requantizes ViT weights from BF16 to `Q8_0` at load time to save VRAM.
  - Chunk-interleaved `BPREFILL` (parsing per-request `decode_share=`) +
    `BSHARE` + `BSTOP` with reactive fair prefill scheduling
    (`TALUS_PREFILL_SCHED=fair|sjf|rr`, default `fair`;
    `TALUS_PREFILL_CONCURRENCY`, default `2`): immediate zero-tail / short-tail
    (`<= 32` tok) admission, SJF fast-track for interactive prompts
    (`<= 8192` tok) and warm multi-turn continuations (`reuse >= 4096` and
    `rem <= 16384` tok), bounded-cohort cyclic round-robin with wait-time aging,
    shared-prefix bootstrap (`>= 4096` tok before admitting peer slots), lazy
    cross-slot prefix reuse re-check right before a queued slot's first chunk,
    and a KV-growth guard (always permitting already-allocated `kv_growth == 0`
    slots while requiring active-KV headroom `free_kv >= cohort_rem + cand_rem +
    65536` before growing brand-new cold buffers concurrently); plus initial
    `BPP` reuse progress emission, active-compute `pf_ms` reporting on
    `BPP`/`BPDONE`, single-shot completion for medium/single-image tails
    (`<= 1536` tok), bounded interleave chunks (`<= 1024`, or `<= 512` at deep
    context `>= 16K`), adaptive `decode_debt_ms` capping, pre-suffix
    `[/INST][THINK][/THINK]` snapshot splitting (`tail >= 2048`), unconditional
    GDP snapshotting after finite logits are confirmed (with `nonfinite` slot
    reset/retry), KV pre-grow before decode, and
    `draft_accepted`/`draft_offered` reporting on `BDONE`.
  - Lazy growing shared KV pool (`--kv-pool-tokens`, `--kv-grow`,
    `--kv-idle-evict`) with live `POOL` and `MEM` (`VmRSS` + `amdgpu` GTT / KFD
    VRAM `fp_mib`, `conv_cache`) reporting for `talus-server` and `talus-tui`.
    When the shared row budget is full, allocation pressure releases idle, unpinned
    sessions (least live tokens first) instead of refusing an incoming request;
    active decode/prefill/vision slots are protected. `--kv-idle-evict` remains the
    timeout-based sweep.
  - Quantized MQA KV cache formats via `--kv fp16|int8|q4_0|k8v4` (fixed at
    boot, graph-safe): per-row self-describing layouts (`int8` = 264 B with 4
    fp16 absmax/127 scales + 256 codes; `q4_0` = 144 B with 8 ggml blocks over
    orthonormal FWHT-256 rotated rows; `k8v4` = 264 B `int8` K + 144 B rotated
    `q4_0` V), register-side dequantization in `k_mqa_attn_d256_split_p1_fmt`
    (Q rotated once up front for rotated-K formats; `o_acc` un-rotated once
    before `p2`), a separate `g_mqa_split_prefill` scratch buffer so large
    non-WMMA calls never invalidate captured graph pointers, Wave32 FP16 WMMA
    prefill (`k_mqa_attn_d256_wmma_fmt` for `T >= 16`, dequantizing each 32-key
    tile into shared FP16 LDS across all 16 Q heads with zero `part_o` scratch),
    and the DSA indexer key cache kept fp16 in every mode. `INFO ... kvfmt=`
    and the boot line report the active format; `RESTORE` rejects payloads
    parked under a different `--kv` row layout rather than corrupting the cache.
  - Mid-prompt 2,048-token GDP checkpoint ladder, cross-slot KV+GDP sharing,
    multimodal prefix caching keyed by ordered image hashes, host-RAM parked
    LRU conversation cache (`TALUS_CONV_CACHE_MIB`, default `1024 MiB`),
    `PIN`/`UNPIN`, and atomic binary disk `SAVE`/`RESTORE` (`NCHK0001`).
  - Constrained decoding (`json_schema=` via `GrammarCtx`, `INFO
    grammar=json_schema`), `logit_bias=`, `PING`/`WARMUP`, immediate `STOP`
    cancellation, `enable_thinking=false` `[THINK][/THINK]` prompt prefill,
    dialect-aware `think_repair` using configured `think_close` (`[/THINK]`),
    OpenAI-wrapped `tools` normalization for NemoChonk's chat template, and
    native Mistral 5 `[TOOL_CALLS]name[ARGS]{...}` streaming tool-call parsing
    (`CallKind::Mistral`) with dialect-aware `tool_choice` forcing.

## 4. Building & Running

### Build Standalone Kernels & Rust Binaries

```bash
# Build libtalus_kernels_nemochonk.so
ROCM_SDK=/path/to/_rocm_sdk_devel \
BUILD=build-nemochonk STRATA_GEOMETRY=nemochonk BUILD_Q4LITE=0 ./build.sh

# Optional: rebuild XDNA 2 NPU xclbin & instruction binaries
MLIR_AIE_VENV=/path/to/mlir-aie ./tools/npu/build_nemochonk_xclbin.sh

# Run HIP kernel + vision + XDNA 2 NPU parity suite
./build-nemochonk/nemochonk_kernels_test

# Build Rust host binaries
(cd rust && cargo build --release --bin talus-cli --bin talus-server --bin talus-tui)
```

### Serve via `talus-server`

Configure `talus-server` with `nemochonk` args (`--serve`, `--model`,
`--mtp-gguf`, `--spec 3`, `--spec-min-p 0.45`, `--mtp-draft-vocab en:49152`,
`--trunk-quant ffn`, `--npu`, `--batch-mtp`, `--prefill 2048`,
`--mtp-window 2048`, `--max-context 131072`, `--batch 8`,
`--kv-pool-tokens 262144`, `--kv-grow`, `parallel_solo: false`,
`think_open: "[THINK]"`, `think_close: "[/THINK]"`, `think_repair: true`,
`tool_call_recovery_tight: true`, and `"vision": {"native": true, "family":
"nemochonk", "mmproj": "..."}`), setting `TALUS_KERNELS_LIB` to
`build-nemochonk/libtalus_kernels_nemochonk.so` and `TALUS_NPU_DIR` to
`tools/npu`. Add `--prefill-i8` (or `TALUS_NEMOCHONK_PF_I8=1`) for
zero-extra-VRAM W8A8 (`iu8` WMMA) dense trunk prefill, `--prefill-i4` (or
`--prefill-i4-scope ffn|safe|ffn+gdp:<N>|gdp|all`, env `TALUS_NEMOCHONK_PF_I4`
/ `TALUS_NEMOCHONK_PF_I4_SCOPE`) for opt-in selective Hadamard-rotated W4A4
(`iu4` WMMA) dense trunk prefill, and `--mxfp4-i8` (or
`TALUS_NEMOCHONK_MXFP4_I8=1`) for exact `iu8` WMMA grouped `MXFP4` routed MoE
prefill; all three flags are independent of `--trunk-quant` and have
`--no-prefill-i8` / `--no-prefill-i4` / `--no-mxfp4-i8` overrides.

## 5. Potential Future Work: Prefill Quantization (W8A8 vs. Selective W4A4)

NemoChonk's linear prefill compute is dominated by the 32 GDP mixers and 28
routed `MXFP4` MoE layers rather than dense FFNs (only 4 dense FFN layers exist
in the 40-layer trunk, and `--npu` already overlaps the 28 shared experts):

- **Dense trunk projections** (`32` GDP mixers, `8` MQA mixers, `4` dense FFNs,
  `28` shared experts, `28` latent projections): Storage requantization via
  `--trunk-quant` primarily improves decode/verify bandwidth and VRAM because
  the default `hipBLASLt` prefill path dequantizes every trunk format to BF16.
  Enabling `--prefill-i8` (`TALUS_NEMOCHONK_PF_I8=1`) moves these projections
  onto `v_wmma_i32_16x16x16_iu8_w32` directly from existing weight blocks with
  zero extra VRAM and no offline calibration.
- **Calibrated / selective W4A4 (`v_wmma_i32_16x16x16_iu4_w32`) prefill**:
  `--prefill-i4` (`TALUS_NEMOCHONK_PF_I4=1`) provides an on-the-fly
  Hadamard-rotated RTN W4A4 path across all dense trunk projections (including
  the 32 GDP mixers) for profiling speed vs. accuracy. Potential future work
  includes per-layer selective gating (e.g., keeping early/sensitive GDP layers
  on `iu8` while running later layers on `iu4`) and offline SmoothQuant/GPTQ
  calibration (analogous to Qwen3.8-27B's `.w4i` sidecar recipe) if KL sweeps
  show RTN W4A4 degrades quality too much on sensitive layers. Requantizing
  routed `MXFP4` experts onto a uniform INT4 grid for `iu4` remains lower
  priority because `MXFP4` is already 4-bit on disk and partially LPDDR5X
  bandwidth-bound at `--prefill 2048`.

## 6. Prioritized Performance Push Plan

### Baseline & Roofline Context

For `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf` (`40` layers = `32` GDP +
`8` MQA; `4` dense FFNs + `28` latent MoE + `8` mixer-only layers):

- **Actual weight footprint:** `47.92 GB` (`44.63 GiB`) native `MXFP4` routed
  experts + `5.26 GB` (`4.90 GiB`) `Q8_0` dense trunk (`2.32 GB` mixers,
  `0.86 GB` `output.weight`, `0.86 GB` `token_embd`, `0.75 GB` `shared_exp`,
  `0.32 GB` dense FFNs, `0.14 GB` `moe_latent`) + `0.19 GB` `F32`
  norms/HC/routers. With `--trunk-quant ffn`, solo decode reads `~4.96 GB/tok`
  (dropping to `~3.97 GB/tok` under `--trunk-quant balanced` and `~3.70 GB/tok`
  under `fast`).
- **Prefill compute & bandwidth roofline:** `10.41 GFLOPs/tok` total
  (`7.59 GFLOPs/tok` GPU + `2.82 GFLOPs/tok` XDNA 2 NPU when `--npu` offloads
  `shexp,wg,wv,mqa_q`). Reading all `52.4 GB` of weights once at `215 GB/s`
  takes `244 ms` (`8,400 tok/s` BW ceiling at `chunk = 2048`, `16,800 tok/s` at
  `chunk = 4096`). At `1,150 tok/s` (`1,780 ms` per 2048-token chunk), prefill
  is currently compute- and sync-bound (`~11.7 TFLOPS` effective vs `40–50+`
  TFLOPS capable on `gfx1151`).
- **Microbenchmarked kernel baselines (`nemochonk_kernels_test`):**
  - Dense prefill (`T = 2048, 6144x3072`): `bf16_x = 28.2 TF`, `i8_q8 = 28.2 TOPS`
    (96 FP32 rescale VALU ops per K=32 step + unpacked 34-byte `Q8_0` loads),
    `i4_q8 = 31.2 TOPS` (on-the-fly weight WHT + MSE search per layer call,
    no LDS staging in `k_w4_gemm`).
  - Routed `MXFP4` prefill (`T = 1600`): BF16 WMMA (`0.103 ms`) beats
    `--mxfp4-i8` (`0.123 ms`, `0.84x`) because per-32 `e8m0` rescaling inside
    the K-loop saturates VALU.

### Phase 0 — Measure Exact Stage Breakdown (Completed)

1. Added zero-overhead-when-off HIP-event stage profiler
   (`TALUS_NEMOCHONK_PF_PROF=1`) to `NemochonkEngine::forward_chunk_ex`.
2. Measured baseline steady-state `T = 2048, pos0 = 2048` chunk
   (`1,814.7 ms = 1,128.6 tok/s` live `--prefill-i8 --npu` vs
   `1,937.0 ms = 1,057.3 tok/s` GPU-only `--prefill-i8`, `2,018.6 ms`
   `hipBLASLt BF16`, `2,361.9 ms` `--mxfp4-i8`):
   - `moe_mx_dn`: `520.5 ms` (`28.7%`) — scattered `exp_up_q8` gathers +
     16-way scattered FP32 stores + `26.2 KiB` LDS (`2` CTAs/CU).
   - `moe_mx_up`: `277.4 ms` (`15.3%`) — 16× redundant `Q8_1 -> BF16`
     dequant + scattered `out_q8` writes.
   - `gdp_step`: `225.2 ms` (`12.4%`) — `24` CTAs on `40` CUs (`54.5 KiB` LDS).
   - `dense_gdp`: `212.8 ms` (`11.7%`).
   - `mqa_attn`: `121.6 ms` (`6.7%`) — `idx_score_chunk` fixed to `32` at
     `slot_cap = 262144` forced 64 launches of `q16` instead of `q64`.
   - `hc_norm`: `117.1 ms` (`6.5%`) — redundant inter-layer + MoE dual reads.
   - `gdp_conv`: `60.4 ms` (`3.3%`) — sequential `t = 0..T` loop.
   - `npu_sub + npu_wait`: `57.8 ms` (`3.2%`) + `128` per-op `hipStreamSynchronize` drains.
   - `chk_fin`: `57.5 ms` (`3.2%`) — per-layer full-buffer NaN scans.

### Phase 1 — Lossless Prefill Push (Completed & Verified)

1. **Eliminated 128 per-chunk NPU `hipStreamSynchronize` drains and coalesced
   `check_finite` (`nemochonk_npu.cu`, `engine.rs`):**
   - Implemented `tkn_npu_begin_chunk_check` / `tkn_npu_end_chunk_check`
     (opt-out `TALUS_NPU_SYNC_OPS=1`) using GPU-side `hipStreamWaitValue32`
     and single end-of-chunk corruption/health check (`host_npu` `1,736 ms -> 1.2 ms`).
   - Coalesced `k_check_finite_f32` to end-of-chunk `streams` + `logits`
     (`57.5 ms -> 0.8 ms`; opt-in per-layer via `TALUS_NEMOCHONK_CHECK_FINITE_LAYERS=1`).
2. **Group-contiguous BF16 `exp_up` MXFP4 WMMA + hybrid `T=4096` NPU split
   (`nemochonk_mxfp4.cu`, `engine.rs`):**
   - Implemented group-contiguous `x_per_id = 2` (`Q8_1`, bit-exact `0 / 4,608,000`
     byte diffs) and `x_per_id = 3` (BF16 `exp_up` at `T >= 1536`, skipping all
     `Q8_1` quant/dequant between `up` and `down`, verified `rel_rmse = 1.78e-3`),
     with double-buffered ping-pong `s_x[2][128][40]` (`28.5 KiB` LDS -> 2 CTAs/CU)
     and coalesced wave-local `s_out` stores, cutting `moe_mx_dn` `520.5 -> 303.6 ms`
     (-41.7%) and `moe_mx_up` `277.4 -> 200.7 ms` (-27.6%).
   - Lifted `max_chunk` to `4096` with hybrid half-NPU / half-GPU overlap (`pad_m_plan`)
     and exact dense/sparse MQA prefill splitting for `pos0 < 2048 && pos0 + t > 2048`
     (`mqa_attn` `316.7 -> 193.5 ms` at `T = 4096`).
3. **Dense trunk prefill & fused `hc_norm` (`nemochonk_kernels.cu`, `engine.rs`):**
   - Added register-resident `tkn_hc_write_read2_norm_q8` fusing inter-layer
     `hc_write` with next-layer dual `hc_read_norm_q8` (`117.1 -> 97.0 ms`, bit-exact
     `0` Q8 byte diffs).
   - Added double-buffered XOR-swizzled `k_bf16_prefill_lds` (`tkn_set_prefill_i8(2|3)`)
     alongside integer-exact `k_i8_prefill_lds`.
   - Kept native contiguous `Q8_0` as default (`TALUS_NEMOCHONK_PACK_Q8=1` opt-in):
     live suite testing caught a 15–25% decode/verify regression from split `(qs, dpl)`
     `Q8_0_PACKED` (`45.25 -> 38.62 ms/rd` when reverted to contiguous `Q8_0`).
4. **2D `k_gdp_conv_silu_prefill` & L2-resident DSA sub-chunking
   (`nemochonk_gdp.cu`, `nemochonk_attn.cu`, `engine.rs`):**
   - Implemented 2D T-parallel `k_gdp_conv_silu_prefill` (`60.4 -> 52.5 ms`).
   - Kept `k_gdp_wy_scan` (`k_gdp_wy_scan_dv16` regressed `+24.2 ms` from 4x DRAM reads)
     and `k_idx_topk_11bit` at `n_kv >= 8192` (`>= 4096` regressed `+29.7 ms`).
   - Added L2-resident (`8 MB`, floor `64`) dynamic `idx_scores` sub-chunking so
     `k_idx_scores_wmma_q64` always fires up to `--max-context 262144`.
   - Measured standalone CLI lossless prefill: `T = 2048, pos0 = 0` **`1,520.2 tok/s`**
     (`1,347.2 ms`), `T = 2048, pos0 = 2048` **`1,434.5 tok/s`** (`1,427.6 ms`, +27.1%
     vs `1,128.6 tok/s` Phase 0 baseline), `T = 4096` **`1,480.0 tok/s`** (`2,767.5 ms`).

### Phase 2 — Decode Push & Generic Reusable DFlash2 (Completed & Verified)

1. **`--trunk-quant balanced` verification (`weights.rs`, `engine.rs`):**
   - Preserves full MTP draft acceptance (`chat 0.501`, `code 0.564`, `edit 0.883`)
     while reducing trunk memory (`-1.48 GiB`) and pushing live HTTP decode from
     `51.27 / 58.41 / 129.12` to **`59.32 / 67.27 / 145.43 tok/s`** (`tg2k`
     `46.24 -> 66.57 tok/s`, +44.0%; `parallel x8` **`171.01 tok/s`** agg).
2. **Generic reusable DFlash2 drafter (`rust/crates/talus-model/src/dflash.rs`):**
   - Generalized `src/qwen35/q36_dflash.{hpp,cu}` in `libtalus_kernels_common.so`
     for `conv_kernel_size = 2|4`, arbitrary GQA (`k_dfa_wmma_f16_part_q16`, `gq = 3`),
     per-layer NoPE (`no_rope_mask`), and exact top-32 selector chains
     (`top32_batched_sub` + `select_chain32_q`).
   - Built instantiable, engine-agnostic `talus_model::dflash::DFlashEngine`
     (reusable across `nemochonk`, `qwen4exp`, `qwen35`, `laguna`, `mimo`, and
     future models), wired `--dflash` / `--drafter auto|mtp|dflash` plus `tkn_hc_read`
     (`ABI v20`) and `norm_next` `block_readout` taps (`RMSNorm(blk.{il+1}.hc_attn_read
     @ streams) * blk.{il+1}.attn_norm`, `output_norm` at layer 39 — matching published
     `2.88` vs `2.87 tok/rd` full-W acceptance on SQL).
   - Added EV-optimal dynamic verify-width stopping calibrated to NemoChonk's 512-expert
     verify latency curve, `preserve_output_q8` for `balanced`/`fast`, MTP catch-up skip
     on solo DFlash2 rounds, and greedy `tau = 0.0` proposals for exact 1-hot sampled
     rejection verification.

### Verified `bench/run_suite.py` Results (`127.0.0.1:8087`, `--prefill 2048 --prefill-i8 --npu --batch-mtp --kv int8`)

| Metric | Baseline `6113b9d` (`ffn`, MTP, `b4`) | **Lossless `ffn` + MTP (`b8`)** | **`balanced` + MTP (`b8`)** | **`balanced` + DFlash2 `auto` (`b8`)** |
|---|---:|---:|---:|---:|
| `chat` decode (`accept`) | `51.27 tok/s` (`0.513`) | **`53.18 tok/s`** (`0.504`, +3.7%) | **`59.32 tok/s`** (`0.501`, +15.7%) | **`53.45 tok/s`** (`0.495`, +4.3%) |
| `code` decode (`accept`) | `58.41 tok/s` (`0.564`) | **`62.00 tok/s`** (`0.573`, +6.1%) | **`67.27 tok/s`** (`0.564`, +15.2%) | **`63.29 tok/s`** (`0.562`, +8.4%) |
| `edit` decode (`TTFT med`) | `129.12 tok/s` (`2,528 ms`) | `126.86 tok/s` (**`2,231 ms`**) | **`145.43 tok/s`** (**`2,239 ms`**, +12.6%) | **`139.90 tok/s`** (**`2,255 ms`**, +8.3%) |
| `pp2k` prompt (`TTFT med`) | `1,117.6 tok/s` (`1,933 ms`) | **`1,261.9 tok/s`** (`1,719 ms`, +12.9%) | **`1,271.7 tok/s`** (`1,707 ms`, +13.8%) | **`1,250.9 tok/s`** (`1,737 ms`, +11.9%) |
| `pp32k` prompt (`TTFT med`) | `1,150.0 tok/s` (`27.85 s`) | **`1,331.6 tok/s`** (`23.81 s`, +15.8%) | **`1,335.0 tok/s`** (`23.75 s`, +16.1%) | **`1,315.2 tok/s`** (`24.11 s`, +14.4%) |
| `tg2k` / `tg32k` decode | `46.24` / `44.46 tok/s` | **`52.38`** / **`44.75 tok/s`** | **`66.57`** / **`51.16 tok/s`** | **`57.54`** / `44.22 tok/s` |
| `parallel x1` / `x4` / `x8` agg | `43.45` / `99.76` / `99.09*` | **`47.07`** / `88.81` / **`156.64`** | **`49.95`** / **`100.56`** / **`171.01`** | **`51.67`** / **`101.39`** / **`167.89`** |
| `vision solo` / `batch x4` | `44.84` / `25.82 tok/s` | **`50.51`** / **`26.84 tok/s`** | **`52.05`** / **`27.91 tok/s`** | **`48.17`** / **`27.49 tok/s`** |

*\*Baseline `6113b9d` ran with `--batch 4`, capping `parallel x8` to 4 concurrent slots.*

### Reusable DFlash2 Extensions (`q_i` Rejection Sampling, Mapped Shortlist, Tree-DFlash2)

Implemented in the shared, engine-agnostic layers (`talus_spec::{sampling,tree}`, `talus_model::dflash`, `libtalus_kernels_common.so`) and wired end-to-end into `nemochonk`:

- **Full-distribution `q_i` speculative rejection sampling** (`talus_spec::decide_sparse_row`, `DFlashDraftOut::{cand,q,q_prob}`, `effective_draft_tau`): 200k-trial chi-squared verified exact invariance. On NemoChonk at `temp=1.0, top_p=0.95`, the 95B target distribution is sharper than DFlash2's `q_i` (`p_1 ≈ 0.85–1.00` vs `q_1 ≈ 0.50–0.80`), so greedy 1-hot (`tau = 0.0`, default for non-causal drafters; `TALUS_DFLASH_TAU_SCALE=1.0` for causal/flatter models) remains optimal (`chat accept 0.486` vs `0.442`).
- **Compact mapped `q2_head` shortlist** (`tk_q36_dflash_quant_head_q2_map`, `DFlashShortlist`, `build_ascii_shortlist_from_gguf`, per-slot >5% miss auto-fallback): NemoChonk's Tekken 262k vocab interleaves English/code BPEs with non-ASCII scripts up to ID 229k; `map(65536/262144)` cuts steady-state draft latency from `6.96 → 5.79 ms/rd` (`-16.8%`, CLI greedy SQL `56.88 → 59.02 tok/s`) with automatic full-vocab fallback on multilingual turns.
- **Adaptive Tree-DFlash2** (`talus_spec::tree::{SpecTree,TreeOutcome,decide_tree_greedy,decide_tree_sampled}`, `tk_q36_dflash_select_tree{16,32}`, `DFlashEngine::draft_tree_solo`, HIP-graphed `tkn_gdp_{conv_silu,step}_tree_snaps_view` + `tkn_mqa_attn_tree_fmt_view` + `tkn_mqa_compact_kv`):
  - Verified `0.00e+00` GDP / `5.96e-08` MQA HIP kernel parity, 200k-trial chi-squared exactness for multi-branch tree rejection sampling, and **256/256 bit-exact greedy token parity** against linear decode.
  - Under `TALUS_DFLASH_TREE=1` (opt-in on `nemochonk`), HIP-graphed Tree-DFlash2 (`n8_b2` / `n12_b3`) improves greedy SQL (`58.49 → 59.82 tok/s`, `2.46 → 2.61 tok/rd`, `+2.3%`), `edit` (`136.86 → 139.85 tok/s`, `+2.2%`), and `code` (`63.35 → 63.41 tok/s`), while `chat` (`51.84` vs `52.83 tok/s`) is bounded by NemoChonk's `~4.2 ms/node` 512-expert MoE verify slope on 256 GB/s LPDDR5X (making the reusable tree stack especially impactful on dense or lower-expert-count engines).
