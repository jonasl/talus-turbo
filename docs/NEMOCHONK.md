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
| Feed-forward layout | 12 dense FFN (`blk.0..11`, `n_ff = 12,288`) + 28 latent MoE (`blk.12..39`) |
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
  `build-nemochonk/libtalus_kernels_nemochonk.so` (C ABI v10, declared in
  `include/talus_nemochonk_kernels.h`) via
  `BUILD=build-nemochonk STRATA_GEOMETRY=nemochonk BUILD_Q4LITE=0 ./build.sh`
  and dynamically loaded (`dlopen`/`dlsym`) by `talus-model::nemochonk::ffi`.
- **Kernel sources (`src/nemochonk/`)**:
  - `nemochonk_kernels.cu`: Wide-Residual HC fusions (`tkn_hc_read_norm_q8`,
    `tkn_hc_write_read_norm_q8`), `Q8_0`/`Q4_0`/`Q5_0`/`Q6_0` Wave32 `sudot4`
    decode/verify, `hipBLASLt` BF16 prefill (`T >= 64`), on-the-fly GPU
    requantizer (`tkn_requant_q8_0`), sigmoid router, fused MoE combine +
    RMSNorm + `Q8_1`, and 2-stage split-16 GPU top-128 logits extraction
    (`tkn_topk_logits_rows`).
  - `nemochonk_mxfp4.cu`: Routed `MXFP4` grouped expert kernels — `sudot4`
    decode/verify (`tkn_mxfp4_up_relu2_q8`, `tkn_mxfp4_ids_matvec_q8`) and
    `moe_w16`-style Wave32 BF16 WMMA prefill (`T >= 32`).
  - `nemochonk_gdp.cu`: Causal depthwise `conv1d + SiLU`, register-resident
    `128x64` GDP decode/batch/snapshot kernels, fused Mamba2 gate + RMSNorm +
    `Q8_1`, and Chunked WY + Wave32 FP16 WMMA GDP prefill (`T >= 32`).
  - `nemochonk_attn.cu`: FP16 KV/indexer store (direct and graph-safe `pos_d`),
    Split-K FlashDecoding (`T <= 16`), Wave32 FP16 WMMA NoPE MQA FlashAttention
    for both dense causal and sparse DSA prefill (`T >= 16`), tiled FP16 WMMA
    DSA Lightning Indexer scoring (`k_idx_scores_wmma`), and 4-pass LDS radix
    top-K selection (`k_idx_topk`).
  - `nemochonk_vision.cu`: Native Pixtral 30-layer ViT encoder running on BF16
    `hipBLASLt` with in-process image decoding and resizing.
  - `nemochonk_npu.cu`: XDNA 2 (`aie2p`) hybrid prefill bridge reusing
    `src/npu/npu_gemm.cpp` (`dlopen` on `libxrt_coreutil.so.2`, zero build-time
    XRT dependency) and `src/npu/npu_stage.cu`.
- **Rust host (`rust/crates/talus-model/src/nemochonk/`, `rust/crates/talus-cli/src/nemochonk_serve.rs`)**:
  - Auto-dispatches from `general.architecture == "nemochonk"` in `talus-cli`.
  - Owns weight loading (`weights.rs`), dynamic load-time GPU trunk/MTP
    requantization, MTP loader (`mtp.rs`), Pixtral LRU row cache (`vision.rs`),
    multi-slot sessions, HIP graph cache, prefix/parked caches, and the full
    stdio serve protocol (`nemochonk_serve.rs`).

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
  `Q4_0`, `Q5_0`, `Q6_0`, and `Q8_1` inputs to BF16 and dispatches tuned
  `HIP_R_16BF -> HIP_R_16BF` (`HIPBLAS_COMPUTE_32F`) GEMMs via
  `nemochonk_lt.hpp`.
- **Wave32 BF16 WMMA grouped `MXFP4` routed MoE (`T >= 32`)**: `256` rows/CTA
  (`32` rows/wave across 8 waves), pure-VALU bit-exact e2m1 nibble decode
  (`0xC8643210u`, zero LDS LUT bank conflicts), split `lo`/`hi` half decoding
  to keep VGPRs spill-free, direct 5-word aligned L1 loads on `up` with fused
  `relu_clamp_sqr` + `Q8_1` output, and coalesced 68-byte LDS staging on `down`.
- **Chunked WY + Wave32 FP16 WMMA GDP prefill (`T >= 32`)**: Groups `r = 3`
  Householder updates into `C = 16`-token (`L = 48` micro-step) chunks. Phase 1
  (`k_gdp_wy_prep`) runs all `(T / 16) * H` chunks in parallel, performing
  warp-level L2 normalization, WMMA Gram matrices, and 3-block `16x16`
  in-LDS unit lower-triangular inversion `(I + A)^{-1}` followed by WMMA solves
  for `W` and `U`. Phase 2 (`k_gdp_wy_scan`) keeps the FP32 state `S[64][128]`
  resident in registers across chunks and updates outputs and state via FP16
  WMMA (`T % 16` tails fall back to `k_gdp_step_128x64`).
- **Wave32 FP16 WMMA NoPE MQA FlashAttention & DSA Indexer (`T >= 16`)**:
  `k_mqa_attn_d256_wmma` maps all 16 Q heads of a token directly onto one
  `16x16` WMMA row tile, sharing each 32-key KV tile across all 16 heads for
  both dense causal and sparse DSA (`topk_idx`) attention with Wave32 DPP
  online softmax. `k_idx_scores_wmma` tiles 16 queries by 64 keys per CTA so
  all 16 queries share one LDS load of `k_idx_cache` and evaluate all 4 indexer
  heads via FP16 WMMA.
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

- **HIP Graph Capture (`B = 1..8`)**: Captures solo `T = 1`, verify windows
  `W = 2..16`, batched decode `B = 2..8`, and single-step MTP drafting
  (including `argmax`/`argmax_prob`) into `graph_cache` using indirect
  device-resident `pos_d` KV/attention kernels and event-synchronized
  `sh_stream` shared-expert overlap.
- **Multi-Tier Speculative Decoding**:
  1. Long-span `CopyProposer` (`talus_spec`, up to `W = 16` / 15 drafts) for
     code edits and repeated spans.
  2. Short n-gram `SuffixDrafter` gated by `DraftPolicy` acceptance tracking.
  3. Graphed 1-layer MoE MTP (`--mtp-gguf`, `--spec 3`, `--batch-mtp`) with
     confidence early-stop (`--spec-min-p 0.45`), compact English/code/special
     draft head (`--mtp-draft-vocab en:49152`), and bit-exact per-token GDP
     conv+SSM state snapshots (`tkn_gdp_*_snaps`) for rollback on rejected
     drafts.
- **GPU Top-128 Sampling & Speculative Verification (`temperature > 0`)**:
  `tkn_topk_logits_rows` extracts exact sorted top-128 `(id, logit)` pairs plus
  exact full-vocab `(max, sum_exp)` in a 2-stage split-16 kernel, eliminating
  full `131,072`-element FP32 logit D2H copies for standard `temperature` /
  `top_k` / `top_p` / `min_p` requests (with automatic exact fallback to full
  host logits whenever penalties, `logit_bias`, `json_schema`, or flat tail
  distributions require it).
- **Continuous Batching, Caching & Persistence**:
  - Chunk-interleaved `BPREFILL` + `BSHARE` + `BSTOP` (`INFO slot_prefill=1
    slot_prefill_vision=1`) so incoming long prompts interleave with active
    batch decode slots.
  - Lazy growing shared KV pool (`--kv-pool-tokens`, `--kv-grow`,
    `--kv-idle-evict`) with live `POOL` and `MEM` (`VmRSS` + `amdgpu` GTT / KFD
    VRAM `fp_mib`, `conv_cache`) reporting for `talus-server` and `talus-tui`.
  - Mid-prompt 2,048-token GDP checkpoint ladder, cross-slot KV+GDP sharing,
    multimodal prefix caching keyed by ordered image hashes, host-RAM parked
    LRU conversation cache (`TALUS_CONV_CACHE_MIB`, default `1024 MiB`),
    `PIN`/`UNPIN`, and atomic binary disk `SAVE`/`RESTORE` (`NCHK0001`).
  - Constrained decoding (`json_schema=` via `GrammarCtx`, `INFO
    grammar=json_schema`), `logit_bias=`, `PING`/`WARMUP`, and immediate `STOP`
    cancellation.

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
`--trunk-quant ffn`, `--npu`, `--batch-mtp`, `--prefill 1024`,
`--max-context 131072`, `--batch 8`, `--kv-pool-tokens 262144`, `--kv-grow`,
`think_open: "[THINK]"`, `think_close: "[/THINK]"`, `think_repair: true`,
`tool_call_recovery_tight: true`, and `"vision": {"native": true, "family":
"nemochonk", "mmproj": "..."}`), setting `TALUS_KERNELS_LIB` to
`build-nemochonk/libtalus_kernels_nemochonk.so` and `TALUS_NPU_DIR` to
`tools/npu`.
