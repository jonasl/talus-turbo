<p align="center"><img src="docs/assets/banner.jpg" alt="Talus: the LLM inference engine for AMD Strix Halo, written in Rust"></p>

# Talus Turbo

Fork of [Talus](https://github.com/nsbradley88/talus-public) (branched from `e5edb0e`) adding native multimodal vision, opt-in XDNA2 NPU prefill offload, Qwen4-35B-A3B (`q4_lite`) and Mistral 5 Nano (`nemochonk`) GGUF support, overlapped batch scheduling, and stability fixes for AMD Strix Halo (`gfx1151` + `aie2p`).

- **Mistral 5 Nano / NemoChonk (`nemochonk`) Support ([docs/NEMOCHONK.md](docs/NEMOCHONK.md))**: Native GGUF support for `NemoChonk-Nano-95B-A7B-Preview-GGUF` (`MXFP4_MOE`, 40 trunk layers = 32 Gated Delta Product `r=3` recurrent layers + 8 NoPE MQA `16Q:1KV` `head_dim=256` with `4x128` DSA Lightning Indexer `top_k=2048`, 3-stream Wide-Residual hyper-connections, 12 dense FFN layers + 28 latent-space `512`-expert `top_k=10` `MXFP4` MoE layers with shared expert, external `blk.40` 1-layer MoE MTP drafter, and native 30-layer Pixtral BF16 vision tower) compiled as a standalone `build-nemochonk/libtalus_kernels_nemochonk.so` (`BUILD=build-nemochonk STRATA_GEOMETRY=nemochonk BUILD_Q4LITE=0 ./build.sh`, ABI v13) and auto-dispatched by `talus-cli` from `general.architecture == "nemochonk"`.
  - *GPU & NPU optimizations*: Dynamic load-time GPU trunk and MTP requantization (`--trunk-quant off|ffn|balanced|fast`, keeping `MXFP4` experts, norms, routers, HC weights, embeddings, and indexer projections lossless while requantizing selected `Q8_0` linear matrices to `Q4_0`/`Q5_0`/`Q6_0` via `tkn_requant_q8_0`); single-pass `TN=16` Wave32 `sudot4` decode/verify (`k_q8_0_q8_1_wmma` gated to `T >= 32, n_out >= 16`), exact FP32 `hipBLASLt` `tkn_f32_matvec` router prefill (`T >= 32`) + parallel 256-thread `k_router`; BF16 `hipBLASLt` trunk GEMMs (`T >= 64`) with shared per-layer `cur_bf16` activation reuse (`tkn_dequant_q8_1_to_bf16` + `tkn_linear_bf16_x`); BF16-native zero-roundtrip Pixtral ViT kernels (`k_vit_rms_norm_bf16`, fused `QKV` + `k_pixtral_rope_qkv_bf16_to_hnd` with pre-tiled `V^T`, Wave32 BF16 WMMA FlashAttention `k_vit_flash_attn_bf16_wmma` eliminating materialized attention buffers, fused `gate+up` + vectorized `k_swiglu_interleaved_bf16`, and `k_add_bf16_to_f32`) with persistent `PixtralScratch`, isolated `runner_vision()` on a low-priority non-blocking HIP stream, and optional load-time `BF16 -> Q8_0` ViT requantization (`TALUS_VISION_Q8=1`); `moe_w16`-style Wave32 BF16 WMMA grouped `MXFP4` routed MoE prefill (`256` rows/CTA, pure-VALU nibble decode `0xC8643210u`, split `lo`/`hi` decoding, fused `relu_clamp_sqr` + `Q8_1` output, and 64-token single-pass tiling for `--prefill 2048`); trailing-window MTP prefill (`--mtp-window 2048`) skipping early-chunk `blk.40` catch-up; Chunked WY + Wave32 FP16 WMMA GDP prefill (`C=16` / `L=48`, 3-block `16x16` in-LDS lower-triangular inversion, coalesced `float4`/`uint4` I/O, and register-resident FP32 state scan); Wave32 FP16 WMMA NoPE MQA FlashAttention (dense causal and sparse DSA, sharing 32-key KV tiles across all 16 Q heads) and tiled FP16 WMMA DSA Lightning Indexer scoring (`16` queries by `64` keys/CTA); opt-in XDNA2 NPU hybrid prefill (`--npu`, dedicated 8-CU `tools/npu/talus_npu_nemochonk_aie2p.xclbin` overlapping `shexp` up + chained `relu2` down, GDP `wv` + A-reused `wg`, and MQA `wq` behind GPU prefill shadows); slot-independent `tkn_slot_view_t` dense and sparse DSA (`pos >= 2048`) HIP graph capture (`B=1..8` decode, `W=2..16` verify, and ping-pong `mtp_h_in <-> mtp_h_out` single-step MTP drafting pre-warmed at boot with `sh_stream` overlap and zero per-slot cold capture or `--kv-grow` invalidation); hybrid `CopyProposer` (`W <= 16`) + `SuffixDrafter` (`min_match=3`, `max_match=64`) + online-calibrated `NemochonkSpecPolicy` + `--batch-mtp` with zero-cost MTP chaining, `TALUS_BATCH_MTP_MAX_B=1` default concurrency cap, `--mtp-draft-vocab en:49152`, `--spec-min-p`, and bit-exact GDP conv+SSM rollback; and 2-stage split-16 GPU top-128 logits extraction (`tkn_topk_logits_rows`) for low-overhead `temperature > 0` sampling and speculative verification.
  - *Serving & persistence*: Dedicated background `VisionWorker` thread for async non-blocking `BPREFILL` vision encoding (`INFO slot_prefill=1 slot_prefill_vision=1`), SJF chunk-interleaved `BPREFILL` + `BSHARE` (single-shot `<= 1536`-tok medium/image completion, `<= 1024`-tok interleave chunks for longer prompts, adaptive `decode_debt_ms` capping, immediate zero/short-tail admission, pre-suffix `[/INST][THINK][/THINK]` snapshot splitting at `>= 2048` tok for warm cache reuse, unconditional `BPREFILL`/`BSTOP` GDP snapshots, and `BDONE` draft stats), `enable_thinking=false` `[THINK][/THINK]` prefill and dialect-aware `think_repair`, native `[TOOL_CALLS]name[ARGS]{...}` streaming tool-call parsing (`CallKind::Mistral`) + automatic `{"type":"function","function":...}` tool wrapping for NemoChonk's chat template, lazy growing shared KV pool (`--kv fp16|int8|q4_0|k8v4`, `--kv-pool-tokens`, `--kv-grow`, `--kv-idle-evict`) with quantized MQA KV caches (264 B `int8`, 144 B Hadamard-rotated `q4_0`, hybrid `k8v4`, fp16 indexer keys, graph-safe `g_mqa_split_prefill` separation, and cross-format `RESTORE` guard) and live `POOL`/`MEM` (`VmRSS` + `amdgpu` GTT `fp_mib`) reporting for `talus-tui`, 2,048-token mid-prompt GDP checkpoints, cross-slot KV+GDP sharing, multimodal prefix caching keyed by ordered image hashes, host-RAM parked LRU conversation cache (`TALUS_CONV_CACHE_MIB`), atomic binary `SAVE`/`RESTORE` (`NCHK0001`), `PIN`/`UNPIN`, `json_schema=` constrained decoding (`GrammarCtx`), `logit_bias=`, `PING`/`WARMUP`, and immediate `STOP` cancellation.
  - *Implementation status*: End-to-end working and serving (solo, `--batch`, `--batch-mtp`, `BPREFILL`, native Pixtral vision, tool calling, structured output, and XDNA2 NPU prefill); catalog presets, formal `docs/RESULTS.md` release gates, and multi-node support are deferred.

- **Qwen4-35B-A3B (`q4_lite`) Support ([docs/QWEN4.md](docs/QWEN4.md))**: Native GGUF support for Qwen4-35B-A3B (40 trunk layers = 30 GDN + 10 QSA, `n_embd=2048`, 256 routed experts top-8 `n_ff=512`, `n_ff_shexp=512`, `hc=4`/`hc_lr=256`, 1M native context, in-file `blk.40` MTP, and 27-layer `qwen3vl_merger` vision tower) compiled as a sibling `build-q4lite/libtalus_kernels_q4lite.so` in parallel with Flash-Next's `build/libtalus_kernels.so` via `./build.sh` and auto-selected by `talus-cli` from GGUF metadata (leaving default Flash-Next behavior unchanged). Supports the Unsloth GGUF quant lineup (`UD-IQ3_XXS`, `UD-IQ4_XS`, `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`, `UD-Q8_K_XL`) via `qwen4_split_gguf.py`, `iq_pack.py`, and `mtp_qwen4_rt.py` (which also re-encodes non-`Q8_0` in-file `blk.40` tensors directly from quantized GGUF shards, plus 4/5-bit native MTP routed expert packing with `--mtp-q4 proj`). Supports `--mtp <rt-dir>` (autoregressive MTP), standalone `--dflash <gguf>` (zero-weight `dflash_stub` DFlash2 block-diffusion drafter with 16-row coalesced tiled Q4_K/Q6_K WMMA body GEMMs, FP16 KV rings, prefix+special-token RDNA 3.5 INT8 WMMA Q2 shortlist head + exact Q6_K/Q8_0 top-32 rescore, burst-gated dynamic `B=16` solo drafting, captured solo/batch HIP graphs, and calibrated 16-slot `Dflash2Policy` widths), and automatic **Hybrid mode** when both `--mtp` and `--dflash` are passed (`--drafter auto|mtp|dflash`, routing all solo requests—greedy and sampled up to `TALUS_HYBRID_DFLASH_MAX_DEPTH`—to tiled DFlash2 `B=8/16` while keeping multi-slot batches `C >= 2` cleanly on low-latency batched MTP via default `TALUS_HYBRID_BATCH_DFLASH_MAX_C=0`).
  - *Optimizations applied*: Reuses the full Talus Turbo Strix Halo stack (`--batch`, `--batch-mtp`, `OverlapWorker`, `--kv int8`/`k8v4` shared KV pool, `--ple-io ram`, `--conversation-cache-mib`, native `tk_vision`, and suffix + MTP/DFlash2 speculative decoding with `q4_lite`-calibrated `fn_costdepth` and `Dflash2Policy` tables). GPU-only prefill (leaving `TALUS_NPU_DIR` unset) is the recommended default for `q4_lite` on a dedicated GPU host; opt-in **XDNA2 NPU** support remains available via the existing 32-CU LLM xclbin's `K=2048` (`GEMM_{64,512,1024,2048,4096}_2048_1024`, `tile_n=128`) kernels for contended-GPU / overlap workloads. On **`gfx1151` GPU**, adds the single-launch persistent `dp4a` Q8_0 HC mixer `gr_q8_fused_kernel<T>` for `T = 1..16` (`STRATA_HC_Q8_FUSED=1` default for `N=2048, HC=4, LR=256`, with integrated `STRATA_QFUSE` `q8_mixed` write across batch windows and all three MTP HC mixers via `MtpDrafter::make_hc_q8`), `MtpDrafter` `batch_round_exec_` cache capacity raised to `512`, `Q8_0` `native_mmvq_w32_multi` and `STRATA_LFUSE` widened to `T <= 16` with `rdna_q80_wmma` opt-in via `STRATA_RDNA_Q80_WMMA=1` (`n_out >= 1024`) for bitwise `T`-invariance, `native_mmvq_w32_multi` fusion of GDN `attn_qkv`/`attn_gate` and QSA `attn_q`/`attn_k`/`attn_v` (`TALUS_MMVQ_QKV_FUSE=1`), zero-LDS wave32 BF16 GEMV with four-way unrolled `uint4` weight prefetch (`TALUS_BF16_W32=1`, `TALUS_BF16_W32_FAST=1`, `bf16_f32_w32_fast_kernel`), fused `(256, 8)` MoE router top-k + `resident_plan` in LDS (`TALUS_FUSE_ROUTE_PLAN=1`, `router_topk_plan_256k8_kernel`), batched 30-layer GDN state commit under `STRATA_GDN_SPLIT=1` (`TALUS_GDN_COMMIT_BATCH=1`, `gdn_step_commit_layers_kernel` + `gdn_conv_commit_layers_kernel`), `R=1` interleaved `Q6_K` LM-head dispatch extended to `5..16` columns (`TALUS_MMVQ_IL_WIDE=1`, using branchless 32-VGPR virtual-warp-sequential `native_mmvq_il_wide16_kernel` to avoid double-reading the 398 MiB LM head at `T = 9..16` while gating `gfx1151` `Il*` dispatch strictly to packed `Q6_K` heads so `Q8_0` stays on full-speed `w32` across `T = 1..32`), lower-VGPR `gdn_state_replay_kernel<32>` (`kPrefG`), pre-launch RAM/mmap PLE gather, solo DFlash2 `B=8` unlock (`TALUS_DFLASH_MAX_DRAFTS=7`) plus burst-gated dynamic `B=16` solo drafting (`TALUS_DFLASH_BURST_B16=1`, `TALUS_DFLASH_BURST_THRESH=6`, templated `k_dfa_wmma_f16_part<16, 2>` / `k_dfa_wmma_merge_q8<16>`, `block_mask`-aware dynamic conv, `inj_graphs[1..=16]`, and 16-slot calibrated `Dflash2Policy`) with `BPREFILL` `dflash::prefill_from_pf` injection (skipping unused solo Hybrid MTP prefill at all prompt lengths), single-launch batched `qsa_block_topk` across batch rows, `SplitLds<13>` (`Q5_K`) and `SplitLds<14>` (`Q6_K`) multi-token LDS split expert decode/verify kernels alongside `IQ4_NL`/`IQ3_XXS`/`IQ3_S`/`Q4_K`/`Q4_0`, RDNA 3.5 FP16-WMMA chunked WY-transform GDN prefill (`TALUS_GDN_WMMA_CHUNK=1` default for `HV <= 40`, `gdn_chunk_prep_fast_kernel` + 16-wave 1-block/head `gdn_chunk_scan128_norm_wmma_kernel` with fused RMSNorm + SiLU(`z`)), zero-spill single-`R` K-quant (`Q4_K`/`Q5_K`/`Q6_K`) FP16-WMMA `BM=128` MoE prefill decoders (`moe_w16.cu`, `kMaxBatch=256`, `STRATA_PF_W16_MIN=1`, `BM=128` enabled from `mean >= 32` rows/expert for 2K prompts) + 2-block `kernel_hcdown_260` (`wmma_gemm.cu`) + coalesced `gr16_upmix_64x64_kernel` (`half == 0` FP32 write elision), `KQD256` fused WMMA MoE down-projection for `n_ff=512`, `gfx1151` `hipBLASLt 100500` tuned `q4_lite` GEMM rows (`hcd_exact`), high-occupancy small-`T` (`1 <= T <= 128`) 4-wave split-K WMMA prefill fast path (`TALUS_PF_SMALL_T=1`, `kernel_q8_small`, `kernel_bf16_small` with fused `hc_down + hc_inject`, and `kernel_bf16_narrow`), `float4` `k=8` combine, async background conversation parking (`TALUS_ASYNC_PARK=1`) with detached `KvPool` VRAM chunks, GPU-staged GDN snapshots, uninitialized `ConversationBuffer::resize_uninit`, and persistent 4-thread 16 MiB pinned staging (`conversation_copy.hpp`, `qwen4exp_p5.cpp`), solo short-tail fusion (`TALUS_SOLO_TAIL_FUSE=1`), single-pass solo and `BPREFILL` slot prefill with device-staged `D2D` in-pass checkpoint capture (`tk_qwen4exp_serve_slot_store_prebuilt_checkpoint`) and final-row LM head (`TALUS_PREFILL_FINAL_HEAD=1`, `Verifier::run_head_from_R`, `dflash::draft_solo_after_prefill`), DFlash2 5-layer FP16 KV ring snapshotting and restoration across conversation checkpoints and parked conversation snapshots (`tk_qwen4exp_dflash_kv_install`, `ConversationCheckpoint::dflash_kv`), clean Hybrid batch routing (`TALUS_HYBRID_BATCH_DFLASH_MAX_C=0` default keeping multi-slot batches on batched MTP without mid-wave drafter switching, opt-in `=2` for 2-slot batched DFlash2), and exact-prompt resend checkpoints (`TALUS_EXACT_RESEND=1`, `prompt_n=0` / `prompt_ms=0.0` via cached logits, `final_R`, and burst-shared `ExactEndCache` across solo and batch slots).
  - *Tokenizer & server dialect*: Adds the `qwen4` pre-tokenizer (`qwen35` regex with `ignore_merges = true`), Qwen4 effort-level mapping (`xhigh`/`high`/`low`/`off`, mapping `medium -> high` and `max -> xhigh`), `Detokenizer` preservation of Qwen4's `token_type == 3` structural tags (`<tool_call>`, `</tool_call>`, `<think>`, `</think>`, `<tool_response>`, `</tool_response>`), bounded recovery for hybrid `<function=NAME> ... {json}` tool calls, and `tool_calls[].id` / `tool_call_id` preservation across OpenAI, Anthropic, and Responses endpoints.
  - *Implementation status*: **End-to-end working and serving** (solo, `--batch`, `--batch-mtp`, native vision, tool calling, and XDNA2 NPU prefill/spec) on `UD-IQ4_XS` and the Unsloth GGUF quant family; manual GGUF prep and config are currently required (not yet wired into `talus setup` presets or formal `docs/RESULTS.md` release gates), and Strata `.strata` QAT packs are intentionally out of scope.
- **Native Vision ([docs/VISION-TOWER.md](docs/VISION-TOWER.md))**: Multimodal image support on OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) endpoints via `src/vision/` (`tk_vision`). Set `"vision": {"native": true, ...}` to run the in-engine HIP ViT tower over `@raw` binary frames with shared `VGEOM` geometry across both single-session and `--batch` serving in `talus-server` (or keep `"native": false` for the `strata-vision` subprocess path). On `gfx1151`, `VitGpu` avoids `k_widen16` FP32 roundtrips by consuming 16-bit GEMM outputs directly in fused epilogues, reuses pinned patch-matrix host buffers, writes directly into `hipHostMallocMapped` `VisionRowCache` / `UploadedPictures` buffers via `tk_vision_encode_dev` / `tk_vision_encode_raw_dev` without `hipDeviceSynchronize()` on drop, offloads batch-slot `@raw`/`@px` image decoding and ViT execution onto an async worker with a periodic-yielding HIP stream (`STRATA_VIT_YIELD_LAYERS=4` default; optional `STRATA_VIT_LOW_PRIO=1` and `STRATA_VIT_HIPBLASLT` build support) so active decode slots keep stepping without starving back-to-back vision batches, and—when `TALUS_NPU_DIR` is enabled and `TALUS_NPU_VISION=1` is opted in—offloads ViT dense projections (`attn_qkv`, `attn_out`, `ffn_up`, `ffn_down`) onto the XDNA2 NPU (`talus_npu_vit_aie2p.xclbin` under `PrefillNpu`) via `g_vit_npu_ops` without preempting active LLM prefill (default `0` keeps ViT on faster, higher-precision FP16 GPU). Each request's tower cost is accounted end to end: the engine speaks a `VMS <slot|‑1> <ms>` protocol line at intake and the server surfaces it as `usage.timings.vision_ms` alongside `prompt_ms`/`decode_ms`, with `TALUS_FN_VISION_MS=1` tracing every encode to the engine's stderr.
- **XDNA2 NPU Acceleration ([docs/NPU.md](docs/NPU.md))**: Opt-in (`TALUS_NPU_DIR=./tools/npu`) hybrid GPU+NPU prefill and small-batch speculative/verify offload for `Qwen3.8-Flash-Next` (`qwen4exp`), `Qwen3.8-27B` / Qwen3.5-3.6 (`qwen35`), and `GLM-5.3-Flash` (`glm`) via `dlopen` on `libxrt_coreutil.so.2` (no build-time XRT/AIE dependency) and zero-copy `hipHostMallocMapped` + `AMDXDNA_BO_SHARE` buffers. Includes 32 LLM CUs in `talus_npu_aie2p.xclbin` (`64..4096x2560x1024`, `128..4096x2560x1280` `n_tile=80` for zero-waste packed `shexp` and hot MoE `gate+up`, `256..4096x640x2560` `n_tile=80` for `ffn_down_shexp` and hot MoE `down`, `512..4096x6144x1024` for `TALUS_NPU_OUT_SLICES`, and `64`/`512..4096x{5120,2048}x1024`) plus 10 ViT CUs in `talus_npu_vit_aie2p.xclbin` (`256..4096x{1152,4352}x1024`), LDS-packed coalesced `uint4` staging/weight encoders (`npu_stage.cu` with `talus_npu_encode_activations_f16_indexed` and `tile_n`-parameterized `_tn` variants), multi-kernel `NpuContext` Rust bindings (`rust/crates/talus-kernels/src/npu.rs`), shared `NpuPrefill` offload (`rust/crates/talus-model/src/npu_prefill.rs`), `TALUS_NPU_HW_WAIT=1` hardware `hipStreamWaitValue32` synchronization, cross-`Call` pipelining in `NpuGemm::WorkerLoop()`, duplicate `bo_sync(TO_DEVICE)` elision on `reuse_a` submits, single shared LLM XRT `hw_context` across C++ and Rust (`tk_qwen4exp_p4_npu_has_small_kernel`) plus lazy ViT `hw_context` (`g_vit_npu_ops`), GPU-tail hybrid dispatch (`TALUS_NPU_MIN_T=512` default, clamped `>= 64`), verified NPU-split `f16` shapes plus `n < ldy` fallback in `hipBLASLt 100500` tuning, two-phase activation reuse across GDN `attn_qkv` + `attn_gate` (`z`) with fused `gdn_out_norm_npu_kernel`, QSA `attn_q`, zero-waste `N=1280` MoE shared experts (`ffn_gate_shexp` + `ffn_up_shexp`, `TALUS_NPU_SHEXP_N1280=1`) with opt-in overlapped `K=640` `ffn_down_shexp` (`TALUS_NPU_SHEXP_DOWN=1`, default `0`), opt-in LRU-bounded (`TALUS_NPU_WEIGHT_CACHE_MIB=2048`) hot routed MoE expert NPU offload (`TALUS_NPU_HOT_MOE=1`, default `0`), opt-in ViT projection offload (`TALUS_NPU_VISION=1`, default `0`), `qwen35` and `glm` NPU prefill, explicit small-`M` (`1..=512`) projection offload (`TALUS_NPU_SPEC=1`, `TALUS_NPU_VERIFY_SPEC=0`, `TALUS_NPU_DFLASH=1`), `TALUS_NPU_SPEC_MIN_T=2` default — a gate of `8` was A/B'd against the canonical-form batch windows on the `qwen4-35b` workloads and measured slower there, its windows averaging under a full eight-row base), per-bucket slice auto-tuning, and an idle-gated keepalive.
- **Batching & Performance**: Full `talus-server` batch-slot router (`BGEN`/`BGENI`/`BDONE`, prefix-aware slot picking, group economics), zero-copy slot-resident prefill (`BPREFILL`) with SJF preemption, async direct slot state copy and continuous prefill lookahead, concurrent GPU `batch_step()` decode overlapped with prefill on a high-priority HIP verify stream via a persistent `OverlapWorker` across `slot_prefill_step`, `BPREFILL`, and `read_part` — handing the GPU over at token-adaptive prefill yield points (`TALUS_PREFILL_YIELD_TOKENS`, fixed-K override `TALUS_PREFILL_YIELD_LAYERS`) placed with the layer's mixer Q-projection still submitted to the NPU, plus chunk-boundary yields (`tk_qwen4exp_p2_chunk_yield`, granting a decode window after `cs` drain and unparking `OverlapWorker` during CPU-side PLE gather / chunk setup until layer 0 re-engages) so decode windows overlap NPU and CPU work — `--adaptive-decode-share`, solo-to-batch (`parallel_solo`) and mid-read (`BYIELD`) hand-overs, persistent PLE-gather and expert-issuer worker threads plus cached expert-stream templates in `qwen4exp::prefill`, adaptive `--batch-mtp` draft depth (`TALUS_BATCH_MAX_T` widened up to `kVerifyMaxT=32` rows across `KvQ4BatchSlots`/`KvQ8BatchSlots`/`QsaAttnBatchSlots`/`GdnConvBatchSlots`, `slot_row_cap`/`draft_cap` scaling across active slots, `TALUS_BATCH_PAD_BUCKET=1` default per-slot row bucketing to avoid combinatorial HIP graph captures, short text `BPREFILL` window routing and multi-slot short-tail admission fusion (`tk_qwen4exp_serve_slot_prefill_finish_batch`), HTTP-layer `gen_in_flight` burst tracking in `talus-server` (bypassing `go_solo_first` handover churn on simultaneous arrivals) and shared-prefix slot reuse (`pick_slot_index_with_imgs`), batched multi-slot GDN/QSA commit (`Verifier::capture_commit_batch`), `BDONE` draft-counter reporting, continuation-leg `cache_prompt` preservation in `talus-server` plus `TALUS_SOLO_FIRST_MAX_TOKENS` config-env fallback and `1 ms` `lock_proc` polling, and `STRATA_Q8_PACKED` in `MtpDrafter`) and batched multi-slot MTP drafting (`MtpDrafter::draft_slots_batch` and Rust `qwen4exp-p4` `RustMtp::draft_slots_batch` parity) reading shared draft weights once per window, all on canonical-form batch windows (`batch_window_canonicalize` sorts each window's slot groups by slot ID and `slot_row_cap` hands its remainder depths out by slot-ID rank, so every scheduler rotation of an active set reuses one set of captured `exec_bm_`/`commit_bm_` and drafter graphs instead of capturing a fresh pair mid-decode), solo MTP HIP stream priority on `gfx1151`, multi-slot batch kernel fusion (`gdn_conv_l2_batch_slots`, `gdn_step_norm_batch_slots` with `STRATA_QFUSE` support across slot groups, `kv_append_q8_batch_slots`, and hybrid `--kv k8v4` `kv_append_q8_k_batch_slots` + `kv_append_q4_v_batch_slots` with full Rust `qwen4exp-p3` `WindowRecorder` `batch_rec` parity, `k8v4` `format=3` ring snapshot support, and `k8v4` `STRATA_HIP_WMMA=1` matrix-core prompt attention on `gfx11`), async `commit_slot_prefixes` + `STRATA_QFUSE_HC` (`gfx1151`) + `STRATA_VERIFY_QDEDUP` alongside `STRATA_SH_STREAM=1`, HIP wave32 interleaved multi-column MMVQ (`STRATA_MMVQ_IL_HIP=1` default on `gfx1151`, `=0` opts out), `gfx1151` decode/MoE kernel optimizations (`iq_kernels.cu` `v_perm_b32` 16-entry LUT + `STRATA_EXPERT_V2K` & mode-8 fused LDS gate/up defaults across IQ4_XS/IQ4_NL/IQ3_S/IQ2_XS, `moe_fused_iq.cu` Clang 23/24 `NW_LB=8` VGPR cap + single-barrier `nw_barrier()`, `Q6KTraits` register scale hoisting, and zero-spill `gr_down_v3_kernel` in `fused_gr.cu` on wave32 HIP), QSA sparse decode attention optimization (`attn_chunk_kernel_pre75` wave32 DPP register reductions + batched 4-cell V loads on `gfx11`, per-slot grouped QSA calls in `batch_rec_`, single-launch-pair multi-slot drafter windows in `qsa_decode_attn_batch_slots`, and opt-in `STRATA_QSA_SHARED=1` `qsa_decode_attn_shared` union-deduped multi-query K/V sharing, kept `0` by default), adaptive `TALUS_COPY_VERIFY` (`adaptive_copy_window_cap`, `TALUS_COPY_ADAPT=1` default), `STRATA_PF_HCDOWN_4K=1` default on `gfx1151` (`4096`-token WMMA HC-down threshold; `=0` restores `16384`), conversation-cache pullback elision (`slot_supersedes_live` skipping redundant `park_current()`) plus glibc `malloc_trim(0)` on cache eviction/clear/supersede, and `qwen35` selective `W4A4` (`TALUS_Q27_W4I=selective`, `TALUS_Q27_W4I_SKIP` exclusion filter, and `talus_pf_w4_act_group` / `talus_pf_w4_pack_swiglu` C ABI for `TALUS_PF_W4A4_AG=64`). Ported from upstream Strata: the QSA prompt attention's WMMA pipeline allocates its K and V partials at the trimmed row count instead of the pipeline's 16, so the idle softmax rows retire as a whole wave and the block carries a quarter less LDS, with `STRATA_PA_TRIM=0` back to the full allocation; `STRATA_PA_RPF=1` hoists each tile's K and V page-table reads over the block loop (off by default); the fused `rms_rope_rows` kernel replaces the `rms_rows` + `rope` pairs on the prompt path's K, Q, indexer-Q and drafter-K chains with one launch that reads an image row and writes the normed, roped row, killed by `STRATA_QSA_FUSE_NR=0`, and it carries upstream's FMA-order fix (an `asm volatile` on the norm sum and its reciprocal) that stops the compiler reassociating the two and miscompiling the fused form against `native_rope` - the bug the fork already documented on the decode side; `gr_upmix` and `gr16_upmix` run 16 waves per block instead of 8, bit-identical output; and `STRATA_PF_DM16=1` (opt-in; it left the `gfx1151` defaults after a same-engine battery saw no combine-phase gain) stores the w16 expert kernels' down rows to memory as FP16 and combines them with `moe_combine16` in the same fmaf order as the FP32 form, with the Rust prompt path consuming the FP16 rows (`moe_combine16` instead of `moe_combine`, the `moe_write_norm_rs` fold staying FP32) only when the expert kernels report they wrote them.
- **Bug Fixes & Linux `gfx11` Stability**: Reserves `CTX_SLACK` (`8` tokens) and validates `max_tokens` before starting SSE streams (preventing mid-stream HTTP 200 failures); fixes `Verifier` `max_t` sizing when `--batch-mtp` is combined with copy-widened `--spec` windows (preventing `verify: window size out of range` on solo requests); fixes `BSlot::draft` wide-copy overflow and `slot_mtp_t` sizing; fixes the `ConvPinnedStage` double-buffer DMA race across back-to-back `do_sync=false` H2D/D2H transfers during conversation-cache and checkpoint restores (`conversation_copy.hpp`); fixes `--batch-mtp` capture overruns (`mtp_t = kVerifyMaxT` and `MtpDrafter::xq_` sized for `T <= 32`), solo-to-batch `BGEN` handoff `last_out_tok`/`final_R` forwarding under `TALUS_FN_P4=1`, and cross-restart / solo-vs-batch greedy bitwise `T`-invariance (HIP contraction barriers in `fused_gr.cu` `tsum` and `native_moe.cu` `combine_k_vec4_zadd`, shape-invariant small-`T` WMMA prefill, fixed `K_SHAPE` `DraftPolicy` costs, and `mmvq_il_parity --t-invariance`); fixes `BGENI @raw` binary frame parsing and `TALUS_FN_VISION_MS=0` parsing; isolates `BPREFILL` from stale `STOP` state; preserves `cache_n`/`prompt_n`/`prompt_ms` across handover legs; fixes `BYIELD` delivery, queue-jumping, and slot-claim leaks alongside starvation diagnostics; preserves NaNs across `f32 -> bf16` rounding in PLE and prefill, matches HIP `native_qsa_rms_norm_rope` FMA order to `native_rope`, fixes `ple_direct_rows_per_s` buffer sizing, orders flag-B raises behind `copy_` (`raise_flag_b_ordered`) with `STRATA_VERIFY_TIMEOUT_S` + 1-shot HIP republish grace, and guards Linux `gfx11` iGPUs against KFD evictions (skipping `MADV_HUGEPAGE` on registered HIP arenas, setting `MPOL_LOCAL` under `numa_balancing`, dropping model shard page cache after load via `posix_fadvise`, and inspecting `/sys/class/kfd/kfd` in `talus-server` on `gfx1151` to budget `GPU_MAX_HW_QUEUES=2` within the 8-queue hardware limit); and eliminates premature `finish_reason: "stop"` drops in coding-agent loops:
- **Decode & Verify Speedup (`gfx1151`)**: Ports the upstream Strata RDNA3 Wave-2 fast-decode kernels (`rdna_gr.cu`'s hyper-connection read + `rdna_mmvq.cu`'s K-quant GEMVs for Q4_K / Q5_K / Q6_K / IQ4_XS and the T=8..16 INT8 WMMA verify GEMM, with their mandatory fixes: barrier-word `cudaMalloc`-before-graph-capture, split-K scratch ordering, and the HC-read geometry check). Opt-in on the fork via `STRATA_HIP_FAST_DEC=1` (master switch; `STRATA_GR_RDNA`, `STRATA_RDNA_Q6K`, `STRATA_RDNA_KQ_ALL` and `STRATA_RDNA_Q80_WMMA` opt one or the other back in; `STRATA_RDNA_UNSLOTH` stays off — the two upstream unsloth host dispatchers it gates live in unported files). The claimed shapes are the slice-based `Q6_K` / `IQ4_XS` / `IQ2_XXS` GEMMs across 1..32 columns (`Q4_K`/`Q5_K` stay on `w32` unless `STRATA_RDNA_KQ_ALL=1`), while the `Q8_0` WMMA verify kernel (`ncols = 8..16`, `n_out >= 1024`) is opt-in via `STRATA_RDNA_Q80_WMMA=1` so default `Q8_0` stays bitwise `T`-invariant on `w32` across `T = 1..32`. `rdna_gr_check` runs a once-per-card HC read parity check at startup and demotes any card whose rdna read disagrees with the plain read beyond the ulp scale. Also on by default for every qwen4exp shape: the w32 GEMV tsum epilogue twins for 2..8 columns (`TALUS_MMVQ_W32_TS`, bitwise by construction) — kill switch documented in docs/MODELS.md.
  - *Tool-call & streaming parser rescue*: Follows `<tool_call>` opened inside unclosed reasoning (`ReasoningCall`, guarded by `CodeSpans` and returning to `Reasoning` upon completion), dispatches EOS-truncated XML/GLM/zero-argument calls via `parse_truncated_tool_call` on natural stops so clients receive `finish_reason: "tool_calls"` / `stop_reason: "tool_use"` (keeping `length`/`pool` cuts as text), removes the conflicting call-body `StopMatcher`, and marks literal `<tool_call>`/`</tool_call>`/`<tool_response>`/`</tool_response>` tags in the fallback `render_chat_prompt` path while preserving wrapped user tool results (`#2026`).
  - *Thinking-boundary & code-span repair (`#1053`, `#1178`, `#1814`, `#1886`)*: Drives `</think>` transitions by token identity (`end_thinking()`, with a streaming `CodeSpans`/quote fallback and `<think>`-gated assistant history splitting), records `stop_token_id` across solo and batch engine paths, and runs a bounded multi-pass continuation loop accumulating `all_gen_tokens` across passes. Plain unclosed thoughts fall back to `REASONING_CLOSE` (`\n</think>\n\n`, without re-injecting EOS); with `"think_repair": true` and `"tool_call_recovery_tight": true` (enabled in the Qwen3.8 and MiMo agent configs), special `</think>` tokens or EOS inside reasoning code spans swap to plain BPE text with thinking kept open. Reports `ended_inside_thinking` and `thinking_continuations` across `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/metrics`, and Prometheus (`strata:totals_*_total`).
  - *Connection-counter leak & engine-silence deadline (`talus-server`)*: Fixes the `open_connections` counter leaking when the engine hangs or goes silent mid-generation — the connection thread hung forever in `generate_on`'s `TimedOut -> continue` loop (no deadline; `cancel` only sends STOP; `supervise()` detects crashes, never hangs), each holding its `ConnSlot`, sticking the counter at the cap and making later requests fail with `too many open connections (max 64)` even though the OS shows ~0 sockets. Ports `serve/server.py`'s dynamic per-request silence deadline into `generate_on`: `allow_s` scales with prompt size before the first line and resets to the observed pace on every prompt-read and output line, so a slow-but-working generation is never false-killed; past `allow_s` of silence the request fails as `EngineDied`, the handler returns, and the slot is released. `/health` now reports `open_connections` so counter stickage is observable.
  - *Non-finite logits 1-shot retry & NPU SwiGLU FP16 saturation (`#879`)*: Ports `serve/server.py`'s 1-shot retry into `StdioSubprocessEngine::generate_with_logprobs` when the engine reports `nonfinite` (`DONE`/`BPDONE`/`BDONE nonfinite`) before emitting any token — once the engine arms `nan_flush` to drop cached KV/recurrent state and re-read from token 0, `talus-server` retries once transparently instead of failing the client with HTTP 503 / SSE `server_error` (while still returning the error if any token was already emitted or if the retry also encounters non-finite logits). On the XDNA2 NPU prefill path, `NpuSwigluKernel` and `NpuSwigluPackedKernel` (`src/npu/npu_stage.cu`) also saturate `Silu(gate) * up` to FP16 range (`±65504`, preserving NaNs, matching GPU `hf_sat`) so massive-activation tokens cannot overflow to `±inf` and poison downstream GEMMs.
- **Shared KV Pool (`--kv-pool-tokens`) & Bounded Memory Co-Tenancy**: Ported the Strata PR #1614 shared token KV pool to the HIP engine (`--kv-pool-tokens`) and extended it with a zero-copy pure-VRAM oversubscription pool when `--kv-resident` streaming is off. Across `--batch`/`--slots` and the main session, all lanes share one hard-capped pool of `--kv-pool-tokens` cells directly in GPU VRAM via per-lane `page_table` chunk mapping (allocated up front by default, or mapped and unmapped on demand via HIP `VmmRange` when combined with `--kv-grow`, keeping a bounded warm hysteresis cache of `TALUS_KV_GROW_RETAIN_CHUNKS=16` chunks flushed on `--kv-idle-evict` or allocation pressure); with `--kv-resident` streaming enabled, it uses the pinned host-RAM streaming pool. Paired with the hard-capped `--conversation-cache-mib` host cache (enforcing LRU eviction via `ConversationCache::make_room` plus physical-RAM admission via `conversation_memory_admit`) and async background parking (`TALUS_ASYNC_PARK=1`, detaching `KvPool` chunks via `steal_chunks`/`return_chunks` and staging GDN state on a pre-warmed worker thread), total VRAM and host RAM stay bounded at a predictable ceiling on shared Strix Halo workstations running co-resident workloads.
- **KV Cache Tradeoff (`--kv int8` vs `--kv k8v4`)**: Keep `--kv int8` when maximizing peak prefill throughput; switch to `--kv k8v4` (INT8 K + Walsh-Hadamard-rotated `Q4_0` V, with batched slot append and `format=3` ring snapshots) when you want a smaller KV pool VRAM footprint (or larger `--kv-pool-tokens` capacity in the same memory budget) without giving up matrix-core prompt speed—`STRATA_HIP_WMMA=1` (`prompt_attn_wmma_pipe_kernel<..., K8V4=true>`) now runs `k8v4` QSA prompt attention directly on `gfx11` matrix cores, matching `--kv int8` prefill and overlap ITL closely while preserving long-context needle recall.

## CPU, Sync & Tokenizer Optimizations

- **Blocking GPU Synchronization & Wait Backoff**: Configures `hipDeviceScheduleBlockingSync` at startup (`generate.cpp` and `talus-hip::Device::new`) and uses `hipEventBlockingSync | hipEventDisableTiming` events (`commit_done_`, `ev_done_`, `ev_commit_`, `Event::blocking`) so stream/commit waits block in the kernel instead of pinning a host core at full spin (`TALUS_HIP_SPIN=1` or `STRATA_HIP_SPIN=1` restores spin). Host doorbell polls (`Verifier`, `adapt_gate_wait`), MTP step loops (`draft`, `draft_slots_batch`), and `prefill.rs`'s `IssuerShared` ring coordination use short-spin plus sleep/condvar backoff instead of unbounded `_mm_pause` or `yield_now` loops.
- **Smart Host Affinity & Automatic `--aux-cpus`**: Defers host-core pinning in `SessionLoopScratch` until residency is resolved so fully VRAM-resident configs leave the main thread unpinned (avoiding a core-0 pile-up for spawned worker threads). When CPU experts are active and host pinning is needed, `aux_cpus` enables `auto` placement automatically unless explicitly configured.
- **Overlapped Batch Decode, PLE & MTP**: Moves `Verifier::run_slot_rows` PLE gathering after `cudaGraphLaunch` to overlap SSD reads and row decoding with layer 0, matches `PleTable::gather_batch` prefetch slots regardless of slot rotation order (with partial prefetch hit support), overlaps `prefetch_ple_i` with `step_gs` execution in `draft_slots_batch`, and runs `BT`/`BDONE` emission, slot history updates, KV pool releases, and `stdout` flushing on a persistent `aux_cpus`-pinned `PostEmitWorker` alongside `commit_slot_prefixes` and batch MTP drafting.
- **Parallel Prefill PLE Hashing & Direct-IO Decoding**: Parallelizes `ngram_rows_one` / `ngram_rows` hashing across disjoint token ranges in `qwen4exp::prefill` and `src/prefill/prefill.cpp`, parallelizes `PleTable::gather_batch` row decoding (`ple_reader.rs` and `src/kernels/ngram.cpp`), and pre-sizes `PleReader::issue` hash/job buffers with `sort_unstable_by_key`.
- **Zero-Allocation Parallel BPE & Segment Caching (`talus-text`, `talus-server`)**: Replaces per-merge `String` allocations in `Tokenizer::bpe` and `bpe_heap` with packed `"a\0b"` lookups and byte-span merges, streams single-stage pre-tokenization in `encode_chunk_raw`, shards `BpeCache` across 32 locks, adds a 16-shard 64 MiB `SegmentCache` for repeated conversation turns, parallelizes uncached plain blocks via `split_safe_subchunks` + `std::thread::scope`, skips unnecessary `mark_think_literals` clones via `has_think_literals`, parallelizes `to_serde_value` on large message arrays, and caches `unmark_think_literals` Aho-Corasick automata.

# Talus

Talus runs large open-weight language models on one AMD Strix Halo machine (Ryzen AI Max+ 395 with the Radeon 8060S,
gfx1151) with 128 GB of unified memory. It is a Rust host over a library of HIP kernels tuned for that GPU, and it
serves each model through an OpenAI-compatible HTTP API.

## How fast is it?

The current release is **v0.1.9**: two-box mode with the prompt cache gives the right replies again, `--chunk` above
512 no longer faults at start-up, and Laguna-S-2.1 processes long prompts faster
([release notes](https://github.com/nsbradley88/talus-public/releases)). Greedy output is unchanged on all five models.

Tokens per second for Talus v0.1.9 (its release candidate 1) on a Ryzen AI Max+ 395 desktop (GMKtec
EVO-X2, 128 GB, about 120 W sustained, all 16 CPU cores online), end to end through the HTTP server, each model in its shipped configuration.
`chat` is the sampled chat mix, `code` the coding-prompt mix, `edit` the code-editing mix, `pp2k` / `pp32k` prompt
processing and `tg32k` generation at about 2K / 32K tokens of context. In brackets: the change from v0.1.8, measured
in the same session on the same desktop. Before each timed run, every weight file was read in
full and checked against its pinned SHA-256.

| Model | chat | code | edit | pp2k | pp32k | tg32k |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | 51.2 (0.0 %) | 66.2 (0.0 %) | 133.2 (0.0 %) | 598 | 554 (+1.3 %) | 38.6 (0.0 %) |
| Qwen3.8-Flash-Next | 62.4 (−1.0 %) | 73.6 (0.0 %) | 162.2 (−0.4 %) | 1,323 | 1,738 (+0.1 %) | 65.5 (0.0 %) |
| GLM-5.3-Flash | 33.4 (+1.5 %) | 34.8 (−0.3 %) | 35.5 (−0.3 %) | 577 | 584 (+0.3 %) | 35.0 (0.0 %) |
| MiMo-V2.6-Flash | 40.8 (+0.2 %) | 49.8 (0.0 %) | 65.1 (0.0 %) | 736 | 662 (0.0 %) | 42.8 (0.0 %) |
| Laguna-S-2.1 | 43.6 (−0.9 %) | 54.6 (0.0 %) | 123.8 (−0.1 %) | 1,160 | 1,034 (+2.8 %) | 36.8 (−0.3 %) |

The quality gates (long-context recall, an agentic smoke test on five coding tasks, logit rows against a frozen set,
greedy output with drafts on and off, a 45-minute soak test) ran on both machines: the soaks on the desktop, the others
mostly on our 70 W laptop (HP ZBook Ultra G1a); [docs/RESULTS.md](docs/RESULTS.md) says where each ran. The two
machines have the same chip but different power limits, so their figures are not comparable with each other.

How much the 27B's shipped 4-bit weights give up against the full BF16 weights. Speeds: v0.1.2 on the same desktop
(not re-measured since). KL and top-1 against Talus's BF16; the `UD-IQ4_XS` row is the shipped default, with the 4-bit
prompt weights on (measured on the laptop with a v0.1.6 build, same text and BF16 reference):

| Weights | Size | KL code | top-1 code | code | pp32k | tg32k, no speculation |
|---|---|---|---|---|---|---|
| BF16 (reference, opt-in) | 54.7 GB | reference | reference | 19.4 | 506 | 4.0 |
| `UD-Q4_K_XL` (option) | 17.6 GB | 0.0357 | 95.8 % | 57.4 | 487 | 11.3 |
| `UD-IQ4_XS` (shipped default) | 14.3 GB (+2.2 GB W4A4 prompt sidecar) | 0.1187 | 92.2 % | 67.8 | 546 | 13.2 |

Lower KL and higher top-1 = closer to BF16. With the exact int8 prompt path (`TALUS_Q27_W4I=0`, slower prompts)
`UD-IQ4_XS` measures KL 0.0815 on code. `code` is served with speculative decoding as above; `tg32k` here is plain
decode without it. Details, wiki text and all speed cells:
[docs/RESULTS.md](docs/RESULTS.md#qwen38-27b-our-4-bit-weights-against-bf16).

Against other engines on the same desktop, with the published v0.1.3 tarball (2026-11-03/04, one engine at a time,
the same HTTP client and prompts; package power about 117-120 W for every engine):

| Model | Engine | code | edit | pp32k | tg32k |
|---|---|---|---|---|---|
| Qwen3.8-27B | **Talus v0.1.3** | 66.7 | 123 | 542 | 37.2 |
| | **Talus v0.1.3** on `UD-Q4_K_XL` (the file gufo and tubo use) | 57.5 | 101 | 481 | 36.3 |
| | llama.cpp (our patched build) | 45.5 | 69.2 ¹ | 329 | 32.8 |
| | gufo (`82c62b4`, `UD-Q4_K_XL`) | 48.9 | 72.5 | 572 | 30.2 |
| | tubo (`2a258b9`, `UD-Q4_K_XL`) | 53.0 | 58.6 | 576 | 32.7 |
| Qwen3.8-Flash-Next | **Talus v0.1.3** | 74.2 | 144 | 1,475 | 66.8 |
| | gufo (`82c62b4`, `UD-Q4_K_XL`) | 65.6 | 105 | 1,710 | 55.1 |
| GLM-5.3-Flash | **Talus v0.1.3** | 34.5 | 36.5 | 564 | 36.5 |
| | llama.cpp (our patched build) | 31.6 | 31.6 | 265 | 28.8 |
| MiMo-V2.6-Flash | **Talus v0.1.3** | 49.2 | 64.4 | 661 | 42.6 |
| | llama.cpp (our patched build) | 43.0 | 53.0 | 341 | 36.0 |
| Laguna-S-2.1 | **Talus v0.1.3** | 54.6 | 122 | 1,003 | 35.0 |
| | llama.cpp (our patched build) | 47.9 | 89.9 | 621 | 33.6 |

¹ Host-specific, cause unknown: the same llama.cpp build and settings give 82.4 on our laptop.

Prompt processing is where Talus v0.1.3 trailed: gufo and tubo prefill the 27B's `UD-Q4_K_XL` file faster, and gufo
prefilled Flash-Next 16 % faster at 32K (47 % at 2K). Those gaps are
v0.1.3's: Talus's Flash-Next prompt processing was faster in each of v0.1.4 to v0.1.6, and in v0.1.7 to v0.1.9 its change is
within noise (v0.1.9 against v0.1.8 is in the first table above), which narrows them. The other engines have not been re-measured, so this table still shows v0.1.3.

Full tables (edit, 2K cells, time to first token, memory, the v0.1.2 figures from the same session, quality gates):
[docs/RESULTS.md](docs/RESULTS.md). Every figure there names its machine and build. A model whose release run has not
passed shows "pending". The llama.cpp rows are our own patched build ("halo4"), not stock llama.cpp; gufo and tubo
cannot load our `UD-IQ4_XS` files, so they ran their documented `UD-Q4_K_XL` files. Conditions for every engine:
[docs/RESULTS.md](docs/RESULTS.md#reference-engine-conditions-desktop-comparison). How everything is measured:
[docs/METHODOLOGY.md](docs/METHODOLOGY.md).

Talus is a fork of [Strata](https://github.com/Niko1221/Strata) (MIT). Strata runs Qwen3.8-Flash-Next on consumer
GPUs. Talus keeps Strata's kernels, ports the host and the server to Rust, and adds four more models and kernels tuned
for Strix Halo.

In geology, talus is the slope of broken rock that collects at the foot of strata.

## Supported hardware

| | |
|---|---|
| GPU | AMD Radeon 8060S (gfx1151) in the Ryzen AI Max+ 395 (Strix Halo) |
| Memory | 128 GB unified memory. Each model needs most of it, and GLM-5.3-Flash and MiMo-V2.6-Flash need the GPU memory pool raised with a kernel parameter: [System setup](docs/MODELS.md#system-setup). |
| OS | Linux with a ROCm SDK (see [Build](#build)) |

We develop and measure on two machines with the same chip and 128 GB: an HP ZBook Ultra G1a laptop, whose firmware
limits the APU to 70 W, and a GMKtec EVO-X2 desktop, which holds about 120 W. The speed figures come from the
desktop and most quality gates from the laptop; every figure in [docs/RESULTS.md](docs/RESULTS.md) names its machine.
Other Strix Halo machines may allow other power limits; we have not measured them.

The kernel library has per-architecture tables keyed by GPU target. Only gfx1151 is tuned. The code also knows
gfx1201 (Radeon AI PRO R9700), so that card can be added by filling in its tables; it is not supported yet.
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how.

## Supported models

One model runs at a time; the machine serves nothing else.

| Model | Type | Weights we run | Speculative decoding |
|---|---|---|---|
| Qwen3.8-27B | dense | Unsloth UD-IQ4_XS | MTP head + DFlash2 drafter, switched by context depth; n-gram drafts; 64K draft vocabulary |
| Qwen3.8-Flash-Next | MoE | Unsloth UD-IQ4_XS | MTP head with a window, plus a suffix drafter |
| GLM-5.3-Flash | MoE, MLA attention | our mixed 4-bit quant ("a4e3s") | built-in NextN MTP layer, 64K draft vocabulary |
| MiMo-V2.6-Flash | MoE | 4-bit mixed quant ("MOPD-a4-x") | DFlash drafter (Q8_0), 64K draft vocabulary |
| Laguna-S-2.1 | MoE, sliding-window attention | 4-bit quant ("Q4-lean") | DFlash drafter (Q8_0) + prompt lookup |
| Gemma-4-26B-A4B | MoE, sliding-window attention | 4-bit quant ("UD-Q4_K_XL") | none in v1 (Next-N drafter staged) |

Files, defaults, switches and memory per model: [docs/MODELS.md](docs/MODELS.md).

## Quick start

### Easy install

On a Strix Halo machine, one command installs everything into your home directory and walks you through choosing
and downloading a model:

```bash
curl -fsSL https://raw.githubusercontent.com/nsbradley88/talus-public/main/install.sh | bash
```

It checks the machine, installs the ROCm SDK and the latest release's prebuilt programs (it checks their SHA-256 and needs no
compiler, only git, curl and Python 3), and starts `talus setup`: pick models (Qwen3.8-27B is suggested for a first install), download them
(resumable, checksum-verified), and, for GLM-5.3-Flash and MiMo-V2.6-Flash, set the kernel parameters they need
(it shows the change and asks; it never reboots). Afterwards `talus doctor` checks and repairs the install,
`talus update` updates it, and `talus-tui` is the dashboard. Details: [docs/INSTALL-GUIDED.md](docs/INSTALL-GUIDED.md).

Each [release](https://github.com/nsbradley88/talus-public/releases) has `talus-<tag>-linux-x86_64-gfx1151.tar.gz` with its
`.sha256`, a build manifest and `SHA256SUMS`; `TALUS_RELEASE=<tag>` installs a particular one. To compile instead (about 40
minutes; the installer then also installs a compiler, CMake, Ninja and Rust, asking before it uses `sudo`):

```bash
curl -fsSL https://raw.githubusercontent.com/nsbradley88/talus-public/main/install.sh | bash -s -- --from-source
```

If a machine has no prebuilt programs, the installer says so and compiles.

With `--yes` (no questions) the user service is installed only when you add `--service`; interactive installs still
offer it. The release notes show how to unpack the tarball by hand; [scripts/release/README.md](scripts/release/README.md)
describes its layout and how it is built.

The manual steps follow.

### Build

You need a ROCm SDK with a clang that targets gfx1151, CMake 3.24 or newer, Ninja, and Rust (the toolchain version is
pinned in `rust/rust-toolchain.toml`; `rustup` picks it up).

```bash
# 1. The kernel library (libtalus_kernels.so) into build/
ROCM_SDK=/path/to/rocm ./build.sh

# 2. The Rust host (talus-cli, talus-server, talus-tui); rust/.cargo/config.toml defaults to -C target-cpu=native
cd rust && cargo build --release && cd ..

# 3. Put the kernel library next to the binary (the host loads it from there)
cp build/libtalus_kernels.so rust/target/release/
```

`ROCM_SDK` is the root of the ROCm install (it has `bin/`, `lib/` and `lib/llvm/`). A TheRock wheel's
`_rocm_sdk_devel` directory works too. At run time, put `$ROCM_SDK/lib` on the library path (the server config's
`lib_dirs` does this for you). Instead of copying the library you can set `TALUS_KERNELS_LIB=/path/to/libtalus_kernels.so`.

The Rust workspace builds and tests without a GPU or ROCm: `cd rust && cargo test --workspace`.

The release was built and measured with ROCm SDK 10.2.0a20261014.

### Get a model

Download the GGUF files listed for the model in [docs/MODELS.md](docs/MODELS.md), with its drafter and draft
vocabulary. The server reads the tokenizer and the chat template straight from the model's GGUF (the run config's
`tokenizer` is the GGUF's path; no separate tokenizer files are needed). Qwen3.8-Flash-Next is the exception: its
`tokenizer` is the `tokenizer` folder inside its pack. `talus setup` writes these paths for you.

### Serve

`talus-server` reads a run config: the engine binary and its arguments and environment, the tokenizer (the model's
GGUF), stop tokens and default sampling. An example for Qwen3.8-27B:

```json
{
  "exe": "rust/target/release/talus-cli",
  "args": ["--model", "/models/Qwen3.8-27B-UD-IQ4_XS.gguf",
           "--mtp-gguf", "/models/MTP/mtp-Qwen3.8-27B-Q4_0.gguf", "--mtp", "5",
           "--spec-draft-vocab", "/models/MTP/qwen-dv-65536.bin", "--ngram", "24",
           "--dflash-gguf", "/models/DFlash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"],
  "tokenizer": "/models/Qwen3.8-27B-UD-IQ4_XS.gguf",
  "model_name": "qwen3.8-27b",
  "stop_tokens": ["<|im_end|>"],
  "sampling": {"temperature": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.05},
  "env": {},
  "lib_dirs": ["/path/to/rocm/lib", "/path/to/rocm/lib/llvm/lib", "/path/to/rocm/lib/rocm_sysdeps/lib"]
}
```

```bash
TALUS_API_KEY=<choose-a-key> rust/target/release/talus-server --config qwen27b.json --host 0.0.0.0 --port 8000
```

Set `TALUS_API_KEY` (or pass `--api-key`) whenever the server listens beyond this machine; clients send it as
`Authorization: Bearer <key>` or `x-api-key`.

With the prebuilt programs of a release tarball instead of a source build, use the tarball's `bin/talus-cli` as
`exe` and start `bin/talus-server`; the kernel library and the hipBLASLt tables are already next to them in `bin/`.
ROCm is not bundled: make `rocm-sdk` in the tarball's top folder a link to your ROCm SDK root, install ROCm in `/opt/rocm`, or list its
library folders in `lib_dirs` ([scripts/release/README.md](scripts/release/README.md)). The installer sets all of this up.

The other models' arguments are in [docs/MODELS.md](docs/MODELS.md), and each model's default sampling (the
`sampling` block) in [docs/MODELS.md, Default sampling](docs/MODELS.md#default-sampling). The engine loads the model
(this takes a while the first time) and the server answers on `http://<host>:8000/v1`.

### Use it

Any OpenAI-compatible client works:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $TALUS_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "qwen3.8-27b", "messages": [{"role": "user", "content": "Write a haiku about rocks."}]}'
```

## The server

The server speaks the OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`), the
Anthropic API (`/v1/messages`), and llama.cpp's `/tokenize`, `/detokenize` and `/completion`, so most coding agents
and chat UIs connect to it directly.

- **Streaming** with server-sent events.
- **Tool calls** in the model's own format (Qwen XML, GLM `<arg_key>`/`<arg_value>`, JSON), returned as typed
  OpenAI or Anthropic tool calls, for requests that declare tools. A request with no `tools` gets text. With
  `"tool_call_recovery": true` (the default) a declared tool's `<function=NAME>` without `<tool_call>` around it, or a
  call missing its `</tool_call>`, still counts as the call; `"tool_call_recovery_tight": true` (enabled on the
  agent-serving configs) ignores `<tool_call>` and bare `<function=...>` examples inside Markdown code spans or fences.
- **`max_tokens`** past the context is shortened to the room left. `reasoning_budget_tokens` is ignored, with a warning
  in the server log.
- **Thinking control:** `enable_thinking` and `reasoning_effort` through `chat_template_kwargs` or top-level fields,
  and through Anthropic's `thinking` object.
- **Thought repair** (`"think_repair": true`, for agent-serving configs): when a model's `</think>`
  special token arrives inside a Markdown code span or fence (or in answer content), it is swapped
  for plain text tokens and generation resumes with thinking still open (`#1886`, up to 64 swaps per
  request). When end-of-sequence stops inside an open code span in reasoning, the stop marker's text
  is written back as plain tokens with thinking kept open (`#1178`). Plain unclosed-thought ends
  fall back to `#1814`'s forced `REASONING_CLOSE` (`\n</think>\n\n`), capped at two end-of-pass
  continuations per request and signed with `thinking_continuations` in the response; repairs leave
  that field absent.
- **Prompt cache:** a new request reuses the longest cached prefix of an earlier conversation and reads only the rest.
  The usage reports the reused tokens (`usage.prompt_tokens_details.cached_tokens`). An exact repeat or resend of a
  request gives the same answer as reading it cold (checked on all five models: Qwen3.8-27B, Qwen3.8-Flash-Next,
  GLM-5.3-Flash, MiMo-V2.6-Flash and Laguna-S-2.1; GLM-5.3-Flash from v0.1.7). A later turn of a conversation, or a raw
  prompt that extends an earlier one, can differ from the same text read cold in one go, because the engine splits the
  prompt at other points; both answers are valid, and the same history gives the same answer every time (see "exact" in
  [docs/METHODOLOGY.md](docs/METHODOLOGY.md#exact-and-opt-in-numerics)).
- **Auth:** `Authorization: Bearer <key>` or `x-api-key`, with the key from `TALUS_API_KEY` (or `STRATA_API_KEY`) or `--api-key`.
- **Request limits:** a request body may be at most 32 MiB (HTTP 413 past that). A request with more than about
  1M (2^20) JSON values gets HTTP 400, and so does a `response_format` schema that is too large or too complex to
  compile; the error says what to reduce. Requests over 1 MiB share a 128 MiB budget while they are being received,
  room for four full-size requests at once. A request that doesn't fit gets HTTP 503 with `Retry-After`, possibly
  before its upload has finished; send it again later. Requests of 1 MiB or less never wait for this budget. A stop
  string may be at most 64 KiB (HTTP 400). At most 64 connections are open at once; more get HTTP 503.
- **Engine restart:** if the engine crashes, the server restarts it, up to 3 times in 10 minutes
  ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#serving)). A streamed reply cut short by a crash ends with an error event.
- **Timings:** each response carries prompt and decode timings, as llama.cpp's server does.
- **Text only:** the models are served as text models. A request with an image, audio or file content part
  (`image_url`, `input_image`, `image`, `input_audio`, `file`, ...) gets HTTP 400 with the error code
  `unsupported_content` (on `/v1/messages`, an Anthropic `invalid_request_error`), instead of an answer that ignores
  the attachment.

`talus-server` starts the engine (`talus-cli`) as a subprocess and talks to it over stdin/stdout; see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#serving).

## How speculative decoding works here

A large model reads its weights from memory once per forward pass, and on Strix Halo that memory traffic sets the
decode speed. Speculative decoding drafts several tokens cheaply, then checks them all in one forward pass of the
large model. Every accepted draft is a token that did not need its own pass.

Talus keeps speculative decoding exact. For greedy requests, the output is byte-identical to plain greedy decoding:
the verify pass computes each row bit for bit as a single-token decode would. Sampled requests are rejection-sampled
against the drafter's distribution, so the output follows the model's own distribution. Each model uses the drafter
that works best for it:

- **Qwen3.8-27B:** two drafters, and a switch by context depth. The model's MTP head (a small extra layer trained to
  predict the next tokens) drafts a few tokens at a time, and its length adapts to the draft's confidence. DFlash2,
  a separate block-diffusion drafter, proposes a block of tokens per round from the model's hidden states; it sees a
  limited window, so it drafts at short context and the MTP head takes over deeper in a conversation. N-gram drafts
  catch repeated text, and a 64K draft vocabulary keeps the drafters' output layers small.
- **Qwen3.8-Flash-Next:** the MTP head, plus a suffix drafter that proposes continuations of text seen earlier in the
  conversation.
- **GLM-5.3-Flash:** the model's own NextN (multi-token prediction) layer, with a 64K draft vocabulary.
- **MiMo-V2.6-Flash:** a DFlash drafter model (Q8_0) with a 64K draft vocabulary.
- **Laguna-S-2.1:** a DFlash block-diffusion drafter (Q8_0) that proposes drafts from the model's hidden states, plus
  prompt lookup when the text repeats earlier text (code edits, quoting), with the draft length sized per step from
  the measured acceptance.

## Documentation

- [docs/MODELS.md](docs/MODELS.md): per model, the files, defaults, switches and memory.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the Rust crates, the kernel library's C ABI, the per-architecture
  tables, the engines.
- [docs/METHODOLOGY.md](docs/METHODOLOGY.md): how we measure, the quality gates, how to reproduce.
- [docs/RESULTS.md](docs/RESULTS.md): the numbers of the current release.
- [docs/TUI.md](docs/TUI.md): `talus-tui`, a terminal dashboard to watch the server, switch models and tune them.
- `tools/check_claims.py`: the check that keeps unmeasured performance claims out of these docs.

## License and credits

Talus is MIT-licensed; see [LICENSE](LICENSE).

Talus is built on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and the Strata contributors (MIT). The
kernel library, the server and much of the host's design come from Strata. Kernels and formats also derive from
[ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). The full list, with licenses, is in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Thanks to the model authors (Qwen, Z.ai, Xiaomi MiMo, poolside),
to Unsloth for the GGUF quants, and to z-lab for the DFlash drafters.
