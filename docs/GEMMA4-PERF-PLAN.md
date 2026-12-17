# Gemma-4 performance plan vs the gufo benchmark targets

Targets and rules live in `bench/README.md` ("Gemma-4 optimization targets").
This is the execution plan, mined from two sources: the MIT gufo extension
(`~/src/gemma4-gufo-extension`, attribution required in
`THIRD_PARTY_NOTICES.md` for anything ported) and our own qwen4exp/laguna/
mimo engines whose techniques are proven on this hardware.

## Gap summary (suite run 2026-12-12, gufo vs talus gemma4 @ P4)

| area | gufo | talus gemma4 | gap |
|---|---|---|---|
| chat/code/edit decode | 50.9/41.0/40.3 tok/s (**AR — spec off by default!**) | ~45 with MTP | small; adaptive policy + launch/stall removal beats it |
| pp2k / pp32k | 3331 / 2482 tok/s | ~870 | **~4x — the project** |
| tg2k / tg32k | 43.4 / 33.5 | TBD | decode at depth |
| parallel x2–x8 agg | 66/86/136 tok/s (≤8 batched sessions) | serialized ("one sequence at a time") | structural |
| vision | 48.8 solo / 61.5 batch (mmproj sidecar tower) | text-only | structural |

## Why gufo's prefill is 4x ours

They never run the token-major quantized GEMM: prefill uses **binary16
activations** through FP16/WMMA tensor-core GEMMs (~32–39 TFLOP/s) with
K-quant weights decoded on the fly into WMMA fragments (magic-permute
code→half), expert-**compacted buckets** with device-built tile maps (no
host syncs in the forward), fused GeGLU epilogues, and producers that write
fp16 directly. Q8_1 activations were explicitly rejected on quality grounds
(KL 0.74 vs fp32; binary16 costs 4e-5). Their routed prefill GEMM reads GGUF
K-quants directly — Q5_1 down blockwise, no 256-wide K tiling (our `dn_pad`
workaround exists only because of MMQ).

## Ranked work items

> **Status 2026-12-16 (P25/P26):** item 2 landed as P26a (the existing
> `tk_gemma4_route_topk` gate extended below `group_min_tok()` — no new
> instantiation needed); item 4 discharged as P26b (`GROUP_MIN_TOK` 8→1: the
> existing grouped f16 path serves every t, +14-26% solo decode, closing the
> +4.7 ms/row verify tax — the `native_expert_grouped` port is now a fallback,
> not roadmap); item 3 deprioritized on measurement (engine child pinned at
> ~1 core through decode while GPU round time dominates — a graph cannot shrink
> it; see P26 journal); item 10 landed as P25.  Reopened follow-ups: D=4 draft
> retest (verify rows got cheaper) and P11 lever #2 (device top-K row
> transfer, the remaining t×1 MB D2H per round).

> **Status 2026-12-16 (P29–P31, prefill):** item 9's WMMA prefill attention is
> already in place (`WmmaPrefillAttentionKernel`); the pp2k gap closed via
> launch-count/shape work instead: P29 fused QKV post-pass
> (`gemma4_qkv_post_store_kernel`, rope×3+store×2+mirror → 1 launch, +0.9%),
> P30 single concatenated `attn_qkv` GEMM slab (DenseF16 3→1/layer, +1.0%),
> P31 dense-GEMM tile plan rg8→w7 (+4.5% after the P30 m-tile mix change).
> All bitwise-verified (capture IDENTICAL / battery PASS / ci.sh green).
> Post-census residual is per-kernel efficiency: gufo folds shared-expert down
> into `RoutedHalfDown` (−92ms dense) and fuses the norm/axpy/narrow aux chain
> (+19ms); item 8's port would cover both.

### Decode (target ≥ 51, ideally 70+ with MTP fully leveraged)
1. **Adaptive draft policy** (approved item 1): wire `talus-spec`'s
   `DraftLen` EMA controller + `AdaptivePausePolicy` into the gemma4 spec
   loop; fixes the −28% EOS-short-answer regression; greedy-identical by
   construction. gufo evidence: calibrated policy beats fixed-by-12–44%,
   cap 7→15 worth +36% on repetitive text.
2. **Device-side router top-k `<128,8>`** (new template instantiation of
   `native_router_topk`): kills 30 synchronous D2H + host sorts per decode
   step (`engine.rs` route path) — also a hard prerequisite for graph
   capture (no syncs inside captured regions).
3. **Whole-step HIP graph capture** (laguna `ensure_decode_graph` pattern;
   verify widths captured per t): ~1,100 FFI launches/step → 1 graph launch;
   bitwise identical by construction. Needs per-step scalars (pos, ring
   cursors) in fixed device buffers first.
4. **Grouped expert kernel for gemma4 shapes** (`native_expert_grouped`:
   geometry already passes — 2816%256=0, 704%32=0; needs a GELU-tanh
   activation variant + optional Q5_1 LDS-split instantiation): replaces the
   5-launch per-token chain at every t. Gated (tile-order diff).
5. **DVOC subset draft head** (approved item 3): merge-rank vocab subset
   (~98K rows) + per-request table with full-head fallback; gufo measured
   code +4.9–6.1%, byte-identical output (target always verifies full vocab).

### Prefill (target ≥ 3300 pp2k — the project)
6. **i8 WMMA prefill cache** (approved item 2, `build_i8_cache` pattern):
   bitwise-MMQ; covers attention Q/K/V/O + shared-FFN gate/up shapes that
   pass n%128/k%256. Shared-FFN down (K=2112) and expert slabs excluded.
7. **Expert prefill GEMM upgrade**: `tp_moe` (bitwise MMQ, avoids llama.cpp
   grouped-MMQ's empty-tile losses — "where it loses half its rate") with
   the existing 768-pad for down; or a `moe_w16` bf16-WMMA instantiation for
   2816/704 (not bitwise — quality gate).
8. **Port gufo's binary16 routed prefill GEMM** (`hip/moe_prefill.hip.cpp`
   + `hip/half_gemm.*`, ~3.4K LOC MIT, proven on this exact model/hardware):
   the endgame if items 6–7 plateau below target. Requires fp16 prefill
   activations through the ported layers (numerics change — gated).
9. **WMMA prefill attention** to replace `gemma4_prefill_kernel` (dominates
   long prompts; qwen35/laguna fattn as reference). Gated diff.

### Structural (roadmap unless time remains)
10. **Multi-slot batched serving**: talus-server's `batch.rs` slot protocol
    is engine-agnostic; laguna's `--batch 1..8` + per-batch-size graphs are
    the template. Needs per-slot KV pools/scratch, per-row ring cursors on
    device, per-slot MTP state, batch-aware draft pricing (gufo: C8 187→208).
11. **Vision sidecar**: mmproj GGUF tower bring-up (gufo: separate 1.19 GB
    BF16 tower, patchify + projection into LM embeddings).

## Rules of engagement
- Quality gates every change: greedy identity suite (bitwise where the
  change allows), needles to depth 4000, multi-turn; re-measure with
  `bench/run_suite.py` before/after.
- Kill switch for every numerics-moving path (`TALUS_GEMMA4_*` env).
- MIT ports carry attribution in `THIRD_PARTY_NOTICES.md`.
- Numbers in Markdown go through `tools/check_claims.py`; journal keeps raw
  A/B per P2/P4 precedent.