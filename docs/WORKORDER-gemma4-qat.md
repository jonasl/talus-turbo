# Work order: gemma-4 QAT checkpoint bring-up (gemma4 engine)

Status: **DONE 2026-12-16** — served on :8086, sanity/vision/battery verified.
Two deviations from the audit below: (a) the expert lane did NOT support Q4_0
(`tk_is_supported_ids_qtype` + `native_mmvq_ids{,_cols}` lacked ggml type 2);
one case each added via the existing `SmallTraits<Q40Block, 4>`.  (b) The embd
requant must CENTRE the codes (`d*(q-8)`, split-half nibble packing) — unsigned
codes produced `<|channel>` salad until fixed.
Written 2026-12-16 from the pre-flight audit; everything below was verified at that time.

## Goal

Serve `unsloth/gemma-4-26B-A4B-it-qat-GGUF` (Google smart-Q4_0 QAT export) alongside the
standard `gemma-4-26B-A4B-it` checkpoint on the gemma4 engine, with MTP drafting and native
vision, and A/B it against the current model.

## Already staged (no work needed)

- Model files at `/home/jlo/hf/unsloth/gemma-4-26B-A4B-it-qat-GGUF/`, sha256-verified:
  - `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (14,249,047,104 B, `a7c5bc71…f5891`)
  - `MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf` (461,785,600 B, `75f58e20…15f67af`)
  - `mmproj-BF16.gguf` (1,194,828,256 B, `7b06953c…878744`; differs from the google/ repo copy)
- Run config `~/.config/talus/gemma-4-26b-a4B-it-qat.json` — clone of
  `gemma-4-26b-a4B-it-turbo.json` with port **8086**, `model_name: gemma-4-26b-a4b-it-qat`,
  QAT paths for model/MTP/mmproj. Tokenizer reused from `/home/jlo/hf/google/gemma-4-26B-A4B-it`
  (the QAT repo ships no tokenizer; vocab is unchanged by QAT).

## Audit findings (header-level, both mains parsed)

- Tensor layout identical: 658 tensors, same names/dims, `gemma4`, 30 blocks, K=2816.
  MTP drafter identical in shape/type to the current one (Q8_0×23 + F32×26) → `--mtp-gguf` rides unchanged.
- Quant mix differs: QAT file is uniform **smart-Q4_0** (`F32×392 + Q4_0×266`, ggml id 2);
  the current UD-Q4_K_XL is a K-quant mix (`Q8_0×207 + Q5_1×29 + Q4_K×29 + Q5_K×1`).
- "QAT scheme" needs no runtime dequant: Google's checkpoint materializes fake-quant into
  bf16 weights; this is an ordinary conversion. Nothing like the Strata `.strata` packs.
- Lane support for Q4_0 weights:
  - dense/attn/shared-FFN `tk_mmvq`: OK (`native_mmvq_supported(2)`, `native_q4_0_mmvq`).
  - expert slabs `tk_mmvq_ids`: OK (same gate).
  - device-router fast path (`engine.rs` `route_qtypes = {12,13}×{7,8}`): won't arm on Q4_0;
    host fallback is the default (`TALUS_GEMMA4_ROUTE_DEV` is opt-in) → correct, no action.
  - WMMA f16 prefill fast paths: gated on Q8_0 → fall back to mmvq → correct, prefill slower.

## The one blocker (the work)

**`token_embd.weight` is Q4_0 in this file.** `tk_embed_q8_0` hardcodes Q8_0 34-byte rows and
`weights.rs` only prescales embeddings when `qtype == Q8_0`; a Q4_0 table (18 B/32 blocks)
would be misread as garbage **with no error**, and the tied output head reads the same rows.

Fix (in `rust/crates/talus-model/src/gemma4/weights.rs`, embedding upload path):

1. When `emb_t.qtype == QuantType::Q4_0`, dequant host-side and requantize to Q8_0 with
   `EMBD_SCALE` folded into each block delta (same shape as `upload_prescaled_q8`).
   Effectively lossless: every 4-bit code fits exactly in the Q8_0 grid.
2. Precedent to follow: `upload_tensor`'s wire-BF16 → host requantize to Q8_0.
3. One-time ~1.4 GB host pass at load (262144×2816); keep it out of the zero-copy path.
4. Optional hardening: reject/log any non-Q8_0 embedding type loudly instead of silently
   feeding `tk_embed_q8_0` a foreign layout.

## Verification after the fix

1. `./rust/ci.sh` (workspace gate) + `python3 tools/check_claims.py check`.
2. Launch on 8086 via the staged config; watch for the load-time embd path taking the new branch.
3. Smoke: one greedy thinking-off chat completion; one image request through native vision;
   MTP acceptance rate > 0 in server stats.
4. Sanity vs current model: same prompt on 8085 vs 8086 — QAT should track or beat it, not salad.
5. Optional A/B: `bench/run_suite.py --label gemma4-qat --url …:8086`.

## Kill criteria / notes

- If logits are garbage after the embd fix, dump-compare an embedding row (Q4_0 file vs a
  bf16 oracle) before touching kernels — the misread would be loader-side.
- Prefill slowdown from the Q8_0-gated WMMA paths is expected; do not "fix" by loosening the
  qtype gates without benchmark justification.
- Co-resident qwen4 server rule applies: no ≥40 GiB allocations while it runs; a solo gemma4
  load (~15 GB weights) is what port 8085 already does.