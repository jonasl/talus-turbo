# SenseNova-Decision-4B Pure-Rust Engine & API Plan

This document scopes and tracks support for [`sensenova/SenseNova-Decision-4B`](https://huggingface.co/sensenova/SenseNova-Decision-4B) in Talus via a **pure-Rust engine** built on top of our foundation crates (`talus-core-api`, `talus-hip`, `talus-kernels`, `talus-gguf`, `talus-mem`, `talus-text`, `talus-sched`, `talus-server`, `talus-cli`), with only GPU kernels and the shared `tk_vision` GPU tower in C++/HIP.

In addition to delivering full SenseNova-Decision-4B support (text, image, and video inputs + reference-compatible HTTP API), this work intentionally stress-tests and improves our foundation libraries for implementing future non-autoregressive and multimodal engines in pure Rust.

---

## 1. Target Format & Quant Selection (Strix Halo `gfx1151`)

- **Format:** **GGUF + `mmproj` ONLY** (no Safetensors loader).
- **Recommended quant on Strix Halo (`gfx1151`, 128 GiB unified LPDDR5X):**
  - **`SenseNova-Decision-4B-Q8_0.gguf` (4.50 GB)** + **`mmproj-SenseNova-Decision-4B-F16.gguf` (0.67 GB)**.
  - Rationale: At ~5.2 GB resident, Q8_0 fits effortlessly alongside co-hosted serving on 128 GiB unified memory, preserves calibrated decision probabilities and sub-pixel localization accuracy (avoiding quantization drift on bbox/temporal regression), and hits Talus's fastest native `gfx1151` MMQ / int8 / wave32 Q8_0 paths.
  - The engine also supports `Q4_K_M` (2.76 GB), `Q6_K`, `F16`, and `BF16` GGUFs through the shared quantized matmul kernels.

---

## 2. Model Architecture Summary

Verified against `OpenSenseNova/SenseNova-Decision` (`sensenova_decision/model.py`, `processing.py`, `media.py`, `structured.py`, `serve_sensenova_decision.py`, and `src/llama.cpp/src/models/qwen35.cpp`):

| Component | Specification |
|---|---|
| **GGUF architecture** | `general.architecture = "qwen35"` + `qwen35.decision.type = "sensenova_decision"` |
| **Backbone** | Qwen3.5-4B dense: 32 layers (`24` linear GDN + `8` full attention, `full_attention_interval = 4`), `n_embd = 2560`, `n_ff = 9216`, `vocab_size = 248320`, `max_position_embeddings = 262144`, `rms_norm_eps = 1e-6` |
| **Full attention (layers 3, 7, 11, 15, 19, 23, 27, 31)** | `H = 16`, `HKV = 4` (`H/HKV = 4`), `head_dim = 256`, `attn_output_gate = true`, interleaved M-RoPE `[11, 11, 10]` (`n_rot = 64`, `theta = 1e7`), **`is_causal = false` (bidirectional)** |
| **Linear attention (24 GDN layers)** | **Causal** Gated Delta Net: `conv_k = 4`, `HK = 16`, `HV = 32`, `d_state = 128`, `conv_dim = 8192` |
| **Vision tower (`mmproj`)** | 24-layer `qwen3vl_merger` ViT: `width = 1024`, `heads = 16` (`head_dim = 64`), `ffn = 4096`, `patch = 16`, `merge = 2`, `temporal_patch_size = 2`, `out_dim = 2560`, `gelu_pytorch_tanh`, no deepstack |
| **Special tokens** | `vision_start = 248053`, `vision_end = 248054`, `image_pad = 248056`, `video_pad = 248057`, readout `<\|fim_suffix\|>`, bbox markers `248077..248080` (`<\|bbox_x1\|>`, `<\|bbox_y1\|>`, `<\|bbox_x2\|>`, `<\|bbox_y2\|>`), temporal markers `248081..248082` (`<\|time_start\|>`, `<\|time_end\|>`) |
| **Classification head** | `cls.output.weight` `[2560, 255]` (+ optional `cls.output.bias`), evaluated on `hidden[S - 1]` (`<\|fim_suffix\|>`), sliced to `0..n_options` |
| **Localization heads** | `decision.bbox.{norm,in,out}.{weight,bias}` (`2560 → 640 → 1`, slots=1); `decision.bbox_quality.*` (`4*2560 → 256 → 1`, slots=4); `decision.time.*` (`2560 → 640 → 1`, slots=1); `decision.time_quality.*` (`2*2560 → 256 → 1`, slots=2); `LayerNorm(1e-5)` → `Linear` → `SiLU` → `Linear` → `sigmoid` |

### Layer-Major Execution (Zero Multi-Layer KV Cache)

Because the 8 full-attention layers are **bidirectional**, query token `0` attends to key `S - 1`. Each question runs independently (matching reference `can_share_prompt() == false` for exact numerical parity, while sharing decoded/encoded media rows via `VisionRowCache`):

1. **Embed + splice:** Embed text tokens (`tk_q36_embed_rows`), splice vision embeddings into `<|image_pad|>` / `<|video_pad|>` positions, and build the `[S][3]` M-RoPE table (`t = p, h = p + y, w = p + x`, advancing `p += max(nx, ny)` per image or 2-frame video patch block).
2. **Layer-major pass (`l = 0..32`):**
   - **GDN layer:** Chunk `X[S, 2560]` by `B` tokens, carrying one `[32, 128, 128]` recurrent state (`2 MiB`) + `[3, 8192]` conv history (`96 KiB`) across chunks, then reset to zero for the next GDN layer.
   - **Full-attention layer:**
     - Pass 1 (chunked over `S`): project `Q`/`gate`/`K`/`V`, apply per-head Q/K RMSNorm + interleaved M-RoPE, store FP16 `K`/`V` into a **single shared layer KV buffer** `[4, S_pad, 256]`.
     - Pass 2 (chunked over query blocks `q0..q0+B`): run **bidirectional WMMA flash attention** over all `0..S` keys/values, multiply by `sigmoid(gate)`, project `W_o`, residual add, post-norm + SwiGLU FFN.
3. **Readout:** Run `output_norm` on the 1, 2, or 4 readout rows only, copy those F32 vectors to host, and evaluate the tiny prediction heads (`< 4M` FLOPs, `< 0.2 ms`) in pure Rust F32.

### Memory Budget (`Q8_0` + `mmproj-F16`)

| Context `S` | Resident Weights + ViT | Transient `X` + Shared K/V + Scratch | Peak Total |
|---|---|---|---|
| `4K` | ~5.6 GiB | ~0.2 GiB | **~5.8 GiB** |
| `32K` | ~5.6 GiB | ~0.6 GiB | **~6.2 GiB** |
| `256K` | ~5.6 GiB | ~3.8 GiB | **~9.4 GiB** |

All allocations are gated through `talus-mem` pressure checks.

---

## 3. Foundation Upgrades (Stress-Testing & Porting Non-Kernel Logic to Rust)

Everything non-kernel is implemented in pure Rust in generic, reusable modules rather than duplicating `qwen35`/`qwen4exp` plumbing:

1. **Shared `talus-model::vision` module (Rust):** Extract `MappedRows` and a generic `NativeVisionTower` wrapper over `tk_vision_*` (including bounded raw encode and 2-frame pair encode) + `MropeGrid` builder so `qwen4exp`, `gemma4`, `sensenova`, and future VLM engines share one clean Rust vision layer.
2. **Bidirectional Flash Attention kernel (`src/prefill/fattn_prefill.cu` + `include/talus_kernels.h` + `talus-kernels`):** Add `tk_attn_prefill_fa_bidir` (`D = 256`, even `H/HKV`, non-causal mask `j < n_kv_valid ? 0 : -inf`) plus a `CpuMockBackend` reference implementation.
3. **M-RoPE-aware Q/K/V prep kernel (`src/qwen35/q36_kernels.cu` + `include/talus_kernels.h`):** Add `tk_q36_attn_prep_mrope` using `mrope_pos(mtab, pos, pair)` from `include/strata/kernels/mrope.hpp` for fused Q/K RMSNorm + interleaved M-RoPE + Q/gate split + FP16 K/V store.
4. **2-Frame Temporal Patch Encoding & Bounded Raw Encode in `tk_vision` (`src/vision/vit_gpu.cu`, `tk_vision.{h,cpp}`):**
   - Retain `patch_w0` and `patch_w1` (`3 MiB` extra) alongside summed `patch_w` (for still images).
   - Add `tk_vision_encode_pair_dev` for exact 2-frame temporal conv3d (`pm_a * w0 + pm_b * w1`) on video pairs (also unblocking `docs/VIDEO.md` §6).
   - Add `tk_vision_encode_raw_dev_bounded` so callers can pass model-specific `(min_tokens, max_tokens)` (e.g., `64..1600` for SenseNova still images) while reusing the exact unified `image_prep.cpp` GPU/stb_image/Pillow-bicubic pipeline used by `qwen4exp`.
5. **Non-autoregressive capability in `talus-core-api`:** Add `AttentionKind` (`Causal` / `Bidirectional`) and `DecisionAdapter` / capability metadata so non-generative engines are first-class in `talus-core-api` and `talus-cli`.
6. **Unified `talus-server` decision support:** Extend the `Engine` trait + stdio protocol with `INFO decision=1` and a framed `DECIDE` verb (mirroring `SCORE` + `VGEOM`), plus `multipart/form-data`, `chunked`, and `gzip` intake.

---

## 4. Implementation Phases

### Phase 1: Kernel & Foundation Primitives
- [x] `src/prefill/fattn_prefill.cu`, `include/strata/prefill/fattn_prefill.hpp`, `include/talus_kernels.h`, `src/prefill/talus_kernels_prefill.cu`: added `tk_attn_prefill_fa_bidir`.
- [x] `src/qwen35/q36_kernels.cu`, `include/talus_kernels.h`: added `tk_q36_attn_prep_mrope`.
- [x] `src/vision/vit_gpu.{h,cu}`, `src/vision/tk_vision.{h,cpp}`: retained `patch_w0`/`patch_w1` for `patch_taps == 2`; added `tk_vision_encode_pair_dev` and `tk_vision_encode_raw_dev_bounded`.
- [x] `rust/crates/talus-kernels-sys`, `talus-kernels`, `talus-core-api`, `talus-hip`: exposed bindings, safe `AttnBidirArgs` / `attn_prefill_bidir` wrappers, `CpuMockBackend` reference ops, and `AttentionKind`.
- [x] `rust/crates/talus-model/src/vision.rs`: shared `MappedRows`, `NativeVisionTower`, and `build_qwen_mrope_table` helpers.

### Phase 2: Pure-Rust SenseNova-Decision Engine (`rust/crates/talus-model/src/sensenova/`)
- [x] `meta.rs`: parse `qwen35.decision.*` GGUF metadata, codebook labels, temperature/score_bias tables, video policy, and `is_sensenova_decision_model` auto-detection.
- [x] `weights.rs`: load Qwen3.5 backbone into `DevBuf` (Q8_0/Q4_K/Q6_K/F16/BF16) and decision heads into host F32.
- [x] `heads.rs`: pure-Rust F32 classification (`choice`, `noul`, `score`) and localization (`bbox`, `temporal_grounding`) heads + confidence stats.
- [x] `prompt.rs`: exact prompt rendering, control-token escaping, image pad expansion, and `<{mid:.1f} seconds>` video prefixing.
- [x] `engine.rs`: layer-major forward pass (24 causal GDN + 8 bidirectional full attention + readout-only `output_norm`), dynamic workspace with `shrink()`, and CPU-mock bidirectional attention unit tests.
- [x] `serve.rs` + `talus-cli`: auto-detect `qwen35` + `qwen35.decision.type == "sensenova_decision"`, stdio serve mode (`INFO decision=1`, `DECIDE`, `SHRINK`, `QUIT`).

### Phase 3: Image & Video Media Pipeline
- [x] Strict still-image validation for Structured JSON (PNG CRC/`IEND`/no `acTL`, JPEG `FFD8FF`/`FFD9`, `<= 1568px`, `<= 16 MiB`/image, `<= 32 MiB` total/expanded) + unified `tk_vision_encode_raw_dev_bounded(64, 1600)` path.
- [x] `rust/crates/talus-server/src/ffmpeg.rs`: added `decision_video` pipeline:
  - `probe_video_timeline` (`ffprobe` exact duration + per-frame PTS shifted to `t[0] = 0`).
  - `decision_frame_size(w, h, 131072, 32)` and duration-tiered `sample_decision_frames` with adaptive token-budget downsampling.
  - Single-pass `extract_decision_rgb_frames` (`select` + `scale=W:H:flags=bicubic:in_chroma_loc=center` + `format=rgb24` piped directly as raw RGB24).
  - Pre-extracted `frames` + `timestamps` + `duration` support (`decode_frame_to_rgb`).
  - Consecutive frame pairing `(2k, 2k+1)` through `tk_vision_encode_pair_dev` with `LruRowCache`.

### Phase 4: Reference-Compatible HTTP API in Unified `talus-server`
- [x] `rust/crates/talus-server/src/decision.rs`:
  - Routes: `POST /v1/decisions`, `POST /v1/systemone`, `POST /v1/decide`, `GET /docs` (OpenAPI 3.1.0), `405` on `GET` to decision POST endpoints.
  - Structured JSON vs Native JSON auto-detection (`is_structured_request`), `SenseNova-Danger-Zone-Images: true` (and legacy `TypeSafe-Danger-Zone-Images: true`) enforcement, `multipart/form-data`, `Content-Encoding: gzip`, `TALUS_DECISION_MEDIA_ROOT` confinement, 64-level nesting & finite-number checks, exact status codes (`400/413/415/422/500/503`).
  - `talus-server/src/engine.rs`: `Engine::supports_decision()` + `Engine::decide(...)` + framed `DECIDE` stdio protocol.

### Phase 5: Verification & CI
- [x] Unit & integration tests across `talus-core-api`, `talus-kernels`, `talus-model::sensenova`, `talus-model::vision`, `talus-server::decision`, and `talus-server::ffmpeg`.
- [x] HIP kernel build (`talus_kernels_common`, `talus_kernels_qwen35`, `talus_kernels_laguna`, `talus_kernels_gemma4`, `talus-vision-selftest`) with all 4 new symbols verified via `nm -D`, plus release `talus-cli` & `talus-server` build and full `./rust/ci.sh` gate (`fmt`, `clippy -D warnings`, workspace tests, `cargo deny check licenses`).
- [x] Live GPU parity run on `SenseNova-Decision-4B-Q8_0.gguf` + `mmproj-SenseNova-Decision-4B-F16.gguf` via unified `talus-server`:
  - `request.json` (`choice`): `review` (`p = 0.99982`) — matches reference `review`
  - `matched.json` (`choice`): `sort` (`p = 0.99919`) — matches reference `sort`
  - `email.json` (`choice`): `phishing` (`p = 0.99993`) — matches reference `phishing`
  - `text.json` (`choice` + `noul` + `score`): `issue = address` (`0.99991`), `loaded = 0.000325` (ref `~0.00030`), `verification = 1.99830` (ref `~1.99819`)
  - `image.json` (`choice` + `bbox`): `position = left` (`0.99943`), `parcel.bbox = [0.0767, 0.1597, 0.3426, 0.6310]` (`predicted_iou = 0.915`, ref `[0.075, 0.156, 0.342, 0.632]`)
  - `video.json` (`choice` + `temporal_grounding`): `sequence = blue_red_yellow` (`0.99866`), `red_parcel.segment = [1.59, 4.99]` (`normalized = [0.200, 0.629]`, `predicted_temporal_iou = 0.801`, ref `[1.71, 5.15]` / `[0.213, 0.644]`)
  - `POST /v1/decide` & `GET /docs` (OpenAPI 3.1.0): verified HTTP 200.
