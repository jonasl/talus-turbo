# SenseNova-Decision-4B Optimization Opportunities

This report documents measured baseline performance of our pure-Rust `SenseNova-Decision-4B` engine (`SenseNova-Decision-4B-Q8_0.gguf` + `mmproj-SenseNova-Decision-4B-F16.gguf`) on **AMD Strix Halo (`gfx1151`, 128 GiB unified LPDDR5X)** and prioritizes concrete optimization opportunities for future work.

---

## 1. Measured Baseline (`tools/sensenova_bench.py suite`)

Collected live on Strix Halo (`gfx1151`) via `talus-server` → `talus-cli` (`Q8_0` + `mmproj-F16`, `reps = 5`, `chunk_size = 512`):

| Benchmark | Input Tokens | p50 Latency | Min | p95 | Effective Throughput |
|---|---:|---:|---:|---:|---:|
| `text_choice_1p` (short) | 262 | **104.2 ms** | 103.7 ms | 104.5 ms | 2,514.9 tok/s |
| `text_choice_16p` (~1.2K) | 1,243 | **436.0 ms** | 435.3 ms | 438.3 ms | 2,850.9 tok/s |
| `text_choice_64p` (~4.4K) | 4,411 | **1,630.8 ms** | 1,629.2 ms | 1,631.2 ms | 2,704.8 tok/s |
| `text_choice_128p` (~8.7K) | 8,663 | **3,548.6 ms** | 3,540.8 ms | 3,551.8 ms | 2,441.2 tok/s |
| `text_multi_q1` (~1.2K × 1 q) | 1,234 | **442.8 ms** | 442.2 ms | 442.9 ms | 2,787.0 tok/s |
| `text_multi_q3` (~1.2K × 3 q) | 3,698 | **1,321.7 ms** | 1,317.0 ms | 1,321.9 ms | 2,797.8 tok/s |
| `text_multi_q5` (~1.2K × 5 q) | 6,162 | **2,201.9 ms** | 2,198.8 ms | 2,202.6 ms | 2,798.5 tok/s |
| `image_choice_bbox_cold` (2 q) | 1,265 | **706.9 ms** | 706.9 ms | 706.9 ms | 1,789.6 tok/s |
| `image_choice_bbox_warm` (2 q) | 1,265 | **550.2 ms** | 545.0 ms | 550.7 ms | 2,299.2 tok/s |
| `image_multipart_box_warm` (1 q) | 573 | **288.2 ms** | 287.6 ms | 289.1 ms | 1,987.9 tok/s |
| `video_choice_tg_cold` (2 q, 64f) | 8,517 | **4,290.5 ms** | 4,290.5 ms | 4,290.5 ms | 1,985.1 tok/s |
| `video_choice_tg_warm` (2 q, 64f) | 8,517 | **3,522.3 ms** | 3,511.6 ms | 3,522.3 ms | 2,418.0 tok/s |

**Key observations from the baseline:**
1. **Steady-state backbone throughput plateaus at ~2,800 tok/s** (~23.5 TFLOP/s effective on a ~4.2B dense model, vs Strix Halo's ~55–60 TFLOP/s INT8/FP16 WMMA peak), indicating significant headroom in the prefill GEMM path and activation quantization reuse.
2. **Multi-question latency scales strictly linearly** (`443 ms` → `1,322 ms` → `2,202 ms` for 1/3/5 questions) because each question runs sequentially with full weight reads.
3. **Vision row caching already saves ~157 ms on warm images and ~768 ms on warm 64-frame videos**, but video requests still pay repeated `ffmpeg` extraction and pipe transfer overhead per question.

---

## 2. Prioritized Optimization Opportunities

### Tier 1 — High Impact, Low Complexity (Immediate 1.5–2.5× Gains)

#### 1.1 Exact Int8 Expanded Prefill GEMM (`talus_pf_i8gemm`) & Larger Chunk Size (`1024–2048`)
- **Current state:** `sensenova/engine.rs::proj()` runs `tk_prefill_mmq` (on-the-fly quantized tile dequant) with `chunk_size = 512`.
- **Opportunity:** Reuse Talus's exact int8 prefill GEMM (`talus_pf_i8gemm`, already battle-tested in `qwen35`) on load-time expanded Q8_0 weights (~4.5 GiB on 128 GiB unified memory — zero numerical loss vs Q8_0!) and increase `chunk_size` to `1024–2048`.
- **Expected gain:** **1.6–2.2×** backbone prefill throughput (`2,800 → ~4,500–6,000 tok/s`).

#### 1.2 Eliminate Redundant Activation Quantization & Fuse SwiGLU → Q8
- **Current state:** `proj()` calls `tk_q36_mmq_quantize` on `ws.h` **separately for every projection**, even when projections share the exact same input (`wqkv` + `wgate`, `wk` + `wv`, `ffn_gate` + `ffn_up`).
- **Opportunity:**
  - Quantize `ws.h` **once** per norm (or fuse via `tk_q36_rms_q8` / `tk_q36_add_rms_q8`).
  - Use `talus_pf_swiglu_q8_mmq` to fuse `SwiGLU(ffn_gate, ffn_up)` directly into `ffn_down`'s MMQ activation buffer.
- **Expected gain:** **15–20%** latency reduction on the MMQ path with zero numerical change.

#### 1.3 Single-Pass Full Attention When `S <= chunk_cap` & Keep `attn_qkv_gate` Fused
- **Current state:**
  - `weights.rs` splits `blk.{il}.attn_qkv_gate.weight` (`[2560, 12288]`) into two separate GEMMs (`wqkv` + `wgate`) across all 24 GDN layers.
  - `run_bidir_attn_layer` always runs two passes over `X` (Pass 1: `attn_norm` + `wk`/`wv`; Pass 2: `attn_norm` + `wq` + FA + `wo` + FFN), even when the entire sequence fits in one chunk (`S <= 1024`, which covers almost all text and single-image requests!).
- **Opportunity:**
  - Keep `attn_qkv_gate.weight` as a single `[2560, 12288]` GEMM and slice `qkv`/`z` views (or strided copy) — halves activation reads across 24 layers.
  - When `S <= chunk_cap`, collapse full-attention Pass 1 + Pass 2 into a single pass: one `attn_norm`, one quantized `h`, `wq`/`wk`/`wv`, one combined `tk_q36_attn_prep_mrope`, then `tk_attn_prefill_fa_bidir`.
- **Expected gain:** **10–15%** latency reduction on short/medium text & image requests.

#### 1.4 Share Decoded Video Frames Across Questions & Cache Video Timelines in `talus-server`
- **Current state:** In `talus-server/src/decision.rs`, the per-question loop calls `extract_decision_rgb_frames()` (`ffmpeg`) **once per question** in a multi-question video request (e.g., `video.json` runs `ffmpeg` twice for the exact same 64 frames!), and re-probes + re-decodes on repeat requests.
- **Opportunity:**
  - Extract the selected RGB24 frames **once per request** when `chosen` indices match across questions (and only re-extract if a long question triggers adaptive downsampling).
  - Add an LRU cache keyed by whole-video SHA-256 (mirroring `vision.rs::video_frames`) for probed timelines + extracted frame pairs.
- **Expected gain:** Saves **~200–400 ms** on multi-question video requests and **~400–600 ms** on warm repeat video requests.

---

### Tier 2 — Medium Complexity, High Scaling Impact

#### 2.1 Batched Multi-Question Execution (Amortize Weight Reads Across Questions)
- **Current state:** `text_multi_q5` takes `2,202 ms` (5× `text_multi_q1`), reading the 4.2 GB weights 5 times for short prompts.
- **Opportunity:** Pack `Q` questions from the same request (or concurrent HTTP requests) into a single batched forward pass:
  - GDN layers: run `Q` independent causal sequences with per-sequence state resets (or batch dim `Q` in `k_gdn_seq_warp`).
  - Full-attention layers: concatenate queries/keys with a **block-diagonal mask** in `attend_bidir` so question `i` attends bidirectionally only within its own token span `[start_i, end_i)`.
  - Preserves exact per-question independence (`can_share_prompt() == false` semantics) while amortizing all 32 layers' weight bandwidth across `Q` questions!
- **Expected gain:** **2.5–4×** throughput on multi-question requests (`text.json`, `image.json`, `video.json`, or multi-criteria guardrails).

#### 2.2 Broadcast 1-Row Mask & Single Padding Zero in `tk_attn_prefill_fa_bidir`
- **Current state:** `src/prefill/fattn_prefill.cu::attend_bidir` allocates and writes a `[T, kv_padded(S)]` FP16 mask (`256 MiB` at `T = 512, S = 256K`) and zeroes `[S, kv_padded(S))` K/V padding cells on *every* query chunk.
- **Opportunity:**
  - Every query row in bidirectional attention shares the exact same mask `[0..0, -inf..-inf]`. Use a 1-row broadcast mask (`tm.nb[1] = 0`, `512 KiB` even at 256K context — **500× less mask memory & bandwidth**).
  - Zero K/V padding cells once at the end of Pass 1 rather than on every Pass 2 query chunk.
- **Expected gain:** Significant memory and bandwidth savings at long contexts (`32K–256K`).

#### 2.3 Double-Buffered 2-Frame Temporal Patch Upload in `src/vision/vit_gpu.cu`
- **Current state:** `VitGpuImpl::encode_impl` calls `cudaStreamSynchronize(m.stream)` between frame A and frame B to reuse `h_pm` / `d_ctx`, introducing 32 host-GPU sync stalls on a 64-frame video.
- **Opportunity:** Concatenate `[patch_w0 | patch_w1]` into `[2*K0, D]` (or allocate a second pinned half-buffer in `h_pm`) so frame A and frame B upload + project back-to-back with **zero stream syncs** per temporal patch, and optionally batch multiple temporal pairs through the 24-layer ViT.
- **Expected gain:** **15–25%** faster cold video ViT encoding.

#### 2.4 Binary `DECIDE` Framing & `/dev/shm` Media Passing
- **Current state:** `talus-server` formats `token_ids` as ASCII CSV JSON and streams raw RGB24 video frames (`~23.6 MB` for 64 frames of `480×256×3`) over the `talus-cli` stdin pipe for every question.
- **Opportunity:**
  - Pass `token_ids` as raw binary `u32`s in the binary frame.
  - For cached image/video keys already resident in `talus-cli`'s `LruRowCache`, allow `talus-server` to send key-only references (avoiding sending `~23.6 MB` over stdin on warm video hits and second questions!).
- **Expected gain:** Eliminates `~47 MB` of pipe I/O on a 2-question video request and cuts warm video latency by **~50–100 ms**.

---

### Tier 3 — Hardware & Quantization Extensions

#### 3.1 XDNA2 NPU Hybrid Prefill Offload
- **Opportunity:** Strix Halo's XDNA2 NPU (`rust/crates/talus-model/src/npu_prefill.rs`) already supports `K = 2560` / `K = 4096` patterns. Splitting `wq` / `wqkv` / `ffn_gate` / `ffn_up` slices across NPU + GPU concurrently (as `qwen35` does) can overlap compute on long contexts (`>= 4K` tokens).

#### 3.2 `Q4_K_M` Latency-Tier Preset
- **Opportunity:** `SenseNova-Decision-4B-Q4_K_M.gguf` (`2.76 GB` vs `4.50 GB` for `Q8_0`) is already supported verbatim by our engine. For latency-critical short-context routing (`< 512` tokens, currently `104 ms` on `Q8_0`), `Q4_K_M` can reduce short-prompt latency by ~30–40% once validated on `tools/sensenova_bench.py smoke` for probability calibration and bbox/temporal IoU parity.

#### 3.3 GDN Chunk-Parallel Prefill Kernel
- **Opportunity:** Our 24 GDN layers currently run `tk_q36_gdn_seq_warp` (sequential over `T` within each warp). At long contexts (`16K–256K`, e.g. long videos), a chunk-parallel WY-representation GDN kernel (using WMMA matmuls within 64-token chunks, as in Flash Linear Attention) would turn the 24 GDN layers from memory-latency-bound to WMMA-compute-bound, boosting long-video throughput dramatically.
