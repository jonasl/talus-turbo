# Video Input Support (`video`) Plan

This document scopes **video input** support for Qwen4-35B-A3B (`q4_lite`) in
Talus Turbo. The model's vision tower natively consumes temporal frame groups
(`patch_taps`), and text + image (vision) input already ship end-to-end (see
`VISION-TOWER.md`). Video input reuses that entire stack: frames are extracted
server-side with ffmpeg, then ride the existing image wire transports and the
existing tower. Upstream Strata contributes the tokenizer/template dialect only
(`video_url` parts -> `<|video_pad|>` spans); it ships **no** video decoder, so
frame extraction is new work here.

## 1. What already exists (verified)

| Layer | State | Evidence |
| --- | --- | --- |
| Vision tower temporal geometry | **Ready.** The tower reads `patch_taps` from the position-embedding weights (`v.patch_embd.weight.1` present -> 2 taps) and branches on `patch_taps == 2` at runtime | `src/vision/vit_geometry.cpp`, `src/vision/vit_gpu.cu` |
| M-RoPE 3-axis positions | **Ready, needs t-advance.** Images pin `t = p`; video needs `t` to step per temporal position | `rust/crates/talus-model/src/qwen4exp/vision_req.rs` |
| `<|video_pad|>` token | **Exists.** Special token in tokenizer, template, and both servers' literal-tag maps | `rust/crates/talus-text/src/template.rs`, `serve/frontend.py` |
| Chat template video branch | **Stub exists.** Renders `<|vision_start|><|video_pad|><|vision_end|>` per video item (single pad; server expands to N) | `serve/chat_template.jinja` |
| Upstream Strata | **Tokenizer/template dialect only.** `video`/`video_url` parts -> video-pad spans; `<|video_pad|>` in intake control strings | `~/src/Strata/terminal/...` |
| Graceful rejection | **Exists.** Video parts currently get a clean `unsupported_content` 400 | `rust/crates/talus-server/src/frontend.rs` |
| ffmpeg / ffprobe | **Installed** on the target machine (`/usr/bin/ffmpeg`, `/usr/bin/ffprobe`) | verified |

**What exists nowhere — upstream included — is a video decoder.** Strata's only
ffmpeg usage is *encoding*. Frame extraction (V1) is the only genuinely new
component; everything else extends existing plumbing.

## 2. Design decisions

1. **Decode server-side, not in the engine.** The engine's `stb_image` is
   image-only and the engine keeps its no-dependency rule. The server already
   runs `curl` for image URLs, so it gains one ffmpeg subprocess for frame
   extraction. Frames then ride the **existing** `@raw`/`@px` wire transports —
   no new engine I/O path.
2. **Video = an ordered group of images through the same tower.** The server
   samples frames (uniform, fps-capped, `max_frames` bounded); each frame goes
   through the existing `smart_resize` -> `tk_vision` encode; the tower's
   `patch_taps == 2` path pairs frames temporally; `vision_req.rs` advances
   M-RoPE `t` per temporal position instead of pinning it.
3. **Cache identity by content hash, same as images.** Whole-video SHA-256 ->
   `vid_keys` (conversation cache + grid cache); per-frame keys derive from
   frame bytes so `VisionRowCache` gives free hits on repeated frames
   (multi-turn re-reference of the same clip, partial re-sends).
4. **Sampling policy is config, not hardcoded.** A `"video"` sub-object under
   the existing `"vision"` config section (see §4). Budget check:
   `TALUS_VISION_MAX_ROWS` (16384) / tokens-per-frame sets the default
   `max_frames` ceiling.
5. **Audio stays out of scope.** The tokenizer has audio pads but the model has
   no audio tower — keep the current rejection.

## 3. Wire protocol extension

A video request extends `GENI`/`BGENI` with a frame group:

- `vid_keys=<hex>` — SHA-256 prefix of the whole video's bytes (conversation
  cache + grid cache identity, mirroring `img_keys`).
- Per-frame entries reuse the existing `img_keys=`/`img_bytes=` (or `img_px=`
  for `@px`) lists — each frame is one encoded-image entry.
- `vid_frames=<n>` — frame count, so the engine knows the temporal grouping
  (`ceil(n / patch_taps)` temporal positions).

Everything else (`@raw` binary frame, `frame_len()`, `VMS`/`VROW` accounting)
is unchanged.

## 4. Config reference (`"vision"` -> `"video"`)

| Field | Default | Description |
| --- | --- | --- |
| `ffmpeg_path` | `ffmpeg` on PATH | ffmpeg binary for frame extraction |
| `ffprobe_path` | `ffprobe` on PATH | ffprobe binary for duration/fps/dimensions |
| `fps` | model default | Frame-sampling rate cap (uniform sampling) |
| `max_frames` | budget-derived | Frame count ceiling per video |
| `max_pixels` | tower default | Per-frame pixel ceiling for `smart_resize` |
| `timeout_secs` | `enc_timeout_secs` | Extraction timeout |

## 5. Phases

1. **V1 — Frame extraction & sampling (server).** ffmpeg probe + uniform
   sampling in `talus-server` (Rust, the production path); handles `data:` /
   `http(s)` / `file://` video sources with the existing timeout conventions;
   emits ordered frame bytes + per-frame geometry.
2. **V2 — Intake & token layout.** Accept video parts on all three API surfaces
   mirroring images exactly: OpenAI chat `video_url`, Responses `input_video`,
   Anthropic `video` source (`base64`/`url`). Advertise `videos: true` in
   `/v1/models`. Expand `<|video_pad|>` x N from the predicted grid.
3. **V3 — Engine transport & encode.** Extend `GENI`/`BGENI` with the video
   frame group (`vid_keys=` + per-frame entries); `NativeEncoder`/`VisionWorker`
   encodes the group; verify/extend the `patch_taps == 2` pairing path for
   runtime frame pairs; `vision_req.rs`/`picture.rs` step M-RoPE `t` per
   temporal position.
4. **V4 — Caching & accounting.** `vid_keys` into conversation/grid caches;
   row-cache entries per frame; `VMS`/`VROW` lines and `usage.timings` gain the
   video share (extraction time rides the `vision_prep_ms`-style accounting).
5. **V5 — Tests, docs, evaluation.** `talus-vision-selftest --video` seam
   (2-frame CPU-oracle parity first); `tools/vision_bench.py` video suite;
   results into `docs/RESULTS.md` via `tools/check_claims.py`.

## 6. Risk / first spike

The one thing to verify before committing to V3: **whether the `patch_taps == 2`
path consumes a runtime frame pair end-to-end** (the position table is confirmed;
the patch-matrix consumption in `vit_gpu.cu` needs a live 2-frame selftest
run). Fallback if the taps turn out load-time-only: per-frame spatial encoding
with t-stepped M-RoPE (Qwen2-VL style) — still correct, slightly more tokens.

## 7. Implementation status

| Phase | State | Where |
| --- | --- | --- |
| V1 — Frame extraction & sampling | **Implemented.** `VideoConfig` (parse + defaults), `probe_video` (ffprobe JSON), `sample_plan` (uniform + capped), `extract_frames` (ffmpeg `fps=` filter + `-frames:v` cap), JPEG read-back in name order. **Sampling policy:** the default takes a prefix of the clip (the `fps=` filter + `-frames:v` cap together span the first `max_frames / fps` seconds); uniform sampling across the whole clip is opt-in via `"uniform": true` in the `"video"` block (`effective_fps` drops the filter rate to `count / duration`). | `rust/crates/talus-server/src/ffmpeg.rs`; config parsed in `vision.rs` (`VisionConfig` `video` field) |
| V2 — Intake & token layout | **Implemented.** `<|video_pad|>` token (fallback `ID_VIDEO_PAD`), video part intake (`video_url`/`input_video`/`video`), pad-run splice, `VisionHandoff` `vid_keys`/`vid_frames`/`vid_pad`, one-video-per-request guard, `/v1/models` advertises `videos` | `tokenizer.rs`, `frontend.rs`, `server.rs` |
| V3 — Engine transport & encode | **Implemented.** `GenerateRequest` vid fields + `gen_body` wire (`vid_keys=`/`vid_frames=`/`vid_pad=` shared by GENI/BGENI/BPREFILL); `place()` M-RoPE t-advance — frame `f` cells get `(p+f, p+y, p+x)`, and after the video `p += max(F, nx, ny)` | `engine.rs`, `cli.rs`, `vision_req.rs` |
| V4 — Caching & accounting | **Implemented.** Whole-video frame cache keyed by `vid_keys=` (a multi-turn re-reference of the same video skips the ffmpeg pass; LRU-bounded in the encoder's grid-cache state); per-frame row-cache entries ride the existing `place()` key path (one `PicKey` per frame, so repeated frames hit `VisionRowCache`); `usage.timings` and the request history gain `video_extract_ms` — the server-side extraction share, `0.0` when the frame cache hit. The cache's size and occupation are observable: `/v1/talus/status` reports `video_cache` / `video_cache_cap` / `video_bytes` (the encoder tracks the byte footprint at its mutation points), and talus-tui draws it beside the picture cache. The legacy mirror deliberately stays at V3 parity (clear-and-functional path, no perf work). | `vision.rs` (`video_frames`/`store_video_frames`), `server.rs` (`attach_pictures` cache + measurement, `run_chat_generation` timings injection), `engine.rs` (`EngineTimings.video_extract_ms`) |
| V5 — Tests, docs, evaluation | **Done.** In-crate unit tests for V1 (config/probe/sample) and V3 (t-advance + layout errors); the `--video` selftest seam (`tools/vision_selftest_video.py` — the C++ host has no subprocess capability, so the seam drives the selftest binary the way `vision_prep_parity.py` does: uniform ffmpeg frame extraction on a tmpfs-first scratch, then `--cpu-oracle` per frame — verified on the test video: every frame encodes to a valid SVE1 record at oracle parity, within the upstream accuracy floors); `tools/vision_bench.py video` suite (cold/warm/understand against a live server — verified on the test instance: cold extraction + tower time, warm `0.0` frame-cache + row-cache hit, zero errors; the understand round is grounded in the frames — the model is the reasoning variant, so at small budgets the whole completion is `reasoning_content`, and the check counts the combined text). Perf figures from the test box stay out of `docs/RESULTS.md` per the shared-machine caveat (the box hosts production :8081); functional verification is what this row records. | `ffmpeg.rs`, `vision_req.rs` tests; `tools/vision_selftest_video.py`; `tools/vision_bench.py` (`video` cmd) |
| Legacy mirror — `serve/server.py` | **Implemented.** The legacy (slow-path reference) server reads video the same way: `serve/video.py` (ffmpeg/ffprobe frame extraction, mirroring `ffmpeg.rs`), video part intake (`video_url`/`input_video`/`video`) in `serve/frontend.py`, and the `prepare()` splice that expands the template's `<|video_pad|>` marker into one run of `<|video_pad|>` tokens per frame and hands the engine `vid_keys=`/`vid_frames=`/`vid_pad=` on the GENI line. At most one video per request; video plus images interleaved is fine. | `serve/video.py`, `serve/frontend.py`, `serve/server.py` |

**Legacy mirror note.** The legacy server's vision mechanism differs from the Rust server's
(`strata-vision` resident encoder / in-engine tower producing GENI embeddings, rather than the
Rust `@raw` wire), so the mirror extracts the video's frames server-side and feeds them through
the existing image-encoding path — each frame is encoded like a picture — rather than replicating
the Rust GENI wire. The temporal grouping the engine needs (`vid_keys`/`vid_frames`/`vid_pad`)
rides the same GENI line keys the Rust server emits, so the engine's M-RoPE t-advance groups the
frames identically. Performance is not a concern on this path; it is kept clear and functional.

**CI.** `talus-server` and `talus-model` are green (fmt, clippy `-D warnings`, all
test targets). The `talus-hip` device-test failures are pre-existing and unrelated —
`talus-hip`'s dependency closure (`hip-sys`, `talus-core-api`) does not compile
`talus-server`/`talus-model`, so those tests cannot be affected by this work.
