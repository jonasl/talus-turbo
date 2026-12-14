# Native Vision Support (`tk_vision` & `talus-server`)

Talus Turbo supports multimodal image inputs on OpenAI- and Anthropic-compatible API endpoints through an in-engine GPU vision tower (`src/vision/`, exported as `tk_vision_*` in `libtalus_kernels.so`), with an optional fallback to an external `strata-vision` encoder subprocess.

Both modes share the same server intake, image-token splicing, and `img_keys` conversation-cache identity. In **native mode** (`"vision": {"native": true, ...}`), images are sent to the engine as raw encoded bytes (`@raw` frames) and decoded, resized, and projected directly on the GPU inside `talus-cli`—eliminating temporary `.img`/`.sve` files, IPC round-trips, and subprocess management.

---

## 1. Usage Manual

### 1.1 Run Config (`talus-server`)

Add a `"vision"` object to your `talus-server` JSON config (`rust/crates/talus-server/src/config.rs`, `rust/crates/talus-server/src/vision.rs`). When `"vision"` is present, `talus-server` automatically passes `--vision` to the engine if it is not already in `args`.

#### Native mode (recommended)

```json
{
  "exe": "rust/target/release/talus-cli",
  "args": [
    "--native", "/models/Qwen3.8-Flash-Next/model.gguf",
    "--batch", "4",
    "--batch-mtp"
  ],
  "tokenizer": "/models/Qwen3.8-Flash-Next/tokenizer",
  "model_name": "qwen3.8-flash-next",
  "vision": {
    "native": true,
    "mmproj": "/models/Qwen3.8-Flash-Next/mmproj-F16.gguf"
  }
}
```

When `"native": true`:
- `exe` is not required (`strata-vision` is never spawned).
- `talus-server` injects `TALUS_VISION_MM=<mmproj>` and `TALUS_FN_RUST_VISION=1` into the engine environment (unless overridden in `"env"`).
- `talus-server` preserves `--batch`, `--slots`, and `--batch-mtp` flags in native mode: `talus-server`'s batch-slot scheduler (`rust/crates/talus-server/src/batch.rs`, `engine.rs`) has full support for native vision (`BGENI ... @raw`), and both single-session (`--batch 0`) and batched (`--batch N`) engine paths encode `@raw` frames via `tk_vision`. (Only the legacy Python `serve/server.py` strips `--batch`/`--slots`/`--batch-mtp` in native mode.)

#### Subprocess mode (`strata-vision`)

If `"native"` is omitted or `false`, `talus-server` spawns an external `strata-vision` / `strata-vision-hip` child process and exchanges SVE1 embedding files on disk:

```json
{
  "vision": {
    "native": false,
    "exe": "/path/to/strata-vision-hip",
    "mmproj": "/models/Qwen3.8-Flash-Next/mmproj-F16.gguf",
    "gpu": true,
    "cache_entries": 64
  }
}
```

#### `"vision"` configuration reference

| Field | Default | Applies to | Description |
|---|---|---|---|
| `native` | `false` | Both | `true` = in-engine `tk_vision` tower (`@raw`); `false` = `strata-vision` subprocess |
| `mmproj` | *required* | Both | Path to the GGUF vision projector (`out_dim` must equal the model's `n_embd`) |
| `exe` | *required if `!native`* | Subprocess | Path to `strata-vision` / `strata-vision-hip` binary |
| `min_tokens` | tower / child default | Both | Override minimum visual tokens per image for `smart_resize`. Native mode caveat: this changes only the server's prediction and token counting — the tower always resizes with its own bounds (see §2.2), and a prediction that drifts from the tower's is refused as a geometry-drift error |
| `max_tokens` | tower / child default | Both | Override maximum visual tokens per image for `smart_resize`. Same native-mode caveat as `min_tokens`: it does not shrink what the tower produces, so lowering it below the tower's bound makes large pictures fail with a geometry-drift error |
| `max_rows` | `16384` (engine default) | Native | Per-request admission cap on the total image rows of one request (`TALUS_VISION_MAX_ROWS` in the engine's environment; an explicit `"env"` entry wins). See "The per-request row cap" below |
| `cache_entries` | `64` | Both | LRU entry cap: grid geometry cache in native mode; `.sve` embedding cache in subprocess mode |
| `enc_timeout_secs` | `120` | Both | Timeout for `curl` image URL fetches (and per-`ENC` timeout in subprocess mode) |
| `gpu` | `false` | Subprocess | Pass `--gpu` to `strata-vision` child process |
| `threads` | unset | Subprocess | Thread count for CPU `strata-vision` |
| `ready_timeout_secs` | `300` | Subprocess | Startup `READY` timeout for the child process |
| `lib_dirs` | `[]` | Subprocess | Extra `LD_LIBRARY_PATH` entries for the child process |
| `cache_dir` | `<temp>/talus-vision-<pid>` | Subprocess | Directory for `.img` and `.sve` files |
| `model` | unset | Compat | Accepted and ignored (kept for `serve/server.py` config compatibility) |

#### The per-request row cap

Native-mode requests carry every picture of the conversation, so the engine admits a request only while its **total** picture rows stay under `TALUS_VISION_MAX_ROWS` (`vision.max_rows`, default 16384). Three consequences worth knowing before a long session dies on this:

- **Cached pictures count too.** The row cache (§2.6) saves the *encode*, not the *rows*: every picture's rows are placed in the prompt whichever way they were produced, so an all-cache-hit resubmission still spends its full total against the cap. Failing "with room left in the cache" is the cap, not the cache — the two budgets are independent (at width 2048 a row is 8 KiB, so the default 256 MiB row cache holds roughly 32768 rows while the admission cap sits at 16384).
- **Clients re-send history.** An agent conversation re-sends its earlier pictures on every turn; each tall screenshot costs up to the tower's per-image bound (4096 rows by default, §2.2), so a handful of screenshots can cross the cap even though no single picture is large.
- **The refusal is final for that request.** The engine answers `ERR` (HTTP 400) naming the total, the cap, and the remedies — fewer or smaller pictures, a fresh conversation, or a raised cap. Retrying the same pictures cannot succeed.

Raising the cap is cheap on unified-memory hardware: rows are host pages already counted by the pressure floor, and the real bound on prompt size remains the context window (`--max-context`) and KV pool, which the server budgets before the request leaves.

### 1.2 API Intake & Supported Formats

When `"vision"` is configured, `/v1/models` advertises `capabilities.images: true` and the server accepts image parts on:

- **OpenAI Chat Completions (`/v1/chat/completions`)**: `{"type": "image_url", "image_url": {"url": "..."}}` or `{"type": "image_url", "image_url": "..."}`.
- **OpenAI Responses (`/v1/responses`)**: `{"type": "input_image", "image_url": ...}`.
- **Anthropic Messages (`/v1/messages`)**: `{"type": "image", "source": {"type": "base64", "data": "..."}}` or `{"type": "image", "source": {"type": "url", "url": "..."}}`.

Supported image sources and formats:
- **Sources**: `data:` URLs (standard or URL-safe base64, padding optional), `http://` / `https://` URLs (fetched via `curl`), `file://` URIs, and local file paths.
- **Image containers**: **JPEG**, **PNG**, **BMP**, and **GIF** (first frame), decoded via vendored `stb_image`. **WebP** is explicitly rejected at intake with an HTTP 400 error explaining the supported formats.
- **When vision is not configured**: Any image, audio, or file content part is rejected with HTTP 400 (`code: "unsupported_content"` on OpenAI routes; `invalid_request_error` on `/v1/messages`).
- **Frame size limit**: `talus-cli`'s stdin reader accepts `@raw` binary frames up to `MAX_FRAME_BYTES` (`12 MiB`).

### 1.3 Engine Environment Variables

#### Core engine & diagnostics

| Variable | Default | Description |
|---|---|---|
| `TALUS_VISION_MM` | unset | Path to `mmproj` GGUF for the in-engine native tower (set automatically by `talus-server` when `vision.native: true`) |
| `TALUS_FN_RUST_VISION` | unset | `1` = allow the single-session Rust serve loop (`--batch 0`) to handle `--vision` `GENI` requests |
| `TALUS_VISION_MAX_ROWS` | `16384` | Maximum total image rows one request may carry (every picture counts, row-cache hits included); settable through the run config's `vision.max_rows` (§1.1). Above it the engine refuses the request with an actionable `ERR` — retrying cannot help |
| `TALUS_VISION_DUMP` | unset | Directory path; writes each native encode's output as `<16-hex-key>.sve` (SVE1 format) for parity debugging |
| `TALUS_VISION_MOCK` | unset | Directory of `<16-hex-key>.sve` files for `MockEncoder` (test seam for `@px` requests without running the GPU tower) |
| `TALUS_VISION_MOCK_MAX_ROWS` | `16384` | Per-request row cap for `MockEncoder` |
| `TALUS_FN_VISION_SAY` | unset | Logs `GENI` parse verdicts (`vision/geni/pixels/emb/frame`) on the Rust serve loop |

#### GPU tower tuning (`src/vision/vit_gpu.cu`)

| Variable | Default | Description |
|---|---|---|
| `TALUS_NPU_VISION` | `0` (opt-in) | `1` = offload `K=1152`/`4304` ViT projections (`attn_qkv`, `attn_out`, `ffn_up`, `ffn_down`) onto the XDNA2 NPU via `g_vit_npu_ops` (lazily opening `talus_npu_vit_aie2p.xclbin` under `PrefillNpu` without preempting active LLM prefill) to spare GPU CUs during concurrent decode; `0` (default) keeps GPU FP16 (`hpa16` avoids 27-layer `bfp16ebs8` error compounding and is faster on idle GPU) |
| `STRATA_VIT_FA` | `1` on `gfx1151` | `1` = fused WMMA flash attention (`k_attn_fa_gfx11`), `0` = batched score-matrix attention |
| `STRATA_VIT_BF16_AS_F16` | auto (`1` on `gfx1151`) | Hold BF16 projector weights as F16 for `hipBLAS` GEMMs (`0` keeps BF16) |
| `STRATA_VIT_HPA16` | `1` on `gfx1151` | Use F16/BF16 GEMM outputs with F32 accumulation (`gemm_opt16`), consumed directly by fused 16-bit epilogues (`k_qkv_rope<Y_*>`, `k_add_bias_res<Y_*>`, `k_bias_gelu_cast<Y_*>`, `k_add_bias_to<Y_*>`) without `k_widen16` FP32 roundtrips |
| `STRATA_VIT_HPA16_ATT` | `0` | Enable HPA16 on non-FA batched attention GEMMs |
| `STRATA_VIT_LT_SOL` | unset | Override hipBLASLt solution selection index when non-default (requires `STRATA_VIT_HIPBLASLT`, wired automatically by CMake when hipBLASLt is present, and `STRATA_VIT_LT=1`) |
| `STRATA_VIT_YIELD_LAYERS` | `4` | Synchronize the ViT HIP stream every `N` layers (`0` disables yielding) so concurrent decode streams are not blocked behind all 27 queued ViT layers without paying per-layer sync stalls during back-to-back vision batches |
| `STRATA_VIT_LOW_PRIO` | `0` | `1` = create the ViT HIP stream at low priority (off by default to prevent vision batch starvation behind active decode traffic) |
| `STRATA_VIT_PROF` | unset | Print per-encode tower timing and retry diagnostics (also disables periodic stream yielding during profiling) |

### 1.4 Building, Updating, and Testing

`strata_vision` (`src/vision/*.cpp`, `src/vision/vit_gpu.cu`) is compiled automatically when HIP or CUDA is enabled in `CMakeLists.txt` and whole-archived into `libtalus_kernels.so` so `tk_vision_*` symbols are always exported.

- **Full build**:
  ```bash
  ./build.sh
  ```
- **Updating `libtalus_kernels.so` next to `talus-cli`**: Never overwrite a live shared library in place with `cp` (truncating a mapped `.so` inode crashes running engines). Always replace atomically with `install`:
  ```bash
  install -m 755 build/libtalus_kernels.so rust/target/release/
  ```
- **Standalone tower selftest & CPU parity check**:
  ```bash
  ./build/talus-vision-selftest --mmproj /path/to/mmproj.gguf --cpu-oracle image.png out.sve
  ```
  `--cpu-oracle` compares GPU output against the F32 reference tower (`VitRef`) and reports the maximum elementwise delta; `--no-warm` skips the `2048x2048` startup warm-up; `--emit-pixels <raw>` writes the `smart_resize`'d RGB8 buffer.
- **Server load & interference harness**:
  ```bash
  python3 tools/vision_bench.py smoke
  python3 tools/vision_bench.py suite --reps 40 --json-out artifacts/vb.json
  ```

---

## 2. Architecture & Design

### 2.1 End-to-End Request Flow

```
Client (OpenAI / Anthropic JSON)
  │
  ▼
talus-server (frontend.rs → server.rs → vision.rs → batch.rs / engine.rs)
  ├─ Decode data URL / fetch URL (curl) / read file; sniff JPEG/PNG/BMP/GIF (reject WebP)
  ├─ Hash image bytes → 16-hex SHA-256 prefix (`img_keys`)
  ├─ Query `VGEOM` once per engine process → `(align, min_tokens, max_tokens)`
  ├─ Predict resized grid via `smart_resize` → expand `<|vision_start|><|image_pad|>...<|vision_end|>`
  └─ Schedule solo (`GENI`) or batch slot (`BGENI`) with `img_keys=... img_px=... img_bytes=... @raw` + raw bytes
  │
  ▼
talus-cli stdin reader (rust/crates/talus-model/src/qwen4exp/vision.rs)
  ├─ `frame_len()` / `read_frame()` reads exact `sum(img_bytes)` after `GENI` or `BGENI`
  └─ Encodes `@raw` / `@px` via `tk_vision` (zero-copy `MappedRows` via `hipHostMallocMapped`):
       ├─ Rust serve loop (`--batch 0` & `--batch N`, `engine.rs`): `VisionWorker` → `NativeEncoder::encode_one_{raw_,}mapped` → `tk_vision_encode_{raw_,}dev` → `Arc<MappedRows>` (`VisionRowCache` + `UploadedPictures` / `DevicePictures`)
       └─ Legacy C++ `--batch N` fallback (`generate.cpp`): `take_frame` → `tk_vision_encode_raw` → `sp.embd_rows`
  │
  ▼
LLM Prefill (`prefill.rs` / `prefill.cpp`)
  └─ Merges image rows into `m.emb` at `<|image_pad|>` positions, applies M-RoPE, runs hybrid GPU/NPU prefill
```

### 2.2 Single-Sourced Geometry (`VGEOM` & `smart_resize`)

To place the exact number of `<|image_pad|>` tokens and compute conversation-cache prefix lengths *before* submitting to the engine, `talus-server` needs the projector's grid alignment (`align = patch * merge`) and token bounds (`min_tokens`, `max_tokens`):

1. Once per engine process, `StdioSubprocessEngine::vgeom()` sends `VGEOM\n` between requests.
2. Whichever engine loop is active (single-session `engine.rs` or `--batch` `generate.cpp`) responds with `VGEOM <align> <min_tokens> <max_tokens>` read from `tk_vision_info` (or `ERR VGEOM: ...` if no native tower is configured).
3. `talus-server/src/vision.rs` parses the image header dimensions (`image_size`) and runs `smart_resize`, an exact port of `src/vision/image_prep.cpp`'s arithmetic.
4. `talus-server` sends both the predicted pixel dimensions (`img_px=w1xh1,...`) and the raw compressed image bytes (`img_bytes=n1,... @raw`). Inside the engine, `NativeEncoder::encode_raw` verifies that the tower's prepared grid `(nx * align, ny * align)` matches `img_px` and fails explicitly on any geometry drift.

Because geometry is queried from the engine and validated per request, changing `mmproj` never requires hardcoding projector bounds in `talus-server`.

The token bounds themselves are the tower build's: `VitGeometry` defaults (`src/vision/vit_geometry.h`) are `min_tokens = 8`, `max_tokens = 4096` per picture, and `vit_geometry_from_gguf` reads no token-bound keys from the mmproj — so every tower resizes each picture to at most 4096 rows regardless of which mmproj is loaded. This is why the run config's `min_tokens` / `max_tokens` cannot shrink native-mode output (§1.1): `tk_vision_encode_raw` always prepares with the tower's own bounds, and a server prediction made under different bounds fails the drift check instead of producing a smaller picture.

### 2.3 Wire Protocol (`@raw`, `@px`, and `SVE1`)

The engine stdin protocol (`rust/crates/talus-model/src/qwen4exp/cli.rs`, `vision.rs`, `src/program/generate.cpp`) supports three image carrier forms on `GENI` and `BGENI`:

- **`@raw` (native production path)**:
  ```
  GENI <max_new> [opts...] img_keys=<hex,...> img_px=<WxH,...> img_bytes=<len,...> @raw <token_ids>
  <raw encoded bytes of image 1><raw encoded bytes of image 2>...
  ```
  `BGENI <slot> <max_new> ... @raw <token_ids>` uses the same trailing binary frame. `frame_len()` recognizes both `GENI ` and `BGENI ` so the Rust stdin reader consumes the binary payload before the engine's batch scheduler rewrites `BGENI` into `GENI` for admission.
- **`@px` (in-process resized RGB8 path)**:
  Carries `img_px=<WxH,...> @px` followed by back-to-back row-major `RGB8` bytes (`sum(W * H * 3)`). Supported by `tk_vision_encode` and `MockEncoder` (`TALUS_VISION_MOCK`).
- **SVE1 file path (subprocess path)**:
  Points to a combined SVE1 file written by `strata-vision`. Each record starts with `int32_t[5]{0x31455653 ("SVE1"), n, nx, ny, out_dim}` followed by `n * out_dim` row-major `float32` embeddings. `TALUS_VISION_DUMP` writes the exact same format so native output can be diffed bit-for-bit against `strata-vision` / `talus-vision-selftest`.

### 2.4 Batching & Engine Execution Paths

The Rust server (`talus-server`) provides full continuous batching (`--batch` / `--slots`, `--batch-mtp`) for native vision via `rust/crates/talus-server/src/batch.rs` and `engine.rs`:
- `talus-server` routes `BT`/`BDONE` per slot on a dedicated reader thread, selects slots by held conversation prefix and group economics (`pick_slot`), admits vision requests with `BGENI ... @raw` + binary frame, and supports `parallel_solo` hand-overs and `BYIELD` mid-read preemption alongside text requests.
- Because `BPREFILL` (zero-copy slot-resident prefill) is currently restricted to requests without image embeddings (`req.embeddings.is_none()`), `talus-server` admits vision requests on batch slots via `BGENI`, while concurrent text slots continue decoding between/alongside admissions.

Inside the engine (`talus-cli`), `@raw` encoding works in both execution configurations:

- **Rust serve loop (`--batch 0` and `--batch N`, `rust/crates/talus-model/src/qwen4exp/engine.rs` & `vision.rs`)**:
  - When the Rust serve loop is active (single-session with `TALUS_FN_RUST_VISION=1`, or `--batch N` with the Rust loop), `VisionWorker` offloads `@raw`/`@px` decoding and `VitGpu` execution onto a dedicated `"talus-vision"` worker thread so active decode slots continue stepping while images encode.
  - `NativeEncoder` loads `tk_vision_*` via `dlsym(RTLD_DEFAULT, ...)`, allocates `Arc<MappedRows>` (`hipHostMallocMapped | hipHostMallocCoherent`) in `VisionRowCache` and `UploadedPictures`, and calls `tk_vision_encode_raw_dev` / `tk_vision_encode_dev` so `VitGpu` writes embeddings straight into unified-memory mapped pointers without host D2H copies, `hipMalloc` staging, or `hipDeviceSynchronize()` on drop.
  - `NativeEncoder::floor_claim()` adds `round_up_256MiB(device_bytes) + 512 MiB` to `talus_mem::pressure`'s `MemAvailable` admission floor so unified memory reservations account for the resident tower and host working set.
- **Legacy C++ `--batch N` path (`src/program/generate.cpp`)**:
  - When `o.batch > 0` runs on the C++ serve loop fallback, `vision_native_ensure()` lazily calls `tk_vision_load` on the first `VGEOM` or `@raw` request, slices each picture by `img_bytes`, calls `tk_vision_encode_raw`, and feeds `PictureRows::HostTable` (`sp.embd_rows`) into `prefill.rs`.

#### Encode accounting (`VMS`)

Whichever path runs the tower — `generate.cpp`'s intake (both transports) or the Rust serve loop — the engine speaks the encode's cost on its own line before the prompt read starts: `VMS <-1|slot> <ms> [<prep_ms>]`, milliseconds spent decoding, resizing, and projecting this request's pictures (`-1` marks the pipe's own control stream; a numbered line routes to that batch slot's reader).  The optional third field is the tower's own decode+resize share of the total — the split `tk_vision_last_phase_ms` reports per handle — present exactly when a picture entered the tower on this request, so a row-cache intake and an SVE-file request keep speaking the bare two-field line.  Because a hand-off leg can complete after its slot's consumer is gone, both numbers ride the request's own `DONE` as well, as trailing `vision_ms=<ms>` and `vision_prep_ms=<ms>` tokens — every DONE parser takes the tokens in preference to the line, so the fields are never lost to routing, and never counted twice. `talus-server` folds them into the request's timings as `usage.timings.vision_ms` and `usage.timings.vision_prep_ms` — alongside `prompt_ms` and `decode_ms` in the response and in its `/history` rows — summing them across legs when a request re-intakes. `vision_ms` is full-scope (`@raw`: decode, resize, and tower together); `vision_ms - vision_prep_ms` is the figure an engine started from already-resized pixels pays, which is what makes the two comparable against each other without either side guessing the other's entry point. Text-only requests never see the line, and therefore never carry the fields. `TALUS_FN_VISION_MS=1` mirrors each line to the engine's stderr for tracing.

The `@raw` path pairs this with a **row cache** (`--vision-rows-mib`, host MiB, default 256): `VisionRowCache` retains each picture's `Arc<MappedRows>` (`hipHostMallocMapped`) under the server's picture key (#2228), so a repeat sighting of a picture — a cached verbatim resend, a multi-turn re-reference, or a retried request — reuses the mapped device pointer directly with zero GPU encode or copy (`VMS` reflects only the cache hit lookup). `--vision-rows-mib 0` turns the cache off, restoring encode-every-time behavior bit for bit.

#### Residency accounting (`VROW`)

Because the row cache's pages and the tower's residency are host-backed on the APU, the cache reports what the vision path holds in unified memory on its own line: `VROW <row_bytes> <row_cap> <entries> <hits> <tower_bytes> <floor_bytes>`, bytes throughout. The engine emits it once its first measured claim exists - a tower loaded, or the row cache having capacity at all, which the subprocess encoder's mode has without ever holding an engine-side tower - and again on every event that moves the cache's footprint or its hit count (an admission with its evictions, and a served hit), so a reader's copy never needs a clock of its own to stay current. The line is unsolicited and instance-level like `POOL`: `talus-server`'s stdout router intercepts it into an engine-side cell - captured pre-READY too, since the tower loads during init - and publishes it in `/v1/talus/status`'s `vision` object beside the server's own picture-cache counts, their store kind (`picture_store`: `ram` geometry in native mode, `files` for a subprocess encoder, whose directory the server walks and reports as `picture_bytes`), and encoder mode. The residency figures are engine-side measurements end to end; a cache entry spares an encode pass in either mode and costs disk only as `files`. `talus-tui` renders the object as a gauge line in the KV row's geometry: the row cache's utilisation carries the bar, while its counters, the tower's hold and the admission fence it raises, and the picture cache ride the face's bracket in that degradation order, the tower's two figures stated as one held/fenced pair. A per-request `vision` column in Recent draws from the `vision_ms` history field. Where no claim has been measured yet the fields stay absent: absence never reads as a zero. Only the Rust serve loop speaks the line; the legacy C++ `--batch N` fallback leaves the surface dark until it learns the line too.

### 2.5 C ABI (`tk_vision`) & Relocated Vision Tower (`src/vision/`)

`src/vision/tk_vision.{h,cpp}` exposes seven functions from `libtalus_kernels.so`:

- `tk_vision_load(mmproj, max_patches, err, errlen)`: Opens the GGUF (`gguf_lite.cpp`), validates projector geometry (`vit_geometry.cpp`), uploads weights to GPU (`VitGpu::load`), and executes a synthetic `2048x2048` (`4096`-token) warm-up encode so the growable GPU work arena is allocated at load rather than on the first request.
- `tk_vision_info(v, out8)`: Returns `(out_dim, layers, width, patch, merge, align, min_tokens, max_tokens)` and total device bytes held (weights + arena).
- `tk_vision_encode(v, rgb, w, h, rows, nx, ny, err, errlen)`: Normalizes and encodes pre-resized `RGB8` pixels into a host buffer.
- `tk_vision_encode_raw(v, data, n, rows_out, nfloats, nx, ny, err, errlen)`: Decodes JPEG/PNG/BMP/GIF via `stb_image`, applies `smart_resize` + bicubic resize + normalization (`image_prep.cpp`), runs `VitGpu::encode`, and returns a pointer into handle-owned scratch.
- `tk_vision_encode_dev(v, rgb, w, h, dst_dev, nx, ny, err, errlen)`: Zero-copy device-target variant of `tk_vision_encode` (`VitGpu::encode_to_dev`), writing final embeddings directly into a caller-supplied device pointer (such as a `hipHostMallocMapped` `MappedRows` buffer) on the tower's HIP stream.
- `tk_vision_encode_raw_dev(v, data, n, alloc_dev, alloc_ctx, nfloats, nx, ny, err, errlen)`: Zero-copy device-target variant of `tk_vision_encode_raw` (`VitGpu::encode_to_dev`) that invokes the caller's `tk_vision_alloc_dev_fn` callback once `smart_resize` dimensions are known so embeddings land directly in the allocated mapped buffer.
- `tk_vision_destroy(v)`: Releases the tower, weights, and device arena.

#### Supported tower family & execution pipeline

`vit_geometry_supported()` targets the **`qwen3vl_merger`** projector family (`LayerNorm`, `GELU-tanh`, fused `attn_qkv`, non-gated FFN, `merge = 2`, `window_pattern = 0`, no deepstack outputs, `head_dim % 4 == 0` with `kVitGpuMaxHeadDim = 96` in `vit_gpu.h`).

For each picture, `src/vision/` executes:
1. **Host image preparation (`image_prep.cpp`)**: `stb_image` RGB8 decode → HF `smart_resize` with Pillow-compatible 22-bit fixed-point bicubic resampling (`a = -0.5`) → `PAD_CEIL` canvas padding → planar CHW `float32` normalization.
2. **Patch embedding (`vit_gpu.cu`)**: Rearranges patches into `2x2` spatial merge order (`dy`-outer, `dx`-inner; `2` temporal patch taps summed at load time) using a reusable pinned host patch-matrix buffer (`h_pm`) to avoid per-encode `cudaStreamSynchronize` stalls, and runs a `[N, 768] x [768, width]` GEMM + bias + bilinear-resized learned position table (`v.position_embd.weight`).
3. **Transformer blocks on a low-priority non-blocking stream**: On HIP, `VitGpu` creates `m.stream` with `hipStreamCreateWithPriority(..., hipStreamNonBlocking, lo)` and yields between layers (`cudaStreamSynchronize(m.stream)` when `!STRATA_VIT_PROF`) so high-priority LLM decode streams do not stall behind queued ViT layers. Each of the `layers` pre-norm blocks runs `k_layernorm` → fused QKV GEMM (`gemm_opt16`) → `k_qkv_rope<Y_*>` (2D half-split RoPE + `1 / sqrt(head_dim)` scaling directly from 16-bit GEMM output) → tiled WMMA flash attention (`k_attn_fa_gfx11` on `gfx11` or batched attention) → `attn_out` + `k_add_bias_res<Y_*>` → `k_layernorm` → `ffn_up` → `k_bias_gelu_cast<Y_*>` → `ffn_down` + `k_add_bias_res<Y_*>`. Weights are stored as `BF16` or `F16` (`Q8_0` unpacked to `F16`, `F32` converted to `BF16`; on `gfx1151`, `HPA16` computes `hipBLAS` products with 16-bit outputs and `F32` accumulation, consumed directly by the fused epilogues without `k_widen16` FP32 roundtrips).
4. **Post-norm & spatial merger**: `v.post_ln`, then concatenates each `2x2` block (`4 * width` features) through `mm.0` → `k_bias_gelu_cast<Y_*>` → `mm.2` → `k_add_bias_to<Y_*>`, emitting `n = (w / align) * (h / align)` row-major `float32` embeddings of width `out_dim` directly into `dst_dev` (or host output) for M-RoPE placement and LLM prefill.

### 2.6 Caching Strategy

Native mode separates grid geometry caching, in-engine zero-copy row caching, and LLM KV prefix reuse:
- **Server-side grid cache (`talus-server/src/vision.rs`)**: Caches the predicted `(n, nx, ny)` grid per `img_keys` (capped by `cache_entries`), avoiding repeated `smart_resize` header/grid work across turns without retaining image pixels or embeddings in the HTTP server.
- **Engine-side `VisionRowCache` (`--vision-rows-mib`, default 256 MiB)**: Retains encoded `Arc<MappedRows>` (`hipHostMallocMapped`) keyed by `img_keys` inside `talus-cli` so repeated image sightings reuse zero-copy mapped device pointers directly (`VMS` records the cache hit without re-running `VitGpu`).
- **LLM prefix / conversation cache**: Keyed on `img_keys` alongside token prefixes so repeated turns or cached prefixes skip re-running LLM prefill on those image positions.
