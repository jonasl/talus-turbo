# Benchmark Suite (OpenAI-Compatible Apples-to-Apples)

Reproducible benchmark suite for comparing any OpenAI-compatible `/v1/chat/completions`
endpoint (Talus Turbo, upstream Talus, gufo, llama.cpp, Strata, vLLM, SGLang, Ollama,
etc.) on identical prompts, identical endpoints, and identical client-side SSE timing
definitions.

## Why Client-Side SSE Timing (`client_sse`)

Different inference servers define internal `timings` fields differently (some exclude
HTTP, chat-template rendering, tokenization, vision encoding, or detokenization; others
omit `timings` completely). To guarantee a fair apples-to-apples comparison:

- **All benchmarks use `/v1/chat/completions` with `stream: true` and
  `stream_options: {"include_usage": true}`** (auto-discovering the model ID via
  `GET /v1/models` and gracefully stripping non-standard optional fields such as
  `cache_prompt` or `chat_template_kwargs` if a strict OpenAI server rejects them).
- **Primary headline metrics are measured identically on the client from SSE token
  arrival timestamps**:
  - `ttft_ms`: client wall time from request send to the first non-empty token delta
    (`content`, `reasoning_content`, `reasoning`, or `tool_calls`).
  - `decode_ms`: client wall time from the first non-empty delta to the **last**
    non-empty delta (excluding trailing `[DONE]` / connection-close overhead).
  - `tg_tps`: `(completion_tokens - 1) / (decode_ms / 1000)` — exact inter-token
    decode throughput (`1 / mean_ITL`), aggregated token-weighted across mixes and
    multi-prompt depth offsets.
  - `pp_tps`: `prompt_tokens / (ttft_ms / 1000)` — effective prompt processing rate.
  - `agg_tps` (parallel / vision batch): `sum(completion_tokens) / wall_s` from
    earliest concurrent request send to latest completion.
- **Cold prompt cache busting**: Cold depth prompts (`chatdepth.py`) and cold parallel
  runs prepend a short unique nonce (`[bench-cold-NNN]`) in addition to passing
  `cache_prompt: false`, so engines with automatic prefix caching cannot falsely cache
  cold prefill runs. Calibration runs on a disjoint tail slice of the corpus.
- **Server diagnostics preserved**: Whenever an endpoint emits llama.cpp/Talus-style
  `timings` or `usage.timings`, server-internal figures (`srv_tg_tps`, `srv_pp_tps`,
  `ttft_srv_ms`, `accept`, `vision_ms`, `cache_n`) are saved alongside the client
  metrics in `results.jsonl` and `summary.json` without biasing primary scores.

## Scripts

| Script | What it measures |
|---|---|
| `run_suite.py --label L --url U [opts]` | Top-level runner: 1-request warmup + `bench27` + `chatdepth` + `bench_parallel` + `bench_vision`. Writes `results.jsonl`, `summary.json`, and `summary.md` under `bench/results/<label>-<UTC>/`. |
| `bench27.py LABEL [chat,code,edit]` | Decode mixes via `/v1/chat/completions`: sampled `chat` (6 prompts), greedy `code` (6 prompts), greedy `edit` (3 C++ source edits). |
| `chatdepth.py LABEL 2000,32000` | Universal `/v1/chat/completions` depth benchmark: `pp2k`/`pp32k`, 12/8-prompt `tg2k`/`tg32k` (`DEPTH_OFFSETS`), and `c_warm` (~300 new tokens after 32K cached turn). |
| `bench_parallel.py LABEL [1,2,4,8]` | Barrier-released concurrent chat bursts (`PARALLEL_MODE=repeat\|cold\|shared_prefix`): `agg_tps`, `per_req_tps_med`, `ttft_p50_ms`, `ttft_p95_ms`, and round-0 `ttft_cold_p95_ms`. |
| `bench_vision.py LABEL [solo,batch]` | Multimodal `image_url` requests: solo cold vs warm median (`agg_warm_med`) and concurrent batch x4 (`VISION_VARY=1` distinct images or `0` shared image). |
| `compare_runs.py A.json B.json [C.json ...]` | 2-run delta + noise-band verdict table, or multi-run side-by-side table (`--table`, automatic for `>= 3` files) with bold winner highlighting and methodology mismatch warnings. |
| `bench.py LABEL 2000,32000` | Shared transport library + legacy Talus `/tokenize` + `/completion` depth driver (`--depth-via completion`). |

## Usage

```bash
# Run the full apples-to-apples suite against any OpenAI-compatible server:
python3 bench/run_suite.py --label talus_turbo --url http://127.0.0.1:8081

# Run against another server (e.g. gufo, llama.cpp, vLLM, SGLang):
python3 bench/run_suite.py --label gufo --url http://127.0.0.1:8090

# Pin exact chars/token ratio for byte-identical depth prompts across engines:
python3 bench/run_suite.py --label vllm --url http://127.0.0.1:8000/v1 --chars-per-tok 3.85

# Fast probe (chat + code + offset-0 2K/32K + parallel + vision):
python3 bench/run_suite.py --label probe --url http://127.0.0.1:8081 --probe

# Text-only endpoint (skip vision):
python3 bench/run_suite.py --label text_only --url http://127.0.0.1:8000/v1 --no-vision

# Compare two runs (delta % + noise-band verdicts):
python3 bench/compare_runs.py bench/results/gufo-*/summary.json bench/results/talus_turbo-*/summary.json

# Compare 2+ runs side-by-side with bold winner highlighting:
python3 bench/compare_runs.py --table \
  bench/results/strata-*/summary.json \
  bench/results/gufo-*/summary.json \
  bench/results/talus_turbo-*/summary.json
```

## Key Environment Variables

| Env | Meaning |
|---|---|
| `BENCH_URL` / `TALUS_URL` / `OPENAI_BASE_URL` | Target server base URL (with or without `/v1`). |
| `BENCH_MODEL` / `TALUS_MODEL` | Override model ID (otherwise auto-discovered from `GET /v1/models`). |
| `BENCH_API_KEY` / `OPENAI_API_KEY` / `TALUS_API_KEY` | Bearer API key. |
| `CHATDEPTH_CHARS_PER_TOK` | Pin chars/token ratio in `chatdepth.py` for byte-identical depth prompts. |
| `DEPTH_OFFSETS` | Multi-prompt corpus offsets (default: 12 prompts at 2K, 8 at 32K). |
| `PARALLEL_MODE` | `repeat` (default, exercises cache on rounds 1+), `cold` (unique nonce per slot/round), or `shared_prefix` (shared system prompt + unique user turns). |
| `PARALLEL_ROUNDS`, `PARALLEL_MAX_TOKENS`, `PARALLEL_SIZES`, `PARALLEL_THINKING` | Parallel benchmark knobs (defaults `3` / `256` / `mixed` / `0`). |
| `VISION_IMAGE`, `VISION_CACHE_DIR`, `VISION_SOLO_ROUNDS`, `VISION_BATCH_ROUNDS`, `VISION_BATCH_CONCURRENCY`, `VISION_VARY`, `VISION_THINKING` | Vision benchmark knobs (`VISION_CACHE_DIR` defaults to `bench/.cache`). |

## Gemma-4 optimization targets (gufo baseline, 2026-12-12)

The performance goal for the `gemma4` engine work: match or beat the
competing engine ("gufo", MIT — see `~/src/gemma4-gufo-extension`, ports
need attribution in `THIRD_PARTY_NOTICES.md`) on the same GGUF
(`gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`) and hardware (Strix Halo gfx1151),
measured with this suite (`run_suite.py --label gemma4 --url ...`, run
2026-12-12, results `gemma4-20261212-040731`):

| metric | target (tok/s or ms) | notes |
|---|---|---|
| chat decode | ≥ 50.9 tok/s | MTP spec on; adaptive draft width is the lever |
| code / edit decode | ≥ 41.0 / 40.3 tok/s | |
| pp2k prompt | ≥ 3330 tok/s | **the dominant gap** (~4x over P4's ~870) — needs a fundamentally faster prefill GEMM path, not more chunk tuning |
| pp32k prompt | ≥ 2480 tok/s | same path |
| tg2k / tg32k decode | ≥ 43.4 / 33.5 tok/s | depth-robust decode |
| c_warm TTFT | ≤ 269 ms | prefix-cache hit path |
| parallel x1/x2/x4/x8 agg | ≥ 38.6 / 66.0 / 85.9 / 136.1 tok/s | requires multi-slot serving (engine is single-sequence v1) |
| vision solo / batch x4 | 48.8 / 61.5 tok/s | requires a vision tower (engine currently text-only) |

Rules of engagement: every optimization must keep the quality gates green
(greedy identity suite where bitwise, needles to depth 4000, multi-turn),
carry a kill switch when it moves numerics, and be re-measured with this
suite before/after. Numbers in Markdown docs still go through
`tools/check_claims.py` release placeholders; this table records the
external competitor's published run as the target, not our results.

The execution plan (gap analysis vs gufo's source + our qwen4exp/laguna
machinery, ranked work items) lives in `docs/GEMMA4-PERF-PLAN.md`.
