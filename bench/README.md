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
