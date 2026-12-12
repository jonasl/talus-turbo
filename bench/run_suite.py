#!/usr/bin/env python3
"""Universal apples-to-apples benchmark suite for any OpenAI-compatible chat endpoint.

Runs all four benchmark modules over standard `/v1/chat/completions` streaming and computes
all headline speed/latency metrics client-side from SSE token arrival timestamps (`client_sse`)
so engines with different internal timing semantics (Talus, gufo, llama.cpp, Strata, vLLM,
SGLang, Ollama, OpenAI, etc.) are compared strictly apples-to-apples.

usage:
  run_suite.py --label NAME --url http://127.0.0.1:8081 [options]

Key options:
  --label L             run label (default "suite")
  --url U               server base URL (with or without /v1; default env BENCH_URL/TALUS_URL)
  --model M             explicit model id (default: auto-discovered from GET /v1/models)
  --api-key K           Bearer API key (default: env BENCH_API_KEY/OPENAI_API_KEY/TALUS_API_KEY)
  --out DIR             output dir (default: bench/results/<label>-<UTC stamp>)
  --quick               skip depth cells and edit mix (fast smoke/A/B check)
  --probe               fast depth probe (offset 0 only) + chat,code + parallel + vision
  --depth-via MODE      chat (default, universal /v1/chat/completions), completion (legacy Talus
                        /tokenize+/completion), or auto
  --chars-per-tok F     pin chatdepth chars/token ratio for byte-identical prompts across engines
  --parallel-levels L   comma-separated concurrency levels (default "1,2,4,8")
  --parallel-mode M     repeat (default), cold, or shared_prefix
  --no-vision           skip vision benchmarks
  --no-warmup           skip the 1-request warmup before timed runs
"""
import argparse, json, os, subprocess, sys, time, urllib.request

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(BENCH_DIR)
sys.path.insert(0, BENCH_DIR)

DEFAULT_DEPTH_OFFSETS = (
    "0,30000,60000,100000,130000,160000,200000,230000,260000,300000,330000,360000;"
    "16000:0,50000,100000,150000,200000,250000,300000,340000"
)


def git_head():
    try:
        out = subprocess.run(
            ["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def _endpoint_present(url, path, body, api_key):
    try:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        req = urllib.request.Request(
            url.rstrip("/") + path, data=json.dumps(body).encode(), headers=headers
        )
        resp = urllib.request.urlopen(req, timeout=15)
        resp.close()
        return True
    except Exception as e:
        code = getattr(e, "code", None)
        if code == 404:
            return False
        return code is not None


def engine_supports_completion_depth(url, api_key):
    return (
        _endpoint_present(url, "/tokenize", {"content": "x"}, api_key)
        and _endpoint_present(url, "/detokenize", {"tokens": [1]}, api_key)
        and _endpoint_present(url, "/completion", {}, api_key)
    )


def canary(bench_mod, norm_url, tag):
    """Fixed short decode probe so a results dir self-reports machine contention.

    This box co-hosts production serving; a canary around each phase records
    whether the engine was contended when its rows were measured (a low canary
    tg_tps means the phase numbers are not clean-machine baselines).
    """
    try:
        t0 = time.time()
        r = bench_mod.chat_post_ttft(
            [{"role": "user", "content": "Reply with the single word: ok"}],
            max_tokens=32,
            temperature=0.0,
            enable_thinking=False,
            url=norm_url,
        )
        dt = time.time() - t0
        c = r.get("_client") or {}
        return {"tag": tag, "tg_tps": c.get("tg_tps"), "e2e_tps": c.get("e2e_tps"),
                "wall_ms": int(dt * 1000)}
    except Exception as e:
        return {"tag": tag, "error": str(e)[:160]}


def run_child(script, args, env_extra, logf):
    env = dict(os.environ)
    env.update(env_extra)
    cmd = [sys.executable, os.path.join(BENCH_DIR, script)] + args
    print("[suite] running:", " ".join(cmd), flush=True)
    proc = subprocess.run(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    for line in (proc.stdout or "").splitlines():
        print("[suite]   " + line[:400], flush=True)
        logf.write(line + "\n")
    return proc.returncode


def med(v):
    v = sorted(x for x in v if x is not None)
    return v[len(v) // 2] if v else None


def _depth_key(prefix, nominal):
    """Map nominal depth (e.g. 2000 -> '2k', 32000 -> '32k', 512 -> '512')."""
    if nominal and nominal >= 1000 and nominal % 1000 == 0:
        return f"{prefix}{nominal // 1000}k"
    return f"{prefix}{nominal}"


def summarize(results_path, meta):
    """Fold results.jsonl into a clean machine-comparable summary.json."""
    cells = {
        "decode": {},
        "prompt": {},
        "prompt_first": {},
        "decode_depth": {},
        "decode_depth_med": {},
        "ttft": {},
        "parallel": {},
        "vision": {},
        "server_diag": {},
    }
    errors = []
    with open(results_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            test = rec.get("test")
            if test in ("chat", "code", "edit"):
                cells["decode"][test] = {
                    "tg_tps": rec.get("tg_tps"),
                    "srv_tg_tps": rec.get("srv_tg_tps"),
                    "itl_med_ms": rec.get("itl_med_ms"),
                    "accept": rec.get("accept"),
                    "tokens": rec.get("tokens"),
                    "ttft_med_ms": rec.get("ttft_med_ms"),
                    "ttft_p95_ms": rec.get("ttft_p95_ms"),
                    "ttft_srv_med_ms": rec.get("ttft_srv_med_ms"),
                }
            elif "runs" in rec and isinstance(rec.get("runs"), list):
                # Depth record (chatdepth.py or bench.py)
                if rec.get("chars_per_tok") is not None:
                    meta["chars_per_tok"] = rec["chars_per_tok"]
                for run in rec["runs"]:
                    d = run.get("depth") or 0
                    key = "pp2k" if d < 8000 else "pp32k"
                    cells["prompt_first"][key] = run.get("pp_tps")
                    cells["prompt"].setdefault(key, run.get("pp_tps"))
                    if run.get("ttft_ms") is not None:
                        cells["ttft"].setdefault(key, []).append(run["ttft_ms"])
                warm = rec.get("warm") or {}
                if warm.get("ttft_ms") is not None:
                    cells["ttft"]["c_warm"] = warm["ttft_ms"]
                    if warm.get("ttft_srv_ms") is not None:
                        cells["server_diag"]["c_warm_srv_ms"] = warm["ttft_srv_ms"]
                mp = rec.get("mp") or {}
                for a in mp.get("agg") or []:
                    nom = a.get("depth_nominal")
                    if not nom:
                        continue
                    pk = _depth_key("pp", nom)
                    tk = _depth_key("tg", nom)
                    # Multi-prompt aggregate supersedes single offset-0 sample for stable pp2k/pp32k.
                    if a.get("pp_tps") is not None:
                        cells["prompt"][pk] = a["pp_tps"]
                    if a.get("ttft_med_ms") is not None:
                        cells["ttft"][pk] = a["ttft_med_ms"]
                    cells["decode_depth"][tk] = a.get("tg_tps")
                    cells["decode_depth_med"][tk] = a.get("tg_tps_med")
                    if a.get("srv_pp_tps") is not None:
                        cells["server_diag"][pk + "_srv_tps"] = a["srv_pp_tps"]
                    if a.get("srv_tg_tps") is not None:
                        cells["server_diag"][tk + "_srv_tps"] = a["srv_tg_tps"]
            elif test == "parallel_agg":
                cells["parallel"][str(rec.get("concurrency"))] = rec.get("agg")
            elif test == "vision_solo":
                cells["vision"]["solo"] = {
                    "agg": rec.get("agg"),
                    "cold_first": rec.get("agg_cold_first"),
                    "warm_med": rec.get("agg_warm_med"),
                }
            elif test == "vision_batch":
                cells["vision"]["batch"] = {
                    "agg": rec.get("agg"),
                    "concurrency": rec.get("concurrency"),
                }
    if not cells["decode"] and not cells["prompt"]:
        errors.append("no records parsed from results")
    ttft_flat = {
        k: (med(v) if isinstance(v, list) else v) for k, v in cells["ttft"].items()
    }
    meta["cells"] = cells
    meta["ttft"] = ttft_flat
    meta["errors"] = errors
    return meta


def md_table(meta):
    c = meta["cells"]
    t = meta.get("ttft") or {}
    rows = []

    def add(name, val, unit=""):
        rows.append((name, val, unit))

    for mix in ("chat", "code", "edit"):
        d = c["decode"].get(mix) or {}
        if not d:
            continue
        add(f"{mix} decode tok/s", d.get("tg_tps"), "tok/s")
        add(f"{mix} TTFT med", d.get("ttft_med_ms"), "ms")
        add(f"{mix} TTFT p95", d.get("ttft_p95_ms"), "ms")
        if d.get("accept") is not None:
            add(f"{mix} draft accept", d.get("accept"), "")

    for k in sorted(c["prompt"], key=lambda x: (len(x), x)):
        add(f"{k} prompt tok/s", c["prompt"].get(k), "tok/s")
        if t.get(k) is not None:
            add(f"{k} TTFT med", t.get(k), "ms")

    for k in sorted(c["decode_depth"], key=lambda x: (len(x), x)):
        add(f"{k} decode tok/s", c["decode_depth"].get(k), "tok/s")

    if t.get("c_warm") is not None:
        add("c_warm TTFT", t.get("c_warm"), "ms")

    for lvl in sorted(c["parallel"], key=lambda x: int(x)):
        a = c["parallel"][lvl] or {}
        add(f"parallel x{lvl} agg tok/s", a.get("agg_tps"), "tok/s")
        add(f"parallel x{lvl} per-req tok/s", a.get("per_req_tps_med"), "tok/s")
        add(f"parallel x{lvl} TTFT p95", a.get("ttft_p95_ms"), "ms")
        if a.get("ttft_cold_p95_ms") is not None and a.get("ttft_cold_p95_ms") != a.get("ttft_p95_ms"):
            add(f"parallel x{lvl} TTFT cold p95", a.get("ttft_cold_p95_ms"), "ms")

    v = c["vision"]
    if v.get("solo"):
        solo = v["solo"]
        add("vision solo decode tok/s", (solo.get("agg") or {}).get("per_req_tps_med"), "tok/s")
        add("vision solo cold TTFT", (solo.get("cold_first") or {}).get("ttft_p50_ms"), "ms")
        add("vision solo warm TTFT med", (solo.get("warm_med") or {}).get("ttft_p50_ms"), "ms")
        if (solo.get("cold_first") or {}).get("vision_ms_med") is not None:
            add("vision solo cold vision_ms", (solo.get("cold_first") or {}).get("vision_ms_med"), "ms")
            add("vision solo warm vision_ms", (solo.get("warm_med") or {}).get("vision_ms_med"), "ms")
    if v.get("batch"):
        conc = v["batch"].get("concurrency")
        ba = v["batch"].get("agg") or {}
        add(f"vision batch x{conc} agg tok/s", ba.get("agg_tps"), "tok/s")
        add(f"vision batch x{conc} TTFT p50", ba.get("ttft_p50_ms"), "ms")
        add(f"vision batch x{conc} TTFT p95", ba.get("ttft_p95_ms"), "ms")

    lines = [
        f"# Suite results: {meta['label']}",
        "",
        f"- url: {meta['url']}",
        f"- model: {meta.get('model') or '-'}",
        f"- timing_mode: {meta.get('timing_mode')}",
        f"- depth_via: {meta.get('depth_via')}",
        f"- parallel_mode: {meta.get('parallel_mode')}",
        f"- started: {meta['started']}",
        f"- git: {meta.get('git_head')}",
    ]
    for c in meta.get("canary") or []:
        if "error" in c:
            lines.append(f"- canary {c['tag']}: ERROR {c['error']}")
        else:
            lines.append(f"- canary {c['tag']}: tg {c.get('tg_tps')} tok/s (e2e {c.get('e2e_tps')}, wall {c.get('wall_ms')} ms)")
    lines += [
        "",
        "| metric | value | unit |",
        "|---|---|---|",
    ]
    for name, val, unit in rows:
        lines.append(f"| {name} | {val if val is not None else '-'} | {unit} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description="Universal OpenAI-compatible LLM benchmark suite")
    p.add_argument("--label", default="suite")
    p.add_argument("--url", default=os.environ.get("BENCH_URL") or os.environ.get("TALUS_URL") or os.environ.get("OPENAI_BASE_URL") or "http://127.0.0.1:8000")
    p.add_argument("--model", default=os.environ.get("BENCH_MODEL") or os.environ.get("TALUS_MODEL") or "")
    p.add_argument("--api-key", default="")
    p.add_argument("--out", default="")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--depth-via", choices=("chat", "completion", "auto"), default="chat",
                   help="chat (default, universal /v1/chat/completions) or completion (legacy Talus /completion)")
    p.add_argument("--chars-per-tok", default=os.environ.get("CHATDEPTH_CHARS_PER_TOK", ""))
    p.add_argument("--parallel-levels", default="1,2,4,8")
    p.add_argument("--parallel-mode", choices=("repeat", "cold", "shared_prefix"),
                   default=os.environ.get("PARALLEL_MODE", "repeat"))
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--no-warmup", action="store_true")
    args = p.parse_args()

    # Configure shared transport for model discovery / warmup
    os.environ["BENCH_URL"] = args.url
    os.environ["TALUS_URL"] = args.url
    if args.model:
        os.environ["BENCH_MODEL"] = args.model
    if args.api_key:
        os.environ["BENCH_API_KEY"] = args.api_key

    import bench as bench_mod

    norm_url = bench_mod._normalize_url(args.url)
    bench_mod.URL = norm_url
    if args.api_key:
        bench_mod.KEY = args.api_key

    model_id, _ = bench_mod.discover_model(norm_url)
    has_vision = (not args.no_vision) and bench_mod.model_supports_vision(norm_url)

    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    out = args.out or os.path.join(BENCH_DIR, "results", f"{args.label}-{stamp}")
    os.makedirs(out, exist_ok=True)
    results_path = os.path.join(out, "results.jsonl")
    open(results_path, "w").close()

    env_extra = {
        "BENCH_URL": norm_url,
        "TALUS_URL": norm_url,
        "TALUS_RESULTS_JSONL": results_path,
        "TALUS_RESULTS_DIR": out,
        "PARALLEL_MODE": args.parallel_mode,
    }
    if model_id:
        env_extra["BENCH_MODEL"] = model_id
    if args.api_key:
        env_extra["BENCH_API_KEY"] = args.api_key
    if args.chars_per_tok:
        env_extra["CHATDEPTH_CHARS_PER_TOK"] = str(args.chars_per_tok)

    if args.depth_via == "chat":
        depth_script = "chatdepth.py"
    elif args.depth_via == "completion":
        depth_script = "bench.py"
    else:
        depth_script = (
            "bench.py" if engine_supports_completion_depth(norm_url, bench_mod.KEY) else "chatdepth.py"
        )

    if not args.no_warmup:
        print("[suite] warmup: 1 short request ...", flush=True)
        try:
            bench_mod.chat_post_ttft(
                [{"role": "user", "content": "Hi"}],
                max_tokens=4,
                temperature=0.0,
                enable_thinking=False,
                url=norm_url,
            )
        except Exception as e:
            print(f"[suite] warmup warning: {e}", flush=True)

    mixes = "chat,code" if (args.quick or args.probe) else "chat,code,edit"
    rc = 0
    canaries = [canary(bench_mod, norm_url, "pre-all")]
    with open(os.path.join(out, "suite.log"), "w") as logf:
        def phase(script, args_, e):
            canaries.append(canary(bench_mod, norm_url, f"pre-{script}"))
            r = run_child(script, args_, e, logf)
            canaries.append(canary(bench_mod, norm_url, f"post-{script}"))
            return r

        rc |= phase("bench27.py", [args.label, mixes], env_extra)
        if args.probe:
            e = dict(env_extra)
            e["DEPTH_OFFSETS"] = os.environ.get("PROBE_DEPTH_OFFSETS", "0")
            rc |= phase(depth_script, [args.label, "2000,32000"], e)
        elif not args.quick:
            e = dict(env_extra)
            e["DEPTH_OFFSETS"] = os.environ.get("DEPTH_OFFSETS", DEFAULT_DEPTH_OFFSETS)
            rc |= phase(depth_script, [args.label, "2000,32000"], e)
        rc |= phase("bench_parallel.py", [args.label, args.parallel_levels], env_extra)
        if has_vision:
            rc |= phase("bench_vision.py", [args.label, "solo,batch"], env_extra)
        else:
            print("[suite] skipping vision (--no-vision or text-only model)", flush=True)

    for c in canaries:
        print(f"[suite] canary {c['tag']}: tg={c.get('tg_tps')} e2e={c.get('e2e_tps')} wall={c.get('wall_ms')}ms{'' if 'error' not in c else ' err=' + c['error']}", flush=True)

    meta = {
        "label": args.label,
        "url": norm_url,
        "model": model_id,
        "timing_mode": "client_sse",
        "quick": args.quick,
        "probe": args.probe,
        "depth_via": depth_script,
        "parallel_mode": args.parallel_mode,
        "vision_ran": has_vision,
        "started": time.strftime("%F %T UTC", time.gmtime()),
        "git_head": git_head(),
        "canary": canaries,
        "exit_codes_note": "see errors[]",
    }
    meta = summarize(results_path, meta)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(md_table(meta))
    print("[suite] wrote", os.path.join(out, "summary.json"))
    print("[suite] wrote", os.path.join(out, "summary.md"))
    print(md_table(meta))
    sys.exit(0 if rc == 0 and not meta["errors"] else 1)


if __name__ == "__main__":
    main()
